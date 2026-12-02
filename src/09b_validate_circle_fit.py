"""Validate the hyperbola-to-circle fit (09a) on simulations with known targets.

Three levels per visible target, each a step closer to field use:

- ``curve``: fit the ground-truth travel times directly (01c ray tracing,
  Ricker delay removed). No picking, so this is the fitter and its
  straight-ray, single-velocity model alone. The 1.25 cm air gap of the field
  scenes is left in (a known small bias); a second ``curve`` run removes it.
- ``gt_box``: ``circles_from_detections`` on the processed record, inside a
  box built from the ground-truth hyperbola. Picking plus fit.
- ``yolo``: the same on boxes from the shipped ONNX detector, run on the
  224 x 224 processed image exactly as 07a does. Skipped when the model is
  absent.

Datasets: field_400mhz scenes in ``--scenes-dir`` (the committed sample scene
when that folder is absent), and the 1 cm metal-pipe study (data/sim/pipe_study,
or data/sample/sim/pipe_study). eps_r is the time-average value above each
target top (09a ``effective_velocity_m_ns``).

The detector needs onnxruntime and OpenCV (gprdet), while the records need
h5py and SciPy (gprMax-v4). So, as in 07a, there are three subcommands:

    python src/09b_validate_circle_fit.py images   # gprMax-v4: processed images
    python src/09b_validate_circle_fit.py detect   # gprdet: ONNX boxes on them
    python src/09b_validate_circle_fit.py run      # gprMax-v4: fits, CSV, figures

``run`` uses the saved boxes when they match the current images, and runs the
detector itself when onnxruntime is importable.

Two optional checks ride on the same cases:

- ``--migration``: Stolt migration (09c) of each record at the true effective
  velocity and at 0.8 and 1.2 times it; the focus point against the true
  target top (results/migration_validation.csv, figures/migration_check.png).
- ``--gain-compare``: the yolo level on the field scenes with AGC and with
  SEC gain (default attenuation, and attenuation from the soil), to see how
  much the AGC-trained detector loses (results/gain_comparison.csv).

``--levels none`` runs only the checks.

Committed and full results are kept apart. A plain run reads only the
committed data (the sample scene and the pipe study) and writes
results/circle_fit_validation.csv, gain_comparison.csv,
migration_validation.csv and the figures, so they match on every machine.
``--full`` adds up to ``--max-scenes`` (default 50) full scenes from
``--scenes-dir`` and writes only the ``*_full.csv`` files, never the
committed CSVs or the figures; its detector images and boxes go to
runs/circle_fit_full/. Without full scenes ``--full`` does nothing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_SCENES = ROOT / "data" / "sim" / "scenes" / "field_400mhz"
SAMPLE_SCENE = ROOT / "data" / "sample" / "sim" / "field_400mhz_seed182.npz"
PIPE_STUDY = ROOT / "data" / "sim" / "pipe_study"
SAMPLE_PIPE_STUDY = ROOT / "data" / "sample" / "sim" / "pipe_study"
DEFAULT_ONNX = ROOT / "runs" / "detect" / "A_f100_seed2" / "weights" / "best.onnx"
DEFAULT_CSV = ROOT / "results" / "circle_fit_validation.csv"
DEFAULT_INPUTS = ROOT / "results" / "circle_fit_yolo_inputs.npz"
DEFAULT_BOXES = ROOT / "results" / "circle_fit_yolo_boxes.json"
ERRORS_FIGURE = ROOT / "figures" / "circle_fit_errors.png"
EXAMPLE_FIGURE = ROOT / "figures" / "circle_fit_example.png"
MIGRATION_CSV = ROOT / "results" / "migration_validation.csv"
MIGRATION_FIGURE = ROOT / "figures" / "migration_check.png"
GAIN_CSV = ROOT / "results" / "gain_comparison.csv"
# Full-data run (--full): its own CSVs, and detector files outside results/.
FULL_CSV = ROOT / "results" / "circle_fit_validation_full.csv"
MIGRATION_FULL_CSV = ROOT / "results" / "migration_validation_full.csv"
GAIN_FULL_CSV = ROOT / "results" / "gain_comparison_full.csv"
FULL_WORK = ROOT / "runs" / "circle_fit_full"
FULL_INPUTS = FULL_WORK / "circle_fit_yolo_inputs.npz"
FULL_BOXES = FULL_WORK / "circle_fit_yolo_boxes.json"
FULL_MAX_SCENES = 50
VELOCITY_SCALES = (0.8, 1.0, 1.2)
GAIN_VARIANTS = ("agc", "sec_default", "sec_soil")
LEVELS = ("curve", "gt_box", "yolo")
C_M_NS = 0.299792458
IMAGE_SIZE = 224
CONF = 0.25
IOU = 0.5
# Box flanks stop where the curve is this many centre periods below the apex.
# Without it a 400 MHz box spans the whole 5 m line (the curve stays inside
# the 47 ns record) and swallows the neighbouring targets. Same limit as the
# 09a sample run.
FLANK_PERIODS = 4.0

CSV_FIELDS = (
    "dataset", "case", "target", "target_type", "level", "air_gap_removed",
    "soil_type", "n_layers", "frequency_mhz", "eps_r", "sigma_s_m", "offset_m",
    "antenna_height_m",
    "true_x0_m", "true_top_depth_m", "true_centre_depth_m", "true_radius_m",
    "x0_m", "x0_std_m", "top_depth_m", "top_depth_std_m", "centre_depth_m",
    "centre_depth_std_m", "radius_m", "radius_std_m",
    "x0_error_m", "top_depth_error_m", "centre_depth_error_m", "radius_error_m",
    "rms_ns", "n_picks", "n_edge_picks", "status", "reason", "fitted_eps_r", "eps_r_error",
    "box", "score",
)


# ---------------------------------------------------------------- cases


def _modules():
    """The SciPy/h5py side, imported only where the records are read."""

    return {
        "fit": importlib.import_module("09a_hyperbola_fit"),
        "render": importlib.import_module("05a_render_synthetic"),
        "scenes": importlib.import_module("01c_scene_generator"),
        "loader": importlib.import_module("02a_gprmax_loader"),
        "export": importlib.import_module("07a_export_demo_samples"),
    }


def _seed_dirs(scenes_dir, max_scenes):
    folder = Path(scenes_dir)
    if not folder.is_dir():
        return []
    dirs = [
        d for d in folder.iterdir()
        if (d / "scene.json").is_file() and (d / "scene_merged.h5").is_file()
    ]
    dirs.sort(key=lambda d: int(re.sub(r"\D", "", d.name) or 0))
    return dirs[: int(max_scenes)]


def field_cases(mods, scenes_dir=DEFAULT_SCENES, max_scenes=50):
    """field_400mhz scenes with their visible targets, plus the committed sample scene.

    The sample scene (seed 182) is added unless that seed was among the full
    scenes, so a reviewer without data/sim still gets one layered scene.
    """

    seeds = set()
    for folder in _seed_dirs(scenes_dir, max_scenes):
        scene = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
        scan = mods["loader"].load_gprmax(folder / "scene_merged.h5")
        spacing = scan.trace_spacing or float(scene["trace_step_m"])
        seeds.add(int(scene["seed"]))
        yield _field_case(mods, scene, scan.data, scan.dt, spacing)
    with np.load(SAMPLE_SCENE, allow_pickle=False) as archive:
        sample_seed = int(json.loads(str(archive["scene_json"]))["seed"])
    if sample_seed in seeds:
        return
    print(f"{len(seeds)} full scene(s) in {_rel(scenes_dir)}; adding {_rel(SAMPLE_SCENE)}")
    with np.load(SAMPLE_SCENE, allow_pickle=False) as archive:
        scene = json.loads(str(archive["scene_json"]))
        data, dt, spacing = archive["data"], float(archive["dt"]), float(archive["trace_spacing"])
    yield _field_case(mods, scene, data, dt, spacing)


def _field_case(mods, scene, data, dt, spacing):
    fit = mods["fit"]
    layers = scene.get("layers", [])
    surface = float(scene["surface_y"])
    targets = []
    for truth in scene["ground_truth"]["targets"]:
        if not truth["visible"]:
            continue
        v_eff = fit.effective_velocity_m_ns(scene, truth["top_depth_m"])
        top_y = surface - float(truth["top_depth_m"])
        host = next(
            (b for b in scene["column"] if b["y0"] - 1e-9 <= top_y <= b["y1"] + 1e-9),
            scene["column"][-1],
        )
        targets.append(
            {
                "name": truth["name"],
                "type": truth["type"],
                "x_m": float(truth["x"]),
                "top_depth_m": float(truth["top_depth_m"]),
                "centre_depth_m": float(truth["centre_depth_m"]),
                "radius_m": float(truth["radius_m"]),
                "eps_r": fit.eps_from_velocity(v_eff),
                "sigma_s_m": float(host["sigma_s_m"]),
                "curve_x_m": np.asarray(truth["hyperbola_x_m"], dtype=float),
                "curve_record_ns": np.asarray(truth["hyperbola_t_s"], dtype=float) * 1e9,
            }
        )
    return {
        "dataset": scene["preset"],
        "case": f"seed{scene['seed']}",
        "data": np.asarray(data, dtype=np.float64),
        "dt_s": float(dt),
        "spacing_m": float(spacing),
        "frequency_hz": float(scene["frequency_hz"]),
        "offset_m": float(scene["tx_rx_offset_m"]),
        "antenna_height_m": float(scene["antenna_height_m"]),
        "ricker_delay_ns": float(scene["ricker_delay_s"]) * 1e9,
        "window_ns": float(scene["time_window_s"]) * 1e9,
        "first_x_m": float(scene["midpoint_x0"]),
        "soil_type": "homogeneous" if not layers else "layered",
        "n_layers": len(layers),
        "targets": targets,
        "scene": scene,
    }


def pipe_cases(mods):
    """The 1 cm metal-pipe B-scans; ground truth from ground_truth.json and pipe.in.

    The Tx-Rx offset is not in ground_truth.json. It is the source and
    receiver x in pipe.in (#hertzian_dipole, #rx), which the loader returns as
    source and receiver positions; both give 0.04 m.
    """

    study = PIPE_STUDY if (PIPE_STUDY / "cases.csv").is_file() else SAMPLE_PIPE_STUDY
    with (study / "cases.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    study_mod = importlib.import_module("01a_pipe_bscan_study")
    for row in rows:
        folder = study / row["tag"]
        merged = folder / "pipe_merged.h5"
        if not merged.is_file():
            continue
        scan = mods["loader"].load_gprmax(merged)
        model = study_mod.ground_truth_from_model((folder / "pipe.in").read_text())
        truth = json.loads((folder / "ground_truth.json").read_text())
        frequency = float(row["freq_hz"])
        rx_x = scan.positions[:, 0]
        tx_x = scan.source.positions[:, 0]
        offset = float(np.median(rx_x - tx_x))
        midpoints = 0.5 * (rx_x + tx_x)
        surface = model["target_y_m"] + model["target_depth_m"]
        antenna_y = float(scan.source.position[1])
        eps_r = float(truth["eps_r"])
        radius = float(truth["target_radius_m"])
        # 01c ray tracing on a one-band soil gives the curve, as for the scenes.
        pseudo = {
            "tx_rx_offset_m": offset,
            "ricker_delay_s": mods["scenes"].ricker_delay(frequency),
            "antenna_y": antenna_y,
            "surface_y": surface,
            "column": [{"y0": 0.0, "y1": surface, "velocity_m_s": mods["scenes"].C / math.sqrt(eps_r)}],
        }
        target = {"x": truth["target_x_m"], "centre_y": truth["target_y_m"], "radius_m": radius}
        curve_s = mods["scenes"].hyperbola_time(pseudo, target, midpoints)
        yield {
            "dataset": "pipe_study",
            "case": row["tag"],
            "data": np.asarray(scan.data, dtype=np.float64),
            "dt_s": float(scan.dt),
            "spacing_m": float(scan.trace_spacing),
            "frequency_hz": frequency,
            "offset_m": offset,
            "antenna_height_m": antenna_y - surface,
            "ricker_delay_ns": pseudo["ricker_delay_s"] * 1e9,
            "window_ns": scan.data.shape[0] * scan.dt * 1e9,
            "first_x_m": float(midpoints[0]),
            "soil_type": "homogeneous",
            "n_layers": 0,
            "targets": [
                {
                    "name": "pipe",
                    "type": "metal",
                    "x_m": float(truth["target_x_m"]),
                    "top_depth_m": float(truth["target_depth_m"]) - radius,
                    "centre_depth_m": float(truth["target_depth_m"]),
                    "radius_m": radius,
                    "eps_r": eps_r,
                    "sigma_s_m": float(row["sigma_s_m"]),
                    "curve_x_m": midpoints,
                    "curve_record_ns": np.asarray(curve_s) * 1e9,
                }
            ],
        }


def load_cases(mods, scenes_dir, max_scenes):
    cases = list(field_cases(mods, scenes_dir, max_scenes)) + list(pipe_cases(mods))
    for case in cases:
        _prepare(mods, case)
    return cases


def _prepare(mods, case):
    """Processed record (07a/05a chain), back on raw record time, and the image."""

    processed, picks, _windows = mods["render"].process_scene_array(
        case["data"], case["dt_s"], case["frequency_hz"]
    )
    case["processed"] = processed
    case["picks"] = np.asarray(picks, dtype=int)
    case["unshifted"] = _unshift(processed, case["picks"])
    case["image"] = mods["export"].processed_image(case["data"], case["dt_s"], case["frequency_hz"])
    case["time_reference_ns"] = mods["fit"].time_reference_ns(
        case["data"], case["dt_s"] * 1e9, case["offset_m"], "raw"
    )
    for target in case["targets"]:
        _x, _t, keep = mods["render"].fix_hyperbola_branch(
            target["curve_x_m"], target["curve_record_ns"] * 1e-9, target["x_m"],
            case["window_ns"] * 1e-9,
        )
        target["curve_index"] = keep


def _unshift(processed, picks):
    """Undo time zero: put each processed trace back at its raw record time.

    Time zero moved trace j up by picks[j] samples. Shifting it back keeps the
    picks on the same clock as the raw direct wave and the ground truth.
    """

    out = np.zeros_like(processed)
    n_samples = processed.shape[0]
    for index, pick in enumerate(picks):
        out[pick:, index] = processed[: n_samples - pick, index]
    return out


def case_key(case):
    return f"{case['dataset']}/{case['case']}"


# ---------------------------------------------------------------- levels


def gt_box(case, target):
    """Box from the ground-truth hyperbola, in trace and raw-time sample indices.

    Traces: the continuous branch through the apex that stays in the record,
    cut where the curve is FLANK_PERIODS centre periods below the apex.
    Time: apex minus one centre period, down to the curve at the box edges
    plus one period, kept inside the record.
    """

    period_ns = 1e9 / case["frequency_hz"]
    index = target["curve_index"]
    times = target["curve_record_ns"][index]
    near = times <= times.min() + FLANK_PERIODS * period_ns
    index, times = index[near], times[near]
    dt_ns = case["dt_s"] * 1e9
    n_samples = case["data"].shape[0]
    top = (times.min() - period_ns) / dt_ns
    bottom = (max(times[0], times[-1]) + period_ns) / dt_ns
    return (
        float(index.min()),
        float(max(top, 0.0)),
        float(index.max()) + 1.0,
        float(min(bottom, n_samples - 1.0)),
    )


def _box_traces(case, target):
    """Trace indices of the ground-truth box (the curve level fits the same ones)."""

    box = gt_box(case, target)
    index = target["curve_index"]
    return index[(index >= box[0]) & (index < box[2])]


def level_curve(mods, case, target, air_gap_removed=False):
    """Fit the exact travel times: no picking."""

    fit = mods["fit"]
    index = _box_traces(case, target)
    x = target["curve_x_m"][index]
    t = target["curve_record_ns"][index] - case["ricker_delay_ns"]
    if air_gap_removed:
        # Two near-vertical air legs, each antenna_height / c.
        t = t - 2.0 * case["antenna_height_m"] / C_M_NS
    velocity = fit.velocity_from_eps(target["eps_r"])
    result = fit.fit_circle(
        x, t, velocity, case["offset_m"], frequency_mhz=case["frequency_hz"] * 1e-6
    )
    result["n_edge_picks"] = 0
    if result["status"] != "too_few_picks":
        cross = fit.fit_velocity(x, t, result["radius_m"], case["offset_m"], x0_guess=result["x0_m"])
        result["fitted_eps_r"] = cross["fitted_eps_r"]
    return result


def level_box(mods, case, target, box, record=None):
    """circles_from_detections on the processed record, raw-time reference.

    ``record`` replaces the AGC record (on raw time), e.g. a SEC version.
    """

    result = mods["fit"].circles_from_detections(
        case["unshifted"] if record is None else record,
        case["dt_s"] * 1e9,
        case["spacing_m"],
        [box],
        target["eps_r"],
        case["offset_m"],
        "raw",
        case["frequency_hz"] * 1e-6,
        time_reference_ns=case["time_reference_ns"],
    )[0]
    # Picks are measured from the first trace.
    result["x0_m"] = result["x0_m"] + case["first_x_m"]
    return result


def yolo_boxes_to_record(case, boxes_px):
    """Map 224 x 224 image boxes to trace and raw-time sample indices.

    The image is the whole processed record resized, so each axis scales by
    record size / 224. Time zero shifted the record up; adding the median pick
    puts the box back on raw time.
    """

    n_samples, n_traces = case["processed"].shape
    sx, sy = n_traces / IMAGE_SIZE, n_samples / IMAGE_SIZE
    shift = float(np.median(case["picks"]))
    out = []
    for x0, y0, x1, y1 in np.asarray(boxes_px, dtype=float).reshape(-1, 4):
        out.append((x0 * sx, y0 * sy + shift, x1 * sx, y1 * sy + shift))
    return out


def match_boxes(case, boxes):
    """Greedy match of record boxes to targets by apex distance.

    A box can take a target whose apex (trace, sample) lies inside it, widened
    by 10 % each side. Distance is from the apex to the box's top centre, in
    units of the box size, nearest first. Returns {target index: box index}.
    """

    dt_ns = case["dt_s"] * 1e9
    pairs = []
    for t_index, target in enumerate(case["targets"]):
        times = target["curve_record_ns"]
        apex_i = int(np.argmin(times))
        apex = (float(apex_i) + 0.5, times[apex_i] / dt_ns)
        for b_index, (x0, y0, x1, y1) in enumerate(boxes):
            w, h = x1 - x0, y1 - y0
            if not (x0 - 0.1 * w <= apex[0] <= x1 + 0.1 * w and y0 - 0.1 * h <= apex[1] <= y1 + 0.1 * h):
                continue
            distance = math.hypot((apex[0] - 0.5 * (x0 + x1)) / w, (apex[1] - y0) / h)
            pairs.append((distance, t_index, b_index))
    matched, used = {}, set()
    for _distance, t_index, b_index in sorted(pairs):
        if t_index in matched or b_index in used:
            continue
        matched[t_index] = b_index
        used.add(b_index)
    return matched


# ---------------------------------------------------------------- detector


def write_images(cases, path=DEFAULT_INPUTS, extra=None):
    """Save every 224 x 224 image the detector should see, keyed by case."""

    images = {case_key(case): case["image"] for case in cases}
    images.update(extra or {})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(images)
    np.savez_compressed(
        path, keys=np.array(keys), **{f"image_{i}": images[k] for i, k in enumerate(keys)}
    )
    print(f"wrote {_rel(path)} ({len(keys)} images)")
    return images


def _digest(image):
    return hashlib.sha256(np.ascontiguousarray(image, dtype=np.uint8).tobytes()).hexdigest()


def detect_images(images, onnx_path=DEFAULT_ONNX):
    """ONNX boxes (06f path, conf 0.25) for each image: {key: {boxes, scores, sha256}}."""

    onnx_mod = importlib.import_module("06f_export_onnx")
    session = onnx_mod.open_session(onnx_path)
    out = {}
    for key, image in images.items():
        boxes, scores = onnx_mod.detect(session, image, min_conf=CONF, iou=IOU)
        out[key] = {
            "boxes": np.asarray(boxes).tolist(),
            "scores": np.asarray(scores).tolist(),
            "sha256": _digest(image),
        }
    return out


def _has_onnx_runtime():
    try:
        import cv2  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def yolo_detections(images, onnx_path, boxes_path):
    """Boxes for every image, or None with a printed reason."""

    if not Path(onnx_path).is_file():
        print(f"yolo: {_rel(onnx_path)} not found; level skipped")
        return None
    if _has_onnx_runtime():
        return detect_images(images, onnx_path)
    if Path(boxes_path).is_file():
        saved = json.loads(Path(boxes_path).read_text(encoding="utf-8"))
        stale = [k for k, img in images.items() if saved.get(k, {}).get("sha256") != _digest(img)]
        if not stale:
            return saved
        print(f"yolo: {_rel(boxes_path)} does not match {len(stale)} current image(s); run `detect` again")
        return None
    print(
        "yolo: onnxruntime/OpenCV are not in this environment and no saved boxes; run\n"
        "  conda activate gprdet; python src/09b_validate_circle_fit.py detect"
    )
    return None


def run_detect(args):
    """gprdet side: read the saved images, write the boxes."""

    if not Path(args.onnx).is_file():
        print(f"detect: {_rel(args.onnx)} not found; skipped")
        return 0
    if not Path(args.inputs).is_file():
        print(f"detect: {_rel(args.inputs)} not found (no images written); skipped")
        return 0
    Path(args.boxes).parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.inputs, allow_pickle=False) as archive:
        keys = [str(k) for k in archive["keys"]]
        images = {k: archive[f"image_{i}"] for i, k in enumerate(keys)}
    boxes = detect_images(images, args.onnx)
    Path(args.boxes).write_text(json.dumps(boxes, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {_rel(args.boxes)} ({sum(len(v['boxes']) for v in boxes.values())} boxes on {len(boxes)} images)")
    return 0


# ---------------------------------------------------------------- rows


def make_row(case, target, level, result, air_gap_removed=False, box=None, score=None):
    row = {
        "dataset": case["dataset"],
        "case": case["case"],
        "target": target["name"],
        "target_type": target["type"],
        "level": level,
        "air_gap_removed": bool(air_gap_removed),
        "soil_type": case["soil_type"],
        "n_layers": case["n_layers"],
        "frequency_mhz": case["frequency_hz"] * 1e-6,
        "eps_r": target["eps_r"],
        "sigma_s_m": target["sigma_s_m"],
        "offset_m": case["offset_m"],
        "antenna_height_m": case["antenna_height_m"],
        "true_x0_m": target["x_m"],
        "true_top_depth_m": target["top_depth_m"],
        "true_centre_depth_m": target["centre_depth_m"],
        "true_radius_m": target["radius_m"],
        "status": result.get("status", "missed"),
        # 09a's reason, or why the detector level has no fit at all.
        "reason": result.get("reason")
        or ("no detector box on the target" if result.get("status", "missed") == "missed" else ""),
        "box": "" if box is None else " ".join(f"{v:.2f}" for v in box),
        "score": "" if score is None else score,
    }
    for key in ("x0_m", "x0_std_m", "top_depth_m", "top_depth_std_m", "centre_depth_m",
                "centre_depth_std_m", "radius_m", "radius_std_m", "rms_ns", "fitted_eps_r"):
        row[key] = float(result.get(key, np.nan))
    row["n_picks"] = int(result.get("n_picks", 0))
    row["n_edge_picks"] = int(result.get("n_edge_picks", 0))
    row["x0_error_m"] = row["x0_m"] - target["x_m"]
    row["top_depth_error_m"] = row["top_depth_m"] - target["top_depth_m"]
    row["centre_depth_error_m"] = row["centre_depth_m"] - target["centre_depth_m"]
    row["radius_error_m"] = row["radius_m"] - target["radius_m"]
    row["eps_r_error"] = row["fitted_eps_r"] - target["eps_r"]
    return row


def validate(mods, cases, levels, detections=None):
    rows = []
    for case in cases:
        if "curve" in levels:
            for target in case["targets"]:
                rows.append(make_row(case, target, "curve", level_curve(mods, case, target)))
                rows.append(
                    make_row(case, target, "curve", level_curve(mods, case, target, True), True)
                )
        if "gt_box" in levels:
            for target in case["targets"]:
                box = gt_box(case, target)
                rows.append(make_row(case, target, "gt_box", level_box(mods, case, target, box), box=box))
        if "yolo" in levels and detections is not None:
            found = detections.get(case_key(case), {"boxes": [], "scores": []})
            boxes = yolo_boxes_to_record(case, found["boxes"])
            matched = match_boxes(case, boxes)
            for t_index, target in enumerate(case["targets"]):
                if t_index not in matched:
                    rows.append(make_row(case, target, "yolo", {"status": "missed"}))
                    continue
                b_index = matched[t_index]
                result = level_box(mods, case, target, boxes[b_index])
                rows.append(
                    make_row(case, target, "yolo", result, box=boxes[b_index],
                             score=round(float(found["scores"][b_index]), 4))
                )
    return rows


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k, "")) for k in CSV_FIELDS})
    print(f"wrote {_rel(path)} ({len(rows)} rows)")


def _fmt(value):
    if isinstance(value, float):
        return "" if not np.isfinite(value) else f"{value:.6g}"
    return value


# ---------------------------------------------------------------- summary


def _label(row):
    if row["level"] == "curve" and row["air_gap_removed"]:
        return "curve, no air gap"
    return row["level"]


LABEL_ORDER = ("curve", "curve, no air gap", "gt_box", "yolo")
# A fit whose top misses by more than this is counted as a gross miss.
GROSS_TOP_ERROR_M = 0.05
# x0 and top depth count as reliable at a level when both medians are within this.
RELIABLE_MEDIAN_M = 0.05


def _gross(rows):
    return [r for r in _fitted(rows) if abs(r["top_depth_error_m"]) > GROSS_TOP_ERROR_M]


def _median_abs(rows, key):
    values = np.array([abs(r[key]) for r in rows if np.isfinite(r[key])])
    return float(np.median(values)) if values.size else np.nan


def _median(rows, key):
    values = np.array([r[key] for r in rows if np.isfinite(r[key])])
    return float(np.median(values)) if values.size else np.nan


def _fitted(rows):
    return [r for r in rows if r["status"] not in ("too_few_picks", "missed")]


def summary(rows):
    """Printed tables and the two reliability sentences; returns the sentences."""

    labels = [l for l in LABEL_ORDER if any(_label(r) == l for r in rows)]
    mm = 1000.0

    print("\nMedian absolute error per level (mm); n = fitted / rows")
    print(
        f"{'level':<18} {'n':>7} {'x0':>7} {'top':>7} {'centre':>7} {'radius':>7} {'unresolved':>11} "
        f"{'top > 5 cm':>11}"
    )
    for label in labels:
        group = [r for r in rows if _label(r) == label]
        done = _fitted(group)
        unresolved = sum(r["status"] == "radius_unresolved" for r in done) / max(len(done), 1)
        print(
            f"{label:<18} {len(done):>3}/{len(group):<3} {_median_abs(done, 'x0_error_m') * mm:>7.1f} "
            f"{_median_abs(done, 'top_depth_error_m') * mm:>7.1f} "
            f"{_median_abs(done, 'centre_depth_error_m') * mm:>7.1f} "
            f"{_median_abs(done, 'radius_error_m') * mm:>7.1f} {unresolved:>10.0%} {len(_gross(group)):>11}"
        )
    for row in _gross(rows):
        print(
            f"  gross miss: {_label(row)} {row['dataset']} {row['case']} {row['target']} "
            f"({row['target_type']}): top {row['top_depth_error_m'] * mm:+.0f} mm, "
            f"x0 {row['x0_error_m'] * mm:+.0f} mm, status {row['status']}"
        )

    print("\nMedian absolute error per frequency, all levels except the air-gap rerun (mm)")
    print(f"{'MHz':>6} {'level':<8} {'n':>3} {'x0':>7} {'top':>7} {'radius':>7} {'unresolved':>11}")
    for freq in sorted({r["frequency_mhz"] for r in rows}):
        for label in ("curve", "gt_box", "yolo"):
            done = _fitted([r for r in rows if r["frequency_mhz"] == freq and _label(r) == label])
            if not done:
                continue
            unresolved = sum(r["status"] == "radius_unresolved" for r in done) / len(done)
            print(
                f"{freq:>6.0f} {label:<8} {len(done):>3} {_median_abs(done, 'x0_error_m') * mm:>7.1f} "
                f"{_median_abs(done, 'top_depth_error_m') * mm:>7.1f} "
                f"{_median_abs(done, 'radius_error_m') * mm:>7.1f} {unresolved:>10.0%}"
            )

    print("\nBias by soil type: median signed error (mm) and median |fitted eps_r - eps_r|")
    print(f"{'level':<18} {'soil':<12} {'n':>3} {'radius':>8} {'top':>8} {'|d eps|':>8}")
    for label in labels:
        for soil in ("homogeneous", "layered"):
            done = _fitted([r for r in rows if _label(r) == label and r["soil_type"] == soil])
            if not done:
                continue
            print(
                f"{label:<18} {soil:<12} {len(done):>3} {_median(done, 'radius_error_m') * mm:>+8.1f} "
                f"{_median(done, 'top_depth_error_m') * mm:>+8.1f} {_median_abs(done, 'eps_r_error'):>8.2f}"
            )

    sentences = reliability_sentences(rows)
    print("\n" + " ".join(sentences))
    return sentences


def reliability_sentences(rows):
    """Two sentences for the docs, built from the numbers in ``rows``.

    The wording follows the numbers: x0 and top depth are called reliable only
    at the levels whose median absolute errors are within ``RELIABLE_MEDIAN_M``,
    and the other levels are named with their medians. The radius claim names
    its median errors after picking on each soil type, and from exact travel
    times.
    """

    present = [l for l in LABEL_ORDER if any(_label(r) == l for r in rows)]
    medians = {}
    for label in present:
        done = _fitted([r for r in rows if _label(r) == label])
        medians[label] = (_median_abs(done, "x0_error_m"), _median_abs(done, "top_depth_error_m"))
    # A level passes only if both medians are finite and within the limit.
    passing = [l for l in present if all(np.isfinite(m) and m <= RELIABLE_MEDIAN_M for m in medians[l])]
    failing = [l for l in present if l not in passing]
    picked = [r for r in _fitted(rows) if r["level"] in ("gt_box", "yolo")]
    curve = [r for r in _fitted(rows) if _label(r) == "curve"]

    def med(group, soil):
        return _median([r for r in group if r["soil_type"] == soil], "radius_error_m") * 1000.0

    def mm(value):
        return f"{value * 1000:.1f} mm" if np.isfinite(value) else "no fit"

    flagged = sum(r["status"] == "radius_unresolved" for r in picked) / max(len(picked), 1)
    misses = len(_gross(picked))
    limit = f"{RELIABLE_MEDIAN_M * 100:.0f} cm"
    if passing:
        worst_x0 = max(medians[l][0] for l in passing)
        worst_top = max(medians[l][1] for l in passing)
        where = (
            "every validation level"
            if not failing
            else f"the {', '.join(passing)} level{'' if len(passing) == 1 else 's'}"
        )
        first = (
            f"Horizontal position x0 and top depth are reliable at {where} (median absolute error "
            f"within {limit}): at most {worst_x0 * 1000:.1f} mm for x0 and {worst_top * 1000:.1f} mm "
            f"for the top, given the effective eps_r above the target."
        )
    else:
        first = "Horizontal position x0 and top depth are not reliable at any validation level."
    if failing:
        first += " Not reliable at " + "; ".join(
            f"the {l} level (median x0 {mm(medians[l][0])}, top {mm(medians[l][1])})" for l in failing
        ) + "."
    if misses:
        first += (
            f" {misses} of {len(picked)} picked fits missed the top by more than "
            f"{GROSS_TOP_ERROR_M * 100:.0f} cm."
        )
    second = (
        f"The radius is not reliable once the record is processed and picked (median error "
        f"{med(picked, 'homogeneous'):+.0f} mm on homogeneous soil and {med(picked, 'layered'):+.0f} mm "
        f"on layered soil, and only {flagged:.0%} of those fits are flagged radius_unresolved), while from "
        f"exact travel times it is exact on homogeneous soil and off by {med(curve, 'layered'):+.0f} mm "
        f"on layered soil, so treat it as a size hint, not a measurement."
    )
    return [first, second]


# ---------------------------------------------------------------- figures


# Categorical slots 1-4 of the dataviz reference palette, in frequency order.
FREQ_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")
FREQ_MARKERS = ("o", "s", "^", "D")


def plot_errors(rows, path=ERRORS_FIGURE):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [l for l in LABEL_ORDER if any(_label(r) == l for r in rows)]
    freqs = sorted({r["frequency_mhz"] for r in rows})
    rng = np.random.default_rng(0)
    panels = (
        ("top_depth_error_m", "Top-depth error [mm, symlog]"),
        ("x0_error_m", "x0 error [mm, symlog]"),
        ("radius_error_m", "Radius error [mm, symlog]"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ax, (key, title) in zip(axes, panels):
        ax.axhline(0.0, color="#9c9c9c", lw=1, zorder=0)
        for f_index, freq in enumerate(freqs):
            for l_index, label in enumerate(labels):
                group = _fitted([r for r in rows if _label(r) == label and r["frequency_mhz"] == freq])
                values = np.array([r[key] for r in group]) * 1000.0
                if not values.size:
                    continue
                x = l_index + (f_index - (len(freqs) - 1) / 2) * 0.12 + rng.uniform(-0.03, 0.03, values.size)
                ax.scatter(
                    x, values, s=28, color=FREQ_COLOURS[f_index % 4], marker=FREQ_MARKERS[f_index % 4],
                    edgecolor="white", linewidth=0.6,
                    label=f"{freq:g} MHz" if l_index == 0 or not ax.get_legend_handles_labels()[1].count(f"{freq:g} MHz") else None,
                )
        # Symmetric log above 10 mm, so a gross miss does not flatten the rest.
        ax.set_yscale("symlog", linthresh=10.0)
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    unique = dict(zip(names, handles))
    axes[-1].legend(unique.values(), unique.keys(), title="Centre frequency", fontsize=8, frameon=False)
    fig.suptitle("Circle fit against ground truth (each point is one target; zero line = exact)", fontsize=10)
    _save(fig, path, pdf=True)


def plot_example(mods, case, target, result, path=EXAMPLE_FIGURE):
    """Processed B-scan with picks and fitted curve, and the circle at 1:1 in metres."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fit = mods["fit"]
    dt_ns = case["dt_s"] * 1e9
    data = case["unshifted"]
    n_samples, n_traces = data.shape
    x_axis = case["first_x_m"] + np.arange(n_traces) * case["spacing_m"]
    velocity = fit.velocity_from_eps(target["eps_r"])
    t_ref = case["time_reference_ns"]

    # Final-window picks around the fitted curve, as the last pass sees them.
    columns = np.arange(n_traces, dtype=float)
    x_fit = result["x0_m"] - case["first_x_m"]
    curve_ns = fit.model_twt_ns(columns * case["spacing_m"], x_fit, result["centre_depth_m"],
                                result["radius_m"], velocity, case["offset_m"]) + t_ref
    box = gt_box(case, target)
    inside = (columns >= np.ceil(box[0] - 0.5)) & (columns <= np.floor(box[2] - 0.5))
    traces, picks_ns, _amp, edges = fit.refine_picks(
        data, dt_ns, columns[inside], curve_ns[inside], 0.5e3 / (case["frequency_hz"] * 1e-6),
        limits=(box[1], box[3]), return_edge=True,
    )

    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.6, 1]},
                                     constrained_layout=True)
    limit = float(np.percentile(np.abs(data), 99)) or 1.0
    ax_b.imshow(data, cmap="gray", vmin=-limit, vmax=limit, aspect="auto",
                extent=[x_axis[0], x_axis[-1], n_samples * dt_ns, 0.0])
    ax_b.plot(x_axis, curve_ns, color="#f47230", lw=2, label="fitted curve")
    ax_b.scatter(case["first_x_m"] + traces[~edges] * case["spacing_m"], picks_ns[~edges], s=12,
                 color="#257de0", edgecolor="white", linewidth=0.4, zorder=3, label="picks")
    x0b, y0b, x1b, y1b = box
    ax_b.add_patch(plt.Rectangle(
        (case["first_x_m"] + x0b * case["spacing_m"], y0b * dt_ns), (x1b - x0b) * case["spacing_m"],
        (y1b - y0b) * dt_ns, fill=False, ec="#00b894", lw=1.2, ls="--", label="ground-truth box"))
    ax_b.set_ylim(min(y1b * dt_ns + 5, n_samples * dt_ns), max(y0b * dt_ns - 5, 0))
    ax_b.set_xlabel("Distance [m]")
    ax_b.set_ylabel("Two-way time [ns]")
    ax_b.set_title(f"{case['dataset']} {case['case']} {target['name']}: processed record", fontsize=10)
    ax_b.legend(fontsize=8, loc="lower right", framealpha=0.9)

    pad = max(target["radius_m"], result["radius_m"]) * 2 + 0.2
    ax_c.add_patch(Circle((target["x_m"], target["centre_depth_m"]), target["radius_m"], fill=False,
                          ec="#257de0", lw=2, label=f"true (R {target['radius_m'] * 100:.1f} cm)"))
    ax_c.add_patch(Circle((result["x0_m"], result["centre_depth_m"]), result["radius_m"], fill=False,
                          ec="#f47230", lw=2, ls="--", label=f"fitted (R {result['radius_m'] * 100:.1f} cm)"))
    ax_c.axhline(0.0, color="#7a5a3a", lw=1.5)
    ax_c.set_xlim(target["x_m"] - pad, target["x_m"] + pad)
    ax_c.set_ylim(target["centre_depth_m"] + pad, -0.05)
    ax_c.set_aspect("equal")
    ax_c.set_xlabel("Distance [m]")
    ax_c.set_ylabel("Depth [m]")
    ax_c.set_title(f"Circle at 1:1, eps_r {target['eps_r']:.2f}", fontsize=10)
    ax_c.legend(fontsize=8, frameon=False, loc="lower right")
    ax_c.grid(color="#e6e6e6", lw=0.6)
    _save(fig, path, pdf=False)


def _save(fig, path, pdf):
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    if pdf:
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {_rel(path)}" + (f" and {path.with_suffix('.pdf').name}" if pdf else ""))


def _rel(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


# ---------------------------------------------------------------- migration


def _transmission_record(case):
    """The raw record with sample 0 at the moment of transmission.

    Migration measures depth from time zero, so the record starts at the
    transmission time found on the direct wave (09a), not at the first break.
    Returns the record and the number of samples dropped.
    """

    dt_ns = case["dt_s"] * 1e9
    drop = max(int(round(case["time_reference_ns"] / dt_ns)), 0)
    data = case["data"]
    out = np.zeros_like(data)
    out[: data.shape[0] - drop] = data[drop:]
    return out, drop


def migration_check(cases):
    """Focus points at 0.8, 1.0 and 1.2 times the effective velocity, per target.

    Steps: dewow, mean-trace removal and band-pass on the record from
    transmission time, then Stolt at one velocity (09c migrate_record). No
    gain: AGC after migration evens out the amplitudes, and the focus would
    no longer be the brightest point. The focus is the envelope maximum
    inside the ground-truth box. Its depth
    is v' t / 2 at the velocity v' used, which is what the migrated section
    shows. The offset is ignored (zero-offset migration).
    """

    migration = importlib.import_module("09c_migration")
    fit = importlib.import_module("09a_hyperbola_fit")
    rows, sections = [], {}
    for case in cases:
        record, drop = _transmission_record(case)
        dt_ns = case["dt_s"] * 1e9
        for target in case["targets"]:
            v_true = fit.velocity_from_eps(target["eps_r"])
            x0, y0, x1, y1 = gt_box(case, target)
            box = (x0, y0 - drop, x1, y1 - drop)
            reference = None
            for scale in VELOCITY_SCALES:
                velocity = scale * v_true
                key = (case_key(case), round(velocity, 9))
                if key not in sections:
                    sections[key] = migration.migrate_record(
                        record, dt_ns, case["spacing_m"], velocity, case["frequency_hz"] * 1e-6,
                        steps=("dewow", "background", "bandpass"),
                    )[0]
                focus = migration.focus_points(sections[key], dt_ns, case["spacing_m"], velocity, [box])[0]
                if scale == 1.0:
                    reference = focus["amplitude"]
                x_focus = focus["x_m"] + case["first_x_m"]
                rows.append(
                    {
                        "dataset": case["dataset"],
                        "case": case["case"],
                        "target": target["name"],
                        "target_type": target["type"],
                        "soil_type": case["soil_type"],
                        "frequency_mhz": case["frequency_hz"] * 1e-6,
                        "eps_r": target["eps_r"],
                        "velocity_scale": scale,
                        "velocity_m_ns": velocity,
                        "offset_m": case["offset_m"],
                        "true_x0_m": target["x_m"],
                        "true_top_depth_m": target["top_depth_m"],
                        "focus_x_m": x_focus,
                        "focus_depth_m": focus["depth_m"],
                        "x_error_m": x_focus - target["x_m"],
                        "depth_error_m": focus["depth_m"] - target["top_depth_m"],
                        "focus_error_m": math.hypot(
                            x_focus - target["x_m"], focus["depth_m"] - target["top_depth_m"]
                        ),
                        "focus_amplitude": focus["amplitude"],
                    }
                )
            for row in rows[-len(VELOCITY_SCALES):]:
                row["relative_amplitude"] = row["focus_amplitude"] / reference if reference else np.nan
    return rows, sections


MIGRATION_FIELDS = (
    "dataset", "case", "target", "target_type", "soil_type", "frequency_mhz", "eps_r",
    "velocity_scale", "velocity_m_ns", "offset_m", "true_x0_m", "true_top_depth_m",
    "focus_x_m", "focus_depth_m", "x_error_m", "depth_error_m", "focus_error_m",
    "focus_amplitude", "relative_amplitude",
)


def migration_summary(rows):
    print("\nMigration focus against the true top: median over targets (mm)")
    print(f"{'v scale':>8} {'dataset':<12} {'n':>3} {'|focus|':>8} {'depth':>8} {'x':>8} {'amp/true':>9}")
    for scale in VELOCITY_SCALES:
        for dataset in sorted({r["dataset"] for r in rows}) + ["all"]:
            group = [r for r in rows if r["velocity_scale"] == scale and dataset in (r["dataset"], "all")]
            if not group:
                continue
            print(
                f"{scale:>8.1f} {dataset:<12} {len(group):>3} {_median(group, 'focus_error_m') * 1000:>8.1f} "
                f"{_median(group, 'depth_error_m') * 1000:>+8.1f} {_median(group, 'x_error_m') * 1000:>+8.1f} "
                f"{_median(group, 'relative_amplitude'):>9.2f}"
            )


def plot_migration(case, target, sections, path=MIGRATION_FIGURE):
    """v x 0.8, true v, v x 1.2 side by side, in metres at 1:1, with the true circle."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fit = importlib.import_module("09a_hyperbola_fit")
    v_true = fit.velocity_from_eps(target["eps_r"])
    dt_ns = case["dt_s"] * 1e9
    n_traces = case["data"].shape[1]
    x_axis = case["first_x_m"] + np.arange(n_traces) * case["spacing_m"]
    half_width = max(1.0, 4 * target["radius_m"]) if case["dataset"] != "pipe_study" else 0.06
    depth_max = target["centre_depth_m"] + target["radius_m"] + (0.6 if case["dataset"] != "pipe_study" else 0.05)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True, sharey=True)
    for ax, scale in zip(axes, VELOCITY_SCALES):
        velocity = scale * v_true
        section = sections[(case_key(case), round(velocity, 9))]
        depth_bottom = 0.5 * velocity * section.shape[0] * dt_ns
        limit = float(np.percentile(np.abs(section), 99)) or 1.0
        ax.imshow(section, cmap="gray", vmin=-limit, vmax=limit, aspect="equal",
                  extent=[x_axis[0], x_axis[-1], depth_bottom, 0.0])
        ax.add_patch(Circle((target["x_m"], target["centre_depth_m"]), target["radius_m"], fill=False,
                            ec="#f47230", lw=1.8, label="true circle"))
        ax.set_xlim(target["x_m"] - half_width, target["x_m"] + half_width)
        ax.set_ylim(depth_max, 0.0)
        name = "true v" if scale == 1.0 else f"v x {scale:g}"
        ax.set_title(f"{name} ({velocity:.4f} m/ns)", fontsize=10)
        ax.set_xlabel("Distance [m]")
    axes[0].set_ylabel("Depth [m] (v t / 2 at each panel's v)")
    axes[1].legend(fontsize=8, loc="lower right", framealpha=0.9)
    fig.suptitle(
        f"Stolt migration, {case['dataset']} {case['case']} {target['name']}: "
        "too slow leaves the hyperbola open, too fast makes a smile",
        fontsize=10,
    )
    _save(fig, path, pdf=False)


def write_rows(rows, fields, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k, "")) for k in fields})
    print(f"wrote {_rel(path)} ({len(rows)} rows)")


# ---------------------------------------------------------------- gain comparison


def _top_band(case_scene):
    return max(case_scene["column"], key=lambda band: band["y1"])


def gain_variants(mods, case):
    """AGC (the 07a image) and two SEC versions of one field record.

    Each variant is (image, record on raw time, attenuation_db_m). SEC uses the
    velocity of the top soil band, and either the default attenuation or one
    from that band's conductivity and eps_r (02b attenuation_db_m_from_soil).
    """

    processing = importlib.import_module("02b_preprocessing")
    out = {"agc": (case["image"], case["unshifted"], np.nan)}
    band = _top_band(case["scene"])
    velocity = float(band["velocity_m_s"]) * 1e-9
    soil_db_m = processing.attenuation_db_m_from_soil(float(band["sigma_s_m"]) * 1e3, float(band["eps_r"]))
    for name, attenuation in (("sec_default", 2.0), ("sec_soil", soil_db_m)):
        processed, info = processing.run_chain(
            case["data"], case["dt_s"], case["frequency_hz"], gain_method="sec",
            velocity_m_ns=velocity, attenuation_db_m=attenuation,
        )
        out[name] = (_to_image(mods, processed), _unshift(processed, info["time_zero_picks"]), attenuation)
    return out


def _to_image(mods, processed):
    """07a scaling and resize: robust 8-bit, bilinear to 224 x 224."""

    from PIL import Image

    grey = mods["render"].robust_to_uint8(processed)
    image = Image.fromarray(grey, mode="L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def gain_images(mods, cases):
    """Extra detector inputs for --gain-compare, keyed 'dataset/case|variant'."""

    images, variants = {}, {}
    for case in cases:
        if case["dataset"] == "pipe_study":
            continue
        variants[case_key(case)] = gain_variants(mods, case)
        for name, (image, _record, _att) in variants[case_key(case)].items():
            images[f"{case_key(case)}|{name}"] = image
    return images, variants


def gain_comparison(mods, cases, variants, detections):
    """Recall, false boxes per scan and median top-depth error per gain."""

    rows = []
    field = [c for c in cases if c["dataset"] != "pipe_study"]
    for name in GAIN_VARIANTS:
        n_targets = n_matched = n_false = 0
        errors, attenuations = [], []
        for case in field:
            image, record, attenuation = variants[case_key(case)][name]
            attenuations.append(attenuation)
            found = detections.get(f"{case_key(case)}|{name}", {"boxes": [], "scores": []})
            boxes = yolo_boxes_to_record(case, found["boxes"])
            matched = match_boxes(case, boxes)
            n_targets += len(case["targets"])
            n_matched += len(matched)
            n_false += len(boxes) - len(matched)
            for t_index, b_index in matched.items():
                target = case["targets"][t_index]
                result = level_box(mods, case, target, boxes[b_index], record=record)
                if result["status"] != "too_few_picks":
                    errors.append(abs(result["top_depth_m"] - target["top_depth_m"]))
        rows.append(
            {
                "gain": name,
                "attenuation_db_m": "" if name == "agc" else (
                    "2.0" if name == "sec_default" else
                    f"from soil, median {np.nanmedian(attenuations):.3g}"
                ),
                "n_scans": len(field),
                "n_targets": n_targets,
                "recall": n_matched / max(n_targets, 1),
                "false_boxes_per_scan": n_false / max(len(field), 1),
                "median_abs_top_error_m": float(np.median(errors)) if errors else np.nan,
                "n_fits": len(errors),
            }
        )
    print("\nGain comparison on the field scenes (yolo level)")
    print(f"{'gain':<12} {'recall':>7} {'false/scan':>11} {'top |err| mm':>13} {'n fits':>7}")
    for row in rows:
        print(
            f"{row['gain']:<12} {row['recall']:>7.2f} {row['false_boxes_per_scan']:>11.2f} "
            f"{row['median_abs_top_error_m'] * 1000:>13.1f} {row['n_fits']:>7}"
        )
    return rows


GAIN_FIELDS = (
    "gain", "attenuation_db_m", "n_scans", "n_targets", "recall", "false_boxes_per_scan",
    "median_abs_top_error_m", "n_fits",
)


# ---------------------------------------------------------------- main


def resolve_outputs(args):
    """Fill in scene count, output paths and figures for a committed or --full run.

    Returns False when ``--full`` finds no full scenes: there is nothing to do.
    """

    if args.full:
        if args.max_scenes is None:
            args.max_scenes = FULL_MAX_SCENES
        defaults = (FULL_CSV, GAIN_FULL_CSV, MIGRATION_FULL_CSV, FULL_INPUTS, FULL_BOXES)
        args.no_figures = True
    else:
        if args.max_scenes not in (None, 0):
            raise SystemExit("--max-scenes needs --full: full-data results go only to the *_full.csv files")
        args.max_scenes = 0
        defaults = (DEFAULT_CSV, GAIN_CSV, MIGRATION_CSV, DEFAULT_INPUTS, DEFAULT_BOXES)
    args.out_csv = args.out_csv or defaults[0]
    args.gain_csv, args.migration_csv = defaults[1], defaults[2]
    args.inputs = args.inputs or defaults[3]
    args.boxes = args.boxes or defaults[4]
    if args.full and not _seed_dirs(args.scenes_dir, args.max_scenes):
        print(f"--full: no full scenes in {_rel(args.scenes_dir)}; nothing to do")
        return False
    return True


def run_images(args):
    if not resolve_outputs(args):
        return 0
    mods = _modules()
    cases = load_cases(mods, args.scenes_dir, args.max_scenes)
    extra = gain_images(mods, cases)[0] if args.gain_compare else None
    write_images(cases, args.inputs, extra)
    return 0


def _example(cases):
    """The committed sample scene's target, so figures match on every machine."""

    return next(
        ((c, t) for c in cases if c["case"] == "seed182" for t in c["targets"]),
        next(((c, t) for c in cases for t in c["targets"])),
    )


def run_validation(args):
    levels = [l.strip() for l in args.levels.split(",") if l.strip() and l.strip() != "none"]
    unknown = sorted(set(levels) - set(LEVELS))
    if unknown:
        raise SystemExit(f"unknown level(s): {', '.join(unknown)}")
    if not resolve_outputs(args):
        return 0
    print("full run: writing only the *_full.csv files" if args.full else "committed data only")
    mods = _modules()
    cases = load_cases(mods, args.scenes_dir, args.max_scenes)
    print(f"{len(cases)} records, {sum(len(c['targets']) for c in cases)} visible targets")

    detections, variants = None, None
    if "yolo" in levels or args.gain_compare:
        extra = None
        if args.gain_compare:
            extra, variants = gain_images(mods, cases)
        images = write_images(cases, args.inputs, extra)
        detections = yolo_detections(images, args.onnx, args.boxes)

    rows = validate(mods, cases, levels, detections)
    if levels:
        write_csv(rows, args.out_csv)
        summary(rows)

    if args.gain_compare:
        if detections is None:
            print(f"gain comparison: no detections; skipped ({_rel(args.gain_csv)} not written)")
        else:
            write_rows(gain_comparison(mods, cases, variants, detections), GAIN_FIELDS, args.gain_csv)

    if args.migration:
        migration_rows, sections = migration_check(cases)
        write_rows(migration_rows, MIGRATION_FIELDS, args.migration_csv)
        migration_summary(migration_rows)
        if not args.no_figures:
            case, target = _example(cases)
            plot_migration(case, target, sections)

    if not args.no_figures and rows:
        plot_errors(rows)
        example = _example(cases)
        result = level_box(mods, example[0], example[1], gt_box(*example))
        plot_example(mods, example[0], example[1], result)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=("run", "images", "detect"), default="run")
    parser.add_argument("--scenes-dir", type=Path, default=DEFAULT_SCENES)
    parser.add_argument(
        "--full", action="store_true",
        help="add the full scenes; writes only the *_full.csv files, no figures",
    )
    parser.add_argument(
        "--max-scenes", type=int, default=None,
        help=f"full scenes to read with --full (default {FULL_MAX_SCENES})",
    )
    parser.add_argument(
        "--levels", default=",".join(LEVELS), help="comma list of curve, gt_box, yolo; or none"
    )
    parser.add_argument("--migration", action="store_true", help="Stolt focus check at 0.8, 1.0, 1.2 v")
    parser.add_argument("--gain-compare", action="store_true", help="yolo level with AGC vs SEC gain")
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--inputs", type=Path, default=None, help="images for the detector")
    parser.add_argument("--boxes", type=Path, default=None, help="detector boxes (from `detect`)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "images":
        return run_images(args)
    if args.command == "detect":
        return run_detect(args) if resolve_outputs(args) else 0
    return run_validation(args)


if __name__ == "__main__":
    raise SystemExit(main())
