"""AGC against SEC on the same two simulated records, for the lesson learned.

Top row: the 1.5 GHz pipe of Figure 2 (``03a``, εr = 6). Bottom row: the
committed 400 MHz field scene ``data/sample/sim/field_400mhz_seed182.npz``
processed as the training crops (05a) up to the band-pass. Each row shows the
AGC result (what the detector was trained on), the SEC result (the default
gain in GPRadar-API and GPRadar-UI since 2.2.0 / 1.3.0) and the RMS amplitude
over all traces against time for the band-passed record, AGC and SEC, each
scaled to its own maximum.

SEC uses 2 dB/m and t_ref of one centre period; the velocity is c/sqrt(εr) of
the pipe soil, and that of the top soil band for the field scene (as in 09b).
On the field scene the ground-truth hyperbola of the target is drawn as a
dashed line. The detector itself is unchanged; this figure only shows how
different the two inputs look.

    MPLBACKEND=Agg python src/03c_plot_gain_comparison.py
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

plot03a = importlib.import_module("03a_plot_preprocessing")
render = importlib.import_module("05a_render_synthetic")
processing = importlib.import_module("02b_preprocessing")

FIELD_SCENE = ROOT / "data" / "sample" / "sim" / "field_400mhz_seed182.npz"
FIGURE = ROOT / "figures" / "gain_agc_vs_sec.png"
ATTENUATION_DB_M = 2.0


def _rms_curve(data):
    """RMS over traces at each time sample, scaled to a maximum of 1."""

    rms = np.sqrt(np.mean(np.asarray(data, dtype=float) ** 2, axis=1))
    peak = rms.max()
    return rms / peak if peak > 0 else rms


def pipe_row():
    """Band-passed, AGC and SEC versions of the 03a pipe record."""

    scan = plot03a._load("sim")
    center_hz = plot03a._center_hz(scan)
    velocity = plot03a.sim_velocity_m_ns()
    agc_panels, _c, filtered, _band, _win = plot03a._process(scan, center_hz, False, gain="agc")
    sec_panels, *_rest = plot03a._process(
        scan, center_hz, False, gain="sec", velocity_m_ns=velocity, attenuation_db_m=ATTENUATION_DB_M
    )
    time_ns = np.arange(scan.data.shape[0]) * scan.dt * 1e9
    position = scan.positions[:, 0]
    return {
        "label": "1.5 GHz pipe (Figure 2)",
        "filtered": filtered,
        "agc": agc_panels[-1][0],
        "sec": sec_panels[-1][0],
        "time_ns": time_ns,
        "extent": [position[0], position[-1], time_ns[-1], time_ns[0]],
        "velocity": velocity,
        "cmap": "seismic",
        "curves": [],
    }


def field_row(path=FIELD_SCENE):
    """AGC and SEC versions of the committed field scene, with its target curve."""

    bundle = np.load(path, allow_pickle=False)
    data = np.asarray(bundle["data"], dtype=float)
    dt = float(bundle["dt"])
    scene = json.loads(str(bundle["scene_json"]))
    frequency = float(scene["frequency_hz"])
    velocity = render.scene_sec_velocity_m_ns(scene)
    agc, picks, _w = render.process_scene_array(data, dt, frequency, gain="agc")
    sec, _p, _w = render.process_scene_array(
        data, dt, frequency, gain="sec", velocity_m_ns=velocity, attenuation_db_m=ATTENUATION_DB_M
    )
    # The band-passed record, before any gain: the AGC chain without its last step.
    shifted, _ = processing.time_zero(data, dt)
    windows = render.processing_windows(frequency)
    cleaned = processing.remove_background(processing.dewow(shifted, dt, windows["dewow_ns"]))
    low, high = processing.default_band(frequency, 0.5 / dt)
    filtered = processing.bandpass(cleaned, dt, low, high)

    midpoints = render.midpoints_for_scene(scene)
    curves = []
    for target in scene["ground_truth"]["targets"]:
        if not target.get("visible", False):
            continue
        x_m, t_s = render.shifted_hyperbola(
            target["hyperbola_x_m"], target["hyperbola_t_s"], target["x"],
            midpoints, dt, picks, scene["time_window_s"],
        )
        curves.append((np.asarray(x_m), np.asarray(t_s) * 1e9, f"{target['name']} ({target['type']})"))
    time_ns = np.arange(data.shape[0]) * dt * 1e9
    return {
        "label": f"400 MHz field scene, seed {scene['seed']}",
        "filtered": filtered,
        "agc": agc,
        "sec": sec,
        "time_ns": time_ns,
        "extent": [midpoints[0], midpoints[-1], time_ns[-1], time_ns[0]],
        "velocity": velocity,
        "cmap": "gray",
        "curves": curves,
    }


def _image(ax, data, row, title):
    limit = float(np.percentile(np.abs(data), 99)) or 1.0
    ax.imshow(data, extent=row["extent"], aspect="auto", cmap=row["cmap"],
              vmin=-limit, vmax=limit, interpolation="nearest")
    for x_m, t_ns, _name in row["curves"]:
        ax.plot(x_m, t_ns, color="#33ff66", lw=1.0, ls="--")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Trace position [m]")
    ax.set_ylabel("Two-way time [ns]")


def plot(rows, figure_path=FIGURE):
    fig, axes = plt.subplots(len(rows), 3, figsize=(13, 4.2 * len(rows)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for ax_row, row in zip(axes, rows):
        _image(ax_row[0], row["agc"], row, f"{row['label']}: AGC (training gain)")
        _image(
            ax_row[1], row["sec"], row,
            f"SEC ({ATTENUATION_DB_M:g} dB/m, v = {row['velocity']:.3f} m/ns)",
        )
        ax = ax_row[2]
        for key, label, style in (
            ("filtered", "Band-pass, no gain", dict(color="0.55", lw=1.2)),
            ("agc", "AGC", dict(color="#d62728", lw=1.4)),
            ("sec", "SEC", dict(color="#1f77b4", lw=1.4)),
        ):
            ax.plot(_rms_curve(row[key]), row["time_ns"], label=label, **style)
        ax.set_ylim(row["time_ns"][-1], row["time_ns"][0])
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("RMS over traces (each / its max)")
        ax.set_ylabel("Two-way time [ns]")
        ax.set_title("Amplitude against time", fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(
        "AGC, used for the training images, against SEC, the default gain in the web app",
        fontsize=12,
    )
    figure_path = Path(figure_path)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=130)
    plt.close(fig)
    print(f"wrote {figure_path}")


def late_to_early_ratio(data, time_ns, split_ns):
    """RMS after ``split_ns`` divided by RMS before it (a single number per gain)."""

    data = np.asarray(data, dtype=float)
    late = time_ns >= split_ns
    early = ~late
    return float(np.sqrt(np.mean(data[late] ** 2)) / np.sqrt(np.mean(data[early] ** 2)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=FIGURE)
    args = parser.parse_args(argv)
    rows = [pipe_row(), field_row()]
    plot(rows, args.out)
    for row in rows:
        split = 0.5 * row["time_ns"][-1]
        ratios = {k: late_to_early_ratio(row[k], row["time_ns"], split) for k in ("filtered", "agc", "sec")}
        print(
            f"{row['label']}: late/early RMS (split {split:.3g} ns) "
            + ", ".join(f"{k} {v:.3f}" for k, v in ratios.items())
        )


if __name__ == "__main__":
    main()
