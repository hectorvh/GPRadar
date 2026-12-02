"""Place fitted circles on a map and join them into pipes across lines.

A radargram gives position along its line and depth. A plan (x-y) map needs
where every trace was: either GNSS per trace (a TraceCoordinates-style file,
projected to UTM metres with pyproj) or a grid of straight parallel lines.
Each circle from 09a is put at its x0 along its line. Circles on neighbouring
lines are then joined into linear features (pipes) when they are close, at a
similar depth, and the link runs at the crossing angle the hyperbolas imply.
The rest stay point features (boulders, voids).

Crossing angle: a line that crosses a pipe at theta (not 90 degrees) sees a
hyperbola stretched by 1 / sin(theta), and a free-velocity fit returns
v / sin(theta). With the soil velocity known, sin(theta) = v / v_fitted.

    python src/10a_plan_view.py            # synthetic demo (always runs)
    python src/10a_plan_view.py --usgs     # also the USGS lines in data/raw/

Outputs: results/plan_view_points.csv, results/plan_view_features.geojson,
figures/plan_view.png (the --usgs run writes *_usgs* versions beside them).
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

USGS_DIR = ROOT / "data" / "raw" / "usgs_forsythe"
TRACE_COORDINATES = USGS_DIR / "TraceCoordinates.txt"
POINTS_CSV = ROOT / "results" / "plan_view_points.csv"
FEATURES_GEOJSON = ROOT / "results" / "plan_view_features.geojson"
FIGURE = ROOT / "figures" / "plan_view.png"
DEMO_CIRCLES = ROOT / "results" / "plan_view_demo_circles.csv"

DEFAULT_MAX_DZ_M = 0.3
DEFAULT_MAX_ANGLE_DEG = 25.0
GNSS_MAX_LINK_M = 3.0
PARALLEL_DEG = 10.0
PARALLEL_DISTANCE_M = 10.0
# Fits whose status is one of these give no crossing angle.
FAILED_STATUS = ("too_few_picks", "poor_fit", "missed")

POINT_FIELDS = (
    "line", "x0_m", "easting_m", "northing_m", "top_depth_m", "centre_depth_m", "radius_m",
    "theta_deg", "theta_flag", "status", "feature_id",
)


# ---------------------------------------------------------------- geometry


def utm_epsg(longitude_deg, latitude_deg):
    """EPSG code of the WGS 84 UTM zone for a longitude (north 326xx, south 327xx)."""

    zone = int(math.floor((float(longitude_deg) + 180.0) / 6.0)) % 60 + 1
    return (32600 if latitude_deg >= 0 else 32700) + zone


def project_lonlat(longitude_deg, latitude_deg, epsg=None):
    """Longitudes and latitudes to UTM easting and northing in metres.

    The zone comes from the median longitude unless ``epsg`` is given.
    Returns (easting_m, northing_m, epsg).
    """

    from pyproj import Transformer

    lon = np.asarray(longitude_deg, dtype=float)
    lat = np.asarray(latitude_deg, dtype=float)
    if epsg is None:
        epsg = utm_epsg(np.median(lon), np.median(lat))
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    easting, northing = transformer.transform(lon, lat)
    return np.asarray(easting), np.asarray(northing), int(epsg)


def read_trace_coordinates(path=TRACE_COORDINATES):
    """{line: (trace numbers, latitudes, longitudes)} from a TraceCoordinates file.

    Tab-separated: Line, Trace, N.Latitude, W.Longitude. West longitudes are
    stored as negative numbers, so they are used as they are. Trace numbers
    are 1-based, as in the instrument record.
    """

    rows = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            line = row["Line"].strip()
            rows.setdefault(line, []).append(
                (int(row["Trace"]), float(row["N.Latitude"]), float(row["W.Longitude"]))
            )
    out = {}
    for line, values in rows.items():
        values.sort()
        traces, lats, lons = (np.array(column) for column in zip(*values))
        out[line] = (traces, lats, lons)
    return out


def gnss_lines(path=TRACE_COORDINATES, n_traces=None, trace_spacing_m=None, lines=None):
    """Line geometry from per-trace GNSS: projected metres for every trace.

    Positions between fixes are interpolated linearly by trace number and
    held at the first or last fix outside them. One UTM zone (from the median
    longitude of all fixes) is used for every line, so lines share a frame.
    ``n_traces`` and ``trace_spacing_m`` are dicts per line (from the radar
    header); without them the last fix sets the count and the spacing is the
    median distance between fixes per trace step.
    """

    fixes = read_trace_coordinates(path)
    if lines is not None:
        fixes = {name: fixes[name] for name in lines if name in fixes}
    if not fixes:
        raise ValueError("no matching lines in the coordinate file")
    all_lon = np.concatenate([lon for _t, _lat, lon in fixes.values()])
    all_lat = np.concatenate([lat for _t, lat, _lon in fixes.values()])
    epsg = utm_epsg(np.median(all_lon), np.median(all_lat))
    out = {}
    for name, (traces, lats, lons) in fixes.items():
        easting, northing, _ = project_lonlat(lons, lats, epsg)
        count = (n_traces or {}).get(name) or int(traces.max())
        index = np.arange(count, dtype=float)
        fix_index = traces - 1.0
        spacing = (trace_spacing_m or {}).get(name)
        if spacing is None:
            steps = np.diff(fix_index)
            moves = np.hypot(np.diff(easting), np.diff(northing))
            good = steps > 0
            spacing = float(np.median(moves[good] / steps[good])) if np.any(good) else 1.0
        out[name] = {
            "name": name,
            "easting_m": np.interp(index, fix_index, easting),
            "northing_m": np.interp(index, fix_index, northing),
            "trace_spacing_m": float(spacing),
            "crs": f"EPSG:{epsg}",
            "source": "gnss",
        }
    return out


def read_grid(path):
    """Straight lines from a YAML or CSV file.

    Fields per line: name, start_easting_m and start_northing_m (or start_x_m
    and start_y_m for a local frame), azimuth_deg (clockwise from north, or
    from +y in a local frame), trace_spacing_m, and n_traces or length_m.
    Optional crs (default "local").
    """

    path = Path(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        rows = payload["lines"] if isinstance(payload, dict) else payload
    else:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    return grid_lines(rows)


def grid_lines(rows):
    """Line geometry for straight lines given as dicts (see read_grid)."""

    out = {}
    for row in rows:
        start_e = float(row.get("start_easting_m", row.get("start_x_m")))
        start_n = float(row.get("start_northing_m", row.get("start_y_m")))
        azimuth = math.radians(float(row["azimuth_deg"]))
        spacing = float(row["trace_spacing_m"])
        if row.get("n_traces") not in (None, ""):
            count = int(row["n_traces"])
        else:
            count = int(round(float(row["length_m"]) / spacing)) + 1
        along = np.arange(count) * spacing
        out[str(row["name"])] = {
            "name": str(row["name"]),
            "easting_m": start_e + along * math.sin(azimuth),
            "northing_m": start_n + along * math.cos(azimuth),
            "trace_spacing_m": spacing,
            "crs": str(row.get("crs") or "local"),
            "source": "grid",
        }
    return out


def line_direction(line):
    """Unit vector (east, north) of a line's main direction (PCA of its traces)."""

    points = np.column_stack([line["easting_m"], line["northing_m"]])
    centred = points - points.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
    direction = vt[0]
    if np.dot(direction, points[-1] - points[0]) < 0:
        direction = -direction
    return direction


def place(line, x0_m):
    """Easting and northing of a position x0_m along a line (from its first trace)."""

    index = np.arange(len(line["easting_m"]), dtype=float) * line["trace_spacing_m"]
    return (
        float(np.interp(x0_m, index, line["easting_m"])),
        float(np.interp(x0_m, index, line["northing_m"])),
    )


def median_line_spacing(lines):
    """Median distance between neighbouring parallel lines (for the link default)."""

    names = list(lines)
    if len(names) < 2:
        return np.nan
    direction = line_direction(lines[names[0]])
    normal = np.array([-direction[1], direction[0]])
    offsets = sorted(
        float(np.dot([np.mean(lines[n]["easting_m"]), np.mean(lines[n]["northing_m"])], normal))
        for n in names
    )
    gaps = np.diff(offsets)
    gaps = gaps[gaps > 1e-6]
    return float(np.median(gaps)) if gaps.size else np.nan


def parallel_pairs(lines, max_angle_deg=PARALLEL_DEG, max_distance_m=PARALLEL_DISTANCE_M):
    """Pairs of lines within max_angle_deg of parallel and max_distance_m apart.

    Distance is the smallest trace-to-trace distance between the two lines.
    Returns (name_a, name_b, angle_deg, distance_m) for every pair, and the
    subset that passes.
    """

    names = sorted(lines)
    rows, close = [], []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            da, db = line_direction(lines[a]), line_direction(lines[b])
            angle = math.degrees(math.acos(min(abs(float(np.dot(da, db))), 1.0)))
            pa = np.column_stack([lines[a]["easting_m"], lines[a]["northing_m"]])[::10]
            pb = np.column_stack([lines[b]["easting_m"], lines[b]["northing_m"]])[::10]
            distance = float(np.min(np.hypot(*(pa[:, None, :] - pb[None, :, :]).transpose(2, 0, 1))))
            rows.append((a, b, angle, distance))
            if angle <= max_angle_deg and distance <= max_distance_m:
                close.append((a, b, angle, distance))
    return rows, close


# ---------------------------------------------------------------- circles


def read_circles(paths, line=None):
    """Circle rows from one CSV with a 'line' column, or one CSV per line.

    Needs x0_m, top_depth_m, centre_depth_m, radius_m, status,
    fitted_velocity_m_ns and velocity_m_ns. A file without a 'line' column
    takes the line from ``line`` or from the file name (its stem).
    """

    out = []
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        path = Path(path)
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                circle = {"line": row.get("line") or line or path.stem, "status": row.get("status", "ok")}
                for key in ("x0_m", "top_depth_m", "centre_depth_m", "radius_m",
                            "fitted_velocity_m_ns", "velocity_m_ns"):
                    value = row.get(key, "")
                    circle[key] = float(value) if value not in ("", None) else np.nan
                out.append(circle)
    return out


def crossing_angle_deg(velocity_m_ns, fitted_velocity_m_ns, status="ok"):
    """theta = asin(clip(v / v_fitted, 0, 1)) in degrees, and a flag.

    The flag is "ok", "free_fit_failed" (no fitted velocity, or the circle
    fit itself failed), or "clipped" when v / v_fitted > 1: a hyperbola
    narrower than the soil velocity allows, read as a square crossing (90).
    """

    if status in FAILED_STATUS or not np.isfinite(fitted_velocity_m_ns) or fitted_velocity_m_ns <= 0:
        return np.nan, "free_fit_failed"
    ratio = float(velocity_m_ns) / float(fitted_velocity_m_ns)
    flag = "clipped" if ratio > 1.0 else "ok"
    return math.degrees(math.asin(min(max(ratio, 0.0), 1.0))), flag


def place_circles(circles, lines):
    """Easting, northing and crossing angle for every circle on a known line."""

    placed = []
    for circle in circles:
        if circle["line"] not in lines or not np.isfinite(circle["x0_m"]):
            continue
        easting, northing = place(lines[circle["line"]], circle["x0_m"])
        theta, flag = crossing_angle_deg(
            circle["velocity_m_ns"], circle["fitted_velocity_m_ns"], circle["status"]
        )
        placed.append(dict(circle, easting_m=easting, northing_m=northing, theta_deg=theta, theta_flag=flag))
    return placed


# ---------------------------------------------------------------- linking


def link_features(points, lines, max_link_m, max_dz_m=DEFAULT_MAX_DZ_M, max_angle_deg=DEFAULT_MAX_ANGLE_DEG):
    """Greedily join circles on different lines into linear features.

    Candidate links join two circles on different lines that are less than
    max_link_m apart in plan and max_dz_m apart in top depth. The link
    direction must cross each line at the angle its circle's hyperbola
    implies, within max_angle_deg (skipped for a circle without an angle).
    Links are taken shortest first; a circle takes at most two links (a
    feature is a chain, not a tree), no feature may hold two circles from one
    line, and no link closes a loop. Writes feature_id into each point
    (0, 1, ...) and returns the features: lists of point indices, chains in
    order along the feature, single points last.
    """

    n = len(points)
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = points[i], points[j]
            if a["line"] == b["line"]:
                continue
            gap = math.hypot(b["easting_m"] - a["easting_m"], b["northing_m"] - a["northing_m"])
            if gap >= max_link_m or abs(b["top_depth_m"] - a["top_depth_m"]) >= max_dz_m or gap == 0:
                continue
            link = np.array([b["easting_m"] - a["easting_m"], b["northing_m"] - a["northing_m"]]) / gap
            ok = True
            for point in (a, b):
                if not np.isfinite(point["theta_deg"]):
                    continue
                along = line_direction(lines[point["line"]])
                crossing = math.degrees(math.acos(min(abs(float(np.dot(link, along))), 1.0)))
                if abs(crossing - point["theta_deg"]) > max_angle_deg:
                    ok = False
            if ok:
                candidates.append((gap, i, j))

    parent = list(range(n))
    members = {i: {points[i]["line"]} for i in range(n)}
    degree = [0] * n
    edges = {i: [] for i in range(n)}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _gap, i, j in sorted(candidates):
        ri, rj = root(i), root(j)
        if ri == rj or degree[i] >= 2 or degree[j] >= 2 or members[ri] & members[rj]:
            continue
        parent[rj] = ri
        members[ri] |= members.pop(rj)
        degree[i] += 1
        degree[j] += 1
        edges[i].append(j)
        edges[j].append(i)

    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    chains = []
    for group in groups.values():
        if len(group) == 1:
            chains.append(group)
            continue
        start = next((i for i in group if len(edges[i]) == 1), group[0])
        order, previous, current = [start], None, start
        while True:
            following = [k for k in edges[current] if k != previous]
            if not following:
                break
            previous, current = current, following[0]
            order.append(current)
        chains.append(order)
    chains.sort(key=lambda chain: (len(chain) == 1, min(chain)))
    for feature_id, chain in enumerate(chains):
        for index in chain:
            points[index]["feature_id"] = feature_id
    return chains


def feature_azimuth_deg(points, chain):
    """Azimuth (0-180, clockwise from north) of a chain's best-fit line."""

    xy = np.array([[points[i]["easting_m"], points[i]["northing_m"]] for i in chain])
    _u, _s, vt = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)
    east, north = vt[0]
    return math.degrees(math.atan2(east, north)) % 180.0


# ---------------------------------------------------------------- outputs


def write_points(points, path=POINTS_CSV):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=POINT_FIELDS)
        writer.writeheader()
        for point in points:
            writer.writerow({k: _fmt(point.get(k, "")) for k in POINT_FIELDS})
    print(f"wrote {_rel(path)} ({len(points)} circles)")


def write_geojson(points, chains, crs, path=FEATURES_GEOJSON):
    """LineStrings for linked features, Points for the rest, in projected metres.

    Coordinates stay in the projected frame (UTM metres, or the local grid),
    so the file carries the legacy GeoJSON "crs" member naming it. RFC 7946
    readers assume longitude/latitude; tell them the CRS when loading.
    """

    features = []
    for feature_id, chain in enumerate(chains):
        coords = [[round(points[i]["easting_m"], 3), round(points[i]["northing_m"], 3)] for i in chain]
        properties = {
            "feature_id": feature_id,
            "kind": "linear" if len(chain) > 1 else "point",
            "mean_top_depth_m": round(float(np.mean([points[i]["top_depth_m"] for i in chain])), 4),
            "n_lines": len({points[i]["line"] for i in chain}),
            "lines": sorted({points[i]["line"] for i in chain}),
        }
        if len(chain) > 1:
            properties["azimuth_deg"] = round(feature_azimuth_deg(points, chain), 2)
            geometry = {"type": "LineString", "coordinates": coords}
        else:
            geometry = {"type": "Point", "coordinates": coords[0]}
        features.append({"type": "Feature", "properties": properties, "geometry": geometry})
    crs_name = f"urn:ogc:def:crs:{crs.replace(':', '::')}" if crs.startswith("EPSG:") else crs
    payload = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": crs_name}},
        "note": f"Coordinates are projected metres in {crs}, not longitude/latitude.",
        "features": features,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {_rel(path)} ({sum(len(c) > 1 for c in chains)} linear, "
          f"{sum(len(c) == 1 for c in chains)} point features; {crs})")


def plot_plan(points, chains, lines, path=FIGURE, title="Plan view"):
    """Lines in grey, circles coloured by top depth, linked features as lines."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    for line in lines.values():
        ax.plot(line["easting_m"], line["northing_m"], color="#b8b8b8", lw=1.2, zorder=1)
        ax.annotate(line["name"], (line["easting_m"][0], line["northing_m"][0]), fontsize=7,
                    color="#6b6b6b", xytext=(-4, 0), textcoords="offset points", ha="right", va="center")
    for chain in chains:
        if len(chain) > 1:
            ax.plot([points[i]["easting_m"] for i in chain], [points[i]["northing_m"] for i in chain],
                    color="#1b1b1b", lw=2, zorder=2)
    if points:
        depths = np.array([p["top_depth_m"] for p in points])
        linked = np.array([any(i in c and len(c) > 1 for c in chains) for i in range(len(points))])
        scatter = None
        for mask, marker, label in ((linked, "o", "on a linear feature"), (~linked, "D", "point feature")):
            if not np.any(mask):
                continue
            scatter = ax.scatter(
                np.array([p["easting_m"] for p in points])[mask],
                np.array([p["northing_m"] for p in points])[mask],
                c=depths[mask], cmap="Blues", vmin=0.0, vmax=max(float(depths.max()), 0.1),
                s=70, marker=marker, edgecolor="#1b1b1b", linewidth=0.6, zorder=3, label=label,
            )
        colour_bar = fig.colorbar(scatter, ax=ax, shrink=0.8)
        colour_bar.set_label("Top depth [m]")
        colour_bar.ax.invert_yaxis()
        ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.set_aspect("equal")
    _scale_bar(ax)
    crs = next(iter(lines.values()))["crs"] if lines else "local"
    ax.set_xlabel(f"Easting [m] ({crs})")
    ax.set_ylabel(f"Northing [m] ({crs})")
    ax.set_title(title, fontsize=10)
    ax.ticklabel_format(useOffset=False, style="plain")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"wrote {_rel(path)}")


def _scale_bar(ax):
    """A round-length metre bar in the lower left corner."""

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    # Room under the lowest line, so the bar does not sit on a line.
    y0 -= 0.1 * (y1 - y0)
    ax.set_ylim(y0, y1)
    target = 0.2 * (x1 - x0)
    length = 10 ** math.floor(math.log10(target))
    for step in (5, 2, 1):
        if step * length <= target:
            length *= step
            break
    left, bottom = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([left, left + length], [bottom, bottom], color="#1b1b1b", lw=3, solid_capstyle="butt")
    ax.text(left + length / 2, bottom + 0.015 * (y1 - y0), f"{length:g} m", ha="center", va="bottom", fontsize=8)


def _fmt(value):
    if isinstance(value, float):
        return "" if not np.isfinite(value) else f"{value:.6g}"
    return value


def _rel(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def build_plan_view(circles, lines, max_link_m=None, max_dz_m=DEFAULT_MAX_DZ_M,
                    max_angle_deg=DEFAULT_MAX_ANGLE_DEG):
    """Place, angle and link circles. Returns (points, chains, max_link_m used)."""

    if max_link_m is None:
        spacing = median_line_spacing(lines)
        gnss = any(line["source"] == "gnss" for line in lines.values())
        max_link_m = GNSS_MAX_LINK_M if gnss or not np.isfinite(spacing) else 2.0 * spacing
    points = place_circles(circles, lines)
    chains = link_features(points, lines, max_link_m, max_dz_m, max_angle_deg)
    return points, chains, max_link_m


# ---------------------------------------------------------------- synthetic demo

DEMO = {
    "n_lines": 6,
    "line_spacing_m": 1.0,
    "line_length_m": 8.0,
    "trace_spacing_m": 0.05,
    "eps_r": 9.0,
    "pipe_point_m": (4.0, 2.5),  # (east, north) the pipe passes through
    "pipe_angle_deg": 60.0,  # between the pipe and the lines
    "pipe_top_depth_m": 0.8,
    "pipe_radius_m": 0.05,
    "boulder_m": (1.2, 3.0),
    "boulder_top_depth_m": 0.5,
    "boulder_radius_m": 0.1,
    "noise_ns": 0.05,
    "flank_ns": 10.0,
    "seed": 0,
}


def demo_lines(demo=DEMO):
    """Six east-running lines, 1 m apart, in a local metre frame."""

    rows = [
        {
            "name": f"L{k + 1}",
            "start_x_m": 0.0,
            "start_y_m": k * demo["line_spacing_m"],
            "azimuth_deg": 90.0,
            "trace_spacing_m": demo["trace_spacing_m"],
            "length_m": demo["line_length_m"],
            "crs": "local",
        }
        for k in range(demo["n_lines"])
    ]
    return grid_lines(rows)


def demo_targets(demo=DEMO):
    """Per line: the targets it crosses, as (x_cross_m, top_m, radius_m, sin_theta, kind)."""

    angle = math.radians(demo["pipe_angle_deg"])
    pe, pn = demo["pipe_point_m"]
    out = {}
    for k in range(demo["n_lines"]):
        north = k * demo["line_spacing_m"]
        crossings = [(pe + (north - pn) / math.tan(angle), demo["pipe_top_depth_m"],
                      demo["pipe_radius_m"], math.sin(angle), "pipe")]
        if abs(north - demo["boulder_m"][1]) < 1e-9:
            crossings.append((demo["boulder_m"][0], demo["boulder_top_depth_m"],
                              demo["boulder_radius_m"], 1.0, "boulder"))
        out[f"L{k + 1}"] = [c for c in crossings if 0.0 <= c[0] <= demo["line_length_m"]]
    return out


def fit_line_target(fit, x_m, twt_ns, velocity_m_ns, offset_m=0.0, frequency_mhz=None):
    """Circle and crossing angle from the picks of one hyperbola.

    1. Point-target free fit (R = 0): fitted_velocity_m_ns = v / sin(theta)
       for a pipe crossed at theta. With R held at a fitted circle radius
       instead, the radius would already have soaked up the stretching.
    2. Circle fit at the known velocity in the across-pipe coordinate
       x0 + (x - x0) sin(theta), where the hyperbola has its true shape; x0
       is mapped back to along-line metres. With sin(theta) = 1 this is the
       ordinary circle fit.
    """

    cross = fit.fit_velocity(x_m, twt_ns, 0.0, offset_m)
    sine = min(velocity_m_ns / cross["fitted_velocity_m_ns"], 1.0) if np.isfinite(
        cross["fitted_velocity_m_ns"]) else 1.0
    x0_guess = cross["x0_m"] if np.isfinite(cross["x0_m"]) else float(np.median(x_m))
    across = x0_guess + (np.asarray(x_m) - x0_guess) * sine
    circle = fit.fit_circle(across, twt_ns, velocity_m_ns, offset_m, x0_guess=x0_guess,
                            frequency_mhz=frequency_mhz)
    if np.isfinite(circle["x0_m"]):
        circle["x0_m"] = x0_guess + (circle["x0_m"] - x0_guess) / sine
    circle["fitted_velocity_m_ns"] = cross["fitted_velocity_m_ns"]
    return circle


def run_demo(demo=DEMO, circles_path=DEMO_CIRCLES):
    """Analytic picks on six lines, 09a fits, circles CSV, plan view."""

    fit = importlib.import_module("09a_hyperbola_fit")
    rng = np.random.default_rng(demo["seed"])
    velocity = fit.velocity_from_eps(demo["eps_r"])
    lines = demo_lines(demo)
    rows = []
    for name, targets in demo_targets(demo).items():
        x_line = np.arange(len(lines[name]["easting_m"])) * demo["trace_spacing_m"]
        for x_cross, top, radius, sine, kind in targets:
            centre = top + radius
            # The line sees the pipe through the along-line distance times sin(theta).
            t = fit.model_twt_ns(x_cross + (x_line - x_cross) * sine, x_cross, centre, radius, velocity)
            keep = t <= t.min() + demo["flank_ns"]
            t_noisy = t[keep] + rng.normal(0.0, demo["noise_ns"], int(keep.sum()))
            result = fit_line_target(fit, x_line[keep], t_noisy, velocity)
            rows.append(
                {
                    "line": name, "kind": kind, "x0_m": result["x0_m"], "top_depth_m": result["top_depth_m"],
                    "centre_depth_m": result["centre_depth_m"], "radius_m": result["radius_m"],
                    "status": result["status"], "fitted_velocity_m_ns": result["fitted_velocity_m_ns"],
                    "velocity_m_ns": velocity,
                }
            )
    fields = ("line", "kind", "x0_m", "top_depth_m", "centre_depth_m", "radius_m", "status",
              "fitted_velocity_m_ns", "velocity_m_ns")
    circles_path = Path(circles_path)
    circles_path.parent.mkdir(parents=True, exist_ok=True)
    with circles_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row[k]) for k in fields})
    print(f"wrote {_rel(circles_path)} ({len(rows)} circles from 09a fits)")
    return read_circles(circles_path), lines


def demo_report(points, chains, demo=DEMO):
    """Print the recovered pipe orientation and depth against the truth."""

    linear = [c for c in chains if len(c) > 1]
    true_azimuth = (90.0 - demo["pipe_angle_deg"]) % 180.0
    print(f"\nsynthetic demo: {len(linear)} linear and {len(chains) - len(linear)} point feature(s)")
    for chain in linear:
        azimuth = feature_azimuth_deg(points, chain)
        depth = float(np.mean([points[i]["top_depth_m"] for i in chain]))
        thetas = [points[i]["theta_deg"] for i in chain]
        print(f"  pipe: {len(chain)} lines, azimuth {azimuth:.1f} deg (true {true_azimuth:.1f}), "
              f"top {depth:.3f} m (true {demo['pipe_top_depth_m']}), crossing angle from the fits "
              f"{np.nanmedian(thetas):.1f} deg (true {demo['pipe_angle_deg']:g})")
    for chain in chains:
        if len(chain) == 1:
            p = points[chain[0]]
            print(f"  point: line {p['line']} at ({p['easting_m']:.2f}, {p['northing_m']:.2f}) m, "
                  f"top {p['top_depth_m']:.3f} m, theta {p['theta_deg']:.1f} deg ({p['theta_flag']})")


# ---------------------------------------------------------------- USGS


def usgs_present_lines(folder=USGS_DIR):
    """Lines whose radar data (.rd3 + .rad) is in data/raw/usgs_forsythe/."""

    return sorted(p.stem for p in Path(folder).glob("*.rd3") if p.with_suffix(".rad").is_file())


def run_usgs(args):
    """Detect and fit on every USGS line present, place with TraceCoordinates.

    Needs the ONNX detector and onnxruntime; without them the geometry and the
    parallel-line check still run. eps_r is not known on these lines, so
    ``--usgs-eps-r`` is assumed (the free-velocity fit is the cross-check).
    The detector was trained at 400 MHz; on these 80 MHz lines its boxes are
    weaker.
    """

    present = usgs_present_lines()
    coordinates = read_trace_coordinates()
    print(f"\nUSGS lines with radar data in {_rel(USGS_DIR)}: {', '.join(present) or 'none'}")
    print(f"lines in {TRACE_COORDINATES.name}: {', '.join(sorted(coordinates))}")
    placeable = [name for name in present if name in coordinates]
    if not placeable:
        print("no present line has coordinates; nothing to place")
        return 0

    mala = importlib.import_module("02d_mala_reader")
    scans = {name: mala.load_mala(USGS_DIR / f"{name}.rd3") for name in placeable}
    lines = gnss_lines(
        lines=placeable,
        n_traces={n: s.data.shape[1] for n, s in scans.items()},
        trace_spacing_m={n: s.trace_spacing for n, s in scans.items()},
    )
    pairs, close = parallel_pairs(lines)
    if not pairs:
        print("only one line is present: no neighbouring line, so linking is not meaningful")
    for a, b, angle, distance in pairs:
        print(f"  {a} / {b}: {angle:.1f} deg apart, closest {distance:.1f} m")
    if pairs and not close:
        print(f"no pair is within {PARALLEL_DEG:g} deg of parallel and {PARALLEL_DISTANCE_M:g} m apart: "
              "linking is not meaningful")

    circles = usgs_circles(scans, args)
    points, chains, max_link = build_plan_view(circles, lines, args.max_link_m, args.max_dz_m, args.max_angle_deg)
    suffix = "_usgs"
    write_points(points, POINTS_CSV.with_name(f"plan_view{suffix}_points.csv"))
    write_geojson(points, chains, next(iter(lines.values()))["crs"],
                  FEATURES_GEOJSON.with_name(f"plan_view{suffix}_features.geojson"))
    plot_plan(points, chains, lines, FIGURE.with_name(f"plan_view{suffix}.png"),
              title=f"USGS Forsythe lines present ({len(points)} circles, link < {max_link:g} m)")
    return 0


def usgs_circles(scans, args, window_traces=300):
    """ONNX boxes on 300-trace windows (half overlap), then 09a fits.

    Each window goes through the web chain (02b run_chain, AGC) and the 07a
    image scaling. Boxes from overlapping windows are merged by NMS.
    """

    onnx = Path(args.onnx)
    try:
        import cv2  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        print("detection: onnxruntime/OpenCV are not in this environment; no circles (geometry only)")
        return []
    if not onnx.is_file():
        print(f"detection: {_rel(onnx)} not found; no circles (geometry only)")
        return []
    from PIL import Image

    processing = importlib.import_module("02b_preprocessing")
    render = importlib.import_module("05a_render_synthetic")
    onnx_mod = importlib.import_module("06f_export_onnx")
    fit = importlib.import_module("09a_hyperbola_fit")
    session = onnx_mod.open_session(onnx)
    circles = []
    for name, scan in scans.items():
        frequency = scan.frequency or 80e6
        dt_ns = scan.dt * 1e9
        raw = np.asarray(scan.data, dtype=float)
        processed, info = processing.run_chain(raw, scan.dt, frequency)
        record = np.zeros_like(processed)
        for j, pick in enumerate(info["time_zero_picks"]):
            record[pick:, j] = processed[: processed.shape[0] - pick, j]
        offset = 0.48
        t_ref = fit.time_reference_ns(raw, dt_ns, offset, "raw")
        boxes, scores = [], []
        n_traces = raw.shape[1]
        starts = range(0, max(n_traces - window_traces, 0) + 1, window_traces // 2)
        for start in starts:
            window = processed[:, start : start + window_traces]
            grey = render.robust_to_uint8(window)
            image = np.asarray(Image.fromarray(grey, mode="L").resize((224, 224), Image.Resampling.BILINEAR))
            found, conf = onnx_mod.detect(session, image, min_conf=0.25)
            sx, sy = window.shape[1] / 224.0, window.shape[0] / 224.0
            shift = float(np.median(info["time_zero_picks"][start : start + window_traces]))
            for (x0, y0, x1, y1), score in zip(found, conf):
                boxes.append((start + x0 * sx, y0 * sy + shift, start + x1 * sx, y1 * sy + shift))
                scores.append(float(score))
        if not boxes:
            print(f"  {name}: no detections")
            continue
        keep = onnx_mod.nms(np.array(boxes), np.array(scores))
        boxes = [boxes[k] for k in keep]
        results = fit.circles_from_detections(
            record, dt_ns, scan.trace_spacing, boxes, args.usgs_eps_r, offset, "raw",
            frequency * 1e-6, time_reference_ns=t_ref,
        )
        for result in results:
            circles.append(dict(result, line=name, velocity_m_ns=result["velocity_m_ns"]))
        print(f"  {name}: {len(boxes)} boxes, {sum(r['status'] != 'too_few_picks' for r in results)} fits "
              f"(eps_r {args.usgs_eps_r:g} assumed)")
    return circles


# ---------------------------------------------------------------- main


def run_inputs(args):
    """Plan view from a grid or GNSS file and circle CSVs given on the command line."""

    lines = read_grid(args.grid) if args.grid else gnss_lines(args.gnss)
    circles = read_circles(args.circles)
    points, chains, max_link = build_plan_view(circles, lines, args.max_link_m, args.max_dz_m, args.max_angle_deg)
    write_points(points, args.out_points)
    write_geojson(points, chains, next(iter(lines.values()))["crs"], args.out_geojson)
    plot_plan(points, chains, lines, args.figure, title=f"Plan view ({len(points)} circles, link < {max_link:g} m)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--grid", type=Path, help="YAML/CSV of straight lines")
    source.add_argument("--gnss", type=Path, help="TraceCoordinates-style file")
    parser.add_argument("--circles", type=Path, nargs="+", help="circle CSV(s); needs --grid or --gnss")
    parser.add_argument("--usgs", action="store_true", help="also run on the USGS lines in data/raw/")
    parser.add_argument("--usgs-eps-r", type=float, default=5.0, help="assumed eps_r on the USGS lines")
    parser.add_argument("--onnx", type=Path,
                        default=ROOT / "runs" / "detect" / "A_f100_seed2" / "weights" / "best.onnx")
    parser.add_argument("--max-link-m", type=float, default=None,
                        help="default 2 x line spacing (grid) or 3 m (GNSS)")
    parser.add_argument("--max-dz-m", type=float, default=DEFAULT_MAX_DZ_M)
    parser.add_argument("--max-angle-deg", type=float, default=DEFAULT_MAX_ANGLE_DEG)
    parser.add_argument("--out-points", type=Path, default=POINTS_CSV)
    parser.add_argument("--out-geojson", type=Path, default=FEATURES_GEOJSON)
    parser.add_argument("--figure", type=Path, default=FIGURE)
    args = parser.parse_args(argv)

    if args.circles:
        if not (args.grid or args.gnss):
            parser.error("--circles needs --grid or --gnss")
        return run_inputs(args)

    circles, lines = run_demo()
    points, chains, max_link = build_plan_view(circles, lines, args.max_link_m, args.max_dz_m, args.max_angle_deg)
    write_points(points, args.out_points)
    write_geojson(points, chains, "local", args.out_geojson)
    plot_plan(points, chains, lines, args.figure,
              title=f"Synthetic demo: pipe at {DEMO['pipe_angle_deg']:g} deg to the lines and a boulder "
                    f"(link < {max_link:g} m)")
    demo_report(points, chains)
    if args.usgs:
        run_usgs(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
