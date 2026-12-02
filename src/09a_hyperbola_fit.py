"""Turn a YOLO box over a hyperbola into a buried circle.

A detection is an axis-aligned box over a hyperbola in a B-scan shaped
``(samples, traces)``. Inside the box, each trace gives one pick: the time of
the strongest envelope sample. A circle of radius R, centred at x0 and depth
zc, is then fitted to those picks for a known soil velocity. The result is the
horizontal position, the depth of the top and of the centre, and the radius,
all in metres.

The model is straight rays in a uniform soil. Each antenna sees the nearest
point of the circle, so a leg is the distance to the centre minus R. Times
here are two-way times from the moment of transmission, in nanoseconds;
``time_reference_ns`` finds that moment on raw data.

The reported 1-sigma values cover pick noise only. On layered or refracting
ground the radius absorbs the model error, while x0 and the top depth stay
reliable. On the sample scene (``python src/09a_hyperbola_fit.py``): x0 off by
+0.2 mm and the top by +1.5 mm, but the radius by +9 cm (0.307 m fitted,
0.214 m true, 1-sigma 3 mm).

Pure NumPy and SciPy. Nothing here plots.
"""

import importlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Speed of light in m/ns.
C_M_NS = 0.299792458
# Start radii for the circle fit, in metres. The fit keeps the lowest cost.
START_RADII_M = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)
# Start velocities for the free-velocity fit, in m/ns (eps_r about 36 to 2).
START_VELOCITIES_M_NS = (0.05, 0.1, 0.15, 0.2)
# The centre sits at least this far below the top, so zc >= R + 1e-4.
MIN_TOP_DEPTH_M = 1e-4
MIN_PICKS = 5
# Relative level for the direct-wave envelope peak (see time_reference_ns).
DIRECT_WAVE_THRESHOLD = 0.5
SAMPLE_SCENE = ROOT / "data" / "sample" / "sim" / "field_400mhz_seed182.npz"


def velocity_from_eps(eps_r):
    """Wave velocity in m/ns for a relative permittivity: v = c / sqrt(eps_r)."""

    eps_r = float(eps_r)
    if not np.isfinite(eps_r) or eps_r < 1.0:
        raise ValueError("eps_r must be at least 1")
    return C_M_NS / np.sqrt(eps_r)


def eps_from_velocity(v_m_ns):
    """Relative permittivity for a velocity in m/ns: eps_r = (c / v)**2."""

    v_m_ns = float(v_m_ns)
    if not np.isfinite(v_m_ns) or v_m_ns <= 0:
        raise ValueError("velocity must be positive")
    eps_r = (C_M_NS / v_m_ns) ** 2
    if eps_r < 1.0 - 1e-12:
        raise ValueError("velocity is faster than light; eps_r would be below 1")
    return eps_r


def model_twt_ns(x_m, x0_m, centre_depth_m, radius_m, velocity_m_ns, offset_m=0.0):
    """Two-way time in ns from the nearest point of a circle.

    ``x_m`` are antenna midpoints. Transmitter and receiver sit offset_m / 2
    either side. Each leg is the straight distance to the centre minus the
    radius:

        t = [sqrt((x - x0 - s/2)**2 + zc**2) + sqrt((x - x0 + s/2)**2 + zc**2) - 2R] / v
    """

    x = np.asarray(x_m, dtype=np.float64)
    half = 0.5 * float(offset_m)
    zc = float(centre_depth_m)
    leg_tx = np.hypot(x - x0_m - half, zc)
    leg_rx = np.hypot(x - x0_m + half, zc)
    return (leg_tx + leg_rx - 2.0 * float(radius_m)) / float(velocity_m_ns)


def envelope(data, kind="raw"):
    """Amplitude envelope used for every pick.

    ``kind="raw"``: magnitude of the analytic signal along time, per trace.
    ``kind="image"``: distance of the grey level from mid-grey, |grey - 128| / 128,
    because a rendered B-scan shows both polarities as departures from 128.
    """

    array = _scan(data)
    values = np.asarray(array, dtype=np.float64)
    if kind == "raw":
        return np.abs(hilbert(values, axis=0))
    if kind == "image":
        return np.abs(values - 128.0) / 128.0
    raise ValueError("kind must be 'raw' or 'image'")


def pick_hyperbola(data, dt_ns, box, kind="raw", min_rel_amp=0.3, return_edge=False):
    """Pick the hyperbola inside one detection box.

    ``box`` is (x_min, y_min, x_max, y_max) in trace and sample indices, or a
    dict with those keys. Floats are fine. Pixels follow the image convention:
    column j covers [j, j + 1), so it is examined when j + 0.5 lies in the box,
    and the same for rows. Each examined trace gives the envelope maximum
    between y_min and y_max, refined to a fraction of a sample by a parabola
    through the peak and its two neighbours. Picks weaker than min_rel_amp
    times the strongest pick in the box are dropped.

    Times are record times, ``sample * dt_ns``; no time reference is removed.
    Returns (trace_index, twt_ns, amplitude, n_columns), the first three as
    float arrays and n_columns the number of traces examined. With
    ``return_edge=True`` a fifth item is added: a boolean array that marks
    edge picks, whose maximum lies within one sample of the top or bottom of
    the search window.
    """

    _require_dt_ns(dt_ns)
    traces, twt, amps, n_columns, edges = _pick_box(
        envelope(data, kind), float(dt_ns), box, min_rel_amp
    )
    if return_edge:
        return traces, twt, amps, n_columns, edges
    return traces, twt, amps, n_columns


def refine_picks(
    data,
    dt_ns,
    trace_index,
    predicted_twt_ns,
    half_window_ns,
    kind="raw",
    min_rel_amp=0.3,
    limits=None,
    return_edge=False,
):
    """Re-pick each trace within +/- half_window_ns of a predicted curve.

    Same envelope rule as ``pick_hyperbola``: maximum with a parabolic refine,
    then the min_rel_amp cut. ``predicted_twt_ns`` is in record time, like the
    picks. Used for the second and third passes, when the first fit has said
    where the hyperbola runs.

    ``limits=(sample_min, sample_max)`` clips every window to those samples,
    so a curve that drifts out of the detection cannot pick up the direct
    wave or a neighbouring hyperbola. A pick pushed against a clipped edge is
    then an edge pick.

    Returns (trace_index, twt_ns, amplitude) for the traces that kept a pick,
    plus the edge-pick mask with ``return_edge=True``.
    """

    _require_dt_ns(dt_ns)
    traces, twt, amps, edges = _refine(
        envelope(data, kind),
        float(dt_ns),
        trace_index,
        predicted_twt_ns,
        half_window_ns,
        min_rel_amp,
        limits,
    )
    if return_edge:
        return traces, twt, amps, edges
    return traces, twt, amps


def fit_circle(
    x_m,
    twt_ns,
    velocity_m_ns,
    offset_m=0.0,
    x0_guess=None,
    loss="soft_l1",
    f_scale_ns=None,
    frequency_mhz=None,
):
    """Fit a circle (x0, centre depth, radius) to picks for a known velocity.

    ``twt_ns`` is two-way time from transmission. The solver works on x0, the
    top depth d and R, all bounded below (d >= 1e-4 m, R >= 0); the centre is
    zc = d + R, which is the same as zc >= R + 1e-4. Starts: x0 at the earliest
    pick (or x0_guess), d = v * min(twt) / 2, and each R in START_RADII_M.
    The lowest-cost solution wins.

    The default robust loss is soft_l1. Its f_scale is where a residual stops
    counting fully: a quarter of the median time step between neighbouring
    picks, or 0.25 ns, whichever is larger. A pick that jumps to another arch
    is several steps off and is down-weighted; ordinary scatter is not. The
    0.25 ns floor keeps a dense, flat apex from making every pick an outlier.

    rms_ns is the plain RMS of the residuals. The 1-sigma uncertainties come
    from the unweighted Jacobian at the solution, cov = inv(J^T J) times the
    residual variance (n - 3 degrees of freedom); NaN when J^T J is singular.

    The 1-sigma values cover pick noise only, not model error. On layered or
    refracting ground the straight-ray, single-velocity model is wrong in the
    flanks, and the radius absorbs that error while x0 and the top depth stay
    reliable. On the sample scene (field_400mhz_seed182, three soil bands):
    x0 +0.2 mm and top depth +1.5 mm, but radius 0.307 m against 0.214 m true
    (+9 cm) with a 1-sigma of 3 mm. Fitting the exact ray-traced times still
    gives R = 0.254 m, so most of that is the model, not the picks.

    status: "ok"; "too_few_picks" below 5 picks (NaN values, no exception);
    "poor_fit" when rms_ns exceeds a quarter of the centre period (from
    frequency_mhz), or 1 ns without a frequency; "radius_unresolved" when
    radius_std_m exceeds radius_m, or cannot be computed. The values are still
    returned in the last two cases. ``reason`` says which rule set the status
    in a few words, and is None when the status is "ok".
    """

    v = float(velocity_m_ns)
    if not np.isfinite(v) or v <= 0:
        raise ValueError("velocity_m_ns must be positive")
    x, t = _clean_picks(x_m, twt_ns)
    result = _empty_fit(len(x), v, offset_m)
    if len(x) < MIN_PICKS:
        result["status"] = "too_few_picks"
        result["reason"] = f"fewer than {MIN_PICKS} picks"
        return result

    f_scale = _default_f_scale(x, t) if f_scale_ns is None else float(f_scale_ns)
    x0_start = float(x[np.argmin(t)]) if x0_guess is None else float(x0_guess)
    top_start = max(v * float(t.min()) / 2.0, MIN_TOP_DEPTH_M)

    def residual(params):
        x0, top, radius = params
        return model_twt_ns(x, x0, top + radius, radius, v, offset_m) - t

    def jacobian(params):
        x0, top, radius = params
        d_x0, d_zc = _partials(x, x0, top + radius, v, offset_m)
        # zc = top + R, so dt/dR = dt/dzc - 2 / v.
        return np.column_stack([d_x0, d_zc, d_zc - 2.0 / v])

    best = None
    for radius_start in START_RADII_M:
        fit = least_squares(
            residual,
            [x0_start, top_start, radius_start],
            jac=jacobian,
            bounds=([-np.inf, MIN_TOP_DEPTH_M, 0.0], [np.inf, np.inf, np.inf]),
            method="trf",
            loss=loss,
            f_scale=f_scale,
        )
        if best is None or fit.cost < best.cost:
            best = fit

    x0, top, radius = (float(value) for value in best.x)
    residuals = residual(best.x)
    cov = _covariance(jacobian(best.x), residuals)
    # Centre = top + R, so its variance carries the top-radius covariance.
    centre_var = cov[1, 1] + cov[2, 2] + 2.0 * cov[1, 2]
    result.update(
        {
            "x0_m": x0,
            "top_depth_m": top,
            "centre_depth_m": top + radius,
            "radius_m": radius,
            "rms_ns": float(np.sqrt(np.mean(residuals**2))),
            "x0_std_m": _std(cov[0, 0]),
            "top_depth_std_m": _std(cov[1, 1]),
            "centre_depth_std_m": _std(centre_var),
            "radius_std_m": _std(cov[2, 2]),
            "f_scale_ns": f_scale,
        }
    )
    result["status"], result["reason"] = _fit_status_reason(result, frequency_mhz)
    return result


def fit_velocity(
    x_m, twt_ns, radius_m, offset_m=0.0, x0_guess=None, loss="soft_l1", f_scale_ns=None
):
    """Fit the velocity with the radius held fixed: the cross-check on eps_r.

    Same model as ``fit_circle``, with x0, the top depth and v free
    (0.01 to 0.3 m/ns) and R fixed. The hyperbola's opening angle sets v, so a
    fitted eps_r far from the one the user gave says the soil value, the radius
    or the picks are off.

    Read it with care on field lines. When the line crosses a pipe at an angle
    theta instead of 90 degrees, the hyperbola is wider and this fit returns
    v / sin(theta), not v. That is why the circle fit uses the given velocity
    and this one is kept apart.

    Returns a dict with fitted_velocity_m_ns, fitted_eps_r, velocity_std_m_ns,
    x0_m, top_depth_m, centre_depth_m, rms_ns, n_picks, status
    ("ok" or "too_few_picks") and reason (None when "ok").
    """

    x, t = _clean_picks(x_m, twt_ns)
    radius = float(radius_m)
    result = {
        "fitted_velocity_m_ns": np.nan,
        "fitted_eps_r": np.nan,
        "velocity_std_m_ns": np.nan,
        "x0_m": np.nan,
        "top_depth_m": np.nan,
        "centre_depth_m": np.nan,
        "rms_ns": np.nan,
        "n_picks": int(len(x)),
        "radius_m": radius,
        "offset_m": float(offset_m),
        "status": "too_few_picks",
        "reason": f"fewer than {MIN_PICKS} picks",
    }
    if not np.isfinite(radius) or radius < 0:
        result["reason"] = "no radius to hold fixed"
    if len(x) < MIN_PICKS or not np.isfinite(radius) or radius < 0:
        return result

    f_scale = _default_f_scale(x, t) if f_scale_ns is None else float(f_scale_ns)
    x0_start = float(x[np.argmin(t)]) if x0_guess is None else float(x0_guess)

    def residual(params):
        x0, top, v = params
        return model_twt_ns(x, x0, top + radius, radius, v, offset_m) - t

    def jacobian(params):
        x0, top, v = params
        d_x0, d_zc = _partials(x, x0, top + radius, v, offset_m)
        d_v = -model_twt_ns(x, x0, top + radius, radius, v, offset_m) / v
        return np.column_stack([d_x0, d_zc, d_v])

    best = None
    for v_start in START_VELOCITIES_M_NS:
        top_start = max(v_start * float(t.min()) / 2.0, MIN_TOP_DEPTH_M)
        fit = least_squares(
            residual,
            [x0_start, top_start, v_start],
            jac=jacobian,
            bounds=([-np.inf, MIN_TOP_DEPTH_M, 0.01], [np.inf, np.inf, 0.3]),
            method="trf",
            loss=loss,
            f_scale=f_scale,
        )
        if best is None or fit.cost < best.cost:
            best = fit

    x0, top, v = (float(value) for value in best.x)
    residuals = residual(best.x)
    cov = _covariance(jacobian(best.x), residuals)
    result.update(
        {
            "fitted_velocity_m_ns": v,
            "fitted_eps_r": eps_from_velocity(min(v, C_M_NS)),
            "velocity_std_m_ns": _std(cov[2, 2]),
            "x0_m": x0,
            "top_depth_m": top,
            "centre_depth_m": top + radius,
            "rms_ns": float(np.sqrt(np.mean(residuals**2))),
            "status": "ok",
            "reason": None,
        }
    )
    return result


def time_reference_ns(data, dt_ns, offset_m=0.0, kind="raw", threshold=DIRECT_WAVE_THRESHOLD):
    """Record time of transmission, in ns. Subtract it from picks.

    ``kind="raw"``: on each trace, the direct wave is the first run of
    envelope samples at or above ``threshold`` times that trace's envelope
    peak, and its time is the maximum of that run. The run starts at the
    "threshold" first break of ``time_zero`` in 02b, applied to the envelope
    instead of the amplitude. The first local maximum alone (the "peak" first
    break) is not used: on a noisy trace, ripples on the rising edge are local
    maxima too, and on a 2 % noise test record that put the peak 0.68 ns early.
    Each pick is refined with a parabola and the median over traces is taken.

    The reference is that peak MINUS offset_m / c. The direct wave leaves the
    transmitter at the moment of transmission and crosses the offset s
    through the air to the receiver, so it arrives s / c after transmission
    (``direct_wave_time`` in 01c: Ricker delay + s / C). Transmission was
    therefore s / c before the peak. Adding s / c instead would make every
    two-way time 2 s / c too short (1.08 ns at s = 0.1625 m) and every depth
    too shallow by about v * s / c.

    ``kind="image"``: 0.0. A rendered image has no known direct wave; the
    caller should say so.
    """

    _require_dt_ns(dt_ns)
    if kind == "image":
        return 0.0
    if kind != "raw":
        raise ValueError("kind must be 'raw' or 'image'")
    processing = importlib.import_module("02b_preprocessing")
    env = envelope(data, "raw")
    _shifted, first = processing.time_zero(
        env, float(dt_ns) * 1e-9, method="threshold", threshold=threshold
    )
    peaks = []
    for index, start in enumerate(first):
        trace = env[:, index]
        level = threshold * trace.max()
        end = int(start)
        while end + 1 < len(trace) and trace[end + 1] >= level:
            end += 1
        peak = int(start) + int(np.argmax(trace[int(start) : end + 1]))
        peaks.append(_parabolic(trace, peak)[0])
    direct_ns = float(np.median(peaks)) * float(dt_ns)
    return direct_ns - float(offset_m) / C_M_NS


def circles_from_detections(
    data,
    dt_ns,
    trace_spacing_m,
    boxes,
    eps_r,
    offset_m=0.0,
    kind="raw",
    frequency_mhz=None,
    free_velocity=True,
    min_rel_amp=0.3,
    time_reference_ns=None,
):
    """From detection boxes to circles, in one call.

    Steps: time reference; picks in each box; a first circle fit; two passes
    that re-pick within half a centre period (1 ns without a frequency) of the
    last fitted curve and fit again; and, with free_velocity, ``fit_velocity``
    at the final radius. Re-picking runs over every trace column of the box,
    so a trace dropped in the first pass can come back. x_m is
    trace_index * trace_spacing_m, so x0_m is measured from the first trace.

    Re-picking windows are clipped to the box widened by half a centre period
    (1 ns without a frequency) above and below, and kept inside the record.
    A fitted curve that drifts out of the detection then cannot lock onto the
    direct wave or a neighbouring hyperbola.

    Edge picks, whose maximum is within one sample of the window top or
    bottom, are counted in n_edge_picks for the last pass and left out of the
    refined fits. The first pass keeps them, since it only has to find the
    curve. If dropping them leaves fewer than 5 picks, the status is
    "too_few_picks".

    After the final fit, three plausibility checks look at the circle against
    the box and the record, in this order. A weak box can fit a curve that is
    nearly flat, with a top stuck on the depth bound or a radius of metres,
    and still pass the RMS rule.

    - top_depth_m within one sample's depth of the surface (v * dt / 2):
      "poor_fit", "top on the surface bound";
    - radius_m larger than half the box width in metres: "radius_unresolved",
      "radius larger than the box";
    - centre_depth_m deeper than the record (v * record length / 2):
      "radius_unresolved", "centre below the record".

    They run on fits that ``fit_circle`` left "ok" or "radius_unresolved"; the
    first that fires sets status and reason, except that a "radius_unresolved"
    fit keeps its own reason unless its top is on the bound. They change only
    status and reason, never the fitted values.

    ``time_reference_ns``, when given, is the record time of transmission and
    replaces the estimate from ``data``. Pass it when ``data`` is a processed
    record whose direct wave was removed (mean-trace removal): take it from
    the raw record, in the same record time as ``data``.

    Returns one dict per box, in the same order: the ``fit_circle`` fields plus
    box, n_picks, n_columns, n_edge_picks, refine_limits_samples, eps_r,
    time_reference_ns, warnings, reason and, with free_velocity, fitted_velocity_m_ns
    and fitted_eps_r.
    """

    _require_dt_ns(dt_ns)
    dt_ns = float(dt_ns)
    spacing = float(trace_spacing_m)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("trace_spacing_m must be positive")
    velocity = velocity_from_eps(eps_r)
    half_window_ns = 0.5 * _period_ns(frequency_mhz) if frequency_mhz else 1.0

    notes = []
    if time_reference_ns is not None:
        t_ref = float(time_reference_ns)
    else:
        t_ref = _time_reference(data, dt_ns, offset_m, kind)
    if kind == "image" and time_reference_ns is None:
        notes.append("image input: no direct wave, time reference set to 0 ns; depths are too deep by v * t0 / 2")
        warnings.warn(notes[-1], stacklevel=2)
    env = envelope(data, kind)

    results = []
    for box in boxes:
        traces, record_ns, _amp, n_columns, edges = _pick_box(env, dt_ns, box, min_rel_amp)
        columns = _box_columns(box, env.shape[1])
        box_x_min, y_min, box_x_max, y_max = _box_tuple(box)
        # Re-picking may reach half a period past the box, never further.
        limits = (
            max(y_min - half_window_ns / dt_ns, 0.0),
            min(y_max + half_window_ns / dt_ns, env.shape[0] - 1.0),
        )
        # The first pass keeps edge picks: it only has to find the curve.
        fit = fit_circle(
            traces * spacing, record_ns - t_ref, velocity, offset_m, frequency_mhz=frequency_mhz
        )
        for _pass in range(2):
            if fit["status"] == "too_few_picks":
                break
            predicted = (
                model_twt_ns(
                    columns * spacing,
                    fit["x0_m"],
                    fit["centre_depth_m"],
                    fit["radius_m"],
                    velocity,
                    offset_m,
                )
                + t_ref
            )
            traces, record_ns, _amp, edges = _refine(
                env, dt_ns, columns, predicted, half_window_ns, min_rel_amp, limits
            )
            # Edge picks stay out of every refined fit, so out of the final one.
            traces, record_ns = traces[~edges], record_ns[~edges]
            fit = fit_circle(
                traces * spacing,
                record_ns - t_ref,
                velocity,
                offset_m,
                x0_guess=fit["x0_m"],
                frequency_mhz=frequency_mhz,
            )

        row = dict(fit)
        row["status"], row["reason"] = _plausibility(
            fit, velocity, dt_ns, env.shape[0], (box_x_max - box_x_min) * spacing
        )
        row.update(
            {
                "box": _box_tuple(box),
                "n_columns": int(n_columns),
                "n_edge_picks": int(np.count_nonzero(edges)),
                "refine_limits_samples": limits,
                "eps_r": float(eps_r),
                "time_reference_ns": t_ref,
                "warnings": list(notes),
            }
        )
        if free_velocity:
            cross = fit_velocity(
                traces * spacing,
                record_ns - t_ref,
                fit["radius_m"],
                offset_m,
                x0_guess=fit["x0_m"] if np.isfinite(fit["x0_m"]) else None,
            )
            row["fitted_velocity_m_ns"] = cross["fitted_velocity_m_ns"]
            row["fitted_eps_r"] = cross["fitted_eps_r"]
        results.append(row)
    return results


# Module-level alias: inside circles_from_detections the argument of the same
# name shadows the function.
def _time_reference(data, dt_ns, offset_m, kind):
    return time_reference_ns(data, dt_ns, offset_m, kind)


def effective_velocity_m_ns(scene, depth_m):
    """Time-average velocity of the soil from the surface down to depth_m.

    depth / sum(thickness_i / v_i) over the scene "column" bands, with depth
    measured down from "surface_y" (y points up in the scene). This is the
    single velocity that gives the right vertical two-way time to that depth.
    """

    depth = float(depth_m)
    surface = float(scene["surface_y"])
    bands = sorted(scene["column"], key=lambda band: band["y1"], reverse=True)
    if depth <= 0:
        return float(bands[0]["velocity_m_s"]) * 1e-9
    bottom = surface - depth
    slowness = 0.0
    covered = 0.0
    for band in bands:
        top = min(float(band["y1"]), surface)
        low = max(float(band["y0"]), bottom)
        if top > low:
            slowness += (top - low) / (float(band["velocity_m_s"]) * 1e-9)
            covered += top - low
    if covered < depth - 1e-9:
        raise ValueError("depth_m reaches below the scene column")
    return depth / slowness


def _pick_box(env, dt_ns, box, min_rel_amp):
    """Box picks as (trace_index, twt_ns, amplitude, n_columns, edge)."""

    _x_min, y_min, _x_max, y_max = _box_tuple(box)
    columns = _box_columns(box, env.shape[1])
    row_lo = max(int(np.ceil(y_min - 0.5)), 0)
    row_hi = min(int(np.floor(y_max - 0.5)), env.shape[0] - 1)
    traces, samples, amps, edges = [], [], [], []
    if row_hi >= row_lo:
        for column in columns:
            sample, amp, edge = _window_peak(env[:, int(column)], row_lo, row_hi)
            traces.append(float(column))
            samples.append(sample)
            amps.append(amp)
            edges.append(edge)
    traces, twt, amps, edges = _keep_strong(
        traces, np.asarray(samples) * dt_ns, amps, edges, min_rel_amp
    )
    return traces, twt, amps, int(len(columns)), edges


def _refine(env, dt_ns, trace_index, predicted_twt_ns, half_window_ns, min_rel_amp, limits=None):
    """Curve picks as (trace_index, twt_ns, amplitude, edge)."""

    half = float(half_window_ns)
    if not np.isfinite(half) or half <= 0:
        raise ValueError("half_window_ns must be positive")
    floor_sample, ceil_sample = 0, env.shape[0] - 1
    if limits is not None:
        floor_sample = max(int(np.ceil(float(limits[0]))), floor_sample)
        ceil_sample = min(int(np.floor(float(limits[1]))), ceil_sample)
    index = np.atleast_1d(np.asarray(trace_index, dtype=np.float64))
    predicted = np.broadcast_to(np.asarray(predicted_twt_ns, dtype=np.float64), index.shape)
    traces, samples, amps, edges = [], [], [], []
    for value, centre in zip(index, predicted):
        column = int(round(value))
        if not np.isfinite(centre) or not 0 <= column < env.shape[1]:
            continue
        lo = max(int(np.ceil((centre - half) / dt_ns)), floor_sample)
        hi = min(int(np.floor((centre + half) / dt_ns)), ceil_sample)
        if hi < lo:
            continue
        sample, amp, edge = _window_peak(env[:, column], lo, hi)
        traces.append(float(column))
        samples.append(sample)
        amps.append(amp)
        edges.append(edge)
    return _keep_strong(traces, np.asarray(samples) * dt_ns, amps, edges, min_rel_amp)


def _window_peak(trace, lo, hi):
    """Refined envelope maximum in samples lo..hi, and whether it is an edge pick.

    An edge pick has its maximum within one sample of either end of the
    window. The envelope was still rising there, so the true peak is most
    likely outside the window.
    """

    local = lo + int(np.argmax(trace[lo : hi + 1]))
    sample, amp = _parabolic(trace, local)
    edge = local - lo <= 1 or hi - local <= 1
    return sample, amp, bool(edge)


def _keep_strong(traces, twt, amps, edges, min_rel_amp):
    """Drop picks weaker than min_rel_amp times the strongest pick.

    The strongest pick is taken among interior picks when there are any, so a
    strong edge pick (the tail of the direct wave, say) cannot raise the bar
    and throw out the hyperbola.
    """

    traces = np.asarray(traces, dtype=np.float64)
    twt = np.asarray(twt, dtype=np.float64)
    amps = np.asarray(amps, dtype=np.float64)
    edges = np.asarray(edges, dtype=bool)
    if amps.size == 0:
        return traces, twt, amps, edges
    reference = amps[~edges].max() if np.any(~edges) else amps.max()
    keep = amps >= float(min_rel_amp) * reference
    return traces[keep], twt[keep], amps[keep], edges[keep]


def _parabolic(trace, index):
    """Sub-sample peak position and height from a parabola through 3 samples."""

    centre = float(trace[index])
    if index <= 0 or index >= len(trace) - 1:
        return float(index), centre
    left, right = float(trace[index - 1]), float(trace[index + 1])
    curvature = left - 2.0 * centre + right
    if curvature >= 0:
        return float(index), centre
    shift = float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
    return index + shift, centre - 0.25 * (left - right) * shift


def _box_tuple(box):
    if isinstance(box, dict):
        values = (box["x_min"], box["y_min"], box["x_max"], box["y_max"])
    else:
        values = tuple(box)
        if len(values) != 4:
            raise ValueError("box must be (x_min, y_min, x_max, y_max)")
    x_min, y_min, x_max, y_max = (float(value) for value in values)
    if not (x_max > x_min and y_max > y_min):
        raise ValueError("box needs x_max > x_min and y_max > y_min")
    return x_min, y_min, x_max, y_max


def _box_columns(box, n_traces):
    x_min, _y_min, x_max, _y_max = _box_tuple(box)
    first = max(int(np.ceil(x_min - 0.5)), 0)
    last = min(int(np.floor(x_max - 0.5)), n_traces - 1)
    return np.arange(first, last + 1, dtype=np.float64)


def _clean_picks(x_m, twt_ns):
    x = np.atleast_1d(np.asarray(x_m, dtype=np.float64))
    t = np.atleast_1d(np.asarray(twt_ns, dtype=np.float64))
    if x.shape != t.shape:
        raise ValueError("x_m and twt_ns must have the same length")
    finite = np.isfinite(x) & np.isfinite(t)
    order = np.argsort(x[finite], kind="stable")
    return x[finite][order], t[finite][order]


def _default_f_scale(x, t):
    spacing = np.abs(np.diff(t)) if len(t) > 1 else np.array([0.0])
    return max(0.25 * float(np.median(spacing)), 0.25)


def _partials(x, x0, zc, v, offset_m):
    """dt/dx0 and dt/dzc of model_twt_ns, in ns per metre."""

    half = 0.5 * float(offset_m)
    dx_tx = x - x0 - half
    dx_rx = x - x0 + half
    leg_tx = np.hypot(dx_tx, zc)
    leg_rx = np.hypot(dx_rx, zc)
    d_x0 = -(dx_tx / leg_tx + dx_rx / leg_rx) / v
    d_zc = (zc / leg_tx + zc / leg_rx) / v
    return d_x0, d_zc


def _covariance(jac, residuals):
    n, p = jac.shape
    if n <= p:
        return np.full((p, p), np.nan)
    variance = float(np.sum(residuals**2)) / (n - p)
    normal = jac.T @ jac
    if not np.all(np.isfinite(normal)) or np.linalg.cond(normal) > 1e14:
        return np.full((p, p), np.nan)
    try:
        return np.linalg.inv(normal) * variance
    except np.linalg.LinAlgError:
        return np.full((p, p), np.nan)


def _std(variance):
    variance = float(variance)
    return float(np.sqrt(variance)) if np.isfinite(variance) and variance >= 0 else np.nan


def _empty_fit(n_picks, velocity_m_ns, offset_m):
    return {
        "x0_m": np.nan,
        "top_depth_m": np.nan,
        "centre_depth_m": np.nan,
        "radius_m": np.nan,
        "rms_ns": np.nan,
        "n_picks": int(n_picks),
        "velocity_m_ns": float(velocity_m_ns),
        "offset_m": float(offset_m),
        "x0_std_m": np.nan,
        "top_depth_std_m": np.nan,
        "centre_depth_std_m": np.nan,
        "radius_std_m": np.nan,
        "f_scale_ns": np.nan,
        "status": "ok",
        "reason": None,
    }


def _fit_status(result, frequency_mhz):
    return _fit_status_reason(result, frequency_mhz)[0]


def _fit_status_reason(result, frequency_mhz):
    if frequency_mhz:
        limit_ns, limit_text = 0.25 * _period_ns(frequency_mhz), "a quarter period"
    else:
        limit_ns, limit_text = 1.0, "1 ns"
    if result["rms_ns"] > limit_ns:
        return "poor_fit", f"rms above {limit_text}"
    radius_std = result["radius_std_m"]
    if not np.isfinite(radius_std):
        return "radius_unresolved", "radius uncertainty not computable"
    if radius_std > result["radius_m"]:
        return "radius_unresolved", "radius uncertainty larger than the radius"
    return "ok", None


def _plausibility(fit, velocity_m_ns, dt_ns, n_samples, box_width_m):
    """Status and reason after the checks of the circle against box and record."""

    status, reason = fit["status"], fit.get("reason")
    if status not in ("ok", "radius_unresolved"):
        return status, reason
    if fit["top_depth_m"] <= velocity_m_ns * dt_ns / 2.0:
        return "poor_fit", "top on the surface bound"
    if status != "ok":
        return status, reason
    if fit["radius_m"] > box_width_m / 2.0:
        return "radius_unresolved", "radius larger than the box"
    if fit["centre_depth_m"] > velocity_m_ns * n_samples * dt_ns / 2.0:
        return "radius_unresolved", "centre below the record"
    return status, reason


def _period_ns(frequency_mhz):
    frequency_mhz = float(frequency_mhz)
    if not np.isfinite(frequency_mhz) or frequency_mhz <= 0:
        raise ValueError("frequency_mhz must be positive")
    return 1000.0 / frequency_mhz


def _scan(data):
    array = np.asarray(data)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("data must have shape (samples, traces) with neither axis empty")
    return array


def _require_dt_ns(dt_ns):
    if not np.isfinite(dt_ns) or dt_ns <= 0:
        raise ValueError("dt_ns must be a positive sample interval in nanoseconds")


def _truth_box(truth, dt_ns, period_ns, window_ns, flank_ns):
    """Box around a ground-truth hyperbola, in trace and sample indices.

    Traces whose predicted time is within flank_ns of the apex and inside the
    record; top half a period above the apex, bottom half a period below the
    latest of those traces. A stand-in for a detector box.
    """

    times_ns = np.asarray(truth["hyperbola_t_s"], dtype=np.float64) * 1e9
    apex_ns = float(times_ns.min())
    keep = np.flatnonzero((times_ns <= apex_ns + flank_ns) & (times_ns < window_ns))
    top_ns = apex_ns - 0.5 * period_ns
    bottom_ns = float(times_ns[keep].max()) + 0.5 * period_ns
    return (
        float(keep.min()),
        top_ns / dt_ns,
        float(keep.max()) + 1.0,
        bottom_ns / dt_ns,
    )


def main():
    archive = np.load(SAMPLE_SCENE, allow_pickle=False)
    scene = json.loads(str(archive["scene_json"]))
    data = archive["data"]
    dt_ns = float(archive["dt"]) * 1e9
    spacing = float(archive["trace_spacing"])
    frequency_mhz = float(archive["frequency"]) * 1e-6
    period_ns = 1000.0 / frequency_mhz
    window_ns = float(scene["time_window_s"]) * 1e9
    offset = float(scene["tx_rx_offset_m"])

    visible = [row for row in scene["ground_truth"]["targets"] if row["visible"]]
    print(f"{SAMPLE_SCENE.relative_to(ROOT)}: {data.shape[0]} samples x {data.shape[1]} traces, "
          f"dt {dt_ns:.4f} ns, {frequency_mhz:.0f} MHz, offset {offset} m")
    true_ref_ns = (float(scene["ground_truth"]["direct_wave_time_s"]) * 1e9) - offset / C_M_NS
    print(f"time reference: true {true_ref_ns:.3f} ns (Ricker peak), "
          f"picked {time_reference_ns(data, dt_ns, offset, 'raw'):.3f} ns")

    for truth in visible:
        # Flanks out to 4 centre periods below the apex: a typical detector box.
        box = _truth_box(truth, dt_ns, period_ns, window_ns, flank_ns=4.0 * period_ns)
        velocity = effective_velocity_m_ns(scene, truth["top_depth_m"])
        eps_r = eps_from_velocity(velocity)
        fit = circles_from_detections(
            data, dt_ns, spacing, [box], eps_r, offset, "raw", frequency_mhz
        )[0]
        # Picks start at the first trace; the scene puts it at midpoint_x0.
        x0_scene = fit["x0_m"] + float(scene["midpoint_x0"])
        print(f"\n{truth['name']} ({truth['type']}), box traces {box[0]:.0f}-{box[2]:.0f}, "
              f"samples {box[1]:.0f}-{box[3]:.0f}; {fit['n_picks']}/{fit['n_columns']} picks, "
              f"rms {fit['rms_ns']:.3f} ns, status {fit['status']}")
        print(f"{'':<16} {'fitted':>9} {'1-sigma':>9} {'true':>9} {'error':>9}")
        rows = [
            ("x0_m", x0_scene, fit["x0_std_m"], truth["x"]),
            ("top_depth_m", fit["top_depth_m"], fit["top_depth_std_m"], truth["top_depth_m"]),
            ("centre_depth_m", fit["centre_depth_m"], fit["centre_depth_std_m"], truth["centre_depth_m"]),
            ("radius_m", fit["radius_m"], fit["radius_std_m"], truth["radius_m"]),
            ("eps_r (free v)", fit["fitted_eps_r"], np.nan, eps_r),
        ]
        for name, value, sigma, true in rows:
            print(f"{name:<16} {value:>9.4f} {sigma:>9.4f} {true:>9.4f} {value - true:>+9.4f}")
        print(f"eps_r used: {eps_r:.3f} (time-average velocity {velocity:.4f} m/ns down to the true top)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
