"""A detection box over a hyperbola gives back the circle that made it."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

fit = importlib.import_module("09a_hyperbola_fit")

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SCENE = ROOT / "data" / "sample" / "sim" / "field_400mhz_seed182.npz"
C_M_NS = fit.C_M_NS

# Synthetic B-scan: 400 MHz Ricker, 0.05 ns samples, 101 traces 0.05 m apart.
FREQUENCY_MHZ = 400.0
DT_NS = 0.05
N_TRACES = 101
SPACING_M = 0.05
N_SAMPLES = 1000  # 50 ns
T_TX_NS = 3.0  # moment of transmission in record time


def _line():
    return np.arange(0.0, 4.0 + 1e-9, 0.05)


def _noisy(times_ns, seed=0, sigma_ns=0.05):
    return times_ns + np.random.default_rng(seed).normal(0.0, sigma_ns, times_ns.shape)


def _ricker(t_ns, peak_ns, frequency_mhz=FREQUENCY_MHZ):
    arg = (np.pi * frequency_mhz * 1e-3 * (t_ns - peak_ns)) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


def _bscan(arrivals, offset_m=0.0, direct=1.0, noise=0.02, seed=0):
    """Record with a direct wave at T_TX + s/c and Ricker reflections.

    ``arrivals`` is a list of (amplitude, record time per trace in ns).
    """

    t_ns = np.arange(N_SAMPLES)[:, None] * DT_NS
    data = np.zeros((N_SAMPLES, N_TRACES))
    if direct:
        data += direct * _ricker(t_ns, T_TX_NS + offset_m / C_M_NS)
    for amplitude, record_ns in arrivals:
        data += amplitude * _ricker(t_ns, np.broadcast_to(record_ns, (N_TRACES,))[None, :])
    data += np.random.default_rng(seed).normal(0.0, noise, data.shape)
    return data


def _hyperbola_ns(x0_m, centre_m, radius_m, v_m_ns, offset_m=0.0):
    """Record time of a circle reflection on every trace of the synthetic B-scan."""

    x_m = np.arange(N_TRACES) * SPACING_M
    return T_TX_NS + fit.model_twt_ns(x_m, x0_m, centre_m, radius_m, v_m_ns, offset_m)


def _box(record_ns, flank_ns=8.0, margin_ns=1.25):
    """Box around a hyperbola: traces within flank_ns of the apex."""

    apex = record_ns.min()
    keep = np.flatnonzero(record_ns <= apex + flank_ns)
    return (
        float(keep.min()),
        (apex - margin_ns) / DT_NS,
        float(keep.max()) + 1.0,
        (record_ns[keep].max() + margin_ns) / DT_NS,
    )


# 1-3. Analytic recovery.


def test_monostatic_recovery_with_noise():
    x = _line()
    t = _noisy(fit.model_twt_ns(x, 2.0, 0.8, 0.1, 0.10))

    result = fit.fit_circle(x, t, 0.10)

    assert abs(result["x0_m"] - 2.0) < 0.02
    assert abs(result["top_depth_m"] - 0.7) < 0.02
    assert abs(result["radius_m"] - 0.1) < 0.05
    assert result["n_picks"] == len(x)


def test_bistatic_recovery_and_the_offset_matters_when_shallow():
    x = _line()
    offset = 0.1625
    t = _noisy(fit.model_twt_ns(x, 2.0, 0.8, 0.1, 0.10, offset))
    result = fit.fit_circle(x, t, 0.10, offset)
    assert abs(result["x0_m"] - 2.0) < 0.02
    assert abs(result["top_depth_m"] - 0.7) < 0.02
    assert abs(result["radius_m"] - 0.1) < 0.05

    # Shallow target: the offset is a large share of the path.
    t = _noisy(fit.model_twt_ns(x, 2.0, 0.3, 0.05, 0.10, offset), seed=1)
    with_offset = fit.fit_circle(x, t, 0.10, offset)
    without = fit.fit_circle(x, t, 0.10, 0.0)
    assert abs(with_offset["top_depth_m"] - 0.25) < 0.02
    assert abs(without["top_depth_m"] - 0.25) > abs(with_offset["top_depth_m"] - 0.25)


def test_point_target_gives_a_small_radius():
    x = _line()
    t = _noisy(fit.model_twt_ns(x, 2.0, 0.8, 0.0, 0.10))

    result = fit.fit_circle(x, t, 0.10)

    assert result["radius_m"] < 0.02
    assert result["status"] in ("ok", "radius_unresolved")
    assert abs(result["top_depth_m"] - 0.8) < 0.02


# 4. Free velocity.


def test_fit_velocity_recovers_v_and_the_crossing_angle_widens_it():
    x = _line()
    t = _noisy(fit.model_twt_ns(x, 2.0, 0.8, 0.1, 0.10))
    result = fit.fit_velocity(x, t, 0.1)
    assert abs(result["fitted_velocity_m_ns"] - 0.10) / 0.10 < 0.02
    assert result["fitted_eps_r"] == pytest.approx(fit.eps_from_velocity(result["fitted_velocity_m_ns"]))

    # A line that crosses a pipe at theta sees the along-line distance shrunk
    # by sin(theta): the hyperbola is wider, and the fit returns v / sin(theta).
    # A point target keeps the scaling exact (R would also scale by 1/sin).
    sine = np.sin(np.radians(60.0))
    t = _noisy(fit.model_twt_ns(2.0 + (x - 2.0) * sine, 2.0, 0.8, 0.0, 0.10))
    result = fit.fit_velocity(x, t, 0.0)
    assert abs(result["fitted_velocity_m_ns"] - 0.10 / sine) / (0.10 / sine) < 0.02


# 5. Too few picks.


def test_too_few_picks_returns_nans_without_raising():
    x = np.array([1.9, 2.0, 2.1])
    t = fit.model_twt_ns(x, 2.0, 0.8, 0.1, 0.10)

    result = fit.fit_circle(x, t, 0.10)

    assert result["status"] == "too_few_picks"
    assert result["n_picks"] == 3
    for key in ("x0_m", "top_depth_m", "centre_depth_m", "radius_m", "rms_ns", "radius_std_m"):
        assert np.isnan(result[key])
    assert fit.fit_velocity(x, t, 0.1)["status"] == "too_few_picks"


# 6. Picking on a synthetic B-scan.


def test_pipeline_on_a_synthetic_bscan():
    v = 0.10
    record_ns = _hyperbola_ns(2.5, 0.8, 0.1, v)
    data = _bscan([(0.5, record_ns)])

    result = fit.circles_from_detections(
        data, DT_NS, SPACING_M, [_box(record_ns)], fit.eps_from_velocity(v),
        frequency_mhz=FREQUENCY_MHZ,
    )[0]

    assert result["status"] != "too_few_picks"
    assert abs(result["top_depth_m"] - 0.7) < 0.03
    assert abs(result["x0_m"] - 2.5) < 0.02


# 7. Sample scene.


def test_sample_scene_position_and_top_depth():
    archive = np.load(SAMPLE_SCENE, allow_pickle=False)
    scene = json.loads(str(archive["scene_json"]))
    dt_ns = float(archive["dt"]) * 1e9
    frequency_mhz = float(archive["frequency"]) * 1e-6
    period_ns = 1000.0 / frequency_mhz
    window_ns = float(scene["time_window_s"]) * 1e9
    offset = float(scene["tx_rx_offset_m"])
    visible = [row for row in scene["ground_truth"]["targets"] if row["visible"]]
    assert visible

    for truth in visible:
        box = fit._truth_box(truth, dt_ns, period_ns, window_ns, flank_ns=4.0 * period_ns)
        eps_r = fit.eps_from_velocity(fit.effective_velocity_m_ns(scene, truth["top_depth_m"]))
        result = fit.circles_from_detections(
            archive["data"], dt_ns, float(archive["trace_spacing"]), [box], eps_r,
            offset, "raw", frequency_mhz,
        )[0]

        # x0_m is measured from the first trace; the scene starts at midpoint_x0.
        x0_scene = result["x0_m"] + float(scene["midpoint_x0"])
        assert result["status"] == "ok"
        assert result["reason"] is None
        assert abs(x0_scene - truth["x"]) < 0.02
        assert abs(result["top_depth_m"] - truth["top_depth_m"]) < 0.03
        # The radius is not checked: on layered soil it carries the model error.
        assert abs(result["fitted_eps_r"] - eps_r) / eps_r < 0.05
        if truth["name"] == "target_0":
            # The numbers 09a prints for this target: the plausibility checks
            # must not move them.
            assert x0_scene - truth["x"] == pytest.approx(0.0002, abs=1e-4)
            assert result["top_depth_m"] - truth["top_depth_m"] == pytest.approx(0.0015, abs=1e-4)


# 7a. Plausibility checks after the final fit.


def test_a_weak_box_with_a_huge_radius_is_not_ok():
    # A 5 m circle seen through a 1 m wide box: the arms barely bend, so the
    # fit is good in RMS and tight in radius, but the radius cannot be read.
    v = 0.10
    record_ns = _hyperbola_ns(2.5, 5.8, 5.0, v)
    data = _bscan([(0.5, record_ns)])
    apex = record_ns.min()
    box = (40.0, (apex - 1.25) / DT_NS, 60.0, (record_ns[40:60].max() + 1.25) / DT_NS)

    result = fit.circles_from_detections(
        data, DT_NS, SPACING_M, [box], fit.eps_from_velocity(v), frequency_mhz=FREQUENCY_MHZ,
        time_reference_ns=T_TX_NS,
    )[0]

    assert result["radius_m"] > 0.5  # half the 1 m box
    assert result["status"] == "radius_unresolved"
    assert result["reason"] == "radius larger than the box"


def test_a_top_on_the_surface_bound_is_a_poor_fit():
    # A box over the direct wave: the flat arrival at the moment of
    # transmission pins the top to the depth bound.
    v = 0.10
    data = _bscan([])
    box = (20.0, (T_TX_NS - 1.25) / DT_NS, 80.0, (T_TX_NS + 1.25) / DT_NS)

    result = fit.circles_from_detections(
        data, DT_NS, SPACING_M, [box], fit.eps_from_velocity(v), frequency_mhz=FREQUENCY_MHZ,
        time_reference_ns=T_TX_NS,
    )[0]

    assert result["top_depth_m"] <= v * DT_NS / 2.0
    assert result["status"] == "poor_fit"
    assert result["reason"] == "top on the surface bound"


def test_reasons_of_the_existing_rules():
    x = np.array([1.9, 2.0, 2.1])
    assert fit.fit_circle(x, fit.model_twt_ns(x, 2.0, 0.8, 0.1, 0.10), 0.10)["reason"] == (
        "fewer than 5 picks"
    )
    x = _line()
    good = fit.fit_circle(x, _noisy(fit.model_twt_ns(x, 2.0, 0.8, 0.1, 0.10)), 0.10, frequency_mhz=400.0)
    assert good["status"] == "ok" and good["reason"] is None
    bad = fit.fit_circle(x, _noisy(fit.model_twt_ns(x, 2.0, 0.8, 0.1, 0.10), sigma_ns=3.0), 0.10,
                         frequency_mhz=400.0)
    assert bad["status"] == "poor_fit" and bad["reason"] == "rms above a quarter period"


# 7b. Time-reference sign.


def test_time_reference_is_the_direct_wave_minus_the_offset_time():
    offset, v = 0.1625, 0.10
    record_ns = _hyperbola_ns(2.5, 0.4, 0.05, v, offset)
    data = _bscan([(0.5, record_ns)], offset_m=offset)
    box = _box(record_ns)

    t_ref = fit.time_reference_ns(data, DT_NS, offset, "raw")
    assert abs(t_ref - T_TX_NS) < 0.1

    result = fit.circles_from_detections(
        data, DT_NS, SPACING_M, [box], fit.eps_from_velocity(v), offset,
        frequency_mhz=FREQUENCY_MHZ,
    )[0]
    assert abs(result["top_depth_m"] - 0.35) < 0.01

    # Same picks with the sign flipped: reference = direct-wave peak + s/c.
    traces, record_picks, _amp, _n = fit.pick_hyperbola(data, DT_NS, box)
    flipped_ref = t_ref + 2.0 * offset / C_M_NS
    x = traces * SPACING_M
    right = fit.fit_circle(x, record_picks - t_ref, v, offset)
    wrong = fit.fit_circle(x, record_picks - flipped_ref, v, offset)
    assert abs(right["top_depth_m"] - 0.35) < 0.01
    assert 0.35 - wrong["top_depth_m"] > 0.03


# 7c. Refinement clipping.


def test_refinement_stays_inside_the_box_limits():
    v = 0.10
    record_ns = _hyperbola_ns(2.5, 0.6, 0.05, v)
    box = _box(record_ns)
    # A strong flat event 2 ns above the box top: outside the half-period margin.
    flat_ns = box[1] * DT_NS - 2.0
    data = _bscan([(0.5, record_ns), (2.0, np.full(N_TRACES, flat_ns))])

    half_ns = 0.5 * 1000.0 / FREQUENCY_MHZ
    limits = (box[1] - half_ns / DT_NS, box[3] + half_ns / DT_NS)
    columns = np.arange(int(box[0]), int(box[2]))
    # A curve 2.75 ns too early, as a poor first fit would give: near the apex
    # its window reaches the flat event, which the limits cut off.
    predicted = record_ns[columns] - 2.75

    free = fit.refine_picks(data, DT_NS, columns, predicted, half_ns)
    _traces, clipped_ns, _amp, edges = fit.refine_picks(
        data, DT_NS, columns, predicted, half_ns, limits=limits, return_edge=True
    )
    assert np.any(np.abs(free[1] - flat_ns) < 0.2)  # without limits it finds the flat event
    samples = clipped_ns / DT_NS
    inside = (samples >= limits[0]) & (samples <= limits[1])
    # Interior picks lie inside the limits. A pick pushed against a limit is an
    # edge pick: its parabola may reach half a sample past it, and it is dropped.
    assert np.all(inside | edges)
    assert np.all(samples >= limits[0] - 0.5) and np.all(samples <= limits[1] + 0.5)
    assert np.all(np.abs(clipped_ns - flat_ns) > 0.5)

    result = fit.circles_from_detections(
        data, DT_NS, SPACING_M, [box], fit.eps_from_velocity(v),
        frequency_mhz=FREQUENCY_MHZ,
    )[0]
    assert result["refine_limits_samples"] == pytest.approx(limits)
    assert abs(result["top_depth_m"] - 0.55) < 0.02


# 7d. Edge picks.


def test_edge_picks_are_marked():
    v = 0.10
    record_ns = _hyperbola_ns(2.5, 0.6, 0.05, v)
    data = _bscan([(0.5, record_ns)], noise=0.0)
    columns = np.arange(30, 71)
    predicted = record_ns[columns].copy()
    # Traces 30-34: the window is 2 ns too early, so the peak lies below it.
    predicted[:5] -= 2.0

    traces, _twt, _amp, edges = fit.refine_picks(
        data, DT_NS, columns, predicted, 1.25, min_rel_amp=0.0, return_edge=True
    )

    assert traces[edges].tolist() == [30.0, 31.0, 32.0, 33.0, 34.0]
    assert not np.any(edges[5:])


def test_edge_picks_are_counted_and_left_out_of_the_final_fit():
    v = 0.10
    record_ns = _hyperbola_ns(2.5, 0.6, 0.05, v)
    data = _bscan([(0.5, record_ns)])
    # Box bottom cuts the flanks: outer columns fall below the clipped window.
    box = _box(record_ns, flank_ns=8.0)
    box = (box[0], box[1], box[2], box[3] - 3.0 / DT_NS)

    result = fit.circles_from_detections(
        data, DT_NS, SPACING_M, [box], fit.eps_from_velocity(v),
        frequency_mhz=FREQUENCY_MHZ, min_rel_amp=0.0,
    )[0]

    assert result["n_edge_picks"] > 0
    assert result["n_picks"] + result["n_edge_picks"] <= result["n_columns"]
    # Edge picks sit off the curve; had they been fitted, the RMS would show it.
    assert result["rms_ns"] < 0.1
    assert abs(result["top_depth_m"] - 0.55) < 0.02


def test_dropping_edge_picks_can_leave_too_few():
    v = 0.10
    record_ns = _hyperbola_ns(2.5, 0.6, 0.05, v)
    data = _bscan([(0.5, record_ns)])
    # A box that holds only the deep flanks: every refined pick hits the limit.
    deep = np.flatnonzero(record_ns > record_ns.min() + 12.0)
    left = deep[deep < 50]
    box = (float(left.min()), record_ns[left].min() / DT_NS - 10.0, float(left.max()) + 1.0,
           record_ns[left].min() / DT_NS + 10.0)

    result = fit.circles_from_detections(
        data, DT_NS, SPACING_M, [box], fit.eps_from_velocity(v),
        frequency_mhz=FREQUENCY_MHZ, free_velocity=False,
    )[0]

    assert result["status"] == "too_few_picks"
    assert np.isnan(result["top_depth_m"])


# 8. Velocity and permittivity.


def test_velocity_and_permittivity_round_trip():
    for eps_r in (1.0, 4.0, 9.0, 25.0, 80.0):
        assert fit.eps_from_velocity(fit.velocity_from_eps(eps_r)) == pytest.approx(eps_r)
    assert fit.velocity_from_eps(9.0) == pytest.approx(0.0999308, rel=1e-6)
    with pytest.raises(ValueError):
        fit.velocity_from_eps(0.5)


def test_a_given_time_reference_replaces_the_estimate():
    v = 0.10
    record_ns = _hyperbola_ns(2.5, 0.8, 0.1, v)
    data = _bscan([(0.5, record_ns)])
    box = _box(record_ns)
    eps_r = fit.eps_from_velocity(v)

    estimated = fit.circles_from_detections(data, DT_NS, SPACING_M, [box], eps_r, frequency_mhz=FREQUENCY_MHZ)[0]
    given = fit.circles_from_detections(
        data, DT_NS, SPACING_M, [box], eps_r, frequency_mhz=FREQUENCY_MHZ, time_reference_ns=T_TX_NS
    )[0]
    shifted = fit.circles_from_detections(
        data, DT_NS, SPACING_M, [box], eps_r, frequency_mhz=FREQUENCY_MHZ, time_reference_ns=T_TX_NS + 1.0
    )[0]

    assert given["time_reference_ns"] == T_TX_NS
    assert abs(given["top_depth_m"] - estimated["top_depth_m"]) < 0.005
    # One ns later reference: two-way time 1 ns shorter, top v * 1 / 2 shallower.
    assert shifted["top_depth_m"] == pytest.approx(given["top_depth_m"] - 0.05, abs=0.005)
