"""Migration focuses a diffraction at its point; the chain runs any subset of steps."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

migration = importlib.import_module("09c_migration")
processing = importlib.import_module("02b_preprocessing")
render = importlib.import_module("05a_render_synthetic")

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SCENE = ROOT / "data" / "sample" / "sim" / "field_400mhz_seed182.npz"

# Point diffractor: 400 MHz Ricker, v = 0.1 m/ns, 0.8 m deep under trace 40.
FREQUENCY_MHZ = 400.0
DT_NS = 0.1
N_SAMPLES = 400
N_TRACES = 81
SPACING_M = 0.05
V_M_NS = 0.10
APEX_TRACE = 40
DEPTH_M = 0.8
APEX_SAMPLE = 2.0 * DEPTH_M / V_M_NS / DT_NS


def _diffraction(noise=0.0, seed=0):
    t_ns = np.arange(N_SAMPLES)[:, None] * DT_NS
    x_m = np.arange(N_TRACES)[None, :] * SPACING_M
    arrival = 2.0 * np.hypot(DEPTH_M, x_m - APEX_TRACE * SPACING_M) / V_M_NS
    arg = (np.pi * FREQUENCY_MHZ * 1e-3 * (t_ns - arrival)) ** 2
    data = (1.0 - 2.0 * arg) * np.exp(-arg)
    return data + np.random.default_rng(seed).normal(0.0, noise, data.shape)


def _focus(section, velocity):
    whole = (0, 0, N_TRACES, N_SAMPLES - 1)
    return migration.focus_points(section, DT_NS, SPACING_M, velocity, [whole])[0]


def _sample_scene():
    with np.load(SAMPLE_SCENE, allow_pickle=False) as archive:
        return archive["data"], float(archive["dt"]), float(archive["frequency"])


# Migration.


def test_stolt_focuses_a_point_diffractor():
    focus = _focus(migration.stolt_migrate(_diffraction(noise=0.01), DT_NS, SPACING_M, V_M_NS), V_M_NS)

    assert abs(focus["time_ns"] / DT_NS - APEX_SAMPLE) <= 1.0
    assert abs(focus["x_m"] / SPACING_M - APEX_TRACE) <= 1.0
    assert focus["depth_m"] == pytest.approx(DEPTH_M, abs=V_M_NS * DT_NS / 2)


def test_stolt_and_kirchhoff_agree():
    data = _diffraction()
    stolt = _focus(migration.stolt_migrate(data, DT_NS, SPACING_M, V_M_NS), V_M_NS)
    kirchhoff = _focus(migration.kirchhoff_migrate(data, DT_NS, SPACING_M, V_M_NS), V_M_NS)

    assert abs(stolt["time_ns"] - kirchhoff["time_ns"]) / DT_NS <= 2.0
    assert abs(stolt["x_m"] - kirchhoff["x_m"]) / SPACING_M <= 2.0


def test_a_wrong_velocity_smears_the_focus():
    data = _diffraction()
    right = _focus(migration.stolt_migrate(data, DT_NS, SPACING_M, V_M_NS), V_M_NS)
    fast = _focus(migration.stolt_migrate(data, DT_NS, SPACING_M, 1.2 * V_M_NS), 1.2 * V_M_NS)

    assert fast["amplitude"] <= 0.8 * right["amplitude"]


def test_depth_axis_is_half_the_velocity_times_time():
    depth = migration.time_to_depth_axis(5, 0.5, 0.1)
    assert depth.tolist() == pytest.approx([0.0, 0.025, 0.05, 0.075, 0.1])


# The chain.


def test_run_chain_with_every_step_is_the_web_chain_bit_for_bit():
    data, dt, frequency = _sample_scene()
    expected, picks, _windows = render.process_scene_array(data, dt, frequency)

    for result, info in (
        processing.run_chain(data, dt, frequency),
        processing.run_chain(data, dt, frequency, gain_method="agc"),
    ):
        assert result.dtype == expected.dtype
        assert np.array_equal(result, expected)
        assert np.array_equal(info["time_zero_picks"], picks)
        assert info["steps_run"] == list(processing.CHAIN_STEPS)
        assert info["gain_method"] == "agc"


def test_run_chain_without_gain_differs_only_in_gain():
    data, dt, frequency = _sample_scene()
    expected, _picks, windows = render.process_scene_array(data, dt, frequency)

    no_gain, info = processing.run_chain(data, dt, frequency, steps=processing.CHAIN_STEPS[:-1])

    assert info["steps_skipped"] == ["gain"]
    assert "gain_method" not in info
    assert not np.array_equal(no_gain, expected)
    assert np.array_equal(processing.gain_agc(no_gain, dt, windows["agc_ns"]), expected)


def test_image_kind_never_runs_time_zero():
    image = np.random.default_rng(0).integers(0, 255, (64, 32)).astype(np.float64)

    _out, info = processing.run_chain(image, 1e-10, 4e8, kind="image")

    assert info["steps_skipped"] == ["time_zero"]
    assert info["steps_run"] == ["dewow", "background", "bandpass", "gain"]
    assert info["time_zero_picks"] is None


# SEC gain.


def test_gain_sec_curve():
    dt, frequency, v = 1e-10, 4e8, 0.1
    n_samples = 2000
    data = np.ones((n_samples, 3))
    data[:, 1] = 2.0
    out = processing.gain_sec(data, dt, v, attenuation_db_m=5.0, max_gain_db=40.0, frequency_hz=frequency)
    curve = out[:, 0]
    t_ns = np.arange(n_samples) * dt * 1e9
    t_ref = 1e9 / frequency

    assert np.all(curve[t_ns < t_ref] == 1.0)
    assert np.all(np.diff(curve[t_ns >= t_ref]) >= 0.0)
    assert curve.max() == pytest.approx(10 ** (40.0 / 20.0))
    assert curve[-1] == pytest.approx(100.0)
    # One curve for every trace: relative amplitudes between traces are kept.
    assert np.array_equal(out[:, 1], 2.0 * curve)
    assert np.array_equal(out[:, 0], out[:, 2])


def test_gain_sec_needs_a_reference_time():
    with pytest.raises(ValueError):
        processing.gain_sec(np.ones((10, 2)), 1e-10, 0.1)


def test_attenuation_from_soil():
    assert processing.attenuation_db_m_from_soil(10.0, 4.0) == pytest.approx(8.45)
    assert processing.attenuation_db_m_from_soil(0.0, 9.0) == 0.0
    with pytest.raises(ValueError):
        processing.attenuation_db_m_from_soil(1.0, 0.5)


def test_run_chain_reports_sec_parameters():
    data, dt, frequency = _sample_scene()
    _out, info = processing.run_chain(data, dt, frequency, gain_method="sec", velocity_m_ns=0.11)
    assert info["gain_method"] == "sec"
    assert info["sec"]["t_ref_ns"] == pytest.approx(2.5)
    assert info["sec"]["attenuation_db_m"] == 2.0
    with pytest.raises(ValueError):
        processing.run_chain(data, dt, frequency, gain_method="sec")
