"""The AGC/SEC lesson-learned figure runs on the committed data only."""

import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

figure = importlib.import_module("03c_plot_gain_comparison")
plot03a = importlib.import_module("03a_plot_preprocessing")


def test_gain_figure_writes_png(tmp_path):
    out = tmp_path / "gain.png"
    figure.main(["--out", str(out)])
    assert out.stat().st_size > 10_000


def test_agc_lifts_the_late_record_more_than_sec():
    """AGC evens the trace out; SEC keeps the late part weaker than the reflection."""

    for row in (figure.pipe_row(), figure.field_row()):
        split = 0.5 * row["time_ns"][-1]
        agc = figure.late_to_early_ratio(row["agc"], row["time_ns"], split)
        sec = figure.late_to_early_ratio(row["sec"], row["time_ns"], split)
        assert agc > sec


def test_03a_sec_panel_uses_sim_velocity():
    scan = plot03a._load("sim")
    velocity = plot03a.sim_velocity_m_ns()
    panels, *_ = plot03a._process(scan, plot03a._center_hz(scan), False, gain="sec", velocity_m_ns=velocity)
    assert panels[-1][1].startswith("SEC (2 dB/m")
    assert abs(velocity - 0.299792458 / 6 ** 0.5) < 1e-12
