"""Circles on parallel lines become a pipe in plan; a lone circle stays a point."""

import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

plan = importlib.import_module("10a_plan_view")


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    circles, lines = plan.run_demo(circles_path=tmp_path_factory.mktemp("plan") / "circles.csv")
    points, chains, max_link = plan.build_plan_view(circles, lines)
    return points, chains, lines, max_link


def test_demo_links_the_pipe_with_the_right_orientation_and_depth(demo):
    points, chains, _lines, max_link = demo
    linear = [chain for chain in chains if len(chain) > 1]

    assert max_link == pytest.approx(2.0)  # twice the 1 m line spacing
    assert len(linear) == 1
    pipe = linear[0]
    assert len({points[i]["line"] for i in pipe}) == plan.DEMO["n_lines"]
    true_azimuth = (90.0 - plan.DEMO["pipe_angle_deg"]) % 180.0
    assert abs(plan.feature_azimuth_deg(points, pipe) - true_azimuth) < 5.0
    depth = np.mean([points[i]["top_depth_m"] for i in pipe])
    assert abs(depth - plan.DEMO["pipe_top_depth_m"]) < 0.05


def test_demo_boulder_stays_a_point(demo):
    points, chains, _lines, _max_link = demo
    singles = [points[chain[0]] for chain in chains if len(chain) == 1]

    assert len(singles) == 1
    boulder = singles[0]
    assert boulder["line"] == "L4"
    assert boulder["easting_m"] == pytest.approx(plan.DEMO["boulder_m"][0], abs=0.05)


def test_crossing_angle_from_velocities():
    assert plan.crossing_angle_deg(0.1, 0.1 / math.sin(math.radians(60)))[0] == pytest.approx(60.0)
    assert plan.crossing_angle_deg(0.1, 0.09) == (90.0, "clipped")
    theta, flag = plan.crossing_angle_deg(0.1, float("nan"))
    assert np.isnan(theta) and flag == "free_fit_failed"
    assert plan.crossing_angle_deg(0.1, 0.12, status="too_few_picks")[1] == "free_fit_failed"


def test_a_link_against_the_crossing_angle_is_refused():
    lines = plan.grid_lines(
        [{"name": n, "start_x_m": 0, "start_y_m": y, "azimuth_deg": 90, "trace_spacing_m": 0.05,
          "length_m": 8} for n, y in (("A", 0.0), ("B", 1.0))]
    )
    # Two circles straight across from each other: the link crosses the lines at 90 deg.
    circle = {"top_depth_m": 0.8, "centre_depth_m": 0.85, "radius_m": 0.05, "status": "ok",
              "velocity_m_ns": 0.1, "x0_m": 4.0}
    square = [dict(circle, line="A", fitted_velocity_m_ns=0.1), dict(circle, line="B", fitted_velocity_m_ns=0.1)]
    oblique = [dict(c, fitted_velocity_m_ns=0.1 / math.sin(math.radians(45))) for c in square]

    _p, chains, _l = plan.build_plan_view(square, lines)
    assert len(chains) == 1
    _p, chains, _l = plan.build_plan_view(oblique, lines)
    assert len(chains) == 2


def test_projection_distance_of_two_known_points():
    # 0.01 deg of latitude along a meridian is 1111.0 m at 39.66 N (WGS 84).
    lat = np.array([39.66, 39.67])
    lon = np.array([-74.27, -74.27])
    easting, northing, epsg = plan.project_lonlat(lon, lat)
    distance = math.hypot(easting[1] - easting[0], northing[1] - northing[0])

    assert epsg == 32618
    assert distance == pytest.approx(1110.98, rel=0.01)

    # 0.01 deg of longitude along the parallel is 856.5 m at 39.66 N.
    easting, northing, _ = plan.project_lonlat(np.array([-74.28, -74.27]), np.array([39.66, 39.66]))
    assert math.hypot(easting[1] - easting[0], northing[1] - northing[0]) == pytest.approx(856.5, rel=0.01)


def test_gnss_lines_from_the_coordinate_file_format(tmp_path):
    path = tmp_path / "TraceCoordinates.txt"
    path.write_text(
        "Line\tTrace\tN.Latitude\tW.Longitude\n"
        "A\t1\t39.66\t-74.27\n"
        "A\t11\t39.6601\t-74.27\n",
        encoding="utf-8",
    )
    line = plan.gnss_lines(path)["A"]

    assert line["crs"] == "EPSG:32618"
    assert len(line["easting_m"]) == 11
    step = np.hypot(np.diff(line["easting_m"]), np.diff(line["northing_m"]))
    assert step == pytest.approx(np.full(10, 1.111), rel=0.01)
    assert line["trace_spacing_m"] == pytest.approx(1.111, rel=0.01)
