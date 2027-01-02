"""Run every example script, and compare its key results with known values."""

import runpy
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")

# For each script: names of variables, and the values they should have at the end.
EXPECTED = {
    "choose_airfoil.py": {"CD": [0.00738, 0.0113], "CD_plate": [0.00479, 0.00563]},
    "glide_into_headwind.py": {"speed_wind": 31.2, "distance_wind": 25250},
    "hand_launched_glider.py": {"wing_area": 0.273, "sink_rate": 0.306},
    "minimum_time_climb.py": {"climb_time": 541.7, "simulated_altitude": 10000},
    "range_and_fuel.py": {"breguet": 1293e3, "trip_used": 49.9},
    "size_electric_uav.py": {"span": 2.34, "total_mass": 4.07, "check_drag": 2.24},
    "flying_wing_center_of_gravity.py": {"x_cg": 0.177, "x_np": 0.197},
    "motor_propeller_battery.py": {"shaft_power": 63.4, "cells": 3},
    # The neutral points of these two moved 1.3-1.9% of the chord forward with AeroBuildup's 5.0 wake model: the
    # downwash gradient at the tail is 0.375, against 0.378 for a converged vortex lattice with the same 2 pi sections,
    # where the model before had 0.346. The vortex lattice's neutral point lies 0.7% of the chord further back still,
    # mostly from the wing's aerodynamic center.
    "stability_and_static_margin.py": {"x_np": 0.696, "x_np_forward": 0.658},
    "trim_and_dynamic_modes.py": {"static_margin": 0.0987, "period": 33.6},
    "requirements_and_review.py": {"sink_rate": 0.383, "tail_chord": 0.0745, "spiral": 0.145},
    "swept_wing_lift_distribution.py": {
        "CL": 0.581,
        "span_efficiency": 0.968,
        "alpha_stall": 14.9,
    },
}

FOLDER = Path(__file__).parents[1] / "aerosandbox/.agents/skills/aerosandbox/examples"


def test_every_script_is_tested():
    assert {path.name for path in FOLDER.glob("*.py")} == set(EXPECTED)


@pytest.mark.parametrize("script", EXPECTED)
def test_example(script, monkeypatch, tmp_path):
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.chdir(tmp_path)  # What a script writes, such as its records, goes there
    variables = runpy.run_path(str(FOLDER / script), run_name="__main__")
    plt.close("all")

    # `sol` gives optimization variables their values, and leaves numbers as they are.
    sol = variables.get("sol", lambda x: x)
    for name, expected in EXPECTED[script].items():
        assert sol(variables[name]) == pytest.approx(expected, rel=0.03), name


if __name__ == "__main__":
    pytest.main([__file__])
