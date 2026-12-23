import os
import subprocess
import sys
from pathlib import Path

import pytest

import aerosandbox as asb
import aerosandbox.library
import aerosandbox.numpy as np
from aerosandbox.library.propulsion_propeller import (
    mass_gearbox,
    mass_hpa_propeller,
    propeller_shaft_power_from_thrust,
)

LIBRARY_DIR = Path(aerosandbox.library.__file__).parent


def test_mass_gearbox():
    assert mass_gearbox(power=3000, rpm_in=6000, rpm_out=600) == pytest.approx(
        1.315036029805168
    )


def test_mass_hpa_propeller_daedalus():
    """
    The Daedalus propeller: 3.44 m, 178 N of thrust at 8.2 m/s, and about 0.8 kg (the weight
    noted in the module's `__main__` block).
    """
    assert mass_hpa_propeller(diameter=3.4442, max_power=177.93 * 8.2) == pytest.approx(
        0.8, rel=0.25
    )


def test_demo_block_runs():
    """
    Regression test: the __main__ demo block used style.use('seaborn'), an
    alias removed in matplotlib 3.8 (renamed 'seaborn-v0_8'), so running the
    module as a script crashed with OSError.
    """
    pytest.importorskip("matplotlib")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    result = subprocess.run(
        [sys.executable, str(LIBRARY_DIR / "propulsion_propeller.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_propeller_shaft_power_in_hover():
    """
    In hover, momentum theory gives P = T^1.5 / sqrt(2 rho A) (Leishman, "Principles of
    Helicopter Aerodynamics", 2nd Ed., Eq. 2.14). Floats used to raise a ZeroDivisionError,
    and arrays to give NaN.
    """
    thrust, area, rho = 100.0, 1.0, 1.225
    ideal_hover_power = thrust**1.5 / (2 * rho * area) ** 0.5

    for airspeed in [0.0, np.array([0.0, 0.0])]:
        assert propeller_shaft_power_from_thrust(
            thrust, area, airspeed, rho, propeller_coefficient_of_performance=1
        ) == pytest.approx(ideal_hover_power)


def test_propeller_shaft_power_in_forward_flight():
    """
    Momentum theory: power is thrust times the velocity at the disc, V + v, where the induced
    velocity v satisfies T = 2 rho A (V + v) v (Leishman, Sec. 2.13).
    """
    V, v, area, rho = 30.0, 4.0, 2.0, 1.0
    thrust = 2 * rho * area * (V + v) * v
    assert propeller_shaft_power_from_thrust(
        thrust, area, V, rho, propeller_coefficient_of_performance=0.8
    ) == pytest.approx(thrust * (V + v) / 0.8)


def test_propeller_shaft_power_is_differentiable_in_hover():
    opti = asb.Opti()
    thrust = opti.variable(init_guess=50)
    airspeed = opti.variable(init_guess=5, lower_bound=0)
    power = propeller_shaft_power_from_thrust(thrust, 1.0, airspeed, 1.225)
    opti.subject_to(thrust >= 100)
    opti.minimize(power)
    sol = opti.solve(verbose=False)
    assert sol(airspeed) == pytest.approx(0, abs=1e-4)
    assert sol(power) == pytest.approx(100**1.5 / (2 * 1.225) ** 0.5 / 0.8, rel=1e-4)


if __name__ == "__main__":
    pytest.main([__file__])
