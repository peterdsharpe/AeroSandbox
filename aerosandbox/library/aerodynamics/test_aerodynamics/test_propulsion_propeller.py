import runpy

import matplotlib
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox.library import propulsion_propeller
from aerosandbox.library.propulsion_propeller import (
    mass_gearbox,
    mass_hpa_propeller,
    propeller_shaft_power_from_thrust,
)


def test_mass_gearbox():
    """
    The fit of version 4.3 at one point, and the data of NASA/TM-2009-215680 around beta = 11: 14
    gearboxes of 800 to 1500 lb, with a mean of 1200 lb (`studies/GearboxMassFits`). The mass
    depends on the output torque more than on the speed of the input.
    """
    mass = mass_gearbox(power=3000, rpm_in=6000, rpm_out=600)
    assert mass == pytest.approx(1.315036, rel=1e-6)
    assert mass_gearbox(power=3000, rpm_in=6000, rpm_out=300) > 1.5 * mass
    assert mass < mass_gearbox(power=3000, rpm_in=12000, rpm_out=600) < 1.2 * mass

    # beta = (power / rpm_out)^0.75 * (rpm_in / rpm_out)^0.15, in horsepower
    power = 200 * 11 ** (1 / 0.75) * u.hp
    assert mass_gearbox(power, rpm_in=200, rpm_out=200) == pytest.approx(
        1200 * u.lbm, rel=0.1
    )


def test_mass_hpa_propeller():
    """
    The propeller of a paramotor on which the model is based: 0.495 kg, for 1.25 m and 20 hp. That of
    the Daedalus: 3.44 m, 178 N of thrust at 8.2 m/s, and about 0.8 kg (the weight noted in the
    module's `__main__` block). A variable pitch adds 216.8 g to a propeller of 800 g (Cruz, "Weight
    Analysis of the Daedalus Human Powered Aircraft").
    """
    mass = mass_hpa_propeller(1.25, 20 * u.hp)
    assert mass == pytest.approx(0.495, rel=0.06)
    assert mass_hpa_propeller(2.5, 20 * u.hp) == pytest.approx(2**1.6 * mass)
    assert mass_hpa_propeller(1.25, 60 * u.hp) == pytest.approx(9 * 0.495, rel=1e-3)
    assert mass_hpa_propeller(diameter=3.4442, max_power=177.93 * 8.2) == pytest.approx(
        0.8, rel=0.25
    )
    assert mass_hpa_propeller(
        1.25, 20 * u.hp, include_variable_pitch_mechanism=True
    ) == pytest.approx((800 + 216.8) / 800 * mass)


def test_demo_block_runs():
    """
    Regression test: the __main__ demo block used style.use('seaborn'), an
    alias removed in matplotlib 3.8 (renamed 'seaborn-v0_8'), so running the
    module as a script crashed with OSError.
    """
    with matplotlib.rc_context():
        runpy.run_path(propulsion_propeller.__file__, run_name="__main__")


def test_propeller_shaft_power_in_hover():
    """
    In hover, momentum theory gives P = T^1.5 / sqrt(2 rho A) (Leishman, "Principles of
    Helicopter Aerodynamics", Chapter 2). Floats used to raise a ZeroDivisionError,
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
    velocity v satisfies T = 2 rho A (V + v) v (same source).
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
