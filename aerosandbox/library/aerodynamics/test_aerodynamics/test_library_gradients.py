"""
Checks that functions of the library give the same values with NumPy and CasADi inputs, and that
their automatic gradients agree with finite differences.
"""

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics.viscous import Cd_cylinder, Cf_flat_plate
from aerosandbox.library.costs import jet_transport_direct_operating_cost_analysis
from aerosandbox.library.power_gas import piston_engine_performance
from aerosandbox.library.power_solar import airmass, solar_flux
from aerosandbox.library.power_turboshaft import turboshaft_performance
from aerosandbox.library.propulsion_electric import (
    mass_motor_electric,
    motor_electric_constants,
    motor_electric_performance,
)
from aerosandbox.library.propulsion_propeller import propeller_shaft_power_from_thrust
from aerosandbox.library.propulsion_turbofan import turbofan_performance


def op_point(altitude, velocity, temperature_deviation=0):
    return asb.OperatingPoint(
        asb.Atmosphere(altitude, temperature_deviation=temperature_deviation), velocity
    )


cases = {
    "solar_flux, sun high": (
        lambda t, h: solar_flux(40, 100, t, h, 200, 30),
        (3e3, 5e3),
    ),
    "solar_flux, sun low": (
        lambda t, h: solar_flux(0, 100, t, h, 270, 80),
        (21e3, 18e3),
    ),
    "solar_flux, sun below the horizontal": (
        lambda t, h: solar_flux(0, 100, t, h, 270, 80),
        (22e3, 18e3),
    ),
    "solar_flux, night": (lambda t, h: solar_flux(0, 100, t, h), (40e3, 18e3)),
    "airmass, sun below the horizontal": (airmass, (-2.0, 18e3)),
    "Cd_cylinder, transonic": (Cd_cylinder, (6e5, 0.65)),
    "Cd_cylinder, supersonic": (Cd_cylinder, (6e5, 2.0)),
    "Cf_flat_plate, transitional": (Cf_flat_plate, (5e4,)),
    "Cf_flat_plate, turbulent": (Cf_flat_plate, (1e9,)),
    "mass_motor_electric": (
        lambda P, kv: mass_motor_electric(P, kv, 24, method="ndarc"),
        (600.0, 200.0),
    ),
    "motor_electric_constants": (
        lambda kv, Q: motor_electric_constants(kv, Q)["resistance"],
        (200.0, 2.0),
    ),
    "propeller_shaft_power_from_thrust, hover": (
        lambda T, V: propeller_shaft_power_from_thrust(T, 0.5, V, 1.2),
        (30.0, 0.0),
    ),
    "turbofan_performance, cruise: thrust": (
        lambda h, V, BPR: turbofan_performance(op_point(h, V), 1e5, BPR)["thrust"],
        (11e3, 230.0, 5.0),
    ),
    "turbofan_performance, cruise: fuel flow": (
        lambda h, V, F, throttle: turbofan_performance(op_point(h, V), F, 5, throttle)[
            "fuel_flow"
        ],
        (11e3, 230.0, 1e5, 0.7),
    ),
    "turbofan_performance, static on a hot day": (
        lambda h, V, dT: turbofan_performance(op_point(h, V, dT), 1e5, 5)["fuel_flow"],
        (500.0, 0.0, 17.0),
    ),
    "turboshaft_performance": (
        lambda h, V, P, throttle: turboshaft_performance(op_point(h, V), P, throttle)[
            "fuel_flow"
        ],
        (7e3, 140.0, 2e6, 0.7),
    ),
    "piston_engine_performance": (
        lambda h, V, P, throttle: piston_engine_performance(
            op_point(h, V), P, throttle
        )["fuel_flow"],
        (3e3, 60.0, 1e5, 0.7),
    ),
    "piston_engine_performance, turbocharged": (
        lambda h, h_crit: piston_engine_performance(
            op_point(h, 60.0), 1e5, critical_altitude=h_crit
        )["power"],
        (5.1e3, 5e3),
    ),
    "jet_transport_direct_operating_cost_analysis": (
        lambda m, F, t, fuel: jet_transport_direct_operating_cost_analysis(
            mass_takeoff_max=m,
            mass_landing_max=0.85 * m,
            mass_airframe=0.45 * m,
            price_airframe=500 * m,
            n_engines=2,
            thrust_static_per_engine=F,
            price_per_engine=70 * F,
            n_seats=160,
            flight_time=t,
            fuel_mass=fuel,
            flights_per_year=1e7 / t,
        )["total"],
        (79e3, 120e3, 9e3, 6e3),
    ),
}


@pytest.mark.parametrize("name", cases)
def test_gradient(name):
    function, inputs = cases[name]
    x = cas.MX.sym("x", len(inputs))
    y = function(*[x[i] for i in range(len(inputs))])
    value, gradient = cas.Function("f", [x], [y, cas.gradient(y, x)])(inputs)

    assert float(value) == pytest.approx(function(*inputs), rel=1e-9, abs=1e-12)

    for i, x_i in enumerate(inputs):
        step = 1e-5 * max(abs(x_i), 1)
        shifted = [
            function(*[x_j + sign * step * (i == j) for j, x_j in enumerate(inputs)])
            for sign in (-1, 1)
        ]
        finite_difference = (shifted[1] - shifted[0]) / (2 * step)
        assert float(gradient[i]) == pytest.approx(
            float(finite_difference), rel=1e-4, abs=1e-7 * onp.abs(float(value)) + 1e-9
        )


def test_optimizer_does_not_get_slow_motors_for_free():
    """
    Choose the kv and the size of a motor that turns a propeller shaft at 100 W and 5000 rpm or
    less, so that the battery for one hour and the motor weigh the least.
    """
    opti = asb.Opti()
    rpm = opti.variable(init_guess=3000, lower_bound=300, upper_bound=5000)
    kv = opti.variable(init_guess=300, log_transform=True)
    max_torque = opti.variable(init_guess=0.5, log_transform=True)

    torque = 100 / (rpm * np.pi / 30)
    motor = motor_electric_performance(
        rpm=rpm, torque=torque, kv=kv, **motor_electric_constants(kv, max_torque)
    )
    max_power = 24 * max_torque * kv * np.pi / 30
    mass = (
        mass_motor_electric(max_power, kv, 24, method="ndarc")
        + motor["electrical power"] / 200
    )
    opti.subject_to([motor["voltage"] <= 24, max_torque >= 1.5 * torque])
    opti.minimize(mass)
    sol = opti.solve(verbose=False)

    assert sol(rpm) == pytest.approx(5000, rel=1e-3)
    assert 0.7 < sol(motor["efficiency"]) < 0.95
    assert 0.03 < sol(mass) - sol(motor["electrical power"]) / 200 < 0.3


if __name__ == "__main__":
    pytest.main([__file__])
