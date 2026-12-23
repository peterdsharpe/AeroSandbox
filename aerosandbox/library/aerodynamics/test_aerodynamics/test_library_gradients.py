"""
Checks that functions of the library give the same values with NumPy and CasADi inputs, and that
their automatic gradients agree with finite differences.
"""

import casadi as cas
import numpy as onp
import pytest

from aerosandbox.library.aerodynamics.viscous import Cd_cylinder, Cf_flat_plate
from aerosandbox.library.power_solar import airmass, solar_flux
from aerosandbox.library.propulsion_propeller import propeller_shaft_power_from_thrust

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
    "propeller_shaft_power_from_thrust, hover": (
        lambda T, V: propeller_shaft_power_from_thrust(T, 0.5, V, 1.2),
        (30.0, 0.0),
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


if __name__ == "__main__":
    pytest.main([__file__])
