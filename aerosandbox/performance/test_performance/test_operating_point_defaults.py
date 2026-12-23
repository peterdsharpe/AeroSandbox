import warnings

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def test_default_atmospheres_are_not_shared():
    ### Regression test: the default Atmosphere used to be a single shared
    ### instance evaluated at import time, so mutating one OperatingPoint's
    ### atmosphere silently corrupted all other default-constructed instances.
    op1 = asb.OperatingPoint()
    op2 = asb.OperatingPoint()

    assert op1.atmosphere is not op2.atmosphere

    op1.atmosphere.altitude = 10000
    assert op2.atmosphere.altitude == 0


def test_default_atmosphere_is_sea_level():
    for op in [
        asb.OperatingPoint(),
        asb.OperatingPoint(atmosphere=None),
    ]:
        assert op.atmosphere.altitude == 0
        assert op.atmosphere.pressure() == pytest.approx(101325, rel=1e-3)


def test_indicated_airspeed():
    """
    By definition, this is the airspeed that has the same impact pressure at sea level in the standard atmosphere.
    """
    altitude = np.array([0, 0, 3000, 10668, 10668])
    mach = np.array([0.2, 0.95, 0.3, 0.78, 0.9])
    atmosphere = asb.Atmosphere(altitude=altitude, method="isa")
    op_point = asb.OperatingPoint(atmosphere, mach * atmosphere.speed_of_sound())
    airspeed = op_point.indicated_airspeed()

    ### At sea level, it is the true airspeed.
    assert airspeed[:2] == pytest.approx(op_point.velocity[:2], rel=1e-9)

    ### Elsewhere, the impact pressures are the same.
    at_sea_level = asb.OperatingPoint(
        asb.Atmosphere(altitude=0, method="isa"), airspeed
    )
    assert (
        at_sea_level.total_pressure() - at_sea_level.atmosphere.pressure()
    ) == pytest.approx(op_point.total_pressure() - atmosphere.pressure())

    ### Mach 0.78 at 35,000 ft is 264.4 knots, by hand from the standard atmosphere and the isentropic relations. The
    ### previous formula, for incompressible flow, gave 269.7 knots.
    assert airspeed[3] / 0.514444 == pytest.approx(264.4, abs=0.1)


def test_indicated_airspeed_gradient():
    def derivative(velocity):
        v = cas.MX.sym("v")
        op_point = asb.OperatingPoint(asb.Atmosphere(altitude=5000), v)
        gradient = cas.gradient(op_point.indicated_airspeed(), v)
        return float(cas.Function("gradient", [v], [gradient])(velocity))

    def airspeed(velocity):
        return asb.OperatingPoint(
            asb.Atmosphere(altitude=5000), velocity
        ).indicated_airspeed()

    assert derivative(200) == pytest.approx(
        (airspeed(200.01) - airspeed(199.99)) / 0.02, rel=1e-6
    )
    assert np.isfinite(derivative(0))  # Used to be NaN
    assert airspeed(0) == pytest.approx(0)


def test_array_conversion_without_warning():
    """NumPy 2 passes `copy` to `__array__()`, and warns if that does not accept it."""
    op_point = asb.OperatingPoint(velocity=np.array([1, 2]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert onp.array(op_point).item() is op_point


if __name__ == "__main__":
    pytest.main([__file__])
