import warnings

import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def test_no_trapz_deprecation_warning():
    """
    AirfoilInviscid internally used asb.numpy.trapz (as a midpoint average), which
    emits a PendingDeprecationWarning on every call. It now computes panel midpoints
    explicitly (bit-identical result). (Regression test.)
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message=".*trapz.*",
            category=PendingDeprecationWarning,
        )
        asb.AirfoilInviscid(
            airfoil=asb.Airfoil("naca0012").repanel(50),
            op_point=asb.OperatingPoint(velocity=1, alpha=0),
        )


def test_airfoil_with_TE_gap():
    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil("naca4408").repanel(100),
        op_point=asb.OperatingPoint(velocity=1, alpha=5),
    )
    assert a.Cl == pytest.approx(1.0754, abs=0.01)  # From XFoil


def test_airfoil_is_not_modified():
    """
    The analysis leaves the airfoil of the caller as it is. (Before, it attached its unknowns to
    it, so that the airfoil could no longer be saved.)
    """
    airfoil = asb.Airfoil("naca4408").repanel(30)
    original = airfoil.deepcopy()
    analysis = asb.AirfoilInviscid(
        airfoil=airfoil, op_point=asb.OperatingPoint(velocity=1, alpha=5)
    )
    assert airfoil == original
    assert analysis.airfoils[0].Cl == pytest.approx(analysis.Cl)


def test_airfoil_symmetric_NACA():
    a = asb.AirfoilInviscid(
        airfoil=[asb.Airfoil("naca0012").repanel(50)],
        op_point=asb.OperatingPoint(
            velocity=1,
            alpha=0,
        ),
    )
    assert a.Cl == pytest.approx(0, abs=1e-8)


def test_airfoil_without_TE_gap():
    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil("e423").repanel(100),
        op_point=asb.OperatingPoint(velocity=1, alpha=5),
    )
    assert a.Cl == pytest.approx(1.9304, abs=0.01)  # From XFoil


def test_airfoil_multielement():
    asb.AirfoilInviscid(
        airfoil=[
            asb.Airfoil("e423").repanel(n_points_per_side=50),
            asb.Airfoil("naca6408")
            .repanel(n_points_per_side=25)
            .scale(0.4, 0.4)
            .rotate(np.radians(-20))
            .translate(0.9, -0.05),
        ],
        op_point=asb.OperatingPoint(velocity=1, alpha=5),
    )


def test_airfoil_ground_effect():
    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil("naca4408").repanel(100).translate(0, 0.2),
        op_point=asb.OperatingPoint(velocity=1, alpha=0),
        ground_effect=True,
    )
    assert a.calculate_velocity(0, 0)[1] == pytest.approx(0)


def test_kulfan_airfoil():
    """
    A KulfanAirfoil, whose `TE_thickness` is a number rather than a method, can be analyzed.
    (Regression test for issue #192; only sets the problem up, as solving it is slow.)
    """
    asb.AirfoilInviscid(
        airfoil=asb.KulfanAirfoil("naca4408"),
        op_point=asb.OperatingPoint(velocity=1, alpha=5),
        ground_effect=True,
        opti=asb.Opti(),
    )


if __name__ == "__main__":
    # pass
    pytest.main()
