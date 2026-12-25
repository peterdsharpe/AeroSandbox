import warnings

import aerosandbox as asb
import aerosandbox.numpy as np
import matplotlib.pyplot as plt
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


def test_does_not_print_the_log_of_the_solver(capfd):
    asb.AirfoilInviscid(
        airfoil=asb.Airfoil("naca0012").repanel(20),
        op_point=asb.OperatingPoint(velocity=1, alpha=0),
    )
    assert capfd.readouterr().out == ""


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


def test_Cl_does_not_depend_on_velocity_or_chord():
    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil("naca4408").repanel(100).scale(2, 2),
        op_point=asb.OperatingPoint(velocity=10, alpha=5),
    )
    assert a.Cl == pytest.approx(1.0754, abs=0.01)  # From XFoil
    assert a.airfoils[0].Cl == pytest.approx(a.Cl)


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


@pytest.mark.parametrize(
    "name, Cl_xfoil", [("ls417mod", 1.1405), ("sc20714", 1.1643), ("s1223", 2.174)]
)
def test_airfoils_with_thin_or_oblique_trailing_edges(name, Cl_xfoil):
    """Compare with XFoil 6.99, inviscid, at the same coordinates."""
    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil(name).normalize().repanel(100),
        op_point=asb.OperatingPoint(velocity=1, alpha=5),
    )
    assert a.Cl == pytest.approx(Cl_xfoil, abs=0.01)


def test_joukowski_airfoil():
    """Compare with the exact solution, for an airfoil with a cusped trailing edge."""
    center = -0.08 + 0.1j  # Of the circle, which passes through 1
    radius, angle_TE = np.abs(1 - center), np.angle(1 - center)
    z = center + radius * np.exp(1j * (angle_TE + np.linspace(0, 2 * np.pi, 101)))
    z = z + 1 / z
    chord = np.max(z.real) - np.min(z.real)

    a = asb.AirfoilInviscid(
        airfoil=asb.Airfoil("Joukowski", np.stack([z.real, z.imag], axis=1) / chord),
        op_point=asb.OperatingPoint(velocity=1, alpha=5),
    )
    Cl_exact = 8 * np.pi * radius / chord * np.sin(np.radians(5) - angle_TE)
    assert a.Cl == pytest.approx(Cl_exact, rel=0.002)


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


@pytest.mark.parametrize(
    "name", ["naca4412", "s1223"]
)  # Open and closed at the trailing edge
def test_the_shape_and_the_position_can_be_variables(name):
    """An error about the operator `|`, and later one about truth values, used to prevent this."""
    airfoil = asb.Airfoil(name).normalize().repanel(6)

    def analyze(camber_scale, x_flap, **kwargs):
        x, y = airfoil.x(), airfoil.y()
        main = asb.Airfoil("Main", np.stack([x, y * camber_scale], axis=1))
        flap = asb.Airfoil("Flap", np.stack([x_flap + 0.3 * x, 0.3 * y - 0.05], axis=1))
        op_point = asb.OperatingPoint(velocity=20, alpha=5)
        return asb.AirfoilInviscid([main, flap], op_point, **kwargs)

    Cl = analyze(1.1, 1.05).Cl
    opti = asb.Opti()
    camber_scale, x_flap = opti.variable(init_guess=1), opti.variable(init_guess=1.1)
    analysis = analyze(camber_scale, x_flap, opti=opti)
    opti.subject_to([analysis.Cl == Cl, x_flap == 1.05])
    assert opti.solve(verbose=False)(camber_scale) == pytest.approx(1.1)


def test_drawings():
    analysis = asb.AirfoilInviscid(
        asb.Airfoil("naca4412").repanel(20), asb.OperatingPoint(velocity=20, alpha=5)
    )
    analysis.draw_streamlines(res=20, show=False)
    analysis.draw_cp(show=False)
    x, Cp = plt.gca().get_lines()[0].get_data()
    np.testing.assert_array_equal(x, analysis.airfoils[0].x())
    assert Cp.min() < -1 and Cp.max() <= 1  # From the suction peak to the stagnation point


if __name__ == "__main__":
    # pass
    pytest.main()
