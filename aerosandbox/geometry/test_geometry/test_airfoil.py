from aerosandbox.geometry.airfoil import Airfoil
import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


@pytest.fixture
def naca4412():
    return Airfoil("naca4412")


@pytest.fixture
def e216():
    a = Airfoil("e216")
    assert a.n_points() == 61
    return a


def test_import_aerosandbox_without_plotly():
    """
    plotly is an optional dependency (only included in the `[full]` extra), so importing aerosandbox must succeed
    even when plotly is not installed. This runs in a subprocess with an import hook that simulates a missing plotly.
    """
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import sys
        import importlib.abc

        class BlockPlotly(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "plotly" or name.startswith("plotly."):
                    raise ModuleNotFoundError(f"No module named {name!r} (simulated)")

        sys.meta_path.insert(0, BlockPlotly())

        import aerosandbox  # Should not require plotly
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=os.environ,
    )
    assert result.returncode == 0, (
        f"`import aerosandbox` failed when plotly was unavailable:\n{result.stderr}"
    )


def test_fake_airfoil():
    """
    Tests what happens when you create an airfoil that's not in the UIUC database, and you don't supply coordinates.
    """
    with pytest.warns(UserWarning):
        a = Airfoil("dae12")
    assert a.coordinates is None
    assert a.n_points() == 0


def test_coordinates_2xN_input(naca4412):
    """
    A 2xN coordinate array should be transposed into the Nx2 convention (not silently corrupted).
    """
    af = Airfoil("transposed", coordinates=naca4412.coordinates.T)
    assert np.all(af.coordinates == naca4412.coordinates)


def test_coordinates_list_input(naca4412):
    """
    A list of [x, y] pairs is a natural array-like input, and should be accepted (not silently discarded).
    """
    af = Airfoil("from_list", coordinates=naca4412.coordinates.tolist())
    assert af.coordinates is not None
    assert np.allclose(af.coordinates, naca4412.coordinates)


def test_coordinates_invalid_shape_input():
    """
    Arrays that can't be interpreted as [x, y] coordinates should raise an explicit ValueError.
    """
    with pytest.raises(ValueError):
        Airfoil("bad", coordinates=np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        Airfoil("bad", coordinates=np.ones((5, 3)))


def test_TE_angle(naca4412):
    # Reference value computed independently via arccos(u . l / (|u| |l|)) on the two trailing-edge vectors.
    assert naca4412.TE_angle() == pytest.approx(15.83513080570146, abs=1e-6)


def test_TE_angle_hand_computed():
    """
    Builds a wedge-like "airfoil" whose trailing-edge half-angles are arctan(0.1 / 0.5) each, so the total TE angle
    is exactly 2 * atan2(0.1, 0.5). (Regression test for a dot-product typo in TE_angle().)
    """
    af = Airfoil(
        name="wedge",
        coordinates=np.array(
            [
                [1.0, 0.0],
                [0.5, 0.1],
                [0.0, 0.0],
                [0.5, -0.1],
                [1.0, 0.0],
            ]
        ),
    )
    expected_TE_angle = 2 * np.degrees(np.arctan2(0.1, 0.5))
    assert af.TE_angle() == pytest.approx(expected_TE_angle, abs=1e-12)


def test_local_thickness(e216):
    assert e216.local_thickness(0.5) == pytest.approx(0.08730287761717835)


def test_LE_index(e216):
    assert e216.LE_index() == 32


def test_repanel(naca4412):
    naca4412 = naca4412.repanel(n_points_per_side=300)
    assert naca4412.n_points() == 599


def test_containts_points(naca4412):
    assert naca4412.contains_points(x=0.5, y=0)
    assert np.all(
        naca4412.contains_points(x=np.array([0.5, 0.5]), y=np.array([0, -0.1]))
        == np.array([True, False])
    )
    shape = (1, 2, 3, 4)
    x_points = np.random.randn(*shape)
    y_points = np.random.randn(*shape)
    contains = naca4412.contains_points(x_points, y_points)
    assert shape == contains.shape


def test_add_control_surface_on_normal_airfoil(naca4412):
    """
    add_control_surface() should work on a normally-constructed Airfoil (which has no CL/CD/CM_function
    attributes), without raising AttributeError or emitting a spurious DeprecationWarning.
    """
    import warnings

    for modify_polars in [True, False]:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            afd = naca4412.add_control_surface(
                deflection=10, modify_polars=modify_polars
            )
        assert afd.coordinates is not None
        # The trailing edge should have moved down for a positive (downward) deflection:
        assert afd.coordinates[0, 1] < naca4412.coordinates[0, 1]


def test_add_control_surface_with_polar_functions():
    """
    If the Airfoil has polar functions (deprecated constructor path), add_control_surface() should carry them
    over, shifted by the deflection-induced effective alpha change.
    """
    import warnings

    with pytest.warns(DeprecationWarning):
        af = Airfoil(
            "naca0012",
            CL_function=lambda alpha, Re, mach=0, deflection=0: 0.1 * alpha,
            CD_function=lambda alpha, Re, mach=0, deflection=0: 0.01,
            CM_function=lambda alpha, Re, mach=0, deflection=0: 0.001 * alpha,
        )

    deflection = 10
    hinge_point_x = 0.75

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        afd = af.add_control_surface(
            deflection=deflection, hinge_point_x=hinge_point_x
        )

    dalpha = deflection * (1 - np.maximum(0, hinge_point_x + 1e-16) ** 2.751428551177291)
    assert afd.CL_function(alpha=2, Re=1e6, mach=0) == pytest.approx(0.1 * (2 + dalpha))
    assert afd.CM_function(alpha=2, Re=1e6, mach=0) == pytest.approx(
        0.001 * (2 + dalpha)
    )

    # With modify_polars=False, the polar functions should be carried over unmodified.
    afd2 = af.add_control_surface(deflection=deflection, modify_polars=False)
    assert afd2.CL_function(alpha=2, Re=1e6, mach=0) == pytest.approx(0.1 * 2)


def test_optimize_through_control_surface_deflections():
    af = Airfoil("naca0001")

    opti = asb.Opti()

    d = opti.variable(init_guess=5, lower_bound=-90, upper_bound=90)

    afd = af.add_control_surface(deflection=d, hinge_point_x=0.75)

    opti.minimize((afd.coordinates[0, 1] - 0.2) ** 2)

    sol = opti.solve()
    # print(sol(d))
    # sol(afd).draw()

    assert sol(d) == pytest.approx(np.arcsind(-0.2 / 0.25), abs=5)


def test_optimize_through_control_surface_deflections_for_CL():
    af = Airfoil("naca0012")
    af.coordinates = af.coordinates[::5, :]

    opti = asb.Opti()

    d = opti.variable(init_guess=5, lower_bound=-90, upper_bound=90)

    aero = af.get_aero_from_neuralfoil(
        alpha=0,
        Re=1e6,
        mach=0,
        control_surfaces=[asb.ControlSurface(deflection=d, hinge_point=0.75)],
    )

    opti.minimize((aero["CL"] - 0.5) ** 2)

    sol = opti.solve()

    assert sol(d) == pytest.approx(8.34, abs=1)


def neuralfoil_coefficients(airfoil, alpha, Re=1e6):
    """NeuralFoil's CL, CD, and CM, where CM is about (0.25, 0) in the airfoil's coordinates."""
    aero = airfoil.get_aero_from_neuralfoil(alpha=alpha, Re=Re)
    return np.array([aero[key].item() for key in ["CL", "CD", "CM"]])


@pytest.mark.parametrize(
    "rotation, dx, dy, CM_xfoil",
    [
        (0, 0, 0, -0.0905),
        (0, 0.25, 0, -0.4087),
        (0, 0, -0.5, -0.0023),
        (-5, 0, 0.5, -0.1526),
    ],
)
def test_neuralfoil_moment_of_moved_airfoil_matches_xfoil(rotation, dx, dy, CM_xfoil):
    """Compare with XFoil 6.99, given the same coordinates (Re = 1e6, alpha = 8 deg)."""
    airfoil = asb.Airfoil("naca4412").rotate(np.radians(rotation)).translate(dx, dy)
    CM = neuralfoil_coefficients(airfoil, alpha=8)[2]
    assert CM == pytest.approx(CM_xfoil, abs=0.01)


def test_neuralfoil_coefficients_do_not_depend_on_how_the_airfoil_is_drawn():
    """
    Turning the airfoil and the wind together about the moment reference point, (0.25, 0), or
    enlarging the airfoil about it at the same chord Reynolds number, must change nothing.
    """
    airfoil = asb.Airfoil("naca4412").translate(0.3, -0.4)
    expected = neuralfoil_coefficients(airfoil, alpha=8)

    turned = airfoil.rotate(np.radians(-8), x_center=0.25)
    assert neuralfoil_coefficients(turned, alpha=0) == pytest.approx(
        expected, abs=1e-4
    )

    enlarged = airfoil.translate(-0.25, 0).scale(2, 2).translate(0.25, 0)
    assert neuralfoil_coefficients(enlarged, alpha=8, Re=0.5e6) == (
        pytest.approx(expected, abs=1e-4)
    )


@pytest.mark.parametrize("AirfoilClass", [asb.Airfoil, asb.KulfanAirfoil])
def test_neuralfoil_results_have_the_shape_of_the_inputs(AirfoilClass):
    airfoil = AirfoilClass("naca4412")
    flap = asb.ControlSurface(deflection=5)

    aero = airfoil.get_aero_from_neuralfoil(alpha=5, Re=1e6, control_surfaces=[flap])
    assert all(np.ndim(value) == 0 for value in aero.values())
    assert f"{aero['CL']:.3f}" == f"{float(aero['CL']):.3f}"

    for alpha in (np.array([5.0]), np.linspace(0, 5, 3)):
        aero = airfoil.get_aero_from_neuralfoil(alpha=alpha, Re=1e6)
        assert all(np.shape(value) == np.shape(alpha) for value in aero.values())


def test_indexing_a_scalar_result_is_deprecated():
    """Before version 4.3.0, such results were arrays of length 1."""
    CL = asb.Airfoil("naca4412").get_aero_from_neuralfoil(alpha=5, Re=1e6)["CL"]

    with pytest.warns(DeprecationWarning, match="needs no index"):
        assert CL[0] == CL
    assert not np.iterable(CL)


if __name__ == "__main__":
    test_optimize_through_control_surface_deflections()
    # pytest.main()
