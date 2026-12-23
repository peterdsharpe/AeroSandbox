import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
import pytest


def _control_surface_airplane(control_surfaces):
    """A simple symmetric rectangular wing, with the given control surfaces on its inboard xsec."""
    airfoil = asb.Airfoil("naca0008")
    return asb.Airplane(
        xyz_ref=[0.25, 0, 0],
        wings=[
            asb.Wing(
                name="Wing",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0],
                        chord=1,
                        airfoil=airfoil,
                        control_surfaces=control_surfaces,
                    ),
                    asb.WingXSec(
                        xyz_le=[0, 5, 0],
                        chord=1,
                        airfoil=airfoil,
                    ),
                ],
            )
        ],
    )


def _run_control_surface_case(control_surfaces, alpha=0.0):
    return asb.VortexLatticeMethod(
        airplane=_control_surface_airplane(control_surfaces),
        op_point=asb.OperatingPoint(velocity=10, alpha=alpha),
        spanwise_resolution=8,
        chordwise_resolution=10,
    ).run()


def test_control_surface_zero_deflection_matches_baseline():
    """A control surface at zero deflection must not change the result vs. having no control surface."""
    baseline = _run_control_surface_case([], alpha=5)
    zero_defl = _run_control_surface_case(
        [asb.ControlSurface(name="flap", hinge_point=0.75, deflection=0)], alpha=5
    )
    for key in ["CL", "CD", "Cl", "Cm", "Cn"]:
        assert zero_defl[key] == pytest.approx(baseline[key], abs=1e-12)


def test_control_surface_symmetric_flap_increases_lift():
    """A downward-deflected symmetric flap should monotonically increase CL (with ~zero roll)."""
    CLs = [
        _run_control_surface_case(
            [
                asb.ControlSurface(
                    name="flap", symmetric=True, hinge_point=0.75, deflection=d
                )
            ],
            alpha=0,
        )
        for d in [0, 5, 10, 20]
    ]
    # CL increases monotonically with downward deflection, starting from ~0 at alpha=0, deflection=0.
    assert CLs[0]["CL"] == pytest.approx(0, abs=1e-9)
    assert CLs[0]["CL"] < CLs[1]["CL"] < CLs[2]["CL"] < CLs[3]["CL"]
    # A symmetric flap produces no net rolling moment.
    for aero in CLs:
        assert aero["Cl"] == pytest.approx(0, abs=1e-9)


def test_control_surface_aileron_produces_roll():
    """An antisymmetric aileron should produce a rolling moment with ~zero net lift."""
    aero = _run_control_surface_case(
        [
            asb.ControlSurface(
                name="aileron", symmetric=False, hinge_point=0.75, deflection=10
            )
        ],
        alpha=0,
    )
    # The right aileron deflects down and the left one up, which rolls the airplane to the left.
    assert aero["Cl"] < -0.01
    assert aero["CL"] == pytest.approx(
        0, abs=1e-9
    )  # Net lift cancels between the two sides.


@pytest.mark.parametrize(
    "symmetric, section, key, avl_value",
    [
        (True, 0, "CL", 0.13826),  # Inboard flap
        (True, 0, "Cm", -0.16529),
        (False, 1, "Cl", -0.02753),  # Outboard aileron
    ],
)
def test_control_surface_matches_avl(symmetric, section, key, avl_value):
    """
    Compare with AVL 3.40 on the same lattice (8 x 20 uniform panels per side, CLAF = 1), for a
    tapered wing with 30 degrees of sweep, and a hinge line that falls inside a panel.
    """
    xsecs = [
        asb.WingXSec(
            xyz_le=[y * onp.tan(onp.radians(30)) + (1 - chord) / 4, y, 0],
            chord=chord,
            airfoil=asb.Airfoil("naca0006"),
        )
        for y, chord in [(0, 1), (2, 0.75), (4, 0.5)]
    ]
    xsecs[section].control_surfaces = [
        asb.ControlSurface(symmetric=symmetric, hinge_point=0.72, deflection=5)
    ]
    aero = asb.VortexLatticeMethod(
        airplane=asb.Airplane(
            xyz_ref=[0.25, 0, 0],
            wings=[asb.Wing(symmetric=True, xsecs=xsecs)],
            s_ref=6,
            c_ref=0.75,
            b_ref=8,
        ),
        op_point=asb.OperatingPoint(velocity=20, alpha=0),
        spanwise_resolution=10,
        spanwise_spacing_function=np.linspace,
        chordwise_resolution=8,
        chordwise_spacing_function=np.linspace,
    ).run()
    assert aero[key] == pytest.approx(avl_value, rel=0.02)


def test_control_surface_deflection_is_differentiable():
    """The deflection angle must be usable as an optimization variable (the analysis stays differentiable)."""
    opti = asb.Opti()
    deflection = opti.variable(init_guess=5.0)
    airfoil = asb.Airfoil("naca0008")
    airplane = asb.Airplane(
        xyz_ref=[0.25, 0, 0],
        wings=[
            asb.Wing(
                name="Wing",
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0],
                        chord=1,
                        airfoil=airfoil,
                        control_surfaces=[
                            asb.ControlSurface(
                                name="flap", hinge_point=0.7, deflection=deflection
                            )
                        ],
                    ),
                    asb.WingXSec(xyz_le=[0, 5, 0], chord=1, airfoil=airfoil),
                ],
            )
        ],
    )
    aero = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=10, alpha=0),
        spanwise_resolution=6,
        chordwise_resolution=8,
    ).run()
    opti.subject_to(aero["CL"] == 0.5)
    sol = opti.solve(verbose=False)
    assert np.isfinite(sol(deflection))
    assert sol(aero["CL"]) == pytest.approx(0.5, abs=1e-6)


def test_conventional():
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.conventional import (
        airplane,
    )

    analysis = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
    )
    aero = analysis.run()
    assert aero is not None  ### Verify analysis produces results


def test_vanilla():
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.vanilla import (
        airplane,
    )

    analysis = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
    )
    aero = analysis.run()
    assert aero is not None  ### Verify analysis produces results


def test_flat_plate():
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.flat_plate import (
        airplane,
    )

    analysis = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
    )
    aero = analysis.run()

    ### Check lift against a documented analytic reference:
    # For a thin flat plate of aspect ratio 10, the Helmbold finite-wing correction to thin-airfoil
    # theory (see e.g. Anderson, "Fundamentals of Aerodynamics", low-AR wing lift slope estimates)
    # gives CL_alpha ~= 2 * pi / (1 + 2 / AR), so CL(10 deg) ~= 0.914. The VLM solution is expected
    # to be close to (within several percent of) this estimate.
    aspect_ratio = 10
    CL_helmbold = 2 * onp.pi / (1 + 2 / aspect_ratio) * onp.radians(10)
    assert aero["CL"] == pytest.approx(CL_helmbold, rel=0.1)

    # Pin the current computed value (0.87012, which is 4.8% below the Helmbold estimate) tightly,
    # so that unintended changes to the VLM solver's numerics are caught:
    assert aero["CL"] == pytest.approx(0.870116, rel=1e-3)


def test_flat_plate_mirrored():
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.flat_plate_mirrored import (
        airplane,
    )

    analysis = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
        spanwise_resolution=1,
        chordwise_resolution=3,
    )
    aero = analysis.run()
    assert aero is not None  ### Verify analysis produces results


def _airplane_with_tail():
    """A wing with sweep, twist, camber and an aileron, and a tail."""
    airfoil = asb.Airfoil("naca2412")
    return asb.Airplane(
        xyz_ref=[0.3, 0, 0.1],
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, 0, 0], chord=1, twist=2, airfoil=airfoil),
                    asb.WingXSec(
                        xyz_le=[0.2, 2, 0.1],
                        chord=0.8,
                        airfoil=airfoil,
                        control_surfaces=[
                            asb.ControlSurface(symmetric=False, deflection=5)
                        ],
                    ),
                    asb.WingXSec(xyz_le=[0.5, 4, 0.3], chord=0.5, airfoil=airfoil),
                ],
            ),
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[4, 0, 0.5], chord=0.5, airfoil=airfoil),
                    asb.WingXSec(xyz_le=[4.1, 1, 0.5], chord=0.4, airfoil=airfoil),
                ],
            ),
        ],
    )


def _assert_equal_to_loop(vectorized, loop):
    """Compare results at an array of operating points with a list of results at each of them."""
    for key in loop[0]:
        expected = onp.array([onp.array(aero[key], dtype=float) for aero in loop])
        assert onp.array(vectorized[key], dtype=float) == pytest.approx(
            expected.T, rel=1e-8, abs=1e-8
        ), key


@pytest.mark.parametrize("derivatives", [False, True])
def test_vectorized_operating_point_equals_loop(derivatives):
    """All quantities of the operating point may be arrays. Scalars among them are shared."""
    op_point = asb.OperatingPoint(
        atmosphere=asb.Atmosphere(altitude=onp.linspace(0, 5000, 4)),
        velocity=onp.linspace(20, 30, 4),
        alpha=onp.linspace(-5, 10, 4),
        beta=onp.linspace(-3, 3, 4),
        p=onp.linspace(-1, 1, 4),
        q=0.3,
    )

    def analyze(op_point):
        vlm = asb.VortexLatticeMethod(
            _airplane_with_tail(),
            op_point,
            spanwise_resolution=2,
            chordwise_resolution=3,
        )
        return vlm.run_with_stability_derivatives() if derivatives else vlm.run()

    _assert_equal_to_loop(analyze(op_point), [analyze(op_point[i]) for i in range(4)])


def test_vectorized_operating_point_in_opti():
    """Find the angles of attack for three lift coefficients, with one analysis."""
    airplane = _airplane_with_tail()
    options = dict(spanwise_resolution=2, chordwise_resolution=2)

    opti = asb.Opti()
    alpha = opti.variable(init_guess=onp.zeros(3))
    aero = asb.VortexLatticeMethod(
        airplane, asb.OperatingPoint(velocity=20, alpha=alpha), **options
    ).run()
    opti.subject_to(aero["CL"] == [0.2, 0.4, 0.6])
    sol = opti.solve(verbose=False)

    check = asb.VortexLatticeMethod(
        airplane, asb.OperatingPoint(velocity=20, alpha=sol(alpha)), **options
    ).run()
    assert check["CL"] == pytest.approx([0.2, 0.4, 0.6])
    assert sol(aero["Cm"]) == pytest.approx(check["Cm"])


def test_vectorized_operating_point_errors():
    """What needs a single operating point says so."""
    op_point = asb.OperatingPoint(velocity=20, alpha=onp.array([0.0, 5.0]))
    vlm = asb.VortexLatticeMethod(
        _airplane_with_tail(), op_point, spanwise_resolution=1, chordwise_resolution=1
    )
    vlm.run()
    with pytest.raises(ValueError, match="single operating point"):
        vlm.get_velocity_at_points(onp.zeros((1, 3)))

    vlm.align_trailing_vortices_with_wind = True
    with pytest.raises(ValueError, match="align_trailing_vortices_with_wind"):
        vlm.run()


def test_stability_derivatives_share_one_influence_matrix(monkeypatch):
    """The analysis computes the influences at the collocation points and at the vortices only once."""
    from aerosandbox.aerodynamics.aero_3D import vortex_lattice_method as module

    calls = []
    original = module.calculate_induced_velocity_horseshoe
    monkeypatch.setattr(
        module,
        "calculate_induced_velocity_horseshoe",
        lambda **kwargs: calls.append(1) or original(**kwargs),
    )
    asb.VortexLatticeMethod(
        _airplane_with_tail(),
        asb.OperatingPoint(velocity=20),
        spanwise_resolution=1,
        chordwise_resolution=1,
    ).run_with_stability_derivatives()
    assert len(calls) == 2


def test_run_with_stability_derivatives_zero_division_guard():
    """
    If a (degenerate) configuration produces exactly-zero CLa or CYb, the neutral-point computations in
    run_with_stability_derivatives should return NaN, rather than raising ZeroDivisionError or returning
    +/-inf. (This matches the behavior of the AeroBuildup and LiftingLine implementations.)
    """

    class MockZeroLiftSlopeVLM(asb.VortexLatticeMethod):
        """
        A mock analysis with exactly-zero lift-slope and sideforce-slope (CLa == 0, CYb == 0), but
        nonzero moment derivatives (Cma != 0, Cnb != 0) -- so an unguarded division would produce
        +/-inf (or ZeroDivisionError) in the neutral-point computations.
        """

        def _make_lattice(self):
            pass

        def _solve(self, op_points):
            return [None] * len(op_points)

        def _save_solution(self, solution):
            return {
                "CL": 0.0,
                "CD": 0.0,
                "CY": 0.0,
                "Cl": 0.0,
                "Cm": -0.01 * self.op_point.alpha,
                "Cn": 0.01 * self.op_point.beta,
            }

    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0], chord=1, airfoil=asb.Airfoil("naca0012")
                    ),
                    asb.WingXSec(
                        xyz_le=[0, 5, 0], chord=1, airfoil=asb.Airfoil("naca0012")
                    ),
                ],
            )
        ],
        s_ref=10.0,
        c_ref=1.0,
        b_ref=10.0,
    )

    vlm = MockZeroLiftSlopeVLM(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=10),
    )
    aero = vlm.run_with_stability_derivatives()  # Should not raise

    assert onp.isnan(aero["x_np"])
    assert onp.isnan(aero["x_np_lateral"])


if __name__ == "__main__":
    # test_conventional()
    # test_vanilla()
    # test_flat_plate()['CL']
    # test_flat_plate_mirrored()
    # pytest.main()
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.conventional import (
        airplane,
    )

    analysis = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
    )
    aero = analysis.run()
    analysis.draw()
