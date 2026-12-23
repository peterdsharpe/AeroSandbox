import aerosandbox as asb
import aerosandbox.numpy as np
import pytest

### Canonical test case: a rectangular, planar, constant-chord, symmetric wing
### with a symmetric airfoil, at a small angle of attack.
AR = 10  # Aspect ratio
b = 10.0  # Span [m]
c = 1.0  # Chord [m]
alpha_deg = 5.0  # Angle of attack [deg]

airfoil = asb.Airfoil("naca0012")

### Classical (Prandtl) lifting-line expectations for a rectangular wing.
### See, e.g., Anderson, "Fundamentals of Aerodynamics", Ch. 5: for a rectangular
### wing of AR ~= 10, the lift-slope correction factor tau ~= 0.05 and the
### induced-drag factor delta ~= 0.049 (span efficiency e ~= 0.95).
_a0 = 2 * np.pi  # Thin-airfoil-theory 2D lift-curve slope [1/rad]
CL_expected = (_a0 / (1 + _a0 / (np.pi * AR) * (1 + 0.05))) * np.radians(alpha_deg)
CDi_expected = CL_expected**2 / (np.pi * AR) * (1 + 0.049)


def make_rectangular_wing_airplane() -> asb.Airplane:
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, 0, 0], chord=c, airfoil=airfoil),
                    asb.WingXSec(xyz_le=[0, b / 2, 0], chord=c, airfoil=airfoil),
                ],
            )
        ],
        s_ref=b * c,
        b_ref=b,
        c_ref=c,
        xyz_ref=[0.25 * c, 0, 0],
    )


def make_op_point() -> asb.OperatingPoint:
    return asb.OperatingPoint(
        velocity=25,  # [m/s]; gives Re ~ 1.7e6, deep in the subsonic regime.
        alpha=alpha_deg,
    )


def section_profile_drag_estimate() -> float:
    """
    Estimates the 2D (profile) drag coefficient of the wing section, evaluated at the
    effective angle of attack (geometric alpha minus the analytic induced alpha), using
    the same 2D aerodynamics model (NeuralFoil) that the lifting-line solvers use.
    """
    op_point = make_op_point()
    alpha_induced_deg = np.degrees(CL_expected / (np.pi * AR))
    section_aero = airfoil.get_aero_from_neuralfoil(
        alpha=alpha_deg - alpha_induced_deg,
        Re=op_point.velocity * c / op_point.atmosphere.kinematic_viscosity(),
        mach=op_point.mach(),
        model_size="medium",
    )
    return float(np.mean(section_aero["CD"]))


def test_lifting_line_rectangular_wing():
    aero = asb.LiftingLine(
        airplane=make_rectangular_wing_airplane(),
        op_point=make_op_point(),
    ).run()

    ### Lift should match classical lifting-line theory closely.
    assert aero["CL"] == pytest.approx(CL_expected, rel=0.05)

    ### LiftingLine reports only total drag (induced + profile), so back out the
    ### induced component using a 2D profile-drag estimate for the same section.
    CDi_inferred = aero["CD"] - section_profile_drag_estimate()
    assert CDi_inferred == pytest.approx(CDi_expected, rel=0.3)


def test_nonlinear_lifting_line_rectangular_wing():
    aero = asb.NonlinearLiftingLine(
        airplane=make_rectangular_wing_airplane(),
        op_point=make_op_point(),
    ).run()

    ### Lift should match classical lifting-line theory closely.
    assert aero["CL"] == pytest.approx(CL_expected, rel=0.05)

    ### NonlinearLiftingLine reports the induced-drag component directly.
    assert aero["CDi"] == pytest.approx(CDi_expected, rel=0.3)


def make_aileron_airplane(deflection: float) -> asb.Airplane:
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0],
                        chord=c,
                        airfoil=airfoil,
                        control_surfaces=[
                            asb.ControlSurface(
                                name="Aileron",
                                symmetric=False,  # Antisymmetric deflection (mirrored surface deflects opposite)
                                deflection=deflection,
                            )
                        ],
                    ),
                    asb.WingXSec(xyz_le=[0, b / 2, 0], chord=c, airfoil=airfoil),
                ],
            )
        ],
        s_ref=b * c,
        b_ref=b,
        c_ref=c,
        xyz_ref=[0.25 * c, 0, 0],
    )


@pytest.mark.parametrize(
    "AnalysisClass",
    [asb.LiftingLine, asb.NonlinearLiftingLine],
)
def test_symmetric_wing_with_asymmetric_control_surface(AnalysisClass):
    """
    Runs each solver on a symmetric wing with an asymmetrically-deflected control surface.

    This is a regression test for a NameError crash: both solvers define a nested
    `mirror_control_surface()` helper (annotated with `ControlSurface`) when meshing any
    symmetric wing, and that annotation must be resolvable at def-time regardless of
    whether `ControlSurface` is imported at runtime or only under `typing.TYPE_CHECKING`.

    It also checks the physics of the control-surface mirroring itself: an
    antisymmetric ("aileron-style") deflection should produce a rolling moment.
    """
    op_point = asb.OperatingPoint(velocity=25, alpha=3)

    aero_undeflected = AnalysisClass(
        airplane=make_aileron_airplane(deflection=0),
        op_point=op_point,
    ).run()
    assert aero_undeflected["Cl"] == pytest.approx(0, abs=1e-6)

    aero_deflected = AnalysisClass(
        airplane=make_aileron_airplane(deflection=10),
        op_point=op_point,
    ).run()

    ### A positive (trailing-edge-down, on the right side) aileron deflection increases
    ### lift on the right wing, rolling the aircraft to the left (negative Cl).
    assert aero_deflected["Cl"] < -0.05


@pytest.mark.parametrize(
    "AnalysisClass",
    [asb.LiftingLine, asb.NonlinearLiftingLine],
)
def test_run_does_not_mutate_vortex_bound_leg(AnalysisClass):
    """
    Regression test: while computing pitching moments, run() used to zero out the
    x-components of `self.vortex_bound_leg` in-place (via an un-copied alias), so any
    post-run consumer of that attribute silently saw corrupted data on swept wings.
    """
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=airfoil),
                    asb.WingXSec(
                        xyz_le=[1, 5, 0.2],  # Swept and dihedraled, so that the
                        # bound legs have nonzero x-components.
                        chord=0.6,
                        airfoil=airfoil,
                    ),
                ],
            )
        ],
    )

    analysis = AnalysisClass(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=25, alpha=3),
    )
    analysis.run()

    expected_bound_legs = analysis.right_vortex_vertices - analysis.left_vortex_vertices

    assert np.max(np.abs(expected_bound_legs[:, 0])) > 0  # Sanity check: sweep present
    assert np.allclose(analysis.vortex_bound_leg, expected_bound_legs)


def make_wing_and_tail_airplane(wing_span=2.0, tail_span=0.6) -> asb.Airplane:
    def make_wing(x, span, chord):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[x, 0, 0], chord=chord, airfoil=airfoil),
                asb.WingXSec(xyz_le=[x, span / 2, 0], chord=chord, airfoil=airfoil),
            ],
        )

    return asb.Airplane(
        wings=[make_wing(0, wing_span, 0.25), make_wing(1, tail_span, 0.15)],
        xyz_ref=[0.08, 0, 0],
        s_ref=0.5,
        c_ref=0.25,
        b_ref=2,
    )


@pytest.mark.parametrize(
    "AnalysisClass",
    [asb.LiftingLine, asb.NonlinearLiftingLine],
)
def test_trailing_vortex_close_to_a_tail_control_point(AnalysisClass):
    """
    When a trailing vortex of the wing passes close to a control point of the tail, the lift
    should not depend on which side of the control point it passes.
    """

    def analyze(AnalysisClass, tail_span):
        analysis = AnalysisClass(
            airplane=make_wing_and_tail_airplane(tail_span=tail_span),
            op_point=asb.OperatingPoint(velocity=15, alpha=3),
            spanwise_resolution=2,
        )
        return analysis, analysis.run()

    ### Find a tail span that puts a control point of the tail right behind a wing vortex.
    # Both classes place these points in the same way, and `LiftingLine` is much faster.
    analysis, _ = analyze(asb.LiftingLine, tail_span=1)
    on_tail = analysis.vortex_centers[:, 0] > 0.5
    y_vortices = analysis.left_vortex_vertices[~on_tail, 1]
    y_tail_tip_control_point = np.max(analysis.vortex_centers[on_tail, 1])
    y_vortex = np.min(y_vortices[y_vortices > 0.3])
    critical_tail_span = y_vortex / y_tail_tip_control_point

    CL_inside, CL_outside = [
        analyze(AnalysisClass, tail_span=f * critical_tail_span)[1]["CL"]
        for f in (0.999, 1.001)
    ]

    assert CL_inside == pytest.approx(CL_outside, abs=0.01)


def test_default_vortex_core_barely_affects_an_ordinary_airplane():
    """
    Where no trailing vortex passes close to a control point of the tail, the wider vortex core
    should not matter. (It does if each vortex has its own core radius: then, the adjacent
    trailing legs of neighboring vortices no longer cancel.)
    """
    default, tiny_core = [
        asb.LiftingLine(
            airplane=make_wing_and_tail_airplane(tail_span=0.64),
            op_point=asb.OperatingPoint(velocity=15, alpha=3),
            spanwise_resolution=8,
            **kwargs,
        ).run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
        for kwargs in ({}, {"vortex_core_radius": 1e-8})
    ]

    assert default["CL"] == pytest.approx(tiny_core["CL"], rel=0.01)
    assert default["x_np"] == pytest.approx(tiny_core["x_np"], abs=0.02 * 0.25)


@pytest.mark.parametrize("scale", [0.1, 10])
def test_default_vortex_core_barely_affects_touching_wings(scale):
    """Checks a small and a large wing with a kink, built from two `Wing` objects that touch."""
    root, kink, tip = [
        asb.WingXSec(
            xyz_le=scale * np.array(xyz_le), chord=0.25 * scale, airfoil=airfoil
        )
        for xyz_le in ([0, 0, 0], [0, 0.5, 0], [0.3, 1, 0.2])
    ]
    airplane = asb.Airplane(
        wings=[
            asb.Wing(symmetric=True, xsecs=[root, kink]),
            asb.Wing(symmetric=True, xsecs=[kink, tip]),
        ]
    )
    CL, CL_tiny_core = [
        asb.LiftingLine(
            airplane=airplane,
            op_point=make_op_point(),
            spanwise_resolution=8,
            **kwargs,
        ).run()["CL"]
        for kwargs in ({}, {"vortex_core_radius": 1e-8})
    ]

    assert CL == pytest.approx(CL_tiny_core, rel=0.01)


def test_default_vortex_core_does_not_affect_a_single_wing():
    """Checks a wing with narrow strips, where a wide vortex core would do the most harm."""
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[y, y, 0], chord=1, airfoil=airfoil)
                    for y in (0, 2, 2.01, 5)
                ],
            )
        ]
    )
    default, tiny_core = [
        asb.LiftingLine(airplane=airplane, op_point=make_op_point(), **kwargs).run()
        for kwargs in ({}, {"vortex_core_radius": 1e-8})
    ]

    for key in ("CL", "CD", "Cm"):
        assert default[key] == pytest.approx(tiny_core[key], rel=1e-9)


def test_geometry_as_optimization_variable():
    """The default vortex core depends on the geometry, which may be an optimization variable."""
    opti = asb.Opti()
    wing_span = opti.variable(init_guess=2, lower_bound=1, upper_bound=3)

    opti.subject_to(
        asb.LiftingLine(
            airplane=make_wing_and_tail_airplane(wing_span=wing_span),
            op_point=asb.OperatingPoint(velocity=15, alpha=3),
        ).run()["CL"]
        == 0.3
    )
    sol = opti.solve(verbose=False)

    CL = asb.LiftingLine(
        airplane=make_wing_and_tail_airplane(wing_span=sol(wing_span)),
        op_point=asb.OperatingPoint(velocity=15, alpha=3),
    ).run()["CL"]
    assert CL == pytest.approx(0.3, abs=1e-4)

def test_stability_derivatives_do_not_change_the_operating_point():
    """
    The steps for the finite differences used to be added in place. If alpha was a NumPy array, this
    changed the user's array, and also added the lift due to alpha to the derivatives by beta.
    """
    alpha = np.array(3.0)
    aero = asb.LiftingLine(
        airplane=make_rectangular_wing_airplane(),
        op_point=asb.OperatingPoint(velocity=25, alpha=alpha),
    ).run_with_stability_derivatives(p=False, q=False, r=False)

    assert alpha == 3.0
    assert aero["CLa"] > 4
    assert aero["CLb"] == pytest.approx(0, abs=1e-3)


if __name__ == "__main__":
    pytest.main([__file__])
