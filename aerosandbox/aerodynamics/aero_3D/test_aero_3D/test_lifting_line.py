import warnings
from typing import Any

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D import lifting_line
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _stack_control_surfaces,
)
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    _log_smooth_step,
    _smooth_step,
)
from aerosandbox.aerodynamics.aero_3D.sweep_theory import (
    _combine,
    _combine_logarithms,
    _get_positions_along_wings,
    _get_swept_section_aerodynamics,
    _get_swept_section_lift_with_slopes,
)
from aerosandbox.numpy._dispatch import jacobian_of

### Canonical test case: a rectangular, planar, constant-chord, symmetric wing
### with a symmetric airfoil, at a small angle of attack.
AR = 10  # Aspect ratio
b = 10.0  # Span [m]
c = 1.0  # Chord [m]
alpha_deg = 5.0  # Angle of attack [deg]

airfoil = asb.Airfoil("naca0012")

### Classical (Prandtl) lifting-line theory for a rectangular wing: see, e.g., Anderson, "Fundamentals of
### Aerodynamics", Section 5.3. The correction factors tau and delta come from a solution of Prandtl's
### equation with 200 terms, for AR = 10 and a 2D lift slope of 2 pi.
tau, delta = 0.2249, 0.0859
_a0 = 2 * np.pi  # Thin-airfoil-theory 2D lift-curve slope [1/rad]
CL_expected = (_a0 / (1 + _a0 / (np.pi * AR) * (1 + tau))) * np.radians(alpha_deg)
CDi_expected = CL_expected**2 / (np.pi * AR) * (1 + delta)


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
        alpha_deg=alpha_deg,
    )


@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_rectangular_wing(AnalysisClass):
    op_point = make_op_point()
    aero = AnalysisClass(make_rectangular_wing_airplane(), op_point).run()
    assert aero["CL"] == pytest.approx(CL_expected, rel=0.02)

    # The rest of the drag is that of the airfoil at the angle of attack that the downwash leaves.
    CD_profile = airfoil.get_aero_from_neuralfoil(
        alpha_deg=alpha_deg - np.degrees(CL_expected / (np.pi * AR)),
        Re=op_point.reynolds(c),
        mach=op_point.mach(),
    )["CD"]
    assert aero["CD"] - CD_profile == pytest.approx(CDi_expected, rel=0.05)
    assert aero["CD_induced"] == pytest.approx(CDi_expected, rel=0.05)  # Both by the drag of the vortices' forces
    assert aero["CD_profile"] == pytest.approx(CD_profile, rel=0.05)
    assert aero["D_induced"] + aero["D_profile"] == pytest.approx(aero["D"])


def test_nonlinear_lifting_line_can_be_saved_after_solving(tmp_path):
    analysis = asb.NonlinearLiftingLine(
        airplane=make_rectangular_wing_airplane(),
        op_point=make_op_point(),
        spanwise_resolution=2,
    )
    analysis.run()
    analysis.save(tmp_path / "analysis.asb", verbose=False)
    loaded = asb.load(tmp_path / "analysis.asb", verbose=False)
    assert np.all(loaded.vortex_strengths == analysis.vortex_strengths)
    assert np.all(loaded.CLs == analysis.CLs)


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
                                deflection_deg=deflection,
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
    op_point = asb.OperatingPoint(velocity=25, alpha_deg=3)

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
        op_point=asb.OperatingPoint(velocity=25, alpha_deg=3),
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


def make_fuselage() -> asb.Fuselage:
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius)
            for x, radius in [(-1, 0), (0, 0.2), (4, 0.1)]
        ]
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
            op_point=asb.OperatingPoint(velocity=15, alpha_deg=3),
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


class LiftingLineWithoutWakeCore(asb.LiftingLine):
    """The trailing vortices are line vortices, even where they run across a strip of another wing."""

    def _get_vortex_cores(self, wing_indices, spans):
        return dict(vortex_core_radius=self.vortex_core_radius)


def test_old_names_of_private_methods():
    """
    The methods of version 4 that are private since 5.0 work by their old names, from the class too, with a warning. A
    subclass that defines one raises an error, since `run()` calls the new name.
    """
    with pytest.warns(DeprecationWarning, match="`LiftingLine.wing_aerodynamics` is now `LiftingLine._wing_aerodynamics`"):
        assert asb.LiftingLine.wing_aerodynamics is asb.LiftingLine._wing_aerodynamics
    # Tools that look at all attributes of an object, such as completions, don't meet them (they warned, or raised)
    analysis = asb.LiftingLine(make_rectangular_wing_airplane(), make_op_point())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "_wing_aerodynamics" in dir(analysis) and "wing_aerodynamics" not in dir(analysis)
    with pytest.raises(TypeError, match="Define `_wing_aerodynamics` instead"):

        class MyLiftingLine(asb.LiftingLine):
            def wing_aerodynamics(self):
                pass


def test_forces_of_wings_and_fuselage_add_up():
    """
    The wings do not feel the fuselage, which has about the loads that it has alone in `AeroBuildup`. The results of the
    wings, one by one, add up, too. The old key for them names the new one.
    """
    airplane = make_wing_and_tail_airplane()
    op_point = asb.OperatingPoint(velocity=15, alpha_deg=3, beta_deg=5)
    without_fuselage = asb.LiftingLine(airplane, op_point).run()
    airplane.fuselages = [make_fuselage()]
    aero = asb.LiftingLine(airplane, op_point).run()
    # The fuselage's own loads depend on the wings on it (its side force rises with a high or low wing, USAF DATCOM
    # Sec. 5.2.1.1, K_i), so they are compared with those that AeroBuildup gives it in the same airplane.
    [fuselage_alone] = asb.AeroBuildup(airplane, op_point).run()["fuselage_aero_components"]

    wings, [fuselage] = aero["wing_aero_components"], aero["fuselage_aero_components"]
    assert len(wings) == 2
    with pytest.raises(KeyError, match="'wing_aero' is now 'wing_aero_components'"):
        aero["wing_aero"]
    with pytest.raises(KeyError, match="'wing_aero' is now 'wing_aero_components'"):
        aero.get("wing_aero", [])
    with pytest.raises(KeyError, match="'wing_aero' is now 'wing_aero_components'"):
        _ = "wing_aero" in aero  # No silent False for code written for 4.x
    with pytest.raises(KeyError, match="pitching moment of an airplane is 'Cm'"):  # "CM" of an airfoil
        aero["CM"]
    assert "wing_aero_components" in aero and "not a result" not in aero
    for key in ("L", "D", "Y", "l_b", "m_b", "n_b", "F_g", "F_b", "F_w", "M_g", "M_b", "M_w"):  # fmt: skip
        of_wings = sum(np.array(getattr(wing, key)) for wing in wings)
        of_fuselage = np.array(getattr(fuselage, key))
        assert of_wings == pytest.approx(np.array(without_fuselage[key]), abs=1e-9)
        assert np.array(aero[key]) == pytest.approx(of_wings + of_fuselage, abs=1e-9)
        # Its induced drag is that of another span efficiency, 1 instead of 0.95.
        assert of_fuselage == pytest.approx(
            np.array(getattr(fuselage_alone, key)), rel=0.06, abs=1e-3
        )
    assert fuselage.L > 0.1
    # The induced drag is that of the wings' vortices and of the fuselage's lift, the rest is profile drag
    assert aero["D_induced"] == pytest.approx(without_fuselage["D_induced"] + fuselage._D_induced)
    assert fuselage._D_induced > 0 and aero["D_profile"] == pytest.approx(aero["D"] - aero["D_induced"])


@pytest.mark.parametrize("analysis", [asb.LiftingLine, asb.NonlinearLiftingLine, asb.VortexLatticeMethod])
def test_fuselages_without_wings_raise_an_error(analysis):
    with pytest.raises(ValueError, match="models wings, but the airplane has none. For fuselages alone, use `asb.AeroBuildup`"):
        analysis(asb.Airplane(fuselages=[make_fuselage()]), asb.OperatingPoint(velocity=15)).run()


def test_wake_core_barely_affects_an_ordinary_airplane():
    """Where no trailing vortex passes close to a control point of the tail, the core should not matter."""
    with_core, without_core = [
        AnalysisClass(
            airplane=make_wing_and_tail_airplane(tail_span=0.64),
            op_point=asb.OperatingPoint(velocity=15, alpha_deg=3),
            spanwise_resolution=8,
        ).run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
        for AnalysisClass in (asb.LiftingLine, LiftingLineWithoutWakeCore)
    ]

    assert with_core["CL"] == pytest.approx(without_core["CL"], rel=0.01)
    assert with_core["x_np"] == pytest.approx(without_core["x_np"], abs=0.02 * 0.25)


@pytest.mark.parametrize("scale", [0.1, 10])
@pytest.mark.filterwarnings("error:LiftingLine did not converge")
def test_wing_built_from_two_wings(scale):
    """
    Checks a small and a large wing with a kink, built from two `Wing` objects that touch. At the low Reynolds
    number of the small one, the lift curve of the airfoil has a kink, which full Newton steps can't settle on.
    """
    root, kink, tip = [
        asb.WingXSec(
            xyz_le=scale * np.array(xyz_le), chord=0.25 * scale, airfoil=airfoil
        )
        for xyz_le in ([0, 0, 0], [0, 0.5, 0], [0.3, 1, 0.2])
    ]
    one, two, two_without_core = [
        AnalysisClass(
            airplane=asb.Airplane(
                wings=[asb.Wing(symmetric=True, xsecs=xsecs) for xsecs in wings],
                s_ref=scale**2,
                c_ref=scale,
                b_ref=scale,
            ),
            op_point=make_op_point(),
            spanwise_resolution=8,
        ).run()
        for AnalysisClass, wings in (
            (asb.LiftingLine, [[root, kink, tip]]),
            (asb.LiftingLine, [[root, kink], [kink, tip]]),
            (LiftingLineWithoutWakeCore, [[root, kink], [kink, tip]]),
        )
    ]

    for key in ("CL", "CD", "Cm"):
        assert two[key] == pytest.approx(one[key], rel=0.01)
        assert two[key] == pytest.approx(two_without_core[key], rel=1e-6)


@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_wings_drawn_as_two_panels(AnalysisClass):
    """
    A wing and a V-tail, each drawn as a right and a left panel that meet at y = 0, give what the symmetric ones give.
    They once differed by up to 1.5%, as two wings joined at the root.
    """

    def get_wings(symmetric):  # With a fin at the root of the V-tail, which is not one of its halves
        def get_wing(xsecs, airfoil, surface):
            return [
                asb.Wing(
                    symmetric=symmetric,
                    xsecs=[
                        asb.WingXSec(
                            xyz_le=[x, side * y, z],
                            chord=chord,
                            twist_deg=twist,
                            airfoil=asb.Airfoil(airfoil),
                            control_surfaces=[  # An aileron, or a ruddervator
                                asb.ControlSurface(
                                    symmetric=False, deflection_deg=side * 4
                                )
                            ]
                            * (i == surface),
                        )
                        for i, (x, y, z, chord, twist) in enumerate(xsecs)
                    ],
                )
                for side in ([1] if symmetric else [1, -1])
            ]

        return get_wing(
            [(0, 0, 0, 0.3, 3), (0.1, 0.6, 0.06, 0.25, 1), (0.3, 1.2, 0.15, 0.12, -2)],
            "naca4412",
            surface=1,
        ) + get_wing([(1.2, 0, 0.05, 0.18, 0), (1.4, 0.35, 0.3, 0.1, 0)], "naca0010", 0) + [
            asb.Wing(
                xsecs=[
                    asb.WingXSec(xyz_le, 0.18, airfoil=asb.Airfoil("naca0010"))
                    for xyz_le in ([1.2, 0, 0.05], [1.35, 0, 0.35])
                ]
            )
        ]

    symmetric, panels = [
        AnalysisClass(
            airplane=asb.Airplane(
                wings=get_wings(s),
                xyz_ref=[0.1, 0, 0],
                s_ref=0.6,
                c_ref=0.25,
                b_ref=2.4,
            ),
            op_point=asb.OperatingPoint(
                velocity=20, alpha_deg=3, beta_deg=3, p=0.2, q=0.1, r=0.15
            ),
        )
        for s in (True, False)
    ]
    aero, aero_of_panels = symmetric.run(), panels.run()
    for key in ("CL", "CD", "Cm", "CY", "Cl", "Cn"):
        assert aero_of_panels[key] == pytest.approx(aero[key], rel=1e-9, abs=1e-12)
    for wing, side, panel in [(0, "left", 1), (1, "right", 2)]:
        loads = symmetric.get_spanwise_loads(wing, side, include_stall_margin=True)
        of_panel = panels.get_spanwise_loads(panel, include_stall_margin=True)
        for key in ("CL", "bending_moment", "stall_margin"):
            assert np.array(of_panel[key]) == pytest.approx(
                np.array(loads[key]), rel=1e-9, abs=1e-12
            )


def test_fin_and_ventral_fin_in_any_order():
    """A fin and a ventral fin that meet at y = 0 stay on the plane of symmetry, so they are two wings, not halves."""

    def get_CY(fin_order, ventral_order):
        fin, ventral = [
            asb.Wing(
                xsecs=[
                    asb.WingXSec(xyz_le, chord, airfoil=asb.Airfoil("naca0010"))
                    for xyz_le, chord in ([[1.2, 0, 0], 0.2], [[1.3, 0, z], 0.1])
                ][::order]
            )
            for z, order in ((0.4, fin_order), (-0.25, ventral_order))
        ]
        return asb.LiftingLine(
            airplane=asb.Airplane(wings=[fin, ventral], s_ref=0.6),
            op_point=asb.OperatingPoint(velocity=20, beta_deg=3),
        ).run()["CY"]

    CY = get_CY(1, 1)
    assert get_CY(-1, 1) == pytest.approx(CY, rel=1e-9)
    assert get_CY(1, -1) == pytest.approx(CY, rel=1e-9)


def test_wake_core_does_not_affect_a_single_wing():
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
    with_core, without_core = [
        AnalysisClass(airplane=airplane, op_point=make_op_point()).run()
        for AnalysisClass in (asb.LiftingLine, LiftingLineWithoutWakeCore)
    ]

    for key in ("CL", "CD", "Cm"):
        assert with_core[key] == pytest.approx(without_core[key], rel=1e-9)


def test_stability_derivatives_do_not_change_the_operating_point():
    """
    The steps for the finite differences used to be added in place. If alpha was a NumPy array, this
    changed the user's array, and also added the lift due to alpha to the derivatives by beta.
    """
    alpha = np.array(3.0)
    aero = asb.LiftingLine(
        airplane=make_rectangular_wing_airplane(),
        op_point=asb.OperatingPoint(velocity=25, alpha_deg=alpha),
    ).run_with_stability_derivatives(p=False, q=False, r=False)

    assert alpha == 3.0
    assert aero["CLa"] > 4
    assert aero["CLb"] == pytest.approx(0, abs=1e-3)


@pytest.mark.parametrize("alpha", [9, 13, 15])
def test_lifting_line_near_stall_matches_nonlinear_lifting_line(alpha):
    """`LiftingLine` should solve the same equations as `NonlinearLiftingLine`, also near stall."""
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, y, 0], chord=0.2, airfoil=asb.Airfoil("sd7037")
                    )
                    for y in (0, 1)
                ],
            )
        ]
    )
    op_point = asb.OperatingPoint(velocity=12, alpha_deg=alpha)

    CL = asb.LiftingLine(
        airplane=airplane, op_point=op_point, model_size="large", spanwise_resolution=5
    ).run()["CL"]
    CL_nonlinear = asb.NonlinearLiftingLine(
        airplane=airplane, op_point=op_point, spanwise_resolution=5
    ).run()["CL"]
    assert CL == pytest.approx(CL_nonlinear, rel=0.015)


def test_lifting_line_near_stall_against_a_wind_tunnel():
    """
    Compares with the lift of wing 2.5-8-44,16 in Neely, Bollech, Westrick & Graham, "Experimental
    and Calculated Characteristics of Several NACA 44-Series Wings with Aspect Ratios of 8, 10, and
    12 and Taper Ratios of 2.5 and 3.5", NACA TN 1270, 1947, Table I and Figure 16(a).

    The wings had straight-line elements from root to tip (NACA Report 865, Table V), as here. The angle of
    zero lift is -3.0 degrees (measured: -2.9), but the lift slope is 0.093 per degree (measured: 0.082).
    With measured airfoil data instead of NeuralFoil's, lifting-line theory gives 0.082 (Table II). So the
    lift is 16% too high at 6.7 degrees, and 7% too high at the last angle in the figure, close to stall.
    """
    span, area, mean_aerodynamic_chord = 4.572, 2.6007, 0.6066  # 15 ft, etc.
    root_chord = area / span / 0.7
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[-0.25 * chord, y, 0],
                chord=chord,
                twist_deg=twist,
                airfoil=asb.Airfoil(airfoil_name),
            )
            for y, chord, twist, airfoil_name in [
                (0, root_chord, 0, "naca4416"),
                (span / 2, 0.4 * root_chord, -4.5, "naca4412"),
            ]
        ],
    )

    velocity = 58  # The tunnel was pressurized, and the Mach number was at most 0.17.
    atmosphere = asb.Atmosphere()
    atmosphere.kinematic_viscosity = lambda: velocity * mean_aerodynamic_chord / 5.75e6

    for alpha, CL in [(6.7, 0.77), (11.0, 1.11), (15.2, 1.41), (18.4, 1.58)]:
        aero = asb.LiftingLine(
            airplane=asb.Airplane(wings=[wing], s_ref=area),
            op_point=asb.OperatingPoint(
                atmosphere=atmosphere, velocity=velocity, alpha_deg=alpha
            ),
            spanwise_resolution=10,
        ).run()
        assert aero["CL"] == pytest.approx(CL, rel=0.17)


def test_lifting_line_warns_if_it_did_not_converge(monkeypatch):
    """
    With an airfoil whose lift jumps from 0 to 1 at 4 degrees, there is no solution. (A tiny curve beside it gives the lift a
    slope that is not constant, as the slopes of real airfoils are.)
    """

    def get_aerodynamics(airfoil_stack, alphas, **kwargs):
        zeros = np.zeros(len(alphas))
        return {"CL": np.where(alphas > 4, 1, 0) + 1e-6 * alphas**2, "CD": zeros, "CM": zeros}

    monkeypatch.setattr(
        lifting_line, "_get_swept_section_aerodynamics", get_aerodynamics
    )
    with pytest.warns(UserWarning, match="did not converge"):
        asb.LiftingLine(
            airplane=make_rectangular_wing_airplane(), op_point=make_op_point()
        ).run()
    # In a batch, it says which points did not: at 1 degree, there is a solution, with no lift
    with pytest.warns(UserWarning, match=r"did not converge at 1 of 2 operating points \(at \[1\]"):
        asb.LiftingLine(
            airplane=make_rectangular_wing_airplane(),
            op_point=asb.OperatingPoint(velocity=25, alpha_deg=np.array([1.0, 5.0])),
        ).run()
    # In an optimization, it warns at the initial guess; in a solve, such a point has no values, and a solve that fails
    # says why
    opti = asb.Opti()
    alpha = opti.variable(init_guess=5.0)
    with pytest.warns(UserWarning, match="did not converge"):
        aero = asb.LiftingLine(
            airplane=make_rectangular_wing_airplane(),
            op_point=asb.OperatingPoint(velocity=25, alpha_deg=alpha),
        ).run()
    opti.subject_to(aero["CL"] == 0.5)
    with pytest.raises(asb.Opti.SolveError, match="A solve inside the model failed.*LiftingLine did not converge"):
        opti.solve(verbose=False)


def make_wing_with_a_step_in_chord(width) -> asb.Airplane:
    """The chord falls from 1 m to 0.7 m within `width` [m]."""
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, y, 0], chord=chord, airfoil=airfoil)
                    for y, chord in [(0, 1), (2, 1), (2 + width, 0.7), (4, 0.5)]
                ],
            )
        ],
    )


@pytest.mark.parametrize("width", [0.0003, 0.01, 0.1])
@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_step_in_chord(AnalysisClass, width):
    """
    The quarter-chord line is swept by 37 to 90 degrees at the step, but a wing does not feel this
    if the step is much shorter than the chord. The lift is that of `VortexLatticeMethod`.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # It converges
        aero = AnalysisClass(
            airplane=make_wing_with_a_step_in_chord(width),
            op_point=asb.OperatingPoint(velocity=30, alpha_deg=4),
            spanwise_resolution=4,
        ).run()
    assert aero["CL"] == pytest.approx(0.354, rel=0.04)
    assert aero["CD"] == pytest.approx(0.0105, rel=0.04)  # As with a width of 0.1 m


@pytest.mark.parametrize(
    "make_airplane, value",
    [(make_wing_and_tail_airplane, 2), (make_wing_with_a_step_in_chord, 0.05)],
    ids=["wingspan", "width of a step"],
)
def test_geometry_as_optimization_variable(make_airplane, value):
    """The vortex cores in the wake and the sweep that the strips feel depend on the geometry, too."""

    def get_CL(x):
        return asb.LiftingLine(
            make_airplane(x), asb.OperatingPoint(velocity=30, alpha_deg=4)
        ).run()["CL"]

    opti = asb.Opti()
    x = opti.parameter(value=value)
    CL = get_CL(x)
    CL, gradient = opti.value(cas.vertcat(CL, cas.jacobian(CL, x)))
    assert CL == pytest.approx(get_CL(value), rel=1e-6)
    h = 1e-3 * value
    difference = (get_CL(value + h) - get_CL(value - h)) / (2 * h)
    assert gradient == pytest.approx(difference, rel=1e-3)


def test_positions_along_a_wing_are_smooth_where_its_root_crosses_the_plane():
    """
    Where the root strip of a half crosses y = 0 in an optimization, its distance from the plane goes on through zero,
    negative where the halves overlap: the order of the strips and the side of the tip are held. (By |y|, the slope of
    the root's position jumped from -1 to 1.)
    """
    def root_position(p):
        y = np.concatenate([np.reshape(p, (1,)), np.array([0.5, 1.0, 1.5])])
        zeros = 0 * y
        return _get_positions_along_wings(
            {(0, "right"): (0, 4)},
            {(0, "right"): np.array([0.5] * 4)},
            np.stack([zeros + 1, zeros, zeros], axis=1),
            np.stack([zeros, y, zeros], axis=1),
            np.stack([zeros + 0.1, zeros + 0.5, zeros], axis=1),
        )[0]

    opti = asb.Opti()
    p = opti.parameter(0)
    position = root_position(p)
    for value in (-1e-3, 1e-3):
        opti.set_value(p, value)
        assert opti.value(position) == pytest.approx(value, abs=1e-15)


def test_sweep_that_the_strips_feel():
    """
    On a long swept wing, all strips feel its sweep, except near the root. There, the smoothed lifting
    line lies behind the quarter-chord line by tan(sweep) / (2 * pi) chords: see Eq. 61 in
    Küchemann, ARC R&M 2935, 1952, with tan(sweep) instead of the sweep angle.
    """
    chord, tan_sweep = 2, 0.5
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[tan_sweep * y, y, 0], chord=chord, airfoil=airfoil
                    )
                    for y in (0, 4, 20)
                ],
            )
        ]
    )
    analysis = asb.LiftingLine(
        airplane=airplane, op_point=make_op_point(), spanwise_resolution=20
    )
    analysis._wing_aerodynamics()

    x, y, _ = analysis.local_forward_direction.T
    tan_sweeps = y / -x
    y_strips = analysis.vortex_centers[:, 1]
    assert tan_sweeps[y_strips > chord] == pytest.approx(tan_sweep, rel=1e-4)
    assert tan_sweeps[y_strips < -chord] == pytest.approx(-tan_sweep, rel=1e-4)

    is_right = y_strips > 0
    shift = np.sum(
        (tan_sweep - tan_sweeps) * analysis.vortex_bound_leg[:, 1] * is_right
    )
    assert shift == pytest.approx(chord * tan_sweep / (2 * np.pi), rel=0.02)


def test_lift_and_slopes_from_one_run():
    """
    With numbers, `LiftingLine` takes the lift of its sections and its slopes by the angle from one run of NeuralFoil.
    These are those of the sections' aerodynamics, to round-off: with sweep, control surfaces, past stall, and above
    Mach 0.2, where the pressures change the lift.
    """
    stack = _AirfoilStack([asb.Airfoil("naca2412"), asb.KulfanAirfoil("naca0012")] * 2)
    surfaces = _stack_control_surfaces(
        [[asb.ControlSurface(deflection_deg=10)], [], [], [asb.ControlSurface(deflection_deg=-5, hinge_point=0.8)]]
    )
    alphas = np.array([3.0, -8.0, 14.0, 35.0])
    kwargs: dict[str, Any] = dict(
        cos_sweeps=np.array([1.0, 0.9, 0.7, 0.95]),
        control_surfaces=surfaces,
        Re=np.array([1e6, 2e5, 3e5, 5e6]),
        mach=np.array([0.1, 0.75, 0.3, 0.6]),
    )
    lift = _get_swept_section_lift_with_slopes(stack, alphas=alphas, **kwargs)
    assert lift is not None
    CL, slopes = lift

    def get_CL(alphas):
        return _get_swept_section_aerodynamics(stack, alphas=alphas, **kwargs)["CL"]

    assert CL == pytest.approx(get_CL(alphas), rel=1e-12)
    assert slopes == pytest.approx(jacobian_of(lambda x: get_CL(alphas + x), 0.0), rel=1e-10)


def test_maximum_lift_of_a_swept_wing():
    """
    It falls with cos(sweep): D. Raymer, "Aircraft Design: A Conceptual Approach", 5th ed., 2012,
    Eq. 12.15. Near the root, the wing feels less sweep, so it is a little higher.
    """

    def get_CL_max(sweep):
        airplane = asb.Airplane(
            wings=[
                asb.Wing(
                    symmetric=True,
                    xsecs=[
                        asb.WingXSec(
                            xyz_le=[y * np.tand(sweep), y, 0],
                            chord=1,
                            airfoil=asb.Airfoil("naca2412"),
                        )
                        for y in (0, 4)
                    ],
                )
            ]
        )
        return max(
            asb.LiftingLine(
                airplane=airplane,
                op_point=asb.OperatingPoint(velocity=60, alpha_deg=alpha),
            ).run()["CL"]
            for alpha in (14, 16, 18)
        )

    assert get_CL_max(45) / get_CL_max(0) == pytest.approx(np.cosd(45), rel=0.08)


@pytest.mark.parametrize("alpha, beta", [(90, 0), (100, 0), (180, 0), (5, 90)])
def test_lifting_line_with_flow_from_any_direction(alpha, beta):
    aero = asb.LiftingLine(
        airplane=make_wing_and_tail_airplane(),
        op_point=asb.OperatingPoint(velocity=15, alpha_deg=alpha, beta_deg=beta),
    ).run()
    for key in ["CL", "CD", "CY", "Cl", "Cm", "Cn"]:
        assert np.isfinite(aero[key])
    assert aero["CD"] > 0


@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_flow_along_the_span(AnalysisClass):
    """
    Within 5 degrees of a flow along the span, the strips' airfoils see almost no flow, at a Reynolds number of almost 0,
    and their drag is far too high (at 90 degrees of sideslip, CD 6.7, against 0.009 at 80 degrees and 0.005 at 0): the
    analyses warn there, and not at 80 degrees. `NonlinearLiftingLine` gave 1.4e7 without a warning, from NeuralFoil at a
    Reynolds number of 0.
    """
    wing = asb.Wing(
        symmetric=True,
        xsecs=[asb.WingXSec([0, y, 0], chord=1, airfoil=asb.Airfoil("naca0012")) for y in (0, 4)],
    )

    def run(beta):
        return AnalysisClass(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=20, beta_deg=beta)).run()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(80)
    for beta in (89, 90, -90):
        with pytest.warns(UserWarning, match="within 5 degrees of their lifting line"):
            aero = run(beta)
        assert 0 < aero["CD"] < 10
    if AnalysisClass is asb.LiftingLine:  # A batch: strips and points are counted apart
        with pytest.warns(UserWarning, match=r"at (\d+) of \1 strips in 1 of 2 operating points"):
            run(np.array([0, 90]))


def test_lifting_line_without_airspeed():
    """At the start of a takeoff run, the forces are zero."""
    wing_aero = asb.LiftingLine(
        airplane=make_wing_and_tail_airplane(),
        op_point=asb.OperatingPoint(velocity=0, alpha_deg=3),
    )._wing_aerodynamics()
    assert np.array([*wing_aero.F_g, *wing_aero.M_g]) == pytest.approx(0)


def get_loads_and_gradients(AnalysisClass, airplane, hessian_of_lift=False):
    """
    Get a CasADi function of [velocity, alpha, beta]. It returns L, D, Y, l_b, m_b and n_b, their gradients, and, if
    needed, the second derivatives of L.
    """
    opti = asb.Opti()
    x = opti.parameter(value=np.array([60, 5, 0]))
    op_point = asb.OperatingPoint(velocity=x[0], alpha_deg=x[1], beta_deg=x[2])
    aero = AnalysisClass(airplane, op_point).run()
    loads = cas.vertcat(*[aero[key] for key in ("L", "D", "Y", "l_b", "m_b", "n_b")])
    results = [loads, cas.jacobian(loads, x)]
    if hessian_of_lift:
        results.append(cas.hessian(aero["L"], x)[0])
    return cas.Function("loads", [x], results)


def assert_loads_and_gradients_are_zero_without_airspeed(function):
    """The forces are proportional to the airspeed squared. So at rest, they and their gradients are zero."""
    for alpha in (0, 3):
        loads, gradients = function([0, alpha, 0])[:2]
        assert loads.full() == pytest.approx(0, abs=1e-12)
        assert gradients.full() == pytest.approx(0, abs=1e-12)


def test_gradients_of_aerobuildup_without_airspeed():
    airplane = make_wing_and_tail_airplane()
    airplane.fuselages = [make_fuselage()]
    assert_loads_and_gradients_are_zero_without_airspeed(
        get_loads_and_gradients(asb.AeroBuildup, airplane)
    )


def test_derivatives_of_the_converged_solution():
    """
    With optimization variables, the derivatives come from the equations, instead of from the steps
    of the solver. Compare them with finite differences, also close to stall. The fuselage has an induced drag of its
    own, which used to be NaN at rest.
    """
    airplane = make_wing_with_a_step_in_chord(0.01)
    airplane.fuselages = [make_fuselage()]
    function = get_loads_and_gradients(asb.LiftingLine, airplane, hessian_of_lift=True)

    def get_loads(alpha):
        op_point = asb.OperatingPoint(velocity=60, alpha_deg=alpha)
        aero = asb.LiftingLine(airplane, op_point).run()
        return np.array([aero[key] for key in ("L", "D", "m_b")])

    h = 1e-3
    for alpha in (5, 13):
        loads, gradients, hessian = [y.full() for y in function([60, alpha, 0])]
        assert loads[[0, 1, 4], 0] == pytest.approx(get_loads(alpha), rel=1e-6)
        assert gradients[[0, 1, 4], 1] == pytest.approx(
            (get_loads(alpha + h) - get_loads(alpha - h)) / (2 * h), rel=1e-5
        )
        ahead, behind = [
            function([60, alpha + step, 0])[1].full()[0, 1] for step in (h, -h)
        ]
        assert hessian[1, 1] == pytest.approx((ahead - behind) / (2 * h), rel=1e-2)

    assert_loads_and_gradients_are_zero_without_airspeed(function)


def make_wing_with_a_round_tip() -> asb.Airplane:
    """The trailing edge is straight, so the quarter-chord line curves back at the tip."""
    angles = np.linspace(17, 87, 6)
    xsecs = [(0, 0, 1), (0, 3.5, 1)] + [
        (1 - np.cosd(angle), 3.5 + 0.5 * np.sind(angle), np.cosd(angle))
        for angle in angles
    ]
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[x, y, 0], chord=chord, airfoil=asb.Airfoil("naca2412")
                    )
                    for x, y, chord in xsecs
                ],
            )
        ]
    )


@pytest.mark.parametrize("spanwise_resolution", [4, 16])
@pytest.mark.parametrize("alpha, CL", [(4, 0.534), (8, 0.876)])
def test_round_wing_tip(alpha, CL, spanwise_resolution):
    """
    The quarter-chord line is swept by up to 80 degrees at the tip. The expected lift is that of
    `VortexLatticeMethod`, and the derivatives are close to those of the same wing without rounding.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # It converges
        aero = asb.LiftingLine(
            airplane=make_wing_with_a_round_tip(),
            op_point=asb.OperatingPoint(velocity=60, alpha_deg=alpha),
            spanwise_resolution=spanwise_resolution,
        ).run_with_stability_derivatives(beta=False, q=False, r=False)
    assert aero["CL"] == pytest.approx(CL, rel=0.06)
    assert aero["CD"] == pytest.approx({4: 0.017, 8: 0.040}[alpha], rel=0.05)
    assert aero["CLa"] == pytest.approx(5.0, rel=0.05)
    assert aero["x_np"] == pytest.approx(0.255, abs=0.02)
    assert aero["Clp"] == pytest.approx(-0.6, rel=0.1)


def test_solution_past_stall():
    """
    Past stall, the steps of the solver used to overshoot. The expected values are the solution of
    the same equations, from 200 steps of 40% of the size.
    """
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[x, y, 0], chord=chord, airfoil=asb.Airfoil("naca2412")
                    )
                    for x, y, chord in [(0, 0, 2), (1.96, 1.13, 0.04)]
                ],
            )
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # It converges
        aero = asb.LiftingLine(
            airplane=airplane, op_point=asb.OperatingPoint(velocity=60, alpha_deg=25)
        ).run()
    assert aero["CL"] == pytest.approx(0.8713, abs=0.002)
    assert aero["CD"] == pytest.approx(0.3654, abs=0.002)


@pytest.mark.parametrize(
    "xsecs",
    [
        [(0, 0, 0, 1.5), (1.8, 1.5, 0, 1), (3, 4.5, 0, 0.5)],  # A crank
        [(0, 0, 0, 3), (1.8, 0.4, 0, 1.2), (2.2, 3, 0, 0.6)],  # A strake
        [(0, 0, 0, 1), (1.2, 4, 0.3, 0.4)],  # Taper, sweep and dihedral
    ],
)
@pytest.mark.parametrize("spanwise_resolution", [4, 12])
def test_induced_drag_is_that_of_the_wake(xsecs, spanwise_resolution, monkeypatch):
    """
    The induced drag from the velocities at the lifting line must be that from the wake far downstream (in
    the Trefftz plane). This holds only if each strip sees another one as the other one sees it; without that,
    the drag was up to 30% too low.
    """

    def get_flat_plate_aerodynamics(*args, alphas, **kwargs):
        return {"CL": 2 * np.pi * np.sind(alphas), "CD": 0 * alphas, "CM": 0 * alphas}

    monkeypatch.setattr(
        lifting_line, "_get_swept_section_aerodynamics", get_flat_plate_aerodynamics
    )
    analysis = asb.LiftingLine(
        airplane=asb.Airplane(
            wings=[
                asb.Wing(
                    symmetric=True,
                    xsecs=[
                        asb.WingXSec(xyz_le=[x, y, z], chord=chord, airfoil=airfoil)
                        for x, y, z, chord in xsecs
                    ],
                )
            ]
        ),
        op_point=make_op_point(),
        spanwise_resolution=spanwise_resolution,
    )
    drag = analysis.run()["D"]

    left, right = [
        np.array(vertices)[:, 1:]  # y and z
        for vertices in (analysis.left_vortex_vertices, analysis.right_vortex_vertices)
    ]
    centers = left + analysis._get_strip_centers()[:, None] * (right - left)
    normal_force = 0  # Of the velocities that the trailing vortices induce there, on the bound vortices
    for vertices, sign in ((left, 1), (right, -1)):
        dy, dz = [centers[:, [i]] - vertices[:, i] for i in range(2)]
        v, w = [
            sign * (d / (dy**2 + dz**2)) @ analysis.vortex_strengths / (2 * np.pi)
            for d in (dz, -dy)
        ]
        widths = right - left
        normal_force = normal_force + w * widths[:, 0] - v * widths[:, 1]
    density = analysis.op_point.atmosphere.density()
    drag_of_wake = -density / 2 * np.sum(analysis.vortex_strengths * normal_force)

    assert drag == pytest.approx(drag_of_wake, rel=0.03)


@pytest.mark.parametrize(
    "wings",
    [
        [[(0, 0, 0, 1), (0.4, 4, 0, 0.6), (0.8, 4.05, 0.8, 0.3)]],  # A winglet
        [[(0, 0, 0, 1, 5), (0.2, 3, 3, 0.7, 2)]],  # 45 degrees of dihedral, with twist
        [[(0, 0, 0, 1), (0, 2, 0, 1), (0, 4, 0, 1)], [(0, 2, 0, 1), (0, 2, 1, 1)]],
        [[(0, 0, 0, 1), (0, 4, 0, 1)], [(0, 2, 0, 1), (0, 2, 1, 1)]],
    ],
    ids=["winglet", "dihedral", "fin on a wing", "fin between two cross-sections"],
)
@pytest.mark.parametrize("beta", [0, 5])
def test_drag_converges_at_corners(wings, beta):
    """With 24 strips, the drag of the fin on a wing was once 15% higher than with 4, and rising."""
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        [x, y, z], chord, twist_deg=sum(twist), airfoil=airfoil
                    )
                    for x, y, z, chord, *twist in xsecs
                ],
            )
            for xsecs in wings
        ]
    )
    coarse, fine = [
        asb.LiftingLine(
            airplane,
            asb.OperatingPoint(velocity=20, alpha_deg=5, beta_deg=beta),
            spanwise_resolution=n,
        ).run()
        for n in (4, 24)
    ]
    for key in ("CL", "CD"):
        assert coarse[key] == pytest.approx(fine[key], rel=0.02)


@pytest.mark.parametrize(
    "get_other_wing",
    [
        lambda y: [(0.2, y, 0, 0.8), (0.6, y, 1, 0.5)],  # A fin
        lambda y: [
            (0.4, 0.3, -1, 0.4),
            (0.4, y, 0, 0.4),
        ],  # A strut behind the quarter chord
        lambda y: [
            (0.3, 0.3, -1, 0.4),
            (0.3, y, 0, 0.4),
        ],  # A strut at the quarter chord
    ],
    ids=["fin", "strut", "strut at the quarter chord"],
)
def test_wing_that_ends_on_another_wing(get_other_wing):
    """
    The wing has no cross-section there. With 3 strips, one of its control points is at y = 2. With the second
    strut, the lift coefficient used to jump between -0.1 and 5 there.
    """

    def get_CL(y, spanwise_resolution=3):
        wings = [
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[x, y, z], chord=chord, airfoil=airfoil)
                    for x, y, z, chord in xsecs
                ],
            )
            for xsecs in ([(0, 0, 0, 1), (0.4, 4, 0, 0.6)], get_other_wing(y))
        ]
        return asb.LiftingLine(
            airplane=asb.Airplane(wings=wings, s_ref=6.4),
            op_point=asb.OperatingPoint(velocity=20, alpha_deg=5, beta_deg=5),
            spanwise_resolution=spanwise_resolution,
        ).run()["CL"]

    CLs = [get_CL(y) for y in (1.95, 1.999999, 2, 2.000001, 2.05)]
    # With the smooth solid cores (`_get_solid_core_factor()`), the strut at the quarter chord changes CL by 0.0074 here
    # (0.0022 with the kinked cores of Rankine vortices): the cost of a core without kinks.
    assert max(CLs) - min(CLs) < 0.01
    assert CLs[2] == pytest.approx(get_CL(2, spanwise_resolution=16), rel=0.02)


def test_offset_between_the_lifting_lines_of_an_h_tail():
    """
    Where the quarter chords of a tail and its fins do not quite meet, their strong vortices must still cancel. The
    pitching moment used to change by 4% within 2 cm.
    """

    def get_Cm(offset, tail_semispan=1.2):
        return asb.LiftingLine(
            airplane=asb.Airplane(
                wings=[
                    asb.Wing(
                        symmetric=True,
                        xsecs=[
                            asb.WingXSec(xyz_le=[x, y, z], chord=chord, airfoil=airfoil)
                            for x, y, z, chord in xsecs
                        ],
                    )
                    for xsecs in (
                        [(0, 0, 0, 1), (0.3, 4, 0, 0.7)],
                        [(5, 0, 0.3, 0.6), (5, tail_semispan, 0.3, 0.6)],
                        [
                            (5 + offset, 1.2, -0.2, 0.6),
                            (5 + offset, 1.2, 0.3, 0.6),
                            (5 + offset, 1.2, 1, 0.5),
                        ],
                    )
                ],
                xyz_ref=[0.25, 0, 0],
            ),
            op_point=asb.OperatingPoint(velocity=20, alpha_deg=5),
            spanwise_resolution=8,
        ).run()["Cm"]

    assert get_Cm(0.02) == pytest.approx(get_Cm(0), rel=0.005)
    assert get_Cm(-0.02) == pytest.approx(get_Cm(0), rel=0.005)
    # The tail goes a little past the fin. The angle between the two must not be that of this little piece.
    assert get_Cm(0.1, tail_semispan=1.201) == pytest.approx(get_Cm(0.1), rel=0.01)


@pytest.mark.parametrize("Analysis", [asb.LiftingLine, asb.VortexLatticeMethod])
def test_strut_to_the_tip_of_a_wing(Analysis):
    """
    At a small angle, the lifting lines must keep their distance, also if the wings meet end to end. There, the tip vortices
    of the two are resolved: the core of the wake of one where it reaches another wing does not blur them.
    """

    def get_CL(distance_from_tip, spanwise_resolution=4):
        y = 4 - distance_from_tip
        return Analysis(
            airplane=asb.Airplane(
                wings=[
                    asb.Wing(
                        symmetric=True,
                        xsecs=[
                            asb.WingXSec(xyz_le=[x, y, z], chord=chord, airfoil=airfoil)
                            for x, y, z, chord in xsecs
                        ],
                    )
                    for xsecs in (
                        [(0, 0, 1, 1), (0, 4, 1, 1)],
                        [(0.4, 0.3, 0, 0.4), (0.4, y, 1, 0.4)],
                    )
                ]
            ),
            op_point=asb.OperatingPoint(velocity=20, alpha_deg=5),
            spanwise_resolution=spanwise_resolution,
        ).run()["CL"]

    CL = get_CL(0)
    assert CL == pytest.approx(get_CL(0, spanwise_resolution=16), rel=0.03)
    # The joint fades smoothly as the gap opens, until 10% of the strut's chord (4 cm): CL by 0.9% at 3 cm
    for distance_from_tip in (0.002, 0.01, 0.03):
        assert get_CL(distance_from_tip) == pytest.approx(CL, rel=0.01)


def test_fin_is_fully_joined_near_a_cross_section_of_the_wing():
    """
    A fin that stands on the wing is joined to it in full, also near one of the wing's cross-sections, where two of its
    sections are close (with a Lehmer mean of the sections, the joint dipped to 0.836 at 3.5 cm from it). The fin is not
    symmetric, so it sees both halves of the wing, of which only one is under it.
    """

    def get_joint(y_fin, ys):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in ys],
        )
        fin = asb.Wing(
            xsecs=[
                asb.WingXSec(xyz_le=[0.3, y_fin, z], chord=0.5, airfoil=airfoil)
                for z in (0, 0.8)
            ]
        )
        analysis = asb.LiftingLine(
            airplane=asb.Airplane(wings=[wing, fin]),
            op_point=asb.OperatingPoint(velocity=20, alpha_deg=5, beta_deg=3),
            spanwise_resolution=4,
        )
        analysis.run()
        return analysis._get_joints()[1, 0]

    for y_fin in (1.95, 1.965, 2.0, 2.035):
        assert get_joint(y_fin, (0, 2, 4)) == 1
    assert get_joint(0, (0, 4)) == 1  # A fin at the root, which both halves see alike: counted once


def test_strut_at_an_angle_between_a_strut_and_a_winglet():
    """
    Whether the offset between the lifting lines of two joined wings counts, as for a strut, or not, as for a winglet,
    fades smoothly between angles of 60 and 90 degrees between them, with its derivatives: here at about 75 degrees.
    """
    torch = pytest.importorskip("torch")

    def get_CL(y):
        return asb.LiftingLine(
            airplane=asb.Airplane(
                wings=[
                    asb.Wing(
                        symmetric=True,
                        xsecs=[
                            asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=airfoil)
                            for xyz_le, chord in xsecs
                        ],
                    )
                    for xsecs in (
                        [([0, 0, 1], 1), ([0, 4, 1], 1)],
                        [([0.6, 0.3, 0], 0.3), ([0.6, y, 1], 0.3)],
                    )
                ]
            ),
            op_point=asb.OperatingPoint(velocity=20, alpha_deg=5),
            spanwise_resolution=4,
        ).run()["CL"]

    step = 1e-6
    for y0 in (0.55, 0.57):
        expected = (get_CL(y0 + step) - get_CL(y0 - step)) / (2 * step)
        opti = asb.Opti()
        y = opti.variable(init_guess=y0)
        assert opti.value(np.gradient_of(get_CL, y)) == pytest.approx(expected, rel=1e-4)
        y = torch.tensor(y0, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(get_CL(y), y)
        assert float(slope) == pytest.approx(expected, rel=1e-4)


def test_swept_winglet_as_a_wing_of_its_own():
    """
    The winglet has 67 degrees of sweep. The strong vortices of the two wings at the joint only cancel if each
    strip sees the lifting lines of both as straight there. Otherwise, the drag was up to 80% too high.
    """
    root, tip, winglet_tip = [
        asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=airfoil)
        for xyz_le, chord in [([0, 0, 0], 1), ([0.3, 3, 0], 0.8), ([1.5, 3, 0.5], 0.8)]
    ]
    one, two = [
        asb.LiftingLine(
            airplane=asb.Airplane(
                wings=[asb.Wing(symmetric=True, xsecs=xsecs) for xsecs in wings],
                s_ref=5.4,
                c_ref=0.9,
                b_ref=6,
            ),
            op_point=asb.OperatingPoint(velocity=20, alpha_deg=5),
        ).run()
        for wings in ([[root, tip, winglet_tip]], [[root, tip], [tip, winglet_tip]])
    ]
    for key in ("CL", "CD", "Cm"):
        assert two[key] == pytest.approx(one[key], rel=0.03)


def test_angles_of_attack_do_not_wind_around(monkeypatch):
    """
    At the corners of a joined wing, whose halves are connected by a section of only 5 cm, the induced velocity on narrow
    strips is larger than that of the air. When the angle of attack was linear in it, the solver found solutions
    with angles of up to 570 degrees there.
    """
    all_alphas = []

    def get_aerodynamics(*args, alphas, **kwargs):
        all_alphas.append(alphas)
        return _get_swept_section_aerodynamics(*args, alphas=alphas, **kwargs)

    monkeypatch.setattr(
        lifting_line, "_get_swept_section_aerodynamics", get_aerodynamics
    )
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=asb.Airfoil("naca2412"))
            for xyz_le, chord in [
                ([0, 0, 0], 1),
                ([2.5, 5, 0.3], 0.5),
                ([3, 5, 0.35], 0.5),
                ([5, 0, 1], 0.8),
            ]
        ],
    )
    asb.LiftingLine(
        airplane=asb.Airplane(wings=[wing]),
        op_point=make_op_point(),
        spanwise_resolution=8,
    ).run()
    assert np.max(np.abs(all_alphas[-1])) < 90  # The air comes from the front


def test_wing_that_folds_back_over_itself():
    """
    A joined wing whose halves are only 0.2 m apart, drawn as one wing, has the lift of its parts, drawn as
    separate wings. Its halves are close to each other, but far from each other along the lifting line. The
    fin between them has 81 degrees of sweep, so this needs a finer mesh than the default. (The frames turn along the
    whole wing, so its upper half is upside down, unlike the upper wing drawn on its own: hence a symmetric airfoil.)
    """
    root, tip, upper_tip, upper_root = [
        asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=asb.Airfoil("naca0012"))
        for xyz_le, chord in [
            ([0, 0, 0], 1),
            ([0.3, 3, 0], 0.8),
            ([1.6, 3, 0.2], 0.8),
            ([1.3, 0, 0.2], 1),
        ]
    ]

    def get_CL(*wings):
        return asb.LiftingLine(
            airplane=asb.Airplane(
                wings=[asb.Wing(symmetric=True, xsecs=xsecs) for xsecs in wings],
                s_ref=5.4,
            ),
            op_point=make_op_point(),
            spanwise_resolution=8,
        ).run()["CL"]

    CL = get_CL([root, tip, upper_tip, upper_root])
    CL_of_parts = get_CL([root, tip], [upper_tip, upper_root], [tip, upper_tip])
    assert CL == pytest.approx(CL_of_parts, rel=0.05)


def test_nonlinear_lifting_line_without_a_solution(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("Solver failed.")

    monkeypatch.setattr(asb.Opti, "solve", fail)
    with pytest.raises(RuntimeError, match="VortexLatticeMethod"):
        asb.NonlinearLiftingLine(
            airplane=make_rectangular_wing_airplane(),
            op_point=make_op_point(),
            spanwise_resolution=1,
        ).run()


def test_nonlinear_lifting_line_past_stall():
    """
    The solver used to start from zero lift, from where it found no solution for this wing. It now
    starts from the solution of `LiftingLine`.
    """
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[y / 4, y, 0],
                        chord=chord,
                        airfoil=asb.Airfoil("naca4412"),
                    )
                    for y, chord in [(0, 1.5), (4, 0.6)]
                ],
            )
        ]
    )
    aero = asb.NonlinearLiftingLine(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=50, alpha_deg=18),
        spanwise_resolution=6,
    ).run()
    assert 1.4 < aero["CL"] < 1.7


def test_stability_derivatives_of_nonlinear_lifting_line():
    """Both lifting lines solve the same equations, so their derivatives agree."""
    airplane = make_wing_and_tail_airplane()
    airplane.parts[1].xsecs[1].xyz_le[2] = 0.2  # Dihedral, for a side force
    kwargs: dict[str, Any] = {
        "airplane": airplane,
        "op_point": asb.OperatingPoint(velocity=15, alpha_deg=5, beta_deg=2),
        "spanwise_resolution": 2,
    }
    analysis = asb.NonlinearLiftingLine(**kwargs)
    aero = analysis.run_with_stability_derivatives(p=False)
    expected = asb.LiftingLine(
        model_size="medium", **kwargs
    ).run_with_stability_derivatives(p=False)

    assert not aero.keys() & {"CLp", "CDp"}  # "CDp" used to be the profile drag
    for key in ("CLa", "CDa", "Cma", "x_np", "CYb", "Cnb", "CLq", "Cmq", "Cnr"):
        assert aero[key] == pytest.approx(expected[key], rel=0.03)

    assert aero["CD_induced"] + aero["CD_profile"] == pytest.approx(aero["CD"])

    # Each run solves only its own equations
    CL, n_variables = aero["CL"], analysis.opti.nx
    assert analysis.run()["CL"] == pytest.approx(CL)
    assert analysis.opti.nx == n_variables

    # A batch of one gives results of shape (1,), and the analysis keeps its solution, as for a single point
    loads = analysis.get_spanwise_loads()
    analysis.op_point = asb.OperatingPoint(
        velocity=15, alpha_deg=np.array([5.0]), beta_deg=2
    )
    for _ in range(2):  # The analysis keeps its batch
        assert np.shape(analysis.run()["CL"]) == (1,)
    loads_of_one = analysis.get_spanwise_loads()
    assert loads_of_one["CL"][0] == pytest.approx(loads["CL"])
    assert np.shape(loads_of_one["root_shear"]) == (1,)
    one = analysis.run_with_stability_derivatives(p=False)
    assert np.shape(one["Cma"]) == (1,) and one["Cma"][0] == pytest.approx(aero["Cma"])


def test_stability_derivatives_of_nonlinear_lifting_line_with_opti():
    """
    With `opti=`, the vortex strengths are variables of the user's problem, and the stability derivatives are exact
    formulas there, by the implicit function theorem. With two equations for the angle of attack and the chord of the
    tail, one on a stability derivative, the solution is the one that numbers give.
    """
    opti = asb.Opti()
    alpha = opti.variable(init_guess=4.0)
    tail_chord = opti.variable(init_guess=0.25, lower=0.1, upper=0.4)
    airplane = make_wing_and_tail_airplane()
    for xsec in airplane.parts[1].xsecs:  # The tail, as given
        xsec.chord = tail_chord

    def analyze(alpha, **kwargs):
        op_point = asb.OperatingPoint(velocity=15, alpha_deg=alpha, beta_deg=2)
        return asb.NonlinearLiftingLine(
            airplane, op_point, spanwise_resolution=2, **kwargs
        )

    aero = analyze(alpha, opti=opti).run_with_stability_derivatives(p=False, r=False)
    opti.subject_to([aero["CL"] == 0.5, aero["Cma"] == -3.5])
    sol = opti.solve(verbose=False, max_runtime=120)

    airplane = sol(airplane)
    expected = analyze(sol(alpha)).run_with_stability_derivatives(p=False, r=False)
    assert expected["CL"] == pytest.approx(0.5, abs=1e-8)
    assert expected["Cma"] == pytest.approx(-3.5, abs=1e-8)
    for key in ("CLa", "CYb", "Cnb", "Cmq", "x_np"):
        assert sol(aero[key]) == pytest.approx(expected[key], rel=1e-8, abs=1e-12), key


def test_nonlinear_lifting_line_in_opti_starts_from_lifting_line():
    """
    In an `Opti`, the vortex strengths start at the solution of `LiftingLine` at the problem's initial guess. From zeros,
    IPOPT cycled for 100 iterations here: at 10 m/s, the tail's naca0010 runs at a Reynolds number of about 5e4, where
    NeuralFoil's lift jumps by about 0.2 within half a degree (a laminar separation bubble), and the solution lies on
    that jump. From `LiftingLine`, it takes 11. The solution is that of numbers.
    """
    foil, tail_foil = asb.Airfoil("naca2412"), asb.Airfoil("naca0010")

    def wing(name, xsecs, **kwargs):
        return asb.Wing(
            name=name,
            xsecs=[
                asb.WingXSec(xyz_le=xyz, chord=chord, twist_deg=twist, airfoil=af)
                for xyz, chord, twist, af in xsecs
            ],
            **kwargs,
        )

    airplane = asb.Airplane(
        wings=[
            wing("wing", [([0, 0, 0], 0.25, 2, foil), ([0.05, 1, 0.08], 0.12, -1, foil)], symmetric=True),
            wing("htail", [([1, 0, 0.05], 0.12, -3, tail_foil), ([1.04, 0.3, 0.05], 0.07, -3, tail_foil)], symmetric=True),
            wing("vtail", [([1, 0, 0.05], 0.14, 0, tail_foil), ([1.06, 0, 0.3], 0.08, 0, tail_foil)]),
        ],
        xyz_ref=[0.08, 0, 0],
    )

    def make_op_point(alpha):
        return asb.OperatingPoint(velocity=10, alpha_deg=alpha, beta_deg=-2, p=0.1, q=0.05, r=-0.1)

    opti = asb.Opti()
    alpha = opti.variable(init_guess=4, lower=-5, upper=12)
    aero = asb.NonlinearLiftingLine(airplane, make_op_point(alpha)).run_with_stability_derivatives()
    opti.subject_to(aero["CL"] == 0.4)
    opti.minimize(aero["CD"] + 0.1 * aero["Cma"] ** 2)
    sol = opti.solve(verbose=False, max_iter=20)

    expected = asb.NonlinearLiftingLine(airplane, make_op_point(sol(alpha))).run()
    assert expected["CL"] == pytest.approx(0.4, abs=1e-6)


@pytest.mark.parametrize("beta", [0, 2])
def test_nonlinear_lifting_line_with_opti_on_a_wing_with_a_stabilizer_and_fin(beta):
    """
    The layout of the guide `design-to-parts`: the fin's root is joined to the stabilizer's, so that the lifting lines
    are straightened near the joint. Far from it, the weights of that are tiny Gaussians, whose second derivatives were
    NaN in an `Opti` (`Invalid_Number_Detected`), with the wing's chord a variable. The solution is that of numbers.
    """
    foil, tail_foil = asb.Airfoil("sd7037"), asb.Airfoil("naca0008")

    def make_airplane(chord):
        def wing(name, xsecs, **kwargs):
            return asb.Wing(
                name=name,
                xsecs=[
                    asb.WingXSec(xyz_le=xyz, chord=c, twist_deg=twist, airfoil=af)
                    for xyz, c, twist, af in xsecs
                ],
                **kwargs,
            )

        return asb.Airplane(
            wings=[
                wing(
                    "Wing",
                    [([0, 0, 0], chord, 2, foil), ([0.075 * chord, 0.75, 0.03], 0.7 * chord, 0, foil)],
                    symmetric=True,
                ),
                wing(
                    "Stabilizer",
                    [([0.7, 0, 0], 0.1, 0, tail_foil), ([0.72, 0.2, 0], 0.07, 0, tail_foil)],
                    symmetric=True,
                ),
                wing("Fin", [([0.7, 0, 0], 0.11, 0, tail_foil), ([0.75, 0, 0.14], 0.07, 0, tail_foil)]),
            ]
        )

    op_point = asb.OperatingPoint(velocity=20, alpha_deg=3, beta_deg=beta)
    opti = asb.Opti()
    chord = opti.variable(init_guess=0.2, lower=0.1, upper=0.4)
    opti.subject_to(chord == 0.149)
    aero = asb.NonlinearLiftingLine(airplane=make_airplane(chord), op_point=op_point).run()
    sol = opti.solve(verbose=False)
    expected = asb.NonlinearLiftingLine(airplane=make_airplane(0.149), op_point=op_point).run()
    assert sol(aero["CL"]) == pytest.approx(expected["CL"], rel=1e-6)


def test_gradients_in_single_precision_with_a_joint_far_from_a_wing():
    """
    Where a winglet joins the wing, the tail is far from the joint: the closeness of all its strips to it underflows in
    single precision. The mean place of its lifting line there, by that closeness, is taken by its logarithm, without a
    floor. The lift and its gradient by the wingspan are those of double precision.
    """
    torch = pytest.importorskip("torch")

    def get_CL(span):
        winglet = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, span / 2, 0], chord=0.25, airfoil=airfoil),
                asb.WingXSec(xyz_le=[0.1, span / 2, 0.2], chord=0.1, airfoil=airfoil),
            ],
        )
        airplane = asb.Airplane(wings=[*make_wing_and_tail_airplane(wing_span=span).wings, winglet])
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=4)
        return asb.LiftingLine(airplane, op_point, spanwise_resolution=2).run()["CL"]

    results = {}
    for dtype in (torch.float32, torch.float64):
        span = torch.tensor(2.0, dtype=dtype, requires_grad=True)
        CL = get_CL(span)
        (slope,) = torch.autograd.grad(CL, span)
        results[dtype] = float(CL), float(slope)
    assert onp.isfinite(results[torch.float32]).all()
    assert results[torch.float32] == pytest.approx(results[torch.float64], rel=1e-4)
    assert results[torch.float64][0] == pytest.approx(get_CL(2.0), rel=1e-12)


def test_second_derivatives_with_two_wings_in_pytorch():
    """
    The bound vortices of another wing have no core at the strip's edges: an infinite radius, whose 1 / radius^2 made
    PyTorch's second derivatives NaN (2 * radius times 0). They are finite, and those of CasADi.
    """
    torch = pytest.importorskip("torch")
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=4, beta_deg=2)

    def get_aero(x):
        airplane = make_wing_and_tail_airplane(wing_span=x[0], tail_span=x[1])
        aero = asb.LiftingLine(airplane, op_point, spanwise_resolution=2).run()
        return np.stack([aero["CL"], aero["Cn"]])

    hessian = torch.func.hessian(get_aero)(torch.tensor([2.0, 0.6], dtype=torch.float64))
    opti = asb.Opti()
    x = opti.parameter(value=[2.0, 0.6])
    expected = opti.value(opti.jacobian(opti.jacobian(get_aero(x), x), x))
    assert torch.isfinite(hessian).all()
    for i in range(2):  # CL, Cn
        assert hessian[i].numpy() == pytest.approx(expected[i], rel=1e-8, abs=1e-8 * onp.abs(expected[i]).max())


@pytest.mark.parametrize(
    "analysis", [asb.LiftingLine, asb.NonlinearLiftingLine, asb.VortexLatticeMethod, asb.AeroBuildup]
)
def test_single_precision_with_forward_derivatives(analysis):
    """
    In single precision, the results and their derivatives by the span and the angle of attack, from `torch.func.jacfwd()`,
    are those of double precision. There, PyTorch made the derivatives of a number (a tensor of no axes) times a float
    double, and then failed to multiply matrices of both.
    """
    torch = pytest.importorskip("torch")

    def get_aero(x):
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=x[1], beta_deg=2)
        aero = analysis(make_wing_and_tail_airplane(wing_span=x[0]), op_point).run()
        return np.stack([aero["CL"], aero["CD"], aero["Cm"], aero["Cn"]])

    results = {}
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor([2.0, 4.0], dtype=dtype)
        values, slopes = get_aero(x), torch.func.jacfwd(get_aero)(x)
        assert values.dtype == slopes.dtype == dtype
        results[dtype] = values.double().numpy(), slopes.double().numpy()
    for single, double in zip(results[torch.float32], results[torch.float64]):
        assert single == pytest.approx(double, rel=1e-4, abs=1e-4 * onp.abs(double).max())


def test_a_joint_that_opens_has_no_kink():
    """
    A winglet moves outboard from the wingtip by a gap, as an optimizer may move it. The lift is C1 there: its slope
    is continuous where the joint opens, and the second derivative is finite (it was NaN in PyTorch), and that of
    finite differences of the slope in the open joint. (The squared distance to a strip is C1 only, so the second
    derivative steps at 0.)
    """
    torch = pytest.importorskip("torch")
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=4)

    def get_CL(gap):
        winglet = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, 1 + gap, 0], chord=0.25, airfoil=airfoil),
                asb.WingXSec(xyz_le=[0.1, 1.05 + gap, 0.2], chord=0.1, airfoil=airfoil),
            ],
        )
        airplane = asb.Airplane(wings=[*make_wing_and_tail_airplane().wings, winglet])
        return asb.LiftingLine(airplane, op_point, spanwise_resolution=2).run()["CL"]

    def get_slope(gap):
        gap = torch.tensor(gap, dtype=torch.float64, requires_grad=True)
        (slope,) = torch.autograd.grad(get_CL(gap), gap)
        return float(slope)

    assert get_slope(1e-7) == pytest.approx(get_slope(-1e-7), rel=1e-5)
    for gap in (0.0, 0.003):  # Closed, and open by a quarter of the joint's radius
        curvature = float(torch.func.hessian(get_CL)(torch.tensor(gap, dtype=torch.float64)))
        assert onp.isfinite(curvature)
    step = 1e-5
    assert curvature == pytest.approx((get_slope(gap + step) - get_slope(gap - step)) / (2 * step), rel=1e-4)


@pytest.mark.parametrize("q", [0.5, 0.003, 0.002, 0.0016])
def test_combine_of_tiny_smooth_steps_has_second_derivatives(q):
    """
    Far from a joint, the smooth steps that say whether the lifting lines there are offset are tiny (below 1e-150 at
    q = 0.002), and their squares underflow: `_combine()` of their sums had NaN second derivatives in PyTorch. By their
    logarithms, these are finite and those of CasADi, and the value is that of `_combine()` where that has one.
    """
    torch = pytest.importorskip("torch")
    factors = onp.array([1, 0.7, 0.5])

    def combine(c):
        logarithms = _log_smooth_step(np.array([k * q * c for k in factors]))
        return _combine_logarithms([logarithms, logarithms - np.log(2)])  # Steps S and S / 2

    c = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    (slope,) = torch.autograd.grad(combine(c), c, create_graph=True)
    (curvature,) = torch.autograd.grad(slope, c)
    opti = asb.Opti()
    c = opti.parameter(value=1.0)
    expected = opti.value(opti.jacobian(opti.jacobian(combine(c), c), c))
    assert float(curvature) == pytest.approx(expected, rel=1e-8)
    assert 0 < expected < 1
    steps = _smooth_step(factors * q)
    if steps.sum() ** 2 > 0:  # Where the squares don't underflow
        assert combine(1.0) == pytest.approx(_combine([*steps, *steps / 2]), rel=1e-12)


def test_nonlinear_lifting_line_with_airfoil_method_that_needs_numbers():
    """It can't solve with such a method, and says so at once, without a warning of finite differences first."""

    class AirfoilWithStallDrag(asb.Airfoil):
        def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
            aero = super().get_aero_from_neuralfoil(alpha_deg=alpha_deg, **kwargs)
            if float(alpha_deg) > 10:
                aero["CD"] += 0.1
            return aero

    airplane = make_wing_and_tail_airplane()
    for xsec in airplane.parts[0].xsecs:  # The first wing, as given
        xsec.airfoil = AirfoilWithStallDrag("naca2412")
    analysis = asb.NonlinearLiftingLine(airplane, make_op_point())
    for method in (analysis.run, analysis.run_with_stability_derivatives):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(
                TypeError,
                match=r"AirfoilWithStallDrag.get_aero_from_neuralfoil\(\) needs numbers, but NonlinearLiftingLine",
            ):
                method()
        assert not [w for w in caught if "finite differences" in str(w.message)]


@pytest.mark.parametrize("analysis", [asb.LiftingLine, asb.NonlinearLiftingLine])
@pytest.mark.parametrize("trailing_edge", [True, False])
def test_leading_and_trailing_edge_control_surfaces(analysis, trailing_edge):
    """
    AeroBuildup finds the lift in another way: 5% below the converged lifting lines with a surface at the leading edge,
    and 3% to 4% below with one at the trailing edge. With 2 panels per section, the lifting lines were 4% higher.
    """
    surface = asb.ControlSurface(
        deflection_deg=10, hinge_point=0.15, trailing_edge=trailing_edge
    )
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, y, 0],
                chord=1,
                airfoil=asb.Airfoil("naca2412"),
                control_surfaces=[surface],
            )
            for y in (0, 4)
        ],
    )
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=4)
    CL = analysis(airplane, op_point, spanwise_resolution=8).run()["CL"]
    expected = asb.AeroBuildup(airplane, op_point, model_size="medium").run()["CL"]
    assert CL == pytest.approx(expected, rel=0.1)


def test_second_derivatives_of_lifting_line_with_a_variable():
    """
    With variables, the solution gets its derivatives from two Newton steps, whose Jacobian must be exact, with the exact
    slopes of the airfoils, for exact second derivatives, as for the Hessian of a problem. Each derivative that is taken
    adds a step, so that the Hessian of a limit on a stability derivative is exact, too.
    """
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(xyz_le=[0, y, 0], chord=1 - 0.5 * y, airfoil=airfoil)
                    for y in (0, 1)
                ],
            )
        ]
    )

    def get_CL(alpha):
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=alpha)
        return asb.LiftingLine(airplane, op_point, spanwise_resolution=2).run()["CL"]

    def get_slope(alpha):
        return np.gradient_of(get_CL, alpha)

    opti = asb.Opti()
    alpha = opti.variable(init_guess=8.0)
    curvature = np.gradient_of(get_slope, alpha)
    third = np.gradient_of(lambda alpha: np.gradient_of(get_slope, alpha), alpha)
    opti.subject_to(alpha == 8.0)
    sol = opti.solve(verbose=False)
    step = 1e-4
    difference = (get_slope(8 + step) - get_slope(8 - step)) / (2 * step)
    assert sol(curvature) == pytest.approx(difference, rel=1e-7)
    step = 1e-2
    difference = (
        get_slope(8 + step) - 2 * get_slope(8) + get_slope(8 - step)
    ) / step**2
    assert sol(third) == pytest.approx(difference, rel=1e-4)


@pytest.mark.parametrize("wind", [False, True])
def test_lifting_line_in_opti_near_stall_from_a_poor_guess(wind):
    """
    In an `Opti`, the strengths come from a run with numbers wherever the optimizer evaluates the problem, so that the
    optimum is that of a run at its values, also near stall, from far away, with trailing vortices along the wind, and
    with an airfoil's own method.
    """

    class AirfoilWithMoreDrag(asb.Airfoil):
        def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
            aero = super().get_aero_from_neuralfoil(alpha_deg=alpha_deg, **kwargs)
            return aero | {"CD": aero["CD"] + 1e-4 * alpha_deg**2}

    def make(chord, alpha):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=chord * (1 - 0.4 * y), airfoil=AirfoilWithMoreDrag("naca2412"))
                for y in (0, 1)
            ],
        )
        airplane = asb.Airplane(wings=[wing], s_ref=1.6, c_ref=0.8, b_ref=2)
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=alpha, beta_deg=3)
        return asb.LiftingLine(
            airplane, op_point, spanwise_resolution=3, align_trailing_vortices_with_wind=wind
        ).run()

    opti = asb.Opti()
    chord = opti.variable(init_guess=0.4, lower=0.2)
    alpha = opti.variable(init_guess=16.0, lower=-10, upper=20)
    aero = make(chord, alpha)
    opti.subject_to(aero["L"] == 700)  # Near the largest lift of the best chord
    opti.minimize(aero["D"])
    sol = opti.solve(verbose=False)
    numbers = make(sol(chord), sol(alpha))
    assert sol(alpha) > 10
    for key in ("CL", "CD", "Cm", "CY"):
        assert sol(aero[key]) == pytest.approx(numbers[key], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("analysis", [asb.LiftingLine, asb.NonlinearLiftingLine])
@pytest.mark.parametrize("y_root, warns", [(0.17e-3, True), (0, False), (0.3, False)])
def test_lifting_lines_warn_about_a_root_that_misses_its_mirror_image(
    analysis, y_root, warns
):
    """As the vortex lattice: a gap of 0.34 mm between the halves of a symmetric wing warns; none, or 0.6 m, doesn't."""
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=0.2, airfoil=airfoil)
            for y in (y_root, y_root + 1)
        ],
    )

    def analyze():
        analysis(
            airplane=asb.Airplane(wings=[wing]),
            op_point=make_op_point(),
            spanwise_resolution=2,
        ).run()

    if warns:
        with pytest.warns(UserWarning, match=r"0\.34 mm .* mirror image.*y = 0") as caught:
            analyze()
        assert [w.filename for w in caught if "mirror image" in str(w.message)] == [__file__]
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            analyze()
        assert not [w for w in caught if "mirror image" in str(w.message)]


def count_airfoil_runs(monkeypatch) -> list:
    """Count the runs of NeuralFoil in `LiftingLine`: each one of a whole stack of sections."""
    runs = []
    original = lifting_line._get_swept_section_aerodynamics
    original_lift_with_slopes = getattr(original, "lift_with_slopes")  # noqa: B009 (set in `sweep_theory`)

    def counted(*args, **kwargs):
        runs.append(1)
        return original(*args, **kwargs)

    def counted_lift_with_slopes(*args, **kwargs):
        runs.append(1)
        return original_lift_with_slopes(*args, **kwargs)

    setattr(counted, "lift_with_slopes", counted_lift_with_slopes)  # noqa: B010 (a function has no such attribute)
    monkeypatch.setattr(lifting_line, "_get_swept_section_aerodynamics", counted)
    return runs


def test_batch_of_operating_points(monkeypatch):
    """
    A batch of operating points, of any shape, gives the results of single runs, in the shape of the batch. All points
    are solved at once: NeuralFoil runs as often as for the point that takes the most Newton steps. The analysis keeps the
    batch's solution, for `get_spanwise_loads()`.
    """
    airplane = make_wing_and_tail_airplane()
    airplane.fuselages = [make_fuselage()]
    state: dict[str, Any] = {"velocity": 15, "beta_deg": 3, "p": 0.2, "q": 0.1, "r": -0.2}
    alphas = np.array([-4.0, 2.0, 9.0, 14.0])
    runs = count_airfoil_runs(monkeypatch)

    def analyze(**kwargs):
        return asb.LiftingLine(
            airplane, asb.OperatingPoint(**kwargs), spanwise_resolution=2
        )

    singles, runs_of_singles = [], []
    for alpha in alphas:
        runs.clear()
        analysis = analyze(alpha_deg=alpha, **state)
        singles.append((analysis.run(), analysis.get_spanwise_loads(0)))
        runs_of_singles.append(len(runs))

    runs.clear()
    batch = analyze(alpha_deg=alphas, **state)
    aero = batch.run()
    assert 0 < len(runs) <= max(runs_of_singles)
    n = batch.n_panels
    assert np.shape(batch.vortex_strengths) == (4, n)
    assert np.shape(batch.forces_geometry) == (4, n, 3)
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert np.shape(aero[key]) == (4,)
        assert aero[key] == pytest.approx([s[key] for s, _ in singles], rel=1e-12)
    assert np.shape(aero["F_g"]) == (4, 3)
    assert np.shape(aero["wing_aero_components"][1].F_g) == (4, 3)
    loads = batch.get_spanwise_loads(0)
    for key in ("CL", "bending_moment"):
        assert np.shape(loads[key]) == (4, len(loads["y"]))
        expected = onp.stack([l[key] for _, l in singles])
        assert loads[key] == pytest.approx(expected, rel=1e-10, abs=1e-12)

    # A grid of angles of attack and of sideslip
    grid = analyze(
        velocity=15, alpha_deg=alphas[:2, None], beta_deg=np.array([0.0, 4.0, 8.0])
    ).run()
    for key in ("CL", "Cn"):
        assert np.shape(grid[key]) == (2, 3)
        expected = [
            [analyze(velocity=15, alpha_deg=a, beta_deg=b).run()[key] for b in (0, 4, 8)]
            for a in alphas[:2]
        ]
        assert grid[key] == pytest.approx(onp.array(expected), rel=1e-12, abs=1e-14)


def test_batch_of_operating_points_in_opti_and_pytorch():
    """In an `Opti` and in PyTorch, a batch gives the results of single runs, and its derivatives are theirs."""
    torch = pytest.importorskip("torch")
    airplane = make_wing_and_tail_airplane()

    def get_CL(alpha):
        op_point = asb.OperatingPoint(velocity=15, alpha_deg=alpha, beta_deg=2)
        return asb.LiftingLine(airplane, op_point, spanwise_resolution=2).run()["CL"]

    targets = onp.array([0.2, 0.6, 0.9])
    opti = asb.Opti()
    alpha = opti.variable(init_guess=onp.zeros(3))
    CL = get_CL(alpha)
    slopes_in_opti = opti.jacobian(CL, alpha)
    opti.subject_to(CL == targets)
    sol = opti.solve(verbose=False)
    assert [get_CL(a) for a in sol(alpha)] == pytest.approx(targets, abs=1e-8)

    def get_slopes(alphas):
        alphas = torch.tensor(alphas, dtype=torch.float64, requires_grad=True)
        [slopes] = torch.autograd.grad(torch.sum(get_CL(alphas)), alphas)
        return slopes.numpy()

    slopes = onp.array([get_slopes(a) for a in sol(alpha)])
    assert get_slopes(sol(alpha)) == pytest.approx(slopes, rel=1e-10)
    assert sol(slopes_in_opti) == pytest.approx(onp.diag(slopes), rel=1e-8, abs=1e-12)


SCALAR_ANGLE_BATCHES = {  # Batches in which some inputs, such as the angles, are the same for all points
    "altitude": {"atmosphere": asb.Atmosphere(altitude=np.array([0.0, 2000, 4000, 8000]))},
    "velocity": {"velocity": np.array([10.0, 15, 20])},
    "beta": {"beta_deg": np.array([-5.0, 0, 5])},
    "p": {"p": np.array([-0.3, 0, 0.3])},
    "q": {"q": np.array([-0.3, 0, 0.3])},
    "r": {"r": np.array([-0.3, 0, 0.3])},
    "altitude x velocity": {
        "velocity": np.array([10.0, 15, 20]),
        "atmosphere": asb.Atmosphere(altitude=np.array([[0.0], [4000]])),
    },
}


@pytest.mark.parametrize("batch", SCALAR_ANGLE_BATCHES.values(), ids=SCALAR_ANGLE_BATCHES.keys())
def test_batch_in_which_some_inputs_are_scalars(batch):
    """A batch gives the results of single runs also where only some inputs vary, such as only the altitude."""
    airplane = make_wing_and_tail_airplane()
    inputs: dict[str, Any] = {"velocity": 15, "alpha_deg": 4, **batch}
    op_point = asb.OperatingPoint(**inputs)
    aero = asb.LiftingLine(airplane, op_point, spanwise_resolution=2).run()
    shape = op_point._batch_shape()
    for index in onp.ndindex(shape):
        single = asb.LiftingLine(airplane, op_point[index], spanwise_resolution=2).run()
        for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            assert np.shape(aero[key]) == shape
            assert aero[key][index] == pytest.approx(single[key], rel=1e-12, abs=1e-14)


def test_batch_in_which_some_inputs_are_scalars_in_opti():
    """In an `Opti`, a vector of airspeeds as variables, and a scalar angle of attack as a variable with a batch of altitudes."""
    airplane = make_wing_and_tail_airplane()

    def analyze(**kwargs):
        inputs: dict[str, Any] = {"velocity": 15, "alpha_deg": 4, **kwargs}
        op_point = asb.OperatingPoint(**inputs)
        return asb.LiftingLine(airplane, op_point, spanwise_resolution=2).run()

    targets = onp.array([15.0, 25.0, 40.0])  # Lift [N]
    opti = asb.Opti()
    velocity = opti.variable(init_guess=onp.full(3, 15.0))
    opti.subject_to(analyze(velocity=velocity)["L"] == targets)
    sol = opti.solve(verbose=False)
    assert [analyze(velocity=v)["L"] for v in sol(velocity)] == pytest.approx(targets, rel=1e-8)

    altitudes = onp.array([0.0, 3000, 6000])
    opti = asb.Opti()
    alpha = opti.variable(init_guess=4.0)
    CL = analyze(alpha_deg=alpha, atmosphere=asb.Atmosphere(altitude=altitudes))["CL"]
    opti.subject_to(np.mean(CL) == 0.5)
    sol = opti.solve(verbose=False)
    singles = [analyze(alpha_deg=sol(alpha), atmosphere=asb.Atmosphere(altitude=h))["CL"] for h in altitudes]
    assert sol(CL) == pytest.approx(singles, rel=1e-8)
    assert np.mean(singles) == pytest.approx(0.5, rel=1e-6)  # To the tolerance of the solver


def test_draw_a_batch_of_one():
    """A batch of one draws as its single point does."""
    pytest.importorskip("plotly")
    op_point = asb.OperatingPoint(velocity=15, alpha_deg=np.array([4.0]))
    analysis = asb.LiftingLine(make_wing_and_tail_airplane(), op_point, spanwise_resolution=2)
    analysis.run()
    analysis.draw(backend="plotly", show=False, draw_streamlines=False)


def test_explain_with_the_residuals_constrained_outside():
    """
    With `run(solve=False)`, the user's constraint on the residuals determines the vortex strengths, so `explain()` holds
    them by default, and lets them follow that constraint if they are among its `states`.
    """
    opti = asb.Opti()
    alpha = opti.variable(init_guess=5, lower=0, upper=10)
    analysis = asb.NonlinearLiftingLine(
        airplane=make_rectangular_wing_airplane(),
        op_point=asb.OperatingPoint(velocity=10, alpha_deg=alpha),
        spanwise_resolution=2,
        opti=opti,
    )
    aero = analysis.run(solve=False)
    opti.subject_to(aero["residuals"] == 0)
    opti.subject_to(aero["CL"] >= 0.3, name="lift")
    opti.minimize(alpha)
    sol = opti.solve(verbose=False)

    following = sol.explain(alpha, states=[analysis.vortex_strengths])
    pushes = {t["term"]: t["push"] for t in following["terms"]}
    assert following["states"] == np.size(analysis.vortex_strengths)
    assert pushes.pop("objective") == pytest.approx(-1)
    assert pushes.pop("lift") == pytest.approx(1)
    assert list(pushes.values()) == pytest.approx([0] * len(pushes), abs=1e-6)  # Bounds

    held = sol.explain(alpha)  # The constraint on the residuals pushes too
    assert held["states"] == 0
    assert sum(t["push"] for t in held["terms"]) == pytest.approx(0, abs=1e-8)
    assert any("residuals" in t["term"] for t in held["terms"])
    with pytest.raises(RuntimeError, match=r"unsolved: vortex_strengths \(nonlinear_lifting_line\.py:\d+\)"):
        opti.analyze()  # It would hold them, whose equations are the user's, at their guesses


@pytest.mark.parametrize("analysis", ["LiftingLine", "NonlinearLiftingLine"])
def test_smooth_wing_of_different_airfoils_has_their_airfoils_along_its_span(analysis):
    """
    The strips of a smooth wing get the airfoils of its curve where they are, as those of its straight pieces do: they
    got the airfoils of the curve's first pieces, so the wing of naca0012 to naca4412 had those of its root along
    its span: here CL 32% low, and 17% on a wing of NACA airfoils of 1 to 4% camber.
    """
    xsecs = [
        asb.WingXSec(xyz_le=[0.05 * y, y, 0], chord=1.0 - 0.1 * y, airfoil=asb.Airfoil(name))
        for y, name in enumerate(["naca0012", "naca2412", "naca4412", "naca6412"])
    ]
    smooth = asb.Wing(symmetric=True, loft="smooth", xsecs=xsecs)
    op_point = asb.OperatingPoint(velocity=30, alpha_deg=4)
    model = getattr(asb, analysis)

    def lift(wing, resolution):
        return model(asb.Airplane(wings=[wing], xyz_ref=[0.25, 0, 0]), op_point, spanwise_resolution=resolution).run()["CL"]

    assert lift(smooth, 8) == pytest.approx(lift(smooth.subdivide_sections(8), 1), rel=5e-3)  # (Was 32% off)
