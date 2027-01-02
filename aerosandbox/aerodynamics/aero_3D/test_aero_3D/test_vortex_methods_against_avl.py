"""
Compares the vortex-lattice and lifting-line analyses with AVL 3.40.

The AVL results are stored here, so these tests don't need AVL. They come from `asb.AVL` on the
airplanes below, with a fine lattice (cosine spacing, 8 panels along the chord, and 40 along the
semispan of a wing), AVL's thickness correction turned off (`cl_alpha_factor=1`), and all surfaces in one
component (`component=1`). The analyses here have far fewer strips.
"""

from typing import Literal

import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import pytest

airfoil = asb.Airfoil("naca0006")
# AVL does not know the Reynolds number. This air has a tenth of the usual viscosity, for Reynolds numbers above 5e6: below
# 1e6, the lift slope of thin airfoils near zero lift is up to 50% higher than that of thin-airfoil theory.
op_point = asb.OperatingPoint(
    atmosphere=asb.UniformFluid(
        density=1.225, dynamic_viscosity=1.8e-6, speed_of_sound=340, pressure=101325
    ),
    velocity=20,
    alpha_deg=4,
)


def make_wing(*xsecs, symmetric=True, airfoil=airfoil) -> asb.Wing:
    """Make a wing from tuples of (xyz_le, chord, twist)."""
    return asb.Wing(
        symmetric=symmetric,
        xsecs=[
            asb.WingXSec(xyz_le=xyz_le, chord=chord, twist_deg=twist, airfoil=airfoil)
            for xyz_le, chord, twist in xsecs
        ],
    )


def make_airplane(name: Literal["conventional", "flying wing", "T-tail"]) -> asb.Airplane:
    """Make one of three airplanes. Their moment references are not at the origin."""
    if name == "conventional":
        wings = [
            make_wing(([0, 0, 0], 1, 0), ([0.1, 4, 0.2], 0.6, 0)),
            make_wing(([4, 0, 0.2], 0.6, -2), ([4.1, 1.2, 0.2], 0.4, -2)),
            make_wing(([4, 0, 0.2], 0.6, 0), ([4.3, 0, 1.1], 0.4, 0), symmetric=False),
        ]
        return asb.Airplane(
            wings=wings, xyz_ref=[0.4, 0, 0.1], s_ref=6.4, c_ref=0.8, b_ref=8
        )
    elif name == "flying wing":
        wings = [make_wing(([1, 0, 0], 1.2, 0), ([3.31, 4, 0], 0.6, 0))]
        return asb.Airplane(
            wings=wings, xyz_ref=[2, 0, 0], s_ref=7.2, c_ref=0.93, b_ref=8
        )
    elif name == "T-tail":
        wings = [
            make_wing(([0, 0, 0], 1.2, 1), ([1.87, 4, 0.3], 0.5, 1)),
            make_wing(([4, 0, 0.3], 0.9, 0), ([4.6, 0, 1.3], 0.7, 0), symmetric=False),
            make_wing(([4.6, 0, 1.3], 0.7, -1), ([5.2, 1.4, 1.3], 0.4, -1)),
        ]
        return asb.Airplane(
            wings=wings, xyz_ref=[1, 0, -0.1], s_ref=6.8, c_ref=0.9, b_ref=8
        )


def make_analysis(AnalysisClass, airplane, op_point=op_point):
    """Set up an analysis with 8 strips per wing section."""
    return AnalysisClass(airplane=airplane, op_point=op_point, spanwise_resolution=8)


@pytest.mark.parametrize(
    "name, avl",
    [
        ("conventional", {"Clp": -0.5496, "Cmq": -34.38, "Cnr": -0.1149}),
        ("flying wing", {"Clp": -0.4785, "Cmq": -4.725, "Cnr": 0.0000}),
        ("T-tail", {"Clp": -0.5111, "Cmq": -41.15, "Cnr": -0.1204}),
    ],
)
@pytest.mark.parametrize(
    "AnalysisClass, rel, abs",
    [
        (asb.VortexLatticeMethod, 0.01, 0.006),
        # Lifting-line theory overestimates the lift of wings with a low aspect ratio, such as the fin
        # of the conventional airplane, with an aspect ratio of 1.8, and the damping by 3% to 12% here.
        (asb.LiftingLine, 0.13, 0.01),
    ],
)
def test_damping_derivatives(name, avl, AnalysisClass, rel, abs):
    """The airplane turns about its moment reference point, and the rates change the lift."""
    aero = make_analysis(
        AnalysisClass, make_airplane(name)
    ).run_with_stability_derivatives(alpha=False, beta=False)
    for key, value in avl.items():
        assert aero[key] == pytest.approx(value, rel=rel, abs=abs)


@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_damping_of_swept_surfaces(AnalysisClass):
    """
    The sections' moment of the flow's curvature comes from its change across the chord perpendicular to the lifting
    line, so the sweep changes how far the lifting lines' damping is from a fine vortex lattice's by at most 6%: `Cmq` of
    a wing of aspect ratio 8 and `Cnr` of a fin of aspect ratio 3, about their aerodynamic centers, unswept and with 30
    degrees of sweep. (`VortexLatticeMethod` with 10 panels along the chord and 16 along each semispan.) Taken along the
    streamwise chord, it was 1 / cos^2(sweep) too large: the swept surfaces overshot by 6% to 17% more.
    """
    lattice = {0: (-0.7118, -0.07000), 30: (-2.7415, -0.16327)}
    ratios = {}
    for sweep, (Cmq, Cnr) in lattice.items():
        wing = make_wing(([0, 0, 0], 1, 0), ([4 * np.tand(sweep), 4, 0], 1, 0))
        fin = make_wing(([0, 0, 0], 1, 0), ([3 * np.tand(sweep), 0, 3], 1, 0), symmetric=False)
        wing_aero, fin_aero = [
            make_analysis(
                AnalysisClass,
                asb.Airplane(wings=[w], xyz_ref=w.aerodynamic_center(), s_ref=w.area(), c_ref=1, b_ref=span),
                op_point=point,
            ).run_with_stability_derivatives(alpha=False, beta=False, p=False, **{rate: False})
            for w, span, point, rate in (
                (wing, 8, op_point, "r"),
                (fin, 3, asb.OperatingPoint(velocity=20), "q"),
            )
        ]
        ratios[sweep] = np.array([wing_aero["Cmq"] / Cmq, fin_aero["Cnr"] / Cnr])
    assert ratios[30] == pytest.approx(ratios[0], rel=0.06)


@pytest.mark.parametrize(
    "AnalysisClass",
    [asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine],
)
def test_moving_the_airplane_and_its_moment_reference(AnalysisClass):
    """Nothing changes if an airplane that turns moves together with its moment reference."""
    airplane = make_airplane("flying wing")
    offset = np.array([-7, 0, 3])
    moved_airplane = asb.Airplane(
        wings=[wing.translate(offset) for wing in airplane.wings],
        xyz_ref=airplane.xyz_ref + offset,
        s_ref=airplane.s_ref,
        c_ref=airplane.c_ref,
        b_ref=airplane.b_ref,
    )
    turning = asb.OperatingPoint(
        velocity=20, alpha_deg=4, beta_deg=3, p=0.5, q=0.3, r=0.2
    )

    aero, moved_aero = [
        AnalysisClass(airplane=ap, op_point=turning, spanwise_resolution=4).run()
        for ap in (airplane, moved_airplane)
    ]
    for key in ["CL", "CD", "CY", "Cl", "Cm", "Cn"]:
        assert moved_aero[key] == pytest.approx(aero[key], abs=1e-6)


@pytest.mark.parametrize(
    "airfoil_name, alpha, sweep, avl",
    [
        ("naca0012", 4, 20, {"CL": 0.308, "Cm": -0.205}),
        ("naca0012", 4, 40, {"CL": 0.263, "Cm": -0.422}),
        ("naca0012", 4, 55, {"CL": 0.207, "Cm": -0.584}),
        ("naca4412", 0, 40, {"CL": 0.279, "Cm": -0.541}),
        ("naca4412", 4, 40, {"CL": 0.541, "Cm": -0.961}),
    ],
)
@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_swept_wing_in_lifting_line(airfoil_name, alpha, sweep, avl, AnalysisClass):
    """A wing with a constant chord and an aspect ratio of 8."""
    aero = make_analysis(
        AnalysisClass,
        airplane=asb.Airplane(
            wings=[
                make_wing(
                    ([0, 0, 0], 1, 0),
                    ([4 * np.tand(sweep), 4, 0], 1, 0),
                    airfoil=asb.Airfoil(airfoil_name),
                )
            ],
            xyz_ref=[0.25, 0, 0],
            s_ref=8,
            c_ref=1,
            b_ref=8,
        ),
        op_point=asb.OperatingPoint(velocity=50, alpha_deg=alpha),
    ).run()
    for key, value in avl.items():
        assert aero[key] == pytest.approx(value, rel=0.13)


@pytest.mark.parametrize("sweep, avl", [(-30, 0.290), (30, 0.290), (60, 0.184)])
def test_swept_wing_in_lifting_line_on_any_mesh(sweep, avl):
    """
    A wing with a constant chord and an aspect ratio of 8. `LiftingLine` gives 7% more lift than AVL for
    the wing without sweep, too, where AVL has a lift coefficient of 0.322. So this compares the ratio
    of both.
    """

    def get_CL(sweep, spanwise_resolution):
        airplane = asb.Airplane(
            wings=[
                make_wing(
                    ([0, 0, 0], 1, 0),
                    ([4 * np.tand(sweep), 4, 0], 1, 0),
                    airfoil=asb.Airfoil("naca0012"),
                )
            ]
        )
        return asb.LiftingLine(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=50, alpha_deg=4),
            spanwise_resolution=spanwise_resolution,
        ).run()["CL"]

    ratios = [get_CL(sweep, n) / get_CL(0, n) for n in (4, 16)]
    assert ratios == pytest.approx([avl / 0.322] * 2, rel=0.07)
    assert ratios[1] == pytest.approx(ratios[0], rel=0.02)


def test_lift_along_the_span_of_a_strake():
    """
    The lift per meter of span near the root, relative to the mean of the wing, is close to that of
    `VortexLatticeMethod`, already with 4 strips. (With a lifting line that is not at right angles to the
    chord, it was 30% too low.)
    """
    airplane = asb.Airplane(
        wings=[
            make_wing(([0, 0, 0], 3, 0), ([1.8, 0.4, 0], 1.2, 0), ([2.2, 3, 0], 0.6, 0))
        ]
    )
    ratios = []
    for analysis in (
        asb.LiftingLine(airplane, op_point),
        asb.VortexLatticeMethod(airplane, op_point, spanwise_resolution=8),
    ):
        lift = analysis.run()["L"]
        loads = analysis.get_spanwise_loads()
        ratios.append(np.interp(0.2, loads["y"], loads["lift_per_span"]) / lift)
    assert ratios[0] == pytest.approx(ratios[1], rel=0.12)


@pytest.mark.parametrize("AnalysisClass", [asb.AeroBuildup, asb.LiftingLine])
def test_rate_derivatives_have_small_steps(AnalysisClass):
    """
    Compare the derivatives by the pitch rate with central differences. Drag changes with the square of the
    lift, so `CDq` shows the size of the step: it used to be off by 32% on a light airplane.
    """
    airplane = make_airplane("conventional")
    op_point = asb.OperatingPoint(velocity=40, alpha_deg=4)
    aero = AnalysisClass(airplane, op_point).run_with_stability_derivatives()

    step = 1e-5  # Of q * c_ref / (2 * velocity)
    ahead, behind = [
        AnalysisClass(
            airplane,
            asb.OperatingPoint(
                velocity=40, alpha_deg=4, q=sign * step * 2 * 40 / airplane.c_ref
            ),
        ).run()
        for sign in (1, -1)
    ]
    for coefficient in ("CL", "CD", "Cm"):
        expected = (ahead[coefficient] - behind[coefficient]) / (2 * step)
        assert aero[coefficient + "q"] == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize(
    "name, CLq", [("conventional", 10.88), ("flying wing", 6.457), ("T-tail", 13.32)]
)
@pytest.mark.parametrize(
    "AnalysisClass, rel", [(asb.VortexLatticeMethod, 0.01), (asb.LiftingLine, 0.08)]
)
def test_lift_due_to_pitch_rate(name, CLq, AnalysisClass, rel):
    """A pitch rate changes the lift of a wing, even if the wing turns about its quarter chord."""
    aero = make_analysis(
        AnalysisClass, make_airplane(name)
    ).run_with_stability_derivatives(alpha=False, beta=False, p=False, r=False)
    assert aero["CLq"] == pytest.approx(CLq, rel=rel)


@pytest.mark.parametrize("AnalysisClass", [asb.VortexLatticeMethod, asb.LiftingLine])
def test_gradients_in_opti(AnalysisClass):
    """Compare the gradients of CL and Cl, by automatic differentiation, with finite differences."""

    def analyze(alpha, x_tip, p):
        airplane = asb.Airplane(
            wings=[
                make_wing(
                    ([0, 0, 0], 1, 0),
                    ([x_tip, 3, 0.3], 0.6, 0),
                    airfoil=asb.Airfoil("naca4412"),
                )
            ],
            xyz_ref=[0.5, 0, 0],
            s_ref=5,
            c_ref=1,
            b_ref=6,
        )
        aero = AnalysisClass(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=30, alpha_deg=alpha, beta_deg=5, p=p),
            spanwise_resolution=3,
        ).run()
        return aero["CL"] + aero["Cl"]

    point = {"alpha": 6, "x_tip": 1.5, "p": 0.5}

    opti = asb.Opti()
    parameters = {key: opti.parameter(value=x) for key, x in point.items()}
    expression = analyze(**parameters)
    result = opti.variable(init_guess=1)
    opti.subject_to(result == expression)
    sol = opti.solve(verbose=False)
    assert sol(result) == pytest.approx(analyze(**point), rel=1e-6)

    for key, step in {"alpha": 1e-3, "x_tip": 1e-4, "p": 1e-3}.items():
        finite_difference = (
            analyze(**{**point, key: point[key] + step})
            - analyze(**{**point, key: point[key] - step})
        ) / (2 * step)
        assert sol(cas.jacobian(expression, parameters[key])) == pytest.approx(
            finite_difference, rel=1e-3, abs=1e-6
        )


@pytest.mark.parametrize(
    "sweep, dihedral, avl_value", [(0, 0, -0.0458), (30, 0, -0.1003), (0, 5, -0.1205)]
)
@pytest.mark.parametrize(
    "AnalysisClass, rel",
    [
        (asb.VortexLatticeMethod, 0.01),
        (asb.LiftingLine, 0.15),
        (asb.NonlinearLiftingLine, 0.15),
    ],
)
def test_dihedral_effect(sweep, dihedral, avl_value, AnalysisClass, rel):
    """
    The rolling moment due to sideslip of a rectangular wing with an aspect ratio of 8, at alpha = 6
    degrees, beta = -3 and 3 degrees, and a Mach number of 0.18.

    Without the force on the chordwise legs of the vortices, it would be zero for the wing that has
    neither sweep nor dihedral.
    """
    airplane = asb.Airplane(
        wings=[
            make_wing(
                ([0, 0, 0], 1, 0),
                ([4 * np.tand(sweep), 4, 4 * np.tand(dihedral)], 1, 0),
            )
        ],
        xyz_ref=[0.25, 0, 0],
        s_ref=8,
        c_ref=1,
        b_ref=8,
    )
    Cl_left, Cl_right = [
        make_analysis(
            AnalysisClass,
            airplane,
            op_point=asb.OperatingPoint(velocity=60, alpha_deg=6, beta_deg=beta),
        ).run()["Cl"]
        for beta in (-3, 3)
    ]
    assert (Cl_right - Cl_left) / np.radians(6) == pytest.approx(avl_value, rel=rel)


@pytest.mark.parametrize(
    "name, avl",
    [
        ("conventional", {"Clb": -0.0736, "Cnp": -0.0773, "Clr": 0.0568}),
        ("flying wing", {"Clb": -0.0569, "Cnp": -0.0786, "Clr": 0.0552}),
        ("T-tail", {"Clb": -0.1699, "Cnp": -0.0651, "Clr": 0.1268}),
    ],
)
@pytest.mark.parametrize(
    "AnalysisClass, rel", [(asb.VortexLatticeMethod, 0.02), (asb.LiftingLine, 0.27)]
)
def test_lateral_derivatives(name, avl, AnalysisClass, rel):
    aero = make_analysis(
        AnalysisClass, make_airplane(name)
    ).run_with_stability_derivatives(alpha=False, q=False)
    for key, value in avl.items():
        assert aero[key] == pytest.approx(value, rel=rel)


@pytest.mark.parametrize("chordwise_resolution", [1, 2, 4])
def test_camber_lift_for_any_number_of_chordwise_panels(chordwise_resolution):
    """
    By thin-airfoil theory, a parabolic camber line with a height of 4% of the chord has a lift
    coefficient of 4 * pi * 0.04 = 0.503 at zero angle of attack.
    """
    x = np.linspace(0, 1, 101)
    camber = 0.16 * x * (1 - x)
    parabola = asb.Airfoil(
        name="Parabolic camber",
        coordinates=np.concatenate(
            [
                np.stack([x[::-1], camber[::-1] + 1e-9], axis=1),
                np.stack([x[1:], camber[1:] - 1e-9], axis=1),
            ]
        ),
    )
    aero = asb.VortexLatticeMethod(
        airplane=asb.Airplane(
            wings=[make_wing(([0, 0, 0], 1, 0), ([0, 200, 0], 1, 0), airfoil=parabola)]
        ),
        op_point=asb.OperatingPoint(velocity=20, alpha_deg=0),
        spanwise_resolution=20,
        chordwise_resolution=chordwise_resolution,
    ).run()
    assert aero["CL"] == pytest.approx(4 * np.pi * 0.04, rel=0.015)


@pytest.mark.parametrize(
    "sweep, deflection, avl",
    [
        (0, 0, {"CL": 0.3484, "Cm": -0.0999}),
        (30, 0, {"CL": 0.3081, "Cm": -0.4315}),
        (30, 5, {"CL": 0.5068, "Cm": -0.6931}),
    ],
)
def test_cambered_wing_with_and_without_a_flap(sweep, deflection, avl):
    """
    A rectangular wing with an aspect ratio of 8, a NACA 4412 airfoil and a full-span flap with its
    hinge line inside a panel of AVL. With the flap deflected, AVL has 48 panels along the chord: with 8, its
    increment of lift was 6% smaller (CL 0.4945, Cm -0.6783).
    """
    wing = make_wing(
        ([0, 0, 0], 1, 0),
        ([4 * np.tand(sweep), 4, 0], 1, 0),
        airfoil=asb.Airfoil("naca4412"),
    )
    wing.xsecs[0].control_surfaces = [
        asb.ControlSurface(hinge_point=0.72, deflection_deg=deflection)
    ]
    aero = asb.VortexLatticeMethod(
        airplane=asb.Airplane(
            wings=[wing], xyz_ref=[0.25, 0, 0], s_ref=8, c_ref=1, b_ref=8
        ),
        op_point=asb.OperatingPoint(velocity=20, alpha_deg=0),
    ).run()
    # AVL adds the slopes of the camber line and of the flap; the VLM adds their angles, so that a
    # flap on a cambered airfoil has about 1% more lift. With 10 panels along the chord, the pitching
    # moment due to camber is 2% too small.
    for key, value in avl.items():
        assert aero[key] == pytest.approx(value, rel=0.02)


@pytest.mark.parametrize("sweep", [35, 60])
@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_sweep_does_not_change_the_drag_at_zero_lift(sweep, AnalysisClass):
    """At a constant streamwise section, this drag is mostly friction."""
    CD_straight, CD_swept = [
        make_analysis(
            AnalysisClass,
            airplane=asb.Airplane(
                wings=[
                    make_wing(
                        ([0, 0, 0], 1, 0),
                        ([4 * np.tand(angle), 4, 0], 1, 0),
                        airfoil=asb.Airfoil("naca0012"),
                    )
                ],
            ),
            op_point=asb.OperatingPoint(velocity=60, alpha_deg=0),
        ).run()["CD"]
        for angle in (0, sweep)
    ]
    assert CD_swept == pytest.approx(CD_straight, rel=0.03)
