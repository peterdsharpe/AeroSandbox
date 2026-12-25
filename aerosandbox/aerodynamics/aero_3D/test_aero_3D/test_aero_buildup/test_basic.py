import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import pytest
from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.conventional import (
    airplane,
)


def test_aero_buildup():
    analysis = asb.AeroBuildup(
        airplane=airplane,
        op_point=asb.OperatingPoint(),
    )
    aero = analysis.run()
    assert aero is not None  ### Verify analysis produces results


def test_symmetric_wing_lateral_quantities_are_zero():
    """
    A symmetric wing in symmetric flight (beta = p = r = 0) must produce zero side force,
    rolling moment, and yawing moment. This exercises the mirrored-section branch of
    AeroBuildup.wing_aerodynamics (mirror_across_XZ), which must not corrupt the shared
    per-section aerodynamic-center data.
    """
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.0, airfoil=asb.Airfoil("naca4412")),
            asb.WingXSec(
                xyz_le=[0.2, 5, 0.5], chord=0.6, airfoil=asb.Airfoil("naca4412")
            ),
        ],
    )
    test_airplane = asb.Airplane(wings=[wing], s_ref=8, c_ref=0.8, b_ref=10)
    aero = asb.AeroBuildup(
        airplane=test_airplane,
        op_point=asb.OperatingPoint(velocity=25, alpha=5),
        xyz_ref=[0.3, 0, 0],
    ).run()

    assert aero["F_b"][1] == pytest.approx(0, abs=1e-8)  # Side force
    assert aero["l_b"] == pytest.approx(0, abs=1e-8)  # Rolling moment
    assert aero["n_b"] == pytest.approx(0, abs=1e-8)  # Yawing moment
    assert aero["L"] > 0  # Sanity check: the wing is lifting


def test_results_have_the_shape_of_the_operating_point():
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=asb.Airfoil("naca4412"))
            for y in (0, 5)
        ],
    )
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[-2, 0, 0], radius=0),
            asb.FuselageXSec(xyz_c=[4, 0, 0], radius=0.5),
        ]
    )
    airplane = asb.Airplane(wings=[wing], fuselages=[fuselage])

    for alpha in (5, np.array([5.0]), np.linspace(0, 5, 3)):
        aero = asb.AeroBuildup(
            airplane=airplane, op_point=asb.OperatingPoint(velocity=20, alpha=alpha)
        ).run_with_stability_derivatives()

        for key in ("L", "CL", "CD", "Cm", "CLa", "x_np"):
            assert np.shape(aero[key]) == np.shape(alpha)
        assert all(np.shape(component) == np.shape(alpha) for component in aero["F_g"])


@pytest.mark.parametrize("AnalysisClass", [asb.AeroBuildup, asb.VortexLatticeMethod])
@pytest.mark.parametrize("name", ["velocity", "alpha"])
def test_one_nan_does_not_change_the_other_points(AnalysisClass, name):
    """
    Flight data often have gaps. A speed of NaN used to turn off the transonic model for all points, which halved the drag
    of this wing at Mach 0.8.
    """
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, y, 0], chord=1, airfoil=asb.Airfoil("rae2822")
                    )
                    for y in (0, 4)
                ],
            )
        ]
    )
    state = {"velocity": np.array([100.0, 270.0]), "alpha": np.array([2.0, 2.0])}

    def get_results():
        aero = AnalysisClass(airplane, asb.OperatingPoint(**state)).run()
        return np.array([aero["CL"], aero["CD"], aero["Cm"]])

    expected = get_results()
    state[name] = np.array([np.nan, state[name][1]])
    results = get_results()
    assert results[:, 1] == pytest.approx(expected[:, 1], rel=1e-10)
    assert np.all(np.isnan(results[:, 0]))


def test_stability_derivatives_of_array_operating_points():
    """
    The derivatives of an array of operating points must equal those of one point at a time, and the analysis must not
    change the arrays that the user passed.
    """
    alpha = np.array([0, 3, 6])  # Integers, on purpose
    beta = np.array([0.0, 2.0, -1.0])

    def derivatives(alpha, beta):
        return asb.AeroBuildup(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=20, alpha=alpha, beta=beta),
        ).run_with_stability_derivatives()

    together = derivatives(alpha, beta)
    one_by_one = [derivatives(a, b) for a, b in zip([0, 3, 6], [0.0, 2.0, -1.0])]

    for key in ("CLa", "Cma", "Cnb", "CLb", "Clp", "Cmq", "Cnr", "x_np_lateral"):
        assert together[key] == pytest.approx(
            np.array([float(aero[key]) for aero in one_by_one]), rel=1e-6, abs=1e-6
        )

    assert list(alpha) == [0, 3, 6]
    assert list(beta) == [0.0, 2.0, -1.0]


def make_wing_airplane(
    aspect_ratio=8, taper=1, sweep=0, dihedral=0, airfoil="naca0012", flap=0
):
    """Make an airplane that is a trapezoidal wing with a root chord of 1 m, about the root's quarter-chord point."""
    half_span = aspect_ratio * (1 + taper) / 4
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[
                            y * np.tand(sweep) - 0.25 * chord,
                            y,
                            y * np.tand(dihedral),
                        ],
                        chord=chord,
                        airfoil=asb.Airfoil(airfoil),
                        control_surfaces=[
                            asb.ControlSurface(hinge_point=0.75, deflection=flap)
                        ],
                    )
                    for y, chord in [(0, 1), (half_span, taper)]
                ],
            )
        ],
        xyz_ref=[0, 0, 0],
    )


@pytest.mark.parametrize(
    "aspect_ratio, taper, sweep, avl",
    [(6, 1, 0, 0.05306), (10, 0.6, 20, 0.03237), (16, 0.3, 35, 0.01998)],
)
def test_induced_drag_of_a_wing(aspect_ratio, taper, sweep, avl):
    """
    Compares CDi / CL^2 with the Trefftz-plane result of AVL 3.40, at alpha = 5 deg. (40 spanwise by 8 chordwise
    panels, uniformly spaced.) It is 4% to 5% higher here.
    """
    airplane = make_wing_airplane(aspect_ratio, taper, sweep)
    op_point = asb.OperatingPoint(velocity=30, alpha=5)
    aero = asb.AeroBuildup(airplane, op_point).run()

    CDi = aero["D_induced"] / op_point.dynamic_pressure() / airplane.s_ref
    assert CDi / aero["CL"] ** 2 == pytest.approx(avl, rel=0.06)


def test_moment_does_not_depend_on_the_reference_point():
    """The moments about two points must differ by the cross product of their distance with the force."""
    op_point = asb.OperatingPoint(velocity=20, alpha=6, beta=5)
    shift = np.array([1, 0.5, 2])

    aero, aero_shifted = [
        asb.AeroBuildup(airplane, op_point, xyz_ref=xyz_ref).run()
        for xyz_ref in ([0, 0, 0], shift)
    ]

    assert np.array(aero_shifted["M_g"]) == pytest.approx(
        np.array(aero["M_g"]) - np.cross(shift, np.array(aero["F_g"])), rel=1e-6
    )


@pytest.mark.parametrize(
    "wing, avl",
    [
        (dict(aspect_ratio=8, airfoil="naca4412"), 0.357),
        (dict(aspect_ratio=4, airfoil="naca4412"), 0.291),
        (dict(aspect_ratio=8, flap=5), 0.249),
        (dict(aspect_ratio=4, flap=5), 0.202),
    ],
)
def test_lift_of_camber_and_flaps(wing, avl):
    """
    Compares CL at alpha = 0 with AVL 3.40, for wings with camber or a full-span flap. (32 spanwise by 16 chordwise
    panels, uniformly spaced.) It is within 7% here.
    """
    aero = asb.AeroBuildup(
        make_wing_airplane(**wing), asb.OperatingPoint(velocity=50, alpha=0)
    ).run()
    assert aero["CL"] == pytest.approx(avl, rel=0.1)


def test_mirror_symmetry_in_sideslip():
    """A symmetric airplane must have mirrored forces in mirrored sideslip, also when it is swept and near Mach 1."""
    airplane = make_wing_airplane(sweep=35, taper=0.5)
    left, right = [
        asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=0.8 * 340, alpha=2, beta=beta)
        ).run()
        for beta in (-6, 6)
    ]
    for key, sign in dict(CL=1, CD=1, Cm=1, CY=-1, Cl=-1, Cn=-1).items():
        assert left[key] == pytest.approx(sign * right[key], rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("sweep, avl", [(15, -0.0193), (30, -0.0377), (45, -0.0545)])
def test_roll_due_to_sideslip_from_sweep(sweep, avl):
    """
    Compares the part of Clb (in body axes) that sweep adds with AVL 3.40, for wings with an aspect ratio of 8 at
    alpha = 4 deg. (32 spanwise by 8 chordwise panels, uniformly spaced.) It is 22% to 24% too strong here, since
    AeroBuildup spreads the lift evenly to the wingtips. AVL's Clb of the wing without sweep, which AeroBuildup leaves
    out, is -0.031.
    """
    Clb, Clb_unswept = [
        asb.AeroBuildup(
            make_wing_airplane(sweep=s), asb.OperatingPoint(velocity=50, alpha=4)
        ).run_with_stability_derivatives(alpha=False, p=False, q=False, r=False)["Clb"]
        for s in (sweep, 0)
    ]
    assert Clb - Clb_unswept == pytest.approx(avl, rel=0.25)


@pytest.mark.parametrize("gap, avl", [(1, 0.0625), (4, 0.0486)])
def test_induced_drag_of_a_biplane(gap, avl):
    """
    Compares CDi / CL^2 with the Trefftz-plane result of AVL 3.40, for two wings with an aspect ratio of 8 and a chord
    of 1 m, one above the other. (32 spanwise by 6 chordwise panels each, uniformly spaced.) It is within 5% here.
    """
    wing = make_wing_airplane().wings[0]
    biplane = asb.Airplane(wings=[wing, wing.translate([0, 0, gap])], s_ref=16)
    op_point = asb.OperatingPoint(velocity=30, alpha=5)
    aero = asb.AeroBuildup(biplane, op_point).run()

    CDi = aero["D_induced"] / op_point.dynamic_pressure() / biplane.s_ref
    assert CDi / aero["CL"] ** 2 == pytest.approx(avl, rel=0.06)


def test_induced_drag_of_a_wing_in_two_pieces():
    """The inner and the outer half of a wing must have about the same induced drag together as the whole wing."""

    def make_wing(ys):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=asb.Airfoil("naca0012"))
                for y in ys
            ],
        )

    whole, pieces = [
        asb.AeroBuildup(
            asb.Airplane(wings=wings, s_ref=8),
            asb.OperatingPoint(velocity=30, alpha=5),
        ).run()
        for wings in ([make_wing([0, 4])], [make_wing([0, 2]), make_wing([2, 4])])
    ]
    assert pieces["D_induced"] / pieces["CL"] ** 2 == pytest.approx(
        whole["D_induced"] / whole["CL"] ** 2, rel=0.15
    )


def make_wing_in_pieces(points, chords, cuts, incidence=0):
    """
    Make a symmetric wing from its cross-sections, divided into several wings at some of these.

    Parameters
    ----------
    points, chords : list
        The leading edge and the chord of each cross-section.
    cuts : list[int]
        The cross-sections where one wing ends and the next one starts.
    """
    xsecs = [
        asb.WingXSec(
            xyz_le=point,
            chord=chord,
            twist=incidence,
            airfoil=asb.Airfoil("naca2412"),
        )
        for point, chord in zip(points, chords)
    ]
    ends = [0, *cuts, len(xsecs) - 1]
    return asb.Airplane(
        wings=[
            asb.Wing(symmetric=True, xsecs=xsecs[i : j + 1])
            for i, j in zip(ends[:-1], ends[1:])
        ],
        s_ref=8,
        c_ref=1,
        b_ref=8,
        xyz_ref=[0, 0, 0],
    )


@pytest.mark.parametrize(
    "points, chords, drag_tolerance",
    [
        ([[0, 0, 0], [0, 2, 0], [0, 4, 0]], [1, 0.8, 0.6], 0.15),
        ([[0, 0, 0], [0, 2, 0], [0.1, 4, 0.3]], [1, 1, 1], 0.15),
        ([[0, 0, 0], [0.4, 2, 0], [0.8, 4, 0]], [1, 1, 1], 0.15),
        ([[0, 0, 0], [0.2, 1.5, 0], [0.4, 3, 0.1], [0.6, 4, 0.3]], [1, 0.9, 0.7, 0.4], 0.15),
        ([[0, 0, 0], [0.1, 4, 0.2], [0.3, 4.8, 0.25]], [1, 0.6, 0.3], 0.5),
    ],
    ids=["tapered", "center section and panels", "swept", "three pieces", "tip extension"],
)  # fmt: skip
def test_wing_in_pieces(points, chords, drag_tolerance):
    """
    A wing that is drawn as several wings, side by side, must have about the same results as the whole wing. A short
    piece at the tip gets too much lift here, and with it too much induced drag.
    """
    op_point = asb.OperatingPoint(velocity=30, alpha=2)
    whole, pieces = [
        asb.AeroBuildup(
            make_wing_in_pieces(points, chords, cuts, incidence=3), op_point
        ).run()
        for cuts in ([], range(1, len(points) - 1))
    ]
    assert pieces["CL"] == pytest.approx(whole["CL"], rel=0.06)
    assert pieces["D_induced"] == pytest.approx(whole["D_induced"], rel=drag_tolerance)
    assert pieces["Cm"] == pytest.approx(whole["Cm"], abs=0.03)


def test_canted_fins_on_a_wing():
    """
    The bound vortices of the fins start close to that of the wing, but hardly change its lift: `LiftingLine` gives a
    change of CL by -0.001.
    """
    airplane = make_wing_in_pieces([[0, 0, 0], [0.4, 4, 0]], [1, 0.6], cuts=[])
    fins = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=point, chord=chord, airfoil=asb.Airfoil("naca0010"))
            for point, chord in [([0.2, 1, 0], 0.4), ([0.4, 1.46, 0.39], 0.3)]
        ],
    )
    with_fins = airplane.copy()
    with_fins.wings = [*airplane.wings, fins]
    CL, CL_with_fins = [
        asb.AeroBuildup(x, asb.OperatingPoint(velocity=30, alpha=5)).run()["CL"]
        for x in (airplane, with_fins)
    ]
    assert CL_with_fins == pytest.approx(CL, abs=0.03)


def test_wing_in_pieces_with_variables():
    """This includes the gap at the root of the inner wing, which has no width."""

    def run(y_cut, tip_chord, sweep):
        airplane = make_wing_in_pieces(
            [[0, 0, 0], [0, y_cut, 0], [sweep, 4, 0]], [1, 1, tip_chord], cuts=[1]
        )
        aero = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=30, alpha=5)).run()
        return [aero[key] for key in ("CL", "CD", "Cm")]

    x = cas.MX.sym("x", 3)
    y = cas.vertcat(*run(*cas.vertsplit(x)))
    function = cas.Function("run", [x], [y, cas.jacobian(y, x)])

    x0 = np.array([2, 0.7, 0.1])
    value, jacobian = [output.full() for output in function(x0)]
    assert value[:, 0] == pytest.approx(np.array(run(*x0)), rel=1e-9)
    for i, step in enumerate(1e-4 * np.eye(3)):
        finite_difference = np.array(run(*(x0 + step))) - np.array(run(*(x0 - step)))
        assert jacobian[:, i] == pytest.approx(finite_difference / 2e-4, abs=1e-5)


def make_wing_and_tail(x_tail, z_tail, scale=1):
    """Make a wing with an aspect ratio of 8 and a chord of 1 m, and a tail (or a canard, if x_tail is negative)."""

    def make_wing(x, z, half_span, chord):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[x - 0.25 * chord, y, z],
                    chord=chord,
                    airfoil=asb.Airfoil("naca0012"),
                )
                for y in (0, half_span * scale)
            ],
        )

    return asb.Airplane(
        wings=[make_wing(0, 0, 4, 1), make_wing(x_tail, z_tail, 1.5, 0.6)],
        s_ref=8,
        c_ref=1,
        b_ref=8,
        xyz_ref=[0, 0, 0],
    )


@pytest.mark.parametrize(
    "x_tail, z_tail, avl",
    [
        (4, 0, 0.464),
        (4, 0.5, 0.477),
        (4, 1.5, 0.523),
        (-3, 0, -0.556),
        (-3, 0.3, -0.551),
    ],
)
def test_neutral_point_with_a_tail_or_a_canard(x_tail, z_tail, avl):
    """
    Compares x_np with AVL 3.40, at alpha = 3 deg. (32 or 24 spanwise by 8 chordwise panels, uniformly spaced.)
    AeroBuildup is within 0.04 chords. Without the flow that the wings induce on each other, it is off by 0.16 with the
    first tail.
    """
    aero = asb.AeroBuildup(
        make_wing_and_tail(x_tail, z_tail), asb.OperatingPoint(velocity=50, alpha=3)
    ).run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
    assert aero["x_np"] == pytest.approx(avl, abs=0.04)


def test_wing_with_a_step_and_a_tail():
    """
    A step in the chord of a wing (two cross-sections at the same place) must change the flow at the tail as a very
    short transition does. A step of zero size changes nothing.
    """

    def run(chord_outside, step_width):
        airplane = make_wing_and_tail(4, 0.5)
        root, tip = airplane.wings[0].xsecs
        inside, outside = root.copy(), root.copy()
        inside.xyz_le = root.xyz_le + np.array([0, 1, 0])
        outside.xyz_le = inside.xyz_le + np.array([0, step_width, 0])
        outside.chord = tip.chord = chord_outside
        airplane.wings[0].xsecs = [root, inside, outside, tip]
        aero = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=50, alpha=3)).run()
        return [aero[key] for key in ("CL", "CD", "Cm")]

    assert run(0.5, step_width=0) == pytest.approx(run(0.5, step_width=1e-4), rel=5e-3)

    without_step = make_wing_and_tail(4, 0.5)
    middle = without_step.wings[0].xsecs[0].copy()
    middle.xyz_le = middle.xyz_le + np.array([0, 1, 0])
    without_step.wings[0].xsecs.insert(1, middle)
    aero = asb.AeroBuildup(without_step, asb.OperatingPoint(velocity=50, alpha=3)).run()
    assert run(1, step_width=0) == pytest.approx(
        [aero[key] for key in ("CL", "CD", "Cm")], rel=1e-10
    )


def test_gradients_of_an_airplane_with_two_wings():
    """The gradients with respect to the operating point and the geometry must equal finite differences."""

    def run(x):
        aero = asb.AeroBuildup(
            make_wing_and_tail(4, 0.5, scale=x[1]),
            asb.OperatingPoint(velocity=50, alpha=x[0], beta=2),
        ).run()
        return [aero[key] for key in ("L", "D", "m_b", "n_b")]

    x = cas.MX.sym("x", 2)
    y = cas.vertcat(*run(x))
    function = cas.Function("run", [x], [y, cas.jacobian(y, x)])

    x0 = np.array([3.0, 1.1])
    value, jacobian = [output.full() for output in function(x0)]
    assert value[:, 0] == pytest.approx(np.array(run(x0)), rel=1e-6, abs=1e-6)

    for i, step in enumerate(1e-4 * np.eye(2)):
        finite_difference = np.array(run(x0 + step)) - np.array(run(x0 - step))
        assert jacobian[:, i] == pytest.approx(
            finite_difference / 2e-4, rel=1e-4, abs=1e-3
        )


def test_trim_in_optimization():
    """Trims an airplane with a tail, by its angle of attack and its elevator."""
    opti = asb.Opti()
    alpha = opti.variable(init_guess=0)
    elevator = opti.variable(init_guess=0)

    airplane = make_wing_and_tail(4, 0.5)
    airplane.wings[1].xsecs[0].control_surfaces = [
        asb.ControlSurface(name="elevator", deflection=elevator, hinge_point=0.7)
    ]
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=50, alpha=alpha), xyz_ref=[0.2, 0, 0]
    ).run()
    opti.subject_to([aero["CL"] == 0.5, aero["Cm"] == 0])
    sol = opti.solve(verbose=False)

    assert 4 < sol(alpha) < 6
    assert -5 < sol(elevator) < 0


def make_vee(
    aspect_ratio, dihedral, airfoil="naca0010", taper=1, sweep=0, n_sections=1
):
    """
    Make an airplane that is a wing of two straight halves that meet at an angle. Each has a length of 1 m.

    The aspect ratio and the reference area are measured along the surface.
    """
    root_chord = 4 / aspect_ratio / (1 + taper)
    return asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[
                            s * np.tand(sweep) + 0.25 * root_chord * (1 - taper) * s,
                            s * np.cosd(dihedral),
                            s * np.sind(dihedral),
                        ],
                        chord=root_chord * (1 + (taper - 1) * s),
                        airfoil=asb.Airfoil(airfoil),
                    )
                    for s in np.linspace(0, 1, n_sections + 1)
                ],
            )
        ],
        xyz_ref=[0, 0, 0],
        s_ref=4 / aspect_ratio,
        c_ref=2 / aspect_ratio,
        b_ref=2,
    )


@pytest.mark.parametrize(
    "wing, avl",
    [
        (dict(aspect_ratio=3, dihedral=60), (1.066, -1.167, -0.357)),
        (dict(aspect_ratio=6, dihedral=35), (3.003, -0.913, -0.415)),
        (dict(aspect_ratio=12, dihedral=5), (5.049, -0.0300, -0.0888)),
        (
            dict(aspect_ratio=4, dihedral=35, taper=0.5, sweep=25),
            (2.595, -0.675, -0.308),
        ),
    ],
)
def test_wing_with_dihedral(wing, avl):
    """
    Compares CLa, CYb and Clb with AVL 3.40, at alpha = 0. It is within 15% here. With one effective aspect ratio for
    all loads, CYb and Clb were 28% to 70% too strong, and CLa at 60 degrees of dihedral was 39% too low.
    """
    aero = asb.AeroBuildup(
        make_vee(**wing), asb.OperatingPoint(velocity=60)
    ).run_with_stability_derivatives(p=False, q=False, r=False)
    assert [aero[key] for key in ("CLa", "CYb", "Clb")] == pytest.approx(avl, rel=0.16)


@pytest.mark.parametrize(
    "airfoil, wing, measured",
    [
        ("clarky", dict(aspect_ratio=6), 0.000215),
        ("naca23012", dict(aspect_ratio=6.383), 0.00021),
        ("naca23012", dict(aspect_ratio=6.097, taper=1 / 3, sweep=14), 0.00021),
    ],
)
def test_measured_roll_due_to_dihedral(airfoil, wing, measured):
    """
    Compares the change of Clb due to 5 degrees of dihedral with wind tunnel tests. The measured values are per degree of
    sideslip and of dihedral.

    From: Shortal, "Effect of Tip Shape and Dihedral on Lateral-Stability Characteristics", NACA Report 548, 1935; and
    Bamber and House, "Wind-Tunnel Investigation of Effect of Yaw on Lateral-Stability Characteristics. I - Four N.A.C.A.
    23012 Wings of Various Plan Forms with and without Dihedral", NACA TN 703, 1939. It is 6% too low to 17% too high here
    (the wings in the tests had rounded tips), and was 40% to 74% too high.
    """
    Clb, Clb_flat = [
        asb.AeroBuildup(
            make_vee(dihedral=dihedral, airfoil=airfoil, n_sections=2, **wing),
            asb.OperatingPoint(velocity=36, alpha=2),
        ).run_with_stability_derivatives(alpha=False, p=False, q=False, r=False)["Clb"]
        for dihedral in (5, 0)
    ]
    assert Clb - Clb_flat == pytest.approx(-measured * 5 * 180 / np.pi, rel=0.22)


def test_measured_vee_tail():
    """
    Compares the side force of an isolated V-tail with wind tunnel tests, relative to the lift of the same tail without
    dihedral. (NeuralFoil's lift slope is much higher than the measured one at this Reynolds number, 200,000.)

    From: Purser and Campbell, "Experimental Verification of a Simplified Vee-Tail Theory and Analysis of Available Data on
    Complete Models with Vee Tails", NACA Report 823, 1945, Fig. 5. It is 20% too high here, and was 70% too high.
    """

    def run(dihedral, **kwargs):
        return asb.AeroBuildup(
            make_vee(
                aspect_ratio=5.55, taper=0.39, dihedral=dihedral, airfoil="naca0012"
            ),
            asb.OperatingPoint(velocity=8, **kwargs),
        ).run()

    ratio = run(38.8, beta=4)["CY"] / run(0, alpha=4)["CL"]
    assert ratio == pytest.approx(-0.0149 / 0.0675, rel=0.25)


def test_vee_tail_behind_a_wing():
    """
    Compares the static margin and the directional stability with AVL 3.40, for a wing with a V-tail at 35 degrees of
    dihedral. With one effective aspect ratio for all loads, they were 0.157 and 0.079.
    """

    def make_wing(xyz_les, chords, airfoil):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=asb.Airfoil(airfoil))
                for xyz_le, chord in zip(xyz_les, chords)
            ],
        )

    wing = make_wing([[0, 0, 0], [0.1, 4, 0.1]], [1, 0.7], "naca2412")
    tail = make_wing([[4, 0, 0], [4, np.cosd(35), np.sind(35)]], [0.5, 0.5], "naca0010")
    aero = asb.AeroBuildup(
        asb.Airplane(wings=[wing, tail], xyz_ref=[0.3, 0, 0]),
        asb.OperatingPoint(velocity=60, alpha=3),
    ).run_with_stability_derivatives(p=False, q=False, r=False)
    assert -aero["Cma"] / aero["CLa"] == pytest.approx(0.188, abs=0.015)
    assert aero["Cnb"] == pytest.approx(0.0447, rel=0.15)


@pytest.mark.parametrize("n_sections", [1, 8])
@pytest.mark.parametrize("aspect_ratio, lifting_line", [(4, -0.441), (12, -0.718)])
def test_roll_damping(aspect_ratio, lifting_line, n_sections):
    """
    Compares Clp with lifting-line theory (Glauert's series with 80 terms, and a lift slope of 1.08 * 2 pi), for flat
    wings. It is within 19% here, partly because the lift slope of the airfoil from the "xsmall" model is a little low:
    0.106 per degree at a Reynolds number of 2e6, and 0.110 in XFoil. With one effective aspect ratio for all loads, it
    was 52% and 20% too strong.
    """
    aero = asb.AeroBuildup(
        make_vee(aspect_ratio, dihedral=0, n_sections=n_sections),
        asb.OperatingPoint(velocity=60),
    ).run_with_stability_derivatives(alpha=False, beta=False, q=False, r=False)
    assert aero["Clp"] == pytest.approx(lifting_line, rel=0.2)


def test_number_of_sections_does_not_matter():
    """
    Splitting the sections of a tapered wing with one airfoil changes nothing, also not with roll, pitch and yaw rates.
    With the velocity at the center of each section only, `Clp`, `Cnp` and `Clr` of one section were 22% to 36% lower.
    """

    def run(n_sections):
        wing = make_vee(8, dihedral=4, airfoil="naca2412", taper=0.5, sweep=15).wings[0]
        return asb.AeroBuildup(
            asb.Airplane(
                wings=[wing.subdivide_sections(n_sections) if n_sections > 1 else wing],
                s_ref=0.5,
                c_ref=0.25,
                b_ref=2,
            ),
            asb.OperatingPoint(velocity=60, alpha=3, beta=2),
        ).run_with_stability_derivatives()

    one, many = run(1), run(6)
    for key in ("CL", "CD", "Cm", "CLa", "Cma", "Clb", "Clp", "Cnp", "Clr", "Cmq"):
        assert one[key] == pytest.approx(many[key], rel=3e-3), key


def test_rate_derivatives_of_a_tapered_wing():
    """
    Compares a wing with an aspect ratio of 6, a taper ratio of 0.5, 20 degrees of sweep and 5 degrees of dihedral, in one
    section per side, with AVL 3.40. The errors are +2%, -27% and -30%; with the velocity at the center of each section
    only, they were -28%, -56% and -50%.
    """
    airplane = make_wing_airplane(
        aspect_ratio=6, taper=0.5, sweep=20, dihedral=5, airfoil="naca2412"
    )
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=30, alpha=3)
    ).run_with_stability_derivatives(alpha=False, beta=False, q=False)
    assert aero["Clp"] == pytest.approx(-0.4130, rel=0.05)
    assert aero["Cnp"] == pytest.approx(-0.0520, rel=0.33)
    assert aero["Clr"] == pytest.approx(0.1119, rel=0.35)


@pytest.mark.parametrize(
    "aspect_ratio, dihedral, op_point, avl",
    [
        (8, 35, dict(alpha=5), 0.0552),
        (4, 60, dict(beta=5), 0.1176),
        (4, 45, dict(alpha=3, beta=5), 0.1289),
        (8, 0, dict(alpha=5), 0.0410),
    ],
)
def test_induced_drag_of_equal_and_opposite_loads(
    aspect_ratio, dihedral, op_point, avl
):
    """
    Compares CDi / (CL^2 + CY^2 + (4 Cl)^2) with the Trefftz-plane result of AVL 3.40. It is 3% to 15% higher here. With
    one effective aspect ratio for all loads, it was 24% to 61% lower in the two cases with sideslip.
    """
    airplane = make_vee(aspect_ratio, dihedral)
    op_point = asb.OperatingPoint(velocity=60, **op_point)
    aero = asb.AeroBuildup(airplane, op_point).run()
    CDi = aero["D_induced"] / op_point.dynamic_pressure() / airplane.s_ref
    loads_squared = aero["CL"] ** 2 + aero["CY"] ** 2 + (4 * aero["Cl"]) ** 2
    assert CDi / loads_squared == pytest.approx(avl, rel=0.18)


@pytest.mark.parametrize(
    "aspect_ratio, dihedral, avl", [(4, 45, 0.02552), (4, 0, 0.02617), (8, 0, 0.03149)]
)
def test_induced_drag_due_to_roll_rate(aspect_ratio, dihedral, avl):
    """
    Compares CDi at a roll rate of 0.6 V / b with the Trefftz-plane result of AVL 3.40. It is 4% to 6% higher here.
    """
    airplane = make_vee(aspect_ratio, dihedral)
    op_point = asb.OperatingPoint(velocity=60)
    op_point.p = 0.6 * op_point.velocity / airplane.b_ref
    aero = asb.AeroBuildup(airplane, op_point).run()
    CDi = aero["D_induced"] / op_point.dynamic_pressure() / airplane.s_ref
    assert CDi == pytest.approx(avl, rel=0.09)


def test_induced_drag_with_winglets():
    """
    Compares the reduction of CDi / CL^2 due to vertical winglets with the Trefftz-plane result of AVL 3.40. The winglets
    have the chord of the wing, and a height of 10% of the half span.
    """

    def run(height):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=xyz_le, chord=1, airfoil=asb.Airfoil("naca0010"))
                for xyz_le in ([0, 0, 0], [0, 4, 0], [0, 4, height])
            ],
        )
        aero = asb.AeroBuildup(
            asb.Airplane(wings=[wing], s_ref=8),
            asb.OperatingPoint(velocity=60, alpha=4),
        ).run()
        return aero["D_induced"] / aero["CL"] ** 2

    assert run(0.4) / run(0) == pytest.approx(0.0367 / 0.0411, abs=0.03)


def test_wing_alone_has_the_drag_of_the_airplane():
    """The two ways to include the induced drag of a wing must agree."""
    airplane = make_vee(aspect_ratio=6, dihedral=20)
    analysis = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=50, alpha=4, beta=5, p=0.5)
    )
    aero = analysis.run()
    wing_aero = analysis.wing_aerodynamics(airplane.wings[0])
    assert wing_aero.D == pytest.approx(aero["D"], rel=1e-9)
    assert wing_aero.n_b == pytest.approx(aero["n_b"], rel=1e-9)


@pytest.mark.parametrize("dihedral", [0, 35, 90])
def test_gradient_with_respect_to_dihedral(dihedral):
    """The gradients must equal finite differences, also at the limits of the flow around a V."""

    def run(x):
        aero = asb.AeroBuildup(
            make_vee(4, x), asb.OperatingPoint(velocity=50, alpha=4, beta=3)
        ).run()
        return [aero[key] for key in ("L", "D", "Y", "l_b", "n_b")]

    x = cas.MX.sym("x")
    y = cas.vertcat(*run(x))
    gradient = cas.Function("gradient", [x], [cas.jacobian(y, x)])(dihedral).full()
    finite_difference = [
        (after - before) / 2e-3
        for after, before in zip(run(dihedral + 1e-3), run(dihedral - 1e-3))
    ]
    assert gradient[:, 0] == pytest.approx(finite_difference, rel=1e-4, abs=1e-3)


def test_gradients_of_twin_fins_with_a_fuselage():
    """The gradients with respect to the height, chord and position of vertical fins must equal finite differences."""

    def make_wing(xyz_les, chord):
        return asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=xyz_le, chord=chord, airfoil=asb.Airfoil("naca0010")
                )
                for xyz_le in xyz_les
            ],
        )

    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius)
            for x, radius in [(-1, 0.05), (0, 0.3), (2, 0.3), (4, 0.05)]
        ]
    )

    def run(x):
        height, chord, y = x[0], x[1], x[2]
        aero = asb.AeroBuildup(
            asb.Airplane(
                wings=[
                    make_wing([[0, 0, 0], [0, 4, 0]], chord=1),
                    make_wing([[4, y, 0], [4, y, height]], chord=chord),
                ],
                fuselages=[fuselage],
                xyz_ref=[0.3, 0, 0],
            ),
            asb.OperatingPoint(velocity=50, alpha=4, beta=3),
        ).run()
        return [aero[key] for key in ("L", "D", "Y", "m_b", "n_b")]

    x = cas.MX.sym("x", 3)
    y = cas.vertcat(*run(x))
    x0 = np.array([1.0, 0.5, 1.0])
    jacobian = cas.Function("jacobian", [x], [cas.jacobian(y, x)])(x0).full()
    for i, step in enumerate(1e-4 * np.eye(3)):
        finite_difference = np.array(run(x0 + step)) - np.array(run(x0 - step))
        assert jacobian[:, i] == pytest.approx(
            finite_difference / 2e-4, rel=1e-4, abs=1e-3
        )


@pytest.mark.parametrize("bend", [0, 5])
@pytest.mark.parametrize("dihedral", [88, 90, 92])
def test_induced_drag_of_toed_twin_fins(dihedral, bend):
    """
    Compares CDi with AVL 3.40, for twin fins that are toed by 4 degrees, with a distance of twice their height. The fins
    are straight, or have a small bend in the middle. Near 90 degrees of dihedral, nothing may jump. CDi is 16% higher
    here.
    """
    lower, upper = np.radians(dihedral - bend), np.radians(dihedral + bend)
    points = [
        [0, 1, 0],
        [0, 1 + 0.5 * np.cos(lower), 0.5 * np.sin(lower)],
        [
            0,
            1 + 0.5 * (np.cos(lower) + np.cos(upper)),
            0.5 * (np.sin(lower) + np.sin(upper)),
        ],
    ]
    fins = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=xyz_le, chord=0.5, twist=4, airfoil=asb.Airfoil("naca0010")
            )
            for xyz_le in points
        ],
    )
    op_point = asb.OperatingPoint(velocity=60)
    aero = asb.AeroBuildup(asb.Airplane(wings=[fins], s_ref=1), op_point).run()
    CDi = aero["D_induced"] / op_point.dynamic_pressure()
    assert CDi == pytest.approx(0.00483, rel=0.2)


def get_normalized_induced_drag(points):
    """Get CDi / CL^2 of a wing with a half span of 4 m and a chord of 1 m, through the given points (y, z)."""
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, z], chord=1, airfoil=asb.Airfoil("naca0010"))
            for y, z in points
        ],
    )
    op_point = asb.OperatingPoint(velocity=60, alpha=4)
    aero = asb.AeroBuildup(asb.Airplane(wings=[wing], s_ref=8), op_point).run()
    return aero["D_induced"] / op_point.dynamic_pressure() / 8 / aero["CL"] ** 2


@pytest.mark.parametrize(
    "points, avl",
    [
        ([[0, 0], [4, 0], [4, 1], [3, 1]], 0.0347),
        ([[0, 0], [4, 0], [4, 1], [0.4, 1]], 0.0345),
        ([[0, 0], [4, 0.5], [0, 1]], 0.0346),
    ],
)
def test_induced_drag_of_a_wing_that_folds_back(points, avl):
    """Compares two C-wings and a diamond, each drawn as one wing, with AVL 3.40. They are within 8% here."""
    assert get_normalized_induced_drag(points) == pytest.approx(avl, rel=0.12)


def test_induced_drag_of_a_box_wing():
    """
    A box wing, drawn as one wing, must have more induced drag than the optimum: 0.030 for a height of 1/8 of the span,
    with the approximation of Prandtl, "Induced Drag of Multiplanes", NACA TN 182, 1924. It must not jump as the box
    closes.
    """
    optimum = (1 + 0.45 / 8) / (1.04 + 2.81 / 8) / (np.pi * 8)
    drags = [
        get_normalized_induced_drag([[0, 0], [4, 0], [4, 1], [y, 1]])
        for y in (0.1, 0.01, 0)
    ]
    assert optimum < drags[-1] < 1.2 * optimum
    assert drags == pytest.approx([drags[-1]] * 3, rel=0.02)


def test_dihedral_in_optimization():
    """Finds the V-tail with the smallest area that has a given lift slope and side force slope."""
    opti = asb.Opti()
    dihedral = opti.variable(init_guess=20, lower_bound=0, upper_bound=90)
    span = opti.variable(init_guess=1, lower_bound=0.1)

    def make_tail(dihedral, span):
        return asb.Airplane(
            wings=[
                asb.Wing(
                    symmetric=True,
                    xsecs=[
                        asb.WingXSec(
                            xyz_le=[0, s * np.cosd(dihedral), s * np.sind(dihedral)],
                            chord=0.5,
                            airfoil=asb.Airfoil("naca0010"),
                        )
                        for s in (0, span)
                    ],
                )
            ],
            s_ref=1,
            c_ref=1,
            b_ref=1,
        )

    def run(dihedral, span):
        aero = asb.AeroBuildup(
            make_tail(dihedral, span), asb.OperatingPoint(velocity=50, alpha=2, beta=2)
        ).run()
        return aero["CL"], aero["CY"]

    CL, CY = run(dihedral, span)
    opti.minimize(span)
    opti.subject_to([CL >= 0.08, CY <= -0.05])
    sol = opti.solve(verbose=False)

    assert 30 < sol(dihedral) < 60
    assert run(sol(dihedral), sol(span)) == pytest.approx((0.08, -0.05), rel=1e-4)


def test_wave_drag_and_analysis_confidence():
    """The wave drag must be what `include_wave_drag=False` removes, for a fuselage, which is not lifting here."""
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r)
            for x, r in [(0, 0), (3, 0.5), (7, 0.5), (10, 0)]
        ]
    )
    op_point = asb.OperatingPoint(velocity=0.95 * 340)
    with_wave_drag, without = [
        asb.AeroBuildup(
            asb.Airplane(fuselages=[fuselage]), op_point, include_wave_drag=include
        ).run()
        for include in (True, False)
    ]
    assert with_wave_drag["D_wave"] > 0
    assert with_wave_drag["D_wave"] == pytest.approx(with_wave_drag["D"] - without["D"])
    assert without["D_wave"] == 0

    wing_airplane = make_wing_airplane()
    for mach, alpha in ((0.2, 4), (0.95, 4), (0.2, 40)):
        aero = asb.AeroBuildup(
            wing_airplane, asb.OperatingPoint(velocity=mach * 340, alpha=alpha)
        ).run()
        assert (aero["D_wave"] > 1e-3 * aero["D"]) == (mach > 0.9)
        assert aero["D_wave"] < aero["D_profile"]
        assert (aero["analysis_confidence"] > 0.9) == (alpha < 10)


def make_fin_on_fuselage(gap=0, radius=0.5, x=9):
    """Make a cylindrical fuselage, and a fin with a height of 2 m and a chord of 1 m on top of it."""
    return asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[x, 0, radius + gap + z],
                        chord=1,
                        airfoil=asb.Airfoil("naca0012"),
                    )
                    for z in (0, 2)
                ]
            )
        ],
        fuselages=[
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius) for x in (0, 12)
                ]
            )
        ],
        s_ref=1,
        b_ref=1,
        c_ref=1,
    )


def get_side_force_of_fin(airplane):
    op_point = asb.OperatingPoint(velocity=50, beta=3)
    aero = asb.AeroBuildup(airplane, op_point).run()
    return -aero["wing_aero_components"][0].Y


def test_fuselage_as_end_plate_of_a_fin():
    """
    The end-plate factor is known exactly in three limits of slender-body theory: no fuselage (1); a wall (8 = 2 for
    twice the span, * 2 for the reflected force, * 2 for the speed of the flow around the cylinder); and a cylinder
    whose radius is 20% of the height of the fin's tip above its axis, for which a numerical solution of the flow around
    the cross-section (by boundary elements) gives 2.241.
    """

    def factor(airplane):
        return asb.AeroBuildup(
            airplane, asb.OperatingPoint()
        )._end_plate_factor_of_fuselages(airplane.wings[0])

    assert factor(make_fin_on_fuselage(radius=1e-6)) == pytest.approx(1, abs=1e-4)
    assert factor(make_fin_on_fuselage(radius=1e6)) == pytest.approx(8, rel=1e-4)
    assert factor(make_fin_on_fuselage()) == pytest.approx(2.241, rel=1e-3)
    assert factor(make_fin_on_fuselage(gap=0.5)) == pytest.approx(1)  # One radius away

    on_fuselage = get_side_force_of_fin(make_fin_on_fuselage())
    alone = get_side_force_of_fin(make_fin_on_fuselage(gap=10))
    assert 1.3 < on_fuselage / alone < factor(make_fin_on_fuselage())


def test_fin_that_crosses_the_plane_of_symmetry():
    """
    Such a fin has parts on both sides of the airplane, but it is not a wing from tip to tip: the fuselage still acts as
    its end plate. With only rounding errors in y, nothing may change.
    """

    def analyze(y):
        airplane = make_fin_on_fuselage()
        for xsec, sign in zip(airplane.wings[0].xsecs, (-1, 1)):
            xsec.xyz_le = xsec.xyz_le + np.array([0, sign * y, 0])
        return asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=50, beta=5, p=0.5)
        ).run()

    centered, rounded, tilted = [analyze(y) for y in (0, 1e-17, 1e-3)]
    for key in ("CY", "Cl", "Cn", "CD"):
        assert rounded[key] == pytest.approx(centered[key], rel=1e-12)
    assert tilted["CY"] == pytest.approx(centered["CY"], rel=0.005)


def test_pointed_wing_tip():
    """A delta wing with a pointed tip must give almost the same results as with a very small tip."""
    pointed, blunt = [
        asb.AeroBuildup(
            make_wing_airplane(aspect_ratio=3, taper=taper, sweep=40),
            asb.OperatingPoint(velocity=50, alpha=5),
        ).run()
        for taper in (0, 1e-6)
    ]
    for key in ("CL", "CD", "Cm"):
        assert pointed[key] == pytest.approx(blunt[key], rel=1e-3)


def test_zero_airspeed():
    """At zero airspeed, such as at the start of a takeoff, the forces and moments are zero instead of NaN."""
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=np.array([0.0, 1e-3, 20.0]), alpha=3)
    ).run()
    for key in ("L", "D", "Y", "l_b", "m_b", "n_b"):
        assert np.all(np.isfinite(aero[key]))
        assert aero[key][0] == pytest.approx(0, abs=1e-12)
    assert aero["L"][2] > 0


def test_gradients_with_flow_along_the_normal_of_a_wing():
    """The gradients must be finite if the flow is exactly normal to a wing, such as the fin at 90 degrees of sideslip."""
    x = cas.MX.sym("x", 2)
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=20, alpha=x[0], beta=x[1])
    ).run()
    y = cas.vertcat(aero["L"], aero["D"], aero["Y"], aero["m_b"], aero["n_b"])
    jacobian = cas.Function("jacobian", [x], [cas.jacobian(y, x)])

    for alpha, beta in ((0, 90), (90, 0), (0, 0), (180, 0)):
        assert np.all(np.isfinite(jacobian([alpha, beta]).full()))


def test_fuselage_is_no_end_plate_for_a_fin_behind_it():
    """The end-plate effect must fade out behind the end of the fuselage, within one radius."""
    op_point = asb.OperatingPoint(velocity=50, beta=3)
    factors = [
        asb.AeroBuildup(airplane, op_point)._end_plate_factor_of_fuselages(
            airplane.wings[0]
        )
        for airplane in (
            make_fin_on_fuselage(x=x - 0.5)  # The middle of the root is at x
            for x in (11, 12, 12.25, 12.5, 19)
        )
    ]
    assert factors[0] == factors[1] == pytest.approx(2.24, rel=1e-2)
    assert 1.5 < factors[2] < 2
    assert factors[3:] == [1, 1]


def test_sweep_in_sideslip_with_flow_from_behind():
    """
    With the flow from behind, the right wing of a swept-back airplane has more effective sweep in positive sideslip, so
    it must make less force than the left wing. In flow from the front, it must make more. (The normal force is upward at
    both of these angles of attack, so a positive Cl means that the left wing makes more force.)
    """
    from_front, from_behind = [
        asb.AeroBuildup(
            make_wing_airplane(sweep=30),
            asb.OperatingPoint(velocity=50, alpha=alpha, beta=10),
        ).run()
        for alpha in (5, 175)
    ]
    for aero in (from_front, from_behind):
        assert aero["F_b"][2] < 0
    assert from_front["Cl"] < -0.005
    assert from_behind["Cl"] > 0.001


def test_optimization_of_a_fuselage_that_does_not_contract():
    """
    Minimizes the drag of a fuselage, with a least volume and a largest pitching moment. The optimizer must converge to
    the same shape from a cylinder and from a nose with a cylinder, which both do not contract, as from a closed body.
    """

    def optimize(init_guess):
        opti = asb.Opti()
        radii = opti.variable(
            init_guess=np.array(init_guess), lower_bound=0.05, upper_bound=1
        )
        fuselage = asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radii[i])
                for i, x in enumerate((0, 1, 3, 4))
            ]
        )
        aero = asb.AeroBuildup(
            asb.Airplane(
                fuselages=[fuselage], s_ref=1, c_ref=1, b_ref=1, xyz_ref=[2, 0, 0]
            ),
            asb.OperatingPoint(velocity=30, alpha=5),
        ).run()
        opti.subject_to([fuselage.volume() >= 2, aero["m_b"] <= 60])
        opti.minimize(aero["D"])
        return opti.solve(verbose=False, max_iter=100)(radii)

    closed = optimize([0.1, 0.5, 0.5, 0.1])
    assert optimize([0.5, 0.5, 0.5, 0.5]) == pytest.approx(closed, abs=1e-3)
    assert optimize([0.1, 0.5, 0.5, 0.5]) == pytest.approx(closed, abs=1e-3)


def make_airplane_with_control_surfaces(
    aileron=0, slat=0, elevator=0, rudder=0, fin_airfoil="naca0012"
):
    """Make an airplane with a tapered wing, a tail and a fin."""

    def make_wing(xyz_les, chords, airfoil, control_surfaces, **kwargs):
        return asb.Wing(
            xsecs=[
                asb.WingXSec(
                    xyz_le=xyz_le,
                    chord=chord,
                    airfoil=asb.Airfoil(airfoil),
                    control_surfaces=control_surfaces if i == 1 else [],
                )
                for i, (xyz_le, chord) in enumerate(zip(xyz_les, chords))
            ],
            **kwargs,
        )

    return asb.Airplane(
        wings=[
            make_wing(
                [[0, 0, 0], [0, 2, 0.1], [0.3, 4, 0.2]],
                [1, 1, 0.6],
                "naca2412",
                [
                    asb.ControlSurface(symmetric=False, deflection=aileron),
                    asb.ControlSurface(
                        trailing_edge=False, hinge_point=0.15, deflection=slat
                    ),
                ],
                symmetric=True,
            ),
            make_wing(
                [[4, 0, 0], [4.1, 0.2, 0], [4.2, 1, 0]],
                [0.6, 0.6, 0.4],
                "naca0012",
                [asb.ControlSurface(deflection=elevator)],
                symmetric=True,
            ),
            make_wing(
                [[4, 0, 0.1], [4.1, 0, 0.3], [4.3, 0, 1]],
                [0.6, 0.6, 0.4],
                fin_airfoil,
                [asb.ControlSurface(deflection=rudder)],
            ),
        ],
        xyz_ref=[0.3, 0, 0],
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(aileron=5, slat=-5),
        dict(elevator=-5, rudder=5),
        dict(fin_airfoil="naca4412"),
    ],
)
def test_symmetric_flow(kwargs):
    """
    Without sideslip and rates, `AeroBuildup` analyzes only one side of a symmetric airplane. The results must be the same
    as those with a tiny sideslip, where it analyzes both sides.
    """
    airplane = make_airplane_with_control_surfaces(**kwargs)
    beta = np.array([0, 1e-9])  # The first point is analyzed as symmetric
    aero = asb.AeroBuildup(
        airplane, asb.OperatingPoint(velocity=30, alpha=4, beta=beta)
    ).run()
    for key in ("CL", "CY", "CD", "Cl", "Cm", "Cn", "D_wave", "analysis_confidence"):
        assert aero[key][0] == pytest.approx(aero[key][1], rel=1e-7, abs=1e-9), key

    is_symmetric = kwargs in ({}, dict(elevator=-5))
    assert (abs(aero["Cl"][0]) + abs(aero["Cn"][0]) < 1e-9) == is_symmetric


def test_deflections_that_are_arrays():
    """The deflections can be different at each operating point, also when computing stability derivatives."""

    def run(elevator):
        return asb.AeroBuildup(
            make_airplane_with_control_surfaces(elevator=elevator),
            asb.OperatingPoint(velocity=30, alpha=3),
        ).run_with_stability_derivatives()

    elevator = np.array([-5.0, 0.0, 3.0])
    together, one_by_one = run(elevator), [run(x) for x in elevator]
    for key in ("CL", "CD", "Cm", "CLa", "Cma", "Cmq", "Clb"):
        assert together[key] == pytest.approx(
            np.array([aero[key] for aero in one_by_one]), rel=1e-6, abs=1e-7
        ), key


@pytest.mark.parametrize(
    "with_derivatives, max_calls, max_cases, max_nodes",
    [(False, 3, 22, 14_000), (True, 9, 192, 42_000)],
)
def test_cost(monkeypatch, with_derivatives, max_calls, max_cases, max_nodes):
    """
    A benchmark of `AeroBuildup` in an optimization, that counts work instead of seconds: the calls of NeuralFoil and the
    airfoils that these analyze per operating point, which take most of the time, and the nodes of the CasADi graph. If
    this fails, an analysis has become slower. Is it worth it?
    """
    import casadi as cas
    import neuralfoil as nf

    original = nf.get_aero_from_kulfan_parameters
    cases = []

    def counted(*args, **kwargs):
        cases.append(kwargs["alpha"].shape[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(nf, "get_aero_from_kulfan_parameters", counted)

    def get_n_nodes(n_points):
        velocity, alpha = cas.MX.sym("velocity", n_points), cas.MX.sym("a", n_points)
        analysis = asb.AeroBuildup(
            make_airplane_with_control_surfaces(),
            asb.OperatingPoint(velocity=velocity, alpha=alpha),
        )
        aero = (
            analysis.run_with_stability_derivatives()
            if with_derivatives
            else analysis.run()
        )
        outputs = ["L", "D", "Cm"] + (["Cma", "Cnb", "Clp"] if with_derivatives else [])
        return cas.Function(
            "f", [velocity, alpha], [aero[key] for key in outputs]
        ).n_nodes()

    n_nodes = get_n_nodes(n_points=7)
    assert len(cases) <= max_calls
    assert sum(cases) <= max_cases * 7
    assert n_nodes <= max_nodes
    assert get_n_nodes(n_points=30) == n_nodes


@pytest.mark.parametrize("airfoils", [("naca2412", "naca2412"), ("naca2412", "sd7037")])
def test_symbolic_geometry_at_many_operating_points(airfoils):
    """CasADi and NumPy give the same, and CasADi's gradients match finite differences."""
    import casadi as cas

    velocity = np.array([20.0, 30.0, 40.0])

    def run(x):  # Chord, half span, angle of attack
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[0, x[1] * y, 0],
                    chord=x[0] * (1 - 0.4 * y),
                    airfoil=asb.Airfoil(airfoil),
                )
                for y, airfoil in zip((0, 1), airfoils)
            ],
        )
        airplane = asb.Airplane(
            wings=[wing], xyz_ref=[0, 0, 0], s_ref=1, c_ref=1, b_ref=1
        )
        aero = asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=velocity, alpha=x[2])
        ).run_with_stability_derivatives(beta=False, p=False, r=False)
        return [aero[key] for key in ("L", "D", "m_b", "Cma")]

    x, x0 = cas.MX.sym("x", 3), np.array([0.5, 2.0, 4.0])
    y = cas.vertcat(*run(x))
    f = cas.Function("f", [x], [y, cas.jacobian(y, x)])
    value, jacobian = [output.full() for output in f(x0)]
    assert value[:, 0] == pytest.approx(np.concatenate(run(x0)), rel=1e-6)

    step = 1e-4
    for i in range(3):
        dx = step * np.eye(3)[i]
        difference = (np.concatenate(run(x0 + dx)) - np.concatenate(run(x0 - dx))) / (
            2 * step
        )
        assert jacobian[:, i] == pytest.approx(difference, rel=2e-4, abs=2e-3)


def test_many_operating_points(monkeypatch):
    """
    For NumPy arrays, NeuralFoil gets the analyses in blocks: all in one call would need gigabytes of memory for some
    thousand operating points. The results are the same.
    """
    import neuralfoil as nf

    original = nf.get_aero_from_kulfan_parameters
    cases = []

    def counted(*args, **kwargs):
        cases.append(np.length(kwargs["alpha"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(nf, "get_aero_from_kulfan_parameters", counted)

    def run(alpha, elevator):
        airplane = make_airplane_with_control_surfaces(elevator=elevator)
        op_point = asb.OperatingPoint(velocity=30, alpha=alpha, beta=2)
        return asb.AeroBuildup(airplane, op_point).run_with_stability_derivatives()

    n = 1003
    alpha, elevator = np.linspace(-5, 10, n), np.linspace(5, -5, n)
    many = run(alpha, elevator)
    assert sum(cases) > 100 * n
    assert max(cases) <= 2000

    few = [0, 500, n - 1]
    aero = run(alpha[few], elevator[few])
    for key in ("CL", "CD", "Cm", "Cn", "CLa", "Cnb", "Clp", "Cmq", "x_np"):
        assert many[key][few] == pytest.approx(aero[key], rel=1e-6, abs=1e-6), key


def test_grid_of_operating_points():
    alpha, beta = np.meshgrid(np.linspace(0, 4, 3), np.linspace(0, 2, 2))
    analysis = asb.AeroBuildup(
        make_wing_airplane(), asb.OperatingPoint(velocity=30, alpha=alpha, beta=beta)
    )
    with pytest.raises(ValueError, match="give flattened arrays"):
        analysis.run()


class TrippedAirfoil(asb.Airfoil):
    def get_aero_from_neuralfoil(self, *args, **kwargs):
        kwargs.update(xtr_upper=0.05, xtr_lower=0.05)
        return super().get_aero_from_neuralfoil(*args, **kwargs)


@pytest.mark.parametrize("on_instance", [False, True], ids=["subclass", "instance"])
def test_airfoil_with_its_own_method(monkeypatch, on_instance):
    """
    If an airfoil has its own `get_aero_from_neuralfoil()`, AeroBuildup uses that. This is how to trip the boundary layer.

    The results have to be the same as if NeuralFoil itself did so for all airfoils.
    """
    original = asb.Airfoil.get_aero_from_neuralfoil

    def tripped(self, *args, **kwargs):
        return original(self, *args, **{**kwargs, "xtr_upper": 0.05, "xtr_lower": 0.05})

    def make_airplane(airfoil_class=asb.Airfoil, deflection=3.0, on_instance=False):
        airfoils = [airfoil_class("naca2412"), airfoil_class("naca0010")]
        if on_instance:
            for airfoil in airfoils:
                airfoil.get_aero_from_neuralfoil = tripped.__get__(airfoil)

        def make_wing(x, span, airfoil, **kwargs):
            surface = asb.ControlSurface(deflection=deflection, **kwargs)
            return asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[x, 0, 0],
                        chord=1,
                        airfoil=airfoil,
                        control_surfaces=[surface],
                    ),
                    asb.WingXSec(xyz_le=[x, span, 0], chord=0.8, airfoil=airfoil),
                ],
            )

        return asb.Airplane(
            wings=[
                make_wing(0, 5, airfoils[0], symmetric=False),
                make_wing(5, 1.5, airfoils[1]),
            ]
        )

    if on_instance:
        airplane = make_airplane(on_instance=True)
    else:
        airplane = make_airplane(TrippedAirfoil)

    op_points = [
        asb.OperatingPoint(velocity=20, alpha=2),
        asb.OperatingPoint(velocity=20, alpha=np.linspace(-4, 12, 5), beta=3),
    ]

    def get_results(airplane):
        return [
            asb.AeroBuildup(airplane, op_point).run_with_stability_derivatives()
            for op_point in op_points
        ]

    results = get_results(airplane)
    with monkeypatch.context() as m:
        m.setattr(asb.Airfoil, "get_aero_from_neuralfoil", tripped)
        expected = get_results(make_airplane())
    keys = ("CL", "CD", "Cl", "Cm", "Cn", "CLa", "Clb", "Clp", "x_np", "D_wave")
    for result, expected_result in zip(results, expected):
        for key in keys:
            assert result[key] == pytest.approx(expected_result[key], rel=1e-6), key

    ### The drag rises by as much as that of the airfoil
    airfoil_CDs = [
        airfoil.get_aero_from_neuralfoil(alpha=1.5, Re=1.2e6, model_size="small")["CD"]
        for airfoil in (asb.Airfoil("naca2412"), airplane.wings[0].xsecs[0].airfoil)
    ]
    clean = asb.AeroBuildup(make_airplane(), op_points[0]).run()
    wetted = sum(wing.area() for wing in airplane.wings) / airplane.s_ref
    assert (results[0]["D_profile"] - clean["D_profile"]) / (
        op_points[0].dynamic_pressure() * airplane.s_ref
    ) == pytest.approx((airfoil_CDs[1] - airfoil_CDs[0]) * wetted, rel=0.15)

    ### CasADi, with two angles of attack and the deflection as variables
    x = cas.MX.sym("x", 3)
    airplane.wings = airplane.wings[:1]
    x0 = np.array([-4.0, 2.0, 3.0])

    def get_CD(x):
        airplane.wings[0].xsecs[0].control_surfaces[0].deflection = x[2]
        op_point = asb.OperatingPoint(velocity=20, alpha=x[:2])
        return asb.AeroBuildup(airplane, op_point).run()["CD"]

    CD = get_CD(x)
    values, jacobian = [
        y.full() for y in cas.Function("f", [x], [CD, cas.jacobian(CD, x)])(x0)
    ]
    assert values[:, 0] == pytest.approx(get_CD(x0), rel=1e-6)
    for i, step in enumerate(1e-3 * np.eye(3)):
        assert jacobian[:, i] == pytest.approx(
            (get_CD(x0 + step) - get_CD(x0 - step)) / 2e-3, rel=1e-3, abs=1e-8
        )


@pytest.mark.parametrize("alpha", [2, np.linspace(-2, 6, 3)])
def test_airfoil_method_that_takes_only_scalars(alpha):
    """
    For a single operating point, an airfoil's own method gets numbers, also for the stability derivatives. For several, it
    is called for each of them if it does not take arrays.
    """

    class AirfoilWithStallDrag(asb.Airfoil):
        def get_aero_from_neuralfoil(self, alpha, **kwargs):
            aero = super().get_aero_from_neuralfoil(alpha=alpha, **kwargs)
            if alpha > 10:
                aero["CD"] += 0.1
            return aero

    def get_aero(airfoil):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in (0, 3)
            ],
        )
        return asb.AeroBuildup(
            asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=20, alpha=alpha)
        ).run_with_stability_derivatives()

    expected = get_aero(asb.Airfoil("naca2412"))
    aero = get_aero(AirfoilWithStallDrag("naca2412"))
    for key in ("CL", "CD", "CLa", "Cma", "Clb", "Clp"):
        assert aero[key] == pytest.approx(expected[key], rel=1e-5), key


def test_airfoil_method_with_a_value_for_each_operating_point():
    """The method gets all operating points in each call. So the results are those of one point after the other."""

    class AirfoilTrippedAtEachPoint(asb.Airfoil):
        def __init__(self, name, xtr):
            super().__init__(name)
            self.xtr = xtr

        def get_aero_from_neuralfoil(self, **kwargs):
            return super().get_aero_from_neuralfoil(**kwargs, xtr_upper=self.xtr)

    def get_aero(xtr, beta):
        airplane = asb.Airplane(
            wings=[
                asb.Wing(
                    symmetric=symmetric,
                    xsecs=[
                        asb.WingXSec(xyz_le=[x, 0, 0], chord=1, airfoil=airfoil),
                        asb.WingXSec(xyz_le=tip, chord=0.6, airfoil=airfoil),
                    ],
                )
                for x, tip, airfoil, symmetric in [
                    (0, [0, 4, 0], AirfoilTrippedAtEachPoint("naca4412", xtr), True),
                    (5, [5, 1, 0], AirfoilTrippedAtEachPoint("naca0012", xtr), True),
                    (5, [5, 0, 1], asb.Airfoil("naca0012"), False),
                ]
            ]
        )
        return asb.AeroBuildup(
            airplane, asb.OperatingPoint(velocity=20, alpha=-3, beta=beta)
        ).run_with_stability_derivatives()

    xtr, beta = [0.05, 0.2, 0.6, 1.0], [0.0, 0.0, 0.0, 5.0]
    aero = get_aero(xtr, np.array(beta))
    for i in range(4):
        expected = get_aero(xtr[i], beta[i])
        for key in ("CL", "CD", "Cm", "Cn", "CLa", "Cma", "Cnb", "Clp"):
            assert aero[key][i] == pytest.approx(expected[key], rel=1e-6, abs=1e-9), key


def test_airfoil_method_that_replaces_neuralfoil():
    """
    An airfoil with a table needs no shape that NeuralFoil can handle. Its drag is what the table says. Here, the
    results have a value for each operating point, of which there are more than fit into one block of analyses.
    """
    n = 2500

    class AirfoilWithTable(asb.KulfanAirfoil):
        def __init__(self):
            super().__init__(
                name="Table",
                lower_weights=-0.1 * np.ones(6),
                upper_weights=0.1 * np.ones(6),
            )

        def get_aero_from_neuralfoil(self, alpha, **kwargs):
            return {"CL": 0.1 * alpha, "CD": np.linspace(0.01, 0.02, n), "CM": 0}

    airfoil = AirfoilWithTable()
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in (0, 3)
        ],
    )
    airplane = asb.Airplane(wings=[wing])
    op_point = asb.OperatingPoint(velocity=270, alpha=np.linspace(0, 4, n))
    aero = asb.AeroBuildup(airplane, op_point).run()
    CD_profile = aero["D_profile"] / op_point.dynamic_pressure() / airplane.s_ref
    assert CD_profile == pytest.approx(np.linspace(0.01, 0.02, n), rel=1e-6)
    assert np.all(aero["D_wave"] == 0)
    assert np.all(aero["analysis_confidence"] == 1)


def test_symmetric_airfoil_with_lift_from_its_own_method():
    """Such an airfoil has no camber, but its zero-lift angle has to come from its own method."""

    class ShiftedAirfoil(asb.Airfoil):
        def get_aero_from_neuralfoil(self, alpha, **kwargs):
            return super().get_aero_from_neuralfoil(alpha=alpha + 2, **kwargs)

    def get_CL(airfoil, alpha):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in (0, 3)
            ],
        )
        return asb.AeroBuildup(
            asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=20, alpha=alpha)
        ).run()["CL"]

    assert get_CL(ShiftedAirfoil("naca0012"), alpha=1) == pytest.approx(
        get_CL(asb.Airfoil("naca0012"), alpha=3), rel=0.01
    )


if __name__ == "__main__":
    test_aero_buildup()
    test_symmetric_wing_lateral_quantities_are_zero()
    # pytest.main()


def make_wing_both_ways(right_half, deflections, has_root=True):
    """
    Make a wing as one half with `symmetric=True`, and from tip to tip.

    `right_half` has the leading edge, chord, twist and airfoil of each cross-section, and `deflections` those of the
    control surfaces of each section, on the right and on the left side. These are equal or opposite.
    """
    deflections = [*deflections, (0, 0)]

    def make_xsec(i, side, section, symmetric):
        (x, y, z), chord, twist, airfoil = right_half[i]
        right, left = deflections[section]
        return asb.WingXSec(
            xyz_le=[x, side * y, z],
            chord=chord,
            twist=twist,
            airfoil=asb.Airfoil(airfoil),
            control_surfaces=[
                asb.ControlSurface(
                    deflection=right if side == 1 else left, symmetric=symmetric
                )
            ],
        )

    n = len(right_half)
    half = [
        make_xsec(i, side=1, section=i, symmetric=right == left)
        for i, (right, left) in enumerate(deflections)
    ]
    # A control surface belongs to the section after its cross-section, which is the next one inwards on the left side
    full = [make_xsec(i, -1, section=i - 1, symmetric=True) for i in range(1, n)][::-1]
    full += [make_xsec(i, 1, section=i, symmetric=True) for i in range(n)]
    if not has_root:
        del full[n - 1]
    return asb.Wing(symmetric=True, xsecs=half), asb.Wing(xsecs=full)


@pytest.mark.parametrize("has_tail", [False, True])
@pytest.mark.parametrize(
    "right_half, deflections, has_root",
    [
        (
            [([0, 0, 0], 1, 0, "naca2412"), ([2.8, 4, 0], 0.4, 0, "naca2412")],
            [(5, -5)],
            True,
        ),
        (
            [([0, 0, 0], 1, 0, "naca2412"), ([1, 4, 1.4], 0.6, -2, "naca0012")],
            [(3, 3)],
            True,
        ),
        (
            [
                ([0, 0, 0], 1, 0, "naca2412"),
                ([1, 4, 0], 0.6, 1, "sd7037"),
                ([1.2, 4, 1], 0.4, 0, "naca0012"),
            ],
            [(4, 4), (6, -6)],
            True,
        ),
        (  # A C-wing with a straight middle section that is not split at the root
            [
                ([0, 0, 0], 1, 1, "naca2412"),
                ([0, 1, 0], 1, 1, "naca2412"),
                ([1, 4, 0.3], 0.6, 0, "naca2412"),
                ([1.2, 4, 1], 0.4, 0, "naca0012"),
                ([1.4, 3, 1], 0.3, 0, "naca0012"),
            ],
            [(2, 2), (5, -5), (0, 0), (0, 0)],
            False,
        ),
        (  # A single section from tip to tip
            [([0, 0, 0], 1, 1, "naca2412"), ([0, 4, 0], 1, 1, "naca2412")],
            [(0, 0)],
            False,
        ),
    ],
    ids=["swept", "dihedral", "winglets", "C-wing", "one section"],
)
def test_wing_given_from_tip_to_tip(right_half, deflections, has_root, has_tail):
    """
    A wing given from tip to tip (`symmetric=False`) must give the same results as one half with `symmetric=True`. It used
    to be analyzed as an unswept one, and then as one that is flattened out, with 10% too little drag with winglets, and
    30% too much roll damping and side force.
    """
    others, fuselages = [], []
    if has_tail:
        airfoil = asb.Airfoil("naca0012")
        others = [
            asb.Wing(
                symmetric=symmetric,
                xsecs=[
                    asb.WingXSec(xyz_le=[6, 0, 0.3], chord=0.6, airfoil=airfoil),
                    asb.WingXSec(xyz_le=tip, chord=0.4, airfoil=airfoil),
                ],
            )
            for symmetric, tip in [(True, [6.2, 1.5, 0.3]), (False, [6.4, 0, 1.6])]
        ]
        fuselages = [
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius)
                    for x, radius in [(-2, 0.05), (-1, 0.4), (3, 0.4), (7, 0.1)]
                ]
            )
        ]

    half, full = [
        asb.AeroBuildup(
            asb.Airplane(
                wings=[wing, *others],
                fuselages=fuselages,
                s_ref=5.6,
                c_ref=0.75,
                b_ref=8,
            ),
            asb.OperatingPoint(
                velocity=50,
                alpha=np.array([4, 4, 3, 14]),
                beta=np.array([0, 5, -4, 0]),
                p=np.array([0, 0, 0.5, 0]),
                q=np.array([0, 0, 0.3, 0]),
                r=np.array([0, 0, 0.2, 0]),
            ),
        ).run_with_stability_derivatives()
        for wing in make_wing_both_ways(right_half, deflections, has_root)
    ]
    coefficients = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
    for key in coefficients:
        assert full[key] == pytest.approx(half[key], rel=1e-9, abs=1e-12)
    for key in [k + v for k in coefficients for v in "abpqr"]:
        assert full[key] == pytest.approx(half[key], rel=1e-6, abs=1e-7)


@pytest.mark.parametrize("has_root", [True, False])
def test_wing_given_from_tip_to_tip_in_optimization(has_root):
    """
    With variables in the geometry, nobody can tell that both halves are mirror images. The results and their gradients
    must be the same anyway.
    """
    y, z, x = [cas.MX.sym(name) for name in "yzx"]
    variables = cas.vertcat(y, z, x)
    x0 = np.array([4, 0.8, 0.7])

    def make_function(wing):
        aero = asb.AeroBuildup(
            asb.Airplane(wings=[wing], s_ref=5, c_ref=1, b_ref=8),
            asb.OperatingPoint(velocity=50, alpha=3, beta=4, p=0.2, r=0.1),
        ).run()
        outputs = cas.vertcat(*[aero[k] for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")])
        hessian, _ = cas.hessian(aero["CD"], variables)
        return cas.Function(
            "f", [y, z, x], [outputs, cas.jacobian(outputs, variables), hessian]
        )

    half, full = [
        make_function(wing)
        for wing in make_wing_both_ways(
            [
                ([0, 0, 0], 1, 0, "naca2412"),
                ([0, 0.3 * y, 0], 1, 0, "naca2412"),
                ([x, y, z], 0.5, 0, "naca2412"),
            ],
            deflections=[(0, 0), (3, -3)],
            has_root=has_root,
        )
    ]
    for a, b in zip(full(*x0), half(*x0)):
        assert np.array(a) == pytest.approx(np.array(b), rel=1e-7, abs=1e-10)

    for i, step in enumerate(1e-5 * np.eye(3)):
        difference = np.array(full(*(x0 + step))[0] - full(*(x0 - step))[0]) / 2e-5
        assert np.array(full(*x0)[1][:, i]) == pytest.approx(
            difference, rel=1e-3, abs=1e-6
        )


@pytest.mark.parametrize(
    "init_guess, get_ends, tolerance",
    [
        (4, lambda y: (-y, 0.75 * y), 1e-9),
        (4, lambda y: (0.125 * y, y), 1e-9),
        (-4, lambda y: (y, 3), 0.02),
    ],
    ids=["two halves", "one side", "negative variable"],
)
def test_wing_with_variables_on_both_or_one_side(init_guess, get_ends, tolerance):
    """
    If the y coordinates of both tips are variables, the wing can be on both sides of the airplane or on one. The results
    must be those for the same numbers. If a negative variable hides that a wing has two halves, its wake is coarser. On
    one side, the wake was finer than with numbers, which changed the side force of a winglet by 12%.
    """
    opti = asb.Opti()

    def analyze(y_first, y_last):
        airfoil = asb.Airfoil("naca2412")
        return asb.AeroBuildup(
            asb.Airplane(
                wings=[
                    asb.Wing(
                        xsecs=[
                            asb.WingXSec(xyz_le=xyz_le, chord=1, airfoil=airfoil)
                            for xyz_le in ([0, y_first, 0], [0.5, y_last, 0.4])
                        ]
                    ),
                    asb.Wing(
                        symmetric=True,
                        xsecs=[
                            asb.WingXSec(xyz_le=[6, y, 0.3], chord=0.6, airfoil=airfoil)
                            for y in (0, 1)
                        ],
                    ),
                ],
                s_ref=8,
                c_ref=1,
                b_ref=8,
            ),
            asb.OperatingPoint(velocity=50, alpha=3, beta=4, p=0.2),
        ).run()

    symbolic = analyze(*get_ends(opti.variable(init_guess=init_guess)))
    numeric = analyze(*get_ends(init_guess))
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        value = opti.debug.value(symbolic[key], opti.initial())
        assert value == pytest.approx(numeric[key], rel=tolerance, abs=tolerance / 100)


@pytest.mark.parametrize(
    "points, chords, CD_induced, Cl",
    [
        ([(-2.31, -4, 0), (2.31, 4, 0)], [0.8, 0.8], 0.0031, -0.0370),
        ([(0, -5, 0), (0, 0, 0), (0, 3, 0)], [1, 1, 1], 0.0032, -0.0232),
        ([(0, -4, 0), (0, 0, 0), (0, 3.6, 1.7)], [1, 1, 1], 0.0042, -0.0386),
        ([(0, -4, 0), (0, 4, 0), (0.3, 4.1, 1.2)], [1, 1, 0.7], 0.0046, -0.0562),
        ([(0, -4, -1.5), (0, 4, 1.5)], [1, 1], 0.0049, -0.0522),
    ],
    ids=["oblique", "longer left", "dihedral right", "winglet right", "banked"],
)
def test_roll_damping_of_wings_whose_halves_differ(points, chords, CD_induced, Cl):
    """
    The rolling moment and the induced drag of wings that roll, from AVL 3.40 (with `cl_alpha_factor=1`, from the
    Trefftz plane). AeroBuildup gives up to 21% more, as for symmetric wings. It gave up to 100% more moment, and only 34%
    to 62% of the induced drag, when it did not tell the equal and the opposite loads of the two halves apart.
    """
    airfoil = asb.Airfoil("naca0012")
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec(xyz_le=xyz_le, chord=chord, airfoil=airfoil)
                    for xyz_le, chord in zip(points, chords)
                ]
            )
        ],
        xyz_ref=[0.25, 0, 0],
        s_ref=8,
        c_ref=1,
        b_ref=8,
    )
    op_point = asb.OperatingPoint(velocity=50, alpha=3, p=1)
    aero = asb.AeroBuildup(airplane, op_point).run()
    assert aero["Cl"] == pytest.approx(1.1 * Cl, rel=0.12)
    assert aero["D_induced"] / op_point.dynamic_pressure() / 8 == pytest.approx(
        CD_induced, rel=0.1
    )


@pytest.mark.parametrize(
    "Analysis", [asb.AeroBuildup, asb.LiftingLine, asb.NonlinearLiftingLine]
)
def test_negative_airspeed_or_chord_gives_nan(Analysis):
    """
    These inputs make no sense, so an optimizer must not get forces for them. Otherwise, trajectories without a lower
    bound on the speed ended with an airplane that flies backwards.
    """
    opti = asb.Opti()
    velocity = opti.variable(init_guess=20, scale=1)
    tip_chord = opti.variable(init_guess=0.5, scale=1)

    airfoil = asb.Airfoil("naca2412")
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0, 4, 0], chord=tip_chord, airfoil=airfoil),
        ],
    )
    is_implicit = Analysis is asb.NonlinearLiftingLine
    aero = Analysis(
        asb.Airplane(wings=[wing]),
        asb.OperatingPoint(velocity=velocity, alpha=3),
        **(dict(spanwise_resolution=2, opti=opti) if is_implicit else {}),
    ).run()
    opti.minimize(aero["L"])  # Without this, `opti.x` leaves out the variables
    get_lift = cas.Function("get_lift", [opti.x], [aero["L"]])
    x0 = opti.debug.value(opti.x, opti.initial())

    def lift(velocity, tip_chord):
        return float(get_lift(np.concatenate([[velocity, tip_chord], x0[2:]])))

    assert lift(20, 0.5) > 100
    assert np.isnan(lift(-20, 0.5))
    assert np.isnan(lift(20, -0.1))
    if not is_implicit:
        assert lift(0, 0.5) == pytest.approx(0, abs=1e-9)
        assert lift(20, 0) > 100
