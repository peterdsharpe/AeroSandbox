"""Tests `get_spanwise_loads()` of the analyses that divide wings into strips."""

import warnings
from typing import Any

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.spanwise_loads import _compute_strip_centers

airfoil = asb.Airfoil("naca2412")


def make_wing(*xsecs, symmetric=True, airfoil=airfoil) -> asb.Wing:
    """Make a wing from tuples of (xyz_le, chord, twist)."""
    return asb.Wing(
        symmetric=symmetric,
        xsecs=[
            asb.WingXSec(xyz_le=xyz_le, chord=chord, twist_deg=twist, airfoil=airfoil)
            for xyz_le, chord, twist in xsecs
        ],
    )


def make_airplane() -> asb.Airplane:
    """Make an airplane with a step in the wing's chord, a dihedral tail and a fin."""
    wing = make_wing(
        ([0, 0, 0], 1, 2), ([0.3, 2, 0.1], 0.9, 1), ([0.3, 2, 0.1], 0.7, 1), ([1, 4, 1], 0.4, -1)
    )  # fmt: skip
    wing.xsecs[2].control_surfaces = [
        asb.ControlSurface(symmetric=False, deflection_deg=5)
    ]
    tail = make_wing(([4, 0, 0.5], 0.5, 0), ([4.3, 1, 0.8], 0.3, -2))
    fin = make_wing(([4, 0, 0.5], 0.6, 0), ([4.4, 0, 1.5], 0.3, 0), symmetric=False)
    return asb.Airplane(wings=[wing, tail, fin], xyz_ref=[0.4, 0, 0.1])


def analyze(AnalysisClass, airplane, op_point):
    options = {"spanwise_resolution": 3}
    if AnalysisClass is asb.VortexLatticeMethod:
        options["chordwise_resolution"] = 3
    return AnalysisClass(airplane=airplane, op_point=op_point, **options)


@pytest.mark.parametrize(
    "AnalysisClass",
    [asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine],
)
def test_loads_add_up_to_the_totals_of_the_airplane(AnalysisClass):
    """The loads at the roots of all wings are those that `run()` gives, moved to `xyz_ref`."""
    airplane = make_airplane()
    for wing in airplane.parts[: len(airplane.wings)]:  # The wings, as given
        for (
            xsec
        ) in wing.xsecs:  # Without camber, so that the axis starts exactly at `xyz_le`
            xsec.airfoil = asb.Airfoil("naca0012")
    analysis = analyze(
        AnalysisClass,
        airplane,
        asb.OperatingPoint(velocity=20, alpha_deg=4, beta_deg=3, p=0.5, q=0.3, r=-0.2),
    )
    aero = analysis.run()

    force, moment = onp.zeros(3), onp.zeros(3)
    for wing in airplane.wings:
        for side in ["right", "left"] if wing.symmetric else ["right"]:
            loads = analysis.get_spanwise_loads(wing, side=side, axis_x_over_c=0)
            force += loads["root_F_g"]
            moment += loads["root_M_g"] + onp.cross(
                wing.xsecs[0].xyz_le - airplane.xyz_ref, loads["root_F_g"]
            )

            n = len(loads["y"])
            assert np.shape(loads["F_g_per_span"]) == np.shape(loads["internal_F_g"]) == (n, 3)
            assert np.sum(
                loads["F_g_per_span"] * loads["width"][:, None], axis=0
            ) == pytest.approx(loads["root_F_g"])

    assert force == pytest.approx(onp.array(aero["F_g"]), rel=1e-9, abs=1e-9)
    assert moment == pytest.approx(onp.array(aero["M_g"]), rel=1e-9, abs=1e-9)


def test_control_points_of_strips():
    """With cosine spacing, they lie in the middle of the angle. With even spacing, only the tip is special."""
    angles = np.linspace(0, np.pi, 21)
    edges, middles = -np.cos(angles), -np.cos((angles[1:] + angles[:-1]) / 2)
    assert _compute_strip_centers(np.diff(edges), joints=(0, 0)) == pytest.approx(
        (middles - edges[:-1]) / np.diff(edges), abs=0.005
    )
    assert _compute_strip_centers(np.ones(4), joints=(1, 0)) == pytest.approx(
        [0.5, 0.5, 0.5, 0.625]
    )

    # Where the strip in the middle is 3 or 5 times as wide as its neighbors, the control points of these move without a
    # kink. (The limit of the slopes at 3 times the smaller width had one at 5.)
    step = 1e-6
    for ratio in (3, 5):
        centers = [
            _compute_strip_centers(np.array([1.0, r, 1.0]), joints=(0, 0))[0]
            for r in (ratio - step, ratio, ratio + step)
        ]
        assert centers[1] - centers[0] == pytest.approx(centers[2] - centers[1], rel=1e-3)


def test_internal_loads_of_an_elliptic_wing():
    """
    With an elliptic lift distribution, the root bending moment of a wing with a semispan s is the
    lift of one half times 4 s / (3 pi), since that is where the centroid of a quarter ellipse lies.
    """
    y = np.sind(np.linspace(0, 89, 21)) / np.sind(89)
    chord = 4 / np.pi / 10 * np.sqrt(1 - (0.9998 * y) ** 2)
    wing = make_wing(
        *[([-c / 4, y_i, 0], c, 0) for y_i, c in zip(y, chord)],
        airfoil=asb.Airfoil("naca0012"),
    )
    loads = asb.VortexLatticeMethod(
        airplane=asb.Airplane(wings=[wing]),
        op_point=asb.OperatingPoint(velocity=20, alpha_deg=5),
        spanwise_resolution=1,
        chordwise_resolution=4,
    ).get_spanwise_loads()

    semispan = 1
    assert loads["root_bending_moment"] == pytest.approx(
        loads["root_shear"] * 4 * semispan / (3 * np.pi), rel=0.005
    )
    # The shear is that of the elliptic distribution all along the span (area of a circle's segment)
    eta = loads["distance_from_root"] / semispan
    assert loads["shear"] / loads["root_shear"] == pytest.approx(
        1 - 2 / np.pi * (np.arcsin(eta) + eta * np.sqrt(1 - eta**2)), abs=0.005
    )
    # The axis runs through the aerodynamic centers, so there is no torque.
    assert np.max(np.abs(loads["torque"])) < 0.01 * loads["root_shear"] * chord[0]


def test_against_avl():
    """
    A tapered wing with sweep, dihedral, twist, camber and a flap, from an AVL 3.40 run with a fine
    lattice of 8 x 40 panels on each section (CLAF = 1), and its outputs FS and VM.
    """
    wing = make_wing(
        ([0, 0, 0], 1.2, 2), ([0.6, 2, 0.1], 0.9, 1), ([1.2, 4, 0.2], 0.5, -1)
    )
    wing.xsecs[1].control_surfaces = [asb.ControlSurface(hinge_point=0.72, deflection_deg=4)]  # fmt: skip
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=4)
    loads = asb.VortexLatticeMethod(
        airplane=asb.Airplane(wings=[wing], xyz_ref=[0.5, 0, 0]),
        op_point=op_point,
        spanwise_resolution=10,
        spanwise_spacing_function=np.linspace,
        chordwise_resolution=8,
        chordwise_spacing_function=np.linspace,
    ).get_spanwise_loads()

    # Every third strip, whose middle is at y = 0.1, 0.7, etc.
    assert loads["CL"][::3] == pytest.approx(
        [0.6124, 0.6530, 0.6780, 0.7113, 0.7911, 0.7741, 0.6179], rel=0.02
    )
    assert loads["CM"][::3] == pytest.approx(
        [-0.0609, -0.0515, -0.0512, -0.0595, -0.0887, -0.0885, -0.0755], abs=0.003
    )
    q = op_point.dynamic_pressure()
    assert loads["root_shear"] / q == pytest.approx(2.4125, rel=0.015)
    assert loads["root_bending_moment"] / q == pytest.approx(4.2684, rel=0.015)
    assert loads["bending_moment"][4] / q == pytest.approx(2.387, rel=0.015)  # y = 0.9


@pytest.mark.parametrize("AnalysisClass", [asb.LiftingLine, asb.NonlinearLiftingLine])
def test_lifting_lines_against_vortex_lattice(AnalysisClass):
    """All three analyses have the same keys, and similar loads."""
    options: dict[str, Any] = dict(
        airplane=asb.Airplane(
            wings=[make_wing(([0, 0, 0], 1.2, 1), ([0.5, 5, 0.2], 0.6, 0))]
        ),
        op_point=asb.OperatingPoint(velocity=40, alpha_deg=4),
        spanwise_resolution=8,
    )
    # The stall margins of the same size of NeuralFoil as the vortex lattice
    loads = AnalysisClass(**options, model_size="small").get_spanwise_loads(include_stall_margin=True)
    expected = asb.VortexLatticeMethod(
        include_profile_drag=True, **options
    ).get_spanwise_loads(include_stall_margin=True)

    assert list(loads) == list(expected)
    for key in ["y", "width", "chord", "Re", "CL_max"]:
        assert loads[key] == pytest.approx(expected[key], rel=1e-3)
    # Lifting-line theory does not hold at the tip.
    assert loads["CL"][:-2] == pytest.approx(expected["CL"][:-2], rel=0.08)
    assert loads["CM"][:-2] == pytest.approx(expected["CM"][:-2], abs=0.015)
    for key in ["root_shear", "root_bending_moment"]:
        assert loads[key] == pytest.approx(expected[key], rel=0.07)
    assert np.sum(loads["drag_per_span"] * loads["width"]) == pytest.approx(
        np.sum(expected["drag_per_span"] * expected["width"]), rel=0.1
    )


@pytest.mark.parametrize("AnalysisClass", [asb.VortexLatticeMethod, asb.LiftingLine])
@pytest.mark.parametrize(
    "pieces, symmetric",
    [([(0, 1.5, 3), (-3, -1.5, 0)], False), ([(0, 1.5), (1.5, 3)], True)],
    ids=["right and left", "inner and outer"],
)
def test_wing_in_two_pieces(AnalysisClass, pieces, symmetric):
    """A wing that is drawn in two pieces, which touch each other, has the results of the whole wing."""

    def run(pieces, symmetric):
        wings = [
            make_wing(
                *[([0.2 * abs(y), y, 0.1 * abs(y)], 1 - 0.15 * abs(y), 0) for y in ys],
                symmetric=symmetric,
            )
            for ys in pieces
        ]
        aero = AnalysisClass(
            asb.Airplane(wings=wings, xyz_ref=[0.2, 0, 0], s_ref=5, c_ref=1, b_ref=6),
            asb.OperatingPoint(velocity=30, alpha_deg=5, beta_deg=4, p=0.5),
            spanwise_resolution=3,
        ).run()
        return [aero[key] for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn")]

    whole = run([(0, 1.5, 3)], symmetric=True)
    assert run(pieces, symmetric) == pytest.approx(whole, rel=0.005, abs=1e-4)


def test_signs_and_sides():
    """Lift bends both tips up. A fin bends towards the upper side of its airfoil."""
    airplane = make_airplane()
    airplane.parts[0].xsecs[2].control_surfaces = []
    analysis = analyze(
        asb.VortexLatticeMethod,
        asb.Airplane(wings=airplane.wings[:1]),
        asb.OperatingPoint(velocity=20, alpha_deg=4),
    )
    right = analysis.get_spanwise_loads(0, side="right", axis_x_over_c=0.6)
    left = analysis.get_spanwise_loads(-1, side="left", axis_x_over_c=0.6)
    assert right["root_bending_moment"] > 0
    assert right["root_torque"] > 0  # The lift acts forward of the axis
    assert left["y"] == pytest.approx(-right["y"])
    for key in ["CL", "CD", "CM", "Re", "shear", "bending_moment", "torque"]:
        assert left[key] == pytest.approx(right[key])

    fin = asb.VortexLatticeMethod(
        airplane=asb.Airplane(wings=airplane.wings[2:]),
        op_point=asb.OperatingPoint(velocity=20),
    )
    loads = fin.get_spanwise_loads()
    assert loads["root_shear"] > 0
    assert loads["root_F_g"][1] < 0  # The upper side of its airfoil faces left
    assert loads["root_bending_moment"] > 0
    assert loads["z"][0] > 0.5
    assert loads["distance_from_root"][-1] == pytest.approx(loads["z"][-1] - 0.5)


def test_vectorized_operating_point():
    """The batch comes first, and vectors have their own axis last, as in all results. The old keys raise errors."""
    airplane = make_airplane()
    op_point = asb.OperatingPoint(
        velocity=np.array([20, 30]), alpha_deg=np.array([0, 5])
    )
    vectorized = analyze(asb.VortexLatticeMethod, airplane, op_point)
    loads = vectorized.get_spanwise_loads(1)
    n = len(loads["y"])
    assert loads["CL"].shape == (2, n) and loads["root_shear"].shape == (2,)
    assert loads["F_g_per_span"].shape == (2, n, 3) and loads["root_M_g"].shape == (2, 3)
    for i in range(2):
        single = analyze(asb.VortexLatticeMethod, airplane, op_point[i])
        for key, value in single.get_spanwise_loads(1).items():
            if key in ["x", "y", "z", "distance_from_root", "width", "chord"]:
                assert loads[key] == pytest.approx(value)
            else:
                assert loads[key][i] == pytest.approx(value)
    with pytest.raises(KeyError, match="'F_g_per_span', an array whose last axis is xyz"):
        loads["force_per_span"]


def _run_for_gradients(x):  # Angle of attack, and half span
    loads = asb.VortexLatticeMethod(
        airplane=asb.Airplane(
            wings=[make_wing(([0, 0, 0], 1, 0), ([0.5, x[1], 0.2], 0.5, -2))],
            xyz_ref=[0, 0, 0],
        ),
        op_point=asb.OperatingPoint(velocity=20, alpha_deg=x[0]),
        spanwise_resolution=2,
    ).get_spanwise_loads(axis_x_over_c=0.4, include_stall_margin=True)
    return [
        loads["root_bending_moment"], loads["torque"][0], loads["stall_margin"][1]
    ]  # fmt: skip


def test_gradients():
    """
    An optimization gives the same as NumPy, and its gradients match finite differences. (`test_vortex_methods_against_avl.py`
    does the same for the forces of `LiftingLine`.)
    """
    run, x0 = _run_for_gradients, np.array([4.0, 3.0])
    opti = asb.Opti()
    x = opti.variable(init_guess=x0)
    outputs = run(x)
    values = [opti.value(y) for y in outputs]
    jacobian = np.array(
        [
            opti.value(np.gradient_of(lambda x, i=i: run(x)[i], x))
            for i in range(len(outputs))
        ]
    )
    assert values == pytest.approx(run(x0), rel=1e-6)
    for i, step in enumerate(1e-3 * np.eye(2)):
        difference = np.array(run(x0 + step)) - np.array(run(x0 - step))
        assert jacobian[:, i] == pytest.approx(difference / 2e-3, rel=1e-4)


def test_gradients_with_symbols_of_casadi():
    """The same with a symbol of CasADi, whose graph the stall margin differentiates (`_find_maximum_of_lift()`)."""
    run = _run_for_gradients
    x, x0 = cas.MX.sym("x", 2), np.array([4.0, 3.0])
    y = cas.vertcat(*run(x))
    values, jacobian = [
        output.full() for output in cas.Function("f", [x], [y, cas.jacobian(y, x)])(x0)
    ]
    assert values[:, 0] == pytest.approx(run(x0), rel=1e-6)
    for i, step in enumerate(1e-3 * np.eye(2)):
        difference = np.array(run(x0 + step)) - np.array(run(x0 - step))
        assert jacobian[:, i] == pytest.approx(difference / 2e-3, rel=1e-4)


def test_errors():
    airplane = make_airplane()
    airplane.parts[1].name = "Tail"
    analysis = analyze(
        asb.VortexLatticeMethod, airplane, asb.OperatingPoint(velocity=20)
    )
    # A wing by itself, its name, or its index; an error lists the names
    assert analysis.get_spanwise_loads("Tail")["CL"] == pytest.approx(analysis.get_spanwise_loads(1)["CL"])
    with pytest.raises(ValueError, match="`wing` must be one wing of the airplane.*0 of its wings are this one"):
        analysis.get_spanwise_loads(airplane.wings[0].copy())
    with pytest.raises(ValueError, match=r"2 of its wings are named 'Untitled'.*\['Untitled', 'Tail', 'Untitled'\]"):
        analysis.get_spanwise_loads("Untitled")
    with pytest.raises(ValueError, match="side"):
        analysis.get_spanwise_loads(0, side="port")
    with pytest.raises(IndexError):
        analysis.get_spanwise_loads(3)


def test_measured_span_loading():
    """
    A wing with 45 degrees of sweep, an aspect ratio of 8.02 and a taper ratio of 0.45, at 4.7 degrees.

    Pressure measurements from NACA Report 1208 (W. C. Schneider, 1954), read off Fig. 5(b): the
    local lift coefficient times the chord, divided by those of the whole wing.
    """
    eta = [0.03, 0.10, 0.30, 0.55, 0.75, 0.90, 0.96]
    measured = [1.075, 1.15, 1.145, 1.07, 0.915, 0.765, 0.58]

    semispan = 8.02 / 2  # The mean chord is 1
    wing = make_wing(
        *[
            ([y - chord / 4, y, 0], chord, 0)
            for y, chord in [(0, 2 / 1.45), (semispan, 0.9 / 1.45)]
        ],
        airfoil=asb.Airfoil("naca0012"),
    )
    vlm = asb.VortexLatticeMethod(
        airplane=asb.Airplane(wings=[wing], s_ref=8.02, c_ref=1, b_ref=8.02),
        op_point=asb.OperatingPoint(velocity=65, alpha_deg=4.7),
        spanwise_resolution=16,
        chordwise_resolution=6,
    )
    CL = vlm.run()["CL"]
    loads = vlm.get_spanwise_loads()
    loading = np.interp(
        np.array(eta) * semispan, loads["y"], loads["CL"] * loads["chord"] / CL
    )
    assert loading[:-1] == pytest.approx(measured[:-1], rel=0.05)
    # At the tip, the wing has 10% more lift than a vortex lattice with any number of strips gives.
    assert loading[-1] == pytest.approx(measured[-1], rel=0.15)


def test_stall_margin():
    """
    A rectangular wing stalls first at its root, and a strongly tapered one far outboard. A step in
    chord, where the quarter-chord line is swept by 81 degrees over a few centimeters, is no exception.
    """

    def get_loads(*xsecs):
        return asb.VortexLatticeMethod(
            airplane=asb.Airplane(
                wings=[make_wing(*xsecs, airfoil=asb.Airfoil("naca0012"))]
            ),
            op_point=asb.OperatingPoint(velocity=60, alpha_deg=8),
            spanwise_resolution=6,
            chordwise_resolution=3,
        ).get_spanwise_loads(include_stall_margin=True)

    rectangular = get_loads(([0, 0, 0], 1, 0), ([0, 4, 0], 1, 0))
    tapered = get_loads(([0, 0, 0], 1.6, 0), ([0.3, 4, 0], 0.4, 0))
    stepped = get_loads(
        ([0, 0, 0], 1, 0), ([0, 2, 0], 1, 0), ([0, 2.02, 0], 0.5, 0), ([0, 4, 0], 0.5, 0)
    )  # fmt: skip

    assert np.argmin(rectangular["stall_margin"]) == 0
    assert 0.5 < tapered["y"][np.argmin(tapered["stall_margin"])] / 4 < 0.9
    for loads in [rectangular, tapered, stepped]:
        margins = loads["CL_max"] - loads["CL"]  # Averaged over half a chord:
        assert np.all(loads["stall_margin"] >= np.min(margins))
        assert np.all(loads["stall_margin"] <= np.max(margins))
        assert np.all(loads["CL_max"] > 1.1)

    ### Compare with the maximum of a finely resolved polar
    CLs = asb.Airfoil("naca0012").get_aero_from_neuralfoil(
        alpha_deg=np.linspace(0, 25, 500),
        Re=rectangular["Re"][0],
        mach=60 / asb.Atmosphere().speed_of_sound(),
        model_size="small",
    )["CL"]
    assert rectangular["CL_max"][0] == pytest.approx(np.max(CLs), rel=0.003)


@pytest.mark.parametrize("AnalysisClass", [asb.VortexLatticeMethod, asb.LiftingLine])
def test_stall_margin_beyond_the_stall(AnalysisClass):
    """The margin is negative, although the lift of a real wing, and of a lifting line, falls again there."""

    def get_smallest_margin(alpha):
        loads = AnalysisClass(
            airplane=asb.Airplane(
                wings=[make_wing(([0, 0, 0], 1, 0), ([0, 4, 0], 1, 0))]
            ),
            op_point=asb.OperatingPoint(velocity=60, alpha_deg=alpha),
            spanwise_resolution=6,
        ).get_spanwise_loads(include_stall_margin=True)
        return np.min(loads["stall_margin"])

    assert get_smallest_margin(12) > 0.2
    assert get_smallest_margin(24) < -0.2


def test_stall_margin_of_a_lifting_line_is_smooth_where_a_strip_stalls():
    """
    In a lifting line, the margin's sign flips where a strip's angle of attack passes its stall angle. It is that of the
    airfoil's own lift, zero there with a slope of zero, so the flip is C1. (By the strip's lift, 0.02 below CL_max there,
    the averaged margin jumped by 0.04.)
    """
    airfoil = asb.Airfoil("naca2412")
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1, airfoil=airfoil),
            asb.WingXSec(xyz_le=[0.2, 4, 0], chord=0.6, airfoil=airfoil),
        ],
    )
    airplane = asb.Airplane(wings=[wing], s_ref=6.4, c_ref=0.8, b_ref=8)

    def margin(alpha):  # Of the third strip, which stalls at alpha = 17.51404248
        loads = asb.LiftingLine(
            airplane, asb.OperatingPoint(velocity=30, alpha_deg=alpha), spanwise_resolution=4
        ).get_spanwise_loads(wing, include_stall_margin=True)
        return float(np.ravel(loads["stall_margin"])[2])

    alpha, h = 17.51404248, 1e-4
    left, right = (margin(alpha) - margin(alpha - h)) / h, (margin(alpha + h) - margin(alpha)) / h
    assert right == pytest.approx(left, abs=1e-5)


def test_stall_margin_with_ailerons():
    """
    An aileron that goes down raises both the lift and the maximum lift of its side, and one that goes up lowers them.
    Turned the other way round, the two sides swap their loads.
    """

    def get_loads(deflection, side):
        wing = make_wing(([0, 0, 0], 1, 0), ([0, 3, 0], 1, 0))
        wing.xsecs[0].control_surfaces = [
            asb.ControlSurface(symmetric=False, deflection_deg=deflection)
        ]
        return asb.VortexLatticeMethod(
            asb.Airplane(wings=[wing]),
            asb.OperatingPoint(velocity=40, alpha_deg=3),
            spanwise_resolution=3,
            chordwise_resolution=3,
        ).get_spanwise_loads(side=side, include_stall_margin=True)

    down, neutral, up = [get_loads(d, "right") for d in (10, 0, -10)]
    left_up, left_down = [get_loads(d, "left") for d in (10, -10)]
    for key in ("CL", "CL_max"):
        assert np.all(down[key] > neutral[key] + 0.1)
        assert np.all(up[key] < neutral[key] - 0.1)
    for key in ("CL", "CL_max", "stall_margin", "bending_moment"):
        assert left_down[key] == pytest.approx(down[key])
        assert left_up[key] == pytest.approx(up[key])


@pytest.mark.parametrize("mach", [0.1, 0.6])
def test_profile_drag_of_a_very_long_wing(mach):
    """
    The profile drag of the vortex lattice is that of the airfoil at the same angle of attack. (Near Mach 0.6, the airfoil
    has 25% more lift at the same angle, so the angle of attack that follows from the lift has to be smaller.)
    """
    op_point = asb.OperatingPoint(velocity=mach * 340.3, alpha_deg=4)
    airplane = asb.Airplane(
        wings=[make_wing(([0, 0, 0], 1, 0), ([0, 100, 0], 1, 0))], xyz_ref=[0, 0, 0]
    )
    CD, CD_induced = [
        asb.VortexLatticeMethod(
            airplane,
            op_point,
            spanwise_resolution=4,
            chordwise_resolution=2,
            include_profile_drag=include_profile_drag,
        ).run()["CD"]
        for include_profile_drag in (True, False)
    ]
    aero = airfoil.get_aero_from_neuralfoil(
        alpha_deg=4, Re=op_point.reynolds(1), mach=op_point.mach(), model_size="small"
    )
    assert CD - CD_induced == pytest.approx(aero["CD"], rel=0.03)


def test_stall_margin_of_a_swept_wing():
    """The maximum lift is proportional to the cosine of the sweep (Raymer, Eq. 12.15)."""
    CL_max = [
        asb.VortexLatticeMethod(
            airplane=asb.Airplane(
                wings=[make_wing(([0, 0, 0], 1, 0), ([4 * np.tand(sweep), 4, 0], 1, 0))]
            ),
            op_point=asb.OperatingPoint(velocity=20),
            spanwise_resolution=6,
        ).get_spanwise_loads(include_stall_margin=True)["CL_max"][3]
        for sweep in (0, 40)
    ]
    assert CL_max[1] == pytest.approx(CL_max[0] * np.cosd(40), rel=0.01)


def test_stall_margin_does_not_depend_on_narrow_strips():
    """
    A forward-swept wing with an additional cross-section that does not change its shape. In a vortex
    lattice, the lift of narrow strips at the root of a swept wing grows without limit. So this wing
    used to stall at the root, at 10 degrees instead of 17.
    """

    def get_stall(*y):
        loads = asb.VortexLatticeMethod(
            airplane=asb.Airplane(
                wings=[
                    make_wing(
                        *[([-y / 4, y, 0], 2 - y / 5, 0) for y in y],
                        airfoil=asb.Airfoil("naca2412"),
                    )
                ]
            ),
            op_point=asb.OperatingPoint(velocity=40, alpha_deg=np.array([10.0, 17.0])),
            chordwise_resolution=6,
        ).get_spanwise_loads(include_stall_margin=True)
        critical = np.argmin(loads["stall_margin"][1])
        return np.min(loads["stall_margin"], axis=1), loads["y"][critical]

    margins, y_stall = get_stall(0, 6)
    margins_with_narrow_strips, y_stall_with_narrow_strips = get_stall(0, 0.1, 6)
    assert margins_with_narrow_strips == pytest.approx(margins, abs=0.01)
    assert y_stall_with_narrow_strips == pytest.approx(y_stall, abs=0.3)


def test_maximum_lift_at_the_root_of_a_swept_wing():
    """
    The strips feel the same sweep as in the solver: less than that of the wing near the root. So the
    highest lift coefficient that they reach is close to `CL_max`, at the root as elsewhere.
    """
    wing = make_wing(([0, 0, 0], 1, 0), ([4, 4, 0], 1, 0))
    loads = [
        asb.LiftingLine(
            asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=40, alpha_deg=alpha)
        ).get_spanwise_loads(include_stall_margin=True)
        for alpha in (18, 20, 22, 24, 26)
    ]
    highest_CL = np.max(np.array([x["CL"] for x in loads]), axis=0)
    # The strip at the tip has the most downwash, so it stalls last, in a slower and more inclined flow.
    assert highest_CL[:-1] == pytest.approx(loads[0]["CL_max"][:-1], rel=0.06)


def test_loads_of_a_saved_analysis(tmp_path):
    """An analysis can be saved as data after it has run, and still gives its loads."""
    analysis = analyze(
        asb.VortexLatticeMethod,
        make_airplane(),
        asb.OperatingPoint(velocity=20, alpha_deg=np.array([0.0, 4.0])),
    )
    analysis.run()
    analysis.save(tmp_path / "analysis.asb", verbose=False)
    loaded = asb.load(tmp_path / "analysis.asb", verbose=False)
    assert loaded.get_spanwise_loads()["root_torque"] == pytest.approx(
        analysis.get_spanwise_loads()["root_torque"]
    )


def _panel_airplane(order=1, side=1, symmetric=False):
    """A tapered panel with dihedral, twist and camber, to the right (1) or the left (-1), in either order."""
    xsecs = [
        asb.WingXSec(
            [0.1 * y, side * y, 0.05 * y], 0.3 - 0.1 * y, twist_deg=2 - 2 * y, airfoil=asb.Airfoil("naca4412")
        )
        for y in (0, 0.6, 1.2)
    ][::order]
    return asb.Airplane(
        wings=[asb.Wing(xsecs=xsecs, symmetric=symmetric)], s_ref=0.5, c_ref=0.25, b_ref=2.4
    )


@pytest.mark.parametrize("Analysis", [asb.VortexLatticeMethod, asb.LiftingLine])
def test_loads_of_a_symmetric_wing_given_from_the_tip(Analysis):
    """
    They run from its root, also if its cross-sections start at the tip, and match those from the root; and a wing
    drawn on the left has the same loads on each side, in sideslip too. (Before, "right" was the half drawn, and a
    wing drawn on the left from its root summed its loads from the tip.)
    """
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=3, beta_deg=4)
    for side in ("right", "left"):
        loads = [
            Analysis(_panel_airplane(order, drawn, symmetric=True), op_point).get_spanwise_loads(
                side=side, axis_x_over_c=0.25, include_stall_margin=True
            )
            for drawn in (1, -1)
            for order in (1, -1)
        ]
        for key, value in loads[0].items():
            for drawing in loads[1:]:
                assert np.array(drawing[key], dtype=float) == pytest.approx(
                    np.array(value, dtype=float), rel=1e-9, abs=1e-12
                ), key


@pytest.mark.parametrize(
    "Analysis", [asb.VortexLatticeMethod, asb.LiftingLine, asb.NonlinearLiftingLine]
)
def test_an_analysis_run_again_with_another_wing(Analysis):
    """An analysis that ran with a left panel, and then with a right one, gives what a new one gives."""
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=3)
    analysis = Analysis(_panel_airplane(side=-1), op_point)
    analysis.run()
    analysis.airplane = _panel_airplane()
    aero = analysis.run()
    new = Analysis(_panel_airplane(), op_point)
    expected = new.run()
    assert aero["CL"] == pytest.approx(expected["CL"], rel=1e-9)
    for key in ("root_bending_moment", "root_torque"):
        assert analysis.get_spanwise_loads(axis_x_over_c=0.25)[key] == pytest.approx(
            new.get_spanwise_loads(axis_x_over_c=0.25)[key], rel=1e-9
        ), key


def test_loads_of_a_winglet_leaning_either_way():
    """
    A winglet's loads are summed from its root, its first cross-section, whichever way it leans (Peter Sharpe's ruling,
    2027-01-02), without a warning up to 30 deg of lean toward the centerline. (In earlier 5.0 builds, a lean of 0.7 deg
    that way made its top the root: root_M_g [-23.8, 0.69, 5.97] instead of [10.6, -0.35, -3.70]; now [10.2, -0.23,
    -3.62].) A symmetric wing drawn from its tip with a gap at its root has its root at its tip by the rule, and warns,
    also just beyond the 0.1% of the chord within which its last cross-section would lie on the plane and be its root.
    """

    def loads(dy):
        tip = [0.5, 5 + dy, 0.8]
        symmetric_airfoil = asb.Airfoil("naca0012")  # (A cambered one turns over where the cant passes vertical)
        main = make_wing(([0, 0, 0], 1.0, 0), ([0.2, 5, 0], 0.6, 0), airfoil=symmetric_airfoil)
        winglet = make_wing(([0.2, 5, 0], 0.6, 0), (tip, 0.3, 0), airfoil=symmetric_airfoil)
        airplane = asb.Airplane(wings=[main, winglet], s_ref=10, c_ref=0.8, b_ref=10)
        analysis = asb.VortexLatticeMethod(
            airplane, asb.OperatingPoint(velocity=30, alpha_deg=5), spanwise_resolution=6, chordwise_resolution=4
        )
        return analysis.get_spanwise_loads(wing=1)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        outward, inward = loads(0.01), loads(-0.01)
        loads(-0.8 * np.tand(29))
    assert not [w for w in record if "Draw it from its root" in str(w.message)]
    for gap in (0.3, 1.001e-3 * 1.2):
        tip_first = make_wing(([0.5, 4.5, 0.6], 0.5, -2), ([0, gap, 0.05], 1.2, 3))
        tip_first.name = "Tip first"
        analysis = asb.VortexLatticeMethod(
            asb.Airplane(wings=[tip_first]), asb.OperatingPoint(velocity=30, alpha_deg=5), spanwise_resolution=2,
            chordwise_resolution=2,
        )  # fmt: skip
        with pytest.warns(UserWarning, match="'Tip first' is its first cross-section.*give its `xsecs` in the other"):
            analysis.get_spanwise_loads()
    difference = np.asarray(inward["root_M_g"]) - np.asarray(outward["root_M_g"])
    assert np.linalg.norm(difference) < 0.05 * np.linalg.norm(np.asarray(outward["root_M_g"]))
    for values in (outward, inward):  # From the root, where the moment is largest, to the top, where it is none
        moments = np.linalg.norm(np.asarray(values["internal_M_g"]), axis=-1)
        assert moments[0] > 0.9 * np.linalg.norm(np.asarray(values["root_M_g"])) and moments[-1] < 0.02 * moments[0]
