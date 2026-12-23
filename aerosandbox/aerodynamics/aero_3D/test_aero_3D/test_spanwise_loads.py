"""Tests `get_spanwise_loads()` of the analyses that divide wings into strips."""

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

airfoil = asb.Airfoil("naca2412")


def make_wing(*xsecs, symmetric=True, airfoil=airfoil) -> asb.Wing:
    """Make a wing from tuples of (xyz_le, chord, twist)."""
    return asb.Wing(
        symmetric=symmetric,
        xsecs=[
            asb.WingXSec(xyz_le=xyz_le, chord=chord, twist=twist, airfoil=airfoil)
            for xyz_le, chord, twist in xsecs
        ],
    )


def make_airplane() -> asb.Airplane:
    """Make an airplane with a step in the wing's chord, a dihedral tail and a fin."""
    wing = make_wing(
        ([0, 0, 0], 1, 2), ([0.3, 2, 0.1], 0.9, 1), ([0.3, 2, 0.1], 0.7, 1), ([1, 4, 1], 0.4, -1)
    )  # fmt: skip
    wing.xsecs[2].control_surfaces = [asb.ControlSurface(symmetric=False, deflection=5)]
    tail = make_wing(([4, 0, 0.5], 0.5, 0), ([4.3, 1, 0.8], 0.3, -2))
    fin = make_wing(([4, 0, 0.5], 0.6, 0), ([4.4, 0, 1.5], 0.3, 0), symmetric=False)
    return asb.Airplane(wings=[wing, tail, fin], xyz_ref=[0.4, 0, 0.1])


def analyze(AnalysisClass, airplane, op_point):
    options = {"spanwise_resolution": 3}
    if AnalysisClass is asb.VortexLatticeMethod:
        options["chordwise_resolution"] = 3
    return AnalysisClass(airplane=airplane, op_point=op_point, **options)


@pytest.mark.parametrize("AnalysisClass", [asb.VortexLatticeMethod])
def test_loads_add_up_to_the_totals_of_the_airplane(AnalysisClass):
    """The loads at the roots of all wings are those that `run()` gives, moved to `xyz_ref`."""
    airplane = make_airplane()
    for wing in airplane.wings:
        for (
            xsec
        ) in wing.xsecs:  # Without camber, so that the axis starts exactly at `xyz_le`
            xsec.airfoil = asb.Airfoil("naca0012")
    analysis = analyze(
        AnalysisClass,
        airplane,
        asb.OperatingPoint(velocity=20, alpha=4, beta=3, p=0.5, q=0.3, r=-0.2),
    )
    aero = analysis.run()

    force, moment = onp.zeros(3), onp.zeros(3)
    for wing in airplane.wings:
        for side in ["right", "left"] if wing.symmetric else ["right"]:
            loads = analysis.get_spanwise_loads(wing, side=side, axis_x_over_c=0)
            force += loads["root_force"]
            moment += loads["root_moment"] + onp.cross(
                wing.xsecs[0].xyz_le - airplane.xyz_ref, loads["root_force"]
            )

            assert np.sum(
                np.array(loads["force_per_span"]) * loads["width"], axis=1
            ) == pytest.approx(np.array(loads["root_force"]))

    assert force == pytest.approx(onp.array(aero["F_g"]), rel=1e-9, abs=1e-9)
    assert moment == pytest.approx(onp.array(aero["M_g"]), rel=1e-9, abs=1e-9)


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
        op_point=asb.OperatingPoint(velocity=20, alpha=5),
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
    A tapered wing with sweep, dihedral, twist, camber and a flap, from an AVL 3.40 run with a
    uniform lattice of 8 x 10 panels on each section (CLAF = 1), and its outputs FS and VM.
    """
    wing = make_wing(
        ([0, 0, 0], 1.2, 2), ([0.6, 2, 0.1], 0.9, 1), ([1.2, 4, 0.2], 0.5, -1)
    )
    wing.xsecs[1].control_surfaces = [asb.ControlSurface(hinge_point=0.72, deflection=4)]  # fmt: skip
    op_point = asb.OperatingPoint(velocity=10, alpha=4)
    loads = asb.VortexLatticeMethod(
        airplane=asb.Airplane(wings=[wing], xyz_ref=[0.5, 0, 0]),
        op_point=op_point,
        spanwise_resolution=10,
        spanwise_spacing_function=np.linspace,
        chordwise_resolution=8,
        chordwise_spacing_function=np.linspace,
    ).get_spanwise_loads()

    # Every third strip
    assert loads["CL"][::3] == pytest.approx(
        [0.6154, 0.6552, 0.6800, 0.7122, 0.7976, 0.7845, 0.6518], rel=0.025
    )
    assert loads["CM"][::3] == pytest.approx(
        [-0.0587, -0.0506, -0.0504, -0.0579, -0.0884, -0.0886, -0.0789], abs=0.0015
    )
    q = op_point.dynamic_pressure()
    assert loads["root_shear"] / q == pytest.approx(0.346995 * 7, rel=0.01)
    assert loads["root_bending_moment"] / q == pytest.approx(
        0.0770928 * 7 * 8, rel=0.01
    )
    assert loads["bending_moment"][4] / q == pytest.approx(0.0432751 * 7 * 8, rel=0.01)


def test_signs_and_sides():
    """Lift bends both tips up. A fin bends towards the upper side of its airfoil."""
    airplane = make_airplane()
    airplane.wings[0].xsecs[2].control_surfaces = []
    analysis = analyze(
        asb.VortexLatticeMethod,
        asb.Airplane(wings=airplane.wings[:1]),
        asb.OperatingPoint(velocity=20, alpha=4),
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
    assert loads["root_force"][1] < 0  # The upper side of its airfoil faces left
    assert loads["root_bending_moment"] > 0
    assert loads["z"][0] > 0.5
    assert loads["distance_from_root"][-1] == pytest.approx(loads["z"][-1] - 0.5)


def test_vectorized_operating_point():
    airplane = make_airplane()
    op_point = asb.OperatingPoint(velocity=np.array([20, 30]), alpha=np.array([0, 5]))
    vectorized = analyze(asb.VortexLatticeMethod, airplane, op_point)
    loads = vectorized.get_spanwise_loads(1)
    assert loads["CL"].shape == (len(loads["y"]), 2)
    for i in range(2):
        single = analyze(asb.VortexLatticeMethod, airplane, op_point[i])
        for key, value in single.get_spanwise_loads(1).items():
            if key in ["x", "y", "z", "distance_from_root", "width", "chord"]:
                assert loads[key] == pytest.approx(value)
            else:
                assert np.array(loads[key])[..., i] == pytest.approx(np.array(value))


@pytest.mark.parametrize("AnalysisClass", [asb.VortexLatticeMethod])
def test_gradients_in_opti(AnalysisClass):
    """Compare the gradient by automatic differentiation with finite differences."""

    def get_objective(alpha, y_tip):
        loads = AnalysisClass(
            airplane=asb.Airplane(
                wings=[make_wing(([0, 0, 0], 1, 0), ([0.5, y_tip, 0.2], 0.5, -2))]
            ),
            op_point=asb.OperatingPoint(velocity=20, alpha=alpha),
            spanwise_resolution=3,
        ).get_spanwise_loads(axis_x_over_c=0.4)
        return loads["root_bending_moment"] + 100 * loads["CL"][1] + loads["torque"][0]

    point = {"alpha": 4, "y_tip": 3}
    opti = asb.Opti()
    parameters = {key: opti.parameter(value=x) for key, x in point.items()}
    objective = get_objective(**parameters)
    result = opti.variable(init_guess=1)
    opti.subject_to(result == objective)
    sol = opti.solve(verbose=False)
    assert sol(result) == pytest.approx(get_objective(**point), rel=1e-6)

    for key in point:
        finite_difference = (
            get_objective(**{**point, key: point[key] + 1e-3})
            - get_objective(**{**point, key: point[key] - 1e-3})
        ) / 2e-3
        assert sol(cas.jacobian(objective, parameters[key])) == pytest.approx(
            finite_difference, rel=1e-4
        )


def test_errors():
    airplane = make_airplane()
    analysis = analyze(
        asb.VortexLatticeMethod, airplane, asb.OperatingPoint(velocity=20)
    )
    with pytest.raises(ValueError, match="airplane.wings"):
        analysis.get_spanwise_loads(airplane.wings[0].copy())
    with pytest.raises(ValueError, match="side"):
        analysis.get_spanwise_loads(0, side="port")
    with pytest.raises(IndexError):
        analysis.get_spanwise_loads(3)
