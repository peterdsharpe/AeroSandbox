"""
An airplane that is its own mirror image gives no side force, roll or yaw in symmetric flight, in every analysis and
library. In sideslip, roll and yaw, these are odd, and lift, drag and pitch even. A mirrored sign anywhere is silent
otherwise: it gives plausible numbers.

The tolerance is rounding. Each result is a sum over the strips or panels of the airplane, at most 28 with these coarse
meshes, and the two halves add theirs in other orders. Two such sums differ by at most about n eps times the sum of
the sizes of the terms (Higham, "Accuracy and Stability of Numerical Algorithms", 2002, section 4.2), and that is of the
order of the largest coefficient that is not zero. So results that are zero by symmetry must be below 32 eps times it.
An analysis that solves systems of equations (the vortex lattice for its vortex strengths, the lifting lines by Newton
steps, AeroBuildup for the coupling of its strips and its Trefftz wake) amplifies that rounding by the condition number
kappa of the system, as any backward-stable solve does (Higham, section 7.1): its tolerance is kappa times that, with
kappa the largest one of the matrices that it solves in NumPy (about 6 to 7 for the vortex methods, 71 for AeroBuildup).
A mirrored sign is of the order of one strip's part of a coefficient, about 1e-2 of it here.

`test_mirrored_airplane()` in `test_vortex_methods.py` and in `test_aero_buildup/test_basic.py` check the same parity, in
NumPy and to rel=1e-5, on an airplane and its mirror image. These tests add the other libraries, symmetric flight, the
cross derivatives, the rounding-level tolerance and the airplane drawn as halves.
"""

import functools

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

ROUNDING = 32 * onp.finfo(float).eps
LONGITUDINAL, LATERAL = ["CL", "CD", "Cm"], ["CY", "Cl", "Cn"]
ANALYSES = [
    asb.VortexLatticeMethod,
    asb.LiftingLine,
    asb.NonlinearLiftingLine,
    asb.AeroBuildup,
]

# Leading edge, chord and twist of each cross-section of the right half
MAIN_WING = [
    ([0, 0, 0], 1.0, 2.0),
    ([0.2, 1, 0.08], 0.9, 1.0),
    ([0.5, 2.5, 0.3], 0.5, -1.0),
]
TAILPLANE = [([3, 0, 0.2], 0.5, -2.0), ([3.2, 0.8, 0.2], 0.35, -2.0)]
FIN = [([3, 0, 0.2], 0.6, 0.0), ([3.3, 0, 1], 0.4, 0.0)]

# alpha [deg], beta [deg], p, q, r [rad/s]: a symmetric state, then each pair of opposite sideslips, rolls and yaws
STATES = onp.array([[3, 0, 0, 0.1, 0]] + [[3, 0, 0, 0.1, 0] + sign * onp.eye(5)[i] * step for i, step in [(1, 4), (2, 0.3), (4, 0.2)] for sign in (1, -1)])  # fmt: skip


def make_wing(rows, airfoil, symmetric=True, side=1, flap=None) -> asb.Wing:
    """A wing from `rows`, or its mirror image with `side=-1`, with a flap down on its first section."""
    xsecs = [
        asb.WingXSec(
            xyz_le=[x, side * y, z],
            chord=chord,
            twist_deg=twist,
            airfoil=asb.Airfoil(airfoil),
        )
        for (x, y, z), chord, twist in rows
    ]
    if flap is not None:
        xsecs[0].control_surfaces = [asb.ControlSurface(deflection_deg=flap)]
    return asb.Wing(symmetric=symmetric, xsecs=xsecs)


def make_airplane(as_halves=False) -> asb.Airplane:
    """
    A symmetric airplane with dihedral, twist, camber, a flap, a fin on y = 0 and a fuselage. Its wings are drawn with
    `symmetric=True`, or `as_halves`: each half as a wing of its own, the left one drawn from its root as well.
    """
    wings = []
    for rows, airfoil, flap in [
        (MAIN_WING, "naca2412", 5.0),
        (TAILPLANE, "naca0010", None),
    ]:
        if as_halves:
            wings += [make_wing(rows, airfoil, False, side, flap) for side in (1, -1)]
        else:
            wings.append(make_wing(rows, airfoil, flap=flap))
    wings.append(make_wing(FIN, "naca0010", symmetric=False))
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, z], radius=radius)
            for x, z, radius in [
                (-0.8, 0, 0),
                (0, 0, 0.2),
                (2, 0, 0.15),
                (3.4, 0.15, 0.03),
            ]
        ]
    )
    return asb.Airplane(
        wings=wings,
        fuselages=[fuselage],
        xyz_ref=[0.3, 0, 0],
        s_ref=4.0,
        c_ref=0.8,
        b_ref=5.0,
    )


def make_analysis(Analysis, airplane, states, velocity=20):
    """An analysis of the airplane at an array of states, the rows of `states`, with a coarse mesh."""
    op_point = asb.OperatingPoint(
        velocity=velocity,
        **{
            name: states[:, i]
            for i, name in enumerate(["alpha_deg", "beta_deg", "p", "q", "r"])
        },
    )
    options = {}
    if Analysis is not asb.AeroBuildup:
        options["spanwise_resolution"] = 2
    if Analysis is asb.VortexLatticeMethod:
        options["chordwise_resolution"] = 2
    if Analysis is asb.NonlinearLiftingLine:
        options["verbose"] = False
    return Analysis(airplane, op_point, **options)


def get_coefficients(Analysis, airplane):
    """
    A function of the states that gives the coefficients at each state, of shape (6, n), and their derivatives by alpha,
    beta, p, q and r at the first one, (6, 5), raveled into one vector.
    """

    def f(states):
        coefficients = LONGITUDINAL + LATERAL
        at_first = make_analysis(Analysis, airplane, states[:1])
        at_first = at_first.run_with_stability_derivatives()
        aero = make_analysis(Analysis, airplane, states[1:]).run()
        values = [np.concatenate([at_first[k], aero[k]]) for k in coefficients]
        derivatives = [
            at_first[k + variable] for k in coefficients for variable in "abpqr"
        ]
        return np.concatenate(
            [np.ravel(np.stack(values)), np.ravel(np.stack(derivatives))]
        )

    return f


def split(results) -> tuple[onp.ndarray, onp.ndarray]:
    """The coefficients at each state, (6, n), and their derivatives at the first one, (6, 5), from `get_coefficients()`."""
    n = 6 * len(STATES)
    return results[:n].reshape(6, -1), results[n:].reshape(6, 5)


@functools.cache
def get_condition(Analysis) -> float:
    """
    The largest condition number of the systems that `np.linalg.solve()` solves in `get_coefficients()` of an analysis, in
    NumPy: 1 if it solves none.
    """
    conditions = [1.0]
    solve = np.linalg.solve

    def solve_and_record(a, b):
        conditions.append(onp.max(onp.linalg.cond(np.get_value(a))))
        return solve(a, b)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(np.linalg, "solve", solve_and_record)
        get_coefficients(Analysis, make_airplane())(STATES)
    return float(max(conditions))


@pytest.mark.parametrize("Analysis", ANALYSES)
def test_symmetric_airplane(Analysis, in_library, request):
    rounding = ROUNDING * get_condition(Analysis)
    if request.node.callspec.params["in_library"] == "jax":
        # Compiled by XLA, mirror images of the same operations can round differently (as in its fused, vectorized
        # loops), and the smooth steps of the vortices' solid cores, steep in places, pass that on where the wake of a wing
        # reaches another: up to 2.1e-12 of the largest coefficient seen, in NonlinearLiftingLine (not without those cores)
        rounding = max(rounding, 1e-11)
    coefficients, derivatives = split(
        in_library(get_coefficients(Analysis, make_airplane()), STATES)
    )
    longitudinal, lateral = coefficients[:3], coefficients[3:]

    # In symmetric flight, there are no lateral loads, and no lateral derivatives by alpha and q, or longitudinal
    # derivatives by beta, p and r: such as Cla, Cna, CLb or Cmp.
    scale = onp.max(onp.abs(longitudinal[:, 0]))
    assert lateral[:, 0] == pytest.approx(0, abs=rounding * scale)
    cross = onp.concatenate(
        [derivatives[3:, [0, 3]].ravel(), derivatives[:3, [1, 2, 4]].ravel()]
    )
    assert cross == pytest.approx(0, abs=rounding * onp.max(onp.abs(derivatives)))

    # In opposite sideslips, rolls or yaws, the lateral loads are opposite, and the others the same
    for plus, minus in [(1, 2), (3, 4), (5, 6)]:
        scale = onp.max(onp.abs(longitudinal[:, plus]))
        assert onp.all(onp.abs(lateral[:, plus]) > 1e6 * rounding * scale)
        assert lateral[:, minus] == pytest.approx(
            -lateral[:, plus], rel=0, abs=rounding * scale
        )
        assert longitudinal[:, minus] == pytest.approx(
            longitudinal[:, plus], rel=0, abs=rounding * scale
        )


@pytest.mark.parametrize(
    "Analysis",
    [
        asb.VortexLatticeMethod,
        asb.LiftingLine,
        asb.NonlinearLiftingLine,
        pytest.param(
            asb.AeroBuildup,
            marks=pytest.mark.xfail(
                raises=AssertionError,
                strict=True,
                reason="The halves differ from the symmetric Wing by up to 1.5e-12 in CY (12,000 eps of the scale), 1.5e-13 "
                "in CD and Cm, and 6e-11 in the derivatives, also without the fuselage and the fin: a difference of the "
                "model, as one ulp of the geometry moves the results by at most 38 eps (test_basic.py checks the halves to "
                "1e-9)",
            ),
        ),
    ],
)
def test_airplane_drawn_as_halves(Analysis):
    """
    An airplane whose left halves are drawn as wings of their own has the results of the one with `symmetric=True`. In
    NumPy only: the halves differ from a symmetric wing in the geometry that the analyses build, which is the same in
    every library, and `test_symmetric_airplane()` covers each library's mirrored side.
    """
    (symmetric, symmetric_derivatives), (as_halves, derivatives) = [
        split(get_coefficients(Analysis, make_airplane(as_halves))(STATES))
        for as_halves in (False, True)
    ]
    scale = onp.max(onp.abs(symmetric[:3]))
    assert as_halves == pytest.approx(symmetric, rel=0, abs=ROUNDING * scale)
    assert derivatives == pytest.approx(
        symmetric_derivatives,
        rel=0,
        abs=ROUNDING * onp.max(onp.abs(symmetric_derivatives)),
    )


def test_stability_derivatives_of_a_batch_in_an_optimization():
    """
    `NonlinearLiftingLine` gives the stability derivatives of a batch of operating points also in an `Opti`: those of each
    point alone, in NumPy.
    """
    airplane, states = make_airplane(), STATES[1:3]
    expected = [
        make_analysis(asb.NonlinearLiftingLine, airplane, states[i : i + 1]).run_with_stability_derivatives()
        for i in range(len(states))
    ]
    opti = asb.Opti()
    analysis = make_analysis(asb.NonlinearLiftingLine, airplane, opti.parameter(states))
    aero = analysis.run_with_stability_derivatives()
    sol = opti.solve(verbose=False)
    keys = [k + variable for k in LONGITUDINAL + LATERAL for variable in "abpqr"]
    expected = onp.stack([onp.concatenate([e[key] for e in expected]) for key in keys])
    assert onp.stack([sol(aero[key]) for key in keys]) == pytest.approx(
        expected, rel=0, abs=1e-6 * onp.max(onp.abs(expected))
    )


@pytest.mark.parametrize("Analysis", ANALYSES)
def test_derivatives_by_the_speed(Analysis, in_library):
    """
    With `u=True`, the derivatives by u / V are V times those by the speed, at the same angles, atmosphere and rates
    [rad/s], in every library: here, central differences of `run()` in NumPy, in a sideslip, roll, pitch and yaw. With
    the other derivatives, as a batch of changes in PyTorch.
    """
    airplane, state, coefficients = make_airplane(), onp.array([[3.0, 4.0, 0.3, 0.1, 0.2]]), LONGITUDINAL + LATERAL

    def by_the_speed(velocity):
        aero = make_analysis(Analysis, airplane, state, velocity).run_with_stability_derivatives(p=False, r=False, u=True)
        return np.concatenate([aero[k + "u"] for k in coefficients])

    step = 1e-5
    at = [make_analysis(Analysis, airplane, state, 20.0 * (1 + sign * step)).run() for sign in (1, -1)]
    expected = onp.concatenate([(at[0][k] - at[1][k]) / (2 * step) for k in coefficients])
    assert in_library(by_the_speed, 20.0) == pytest.approx(expected, rel=0, abs=1e-6 * onp.max(onp.abs(expected)))


@pytest.mark.parametrize("Analysis", ANALYSES)
def test_secants_by_the_angles(Analysis, in_library):
    """
    With `alpha_step_deg` and `beta_step_deg`, the derivatives by the angles and the neutral points are secants over the
    angles +-step, in every library: here, from runs there in NumPy, in a sideslip, roll, pitch and yaw. The results say
    so; the derivatives by the rates stay local.
    """
    airplane, state, coefficients = make_airplane(), onp.array([[3.0, 4.0, 0.3, 0.1, 0.2]]), LONGITUDINAL + LATERAL
    keys = [k + angle for angle in "ab" for k in coefficients] + ["x_np", "x_np_lateral"]

    def secants(velocity):
        aero = make_analysis(Analysis, airplane, state, velocity).run_with_stability_derivatives(
            p=False, r=False, alpha_step_deg=2, beta_step_deg=3
        )
        return np.concatenate([aero[k] for k in keys])

    at = {}
    for i, step in ((0, 2.0), (1, 3.0)):
        for sign in (1, -1):
            moved = state.copy()
            moved[0, i] += sign * step
            at[i, sign] = make_analysis(Analysis, airplane, moved).run()
    expected = {k + angle: (at[i, 1][k] - at[i, -1][k]) / (2 * onp.radians(step))
                for angle, i, step in (("a", 0, 2.0), ("b", 1, 3.0)) for k in coefficients}  # fmt: skip
    expected["x_np"] = airplane.xyz_ref[0] - expected["Cma"] / expected["CLa"] * airplane.c_ref
    expected["x_np_lateral"] = airplane.xyz_ref[0] - expected["Cnb"] / expected["CYb"] * airplane.b_ref
    expected = onp.concatenate([expected[k] for k in keys])
    assert in_library(secants, 20.0) == pytest.approx(expected, rel=0, abs=1e-6 * onp.max(onp.abs(expected)))

    stepped, local = (make_analysis(Analysis, airplane, state).run_with_stability_derivatives(p=False, r=False, **steps)
                      for steps in (dict(alpha_step_deg=2, beta_step_deg=3), {}))  # fmt: skip
    assert (stepped["alpha_step_deg"], stepped["beta_step_deg"]) == (2, 3) and "alpha_step_deg" not in local
    for key in ("CL", "Cm", "CLq", "Cmq", "Cnq"):
        assert stepped[key] == pytest.approx(local[key], rel=1e-9, abs=1e-12), key
    with pytest.raises(ValueError, match="`beta=False` leaves them out"):
        make_analysis(Analysis, airplane, state).run_with_stability_derivatives(beta=False, beta_step_deg=2)
    # A step for each operating point, as `Trim.get_static_margin()` takes them: each as its own run with its step
    states, steps = onp.array([[3.0, 4.0, 0.3, 0.1, 0.2], [5.0, 1.0, 0.0, 0.0, 0.0]]), onp.array([2.0, 3.0])
    both = make_analysis(Analysis, airplane, states).run_with_stability_derivatives(p=False, r=False, alpha_step_deg=steps)
    assert both["alpha_step_deg"] is steps  # As given
    for k in range(2):
        each = make_analysis(Analysis, airplane, states[k : k + 1]).run_with_stability_derivatives(
            p=False, r=False, alpha_step_deg=steps[k]
        )
        for key in ("CLa", "Cma", "x_np", "Cnb", "Cmq"):
            assert both[key][k] == pytest.approx(each[key][0], rel=1e-6, abs=1e-9), (key, k)
    with pytest.raises(ValueError, match="doesn't broadcast to the batch"):
        make_analysis(Analysis, airplane, states).run_with_stability_derivatives(alpha_step_deg=onp.array([1.0, 2, 3]))
    with pytest.raises(ValueError, match="can't be mixed"):  # A step of 0 among others would divide by it
        make_analysis(Analysis, airplane, states).run_with_stability_derivatives(alpha_step_deg=onp.array([0.0, 2]))
