"""What `OptiSol` promises: values of anything that contains variables, and reports of violated constraints."""

import copy
import subprocess
import sys
import weakref
from collections import namedtuple
from dataclasses import dataclass
from typing import Any

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


@pytest.fixture(scope="module")
def solved():
    """A solution with a vector x, which is [0, 1, 2, 3], and a scalar y, which is 3."""
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.arange(1.0, 5.0))
    y = opti.variable(init_guess=2.0)
    opti.subject_to(x >= onp.arange(4))
    opti.minimize(np.sum(x**2) + (y - 3) ** 2)
    return opti.solve(verbose=False), x, y


def test_values(solved):
    sol, x, y = solved
    assert sol(x) == pytest.approx([0, 1, 2, 3], abs=1e-4)
    assert isinstance(sol(y), float) and sol(y) == pytest.approx(3)
    assert sol(np.sum(x) + y**2) == pytest.approx(15, abs=1e-3)
    assert sol.value(y) == sol(y)  # The older name
    assert sol.stats()["success"]


def test_values_in_a_structure_are_the_same_as_one_by_one(solved):
    sol, x, y = solved
    expressions = {
        "scalar": y,
        "vector": x,
        "row": x.T,
        "one element": x[0:1],
        "matrix": cas.reshape(cas.vertcat(x, 2 * x), 4, 2),
        "sparse": cas.diag(x),
        "matrix of unknowns": x[:, None] * onp.arange(3.0),
        "stacked matrices": np.stack([x[:, None] * onp.arange(3.0)] * 2),
        "vector with one element": 2 * x[:1],
        "zeros on the diagonal": np.diag(x),
        "empty": cas.MX(0, 1),
        "constant": cas.MX(5),
    }
    for name, value in sol(expressions).items():
        expected = sol._value_scalar(expressions[name])
        assert type(value) is type(expected), name
        assert np.shape(value) == np.shape(expected), name
        assert onp.array_equal(value, expected), name


def test_a_solved_airplane_needs_one_pass_through_the_model(solved, monkeypatch):
    sol, x, y = solved
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, i * y, 0],
                        chord=1 + x[i],
                        twist_deg=x[i] * y,
                        airfoil=asb.Airfoil("naca0012"),
                    )
                    for i in range(4)
                ]
            )
        ]
    )
    one_by_one = []
    evaluate = asb.OptiSol._value_scalar

    def count(self, expression):
        if np.is_symbolic(expression):
            one_by_one.append(expression)
        return evaluate(self, expression)

    monkeypatch.setattr(asb.OptiSol, "_value_scalar", count)
    solved_airplane = sol(airplane)

    # CasADi keeps every expression that it evaluates one by one, so all are evaluated together, before.
    assert not one_by_one
    for i, xsec in enumerate(solved_airplane.wings[0].xsecs):
        assert xsec.xyz_le == pytest.approx([0, i * sol(y), 0])
        assert xsec.chord == pytest.approx(1 + sol(x)[i])
        assert xsec.twist_deg == pytest.approx(sol(x)[i] * sol(y))


def test_each_value_belongs_to_its_expression(solved):
    """Also if an object holds what cannot be converted, such as a vector as a dictionary key."""
    sol, x, y = solved

    class Model:
        def __init__(self):
            self.scales = {x: 1000}
            self.mass = 100 * y

    result = sol({"model": Model(), "speed": 20 * y, "mass": 100 * y})
    assert result["speed"] == pytest.approx(20 * sol(y))
    assert result["mass"] == pytest.approx(100 * sol(y))


def test_a_subclass_can_intercept_each_expression(solved):
    sol, x, y = solved

    class Rounded(asb.OptiSol):
        def _value_scalar(self, x):
            return np.round(super()._value_scalar(x))

    rounded = Rounded(sol.opti, sol.values)
    assert rounded([1.2 * y, 1.3 * y]) == [
        np.round(1.2 * sol(y)),
        np.round(1.3 * sol(y)),
    ]


def test_optisol_value_of_arrays_that_are_not_numbers():
    """CasADi kills Python (segmentation fault) if you give it an array of strings, so this runs in a subprocess."""
    code = """
import aerosandbox as asb, numpy as np
opti = asb.Opti()
x = opti.variable(init_guess=1)
opti.minimize((x - 3) ** 2)
sol = opti.solve(verbose=False)
for array in [np.array(["a", "b"]), np.array([b"a"]), np.array([1 + 2j]), np.array(["2020-01-01"], dtype="M8[D]")]:
    result = sol({"x": x, "array": array})
    assert abs(result["x"] - 3) < 1e-6
    assert result["array"].dtype == array.dtype and np.all(result["array"] == array)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_values_of_integers_and_masks(solved):
    sol, _, _ = solved
    data = np.arange(3.0)
    assert np.all(data[sol(np.array([2, 0]))] == [2, 0])
    assert np.all(data[sol(np.array([True, False, True]))] == [0, 2])

    # Arrays with a single float stay arrays.
    assert sol(np.array([3.0])).shape == (1,)


def test_values_of_containers(solved):
    """Many of these used to come back as another type, or with the symbolic variable still inside."""

    @dataclass(frozen=True)
    class Frozen:
        value: object

    Pair = namedtuple("Pair", "a b")

    sol, _, y = solved
    assert sol({"a": [y, 1], 2: (y, "text", None)}) == {
        "a": [pytest.approx(3), 1],
        2: (pytest.approx(3), "text", None),
    }
    for container in ({y}, frozenset([y])):
        result = sol(container)
        assert type(result) is type(container)
        assert list(result) == [pytest.approx(3)]
    assert sol(Frozen(y)).value == pytest.approx(3)
    assert sol(np.array([y, None], dtype=object))[0] == pytest.approx(3)
    assert sol(Pair(a=y, b=1)).a == pytest.approx(3)


def test_values_of_objects_that_cannot_be_converted(solved):
    """They stay as they are. A warning is optional, and used to be lost inside of containers."""

    class Unconvertible:
        __slots__ = ()  # No __dict__, and not convertible by CasADi

    sol, _, _ = solved
    x = Unconvertible()
    assert sol([x])[0] is x
    with pytest.warns(UserWarning, match="could not convert"):
        sol.value([x], warn_on_unknown_types=True)


def test_value_of_objects_that_refer_to_each_other(solved):
    class Node:
        child: Any
        parent: Any
        x: Any

    sol, _, x = solved
    parent, child = Node(), Node()
    parent.child, child.parent = child, parent
    child.x = x

    result = sol(parent)  # Used to recurse until it crashed.
    assert result.child.x == pytest.approx(3)
    assert result.child.parent is result


def test_value_of_temporary_objects(solved):
    """Objects that exist only during the conversion must not be confused with others that get the same address."""

    class Node:
        def __init__(self, value):
            self.value = value

    class LazyDict(dict):
        def items(self):
            return ((i, Node(Node(i * x))) for i in range(50))

    sol, _, x = solved
    assert [node.value.value for node in sol(LazyDict()).values()] == pytest.approx(
        [3 * i for i in range(50)]
    )


def test_value_leaves_iterators_alone(solved, tmp_path):
    class Log:
        x: Any
        file: Any

    sol, _, x = solved
    (tmp_path / "log.txt").write_text("line 1")
    log = Log()
    log.x = x
    with open(tmp_path / "log.txt") as log.file:
        assert sol(log).file is log.file
        assert log.file.read() == "line 1"


def test_copies_of_a_solution(solved):
    sol, x, *_ = solved
    for copied in (copy.copy(sol), copy.deepcopy({"sol": sol})["sol"]):
        assert copied(x) == pytest.approx(sol(x))


def test_optisol_is_freed_after_use():
    """
    Reading values must not keep a solution in memory. For a vortex-lattice problem, each one took 18 MB until Python's
    garbage collector ran, so a loop over solutions could take gigabytes.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.minimize(x**2)
    solutions = [opti.solve(verbose=False) for _ in range(2)]
    solutions[0]({"x": [x, asb.OperatingPoint(velocity=x)]})
    with pytest.warns(DeprecationWarning):
        asb.OperatingPoint(velocity=x).substitute_solution(solutions[1])
    references = [weakref.ref(sol) for sol in solutions]
    del solutions
    assert [reference() for reference in references] == [None, None]


def test_show_infeasibilities(capsys):
    """This used to raise an error for problems with a single scalar constraint."""

    def get_output(*constraints):
        """The violations at x = 0"""
        opti = asb.Opti()
        x = opti.variable(init_guess=0)
        opti.minimize(x)
        for constraint in constraints:
            opti.subject_to(constraint(opti, x))
        with pytest.warns(UserWarning, match="failed"):
            sol = opti.solve(
                verbose=False, max_iter=0, behavior_on_failure="return_last"
            )
        sol.show_infeasibilities()
        return capsys.readouterr().out

    output = get_output(lambda opti, x: x >= 3)
    assert "(violation: 3.0)" in output
    assert "opti.subject_to(constraint(opti, x))" in output  # Where it is in the code

    output = get_output(
        lambda opti, x: x <= -2,
        lambda opti, x: x == 7,
        lambda opti, x: opti.bounded(4, x, 9),
        lambda opti, x: x <= 1,
        lambda opti, x: x <= -1e-4,
    )
    violations = [line for line in output.splitlines() if "violation" in line]
    assert [line.split("violation: ")[1] for line in violations] == [
        "2.0)",
        "7.0)",
        "4.0)",
    ]

    # In the units of the constraint as written, or of the variable: not divided by the `scale` that the solver sees
    for log_transform in (False, True):
        opti = asb.Opti()
        x = opti.variable(
            init_guess=1, scale=10, lower_bound=5e3, log_transform=log_transform
        )
        opti.subject_to(x >= 2e3, scale=1e3)
        opti.minimize(x)
        with pytest.warns(UserWarning, match="failed"):
            sol = opti.solve(
                verbose=False, max_iter=0, behavior_on_failure="return_last"
            )
        sol.show_infeasibilities()
        lines = capsys.readouterr().out.splitlines()
        violations = [line.split(" (")[0] for line in lines if "violation" in line]
        assert [float(v.split(" < ")[0]) for v in violations] == pytest.approx(
            [5e3, 2e3]
        )
        assert [float(v.split(" < ")[1]) for v in violations] == pytest.approx([1, 1])


def test_violation():
    """The largest violation, in the units of the constraint as written, and which constraint and element it is."""
    opti = asb.Opti()
    x = opti.variable(init_guess=[0.0, 0.0, 0.0])
    opti.subject_to(x >= [1, 2, 3], name="steps")  # Violated by 3 at element 2
    opti.subject_to(1e3 * x[0] >= 10, scale=1e3)  # Violated by 10 in its units, but by 0.01 for the solver
    opti.minimize(np.sum(x**2))
    with pytest.warns(UserWarning, match="failed"):
        sol = opti.solve(verbose=False, max_iter=0, behavior_on_failure="return_last")
    violation = sol.violation
    assert violation["value"] == pytest.approx(3)
    assert (violation["constraint"], violation["element"]) == ("steps", 2)
    assert violation["location"].startswith("test_opti_sol.py:")
    assert "steps" in str(violation) and "element 2 of 3" in str(violation)

    opti.subject_to(x[1] <= -1000, scale=1e2)
    with pytest.warns(UserWarning, match="failed"):
        sol = opti.solve(verbose=False, max_iter=0, behavior_on_failure="return_last")
    assert (sol.violation["value"], sol.violation["scaled"]) == pytest.approx((1000, 10))
    assert sol.violation["element"] is None  # A scalar constraint

    opti = asb.Opti()
    x = opti.variable(init_guess=-1.0)
    opti.subject_to(np.sqrt(x) >= 0)  # NaN at the start: the largest violation
    opti.subject_to(x >= 5)
    opti.minimize(x)
    assert np.isnan(opti.initial().violation["value"])
    assert opti.initial().violation["constraint"] == "np.sqrt(x) >= 0"
    opti = asb.Opti()
    x = opti.variable(init_guess=10.0)
    opti.subject_to(x >= 5)
    assert opti.initial().violation == {"value": 0, "scaled": 0, "constraint": None, "location": None, "element": None}


V0 = 10.0  # The design speed of the glider of the next tests [m/s]
CHECKED = V0 * onp.linspace(0.9, 2.0, 50)


def make_glider(held_at: onp.ndarray, **require: Any) -> tuple[asb.Opti, Any]:
    """
    A Feather-like glider whose static margin is held at some speeds, and checked over its whole envelope. The neutral
    point moves aft with the tail volume, by a factor that changes with speed (as the twist of a wing under load and
    the tail's Reynolds number make it), least at 1.2 V0: between the speeds 0.9, 1.4 and 2.0 V0.
    """
    opti = asb.Opti()
    tail_volume = opti.variable(init_guess=1.0, lower_bound=0)
    span = opti.variable(init_guess=2.0, scale=10, upper_bound=3)
    chord = opti.variable(init_guess=0.3)
    opti.subject_to(chord >= 0.2, name="chord_min", scale=0.01)
    opti.subject_to(span <= 10)  # Loose
    opti.minimize(tail_volume - 0.1 * span + chord)

    def static_margin(op: asb.OperatingPoint):
        return tail_volume * (1 + (op.velocity / V0 - 1.2) ** 2) - 0.5

    opti.require(
        "static margin",
        lambda op: static_margin(op) >= 0.05,
        at=asb.OperatingPoint(velocity=held_at),
        check_over=asb.OperatingPoint(velocity=CHECKED),
        **require,
    )
    return opti, tail_volume


def test_requirements_catch_a_static_margin_missed_between_the_speeds_held():
    """The margin held at 3 speeds, missed between them: the report says where, by how much, and its multiplier."""
    opti, tail_volume = make_glider(V0 * onp.array([0.9, 1.4, 2.0]))
    sol = opti.solve(verbose=False)
    assert sol(tail_volume) == pytest.approx(0.55 / 1.04)  # Binding at 1.4 V0
    margins = sol(tail_volume) * (1 + (CHECKED / V0 - 1.2) ** 2) - 0.55
    worst = int(onp.argmin(margins))

    report = sol.requirements()
    requirement, *binding = report.rows
    assert requirement["name"] == "static margin" and requirement["kind"] == "requirement"
    assert not requirement["met"] and report.missed == ["static margin"]
    assert requirement["margin"] == pytest.approx(margins[worst]) and margins[worst] < -0.02
    assert requirement["worst_index"] == worst
    assert requirement["worst_point"] == {"velocity": pytest.approx(CHECKED[worst])}
    # d(objective) / d(limit), per unit of static margin: only 1.4 V0 binds, and there tail_volume = limit / 1.04
    assert requirement["multiplier"] == pytest.approx([0, 1 / 1.04, 0], abs=1e-7)
    assert requirement["location"].startswith("test_opti_sol.py:")

    # The binding constraint and the bound hit, each in its own units (no `scale`), and nothing loose
    assert [(row["name"], row["kind"], row["met"]) for row in binding] == [
        ("span (upper bound)", "bound", True),
        ("chord_min", "constraint", True),
    ]
    assert [row["multiplier"] for row in binding] == pytest.approx([0.1, 1])
    assert [row["margin"] for row in binding] == pytest.approx([0, 0], abs=1e-7)

    text = repr(report)
    assert "Requirements: 1 of 1 missed" in text and "MISSED" in text
    assert f"velocity={CHECKED[worst]:.4g}" in text and "span (upper bound)" in text

    # The same in the units of the requirement, also if the solver sees it in others
    for again in (
        opti.solve(verbose=False, auto_scale=True),
        make_glider(V0 * onp.array([0.9, 1.4, 2.0]), scale=1e-2)[0].solve(verbose=False),
    ):
        report_again = again.requirements()
        assert report_again["multiplier"][0] == pytest.approx([0, 1 / 1.04, 0], abs=1e-6)
        assert report_again["margin"][0] == pytest.approx(margins[worst], rel=1e-6)
        assert report_again["multiplier"][1:] == pytest.approx([0.1, 1], rel=1e-6)

    # Held over the whole envelope, it is met everywhere, and binds at the speed nearest to 1.2 V0
    sol = make_glider(CHECKED)[0].solve(verbose=False)
    requirement = sol.requirements().rows[0]
    assert requirement["met"] and requirement["margin"] == pytest.approx(0, abs=1e-7)
    assert requirement["worst_index"] == worst
    assert sol.requirements().missed == []


def test_requirements_of_several_comparisons_and_of_dictionaries():
    """A function may return several comparisons, of points in a dictionary, or take none; the table goes to pandas."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    y = opti.variable(init_guess=1.0)
    opti.minimize((x - 2) ** 2 + y**2)
    held = {"V": onp.array([1.0, 3.0]), "n": 1.0}
    checked = {"V": onp.linspace(1, 3, 21), "n": 1.0}
    opti.require("envelope", lambda p: [x * p["V"] <= 2 * p["n"], y >= p["V"] - 2], at=held, check_over=checked)
    opti.require("y", lambda: y <= 5)
    sol = opti.solve(verbose=False)
    assert sol(x) == pytest.approx(2 / 3) and sol(y) == pytest.approx(1)

    report = sol.requirements()
    assert report["name"] == ["envelope[0]", "envelope[1]", "y"]
    assert report["met"] == [True, True, True]
    assert report["margin"] == pytest.approx([0, 0, 4], abs=1e-7)
    assert report["worst_point"][:2] == [{"V": 3}, {"V": 3}]  # Only the inputs that differ from point to point
    assert report["worst_index"] == [20, 20, None]
    # d(objective) / d(limit) at V = 3: x = limit / 3, so -2 (x - 2) / 3 = 8/9; and y = limit, so 2 y = 2
    assert report["multiplier"][0] == pytest.approx([0, 8 / 9], abs=1e-7)
    assert report["multiplier"][1] == pytest.approx([0, 2], abs=1e-7)
    assert report["multiplier"][2] == pytest.approx(0, abs=1e-7)

    pd = pytest.importorskip("pandas")
    table = report.to_pandas()
    assert isinstance(table, pd.DataFrame) and list(table["name"]) == report["name"]

    with pytest.raises(TypeError, match="comparison"):
        opti.require("not a comparison", lambda: x + 1)

    # Points that hold arrays of other shapes, such as an airplane's coordinates, still give the worst point
    airplane = asb.Airplane(wings=[asb.Wing(xsecs=[asb.WingXSec([0, 0, 0], 1.0), asb.WingXSec([0, 1, 0], 1.0)])])
    over = {"V": onp.linspace(1, 3, 5), "c": onp.array([1.0, 2.0, 3.0]), "airplane": airplane}
    opti.require("with an airplane", lambda p: x * p["V"] <= 2, at={"V": 3.0}, check_over=over)
    row = opti.solve(verbose=False).requirements().rows[-1]
    assert row["name"] == "with an airplane" and row["worst_point"] == {"V": 3} and row["worst_index"] == 4


def test_requirements_add_nothing_to_the_problem_at_the_points_checked():
    """If `f(check_over)` would add unknowns, as a `Trim` of the design does, nothing joins the problem."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    opti.minimize(x**2)

    def f(points):
        unknown = opti.variable(init_guess=onp.zeros_like(points))  # As an implicit analysis makes
        return [unknown == x * points, unknown >= 1]

    with pytest.raises(ValueError, match="adds variables or constraints"):
        opti.require("implicit", f, at=onp.array([1.0, 2.0]), check_over=onp.linspace(1, 2, 5))
    assert (opti.nx, opti.ng) == (1, 0)
    with pytest.raises(ValueError, match="broadcast"):
        opti.require("scale", lambda v: x * v >= 1, at=onp.ones(2), check_over=onp.ones(5), scale=onp.ones(2))
    opti.require("implicit", f, at=onp.array([1.0, 2.0]))  # Held at `at` only, it works
    sol = opti.solve(verbose=False)
    assert sol(x) == pytest.approx(1) and sol.requirements()["met"] == [True, True]

    # The tolerance is that of the solve that made the point, not of a later one
    loose = opti.solve(verbose=False, options={"ipopt.constr_viol_tol": 1e-2})
    opti.solve(verbose=False)
    assert loose.requirements().tolerance == 1e-2
