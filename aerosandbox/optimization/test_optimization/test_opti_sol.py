"""What `OptiSol` promises: values of anything that contains variables, and reports of violated constraints."""

import copy
import functools
import inspect
import re
import subprocess
import sys
import traceback
import types
import warnings
import weakref
from collections import namedtuple
from dataclasses import dataclass
from typing import Any

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.common import _Results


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
    assert sol.success


def test_outcome_of_a_solve_as_attributes():
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.maximize(3 - (x - 2) ** 4)
    sol = opti.solve(verbose=False)
    stats = sol.stats()  # Still with all keys
    assert (sol.success, sol.iterations) == (stats["success"], stats["iter_count"])
    assert sol.success is True and type(sol.iterations) is int
    assert (sol.status, stats["return_status"]) == ("converged", "Solve_Succeeded")  # In words of its own, and IPOPT's
    assert sol.objective == pytest.approx(3) and sol.objective == sol(3 - (x - 2) ** 4)  # As given to maximize()
    opti.set_initial(x, 1)
    with pytest.warns(UserWarning, match='Optimization failed.*Maximum_Iterations_Exceeded; `opti.status`: "iteration_limit"') as record:
        failed = opti.solve(max_iter=1, on_failure="last", verbose=False)
    assert record[0].filename == __file__  # At the user's line
    assert (failed.success, failed.status, failed.iterations) == (False, "iteration_limit", 1)
    with pytest.raises(TypeError, match=re.escape("Opti.show_infeasibilities(): give `tol` by name")):
        opti.show_infeasibilities(1e-3)  # ty: ignore[too-many-positional-arguments]
    assert failed.objective == pytest.approx(failed(3 - (x - 2) ** 4))  # Also where the solve stopped
    with pytest.raises(RuntimeError, match="did not run yet"):
        opti.initial().success

    # Before a solve, an `AttributeError` too: `hasattr()` and `inspect.getmembers()` raised a `RuntimeError`
    unsolved = asb.Opti()
    unsolved.minimize(unsolved.variable(init_guess=1) ** 2)
    for point in (unsolved, unsolved.initial()):
        assert not any(hasattr(point, name) for name in ("status", "success", "iterations"))
        with pytest.raises(RuntimeError, match="There are no statistics, since the solver did not run yet") as error:
            point.status
        assert "Did you mean" not in "".join(traceback.format_exception_only(error.value))  # (Python added one)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Nor do the names that will go warn, such as `debug`
        names = dict(inspect.getmembers(unsolved))
    assert "objective" in names and "debug" not in names and "save_solution" not in names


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

    rounded = Rounded(sol.opti, _values=sol._values)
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
    # The results of an analysis stay results, whose keys of version 4 raise the error that names the new ones, also those
    # of a sweep (they became plain dictionaries, where `"CDi" in results` was False)
    opti = asb.Opti()
    p, z = opti.parameter(1.0), opti.variable(init_guess=0)
    opti.minimize((z - p) ** 2)
    sweep = opti.solve_sweep({p: onp.array([1.0, 2.0])}, verbose=False)
    for results, CL in ((sol(_Results({"CL": y})), 3), (sweep(_Results({"CL": z})), [1, 2])):
        assert type(results) is _Results and results["CL"] == pytest.approx(CL)
        with pytest.raises(KeyError, match="'CDi' is now 'CD_induced'"):
            "CDi" in results

    # The arguments of a `functools.partial`, as of `analysis=functools.partial(asb.AeroBuildup, xtr_lower=x)`, also
    # nested; the partial itself stays as it is
    analysis = functools.partial(dict, y, scale=y, steps=[functools.partial(max, 2 * y)])
    solved = sol(types.SimpleNamespace(analysis=analysis)).analysis
    assert type(solved) is functools.partial and solved.func is dict
    assert solved.args == pytest.approx((3,)) and solved.keywords["scale"] == pytest.approx(3)
    assert solved.keywords["steps"][0].args == pytest.approx((6,))
    assert analysis.keywords["scale"] is y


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
                verbose=False, max_iter=0, on_failure="last"
            )
        sol.show_infeasibilities()
        return capsys.readouterr().out

    output = get_output(lambda opti, x: x >= 3)
    assert "(violation: 3)" in output
    assert "`constraint(opti, x)` (test_opti_sol.py:" in output  # Its code, and where it is

    # One line per constraint, the worst first
    output = get_output(
        lambda opti, x: x <= -2,
        lambda opti, x: x == 7,
        lambda opti, x: opti.bounded(4, x, 9),
        lambda opti, x: x <= 1,
        lambda opti, x: x <= -1e-4,
    )
    violations = [line for line in output.splitlines() if "violation" in line]
    assert [line.split(": ", 1)[1] for line in violations] == [
        "7 == 0 (violation: 7)",
        "4 < 0 < 9 (violation: 4)",
        "0 < -2 (violation: 2)",
    ]

    # In the units of the constraint as written, or of the variable: not divided by the `scale` that the solver sees
    for log_transform in (False, True):
        opti = asb.Opti()
        x = opti.variable(
            init_guess=1, scale=10, lower=5e3, log_transform=log_transform
        )
        opti.subject_to(x >= 2e3, scale=1e3)
        opti.minimize(x)
        with pytest.warns(UserWarning, match="failed"):
            sol = opti.solve(
                verbose=False, max_iter=0, on_failure="last"
            )
        sol.show_infeasibilities()
        lines = capsys.readouterr().out.splitlines()
        violations = [line.split(": ", 1)[1].split(" (")[0] for line in lines if "violation" in line]
        # The worst first, in the solver's units: the bound by about 5e3 / 10 (or log(5e3) / 10), the constraint 2e3 / 1e3
        expected = [2e3, 5e3] if log_transform else [5e3, 2e3]
        assert [float(v.split(" < ")[0]) for v in violations] == pytest.approx(expected)
        assert [float(v.split(" < ")[1]) for v in violations] == pytest.approx([1, 1])


def test_infeasibilities(capsys):
    """
    A report that prints as `show_infeasibilities()`, with each element's margin: of the problem's constraints, with their
    scales, or of comparisons asked for, also those that the problem leaves out, named by a dictionary's keys.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.array([0.0, 5.0]), lower=-10)
    limit = x <= 2
    opti.subject_to(limit, scale=10)
    opti.minimize(np.sum(x))
    start = opti.initial()
    report = start.infeasibilities()
    start.show_infeasibilities()
    assert repr(report) + "\n" == capsys.readouterr().out  # As printed
    bound, row = report["constraints"]
    assert bound["margin"] == pytest.approx([10, 15]) and bound["violation"] == pytest.approx([0, 0])
    assert row.keys() == {"constraint", "location", "element", "margin", "violation", "scaled"} and row["constraint"] == "limit"
    assert row["margin"] == pytest.approx([2, -3]) and row["violation"] == pytest.approx([0, 3])
    assert row["scaled"] == pytest.approx([0, 0.3]) and row["element"] == 1 and report["tolerance"] == 1e-3
    # Comparisons asked for, in one evaluation: that of the problem as it has it, another by its key
    asked = start.infeasibilities({"limit": limit, "spare": x[0] >= x[1] - 1}, tol=10)
    assert [r["constraint"] for r in asked["constraints"]] == ["limit", "spare"]
    assert asked["constraints"][0]["scaled"] == pytest.approx([0, 0.3]) and asked["constraints"][1]["margin"] == pytest.approx(-4)
    assert repr(asked) == "No constraint is violated by more than 10."
    # Those of a list or tuple that the problem leaves out, by their place
    listed = start.infeasibilities((x[1] == 1, x[0] >= 1))["constraints"]
    assert [r["constraint"] for r in listed] == ["of[0]", "of[1]"] and listed[0]["margin"] == pytest.approx(-4)  # Minus the distance
    line = sys._getframe().f_lineno
    assert listed[0]["location"] == f"test_opti_sol.py:{line - 2}"
    # The same of `opti` after a failed solve, at its last point
    with pytest.warns(UserWarning, match="failed"):
        failed = opti.solve(verbose=False, max_iter=0, on_failure="last")
    (of_opti,) = opti.infeasibilities([x[0] >= 1])["constraints"]
    assert of_opti["location"] == f"test_opti_sol.py:{sys._getframe().f_lineno - 1}"
    assert of_opti["margin"] == pytest.approx(failed.infeasibilities([x[0] >= 1])["constraints"][0]["margin"])
    assert opti.best_iteration is failed.best_iteration is None
    with pytest.raises(TypeError, match="takes comparisons"):
        start.infeasibilities(x)


def test_violation():
    """The largest violation, in the units of the constraint as written, and which constraint and element it is."""
    opti = asb.Opti()
    x = opti.variable(init_guess=[0.0, 0.0, 0.0])
    opti.subject_to(x >= [1, 2, 3], name="steps")  # Violated by 3 at element 2
    opti.subject_to(1e3 * x[0] >= 10, scale=1e3)  # Violated by 10 in its units, but by 0.01 for the solver
    opti.minimize(np.sum(x**2))
    with pytest.warns(UserWarning, match="failed"):
        sol = opti.solve(verbose=False, max_iter=0, on_failure="last")
    violation = sol.violation
    assert violation["value"] == pytest.approx(3)
    assert (violation["constraint"], violation["element"]) == ("steps", 2)
    assert violation["location"].startswith("test_opti_sol.py:")
    assert "steps" in str(violation) and "element 2 of 3" in str(violation)

    opti.subject_to(x[1] <= -1000, scale=1e2)
    with pytest.warns(UserWarning, match="failed"):
        sol = opti.solve(verbose=False, max_iter=0, on_failure="last")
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
    tail_volume = opti.variable(init_guess=1.0, lower=0)
    span = opti.variable(init_guess=2.0, scale=10, upper=3)
    chord = opti.variable(init_guess=0.3)
    opti.subject_to(chord >= 0.2, name="chord_min", scale=0.01)
    opti.subject_to(span <= 10)  # Loose
    opti.minimize(tail_volume - 0.1 * span + chord)

    def static_margin(op: asb.OperatingPoint):
        return tail_volume * (1 + (op.velocity / V0 - 1.2) ** 2) - 0.5

    opti.require(
        "static margin",
        static_margin,
        lower=0.05,
        at=asb.OperatingPoint(velocity=held_at),
        check_over=asb.OperatingPoint(velocity=CHECKED),
        **require,
    )
    return opti, tail_volume


def test_requirements_catch_a_static_margin_missed_between_the_speeds_held():
    """The margin held at 3 speeds, missed between them: the report says where, by how much, and its multiplier."""
    opti, tail_volume = make_glider(V0 * onp.array([0.9, 1.4, 2.0]))
    assert (opti.nx, opti.ng) == (3, 7)  # The 50 speeds checked add nothing: 3 for the requirement, 4 others
    with pytest.warns(UserWarning) as record:  # Said unasked, once, with the worst point and the cure
        sol = opti.solve(verbose=False)
    assert sol(tail_volume) == pytest.approx(0.55 / 1.04)  # Binding at 1.4 V0
    margins = sol(tail_volume) * (1 + (CHECKED / V0 - 1.2) ** 2) - 0.55
    worst = int(onp.argmin(margins))
    said = [str(w.message) for w in record if "check_over" in str(w.message)]
    assert said == [
        f"The requirement 'static margin' (worst at velocity={CHECKED[worst]:.4g}, by {-margins[worst]:.3g}) is missed at "
        "points of `check_over`, between those where the solve holds it. Hold it there too: add such points to `at`, or "
        "hold it at every point checked (`at=check_over`). `print(sol.requirements())` shows each requirement."
    ]
    assert sol._checked  # Kept: the report runs nothing again

    report = sol.requirements()
    requirement, *binding = report.rows
    assert requirement["name"] == "static margin" and requirement["kind"] == "requirement"
    assert not requirement["met"] and report.missed == ["static margin"]
    assert requirement["margin"] == pytest.approx(margins[worst]) and margins[worst] < -0.02
    assert requirement["worst_index"] == worst and requirement["reason"] is None
    assert requirement["worst_point"] == {"velocity": pytest.approx(CHECKED[worst])}
    # d(objective) / d(lower), per unit of static margin: only 1.4 V0 binds, and there tail_volume = lower / 1.04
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

    # Held over the whole envelope, it is met everywhere, and binds at the speed nearest to 1.2 V0; nothing is said
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol = make_glider(CHECKED)[0].solve(verbose=False)
    requirement = sol.requirements().rows[0]
    assert requirement["met"] and requirement["margin"] == pytest.approx(0, abs=1e-7)
    assert requirement["worst_index"] == worst
    assert sol.requirements().missed == []


def test_requirements_missed_are_said_once_for_a_sweep_and_for_the_optima_of_a_multistart():
    """A sweep says it once, for all runs, with the worst; a multistart for the optima that it keeps; a failed solve never."""
    opti, tail_volume = make_glider(V0 * onp.array([0.9, 1.4, 2.0]))
    chord = opti.parameter(0.2)
    opti.subject_to(tail_volume >= chord)  # Loose
    with pytest.warns(UserWarning) as record:
        opti.solve_sweep({chord: onp.array([0.1, 0.2, 0.3])}, verbose=False)
    said = [str(w.message) for w in record if "check_over" in str(w.message)]
    assert len(said) == 1 and "worst in run " in said[0] and "missed in 3 of 3 runs" in said[0]
    with pytest.warns(UserWarning) as record:
        opti.solve_multistart(n_starts=3, verbose=False)
    said = [str(w.message) for w in record if "check_over" in str(w.message)]
    assert len(said) == 1 and "worst in optimum 0, " in said[0]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", ".*check_over")
        warnings.filterwarnings("ignore", "Optimization failed")
        assert not opti.solve(verbose=False, max_iter=1, on_failure="last").success


def test_requirements_of_a_sweep_are_checked_once_each_and_a_check_that_fails_silences_no_other(monkeypatch):
    """
    Each run of a sweep is checked once, at its end, and its report runs nothing again; a run whose check raises is
    said, and the misses of the other runs still are.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    k = opti.parameter(1.0)
    opti.minimize((x - k) ** 2)

    def speed(V):  # With numbers where x > 2.5, it gives other values than the solve at `at`: that check raises
        return x * V * (2.0 if not np.is_symbolic(x) and x > 2.5 else 1.0)

    opti.require("speed", speed, upper=3, at=onp.array([1.0]), check_over=onp.linspace(1, 2, 5), why="flutter", source="judged")
    checks = []
    run_with_numbers = asb.OptiSol._run_with_numbers
    monkeypatch.setattr(asb.OptiSol, "_run_with_numbers", lambda *args: checks.append(1) or run_with_numbers(*args))
    with pytest.warns(UserWarning) as record:
        sols = opti.solve_sweep({k: onp.array([1.0, 2.0, 3.0])}, verbose=False)
    said = [str(w.message) for w in record if "check" in str(w.message)]
    assert len(said) == 2
    assert said[0].startswith(
        "The requirement 'speed' (judged: flutter) could not be checked after the solve run 3 (1 of 3 runs): ValueError"
    )
    assert "'speed' (judged: flutter; worst in run 2, at V=2, by 1; missed in 1 of 3 runs)" in said[1]  # With its reason
    assert len(checks) == 3
    for sol in sols[:2]:
        sol.requirements()
    assert len(checks) == 3

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    opti.minimize((x - 2) ** 2)

    def boom(V):  # Raises with numbers, at `at` too: there, where the solve holds it, the check can't tell
        if not np.is_symbolic(x):
            raise RuntimeError("boom")
        return x * V

    opti.require("boom", boom, upper=5, at=onp.array([1.0]), check_over=onp.linspace(1, 2, 3), why="w", source="wish")
    with pytest.warns(UserWarning, match=r"'boom' can't be judged at the solution: at `at`, where the solve holds it, its "
                      r"function fails with the solution's numbers \(RuntimeError: boom\)"):  # fmt: skip
        sol = opti.solve(verbose=False)
    assert "NOT KNOWN" in repr(sol.requirements())


def test_requirements_with_any_bounds_and_points():
    """Bounds below, above, on both sides or equal; points in a dictionary, with an airplane, or none; to pandas."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    y = opti.variable(init_guess=1.0)
    opti.minimize((x - 2) ** 2 + y**2)
    airplane = asb.Airplane(wings=[asb.Wing(xsecs=[asb.WingXSec([0, 0, 0], 1.0), asb.WingXSec([0, 1, 0], 1.0)])])
    held = {"V": onp.array([1.0, 3.0]), "airplane": airplane}
    # Arrays of other shapes among the points, such as the airplane's coordinates, are no inputs of a point
    checked = {"V": onp.linspace(1, 3, 21), "c": onp.array([1.0, 2.0, 3.0]), "airplane": airplane}
    opti.require("speed", lambda p: x * p["V"] * p["airplane"].wings[0].span(), upper=2, at=held, check_over=checked)
    opti.require("climb", lambda p: y - p["V"], lower=-2, at=held, check_over=checked)
    opti.require("y", lambda: y, upper=5)
    opti.require("band", lambda: x, lower=0, upper=1)
    sol = opti.solve(verbose=False)
    assert sol(x) == pytest.approx(2 / 3) and sol(y) == pytest.approx(1)

    report = sol.requirements()
    assert report["name"] == ["speed", "climb", "y", "band"]
    assert report["met"] == [True, True, True, True]
    assert report["margin"] == pytest.approx([0, 0, 4, 1 / 3], abs=1e-7)
    assert report["worst_point"][:2] == [{"V": 3}, {"V": 3}]  # Only the inputs that differ from point to point
    assert report["worst_index"] == [20, 20, None, None]
    # d(objective) / d(bound) at V = 3: x = upper / 3, so -2 (x - 2) / 3 = 8/9; and y = lower + 3, so 2 y = 2
    assert report["multiplier"][0] == pytest.approx([0, 8 / 9], abs=1e-7)
    assert report["multiplier"][1] == pytest.approx([0, 2], abs=1e-7)
    assert report["multiplier"][2:] == pytest.approx([0, 0], abs=1e-7)

    pd = pytest.importorskip("pandas")
    table = report.to_pandas()
    assert isinstance(table, pd.DataFrame) and list(table["name"]) == report["name"] and "reason" in table

    wrong: list[dict[str, Any]] = [{}, {"lower": 0, "equal_to": 1}, {"upper": 1, "equal_to": 1}]
    for bounds in wrong:
        with pytest.raises(TypeError, match="lower="):
            opti.require("bad", lambda: x, **bounds)

    opti = asb.Opti()
    x = opti.variable(init_guess=0.0)
    opti.minimize((x - 3) ** 2)
    opti.require("x", lambda: x, equal_to=1)
    row = opti.solve(verbose=False).requirements().rows[0]
    assert row["margin"] == pytest.approx(0, abs=1e-7)
    assert row["multiplier"] == pytest.approx(4)  # -d(objective) / d(equal_to) = -2 (1 - 3)

    # The tolerance is that of the solve that made the point, not of a later one
    loose = opti.solve(verbose=False, options={"ipopt.constr_viol_tol": 1e-2})
    opti.solve(verbose=False)
    assert loose.requirements().tolerance == 1e-2


def test_requirements_say_why_and_what_each_limit_costs():
    """Each row has its sensitivity (the multiplier times the step: the `scale`, else 1% of the limit), source and reason."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    y = opti.variable(init_guess=3.0)
    opti.minimize((x - 2) ** 2 + y**2)
    opti.require("battery bay", lambda: x, upper=1, scale=0.5, why="room for the battery", source="stock")
    opti.subject_to(y >= 1, name="floor", source="wish")
    opti.subject_to(x >= -5, why="never mind")  # Loose, so not in the report
    sol = opti.solve(verbose=False)
    report = sol.requirements()
    rows = {row["name"]: row for row in report}
    assert list(rows) == ["battery bay", "floor"]
    assert rows["battery bay"]["sensitivity_per_step"] == pytest.approx(2 * 0.5, rel=1e-6)  # -d(objective) / d(upper) = 2 (2 - 1)
    assert rows["battery bay"]["step"] == pytest.approx(0.5)
    assert (rows["battery bay"]["source"], rows["battery bay"]["why"]) == ("stock", "room for the battery")
    assert rows["floor"]["sensitivity_per_step"] == pytest.approx(2 * 0.01, rel=1e-6)  # 1% of the floor of 1, at 2 y = 2
    assert (rows["floor"]["source"], rows["floor"]["why"]) == ("wish", None)
    text = str(report)
    assert "battery bay: room for the battery" in text and "never mind" not in text
    assert "1 (50%)" in text and "wish" in text  # The sensitivity, in percent of the objective of 2
    assert {"sensitivity_per_step", "step", "source", "why"} <= set(report.to_pandas().columns)


def make_trimmed_glider(
    check_over: onp.ndarray | None, xtr_lower: float | None = None
) -> tuple[asb.Opti, Any, Any, Any]:
    """
    An airplane whose center of gravity goes as far aft as a static margin of 0.05, per trim, allows. With `xtr_lower`,
    its analysis trips the lower sides there, by a variable in a `functools.partial` that an object holds, as Feather's.
    """
    def xsec(xyz_le, chord, airfoil, **control_surface):
        surfaces = [asb.ControlSurface(**control_surface)] if control_surface else []
        return asb.WingXSec(xyz_le, chord, airfoil=asb.Airfoil(airfoil), control_surfaces=surfaces)

    airplane = asb.Airplane(
        wings=[
            asb.Wing(symmetric=True, xsecs=[xsec([0, 0, 0], 0.25, "naca2412"), xsec([0.04, 1, 0.06], 0.15, "naca2412")]),
            asb.Wing(
                symmetric=True,
                xsecs=[xsec([0.9, 0, 0.1], 0.15, "naca0010", name="Elevator"), xsec([0.93, 0.3, 0.1], 0.1, "naca0010")],
            ),
        ]
    )
    opti = asb.Opti()
    x_cg = opti.variable(init_guess=0.05, lower=-0.2, upper=0.4)
    mass_props = asb.MassProperties(mass=1.5, x_cg=x_cg, Iyy=0.12)
    opti.maximize(x_cg)
    design = types.SimpleNamespace(analysis=asb.AeroBuildup)
    if xtr_lower is not None:
        xtr = opti.variable(init_guess=xtr_lower)
        opti.subject_to(xtr == xtr_lower)
        design.analysis = functools.partial(asb.AeroBuildup, xtr_lower=xtr)
    opti.require(
        "static margin",
        lambda op: asb.Trim(airplane, op, mass_props, controls=["Elevator"], analysis=design.analysis).static_margin,
        lower=0.05,
        at=asb.OperatingPoint(velocity=onp.array([8.0, 14.0, 25.0])),
        check_over=None if check_over is None else asb.OperatingPoint(velocity=check_over),
    )
    return opti, x_cg, airplane, mass_props


def test_requirements_trim_with_numbers_at_the_points_checked():
    """A `Trim` in the function trims in the problem at `at`, and with numbers at `check_over`, which joins nothing."""
    speeds = onp.linspace(8, 25, 6)
    opti, x_cg, airplane, mass_props = make_trimmed_glider(speeds)
    held_only = make_trimmed_glider(None)[0]
    assert (opti.nx, opti.ng) == (held_only.nx, held_only.ng)  # The trims of `at` only
    sol = opti.solve(verbose=False)
    row = sol.requirements().rows[0]
    trims = asb.Trim(sol(airplane), asb.OperatingPoint(velocity=speeds), sol(mass_props), controls=["Elevator"])
    margins = onp.asarray(trims.static_margin) - 0.05
    assert row["met"] and row["reason"] is None
    assert row["margin"] == pytest.approx(margins.min(), abs=1e-6)
    assert row["worst_index"] == int(onp.argmin(margins))

    # A speed checked without a trim (too slow) is missed, with its reason; the solve is the same
    solved_x_cg = sol(x_cg)
    opti, x_cg, *_ = make_trimmed_glider(onp.concatenate([[2.0], speeds]))
    slow = opti.solve(verbose=False)
    assert slow(x_cg) == pytest.approx(solved_x_cg, rel=1e-6)
    row = slow.requirements().rows[0]
    assert not row["met"] and onp.isnan(row["margin"]) and row["worst_index"] == 0
    assert row["reason"].startswith("at point 0: TrimError")

    # Where the problem's own trims haven't converged, the numbers can't be compared with the solve's: the report says
    # so, and still checks the speeds with numbers
    opti = make_trimmed_glider(speeds)[0]
    with pytest.warns(UserWarning, match="failed"):
        early = opti.solve(verbose=False, max_iter=1, on_failure="last")
    for unconverged in (opti.initial(), early):
        row = unconverged.requirements().rows[0]
        assert row["name"] == "static margin" and row["kind"] == "requirement"
        assert "not cross-checked" in row["reason"]

    # A function that loops over its points, a trim for each: where one fails, each point runs as a batch of one, so
    # that the others are checked, and the reason is the trim's own. (Alone, a point was a number, which it can't loop.)
    opti, x_cg, airplane, mass_props = make_trimmed_glider(None)

    def each(speeds):
        trims = [asb.Trim(airplane, asb.OperatingPoint(velocity=v), mass_props, controls=["Elevator"]) for v in speeds]
        return np.stack([trim.static_margin for trim in trims])

    opti.require("looped", each, lower=0.05, at=onp.array([14.0]), check_over=onp.array([2.0, 8.0, 14.0, 25.0]))
    with pytest.warns(UserWarning, match="'looped' \\(worst at speeds=2, with no value there\\)"):
        sol = opti.solve(verbose=False)
    row = sol.requirements().rows[1]
    assert row["name"] == "looped" and row["reason"].startswith("at point 0: TrimError: Found no trim")
    quantity = sol._checked[1][0]
    trims = asb.Trim(sol(airplane), asb.OperatingPoint(velocity=onp.array([8.0, 14.0, 25.0])), sol(mass_props), controls=["Elevator"])
    assert onp.isnan(quantity[0]) and quantity[1:] == pytest.approx(trims.static_margin, abs=1e-6)

    # Where it fails with the solution's numbers at a point of `at`, where the solve holds it (as a trim that the solve
    # found beyond the stall, and the numbers don't), the check can't compare there: NOT KNOWN, with the reason, no error
    opti, x_cg, airplane, mass_props = make_trimmed_glider(None)

    def fails_with_numbers(op):
        if np.is_number(x_cg) and onp.any(op.velocity == 8.0):
            raise asb.Trim.TrimError("Found no trim for 1 of 2 operating point(s)")
        return asb.Trim(airplane, op, mass_props, controls=["Elevator"]).static_margin

    opti.require("numbers", fails_with_numbers, lower=0.05, at=asb.OperatingPoint(velocity=onp.array([8.0, 14.0])),
                 check_over=asb.OperatingPoint(velocity=onp.array([8.0, 14.0, 25.0])))  # fmt: skip
    with pytest.warns(UserWarning, match="'numbers' can't be judged at the solution: at `at`, where the solve holds it"):
        sol = opti.solve(verbose=False)
    row = sol.requirements().rows[1]
    assert not row["known"] and not row["met"] and "NOT KNOWN" in repr(sol.requirements())
    assert row["reason"].startswith("not known: at `at`, where the solve holds it, its function fails with the solution's "
                                    "numbers (at point 0: TrimError: Found no trim")  # fmt: skip
    # Missed at a point where it gives a value, 25 m/s: MISSED there, with why it is not known at 8 m/s. After the run
    # at `at` and `check_over` together fails, the points of `check_over` run one by one, not all at once first
    opti, x_cg, airplane, mass_props = make_trimmed_glider(None)
    runs = []
    record = runs.append  # (The check runs copies of what the function refers to, but a builtin as it is)

    def missed_at_25(op):
        if np.is_number(x_cg):
            record(tuple(onp.atleast_1d(op.velocity)))
        return fails_with_numbers(op) - onp.where(op.velocity > 20, 1.0, 0.0)

    opti.require("numbers", missed_at_25, lower=0.05, at=asb.OperatingPoint(velocity=onp.array([8.0, 14.0])),
                 check_over=asb.OperatingPoint(velocity=onp.array([8.0, 14.0, 25.0])))  # fmt: skip
    with pytest.warns(UserWarning, match=r"'numbers' \(worst at velocity=25, by [\d.]+\) is missed at points of `check_over`"
                      r".*Elsewhere, 'numbers' is not known: at `at`, where the solve holds it"):  # fmt: skip
        sol = opti.solve(verbose=False)
    row = sol.requirements().rows[1]
    assert row["known"] and not row["met"] and row["worst_point"] == {"velocity": 25.0}
    assert "MISSED" in repr(sol.requirements()) and row["reason"].startswith("not known: at `at`")
    assert (8.0, 14.0, 25.0) not in runs and (25.0,) in runs
    # A point checked without a trim, 2 m/s, is missed there, as where the function fails at no point of `at`
    opti, x_cg, airplane, mass_props = make_trimmed_glider(None)
    opti.require("numbers", fails_with_numbers, lower=0.05, at=asb.OperatingPoint(velocity=onp.array([8.0, 14.0])),
                 check_over=asb.OperatingPoint(velocity=onp.array([2.0, 8.0, 14.0, 25.0])))  # fmt: skip
    with pytest.warns(UserWarning, match=r"'numbers' \(worst at velocity=2, with no value there\) is missed"):
        sol = opti.solve(verbose=False)
    row = sol.requirements().rows[1]
    assert row["known"] and not row["met"] and row["worst_point"] == {"velocity": 2.0} and onp.isnan(row["margin"])


def test_analyze_holds_the_design_and_solves_its_trims():
    """
    `analyze()`: the design held at its guess, its trims solved as a `Trim` with numbers solves them, the requirement
    reported, the start unchanged; a start from it holds every equation of the analyses, so `check()` no longer names
    them; a trim without a solution is named, by its scope and line.
    """
    speeds = onp.linspace(8, 25, 6)
    opti, x_cg, airplane, _ = make_trimmed_glider(speeds)
    assert "Among them" in repr(opti.check())  # The trims don't hold at the start: the cure is named
    analyzed = opti.analyze()
    assert analyzed(x_cg) == 0.05 and opti.initial()(x_cg) == 0.05
    mass_props = asb.MassProperties(mass=1.5, x_cg=0.05, Iyy=0.12)
    margins = onp.asarray(asb.Trim(airplane, asb.OperatingPoint(velocity=speeds), mass_props, controls=["Elevator"]).static_margin)
    row = analyzed.requirements().rows[0]
    assert row["margin"] == pytest.approx(margins.min() - 0.05, abs=1e-6)
    assert row["multiplier"] == pytest.approx([0, 0, 0])  # Reported, not enforced
    assert "Among them" in repr(opti.check())  # The initial guesses are as they were
    opti.set_initial(analyzed)
    assert "Among them" not in repr(opti.check())

    # It leaves no trace: the point of `opti.value()` and `opti.stats()` are the last solve's
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = opti.solve(verbose=False)
    opti.analyze()
    assert opti.value(x_cg) == sol(x_cg) and opti.stats()["iter_count"] == sol.stats()["iter_count"]
    # Where it ends with an analysis unsolved, it says which
    with pytest.warns(UserWarning, match="failed"), pytest.raises(asb.Opti.SolveError, match=r"don't hold(?s:.*)trim\.py"):
        make_trimmed_glider(speeds)[0].analyze(max_iter=1, on_failure="last")

    slow = asb.Opti()
    x = slow.variable(init_guess=0.05)
    for name, speed in (("slow", 2.0), ("fast", 15.0)):
        with slow.named(name):
            asb.Trim(airplane, asb.OperatingPoint(velocity=speed), asb.MassProperties(mass=1.5, x_cg=x, Iyy=0.12), controls=["Elevator"])
    slow.minimize(-x)
    with pytest.raises(asb.Opti.SolveError) as error:
        slow.analyze()
    notes = "\n".join(error.value.__notes__)
    assert re.search(r"slow/ at trim.py:\d+: missed by", notes) and "fast/" not in notes  # Only what is missed

    # Without unknowns of analyses, the design is the point, as a solve that converged at once (it used to have no status)
    plain = asb.Opti()
    y = plain.variable(init_guess=3)
    plain.minimize(y**2)
    point = plain.analyze()
    assert point(y) == 3 and point.success and point.status == "converged" and point.iterations == 0


def test_requirements_trim_with_an_analysis_that_is_a_partial_over_a_variable():
    """
    Feather's analysis, `functools.partial(asb.AeroBuildup, xtr_lower=spar)` in an object: the check trims with its
    number, and a `Trim` whose only variable is there takes that problem. Both failed: `sol()` left the variable in.
    """
    speeds = onp.linspace(8, 25, 6)
    opti, x_cg, airplane, mass_props = make_trimmed_glider(speeds, xtr_lower=0.3)
    sol = opti.solve(verbose=False)
    row = sol.requirements().rows[0]
    trims = asb.Trim(
        sol(airplane),
        asb.OperatingPoint(velocity=speeds),
        sol(mass_props),
        controls=["Elevator"],
        analysis=functools.partial(asb.AeroBuildup, xtr_lower=0.3),
    )
    margins = onp.asarray(trims.static_margin) - 0.05
    assert row["met"] and row["reason"] is None
    assert row["margin"] == pytest.approx(margins.min(), abs=1e-6)

    xtr = opti.variable(init_guess=0.3)
    trim = asb.Trim(
        airplane,
        asb.OperatingPoint(velocity=10.0),
        asb.MassProperties(mass=1.5, x_cg=0.05, Iyy=0.12),
        controls=["Elevator"],
        analysis=functools.partial(asb.AeroBuildup, xtr_lower=xtr),
    )
    assert trim.opti is opti and trim.opti_provided


def test_requirements_add_nothing_to_the_problem_at_the_points_checked():
    """If the function, run with numbers, still reaches the problem's unknowns and would add to it, that's an error."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    opti.minimize(x**2)
    holder = types.SimpleNamespace(opti=opti)

    def f(points):
        unknown = holder.opti.variable(init_guess=onp.zeros_like(points))  # As an implicit analysis makes
        holder.opti.subject_to(unknown == x * points)
        return unknown

    opti.require("implicit", f, lower=1, at=onp.array([1.0, 2.0]), check_over=onp.linspace(1, 2, 5))
    n = (opti.nx, opti.ng)
    sol = opti.solve(verbose=False)
    assert sol(x) == pytest.approx(1)
    # The message names the likely causes: an `opti=` given to an analysis, and a lambda stored in an object
    with pytest.raises(RuntimeError, match=r"still adds variables or constraints(?s:.*)leave `opti=` out(?s:.*)functools\.partial"):
        sol.requirements()
    assert (opti.nx, opti.ng) == n


# Globals of the next test: a variable of another `Opti`, named as an attribute that a requirement reads, and one that
# a requirement's code names but never reaches
velocity = asb.Opti().variable(init_guess=1.0)
UNREACHED = asb.Opti().variable(init_guess=1.0)


def test_requirements_check_what_the_solve_enforced():
    """Functions made in a loop check their own step; globals they don't load, or can't value, stay; changes are found."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    opti.minimize(x**2)
    held, checked = onp.array([1.0]), onp.linspace(1, 2, 5)
    for k in (1.0, 3.0):  # Each function reads `k` when the report runs, but checks the `k` of its `require()`
        opti.require(f"k={k}", lambda V: x * V * k, lower=1, at=held, check_over=checked)
    points = asb.OperatingPoint(velocity=checked)
    opti.require("attribute", lambda op: x * op.velocity, lower=1, at=points[:1], check_over=points)
    opti.require("unreached", lambda V: x * V if V is not None else UNREACHED, lower=1, at=held, check_over=checked)
    opti.require("band", lambda: x + 2, lower=3.5, upper=5)  # Binds below, alone
    sol = opti.solve(verbose=False)
    assert sol(x) == pytest.approx(1.5)
    report = sol.requirements()
    assert report["margin"] == pytest.approx([0.5, 3.5, 0.5, 0.5, 0], abs=1e-6)
    assert report["multiplier"][4] == pytest.approx(3, rel=1e-6)  # Positive, as for `lower=` alone: 2 x

    # What a function refers to, changed in place after `require()`: it would check another quantity. The check after
    # the solve says so, and the report raises the error; once checked, the report is of the solution as it was
    factors = {"k": 1.0}
    opti.require("in place", lambda V: x * V * factors["k"], lower=1, at=held, check_over=checked)
    factors["k"] = 3.0
    with pytest.warns(UserWarning, match="could not be checked after the solve: ValueError"):
        sol = opti.solve(verbose=False)
    with pytest.raises(ValueError, match="other values at `at`"):
        sol.requirements()
    factors["k"] = 1.0
    checked_then = opti.solve(verbose=False)
    factors["k"] = 3.0
    assert checked_then.requirements()["met"][-1]


def test_requirements_check_with_the_choices_of_the_solution_where_one_held_from_the_initial_guess_differs(monkeypatch):
    """
    The solve's values are built on a choice made at the initial guess, which differs at the solution: the report checks
    with the choices made there, names the one that differs and what to do, and blames no closure.
    """
    from aerosandbox.numpy._dispatch import hold

    opti = asb.Opti()
    x = opti.variable(init_guess=0.0, lower=-1, upper=3)

    def load(V):  # Twice as much beyond 1, which the model decides at the initial guess
        beyond = hold(lambda v: bool(v > 1), x, message="whether x is beyond 1")
        return V * (2 * x if beyond else x)

    opti.maximize(x)
    opti.require("load", load, upper=2, at=onp.array([1.0]), check_over=onp.array([0.5, 1.0]))
    opti.require("load at 1", load, upper=2, at=onp.array([1.0]))  # Without `check_over`: at `at`, with numbers
    with pytest.warns(UserWarning) as record:
        sol = opti.solve(verbose=False)
    texts = [str(w.message) for w in record]
    assert any("initial guess" in t and "whether x is beyond 1" in t for t in texts)
    assert any("'load'" in t and "missed with the choices that the model makes at the solution" in t for t in texts), texts
    assert not any("could not be checked" in t or "between those where the solve holds" in t for t in texts)
    assert sol(x) == pytest.approx(2)
    report = sol.requirements()
    assert report["met"][:2] == [False, False] and report["margin"][:2] == pytest.approx([-2, -2], abs=1e-6)
    for reason in report["reason"][:2]:
        assert "(whether x is beyond 1)" in reason and "2 in the solve and 4 here" in reason and "set_initial(sol" in reason
    assert "load at 1: checked with the choices made here" in str(report)

    # A choice that differs and, besides, an input changed since `require()`: with the solve's own choices, replayed at
    # `at`, the function still gives other values, so the report blames what it reads, and says "met" nowhere
    factors = {"k": 1.0}
    opti = asb.Opti()
    x = opti.variable(init_guess=0.0, lower=-1, upper=3)

    def stale(V):
        beyond = hold(lambda v: bool(v > 1), x, message="whether x is beyond 1")
        return factors["k"] * V * (2 * x if beyond else x)

    opti.maximize(x)
    opti.require("stale", stale, upper=2, at=onp.array([1.0]), check_over=onp.array([0.5, 1.0]))
    factors["k"] = 0.25
    with pytest.warns(UserWarning, match="'stale' could not be checked after the solve: ValueError"):
        sol = opti.solve(verbose=False)
    with pytest.raises(ValueError, match=r"other values at `at`.*with the choices of the solve it still gives 0.5"):
        sol.requirements()

    # Two choices of one kind, of other arrays: each takes its own (the nearest of the same shapes)
    opti = asb.Opti()
    x = opti.variable(init_guess=0.0, lower=-1, upper=3)

    def twins(V):
        first = hold(lambda v: bool(v > 0.4), x, message="whether it is beyond 0.4")  # False at the start, True at 0.5
        second = hold(lambda v: bool(v > 0.4), 1 - x, message="whether it is beyond 0.4")  # True at both
        return V * (x * (2 if first else 1) + (0.1 if second else 0))

    opti.maximize(x)
    opti.require("twins", twins, upper=0.6, at=onp.array([1.0]), check_over=onp.array([0.5, 1.0]))
    with pytest.warns(UserWarning, match="'twins' .* is missed with the choices that the model makes at the solution"):
        sol = opti.solve(verbose=False)
    assert sol(x) == pytest.approx(0.5) and sol.requirements()["margin"][0] == pytest.approx(-0.5, abs=1e-6)

    # A choice of the same kind that `hold()` made by numbers in `require()`, of a constant, is not held: the check gives
    # it its own choice again, by its values, not the nearest held one (which would give 3 in place of 1)
    five = onp.array(5.0)

    def constant(V):
        beyond = hold(lambda v: bool(v > 1), x, message="whether x is beyond 1")
        third = hold(lambda v: bool(v > 1), five, message="whether x is beyond 1")  # True, by numbers
        return factors["k"] * V * x * (2 if beyond else 1) * (1 if third else 3)

    for upper, k in [(100, 1.0), (2, 1 / 3)]:  # Nothing stale: met; a stale input: it raises (not "met", by +0.67)
        factors["k"] = 1.0
        opti = asb.Opti()
        x = opti.variable(init_guess=0.0, lower=-1, upper=2)
        opti.maximize(x)
        opti.require("constant", constant, upper=upper, at=onp.array([1.0]), check_over=onp.array([0.5, 1.0]))
        factors["k"] = k
        if k == 1:
            with pytest.warns(UserWarning) as record:
                sol = opti.solve(verbose=False)
            assert not any("could not be checked" in str(w.message) for w in record)
            row = sol.requirements().rows[0]
            assert row["met"] and row["margin"] == pytest.approx(96, abs=1e-5) and "(whether x is beyond 1)" in row["reason"]
        else:
            with pytest.warns(UserWarning, match="'constant' could not be checked after the solve: ValueError"):
                sol = opti.solve(verbose=False)
            with pytest.raises(ValueError, match=r"other values at `at`.*with the choices of the solve it still gives"):
                sol.requirements()

    # Where the check can't run the function with the solve's choices for sure (as where AeroBuildup's structure follows
    # them), it can't tell the choice from a changed input: "known" is False, and so is "met", so that a script that asks
    # `if not report.missed:` does not pass it; it says so, and what to do
    monkeypatch.setattr(asb.OptiSol, "_run_with_held_choices", lambda self, f, point, requirement: (None, False))
    opti = asb.Opti()
    x = opti.variable(init_guess=0.0, lower=-1, upper=3)
    opti.maximize(x)
    opti.require("load", load, upper=2, at=onp.array([1.0]), check_over=onp.array([0.5, 1.0]))
    with pytest.warns(UserWarning, match="'load' can't be judged at the solution"):
        sol = opti.solve(verbose=False)
    report = sol.requirements()
    assert report["met"][0] is False and report["known"][0] is False and report.missed == ["load"]
    assert report["reason"][0].startswith("not known: ") and report["known"][1:] == [True] * (len(report) - 1)
    table = report.to_pandas()
    assert table["met"].dtype == bool and table[~table["met"]]["name"].tolist() == ["load"]
    assert "NOT KNOWN" in str(report) and "0 of 1 missed, 1 not known" in str(report) and "set_initial(sol" in str(report)
