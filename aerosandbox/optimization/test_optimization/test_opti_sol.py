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
    assert violation["violation"] == pytest.approx(3)
    assert (violation["constraint"], violation["element"]) == ("steps", 2)
    assert violation["location"].startswith("test_opti_sol.py:")
    assert "steps" in str(violation) and "element 2 of 3" in str(violation)

    opti.subject_to(x[1] <= -1000, scale=1e2)
    with pytest.warns(UserWarning, match="failed"):
        sol = opti.solve(verbose=False, max_iter=0, behavior_on_failure="return_last")
    assert (sol.violation["violation"], sol.violation["scaled"]) == pytest.approx((1000, 10))
    assert sol.violation["element"] is None  # A scalar constraint

    opti = asb.Opti()
    x = opti.variable(init_guess=-1.0)
    opti.subject_to(np.sqrt(x) >= 0)  # NaN at the start: the largest violation
    opti.subject_to(x >= 5)
    opti.minimize(x)
    assert np.isnan(opti.initial().violation["violation"])
    assert opti.initial().violation["constraint"] == "np.sqrt(x) >= 0"
    opti = asb.Opti()
    x = opti.variable(init_guess=10.0)
    opti.subject_to(x >= 5)
    assert opti.initial().violation == {"violation": 0, "scaled": 0, "constraint": None, "location": None, "element": None}
