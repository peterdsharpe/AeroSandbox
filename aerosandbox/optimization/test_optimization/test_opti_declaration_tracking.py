"""
Tests that Opti correctly tracks the source location (file + line number) where variables and
constraints are declared. This powers debugging utilities like `Opti._find_constraint_declaration()`
and `OptiSol.show_infeasibilities()`.

These tests deliberately declare things inside helper functions: if the stack-frame arithmetic is
off by one, the reported location falls back to the helper's *caller*, which these tests detect.
(At module level, an off-by-one is masked by stacklevel truncation.)
"""

import re
import sys
from pathlib import Path

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def get_reported_location(declaration_string: str) -> tuple[str, int]:
    """Parses '... defined in `somefile.py`, line 42:' into ('somefile.py', 42)."""
    match = re.search(r"defined in `(.+)`, line (\d+):", declaration_string)
    assert match is not None, f"Could not parse: {declaration_string}"
    return match.group(1), int(match.group(2))


THIS_FILE = Path(__file__).name


def test_constraint_declaration_single():
    opti = asb.Opti()
    x = opti.variable(init_guess=0)

    def declare(opti, x):
        lineno = sys._getframe().f_lineno + 1
        opti.subject_to(x >= 1)
        return lineno

    expected_lineno = declare(opti, x)

    filename, lineno = get_reported_location(
        opti._find_constraint_declaration(index=0, return_string=True)
    )
    assert filename == THIS_FILE
    assert lineno == expected_lineno


def test_constraint_declaration_list():
    ### Constraints declared via a list (the most common pattern) should report the line of the
    ### `opti.subject_to([...])` call itself - not the line of its caller. This was broken on
    ### Python 3.12+ (PEP 709 inlined the internal list comprehension, removing a stack frame).
    opti = asb.Opti()
    x = opti.variable(init_guess=0)

    def declare(opti, x):
        lineno = sys._getframe().f_lineno + 1
        opti.subject_to([x >= 2, x <= 10])
        return lineno

    expected_lineno = declare(opti, x)

    for index in [0, 1]:
        filename, lineno = get_reported_location(
            opti._find_constraint_declaration(index=index, return_string=True)
        )
        assert filename == THIS_FILE
        assert lineno == expected_lineno


def test_variable_declaration():
    opti = asb.Opti()

    def declare(opti):
        lineno = sys._getframe().f_lineno + 1
        opti.variable(init_guess=0, shape=3)
        return lineno

    expected_lineno = declare(opti)

    filename, lineno = get_reported_location(
        opti._find_variable_declaration(index=0, return_string=True)
    )
    assert filename == THIS_FILE
    assert lineno == expected_lineno


def test_variable_declaration_with_unused_variables():
    """The index is the one in `opti.x`, which has only the variables that the problem uses."""
    opti = asb.Opti()
    unused = opti.variable(init_guess=0)  # noqa: F841
    used = opti.variable(init_guess=0, shape=3)
    opti.minimize(np.sum(used**2))

    def find(index):
        return opti._find_variable_declaration(index=index, return_string=True)

    assert opti.x.shape == (3,)
    assert "    used = opti.variable(" in find(0)
    assert "    used = opti.variable(" in find(2) and "index 2 of 3" in find(2)
    assert "    unused = opti.variable(" in find(3)


def test_derivative_of_variable_declaration():
    ### The derivative variable created inside `Opti.derivative_of()` should be attributed to the
    ### user's `derivative_of()` call, not to a line inside aerosandbox/optimization/opti.py.
    opti = asb.Opti()
    position = opti.variable(init_guess=0, shape=10)
    time = np.linspace(0, 1, 10)

    def declare(opti):
        lineno = sys._getframe().f_lineno + 1
        opti.derivative_of(position, with_respect_to=time, derivative_init_guess=0)
        return lineno

    expected_lineno = declare(opti)

    # The derivative variable's indices start right after `position`'s 10 entries.
    filename, lineno = get_reported_location(
        opti._find_variable_declaration(index=10, return_string=True)
    )
    assert filename == THIS_FILE
    assert lineno == expected_lineno


def test_descriptions_of_declarations():
    """
    The reports (such as `OptiSol.sensitivity_report()`) should name things as in the code of the user, if that is
    unambiguous. If not, they should show the line of code, not something wrong.
    """

    def declare_for_caller(opti, value):
        return opti.parameter(value, _stacklevel=2)

    opti = asb.Opti()
    simple = opti.parameter(1)
    named = opti.parameter(1, name="Payload [kg]")
    split = opti.parameter(
        value=1,
    )
    in_call = dict(keyword=opti.parameter(1))  # noqa: C408
    in_list = [opti.parameter(1) for _ in range(1)]
    first, second = opti.parameter(1), opti.parameter(1)
    by_helper = declare_for_caller(opti, np.sqrt(1))
    total = simple + named + split + in_call["keyword"] + in_list[0]

    x = opti.variable(init_guess=1, lower=0)
    y = opti.variable(init_guess=1)
    opti.subject_to(
        [
            x >= total + first + second,  # A comment
            y >= by_helper,
        ]
    )
    opti.minimize(x + y)
    report = opti.solve(verbose=False).sensitivity_report()

    assert sorted(entry["parameter"] for entry in report["parameters"]) == sorted(
        [
            "simple",
            "Payload [kg]",
            "split",
            "keyword",
            "in_list = [opti.parameter(1) for _ in range(1)]",
            "first, second = opti.parameter(1), opti.parameter(1)",
            "first, second = opti.parameter(1), opti.parameter(1)",
            "by_helper",
        ]
    )
    assert {entry["constraint"] for entry in report["constraints"]} == {
        "x (lower bound)",
        "x >= total + first + second",
        "y >= by_helper",
    }
    assert all(
        entry["location"].startswith(THIS_FILE + ":") for entry in report["parameters"]
    )


def test_constraints_by_name():
    """A name replaces the code in every report, and gives the dual variables; one line can declare many constraints."""
    opti = asb.Opti()
    x = opti.variable(init_guess=[1.0, 2.0])
    p = opti.parameter(3.0)
    requirements = {"product": x[0] * x[1] >= 1, "sum": [x[0] + x[1] >= 2.5, x >= 0.5], "fixed": p >= 1}
    duals = opti.subject_to({name: c for name, c in requirements.items()})  # One line for all
    opti.subject_to(x[0] <= 10, name="cap")
    opti.minimize(np.sum(x**2))
    assert set(duals) == {"product", "sum", "fixed"} and duals["fixed"] is None
    assert opti.dual("sum") is duals["sum"] and len(duals["sum"]) == 2
    assert opti.dual("cap") is not None

    sol = opti.solve(verbose=False)
    assert sol(opti.dual("product")) == pytest.approx(sol(duals["product"]))
    report = sol.sensitivity_report()
    names = {entry["constraint"] for entry in report["constraints"]}
    assert names == {"product", "sum[0]", "sum[1]", "cap"}
    assert "sum[0]" in str(report)  # The tight one
    assert all(entry["location"].startswith(THIS_FILE + ":") for entry in report["constraints"])
    location = opti._find_constraint_declaration(index=0, return_string=True)
    assert "`product`" in location and get_reported_location(location)[0] == THIS_FILE

    # Where the problem conflicts, and where it is violated
    opti.subject_to(x[1] <= 0.2, name="too small")
    assert "too small" in str(opti.explain_infeasibility())
    with pytest.warns(UserWarning, match="failed"):
        failed = opti.solve(verbose=False, max_iter=0, on_failure="last")
    assert failed.violation["constraint"] == "too small"

    # A constraint without variables that does not hold, by its name
    opti.set_value(p, 0)
    with pytest.raises(RuntimeError, match="`fixed`"):
        opti.solve(verbose=False)

    with pytest.raises(ValueError, match="named 'cap' already"):
        opti.subject_to(x[0] <= 20, name="cap")
    with pytest.raises(KeyError, match="'cap'"):
        opti.dual("no such name")
    with pytest.raises(TypeError, match="keys"):
        opti.subject_to({"a": x[0] >= 0}, name="b")


def test_bounds_of_a_named_variable_by_its_name_also_from_a_helper():
    """Its `name=`, not the helper's line of code, in every report; also log-transformed, and frozen."""
    opti = asb.Opti()
    init = {"tail chord": 0.1}

    def var(default, **kwargs):  # A helper of the user's, as a script writes it
        return opti.variable(init_guess=init.get(kwargs["name"], default), **kwargs)

    chord = var(0.2, upper=0.3, lower=0.05, name="tail chord")
    span = var(1.0, upper=2.0, lower=0.5, name="tail span", log_transform=True)
    frozen = var(1.0, upper=3.0, name="ballast", freeze=True)
    opti.minimize(-chord - span + frozen)
    sol = opti.solve(verbose=False)
    names = {"tail chord (upper bound)", "tail span (upper bound)"}
    assert names <= set(sol.requirements()["name"])
    assert names <= {entry["constraint"] for entry in sol.sensitivity_report()["constraints"]}
    assert "init.get" not in str(sol.requirements()) + str(sol.sensitivity_report())
    with pytest.raises(RuntimeError, match=r"`ballast \(upper bound\)`"):
        opti.solve({frozen: 4.0}, verbose=False)
