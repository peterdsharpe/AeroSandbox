"""
What `Opti` promises: each option of its methods, on small problems whose solutions are clear.

Whole problems are in `test_opti_known_problems.py`, and `OptiSol` is in `test_opti_sol.py`.
"""

import _thread
import copy
import importlib.util
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from typing import Any
import weakref

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.optimization import _casadi_engine
from aerosandbox.optimization._casadi_engine import (
    _get_hessian_options,
    _load_smf,
    from_casadi,
    to_casadi,
)


def get_initial_guess(opti, x):
    return opti.value(x, opti.initial())


def solve_for_distance(target, **kwargs):
    """The variable with these options that is closest to the target."""
    opti = asb.Opti()
    x = opti.variable(**kwargs)
    opti.minimize(np.sum((x - target) ** 2))
    return opti.solve(verbose=False)(x)


### `Opti.variable()`


@pytest.mark.parametrize("log_transform", [False, True])
def test_variable_and_bounds(log_transform):
    def solve(target, **kwargs):
        return solve_for_distance(target, log_transform=log_transform, **kwargs)

    assert solve(3, init_guess=10) == pytest.approx(3)
    assert solve(3, init_guess=10, lower=5) == pytest.approx(5)
    assert solve(3, init_guess=10, upper=2) == pytest.approx(2)
    assert solve(3, init_guess=1, lower=0.5, upper=4) == pytest.approx(3)

    ### Vectors, with bounds for all elements or for each one
    assert solve(3, init_guess=1, shape=2) == pytest.approx([3, 3])
    target = np.array([1, 2, 3])
    guess = np.array([5, 1, 1])
    assert solve(target, init_guess=guess) == pytest.approx(target)
    assert solve(target, init_guess=guess, upper=1.5) == pytest.approx(
        [1, 1.5, 1.5]
    )
    assert solve(
        target, init_guess=guess, lower=np.array([2, 1, 4])
    ) == pytest.approx([2, 2, 4])


def test_shape_of_variables_and_parameters():
    """
    `shape=` has any number of axes, as in `np.full(shape, value)`. The initial guess, the scale, the bounds and
    `equal_to` are broadcast to it as NumPy would, and an error names the one that can't be.
    """
    opti = asb.Opti()
    x = opti.variable(1, shape=(2, 3), scale=np.array([1, 2, 3]), lower=0, upper=np.array([[5], [2]]))
    p = opti.parameter(3, shape=(2, 3))
    total = opti.variable(equal_to=np.sum(x), shape=2)
    positive = opti.variable(
        np.array([1, 2]), shape=(3, 2), log_transform=True, name="positive", axes={"i": [0, 1, 2]}
    )
    frozen = opti.variable(4, shape=2, freeze=True)
    assert x.shape == p.shape == (2, 3) and total.shape == (2,)
    assert positive.shape == (3, 2) and frozen.shape == (2,)
    assert get_initial_guess(opti, positive) == pytest.approx(np.tile([1, 2], (3, 1)))
    opti.minimize(np.sum((x - p) ** 2) + np.sum((positive - frozen) ** 2))
    sol = opti.solve(verbose=False)
    assert sol(x) == pytest.approx(onp.array([[3, 3, 3], [2, 2, 2]]))
    assert sol(total) == pytest.approx([15, 15])
    assert sol(positive) == pytest.approx(4 * onp.ones((3, 2)))

    ### The same as the shape of the initial guess
    opti = asb.Opti()
    assert opti.variable(np.zeros((2, 3)), shape=(2, 3)).shape == (2, 3)
    assert opti.variable(5, shape=()).shape == ()
    assert opti.parameter(np.arange(3), shape=3).shape == (3,)

    ### Mismatches
    y = opti.variable(np.zeros(2))
    cases: list[tuple[str, dict[str, Any]]] = [
        ("init_guess", {"init_guess": np.ones(2)}),
        ("scale", {"init_guess": 1, "scale": np.ones((2, 3))}),
        ("lower", {"init_guess": 1, "lower": np.zeros(4)}),
        ("upper", {"init_guess": 1, "upper": np.ones((3, 3))}),
        ("equal_to", {"equal_to": 2 * y}),
    ]
    for argument, kwargs in cases:
        with pytest.raises(ValueError, match=f"`{argument}` doesn't fit a variable of the shape \\(3,\\)"):
            opti.variable(shape=3, **kwargs)
    with pytest.raises(ValueError, match="broadcast"):
        opti.parameter(np.ones(2), shape=3)


@pytest.mark.parametrize(
    "old, new",
    [({"n_vars": 3}, {"shape": 3}), ({"lower_bound": 2}, {"lower": 2}), ({"upper_bound": 0.5}, {"upper": 0.5})],
)
def test_old_names_of_arguments_of_variable(old, new):
    """They still work, with a warning at the user's line that names the new one. Both together are an error."""
    (old_name,), (new_name,) = old, new
    with pytest.warns(DeprecationWarning, match=f"`{old_name}` is now `{new_name}`") as record:
        result = solve_for_distance(1, init_guess=1.5, **old)
    assert record[0].filename == __file__
    assert result == pytest.approx(solve_for_distance(1, init_guess=1.5, **new))
    with pytest.raises(TypeError, match=f"Give `{new_name}` alone"):
        asb.Opti().variable(1.5, **old, **new)


def test_options_are_given_by_name():
    """
    A call of version 4 that gives options by position is an error that names them, by version 4's order, and never
    binds them to others, as `callback` to the newer `tolerance`. What defines the problem still goes by position.
    """
    opti = asb.Opti(["wing"])
    x, p = opti.variable(1.5, 1), opti.parameter(2.0, None)
    opti.minimize(np.sum((x - p) ** 2) + p)  # Its optimum is p, so its sensitivity is 1, also normalized
    by_position = {
        "Opti.solve(): give `max_iter`, `max_runtime`, `callback` by name, such as `max_iter=...`": lambda: opti.solve(
            None, 1000, 60, print  # ty: ignore[too-many-positional-arguments]
        ),
        "Opti.variable(): give `scale`, `freeze` by name": lambda: opti.variable(1, None, 2, True),  # ty: ignore[too-many-positional-arguments]
        "Opti(): give `cache_filename` by name": lambda: asb.Opti(None, "cache.json"),  # ty: ignore[too-many-positional-arguments]
        "Opti.solve_sweep(): give `update_initial_guesses_between_solves` by name": lambda: opti.solve_sweep(
            {p: [1, 2]}, True  # ty: ignore[too-many-positional-arguments]
        ),
    }
    for message, call in by_position.items():
        with pytest.raises(TypeError, match="^" + re.escape(message)):
            call()
    sol = opti.solve(verbose=False)
    with pytest.raises(TypeError, match=re.escape("OptiSol.sensitivity(): give `normalized` by name")):
        sol.sensitivity(p, True)  # ty: ignore[too-many-positional-arguments]
    assert sol.sensitivity(p, normalized=True) == pytest.approx(1, rel=1e-6)
    with pytest.raises(TypeError, match=re.escape("OptiSol.value(): give `recursive` by name")):
        sol.value(x, False)  # ty: ignore[too-many-positional-arguments]
    with pytest.raises(TypeError):  # The arguments after `opti` are AeroSandbox's own.
        asb.OptiSol(opti, {})  # ty: ignore[too-many-positional-arguments, missing-argument]


@pytest.mark.filterwarnings("ignore:.*is now:DeprecationWarning")
def test_old_rule_of_n_vars_and_n_params():
    """`n_vars` keeps an initial guess with that many elements as it is; `n_params` is the length."""
    opti = asb.Opti()
    assert opti.variable(np.ones((2, 3)), n_vars=6).shape == (2, 3)
    assert opti.variable(2, n_vars=3).shape == (3,)
    with pytest.raises(ValueError, match="length 2, but `n_vars` is 3"):
        opti.variable([1, 2], n_vars=3)
    with pytest.warns(DeprecationWarning, match="`n_params` is now `shape`") as record:
        p = opti.parameter(2, n_params=3)
    assert record[0].filename == __file__
    assert p.shape == (3,) and get_initial_guess(opti, p) == pytest.approx([2, 2, 2])
    with pytest.raises(TypeError, match="Give `shape` alone"):
        opti.parameter(2, shape=3, n_params=3)


def test_variable_scale():
    """
    The solver sees the variable divided by its scale. By default, that is the average size of the initial guess, or,
    for a log-transformed variable, the logarithm itself.
    """
    opti = asb.Opti()
    variables = [
        opti.variable(init_guess=np.array([200, -400])),
        opti.variable(init_guess=200, scale=50),
        opti.variable(init_guess=[30, 5], scale=[10, 1]),
        opti.variable(init_guess=0),
        opti.variable(init_guess=200, log_transform=True),
        opti.variable(init_guess=200, log_transform=True, scale=50),
    ]
    opti.minimize(sum(np.sum(x) for x in variables))
    assert get_initial_guess(opti, opti.x) == pytest.approx(
        [200 / 300, -400 / 300, 200 / 50, 3, 5, 0, np.log(200), np.log(200) * 200 / 50]
    )
    values = [np.array([200, -400]), 200, np.array([30, 5]), 0, 200, 200]
    for x, value in zip(variables, values):
        assert get_initial_guess(opti, x) == pytest.approx(value)


def test_variable_equal_to_an_expression():
    """
    `equal_to=` gives the problem that one writes by hand (as in the guide "Speed up a solve"), with the shape, the
    initial guess and the scale of the expression.
    """

    def stiffen_spar(by_hand: bool):
        opti = asb.Opti()
        thickness = opti.variable(init_guess=np.ones(50), lower=0.1)
        deflection = np.mean(1 / thickness**3)
        if by_hand:
            tip = opti.variable(init_guess=1)
            opti.subject_to(tip == deflection)
        else:
            tip = opti.variable(equal_to=deflection)
        opti.minimize(
            np.mean(thickness) - 2 * np.mean(np.cos(np.linspace(0, 1, 50) * tip))
        )
        sol = opti.solve(verbose=False)
        return sol(tip), sol.iterations

    assert stiffen_spar(by_hand=False) == stiffen_spar(by_hand=True)

    opti = asb.Opti()
    x = opti.variable(init_guess=2 * np.ones((2, 3)))
    y = opti.variable(equal_to=10 * x**2 + 1, lower=0)
    z = opti.variable(equal_to=np.sum(x), init_guess=1)
    assert y.shape == (2, 3) and z.shape == ()
    assert get_initial_guess(opti, y) == pytest.approx(41 * onp.ones((2, 3)))
    assert get_initial_guess(opti, opti.x)[6:] == pytest.approx([1] * 6 + [1])  # Scaled
    opti.minimize(np.sum(y) + np.sum((x - 0.5) ** 2) + z)
    sol = opti.solve(verbose=False)
    assert sol(y) == pytest.approx(sol(10 * x**2 + 1))
    assert sol(z) == pytest.approx(sol(np.sum(x)))

    ### An initial guess of one number spreads to the shape of the expression
    opti = asb.Opti()
    x = opti.variable(init_guess=np.ones(2))
    y = opti.variable(equal_to=2 * x, init_guess=1.0)
    assert y.shape == (2,)
    ### A given initial guess stays where the expression is NaN at the start
    z = opti.variable(equal_to=np.sqrt(x - 2), init_guess=0.5)
    assert get_initial_guess(opti, z) == pytest.approx([0.5, 0.5])


def test_variable_with_invalid_options():
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    cases: list[tuple[type[Exception], str, dict[str, Any]]] = [
        (
            ValueError,
            r"`init_guess` doesn't fit a variable of the shape \(3,\)",
            {"init_guess": [1, 2], "shape": 3},
        ),
        (ValueError, "scale", {"init_guess": 1, "scale": -1}),
        (ValueError, "scale", {"init_guess": 1, "scale": 0}),
        (ValueError, "positive", {"init_guess": -1, "log_transform": True}),
        (TypeError, "existing Opti variable", {"init_guess": 2 * x}),
    ]
    for error, message, kwargs in cases:
        with pytest.raises(error, match=message):
            opti.variable(**kwargs)
    # A guess from another variable, also after a solve, where it used to take the solution's value
    opti.minimize((x - 2) ** 2)
    opti.solve(verbose=False)
    for argument, guess, scale in [("init_guess", 2 * x, None), ("scale", 1, 2 * x)]:  # (A scale gave `NoValueYet`'s words)
        with pytest.raises(TypeError, match=rf"`{argument}` .*existing Opti variable, also after a solve.*opti\.value\(expression\)"):  # fmt: skip
            opti.variable(init_guess=guess, scale=scale)
    # No elements, no warning: its scale is 1 (the mean of no guesses used to be NaN)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty = opti.variable(init_guess=onp.zeros(0))
    assert opti._variables[-1].scale == 1 and opti.solve(verbose=False)(empty).shape == (0,)
    # These used to give NaN in a constraint, and an unclear error of the solver.
    all_bounds: list[dict[str, Any]] = [
        {"lower": -1},
        {"upper": -1},
        {"upper": 0},
    ]
    for bounds in all_bounds:
        with pytest.raises(ValueError, match="log-transformed"):
            opti.variable(init_guess=1, log_transform=True, **bounds)


@pytest.mark.filterwarnings("ignore:divide by zero")
def test_log_transform_with_a_lower_bound_of_zero():
    assert solve_for_distance(
        2, init_guess=1, log_transform=True, lower=0
    ) == pytest.approx(2)


def test_default_initial_guess_is_within_bounds():
    """It used to be 0 (or 1), even outside of the bounds, where the model may not be defined."""

    def get_default(**kwargs):
        opti = asb.Opti()
        with pytest.warns(UserWarning, match="No initial guess") as record:
            x = opti.variable(**kwargs)
        assert record[0].filename == __file__  # At the user's line
        return get_initial_guess(opti, x)

    assert get_default() == 0
    assert get_default(lower=-1, upper=1) == 0
    assert get_default(lower=5, upper=60) == 5
    assert get_default(upper=-2) == -2
    assert get_default(log_transform=True) == 1
    assert get_default(log_transform=True, lower=20) == pytest.approx(20)
    assert get_default(shape=3, lower=np.array([-1, 0, 2])) == pytest.approx(
        [0, 0, 2]
    )

    # A bound that is a parameter
    opti = asb.Opti()
    with pytest.warns(UserWarning, match="Defaulting to 7"):
        x = opti.variable(lower=opti.parameter(7))
    opti.minimize((np.log(x - 6) - 1) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(6 + np.exp(1))


@pytest.mark.parametrize("size", [1e-9, 1, 1.8e8, 1e12])
def test_optimum_does_not_depend_on_units(size):
    """
    `size / x + x / size` has its minimum at x == size. With the scale of 1 that used to be the default, the solver
    stopped at the initial guess for large sizes, and reported success.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=3 * size, log_transform=True)
    opti.minimize(size / x + x / size)
    assert opti.solve(verbose=False)(x) == pytest.approx(size, rel=1e-3)


def test_vector_with_elements_of_different_sizes():
    sizes = np.array([1e-6, 1, 1e9])

    opti = asb.Opti()
    x = opti.variable(
        init_guess=sizes * np.array([10, 3, 0.1]),
        log_transform=True,
        lower=sizes * np.array([1e-3, 2, 1e-3]),
    )
    opti.minimize(np.sum(sizes / x + x / sizes))
    assert opti.solve(verbose=False)(x) / sizes == pytest.approx([1, 2, 1], rel=1e-3)


def test_poorly_scaled_problems():
    """Objectives and constraints with factors that are 1e10 apart"""
    opti = asb.Opti()
    x, y = opti.variable(init_guess=10), opti.variable(init_guess=10)
    opti.minimize(1e5 * x**4 + 1e-5 * y**4)
    assert opti.solve(verbose=False)([x, y]) == pytest.approx([0, 0], abs=1e-2)

    opti.subject_to([x * 1e5 <= 0.9e5, y / 1e5 <= 0.9e-5])
    opti.minimize((1 - x) ** 2 + 100 * (y - x**2) ** 2)
    assert opti.solve(verbose=False)([x, y]) == pytest.approx([0.9, 0.81], abs=1e-4)


### Frozen variables


@pytest.mark.parametrize("freeze_style", ["parameter", "float"])
@pytest.mark.parametrize("by", ["argument", "category", "categories", "all"])
def test_frozen_variables(by, freeze_style):
    """They stay at their initial guess, which must be within their bounds."""
    categories = {
        "argument": [],
        "category": "Wing",
        "categories": ["Wing"],
        "all": "all",
    }
    opti = asb.Opti(
        freeze=categories[by], freeze_style=freeze_style
    )
    frozen = opti.variable(
        init_guess=5, category="Wing", freeze=by == "argument", upper=5
    )
    vector = opti.variable(
        init_guess=2, shape=3, category="Wing", freeze=by == "argument"
    )
    free = opti.variable(init_guess=1)
    opti.minimize((frozen - 3) ** 2 + np.sum(vector**2) + (free - frozen) ** 2)
    sol = opti.solve(verbose=False)

    assert sol(frozen) == 5
    assert sol(vector) == pytest.approx([2, 2, 2])
    assert sol(free) == pytest.approx(1 if by == "all" else 5)
    assert np.is_symbolic(frozen) == (freeze_style == "parameter")

    with pytest.raises(RuntimeError, match="infeasible"):
        opti.variable(init_guess=5, freeze=True, lower=6)


@pytest.mark.parametrize("categories", [["Wing"], "all"])
def test_old_name_of_freeze(categories):
    """`variable_categories_to_freeze` still works, with a warning at the user's line. Both together are an error."""

    def solve(**kwargs):
        opti = asb.Opti(**kwargs)
        wing = opti.variable(init_guess=5, category="Wing")
        free = opti.variable(init_guess=1)
        opti.minimize((wing - 3) ** 2 + (free - wing) ** 2)
        return opti.solve(verbose=False)([wing, free])

    with pytest.warns(DeprecationWarning, match="`variable_categories_to_freeze` is now `freeze`") as record:
        result = solve(variable_categories_to_freeze=categories)
    assert record[0].filename == __file__
    assert result == pytest.approx([5, 1 if categories == "all" else 5])
    assert result == pytest.approx(solve(freeze=categories))
    with pytest.raises(TypeError, match="Give `freeze` alone"):
        asb.Opti(freeze=categories, variable_categories_to_freeze=categories)


def test_invalid_freeze_style():
    opti = asb.Opti(freeze_style="nope")  # ty: ignore[invalid-argument-type]  # On purpose
    with pytest.raises(ValueError, match="freeze_style"):
        opti.variable(init_guess=1, freeze=True)


def test_frozen_variable_from_another_expression():
    """With the style "float", a frozen variable can be any expression."""
    opti = asb.Opti(freeze_style="float")
    x = opti.variable(init_guess=1)
    y = opti.variable(init_guess=2 * x, freeze=True)
    z = opti.variable(init_guess=2 * x, shape=(2, 3), freeze=True)
    opti.minimize((x - 3) ** 2)
    assert opti.solve(verbose=False)(y) == pytest.approx(6)
    assert opti.solve(verbose=False)(z) == pytest.approx(6 * onp.ones((2, 3)))


### `Opti.subject_to()`


def test_constraints_and_their_dual_variables():
    """
    A dual variable says how fast the objective changes with the limit of its constraint. By hand, for x == X and
    x + y == L: d/dX (X**2 + 10 * (L - X)**2) = 2 * 3 - 20 * 2 = -34, and d/dL = 20 * 2 = 40.
    """
    opti = asb.Opti()
    x, y, z = (opti.variable(init_guess=0) for _ in range(3))
    duals = opti.subject_to([x <= 3, x + y == 5, z >= -9])
    opti.minimize(x**2 + 10 * y**2 + z**2)
    sol = opti.solve(verbose=False)
    assert sol([x, y, z]) == pytest.approx([3, 2, 0], abs=1e-6)
    assert np.abs(sol(duals)) == pytest.approx([34, 40, 0], abs=1e-4)

    # The sign of the dual variable of an inequality is positive.
    assert sol(duals[0]) > 0
    dual = opti.subject_to(z >= 2)
    assert opti.solve(verbose=False)(dual) == pytest.approx(4)


@pytest.mark.parametrize("sign", [-1, 1])
def test_bounds_that_are_variables(sign):
    """Of (x + 9)**2 + (h - 3)**2 with abs(x) <= h, the optimum is at x == -6, h == 6. There, d/dx = 6."""
    opti = asb.Opti()
    x, h = opti.variable(init_guess=1), opti.variable(init_guess=2)
    dual = opti.subject_to(opti.bounded(-h, x, h))
    opti.minimize((x - sign * 9) ** 2 + (h - 3) ** 2)
    sol = opti.solve(verbose=False)
    assert sol([x, h]) == pytest.approx([sign * 6, 6])
    assert sol(dual) == pytest.approx(sign * 6)  # Positive at the upper limit


def test_constraints_whose_last_step_moves_their_elements():
    """
    IPOPT gets the rows of such constraints, as from `np.stack(..., axis=-1)`, in the order in which they are computed, without
    a copy in each evaluation. Each element keeps its limits, dual, start of the dual and scale: those of the same problem
    written without the moves, where all duals differ.
    """
    slopes = onp.roll(onp.arange(1, 13), 9).reshape(2, 3, 2) / 4  # The smallest, 1 / 4, at [1, 1, 1]
    limits = onp.arange(1, 13).reshape(2, 3, 2) / 10
    limits_a = onp.array([0.1, 0.2, 0.3])

    def make(moved):
        opti = asb.Opti()
        p = opti.parameter(1.0)
        a = opti.variable(init_guess=onp.zeros(3))
        b, c = (opti.variable(init_guess=onp.zeros((2, 3))) for _ in range(2))
        if moved:
            stack = np.stack([b * slopes[..., 0], c * slopes[..., 1]], axis=-1)
            duals = opti.subject_to([opti.bounded(-p * limits_a[::-1], a[::-1], 1), stack <= p * limits])
        else:
            duals = opti.subject_to([opti.bounded(-p * limits_a, a, 1)])
            duals += opti.subject_to([b * slopes[..., 0] <= p * limits[..., 0], c * slopes[..., 1] <= p * limits[..., 1]])
        goals = onp.arange(15.0)
        opti.minimize(np.sum((a + 1 + goals[:3]) ** 2) + np.sum((b - 2 - goals[3:9].reshape(2, 3)) ** 2) + np.sum((c - 9 - goals[9:].reshape(2, 3)) ** 2))  # fmt: skip
        return opti, p, duals

    def by_element(sol, duals, moved):
        if not moved:
            return onp.concatenate([onp.ravel(sol(d)) for d in duals])
        first, second = sol(duals[0]), sol(duals[1])
        return onp.concatenate([first[::-1], onp.ravel(second[..., 0]), onp.ravel(second[..., 1])])

    results = []
    for moved in (False, True):
        opti, p, duals = make(moved)
        calls = []
        sol = opti.solve(verbose=False, callback=lambda i: calls.append(by_element(opti.value, duals, moved)))
        assert calls[-1] == pytest.approx(by_element(sol, duals, moved), rel=1e-12)
        steps = opti._engine._solver.get_function("nlp_g")
        assert cas.OP_GETNONZEROS not in [steps.instruction_id(k) for k in range(steps.n_instructions())]
        opti.set_initial(sol, initialize_duals=True)
        warm = opti.solve({p: 1.1}, verbose=False)
        sweep = opti.solve_sweep({p: onp.array([0.8, 1.2])}, verbose=False)
        element = "(element [1, 1, 1] of 12" if moved else "limits[..., 1]` (element [1, 1] of 6"
        scale = [entry["size"] for entry in opti.check()["scales"]["constraints"] if element in entry["name"]]
        assert scale == [0.25]
        results.append(([by_element(s, duals, moved) for s in (sol, warm, *sweep)], warm.iterations))
    (expected, n_warm), (duals, n_moved) = results
    assert onp.unique(expected[0]).size == 15
    for result, reference in zip(duals, expected, strict=True):
        assert result == pytest.approx(reference, rel=1e-12)
    assert n_moved == n_warm


def test_constraints_whose_moves_follow_a_transpose():
    """
    `(A @ X)[:, ::-1]` moves its elements twice, by the transpose of a product and by a reversal: it needs no copy either,
    and each element keeps its dual, that of the same problem written without the reversal.
    """
    A = onp.array([[2.0, 1.0, 0.5], [1.0, 3.0, 2.0]])
    limits = onp.arange(1.0, 9.0).reshape(2, 4)

    def solve(moved):
        opti = asb.Opti()
        X = opti.variable(init_guess=onp.zeros((3, 4)))
        product = A @ X
        dual = opti.subject_to(product[:, ::-1] <= limits[:, ::-1] if moved else product <= limits)
        opti.minimize(np.sum((X - onp.arange(12.0).reshape(3, 4) - 5) ** 2))
        sol = opti.solve(verbose=False)
        return opti, sol(dual)[:, ::-1] if moved else sol(dual)

    (opti, moved), (_, plain) = solve(True), solve(False)
    assert len(onp.unique(onp.round(plain, 8))) == plain.size  # All duals differ, so a wrong element would show
    assert moved == pytest.approx(plain, rel=1e-10)
    steps = opti._engine._solver.get_function("nlp_g")
    assert cas.OP_GETNONZEROS not in [steps.instruction_id(k) for k in range(steps.n_instructions())]


def test_constraint_scale():
    """
    `scale=` divides a constraint for the solver. Of 1e-9 * x**2 <= 1e-9, it sees violations as tiny: without a scale, it
    stopped at x == 3.3. Arrays of scales broadcast to each constraint of a list, and the optimum and dual variables stay.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=0.5)
    dual = opti.subject_to(1e-9 * x**2 <= 1e-9, scale=1e-9)
    opti.minimize(-x)
    sol = opti.solve(verbose=False)
    assert sol([x, dual]) == pytest.approx(
        [1, 5e8]
    )  # d(-x) / d(limit) == -1 / (2e-9 * x)
    # The derivative that `opti.check()` shows: 2 * x * 0.5 (the scale of x), without dividing by 1e-9 it was 5e-10
    assert opti.check()["scales"]["constraints"][1]["size"] == pytest.approx(0.5)

    def solve(scale):
        opti = asb.Opti()
        x = opti.variable(init_guess=np.ones((2, 3)))
        duals = opti.subject_to([x >= [[0, 1, 2], [3, 4, 5]], x[0] == 4], scale=scale)
        opti.minimize(np.sum(x**2))
        sol = opti.solve(verbose=False, tolerance=1e-10)
        return [sol(x), *sol(duals)], sol.iterations

    (unscaled, n_unscaled), (scaled, n_scaled) = solve(None), solve([10, 1, 0.1])
    for a, b in zip(unscaled, scaled):
        assert a == pytest.approx(b, abs=1e-6)
    assert unscaled[2] == pytest.approx([-8, -8, -8])
    assert n_unscaled != n_scaled
    with pytest.raises(ValueError, match="positive"):
        opti.subject_to(x >= 0, scale=0)


def test_auto_scale_rocket_from_zero():
    """
    The rocket of the scaling guide from guesses of zero: without `auto_scale`, thrust has a scale of 1 N but reaches 1.6e7 N,
    and with MUMPS, the solve stops at an acceptable level, short of the optimum (with smf-solver, it reaches it). `auto_scale`
    gives altitude, velocity and thrust units from their constraints, and reaches it with MUMPS, too.
    """
    opti = asb.Opti()
    n = 100
    altitude, velocity, mass, thrust = [opti.variable(init_guess=guess, shape=n) for guess in (0, 0, 500e3, 0)]
    dt = 100 / (n - 1)
    opti.subject_to([
        altitude[0] == 0, altitude[-1] == 100e3,
        velocity[0] == 0, mass[0] == 500e3,
        np.diff(altitude) == velocity[:-1] * dt,
        np.diff(velocity) == (thrust[:-1] / mass[:-1] - 9.81) * dt,
        np.diff(mass) == -thrust[:-1] / (300 * 9.81) * dt,
        mass >= 0, thrust >= 0,
    ])  # fmt: skip
    opti.minimize(-mass[-1])
    sol = opti.solve(verbose=False, auto_scale=True, options={"ipopt.linear_solver": "mumps"})
    assert sol.status == "converged"
    assert sol(mass[-1]) == pytest.approx(290_050, rel=1e-4)


@pytest.mark.parametrize("seed, with_runway, drag", [(1, False, 78.54387995539936), (5, True, 303.07477147307276)])
def test_auto_scale_wing_starts(seed, with_runway, drag):
    """
    Two starts of the wing tutorial (`tutorial/wing-optimization.ipynb`, each guess times a random factor in [0.5, 2]) that
    dividing each constraint by its size alone lost (`Infeasible_Problem_Detected`): the weight equality, so divided, weighed
    little against the objective, which IPOPT brought to a slope of 100. `auto_scale` shrinks the objective to slope 1.
    """
    factors = onp.exp(onp.random.default_rng(seed).uniform(onp.log(0.5), onp.log(2), 4))
    density, viscosity, weight_without_wing = 1.23, 1.78e-5, 4940
    opti = asb.Opti()
    aspect_ratio, area, airspeed, weight = [
        opti.variable(init_guess=guess * factor, log_transform=True, upper=100 if i == 2 else None)
        for i, (guess, factor) in enumerate(zip([10, 10, 50, 7000], factors))
    ]
    chord = (area / aspect_ratio) ** 0.5
    pressure = 0.5 * density * airspeed**2
    CL = weight / (pressure * area)
    Re = density * airspeed * chord / viscosity
    friction = 2.05 * 1.2 * 0.074 / Re**0.2 if with_runway else 2 * 1.328 / Re**0.5
    drag_now = pressure * area * (friction + CL**2 / (np.pi * 0.95 * aspect_ratio))
    spar = 8.71e-5 * 3.8 * aspect_ratio**1.5 / 0.12
    opti.subject_to(CL <= 1.2)
    opti.subject_to(weight == weight_without_wing + 45.24 * area + spar * (weight_without_wing * weight * area) ** 0.5)
    if with_runway:
        drag_now = drag_now + pressure * 0.031
        opti.subject_to((2 * weight / (density * area * 1.5)) ** 0.5 <= 22)
    opti.minimize(drag_now)
    sol = opti.solve(verbose=False, auto_scale=True)
    assert sol.status == "converged"
    assert sol(drag_now) == pytest.approx(drag, rel=1e-6)


@pytest.mark.parametrize("guess", [0, 1e-12])
def test_auto_scale_flat_equality(guess):
    """
    `x**2 - 4 == 0` is flat at x = 1e-12: by its slope alone, its size was 2e-12, and the solve failed. An equality's size is
    at least its value at the start, 4, which it must change to its limit.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=guess, scale=1)
    opti.subject_to(x**2 - 4 == 0)
    opti.minimize((x - 3) ** 2)
    assert opti.solve(verbose=False, auto_scale=True)(x) == pytest.approx(2)


def test_auto_scale_row_without_slope():
    """
    From a = b = 0, `a * b == 1e3` has no slope: nothing says the size of its changes, so it stays as written. (Divided by its
    limit, the solve failed.)
    """
    opti = asb.Opti()
    a, b = opti.variable(), opti.variable()
    opti.subject_to([a * b == 1e3, b >= 0])
    opti.minimize(a**2 + b**2)
    assert opti.solve(verbose=False, auto_scale=True)([a, b]) == pytest.approx([1e3**0.5] * 2)


def _problem_of_many_sizes(by_hand=False):
    """
    Constraints of sizes 4e-6 to 5e6, one with a `scale`, an equality, a log-transformed variable and a free one; or, `by_hand`,
    with the scales that `auto_scale` gives them.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1, shape=3)
    y = opti.variable(init_guess=2, log_transform=True)
    z = opti.variable(scale=1e3 if by_hand else None)  # Free: no scale, a guess of 0
    p = opti.parameter(1e3)
    duals = [
        opti.subject_to(1e6 * (x[0] + x[1]) <= 5e6, scale=5e6 if by_hand else None),
        opti.subject_to(1e-6 * x[2] <= 4e-6, scale=4e-6 if by_hand else None),
        opti.subject_to(y * x[0] == 6, scale=6 if by_hand else 10),
        opti.subject_to(z >= p, scale=1e3 if by_hand else None),
    ]
    opti.minimize(np.sum((x - np.array([3, 4, 5])) ** 2) + (y - 2) ** 2 + z**2 / 1e6)
    return opti, [x, y, z], duals, p


@pytest.mark.parametrize(
    "settings",
    [{}, {"exact_hessian": False}, {"detect_simple_bounds": True}, {"on_failure": "best"}],
)
def test_auto_scale_keeps_your_units(settings):
    """
    With `auto_scale`, the optimum, the dual variables and what a callback sees are those of the problem scaled by hand, in
    your units, also with approximated second derivatives, simple bounds, and `on_failure="best"`. (Without either, the solve
    meets `1e-6 * x[2] <= 4e-6` only to 1e-8, at x[2] = 4.01.) A warm start from the solution takes no step.
    """
    opti, variables, duals, _ = _problem_of_many_sizes(by_hand=True)
    expected = opti.solve(verbose=False)([*variables, *duals])
    opti, variables, duals, _ = _problem_of_many_sizes()
    seen = []
    sol = opti.solve(verbose=False, auto_scale=True, callback=lambda i: seen.append(opti.value(variables[2])), **settings)
    assert sol.success
    for a, b in zip(sol([*variables, *duals]), expected):
        assert a == pytest.approx(b, rel=1e-6)
    assert sol(duals[1]) == pytest.approx(2e6, rel=1e-6)  # -d(f) / d(limit), with x[2] = limit / 1e-6
    assert seen[-1] == pytest.approx(sol(variables[2]))
    again = opti.solve(verbose=False, auto_scale=True, warm_start=sol, **settings)
    assert again.iterations <= 2
    assert again(variables[2]) == pytest.approx(1e3, rel=1e-8)


def test_auto_scale_solves_again_without_building(tmp_path):
    """
    The sizes are parameters of the solve: with other parameter values, it doesn't build the problem again. A checkpoint is
    in your units.
    """
    opti, variables, _, p = _problem_of_many_sizes()
    opti.solve(verbose=False, auto_scale=True)
    engine = opti._engine
    sol = opti.solve({p: 1e5}, verbose=False, auto_scale=True)
    assert opti._engine is engine
    assert sol(variables[2]) == pytest.approx(1e5)
    path = tmp_path / "checkpoint.npz"
    sol = opti.solve(verbose=False, auto_scale=True, checkpoint=path)
    saved = onp.load(path)
    [name] = [name for name in saved["variables"] if name.startswith("z")]
    assert saved[name] == pytest.approx(1e3)


@pytest.mark.parametrize("container", [list, tuple, iter, lambda x: (c for c in x)])
def test_constraints_in_any_container(container):
    """Those from a generator used to be dropped without a message."""
    opti = asb.Opti()
    x = opti.variable(init_guess=5, shape=3)
    opti.subject_to(container([x[0] >= 1, x[1] >= 2, [x[2] >= 3, x <= 9]]))
    opti.minimize(np.sum(x))
    assert opti.solve(verbose=False)(x) == pytest.approx([1, 2, 3])


def test_the_same_constraint_twice_in_a_list():
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    y = opti.variable(init_guess=1)
    opti.minimize(x**2 + y**2)
    opti.subject_to([x + y >= 1, y >= 0.2, x + y >= 1])
    assert opti.solve(verbose=False)([x, y]) == pytest.approx([0.5, 0.5])


def test_constraints_without_variables():
    """Those that hold have no effect. Those that do not can never be solved."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    p = opti.parameter(1)
    assert opti.subject_to([5 > 3, True, p <= 2]) == [None, None, None]
    assert opti.subject_to(np.array([1, 2]) > 0) is None
    for constraint in (5 < 3, np.array([1, 2]) > 1, p >= 2):
        with pytest.raises(RuntimeError, match="always evaluates False"):
            opti.subject_to(constraint)
    with pytest.raises(TypeError, match="constraint"):
        opti.subject_to("x >= 5")
    with pytest.raises(TypeError, match="bounded"):  # Neither limit had an effect
        opti.subject_to(-1 <= (x <= 1))
    opti.minimize((x - 3) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(3)


def test_constraints_on_parameters_are_checked_when_solving():
    """These used to be checked only when declared, so that solves with other values ignored them."""
    opti = asb.Opti()
    p = opti.parameter(1)
    frozen = opti.variable(init_guess=1, freeze=True, upper=3)
    x = opti.variable(init_guess=1)
    opti.subject_to([x >= 0, p <= 2, opti.bounded(0, p, 2)])
    opti.minimize((x - p * frozen) ** 2)

    assert opti.solve({p: 2}, verbose=False)(x) == pytest.approx(2)
    with pytest.raises(RuntimeError, match="infeasible") as error:
        opti.solve({p: 2.5, frozen: 4}, verbose=False)
    assert "give it to `opti.check()`" in str(error.value)
    assert "`p <= 2` (test_opti.py:" in str(error.value)
    assert "`opti.bounded(0, p, 2)` (test_opti.py:" in str(error.value)
    assert "`frozen (upper bound)` (test_opti.py:" in str(error.value)

    # They are infeasible points of a sweep.
    get_values = opti.solve_sweep(
        {p: np.array([3, 1, 2]), frozen: 1}, verbose=False
    )
    assert get_values(x) == pytest.approx([np.nan, 1, 2], nan_ok=True)


def test_violated_constraints_on_parameters_in_other_methods():
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=1)
    opti.subject_to([x >= 0, p <= 2])
    opti.minimize((x - p) ** 2)
    opti.set_value(p, 5)
    for method in (opti.solve, opti.solve_multistart, opti.explain_infeasibility):
        with pytest.raises(RuntimeError, match="p <= 2"):
            method()
    (sol,) = opti.solve_multistart(
        n_starts=2, verbose=False, parameter_mapping={p: 2}
    )
    assert sol(x) == pytest.approx(2)


def test_ignored_constraints_on_parameters():
    opti = asb.Opti(ignore_violated_parametric_constraints=True)
    p = opti.parameter(1)
    x = opti.variable(init_guess=1)
    opti.subject_to(p <= 2)
    opti.minimize((x - p) ** 2)
    assert opti.solve({p: 5}, verbose=False)(x) == pytest.approx(5)


### Objectives and parameters


def test_maximize():
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.maximize(5 - (x - 3) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(3)
    opti.minimize((x - 4) ** 2)  # Replaces it
    assert opti.solve(verbose=False)(x) == pytest.approx(4)


def test_parameters():
    """Their values are numbers or arrays, given at once, later, or for a solve."""
    opti = asb.Opti()
    p = opti.parameter(5)
    vector = opti.parameter([1, 1])
    same = opti.parameter(2, shape=2)
    x = opti.variable(init_guess=1, shape=2)
    opti.minimize(np.sum((x - p - vector * same) ** 2))

    assert opti.solve(verbose=False)(x) == pytest.approx([7, 7])
    opti.set_value(p, 10)
    assert opti.solve(verbose=False)(x) == pytest.approx([12, 12])
    sol = opti.solve({p: 0, vector: [2, 3]}, verbose=False)
    assert sol(x) == pytest.approx([4, 6])
    assert sol(vector) == pytest.approx([2, 3])
    assert opti.solve({vector: 4}, verbose=False)(x) == pytest.approx([18, 18])

    # This used to talk about cached solutions.
    with pytest.raises(RuntimeError, match="2 element.* 5 element"):
        opti.solve({vector: np.ones(5)}, verbose=False)
    with pytest.raises(TypeError, match="`parameter_mapping` must be parameters"):
        opti.solve({"p": 1}, verbose=False)  # ty: ignore[invalid-argument-type]  # On purpose

    # As for any array, this changes only what `vector` stands for from here on
    vector[0] = 3
    opti.set_value(p, 0)
    assert opti.value(vector) == pytest.approx([3, 4])  # With the parameter of the last solve
    assert opti.initial()(vector) == pytest.approx([3, 1])
    assert opti.solve(verbose=False)(x) == pytest.approx([2, 2])


def test_a_value_for_one_solve_holds_only_for_it():
    """The parameter used to keep it, so that later solves used it, too. The solution and `opti.value()` know it."""
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=1, upper=10)
    opti.subject_to(x >= p)
    opti.minimize(x**2)

    sols = [
        opti.solve({p: 3}, verbose=False),
        *opti.solve_sweep({p: np.array([2, 4])}, verbose=False),
    ]
    opti.check({p: 5}), opti.explain_infeasibility({p: 5})
    assert opti.value(x * p) == pytest.approx(4 * 4)
    with pytest.raises(RuntimeError, match="Solver failed") as error:
        opti.solve({p: 12}, verbose=False)
    assert "give it to `opti.check()`" in " ".join(error.value.__notes__)
    assert opti.value(p) == 12
    assert not opti.explain_infeasibility({p: 12})["feasible"]
    assert opti.check({p: np.nan})["problems"]

    assert opti.initial()(p) == 1
    assert opti.explain_infeasibility()["feasible"]
    assert not opti.check()["problems"]
    sols.append(opti.solve(verbose=False))
    for sol, value in zip(sols, [3, 2, 4, 1]):
        assert sol([p, x, x * p]) == pytest.approx([value, value, value**2])
        assert sol.sensitivity(p) == pytest.approx(2 * value)
        assert sol.sensitivity_report()["parameters"][0]["value"] == value


def test_held_choices_are_made_where_the_solver_starts():
    """
    `hold()` chooses at the initial guess as it is now, also for formulas made before `set_initial()`. If the initial guess
    changes after the choice, the solve warns before it starts, and only once for each change.
    """
    from aerosandbox.numpy._dispatch import hold

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    y = 2 * x
    opti.set_initial(x, -1.0)
    assert not hold(lambda y: y > 0, y, message="whether 2x is positive")

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    assert hold(lambda y: y > 0, 2 * x, message="whether 2x is positive")
    opti.minimize((x - 1) ** 2)
    opti.set_initial(x, -1.0)
    with pytest.warns(UserWarning, match="whether 2x is positive. The model was built") as caught:
        opti.solve(verbose=False)
    assert caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opti.solve(verbose=False)  # At the solution, x = 1: the same choice
        opti.set_initial(x, 2.0)
        opti.solve(verbose=False)


def test_held_choices_are_checked_with_one_function_until_the_problem_changes():
    """Each solve checks them at its solution: with the function of the solve before, until `subject_to()`."""
    from aerosandbox.numpy._dispatch import hold

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    assert hold(lambda y, z: y < z, 2 * x, x + 3, message="whether 2x is less than x + 3")
    opti.minimize((x - 2) ** 2)
    opti.solve(verbose=False)
    [function] = [kept[-1] for kept in opti._evaluators.values()]
    opti.solve(verbose=False)
    assert [kept[-1] for kept in opti._evaluators.values()] == [function]
    opti.subject_to(x >= 4)
    assert not opti._evaluators
    with pytest.warns(UserWarning, match="whether 2x is less than x \\+ 3"):
        assert opti.solve(verbose=False)(x) == pytest.approx(4)  # Where the choice is the other one
    assert len(opti._evaluators) == 1


def test_held_choices_built_on_their_arrays_warn_at_the_solve_if_the_problem_uses_them_else_when_read():
    """
    With `built_on_args=True` (as the modes of `get_modes()`), a choice whose arrays neither the objective nor a constraint
    uses changes nothing that the solver solves: the solve warned all the same, as for modes that were only printed. Now
    reading what was built on it warns instead, once for each choice and solution; reading anything else says nothing.
    """
    from aerosandbox.numpy._dispatch import hold

    read = "What you read at this solution was built on choices of the model.*whether 2x - 1 is positive"
    for uses_it in (False, True):
        opti = asb.Opti()
        x = opti.variable(init_guess=1.0)
        y = 2 * x - 1
        positive = hold(lambda y: y > 0, y, message="whether 2x - 1 is positive", built_on_args=True)
        assert positive
        built = 3 * (y if positive else -y)  # 3 |y|, as the choice holds it
        opti.minimize((x + 1) ** 2 + (built if uses_it else 0))  # At the optimum, x = -4 or -1: y < 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sol = opti.solve(verbose=False)
        assert any("whether 2x - 1 is positive" in str(w.message) for w in caught) == uses_it
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sol(x) == pytest.approx(-4) and sol(y) == pytest.approx(-9)  # (What it was decided from is right)
        opti.minimize((x + 1) ** 2)
        sol = opti.solve(verbose=False)
        assert sol(x) == pytest.approx(-1)
    with pytest.warns(UserWarning, match=read) as caught:
        assert sol(built) == pytest.approx(-9)  # Built on y > 0: 3 |y| would be 9
    assert len(caught) == 1 and caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol(built), opti.value(built)  # Once for each solution
        sol(x)
    # Other readers of a solution (they said nothing): its sensitivities, `opti.debug`, and checks of the results
    from aerosandbox.numpy._dispatch import check_at_solution

    check_at_solution(lambda b: None, built)  # As a model checks its results in `validity_report()`
    readers = [lambda sol: sol.sensitivity_to(y, of=built), lambda sol: sol.opti.debug.value(built)]
    for read in [*readers, lambda sol: sol.validity_report()]:
        sol = opti.solve(verbose=False)
        with pytest.warns(UserWarning, match="What you read at this solution"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)  # (Of `opti.debug`)
                read(sol)

    ### In a sweep, one warning for the runs whose reads meet such choices; none for a solution where it is the same
    p = opti.parameter(1.0)
    opti.minimize((x - p) ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sweep = opti.solve_sweep({p: np.array([1.0, -1.0, 2.0, -2.0])}, verbose=False)
        sweep(x), sweep[0](built)
    with pytest.warns(UserWarning, match="What you read at 2 of the 4 solutions") as caught:
        sweep(built)
    assert len(caught) == 1


def test_held_choices_warn_once_for_all_runs_of_a_sweep_or_a_multistart():
    """
    Each solve of `solve_sweep()` and `solve_multistart()` warned on its own, with advice that sent a user to a worse
    optimum (build again with the solution as the initial guess of their variables only). Now one warning says which
    runs, how to check them (with all of the solution, duals too), where to read more, and the choices last.
    """
    from aerosandbox.numpy._dispatch import hold

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    p = opti.parameter(1.0)
    assert hold(lambda y: y > 0, x, message="whether x is positive")
    opti.minimize((x - p) ** 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opti.solve_sweep({p: np.array([1.0, -1.0, 2.0, -2.0])}, verbose=False)
    [message] = [str(w.message) for w in caught if "initial guess" in str(w.message)]
    assert "at the solutions of runs 2, 4 of 4 they would be made otherwise" in message
    assert "`opti.set_initial(sol, initialize_duals=True)`" in message and "#sec-held-choices" in message
    assert message.endswith("The choices: whether x is positive.")

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    assert hold(lambda y: y > 0, x, message="whether x is positive")
    opti.minimize((x**2 - 4) ** 2 + x)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        optima = opti.solve_multistart(spread=3, verbose=False)
    assert optima[0](x) == pytest.approx(-2.03, abs=0.01)
    [message] = [str(w.message) for w in caught if "initial guess" in str(w.message)]
    starts = [run["start"] for run in optima.runs if run["optimum"] == 0]
    assert f"at the solutions from {len(starts)} of the 20 starts ({', '.join(starts)}; optimum 0 of the result)" in message


def test_a_start_before_the_build_makes_the_held_choices_there():
    """
    The advice of the warning of held choices: build again, with `opti.set_initial(sol, initialize_duals=True)` as the
    first line. An unknown that an analysis makes in the build, at its own guess, then starts at the solution, so its
    choice is made there, and the solve warns of nothing. That call raised an error; after the build, it warns again.
    """
    from aerosandbox.numpy._dispatch import hold

    def build(start=None):
        opti = asb.Opti()
        if start is not None:
            opti.set_initial(start, initialize_duals=True)
        x = opti.variable(init_guess=0.0)  # The design, without a name: by its code and line
        opti.subject_to(x == 3)
        y = opti.variable(init_guess=0.0)  # As an analysis's unknown, at its own guess
        opti.subject_to(y == x)
        k = 2 if hold(lambda v: bool(v > 1), y, message="whether y is beyond 1") else 1
        opti.minimize((k * y) ** 2)
        return opti, y

    opti, y = build()
    with pytest.warns(UserWarning, match=r"as the first line after `opti = asb.Opti\(\)`"):
        sol = opti.solve(verbose=False)
    again, y_again = build(sol)
    assert again.initial()(y_again) == sol(y)  # Where the choice is made
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol_again = again.solve(verbose=False)
    assert sol_again(y_again) == pytest.approx(3)
    assert onp.array_equal(again.initial()(again.lam_g), sol(opti.lam_g))
    late, _ = build()
    late.set_initial(sol, initialize_duals=True)
    with pytest.warns(UserWarning) as caught:  # And that of the solution
        late.solve(verbose=False)
    assert any("changed after the model made these choices" in str(w.message) for w in caught)


def test_the_advice_of_held_choices_settles_a_script_in_one_more_run(tmp_path, monkeypatch):
    """
    The guide's FAR 23 example as a script that saves its solution, into which the user puts the advised line: its
    variable without a name moves down a line, and is found by its code and file, so the second run makes its choice
    at the first one's solution, and gives the lighter design without a warning. So also as a cell of a notebook, whose
    file is another one each time that it runs. (Found by its line alone, it kept its guess and warned three times.)
    """
    import linecache
    import runpy

    script = textwrap.dedent(
        """
        import aerosandbox as asb
        from aerosandbox.library.regulations.far_part_23 import limit_load_factors
        import aerosandbox.tools.units as u

        opti = asb.Opti()
        {start}weight = opti.variable(init_guess=2000, lower=1000)  # lb, gross weight
        load_factor, _ = limit_load_factors(weight * u.lbm)
        opti.subject_to(weight >= 4000 + 0.05 * load_factor * weight)
        opti.minimize(weight)
        sol = opti.solve(verbose=False)
        sol.save("run.npz")
        """
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ipykernel_42").mkdir()  # Where IPython puts the cells of a notebook
    for first, second in [("design.py", "design.py"), ("ipykernel_42/1234.py", "ipykernel_42/5678.py")]:
        (tmp_path / first).write_text(script.format(start=""))
        with pytest.warns(UserWarning, match=r"as the first line after `opti = asb.Opti\(\)`"):
            heavy = runpy.run_path(str(tmp_path / first))
        (tmp_path / second).write_text(script.format(start='opti.set_initial("run.npz", initialize_duals=True)\n'))
        linecache.checkcache()  # As in a new process
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            light = runpy.run_path(str(tmp_path / second))
        assert heavy["sol"](heavy["weight"]) - light["sol"](light["weight"]) == pytest.approx(27, abs=1)

    ### A file named like a cell, but outside of such a folder, is a file of its own: this start fits nothing there
    (tmp_path / "2025.py").write_text(script.format(start='opti.set_initial("run.npz", initialize_duals=True)\n'))
    with pytest.raises(ValueError, match="does not fit"):
        runpy.run_path(str(tmp_path / "2025.py"))


def test_checks_warn_once_for_all_runs_of_a_sweep_or_a_multistart():
    """
    A check of the results (`np._dispatch.check_at_solution()`) warned once for each run of a sweep where it found
    something, as its text had that run's numbers. Now once for each finding of the check, with its runs and the numbers
    of the last. A check of numbers warns at once; in a problem (`along`), not again at the solution, and
    `validity_report()` lists it.
    """
    from aerosandbox.numpy._dispatch import check_at_solution

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    p = opti.parameter(1.0)
    check_at_solution(lambda x: f"x is {float(x):.1f}" if x > 1.5 else None, x)
    opti.minimize((x - p) ** 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opti.solve_sweep({p: np.array([1.0, 2.0, 3.0, 4.0])}, verbose=False)
    assert [str(w.message) for w in caught if "x is" in str(w.message)] == [
        "At the solutions of runs 2 to 4 of 4, with the numbers of the last: x is 4.0"
    ]

    # Two findings of one check, in other runs: each with its own runs, as in the crossing and the neck of a wing
    opti = asb.Opti()
    x = opti.variable(init_guess=0.0)
    p = opti.parameter(0.0)
    check_at_solution(lambda x: {"high": "x is high" if x > 1.5 else None, "low": "x is low" if x < -0.5 else None}, x)
    opti.minimize((x - p) ** 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sweep = opti.solve_sweep({p: np.array([0.0, 2.0, -1.0, 0.0])}, verbose=False)
    assert [str(w.message) for w in caught if "x is" in str(w.message)] == [
        "At the solution of run 2 of 4: x is high", "At the solution of run 3 of 4: x is low"
    ]
    assert sweep[1].validity_report()["wrong"] == ["x is high"]

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    check_at_solution(lambda x: "x is negative" if x < 0 else None, x)
    opti.minimize((x**2 - 4) ** 2 + x)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        optima = opti.solve_multistart(spread=3, verbose=False)
    starts = [run["start"] for run in optima.runs if run["optimum"] == 0]
    assert [str(w.message) for w in caught if "x is" in str(w.message)] == [
        f"At the solutions from {len(starts)} of the 20 starts ({', '.join(starts)}): x is negative"
    ]

    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    with pytest.warns(UserWarning, match="^the part of numbers is wrong$"):
        check_at_solution(lambda a: "the part of numbers is wrong", np.array(2.0), along=[x])
    opti.minimize(x**2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sol = opti.solve(verbose=False)
    assert sol.validity_report()["wrong"] == ["the part of numbers is wrong"]


def test_a_failed_solve_raises_a_solve_error():
    """It printed as `aerosandbox.optimization.opti._SolveFailed`, a private name. It pickles, for other processes."""
    import pickle

    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.subject_to([x >= 2, x <= 1])
    with pytest.raises(asb.Opti.SolveError, match="Solver failed") as error:
        opti.solve(verbose=False)
    assert isinstance(error.value, RuntimeError)
    assert f"{type(error.value).__module__}.{type(error.value).__qualname__}" == "aerosandbox.optimization.opti.Opti.SolveError"
    assert type(pickle.loads(pickle.dumps(error.value))) is asb.Opti.SolveError


def test_set_value_of_a_variable():
    """It would only change the initial guess."""
    opti = asb.Opti()
    x = opti.variable(init_guess=np.ones(3))
    with pytest.raises(TypeError, match="use `opti.set_initial"):
        opti.set_value(x[0], 3)


def test_an_opti_cannot_be_copied():
    with pytest.raises(TypeError, match="Make the problem again"):
        copy.copy(asb.Opti())


def test_variables_of_another_opti():
    """The error says whether their `Opti` is another one, or no longer exists, as when a function dropped it."""
    import gc

    other = asb.Opti()
    x = other.variable(init_guess=1)
    opti = asb.Opti()
    opti.minimize(x**2)
    with pytest.raises(ValueError, match=r"variables of another `Opti`: .*Substitute its solution"):
        opti.solve(verbose=False)
    del other
    gc.collect()
    opti.minimize(x**2 + 1)
    with pytest.raises(ValueError, match=r"variables of an `Opti` that no longer exists: .*`sol\(airplane\)`"):
        opti.solve(verbose=False)

    # Parameters are named as such
    other = asb.Opti()
    p, y = other.parameter(value=2), other.variable(init_guess=1)
    for objective, kind in [(p**2, "parameters"), ((p * y) ** 2, "variables and parameters")]:
        opti = asb.Opti()
        opti.minimize(objective)
        with pytest.raises(ValueError, match=rf"depends on {kind} of another `Opti`: "):
            opti.solve(verbose=False)
    # Nor can it set their values, which said to pass what `opti.parameter()` returned
    opti = asb.Opti()
    opti.minimize(opti.variable(init_guess=1) ** 2)
    for set_value in (lambda: opti.solve({p: 5}, verbose=False), lambda: opti.set_initial(y, 3)):
        with pytest.raises(TypeError, match="is of another `Opti`, or of one that no longer exists: set its value there"):
            set_value()


### `Opti.solve()`


def test_failed_solves():
    """By default, they raise an error with advice. With `on_failure="last"`, there is a result and a warning."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    opti.subject_to([x >= 10, x <= 5])
    opti.minimize(x)
    with pytest.raises(RuntimeError) as error:
        opti.solve(verbose=False)
    assert "explain_infeasibility" in error.value.__notes__[0]
    with pytest.warns(UserWarning, match="Optimization failed"):
        sol = opti.solve(verbose=False, on_failure="last")
    assert not sol.success
    assert np.isfinite(sol(x))

    with pytest.raises(ValueError, match="on_failure"):  # Was: UnboundLocalError
        opti.solve(verbose=False, on_failure="return-last")  # ty: ignore[invalid-argument-type]

    # The old name, with its old values, still works
    for old, new in [("return_last", "last"), ("return_best", "best")]:
        with pytest.warns(DeprecationWarning, match=f"is now `on_failure='{new}'`") as caught:
            old_sol = opti.solve(verbose=False, behavior_on_failure=old)  # ty: ignore[invalid-argument-type]
        assert caught[0].filename == __file__  # At the line that gives it
        with pytest.warns(UserWarning, match="Optimization failed"):
            new_sol = opti.solve(verbose=False, on_failure=new)  # ty: ignore[invalid-argument-type]
        assert not old_sol.success and old_sol(x) == new_sol(x)
    with pytest.raises(TypeError, match="its old spelling"):
        opti.solve(verbose=False, on_failure="last", behavior_on_failure="return_last")


def test_solver_limits_and_options():
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.minimize((x - 1) ** 4)

    def solve_failing(**kwargs):
        with pytest.warns(UserWarning, match="Optimization failed"):
            return opti.solve(verbose=False, on_failure="last", **kwargs)

    sol = solve_failing(max_iter=3)
    assert (sol.iterations, sol.status) == (3, "iteration_limit")
    assert solve_failing(max_runtime=1e-9).status == "time_limit"
    assert solve_failing(options={"ipopt.max_iter": 2}).iterations == 2

    loose = opti.solve(verbose=False, tolerance=1e-2)
    tight = opti.solve(verbose=False, tolerance=1e-10)
    assert abs(tight(x) - 1) < abs(loose(x) - 1)
    assert tight.stats()["n_call_nlp_hess_l"] > 0
    approximate = opti.solve(verbose=False, exact_hessian=False, tolerance=1e-10)
    assert approximate.stats().get("n_call_nlp_hess_l", 0) == 0
    assert approximate(x) == pytest.approx(tight(x), abs=1e-2)

    opti.subject_to(x >= 2)  # The barrier strategy matters only with inequalities
    adaptive, monotone = [
        opti.solve(verbose=False, options={"ipopt.mu_strategy": s})
        for s in ("adaptive", "monotone")
    ]
    assert adaptive(x) == pytest.approx(monotone(x)) == pytest.approx(2)
    assert adaptive.iterations != monotone.iterations


def test_simple_bounds_of_functions_with_jumps():
    """CasADi takes this for a limit of `x`, and drops it: https://github.com/casadi/casadi/issues/4443"""
    opti = asb.Opti()
    x = opti.variable(init_guess=0.5)
    opti.subject_to(np.floor(x) <= 1.5)
    opti.minimize((x - 3) ** 2)
    with pytest.raises(RuntimeError, match="Solver failed"):
        opti.solve(verbose=False, detect_simple_bounds=True)


@pytest.mark.parametrize(
    "objective", [np.max, np.linalg.norm, lambda x: np.sum(x[:100]) / np.sum(x[100:])]
)
def test_dense_second_derivatives(objective):
    """CasADi needs a minute to prepare them for 600 variables, and hours for some thousand."""
    symbol, no_parameters = cas.MX.sym("x", 200), cas.MX.sym("p", 0)
    x = from_casadi(symbol, np.linspace(1, 2, 200))
    f, g = to_casadi(objective(x) ** 3), to_casadi(np.diff(x) * x[1:])
    hessian = _get_hessian_options(f, g, symbol, no_parameters)["hess_lag"]
    factors = [cas.MX.sym("f"), cas.MX.sym("g", 199)]
    expected = cas.hessian(factors[0] * f + cas.dot(factors[1], g), symbol)[0]
    expected = cas.Function("hessian", [symbol, *factors], [cas.triu(expected)])
    point = np.linspace(0.5, 0.9, 200) ** 2, 0.7, np.linspace(-1, 1, 199)
    assert hessian(point[0], [], *point[1:]).full() == pytest.approx(
        expected(*point).full(), rel=1e-12, abs=1e-12
    )

    opti = asb.Opti()
    x = opti.variable(init_guess=np.linspace(1, 2, 300))
    opti.minimize((objective(x) - 1) ** 2 + np.sum((x - 1) ** 2))
    start = time.process_time()
    opti.solve(verbose=False)
    assert time.process_time() - start < 1  # 3 s with CasADi's own


@pytest.mark.parametrize("option", ["expand", "detect_simple_bounds"])
def test_other_forms_of_the_problem(option):
    opti = asb.Opti()
    x = opti.variable(init_guess=1, shape=3, upper=2)
    opti.subject_to(np.sum(x) == 5)
    opti.minimize(np.sum(np.exp(-x * np.array([1, 2, 3]))))
    expected = opti.solve(verbose=False)(x)
    assert np.max(expected) <= 2 + 1e-6
    settings: dict[str, Any] = {option: True}
    assert opti.solve(verbose=False, **settings)(x) == pytest.approx(expected)


def test_expand_keeps_the_steps_that_casadi_cannot_expand():
    """
    `expand=True` expands all but linear solves and functions of Python, which CasADi has no scalar form of, also
    where one takes what another gives. Before, CasADi stopped with "eval_sx not defined for LinsolQr".
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=np.array([1.0, 2.0]))
    y = np.linalg.solve(np.stack([np.stack([2 + x[0], x[1]]), np.stack([x[1], 3 + x[0]])]), np.array([1.0, 2.0]))
    z = asb.black_box(lambda a: (a[0] - 3) ** 2 + (a[1] + 1) ** 2, n_in=[2])(np.exp(y))
    w = np.linalg.solve(np.stack([np.stack([2 + z, x[0]]), np.stack([x[0], 3 + x[1] ** 2])]), y)
    opti.minimize(np.sum(w**2) + 0.1 * z + np.sum(x**2))
    opti.subject_to(x[0] + y[1] >= 0.5)
    expected = opti.solve(verbose=False)(x)
    assert opti.solve(verbose=False, expand=True)(x) == pytest.approx(expected, rel=1e-6)


def test_verbose(capfd):
    opti = asb.Opti()
    x = opti.variable(init_guess=10)
    # The first step goes to a negative x, where the logarithm is NaN.
    opti.minimize(x - np.log(x))
    opti.solve(verbose=False)
    assert capfd.readouterr() == ("", "")
    opti.solve()
    output = "".join(capfd.readouterr())
    assert "NaN detected" in output and "Optimal Solution Found" in output


def test_callback(new_solvers):
    """It sees each iteration, but only of the solve that got it."""
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.minimize((x - 1) ** 4)

    calls = []
    sol = opti.solve(
        verbose=False, callback=lambda i: calls.append((i, opti.value(x)))
    )
    n = sol.iterations
    assert [i for i, _ in calls] == list(range(n + 1))
    assert (calls[0][1], calls[-1][1]) == (5, pytest.approx(sol(x)))

    opti.solve(verbose=False)
    opti.minimize((x - 2) ** 2)
    opti.solve(verbose=False)
    assert len(calls) == n + 1

    ### An error in it comes out as it is, and stops the solver.
    with pytest.raises(ZeroDivisionError):
        opti.solve(verbose=False, callback=lambda i: 1 / 0)
    assert opti.value(x) == 5  # Where it stopped: the start

    ### The solver is kept for the next solve, but not the callback: it often refers to the `Opti`.
    def solve_twice():
        opti = asb.Opti()
        x = opti.variable(init_guess=5)
        opti.minimize((x - 1) ** 4)
        for _ in range(2):
            opti.solve(verbose=False, callback=lambda i: opti.value(x))
        return weakref.ref(opti)

    n_solvers = len(new_solvers)
    reference = solve_twice()
    assert len(new_solvers) == n_solvers + 1
    assert reference() is None


def test_value_is_where_the_solver_is(capsys):
    """
    `opti.value()`, and the methods of `sol` that `Opti` has, are at one point: the initial guess before any solve, the
    newest iterate during one, and where it ended after one, also if it failed or the problem changed since, with the
    parameters that the solver used. So are `opti.success`, `opti.status`, `opti.iterations` and
    `opti.objective`. `opti.debug` is the same point, with a warning.
    """
    opti = asb.Opti()
    span = opti.variable(init_guess=4, lower=1)
    p = opti.parameter(2)
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=1) for y in (0, span / 2)])
    airplane = asb.Airplane(wings=[wing])
    opti.minimize((span - 3 * p) ** 4)

    # Before a solve: the initial guess, with the parameters as they are
    assert opti.value(span * p) == opti.initial()(span * p) == 8
    assert opti.value(airplane).wings[0].span() == pytest.approx(4)
    assert opti.objective == opti.value(opti.f) == 16  # The statistics, as `opti.stats()`, don't exist yet
    for name in ["success", "status", "iterations"]:
        with pytest.raises(RuntimeError, match="no statistics"):
            getattr(opti, name)

    # In a callback: each iterate, with the parameters that the solver uses
    seen = []

    def record(iteration):
        seen.append((opti.value(opti.f), opti.value(p), opti.value(airplane)))

    sol = opti.solve({p: 1}, verbose=False, callback=record)
    objectives, parameters, airplanes = map(list, zip(*seen))
    spans = [plane.wings[0].span() for plane in airplanes]
    assert len(seen) > 3 and set(parameters) == {1}
    assert objectives == pytest.approx(sol.stats()["iterations"]["obj"], rel=1e-9)  # As the solver reports them
    assert objectives == pytest.approx([(s - 3) ** 4 for s in spans], rel=1e-9)
    assert spans[0] == 4 and spans[-1] == pytest.approx(sol(span))

    # After it: where it ended, with the parameters that it used, also after they or the problem changed
    opti.set_value(p, 3)
    opti.subject_to(span <= 2)
    assert opti.value([span, p]) == pytest.approx([sol(span), 1])
    assert opti.initial()(p) == 3
    assert opti.violation["value"] == pytest.approx(sol(span) - 2)  # Of the constraint added since

    # In a callback of a later solve, too, the statistics are of the solve so far, so the multipliers are fitted
    running, now = [], []

    def look(iteration):
        running.append(opti.stats())
        now.append((opti.success, opti.status, opti.iterations, opti.objective))
        if iteration == 1:
            assert opti.explain(span)["multipliers"] == "fitted"

    again = opti.solve(verbose=False, callback=look)
    objectives = again.stats()["iterations"]["obj"]
    assert now == [(False, "running", i, pytest.approx(f, rel=1e-9)) for i, f in enumerate(objectives)]
    assert running[-1]["iterations"]["obj"] == pytest.approx(again.stats()["iterations"]["obj"], rel=1e-9)
    assert running[-1]["violation"] == pytest.approx(again.stats()["violation"], abs=1e-12)

    # Stopped by an error of the callback: the newest iterate, with the statistics up to it
    with pytest.raises(ZeroDivisionError):
        opti.solve(verbose=False, callback=lambda i: 1 / 0 if i == 2 else None)
    assert (opti.status, opti.iterations, opti.success) == ("interrupted", 2, False)
    assert opti.objective == opti.value(opti.f) == pytest.approx(opti.stats()["iterations"]["obj"][-1], rel=1e-9)
    assert opti.explain(span)["multipliers"] == "fitted"

    # After a failed solve: where it stopped
    opti.subject_to(span >= 2.5)
    last = []
    with pytest.raises(RuntimeError, match="Solver failed"):
        opti.solve(verbose=False, max_iter=5, callback=lambda i: last.append(opti.value(span)))
    assert opti.value(span) == last[-1] and not opti.success and opti.status == "iteration_limit"
    with pytest.warns(UserWarning, match="Optimization failed"):
        returned = opti.solve(verbose=False, max_iter=5, on_failure="last")
    assert opti.value(span) == returned(span) and opti.objective == returned.objective
    assert opti.stats() is returned.stats() and opti.iterations == returned.iterations == 5

    # `opti.debug` is the same point, with a warning at the user's line
    with pytest.warns(DeprecationWarning, match=r"`opti\.value\(x\)` is `opti\.debug\.value\(x\)`") as warned:
        debug = opti.debug
    assert [w.filename for w in warned if w.category is DeprecationWarning] == [__file__]
    assert debug(span) == opti.value(span) and debug.stats() is opti.stats()
    assert str(debug.violation) == str(opti.violation)
    assert str(debug.validity_report()) == str(opti.validity_report())
    assert str(debug.explain(span)) == str(opti.explain(span))
    debug.show_infeasibilities()
    printed = capsys.readouterr().out
    opti.show_infeasibilities()
    assert capsys.readouterr().out == printed != ""


@pytest.mark.parametrize("solves_before", [0, 1])
@pytest.mark.parametrize("error, raised", [(KeyboardInterrupt, KeyboardInterrupt), (ValueError, RuntimeError)])
def test_a_solve_interrupted_without_a_callback_is_at_its_start(solves_before, error, raised):
    """
    Without a callback or checkpoint, the newest iterate of a solve that Ctrl-C or an error of the model stopped is not
    known: `opti.value()` and the statistics are at the start of that solve, "Interrupted", never at an older solve.
    """
    opti = asb.Opti()
    p = opti.parameter(1.0)
    x = opti.variable(init_guess=0.5)
    is_solving = []

    def box(y):
        if is_solving:
            raise error  # An error of the model, or Ctrl-C while it runs
        return y

    opti.minimize((x - p) ** 2 + 1e-3 * asb.black_box(box)(x))
    if solves_before:
        opti.solve(verbose=False)  # Ends at x = 1 with p = 1, and succeeds
        assert opti.success and opti.value(x) == pytest.approx(1, abs=1e-3)
    is_solving.append(True)
    with pytest.raises(raised):
        opti.solve({p: 3}, verbose=False)
    assert (opti.success, opti.status, opti.iterations) == (False, "interrupted", 0)
    assert opti.stats()["wall_time"] >= 0 and opti.stats()["cpu_time"] >= 0  # As `stats()` promises
    assert opti.value([x, p]) == [0.5, 3]  # The start, with the parameter as mapped
    assert opti.initial()(p) == 1


def make_trajectory(n=100):
    """A problem whose matrices are large enough that the linear solver matters."""
    time = np.linspace(0, 1, n)
    opti = asb.Opti()
    x = opti.variable(init_guess=time)
    v = opti.variable(init_guess=1, shape=n)
    a = opti.variable(init_guess=0, shape=n, lower=-8, upper=8)
    opti.constrain_derivative(v, x, with_respect_to=time)
    opti.constrain_derivative(a - np.sin(3 * x), v, with_respect_to=time)
    opti.subject_to([x[0] == 0, x[-1] == 1, v[0] == 0, v[-1] == 0])
    opti.minimize(np.mean(a**2) + np.mean(np.cos(5 * x)))
    return opti, x


def run_python(code: str, **environment: str) -> str:
    """Run code in a new Python, where a crash fails the test; return what it printed."""
    environment = {**os.environ, "PYTHONWARNINGS": "always", **environment}
    for name in ("SMF_NUM_THREADS", "SMF_ANALYSIS_CACHE"):
        environment.pop(name, None)
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=environment, timeout=600, check=False
    )
    assert result.returncode == 0, result.stdout[-1000:] + result.stderr[-3000:]
    return result.stdout + result.stderr


def test_linear_solver(monkeypatch):
    """smf-solver if installed and supported, else MUMPS; the user's choice wins."""
    default = "mumps"
    if importlib.util.find_spec("smf_solver"):
        smf = importlib.import_module("smf_solver")
        if _casadi_engine._can_load_smf(smf.ma97_plugin_path()):
            default = "smf"
    opti, _ = make_trajectory()
    assert opti.solve(verbose=False).stats()["linear_solver"] == default
    sol = opti.solve(verbose=False, options={"ipopt.linear_solver": "mumps"})
    assert sol.stats()["linear_solver"] == "mumps"
    assert sol.success

    monkeypatch.setitem(sys.modules, "smf_solver", None)  # As if it were not installed
    assert _load_smf() == {}


@pytest.mark.skipif(sys.platform != "linux" or os.uname().machine != "x86_64", reason="Linux x86-64 wheels")
def test_smf_on_an_older_processor(monkeypatch, tmp_path):
    """Only the newer Linux build can run on a processor without AVX2. Don't even try loading the other one."""
    import importlib.metadata
    from types import SimpleNamespace

    cpuinfo = tmp_path / "cpuinfo"
    monkeypatch.setattr(_casadi_engine, "_CPUINFO", cpuinfo)
    wheel = tmp_path / "smf_solver-0.3.8.dist-info" / "WHEEL"
    wheel.parent.mkdir()
    dist = importlib.metadata.Distribution.at(wheel.parent)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: dist)
    installed = tmp_path / "smf_solver/_libs/libsmf_ma97.so.1"
    installed.parent.mkdir(parents=True)
    cached = tmp_path / "cached.so"
    cached.touch()
    installed.symlink_to(cached)
    library = str(installed)
    supported = _casadi_engine._can_load_smf
    assert not supported(library)  # Neither build nor CPU known
    wheel.write_text("Tag: py3-none-manylinux_2_27_x86_64\nTag: py3-none-manylinux_2_28_x86_64\n")
    assert supported(library) and supported(str(cached))
    other = tmp_path / "libsmf_ma97.so.1"
    other.touch()
    assert not supported(str(other))  # SMF_MA97_LIB
    assert not supported(installed.name)  # A bare linker name could select another file.
    wheel.write_text("Tag: py3-none-manylinux2014_x86_64\n")
    flags = "flags\t: avx avx2 fma bmi1 bmi2 abm movbe f16c"
    cpuinfo.write_text(flags)
    assert supported(library)
    cpuinfo.write_text(flags.replace(" bmi2", ""))
    assert not supported(library)
    cpuinfo.write_text(flags + "\n\nprocessor : 1")
    assert not supported(library)
    cpuinfo.write_text(flags + "\n\nflags\t: avx")
    assert not supported(library)

    def options(native):
        assert not native
        return {"linear_solver": "ma97", "hsllib": library}

    monkeypatch.setitem(sys.modules, "smf_solver", SimpleNamespace(ipopt_options=options))
    monkeypatch.setattr(_casadi_engine, "_smf_options", None)
    nlpsol = cas.nlpsol

    def no_trial(name, *args):
        assert name != "smf_trial"
        return nlpsol(name, *args)

    monkeypatch.setattr(cas, "nlpsol", no_trial)
    opti, _ = make_trajectory()
    assert opti.solve(verbose=False, options={"ipopt.linear_solver": "mumps"}).success
    assert _casadi_engine._smf_options is None
    with pytest.warns(UserWarning, match="AVX2.*MUMPS") as caught:
        sol = opti.solve(verbose=False)
    assert caught[0].filename == __file__
    assert sol.success and sol.stats()["linear_solver"] == "mumps"
    assert _casadi_engine._smf_options == {}


def test_smf_that_ipopt_cannot_use():
    """A library of the user's, an smf that IPOPT doesn't load, an IPOPT without `hsllib`: MUMPS, and no crash."""
    printed = run_python("""
        import gc, sys, types
        import aerosandbox as asb, aerosandbox.numpy as np
        from aerosandbox.optimization import _casadi_engine

        def solve(**options):
            opti = asb.Opti()
            x = opti.variable(init_guess=np.ones(3))
            opti.minimize(np.sum((x - 2) ** 2))
            sol = opti.solve(verbose=False, options=options)
            print(sol.status, sol.stats()["linear_solver"])

        solve(**{"ipopt.hsllib": "/no/such/library"})  # The user chose it, so no smf. MUMPS doesn't use it.
        def no_dll(native):
            raise OSError("no such DLL")

        _casadi_engine._can_load_smf = lambda library: True  # Test the load error on all processors; no real library here.
        for options in [{"hsllib": "/no/such/library"}, {"hsllib_of_another_ipopt": "x"}, None]:  # As if IPOPT couldn't use smf
            get = no_dll if options is None else lambda native, o=options: {"linear_solver": "ma97", **o}
            sys.modules["smf_solver"] = types.SimpleNamespace(ipopt_options=get)
            _casadi_engine._smf_options = None
            solve()
            solve()
        gc.collect()
    """)
    assert printed.count("converged mumps") == 7
    assert "IPOPT can't use smf-solver, so it uses MUMPS: no such DLL" in printed
    assert "but IPOPT can't use it (Invalid_Option), so it uses MUMPS" in printed
    assert "IPOPT can't use smf-solver, so it uses MUMPS: " in printed and "No such IPOPT option" in printed


def test_smf_solver(monkeypatch):
    """One thread; MUMPS's optimum; the same result each time; MUMPS solves again where smf fails at a step."""
    smf_solver = pytest.importorskip("smf_solver")
    if not _casadi_engine._can_load_smf(smf_solver.ma97_plugin_path()):
        pytest.skip("This smf-solver build needs a newer processor.")
    printed = run_python(
        """
        import aerosandbox as asb, aerosandbox.numpy as np
        opti = asb.Opti()
        x = opti.variable(init_guess=np.ones(3))
        opti.minimize(np.sum((x - 2) ** 2))
        print(opti.solve(verbose=False).stats()["linear_solver"])
        import os
        print("left:", [os.environ.get(name) for name in ("SMF_NUM_THREADS", "SMF_ANALYSIS_CACHE")])
        """,
        SMF_PLUGIN_STATS="1",  # It says how many threads it used, at the exit
        OMP_NUM_THREADS="4",
    )
    # smf has read its settings, and the environment is as it was (it kept them for subprocesses)
    assert "[smf_ma97] threads=1 (SMF_NUM_THREADS)" in printed and "left: [None, None]" in printed
    printed = run_python(  # A library without all functions that IPOPT needs: MUMPS
        "import aerosandbox.optimization._casadi_engine as e; print(e._get_smf_options())",
        SMF_MA97_LIB=smf_solver.c_library_path(),
    )
    assert printed.startswith("{}")
    assert "but IPOPT can't use it (Invalid_Option)" in printed or "AVX2" in printed

    for n in (300, 30, 100):
        (opti, x), (other, y) = make_trajectory(n), make_trajectory(n)
        first, again = opti.solve(verbose=False), other.solve(verbose=False)
        mumps = opti.solve(verbose=False, options={"ipopt.linear_solver": "mumps"})
        assert first.stats()["linear_solver"] == again.stats()["linear_solver"] == "smf"
        assert first.iterations == again.iterations  # The same path. The last digits can differ on Macs with Intel processors
        assert first(x) == pytest.approx(again(y), abs=1e-12)
        optimum = mumps(x)
        assert first(x) == pytest.approx(optimum, abs=1e-6)
    n_smf = first.iterations

    opti, x = make_trajectory()
    opti.subject_to(x[50] >= 2)  # Infeasible: MUMPS doesn't try again.
    with pytest.warns(UserWarning, match="Optimization failed"):
        sol = opti.solve(verbose=False, on_failure="last")
    assert sol.status == "infeasible"
    assert sol.stats()["linear_solver"] == "smf"

    monkeypatch.setattr(_casadi_engine, "_FOR_MUMPS", {"Solve_Succeeded"})  # As if smf failed
    opti, x = make_trajectory()
    sol = opti.solve(verbose=False)
    assert sol.stats()["linear_solver"] == "mumps"
    assert sol(x) == pytest.approx(optimum, abs=1e-6)
    # MUMPS gets what is left of the iterations, and the callback's count goes on.
    iterations = []
    with pytest.warns(UserWarning, match="Optimization failed"):
        sol = opti.solve(verbose=False, max_iter=n_smf + 3, callback=iterations.append, on_failure="last")
    assert sol.stats()["linear_solver"] == "mumps"
    assert sol.iterations == 3
    assert iterations == list(range(n_smf + 5))
    sol = opti.solve(verbose=False, max_iter=n_smf)  # Nothing left
    assert sol.stats()["linear_solver"] == "smf"
    monkeypatch.setattr(_casadi_engine, "_FOR_MUMPS", {"Maximum_WallTime_Exceeded"})  # As if smf failed when the time was up
    opti, x = make_trajectory(3000)
    for verbose in (False, True):
        with pytest.warns(UserWarning, match="Optimization failed"):
            sol = opti.solve(verbose=verbose, max_runtime=0.01, on_failure="last")
        assert sol.stats()["linear_solver"] == "smf"


@pytest.fixture
def new_solvers(monkeypatch):
    """The names of the solvers that CasADi set up for problems, one entry for each time."""
    names, solver = [], cas.nlpsol
    tried_smf = False

    def count(name, *args):
        nonlocal tried_smf
        if name == "smf_trial":  # Once per process, for the first problem
            assert not tried_smf
            tried_smf = True
        else:
            names.append(name)
        return solver(name, *args)

    monkeypatch.setattr(cas, "nlpsol", count)
    return names


def test_solver_is_kept_between_solves(new_solvers):
    opti = asb.Opti()
    p = opti.parameter(1.0)
    x = opti.variable(init_guess=3.0)
    opti.subject_to(x >= p)
    opti.minimize(np.exp(x) + (x - 2) ** 2)
    for value in (1.5, 4.0, 5.0):
        assert opti.solve({p: value}, verbose=False)(x) == pytest.approx(value)
    assert len(new_solvers) == 1

    opti.solve(verbose=False, max_iter=50)  # Another setting needs another solver.
    assert len(new_solvers) == 2

    ### Changes of the problem take effect.
    opti.subject_to(x >= 6)
    assert opti.solve(verbose=False)(x) == pytest.approx(6)
    opti.minimize((x - 7) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(7)


@pytest.mark.parametrize("settings", [{}, {"auto_scale": True, "callback": lambda i: None}])
def test_what_depends_on_parameters_alone_is_computed_once_for_each_solve(new_solvers, settings):
    """The solver gets it as more parameters, computed from each solve's own, also with `auto_scale` and a callback."""
    opti = asb.Opti()
    p = opti.parameter(1.0)
    x = opti.variable(init_guess=3.0)
    opti.subject_to(x >= np.sin(p) * np.cosh(p))
    opti.minimize(x**2 + np.exp(p) * x)
    for value in (0.5, 2.0):  # It follows the parameter, and so do the sensitivities.
        h = onp.sin(value) * onp.cosh(value)
        sol = opti.solve({p: value}, verbose=False, **settings)
        assert sol(x) == pytest.approx(h)
        slope = onp.cos(value) * onp.cosh(value) + onp.sin(value) * onp.sinh(value)
        assert sol.sensitivity(p) == pytest.approx((2 * h + onp.exp(value)) * slope + onp.exp(value) * h)
    assert len(new_solvers) == 1
    engine = opti._engine
    assert isinstance(engine, _casadi_engine.CasadiEngine)
    for name in ("nlp_f", "nlp_g"):
        function = engine._solver.get_function(name)
        steps = {function.instruction_id(k) for k in range(function.n_instructions())}
        assert not steps & {cas.OP_SIN, cas.OP_COSH, cas.OP_EXP}


@pytest.mark.parametrize("initialize_duals", [False, True])
def test_warm_start(initialize_duals):
    """Starting from a solution should save iterations, and more so if IPOPT starts from its dual variables, too."""
    N = 50
    time = np.linspace(0, 1, N)
    opti = asb.Opti()
    distance = opti.parameter(1)
    x = opti.variable(init_guess=time)
    v = opti.variable(init_guess=1, shape=N)
    a = opti.variable(init_guess=0, shape=N, lower=-5, upper=5)
    opti.constrain_derivative(v, x, with_respect_to=time)
    opti.constrain_derivative(a, v, with_respect_to=time)
    opti.subject_to([x[0] == 0, x[-1] == distance, v[0] == 0, v[-1] == 0])
    opti.minimize(np.mean(a**2))
    sol = opti.solve(verbose=False)
    n_cold = sol.iterations

    opti.set_initial(sol, initialize_duals=initialize_duals)
    assert get_initial_guess(opti, a) == pytest.approx(sol(a))
    sol = opti.solve({distance: 1.001}, verbose=False)
    assert sol(x[-1]) == pytest.approx(1.001)
    n_warm = sol.iterations
    assert n_warm < (n_cold / 2 if initialize_duals else n_cold)


def test_warm_start_from_a_problem_with_other_scales():
    """By default, a scale comes from the initial guess. The values must not be those that the solver sees."""

    def make_problem(guess, log_transform):
        opti = asb.Opti()
        x = opti.variable(init_guess=guess, lower=2, log_transform=log_transform)
        opti.minimize(x**2)
        return opti, x

    opti, x = make_problem(1, False)
    sol = opti.solve(verbose=False)
    for guess, log_transform in [(10, False), (10, True)]:
        other, y = make_problem(guess, log_transform)
        other.set_initial(sol, initialize_duals=not log_transform)
        assert get_initial_guess(other, y) == pytest.approx(sol(x))
        if not log_transform:  # The derivative of x**2 at 2, for the scaled bound
            assert get_initial_guess(other, other.lam_g) == pytest.approx([-40])


def test_start_from_a_solution_of_the_same_variables():
    """
    A solution starts the same variables and constraints: of its own `Opti`, those it has, also after the problem gained
    some (which used to raise a `zip()` error); of another, by label (they used to be taken in order, by their count).
    """

    def build(names):
        opti = asb.Opti()
        v = {name: opti.variable(init_guess=1, name=name) for name in names}
        dual = opti.subject_to(v["span"] <= 25)
        opti.minimize((v["span"] - 30) ** 2 + (v["chord"] - 2) ** 2)
        return opti, v, dual

    opti, v, dual = build(["span", "chord"])
    sol = opti.solve(verbose=False)
    other, w, _ = build(["chord", "span"])
    other.set_initial(sol)
    assert get_initial_guess(other, [w["span"], w["chord"]]) == pytest.approx([25, 2])
    three, four = asb.Opti(), asb.Opti()  # Of other shapes: what differs, not NumPy's error
    three.minimize(np.sum(three.variable(init_guess=onp.ones(3), name="x") ** 2))
    four.minimize(np.sum(four.variable(init_guess=onp.ones(4), name="y") ** 2))
    with pytest.raises(ValueError, match="does not fit this problem"):
        four.set_initial(three.solve(verbose=False))

    limit = opti.parameter(1.5)
    new = opti.subject_to(v["chord"] <= limit)
    opti.set_initial(sol, initialize_duals=True)
    assert get_initial_guess(opti, [dual, new]) == pytest.approx([sol(dual), 0])  # The new one keeps its own
    assert opti.solve(verbose=False, warm_start=sol)(v["chord"]) == pytest.approx(1.5)
    sweep = opti.solve_sweep({limit: [1.0, 1.5]}, warm_start=sol, verbose=False)
    assert sweep(v["chord"]) == pytest.approx([1, 1.5])


def make_rosenbrock(n=6):
    """A problem whose iterates of L-BFGS are not monotone: at iteration 8, the objective is twice that at 7."""
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.zeros(n))
    opti.minimize(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))
    opti.subject_to(np.sum(x**2) <= 1.5)
    return opti, x


@pytest.mark.parametrize("n, max_iter, tolerance", [(6, 8, None), (2, 20, 1e-3)])
def test_on_failure_best(n, max_iter, tolerance):
    """A solve that wanders returns its feasible iterate of least objective, from IPOPT's own iterates."""
    opti, x = make_rosenbrock(n)
    iterates = []

    def record(iteration):
        g, lbg, ubg = (onp.ravel(opti.value(a)) for a in (opti.g, opti.lbg, opti.ubg))
        violation = max(0.0, onp.max(onp.fmax(lbg - g, g - ubg)))
        iterates.append((float(opti.value(opti.f)), violation, opti.value(x)))

    settings = dict(verbose=False, exact_hessian=False, max_iter=max_iter)
    with pytest.warns(UserWarning, match="Optimization failed. Returning last solution"):
        last = opti.solve(callback=record, on_failure="last", **settings)
    feasible = [i for i, (_, violation, _) in enumerate(iterates) if violation <= (tolerance or 1e-4)]
    best = min(feasible, key=lambda i: iterates[i][0])
    assert best < max_iter  # The last one is worse, or infeasible

    with pytest.warns(UserWarning, match=f"Returning the best iterate, of iteration {best}"):
        sol = opti.solve(on_failure="best", feasibility_tolerance=tolerance, **settings)
    assert sol.best_iteration == sol.stats()["best_iteration"] == best and sol.iterations == max_iter
    assert sol(x) == pytest.approx(iterates[best][2], rel=1e-12)
    assert sol(opti.f) < last(opti.f) or last.violation["scaled"] > (tolerance or 1e-4)
    assert sol.violation["scaled"] <= (tolerance or 1e-4)
    assert opti.value(x) == pytest.approx(sol(x))

    # A solve that succeeds returns its solution, also with `on_failure="best"`
    sol = opti.solve(verbose=False, on_failure="best")
    assert sol.success and sol.best_iteration is None


def test_on_failure_best_without_a_feasible_iterate():
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    opti.subject_to([x >= 10, x <= 5])
    opti.minimize(x)
    with pytest.warns(UserWarning, match="no other iterate was feasible"):
        sol = opti.solve(verbose=False, on_failure="best")
    assert sol.best_iteration is None and sol.violation["value"] > 1
    with pytest.raises(ValueError, match='on_failure="best"'):
        opti.solve(verbose=False, feasibility_tolerance=1e-3)


def test_acceptable():
    """IPOPT's acceptable stop, in AeroSandbox's terms; `options` overrides it."""
    opti, x = make_rosenbrock(2)
    n = opti.solve(verbose=False).iterations
    sol = opti.solve(verbose=False, acceptable=dict(tolerance=1e-1, iterations=1, violation=1e-1))
    assert (sol.status, sol.stats()["return_status"]) == ("acceptable", "Solved_To_Acceptable_Level") and sol.success
    assert sol.iterations < n
    sol = opti.solve(verbose=False, acceptable=dict(tolerance=1e-1, iterations=1), options={"ipopt.acceptable_iter": 0})
    assert sol.status == "converged"
    with pytest.raises(ValueError, match="iterations"):
        opti.solve(verbose=False, acceptable=dict(iteration=1))


def test_warm_start_from_a_solution():
    """With the duals and small bound pushes: few iterations, and the duals only for this solve."""
    N = 50
    time = np.linspace(0, 1, N)
    opti = asb.Opti()
    distance = opti.parameter(1)
    x = opti.variable(init_guess=time)
    v = opti.variable(init_guess=1, shape=N)
    a = opti.variable(init_guess=0, shape=N, lower=-5, upper=5)
    opti.constrain_derivative(v, x, with_respect_to=time)
    opti.constrain_derivative(a, v, with_respect_to=time)
    opti.subject_to([x[0] == 0, x[-1] == distance, v[0] == 0, v[-1] == 0])
    opti.minimize(np.mean(a**2))
    cold = opti.initial()
    sol = opti.solve(verbose=False)
    n_cold = sol.iterations

    assert opti.solve(verbose=False, warm_start=sol).iterations <= 1
    opti.set_initial(sol, initialize_duals=True)
    n_duals = opti.solve({distance: 1.001}, verbose=False).iterations
    opti.set_initial(cold, initialize_duals=True)  # Duals of zero
    opti.set_initial(cold)  # And solves start from the variables alone
    before = opti.initial()._values
    warm = opti.solve({distance: 1.001}, verbose=False, warm_start=sol)
    assert warm(x[-1]) == pytest.approx(1.001)
    assert warm.iterations <= n_duals < n_cold
    # As before this solve: the variables, the duals, and whether solves start from them
    assert all(onp.array_equal(opti.initial()._values[k], value) for k, value in before.items())
    assert not opti._warm_start_duals


def test_warm_starts_keep_the_solver(new_solvers):
    """The settings of a warm start are the same from any solution, so the solver is not built again."""
    opti, x = make_rosenbrock(6)
    roughs = []
    for max_iter in (5, 8):
        with pytest.warns(UserWarning, match="Optimization failed"):
            roughs.append(opti.solve(verbose=False, exact_hessian=False, max_iter=max_iter, on_failure="last"))  # fmt: skip
    n_solvers = len(new_solvers)
    polished = [opti.solve(verbose=False, warm_start=rough) for rough in roughs]
    assert len(new_solvers) == n_solvers + 1
    assert all(sol.success for sol in polished)


def test_a_checkpoint_that_cannot_be_saved_does_not_stop_the_solve(tmp_path, monkeypatch):
    """As on Windows, while another program has the checkpoint open: a warning, no temporary file, and the optimum."""
    opti = asb.Opti()
    x = opti.variable(init_guess=3.0)
    opti.minimize((x - 1) ** 2)

    def locked(*args, **kwargs):
        raise PermissionError("[WinError 5] Access is denied")

    monkeypatch.setattr(os, "replace", locked)
    with pytest.warns(UserWarning, match="The checkpoint is not saved.*the solve goes on"):
        sol = opti.solve(verbose=False, checkpoint=tmp_path / "run.npz", checkpoint_every=1)
    assert sol(x) == pytest.approx(1)
    assert list(tmp_path.iterdir()) == []


def test_checkpoints(tmp_path):
    """Every k-th iterate and the last, by variable, with the duals, in a file that a new `Opti` resumes from."""

    def make_problem():
        opti = asb.Opti()
        x = opti.variable(init_guess=[2.0, 3.0], scale=1.7)
        y = opti.variable(init_guess=5.0, log_transform=True)
        opti.subject_to([x[0] * x[1] >= y, y >= 1.3])
        opti.minimize(np.sum(x**2) + y**2)
        return opti, x, y

    opti, x, y = make_problem()
    path = tmp_path / "run.npz"
    iterates = {}

    def record(i):
        iterates[i] = opti.value([opti.x, x, y, opti.lam_g]) + [int(onp.load(path)["iteration"])]

    sol = opti.solve(verbose=False, checkpoint=path, checkpoint_every=3, callback=record)
    n = sol.iterations
    assert [iterates[i][4] for i in range(n + 1)] == [3 * (i // 3) for i in range(n + 1)]
    with onp.load(path) as file:  # Closed again, as Windows replaces no file that is open
        saved = {name: file[name] for name in file.files}
    assert int(saved["iteration"]) == n  # The last iterate, too
    line = make_problem.__code__.co_firstlineno
    x_key, y_key = f"x (test_opti.py:{line + 2})", f"y (test_opti.py:{line + 3})"
    assert saved["variables"].tolist() == [x_key, y_key]
    assert saved["constraints"].tolist() == [f"x[0] * x[1] >= y (test_opti.py:{line + 4})", f"y >= 1.3 (test_opti.py:{line + 4})"]
    assert set(saved) == {"iteration", "variables", "constraints", "duals [solver]", "dual sizes", x_key, y_key, x_key + " [solver]", y_key + " [solver]"}  # fmt: skip
    assert saved[x_key] == pytest.approx(iterates[n][1], rel=1e-15)
    assert saved[y_key] == pytest.approx(iterates[n][2], rel=1e-14)
    assert onp.array_equal(saved[x_key + " [solver]"], iterates[n][0][:2])
    assert onp.array_equal(saved["duals [solver]"], iterates[n][3]) and saved["dual sizes"].tolist() == [1, 1]
    assert list(tmp_path.iterdir()) == [path]  # No temporary file is left

    ### A new `Opti` resumes from the same variables and duals, bit for bit
    other, *_ = make_problem()
    other.set_initial(path, initialize_duals=True)
    assert onp.array_equal(other.initial()(other.x), iterates[n][0])
    assert onp.array_equal(other.initial()(other.lam_g), iterates[n][3])
    assert other.solve(verbose=False)(other.x) == pytest.approx(sol(opti.x))
    other.set_initial(path)  # The variables only
    opti.set_initial(opti.x, iterates[n][0])
    assert onp.array_equal(other.solve(verbose=False)(other.x), opti.solve(verbose=False)(opti.x))

    ### The old names still work, and warn
    for start, old in [(path, "set_initial_from_checkpoint"), (sol, "set_initial_from_sol")]:
        old_way, *_ = make_problem()
        with pytest.warns(DeprecationWarning, match=r"is now `opti\.set_initial\((path|sol)\)`") as caught:
            getattr(old_way, old)(start, initialize_duals=True)
        assert caught[0].filename == __file__
        new_way, *_ = make_problem()
        new_way.set_initial(start, initialize_duals=True)
        assert onp.array_equal(old_way.initial()(old_way.x), new_way.initial()(new_way.x))
        assert onp.array_equal(old_way.initial()(old_way.lam_g), new_way.initial()(new_way.lam_g))
    with pytest.raises(TypeError, match="alone"):
        other.set_initial(sol, 1.0)
    with pytest.raises(TypeError, match="needs a value"):
        other.set_initial(other.x)

    ### A failed solve saves where it stopped
    failing, *_ = make_problem()
    with pytest.warns(UserWarning, match="Optimization failed"):
        failing.solve(verbose=False, max_iter=2, checkpoint=path, checkpoint_every=3, on_failure="last")
    assert int(onp.load(path)["iteration"]) == 2

    ### Other labels, as after an edit above the variables: by their order and shapes, with a warning
    def edited_problem(constraints=True):
        opti = asb.Opti()
        # A line more
        x = opti.variable(init_guess=[2.0, 3.0], scale=1.7)
        y = opti.variable(init_guess=5.0, log_transform=True)
        if constraints:
            opti.subject_to({"product": x[0] * x[1] >= y, "least": y >= 1.3})
        return opti, x, y

    edited, x_edited, _ = edited_problem()
    with pytest.warns(UserWarning, match=r"taken in the order in which they were made.*`x \(test_opti.py:\d+\)` as"):
        edited.set_initial(path)
    assert edited.initial()(x_edited) == pytest.approx(onp.load(path)[x_key], rel=1e-15)

    ### Neither by name nor by order: an error that says what differs
    third = asb.Opti()
    third.variable(init_guess=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match=r"does not fit.*\(3,\)"):
        third.set_initial(path)
    empty = asb.Opti()
    empty.set_initial(path)  # For the variables still to come: so it raises when the solve begins
    empty.minimize(np.sum(empty.variable(init_guess=[1.0, 2.0, 3.0]) ** 2))
    with pytest.raises(ValueError, match=r"does not fit.*\(3,\)"):
        empty.solve(verbose=False)
    with pytest.warns(UserWarning, match=r"Some constraints .* `x\[0\] \* x\[1\] >= y \(test_opti.py:\d+\)` as `product`"):
        edited.set_initial(path, initialize_primals=False, initialize_duals=True)
    assert onp.array_equal(edited.initial()(edited.lam_g), onp.load(path)["duals [solver]"])

    ### Nothing changes if anything does not fit: here, the constraints
    unconstrained, x_unconstrained, _ = edited_problem(constraints=False)
    with pytest.raises(ValueError, match="does not fit.*constraints"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Of the variables, which fit by their order
        unconstrained.set_initial(path, initialize_duals=True)
    assert get_initial_guess(unconstrained, x_unconstrained) == pytest.approx([2, 3])


def test_a_start_across_changed_problems(tmp_path, capsys):
    """
    From 9 stations to 11, from the cases cruise and turn to turn and climb, from 3 speed ratios to 4: by name, along
    the named axes and the numbers of scopes, linearly (in the logarithm, if log-transformed) and held at the ends, with
    texts by label. Before, this raised an error. The duals carry over where a constraint fits exactly.
    """
    targets = {"cruise": 1.0, "turn": 2.0, "climb": 3.0}

    def make_problem(stations, cases, ratios):
        opti = asb.Opti()
        eta = np.linspace(0, 1, stations)
        twist = opti.variable(init_guess=np.zeros(stations), scale=1, name="twist", axes={"station": eta})
        load = opti.variable(init_guess=np.ones(len(cases)), log_transform=True, name="load", axes={"case": cases})
        objective = np.sum((twist - 4 * eta**2) ** 2) + np.sum((np.log(load) - [targets[c] for c in cases]) ** 2)
        for case in cases:
            with opti.named("point", case=case):
                bank = opti.variable(init_guess=0.0, scale=1, name="bank")
            objective += (bank - targets[case]) ** 2
        alphas = {}
        for r in ratios:
            with opti.named("envelope", speed_ratio=r):
                alphas[r] = opti.variable(init_guess=1.0, name="alpha_deg")
                opti.subject_to(alphas[r] >= 2 * r, name="stall")
            objective += (alphas[r] - r**2) ** 2
        span = opti.variable(init_guess=1.0)  # Without a name: by its code and line
        opti.minimize(objective + (span - 3) ** 2)
        return opti, twist, load, alphas, span

    base, twist, load, alphas, span = make_problem(9, ["cruise", "turn"], [1.0, 1.5, 3.0])
    sol = base.solve(verbose=False)
    path = tmp_path / "base.npz"
    sol.save(path)
    with onp.load(path) as file:
        labels = file["variables"].tolist()
        assert json.loads(str(file["axes"])) == {"twist": {"station": onp.linspace(0, 1, 9).tolist()}, "load": {"case": ["cruise", "turn"]}}  # fmt: skip
        assert file["constraints"].tolist()[0] == "envelope[speed_ratio=1.0]/stall"
    assert labels[:6] == ["twist", "load", "point[case='cruise']/bank", "point[case='turn']/bank", "envelope[speed_ratio=1.0]/alpha_deg", "envelope[speed_ratio=1.5]/alpha_deg"]  # fmt: skip
    assert labels[-1].startswith("span (test_opti.py:")

    new, new_twist, new_load, new_alphas, new_span = make_problem(11, ["turn", "climb"], [1.0, 1.5, 2.5, 3.0])
    new.set_initial(path, initialize_duals=True, verbose=True)
    start = new.initial()
    eta = onp.linspace(0, 1, 11)
    assert start(new_twist) == pytest.approx(onp.interp(eta, onp.linspace(0, 1, 9), sol(twist)), rel=1e-12)
    assert start(new_load) == pytest.approx([sol(load)[1], 1], rel=1e-12)  # A new case keeps its guess
    for r in (1.0, 1.5, 3.0):
        assert start(new_alphas[r]) == sol(alphas[r])
        assert start(new.dual(f"envelope[speed_ratio={r}]/stall")) == sol(base.dual(f"envelope[speed_ratio={r}]/stall"))
    assert start(new_alphas[2.5]) == pytest.approx(sol(alphas[1.5]) + (sol(alphas[3.0]) - sol(alphas[1.5])) * 2 / 3, rel=1e-12)
    assert start(new.dual("envelope[speed_ratio=2.5]/stall")) == 0
    assert start(new_span) == 1  # Without a name: only if every label fits, so it keeps its guess
    text = " ".join(capsys.readouterr().out.split())
    assert "copied 4; interpolated 3: twist along station (9 -> 11 points), load along case by label, " in text
    assert "envelope[speed_ratio=2.5]/alpha_deg along speed_ratio; kept your guess: 2 (point[case='climb']/bank, span (test_opti.py:" in text
    assert "not in this problem: 2 (point[case='cruise']/bank, span (test_opti.py:" in text
    assert "duals of 3 of 4 constraints, those with a name and the same label and size" in text
    new_sol = new.solve(verbose=False)
    assert new_sol(new_twist) == pytest.approx(4 * eta**2, abs=1e-6)
    assert new_sol(new_alphas[2.5]) == pytest.approx(2.5**2, rel=1e-6)
    new.set_initial(path)  # Without `verbose`, it prints nothing
    assert capsys.readouterr().out == ""

    ### A label of a dictionary of guesses or of a row of `asb.load_records()` is read in the same way, without axes
    other, other_twist, _, other_alphas, _ = make_problem(11, ["turn"], [2.0])
    other.set_initial({"envelope[speed_ratio=1.5]/alpha_deg": 3.0, "twist": onp.ones(9)})
    assert other.initial()(other_twist) == pytest.approx(onp.zeros(11))  # Of other stations, without their coordinates
    assert other.initial()(other_alphas[2.0]) == 3  # Held at the end

    ### Scopes and their coordinates are names and numbers or texts
    with pytest.raises(ValueError, match="no '/'"), base.named("a/b"):
        pass
    with pytest.raises(TypeError, match="number or a text"), base.named("a", x=onp.ones(2)):
        pass
    with pytest.raises(ValueError, match="lengths are"):
        base.variable(init_guess=onp.zeros(3), axes={"station": [0, 1]})
    with pytest.raises(ValueError, match="looks like one in a scope"):
        base.variable(init_guess=1.0, name="envelope[speed_ratio=1.0]/alpha_deg")
    with pytest.raises(ValueError, match=r"\['r'\] already"), base.named("a", r=1.0), base.named("b", r=2.0):
        pass


def test_a_start_fits_nothing_by_a_count(tmp_path, capsys):
    """
    Variables that one helper makes, without names, are labelled "... #2" and so on: a start never fits them by that
    count, which would give the chord the span's value. As before names, it then raises; with names, it fits those.
    """
    targets = {"span": 30.0, "chord": 2.0, "mass": 500.0}

    def make_problem(names, named=False):
        opti = asb.Opti()

        def helper(name):
            return opti.variable(init_guess=1.0, name=name if named else None)

        variables = {name: helper(name) for name in names}
        opti.minimize(sum((v - targets[k]) ** 2 for k, v in variables.items()))
        return opti, variables

    for named in (False, True):
        opti, _ = make_problem(["span", "chord", "mass"], named)
        path = tmp_path / f"helper_{named}.npz"
        opti.solve(verbose=False).save(path)
        new, variables = make_problem(["chord", "mass"], named)
        if not named:
            with pytest.raises(ValueError, match="does not fit"):
                new.set_initial(path, verbose=True)
            assert new.initial()(variables["chord"]) == 1
            continue
        new.set_initial(path, verbose=True)
        assert new.initial()([variables["chord"], variables["mass"]]) == pytest.approx([2, 500])
        assert "copied 2; not in this problem: 1 (span)" in capsys.readouterr().out

    ### A name given twice fits nothing, here or there; nor does a variable without a name, as the third one
    opti = asb.Opti()
    a, b = opti.variable(init_guess=3.0, name="twice"), opti.variable(init_guess=4.0, name="twice")
    once = opti.variable(init_guess=5.0, name="once")
    opti.minimize((a - 3) ** 2 + (b - 4) ** 2 + (once - 5) ** 2)
    opti.solve(verbose=False).save(tmp_path / "twice.npz")
    new = asb.Opti()
    a = new.variable(init_guess=0.0, name="twice")
    once = new.variable(init_guess=0.0, name="once")
    plain = new.variable(init_guess=0.0)
    new.set_initial(tmp_path / "twice.npz", verbose=True)
    assert new.initial()([a, once, plain]) == pytest.approx([0, 5, 0])
    assert "copied 1; kept your guess: 2 (twice, plain (test_opti.py:" in " ".join(capsys.readouterr().out.split())

    ### Of a value of 0 or less, a log-transformed variable keeps its guess there
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.array([1.0, 2.0]), scale=1, name="x", axes={"i": [0.0, 1.0]})
    opti.minimize(np.sum(x**2))
    opti.solve(verbose=False).save(tmp_path / "plain.npz")
    record: dict[str, Any] = dict(onp.load(tmp_path / "plain.npz"))
    record["x"] = onp.array([0.0, 2.0])  # A value of 0, which has no logarithm
    onp.savez(tmp_path / "plain.npz", **record)
    new = asb.Opti()
    x = new.variable(init_guess=onp.full(3, 7.0), log_transform=True, name="x", axes={"i": [0.0, 0.5, 1.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new.set_initial(tmp_path / "plain.npz")
    assert new.initial()(x) == pytest.approx([7, 7, 2])

    ### Parameters, and frozen variables, are named in their scope too
    opti = asb.Opti()
    for r in (1, 2):
        with opti.named("e", r=r):
            opti.parameter(1.0, name="p")
            opti.variable(init_guess=1.0, name="q", freeze=True)
    assert [p.name for p in opti._parameters] == ["e[r=1]/p", "e[r=1]/q", "e[r=2]/p", "e[r=2]/q"]
    with opti.named("wing", name="main"):  # A coordinate may be called `name`
        opti.parameter(1.0, name="p")
    assert opti._parameters[-1].name == "wing[name='main']/p"


def test_jacobian():
    """Of a built expression, by a variable in its units, by a parameter, or by `opti.x`, as the solver sees it."""
    opti = asb.Opti()
    with pytest.raises(ValueError, match="use none"):
        opti.jacobian(3.0, opti.x)
    x = opti.variable(init_guess=[1.0, 2.0], scale=10)
    y = opti.variable(init_guess=3.0, log_transform=True)
    p = opti.parameter(4.0)
    opti.subject_to([x[0] * x[1] >= p, y >= 1])
    point = opti.initial()
    assert point(opti.jacobian(np.sum(x**2) * p, x)) == pytest.approx([8, 16])
    assert point(opti.jacobian(y**2, y)) == pytest.approx(6)
    assert point(opti.jacobian(x * y, p)) == pytest.approx([0, 0])
    assert np.shape(opti.jacobian(x * p, p)) == (2,)
    assert point(opti.jacobian(x[0] * p, p)) == pytest.approx(1)
    jacobian = point(opti.jacobian(opti.g, opti.x))  # x / 10 and log(y) / its scale
    assert jacobian.shape == (opti.ng, opti.nx)
    assert onp.allclose(jacobian[0, :2] / point(opti.jacobian(opti.g, x))[0], 10)
    assert point(opti.jacobian(3.0, x)) == pytest.approx([0, 0])
    with pytest.raises(TypeError, match="opti.x"):
        opti.jacobian(y, x[0])
    # A variable or parameter that nothing uses is not in `opti.x` or `opti.p`: an error, not an empty derivative
    unused, q = opti.variable(init_guess=np.ones(3), name="unused"), opti.parameter(1.0, name="q")
    with pytest.raises(ValueError, match=r"the variable unused \(.*\), which is not in `opti\.x`.*opti\.jacobian\(y, variable\)"):
        opti.jacobian(x[0] + np.sum(unused), opti.x)
    with pytest.raises(ValueError, match=r"the parameter q \(.*\), which is not in `opti\.p`"):
        opti.jacobian(p * q, opti.p)
    assert opti.initial()(opti.jacobian(np.sum(x) * q, opti.x)) == pytest.approx(onp.r_[10.0, 10, 0])
    # Derivatives that are constant, as of a sum with a single number or of a comparison, are numbers, which belong to any
    # problem
    z = opti.variable(init_guess=onp.ones(7), scale=1)
    w = np.sum(z[4:]) / 3 + z[:4]
    opti.subject_to(np.concatenate([w, np.ravel(opti.jacobian(w, z)), np.ravel(opti.jacobian(z[:4] < z[4], z))]) <= 100)
    assert opti.initial()(opti.g)[-56:] == pytest.approx([*onp.c_[onp.eye(4), onp.full((4, 3), 1 / 3)].ravel(), *[0] * 28])


### `Opti.solve_sweep()`


def test_solve_sweep(capsys):
    """The result has the shape of the values, which are combined as in NumPy, and None where a solve failed."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    p, q = opti.parameter(1), opti.parameter(1)
    opti.subject_to([x >= p, x <= 5])
    opti.minimize(q * x**2)

    values = {p: np.array([1, 7, 2]), q: np.array([[1], [10]])}
    sols = opti.solve_sweep(values)
    assert sols.shape == (2, 3)
    assert [sol is None for sol in sols.flat] == [False, True, False] * 2
    assert sols[1, 2]([x, p, q]) == pytest.approx([2, 2, 10])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("|")[0].strip() for line in lines[1:7]] == [
        f"Run {i}/6" for i in range(1, 7)
    ]
    assert ["Failed (infeasible)" in line for line in lines[1:7]] == [False, True, False] * 2
    assert ["Solved" in line for line in lines[1:7]] == [True, False, True] * 2
    assert lines[7:] == [
        '2 of 6 runs failed (infeasible): 2, 5. `sweep.status` says why for each; "infeasible" means that the solver '
        "found no solution from where it started, which is no proof that none exists."
    ]
    # Why each run failed, also in a part
    assert sols.status.tolist() == [["converged", "infeasible", "converged"]] * 2
    assert sols[:, 1].status.tolist() == ["infeasible"] * 2

    get_values = opti.solve_sweep(values, verbose=False)
    assert get_values(q * x**2) == pytest.approx(
        np.array([[1, np.nan, 4], [10, np.nan, 40]]), nan_ok=True, rel=1e-5
    )
    assert capsys.readouterr().out == ""
    # With `on_failure="last"`, a failed run keeps its point in `sweep[i]`, but its values are NaN all the same, also in
    # a part and in `sweep.T` (they were the failed iterates)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kept = opti.solve_sweep(values, verbose=False, on_failure="last")
    assert all(isinstance(sol, asb.OptiSol) for sol in kept.flat) and kept.status.tolist() == sols.status.tolist()
    assert kept(q * x**2) == pytest.approx(get_values(q * x**2), nan_ok=True)
    assert onp.isnan(kept[:, 1](x)).all() and onp.isnan(kept.T(x)[1]).all() and not onp.isnan(kept.T(x)[0]).any()
    # With warm starts, the line names the failed runs that were solved again from their neighbors: not those whose
    # parameters break a constraint that no variable can change, which are not solved
    opti.subject_to(q <= 5)
    opti.solve_sweep(values, warm_start=True)
    assert capsys.readouterr().out.splitlines()[-1].startswith(
        "4 of 6 runs failed (infeasible): 2, 4, 5, 6; run 2 also from each neighbor that converged. `sweep.status`"
    )


def test_solve_sweep_with_options():
    """The keywords of `solve()` go to each solve, and each solve can start from the last one."""
    opti = asb.Opti()
    x = opti.variable(init_guess=30)
    p = opti.parameter(1)
    opti.minimize((x - p) ** 4)

    def count_iterations(**kwargs):
        sols = opti.solve_sweep({p: np.linspace(1, 1.1, 3)}, verbose=False, **kwargs)
        return [None if sol is None else sol.iterations for sol in sols]

    n = count_iterations(garbage_collect_between_runs=True)
    assert min(n) > 5
    assert count_iterations(max_iter=2) == [None] * 3
    n_continued = count_iterations(warm_start=True)
    assert n_continued[0] == n[0] and n_continued[2] < n[2]
    # A failed run that `on_failure="last"` keeps starts the next one, as in 4.6, so that the runs after it converge
    other = asb.Opti()
    bound, y = other.parameter(1.0), other.variable(init_guess=0.1, lower=1e-3)
    other.subject_to(y >= bound)
    other.minimize(y**2 + 1 / y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sweep = other.solve_sweep(
            {bound: np.linspace(0.5, 3, 6)}, verbose=False, warm_start=True, max_iter=4, on_failure="last"
        )
    assert sweep.status.tolist() == ["iteration_limit"] * 2 + ["converged"] * 4
    assert sweep(y) == pytest.approx([np.nan, np.nan, 1.5, 2, 2.5, 3], nan_ok=True, rel=1e-6)

    # The old spellings still work, and warn
    for old, new, message in [
        (dict(solve_kwargs={"max_iter": 2}), dict(max_iter=2), r"the keywords of `solve\(\)` themselves"),
        (dict(update_initial_guesses_between_solves=True), dict(warm_start=True), "`warm_start=True`"),
    ]:
        opti.set_initial(x, 30)  # (The old name leaves the last solution as the initial guess.)
        expected = count_iterations(**new)
        opti.set_initial(x, 30)
        with pytest.warns(DeprecationWarning, match=f"is now {message}") as caught:
            assert count_iterations(**old) == expected
        assert caught[0].filename == __file__
    with pytest.warns(DeprecationWarning, match="can be called") as caught:
        sweep = opti.solve_sweep({p: [1, 2]}, verbose=False, return_callable=True)
    assert caught[0].filename == __file__ and sweep(x) == pytest.approx([1, 2], rel=1e-3)
    # As in 4.6, a list gives an entry for each run, so that `first, second = sweep([x, p])` means the same
    first, second = sweep([x, p])
    assert first == [pytest.approx(1, rel=1e-3), 1] and second == [pytest.approx(2, rel=1e-3), 2]
    # Both ways at once are an error
    with pytest.raises(TypeError, match="`max_iter` given both"), pytest.warns(DeprecationWarning):
        count_iterations(max_iter=2, solve_kwargs={"max_iter": 3})
    with pytest.raises(TypeError, match="its old spelling"):
        count_iterations(warm_start=True, update_initial_guesses_between_solves=True)
    with pytest.raises(TypeError, match="both directly and in `solve_kwargs`"), pytest.warns(DeprecationWarning):
        count_iterations(warm_start=True, solve_kwargs={"warm_start": None})

    # They take each keyword of `solve()` but its first one and those of their own
    from aerosandbox.optimization.opti import _SolveOptions

    own = {"self", "parameter_mapping", "verbose", "warm_start"}
    assert _SolveOptions.__optional_keys__ == inspect.signature(asb.Opti.solve).parameters.keys() - own


def test_solve_sweep_continues_with_the_duals():
    """Each solve of a sweep with continuation starts from the variables and the duals of the one before."""
    opti = asb.Opti()
    x = opti.variable(init_guess=np.ones(5))
    p = opti.parameter(1)
    opti.subject_to([np.sum(x) >= p, x >= 0.1 * p, x[0] <= 2 * x[1]])
    opti.minimize(np.sum(x**2 * np.arange(1, 6)))
    values = np.linspace(1, 2, 8)
    before = opti.initial()._values

    def is_as_before():  # The initial guesses of the variables and of the duals
        return all(onp.array_equal(opti.initial()._values[k], value) for k, value in before.items())

    sols = opti.solve_sweep({p: values}, verbose=False, warm_start=True)
    warm = [sol.iterations for sol in sols]
    assert is_as_before()  # So that the next sweep starts there too
    calls = []

    def stop(iteration):  # Ctrl-C in the second run
        calls.append(iteration)
        if len(calls) > warm[0] + 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        opti.solve_sweep({p: values}, verbose=False, warm_start=True, callback=stop)
    assert is_as_before()
    with pytest.warns(DeprecationWarning, match="is now `warm_start=True`"):
        old = opti.solve_sweep({p: values}, verbose=False, update_initial_guesses_between_solves=True)
    assert opti.initial()(x) == pytest.approx(old[-1](x), abs=1e-12)  # The old name: the last solution, as in 4.x
    # A warm start of one's own goes to each run
    given = opti.solve_sweep({p: values}, verbose=False, warm_start=sols[0])
    assert [sol(opti.f) for sol in given] == pytest.approx([sol(opti.f) for sol in sols], rel=1e-7)

    primal = []  # From the variables alone, as before
    opti.set_initial(x, np.ones(5))
    for value in values:
        sol = opti.solve({p: value}, verbose=False)
        opti.set_initial(sol)
        primal.append(sol.iterations)
        # (Where `x[0] <= 2 * x[1]` is only just active, the solutions differ by up to the square root of the tolerance.)
        assert sol(opti.f) == pytest.approx(sols[len(primal) - 1](opti.f), rel=1e-7)
    assert warm[0] == primal[0]
    assert sum(warm[1:]) < 0.7 * sum(primal[1:])


def two_basins_sweep():
    """
    Minima near x = -2 and 2, of which the one at -2 is better for p > 0. From the guess 0.3, the solver goes towards
    the worse one for p < 4.7, where the slope at the guess points that way.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=0.3, scale=1)
    p = opti.parameter(1)
    opti.minimize((x**2 - 4) ** 2 + p * x)
    return opti, x, p


def test_solve_sweep_solves_again_from_a_better_neighbor(capsys):
    """A run that ends in a worse optimum than a neighbor's design gives there is solved again from that design."""
    opti, x, p = two_basins_sweep()
    values = np.array([8, 6, 3, 2, 1])
    alone = opti.solve_sweep({p: values}, verbose=False)  # As by default
    assert [sol(x) > 0 for sol in alone] == [False, False, True, True, True]

    sols = opti.solve_sweep({p: values}, check_neighbors=True)
    assert all(sol(x) < 0 for sol in sols)
    assert [sol(opti.f) for sol in sols] == pytest.approx([sol(opti.f) for sol in alone][:2] + [
        min(f) for f in [[(y**2 - 4) ** 2 + v * y for y in onp.linspace(-3, 0, 30001)] for v in (3, 2, 1)]
    ], abs=1e-6)
    # Each from the one before it, which is better there
    assert [sol.stats().get("resolved_from") for sol in sols] == [None, None, (1,), (2,), (3,)]
    output = capsys.readouterr().out
    assert "Run 3/5 again, from run 2" in output
    assert "Solved 3 runs again from a neighbor's design" in output
    assert opti.initial()(x) == 0.3


def test_solve_sweep_takes_only_feasible_designs_of_neighbors(capsys):
    """A neighbor's design that scores better but breaks this run's requirement says nothing: no run is solved again."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0, scale=1)
    p = opti.parameter(1)
    opti.subject_to(x <= p)
    opti.minimize(-x + 0.1 * x**2)
    sols = opti.solve_sweep({p: np.array([1, 2, 3])}, check_neighbors=True)
    assert [sol(x) for sol in sols] == pytest.approx([1, 2, 3], abs=1e-6)
    assert "again" not in capsys.readouterr().out


def test_solve_sweep_solves_a_failed_run_again_from_a_neighbor():
    """For p = 14, the model is NaN at the initial guess, so the solve fails there, but not from the neighbor's design."""
    opti, x, p = two_basins_sweep()
    opti.minimize((x**2 - 4) ** 2 + p * x + np.sqrt(4 - p * x))
    alone = opti.solve_sweep({p: np.array([8, 14])}, verbose=False)
    assert alone[0](x) < 0 and alone[1] is None
    sols = opti.solve_sweep({p: np.array([8, 14])}, verbose=False, check_neighbors=True)
    assert sols[0](x) == pytest.approx(alone[0](x))
    assert sols[1].stats()["resolved_from"] == (0,) and sols[1](x) < -2


def test_solve_sweep_continues_a_failed_run_from_a_neighbor(capsys):
    """
    With `warm_start=True`, a run that failed from the initial guess, before any run converged, is solved again from the
    run after it, as the runs after a converged one start from it. For p = 14, the model is NaN at the initial guess.
    """
    opti, x, p = two_basins_sweep()
    opti.minimize((x**2 - 4) ** 2 + p * x + np.sqrt(4 - p * x))
    sols = opti.solve_sweep({p: np.array([14, 8])}, warm_start=True)
    assert sols[1](x) < 0 and sols[0](x) < -2
    assert sols[0].stats()["resolved_from"] == (1,) and list(sols.status) == ["converged", "converged"]
    output = capsys.readouterr().out
    assert "Run 1/2 again, from run 2" in output
    assert "Solved 1 failed run again from a neighbor that converged: run 1 from run 2." in output


def test_solve_sweep_gives_the_same_digits_in_another_process():
    """
    A sweep with warm starts through NeuralFoil's block gives the same numbers, to the last digit, in each process, also
    with another order of sets and dictionaries of strings (`PYTHONHASHSEED`).
    """
    code = """
        import aerosandbox as asb, aerosandbox.numpy as np
        opti = asb.Opti()
        speed = opti.variable(init_guess=10, log_transform=True)  # m/s
        alpha = opti.variable(init_guess=3, lower=-5, upper=12)  # deg
        weight = opti.parameter(5.0)  # N, of a wing of 0.25 m chord and 1 m span
        aero = asb.Airfoil("sd7037").get_aero_from_neuralfoil(
            alpha_deg=alpha, Re=speed * 0.25 / 1.5e-5, model_size="small"
        )
        opti.subject_to(0.5 * 1.225 * speed**2 * 0.25 * aero["CL"] == weight)
        opti.minimize(0.5 * 1.225 * speed**3 * 0.25 * aero["CD"])  # W of drag
        sweep = opti.solve_sweep({weight: np.linspace(3, 9, 4)}, warm_start=True, verbose=False)
        print([(sol.iterations, repr(float(sol(speed))), repr(float(sol(alpha)))) for sol in sweep])
    """
    first, second = (run_python(code, PYTHONHASHSEED=seed) for seed in ("0", "1"))
    assert "(" in first and first == second


def test_solve_sweep_without_numpy_warnings():
    """
    IPOPT may try points where a constraint is infinite, also in a solve that succeeds. This gave the
    warning "divide by zero encountered in run (vectorized)".
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1, lower=0)
    p = opti.parameter(value=1)
    opti.minimize(x + p / x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sols = opti.solve_sweep({p: [[1, 4], [9, 16]]}, verbose=False)
    assert [[sol(x) for sol in row] for row in sols] == [
        pytest.approx([1, 2]),
        pytest.approx([3, 4]),
    ]


def test_solve_sweep_of_a_vector():
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=1, shape=2)
    opti.subject_to([x[0] >= p, x[1] == 2 * p, x <= 5])
    opti.minimize(np.sum(x**2))
    get_values = opti.solve_sweep(
        {p: np.array([[7, 1, 2]])}, verbose=False
    )
    assert get_values(x) == pytest.approx(
        np.array([[[np.nan, np.nan], [1, 2], [2, 4]]]), nan_ok=True, abs=1e-3
    )
    assert get_values(x[0]).shape == (1, 3)
    assert get_values(p) == pytest.approx(np.array([[np.nan, 1, 2]]), nan_ok=True)


def test_solve_sweep_of_an_object():
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=1)
    opti.subject_to([x >= p, x <= 5])
    opti.minimize(x**2)
    get_values = opti.solve_sweep(
        {p: np.array([7, 1, 2])}, verbose=False
    )
    failed, first, second = get_values(asb.OperatingPoint(velocity=x))
    assert np.isnan(failed)
    assert [first.velocity, second.velocity] == pytest.approx([1, 2], abs=1e-3)
    # A list, tuple or dictionary gives one of arrays, as `sol()` gives one of values: it gave an array of them
    values, names = get_values([x, "name"])
    assert values == pytest.approx([np.nan, 1, 2], nan_ok=True, abs=1e-3)
    assert np.isnan(names[0]) and list(names[1:]) == ["name", "name"]
    by_name = get_values({"x": x, "pair": (x, 2 * x)})
    assert by_name["pair"][1] == pytest.approx([np.nan, 2, 4], nan_ok=True, abs=1e-3)
    assert by_name["x"] == pytest.approx(values, nan_ok=True)


@pytest.mark.parametrize("verbose", [True, False])
def test_solve_sweep_raises_if_the_problem_is_invalid(verbose):
    """This used to return None for all runs, as if the solver had failed."""
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=1)
    opti.minimize((x - p) ** 2)
    with pytest.raises(TypeError, match="Constraint type unknown"):
        opti.subject_to(x)
    with pytest.raises(RuntimeError, match="No such IPOPT option"):
        opti.solve_sweep(
            {p: np.array([1, 2])},
            verbose=verbose,
            options={"ipopt.nonsense": 1},
        )


@pytest.mark.parametrize("where", ["solver", "callback", "black box", "black box of the parameter alone"])
def test_ctrl_c_stops_a_sweep(where):
    """With Ctrl-C, Python raises a `KeyboardInterrupt`. It must not count as one failed run of many."""
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=onp.zeros(10_000))
    f = np.sum(np.exp(-p * x))  # It has no minimum, so this takes minutes
    if where == "black box":
        is_solving = []
        f = f + asb.black_box(lambda y: _thread.interrupt_main() if is_solving else y)(
            x[0]
        )
        is_solving.append(True)
    if where == "black box of the parameter alone":  # Computed once per solve, outside IPOPT
        is_solving = []
        f = f + asb.black_box(lambda y: _thread.interrupt_main() if is_solving else y)(p)
        is_solving.append(True)
    opti.minimize(f)
    # Else IPOPT stops at an "acceptable" point after 28 iterations, or at the sweep's 200, before the timer with smf-solver.
    options: dict = {
        "on_failure": "last",
        "tolerance": 1e-300,
        "max_iter": 10_000,
        "options": {"ipopt.acceptable_iter": 0},
    }
    timer = threading.Timer(0.5, _thread.interrupt_main)
    if where == "callback":
        options["callback"] = lambda i: _thread.interrupt_main()
    if where == "solver":
        timer.start()
    # The processes of `pytest -n` ignore Ctrl-C
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            opti.solve_sweep({p: np.ones(3)}, verbose=False, **options)
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, handler)


def test_error_of_a_black_box_of_the_parameters_alone(capfd):
    """
    It is computed once per solve, outside IPOPT. If it fails, the solve fails as with a black box of the variables, with
    the same status, `on_failure="last"`'s point, failed starts, and the error printed.
    """
    results = []
    for of_parameter in (False, True):
        opti = asb.Opti()
        p = opti.parameter(1.0)
        x = opti.variable(init_guess=1.0)
        is_solving = []

        def box(y):
            if is_solving:
                raise ValueError("The box failed.")
            return y

        opti.minimize((x - 2) ** 2 + asb.black_box(box)(p if of_parameter else x))
        is_solving.append(True)
        with pytest.raises(RuntimeError) as error:
            opti.solve(verbose=False)
        assert (getattr(opti._engine, "_parametric", None) is not None) == of_parameter
        sol = opti.solve(verbose=False, on_failure="last")
        with pytest.raises(RuntimeError) as failed:
            opti.solve_multistart(n_starts=2, verbose=False)
        assert "The box failed." in capfd.readouterr().err
        results.append((type(error.value), str(error.value), sol.status, sol(x), str(failed.value)))
    assert results[0] == results[1]


def test_ctrl_c_while_reading_the_solution(monkeypatch):
    """
    Ctrl-C while the solution is read out of CasADi raises a `KeyboardInterrupt`. (CasADi's `DM.full()` calls
    `DM.toarray()`, and gave None when Ctrl-C stopped it.)
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.minimize((x - 2) ** 2)
    opti.solve(verbose=False)
    toarray = cas.DM.toarray

    def interrupted(self, *args, **kwargs):
        monkeypatch.setattr(cas.DM, "toarray", toarray)
        raise KeyboardInterrupt

    monkeypatch.setattr(cas.DM, "toarray", interrupted)
    with pytest.raises(KeyboardInterrupt):
        opti.solve(verbose=False)
    assert opti.solve(verbose=False)(x) == pytest.approx(2)


### Derivatives


@pytest.mark.parametrize(
    "method, n_points",
    [
        ("trapezoidal", 2),
        ("trapezoid", 5),
        ("Forward Euler", 5),
        ("backward_euler", 5),
        ("cubic", 5),
        ("simpson", 5),
        ("hermite simpson", 5),
    ],
)
def test_derivative_of(method, n_points):
    """A linear speed, on an uneven grid, is exact for all methods, except for those of first order."""
    t = np.linspace(0, 1, n_points) ** 1.5
    opti = asb.Opti()
    x = opti.variable(init_guess=t)
    v = opti.derivative_of(x, t, derivative_init_guess=1, method=method)
    a = opti.derivative_of(v, t, derivative_init_guess=1, method="trapezoidal")
    opti.subject_to([x[0] == 1, v[0] == 2, a == 6])
    sol = opti.solve(verbose=False)
    assert sol(v) == pytest.approx(2 + 6 * t)
    if "euler" not in method.lower():
        assert sol(x) == pytest.approx(1 + 2 * t + 3 * t**2)
    else:
        v_used = sol(v)[:-1] if "forward" in method.lower() else sol(v)[1:]
        assert np.diff(sol(x)) == pytest.approx(v_used * np.diff(t))


def test_derivative_with_a_scale_for_each_point():
    """The derivative of exp(t) is exp(t). This used to be off by up to 200%, since it differentiated exp(t) / scale."""
    t = np.linspace(0, 1, 41)

    opti = asb.Opti()
    x = opti.variable(init_guess=np.exp(t))
    opti.subject_to(x == np.exp(t))
    derivative = opti.derivative_of(
        x, t, derivative_init_guess=1, derivative_scale=np.exp(t)
    )
    opti.subject_to(derivative[0] == 1)
    assert opti.solve(verbose=False)(derivative) == pytest.approx(np.exp(t), rel=1e-3)


@pytest.mark.parametrize("kind", ["float", "array", "variable"])
def test_constrain_derivative_that_is_constant(kind):
    t = np.linspace(0, 1, 11)

    opti = asb.Opti()
    x = opti.variable(init_guess=0, shape=11)
    slope = opti.variable(init_guess=1)
    opti.subject_to([x[0] == 0, slope == 2])
    opti.constrain_derivative(
        derivative={"float": 2.0, "array": np.array([2.0]), "variable": slope}[kind],
        variable=x,
        with_respect_to=t,
    )
    assert opti.solve(verbose=False)(x) == pytest.approx(2 * t)


def test_constrain_derivative_of_a_constant():
    """If a variable is the same at all points, its derivative is zero."""
    opti = asb.Opti()
    speed = opti.variable(init_guess=1)
    acceleration = opti.variable(init_guess=1)
    opti.constrain_derivative(acceleration, speed, with_respect_to=np.linspace(0, 1, 5))
    opti.minimize((speed - 3) ** 2 + (acceleration - 1) ** 2)
    assert opti.solve(verbose=False)([speed, acceleration]) == pytest.approx([3, 0])


def test_constrain_derivatives_with_a_forgotten_state():
    """A state that was not passed is the number 0. That should not force its derivative to be zero."""
    opti = asb.Opti()
    dyn = asb.DynamicsPointMass1DHorizontal(
        mass_props=asb.MassProperties(mass=1),
        u_e=opti.variable(init_guess=1, shape=11),  # And no x_e
    )
    with pytest.raises(ValueError, match=r"'x_e'(.|\n)*forgot to pass a state"):
        dyn.constrain_derivatives(opti, np.linspace(0, 1, 11))
    dyn.constrain_derivatives(opti, np.linspace(0, 1, 11), which=["u_e"])


def test_derivative_of_vectors_with_different_lengths():
    opti = asb.Opti()
    x = opti.variable(init_guess=0, shape=5)
    with pytest.raises(ValueError, match="same length"):
        opti.derivative_of(x, np.linspace(0, 1, 4), derivative_init_guess=1)


def test_derivative_of_arrays_needs_axis():
    """For arrays with two or more axes, which one belongs to time is not guessed: a trajectory of vectors is (n, 3)."""
    opti = asb.Opti()
    t = np.linspace(0, 1, 4)
    with pytest.raises(ValueError, match="axis=0"):
        opti.derivative_of(opti.variable(np.zeros((4, 3))), t, derivative_init_guess=1)
    with pytest.raises(ValueError, match="axis=0"):
        opti.constrain_derivative(opti.variable(np.zeros((4, 3))), np.zeros(4), t)
    assert np.shape(opti.derivative_of(opti.variable(np.zeros(4)), t, 1)) == (4,)


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("method", ["trapezoidal", "cubic", "hermite simpson"])
def test_derivative_of_several_quantities(axis, method):
    """The derivative of an array with three dimensions, along any axis, is that of its rows one by one."""
    t = np.linspace(0, 1, 5) ** 1.1

    def solve(values, axis):
        """Find the values whose slopes are smallest, but these at both ends and with these slopes in the middle."""
        opti = asb.Opti()
        x = opti.variable(init_guess=values)
        slope = opti.derivative_of(
            x,
            t,
            derivative_init_guess=1,
            derivative_scale=1 + np.abs(values),
            method=method,
            axis=axis,
        )
        x_, slope_, values_ = (np.moveaxis(i, axis, 0) for i in (x, slope, values))
        opti.subject_to([x_[0] == values_[0], x_[-1] == values_[-1]])
        opti.minimize(np.sum(slope_**2) + np.sum((slope_[2] - values_[2]) ** 2))
        return opti.solve(verbose=False)([x, slope])

    values = onp.sin(onp.arange(30)).reshape(2, 3, 5)
    expected = [solve(row, -1) for row in values.reshape(-1, 5)]
    results = solve(np.moveaxis(values, -1, axis), axis)
    for result, rows in zip(results, zip(*expected)):
        assert np.moveaxis(result, axis, -1).reshape(-1, 5) == pytest.approx(
            np.stack(rows), abs=1e-6
        )


def get_n_rows(opti) -> int:
    """The number of constraints that IPOPT sees, besides the bounds of the variables."""
    engine = opti._engine
    assert isinstance(engine, _casadi_engine.CasadiEngine)
    return engine._solver.size1_in("lbg")


def make_problem_with_bounds():
    """Bounds of every kind that IPOPT gets as bounds of the variables, and three constraints that stay rows."""
    opti = asb.Opti()
    x = opti.variable(init_guess=np.ones(4), scale=2, lower=0.5)
    y = opti.variable(init_guess=3.0, scale=10, log_transform=True, upper=2)
    p = opti.parameter(0.2)
    constraints = [
        x[1:3] <= 0.8,  # A slice
        x[3] >= 1.5,
        2 * x[3] >= 4,  # The tighter one on the same element
        asb.Opti.bounded(-1, x[0], 0.7),
        x[0] >= p,  # Rows: a limit that is a parameter, an equality, and a sum
        x[2] == 0.6,
        x[1] ** 2 + y >= 1,
    ]
    duals = opti.subject_to(constraints)
    opti.minimize(np.sum((x - np.array([0, 1, 0.3, 1])) ** 2) + (y - 3) ** 2)
    return opti, x, y, constraints, duals


def test_simple_bounds_go_to_ipopt():
    """With the same solution and duals as constraints, for each constraint as written."""
    results = []
    for detect_simple_bounds in (False, True):
        opti, x, y, constraints, duals = make_problem_with_bounds()
        sol = opti.solve(verbose=False, detect_simple_bounds=detect_simple_bounds)
        assert get_n_rows(opti) == (13 if not detect_simple_bounds else 3)
        for c, d in zip(constraints, duals):
            assert np.all(sol(opti.dual(c)) == sol(d))
        results.append([sol(x), sol(y), *(sol(d) for d in duals), sol(opti.lam_g)])
    assert onp.hstack(results[1][:6]) == pytest.approx([0.5, 0.8, 0.6, 2, 2, 0.4, 0, 0, 1, 0], abs=1e-7)
    for got, expected in zip(*results[::-1]):
        assert got == pytest.approx(expected, abs=1e-7)


def test_simple_bounds_in_a_callback_and_a_warm_start():
    opti, x, y, constraints, duals = make_problem_with_bounds()
    values = []
    sol = opti.solve(verbose=False, detect_simple_bounds=True, callback=lambda i: values.append(opti.value(duals[2])))
    assert len(values) == sol.iterations + 1
    assert values[-1] == sol(duals[2]) == pytest.approx(1, abs=1e-7)
    opti.set_initial(sol, initialize_duals=True)
    again = opti.solve(verbose=False, detect_simple_bounds=True)
    assert again(duals[2]) == pytest.approx(1, abs=1e-7)
    assert again.iterations < sol.iterations


@pytest.mark.parametrize("upper", [1, 0.5])
def test_simple_bounds_that_meet_or_cross_stay_constraints(upper):
    opti = asb.Opti()
    x = opti.variable(init_guess=0.0, shape=2)
    opti.subject_to([x >= 1, x[0] <= upper])
    opti.minimize(np.sum(x**2))
    if upper < 1:
        with pytest.raises(RuntimeError, match="Solver failed"):
            opti.solve(verbose=False, detect_simple_bounds=True)
    else:
        assert opti.solve(verbose=False, detect_simple_bounds=True)(x) == pytest.approx([1, 1])
    assert get_n_rows(opti) == 2  # Those of x[0]
