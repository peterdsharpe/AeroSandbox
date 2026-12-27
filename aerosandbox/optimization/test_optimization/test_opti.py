"""
What `Opti` promises: each option of its methods, on small problems whose solutions are clear.

Whole problems are in `test_opti_known_problems.py`, and `OptiSol` is in `test_opti_sol.py`.
"""

import copy
import re
import warnings

import casadi as cas
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox._version5 import AeroSandboxFutureWarning


def get_initial_guess(opti, x):
    return opti.debug.value(x, opti.initial())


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
    assert solve(3, init_guess=10, lower_bound=5) == pytest.approx(5)
    assert solve(3, init_guess=10, upper_bound=2) == pytest.approx(2)
    assert solve(3, init_guess=1, lower_bound=0.5, upper_bound=4) == pytest.approx(3)

    ### Vectors, with bounds for all elements or for each one
    assert solve(3, init_guess=1, n_vars=2) == pytest.approx([3, 3])
    target = np.array([1, 2, 3])
    guess = np.array([5, 1, 1])
    assert solve(target, init_guess=guess) == pytest.approx(target)
    assert solve(target, init_guess=guess, upper_bound=1.5) == pytest.approx(
        [1, 1.5, 1.5]
    )
    assert solve(
        target, init_guess=guess, lower_bound=np.array([2, 1, 4])
    ) == pytest.approx([2, 2, 4])


def test_variable_scale():
    """
    The solver sees the variable divided by its scale. By default, that is the average size of the initial guess, or,
    for a log-transformed variable, the logarithm itself.
    """
    opti = asb.Opti()
    variables = [
        opti.variable(init_guess=np.array([200, -400])),
        opti.variable(init_guess=200, scale=50),
        opti.variable(init_guess=0),
        opti.variable(init_guess=200, log_transform=True),
        opti.variable(init_guess=200, log_transform=True, scale=50),
    ]
    opti.minimize(sum(np.sum(x) for x in variables))
    assert get_initial_guess(opti, opti.x) == pytest.approx(
        [200 / 300, -400 / 300, 200 / 50, 0, np.log(200), np.log(200) * 200 / 50]
    )
    for x, value in zip(variables, [np.array([200, -400]), 200, 0, 200, 200]):
        assert get_initial_guess(opti, x) == pytest.approx(value)


def test_variable_with_invalid_options():
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    for error, message, kwargs in [
        (
            ValueError,
            "length 2, but `n_vars` is 3",
            {"init_guess": [1, 2], "n_vars": 3},
        ),
        (ValueError, "scale", {"init_guess": 1, "scale": -1}),
        (ValueError, "scale", {"init_guess": 1, "scale": 0}),
        (ValueError, "positive", {"init_guess": -1, "log_transform": True}),
        (TypeError, "existing Opti variable", {"init_guess": 2 * x}),
    ]:
        with pytest.raises(error, match=message):
            opti.variable(**kwargs)
    # These used to give NaN in a constraint, and an unclear error of the solver.
    for bounds in ({"lower_bound": -1}, {"upper_bound": -1}, {"upper_bound": 0}):
        with pytest.raises(ValueError, match="log-transformed"):
            opti.variable(init_guess=1, log_transform=True, **bounds)


@pytest.mark.filterwarnings("ignore:divide by zero")
def test_log_transform_with_a_lower_bound_of_zero():
    assert solve_for_distance(
        2, init_guess=1, log_transform=True, lower_bound=0
    ) == pytest.approx(2)


def test_default_initial_guess_is_within_bounds():
    """It used to be 0 (or 1), even outside of the bounds, where the model may not be defined."""

    def get_default(**kwargs):
        opti = asb.Opti()
        with pytest.warns(UserWarning, match="No initial guess"):
            x = opti.variable(**kwargs)
        return get_initial_guess(opti, x)

    assert get_default() == 0
    assert get_default(lower_bound=-1, upper_bound=1) == 0
    assert get_default(lower_bound=5, upper_bound=60) == 5
    assert get_default(upper_bound=-2) == -2
    assert get_default(log_transform=True) == 1
    assert get_default(log_transform=True, lower_bound=20) == pytest.approx(20)
    assert get_default(n_vars=3, lower_bound=np.array([-1, 0, 2])) == pytest.approx(
        [0, 0, 2]
    )

    # A bound that is a parameter
    opti = asb.Opti()
    with pytest.warns(UserWarning, match="Defaulting to 7"):
        x = opti.variable(lower_bound=opti.parameter(7))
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
        lower_bound=sizes * np.array([1e-3, 2, 1e-3]),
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
        variable_categories_to_freeze=categories[by], freeze_style=freeze_style
    )
    frozen = opti.variable(
        init_guess=5, category="Wing", freeze=by == "argument", upper_bound=5
    )
    vector = opti.variable(
        init_guess=2, n_vars=3, category="Wing", freeze=by == "argument"
    )
    free = opti.variable(init_guess=1)
    opti.minimize((frozen - 3) ** 2 + np.sum(vector**2) + (free - frozen) ** 2)
    sol = opti.solve(verbose=False)

    assert sol(frozen) == 5
    assert sol(vector) == pytest.approx([2, 2, 2])
    assert sol(free) == pytest.approx(1 if by == "all" else 5)
    assert isinstance(frozen, cas.MX) == (freeze_style == "parameter")

    with pytest.raises(RuntimeError, match="infeasible"):
        opti.variable(init_guess=5, freeze=True, lower_bound=6)


def test_invalid_freeze_style():
    opti = asb.Opti(freeze_style="nope")
    with pytest.raises(ValueError, match="freeze_style"):
        opti.variable(init_guess=1, freeze=True)


def test_frozen_variable_from_another_expression():
    """With the style "float", a frozen variable can be any expression."""
    opti = asb.Opti(freeze_style="float")
    x = opti.variable(init_guess=1)
    y = opti.variable(init_guess=2 * x, freeze=True)
    opti.minimize((x - 3) ** 2)
    assert opti.solve(verbose=False)(y) == pytest.approx(6)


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


@pytest.mark.parametrize("container", [list, tuple, iter, lambda x: (c for c in x)])
def test_constraints_in_any_container(container):
    """Those from a generator used to be dropped without a message."""
    opti = asb.Opti()
    x = opti.variable(init_guess=5, n_vars=3)
    opti.subject_to(container([x[0] >= 1, x[1] >= 2, [x[2] >= 3, x <= 9]]))
    opti.minimize(np.sum(x))
    assert opti.solve(verbose=False)(x) == pytest.approx([1, 2, 3])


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
    opti.minimize((x - 3) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(3)


def test_constraints_on_parameters_are_checked_when_solving():
    """These used to be checked only when declared, so that solves with other values ignored them."""
    opti = asb.Opti()
    p = opti.parameter(1)
    frozen = opti.variable(init_guess=1, freeze=True, upper_bound=3)
    x = opti.variable(init_guess=1)
    opti.subject_to([x >= 0, p <= 2])
    opti.minimize((x - p * frozen) ** 2)

    assert opti.solve({p: 2}, verbose=False)(x) == pytest.approx(2)
    with pytest.raises(RuntimeError, match="infeasible") as error:
        opti.solve({p: 2.5, frozen: 4}, verbose=False)
    assert "`p <= 2` (test_opti.py:" in str(error.value)
    assert "`frozen (upper bound)` (test_opti.py:" in str(error.value)

    # They are infeasible points of a sweep.
    get_values = opti.solve_sweep(
        {p: np.array([3, 1, 2]), frozen: 1}, verbose=False, return_callable=True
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
        n_starts=2, verbose=False, solve_kwargs={"parameter_mapping": {p: 2}}
    )
    assert sol(x) == pytest.approx(2)


def test_ignored_constraints_on_parameters():
    opti = asb.Opti(ignore_violated_parametric_constraints=True)
    p = opti.parameter(1)
    x = opti.variable(init_guess=1)
    opti.subject_to(p <= 2)
    opti.minimize((x - p) ** 2)
    assert opti.solve({p: 5}, verbose=False)(x) == pytest.approx(5)


def test_declaring_many_constraints_does_not_copy_the_problem(monkeypatch):
    """`Opti.advanced` copies the whole problem, so to use it for each constraint takes quadratic time."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1, n_vars=10)

    def fail(self):
        raise AssertionError("This copies the whole problem.")

    with monkeypatch.context() as patch:
        patch.setattr(cas.Opti, "advanced", property(fail))
        for i in range(10):
            opti.subject_to(x[i] >= i)

    opti.minimize(np.sum(x**2))
    assert opti.solve(verbose=False)(x) == pytest.approx(np.arange(10), abs=1e-3)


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
    same = opti.parameter(2, n_params=2)
    x = opti.variable(init_guess=1, n_vars=2)
    opti.minimize(np.sum((x - p - vector * same) ** 2))

    assert opti.solve(verbose=False)(x) == pytest.approx([7, 7])
    opti.set_value(p, 10)
    assert opti.solve(verbose=False)(x) == pytest.approx([12, 12])
    sol = opti.solve({p: 0, vector: [2, 3]}, verbose=False)
    assert sol(x) == pytest.approx([4, 6])
    assert sol(vector) == pytest.approx([2, 3])
    assert opti.solve({p: 0, vector: 4}, verbose=False)(x) == pytest.approx([8, 8])

    # This used to talk about cached solutions.
    with pytest.raises(RuntimeError, match="2 element.* 5 element"):
        opti.solve({vector: np.ones(5)}, verbose=False)
    with pytest.raises(
        TypeError, match="`parameter_mapping` must be CasADi parameters"
    ):
        opti.solve({"p": 1}, verbose=False)


def test_parameter_mapping_of_an_earlier_solve_warns():
    """In AeroSandbox 5.0, a value in `parameter_mapping` holds only for its solve."""
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=3)
    opti.minimize((x - p) ** 2)
    opti.subject_to(x >= 0)
    assert opti.solve({p: 2}, verbose=False)(x) == pytest.approx(2)
    with pytest.warns(AeroSandboxFutureWarning, match="earlier solve gave to `p`"):
        assert opti.solve(verbose=False)(x) == pytest.approx(2)  # As before

    with warnings.catch_warnings():
        warnings.simplefilter("error", AeroSandboxFutureWarning)
        assert opti.solve({p: 3}, verbose=False)(x) == pytest.approx(3)
        opti.set_value(p, 4)
        assert opti.solve(verbose=False)(x) == pytest.approx(4)
        opti.solve({p: 4}, verbose=False)
        # The same value as in AeroSandbox 5.0
        assert opti.solve(verbose=False)(x) == pytest.approx(4)
        opti.solve_sweep({p: np.array([5, 6])}, verbose=False)
    for later in [opti.check, opti.explain_infeasibility, opti.solve_multistart]:
        with pytest.warns(AeroSandboxFutureWarning, match="earlier solve gave to `p`") as caught:
            later()
        assert caught[0].filename == __file__  # The line that called it

    ### An element of a vector parameter
    opti = asb.Opti()
    p = opti.parameter([1, 2])
    x = opti.variable(init_guess=[0, 0])
    opti.minimize(np.sum((x - p) ** 2))
    assert opti.solve({p[0]: 5}, verbose=False)(x) == pytest.approx([5, 2])
    with pytest.warns(AeroSandboxFutureWarning, match="earlier solve gave to `p`"):
        assert opti.solve(verbose=False)(x) == pytest.approx([5, 2])  # As before
    opti.set_value(p[1], 3)  # Still uses the 5
    with pytest.warns(AeroSandboxFutureWarning, match="earlier solve gave to `p`"):
        assert opti.solve(verbose=False)(x) == pytest.approx([5, 3])
    opti.set_value(p[0], 5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AeroSandboxFutureWarning)
        assert opti.solve(verbose=False)(x) == pytest.approx([5, 3])
    # Then another element: in AeroSandbox 5.0, the first one is back to its set value
    opti.set_value(p, [1, 2])
    opti.solve({p[0]: 5}, verbose=False)
    with pytest.warns(AeroSandboxFutureWarning, match="earlier solve gave to `p`"):
        assert opti.solve({p[1]: 6}, verbose=False)(x) == pytest.approx([5, 6])
    with warnings.catch_warnings():
        warnings.simplefilter("error", AeroSandboxFutureWarning)
        assert opti.solve({p[0]: 5, p[1]: 6}, verbose=False)(x) == pytest.approx([5, 6])


def test_check_and_explain_infeasibility_take_a_parameter_mapping():
    """As in AeroSandbox 5.0, its values hold only for that call. (From `test_a_value_for_one_solve_holds_only_for_it`.)"""
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=1, upper_bound=10)
    opti.subject_to(x >= p)
    opti.minimize(x**2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AeroSandboxFutureWarning)
        opti.check({p: 5}), opti.explain_infeasibility({p: 5})
        assert not opti.explain_infeasibility({p: 12})["feasible"]
        assert opti.value(p) == 1
        assert opti.explain_infeasibility()["feasible"]
        assert not opti.check()["problems"]
        assert opti.solve(verbose=False)(x) == pytest.approx(1)


### `Opti.solve()`


def test_failed_solves():
    """By default, they raise an error with advice. With "return_last", there is a result and a warning."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    opti.subject_to([x >= 10, x <= 5])
    opti.minimize(x)
    with pytest.raises(RuntimeError) as error:
        opti.solve(verbose=False)
    assert "explain_infeasibility" in error.value.__notes__[0]
    with pytest.warns(UserWarning, match="Optimization failed"):
        sol = opti.solve(verbose=False, behavior_on_failure="return_last")
    assert not sol.stats()["success"]
    assert np.isfinite(sol(x))

    with pytest.raises(
        ValueError, match="behavior_on_failure"
    ):  # Was: UnboundLocalError
        opti.solve(verbose=False, behavior_on_failure="return-last")


def test_solver_limits_and_options():
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.minimize((x - 1) ** 4)

    def get_stats(**kwargs):
        with pytest.warns(UserWarning, match="Optimization failed"):
            sol = opti.solve(verbose=False, behavior_on_failure="return_last", **kwargs)
        return sol.stats()

    stats = get_stats(max_iter=3)
    assert stats["iter_count"] == 3
    assert stats["return_status"] == "Maximum_Iterations_Exceeded"
    assert get_stats(max_runtime=1e-9)["return_status"] == "Maximum_WallTime_Exceeded"
    assert get_stats(options={"ipopt.max_iter": 2})["iter_count"] == 2

    loose = opti.solve(verbose=False, options={"ipopt.tol": 1e-2})
    tight = opti.solve(verbose=False, options={"ipopt.tol": 1e-10})
    assert abs(tight(x) - 1) < abs(loose(x) - 1)

    # The settings of AeroSandbox 5.0 are these options
    assert opti.solve(verbose=False, tolerance=1e-2)(x) == loose(x)
    assert opti.solve(verbose=False, tolerance=1e-10)(x) == tight(x)
    assert tight.stats()["n_call_nlp_hess_l"] > 0
    approximate = opti.solve(verbose=False, exact_hessian=False, tolerance=1e-10)
    assert approximate.stats().get("n_call_nlp_hess_l", 0) == 0
    assert approximate(x) == pytest.approx(tight(x), abs=1e-2)
    assert approximate(x) == opti.solve(
        verbose=False,
        options={"ipopt.tol": 1e-10, "ipopt.hessian_approximation": "limited-memory"},
    )(x)


@pytest.mark.parametrize("option", ["expand", "detect_simple_bounds"])
def test_other_forms_of_the_problem(option):
    opti = asb.Opti()
    x = opti.variable(init_guess=1, n_vars=3, upper_bound=2)
    opti.subject_to(np.sum(x) == 5)
    opti.minimize(np.sum(np.exp(-x * np.array([1, 2, 3]))))
    expected = opti.solve(verbose=False)(x)
    assert np.max(expected) <= 2 + 1e-6
    assert opti.solve(verbose=False, **{option: True})(x) == pytest.approx(expected)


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


def test_callback():
    """It sees each iteration, but only of the solve that got it."""
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.minimize((x - 1) ** 4)

    calls = []
    sol = opti.solve(
        verbose=False, callback=lambda i: calls.append((i, opti.debug.value(x)))
    )
    n = sol.stats()["iter_count"]
    assert [i for i, _ in calls] == list(range(n + 1))
    assert (calls[0][1], calls[-1][1]) == (5, pytest.approx(sol(x)))

    opti.solve(verbose=False)
    opti.minimize((x - 2) ** 2)
    opti.solve(verbose=False)
    assert len(calls) == n + 1


@pytest.fixture
def new_solvers(monkeypatch):
    """The names of the solvers that CasADi set up, one entry for each time."""
    names, solver = [], cas.Opti.solver

    def count(self, name, *args):
        names.append(name)
        return solver(self, name, *args)

    monkeypatch.setattr(cas.Opti, "solver", count)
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
    opti.set_value(p, 5.0)  # For the solves below

    opti.solve(verbose=False, max_iter=50)  # Another setting needs another solver.
    assert len(new_solvers) == 2

    ### Changes of the problem take effect.
    opti.subject_to(x >= 6)
    assert opti.solve(verbose=False)(x) == pytest.approx(6)
    opti.minimize((x - 7) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(7)


@pytest.mark.parametrize("initialize_duals", [False, True])
def test_warm_start(initialize_duals):
    """Starting from a solution should save iterations, and more so if IPOPT starts from its dual variables, too."""
    N = 50
    time = np.linspace(0, 1, N)
    opti = asb.Opti()
    distance = opti.parameter(1)
    x = opti.variable(init_guess=time)
    v = opti.variable(init_guess=1, n_vars=N)
    a = opti.variable(init_guess=0, n_vars=N, lower_bound=-5, upper_bound=5)
    opti.constrain_derivative(v, x, with_respect_to=time)
    opti.constrain_derivative(a, v, with_respect_to=time)
    opti.subject_to([x[0] == 0, x[-1] == distance, v[0] == 0, v[-1] == 0])
    opti.minimize(np.mean(a**2))
    sol = opti.solve(verbose=False)
    n_cold = sol.stats()["iter_count"]

    opti.set_initial_from_sol(sol, initialize_duals=initialize_duals)
    assert get_initial_guess(opti, a) == pytest.approx(sol(a))
    sol = opti.solve({distance: 1.001}, verbose=False)
    assert sol(x[-1]) == pytest.approx(1.001)
    n_warm = sol.stats()["iter_count"]
    assert n_warm < (n_cold / 2 if initialize_duals else n_cold)


def test_methods_that_are_gone_in_version_5_warn():
    """They work as before, and the warning says what to use instead."""
    opti = asb.Opti()
    p = opti.parameter(2)
    x = opti.variable(init_guess=3)
    opti.minimize((x - p) ** 2)
    sol = opti.solve(verbose=False)
    calls = {
        "opti.solve_limited()": lambda: (
            opti.solve_limited().value(x) == pytest.approx(2)
        ),
        "opti.stats()": lambda: opti.stats()["success"],
        "opti.return_status()": lambda: opti.return_status() == "Solve_Succeeded",
        "opti.value_parameters()": lambda: len(opti.value_parameters()) == 1,
        "opti.value_variables()": lambda: len(opti.value_variables()) == 1,
        "opti.to_function()": lambda: (
            opti.to_function("f", [p], [x])(5) == pytest.approx(5)
        ),
        "opti.copy()": lambda: isinstance(opti.copy(), cas.Opti),
        "opti.set_domain()": lambda: opti.set_domain(opti.x, "real") is None,
        "opti.advanced": lambda: opti.advanced.nx == 1,
        "opti.np": lambda: opti.np == 1,
        "opti.callback()": lambda: opti.callback() is None,
        "opti.solver()": lambda: opti.solver("ipopt", {"print_time": False}) is None,
        "copy.copy(opti)": lambda: copy.copy(opti).nx == 0,
        "sol.value_parameters()": lambda: len(sol.value_parameters()) == 1,
        "sol.value_variables()": lambda: len(sol.value_variables()) == 1,
    }
    for name, call in calls.items():
        with pytest.warns(
            AeroSandboxFutureWarning, match=f"`{re.escape(name)}` is gone"
        ) as caught:
            assert call(), name
        assert caught[0].filename == __file__, name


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
    assert [line.split("|")[0].strip() for line in lines[1:]] == [
        f"Run {i}/6" for i in range(1, 7)
    ]
    assert ["Failed" in line for line in lines[1:]] == [False, True, False] * 2
    assert ["Solved" in line for line in lines[1:]] == [True, False, True] * 2

    get_values = opti.solve_sweep(values, verbose=False, return_callable=True)
    assert get_values(q * x**2) == pytest.approx(
        np.array([[1, np.nan, 4], [10, np.nan, 40]]), nan_ok=True, rel=1e-5
    )
    assert capsys.readouterr().out == ""


def test_solve_sweep_with_options():
    """`solve_kwargs` go to each solve, and each solve can start from the last one."""
    opti = asb.Opti()
    x = opti.variable(init_guess=30)
    p = opti.parameter(1)
    opti.minimize((x - p) ** 4)

    def count_iterations(**kwargs):
        sols = opti.solve_sweep({p: np.linspace(1, 1.1, 3)}, verbose=False, **kwargs)
        return [None if sol is None else sol.stats()["iter_count"] for sol in sols]

    n = count_iterations(garbage_collect_between_runs=True)
    assert min(n) > 5
    assert count_iterations(solve_kwargs={"max_iter": 2}) == [None] * 3
    n_continued = count_iterations(update_initial_guesses_between_solves=True)
    assert n_continued[0] == n[0] and n_continued[2] < n[2]


def test_solve_sweep_without_numpy_warnings():
    """
    IPOPT may try points where a constraint is infinite, also in a solve that succeeds. This gave the
    warning "divide by zero encountered in run (vectorized)".
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1, lower_bound=0)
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
    x = opti.variable(init_guess=1, n_vars=2)
    opti.subject_to([x[0] >= p, x[1] == 2 * p, x <= 5])
    opti.minimize(np.sum(x**2))
    get_values = opti.solve_sweep(
        {p: np.array([[7, 1, 2]])}, verbose=False, return_callable=True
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
        {p: np.array([7, 1, 2])}, verbose=False, return_callable=True
    )
    failed, first, second = get_values(asb.OperatingPoint(velocity=x))
    assert np.isnan(failed)
    assert [first.velocity, second.velocity] == pytest.approx([1, 2], abs=1e-3)
    failed, first, second = get_values([x, "name"])
    assert second == [pytest.approx(2, abs=1e-3), "name"]


@pytest.mark.parametrize("verbose", [True, False])
def test_solve_sweep_raises_if_the_problem_is_invalid(verbose):
    """This used to return None for all runs, as if the solver had failed."""
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=1)
    opti.minimize((x - p) ** 2)
    with pytest.raises(RuntimeError, match="Constraint type unknown"):
        opti.subject_to(x)  # Not a constraint. CasADi 3.8 already finds this here.
        opti.solve_sweep({p: np.array([1, 2])}, verbose=verbose)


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
    x = opti.variable(init_guess=0, n_vars=11)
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
        u_e=opti.variable(init_guess=1, n_vars=11),  # And no x_e
    )
    with pytest.raises(ValueError, match=r"'x_e'(.|\n)*forgot to pass a state"):
        dyn.constrain_derivatives(opti, np.linspace(0, 1, 11))
    dyn.constrain_derivatives(opti, np.linspace(0, 1, 11), which=["u_e"])


def test_derivative_of_vectors_with_different_lengths():
    opti = asb.Opti()
    x = opti.variable(init_guess=0, n_vars=5)
    with pytest.raises(ValueError, match="same length"):
        opti.derivative_of(x, np.linspace(0, 1, 4), derivative_init_guess=1)


def test_derivative_of_an_array_with_two_axes_warns():
    """In AeroSandbox 5.0, these need `axis=`."""
    opti = asb.Opti()
    time = np.linspace(0, 1, 5)
    for shape, error in [((5, 3), "Dimension mismatch"), ((3, 5), "same length")]:
        with pytest.warns(
            AeroSandboxFutureWarning, match=re.escape(f"{shape}") + ".*need `axis=`"
        ) as caught:
            with pytest.raises((RuntimeError, ValueError), match=error):  # As before
                opti.derivative_of(np.ones(shape), time, derivative_init_guess=0)
        assert len(caught) == 1
    x = opti.variable(init_guess=time)
    with pytest.warns(AeroSandboxFutureWarning, match=r"\(5, 1\)"):
        opti.constrain_derivative(np.ones((5, 1)), x, time)
    # As before: the derivative of a vector, compared with each element of this column
    assert opti.ng == 16
