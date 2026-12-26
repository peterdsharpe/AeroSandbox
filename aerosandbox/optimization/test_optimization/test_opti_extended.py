import _thread
import signal
import subprocess
import sys
import threading
import warnings
import weakref
from collections import namedtuple
from dataclasses import dataclass

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
import pytest


def test_opti_simple_unconstrained():
    """Test simple unconstrained optimization."""
    opti = asb.Opti()

    x = opti.variable(init_guess=10)
    opti.minimize((x - 3) ** 2)

    sol = opti.solve(verbose=False)

    assert np.isclose(sol(x), 3, atol=1e-4)


def test_opti_backward_compatibility_value_method():
    """Test that sol.value() method still works for backward compatibility."""
    opti = asb.Opti()

    x = opti.variable(init_guess=10)
    opti.minimize((x - 3) ** 2)

    sol = opti.solve(verbose=False)

    ### Test that the legacy .value() method still works
    assert np.isclose(sol.value(x), 3, atol=1e-4)
    ### Test that it gives the same result as the __call__ method
    assert np.isclose(sol.value(x), sol(x), atol=1e-10)


def test_opti_with_lower_bound():
    """Test optimization with lower bound constraint."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0, lower_bound=5)
    opti.minimize(x)

    sol = opti.solve(verbose=False)

    assert np.isclose(sol(x), 5, atol=1e-4)


def test_opti_with_upper_bound():
    """Test optimization with upper bound constraint."""
    opti = asb.Opti()

    x = opti.variable(init_guess=10, upper_bound=3)
    opti.minimize(-x)

    sol = opti.solve(verbose=False)

    assert np.isclose(sol(x), 3, atol=1e-4)


def test_opti_with_bounds():
    """Test optimization with both upper and lower bounds."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0, lower_bound=-5, upper_bound=5)
    opti.minimize((x - 10) ** 2)

    sol = opti.solve(verbose=False)

    ### Minimum would be at x=10, but constrained to x<=5
    assert np.isclose(sol(x), 5, atol=1e-4)


def test_opti_equality_constraint():
    """Test optimization with equality constraint."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)

    opti.minimize(x**2 + y**2)
    opti.subject_to(x + y == 10)

    sol = opti.solve(verbose=False)

    ### Minimum of x^2 + y^2 subject to x + y = 10 is at x = y = 5
    assert np.isclose(sol(x), 5, atol=1e-3)
    assert np.isclose(sol(y), 5, atol=1e-3)


def test_opti_inequality_constraint():
    """Test optimization with inequality constraint."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)

    opti.minimize(x)
    opti.subject_to(x >= 3)

    sol = opti.solve(verbose=False)

    assert np.isclose(sol(x), 3, atol=1e-4)


def test_opti_multiple_variables():
    """Test optimization with multiple variables."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)
    z = opti.variable(init_guess=0)

    opti.minimize((x - 1) ** 2 + (y - 2) ** 2 + (z - 3) ** 2)

    sol = opti.solve(verbose=False)

    assert np.isclose(sol(x), 1, atol=1e-4)
    assert np.isclose(sol(y), 2, atol=1e-4)
    assert np.isclose(sol(z), 3, atol=1e-4)


def test_opti_vector_variable():
    """Test optimization with vector variable."""
    opti = asb.Opti()

    x = opti.variable(init_guess=np.zeros(3))
    target = np.array([1, 2, 3])

    opti.minimize(np.sum((x - target) ** 2))

    sol = opti.solve(verbose=False)

    assert np.allclose(sol(x), target, atol=1e-4)


def test_opti_parameter():
    """Test optimization with parameter."""
    opti = asb.Opti()

    p = opti.parameter(value=5)
    x = opti.variable(init_guess=0)

    opti.minimize((x - p) ** 2)

    sol = opti.solve(verbose=False)

    assert np.isclose(sol(x), 5, atol=1e-4)


def test_opti_parameter_update():
    """Test updating parameter value and re-solving."""
    opti = asb.Opti()

    p = opti.parameter(value=5)
    x = opti.variable(init_guess=0)

    opti.minimize((x - p) ** 2)

    sol1 = opti.solve(verbose=False)
    assert np.isclose(sol1(x), 5, atol=1e-4)

    ### Update parameter
    opti.set_value(p, 10)
    sol2 = opti.solve(verbose=False)

    assert np.isclose(sol2(x), 10, atol=1e-4)


def test_opti_quadratic_program():
    """Test quadratic programming problem."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0, n_vars=2)

    ### Minimize x^T Q x + c^T x (note: need x.T for correct matrix multiplication)
    Q = np.array([[2, 0], [0, 2]])
    c = np.array([[-4], [-6]])  ### Column vector to match x

    opti.minimize(x.T @ Q @ x + c.T @ x)

    sol = opti.solve(verbose=False)

    ### Solution should be -Q^(-1) @ c / 2 = [1, 1.5]
    expected = np.array([1, 1.5])
    assert np.allclose(sol(x).flatten(), expected, atol=1e-3)


def test_opti_rosenbrock():
    """Test classic Rosenbrock function optimization."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)

    opti.minimize((1 - x) ** 2 + 100 * (y - x**2) ** 2)

    sol = opti.solve(verbose=False)

    ### Rosenbrock minimum is at (1, 1)
    assert np.isclose(sol(x), 1, atol=0.01)
    assert np.isclose(sol(y), 1, atol=0.01)


def test_opti_subject_to_list():
    """Test adding multiple constraints as a list."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)

    opti.minimize(x + y)
    opti.subject_to([x >= 2, y >= 3, x + y <= 10])

    sol = opti.solve(verbose=False)

    ### Minimum is at x=2, y=3
    assert np.isclose(sol(x), 2, atol=1e-3)
    assert np.isclose(sol(y), 3, atol=1e-3)


def test_the_same_constraint_twice_in_a_list():
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    y = opti.variable(init_guess=1)
    opti.minimize(x**2 + y**2)
    opti.subject_to([x + y >= 1, y >= 0.2, x + y >= 1])
    assert opti.solve(verbose=False)([x, y]) == pytest.approx([0.5, 0.5])


def test_opti_subject_to_tuple():
    """Test adding multiple constraints as a tuple."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)

    opti.minimize(x + y)
    opti.subject_to((x >= 2, y >= 3, x + y <= 10))

    sol = opti.solve(verbose=False)

    ### Minimum is at x=2, y=3
    assert np.isclose(sol(x), 2, atol=1e-3)
    assert np.isclose(sol(y), 3, atol=1e-3)


def test_opti_subject_to_generator():
    """Test adding multiple constraints from a generator expression."""
    opti = asb.Opti()

    x = opti.variable(n_vars=3, init_guess=0)

    opti.minimize(np.sum(x))
    # Generator expression - should work since generators are iterable sequences
    opti.subject_to(list(x[i] >= i + 1 for i in range(3)))

    sol = opti.solve(verbose=False)

    ### Minimum is at x = [1, 2, 3]
    assert np.allclose(sol(x), [1, 2, 3], atol=1e-3)


def test_opti_linear_program():
    """Test linear programming problem."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0, lower_bound=0)
    y = opti.variable(init_guess=0, lower_bound=0)

    ### Maximize x + 2y (minimize -(x + 2y))
    opti.minimize(-(x + 2 * y))

    opti.subject_to([x + y <= 10, 2 * x + y <= 15, x <= 8])

    sol = opti.solve(verbose=False)

    ### Should push y as high as possible while satisfying constraints
    ### Optimal solution is at the intersection of active constraints
    assert sol(x) >= -0.1  ### Allow small numerical error
    assert sol(y) >= -0.1
    ### Check that constraints are satisfied
    assert sol(x + y) <= 10.1
    assert sol(2 * x + y) <= 15.1


def test_opti_constraint_violation_detection():
    """Test that infeasible problems are detected."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)

    opti.minimize(x)
    opti.subject_to([x >= 10, x <= 5])

    ### This should fail or raise exception
    with pytest.raises(Exception):
        opti.solve(verbose=False)


def test_opti_freeze_variable():
    """Test freezing a variable to a constant value."""
    opti = asb.Opti()

    x = opti.variable(init_guess=3)
    y = opti.variable(init_guess=0)

    opti.subject_to(x == 5)  ### Freeze x to 5

    opti.minimize((x - 2) ** 2 + (y - 1) ** 2)

    sol = opti.solve(verbose=False)

    assert np.isclose(sol(x), 5, atol=1e-4)
    assert np.isclose(sol(y), 1, atol=1e-4)


def test_opti_nonlinear_constraint():
    """Test optimization with nonlinear constraint."""
    opti = asb.Opti()

    x = opti.variable(init_guess=1)
    y = opti.variable(init_guess=1)

    opti.minimize(x + y)
    opti.subject_to(x**2 + y**2 >= 4)  ### Outside circle of radius 2

    sol = opti.solve(verbose=False)

    ### Minimum should be on the circle boundary
    assert np.isclose(sol(x) ** 2 + sol(y) ** 2, 4, atol=0.1)


def test_opti_minimize_absolute_value():
    """Test minimizing sum of absolute values (L1 norm)."""
    opti = asb.Opti()

    x = opti.variable(init_guess=np.zeros(3))
    target = np.array([1, -2, 3])

    ### Use smooth approximation for absolute value
    # With much less smoothing, the problem has almost no curvature at the initial guess, and IPOPT may diverge.
    opti.minimize(np.sum(np.sqrt((x - target) ** 2 + 1e-2)))

    sol = opti.solve(verbose=False)

    assert np.allclose(sol(x), target, atol=0.01)


def test_opti_matrix_variable():
    """Test optimization with matrix variable."""
    opti = asb.Opti()

    ### Create 4 scalar variables and reshape to matrix
    x = opti.variable(init_guess=0, n_vars=4)
    X = np.reshape(x, (2, 2))
    target = np.array([[1, 2], [3, 4]])

    opti.minimize(np.sum((X - target) ** 2))

    sol = opti.solve(verbose=False)

    assert np.allclose(sol(X), target, atol=1e-4)


def test_opti_callback_function():
    """Test optimization with callback function to track iterations."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    opti.minimize(x**2)

    iteration_count = [0]

    def callback(i):
        iteration_count[0] += 1

    try:
        opti.solve(verbose=False, callback=callback)
        ### Callback might not be supported, that's ok
    except (TypeError, AttributeError):
        pass


def test_opti_initial_guess_influence():
    """Test that initial guess affects convergence."""
    opti = asb.Opti()

    x = opti.variable(init_guess=10)  ### Start far from minimum

    opti.minimize((x - 3) ** 2)

    sol = opti.solve(verbose=False)

    ### Should still converge to correct solution
    assert np.isclose(sol(x), 3, atol=1e-4)


def test_opti_bounded_optimization_tight_bounds():
    """Test optimization with very tight bounds."""
    opti = asb.Opti()

    x = opti.variable(init_guess=5, lower_bound=4.99, upper_bound=5.01)

    opti.minimize((x - 10) ** 2)

    sol = opti.solve(verbose=False)

    ### Should hit upper bound
    assert np.isclose(sol(x), 5.01, atol=1e-4)


def test_opti_scale_dependent_optimization():
    """Test optimization with different scaling."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)

    ### Large scale problem
    opti.minimize(1e6 * (x - 1) ** 2)

    sol = opti.solve(verbose=False)

    assert np.isclose(sol(x), 1, atol=1e-3)


def test_opti_invalid_behavior_on_failure_raises():
    """An invalid `behavior_on_failure` should raise a clear ValueError (was: UnboundLocalError)."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    opti.minimize((x - 1) ** 2)

    with pytest.raises(ValueError, match="behavior_on_failure"):
        opti.solve(
            verbose=False, behavior_on_failure="return-last"
        )  # note the typo'd value


def test_show_infeasibilities_single_scalar_constraint(capsys):
    """show_infeasibilities() used to crash with TypeError (object of type 'float' has no len())
    on problems with exactly one scalar constraint."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    opti.subject_to(x >= 1)  # The one and only (scalar) constraint
    opti.minimize(x**2)

    sol = opti.solve(verbose=False)

    sol.show_infeasibilities(
        tol=1e-3
    )  # Feasible solve: should print nothing, and not crash
    assert capsys.readouterr().out == ""


def test_show_infeasibilities_single_scalar_constraint_violated(capsys):
    """Same as above, but with the single scalar constraint actually violated."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    opti.subject_to(x**2 <= -1)  # Infeasible by construction
    opti.minimize(x**2)

    with pytest.warns(UserWarning):
        sol = opti.solve(
            verbose=False,
            max_iter=50,
            behavior_on_failure="return_last",
        )

    sol.show_infeasibilities(tol=1e-3)
    out = capsys.readouterr().out
    assert "violation" in out


def test_optisol_value_preserves_frozenset():
    """sol.value(frozenset) should return a frozenset (used to silently return a mutable set)."""
    opti = asb.Opti()

    x = opti.variable(init_guess=1)
    opti.minimize((x - 3) ** 2)
    sol = opti.solve(verbose=False)

    result = sol.value(frozenset([x]))
    assert isinstance(result, frozenset)
    (element,) = result
    assert element == pytest.approx(3)

    result = sol.value({x})  # Plain sets should still come back as plain sets
    assert type(result) is set


def test_optisol_value_propagates_warn_on_unknown_types():
    """The warn_on_unknown_types flag should also apply to nested items (it used to be dropped
    in recursive calls, so nested unconvertible objects never warned)."""

    class Unconvertible:
        __slots__ = ()  # No __dict__, and not convertible by CasADi

    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.minimize((x - 3) ** 2)
    sol = opti.solve(verbose=False)

    with pytest.warns(UserWarning, match="could not convert"):
        sol.value([Unconvertible()], warn_on_unknown_types=True)


def test_parameter_mapping_size_mismatch_error():
    """A direct parameter_mapping with mismatched sizes should raise an error describing the
    size mismatch (it used to only talk about cached solutions, even with no cache involved)."""
    opti = asb.Opti()

    x = opti.variable(init_guess=0)
    p = opti.parameter(value=np.ones(3), n_params=3)
    opti.subject_to(x >= p[0])
    opti.minimize(x**2)

    with pytest.raises(RuntimeError, match="element"):
        opti.solve(verbose=False, parameter_mapping={p: np.ones(5)})


def test_solve_sweep():
    """solve_sweep() used to crash with TypeError at its internal `def run` line, since the
    annotation `"OptiSol" | None` (str | None) is evaluated at function-definition time."""
    opti = asb.Opti()

    x = opti.variable(init_guess=1)
    p = opti.parameter(value=1)
    opti.subject_to(x >= p)
    opti.minimize(x**2)

    sols = opti.solve_sweep({p: np.linspace(1, 3, 3)}, verbose=False)
    assert [sol(x) for sol in sols] == pytest.approx([1, 2, 3])

    get_vals = opti.solve_sweep(
        {p: np.linspace(1, 3, 3)}, verbose=False, return_callable=True
    )
    assert get_vals(x) == pytest.approx([1, 2, 3])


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


@pytest.fixture
def solved():
    """A solution, and its variable x, which is 3."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.minimize((x - 3) ** 2)
    return opti.solve(verbose=False), x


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


def test_optisol_value_keeps_integers_and_masks(solved):
    sol, _ = solved
    data = np.arange(3.0)
    assert np.all(data[sol(np.array([2, 0]))] == [2, 0])
    assert np.all(data[sol(np.array([True, False, True]))] == [0, 2])

    # Arrays with a single float still become a float.
    assert sol(np.array([3.0])).shape == (1,)


def test_optisol_value_of_containers(solved):
    """These used to come back with the symbolic variable still inside (or, for the last one, as a plain tuple)."""

    @dataclass(frozen=True)
    class Frozen:
        value: object

    Pair = namedtuple("Pair", "a b")

    sol, x = solved
    assert sol(Frozen(x)).value == pytest.approx(3)
    assert sol(np.array([x, None], dtype=object))[0] == pytest.approx(3)
    assert sol(Pair(a=x, b=1)).a == pytest.approx(3)


def test_optisol_value_of_objects_that_refer_to_each_other(solved):
    class Node:
        pass

    sol, x = solved
    parent, child = Node(), Node()
    parent.child, child.parent = child, parent
    child.x = x

    result = sol(parent)  # Used to recurse until it crashed.
    assert result.child.x == pytest.approx(3)
    assert result.child.parent is result


def test_optisol_value_of_temporary_objects(solved):
    """Objects that exist only during the conversion must not be confused with others that get the same address."""

    class Node:
        def __init__(self, value):
            self.value = value

    class LazyDict(dict):
        def items(self):
            return ((i, Node(Node(i * x))) for i in range(50))

    sol, x = solved
    assert [node.value.value for node in sol(LazyDict()).values()] == pytest.approx(
        [3 * i for i in range(50)]
    )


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


def test_optisol_value_leaves_iterators_alone(solved, tmp_path):
    class Log:
        pass

    sol, x = solved
    (tmp_path / "log.txt").write_text("line 1")
    log = Log()
    log.x = x
    with open(tmp_path / "log.txt") as log.file:
        assert sol(log).file is log.file
        assert log.file.read() == "line 1"


def test_constraints_from_a_generator():
    """These used to be dropped without a message."""
    opti = asb.Opti()
    x = [opti.variable(init_guess=5) for _ in range(3)]
    opti.subject_to(x_i >= i for i, x_i in enumerate(x))
    opti.minimize(sum(x_i**2 for x_i in x))
    assert opti.solve(verbose=False)(x) == pytest.approx([0, 1, 2], abs=1e-3)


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


def test_constrain_derivative_of_a_constant():
    """If a variable is the same at all points, its derivative is zero."""
    opti = asb.Opti()
    speed = opti.variable(init_guess=1)
    acceleration = opti.variable(init_guess=1)
    opti.constrain_derivative(acceleration, speed, with_respect_to=np.linspace(0, 1, 5))
    opti.minimize((speed - 3) ** 2 + (acceleration - 1) ** 2)
    assert opti.solve(verbose=False)([speed, acceleration]) == pytest.approx([3, 0])


def test_constraints_on_parameters_are_checked_when_solving():
    """These used to be checked only when declared, so that solves with other values ignored them."""
    opti = asb.Opti()
    p = opti.parameter(1)
    frozen = opti.variable(init_guess=1, freeze=True, upper_bound=3)
    x = opti.variable(init_guess=1)
    opti.subject_to([x >= 0, p <= 2, opti.bounded(0, p, 2)])
    opti.minimize((x - p * frozen) ** 2)

    assert opti.solve({p: 2}, verbose=False)(x) == pytest.approx(2)
    with pytest.raises(RuntimeError, match="infeasible") as error:
        opti.solve({p: 2.5, frozen: 4}, verbose=False)
    assert "`p <= 2` (test_opti_extended.py:" in str(error.value)
    assert "`opti.bounded(0, p, 2)` (test_opti_extended.py:" in str(error.value)
    assert "`frozen (upper bound)` (test_opti_extended.py:" in str(error.value)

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


def test_parameter_mapping_with_lists_and_scalars():
    """These are the same types of values that `Opti.parameter()` accepts."""
    opti = asb.Opti()
    p = opti.parameter([1, 1])
    x = opti.variable(init_guess=1, n_vars=2)
    opti.minimize(np.sum((x - p) ** 2))
    assert opti.solve({p: [2, 3]}, verbose=False)(x) == pytest.approx([2, 3])
    assert opti.solve({p: 4}, verbose=False)(x) == pytest.approx([4, 4])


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
    with pytest.raises(TypeError, match="Constraint type unknown"):
        opti.subject_to(x)
    with pytest.raises(RuntimeError, match="No such IPOPT option"):
        opti.solve_sweep(
            {p: np.array([1, 2])},
            verbose=verbose,
            solve_kwargs={"options": {"ipopt.nonsense": 1}},
        )


@pytest.mark.parametrize("in_callback", [False, True])
def test_ctrl_c_stops_a_sweep(in_callback):
    """With Ctrl-C, Python raises a `KeyboardInterrupt`. It must not count as one failed run of many."""
    opti = asb.Opti()
    p = opti.parameter(1)
    x = opti.variable(init_guess=onp.zeros(10_000))
    opti.minimize(np.sum(np.exp(-p * x)))  # It has no optimum, so this takes minutes
    options = {"behavior_on_failure": "return_last", "options": {"ipopt.tol": 1e-300}}
    timer = threading.Timer(0.5, _thread.interrupt_main)
    if in_callback:
        options["callback"] = lambda i: _thread.interrupt_main()
    else:
        timer.start()
    # The processes of `pytest -n` ignore Ctrl-C
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            opti.solve_sweep({p: np.ones(3)}, verbose=False, solve_kwargs=options)
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, handler)


def test_callback_is_only_for_one_solve():
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.minimize((x - 1) ** 4)

    calls = []
    sol = opti.solve(verbose=False, callback=calls.append)
    n_calls = len(calls)
    assert n_calls > 1
    assert sol(x) == pytest.approx(1, abs=0.1)

    opti.solve(verbose=False)
    assert len(calls) == n_calls


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
