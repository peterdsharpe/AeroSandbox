import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.modeling.black_box import black_box
import casadi as cas
import pytest
import math


def test_black_box_simple_function():
    """Test black box wrapping of a simple function."""

    def my_func(x):
        return math.sin(x) + 2

    wrapped = black_box(my_func, n_in=1, n_out=1)

    ### Test that it can be called
    result = wrapped(0.5)
    expected = math.sin(0.5) + 2

    assert np.isclose(float(result), expected)


def test_black_box_multiple_inputs():
    """Test black box with multiple input arguments."""

    def my_func(x, y):
        return math.sqrt(x**2 + y**2)

    wrapped = black_box(my_func, n_in=2, n_out=1)

    result = wrapped(3, 4)
    expected = 5.0

    assert np.isclose(float(result), expected)


def test_black_box_with_optimization():
    """Test black box function in an optimization problem."""

    def my_func(x):
        return (x - 3) ** 2 + 5

    opti = asb.Opti()
    wrapped = black_box(my_func, n_in=1, n_out=1)

    x = opti.variable(init_guess=0)
    opti.minimize(wrapped(x))

    sol = opti.solve(verbose=False)

    ### Minimum should be at x = 3
    assert np.isclose(sol(x), 3, atol=0.1)


def test_black_box_with_constraints():
    """Test black box function used in constraints."""

    def constraint_func(x):
        return x**2

    opti = asb.Opti()
    wrapped = black_box(constraint_func, n_in=1, n_out=1)

    x = opti.variable(init_guess=2)
    opti.minimize(x)
    opti.subject_to(wrapped(x) >= 4)  ### x^2 >= 4, so x >= 2 or x <= -2

    sol = opti.solve(verbose=False)

    ### Should find x = 2 (minimum positive value satisfying constraint)
    assert np.isclose(sol(x), 2, atol=0.1)


def test_black_box_keyword_arguments():
    """Test black box with keyword arguments."""

    def my_func(a, b=2, c=3):
        return a * b + c

    wrapped = black_box(my_func, n_in=3, n_out=1)

    result = wrapped(5, b=4, c=1)
    expected = 5 * 4 + 1

    assert np.isclose(float(result), expected)


def test_black_box_default_arguments():
    """Test black box using default argument values."""

    def my_func(a, b=10):
        return a + b

    wrapped = black_box(my_func, n_in=2, n_out=1)

    result = wrapped(5)  ### Should use default b=10
    expected = 15

    assert np.isclose(float(result), expected)


def test_black_box_fd_method_central():
    """Test black box with central finite differencing."""

    def my_func(x):
        return x**3

    wrapped = black_box(my_func, n_in=1, n_out=1, fd_method="central")

    opti = asb.Opti()
    x = opti.variable(init_guess=2)
    opti.minimize(wrapped(x) + (x - 1) ** 2)

    sol = opti.solve(verbose=False)

    ### Some reasonable solution should be found
    assert np.isfinite(sol(x))


@pytest.mark.parametrize("fd_method", ["forward", "backward", "central", "smoothing"])
def test_black_box_fd_methods(fd_method):
    """Without second derivatives, all finite-difference methods find the optimum."""
    wrapped = black_box(lambda x: (x - 2) ** 2, fd_method=fd_method)

    opti = asb.Opti()
    x = opti.variable(init_guess=1, lower_bound=-5, upper_bound=5)
    opti.minimize(wrapped(x))

    sol = opti.solve(
        verbose=False, options={"ipopt.hessian_approximation": "limited-memory"}
    )
    assert sol(x) == pytest.approx(2, abs=1e-4)


@pytest.mark.parametrize("fd_method", ["central", "smoothing", "smoothed"])
def test_black_box_second_derivatives(fd_method):
    x = cas.MX.sym("x")
    y = black_box(lambda x: math.exp(-x) + (x - 2) ** 2, fd_method=fd_method)(x)
    hessian = cas.Function("hessian", [x], [cas.hessian(y, x)[0]])
    assert float(hessian(1.0)) == pytest.approx(2 + math.exp(-1), rel=1e-3)


@pytest.mark.parametrize("scale", [1e-4, 1, 1e4])
@pytest.mark.parametrize("with_jacobian", [False, True])
def test_black_box_step_does_not_depend_on_scale(scale, with_jacobian):
    """
    For second derivatives, the finite-difference step used to be multiplied by the `scale` of the
    variable: with a scale of 1e4, a step of 1e-3 became 10, and up to 1000 for the last refinement.
    """
    points = []

    def function(shape, V):
        points.append(V)
        return np.sum(shape**2) * V**3

    def jacobian(shape, V):
        points.append(V)
        return 2 * shape * V**3, 3 * np.sum(shape**2) * V**2

    opti = asb.Opti()
    V = opti.variable(init_guess=20, scale=scale)
    wrapped = black_box(
        function,
        n_in=[2, 1],
        fd_step=1e-3,
        jacobian=jacobian if with_jacobian else None,
    )
    opti.minimize(wrapped(np.array([0.6, 0.8]), V))
    hessian = cas.Function("hessian", [opti.x], [cas.hessian(opti.f, opti.x)[0]])

    assert float(hessian(20 / scale)) / scale**2 == pytest.approx(6 * 20, rel=1e-2)
    assert np.max(np.abs(np.array(points) - 20)) < 0.2


@pytest.mark.parametrize("log_transform", [False, True])
def test_black_box_of_a_small_variable(log_transform):
    """
    Finite differences must not leave the domain of a function of a small variable, such as the
    thickness of a skin. The optimum is at 0.1 mm.
    """

    def function(thickness):
        assert thickness > 0
        return thickness / 1e-4 + 2 * (1e-4 / thickness) ** 0.5

    opti = asb.Opti()
    thickness = opti.variable(
        init_guess=2e-4,
        lower_bound=None if log_transform else 5e-6,
        log_transform=log_transform,
    )
    opti.minimize(black_box(function)(thickness))
    assert opti.solve(verbose=False)(thickness) == pytest.approx(1e-4, rel=1e-3)


def test_black_box_of_a_large_variable():
    """
    CasADi's default step has to grow with a large variable, such as a pressure. Otherwise, the second
    derivatives drown in rounding errors, and this takes 34 iterations.
    """
    opti = asb.Opti()
    pressure = opti.variable(init_guess=3e5, lower_bound=5e3)
    opti.minimize(black_box(lambda p: math.log(p / 1e5) ** 2)(pressure))
    sol = opti.solve(verbose=False)
    assert sol(pressure) == pytest.approx(1e5, rel=1e-3)
    assert sol.stats()["iter_count"] < 15


def test_black_box_without_reference_to_wrapper():
    """
    The wrapped function used to be deleted while the optimization problem still needed it, with
    the error "Callback object has been deleted".
    """

    def model(x):
        return black_box(lambda x: (x - 3) ** 2)(x)  # Returns only an expression

    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    opti.minimize(model(x))
    assert opti.solve(verbose=False)(x) == pytest.approx(3, abs=1e-4)


def test_black_box_multiple_optimization_calls():
    """Test that black box can be used multiple times in same optimization."""

    def my_func(x):
        return x**2

    wrapped = black_box(my_func, n_in=1, n_out=1)

    opti = asb.Opti()
    x = opti.variable(init_guess=3)
    y = opti.variable(init_guess=4)

    opti.minimize(wrapped(x) + wrapped(y))
    opti.subject_to(x + y == 10)

    sol = opti.solve(verbose=False)

    ### With x + y = 10 and minimizing x^2 + y^2, solution is x = y = 5
    assert np.isclose(sol(x), 5, atol=0.2)
    assert np.isclose(sol(y), 5, atol=0.2)


def test_black_box_nonsmooth_function():
    """Test black box with non-smooth function (abs)."""

    def my_func(x):
        return abs(x - 3)

    wrapped = black_box(my_func, n_in=1, n_out=1)

    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    opti.minimize(wrapped(x))

    sol = opti.solve(verbose=False)

    ### Minimum should be at x = 3
    assert np.isclose(sol(x), 3, atol=0.2)


def test_black_box_trigonometric_function():
    """Test black box with trigonometric function."""

    def my_func(x):
        return math.cos(x) + 0.5 * x

    wrapped = black_box(my_func, n_in=1, n_out=1)

    opti = asb.Opti()
    x = opti.variable(init_guess=2, lower_bound=-np.pi, upper_bound=np.pi)
    opti.minimize(wrapped(x))

    sol = opti.solve(verbose=False)

    ### Solution should be reasonable
    assert -np.pi <= sol(x) <= np.pi


def test_black_box_exponential_function():
    """Test black box with exponential function."""

    def my_func(x):
        return math.exp(x) + x**2

    wrapped = black_box(my_func, n_in=1, n_out=1)

    opti = asb.Opti()
    x = opti.variable(init_guess=0, lower_bound=-5, upper_bound=5)
    opti.minimize(wrapped(x))

    sol = opti.solve(verbose=False)

    ### Should find some minimum (around x ~ -0.7)
    assert -5 <= sol(x) <= 5


def test_black_box_with_external_library():
    """Test black box wrapping function from external library (math)."""

    wrapped = black_box(math.sqrt, n_in=1, n_out=1)

    result = wrapped(16)
    expected = 4.0

    assert np.isclose(float(result), expected)


def test_black_box_positional_and_keyword_args_mixed():
    """Test mixing positional and keyword arguments."""

    def my_func(a, b, c=1, d=2):
        return a + b * c - d

    wrapped = black_box(my_func, n_in=4, n_out=1)

    result = wrapped(10, 5, d=3)
    expected = 10 + 5 * 1 - 3

    assert np.isclose(float(result), expected)


def test_black_box_signature_detection():
    """Test that black box auto-detects number of inputs from signature."""

    def my_func(x, y, z):
        return x + y + z

    wrapped = black_box(my_func)  ### n_in should be auto-detected as 3

    result = wrapped(1, 2, 3)
    expected = 6

    assert np.isclose(float(result), expected)


def test_black_box_wrong_number_of_args():
    """Test that calling with wrong number of arguments raises error."""

    def my_func(x, y):
        return x + y

    wrapped = black_box(my_func, n_in=2, n_out=1)

    with pytest.raises((TypeError, RuntimeError)):
        wrapped(1)  ### Missing second argument


def test_black_box_duplicate_keyword_arg():
    """Test that duplicate argument specification raises error."""

    def my_func(x, y):
        return x + y

    wrapped = black_box(my_func, n_in=2, n_out=1)

    with pytest.raises(TypeError):
        wrapped(1, 2, x=3)  ### x specified both positionally and as keyword


def test_black_box_missing_required_arg():
    """Test that missing required argument raises error."""

    def my_func(x, y):
        return x + y

    wrapped = black_box(my_func, n_in=2, n_out=1)

    with pytest.raises(TypeError):
        wrapped(x=1)  ### Missing y


def test_black_box_too_many_positional_args_message():
    """
    Regression test: the "Takes from X to Y positional arguments" TypeError always
    reported X=0, since X was computed as len(parameters) - len(parameters.values()),
    which is identically zero. X should be the number of required (no-default) arguments.
    """

    def my_func(a1, a2, k1=4, k2=5, k3=6):
        return a1 + a2 + k1 + k2 + k3

    wrapped = black_box(my_func)

    with pytest.raises(TypeError, match="from 2 to 5"):
        wrapped(1, 2, 3, 4, 5, 6)


def test_black_box_required_args_passable_as_keywords():
    """Required arguments must remain passable as keyword arguments."""

    def my_func(a1, a2, k1=4):
        return a1 + 10 * a2 + 100 * k1

    wrapped = black_box(my_func)

    assert np.isclose(float(wrapped(1, a2=2)), 421)


def test_black_box_complex_objective():
    """Test black box with more complex objective function."""

    def rosenbrock(x, y):
        """Rosenbrock function - classic optimization test."""
        return (1 - x) ** 2 + 100 * (y - x**2) ** 2

    wrapped = black_box(rosenbrock, n_in=2, n_out=1)

    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)

    opti.minimize(wrapped(x, y))

    sol = opti.solve(verbose=False)

    ### Rosenbrock minimum is at (1, 1)
    assert np.isclose(sol(x), 1, atol=0.3)
    assert np.isclose(sol(y), 1, atol=0.3)


def hs100(x):
    """
    Problem 100 of Hock & Schittkowski, "Test Examples for Nonlinear Programming Codes" (1981), in
    plain Python: the objective, and four constraints that must be >= 0. The optimum is 680.6300573.
    """
    a, b, c, d, e, f, g = x
    return (
        (a - 10) ** 2
        + 5 * (b - 12) ** 2
        + c**4
        + 3 * (d - 11) ** 2
        + 10 * e**6
        + 7 * f**2
        + g**4
        - 4 * f * g
        - 10 * f
        - 8 * g,
        127 - 2 * a**2 - 3 * b**4 - c - 4 * d**2 - 5 * e,
        282 - 7 * a - 3 * b - 10 * c**2 - d + e,
        196 - 23 * a - b**2 - 6 * f**2 + 8 * g,
        -4 * a**2 - b**2 + 3 * a * b - 2 * c**2 - 5 * f + 11 * g,
    )


def hs100_jacobian(x):
    a, b, c, d, e, f, g = x
    return [
        [
            2 * (a - 10),
            10 * (b - 12),
            4 * c**3,
            6 * (d - 11),
            60 * e**5,
            14 * f - 4 * g - 10,
            4 * g**3 - 4 * f - 8,
        ],
        [-4 * a, -12 * b**3, -1, -8 * d, -5, 0, 0],
        [-7, -3, -20 * c, -1, 1, 0, 0],
        [-23, -2 * b, 0, 0, 0, -12 * f, 8],
        [-8 * a + 3 * b, -2 * b + 3 * a, -4 * c, 0, 0, -5, 11],
    ]


@pytest.mark.parametrize("jacobian", [None, hs100_jacobian])
def test_black_box_vectors_and_jacobian(jacobian):
    """
    A vector input and a vector output reach the published optimum of a standard problem.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=np.array([1.0, 2, 0, 4, 0, 1, 1]))
    outputs = black_box(hs100, n_in=[7], n_out=5, jacobian=jacobian)(x)
    opti.minimize(outputs[0])
    opti.subject_to(outputs[1:] >= 0)
    if (
        jacobian is None
    ):  # Second derivatives by finite differences alone take many calls
        options = {"ipopt.hessian_approximation": "limited-memory"}
    else:
        options = {}
    sol = opti.solve(verbose=False, options=options)

    assert sol(outputs[0]) == pytest.approx(680.6300573, rel=1e-7)


@pytest.mark.parametrize("with_jacobian", [False, True])
def test_black_box_derivatives_of_several_arguments(with_jacobian):
    """First and second derivatives are the same as those of the traced function."""

    def function(shape, alpha, scale=2.0):
        return [np.sum(shape**2) * alpha * scale, np.sin(shape[0]) * alpha**2]

    def jacobian(shape, alpha, scale):
        return (
            np.array([2 * shape * alpha * scale, [np.cos(shape[0]) * alpha**2, 0, 0]]),
            [np.sum(shape**2) * scale, 2 * np.sin(shape[0]) * alpha],
            [np.sum(shape**2) * alpha, 0],
        )

    wrapped = black_box(
        function, n_in=[3, 1, 1], n_out=2, jacobian=jacobian if with_jacobian else None
    )
    shape, alpha = cas.MX.sym("shape", 3), cas.MX.sym("alpha")
    x = cas.vertcat(shape, alpha)

    def derivatives(outputs):
        return cas.Function(
            "derivatives",
            [shape, alpha],
            [cas.jacobian(outputs, x), cas.hessian(outputs[0] * outputs[1], x)[0]],
        )([0.3, 0.7, -1.0], 1.4)

    for actual, expected in zip(
        derivatives(wrapped(shape, alpha=alpha)),
        derivatives(cas.vertcat(*function(shape, alpha))),
    ):
        np.testing.assert_allclose(
            actual, expected, atol=1e-6 if with_jacobian else 1e-3
        )


@pytest.mark.parametrize("jacobian", [None, lambda v: 0.06 * v**2 - 50 / v**2])
def test_black_box_of_scalars_works_elementwise(jacobian):
    """Called with a vector, a function of scalars is applied to each element, as in 4.2.12."""
    wrapped = black_box(lambda v: 0.02 * float(v) ** 3 + 50 / v, jacobian=jacobian)
    speeds = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        wrapped(speeds).full().flatten(), 0.02 * speeds**3 + 50 / speeds
    )

    opti = asb.Opti()
    speeds = opti.variable(init_guess=5, n_vars=4, lower_bound=1, upper_bound=20)
    opti.minimize(np.sum(wrapped(speeds)))
    sol = opti.solve(verbose=False)
    np.testing.assert_allclose(sol(speeds), (50 / 0.06) ** 0.25, rtol=1e-5)


@pytest.mark.parametrize(
    "function, options, x, message",
    [
        (lambda x: [x, x], {}, 1.0, "returned 2 numbers, but `n_out` is 1"),
        (lambda x: None, {}, 1.0, "`function` must return numbers, but returned None"),
        (lambda x: x, {"n_in": [3]}, np.ones(2), "'x' has length 2, .* length of 3"),
        (lambda x: x, {"n_out": 3}, np.ones(3), "'x' has length 3, .* length of 1"),
        (lambda x: x, {"n_in": 3}, np.ones(3), r"takes 1 argument\(s\), but .* for 3"),
        (
            lambda x: np.sum(x),
            {"n_in": [3], "jacobian": lambda x: np.ones(2)},
            np.ones(3),
            r"shape \(1, 3\) for argument 0 of the function, but returned one of shape \(2,\)",
        ),
        (
            lambda x, a=1: np.sum(x) * a,
            {"n_in": [3, 1], "jacobian": lambda x, a: np.ones(3)},
            np.ones(3),
            "one array for each of the 2 arguments",
        ),
        (
            lambda x, a=1: np.sum(x) * a,
            {"n_in": [3, 1], "jacobian": lambda x, a: (np.ones(3), None)},
            np.ones(3),
            "`jacobian` must return numbers",
        ),
    ],
)
def test_black_box_error_messages(function, options, x, message):
    wrapped = black_box(function, **options)
    with pytest.raises((RuntimeError, ValueError), match=message):
        wrapped(x)
        variable = cas.MX.sym("variable", len(x))
        cas.Function("f", [variable], [cas.jacobian(wrapped(variable), variable)])(x)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
