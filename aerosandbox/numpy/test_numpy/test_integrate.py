import math
from typing import Any

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.numpy.integrate as asb_integrate
import casadi as cas
import numpy as onp
import pytest
import scipy.integrate


def test_np_integrate_is_the_aerosandbox_submodule():
    """np.integrate should be the dual-backend AeroSandbox submodule
    (regression test: the leaked name `integrate` from `from scipy import
    integrate` used to shadow the submodule, so np.integrate.quad was
    silently scipy's CasADi-incompatible version)."""
    assert np.integrate is asb_integrate
    assert np.integrate.quad is asb_integrate.quad
    assert np.integrate.solve_ivp is asb_integrate.solve_ivp


def test_np_integrate_falls_back_to_scipy_names():
    """Names not defined by the AeroSandbox integrate module should fall back
    to scipy.integrate, preserving historical access patterns."""
    assert np.integrate.simpson is scipy.integrate.simpson
    assert np.integrate.odeint is scipy.integrate.odeint
    assert np.integrate.cumulative_simpson is scipy.integrate.cumulative_simpson

    with pytest.raises(AttributeError):
        np.integrate.this_name_does_not_exist_anywhere
    # `np` itself takes only SciPy's names from there, not those that the module imports for itself
    assert np.odeint is scipy.integrate.odeint
    for name in ("scan", "convert_like", "with_guide", "Callable", "Literal", "Sequence", "Any"):
        assert not hasattr(np, name), name


def test_quad_numpy_backend():
    val, err = np.integrate.quad(lambda x: x**2, 0, 1)
    assert val == pytest.approx(1 / 3)

    # scipy-specific keyword arguments should still pass through:
    val, err = np.integrate.quad(lambda x, k: k * x**2, 0, 1, args=(2.0,), epsabs=1e-10)
    assert val == pytest.approx(2 / 3)
    # AeroSandbox 4 took `full_output` as the fourth argument, where SciPy takes `args`, and expressions of CasADi
    with pytest.raises(TypeError, match="full_output"):
        np.quad(lambda x: x**2, 0, 1, True)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="variable_of_integration"):
        np.quad(lambda x: x**2, 0, 1, variable_of_integration=None)


@pytest.mark.parametrize("a, b", [(0, 2), (2, 0), (-1, -3)])
def test_quad_from_a_higher_to_a_lower_limit(a, b):
    """It has the opposite sign, and the initial guess of a limit must not decide that."""

    def f(t, x):  # With a kink, so that SciPy divides the interval
        return x * abs(t - 1.3) + t

    expected, _ = scipy.integrate.quad(f, a, b, args=(1.5,))
    opti = asb.Opti()
    x, y = opti.variable(init_guess=1.5), opti.variable(init_guess=a + 1.0)
    with_factor, _ = np.quad(f, a, b, args=(x,))
    with_limit, _ = np.quad(lambda t: np.exp(-t), a, y)
    opti.subject_to([x == 1.5, y == b])
    opti.minimize(x)
    sol = opti.solve(verbose=False)
    assert sol(with_factor) == pytest.approx(expected)
    assert sol(with_limit) == pytest.approx(math.exp(-a) - math.exp(-b))

    torch = pytest.importorskip("torch")
    x = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    assert np.quad(f, a, b, args=(x,))[0].item() == pytest.approx(expected)


def test_quad_with_functions_of_math():
    """They take only numbers, and raise errors for infinity."""
    integral, _ = np.quad(lambda x: math.sin(x) * math.exp(-x), 0, onp.inf)
    assert integral == pytest.approx(0.5)
    integral, _ = np.quad(lambda x: math.exp(-x * x), -onp.inf, onp.inf)
    assert integral == pytest.approx(onp.pi**0.5)
    integral, _ = np.quad(lambda x: 1 / abs(x) ** 0.5, -1, 1, points=[0])
    assert integral == pytest.approx(4)
    x = asb.Opti().variable(init_guess=2.0)
    integral, _ = np.quad(lambda t: x * math.sin(t), 0, onp.pi)
    assert np.get_value(integral) == pytest.approx(4)


def test_quad_of_unknowns():
    """The integrand and its limits can depend on the unknowns of an optimization."""
    opti = asb.Opti()
    k = opti.variable(init_guess=1)
    b = opti.variable(init_guess=2, lower=0)
    value, error = np.integrate.quad(lambda t: k * t**2, 0, b)
    opti.subject_to([value == 9, k == 1])
    sol = opti.solve(verbose=False)
    assert sol(b) == pytest.approx(3)
    assert error < 1e-8

    ### Where the integrand is not smooth, SciPy divides the interval
    x = opti.parameter(0.3)
    value, _ = np.integrate.quad(lambda t: np.fabs(t - x), 0, 1, epsabs=1e-10)
    assert opti.value(value) == pytest.approx((0.3**2 + 0.7**2) / 2, rel=1e-6)

    with pytest.raises(ValueError, match="finite"):
        np.integrate.quad(lambda t: np.exp(-k * t), 0, np.inf)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("function", ["quad", "solve_ivp"])
def test_derivatives_of_integrals(function, reverse):
    """The integral of k * t**2 from 0 to 1 has the derivative 1/3. An optimization needs it in reverse mode, where
    it was 0.15."""
    opti = asb.Opti()
    k = opti.parameter(5)
    if function == "quad":
        value, _ = np.integrate.quad(lambda t: k * t**2, 0, 1)
    else:
        value = np.solve_ivp(lambda t, y: k * t**2, (0, 1), [0]).y[0, -1]
    graph, symbol = opti.casadi(value), opti.casadi(k)
    derivative = cas.Function("f", [symbol], [cas.jtimes(graph, symbol, 1, reverse)])
    assert float(derivative(5)) == pytest.approx(1 / 3, rel=1e-4)


def test_solve_ivp_numpy_backend_scipy_style_call():
    """solve_ivp should accept scipy-style calls: a plain-list y0 and
    `args` (the backend-detection probe used to call fun with the raw y0 and
    without args, raising TypeError)."""

    def exponential_decay(t, y):
        return -0.5 * y

    def parameterized_decay(t, y, k):
        return -k * y

    sol = np.integrate.solve_ivp(exponential_decay, t_span=(0, 10), y0=[2.5])
    assert sol.success
    assert sol.y[0, -1] == pytest.approx(2.5 * np.exp(-0.5 * 10), rel=1e-2)

    sol = np.integrate.solve_ivp(
        parameterized_decay, t_span=(0, 10), y0=[2.5], args=(0.5,)
    )
    assert sol.success
    assert sol.y[0, -1] == pytest.approx(2.5 * np.exp(-0.5 * 10), rel=1e-2)


@pytest.mark.parametrize("kind", ["numbers", "unknown", "tensor"])
def test_solve_ivp_that_starts_late(kind):
    """y' = 2 t - y / t with y(1) = 1 gives y = 2 / 3 t**2 + 1 / (3 t). The time is not zero at the start, and it is
    in the equation."""
    t_eval = np.array([1, 1.5, 2, 3])
    opti = asb.Opti()
    start = 1.0
    if kind == "unknown":
        start = opti.parameter(1)
    elif kind == "tensor":
        torch = pytest.importorskip("torch")
        start = torch.tensor(1.0, dtype=torch.float64)
    sol = np.solve_ivp(
        lambda t, y: 2 * t - y / t, (1, 3), [start], t_eval=t_eval, rtol=1e-8
    )
    assert opti.value(sol.t) == pytest.approx(t_eval)
    assert opti.value(sol.y[0]) == pytest.approx(
        2 / 3 * t_eval**2 + 1 / (3 * t_eval), rel=1e-4
    )


def test_solve_ivp_errors():
    rate = asb.Opti().parameter(-1)
    options: list[dict[str, Any]] = [
        {"dense_output": True},
        {"events": lambda t, y: y[0]},
    ]
    for option in options:
        with pytest.raises(NotImplementedError):
            np.solve_ivp(lambda t, y: rate * y, (0, 1), [1.0], **option)
    with pytest.raises(TypeError, match="t_variable"):  # The expressions of CasADi of AeroSandbox 4
        np.solve_ivp(lambda t, y: -y, (0, 1), [1.0], t_variable=None)
    with pytest.raises(TypeError, match="takes a function"):  # An expression in place of a function
        np.solve_ivp(-rate, (0, 1), [1.0])  # ty: ignore[invalid-argument-type]


def test_traced_and_weighted_integrals_raise():
    """`solve_ivp()` would never return, and `quad()` would ignore the weight."""
    with pytest.raises(NotImplementedError, match="Put it into `func`"):
        x = asb.Opti().variable(init_guess=1.0)
        np.quad(lambda t: x * t, 0, 1, weight="cos", wvar=3.0)

    jax = pytest.importorskip("jax")

    def integrate(rate):
        return np.solve_ivp(lambda t, y: [-rate * y[0]], (0, 1), np.ones(1)).y[0, -1]

    with pytest.raises(NotImplementedError, match="`jax.grad\\(\\)` alone works"):
        jax.jit(integrate)(2.0)
    assert jax.grad(integrate)(2.0) == pytest.approx(-math.exp(-2), rel=1e-3)


def test_solve_ivp_of_unknowns_honors_t_eval():
    """solve_ivp() should return the solution at the requested t_eval points (regression
    test: t_eval used to be silently ignored, and 100 evenly-spaced points were always
    returned)."""
    opti = asb.Opti()
    rate = opti.parameter(-0.5)
    t_final = opti.parameter(10)

    def decay(t, y):
        return rate * y

    t_eval = np.linspace(0, 10, 7)
    sol = np.integrate.solve_ivp(decay, t_span=(0, 10), y0=[2.5], t_eval=t_eval)
    expected = 2.5 * np.exp(-0.5 * t_eval)
    assert sol.t == pytest.approx(t_eval)
    assert np.get_value(sol.y)[0] == pytest.approx(expected, rel=1e-2)
    assert opti.value(sol.y[0]) == pytest.approx(expected, rel=1e-3)

    ### If t_eval is None, the default of 100 evenly-spaced points remains.
    sol = np.integrate.solve_ivp(decay, t_span=(0, 10), y0=[2.5])
    assert sol.t.shape == (100,)
    assert sol.y.shape == (1, 100)

    ### t_eval outside t_span should raise, as in scipy.
    with pytest.raises(ValueError):
        np.integrate.solve_ivp(
            decay, t_span=(0, 10), y0=[2.5], t_eval=np.linspace(0, 20, 5)
        )

    ### An unknown t_span combined with t_eval is not supported -> clear error.
    with pytest.raises(NotImplementedError):
        np.integrate.solve_ivp(decay, t_span=(0, t_final), y0=[2.5], t_eval=t_eval)

    ### ...but an unknown t_span without t_eval keeps working.
    sol = np.integrate.solve_ivp(decay, t_span=(0, t_final), y0=[2.5])
    assert opti.value(sol.t[-1]) == pytest.approx(10.0)


def test_solve_ivp_of_unknowns_keeps_the_order_of_the_states():
    """This is x' = v, v' = -k * x, so that x = cos(t)."""
    opti = asb.Opti()
    k = opti.parameter(1)
    sol = np.integrate.solve_ivp(lambda t, y: [y[1], -k * y[0]], (0, 1), [1, 0])
    assert opti.value(sol.y[:, -1]) == pytest.approx([np.cos(1), -np.sin(1)], abs=1e-4)


def test_solve_ivp_of_a_constant():
    """If no state and no parameter has an influence on the ODE, CasADi reads memory that nobody has set, so this failed
    at random. (On GitHub, `MALLOC_PERTURB_` fills such memory with garbage.)"""
    opti = asb.Opti()
    start = opti.parameter(1)
    end = np.solve_ivp(lambda t, y: [3], (0, 2), [start]).y[0, -1]
    graph, symbol = opti.casadi(end), opti.casadi(start)
    f = cas.Function("f", [symbol], [graph, cas.gradient(graph**2, symbol)])
    assert [float(value) for value in f(1)] == pytest.approx([7, 14])


def test_solve_ivp_with_a_wing_that_depends_on_the_state():
    def get_rate(t, y):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec([0, y_le, 0], 1, airfoil=asb.KulfanAirfoil("naca2412"))
                for y_le in (0, 4 + y[0])
            ],
        )
        airplane = asb.Airplane(wings=[wing], s_ref=8, c_ref=1, b_ref=8)
        op_point = asb.OperatingPoint(velocity=30, alpha_deg=5)
        aero = asb.AeroBuildup(airplane, op_point, model_size="xsmall").run()
        return np.stack([-aero["CL"] * y[0]])

    opti = asb.Opti()
    y0 = opti.variable(init_guess=[1.0])
    y = np.solve_ivp(get_rate, (0, 1), y0, t_eval=[0, 1]).y
    expected = np.solve_ivp(get_rate, (0, 1), [1.0], t_eval=[0, 1], rtol=1e-8).y
    assert opti.value(y, opti.initial()) == pytest.approx(expected, rel=1e-4)


def test_solve_ivp_free_final_time():
    """A symbolic `t_span` with a numeric `y0` used to raise an error."""
    opti = asb.Opti()
    t_final = opti.variable(init_guess=1, lower=0.1)
    sol = np.integrate.solve_ivp(lambda t, y: -y, t_span=(0, t_final), y0=[1.0])
    opti.subject_to(sol.y[0, -1] == 0.2)
    assert opti.solve(verbose=False)(t_final) == pytest.approx(np.log(5), abs=1e-4)


@pytest.mark.parametrize("function", ["quad", "solve_ivp"])
def test_optimization_of_an_integral(function):
    """
    The line through t**2 with the least squared error between 0 and 1 is t - 1/6. With two variables, and an
    integrand that does not contain the state of an ODE, this crashed Python.
    """
    opti = asb.Opti()
    a, b = opti.variable(init_guess=1), opti.variable(init_guess=1)

    def squared_error(t, y=None):
        return (a + b * t - t**2) ** 2

    if function == "quad":
        value, _ = np.integrate.quad(squared_error, 0, 1)
    else:
        value = np.solve_ivp(squared_error, (0, 1), [0]).y[0, -1]
    opti.minimize(value)
    sol = opti.solve(verbose=False)
    assert sol([a, b]) == pytest.approx([-1 / 6, 1], abs=1e-4)
    if function == "quad":  # Its derivatives are exact, and the problem is quadratic.
        assert sol.iterations == 1


def test_quad_with_unknown_limits():
    """The integral of 3 t**2 from a to b is b**3 - a**3."""
    opti = asb.Opti()
    limits = opti.parameter([3, 2])
    value, _ = np.integrate.quad(lambda t: 3 * t**2, limits[0], limits[1])
    graph, symbol = opti.casadi(value), opti.casadi(limits)
    f = cas.Function("f", [symbol], [graph, cas.gradient(graph, symbol)])
    value, gradient = f([3, 2])
    assert float(value) == pytest.approx(-19)
    assert gradient.full().flatten() == pytest.approx([-27, 12])


@pytest.mark.parametrize("function", ["decay", "bell curve", "resonance"])
def test_quad_long_tails(function):
    """
    A far limit must not lose the part near the other one. With 10 equal intervals, this was 7% to 100% off, and an
    optimization got a wrong optimum without an error.
    """
    opti = asb.Opti()
    one = opti.parameter(1)
    func, exact = {
        "decay": (lambda t: np.exp(-t), 1),
        "bell curve": (lambda t: np.exp(-(t**2) / 2), np.sqrt(np.pi / 2)),
        "resonance": (lambda t: 1 / (1 + t**2), np.pi / 2),
    }[function]
    for a, b in [(0, 1e4), (-1e4, 0)]:
        value, _ = np.integrate.quad(lambda t: one * func(abs(t)), a, b)
        tail = 1e-4 if function == "resonance" else 0  # Beyond the limit
        assert opti.value(value) == pytest.approx(exact - tail, rel=1e-8)

    ### The substitution that the error message for an infinite limit recommends
    value, _ = np.integrate.quad(lambda x: one * func(x / (1 - x)) / (1 - x) ** 2, 0, 1)
    assert opti.value(value) == pytest.approx(exact, rel=1e-8)


def test_quad_resolves_waves():
    """SciPy divides the interval as often as needed."""
    opti = asb.Opti()
    one = opti.parameter(1)
    value, error = np.integrate.quad(
        lambda t: one * np.sin(100 * t) ** 2, 0, 10, limit=200
    )
    exact = 5 - np.sin(2000) / 400
    assert opti.value(value) == pytest.approx(exact, rel=1e-8)
    assert error < 1e-6


def test_cumulative_trapezoid_checks_the_length_of_x():
    """CasADi would broadcast the one interval between two points, without an error."""
    for y in (np.arange(1.0, 6.0), cas.DM(np.arange(1.0, 6.0))):
        with pytest.raises(ValueError):
            np.cumulative_trapezoid(y, [0, 1])
