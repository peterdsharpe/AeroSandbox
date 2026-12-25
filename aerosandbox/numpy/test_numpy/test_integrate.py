import math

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


def test_quad_numpy_backend():
    val, err = np.integrate.quad(lambda x: x**2, 0, 1)
    assert val == pytest.approx(1 / 3)

    # scipy-specific keyword arguments should still pass through:
    val, err = np.integrate.quad(lambda x, k: k * x**2, 0, 1, args=(2.0,), epsabs=1e-10)
    assert val == pytest.approx(2 / 3)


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
        op_point = asb.OperatingPoint(velocity=30, alpha=5)
        aero = asb.AeroBuildup(airplane, op_point, model_size="xsmall").run()
        return np.stack([-aero["CL"] * y[0]])

    opti = asb.Opti()
    y0 = opti.variable(init_guess=[1.0])
    y = np.solve_ivp(get_rate, (0, 1), y0, t_eval=[0, 1]).y
    expected = np.solve_ivp(get_rate, (0, 1), [1.0], t_eval=[0, 1], rtol=1e-8).y
    assert opti.debug.value(y, opti.initial()) == pytest.approx(expected, rel=1e-4)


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
    b = opti.variable(init_guess=2, lower_bound=0)
    value, error = np.integrate.quad(lambda t: k * t**2, 0, b)
    opti.subject_to([value == 9, k == 1])
    sol = opti.solve(verbose=False)
    assert sol(b) == pytest.approx(3)
    assert error < 1e-8

    ### Where the integrand is not smooth, SciPy divides the interval
    x = opti.parameter(0.3)
    value, _ = np.integrate.quad(lambda t: np.fabs(t - x), 0, 1, epsabs=1e-10)
    assert opti.value(value) == pytest.approx((0.3**2 + 0.7**2) / 2, rel=1e-6)

    with pytest.raises(NotImplementedError, match="finite"):
        np.integrate.quad(lambda t: np.exp(-k * t), 0, np.inf)


def test_solve_ivp_numpy_backend_scipy_style_call():
    """solve_ivp should accept scipy-style calls: a plain-list y0 and
    `args` (the backend-detection probe used to call fun with the raw y0 and
    without args, raising TypeError)."""

    def exponential_decay(t, y):
        return -0.5 * y

    def parameterized_decay(t, y, k):
        return -k * y

    # (errstate guard: test_all_operations_run.py sets np.seterr(all="raise")
    # at module level, which otherwise leaks into scipy's RK45 internals here.)
    with np.errstate(all="ignore"):
        sol = np.integrate.solve_ivp(exponential_decay, t_span=(0, 10), y0=[2.5])
        assert sol.success
        assert sol.y[0, -1] == pytest.approx(2.5 * np.exp(-0.5 * 10), rel=1e-2)

        sol = np.integrate.solve_ivp(
            parameterized_decay, t_span=(0, 10), y0=[2.5], args=(0.5,)
        )
        assert sol.success
        assert sol.y[0, -1] == pytest.approx(2.5 * np.exp(-0.5 * 10), rel=1e-2)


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


def test_solve_ivp_free_final_time():
    """A symbolic `t_span` with a numeric `y0` used to raise an error."""
    opti = asb.Opti()
    t_final = opti.variable(init_guess=1, lower_bound=0.1)
    sol = np.integrate.solve_ivp(lambda t, y: -y, t_span=(0, t_final), y0=[1.0])
    opti.subject_to(sol.y[0, -1] == 0.2)
    assert opti.solve(verbose=False)(t_final) == pytest.approx(np.log(5), abs=1e-4)


def test_cumulative_trapezoid_checks_the_length_of_x():
    """CasADi would broadcast the one interval between two points, without an error."""
    for y in (np.arange(1.0, 6.0), cas.DM(np.arange(1.0, 6.0))):
        with pytest.raises(ValueError):
            np.cumulative_trapezoid(y, [0, 1])


if __name__ == "__main__":
    pytest.main()
