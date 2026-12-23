import aerosandbox.numpy as np
import aerosandbox.numpy.integrate as asb_integrate
import casadi as cas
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


def test_quad_casadi_backend():
    t = cas.MX.sym("t")
    val, err = np.integrate.quad(t**2, 0, 1)
    assert float(val) == pytest.approx(1 / 3, abs=1e-6)

    with pytest.raises(TypeError):
        np.integrate.quad(t**2, 0, 1, epsabs=1e-10)  # scipy-only kwarg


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


def test_solve_ivp_casadi_backend_honors_t_eval():
    """solve_ivp's CasADi backend should return the solution at the requested
    t_eval points (regression test: t_eval used to be silently ignored, and
    100 evenly-spaced points were always returned)."""

    def decay(t, y):
        return -0.5 * cas.MX(y)

    t_eval = np.linspace(0, 10, 7)
    sol = np.integrate.solve_ivp(decay, t_span=(0, 10), y0=[2.5], t_eval=t_eval)
    t = cas.evalf(sol.t).full().flatten()
    y = cas.evalf(sol.y).full().flatten()
    assert t == pytest.approx(t_eval)
    assert y == pytest.approx(2.5 * np.exp(-0.5 * t_eval), rel=1e-3)

    ### If t_eval is None, the default of 100 evenly-spaced points remains.
    sol = np.integrate.solve_ivp(decay, t_span=(0, 10), y0=[2.5])
    assert cas.evalf(sol.t).full().size == 100

    ### t_eval outside t_span should raise, as in scipy.
    with pytest.raises(ValueError):
        np.integrate.solve_ivp(
            decay, t_span=(0, 10), y0=[2.5], t_eval=np.linspace(0, 20, 5)
        )

    ### Symbolic t_span combined with t_eval is not supported -> clear error.
    tf = cas.MX.sym("tf")
    with pytest.raises(NotImplementedError):
        np.integrate.solve_ivp(decay, t_span=(0, tf), y0=[2.5], t_eval=t_eval)

    ### ...but symbolic t_span without t_eval keeps working.
    sol = np.integrate.solve_ivp(decay, t_span=(0, tf), y0=[2.5])
    t_end = float(cas.evalf(cas.substitute(sol.t[-1], tf, 10.0)))
    assert t_end == pytest.approx(10.0)


def test_solve_ivp_casadi_expression_needs_the_order_of_the_states():
    """The states used to be inferred in the order in which they appear in `fun`, which
    mixed them up with those of `y0`. This is x' = v, v' = -x, so that x = cos(t)."""
    t, x, v = cas.MX.sym("t"), cas.MX.sym("x"), cas.MX.sym("v")
    kwargs = {
        "fun": np.array([v, -x]),
        "t_span": (0, 1),
        "y0": [1, 0],
        "t_variable": t,
    }

    with pytest.raises(ValueError, match="y_variables"):
        np.integrate.solve_ivp(**kwargs)

    for y_variables in (np.array([x, v]), (x, v)):
        sol = np.integrate.solve_ivp(**kwargs, y_variables=y_variables)
        assert cas.evalf(sol.y[:, -1]).full().flatten() == pytest.approx(
            [np.cos(1), -np.sin(1)], abs=1e-4
        )

    ### A single state can still be inferred.
    sol = np.integrate.solve_ivp(-x, t_span=(0, 1), y0=[1], t_variable=t)
    assert float(cas.evalf(sol.y[-1])) == pytest.approx(np.exp(-1), abs=1e-4)


def test_solve_ivp_casadi_expression_with_a_state_that_is_not_in_it():
    """x' = v, v' = 1: only `v` can be inferred, but `y0` has two states."""
    t, x, v = cas.MX.sym("t"), cas.MX.sym("x"), cas.MX.sym("v")
    kwargs = {
        "fun": np.array([v, 1]),
        "t_span": (0, 2),
        "y0": [0, 0],
        "t_variable": t,
    }
    with pytest.raises(ValueError, match="y_variables"):
        np.integrate.solve_ivp(**kwargs)

    sol = np.integrate.solve_ivp(**kwargs, y_variables=(x, v))
    assert cas.evalf(sol.y[:, -1]).full().flatten() == pytest.approx([2, 2], abs=1e-4)


def test_solve_ivp_free_final_time():
    """A symbolic `t_span` with a numeric `y0` used to raise an error."""
    import aerosandbox as asb

    opti = asb.Opti()
    t_final = opti.variable(init_guess=1, lower_bound=0.1)
    sol = np.integrate.solve_ivp(lambda t, y: -y, t_span=(0, t_final), y0=[1.0])
    opti.subject_to(sol.y[0, -1] == 0.2)
    assert opti.solve(verbose=False)(t_final) == pytest.approx(np.log(5), abs=1e-4)


def test_quad_casadi_error_estimate():
    """The estimate must follow the integrator's tolerances; it used to be 1e-8 always."""
    x = cas.MX.sym("x")
    value, error = np.integrate.quad(np.exp(x), 0, 5)
    assert float(value) == pytest.approx(np.exp(5) - 1, rel=1e-5)
    assert float(error) == pytest.approx(1e-6 * np.exp(5), rel=0.01)


def test_cumulative_trapezoid_checks_the_length_of_x():
    """CasADi would broadcast the one interval between two points, without an error."""
    for y in (np.arange(1.0, 6.0), cas.DM(np.arange(1.0, 6.0))):
        with pytest.raises(ValueError):
            np.cumulative_trapezoid(y, [0, 1])


if __name__ == "__main__":
    pytest.main()
