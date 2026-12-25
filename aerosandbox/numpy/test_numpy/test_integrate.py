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
    t, k = cas.MX.sym("t"), cas.MX.sym("k")
    val, err = np.integrate.quad(t**2, 0, 1)
    assert float(val) == pytest.approx(1 / 3, abs=1e-6)

    with pytest.raises(TypeError, match="epsabs"):
        np.integrate.quad(t**2, 0, 1, epsabs=1e-10)  # scipy-only kwarg

    ### The other variables are parameters.
    with pytest.raises(ValueError, match="variable_of_integration"):
        np.integrate.quad(k * t**2, 1, 3)
    val, err = np.integrate.quad(k * t**2, 1, 3, variable_of_integration=t)
    f = cas.Function("f", [k], [val, cas.jacobian(val, k)])
    assert [float(out) for out in f(5)] == pytest.approx([5 * 26 / 3, 26 / 3], rel=1e-4)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("function", ["quad", "solve_ivp"])
def test_derivatives_of_integrals(function, reverse):
    """The integral of k * t**2 from 0 to 1 has the derivative 1/3. An optimization needs it in reverse mode, where
    it was 0.15."""
    t, k = cas.MX.sym("t"), cas.MX.sym("k")
    if function == "quad":
        value, _ = np.integrate.quad(k * t**2, 0, 1, variable_of_integration=t)
    else:
        value = np.solve_ivp(lambda t, y: k * t**2, (0, 1), [0]).y[0, -1]
    derivative = cas.Function("f", [k], [cas.jtimes(value, k, 1, reverse)])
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


@pytest.mark.parametrize("kind", ["NumPy", "CasADi function", "CasADi expression"])
def test_solve_ivp_that_starts_late(kind):
    """y' = 2 t - y / t with y(1) = 1 gives y = 2 / 3 t**2 + 1 / (3 t). The time is not zero at the start, and it is
    in the equation."""
    t, y = cas.MX.sym("t"), cas.MX.sym("y")
    t_eval = np.array([1, 1.5, 2, 3])
    kwargs = {"t_span": (1, 3), "y0": np.array([1.0]), "t_eval": t_eval}

    def fun(t, y):
        return 2 * t - y / t

    if kind == "NumPy":
        sol = np.integrate.solve_ivp(fun, **kwargs, rtol=1e-8)
        times, values = sol.t, sol.y
    else:
        if kind == "CasADi function":
            kwargs["y0"] = [cas.MX(1)]
            sol = np.integrate.solve_ivp(fun, **kwargs)
        else:
            sol = np.integrate.solve_ivp(fun(t, y), **kwargs, t_variable=t)
        times, values = cas.evalf(sol.t).full(), cas.evalf(sol.y).full()
    assert times.reshape(-1) == pytest.approx(t_eval)
    assert values.reshape(-1) == pytest.approx(
        2 / 3 * t_eval**2 + 1 / (3 * t_eval), rel=1e-4
    )


def test_solve_ivp_errors():
    t, y = cas.MX.sym("t"), cas.MX.sym("y")

    def fun(t, y):
        return -y

    kwargs = {"t_span": (0, 1), "y0": [1.0]}
    with pytest.raises(ValueError, match="`t_variable` must be specified"):
        np.integrate.solve_ivp(t * y, **kwargs)
    with pytest.raises(ValueError, match="`t_variable` must be None"):
        np.integrate.solve_ivp(fun, **kwargs, t_variable=t)
    with pytest.raises(ValueError, match="`y_variables` must be None"):
        np.integrate.solve_ivp(fun, **kwargs, y_variables=y)
    with pytest.raises(TypeError, match="CasADi expression"):
        np.integrate.solve_ivp(3, **kwargs)
    for option in ({"dense_output": True}, {"events": fun}):
        with pytest.raises(NotImplementedError):
            np.integrate.solve_ivp(t * y, **kwargs, t_variable=t, **option)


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


def test_solve_ivp_of_a_constant():
    """If no state and no parameter has an influence on the ODE, CasADi reads memory that nobody has set, so this failed
    at random. (On GitHub, `MALLOC_PERTURB_` fills such memory with garbage.)"""
    start = cas.MX.sym("start")
    end = np.solve_ivp(lambda t, y: [3], (0, 2), [start]).y[0, -1]
    f = cas.Function("f", [start], [end, cas.gradient(end**2, start)])
    assert [float(value) for value in f(1)] == pytest.approx([7, 14])


def test_solve_ivp_free_final_time():
    """A symbolic `t_span` with a numeric `y0` used to raise an error."""
    import aerosandbox as asb

    opti = asb.Opti()
    t_final = opti.variable(init_guess=1, lower_bound=0.1)
    sol = np.integrate.solve_ivp(lambda t, y: -y, t_span=(0, t_final), y0=[1.0])
    opti.subject_to(sol.y[0, -1] == 0.2)
    assert opti.solve(verbose=False)(t_final) == pytest.approx(np.log(5), abs=1e-4)


@pytest.mark.parametrize("function", ["quad", "solve_ivp"])
def test_optimization_of_an_integral(function):
    """
    The line through t**2 with the least squared error between 0 and 1 is t - 1/6. With two variables, and an
    integrand that does not contain the state of an ODE, this crashed Python.
    """
    import aerosandbox as asb

    opti = asb.Opti()
    a, b = opti.variable(init_guess=1), opti.variable(init_guess=1)

    def squared_error(t, y=None):
        return (a + b * t - t**2) ** 2

    if function == "quad":
        t = cas.MX.sym("t")
        value, _ = np.integrate.quad(squared_error(t), 0, 1, variable_of_integration=t)
    else:
        value = np.solve_ivp(squared_error, (0, 1), [0]).y[0, -1]
    opti.minimize(value)
    sol = opti.solve(verbose=False)
    assert sol([a, b]) == pytest.approx([-1 / 6, 1], abs=1e-4)
    if function == "quad":  # Its derivatives are exact, and the problem is quadratic.
        assert sol.stats()["iter_count"] == 1


def test_quad_casadi_limits():
    """The limits can be variables: the integral of 3 t**2 from a to b is b**3 - a**3."""
    t, a, b = cas.MX.sym("t"), cas.MX.sym("a"), cas.MX.sym("b")
    value, _ = np.integrate.quad(3 * t**2, a, b)
    x = cas.vertcat(a, b)
    f = cas.Function("f", [a, b], [value, cas.gradient(value, x)])
    value, gradient = f(3, 2)
    assert float(value) == pytest.approx(-19)
    assert gradient.full().flatten() == pytest.approx([-27, 12])

    for infinity in (np.inf, cas.DM.inf()):
        with pytest.raises(ValueError, match="finite"):
            np.integrate.quad(np.exp(-t), 0, infinity)


@pytest.mark.parametrize("function", ["decay", "bell curve", "resonance"])
def test_quad_casadi_long_tails(function):
    """
    A far limit must not lose the part near the other one. With 10 equal intervals, this was 7% to 100% off, and an
    optimization got a wrong optimum without an error.
    """
    t = cas.MX.sym("t")
    func, exact = {
        "decay": (np.exp(-t), 1),
        "bell curve": (np.exp(-(t**2) / 2), np.sqrt(np.pi / 2)),
        "resonance": (1 / (1 + t**2), np.pi / 2),
    }[function]
    for a, b in [(0, 1e4), (-1e4, 0)]:
        value, error = np.integrate.quad(cas.substitute(func, t, np.abs(t)), a, b)
        tail = 1e-4 if function == "resonance" else 0  # Beyond the limit
        assert float(value) == pytest.approx(exact - tail, rel=1e-8)

    ### The substitution that the error message for an infinite limit recommends
    x = cas.MX.sym("x")
    transformed = cas.substitute(func, t, x / (1 - x)) / (1 - x) ** 2
    value, error = np.integrate.quad(transformed, 0, 1)
    assert float(value) == pytest.approx(exact, rel=1e-10)


def test_quad_casadi_estimate_of_unresolved_functions():
    """The rule does not resolve these functions, and the estimated error must say so."""
    t = cas.MX.sym("t")
    for func, b in [(np.sin(1000 * t) + 1, 1), (np.sin(100 * t) ** 2, 10)]:
        value, error = np.integrate.quad(func, 0, b)
        exact = scipy.integrate.quad(cas.Function("f", [t], [func]), 0, b, limit=2000)
        assert abs(float(value) - exact[0]) > 1e-3 * exact[0]
        assert float(error) > abs(float(value) - exact[0])


def test_quad_casadi_error_estimate():
    """The estimate is close to zero for a smooth function, and not below the error for one with a kink."""
    x = cas.MX.sym("x")
    value, error = np.integrate.quad(np.exp(x), 0, 5)
    assert float(value) == pytest.approx(np.exp(5) - 1, rel=1e-12)
    assert float(error) < 1e-10

    value, error, info = np.integrate.quad(np.abs(x - 0.43), 0, 1, full_output=True)
    exact = (0.43**2 + 0.57**2) / 2
    assert 0 < abs(float(value) - exact) < float(error) < 1e-3
    assert info == {"neval": 16 * 21}


def test_cumulative_trapezoid_checks_the_length_of_x():
    """CasADi would broadcast the one interval between two points, without an error."""
    for y in (np.arange(1.0, 6.0), cas.DM(np.arange(1.0, 6.0))):
        with pytest.raises(ValueError):
            np.cumulative_trapezoid(y, [0, 1])
