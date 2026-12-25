"""Quadrature and the integration of ODEs, also if they depend on the unknowns of an optimization.

Attributes not defined here fall back to scipy.integrate.
"""

from typing import Callable, Literal, Sequence

import scipy as _scipy  # Loads its submodules when they are used, since that is slow

from aerosandbox.numpy import _unsolved
from aerosandbox.numpy._dispatch import (
    get_value,
    is_symbolic,
    library_of,
    numpy as _onp,
)
from aerosandbox.numpy.typing import Array, ArrayLike


def __getattr__(name: str):
    """Look up any attribute not defined by this module on scipy.integrate.

    Historically, `aerosandbox.numpy.integrate` leaked the name `integrate`
    (bound to scipy.integrate) into the `aerosandbox.numpy` namespace via the
    star-import in aerosandbox/numpy/__init__.py, shadowing this submodule.
    This fallback keeps access patterns like `np.integrate.trapezoid` or
    `np.integrate.odeint` working, while `np.integrate.quad` and
    `np.integrate.solve_ivp` resolve to the functions defined here.
    """
    if name.startswith("__"):  # Python looks for some of these during the import
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        return getattr(_scipy.integrate, name)
    except AttributeError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r} "
            f"(also tried scipy.integrate)"
        ) from None


def cumulative_trapezoid(
    y: ArrayLike,
    x: ArrayLike | None = None,
    dx: float = 1.0,
    axis: int = -1,
    initial: Literal[0] | None = None,
) -> Array:
    """Integrate a sampled function cumulatively with the trapezoidal rule.

    Use this, for example, to get the shear force and the bending moment along a wing
    from its lift distribution.

    Parameters
    ----------
    y : ArrayLike
        The function values, 1D or 2D.
    x : ArrayLike, optional
        The coordinates of the samples, either 1D or with the same shape as ``y``. If
        not given, the samples are ``dx`` apart.
    dx : float, optional
        The spacing of the samples, if ``x`` is not given. Default is 1.0.
    axis : int, optional
        The axis along which to integrate. Default is -1, the last axis.
    initial : 0 or None, optional
        If 0, the result starts with a 0, so that it has as many points as ``y``. If
        None (default), it starts with the integral over the first interval, and has one
        point less.

    Returns
    -------
    Array
        The integral of ``y`` over ``x``, from the first sample up to each of the others.

    See Also
    --------
    scipy.integrate.cumulative_trapezoid : The underlying NumPy implementation.

    Examples
    --------
    >>> y = np.linspace(0, 10, 5)  # Spanwise coordinate, from root to tip [m]
    >>> lift = 100 * np.ones(5)  # Lift per unit span [N/m]
    >>> shear = np.trapezoid(lift, y) - np.cumulative_trapezoid(lift, y, initial=0)
    >>> shear
    array([1000.,  750.,  500.,  250.,    0.])
    """
    if library_of([y, x, dx]) is None:
        return _scipy.integrate.cumulative_trapezoid(
            y, x=x, dx=dx, axis=axis, initial=initial
        )

    if not (initial is None or initial == 0):
        raise ValueError("`initial` must be 0 or None.")

    y = _onp.moveaxis(_onp.asarray(y), axis, -1)
    if x is not None:
        x = _onp.asarray(x)
        x = _onp.moveaxis(x, axis, -1) if x.ndim > 1 else x
        if x.shape not in (y.shape, y.shape[-1:]):
            raise ValueError(
                f"`x` must be 1D with {y.shape[-1]} elements, or have the same shape as `y`."
            )
        dx = _onp.diff(x)
    result = _onp.cumsum(dx * (y[..., 1:] + y[..., :-1]) / 2, axis=-1)
    if initial is not None:
        result = _onp.concatenate([0 * result[..., :1], result], axis=-1)
    return _onp.moveaxis(result, -1, axis)


def solve_ivp(
    fun: Callable,
    t_span: tuple[float, float],
    y0: ArrayLike,
    method: Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"] = "RK45",
    t_eval: ArrayLike | None = None,
    dense_output: bool = False,
    events: Callable | Sequence[Callable] | None = None,
    vectorized: bool = False,
    args: tuple | None = None,
    **options,
):
    """Solve an initial value problem for a system of ODEs.

    This is scipy.integrate.solve_ivp, except that ``fun``, ``t_span`` and ``y0`` may
    depend on the unknowns of an optimization.

    Parameters
    ----------
    fun : Callable
        Right-hand side of the system, ``fun(t, y, *args)``, where ``t`` is a scalar and
        ``y`` is an array with shape (n,). Must return an array_like with shape (n,).
    t_span : tuple[float, float]
        Interval of integration (t0, tf). The solver starts at t0 and integrates
        until it reaches tf.
    y0 : ArrayLike
        Initial state, with shape (n,).
    method : {'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'}, optional
        Integration method to use. Options are:

        - 'RK45' (default): Explicit Runge-Kutta method of order 5(4). Good
          general-purpose solver.
        - 'RK23': Explicit Runge-Kutta method of order 3(2). Faster but less
          accurate than RK45.
        - 'DOP853': Explicit Runge-Kutta method of order 8. High accuracy for
          smooth problems.
        - 'Radau': Implicit Runge-Kutta method of order 5. Good for stiff problems.
        - 'BDF': Implicit multi-step variable-order (1 to 5) method. Good for
          stiff problems.
        - 'LSODA': Adams/BDF method with automatic stiffness detection.

        Within an optimization, this only gives the initial guess: the optimizer uses CVODES.
    t_eval : ArrayLike, optional
        Times at which to store the computed solution. If None (default), uses
        solver-internal time points, or within an optimization, 100 evenly-spaced points.
    dense_output : bool, optional
        Whether to compute a continuous solution. Not within an optimization. Default is False.
    events : Callable | Sequence[Callable], optional
        Event functions to track. Not within an optimization.
    vectorized : bool, optional
        Whether ``fun`` may be called in a vectorized fashion. Default is False.
    args : tuple, optional
        Additional arguments to pass to ``fun``.
    **options
        Additional options to pass to the solver.

    Returns
    -------
    OdeResult
        Object with the following fields:

        - t: array of time points
        - y: array of solution values at each time point
        - sol, t_events, y_events, nfev, njev, nlu: see SciPy. Not within an optimization.
        - status: 0 for success
        - message: human-readable status description
        - success: boolean indicating whether the solver succeeded

    See Also
    --------
    scipy.integrate.solve_ivp : The underlying NumPy implementation.

    Examples
    --------
    Exponential decay:

    >>> def exponential_decay(t, y):
    ...     return -0.5 * y
    >>> sol = solve_ivp(exponential_decay, t_span=(0, 10), y0=[2.5])

    Lorenz system:

    >>> def lorenz(t, y):
    ...     sigma, rho, beta = 10, 28, 8/3
    ...     return [sigma * (y[1] - y[0]),
    ...             y[0] * (rho - y[2]) - y[1],
    ...             y[0] * y[1] - beta * y[2]]
    >>> sol = solve_ivp(lorenz, t_span=(0, 40), y0=[0, 1, 1.05])
    """
    args = args or ()
    y0 = _onp.asarray(y0)
    t0, tf = t_span
    if not is_symbolic([y0, t0, tf, fun(t0, y0, *args)]):
        return _scipy.integrate.solve_ivp(
            fun,
            t_span,
            y0,
            method,
            t_eval,
            dense_output,
            events,
            vectorized,
            args,
            **options,
        )
    if dense_output or events is not None:
        raise NotImplementedError(
            "`dense_output` and `events` do not work yet if the ODE depends on the unknowns of an optimization."
        )
    t = _unsolved.make_input(get_value(t0), "t")
    y = _unsolved.make_input(get_value(y0), "y")
    rates = _onp.array(fun(t, y, *args))
    fractions = _onp.linspace(0, 1, 100)
    if t_eval is not None:
        fractions = (_onp.asarray(t_eval) - t0) / (tf - t0)
        if is_symbolic(fractions):
            raise NotImplementedError(
                "`t_eval` and `t_span` must be numbers, or leave out `t_eval`."
            )

    def compute(y0, t0, tf):
        def get_rates(time, state):
            given = {t.node: time, y.node: state}
            return _unsolved.evaluate(rates, lambda node: given.get(node, node.value))

        times = t0 * (1 - fractions) + tf * fractions
        return _scipy.integrate.solve_ivp(get_rates, (t0, tf), y0, method, times).y

    def to_casadi(y0, t0, tf):
        from aerosandbox.optimization._casadi_engine import solve_ode

        return solve_ode(rates, t, y, y0, t0, tf, fractions)

    solve = _unsolved.Operation("solve_ivp", compute, to_casadi)
    return _scipy.integrate._ivp.ivp.OdeResult(
        t=t0 * (1 - fractions) + tf * fractions,
        y=solve(y0, t0, tf),
        t_events=None,
        y_events=None,
        nfev=0,
        njev=0,
        nlu=0,
        status=0,
        message="",
        success=True,
        sol=None,
    )


def quad(func: Callable, a: float, b: float, **kwargs) -> tuple[float, float]:
    """
    Compute a definite integral, as `scipy.integrate.quad()`.

    `func`, `a` and `b` may depend on the unknowns of an optimization. The error is then only what the integrator's
    tolerances allow for each of its steps. It is not a bound: the actual error can be much larger, for example if `func`
    oscillates.

    Parameters
    ----------
    func : Callable
        The integrand, a function of one number.
    a : float
        Lower limit of integration.
    b : float
        Upper limit of integration.
    **kwargs
        Other arguments of `scipy.integrate.quad()`.

    Returns
    -------
    tuple[float, float]
        The integral of ``func`` from ``a`` to ``b``, and an estimate of the absolute error.
    """
    middle = (get_value(a) + get_value(b)) / 2
    library = library_of([a, b, func(middle, *kwargs.get("args", ()))])
    if library is None:
        return _scipy.integrate.quad(func, a, b, **kwargs)
    if library != "unsolved":  # SciPy would silently drop the derivatives
        raise NotImplementedError(
            f"`quad()` does not work with arrays of {library} yet."
        )
    if kwargs:
        raise NotImplementedError(
            f"{list(kwargs)} do not work yet if the integral depends on the unknowns of an optimization."
        )
    integral = solve_ivp(lambda t, y: _onp.array([func(t)]), (a, b), _onp.zeros(1)).y[
        0, -1
    ]
    return integral, 1e-8 + 1e-6 * _onp.abs(integral)
