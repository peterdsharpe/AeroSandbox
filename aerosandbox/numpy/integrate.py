"""Quadrature and the integration of ODEs, also if they depend on the unknowns of an optimization.

Attributes not defined here fall back to scipy.integrate.
"""

from typing import Any, Callable, Literal, Sequence

from aerosandbox._renamed import with_guide
from aerosandbox.numpy import _unsolved
from aerosandbox.numpy._dispatch import (
    adopt,
    convert_like,
    get_value,
    gradient_of,
    is_symbolic,
    is_number,
    library_of,
    numpy as _onp,
    scan,
    stop_derivatives,
    vectorize,
)
from aerosandbox.numpy.typing import Array, ArrayLike, Scalar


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
    import scipy as _scipy  # Slow to load, so only when used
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
    import scipy as _scipy  # Slow to load, so only when used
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
    t_span: tuple[Scalar, Scalar],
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
    depend on the unknowns of an optimization, or on arrays of PyTorch or JAX. For these,
    SciPy integrates with their values, and the derivatives are those of its steps.

    Parameters
    ----------
    fun : Callable
        Right-hand side of the system, ``fun(t, y, *args)``, where ``t`` is a scalar and
        ``y`` is an array with shape (n,). Must return an array_like with shape (n,).
    t_span : tuple[Scalar, Scalar]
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
    import scipy as _scipy  # Slow to load, so only when used
    old = [name for name in ("t_variable", "y_variables") if name in options]
    if old or not callable(fun):
        error = TypeError(
            "np.solve_ivp() takes a function `fun(t, y)` of the time and the states, which may contain the variables of "
            "an `Opti`. An expression, with `t_variable` and `y_variables` as in AeroSandbox 4, no longer works"
            + (f" (given: {', '.join(old)})." if old else ".")
        )
        raise with_guide(error)
    args = args or ()
    y0 = _onp.asarray(y0)
    t0, tf = t_span
    inputs = [y0, t0, tf, fun(t0, y0, *args)]
    library = library_of(inputs)
    if library in ("jax", "torch") and is_symbolic(inputs):
        raise NotImplementedError(
            "`solve_ivp()` chooses its steps by the values of the solution, which `jax.jit()`, `vmap()`, and the capture of a "
            "CUDA graph do not know (`jax.grad()` alone works). There, take a fixed number of steps of your own, in a loop, or "
            "inside of `jax.jit()` with `jax.lax.scan()`."
        )
    if library not in (None, "unsolved"):
        return _solve_ivp_with_derivatives(
            lambda t, y: _onp.asarray(fun(t, convert_like(y, inputs), *args)),
            t0,
            tf,
            y0,
            method,
            t_eval,
            **options,
            **{
                k: v
                for k, v in dict(events=events, dense_output=dense_output).items()
                if v
            },
        )
    if library is None:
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

    # Make a single step of the integration. It depends on `y0`, `t0`, `tf`, and the unknowns in the rates.
    unknowns = [
        x for x in _unsolved.get_inputs(rates) if x.node not in (t.node, y.node)
    ]

    def compute(y0, t0, tf, *values):
        given = {x.node: value for x, value in zip(unknowns, values)}

        def get_rates(time, state):
            given.update({t.node: time, y.node: state})
            return _unsolved.evaluate(rates, given)

        times = t0 * (1 - fractions) + tf * fractions
        tolerances: dict[str, Any] = {"rtol": 1e-6, "atol": 1e-8}  # As in `solve_ode()`
        settings = tolerances | options
        return solve_ivp(get_rates, (t0, tf), y0, method, times, **settings).y

    def to_casadi(y0, t0, tf, *_):
        return _unsolved.load_engine().solve_ode(rates, t, y, y0, t0, tf, fractions)

    solve = _unsolved.Operation("solve_ivp", compute, to_casadi)
    return _scipy.integrate._ivp.ivp.OdeResult(
        t=t0 * (1 - fractions) + tf * fractions,
        y=solve(y0, t0, tf, *unknowns),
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


def _solve_ivp_with_derivatives(
    fun, t0, tf, y0, method, t_eval, events=None, dense_output=False, **options
):
    """
    Do the same as `solve_ivp()`, for arrays of PyTorch or JAX.

    SciPy solves with numbers. On each of its steps, the solution is then a polynomial that satisfies the ODE at some points.
    Two Newton steps with these equations, for all steps at once, give the derivatives, as in `differentiate_root()`. This is
    stable for stiff systems, too. The values stay those of SciPy.
    """
    import scipy as _scipy  # Slow to load, so only when used
    if events is not None or dense_output:
        raise NotImplementedError(
            "`dense_output` and `events` do not work with arrays of other libraries than NumPy."
        )
    like = [y0, t0, tf, fun(t0, y0)]
    get_rates, get_rates_at_points = _record_rates(fun, t0, y0, like)
    span = float(get_value(t0)), float(get_value(tf))
    numbers = _scipy.integrate.solve_ivp(
        get_rates, span, get_value(y0), method, dense_output=True, **options
    )
    if not numbers.success:
        raise RuntimeError(f"`solve_ivp()` failed: {numbers.message}")

    ### List the times between the steps, with their values, and which of them to return
    times = {
        t: t0 + (tf - t0) * ((t - span[0]) / (span[1] - span[0])) for t in numbers.t
    }
    if t_eval is not None:  # These times do not move with `t_span`
        times.update({float(get_value(t)): t for t in t_eval})
    t_eval = list(times) if t_eval is None else [float(get_value(t)) for t in t_eval]
    if min(t_eval) < min(span) or max(t_eval) > max(span):
        raise ValueError("Values in `t_eval` are not within `t_span`.")
    times = dict(sorted(times.items(), reverse=span[0] > span[1]))
    edges = _onp.stack(
        [t0, *times.values()]
    )  # The first step has no length, but starts at `t0` in any case
    steps = _onp.diff(edges)

    ### Get the points on each step (those of the Radau method, with an order of 11), and weights for integrals up to them
    n_points, n = 6, len(y0)
    legendre = _onp.polynomial.legendre
    points = (1 + _onp.sort(legendre.legroots([0] * (n_points - 1) + [-1, 1])).real) / 2
    powers = _onp.arange(n_points)
    weights = points[:, None] ** (powers + 1) / (powers + 1)
    weights = weights @ _onp.linalg.inv(points[:, None] ** powers)
    t = edges[:-1, None] + steps[:, None] * points
    states = numbers.sol(_onp.ravel(get_value(t))).T.reshape(-1, n_points, n)

    ### Get the inverse of the Jacobian on each step
    n_steps = len(states)
    slopes = _onp.stack(
        [
            get_value(
                gradient_of(
                    lambda y: _onp.sum(get_rates_at_points(get_value(t), y)[..., i]),
                    states,
                    like=like,
                )
            )
            for i in range(n)
        ],
        axis=2,
    )
    jacobian = _onp.einsum("s,pq,sqij->spiqj", get_value(steps), weights, slopes)
    jacobian = _onp.eye(n_points * n) - jacobian.reshape(n_steps, n_points * n, -1)
    inverse = _onp.linalg.inv(jacobian)
    from_start = inverse @ _onp.tile(_onp.eye(n), (n_points, 1))

    ### Take the two Newton steps
    for _ in range(2):
        starts = _onp.concatenate([y0[None], states[:-1, -1]])
        rates = get_rates_at_points(t, states)
        residuals = states - starts[:, None] - steps[:, None, None] * (weights @ rates)
        residuals = residuals - stop_derivatives(residuals)
        residuals = _onp.reshape(residuals, (n_steps, -1, 1))
        changes = (inverse @ residuals)[..., 0]

        # A change at the end of a step is one at the start of the next. Through `scan()`, JAX compiles one step,
        # instead of running each operation of each step by itself.
        def carry_over(previous, step):
            change = step[1] + step[0] @ previous[-n:]
            return change, change

        _, later = scan(carry_over, changes[0], (from_start[1:], changes[1:]))  # The first step has no length
        changes = _onp.concatenate([changes[:1], _onp.stack(later)])
        states = states - _onp.reshape(changes, states.shape)
    index = _onp.array([list(times).index(t) for t in t_eval])
    return _scipy.integrate._ivp.ivp.OdeResult(
        numbers | {"t": edges[1:][index], "y": states[index, -1].T, "sol": None}
    )


def _record_rates(fun, t0, y0, like) -> tuple[Callable, Callable]:
    """
    Return two faster versions of the rates of an ODE: for numbers, and for arrays with many times and states.

    This records the steps of `fun` once, so that they can run for many times and states together. What does not depend on
    these, such as an area, is computed only once.
    """
    t, y = (_unsolved.make_input(get_value(i), "") for i in (t0, y0))
    try:
        rates = _unsolved.as_array(fun(t, y))
    except (NotImplementedError, TypeError, ValueError):  # Such as for `if y[0] > 0`

        def get_rates_one_by_one(t, y):
            points = zip(_onp.reshape(t, -1), _onp.reshape(y, (-1, y.shape[-1])))
            return _onp.reshape(_onp.stack([fun(*point) for point in points]), y.shape)

        return lambda t, y: get_value(fun(float(t), y)), get_rates_one_by_one

    changing, constant = {t.node, y.node}, []
    for node in _unsolved.in_order(rates):
        needs = node.inputs
        if not changing.isdisjoint(needs):
            changing.add(node)
        elif node not in changing:
            constant.append(node)
    arrays = dict(zip(constant, _unsolved.evaluate(constant, {})))
    numbers = {node: node.value for node in constant}

    def evaluate(time, state, known):
        return _unsolved.evaluate(rates, {**known, t.node: time, y.node: state})

    def get_rates_at_points(t, y):
        vectorized = vectorize(lambda t, y: evaluate(t, y, arrays), like)
        rates = vectorized(
            convert_like(_onp.reshape(t, -1), like),
            convert_like(_onp.reshape(y, (-1, y.shape[-1])), like),
        )
        return _onp.reshape(rates, y.shape)

    return lambda t, y: evaluate(t, y, numbers), get_rates_at_points


class _NotANumber(Exception):
    """A function gave an array of another library than NumPy."""


def quad(
    func: Callable, a: Scalar | Array, b: Scalar | Array, args: tuple = (), **kwargs
) -> tuple[Scalar | Array, Scalar | Array]:
    """
    Compute a definite integral, as `scipy.integrate.quad()`.

    `func`, `a` and `b` may depend on arrays of PyTorch or JAX, or on the unknowns of an optimization. Then, SciPy first
    integrates with their present values, or those of the initial guess. This adds up the function at fixed points
    between the points where SciPy divided the interval, so that the result has exact derivatives. If `func` contains an
    analysis of an airplane or an airfoil, it is much faster to run that once with a vector of values, and to use
    `np.trapezoid()`.

    Parameters
    ----------
    func : Callable
        The integrand, a function of one number, and of those in `args`.
    a : Scalar
        Lower limit of integration. Arrays of `a` and `b` broadcast together: each of their intervals is
        integrated alone, and the results have their shape.
    b : Scalar
        Upper limit of integration.
    args : tuple
        More arguments for `func`.
    **kwargs
        Other arguments of `scipy.integrate.quad()`.

    Returns
    -------
    tuple[Scalar, Scalar]
        The integral of ``func`` from ``a`` to ``b``, and SciPy's estimate of the absolute error.
    """
    import scipy as _scipy  # Slow to load, so only when used
    if isinstance(args, bool) or "variable_of_integration" in kwargs:
        error = TypeError(
            "np.quad(): the fourth argument is `args`, as in SciPy: give `full_output` by name. AeroSandbox 4 took "
            "`full_output` there, and `variable_of_integration` with an expression of CasADi, which is gone: pass a "
            "function of the variable of integration."
        )
        raise with_guide(error)

    is_one = isinstance(a, (int, float)) and isinstance(b, (int, float))  # At once
    shape = () if is_one else _onp.broadcast_shapes(_onp.shape(a), _onp.shape(b))
    if shape:  # Arrays of limits: each interval alone, with the results in their shape
        n = int(_onp.prod(shape))
        a, b = (_onp.reshape(adopt(x) * _onp.ones(shape), -1) for x in (a, b))
        each = [quad(func, a[i], b[i], args, **dict(kwargs)) for i in range(n)]
        if not each:  # An empty batch, of the library and precision of the limits
            return _onp.reshape(_onp.zeros_like(b - a), shape), _onp.zeros(shape)
        return (
            _onp.reshape(_onp.stack([integral for integral, _ in each]), shape),
            _onp.reshape(_onp.array([float(error) for _, error in each]), shape),
        )

    def get_number(*args):
        value = func(*args)
        if not is_number(value):
            raise _NotANumber
        return value

    if is_number([a, b]):
        try:
            return _scipy.integrate.quad(get_number, a, b, args, **kwargs)
        except _NotANumber:
            pass
    if "weight" in kwargs:
        raise NotImplementedError(
            "`quad()` takes a `weight` only if everything is a number. Put it into `func`, such as `np.cos(3 * t) * f(t)`."
        )
    a_value, b_value = get_value(a), get_value(b)
    if _onp.isinf(b_value - a_value):
        raise ValueError(
            "With arrays of other libraries than NumPy, the limits of integration must be finite. For an integral of f(t) "
            "from a to infinity, substitute t = a + x / (1 - x): integrate f(t) / (1 - x)**2 over x from 0 to 1."
        )

    ### Get the intervals into which SciPy divides this one, as fractions of it
    starts, stops, error = _onp.zeros(1), _onp.ones(1), _onp.nan
    value = get_value(func((a_value + b_value) / 2, *args))
    if not _onp.isnan(value) and a_value != b_value:  # NaN while JAX traces a function
        # Details are often near a limit, such as a decay with a far upper limit, and SciPy could miss them
        fine = _onp.array([1e-4, 1e-3, 1e-2])
        points = _onp.concatenate([fine, 1 - fine])
        kwargs.setdefault("points", a_value + (b_value - a_value) * points)
        _, error, info, *_ = _scipy.integrate.quad(
            lambda t: get_value(func(t, *args)),
            a_value,
            b_value,
            full_output=True,
            **kwargs,
        )
        # SciPy sorts the limits, so these can run backwards
        starts, stops = (
            (info[key][: info["last"]] - a_value) / (b_value - a_value)
            for key in ("alist", "blist")
        )
    nodes, weights = _onp.polynomial.legendre.leggauss(21)
    integral = 0.0
    for start, stop in zip(starts, stops):
        for node, weight in zip(nodes, weights):
            t = a + (b - a) * (start + (stop - start) * (node + 1) / 2)
            integral = integral + weight / 2 * abs(stop - start) * func(t, *args)
    return (b - a) * integral, error
