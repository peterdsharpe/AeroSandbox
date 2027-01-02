import contextlib
import contextvars
from aerosandbox._callers import _user_stacklevel
import functools
import inspect
import linecache
import os
import threading
import warnings
import weakref
from typing import Any, Callable, Literal, Protocol, Sequence, cast

import numpy as _numpy
from numpy.typing import ArrayLike

import aerosandbox.numpy as np
from aerosandbox.numpy import _dispatch, _unsolved
from aerosandbox.numpy._unsolved import Operation as _Operation
from aerosandbox.numpy.typing import Vectorizable

_callbacks = []  # CasADi expressions do not keep their Python callbacks alive, so this does.
# The steps of black boxes whose second derivatives come from finite differences, for the message of a failed solve
_DIFFERENCED: "weakref.WeakSet[_Operation]" = weakref.WeakSet()
# Within `_recording_jacobians()`: for each black box with `jacobian`, its comparison with differences at its last inputs
_JACOBIANS: contextvars.ContextVar[dict | None] = contextvars.ContextVar("_JACOBIANS", default=None)


class _FailedChecks(threading.local):
    """The newest error of the check of a complex step in this thread, and how many there were: a solve in which one
    failed raises it, as the engine turned it into a failed evaluation."""

    def __init__(self):
        self.error: Exception | None = None
        self.count = 0


_FAILED_CHECKS = _FailedChecks()


@contextlib.contextmanager
def _recording_jacobians(used: dict):
    """Within it, each black box with `jacobian` that gives its derivatives to numbers (`_dual.Dual`) puts into `used` a
    function that compares them with differences at these inputs, and returns what differs, or None."""
    token = _JACOBIANS.set(used)
    try:
        yield
    finally:
        _JACOBIANS.reset(token)


class _BlackBox(Protocol):
    """What `black_box()` returns: the wrapped function, with the pattern of its derivatives as `sparsity`."""

    sparsity: _numpy.ndarray | None

    def __call__(self, *args: Any, **kwargs: Any) -> Vectorizable: ...


def black_box(
    function: Callable[..., Vectorizable],
    n_in: int | Sequence[int] | None = None,
    n_out: int = 1,
    fd_method: Literal["forward", "backward", "central", "smoothing", "complex"] = "central",
    fd_step: float | None = None,
    fd_step_iter: bool | None = None,
    jacobian: Callable[..., Any] | None = None,
    *,
    library: Literal["torch", "jax"] | None = None,
    sparsity: ArrayLike | Literal["nan"] | None = None,
    hessian: Callable[..., Any] | None = None,
) -> _BlackBox:
    """
    Wrap an outside function, allowing it to be used in AeroSandbox / CasADi optimization
    problems.

    Inputs and outputs can be scalars, or vectors with the lengths `n_in` and `n_out`. The
    derivatives come from:

    - PyTorch or JAX, if the function is written in one of these and `library` says which: first
      and second derivatives are exact. Such as a neural network, or a function written with
      `aerosandbox.numpy` (with `library="torch"`).
    - `jacobian`, if the function has its own first derivatives (such as a CFD code with an adjoint
      solver). Second derivatives then come from `hessian`, or else from finite differences of these.
    - The complex step, with `fd_method="complex"`, for a function that takes complex numbers: first
      derivatives are exact to rounding.
    - Finite differences otherwise. These are only for a true black box, such as another program,
      whose derivatives no library can compute.

    By default, each output depends on each input. If not, `sparsity` says which outputs depend
    on which inputs, and finite differences then move several inputs at once.

    Parameters
    ----------
    function : Callable[..., Vectorizable]
        The function to wrap as a black box. It gets each argument (positional or keyword) as a
        float, or as a 1D NumPy array if `n_in` gives it a length of more than 1. Should return a
        scalar, or `n_out` numbers as a 1D array, list or tuple.
    n_in : int | Sequence[int] | None, optional
        The length of each argument of the function: `n_in=[5, 1]` is for a vector of 5 numbers and
        a scalar, and `n_in=[5]` for one vector of 5 numbers. If all arguments are scalars, this can
        also be their number, or be left out.

        If all arguments and the output are scalars, you can still call the wrapped function with
        arrays of any shapes that broadcast together: this calls the function for each element,
        and the result has their shape.
    n_out : int, optional
        The number of (scalar) outputs that the function returns. If more than 1, the wrapped
        function returns them as one vector.
    fd_method : Literal["forward", "backward", "central", "smoothing"], optional
        The finite-differencing method used to compute gradients. One of:

        - "central"
        - "smoothing": central differences, averaged over several step sizes. For noisy
          functions.
        - "forward"
        - "backward"
        - "complex": the complex step. The function gets complex numbers, with a tiny imaginary
          part in some inputs, and the imaginary part of its outputs gives the derivatives. These
          are exact to rounding, without a trade-off in the step, and take one call for each input
          (or each group of inputs, with `sparsity`). Second derivatives then come from central
          differences of these, with the settings below. With `jacobian`, the complex step is taken
          of `jacobian` instead, so that second derivatives are exact, too.

          A function that drops the imaginary part gives wrong derivatives, without an error:
          `abs()`, `numpy.real()`, `float()`, `numpy.sign()`, or a compiled library that takes
          real numbers only. So at the first call, the derivatives are compared with central
          differences, and an error is raised if they disagree by more than the error of these.
          Where these are not finite, such as at the edge of the domain of the function, a
          warning says so, and the next calls check again. So do they for each output and input
          whose differences are zero within their error, which a dropped imaginary part gives, too
          (such as `abs(x) ** 2` at x = 0), where that output has changed since the last check.
          This costs five calls of the function for each group of inputs, at each such point: so
          also for an output that does not depend on one input but changes with another. Give
          `sparsity` to leave those out. A function that drops the imaginary part only on some
          branches can still pass this check.

        `asb.Opti` also uses second derivatives by default, and those are only accurate with
        "central", "smoothing" and "complex". Use "forward" and "backward" only together with
        `opti.solve(exact_hessian=False)`.
    fd_step : float | None, optional
        The step size used for finite-differencing. Maps to the CasADi `fd_options["h"]` option;
        if not specified, CasADi's default is used, about 6e-6 times the `scale` of the variable. A
        step that you give is absolute. The function is also evaluated slightly outside of the
        bounds of its inputs. For second derivatives, it
        is evaluated many steps away: up to about 15 steps for a step of 1e-3 and a variable of
        order 1, 100 for 1e-6, and 1,000 for 1e-9, and twice as far with "smoothing". For a variable
        with a `scale` below 1, these distances are multiplied by the `scale`.
    fd_step_iter : bool | None, optional
        Whether the finite-differencing step size should be iteratively refined. Maps to the
        CasADi `fd_options["h_iter"]` option; if not specified, CasADi's default is used.
    jacobian : Callable | None, optional
        A function that takes the same arguments as `function`, and returns its derivatives: one
        array for each argument (if there are several, as a list or tuple), of shape
        `(n_out, length of the argument)`. Dimensions of length 1 can be left out: the derivative
        of a scalar by a vector can be a 1D array, and by a scalar a float.

        `asb.Opti` gets second derivatives from `hessian`, or else from finite differences of this
        function, with the settings above (with "complex", from its complex step). If your
        derivatives are noisy or slow, avoid these with `opti.solve(exact_hessian=False)`.

        With wrong derivatives, an optimization fails, or converges to a wrong optimum. They are
        not compared with finite differences, which would take calls of your function, but where
        a `Trim` of numbers finds no trim: then once, where it used them last, and its error says
        where they differ. To compare yours with finite differences, use
        `opti.solve(options={"ipopt.derivative_test": "first-order",
        "ipopt.point_perturbation_radius": 1e-3})`. (By default, this test moves each variable by
        up to 10, where your function may not work.) Or compare them at a point `x` yourself:
        `(function(x + h) - function(x - h)) / (2 * h)`, with `h` about 1e-5 times the size of
        `x`, should be close to `jacobian(x)`.
    library : Literal["torch", "jax"] | None, optional
        The library that the function is written in, from which its first and second derivatives
        come, exactly. None for a function without derivatives.

        Then the function is written for one point: it gets each argument as a tensor (of shape
        `()` for a length of 1, else `(length,)`), and returns `n_out` numbers. It runs under
        `vmap()`, for all points at once, so it must not decide with a Python `if` on its inputs
        (use `torch.where()`), nor call `.item()`. Call `.eval()` on a network with dropout, and
        wrap one with batch normalization as `lambda x: network(x[None])[0]`. The arguments of the
        wrapped function can have more axes in front, for several points, which broadcast against
        each other as in NumPy. The result has these axes in front, too. In an optimization, all
        points are one step, and the derivatives that the solver sees connect each point with
        itself only: 1,000 points of 8 inputs give 1,000 blocks of 8 by 8, not a matrix of
        8,000 by 8,000.

        The solver works in float64. A `torch.nn.Module`, such as a network trained in float32,
        runs with its weights in float64 there, so that its values are smooth to the last digit.
        Its weights may need gradients: their values are used, not changed. Other functions get
        tensors in float64, so a network inside one must be in float64, too: `network.double()`. Functions of JAX run with float64 enabled. With tensors or arrays of
        JAX as inputs, outside of an optimization, the wrapped function calls the function itself,
        so its derivatives pass through.
    sparsity : ArrayLike | Literal["nan"] | None, optional
        Which outputs depend on which inputs: the pattern of the Jacobian. One of:

        - None: each output depends on each input.
        - A boolean array of shape `(n_out, total length of the inputs)`, with the inputs in their
          order: `sparsity[i, j]` is True if output `i` can depend on input `j`.
        - "nan": traced at the initial guess. Each input of the optimization in turn is NaN, and
          the outputs that come back NaN (or inf) depend on it. An input for which the function
          raises an error counts for all outputs. To this come the derivatives that are not zero
          at the initial guess, which catches what NaN misses (such as `x if x > 0 else 0`,
          where a NaN takes the else branch). This costs about five calls for each input, once
          for each set of values of the inputs that are constants, such as flags: those get the
          pattern of the values they take, and no entries in it. Outside of an optimization,
          and for an initial guess that is not finite, the pattern is dense. A parameter of
          `Opti` is not a constant: it is traced at its value when the box is called, and a
          branch on it counts as a branch away from the initial guess, also after
          `opti.set_value()`.

        Finite differences then need one step for each group of inputs that no output shares,
        not for each input: for a banded Jacobian, a few instead of hundreds, and second
        derivatives profit, too. A wrong pattern gives wrong derivatives. So an error is raised
        if `jacobian` gives a derivative outside the pattern. Finite differences can't see
        this, and a pattern traced at the initial guess can miss a branch that the function
        takes only elsewhere.

        The wrapped function has the pattern as `wrapped.sparsity`: with "nan", that of all
        calls so far, or None before the first one.
    hessian : Callable | None, optional
        A function that takes the same arguments as `function`, and returns its second
        derivatives: the Hessian of each output by all inputs, in their order, as one array of
        shape `(n_out, total length of the inputs, total length of the inputs)`. For one output,
        it can be of shape `(total length, total length)`. Then no finite differences are used.
        Needs first derivatives from `jacobian` or `fd_method="complex"`.

        Each Hessian must be symmetric, which is checked at the first call. To compare yours with
        finite differences, use `opti.solve(options={"ipopt.derivative_test": "second-order"})`.

    Returns
    -------
    Callable[..., Vectorizable]
        A wrapped version of the function with the same call signature (both positional and
        keyword arguments are supported), which can be used inside optimization
        problems.

    Examples
    --------
    An external code computes the drag of a shape, given by five numbers, at an angle of attack. It
    also computes the derivatives of the drag:

    >>> import numpy
    >>> import aerosandbox as asb
    >>> def drag(shape, alpha):
    ...     return numpy.sum((shape - 0.1 * alpha) ** 2) + 0.01 * (alpha - 3) ** 2
    >>> def drag_jacobian(shape, alpha):
    ...     d_shape = 2 * (shape - 0.1 * alpha)
    ...     return d_shape, -0.1 * numpy.sum(d_shape) + 0.02 * (alpha - 3)
    >>> wrapped_drag = asb.black_box(drag, n_in=[5, 1], jacobian=drag_jacobian)
    >>> opti = asb.Opti()
    >>> shape = opti.variable(init_guess=0, shape=5)
    >>> alpha = opti.variable(init_guess=0)
    >>> opti.minimize(wrapped_drag(shape, alpha))
    >>> sol = opti.solve(verbose=False)
    >>> print(sol(shape).round(3), round(sol(alpha), 3))
    [0.3 0.3 0.3 0.3 0.3] 3.0

    A network of PyTorch, with 2 inputs and 1 output, at 100 points:

    >>> import torch
    >>> network = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    >>> surrogate = asb.black_box(network, n_in=[2], library="torch")
    >>> opti = asb.Opti()
    >>> x = opti.variable(init_guess=numpy.zeros((100, 2)), lower=-1, upper=1)
    >>> opti.minimize(numpy.sum(surrogate(x)))

    A code with 30 outputs, each of which depends on only three of its 30 inputs:

    >>> def code(x):
    ...     return x**2 + numpy.roll(x, 1) * numpy.roll(x, -1)
    >>> wrapped_code = asb.black_box(code, n_in=[30], n_out=30, sparsity="nan")
    >>> opti = asb.Opti()
    >>> x = opti.variable(init_guess=numpy.linspace(1, 2, 30))
    >>> opti.minimize(numpy.sum(wrapped_code(x)))
    >>> wrapped_code.sparsity[:3, :5]
    array([[ True,  True, False, False, False],
           [ True,  True,  True, False, False],
           [False,  True,  True,  True, False]])

    A code that takes complex numbers, with first derivatives exact to rounding by the complex step,
    and its own Hessian, so that no derivatives come from finite differences:

    >>> def code(x):
    ...     return numpy.exp(x[0]) * numpy.sin(x[1])
    >>> def code_hessian(x):
    ...     e, s, c = numpy.exp(x[0]), numpy.sin(x[1]), numpy.cos(x[1])
    ...     return numpy.array([[e * s, e * c], [e * c, -e * s]])
    >>> given = asb.black_box(code, n_in=[2], fd_method="complex", hessian=code_hessian)
    >>> opti = asb.Opti()
    >>> x = opti.variable(init_guess=[0.5, 1], lower=[0, -2], upper=[1, 2])
    >>> opti.minimize(given(x))
    >>> print(opti.solve(verbose=False)(x).round(4))
    [ 1.     -1.5708]
    """
    ### Grab the signature of the function to be wrapped - we'll need it. A network of PyTorch takes that of `forward()`.
    signature = inspect.signature(getattr(function, "forward", function))

    ### Handle default arguments.
    if n_in is None:
        n_in = len(signature.parameters)

    lengths = [1] * int(n_in) if isinstance(n_in, int | _numpy.integer) else list(n_in)

    if n_out is None:
        n_out = 1

    if library not in (None, "torch", "jax"):
        raise ValueError(f'`library` must be "torch", "jax" or None, not {library!r}.')
    starts = _numpy.cumsum([0, *lengths]).tolist()
    pattern = None  # The one given, if any
    if isinstance(sparsity, str):
        if sparsity != "nan":
            raise ValueError(f'`sparsity` must be "nan", an array or None, not {sparsity!r}.')
    elif sparsity is not None:
        pattern = _numpy.asarray(sparsity) != 0
        if pattern.shape != (n_out, starts[-1]):
            raise ValueError(
                f"`sparsity` must have the shape (n_out, total length of the inputs) = {(n_out, starts[-1])}, but has "
                f"the shape {pattern.shape}."
            )
    if library is not None and sparsity is not None:
        raise ValueError("`sparsity` is for finite differences and `jacobian`: with `library`, derivatives are exact.")
    is_complex = fd_method == "complex"
    if library is not None and (is_complex or hessian is not None):
        raise ValueError('`fd_method="complex"` and `hessian` are for functions without `library`, whose derivatives are exact.')
    if hessian is not None and jacobian is None and not is_complex:
        raise ValueError('`hessian` needs first derivatives: give `jacobian`, or use `fd_method="complex"`.')
    if library is not None:
        operation = _differentiable_operation(function, lengths, n_out, library)

        def call(inputs: list) -> Vectorizable:
            items = [(length,) if length > 1 else () for length in lengths]
            batch = np.broadcast_shapes(
                *[np.shape(x)[: np.ndim(x) - len(i)] for x, i in zip(inputs, items)]
            )
            columns = [
                np.reshape(np.broadcast_to(x, batch + i), (-1, length))
                for x, i, length in zip(inputs, items, lengths)
            ]
            return np.reshape(operation(*columns), batch + ((n_out,) if n_out > 1 else ()))

        wrapped = _with_signature(function, signature, lengths, call, is_batch=True)
        wrapped.sparsity = None  # Derivatives are exact, without a pattern
        return cast(_BlackBox, wrapped)  # A function with this attribute

    ### Compute finite-differencing options
    if fd_method == "smoothed":  # The name in the documentation of earlier versions
        fd_method = "smoothing"

    fd_options = {}

    if fd_step is not None:
        fd_options["h"] = fd_step

    if fd_step_iter is not None:
        fd_options["h_iter"] = fd_step_iter

    import casadi as cas

    # With the complex step, the second derivatives that are not exact come from central differences
    options = {"enable_fd": True, "fd_method": "central" if is_complex else fd_method, "fd_options": fd_options}
    has_jacobian = jacobian is not None or is_complex
    is_hessian_exact = hessian is not None or (is_complex and jacobian is not None)
    n = starts[-1]  # The total length of the inputs
    is_checked = set()  # Whether the symmetry of `hessian` has been checked
    # For `function` and `jacobian`: the pairs [output, input] whose complex step no check could tell yet, the outputs at
    # the last check, and the names of those for which a warning said that it could not be checked
    unchecked: dict[str, np.ndarray] = {}
    last_checks: dict[str, np.ndarray] = {}
    is_warned = set()

    def split(x: np.ndarray) -> list:
        """The arguments of the function, from all inputs in one vector, real or complex."""
        return [x[a] if b == a + 1 else x[a:b] for a, b in zip(starts, starts[1:])]

    def as_vector(g: Callable, name: str) -> Callable[[np.ndarray], np.ndarray]:
        """`function` or `jacobian` as a function of all inputs in one vector, to one vector: the outputs, or the
        derivatives [output, input] by rows."""

        def vector(x: np.ndarray) -> np.ndarray:
            try:
                y = g(*split(x))
            except Exception as error:
                if not _numpy.iscomplexobj(x):
                    raise
                raise TypeError(
                    f'With `fd_method="complex"`, `{name}` gets complex numbers, but raised {error!r} for them. Make '
                    "it accept them, or use another `fd_method`."
                ) from error
            if g is jacobian:
                y = _numpy.hstack([
                    _numpy.reshape(_numpy.asarray(d, complex), (n_out, length))
                    for d, length in zip([y] if len(lengths) == 1 else y, lengths)
                ])
            return _numpy.reshape(_numpy.asarray(y, complex), -1)

        return vector

    def by_complex_step(g: Callable, name: str, x: np.ndarray, rows: np.ndarray | None, groups: list) -> np.ndarray:
        """The derivatives [output, input] of g, as `as_vector()` gives it, at x. They are checked against central
        differences at the first call, and at the next calls for each pair of an output and an input that the checks could
        not tell yet (where the differences were not finite, or zero within their accuracy), if that output has another
        value than at the last check: one that keeps its value, such as one that doesn't depend on the input, is flat."""
        vector = as_vector(g, name)
        values = []  # The outputs at each call, whose real parts are those at x

        def recorded(z: np.ndarray) -> np.ndarray:
            values.append(vector(z))
            return values[-1]

        D = _complex_step(recorded, x, rows, groups)
        todo = unchecked.setdefault(name, _numpy.ones((len(D), n), bool))
        pending = todo if rows is None else todo & rows
        outputs = pending[:, sorted({j for group in groups for j in group.tolist()})].any(axis=1)  # Not by constants
        last = last_checks.get(name)
        if _numpy.any(outputs) and (last is None or _numpy.any(values[0].real[outputs] != last[outputs])):
            steps = _numpy.full(n, fd_step) if fd_step is not None else None
            to_check = [group for group in groups if pending[:, group].any()]
            failed, told = _check_complex_step(vector, x, D, to_check, steps, name, rows, pending)
            todo &= ~told
            last_checks[name] = values[0].real
            if failed and name not in is_warned:
                is_warned.add(name)
                warnings.warn(
                    f'With `fd_method="complex"`, the complex step of `{name}` could not be checked for the inputs '
                    f"{', '.join(names[j] for j in sorted(set(failed)))}, since central differences are not finite there (such "
                    "as outside of the domain of the code). It is checked at the next calls at which they are.",
                    stacklevel=_user_stacklevel(),
                )
        return D

    def hessians(x: np.ndarray, pattern: np.ndarray | None, groups: list, checked: np.ndarray) -> np.ndarray:
        """The Hessian [output, input, input] of each output at x, from `hessian`, or by the complex step of `jacobian`."""
        if hessian is None:
            assert jacobian is not None  # Else the Hessian is not exact, and comes from finite differences
            rows = None if pattern is None else _numpy.repeat(pattern, n, axis=0)  # Entry (i, j) depends on what i does
            return by_complex_step(jacobian, "jacobian", x, rows, groups).reshape(n_out, n, n)
        H = to_array(hessian(*split(x)), "hessian")
        if np.squeeze(H).shape != np.squeeze(np.ones((n_out, n, n))).shape:
            raise ValueError(
                f"`hessian` must return an array of shape {(n_out, n, n)}, the Hessian of each output by all inputs in "
                f"their order, but returned one of shape {H.shape}."
            )
        H = np.reshape(H, (n_out, n, n))
        if "hessian" not in is_checked:
            # Rounding in sums of n terms: n * eps of the largest entry (Higham, Accuracy and Stability, section 3.1)
            tolerance = n * _numpy.finfo(float).eps * _numpy.max(_numpy.abs(H), axis=(1, 2), keepdims=True)
            asymmetric = _numpy.argwhere(_numpy.abs(H - H.transpose(0, 2, 1)) > tolerance)
            if len(asymmetric) > 0:
                i, j, k = asymmetric[0]
                raise ValueError(
                    f"`hessian` must return symmetric matrices, but the one of output {i} has {H[i, j, k]} at {(j, k)} "
                    f"and {H[i, k, j]} at {(k, j)}. If this is the error of a solver, give the mean of H and its transpose."
                )
            is_checked.add("hessian")
        if pattern is not None:  # Output i has second derivatives only by inputs that it depends on
            allowed = pattern[:, :, None] & pattern[:, None, :]
            outside = _numpy.argwhere((H != 0) & ~allowed & checked[:, None] & checked[None, :])
            if len(outside) > 0:
                i, j, k = outside[0]
                raise ValueError(
                    f"`hessian` gave a second derivative of output {i} by inputs {names[j]} and {names[k]} of "
                    f"{H[i, j, k]}, but `sparsity` says that output {i} does not depend on both. Correct `sparsity`, or "
                    "leave it out."
                )
        return H

    def to_numpy(args) -> list[float | np.ndarray]:
        return [float(x) if x.numel() == 1 else x.toarray().flatten() for x in args]

    def to_array(x, name: str) -> np.ndarray:
        x = np.array(x)
        if x.dtype == object:  # Such as None
            raise ValueError(f"`{name}` must return numbers, but returned {x}.")
        return x.astype(float)

    names = [
        name if length == 1 else f"{name}[{i}]"
        for name, length in zip(signature.parameters, lengths)
        for i in range(length)
    ]

    def to_sparsity(block: np.ndarray) -> cas.Sparsity:
        rows, columns = _numpy.nonzero(block)
        return cas.Sparsity.triplet(*block.shape, rows.tolist(), columns.tolist())

    raised: list[Exception] = []  # The first error in a callback since `forward()` called CasADi

    def keeping(eval: Callable) -> Callable:
        """An error in a callback comes out of CasADi as a `RuntimeError`: this keeps it, for `forward()` to raise."""

        @functools.wraps(eval)
        def kept(self, args):
            try:
                return eval(self, args)
            except Exception as error:
                if not raised:
                    raised.append(error)
                raise

        return kept

    class _Jacobian(cas.Callback):
        """The derivatives of a `BlackBox`, in the form that CasADi asks for. With a pattern, they are checked against it."""

        def __init__(self, name, pattern: np.ndarray | None = None, checked: np.ndarray | None = None):
            cas.Callback.__init__(self)
            self.pattern = pattern
            self.checked = _numpy.ones(starts[-1], bool) if checked is None else checked  # The inputs to check
            # The groups of inputs for the complex step and its check. Constants are not stepped: their derivatives are not
            # taken, and the pattern has no entries for them, so their colours can be any.
            self.groups = [g[self.checked[g]] for g in _colours(pattern, n)] if is_complex else []
            self.groups = [g for g in self.groups if len(g) > 0]
            self.construct(name, {} if is_hessian_exact else options)

        def get_n_in(self):
            return len(lengths) + 1  # CasADi also gives the output of the function

        def get_n_out(self):
            return len(lengths)

        def get_sparsity_in(self, i):
            if i < len(lengths):
                return cas.Sparsity.dense(lengths[i], 1)
            return cas.Sparsity(n_out, 1)  # Not used, so it is empty

        def get_sparsity_out(self, i):
            if self.pattern is None:
                return cas.Sparsity.dense(n_out, lengths[i])
            return to_sparsity(self.pattern[:, starts[i] : starts[i + 1]])

        def has_jac_sparsity(self, oind, iind):
            return self.pattern is not None

        def get_jac_sparsity(self, oind, iind, symmetric):
            """The derivative of entry (i, j) depends on input k only if output i does."""
            assert self.pattern is not None  # CasADi asks only if there is one
            block = self.pattern[:, starts[oind] : starts[oind + 1]]
            outputs = _numpy.nonzero(block.T)[1]  # Of the entries, in CasADi's order: by columns
            if iind == len(lengths):
                return cas.Sparsity(len(outputs), 0)
            return to_sparsity(self.pattern[outputs, starts[iind] : starts[iind + 1]])

        def has_jacobian(self):
            return is_hessian_exact

        def get_jacobian(self, name, inames, onames, opts):
            _callbacks.append(_Hessian(name, self))
            return _callbacks[-1]

        @keeping
        def eval(self, args):
            if jacobian is None:  # By the complex step of the function
                x = _numpy.concatenate([a.full().reshape(-1) for a in args[:-1]])
                J = by_complex_step(function, "function", x, self.pattern, self.groups)
                return [
                    cas.project(cas.DM(J[:, a:b]), self.get_sparsity_out(i))
                    for i, (a, b) in enumerate(zip(starts, starts[1:]))
                ]
            derivatives = jacobian(*to_numpy(args[:-1]))
            if len(lengths) == 1:
                derivatives = [derivatives]
            if len(derivatives) != len(lengths):
                raise ValueError(
                    f"`jacobian` must return one array for each of the {len(lengths)} arguments "
                    f"of the function, but returned {len(derivatives)}."
                )

            results = []
            for i, (derivative, length) in enumerate(zip(derivatives, lengths)):
                derivative = to_array(derivative, "jacobian")
                if (
                    np.squeeze(derivative).shape
                    != np.squeeze(np.ones((n_out, length))).shape
                ):
                    raise ValueError(
                        f"`jacobian` must return an array of shape {(n_out, length)} for argument {i} "
                        f"of the function, but returned one of shape {derivative.shape}."
                    )
                results.append(cas.DM(np.reshape(derivative, (n_out, length))))
            if self.pattern is None:
                return results
            J = _numpy.hstack([r.full() for r in results])
            outside = _numpy.argwhere((J != 0) & ~self.pattern & self.checked)
            if len(outside) > 0:
                i, j = outside[0]
                raise ValueError(
                    f"`jacobian` gave a derivative of output {i} by input {names[j]} of {J[i, j]}, but `sparsity` says "
                    "that it is zero. Correct `sparsity`, or leave it out."
                )
            return [cas.project(r, self.get_sparsity_out(i)) for i, r in enumerate(results)]

    class _Hessian(cas.Callback):
        """The derivatives of a `_Jacobian`, from the Hessian of each output, in the form that CasADi asks for."""

        def __init__(self, name, of: "_Jacobian"):
            cas.Callback.__init__(self)
            self.of = of
            self.construct(name, {})

        def get_n_in(self):
            return 2 * len(lengths) + 1  # The inputs of the `_Jacobian`, and its outputs

        def get_n_out(self):
            return len(lengths) * (len(lengths) + 1)  # Each output of the `_Jacobian`, by each of its inputs

        def get_sparsity_in(self, i):
            if i <= len(lengths):
                return self.of.sparsity_in(i)
            return self.of.sparsity_out(i - len(lengths) - 1)

        def get_sparsity_out(self, i):
            return self.of.jac_sparsity(*divmod(i, len(lengths) + 1), False)

        @keeping
        def eval(self, args):
            x = _numpy.concatenate([a.full().reshape(-1) for a in args[: len(lengths)]])
            H = hessians(x, self.of.pattern, self.of.groups, self.of.checked)
            results = []
            for i in range(self.get_n_out()):
                a, b = divmod(i, len(lengths) + 1)
                block = _numpy.zeros(self.get_sparsity_out(i).size())  # By the entries of output a, by columns
                if b < len(lengths):
                    block[:] = H[:, starts[a] : starts[a + 1], starts[b] : starts[b + 1]].transpose(1, 0, 2).reshape(
                        -1, lengths[b]
                    )
                results.append(cas.project(cas.DM(block), self.get_sparsity_out(i)))
            return results

    class BlackBox(cas.Callback):
        def __init__(self, pattern: np.ndarray | None = None, checked: np.ndarray | None = None):
            cas.Callback.__init__(self)
            # Which outputs depend on which inputs, if not all on all. CasADi's finite differences then move the inputs
            # of each colour together. `jacobian` is checked against it for the inputs that are `checked` (all by default).
            self.pattern, self.checked = pattern, checked
            self.construct(self.__class__.__name__, {} if has_jacobian else options)

        # Number of inputs and outputs
        def get_n_in(self):
            """
            Number of inputs to the black-box function.
            """
            return len(lengths)

        def get_n_out(self):
            return 1

        def get_sparsity_in(self, i):
            return cas.Sparsity.dense(lengths[i], 1)

        def get_sparsity_out(self, i):
            return cas.Sparsity.dense(n_out, 1)

        # Evaluate numerically
        @keeping
        def eval(self, args):
            f = np.reshape(to_array(function(*to_numpy(args)), "function"), -1)
            if len(f) != n_out:
                raise ValueError(
                    f"The black-box function returned {len(f)} numbers, but `n_out` is {n_out}."
                )
            return [cas.DM(f)]

        def has_jac_sparsity(self, oind, iind):
            return self.pattern is not None

        def get_jac_sparsity(self, oind, iind, symmetric):
            assert self.pattern is not None  # CasADi asks only if there is one
            return to_sparsity(self.pattern[:, starts[iind] : starts[iind + 1]])

        def has_jacobian(self):
            return has_jacobian

        def get_jacobian(self, name, inames, onames, opts):
            _callbacks.append(_Jacobian(name, self.pattern, self.checked))
            return _callbacks[-1]

    class _WithFixedStep(cas.Callback):
        """
        A function with finite-difference derivatives, but with steps that do not grow with the seeds.

        For a directional derivative, CasADi moves the inputs by `fd_step * seeds`. The seeds are, for
        example, the `scale` of a variable. So, if the largest one is more than 1, this divides them by
        it, and multiplies the derivative by it. Smaller seeds stay: small variables need small steps.
        """

        def __init__(self, name, f: cas.Function, is_sparse: bool = False):
            cas.Callback.__init__(self)
            self.f, self.is_sparse = f, is_sparse
            _callbacks.extend([self, f])
            self.construct(name, {"enable_reverse": False})  # This uses the Jacobian

        def get_n_in(self):
            return self.f.n_in()

        def get_n_out(self):
            return self.f.n_out()

        def get_sparsity_in(self, i):
            return self.f.sparsity_in(i)

        def get_sparsity_out(self, i):
            return self.f.sparsity_out(i)

        def eval(self, args):
            return self.f.call(args)

        def has_jac_sparsity(self, oind, iind):
            return self.is_sparse

        def get_jac_sparsity(self, oind, iind, symmetric):
            return self.f.jac_sparsity(oind, iind, True)

        def has_jacobian(self):
            return True

        def get_jacobian(self, name, inames, onames, opts):
            return _WithFixedStep(name, self.f.jacobian(), self.is_sparse)

        def has_forward(self, nfwd):
            return nfwd == 1  # One at a time, as each direction has its own size

        def get_forward(self, nfwd, name, inames, onames, opts):
            forward = self.f.forward(nfwd)
            args = [
                cas.MX.sym(f"x{i}", forward.sparsity_in(i))
                for i in range(forward.n_in())
            ]
            n = self.f.n_in() + self.f.n_out()  # After these come the seeds
            size = cas.norm_inf(cas.vertcat(*[cas.densify(x) for x in args[n:]]))
            size = cas.fmax(size, 1)
            derivatives = forward.call(args[:n] + [x / size for x in args[n:]])
            return cas.Function(
                name, args, [x * size for x in derivatives], inames, onames, opts
            )

    def make(pattern: np.ndarray | None, checked: np.ndarray | None = None) -> cas.Function:
        """Return a function of CasADi for the black box, with all arguments as positional arguments."""
        box = BlackBox(pattern, checked)
        if fd_step is None:  # CasADi's default is so small that large variables need the larger steps
            _callbacks.append(box)
            return box
        return _WithFixedStep("BlackBox", box, pattern is not None)

    def refuse_tensors(*inputs):
        if _dispatch.library_of(inputs) == "dual":  # Of exact derivatives, such as `Trim`'s, which then take differences
            error = _unsolved.NoValueYet("A black box without derivatives of its own needs numbers.")
            error.black_box = f"The black box of {_name_of(function)}"
            raise error
        raise TypeError(
            "A black box takes no tensors of PyTorch or arrays of JAX, since their derivatives do not go through it. Call the "
            "function itself, or pass NumPy arrays."
        )

    forwards = {}  # Of CasADi, for the number of directions and the shapes of the inputs

    def forward(box: cas.Function, *inputs):
        """For numbers with derivatives (`_dual.Dual`): the value, and its derivatives from those of the box itself."""
        from aerosandbox.numpy._dual import Dual

        values = [x.value if isinstance(x, Dual) else _numpy.asarray(x, float) for x in inputs]
        k = next(x.tangent.shape[0] for x in inputs if isinstance(x, Dual))
        arguments = [cas.DM(v) for v in values]
        key = (k, *[a.shape for a in arguments])
        if key not in forwards:
            symbols = [cas.MX.sym(f"x{i}", *a.shape) for i, a in enumerate(arguments)]
            forwards[key] = cas.Function("black_box", symbols, [box(*symbols)]).forward(k)
        seeds = [
            cas.horzcat(*[cas.DM(_numpy.broadcast_to(x.tangent[i], _numpy.shape(v))) for i in range(k)])
            if isinstance(x, Dual) else cas.DM.zeros(a.shape[0], a.shape[1] * k)
            for x, v, a in zip(inputs, values, arguments)
        ]
        raised.clear()
        try:
            output = box(*arguments)
            derivatives = forwards[key](*arguments, output, *seeds)
        except RuntimeError:  # Of CasADi, for an error in a callback: that error, such as of the check of the complex step
            if raised:
                raise raised.pop() from None
            raise
        if jacobian is not None and (used := _JACOBIANS.get()) is not None:
            used[compare] = functools.partial(compare, values, [isinstance(x, Dual) for x in inputs])
        columns = output.shape[1]
        tangent = [np.adopt(derivatives[:, i * columns : (i + 1) * columns]) for i in range(k)]
        return Dual(np.adopt(output), _numpy.stack([_numpy.asarray(t, float) for t in tangent]))

    def compare(values: list, is_differentiated: list[bool]) -> str | None:
        """
        Compare `jacobian` with central differences of `function` at each point of `values`, the inputs of the box, by those
        that are `is_differentiated`, until they differ: for a `Trim` that failed with them. Return what differs, or None.
        """
        assert jacobian is not None  # Recorded only with it
        columns = [_numpy.reshape(_numpy.asarray(v, float), (length, -1)) for v, length in zip(values, lengths)]
        points = max(c.shape[1] for c in columns)
        X = _numpy.concatenate([_numpy.broadcast_to(c, (len(c), points)) for c in columns]).T  # [point, input]
        groups = [_numpy.array([j]) for j, d in enumerate(_numpy.repeat(is_differentiated, lengths)) if d]
        steps = _numpy.full(n, fd_step) if fd_step is not None else None
        g, J = as_vector(function, "function"), as_vector(jacobian, "jacobian")
        for x in X:
            *_, wrong = _compare_with_differences(g, x, J(x).real.reshape(n_out, n), groups, steps, None)
            if wrong is not None:
                i, group, by_jacobian, by_differences, accuracy = wrong
                at = ", ".join(f"{name} = {value:.6g}" for name, value in zip(names, x))
                output = "its output" if n_out == 1 else f"output {i}"
                return (
                    f"The black box of {_name_of(function)}: its `jacobian` gives "
                    f"{by_jacobian:.6g} for the derivative of {output} by {names[group[0]]}, where central differences give "
                    f"{by_differences:.6g} (to {accuracy:.2g}), at {at}. Correct `jacobian`: wrong derivatives can keep "
                    "`Trim` from the trim."
                )
        return None

    def make_operation(box: cas.Function) -> _Operation:
        operation = _Operation(
            "black_box",
            lambda *inputs: np.adopt(box(*map(cas.DM, inputs))),
            lambda *inputs: box(*inputs),
            refuse_tensors,
            functools.partial(forward, box) if has_jacobian else None,  # Else, the Jacobians that need it take differences
        )
        if not is_hessian_exact:
            _DIFFERENCED.add(operation)
        return operation

    wrapped_function = make(pattern)
    dense = BlackBox() if isinstance(sparsity, str) else wrapped_function  # For the derivatives at the initial guess
    operation = make_operation(wrapped_function)
    traced = {}  # The operation for each set of values of the constant inputs, with `sparsity="nan"`

    def trace(values: list, is_constant: list[bool]) -> np.ndarray:
        """Return the pattern at these values, by NaN in each input that is not a constant, and the derivatives there."""
        x = _numpy.concatenate([_numpy.reshape(_numpy.asarray(v, float), -1) for v in values])
        columns = [j for i, c in enumerate(is_constant) if not c for j in range(starts[i], starts[i + 1])]
        found = _numpy.zeros((n_out, len(x)), bool)
        if not _numpy.all(_numpy.isfinite(x[columns])):
            found[:, columns] = True
            return found
        args = [cas.DM(x[a:b]) for a, b in zip(starts, starts[1:])]
        [y] = dense.call(args)
        y = y.full().reshape(-1)
        for j in columns:
            with_nan = x.copy()
            with_nan[j] = _numpy.nan
            try:
                with warnings.catch_warnings(), _numpy.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    outputs = function(*to_numpy([cas.DM(with_nan[a:b]) for a, b in zip(starts, starts[1:])]))
                    found[:, j] = ~_numpy.isfinite(_numpy.reshape(_numpy.asarray(outputs, float), n_out))
            except Exception:  # Such as a code that refuses NaN: this input can affect anything
                found[:, j] = True
        found[~_numpy.isfinite(y)] = True
        seeds = _numpy.eye(len(x))[:, columns]
        [slopes] = dense.forward(len(columns)).call(
            [*args, cas.DM(y), *[cas.DM(seeds[a:b]) for a, b in zip(starts, starts[1:])]]
        )
        found[:, columns] |= slopes.full() != 0  # NaN, too
        found[:, ~_numpy.isin(_numpy.arange(len(x)), columns)] = False  # Nothing is differentiated by a constant
        return found

    def call(inputs: list) -> Vectorizable:
        if not isinstance(sparsity, str) or _dispatch.library_of(inputs) != "unsolved":
            return operation(*inputs)
        is_constant = [type(x) is not _unsolved.Unsolved for x in inputs]
        values = _unsolved.value_of(inputs)
        if [_numpy.size(v) for v in values] != lengths:  # A function of scalars, for each element of vectors
            return operation(*inputs)
        key = tuple(_numpy.asarray(v, float).tobytes() if c else None for v, c in zip(values, is_constant))
        if key not in traced:
            found = trace(values, is_constant)
            # The derivatives by constants are not traced, so `jacobian` is not checked there
            checked = _numpy.repeat(_numpy.logical_not(is_constant), lengths)
            traced[key] = make_operation(make(found, checked))
            wrapped.sparsity = found if wrapped.sparsity is None else wrapped.sparsity | found
        return traced[key](*inputs)

    def call_for_each(inputs: list) -> Vectorizable:
        """For a function of scalars, the elements of arrays of any shapes that broadcast together, in their shape."""
        if n_out != 1 or any(length != 1 for length in lengths):
            return call(inputs)
        batch = _numpy.broadcast_shapes(*(np.shape(x) for x in inputs))
        if 0 in batch:  # An empty batch: no calls
            return _numpy.zeros(batch)
        if len(batch) <= 1 and batch != (1,):
            return call(inputs)
        flat = [np.reshape(np.broadcast_to(x, batch), -1) for x in inputs]
        return np.reshape(call(flat), batch)

    wrapped = _with_signature(function, signature, lengths, call_for_each, n_out == 1)
    wrapped.wrapped_function = wrapped_function
    wrapped.wrapper_class = BlackBox
    wrapped.sparsity = pattern
    return cast(_BlackBox, wrapped)  # A function with these attributes


def _name_of(function: Callable) -> str:
    """How messages name a function of the user's: `name`, or a lambda by its place, as "the lambda at line 12, column 9 of
    script.py": the column of the word `lambda`, if its source is at hand, else of its body. (Lambdas share one name.)"""
    code = getattr(function, "__code__", None)
    if code is None or code.co_name != "<lambda>":
        return f"`{getattr(function, '__name__', type(function).__name__)}`"
    line = code.co_firstlineno
    column = next((c for row, _, c, _ in code.co_positions() if row == line and c), None)  # Of its body
    if column is not None:
        keyword = linecache.getline(code.co_filename, line).rfind("lambda", 0, column)
        column = keyword if keyword >= 0 else column
    where = f"line {line}" + (f", column {column + 1}" if column is not None else "")
    is_cell = "ipykernel_" in code.co_filename or code.co_filename.startswith("<ipython")  # Whose file name says nothing
    return f"the lambda at {where} of {'a notebook cell' if is_cell else os.path.basename(code.co_filename)}"


def _with_signature(function, signature, lengths, call, is_elementwise=False, is_batch=False):
    """
    Return a function with the same call signature as the original function, which checks the lengths of its arguments and
    passes them to `call()` as a list.

    If `is_elementwise`, arguments of length 1 can also be vectors. If `is_batch`, the last axis of each vector argument is
    the one with its length, and all other axes are for several points.
    """

    def wrapped_function_with_kwargs_support(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        inputs = [np.asarray(x) for x in bound.arguments.values()]

        ### Check the length of each input
        if len(inputs) != len(lengths):
            raise ValueError(
                f"The function takes {len(inputs)} argument(s), but `n_in` is for {len(lengths)}. "
                "For vectors, give the length of each argument in a list, such as `n_in=[5, 1]`."
            )
        is_scalar = all(length == 1 for length in lengths)
        for name, input, length in zip(signature.parameters, inputs, lengths):
            n_rows = (np.shape(input)[-1:] if is_batch else np.shape(input)[:1]) or (1,)
            if n_rows[0] not in (1, length) and not (
                (is_elementwise and is_scalar) or (is_batch and length == 1)
            ):
                raise ValueError(
                    f"Argument '{name}' has length {n_rows[0]}, but `n_in` gives it a length of "
                    f"{length}. Give the length of each argument in a list, such as `n_in=[5, 1]`."
                )
        return call(inputs)

    return wrapped_function_with_kwargs_support


_COMPLEX_STEP = float(_numpy.sqrt(_numpy.finfo(float).tiny))
"""
The imaginary step h of the complex step, about 1.5e-154. The derivative Im f(x + ih) / h has the error h^2 f''' / (6 f')
(Martins, Sturdza and Alonso, ACM TOMS 29(3), 2003, eq. 6), and no cancellation, so h can be tiny. It must not be so tiny
that h f' underflows. The square root of the smallest normal number is the middle of both limits: the error stays below
rounding for any function that varies on a scale above about 1e-146, and h f' stays normal for |f'| above 1.5e-154.
"""


def _colours(pattern: np.ndarray | None, n: int) -> list[np.ndarray]:
    """Groups of inputs that no output shares, by CasADi's colouring of the pattern [output, input], as its finite
    differences use. Each input alone if there is no pattern."""
    if pattern is None:
        return [_numpy.array([j]) for j in range(n)]
    import casadi as cas

    rows, columns = _numpy.nonzero(pattern)
    colouring = cas.Sparsity.triplet(*pattern.shape, rows.tolist(), columns.tolist()).uni_coloring()
    inputs, colours = map(_numpy.array, colouring.get_triplet())
    return [inputs[colours == c] for c in range(colouring.size2())]


def _complex_step(
    g: Callable[[np.ndarray], np.ndarray], x: np.ndarray, pattern: np.ndarray | None, groups: list[np.ndarray]
) -> np.ndarray:
    """The derivatives [output, input] of g at the real point x by the complex step, one call for each group of inputs."""
    D = None if groups else _numpy.zeros((len(g(x)), len(x)))  # Without groups, all inputs are constants
    for group in groups:
        z = x.astype(complex)
        z[group] += 1j * _COMPLEX_STEP
        slopes = g(z).imag / _COMPLEX_STEP
        if D is None:
            D = _numpy.zeros((len(slopes), len(x)))
        D[:, group] = slopes[:, None] if pattern is None else _numpy.where(pattern[:, group], slopes[:, None], 0)
    assert D is not None
    return D


def _check_complex_step(
    g: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    D: np.ndarray,
    groups: list[np.ndarray],
    steps: np.ndarray | None,
    name: str,
    pattern: np.ndarray | None = None,
    judged: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray]:
    """
    Raise an error if the derivatives D [output, input] of g at x, by the complex step, disagree with central differences.
    Return what could not be checked, and what was, as `_compare_with_differences()` does.
    """
    failed, told, wrong = _compare_with_differences(g, x, D, groups, steps, pattern, judged)
    if wrong is not None:
        i, group, by_complex_step, by_differences, accuracy = wrong
        error = ValueError(
            f'With `fd_method="complex"`, entry {i} of the derivatives of the outputs of `{name}` by its inputs '
            f"{group.tolist()} (all inputs in one vector) is {by_complex_step} by the complex step, but "
            f"{by_differences} by central differences, which are accurate to {accuracy}. So `{name}` "
            "drops the imaginary part of its inputs somewhere, such as with `abs()`, `numpy.real()`, `float()`, "
            "`numpy.sign()`, or a compiled library; or it varies on the scale of the steps of this check (then give "
            "`fd_step=`). Correct that, or use another `fd_method`."
        )
        _FAILED_CHECKS.error, _FAILED_CHECKS.count = error, _FAILED_CHECKS.count + 1
        raise error
    return failed, told


def _compare_with_differences(
    g: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    D: np.ndarray,
    groups: list[np.ndarray],
    steps: np.ndarray | None,
    pattern: np.ndarray | None,
    judged: np.ndarray | None = None,
) -> tuple[list[int], np.ndarray, tuple | None]:
    """
    Compare the derivatives D [output, input] of g at x, exact or said to be, with central differences, by each group of
    inputs. Return the inputs where central differences or their accuracy are not finite; the pairs [output, input] that
    this could tell, where the output depends on the input (by `pattern`, if given), and its difference is beyond its
    accuracy: not where it is zero within it, as for a derivative that is wrongly zero; and the first entry that differs,
    as (output, group, by D, by differences, accuracy), or None. Only the pairs that are `judged` can differ, if given: a
    pair told before agreed, and each check more of it would be one more chance of a false alarm, where the rounding of g
    is beyond the estimate below.

    For each group of inputs, it moves them by steps d and 2d. Central differences over these have the truncation errors T
    and 4T, so the difference of the two holds 3 T (Richardson). The fourth difference of the same five calls holds the
    noise of g, at about 8 times its size, more than central differences have. And eps |g| bounds their rounding. A
    derivative by the complex step is exact to rounding, or to its underflow, sqrt(tiny) by `_COMPLEX_STEP`, so it lies
    within the sum of these, and the check needs no tolerance of its own. One that does not was spoiled.

    The steps are those of Dennis and Schnabel (Numerical Methods for Unconstrained Optimization, 1983, section 5.6) for
    central differences, eps^(1/3) max(1, |x|), as powers of 2, so that the points are exact; or `steps`, if given.
    """
    eps = _numpy.finfo(float).eps
    if steps is None:
        steps = 2.0 ** _numpy.round(_numpy.log2(_numpy.cbrt(eps) * _numpy.maximum(1, _numpy.abs(x))))
    middle = g(x).real
    failed, told = [], _numpy.zeros((len(middle), len(x)), bool)
    for group in groups:
        d = _numpy.zeros_like(x)
        d[group] = steps[group]
        plus, minus, plus2, minus2 = [g(x + s * d).real for s in (1, -1, 2, -2)]
        central = (plus - minus) / 2
        tolerance = (
            _numpy.abs(central - (plus2 - minus2) / 4)
            + _numpy.abs(plus2 - 4 * plus + 6 * middle - 4 * minus + minus2)
            + eps * _numpy.maximum(_numpy.abs(plus), _numpy.abs(minus))
            + _COMPLEX_STEP * _numpy.sum(d)  # The smallest normal number, over the imaginary step, by the steps
        )
        if not _numpy.all(_numpy.isfinite(tolerance)):  # Such as outside of the domain of g: no check of these entries
            failed.extend(group.tolist())
        is_told = _numpy.abs(central) > tolerance  # False for NaN
        for j in group.tolist():
            told[:, j] = is_told if pattern is None else is_told & pattern[:, j]
        is_judged = True if judged is None else judged[:, group].any(axis=1)
        wrong = _numpy.flatnonzero((_numpy.abs(D @ d - central) > tolerance) & is_judged)
        if len(wrong) > 0:
            i, h = wrong[0], _numpy.max(d)
            return failed, told, (i, group, (D @ d)[i] / h, central[i] / h, tolerance[i] / h)
    return failed, told, None


def _differentiable_operation(function, lengths, n_out, library) -> _Operation:
    """
    Return a step that applies a function of PyTorch or JAX to each point: to rows [point, input] of all inputs, which it
    joins. In an optimization, it is one block, with derivatives from the library (see `aerosandbox.optimization._block`).
    """
    model = _Model(function, lengths, n_out, library)

    def compute(*inputs):
        return _Run(model, _numpy.concatenate(inputs, axis=1, dtype=float), []).Y

    def to_casadi(*inputs):
        import casadi as cas
        from aerosandbox.optimization import _block

        return _block.apply(model, [c for x in inputs for c in cas.horzsplit(x)])

    def formula(*inputs):
        item = functools.partial(model.item, function)
        return _dispatch._module(library).vectorize(item)(np.concatenate(inputs, axis=1))

    def forward(*inputs):
        """For numbers with derivatives (`_dual.Dual`), rows [point, input]: the library's derivatives at each point."""
        from aerosandbox.numpy._dual import Dual

        values = [x.value if isinstance(x, Dual) else _numpy.asarray(x, float) for x in inputs]
        k = next(x.tangent.shape[0] for x in inputs if isinstance(x, Dual))
        run = _Run(model, _numpy.concatenate(values, axis=1, dtype=float), list(range(model.n_inputs)))
        tangent = _numpy.concatenate(  # [direction, point, input]
            [x.tangent if isinstance(x, Dual) else _numpy.zeros((k, *_numpy.shape(v))) for x, v in zip(inputs, values)],
            axis=2,
        )
        return Dual(run.Y, _numpy.einsum("kpi,pio->kpo", tangent, run.J))

    return _Operation("black_box", compute, to_casadi, formula, forward)


class _Model:
    """A function of PyTorch or JAX, as a model for `aerosandbox.optimization._block`."""

    name, max_points = "black_box", None
    jax_functions: tuple  # Made by `_jax_functions()` when first needed

    def __init__(self, function, lengths: list[int], n_outputs: int, library: str):
        self.function, self.library = function, library
        self.blocks = {}  # Of `_block`, which this keeps alive as long as the problems that contain it
        self.starts = _numpy.cumsum([0, *lengths]).tolist()
        self.n_inputs, self.n_outputs = self.starts[-1], n_outputs

    def item(self, function, x):
        """Return the function of one point, for its inputs as one vector, with its outputs as one vector."""
        starts = self.starts
        args = [x[a] if b == a + 1 else x[a:b] for a, b in zip(starts, starts[1:])]
        return np.reshape(np.asarray(function(*args)), -1)

    def run(self, X: bytes, n: int, active: tuple) -> tuple:
        run = _Run(self, _numpy.frombuffer(X).reshape(self.n_inputs, n).T, list(active))
        return run, run

    def formulas(self, columns):
        raise NotImplementedError(
            f"A black box with `library={self.library!r}` has derivatives up to the third order, but no higher ones."
        )

    def tensors(self, X: bytes, n: int, active: tuple) -> tuple:
        """The outputs [point, output], and their derivatives [point, input, ..., input, output] up to the third order."""
        run = _Run(self, _numpy.frombuffer(X).reshape(self.n_inputs, n).T, list(active))
        return run.Y, *run.tensors()


class _Run:
    """Values and slopes of a `_Model` at some points, and their Hessians on demand. All in float64."""

    def __init__(self, model: _Model, X: np.ndarray, active: list):
        self.model, self.active = model, active
        if model.library == "torch":
            import torch

            function, device = model.function, None
            if isinstance(function, torch.nn.Module):
                # A network trained in float32 works in float64 here, so that the solver gets smooth values. Its weights may
                # need gradients for training, but not here.
                weights = {
                    k: v.detach().to(torch.float64) if v.is_floating_point() else v
                    for k, v in [*function.named_parameters(), *function.named_buffers()]
                }
                device = next(iter(weights.values())).device if weights else None
                function = lambda *args, network=function: torch.func.functional_call(  # noqa: E731
                    network, weights, args
                )
            self.item = functools.partial(model.item, function)
            self.x = torch.tensor(X, dtype=torch.float64, device=device)
            both = lambda x: (self.item(x),) * 2  # noqa: E731
            with torch.no_grad(), _explain_errors():
                J, Y = torch.func.vmap(torch.func.jacrev(both, has_aux=True))(self.x)
            Y, J = Y.cpu(), J.cpu()
        else:
            import jax

            self.x = X
            with jax.enable_x64(True), _explain_errors():
                J, Y = _jax_functions(model)[0](X)
        J = _numpy.asarray(J, float)[:, :, active]  # [point, output, active input]
        self.Y, self.J = _numpy.asarray(Y, float), J.transpose(0, 2, 1)
        if self.Y.shape[1:] != (model.n_outputs,):
            raise ValueError(
                f"The black-box function returned {self.Y.shape[1]} numbers, but `n_out` is {model.n_outputs}."
            )

    def __iter__(self):
        return iter((self.Y, self.J))

    def tensors(self) -> list:
        """Return the derivatives [point, active input, ..., active input, output] of order 1 to 3, by nested forward modes."""
        if self.model.library == "torch":
            import torch

            f, results = self.item, []
            with torch.no_grad():
                for _ in range(3):
                    f = torch.func.jacfwd(f)
                    results.append(torch.func.vmap(f)(self.x).cpu())
        else:
            import jax

            with jax.enable_x64(True):
                results = [_numpy.asarray(D) for D in _jax_functions(self.model)[2](self.x)]
        tensors = []
        for D in results:  # [point, output, input, ...]
            D = _numpy.asarray(D, float)
            for axis in range(2, D.ndim):
                D = _numpy.take(D, self.active, axis=axis)
            tensors.append(_numpy.moveaxis(D, 1, -1))
        return tensors

    def hessian(self, g: np.ndarray) -> np.ndarray:
        """Return the Hessian [point, active input, active input] of the sum of g * Y."""
        if self.model.library == "torch":
            import torch

            f = lambda x, g: g @ self.item(x)  # noqa: E731
            with torch.no_grad():
                H = torch.func.vmap(torch.func.jacrev(torch.func.jacrev(f)))(
                    self.x, torch.tensor(g, device=self.x.device)
                ).cpu()
        else:
            import jax

            with jax.enable_x64(True):
                H = _jax_functions(self.model)[1](self.x, g)
        return _numpy.asarray(H, float)[:, self.active][:, :, self.active]


@contextlib.contextmanager
def _explain_errors():
    """Say how a function must be written for `vmap()`, if it raises an error."""
    try:
        yield
    except Exception as error:
        error.add_note(
            "`black_box(..., library=...)` runs the function under `vmap()`, for all points at once, and differentiates "
            "it. So it must not decide with a Python `if` on its inputs (use `torch.where()` or `jax.numpy.where()`), nor "
            "call `.item()`. Call `.eval()` on a network with dropout, and wrap one with batch normalization as "
            "`lambda x: network(x[None])[0]`."
        )
        raise


def _jax_functions(model: _Model) -> tuple:
    """Return compiled functions of JAX for the values and slopes, for the Hessians, and for the derivatives up to the third
    order, of a model."""
    if hasattr(model, "jax_functions"):
        return model.jax_functions
    import jax

    item = functools.partial(model.item, model.function)
    both = jax.jit(jax.vmap(jax.jacrev(lambda x: (item(x),) * 2, has_aux=True)))
    hessian = jax.jit(jax.vmap(jax.hessian(lambda x, g: g @ item(x))))
    first = jax.jacfwd(item)
    second = jax.jacfwd(first)
    tensors = jax.jit(jax.vmap(lambda x: (first(x), second(x), jax.jacfwd(second)(x))))
    model.jax_functions = both, hessian, tensors
    return model.jax_functions


if __name__ == "__main__":
    ### Create a function that's effectively black-box (doesn't use `aerosandbox.numpy`)
    def my_func(
        a1,
        a2,
        k1=4,
        k2=5,
        k3=6,
    ):
        import math

        return math.sin(a1) * math.exp(a2) * math.cos(k1 * k2) + k3

    ### Now, start an optimization problem
    import aerosandbox as asb
    import aerosandbox.numpy as np

    opti = asb.Opti()

    # Wrap our function such that it can be used in an optimization problem.
    my_func_wrapped = black_box(function=my_func, fd_method="central")

    # Pick some variables to optimize over
    m = opti.variable(init_guess=5, lower=3, upper=8)
    n = opti.variable(init_guess=5, lower=3, upper=8)

    # Minimize the black-box function
    opti.minimize(my_func_wrapped(m, a2=3, k2=n))

    # Solve
    sol = opti.solve()

    ### Plot the function over its inputs
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    M, N = np.meshgrid(
        np.linspace(3, 8, 300),
        np.linspace(3, 8, 300),
    )
    fig, ax = plt.subplots()
    p.contour(
        M,
        N,
        np.vectorize(my_func)(M, a2=3, k2=N),
    )
    p.show_plot()
