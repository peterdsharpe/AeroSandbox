import contextlib
import functools
import inspect
import warnings
from typing import Callable, Literal, Sequence

import numpy as _numpy
from numpy.typing import ArrayLike

import aerosandbox.numpy as np
from aerosandbox.numpy import _dispatch, _unsolved
from aerosandbox.numpy._unsolved import Operation as _Operation
from aerosandbox.numpy.typing import Vectorizable

_callbacks = []  # CasADi expressions do not keep their Python callbacks alive, so this does.


def black_box(
    function: Callable[..., Vectorizable],
    n_in: int | Sequence[int] | None = None,
    n_out: int = 1,
    fd_method: Literal["forward", "backward", "central", "smoothing"] = "central",
    fd_step: float | None = None,
    fd_step_iter: bool | None = None,
    jacobian: Callable | None = None,
    library: Literal["torch", "jax"] | None = None,
    sparsity: ArrayLike | Literal["nan"] | None = None,
) -> Callable[..., Vectorizable]:
    """
    Wrap an outside function, allowing it to be used in AeroSandbox / CasADi optimization
    problems.

    Inputs and outputs can be scalars, or vectors with the lengths `n_in` and `n_out`. The
    derivatives come from:

    - PyTorch or JAX, if the function is written in one of these and `library` says which: first
      and second derivatives are exact. Such as a neural network, or a function written with
      `aerosandbox.numpy` (with `library="torch"`).
    - `jacobian`, if the function has its own first derivatives (such as a CFD code with an adjoint
      solver). Second derivatives then come from finite differences of these.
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
        a vector: this calls the function for each element.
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

        `asb.Opti` also uses second derivatives by default, and those are only accurate with
        "central" and "smoothing". Use "forward" and "backward" only together with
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

        `asb.Opti` gets second derivatives from finite differences of this function, with the
        settings above. If your derivatives are noisy or slow, avoid these with
        `opti.solve(exact_hessian=False)`.

        With wrong derivatives, an optimization fails, or converges to a wrong optimum. To compare
        yours with finite differences, use `opti.solve(options={"ipopt.derivative_test":
        "first-order", "ipopt.point_perturbation_radius": 1e-3})`. (By default, this test moves
        each variable by up to 10, where your function may not work.)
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
    >>> shape = opti.variable(init_guess=0, n_vars=5)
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
    >>> x = opti.variable(init_guess=numpy.zeros((100, 2)), lower_bound=-1, upper_bound=1)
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
    """
    ### Grab the signature of the function to be wrapped - we'll need it. A network of PyTorch takes that of `forward()`.
    signature = inspect.signature(getattr(function, "forward", function))

    ### Handle default arguments.
    if n_in is None:
        n_in = len(signature.parameters)

    lengths = [1] * n_in if np.ndim(n_in) == 0 else list(n_in)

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

        return _with_signature(function, signature, lengths, call, is_batch=True)

    ### Compute finite-differencing options
    if fd_method == "smoothed":  # The name in the documentation of earlier versions
        fd_method = "smoothing"

    fd_options = {}

    if fd_step is not None:
        fd_options["h"] = fd_step

    if fd_step_iter is not None:
        fd_options["h_iter"] = fd_step_iter

    import casadi as cas

    options = {"enable_fd": True, "fd_method": fd_method, "fd_options": fd_options}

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

    class _Jacobian(cas.Callback):
        """The derivatives of a `BlackBox`, in the form that CasADi asks for. With a pattern, they are checked against it."""

        def __init__(self, name, pattern: np.ndarray | None = None, checked: np.ndarray | None = None):
            cas.Callback.__init__(self)
            self.pattern = pattern
            self.checked = _numpy.ones(starts[-1], bool) if checked is None else checked  # The inputs to check
            self.construct(name, options)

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

        def eval(self, args):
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

    class BlackBox(cas.Callback):
        def __init__(self, pattern: np.ndarray | None = None, checked: np.ndarray | None = None):
            cas.Callback.__init__(self)
            # Which outputs depend on which inputs, if not all on all. CasADi's finite differences then move the inputs
            # of each colour together. `jacobian` is checked against it for the inputs that are `checked` (all by default).
            self.pattern, self.checked = pattern, checked
            self.construct(self.__class__.__name__, options if jacobian is None else {})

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
            return jacobian is not None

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

    def refuse_tensors(*_):
        raise TypeError(
            "A black box takes no tensors of PyTorch or arrays of JAX, since their derivatives do not go through it. Call the "
            "function itself, or pass NumPy arrays."
        )

    def make_operation(box: cas.Function) -> _Operation:
        return _Operation(
            "black_box",
            lambda *inputs: np.adopt(box(*map(cas.DM, inputs))),
            lambda *inputs: box(*inputs),
            refuse_tensors,
        )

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

    wrapped = _with_signature(function, signature, lengths, call, n_out == 1)
    wrapped.wrapped_function = wrapped_function
    wrapped.wrapper_class = BlackBox
    wrapped.sparsity = pattern
    return wrapped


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

    return _Operation("black_box", compute, to_casadi, formula)


class _Model:
    """A function of PyTorch or JAX, as a model for `aerosandbox.optimization._block`."""

    name, max_points = "black_box", None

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

            g = torch.tensor(g, device=self.x.device)
            f = lambda x, g: g @ self.item(x)  # noqa: E731
            with torch.no_grad():
                H = torch.func.vmap(torch.func.jacrev(torch.func.jacrev(f)))(self.x, g).cpu()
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
    m = opti.variable(init_guess=5, lower_bound=3, upper_bound=8)
    n = opti.variable(init_guess=5, lower_bound=3, upper_bound=8)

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
