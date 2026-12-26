import inspect
from typing import Callable, Literal, Sequence

import aerosandbox.numpy as np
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
) -> Callable[..., Vectorizable]:
    """
    Wrap a function as a black box, allowing it to be used in AeroSandbox / CasADi optimization
    problems.

    Inputs and outputs can be scalars, or vectors with the lengths `n_in` and `n_out`. Obtains
    gradients via finite differences, or from `jacobian`, if the function has its own (such as a CFD
    code with an adjoint solver).
    Assumes that the function's Jacobian is fully dense, always.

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
        `opti.solve(options={"ipopt.hessian_approximation": "limited-memory"})`.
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
        `opti.solve(options={"ipopt.hessian_approximation": "limited-memory"})`.

        With wrong derivatives, an optimization fails, or converges to a wrong optimum. To compare
        yours with finite differences, use `opti.solve(options={"ipopt.derivative_test":
        "first-order", "ipopt.point_perturbation_radius": 1e-3})`. (By default, this test moves
        each variable by up to 10, where your function may not work.)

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
    """
    ### Grab the signature of the function to be wrapped - we'll need it.
    signature = inspect.signature(function)

    ### Handle default arguments.
    if n_in is None:
        n_in = len(signature.parameters)

    lengths = [1] * n_in if np.ndim(n_in) == 0 else list(n_in)

    if n_out is None:
        n_out = 1

    ### Compute finite-differencing options
    if fd_method == "smoothed":  # The name in the documentation of earlier versions
        fd_method = "smoothing"

    fd_options = {}

    if fd_step is not None:
        fd_options["h"] = fd_step

    if fd_step_iter is not None:
        fd_options["h_iter"] = fd_step_iter

    # NOTE: This is the ONLY place outside of aerosandbox.numpy where CasADi is directly
    # imported. This exception is necessary because cas.Callback is a CasADi-specific
    # feature for creating custom callback functions with finite-difference gradients.
    # There is no backend-agnostic abstraction for this functionality.
    import casadi as cas

    options = {"enable_fd": True, "fd_method": fd_method, "fd_options": fd_options}

    def to_numpy(args) -> list[float | np.ndarray]:
        return [float(x) if x.numel() == 1 else x.full().flatten() for x in args]

    def to_array(x, name: str) -> np.ndarray:
        x = np.array(x)
        if x.dtype == object:  # Such as None
            raise ValueError(f"`{name}` must return numbers, but returned {x}.")
        return x.astype(float)

    class _Jacobian(cas.Callback):
        """The derivatives of a `BlackBox`, in the form that CasADi asks for."""

        def __init__(self, name):
            cas.Callback.__init__(self)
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
            return cas.Sparsity.dense(n_out, lengths[i])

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
            return results

    class BlackBox(cas.Callback):
        def __init__(self):
            cas.Callback.__init__(self)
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

        def has_jacobian(self):
            return jacobian is not None

        def get_jacobian(self, name, inames, onames, opts):
            _callbacks.append(_Jacobian(name))
            return _callbacks[-1]

    class _WithFixedStep(cas.Callback):
        """
        A function with finite-difference derivatives, but with steps that do not grow with the seeds.

        For a directional derivative, CasADi moves the inputs by `fd_step * seeds`. The seeds are, for
        example, the `scale` of a variable. So, if the largest one is more than 1, this divides them by
        it, and multiplies the derivative by it. Smaller seeds stay: small variables need small steps.
        """

        def __init__(self, name, f: cas.Function):
            cas.Callback.__init__(self)
            self.f = f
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

        def has_jacobian(self):
            return True

        def get_jacobian(self, name, inames, onames, opts):
            return _WithFixedStep(name, self.f.jacobian())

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

    # `wrapped_function` is a function with the same call signature as the original function, but with all arguments as positional arguments.
    wrapped_function = BlackBox()
    if (
        fd_step is None
    ):  # CasADi's default is so small that large variables need the larger steps
        _callbacks.append(wrapped_function)
    else:
        wrapped_function = _WithFixedStep("BlackBox", wrapped_function)

    def wrapped_function_with_kwargs_support(*args, **kwargs):
        """
        This is a function with the same call signature as the original function, allowing both positional and keyword
        arguments. Should work identically to the original function:
            - Keyword arguments should be optional, and the default values should be the same as the original function.
            - Keyword arguments should have the option of being passed as positional arguments, provided they are in the
                correct order and all required positional arguments are passed.
            - Keyword arguments should be allowed to be passed in any order.
            - Positional arguments should be required.
            - Positional arguments should have the option of being passed as keyword arguments.
        """
        inputs = []

        # Check number of positional arguments in the signature
        n_required_args = sum(
            1
            for parameter in signature.parameters.values()
            if parameter.default is parameter.empty
        )
        n_args = len(signature.parameters)
        if len(args) > n_args:
            # Note: required arguments may legally be passed as keyword arguments, so only
            # an upper-bound check applies here. (Missing required arguments are caught,
            # per-argument, in the loop below.)
            raise TypeError(
                f"Takes from {n_required_args} to {n_args} positional arguments but {len(args)} were given"
            )

        for name in kwargs:
            if name not in signature.parameters:
                raise TypeError(f"Got an unexpected keyword argument '{name}'")

        for i, (name, parameter) in enumerate(signature.parameters.items()):
            if i < len(args):
                input = args[i]
                if name in kwargs:
                    raise TypeError(
                        f"Got multiple values for argument '{name}': {input} and {kwargs[name]}"
                    )

            elif name in kwargs:
                input = kwargs[name]

            else:
                if parameter.default is parameter.empty:
                    raise TypeError(f"Missing required argument '{name}'")
                else:
                    input = parameter.default

            inputs.append(input)

        ### Check the length of each input
        if len(inputs) != len(lengths):
            raise ValueError(
                f"The function takes {len(inputs)} argument(s), but `n_in` is for {len(lengths)}. "
                "For vectors, give the length of each argument in a list, such as `n_in=[5, 1]`."
            )
        is_elementwise = n_out == 1 and all(length == 1 for length in lengths)
        for name, input, length in zip(signature.parameters, inputs, lengths):
            n_rows = (np.shape(input) or (1,))[0]
            if n_rows not in (1, length) and not is_elementwise:
                raise ValueError(
                    f"Argument '{name}' has length {n_rows}, but `n_in` gives it a length of "
                    f"{length}. Give the length of each argument in a list, such as `n_in=[5, 1]`."
                )

        return operation(*[np.asarray(x) for x in inputs])

    operation = _Operation(
        "black_box",
        lambda *inputs: np.adopt(wrapped_function(*map(cas.DM, inputs))),
        lambda *inputs: wrapped_function(*inputs),
    )

    wrapped_function_with_kwargs_support.wrapped_function = wrapped_function
    wrapped_function_with_kwargs_support.wrapper_class = BlackBox

    return wrapped_function_with_kwargs_support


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
