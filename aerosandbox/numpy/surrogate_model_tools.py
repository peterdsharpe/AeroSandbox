"""Surrogate model tools for smooth optimization.

This module provides differentiable approximations to non-smooth functions
(like max/min) that are useful for gradient-based optimization.
"""

import types
import warnings
from typing import Literal

from aerosandbox._callers import _user_stacklevel
from aerosandbox._renamed import guide_once
from aerosandbox.numpy._dispatch import is_symbolic, numpy as _np
from aerosandbox.numpy._unsolved import mark as _mark
from aerosandbox.numpy.typing import Vectorizable

# What `aerosandbox.numpy` takes from here
__all__ = ["softmax", "softmin", "softmax_scalefree", "softmin_scalefree", "softplus", "sigmoid", "swish", "blend"]


def _check_positive(value, name: str) -> None:
    """Raise an error that names the argument if its value is not positive (unknowns of an `Opti` are not checked)."""
    # A number, as most calls give, is checked without the time of the array functions
    if (value <= 0) if isinstance(value, (int, float)) else (not is_symbolic(value) and _np.any(value <= 0)):
        raise ValueError(f"The value of `{name}` must be positive.")


def softmax(
    *args: Vectorizable,
    softness: float | None = None,
    hardness: float | None = None,
    axis: int | tuple[int, ...] | None | types.EllipsisType = ...,
) -> Vectorizable:
    """Compute element-wise soft maximum of two or more arrays, or the soft maximum of one array along an axis.

    Also known as the log-sum-exp (LSE) function. Useful for optimization
    because it's differentiable and preserves convexity.

    Parameters
    ----------
    *args : Vectorizable
        Two or more values or arrays to take the softmax of. With ``axis``,
        one array.
    softness : float, optional
        Softness parameter. Lower values make the result closer to
        ``max(*args)``. Has the same units as the inputs, representing
        "an amount of discrepancy between input values that would be
        considered physically significant".
    hardness : float, optional
        Hardness parameter (inverse of softness). Higher values make the
        result closer to ``max(*args)``. Must not specify both ``softness``
        and ``hardness``.
    axis : int | tuple[int, ...] | None, optional
        If given, the axis or axes of the one array to reduce, as in
        ``np.max()``: None means all of its entries. This is one array
        operation, also for unknowns of an optimization, rather than one
        step for each entry. By default (``...``), element-wise across the
        arguments.

    Returns
    -------
    Vectorizable
        The soft maximum of the supplied values.

    Raises
    ------
    ValueError
        If both ``softness`` and ``hardness`` are specified, or if fewer
        than 2 arguments are provided (without ``axis``), or more than 1
        (with it).

    Examples
    --------
    >>> import aerosandbox.numpy as np
    >>> float(np.softmax(1.0, 2.0, 3.0, softness=0.1))  # Elementwise
    3.000004540096028
    >>> np.softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]), softness=0.1, axis=1)
    array([3.00000454, 0.10986123])

    References
    ----------
    .. [1] John D. Cook, "Soft Maximum"
           https://www.johndcook.com/soft_maximum.pdf
    """
    ### Set defaults for hardness/softness
    n_specified_arguments = (hardness is not None) + (softness is not None)
    if n_specified_arguments == 2:
        raise ValueError("You must provide exactly one of `hardness` or `softness`.")

    if hardness is not None:
        _check_positive(hardness, "hardness")
        softness = 1 / hardness
    elif softness is not None:
        _check_positive(softness, "softness")
    else:
        softness = 1

    if axis is not ...:
        if len(args) != 1:
            raise ValueError("With `axis`, call softmax with one array.")
        x = args[0]
        if isinstance(x, (list, tuple)):  # As np.max() takes them
            x = _np.asarray(x)
        x = x / softness
        largest = _np.max(x, axis=axis, keepdims=True)
        out = largest + _np.log(
            _np.sum(
                _np.exp(_np.fmax(x - largest, -500)), axis=axis, keepdims=True
            )
        )
        return _mark(_np.squeeze(out, axis=axis) * softness, args, "np.softmax")

    if len(args) <= 1:
        raise ValueError(
            "You must call softmax with the value of two or more arrays that you'd like to take the "
            "element-wise softmax of."
        )

    ### Scale the args by softness
    args = tuple(arg / softness for arg in args)

    ### Find the element-wise max of the arrays, NaN if one is. Where it is infinite, so is the result: `fmax()` takes the
    ### NaN of inf - inf for -500, and the sum stays at least 1 where the max is finite.
    max = args[0]
    for arg in args[1:]:
        max = _np.maximum(max, arg)

    out = max + _np.log(
        sum([_np.exp(_np.fmax(array - max, -500)) for array in args])
    )
    out = out * softness
    return _mark(out, args, "np.softmax")


def softmin(
    *args: Vectorizable,
    softness: float | None = None,
    hardness: float | None = None,
    axis: int | tuple[int, ...] | None | types.EllipsisType = ...,
) -> Vectorizable:
    """Compute element-wise soft minimum of two or more arrays, or the soft minimum of one array along an axis.

    Related to the log-sum-exp function. Useful for optimization because
    it's differentiable and preserves convexity.

    Parameters
    ----------
    *args : Vectorizable
        Two or more values or arrays to take the softmin of. With ``axis``,
        one array.
    softness : float, optional
        Softness parameter. Lower values make the result closer to
        ``min(*args)``. Has the same units as the inputs.
    hardness : float, optional
        Hardness parameter (inverse of softness). Higher values make the
        result closer to ``min(*args)``. Must not specify both ``softness``
        and ``hardness``.
    axis : int | tuple[int, ...] | None, optional
        If given, the axis or axes of the one array to reduce, as in
        ``np.min()``: None means all of its entries. By default (``...``),
        element-wise across the arguments.

    Returns
    -------
    Vectorizable
        The soft minimum of the supplied values.

    Examples
    --------
    >>> import aerosandbox.numpy as np
    >>> float(np.softmin(np.array([1.0, 2.0, 3.0]), softness=0.1, axis=0))
    0.9999954599039724

    See Also
    --------
    softmax : The corresponding soft maximum function.

    References
    ----------
    .. [1] John D. Cook, "Soft Maximum"
           https://www.johndcook.com/soft_maximum.pdf
    """
    return -softmax(
        *[
            -(_np.asarray(arg) if isinstance(arg, (list, tuple)) else arg)
            for arg in args
        ],
        softness=softness,
        hardness=hardness,
        axis=axis,
    )


def softmax_scalefree(
    *args: Vectorizable,
    relative_softness: float | None = None,
    relative_hardness: float | None = None,
) -> Vectorizable:
    """Compute scale-free soft maximum of two or more arrays.

    Like ``softmax``, but the softness is automatically scaled based on
    the norm of the input arguments (element by element), making it
    scale-invariant.

    Parameters
    ----------
    *args : Vectorizable
        Two or more values or arrays to take the softmax of.
    relative_softness : float, optional
        Softness relative to the norm of inputs. Default is 0.01.
    relative_hardness : float, optional
        Hardness relative to the norm of inputs (inverse of relative_softness).

    Returns
    -------
    Vectorizable
        The scale-free soft maximum of the supplied values.

    See Also
    --------
    softmax : Fixed-scale soft maximum.
    """
    n_specified_arguments = (relative_hardness is not None) + (
        relative_softness is not None
    )
    if n_specified_arguments == 0:
        relative_softness = 0.01
    elif n_specified_arguments == 2:
        raise ValueError(
            "You must provide exactly one of `relative_softness` or `relative_hardness."
        )

    if relative_hardness is not None:
        _check_positive(relative_hardness, "relative_hardness")
        relative_softness = 1 / relative_hardness
    else:
        _check_positive(relative_softness, "relative_softness")

    # The tiny constant keeps the softness positive, and its gradient finite, if all args are 0.
    norm = (sum([_np.asarray(arg) ** 2 for arg in args]) + 1e-30) ** 0.5

    return softmax(*args, softness=relative_softness * norm)


def softmin_scalefree(
    *args: Vectorizable,
    relative_softness: float | None = None,
    relative_hardness: float | None = None,
) -> Vectorizable:
    """Compute scale-free soft minimum of two or more arrays.

    Like ``softmin``, but the softness is automatically scaled based on
    the norm of the input arguments (element by element), making it
    scale-invariant.

    Parameters
    ----------
    *args : Vectorizable
        Two or more values or arrays to take the softmin of.
    relative_softness : float, optional
        Softness relative to the norm of inputs. Default is 0.01.
    relative_hardness : float, optional
        Hardness relative to the norm of inputs (inverse of relative_softness).

    Returns
    -------
    Vectorizable
        The scale-free soft minimum of the supplied values.

    See Also
    --------
    softmin : Fixed-scale soft minimum.
    softmax_scalefree : The corresponding soft maximum function.
    """
    return -softmax_scalefree(
        *[-(_np.asarray(arg) if isinstance(arg, (list, tuple)) else arg) for arg in args],
        relative_softness=relative_softness,
        relative_hardness=relative_hardness,
    )


def _sharpness(
    owner: str, softness: float | None, hardness: float | None, beta: float | None
) -> tuple[float | None, float | None]:
    """Return the `softness` and `hardness` of a smooth function that also took `beta`, the old name of `hardness`, with
    a `DeprecationWarning` for it; raise an error for both, or for one that is not positive."""
    if beta is not None:
        warnings.warn(
            f"np.{owner}(): the argument `beta` is now `hardness`, by name, as in `np.softmax()`; or give its inverse, "
            f"`softness`, in the units of `x`. The old name works until version 6.{guide_once()}",
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        if hardness is not None:
            raise ValueError(f"np.{owner}(): give `hardness`, not both `hardness` and `beta`, its old name.")
        _check_positive(beta, "beta")
        hardness = beta
    if hardness is not None:
        if softness is not None:
            raise ValueError("You must provide exactly one of `hardness` or `softness`.")
        _check_positive(hardness, "hardness")
    elif softness is not None:
        _check_positive(softness, "softness")
    return softness, hardness


def softplus(
    x: Vectorizable,
    beta: float | None = None,
    threshold: float | None = None,
    *,
    softness: float | None = None,
    hardness: float | None = None,
):
    """Compute the softplus function element-wise.

    A smooth approximation of ``max(x, 0)``, the ReLU function:

        softplus(x) = softness * log(1 + exp(x / softness))

    It is above ``max(x, 0)`` everywhere, by at most ``softness * log(2)``, at ``x = 0``. Often used as an activation
    function in neural networks.

    Parameters
    ----------
    x : Vectorizable
        The input value(s).
    beta : float, optional
        Deprecated: the old name of ``hardness``. It works, with a `DeprecationWarning`, until version 6.
    threshold : float, optional
        Deprecated: has no effect, since the result never overflows. It
        works, with a `DeprecationWarning`, until version 6.
    softness : float, optional
        Softness parameter, in the units of ``x``. Lower values make the result closer to ``max(x, 0)``. Default is 1.
        By name only.
    hardness : float, optional
        Hardness parameter (inverse of softness). Higher values make the result closer to ``max(x, 0)``. Must not
        specify both ``softness`` and ``hardness``. By name only.

    Returns
    -------
    float | ndarray
        The softplus function applied element-wise to ``x``.
    """
    if threshold is not None:
        warnings.warn(
            "np.softplus(): the argument `threshold` has no effect, since the result never overflows: leave it out. It "
            "works until version 6.",
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
    if beta is not None or softness is not None:  # (The common calls, with `hardness` or neither, take less)
        softness, hardness = _sharpness("softplus", softness, hardness, beta)
        if softness is not None:
            return softness * _np.logaddexp(0, x / softness)
    elif hardness is not None:
        _check_positive(hardness, "hardness")
    if hardness is None:
        return _np.logaddexp(0, x)
    return 1 / hardness * _np.logaddexp(0, hardness * x)


def sigmoid(
    x,
    sigmoid_type: Literal["tanh", "logistic", "arctan", "polynomial"] = "tanh",
    normalization_range: tuple[float | int, float | int] = (0, 1),
):
    """Compute a sigmoid function.

    From Wikipedia (https://en.wikipedia.org/wiki/Sigmoid_function): "A sigmoid
    function is a mathematical function having a characteristic "S"-shaped curve
    or sigmoid curve."

    Parameters
    ----------
    x
        The input value(s).
    sigmoid_type : {"tanh", "arctan", "polynomial"}, optional
        Type of sigmoid function to use. Can be one of:

        - "tanh": ``tanh(x)``, which is ``1 / (1 + exp(-2x))`` with N = (0, 1): the logistic function of ``2x``
        - "arctan"
        - "polynomial"

        "logistic" is a deprecated name of "tanh", the same curve, ``1 / (1 + exp(-2x))``, not the logistic function
        ``1 / (1 + exp(-x))``. It works, with a `DeprecationWarning`, until version 6.
    normalization_range : tuple[float | int, float | int], optional
        Range in which to normalize the sigmoid, shorthanded here in the
        documentation as "N". This parameter is given as a two-element tuple
        (min, max).

        After normalization:

            sigmoid(-Inf) == normalization_range[0]
            sigmoid(Inf) == normalization_range[1]

        In the special case of N = (0, 1):

            sigmoid(-Inf) == 0
            sigmoid(Inf) == 1
            sigmoid(0) == 0.5
            d(sigmoid)/dx at x=0 == 0.5

        In the special case of N = (-1, 1):

            sigmoid(-Inf) == -1
            sigmoid(Inf) == 1
            sigmoid(0) == 0
            d(sigmoid)/dx at x=0 == 1

    Returns
    -------
    Vectorizable
        The value of the sigmoid.
    """
    if sigmoid_type == "logistic":
        warnings.warn(
            'np.sigmoid(): `sigmoid_type="logistic"` is now "tanh", the same curve, 1 / (1 + exp(-2x)) from 0 to 1, '
            "which is not the logistic function 1 / (1 + exp(-x)). The old name works until version 6." + guide_once(),
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        sigmoid_type = "tanh"

    ### Sigmoid equations given here under the (-1, 1) normalization:
    if sigmoid_type == "tanh":
        s = _np.tanh(x)
    elif sigmoid_type == "arctan":
        s = 2 / _np.pi * _np.arctan(_np.pi / 2 * x)
    elif sigmoid_type == "polynomial":
        s = x / (1 + x**2) ** 0.5
    else:
        raise ValueError(
            f"{sigmoid_type=!r} is not a valid option. "
            f"Valid options are: 'tanh', 'arctan', 'polynomial'."
        )

    ### Normalize
    min = normalization_range[0]
    max = normalization_range[1]
    s_normalized = s * (max - min) / 2 + (max + min) / 2

    return s_normalized


def swish(
    x: float | _np.ndarray,
    beta: float | None = None,
    *,
    softness: float | None = None,
    hardness: float | None = None,
):
    """Compute the swish function element-wise.

    A smooth approximation of the ReLU function, applied element-wise to an
    array ``x``:

        Swish(x) = x / (1 + exp(-x / softness)) = x * (0.5 + 0.5 * tanh(x / (2 * softness)))

    Often used as an activation function in neural networks.

    Parameters
    ----------
    x : float | ndarray
        The input value(s).
    beta : float, optional
        Deprecated: the old name of ``hardness``. It works, with a `DeprecationWarning`, until version 6.
    softness : float, optional
        Softness parameter, in the units of ``x``. Lower values make the result closer to ``max(x, 0)``. Default is 1.
        By name only.
    hardness : float, optional
        Hardness parameter (inverse of softness). Higher values make the result closer to ``max(x, 0)``. Must not
        specify both ``softness`` and ``hardness``. By name only.

    Returns
    -------
    float | ndarray
        The value of the swish function.
    """
    softness, hardness = _sharpness("swish", softness, hardness, beta)
    scaled = x / softness if softness is not None else hardness * x if hardness is not None else x
    # The form with exp() overflows for large negative inputs, which breaks the gradient.
    return x * (0.5 + 0.5 * _np.tanh(scaled / 2))


def blend(
    switch: Vectorizable,
    value_switch_high: Vectorizable,
    value_switch_low: Vectorizable,
) -> Vectorizable:
    """Smoothly blend between two values on the basis of some switch function.

    This function is similar in usage to numpy.where (documented here:
    https://numpy.org/doc/stable/reference/generated/numpy.where.html), except
    that instead of using a boolean to switch between the two values, a float is
    used to smoothly transition between the two in a differentiable manner.

    Before using this function, be sure to understand the difference between
    this and softmax(), and choose the correct one.

    Parameters
    ----------
    switch : Vectorizable
        A value that acts as a "switch" between the two values.

        - If switch is -Inf, value_switch_low is returned.
        - If switch is Inf, value_switch_high is returned.
        - If switch is 0, the mean of value_switch_low and value_switch_high is
          returned.
        - If switch is 1, the return value is roughly
          (0.88 * value_switch_high + 0.12 * value_switch_low).
        - If switch is -1, the return value is roughly
          (0.88 * value_switch_low + 0.12 * value_switch_high).
    value_switch_high
        Value to be returned when switch is high. Can be a float or an array.
    value_switch_low
        Value to be returned when switch is low. Can be a float or an array.

    Returns
    -------
    Vectorizable
        A value that is a blend between value_switch_low and value_switch_high, with
        the weighting dependent on the value of the 'switch' parameter.

    Notes
    -----
    Where the weight is exactly 1 or 0, the result is the one value, also if the
    other one is infinite or NaN. In an `Opti`, its derivatives are finite there too.
    In PyTorch and JAX, reverse mode still gives NaN where the value with weight 0
    has an infinite slope: that is how these differentiate `where()`.
    """

    def blend_function(x):
        return sigmoid(x, normalization_range=(0, 1))

    weight_to_value_switch_high = blend_function(switch)

    # At a weight of exactly 1 or 0, the other value has a weight of zero, and a zero times anything is 0: so an infinite
    # or NaN value there is replaced by 0 before the product. This drops that value's term of the slope by the switch,
    # which is exactly 0 from a switch of about 19 on; from 18.5 to 19, the weight is already 1 and the sigmoid's slope
    # 2.2e-16, a negligible slip. Other weights give the same numbers as before.
    w = weight_to_value_switch_high
    value_switch_high = _np.where(w == 0, 0.0, value_switch_high)
    value_switch_low = _np.where(w == 1, 0.0, value_switch_low)

    blend_value = value_switch_high * weight_to_value_switch_high + value_switch_low * (
        1 - weight_to_value_switch_high
    )

    return blend_value
