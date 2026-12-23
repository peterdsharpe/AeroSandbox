"""Logical and boolean operations for the AeroSandbox NumPy-like interface.

This module provides logical operations that work with both NumPy arrays
and CasADi symbolic arrays.
"""

import numpy as _onp
import casadi as _cas
from aerosandbox.numpy.array import _broadcast_casadi
from aerosandbox.numpy.conditionals import where
from aerosandbox.numpy.determine_type import _accepts_numpy_arguments, is_casadi_type
from aerosandbox.numpy.typing import ArrayLike, Array, Vectorizable


@_accepts_numpy_arguments(_onp.clip)
def clip(
    x: ArrayLike,
    min: Vectorizable | None = None,
    max: Vectorizable | None = None,
) -> Array:
    """Clip (limit) the values in an array.

    Given an interval, values outside the interval are clipped to the
    interval edges.

    Parameters
    ----------
    x : ArrayLike
        Array containing elements to clip.
    min : Vectorizable
        Minimum value. Elements smaller than this are replaced with ``min``.
        If None, there is no lower limit.
    max : Vectorizable
        Maximum value. Elements larger than this are replaced with ``max``.
        If None, there is no upper limit.

    Returns
    -------
    Array
        An array with elements of ``x``, but where values < ``min`` are
        replaced with ``min``, and values > ``max`` are replaced with ``max``.

    See Also
    --------
    numpy.clip : https://numpy.org/doc/stable/reference/generated/numpy.clip.html
    """
    if not is_casadi_type([x, min, max], recursive=True):
        return _onp.clip(x, min, max)

    else:
        x, *limits = _broadcast_casadi(
            x, *[limit for limit in (min, max) if limit is not None]
        )
        # Each comparison is False if `x` is NaN, so that a NaN stays a NaN.
        if min is not None:
            x = where(x < limits[0], limits[0], x)
        if max is not None:
            x = where(x > limits[-1], limits[-1], x)
        return x


@_accepts_numpy_arguments(_onp.logical_and)
def logical_and(x1: ArrayLike, x2: ArrayLike) -> Array:
    """Compute the truth value of x1 AND x2 element-wise.

    Parameters
    ----------
    x1, x2 : ArrayLike
        Input arrays. They must be broadcastable to a common shape.

    Returns
    -------
    Array
        Boolean array of the element-wise logical AND of ``x1`` and ``x2``.

    See Also
    --------
    numpy.logical_and : https://numpy.org/doc/stable/reference/generated/numpy.logical_and.html
    """
    if not is_casadi_type([x1, x2], recursive=True):
        return _onp.logical_and(x1, x2)

    else:
        return _cas.logic_and(x1, x2)


@_accepts_numpy_arguments(_onp.logical_or)
def logical_or(x1: ArrayLike, x2: ArrayLike) -> Array:
    """Compute the truth value of x1 OR x2 element-wise.

    Parameters
    ----------
    x1, x2 : ArrayLike
        Input arrays. They must be broadcastable to a common shape.

    Returns
    -------
    Array
        Boolean array of the element-wise logical OR of ``x1`` and ``x2``.

    See Also
    --------
    numpy.logical_or : https://numpy.org/doc/stable/reference/generated/numpy.logical_or.html
    """
    if not is_casadi_type([x1, x2], recursive=True):
        return _onp.logical_or(x1, x2)

    else:
        return _cas.logic_or(x1, x2)


@_accepts_numpy_arguments(_onp.logical_not)
def logical_not(x: ArrayLike) -> Array:
    """Compute the truth value of NOT x element-wise.

    Parameters
    ----------
    x : ArrayLike
        Input array.

    Returns
    -------
    Array
        Boolean array of the element-wise logical NOT of ``x``.

    See Also
    --------
    numpy.logical_not : https://numpy.org/doc/stable/reference/generated/numpy.logical_not.html
    """
    if not is_casadi_type(x, recursive=False):
        return _onp.logical_not(x)

    else:
        return _cas.logic_not(x)


@_accepts_numpy_arguments(_onp.all)
def all(a: ArrayLike) -> bool:  # TODO add axis functionality for CasADi types
    """Test whether all array elements evaluate to True.

    Parameters
    ----------
    a : ArrayLike
        Input array.

    Returns
    -------
    bool
        True if all elements evaluate to True, False otherwise.

    See Also
    --------
    numpy.all : https://numpy.org/doc/stable/reference/generated/numpy.all.html

    Notes
    -----
    The value of an ``MX`` (such as an optimization variable) is not known yet, so for
    these, this returns False. That makes checks like ``if np.any(x < 0): raise ...``
    skip them, but it also means that you can't use the result in a formula.
    """
    if not is_casadi_type(a, recursive=False):
        return _onp.all(a)

    else:
        try:
            return _cas.logic_all(a != 0)
        except NotImplementedError:
            return False


@_accepts_numpy_arguments(_onp.any)
def any(a: ArrayLike) -> bool:  # TODO add axis functionality for CasADi types
    """Test whether any array element evaluates to True.

    Parameters
    ----------
    a : ArrayLike
        Input array.

    Returns
    -------
    bool
        True if any element evaluates to True, False otherwise.

    See Also
    --------
    numpy.any : https://numpy.org/doc/stable/reference/generated/numpy.any.html

    Notes
    -----
    The value of an ``MX`` (such as an optimization variable) is not known yet, so for
    these, this returns False. That makes checks like ``if np.any(x < 0): raise ...``
    skip them, but it also means that you can't use the result in a formula.
    """
    if not is_casadi_type(a, recursive=False):
        return _onp.any(a)

    else:
        try:
            return _cas.logic_any(a != 0)
        except NotImplementedError:
            return False
