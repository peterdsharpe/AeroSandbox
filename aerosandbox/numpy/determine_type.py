"""Type detection utilities for NumPy/CasADi dual-backend support.

This module provides functions to determine whether objects are CasADi symbolic
types, enabling runtime dispatch between NumPy and CasADi backends.
"""

import functools
import inspect
import numpy as _onp
import casadi as _cas
from collections.abc import Callable
from typing import Any, TypeVar, cast

F = TypeVar("F", bound=Callable)


def is_casadi_type(object: Any, recursive: bool = True) -> bool:
    """Check whether an object is or contains a CasADi data type.

    Parameters
    ----------
    object : Any
        The object to evaluate.
    recursive : bool, optional
        If True and the object is a list, tuple, set, or dict, recursively
        iterate through every subelement. Return True if any subelement (at
        any depth) is a CasADi type. Default is True.

    Returns
    -------
    bool
        True if the object is (or contains, if ``recursive=True``) a CasADi
        data type (MX, DM, or SX). False otherwise.

    Examples
    --------
    >>> import casadi as cas
    >>> is_casadi_type(cas.MX.sym("x"))
    True
    >>> is_casadi_type([1, 2, cas.MX.sym("x")], recursive=True)
    True
    >>> is_casadi_type([1, 2, 3], recursive=True)
    False
    """
    t = type(object)

    # NumPy arrays cannot be or contain CasADi types, unless they are object arrays
    if t == _onp.ndarray and object.dtype != "O":
        return False

    # Skip certain Python types known not to be or contain CasADi types.
    for type_to_skip in (
        float,
        int,
        complex,
        bool,
        str,
        range,
        type(None),
        bytes,
        bytearray,
        memoryview,
    ):
        if t == type_to_skip:
            return False

    # If it's directly a CasADi type, we're done.
    if t == _cas.MX or t == _cas.DM or t == _cas.SX:
        return True

    # At this point, we know it's not a CasADi type, but we don't know if it *contains* a CasADi type (relevant if recursing)
    if recursive:
        if (
            issubclass(t, list)
            or issubclass(t, tuple)
            or issubclass(t, set)
            or (t == _onp.ndarray and object.dtype == "O")
        ):
            for element in object:
                if is_casadi_type(element, recursive=True):
                    return True
            return False

        if issubclass(t, dict):
            for kv in object.items():
                if is_casadi_type(kv, recursive=True):
                    return True
            return False

        return False
    else:
        return False


def _accepts_numpy_arguments(numpy_function: Callable) -> Callable[[F], F]:
    """Make a function accept every call that its NumPy counterpart accepts.

    The functions in AeroSandbox take only those arguments that also work for CasADi
    types. This decorator hands any other call, such as ``np.sum(x, keepdims=True)``,
    to NumPy, unless it contains CasADi types.

    Parameters
    ----------
    numpy_function : Callable
        The function in NumPy that the decorated function replaces.
    """

    def decorator(function: F) -> F:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except TypeError:
                if is_casadi_type([args, kwargs], recursive=True):
                    raise
                try:
                    signature.bind(*args, **kwargs)
                except TypeError:  # `function` does not have these arguments.
                    pass
                else:
                    raise
            return numpy_function(*args, **kwargs)

        return cast(F, wrapper)

    return decorator


def _casadi_axis(shape: tuple[int, int], axis: int) -> int:
    """Convert a NumPy axis number to the axis (0 or 1) of a CasADi array.

    CasADi arrays always have two dimensions, and AeroSandbox uses N x 1 arrays as
    vectors. The last axis (-1) of such a vector is therefore its axis 0.

    Parameters
    ----------
    shape : tuple[int, int]
        The shape of the CasADi array.
    axis : int
        The axis, as NumPy would number it.

    Returns
    -------
    int
        0 or 1.
    """
    if axis == -1:
        return 0 if shape[1] == 1 else 1
    elif axis == -2 and shape[1] != 1:
        return 0
    elif axis in (0, 1):
        return int(axis)
    else:
        raise ValueError(
            f"{axis=} is out of bounds for a CasADi array of shape {shape}, which has 2 dimensions at most."
        )


def is_iterable(x: Any) -> bool:
    """Check whether an object is iterable.

    Parameters
    ----------
    x : Any
        The object to evaluate.

    Returns
    -------
    bool
        True if the object is iterable (has an ``__iter__`` method),
        False otherwise.
    """
    try:
        iter(x)
        return True
    except TypeError:
        return False
