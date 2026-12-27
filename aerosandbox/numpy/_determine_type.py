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

from aerosandbox import _version5

F = TypeVar("F", bound=Callable)

_CASADI_TYPES = frozenset({_cas.MX, _cas.DM, _cas.SX})

# Types that are not CasADi types and contain none. This is a shortcut for the most common ones.
_PLAIN_TYPES = frozenset(
    {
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
        _onp.float64,
    }
)


def _is_symbolic(x: Any, recursive: bool = True) -> bool:
    """Check whether an object is or contains a CasADi data type.

    Parameters
    ----------
    x : Any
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

    """
    t = type(x)

    if t in _PLAIN_TYPES:
        return False
    if t in _CASADI_TYPES:
        return True

    ### At this point, we know it's not a CasADi type, but it may contain one.
    if not recursive:
        return False
    if t is _onp.ndarray:  # Only arrays of objects can contain CasADi types
        return x.dtype.kind == "O" and any(map(_is_symbolic, x.flat))
    if issubclass(t, list):  # Also vectors of results, as `_version5.items()` does, inline for speed
        return any(map(_is_symbolic, list.__iter__(x)))
    if issubclass(t, tuple):
        return any(map(_is_symbolic, tuple.__iter__(x)))
    if issubclass(t, set):
        return any(map(_is_symbolic, x))
    if issubclass(t, dict):
        return any(map(_is_symbolic, x.items()))
    return False


def is_symbolic(x: Any) -> bool:
    """Check whether an object is or contains a CasADi data type, also in lists, tuples, sets, and dictionaries.

    Parameters
    ----------
    x : Any
        The object to evaluate.

    Returns
    -------
    bool
        True if the object is or contains a CasADi data type (MX, DM, or SX), at any depth. False otherwise.

    Examples
    --------
    >>> import casadi as cas
    >>> is_symbolic(cas.MX.sym("x"))
    True
    >>> is_symbolic([1, 2, cas.MX.sym("x")])
    True
    >>> is_symbolic([1, 2, 3])
    False
    """
    return _is_symbolic(x)


def is_casadi_type(object: Any, recursive: bool = True) -> bool:
    """The old name of `is_symbolic()`, which is its only name in AeroSandbox 5.0."""
    _version5.warn("`np.is_casadi_type(x)` is `np.is_symbolic(x)` in AeroSandbox 5.0.")
    return _is_symbolic(object, recursive)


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
                if _is_symbolic([args, kwargs], recursive=True):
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


def _renamed_arguments(**new_names: str | None) -> Callable[[F], F]:
    """Accept the old names of arguments with a warning: in AeroSandbox 5.0, they are NumPy's.

    Parameters
    ----------
    **new_names : str | None
        The new name of each old one, or None if NumPy takes this argument only by position.
    """

    def decorator(function: F) -> F:
        name = "np.linalg." if function.__module__.endswith(".linalg") else "np."
        name += function.__name__

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if positional := [old for old in kwargs if new_names.get(old, "") is None]:
                _version5.warn(
                    f"`{name}({'=, '.join(positional)}=)`: AeroSandbox 5.0 takes these only by position, as NumPy does."
                )
            for old in [old for old in kwargs if new_names.get(old)]:
                new = new_names[old]
                _version5.warn(
                    f"`{name}({old}=)` is `{name}({new}=)` in AeroSandbox 5.0, as in NumPy."
                )
                kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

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
