"""Functions on arrays that NumPy lacks, or that take one more argument than NumPy's."""

from typing import Any, Literal, overload

from aerosandbox.numpy._dispatch import adopt, numpy as _onp
from aerosandbox.numpy.typing import Array, ArrayLike, Scalar, Vectorizable
from aerosandbox._renamed import old_keywords, renamed_arguments

# What `aerosandbox.numpy` takes from here
__all__ = ["length", "is_iterable", "assert_equal_shape", "centered_mod", "dot", "sort", "inner", "outer", "cross"]

_NEXT, _LAST = _onp.array([1, 2, 0]), _onp.array([2, 0, 1])  # For `cross()`: the next and the last component of each


def length(a: ArrayLike | Scalar) -> int:
    """Return the number of elements of an array or a list along its first axis, or 1 for a number."""
    try:
        return len(adopt(a))
    except TypeError:
        return 1


def is_iterable(x: Any) -> bool:
    """Return whether one can loop over an object."""
    try:
        iter(x)
        return True
    except TypeError:
        return False


def assert_equal_shape(
    arrays: list[Array] | dict[str, Array],
) -> None:
    """Assert that all of the given arrays have the same shape.

    Parameters
    ----------
    arrays : list of Array, or dict of str to Array
        The arrays to be evaluated. Can be provided as:

        - A list, in which case a generic ValueError is thrown on mismatch.
        - A dictionary with name:array pairs, in which case the names are
          included in the error message.

    Raises
    ------
    ValueError
        If the arrays do not all have the same shape.
    """
    if isinstance(arrays, dict):
        names: list[str] | None = list(arrays.keys())
        arrays_list: list[Array] = list(arrays.values())
    else:
        names = None
        arrays_list = arrays

    def get_shape(arr: Array) -> tuple[int, ...]:
        try:
            return arr.shape
        except AttributeError:  # If it's a float/int
            return ()

    shape = get_shape(arrays_list[0])

    for arr in arrays_list[1:]:
        if not get_shape(arr) == shape:
            if names is None:
                raise ValueError("The given arrays do not have the same shape!")
            else:
                namelist = ", ".join(names)
                raise ValueError(
                    f"The given arrays {namelist} do not have the same shape!"
                )


def centered_mod(x1: Vectorizable, x2: Vectorizable) -> Array:
    """Return element-wise remainder of division, centered on zero.

    Unlike ``mod``, this returns values in the range ``(-x2/2, x2/2]`` instead
    of ``[0, x2)``. The sign of ``x2`` has no effect.

    Parameters
    ----------
    x1 : Vectorizable
        Dividend array.
    x2 : Vectorizable
        Divisor array.

    Returns
    -------
    Array
        The element-wise remainder, centered around zero.

    See Also
    --------
    mod : Standard modulo operation.
    """
    x2 = _onp.abs(x2)
    result = _onp.mod(x1, x2)
    return _onp.where(result > x2 / 2, result - x2, result)


def dot(a: ArrayLike, b: ArrayLike, *, manual: bool = False, **kwargs: Any) -> Array:
    """
    Return `numpy.dot(a, b)`.

    With `manual=True`, `a` and `b` are lists of components, such as [x, y, z], and each component can be an array.
    """
    if manual:
        return sum([ai * bi for ai, bi in zip(a, b)])
    return _onp.dot(a, b, **kwargs)


def sort(a, axis: int | None = -1, kind=None, order=None, *, stable=None, descending: bool = False) -> Array:
    """Return `numpy.sort(a)`, or with `descending=True`, from the largest element to the smallest, as in the array API."""
    options = {k: v for k, v in dict(kind=kind, order=order, stable=stable).items() if v is not None}
    result = _onp.sort(a, axis, **options)
    return _onp.flip(result, axis=-1 if axis is None else axis) if descending else result


@old_keywords(x="a", y="b")  # The names of version 4
@renamed_arguments  # `manual` by position, as in version 4, raises an error that names it
def inner(a, b, *, manual: bool = False) -> Array:
    """Return `numpy.inner(a, b)`. See `dot()` for `manual=True`. Before version 5, `a` and `b` were `x` and `y`."""
    return dot(a, b, manual=True) if manual else _onp.inner(a, b)


@overload
def outer(a, b, *, manual: Literal[False] = False, **kwargs) -> Array: ...


@overload
def outer(a, b, *, manual: Literal[True], **kwargs) -> list[list[Array]]: ...


@old_keywords(x="a", y="b")  # The names of version 4
@renamed_arguments  # `manual` by position, as in version 4, raises an error that names it
def outer(a, b, *, manual: bool = False, **kwargs) -> Array | list[list[Array]]:
    """
    Return `numpy.outer(a, b)`. With `manual=True`, return a list of lists, whose entries can be arrays. Before version
    5, `a` and `b` were `x` and `y`.
    """
    if manual:
        return [[ai * bi for bi in b] for ai in a]
    return _onp.outer(a, b, **kwargs)


@overload
def cross(a, b, *axes, manual: Literal[False] = False, **kwargs) -> Array: ...


@overload
def cross(
    a, b, *axes, manual: Literal[True], **kwargs
) -> tuple[Array, Array, Array]: ...


def cross(
    a, b, *axes, manual: bool = False, **kwargs
) -> Array | tuple[Array, Array, Array]:
    """
    Return `numpy.cross(a, b, *axes, **kwargs)`.

    With `manual=True`, `a` and `b` are lists of three components, and so is the result. Each component can be an array.
    """
    if manual:
        cross_x = a[1] * b[2] - a[2] * b[1]
        cross_y = a[2] * b[0] - a[0] * b[2]
        cross_z = a[0] * b[1] - a[1] * b[0]
        return cross_x, cross_y, cross_z
    if (
        not axes
        and not kwargs
        and type(a) is type(b) is _onp.ndarray
        and a.dtype == b.dtype == float
        and a.ndim >= 1
        and b.ndim >= 1
        and a.shape[-1] == b.shape[-1] == 3
    ):  # The products and differences of `manual=True`, of all components at once: faster than NumPy's, 2 to 4 times for many
        return a[..., _NEXT] * b[..., _LAST] - a[..., _LAST] * b[..., _NEXT]
    return _onp.cross(a, b, *axes, **kwargs)
