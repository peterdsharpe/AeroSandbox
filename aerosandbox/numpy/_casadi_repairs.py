"""Repairs of CasADi's own types, where these silently give something else than NumPy does.

They change the types themselves, since the variables of `asb.Opti`, and all that is calculated from them, have these.
"""

import functools

import casadi as _cas
import numpy as _onp

_CONDITIONS = {
    *(_cas.OP_LT, _cas.OP_LE, _cas.OP_EQ, _cas.OP_NE),
    *(_cas.OP_NOT, _cas.OP_AND, _cas.OP_OR),
}


def _to_indices(index, shape: tuple[int, ...]):
    """Return the index, but with the indices of the elements that it selects if it is a boolean mask."""
    if isinstance(index, (int, slice)):
        return index
    if isinstance(index, tuple):  # One index for each axis
        return tuple(_to_indices(j, shape[i : i + 1]) for i, j in enumerate(index))
    if isinstance(index, _cas.MX):
        if index.numel() > 1 and index.op() in _CONDITIONS:
            raise TypeError(
                "A condition on variables can't select elements, since their number would change during the "
                "optimization. Use `np.where()` instead: for example, `np.sum(np.where(x > 0, x, 0))`."
            )
        return index
    if isinstance(index, list) and any(isinstance(i, (bool, _onp.bool)) for i in index):
        index = _onp.array(index)
    if getattr(index, "dtype", None) != bool or index.ndim == 0:
        return index

    mask = _onp.asarray(index)
    if len(shape) == 2 and 1 in shape and mask.size == max(shape):  # A vector
        return _onp.flatnonzero(mask).tolist()
    if mask.shape == shape[:1]:  # For one axis, or for the rows of a matrix
        rows = _onp.flatnonzero(mask).tolist()
        return rows if len(shape) == 1 else (rows, slice(None))
    if mask.shape == shape:  # CasADi counts the elements of a matrix column by column.
        rows, columns = _onp.nonzero(mask)
        return (rows + columns * shape[0]).tolist()
    raise IndexError(
        f"This boolean mask has the shape {mask.shape}, but it should select from the shape {shape}."
    )


def _accept_masks(method):
    """Let `x[mask]` select as in NumPy. CasADi takes True and False for the indices 1 and 0."""

    @functools.wraps(method)
    def repaired(x, index, *value):
        return method(x, _to_indices(index, x.shape), *value)

    return repaired


def _keep_shape(method):
    """
    Let `(x + number) - x` have the shape of x. CasADi simplifies it to the number alone.

    This does not reach `np.subtract()`, which CasADi 3.8 calculates without these methods.

    Remove this once we require a CasADi with https://github.com/casadi/casadi/pull/4568.
    """

    @functools.wraps(method)
    def repaired(x, y):
        result = method(x, y)
        if isinstance(result, _cas.MX) and result.numel() == 1 < x.numel():
            return _cas.repmat(result, *x.shape)
        return result

    return repaired


for _type in (_cas.MX, _cas.SX, _cas.DM):
    for _name in ("__getitem__", "__setitem__"):
        setattr(_type, _name, _accept_masks(getattr(_type, _name)))

for _name in ("__add__", "__radd__", "__iadd__", "__sub__", "__rsub__", "__isub__"):
    if hasattr(_cas.MX, _name):
        setattr(_cas.MX, _name, _keep_shape(getattr(_cas.MX, _name)))
