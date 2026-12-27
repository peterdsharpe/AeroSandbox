"""Repairs of CasADi's own types, where these silently give something else than NumPy does.

They change the types themselves, since the variables of `asb.Opti`, and all that is calculated from them, have these.
So from the first import of `aerosandbox.numpy` on (NeuralFoil imports it when it first gets CasADi inputs), all CasADi
code in the same program gets the repaired results: a boolean mask, as in `x[[True, False, True]]`, selects elements
instead of indexing by 1 and 0 (casadi/casadi#4568), and `(x - c) - x` keeps the shape of `x` (casadi/casadi#4569).
"""

import functools

import casadi as _cas
import numpy as _onp

_CONDITIONS = {
    _cas.OP_LT,
    _cas.OP_LE,
    _cas.OP_EQ,
    _cas.OP_NE,
    _cas.OP_NOT,
    _cas.OP_AND,
    _cas.OP_OR,
}


def _is_condition(x: _cas.MX) -> bool:
    """Return whether this is a condition on variables, or consists of some, such as `(x > 0) * (x < 9)`."""
    return x.op() in _CONDITIONS or (
        x.n_dep() > 0 and all(_is_condition(x.dep(i)) for i in range(x.n_dep()))
    )


def _to_indices(index, shape: tuple[int, ...]):
    """Return the index, but with the indices of the elements that it selects if it is a boolean mask."""
    if isinstance(index, (int, slice)):
        return index
    if isinstance(index, tuple):  # One index for each axis
        return tuple(_to_indices(j, shape[i : i + 1]) for i, j in enumerate(index))
    if isinstance(index, _cas.MX):
        if index.numel() > 1 and _is_condition(index):
            raise TypeError(
                "A condition on variables can't select elements, since their number would change during the "
                "optimization. Use `np.where()` instead: for example, `np.sum(np.where(x > 0, x, 0))`."
            )
        return index
    if isinstance(index, list) and any(isinstance(i, (bool, _onp.bool)) for i in index):
        index = _onp.array(index)
    if getattr(getattr(index, "dtype", None), "kind", None) != "b" or index.ndim == 0:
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

    Remove this once we require a CasADi with https://github.com/casadi/casadi/pull/4568.
    """

    @functools.wraps(method)
    def repaired(x, y):
        result = method(x, y)
        if isinstance(x, _cas.MX) and isinstance(result, _cas.MX):
            if result.numel() == 1 < x.numel():
                return _cas.repmat(result, *x.shape)
        return result

    return repaired


for _type in (_cas.MX, _cas.SX, _cas.DM):
    for _name in ("__getitem__", "__setitem__"):
        setattr(_type, _name, _accept_masks(getattr(_type, _name)))

for _name in ("__add__", "__radd__", "__iadd__", "__sub__", "__rsub__", "__isub__"):
    if hasattr(_cas.MX, _name):
        setattr(_cas.MX, _name, _keep_shape(getattr(_cas.MX, _name)))

# CasADi 3.8 calculates `np.add()` and `np.subtract()` with the functions in this table instead.
_functions = getattr(_cas.casadi, "_NUMPY_UFUNC_DISPATCH", {})
for _name in _functions.keys() & {"add", "subtract"}:
    _functions[_name] = _keep_shape(_functions[_name])
