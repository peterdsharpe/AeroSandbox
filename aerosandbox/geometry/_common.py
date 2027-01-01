"""The helpers of the geometry and its analyses: smooth arithmetic, checks of inputs, and the values of cross-sections."""

from typing import Any, Sequence

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy import _unsolved


def stack_attribute(xsecs: Sequence | np.ndarray, name: str) -> np.ndarray:
    """Return an attribute of all cross-sections, such as "chord", as an array with a value or a row for each."""
    shape = (3,) if name.startswith("xyz") else ()
    # (`len()`, since users can replace the list by a NumPy array, as in `np.array(wing.xsecs)[mask]`)
    if len(xsecs):
        try:  # One call, instead of one for each cross-section: the shape of the result shows whether all fit
            stacked = np.array([getattr(xsec, name) for xsec in xsecs])
            if np.shape(stacked) == (len(xsecs), *shape):
                return stacked
        except Exception:  # Such as NumPy's ValueError for values of different shapes: the check below finds which
            pass
    return _stack_attribute_one_by_one(xsecs, name)


def _stack_attribute_one_by_one(xsecs: Sequence | np.ndarray, name: str) -> np.ndarray:
    """`stack_attribute()`, with the shape of each cross-section's value checked on its own."""
    shape = (3,) if name.startswith("xyz") else ()
    values = [getattr(xsec, name) for xsec in xsecs]
    for i, value in enumerate(values):
        if (() if type(value) in (float, int) else value.shape if type(value) is np.ndarray else np.shape(value)) != shape:
            raise ValueError(
                f"`xsecs[{i}].{name}` has the shape {np.shape(value)}, but it must be {'a vector of 3 numbers' if shape else 'a number'}. "
                "For several sizes, such as a batch of angles in a `Frame`, run a function of one airplane with "
                '`torch.vmap()` or `jax.vmap()` (see the guide "Thousands of different airplanes at once"), or make '
                "an airplane for each."
            )
    # (`len()`, since users can replace the list by a NumPy array, as in `np.array(wing.xsecs)[mask]`)
    return np.array(values) if len(xsecs) else np.zeros((0, *shape))


def nonzero(x):
    """Return `x`, but 1 where it is zero, for a denominator where the numerator is zero, too."""
    return np.where(x == 0, 1, x)


def square_root(x):
    """Return the square root, but with a derivative of zero at zero, where it is infinite."""
    return np.where(x == 0, 0, nonzero(x) ** 0.5)


def share(part, total, limit):
    """
    Return `part / total`, and `limit` where `total` is zero: for sizes that all vanish, as two chords of zero, the limit
    where they are equal. (A floor such as 1e-100 added to `total` is zero in single precision, which gave 0 / 0.)
    """
    result = np.where(total == 0, limit, part / nonzero(total))
    return onp.asarray(result)[()] if np.library_of(result) is None else result  # A number for numbers


def fraction_between(x, a, b):
    """
    Return how far `x` is on the way from `a` to `b`: 0 up to `a`, and 1 from `b` on. If they are equal, it jumps.

    For the intervals between nodes, this gives linear interpolation, as `np.interp()` does: its slope by `x` (and by the
    nodes) has a kink wherever `x` passes a node, which is that of the piecewise-linear geometry that it interpolates, and
    a step where two nodes coincide, as two cross-sections at one station do. So callers in a differentiated path should
    not move `x` across nodes, or should evaluate a smooth curve of the geometry instead.
    """
    fraction = np.where(
        a == b,
        np.where(x > a, 1, 0),
        np.clip((x - a) / nonzero(b - a), 0, 1),
    )
    return _unsolved.mark(fraction, [x, a, b], "fraction_between()", is_known=True)  # The known kinks of the geometry


def _as_points(points):
    """Return points as an array of shape (..., 3), or raise an error, by the rule for vectors (`_check_vectors()`)."""
    from aerosandbox.common import _as_vector_array

    if not isinstance(points, (list, tuple)):  # (Also of CasADi, whose matrices are columns)
        points = np.asarray(points)
    return np.asarray(_as_vector_array(points, "points", rows_in_version_4=False))


def _check_kind(items: Any, argument: str, kind: type) -> None:
    """
    Refuse an object of AeroSandbox of another class in a list such as `wings=`, as a fuselage there, or one object
    instead of a list. Anything else passes (a subclass, a user's own stand-in), to work or fail where it is used.
    """
    from aerosandbox.common import AeroSandboxObject

    wanted = f"a list of `{kind.__name__}` objects"
    if isinstance(items, AeroSandboxObject):
        raise TypeError(
            f"`{argument}` takes {wanted}, but got one object, of class `{type(items).__name__}`: put it in a list, `[...]`."
        )
    if iter(items) is items:  # An iterator, such as a generator: left to its use, which iterates it once
        return
    for i, item in enumerate(items):
        if isinstance(item, AeroSandboxObject) and not isinstance(item, kind):
            name = getattr(item, "name", None)
            raise TypeError(
                f"`{argument}` takes {wanted}, but item {i}"
                + (f" ('{name}')" if isinstance(name, str) else "")
                + f" is of class `{type(item).__name__}`."
                + (" A group goes in `parts`." if type(item).__name__ == "Group" else "")
            )


def numbers_only(x: Any, what: str, batch_shape: tuple = ()) -> None:
    """
    Raise one clear error unless `x` (an object of AeroSandbox, or arrays in lists and dicts) is numbers of one
    airplane: for what can't follow an optimizer or carry derivatives, such as a cross-section cut for a rib, CAD, and
    the parts and drawings of `aerosandbox.manufacturing`. An unknown of an `Opti`, a tensor of PyTorch, an array of
    JAX (also traced) and a batch of airplanes (`batch_shape`: the batch axes that the caller found, such as those in
    front of a cross-section's `xyz_le`) each get the same error.

    Parameters
    ----------
    x : Any
        What to check.
    what : str
        What needs numbers, for the message, such as "`Wing.section_at()`".
    batch_shape : tuple
        The shape of the batch, () for one airplane.
    """
    from aerosandbox.common import _find_in

    library = _find_in(x, np.library_of)
    if library is None and not batch_shape:
        return
    found = {
        None: f"a batch of airplanes (of shape {batch_shape})",
        "unsolved": "unknowns of an `Opti`",
        "dual": "numbers with derivatives",
    }.get(library, f"arrays of {library}")
    raise TypeError(
        f"{what} needs numbers of one airplane, but got {found}. After a solve, pass the solution, such as "
        "`sol(airplane)` or `sol(wing)`; for tensors or arrays of JAX, their values (`np.get_value()`, outside "
        "`jit()` and `vmap()`); for a batch, index one airplane of the batch."
    )
