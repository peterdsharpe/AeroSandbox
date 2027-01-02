"""Core base classes for AeroSandbox.

This module defines the fundamental abstract base classes that all AeroSandbox
objects inherit from, including `AeroSandboxObject`, `ExplicitAnalysis`, and
`ImplicitAnalysis`. It also provides utility functions for saving and loading
these objects.
"""

from aerosandbox._files import _path, _to_write
import aerosandbox.numpy as np
from aerosandbox import _renamed
from aerosandbox._callers import _between_user_and_aerosandbox, _is_own_module, _user_stacklevel
from aerosandbox.numpy._dispatch import _has_no_values, call_later, decides_by_values, hold, read_batch, untraced
from aerosandbox.numpy.typing import PointLike, Vectorizable
from aerosandbox.optimization.opti import Opti, OptiSol, _get_opti
from abc import abstractmethod, ABC
from collections.abc import Generator, Sequence
import contextlib
import contextvars
import copy
import functools
import inspect
import numpy as _numpy
import operator
from typing import Any, Callable, Generic, Iterable, Iterator, NamedTuple, Self, TypeVar, overload
from os import PathLike
from pathlib import Path
import platform
import re
import sys
import warnings
import weakref

_T = TypeVar("_T")
_AsbT = TypeVar("_AsbT", bound="AeroSandboxObject")


def _float_results(results: dict[str, Any]) -> dict[str, Any]:
    """Convert the scalars in a dictionary of results, and in its lists, to floats (`np.float64`), which take no index."""

    def convert(x):
        if isinstance(x, np.ndarray):  # Its own `ndim`: results have hundreds of keys, and this runs for each
            return np.float64(x) if x.ndim == 0 else x
        if isinstance(x, float):
            return np.float64(x)
        if isinstance(x, (list, tuple)):
            return type(x)(convert(i) for i in x)
        return x

    return {k: convert(v) for k, v in results.items()}


# Keys of the results of analyses in earlier versions, and what to write instead
_RENAMED_RESULTS = {
    "wing_aero": "'wing_aero_components', a list with the results of each wing",
    "CDi": "'CD_induced'",
    "Xnp": "'x_np'",
}

# The pitching moment of an airfoil is "CM", and that of an airplane "Cm": the key of one asked of the other, and the hint
_SIBLING_KEYS = {
    "CM": ("Cm", "the pitching moment of an airplane is 'Cm' ('CM' is that of an airfoil, and 'Cl' is the rolling moment)"),
    "Cm": ("CM", "the pitching moment of an airfoil is 'CM' ('Cm' is that of an airplane)"),
}


class _Results(dict):
    """
    The results of an analysis. A key of an earlier version raises a `KeyError` that names the new one, also in `key in
    results` and `results.get(key)`, so that code written for 4.x can't take another branch without notice.
    """

    _old_keys: dict[str, str] = _RENAMED_RESULTS  # Keys of earlier versions, and what to write instead
    _guide = " See the guide 'Results of the analyses'."  # Where the keys are listed

    def _is_renamed(self, key) -> bool:
        return not dict.__contains__(self, key) and (
            key in self._old_keys
            or dict.__contains__(self, _renamed.RENAMED.get(key))
        )

    def __contains__(self, key) -> bool:
        if self._is_renamed(key):
            self[key]  # The error that names the new key
        return dict.__contains__(self, key)

    def get(self, key, default=None):
        if self._is_renamed(key):
            return self[key]  # The error that names the new key
        return super().get(key, default)

    def __missing__(self, key):
        if key in self._old_keys:
            raise _renamed.with_guide(
                KeyError(f"{key!r} is now {self._old_keys[key]}.{self._guide}")
            )
        if _renamed.RENAMED.get(key) in self:
            raise _renamed.with_guide(
                KeyError(_renamed.message("results", key, _renamed.RENAMED[key], "key"))
            )
        sibling = _SIBLING_KEYS.get(key)
        if sibling is not None and dict.__contains__(self, sibling[0]):
            raise KeyError(f"{key!r}: {sibling[1]}.")
        raise KeyError(key)


def _inputs_left_out(*inputs: str) -> dict[str, str]:
    """
    For the `_old_keys` of the results of a function that returned all of its local variables before version 5: its
    inputs, which raise a `KeyError` that says to use the value given.
    """
    return dict.fromkeys(inputs, "left out, as it is an input: use the value that you gave")


def _map_tensors(f: Callable, x):
    """Return a copy of a data structure where `f` was applied to the arrays of PyTorch and JAX."""
    return _map_arrays(f, x, ("torch", "jax"))


def _map_arrays(f: Callable, x, libraries: tuple):
    """Return a copy of a data structure where `f` was applied to the arrays of these libraries."""
    if isinstance(x, AeroSandboxObject):
        result = copy.copy(x)
        result.__dict__ = _map_arrays(f, x.__dict__, libraries)
        return result
    if isinstance(x, (list, tuple)):
        items = [_map_arrays(f, i, libraries) for i in x]
        return type(x)(*items) if hasattr(x, "_fields") else type(x)(items)
    if isinstance(x, dict):
        return {k: _map_arrays(f, v, libraries) for k, v in x.items()}
    return f(x) if np.library_of(x) in libraries else x


def _get_numbers(x):
    """
    Return a copy of a data structure with numbers, in double precision, in place of the arrays of PyTorch and JAX, and of
    numbers with derivatives (see `aerosandbox.numpy._dual`).

    Solvers work with these. Then, only the last step, which gives derivatives to the solution, uses the arrays.
    """

    def get_number(x):
        if np.library_of(x) == "torch" and np.is_symbolic(x):
            raise NotImplementedError(
                "This needs the numbers of its inputs, which a batch of `torch.vmap()` does not give here. Use a loop, or "
                "`torch.stack([f(x) for x in xs])`."
            )
        value = np.get_value(x)
        return value.astype(float if value.dtype.kind == "f" else value.dtype)[()]

    return _map_arrays(get_number, x, ("torch", "jax", "dual"))


def _solve_with_numbers(x, solve: Callable):
    """
    Return `solve(_get_numbers(x))`. Under `torch.compile()`, the solve runs as it is, not traced (`_dispatch.untraced()`): it
    needs no graph, and PyTorch 2.16 would trace its steps of NumPy again for each new shape, as NeuralFoil's for each
    number of points, and raises errors of its own there.
    """
    return untraced(lambda: solve(_get_numbers(x)))


def _solve_later(x, solve: Callable, shapes: tuple) -> tuple:
    """
    Return `solve(_get_numbers(x))`, arrays of these shapes, for a data structure `x` with arrays that `jax.jit()` or
    `jax.vmap()` traces now, with tensors in a batch of `torch.vmap()`, or with unknowns of an outer problem, such as of
    `np.gradient_of()` or of another `Opti` (unsolved arrays): JAX calls `solve` with the numbers when the traced function
    runs, PyTorch with those of each case of the batch, one after the other, and an `Opti` wherever it evaluates them, as
    at each of its iterates (see `np.call_later()`). So the results have no derivatives: give them their derivatives with
    `np.differentiate_root()`. For JAX, a solve that raises a ValueError or a RuntimeError, as for inputs that are not
    finite, gives NaN, since an error can't be raised there.
    """
    library = _find_in(x, np.library_of)
    kind = ("unsolved",) if library == "unsolved" else ("torch",) if library == "torch" else ("jax",)
    arrays = []
    _map_arrays(lambda a: arrays.append(a) or a, x, kind)

    def solve_with_numbers(*values):
        values = iter(values)
        numbers = _get_numbers(_map_arrays(lambda _: next(values), x, kind))
        if kind != ("jax",):  # Errors stay errors, see `np.call_later()`
            return solve(numbers)
        try:
            return solve(numbers)
        except (ValueError, RuntimeError):
            return tuple(np.full(shape, np.nan) for shape in shapes)

    return call_later(solve_with_numbers, shapes, arrays)


def _solve_cases_left(x, root, solve: Callable, has_numbers: Callable[[], bool] = lambda: True):
    """
    Return `root`, from a fixed number of steps for the whole batch of `torch.vmap()` at once (see `_find_root_near()`),
    where they converged; in a case where they gave NaN, the first result of `solve(_get_numbers(x))`, a solve with the
    numbers of that case alone, as in a loop (see `_solve_later()`), if `has_numbers()`: else NaN stays. A batch whose steps
    all converged costs one read of the values.
    """
    cases = read_batch(root)
    if cases is None or not np.any(np.isnan(cases)) or not has_numbers():
        return root

    def solve_if_left(numbers):
        x, root = numbers
        if np.all(np.isfinite(root)):  # The steps converged
            return (root,)
        return (np.asarray(solve(x)[0], float),)

    return _solve_later((x, root), solve_if_left, (np.shape(root),))[0]


def _is_captured(x) -> bool:
    """Whether a data structure has tensors of PyTorch with which a CUDA graph is captured: nobody can read their values."""
    return bool(_find_in(x, lambda i: np.library_of(i) == "torch" and _has_no_values("torch", i) or None))


def _solve_at_reference(x, solve: Callable, name: str):
    """
    Return `solve(_get_numbers(x))` at the reference of `np.hold_at()`, for an analysis `x` (called `name`) that a CUDA graph
    is captured with: where a solver with a fixed number of steps starts (see `np.calculus._find_root_near()`).
    """
    arrays = []
    _map_arrays(lambda a: arrays.append(a) or a, x, ("torch",))

    def solve_with_numbers(*values):
        values = (np.asarray(v, float)[()] for v in values)
        return solve(_get_numbers(_map_arrays(lambda _: next(values), x, ("torch",))))

    with decides_by_values(name):
        return hold(solve_with_numbers, *arrays, message="where its solver starts")


def _find_in(x, f: Callable):
    """Return the first result of `f` for something in a data structure that is not None, if any."""
    if isinstance(x, AeroSandboxObject):
        x = x.__dict__
    elif type(x) is functools.partial:  # Such as `analysis=functools.partial(asb.AeroBuildup, xtr_lower=x)`, as `sol()`
        x = [*x.args, *x.keywords.values()]
    if isinstance(x, dict):
        x = x.values()
    elif not isinstance(x, (list, tuple)):
        return f(x)
    return next((found for i in x if (found := _find_in(i, f)) is not None), None)


def _get_single_precision(x):
    """Return the type of the numbers in an array of PyTorch or JAX, if these are floats of less than double precision."""
    if np.library_of(x) in ("torch", "jax") and re.search(
        r"float(16|32)", str(x.dtype)
    ):
        return x.dtype
    return None


def _library_in(x) -> str | None:
    """
    `np.library_of()` of all arrays in a data structure: "unsolved" if one is an unknown of an `Opti`, also with tensors of
    PyTorch or JAX, which are then parameters of its problem; else the first library found.
    """
    found: list[str] = []

    def see(i):
        library = np.library_of(i)
        if library == "unsolved":
            return library  # (The walk stops here)
        if library is not None and not found:
            found.append(library)
        return None

    return _find_in(x, see) or (found[0] if found else None)


def _is_differentiated(x) -> bool:
    """
    Return whether a data structure depends on an input by which a running `np.gradient_of()` or `np.jacobian_of()`
    differentiates. An analysis that solves equations then solves them in a problem of its own, whose solution has these
    derivatives (see `Opti._outer_inputs()`): in the `Opti` of the variables, the solution would be more unknowns, and
    their derivatives by the input would be left out.
    """
    from aerosandbox.numpy import _unsolved

    if not _unsolved._differentiating:
        return False
    running = set(_unsolved._differentiating)

    def depends(a):
        if type(a) is _unsolved.Unsolved and any(n in running for n in _unsolved.in_order(a) if n.fn is None):
            return True
        return None

    return _find_in(x, depends) is not None


def _refuse_derivatives(program: str, *inputs) -> None:
    """Raise an error if somebody can ask for derivatives by an input of another program, which cannot compute any."""

    def get_reason(x):
        if np.library_of(x) in ("torch", "jax") and np.needs_derivatives(x):
            return (
                f"{program} is another program, so its results have no derivatives. For the results alone, pass numbers, such "
                "as `np.get_value(x)`. (It cannot run in `jax.jit()`.)"
            )

    reason = _find_in(inputs, get_reason)
    if reason:
        raise NotImplementedError(reason)


_NUMBERS = (float, int, bool, np.float64)  # Plain numbers: no unknown, no array


def _are_known_to_be_equal(a, b) -> bool:
    """
    Return whether two objects are the same or have equal values, so that one can stand for both.

    Only plain numbers can be equal. Two unknowns, or two tensors with derivatives of their own, may differ.
    """
    if a is b:
        return True
    if type(a) in _NUMBERS and type(b) in _NUMBERS:  # The common case, at once: the same as below
        return bool(a == b) or (a != a and b != b)
    contents = [x.__dict__ if isinstance(x, AeroSandboxObject) else x for x in (a, b)]
    if not np.is_number(contents) or np.shape(a) != np.shape(b):
        return False
    return _all_equal(a, b)


def _all_equal(a, b) -> bool:
    """`np.all(a == b)`, but NaN equals NaN: both are the same value, as in a copy of an object, or in its file."""
    equal = a == b
    return bool(np.all(equal)) or bool(np.all(equal | ((a != a) & (b != b))))


def _stack(trees: list, join: Callable[[list], Any] = np.stack):
    """
    Stack the results of a loop along a new first axis: their arrays, also within lists, dictionaries and objects. An
    attribute of an object that is the same number in two or more, such as the reference area of a wing's results, stays.
    (Of one, it has the axis of a batch of one, as the operating point of the results of a wing.) `join` puts the arrays
    together, in place of `np.stack()`.
    """
    if not trees:
        raise ValueError("The batch is empty: give at least one case, such as an array of shape (1,).")
    first = trees[0]
    if isinstance(first, AeroSandboxObject):
        result = copy.copy(first)
        result.__dict__ = {
            k: v
            if len(trees) > 1
            and not isinstance(v, (list, tuple, dict))  # (Before `np.ndim()`, which a ragged one fails, as a `Trim`'s `_flight_path`)
            and np.ndim(v) == 0
            and all(_are_known_to_be_equal(v, vars(tree)[k]) for tree in trees)
            else _stack([vars(tree)[k] for tree in trees], join)
            for k, v in vars(first).items()
        }
        return result
    if isinstance(first, dict):
        return type(first)({k: _stack([tree[k] for tree in trees], join) for k in first})
    if isinstance(first, (list, tuple)):
        return type(first)(_stack(list(items), join) for items in zip(*trees))
    if _is_array(first):
        return join(trees)
    return first  # Such as a string, which is the same for all


def _is_array(x) -> bool:
    return isinstance(x, (int, float, np.ndarray, np.generic)) or (
        np.library_of(x) is not None and not isinstance(x, (list, tuple, dict))
    )


def _unflatten(tree, n: int, shape: tuple):
    """Give the arrays in a data structure whose first axis has `n` elements this shape of the batch instead."""
    if isinstance(tree, AeroSandboxObject):
        result = copy.copy(tree)
        result.__dict__ = _unflatten(vars(tree), n, shape)
        return result
    if isinstance(tree, dict):
        return type(tree)({k: _unflatten(v, n, shape) for k, v in tree.items()})
    if isinstance(tree, (list, tuple)):
        return type(tree)(_unflatten(x, n, shape) for x in tree)
    if _is_array(tree) and np.ndim(tree) > 0 and np.shape(tree)[0] == n:
        return np.reshape(tree, shape + np.shape(tree)[1:])
    return tree


def _check_vectors(xyz, name: str = "xyz_ref", *, rows_in_version_4: bool = True) -> None:
    """
    Check vectors, such as reference points, forces, and the ends of a rod, by the rule of AeroSandbox 5 for all of them.

    An array (of NumPy, PyTorch, JAX, or an `Opti`) is vectors, of shape (..., 3), with x, y and z last. A list or tuple is
    one vector [x, y, z], whose x, y and z are numbers or arrays that broadcast, for a batch, as `MassProperties.xyz_cg`
    and AeroSandbox 4 give them. An array whose last axis is not 3 raises an error. Where AeroSandbox 4 read an array of
    shape (3, n) as the rows x, y and z (`rows_in_version_4`: an analysis's `xyz_ref`, and the airplane's), what it read
    otherwise raises, never a silent change: an array of shape (3, 3), which both versions read, each in its own way.
    Everywhere, a list that holds lists or tuples of three raises, as it could be vectors or rows.
    """
    if isinstance(xyz, (list, tuple)):
        if len(xyz) != 3 or any(isinstance(x, (list, tuple)) and len(x) == 3 for x in xyz):
            items = "lists of three" if len(xyz) == 3 else "one item" if len(xyz) == 1 else f"{len(xyz)} items"
            error = ValueError(
                f"`{name}` is a list of {items}, but a list is one "
                f"vector [x, y, z], whose x, y and z may be arrays of a batch. Give vectors as an array of shape (..., 3), "
                f"such as `{name}=np.array(points)`, or a batch as a list of arrays, such as `{name}=[np.array(x), 0, 0]`."
            )
            raise _renamed.with_guide(error)
        return
    shape = np.shape(xyz)
    if shape == (3, 3) and rows_in_version_4:
        error = ValueError(
            f"`{name}` is an array of shape (3, 3). AeroSandbox 5 reads an array as points, one in each row, with x, y and "
            "z last, but AeroSandbox 4 read it as the rows x, y and z. Say which by a list [x, y, z]: "
            f"`{name}=list(points.T)` for three points, or `{name}=list(xyz)` for the rows x, y and z."
        )
        raise _renamed.with_guide(error)
    if shape[-1:] != (3,):
        error = ValueError(
            f"`{name}` is an array of shape {shape}, but vectors are arrays of shape (..., 3), with x, y and z last, or a "
            "list [x, y, z]."
            + (
                " (AeroSandbox 4 read an array of shape (3, n) as the rows x, y and z: give `list(xyz)` for these.)"
                if rows_in_version_4
                else ""
            )
        )
        raise _renamed.with_guide(error)


def _without_pandas(xyz):
    """A table or column of pandas, as an array."""
    return xyz.to_numpy() if hasattr(xyz, "to_numpy") else xyz


def _has_pandas(op_point) -> bool:
    """Whether the inputs of an operating point include columns of pandas, which the analyses would index by label."""
    return op_point is not None and any(hasattr(getattr(o, k), "to_numpy") for o, k in op_point._inputs())


def _vector_components(xyz, name: str = "xyz_ref", *, rows_in_version_4: bool = True) -> list:
    """The x, y and z of vectors (see `_check_vectors()`): numbers or arrays that broadcast."""
    xyz = _without_pandas(xyz)
    _check_vectors(xyz, name, rows_in_version_4=rows_in_version_4)
    return list(xyz) if isinstance(xyz, (list, tuple)) else [xyz[..., i] for i in range(3)]


def _made_about_reference(analysis: Callable[..., Any], airplane: Any, op_point: Any) -> Any:
    """
    Make `analysis(airplane=airplane, op_point=op_point)` with its moments and its rotation about `airplane.xyz_ref`, the
    center of gravity of a `Trim` or a review: where it has an `xyz_ref` of its own, such as one that
    `functools.partial(asb.AeroBuildup, xyz_ref=...)` gives, it is made again with `xyz_ref=airplane.xyz_ref`, which beats
    the partial's. Nothing more where they are the same, or where it has none (a user's, taken about the airplane's).
    A partial's own is read from it, so that the analysis is made once.
    """
    reference = airplane.xyz_ref
    own = analysis.keywords.get("xyz_ref") if isinstance(analysis, functools.partial) else None
    made = None if own is not None else analysis(airplane=airplane, op_point=op_point)
    if made is not None:
        own = getattr(made, "xyz_ref", None)
    if own is None or own is reference or all(
        _are_known_to_be_equal(a, b) for a, b in zip(_vector_components(own), _vector_components(reference))
    ):
        return analysis(airplane=airplane, op_point=op_point) if made is None else made
    try:
        parameters = inspect.signature(analysis).parameters.values()
    except (TypeError, ValueError):  # No signature to read: it is tried
        parameters = None
    if parameters is not None and not any(p.name == "xyz_ref" or p.kind is p.VAR_KEYWORD for p in parameters):
        raise ValueError(
            f"{type(made).__name__} takes its moments about an `xyz_ref` of its own, but here they are needed about the "
            "center of gravity, which it gets as `airplane.xyz_ref`, and it takes no `xyz_ref=` to move them there. "
            "Leave `xyz_ref` out of the analysis, such as out of its `functools.partial`."
        )
    return analysis(airplane=airplane, op_point=op_point, xyz_ref=reference)


def _as_vector_array(xyz, name: str = "xyz_ref", *, rows_in_version_4: bool = True):
    """Vectors (see `_check_vectors()`) as an array of shape (..., 3)."""
    xyz = _without_pandas(xyz)
    _check_vectors(xyz, name, rows_in_version_4=rows_in_version_4)
    if not isinstance(xyz, (list, tuple)):
        return xyz
    if all(np.ndim(x) == 0 for x in xyz):  # One vector
        return np.array(list(xyz))
    return np.stack(np.broadcast_arrays(*xyz), axis=-1)


def _shape_of_vectors(xyz) -> tuple[int, ...]:
    """The shape of the batch of vectors (see `_check_vectors()`)."""
    if isinstance(xyz, (list, tuple)):
        return np.broadcast_shapes(*[np.shape(x) for x in xyz])
    return np.shape(_without_pandas(xyz))[:-1]


def _check_arrays_in_airplane(analysis, shape: tuple) -> None:
    """
    Raise an error if the airplane has hinge points that are arrays, and the batch has two or more axes. (`AeroBuildup`
    takes them for a batch of one axis; deflections broadcast in all analyses, see `_Batch`.)
    """
    airplane = getattr(analysis, "airplane", None)
    surfaces = [
        surface
        for wing in getattr(airplane, "wings", [])
        for xsec in wing.xsecs
        for surface in xsec.control_surfaces
    ]
    for surface in surfaces:
        own = np.shape(surface.hinge_point)
        if own != () and len(shape) >= 2:
            raise ValueError(
                f"{type(analysis).__name__} can't take a hinge_point of shape {own} with a batch of shape {shape}: "
                "a hinge point is geometry, which goes with a batch of one axis only (in `AeroBuildup`). Give both as "
                "vectors, such as `np.ravel()` of `np.broadcast_arrays(alpha, hinge_point)`, and reshape the results, or "
                "make a loop over the airplanes."
            )


def _takes_deflections(analysis) -> bool:
    """
    Whether an analysis takes the deflections of control surfaces that are arrays as one vector of the flat batch, with
    the operating points (`_takes_batches_of_deflections`), as one that takes arrays of all its geometry does
    (`_takes_batches_of_geometry`, as `AeroBuildup`). The others get one vector for each setting (see `_Batch.groups()`).
    """
    return getattr(analysis, "_takes_batches_of_deflections", False) or getattr(
        analysis, "_takes_batches_of_geometry", False
    )


def _broadcast_batches(owner: str, shapes: Sequence[tuple[str, tuple[int, ...]]]) -> tuple[int, ...]:
    """
    Return the shape of a batch of parts whose batches have these shapes, by the names of the parts, broadcast together as
    in NumPy; else raise an error of `owner` that names the parts.
    """
    try:
        return _numpy.broadcast_shapes(*(shape for _, shape in shapes))
    except ValueError:
        raise ValueError(
            f"{owner}: the batches of "
            + ", ".join(f"{name} {tuple(shape)}" for name, shape in shapes if tuple(shape) != ())
            + " don't broadcast together. Batches follow NumPy's rule of broadcasting: for every pair of them, use "
            "shapes such as (4, 1) and (3,)."
        ) from None


class _Batch:
    """
    The batch of an analysis: its operating point, its moment reference point `xyz_ref` (if it has one), and the
    deflections of its control surfaces that are arrays, broadcast together as in NumPy (see `_runs_on_batches()`).
    """

    def __init__(self, analysis) -> None:
        self.analysis = analysis
        op_point = analysis.op_point  # None for an AVL that only writes files
        self.shape_of_op_point = () if op_point is None else op_point._batch_shape()
        self.of_pandas = _has_pandas(op_point)  # Then through the flat batch, as arrays
        self.xyz_ref = getattr(analysis, "xyz_ref", None)
        airplane = getattr(analysis, "airplane", None)
        # An analysis without a reference point of its own, as one of the user's in `Trim`, takes its airplane's
        own = getattr(airplane, "xyz_ref", [])
        self.of_airplane = not hasattr(analysis, "xyz_ref") and _shape_of_vectors(own) != ()
        if self.of_airplane:
            self.xyz_ref = own
        if self.xyz_ref is not None:
            _check_vectors(self.xyz_ref)
        surfaces = airplane._control_surfaces() if hasattr(airplane, "_control_surfaces") else []
        # Those that are arrays, by the index of their surface in `Airplane._control_surfaces()`
        self.deflections: dict[int, Any] = {
            i: surface.deflection_deg for i, surface in enumerate(surfaces) if np.ndim(surface.deflection_deg) > 0
        }
        self.shape = _broadcast_batches(
            type(analysis).__name__,
            [
                ("the operating point", self.shape_of_op_point),
                *([] if self.xyz_ref is None else [("`xyz_ref`", _shape_of_vectors(self.xyz_ref))]),
                *((f"the deflection of {surfaces[i].name!r}", np.shape(v)) for i, v in self.deflections.items()),
            ],
        )
        self.n = int(np.prod(self.shape))

    def is_as_given(self, batch_axes: int) -> bool:
        """Whether the analysis takes the batch as it is: that of its operating point, with as many axes as it takes."""
        return (
            self.shape == self.shape_of_op_point
            and len(self.shape) <= batch_axes
            and not self.of_pandas
            # (Of an analysis that takes only deflections, a batch of one runs at its point: see `run_at_its_point()`)
            and (
                not self.deflections
                or getattr(self.analysis, "_takes_batches_of_geometry", False)
                or (self.n > 1 and _takes_deflections(self.analysis))
            )
        )

    @functools.cached_property
    def _flat(self) -> tuple:
        """The operating point, the reference points (n, 3), and the deflections, of the flat batch."""
        shape, n = self.shape, self.n

        def flat(x):
            return x if x is None else np.reshape(np.broadcast_to(x, shape), n)

        op_point = self.analysis.op_point
        points = (
            None
            if self.xyz_ref is None
            else np.reshape(np.broadcast_to(_as_vector_array(self.xyz_ref), shape + (3,)), (n, 3))
        )
        return (
            None if op_point is None else op_point._map_inputs(flat, scalars=True),
            points,
            {k: flat(v) for k, v in self.deflections.items()},
        )

    def part(self, index, setting: int | None = None):
        """
        A copy of the analysis at some items of the flat batch: a single point at an index, else a vector of points. With
        `setting`, an item whose deflections all of them have (see `groups()`), these are numbers.
        """
        op_point, points, deflections = self._flat
        analysis = copy.copy(self.analysis)
        analysis.op_point = None if op_point is None else op_point[index]
        if deflections:
            analysis.airplane = analysis.airplane._with_deflections(
                {i: v[index if setting is None else setting] for i, v in deflections.items()}
            )
        if points is not None:
            p = points[index]
            xyz = p if np.ndim(p) == 1 else [p[:, i] for i in range(3)]  # A list, which is never ambiguous
            if self.of_airplane:
                analysis.airplane = copy.copy(analysis.airplane)
                analysis.airplane.xyz_ref = xyz
            else:
                analysis.xyz_ref = xyz
        return analysis

    def run_at_its_point(self, run: Callable[[Any], Any]) -> Any:
        """
        `run(analysis)` for a batch of one, on a copy of the analysis at its single point. What the run sets on the copy
        then goes onto the analysis, as a run at a single point leaves it there (for `get_spanwise_loads()` and `draw()`),
        but for the batch, which stays as given: the analysis is never changed while it runs, as in another thread.
        """
        analysis = self.part(0)
        results = run(analysis)
        batch = ("op_point", "xyz_ref", "airplane")
        self.analysis.__dict__.update({k: v for k, v in vars(analysis).items() if k not in batch})
        return results

    def groups(self) -> list:
        """
        The items of the flat batch, by the settings of the deflections: the same numbers go together, each unknown and
        tensor by itself. A vortex lattice solves once for each, as its matrix of influences depends on them.
        """
        values = list(self._flat[2].values())
        if not np.is_number(values):
            return [np.arange(i, i + 1) for i in range(self.n)]
        _, inverse = np.unique(np.stack(values, axis=1), axis=0, return_inverse=True)
        inverse = np.reshape(inverse, -1)
        return [np.flatnonzero(inverse == i) for i in range(int(np.max(inverse)) + 1)]


# Within a run of an analysis: the fits of the airfoils whose coordinates are tensors or JAX arrays, by the id of the
# coordinates, kept with them (see `Airfoil._normalize_to_kulfan_airfoil()`)
_fits: contextvars.ContextVar[dict | None] = contextvars.ContextVar("fits", default=None)


def _fits_once(method: Callable) -> Callable:
    """Let a method, and all that it calls, fit each airfoil of tensors or JAX arrays only once, as numbers are."""

    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        if _fits.get() is not None:
            return method(*args, **kwargs)
        token = _fits.set({})
        try:
            return method(*args, **kwargs)
        finally:
            _fits.reset(token)

    return wrapped


def _runs_on_batches(one_at_a_time: bool | Callable[[Any], bool] = False) -> Callable:
    """
    Let a method of an analysis, such as `run()`, take a batch of any shape.

    The rule: the inputs of `op_point`, the moment reference point `xyz_ref` (points of shape (..., 3), see
    `_check_vectors()`) and the deflections of the control surfaces broadcast as in NumPy, to the shape of the
    batch (see `_Batch`). Each result has the shape of the batch, followed by its own axes: a force has the shape
    `(..., 3)`. A single operating point (only scalars) gives results without batch axes, and a batch of one keeps its
    axis.

    The method itself takes a vector of operating points, with one reference point, or one for each (then `xyz_ref` is a
    list of vectors x, y and z), or with `one_at_a_time=True`, a single one, and a loop does the rest. `one_at_a_time`
    can also be a function of the analysis, for options with which the method can't take a vector. Deflections that are
    arrays go as a vector to an analysis that takes them (see `_takes_deflections()`); to the others, as one vector for
    each setting.
    Its results for the whole batch go only into what it returns, not into the attributes of the analysis. But those of
    such a batch of one go there, too, as for `get_spanwise_loads()` (see `_Batch.run_at_its_point()`).
    """

    def decorate(method: Callable) -> Callable:
        @functools.wraps(method)
        def wrapped(self, *args, **kwargs):
            batch = _Batch(self)
            shape, n = batch.shape, batch.n
            if n == 0:
                raise ValueError(
                    f"{type(self).__name__} got an empty batch, of shape {shape}: it needs at least one operating point, "
                    "as its results have the shapes that a run gives."
                )
            _check_arrays_in_airplane(self, shape)
            _last_runs.pop(id(self), None)  # Until it ran (what it keeps from a batch is of no run at its inputs, but of one)
            if batch.is_as_given(batch_axes(self)):
                results = method(self, *args, **kwargs)
                _record_run(self)
                return results

            def run(analysis):
                return method(analysis, *args, **kwargs)

            if n == 1:
                results = _stack([batch.run_at_its_point(run)])
                _record_run(self)
            elif batch_axes(self) == 0:
                results = _stack([run(batch.part(i)) for i in range(n)])
            elif not batch.deflections or _takes_deflections(self):
                results = run(batch.part(slice(None)))
            else:
                groups = batch.groups()
                order = np.argsort(np.concatenate(groups))

                def join(arrays):
                    arrays = [x if np.ndim(x) else np.ones(len(g)) * x for x, g in zip(arrays, groups)]
                    return np.concatenate(arrays, axis=0)[order]

                results = _stack([run(batch.part(g, g[0])) for g in groups], join)
            results = _unflatten(results, n, shape)
            # Results that are the same for all points, such as a drag of zero, get the shape of the batch, too.
            return type(results)(
                {
                    k: np.ones(shape) * v if _is_array(v) and np.ndim(v) == 0 else v
                    for k, v in results.items()
                }
            )

        def batch_axes(self) -> int:
            """The number of batch axes that the method takes itself."""
            each = one_at_a_time(self) if callable(one_at_a_time) else one_at_a_time
            return 0 if each else 1

        setattr(wrapped, "_batch_axes", batch_axes)  # Read by `getattr()`, as for a method without it
        return _fits_once(wrapped)

    return decorate


# The inputs of each analysis at its last run, by `id()`, whose results it keeps for later queries (see `_record_run()`)
_last_runs: dict[int, tuple[weakref.ref, list]] = {}
# The analyses whose inputs were checked, inside a method that reads what they kept many times (see `_inputs_held()`)
_held: contextvars.ContextVar[frozenset[int]] = contextvars.ContextVar("held", default=frozenset())


def _add_inputs(x: Any, inputs: list) -> None:
    """
    Add to `inputs` what is in `x`, for `_record_run()`: each object, number and name in it, and in those of the objects in
    it, but for their results (`_results`) and the contents of read-only parts, which can't change (see `_read_only`). A
    tensor of PyTorch comes with the counter of its changes in place, `_version`, as an optimizer's step makes them.
    """
    inputs.append(x)
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(x, torch.Tensor):
        inputs.append(x._version)
    elif isinstance(x, AeroSandboxObject):
        if not _is_read_only(x):
            _add_attributes(x, inputs)
    elif isinstance(x, dict):
        for key, value in x.items():
            inputs.append(key)
            _add_inputs(value, inputs)
    elif isinstance(x, (list, tuple)):
        for value in x:
            _add_inputs(value, inputs)


def _add_attributes(obj: "AeroSandboxObject", inputs: list) -> None:
    """Add to `inputs` the names and values of the attributes of an object but its results, for `_record_run()`."""
    results = _get_result_attributes(type(obj))
    for name, value in vars(obj).items():
        if name not in results:
            inputs.append(name)
            _add_inputs(value, inputs)


def _record_run(analysis: "AeroSandboxObject") -> None:
    """
    Record the inputs of an analysis that ran, after the run: those that its results, which it keeps as attributes
    (`_results`), follow from. `_run_again_if_changed()` compares them by identity (numbers and names by value), which sees
    each input set since, also in the objects that it holds, such as `analysis.op_point.alpha_deg = 8`, and a tensor
    changed in place. Not seen: an element of an array changed in place, such as `op_point.alpha_deg[0] = 8`, nor a value
    that a function such as `added_velocity` captures.
    """
    key = id(analysis)
    inputs: list = []
    _add_attributes(analysis, inputs)
    _last_runs[key] = (weakref.ref(analysis, lambda reference: _last_runs.pop(key, None)), inputs)


def _are_the_same(a: Any, b: Any) -> bool:
    """Whether two inputs of `_record_run()` are the same: the same object, or equal numbers or names."""
    return a is b or (type(a) is type(b) and type(a) in (int, float, str) and a == b)


def _run_again_if_changed(analysis: Any, *results: str) -> None:
    """
    Run an analysis again, for a method that reads what it kept from its last run, such as `get_spanwise_loads()`, if an
    input changed since (see `_record_run()`): what follows from its inputs is of its inputs. One without a record of its
    run, as a copy, a solution (`sol(analysis)`), a pickle or a loaded file, answers from its `results` if it has them all,
    as their inputs are its own, and is recorded then; else it runs. Where a run would add unknowns and equations to an
    `Opti` again, as that of an `ImplicitAnalysis` in a problem, a changed input raises an error that says to call `run()`.
    """
    if id(analysis) in _held.get():
        return
    entry = _last_runs.get(id(analysis))
    if entry is None or entry[0]() is not analysis:
        if all(hasattr(analysis, name) for name in results):
            _record_run(analysis)
        else:
            analysis.run()
        return
    inputs: list = []
    _add_attributes(analysis, inputs)
    if len(inputs) == len(entry[1]) and all(map(_are_the_same, inputs, entry[1])):
        return
    if isinstance(analysis, ImplicitAnalysis) and (
        analysis.opti_provided
        or any(_get_opti(x) is not None for x in inputs if not isinstance(x, (AeroSandboxObject, dict, list, tuple)))
    ):
        raise RuntimeError(
            f"{type(analysis).__name__}: an input changed since its last `run()`, whose results this reads. Here a run adds "
            "its unknowns and equations to the `Opti`, so call `run()` yourself after the change, once, and use what it "
            "returns."
        )
    analysis.run()


@contextlib.contextmanager
def _inputs_held(analysis: Any) -> Generator[None]:
    """
    Skip `_run_again_if_changed()` of an analysis inside: for a method that checked it, and then reads what the analysis
    kept many times, as the steps of a streamline do, while its inputs stay as they are.
    """
    token = _held.set(_held.get() | {id(analysis)})
    try:
        yield
    finally:
        _held.reset(token)


@functools.lru_cache
def _get_argument_names(cls: type) -> tuple[list[str], bool]:
    """Get the names of the arguments of a class, and whether it also takes others (`**kwargs`)."""
    # Decorators such as `ImplicitAnalysis.initialize` can add arguments, so look at the outside: but through
    # `_renamed.old_arguments()`, since `__new__` checks the old names of the table itself.
    init = inspect.unwrap(cls.__init__, stop=lambda f: not getattr(f, "_takes_old_names", False))
    signature = inspect.signature(init, follow_wrapped=False)
    parameters = list(signature.parameters.values())[1:]  # Without `self`
    names = [
        p.name for p in parameters if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    return names, any(p.kind == p.VAR_KEYWORD for p in parameters)


@functools.cache
def _get_renamed(cls: type) -> dict[str, str]:
    """
    Return the old names of the attributes of a class, with the names that they are stored by: those of the angles in
    degrees of AeroSandbox's own classes among it and its bases (their arguments, methods, properties, and results), which
    had the old names in AeroSandbox 4, and those of its table `_old_names` (see `aerosandbox._renamed`). A user's own
    class may use an old name for anything, such as `alpha` in radians besides its own `alpha_deg`.
    """
    names = set()
    for c in cls.__mro__:
        if _is_own_module(c.__module__):
            names.update(vars(c), vars(c).get("_results", ()))
            if "__init__" in vars(c):
                names.update(inspect.signature(vars(c)["__init__"]).parameters)
    table = {old: new if isinstance(new, str) else new[0] for old, new in _renamed.old_names(cls).items()}
    return {**_renamed.renamed_in(names), **table}


def _unexpected_arguments_error(cls: type, unexpected: Iterable[str]) -> TypeError:
    """Make an error for unexpected keyword arguments, which names those that `cls` takes, and the new names of old ones."""
    renamed = _get_renamed(cls)
    if any(name in renamed for name in unexpected):
        error = TypeError(
            " ".join(
                _renamed.message(f"{cls.__name__}()", name, renamed[name])
                for name in unexpected
                if name in renamed
            )
        )
    else:
        names, _ = _get_argument_names(cls)
        error = TypeError(
            f"{cls.__name__}() got unexpected keyword argument(s): "
            f"{', '.join(repr(name) for name in unexpected)}. Its arguments are: {', '.join(names)}."
        )
    return _renamed.with_guide(error)


##### Objects as trees of numbers, for JAX and PyTorch, and for copies


def _is_number(x) -> bool:
    """
    Return whether `x` is a leaf of the tree of an object: a number, an array, a tensor of PyTorch, an array of JAX, or an
    unknown of an `Opti`, as in JAX. Lists, tuples, dictionaries and objects are branches. All else is fixed: strings, None,
    booleans, functions, and others, and all that is in the attributes that a class names in `_decides_the_model`, such as
    counts and indices. These decide what a model is, so JAX compares and hashes them, to know whether a function needs
    tracing again, and they are the same in a copy and in a derivative.
    """
    if isinstance(x, (bool, np.bool_)):
        return False
    return isinstance(x, (int, float, complex, np.ndarray, np.number)) or (
        np.library_of(x) is not None
    )


@functools.cache
def _get_fixed_attributes(cls: type) -> frozenset[str]:
    """Return the names of the attributes that objects of a class keep fixed: those of `_decides_the_model` of each base."""
    return frozenset(
        name for c in cls.__mro__ for name in vars(c).get("_decides_the_model", ())
    )


def _get_derived_attributes(cls: type) -> frozenset[str]:
    """
    Return the names of `_derived_in_old_versions` of each base of a class: values that its objects stored in earlier
    versions, and now compute where they are used. Files and pickles of those versions have them; loading drops them.
    """
    return frozenset(
        name
        for c in cls.__mro__
        for name in vars(c).get("_derived_in_old_versions", ())
    )


@functools.cache
def _get_private_data(cls: type) -> frozenset[str]:
    """
    Return the names of the attributes with an underscore that files hold: those of `_private_data`,
    `_decides_the_model` and `_results` of each base.
    """
    return frozenset(
        name
        for c in cls.__mro__
        for kind in ("_private_data", "_decides_the_model", "_results")
        for name in vars(c).get(kind, ())
    )


@functools.cache
def _get_result_attributes(cls: type) -> frozenset[str]:
    """Return the names of `_results` of each base of a class: what its methods keep on an object for later queries."""
    return frozenset(name for c in cls.__mro__ for name in vars(c).get("_results", ()))


def _as_leaf(x):
    """
    Return a number of an object as a leaf of its tree: an integer, also one of NumPy or an array of them, as a float, so
    that JAX and PyTorch can take derivatives by it, as by the other numbers, and `jax.jit()` compiles once for `chord=1`
    and `chord=1.5`. The object itself keeps the integer, as given, for a count such as `range(self.n)`.
    """
    if isinstance(x, (int, np.integer)):  # Not a boolean, which is no leaf
        return float(x)
    if type(x) is np.ndarray and x.dtype.kind in "iu":
        return x.astype(float)
    return x


class _FixedArray:
    """A NumPy array among the fixed parts, which JAX compares and hashes by its values."""

    def __init__(self, array: np.ndarray):
        self.array = array
        self._key = (array.dtype.str, array.shape, array.tobytes())

    def __eq__(self, other):
        return type(other) is _FixedArray and self._key == other._key

    def __hash__(self):
        return hash(self._key)


class _Branch(NamedTuple):
    """The fixed parts of a list, tuple, or dictionary: its type, its keys, and the fixed parts of what is in it."""

    type: type
    keys: tuple
    parts: tuple


_NUMBER = "<number>"  # Where a number or an object was, in the fixed parts


def _split(x, numbers: list, is_fixed: bool = False):
    """Return the fixed parts of `x`, and add its numbers and objects to `numbers`, unless all of it is fixed."""
    if isinstance(x, dict):
        parts = (_split(v, numbers, is_fixed) for v in x.values())
        kind = (
            dict if type(x) is _ReadOnlyDict else type(x)
        )  # A copy of a read-only part is not
        return _Branch(kind, tuple(x), tuple(parts))
    if isinstance(x, (list, tuple)):
        kind = (
            list if type(x) is _ReadOnlyList else type(x)
        )  # A copy of a read-only part is not
        return _Branch(kind, (), tuple(_split(v, numbers, is_fixed) for v in x))
    if is_fixed:
        return _FixedArray(x) if type(x) is np.ndarray else x
    if isinstance(x, AeroSandboxObject) or _is_number(x):
        numbers.append(_as_leaf(x))
        return _NUMBER
    return x


def _join(fixed, numbers: Iterator):
    """Return what `_split()` took apart, with the next of `numbers` in place of each number and object."""
    if type(fixed) is _FixedArray:
        return fixed.array.copy()
    if type(fixed) is not _Branch:
        return next(numbers) if fixed is _NUMBER else fixed
    parts = [_join(part, numbers) for part in fixed.parts]
    if fixed.keys:
        return fixed.type(zip(fixed.keys, parts))
    return fixed.type(*parts) if hasattr(fixed.type, "_fields") else fixed.type(parts)


def _take(x, fixed, numbers: list) -> None:
    """Add what is at the places of the numbers and objects of `fixed` in `x` to `numbers`, whatever it is."""
    if fixed is _NUMBER:
        numbers.append(x)
    elif type(fixed) is _Branch:
        for part, item in zip(fixed.parts, x.values() if fixed.keys else x):
            _take(item, part, numbers)


_LAYOUT = "_tree_layout"

# The parts of airplanes placed in airplane axes (see `aerosandbox.geometry.parts`), which raise an error when changed: by
# `id()`, since objects that compare by their values cannot be hashed. A copy of one is not read-only.
_read_only: dict[int, weakref.ref] = {}


def _is_read_only(x) -> bool:
    """Whether an object is a read-only part (see `_read_only`)."""
    reference = _read_only.get(id(x))
    return reference is not None and reference() is x


def _add_read_only(x) -> None:
    key = id(x)
    _read_only[key] = weakref.ref(
        x, lambda reference: _forget_read_only(key, reference)
    )


def _forget_read_only(key: int, reference) -> None:
    if _read_only.get(key) is reference:
        del _read_only[key]


_READ_ONLY_MESSAGE = (
    "it is a read-only copy of a part, placed in airplane axes, as `airplane.wings` (and `.fuselages`, `.propulsors`, "
    "`.volumes`) give them. Change the part itself instead: the one you gave, or the one in `airplane.parts`."
)


class _ReadOnlyList(list):
    """A list in a read-only part (see `_read_only`), such as its cross-sections. Its copies are plain lists."""

    def _refuse(self, *args, **kwargs):
        raise _renamed.with_guide(TypeError(f"Cannot change this list: {_READ_ONLY_MESSAGE}"))

    append = extend = insert = pop = remove = clear = sort = reverse = _refuse
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse

    def __reduce_ex__(self, protocol):
        return list, (list(self),)


class _ReadOnlyDict(dict):
    """A dictionary in a read-only part (see `_read_only`), such as its options. Its copies are plain dictionaries."""

    def _refuse(self, *args, **kwargs):
        raise _renamed.with_guide(TypeError(f"Cannot change this dictionary: {_READ_ONLY_MESSAGE}"))

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = (
        update
    ) = _refuse

    def __reduce_ex__(self, protocol):
        return dict, (dict(self),)


def _to_tree(obj: "AeroSandboxObject") -> tuple[list, tuple]:
    """
    Return the numbers and objects in an object, and its fixed parts, for JAX and PyTorch: those of all its attributes but
    the results that its methods keep (see `_results`), so that the tree stays the same when a method runs.
    """
    attributes = dict(vars(obj))
    layout = attributes.pop(_LAYOUT, None)
    numbers = []
    if layout is None:
        results = _get_result_attributes(type(obj))
        if results:
            attributes = {k: v for k, v in attributes.items() if k not in results}
        fixed = _get_fixed_attributes(type(obj))
        parts = [_split(v, numbers, k in fixed) for k, v in attributes.items()]
        layout = _Branch(dict, tuple(attributes), tuple(parts))
    else:
        _take(attributes, layout, numbers)
    return numbers, (type(obj), layout)


def _from_tree(fixed: tuple, numbers: Iterable) -> "AeroSandboxObject":
    """Return an object with these fixed parts and numbers."""
    cls, layout = fixed
    numbers = list(numbers)
    obj = object.__new__(cls)
    for name, value in _join(layout, iter(numbers)).items():
        # As given, also integers, such as the axes that `vmap` takes for each number; tensors as `__setattr__()` does
        object.__setattr__(obj, name, np.adopt(value))
    if not all(isinstance(x, AeroSandboxObject) or (_is_number(x) and _as_leaf(x) is x) for x in numbers):
        # JAX and PyTorch also put other things in the places of the numbers, such as None, to find what is where, or
        # integers, such as the axes of `vmap()`. Then, the object keeps its layout, so that it is the same tree, with
        # the same leaves.
        obj.__dict__[_LAYOUT] = layout
    return obj


def _copy(obj: _AsbT, copies: dict, freeze: bool = False) -> _AsbT:
    """
    Return a copy of an object, which shares no array or object that can change with it; `copies` has those made so far,
    by `id()`. The parts that an airplane placed in airplane axes cannot change, so a copy of it shares them (but a copy
    of one of these parts can change).

    The values of an object are stored already (see `__setattr__()`), so the copy takes them as they are: only its
    objects, lists, tuples, dictionaries, and NumPy arrays are new. Variables, tensors, and the rest stay the same.

    With `freeze`, the copy is read-only (see `_read_only`): its objects, lists, dictionaries, and arrays.
    """
    if _LAYOUT in vars(
        obj
    ):  # An object of JAX or PyTorch with other things in the places of its numbers
        return _copy_by_tree(obj, copies)
    is_read_only = _is_read_only(obj)

    def copy_of(x):
        kind = type(x)
        how = _HOW_TO_COPY.get(kind)
        if how is None:
            how = _HOW_TO_COPY[kind] = _how_to_copy(kind)
        if how is _KEEP:
            return x
        if (
            how is _ARRAY
        ):  # Arrays and objects are copied once, if they are in several places
            new = copies.get(id(x))
            if new is None:
                new = copies[id(x)] = x.copy()
                if freeze:
                    new.flags.writeable = False
            return new
        if how is _OBJECT:
            new = copies.get(id(x))
            return _copy(x, copies, freeze) if new is None else new
        if how is _LIST:
            if (
                kind is _ReadOnlyList
                and not freeze  # A placement writes into its copy
                and not is_read_only
                and all(_is_read_only(item) for item in x)
            ):
                return x  # The placed parts of an airplane
            new = [copy_of(item) for item in x]
            return _ReadOnlyList(new) if freeze else new
        if how is _DICT:
            new = {key: copy_of(value) for key, value in x.items()}
            if kind is dict or kind is _ReadOnlyDict:
                return _ReadOnlyDict(new) if freeze else new
            return kind(new)
        items = [copy_of(item) for item in x]  # A tuple, also a named one
        if kind is tuple:
            return tuple(items)
        return kind(*items) if hasattr(kind, "_fields") else kind(items)

    # Made first, for an object that contains itself
    new = copies[id(obj)] = object.__new__(type(obj))
    new.__dict__.update({name: copy_of(value) for name, value in vars(obj).items()})
    if freeze:
        _add_read_only(new)
    return new


_KEEP, _ARRAY, _OBJECT, _LIST, _DICT, _TUPLE = range(6)


def _how_to_copy(kind: type) -> int:
    if kind is np.ndarray:
        return _ARRAY
    if issubclass(kind, AeroSandboxObject):
        return _OBJECT
    if issubclass(kind, dict):
        return _DICT
    if issubclass(kind, tuple):
        return _TUPLE
    if issubclass(kind, list):
        return _LIST
    return _KEEP  # A number, a variable, a tensor, a string, a function, ...


_HOW_TO_COPY: dict[type, int] = {}


def _copy_by_tree(obj: _AsbT, copies: dict) -> _AsbT:
    """`_copy()` of an object that keeps its layout as a tree, by that layout."""

    def copy_of(x):
        if id(x) not in copies:
            if isinstance(x, AeroSandboxObject):
                copies[id(x)] = _copy(x, copies)
            elif type(x) is np.ndarray:  # The others cannot change, or must stay
                copies[id(x)] = x.copy()
            else:
                return x
        return copies[id(x)]

    numbers, (_, attributes) = _to_tree(obj)
    # Made first, for an object that contains itself
    new = copies[id(obj)] = _make(type(obj))
    for name, value in _join(attributes, map(copy_of, numbers)).items():
        setattr(new, name, value)
    new.__dict__[_LAYOUT] = attributes
    return new


def _register_with_jax(cls: type["AeroSandboxObject"]) -> None:
    import jax

    jax.tree_util.register_pytree_node(cls, _to_tree, _from_tree)


def _register_with_torch(cls: type["AeroSandboxObject"]) -> None:
    import torch.utils._pytree  # PyTorch has no public module for this yet

    torch.utils._pytree.register_pytree_node(
        cls, _to_tree, lambda numbers, fixed: _from_tree(fixed, numbers)
    )
    # And load what AeroSandbox knows of PyTorch now, which `torch.compile()` cannot do while it traces
    from aerosandbox.numpy import _dispatch

    _dispatch._module("torch")


_REGISTER = {"jax": _register_with_jax, "torch": _register_with_torch}
_registered = {library: set() for library in _REGISTER}


def _register(library: str, classes: Iterable[type["AeroSandboxObject"]]) -> None:
    """Make objects of these classes trees of numbers for JAX or PyTorch, so that their functions take them."""
    try:
        for cls in classes:
            if cls not in _registered[library]:
                _REGISTER[library](cls)
                _registered[library].add(cls)
    except Exception as e:  # Never stop an import
        warnings.warn(
            f"The objects of AeroSandbox are no trees of {library}, so its functions cannot take them: {e!r}",
            stacklevel=_user_stacklevel(),
        )


def _all_classes(cls: type[_T]) -> Iterator[type[_T]]:
    yield cls
    for subclass in cls.__subclasses__():
        yield from _all_classes(subclass)


_not_loaded = [library for library in _REGISTER if library not in sys.modules]


def _make(cls: type[_T]) -> _T:
    """
    Return a new object of a class, without calling `__init__()`. All objects are made here, also those that `load()` and
    `copy()` make: first, this registers all classes with JAX or PyTorch if it was imported since AeroSandbox.
    """
    # A lookup by name, not a test against all of `sys.modules`: `torch.compile` then guards on these names only, not on
    # the number of modules, which grows while it compiles (one recompile per call)
    for library in _not_loaded:
        if library in sys.modules:
            _register_libraries_loaded_since()
            break
    return object.__new__(cls)


def _register_libraries_loaded_since() -> None:
    """Register all classes with JAX or PyTorch if it was imported since AeroSandbox; see `AeroSandboxObject.__new__()`."""
    for library in _not_loaded[:]:
        if sys.modules.get(library) is not None:
            _register(library, _all_classes(AeroSandboxObject))
            _not_loaded.remove(library)


class _Default(Generic[_T]):
    """
    An input that, if not given (None), follows another value where it is read, such as an analysis's `xyz_ref`, which
    follows `airplane.xyz_ref`: `xyz_ref = _Default(lambda self: self.airplane.xyz_ref)` in the class.

    The object stores the input as given, None too, under its own name, so that only inputs are among its numbers (see
    `_to_tree()`), and an edit of the value that it follows shows. In a dataclass, the field's default is None.

    `==` compares the value that is read, unless `compared_as_given`: then the input as given, as for a part's
    `symmetric`, where None follows the parent part (which may be symmetric) and so differs from False.

    Its type is that of the value read, for type checkers: `x: _Default[float] = _Default(...)`; without one, any.
    """

    def __init__(self, default: Callable[[Any], Any], compared_as_given: bool = False) -> None:
        self.default = default
        self.compared_as_given = compared_as_given

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    @overload
    def __get__(self, obj: None, owner: type | None = None) -> None: ...
    @overload
    def __get__(self, obj: object, owner: type | None = None) -> _T: ...
    def __get__(self, obj: Any, owner: type | None = None) -> _T | None:
        if obj is None:  # On the class, as a dataclass reads the default
            return None
        value = obj.__dict__.get(self.name)
        return self.default(obj) if value is None else value

    def __set__(self, obj: Any, value: _T | None) -> None:
        obj.__dict__[self.name] = value


@functools.cache
def _followed_inputs(cls: type) -> tuple[str, ...]:
    """The inputs of a class that follow another value where not given (`_Default`, not compared as given)."""
    return tuple(
        k for k in dir(cls)
        if type(default := inspect.getattr_static(cls, k, None)) is _Default and not default.compared_as_given
    )  # fmt: skip


class _NoValue(AttributeError, ValueError):
    """
    A property has no value, as the reference area of an airplane without wings: an `AttributeError`, so that `hasattr()`
    is False and tools that look at all attributes work, and the `ValueError` it was.
    """

    def __setattr__(self, key: str, value: Any) -> None:
        if key != "name":  # Which Python sets, to add "Did you mean ...?" to the message: there is no such name here
            super().__setattr__(key, value)


class AeroSandboxFutureWarning(FutureWarning):
    """
    A warning about a change in a later version of AeroSandbox, so that it can be filtered alone.

    AeroSandbox 4.6 gives it where 5.0 behaves differently. Version 5 gives none, and keeps the class so that filters
    written for 4.6, such as `warnings.simplefilter("error", asb.AeroSandboxFutureWarning)`, still work.
    """


class AeroSandboxObject(ABC):
    """Abstract base class for all AeroSandbox objects.

    This class provides common functionality for AeroSandbox objects, including:

    - Value-based equality comparison (via ``__eq__``)
    - Serialization to/from disk (via ``save`` method and ``load`` function)
    - Copies that share nothing that can change (via ``copy``)
    - Trees of numbers for JAX and PyTorch: their functions, such as ``jax.grad()``
      and ``torch.vmap()``, take an object, and give one back

    In such a tree, numbers, arrays, tensors, and the unknowns of an ``Opti`` are the
    leaves, as in JAX. All else, such as strings, None, booleans, and functions, is
    fixed: it decides what a model is. So is all that is in the attributes that a
    class names in ``_decides_the_model``, such as counts, indices, options, and
    the exponents of the shapes of a ``KulfanAirfoil``, which its formulas can only
    use as plain numbers. The results that its methods keep on an object for later
    queries, which a class names in ``_results`` (such as those of an analysis's
    ``run()``), are not in its tree, so that a function of JAX or PyTorch flattens
    the same tree before and after a call that runs the object.

    AeroSandbox imports neither JAX nor PyTorch. It registers its classes with each
    when it is loaded, and an object is a tree for a library only if the library
    was imported before the object was made.

    All geometry objects (Airplane, Wing, Airfoil, etc.) and analysis objects
    inherit from this class.

    Notes
    -----
    This is an abstract class and cannot be instantiated directly. Subclasses
    must implement the ``__init__`` method.
    """

    _asb_metadata: dict[str, str] | None = None
    # Attributes whose contents are fixed, also numbers; see above. Those of the base classes count, too.
    _decides_the_model: tuple[str, ...] = ("analysis_specific_options",)
    # What methods keep on an object for later queries, which is not in its tree; see above. Those of the bases count, too.
    # `_asb_metadata` is what `save()` and `load()` keep, so that a loaded object has the tree of a fresh one.
    _results: tuple[str, ...] = ("_asb_metadata",)
    # The attributes with an underscore that are data, as a placed wing's turned axes: what `save()` writes besides the
    # public attributes and `_results`, and what `aerosandbox.load()` accepts. Those of the bases count, too. So a file
    # with another one, such as one that a later version renamed, raises an error, not loads what nothing reads.
    _private_data: tuple[str, ...] = ()
    # Old names of arguments and attributes, and what they are now (see `aerosandbox._renamed`); with those of the bases
    _old_names: dict[str, str | tuple[str, str]] = {}

    def __init_subclass__(cls, **kwargs):
        """Make each class a tree of numbers for JAX and PyTorch, if these are loaded, and let it take its old names."""
        super().__init_subclass__(**kwargs)
        _renamed.check_old_members(cls)
        if "_old_names" in vars(cls):
            _renamed.OLD_NAMES.update(cls._old_names)
        if "__init__" in vars(cls) and _renamed.old_names(cls):
            setattr(cls, "__init__", _renamed.old_arguments(cls.__init__))  # Its own signature stays, for type checkers
        for name, method in vars(cls).items():
            base = next(
                (vars(b)[name] for b in cls.__mro__[1:] if name in vars(b)), None
            )
            if base is not None:
                # Else, an override with `alpha` would get `alpha_deg` in its `**kwargs`
                _renamed.check_override(f"{cls.__name__}.{name}()", method, base)
        for library in _REGISTER:
            if sys.modules.get(library) is not None:
                _register(library, [cls])

    def __new__(cls, *args, **kwargs):
        """Create an object, but first check the names of the keyword arguments, and those given by name only."""
        if args:
            # Angles in degrees and options are given by name only; this error names them, which Python's does not
            by_position, by_name_only, _ = _renamed.get_rules(cls.__init__)
            by_position = by_position and by_position[1:]  # Without `self`
            _renamed.check_arguments(f"{cls.__name__}()", (by_position, by_name_only, {}), args, {})
            first = args[0]
            if (
                by_position
                and by_position[0] == "name"
                and (isinstance(first, (list, AeroSandboxObject)) or hasattr(first, "shape") and np.size(first) > 1)
            ):
                # Else, `asb.Wing([xsec_1, xsec_2])` would be a wing without cross-sections, named by a list. What can be a
                # name stays, as in 4.6: also a number, a tuple, or an array of one string.
                then = f", such as `{by_position[1]}=...`" if len(by_position) > 1 else ""
                raise TypeError(
                    f"{cls.__name__}(): the first argument is `name`, a `str`, not of type `{type(args[0]).__name__}`. Give the "
                    f"others by name{then}."
                )
        if kwargs:
            names, takes_others = _get_argument_names(cls)
            # The old names of the table of a class go to its `__init__`
            unexpected = [
                name for name in kwargs if name not in names and name not in _renamed.old_names(cls)
            ]
            if unexpected and (
                not takes_others or not _get_renamed(cls).keys().isdisjoint(unexpected)
            ):
                raise _unexpected_arguments_error(cls, unexpected)
        return _make(cls)

    @abstractmethod
    def __init__(self):
        """Initialize the AeroSandboxObject (abstract method)."""
        pass

    def __setattr__(self, name: str, value: Any) -> None:
        """
        Set an attribute, but store arrays of PyTorch and CasADi as ones that work together with NumPy's. Numbers stay as
        given, integers too; the leaves of the tree of an object are floats (see `_as_leaf()`).
        """
        if name != "__dict__":  # As in `x.__dict__ = sol(x.__dict__)`, which is stored as it is
            if _is_read_only(self):
                raise _renamed.with_guide(
                    AttributeError(f"Cannot set `{name}` of this {type(self).__name__}: {_READ_ONLY_MESSAGE}")
                )
            if name == "airplane" and isinstance(
                self, (ExplicitAnalysis, ImplicitAnalysis)
            ):
                # The one rule for all analyses: they get the airplane with its parts in airplane axes, placed once
                value = value._placed() if hasattr(type(value), "_placed") else value
            if name in _renamed.OLD_NAMES:
                # Else, `xsec.twist = 3` would add an attribute that nothing reads
                name = self._new_name(name)
            value = np.adopt(value)
        super().__setattr__(name, value)

    def __dir__(self) -> list[str]:
        return _renamed.without_old_members(self, super().__dir__())

    def __getattr__(self, name: str) -> Any:
        """Name the new name of an old name; Python calls this only for attributes that it did not find."""
        if name in _renamed.OLD_NAMES and (new := self._new_name(name)) != name:
            return getattr(self, new)
        # No property has a special name, and NumPy asks for many, such as `__array_interface__`
        if not (name.startswith("__") and name.endswith("__")):
            attribute = inspect.getattr_static(type(self), name, None)
            if hasattr(type(attribute), "__get__"):
                # A property that raised an `AttributeError` inside: show its own error
                return attribute.__get__(self, type(self))
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}",
            name=name,
            obj=self,
        )

    def _new_name(self, name: str) -> str:
        """
        Return the name of the attribute that an old name in the table of this class stands for, with a warning, or
        raise an error that names the new one; see `aerosandbox._renamed`. Other names stay.
        """
        new = _renamed.new_name(type(self), name)
        if new is not None:
            return new
        if name in _renamed.RENAMED:
            self._check_renamed(name)
        return name

    def _check_renamed(self, name: str) -> None:
        """
        Raise an `AttributeError` if this is the old name of an angle in degrees of this object (see `_get_renamed()`), or
        one of AeroSandbox's own objects stores its new name, as `Trim` stores `deflections_deg`. A user's own class may
        store both names.
        """
        new = _renamed.RENAMED[name]
        if name in _get_renamed(type(self)) or (new in self.__dict__ and _is_own_module(type(self).__module__)):
            raise _renamed.with_guide(
                AttributeError(_renamed.message(type(self).__name__, name, new, "attribute"), name=name, obj=self)
            )

    def __setstate__(self, state: dict) -> None:
        """
        Restore an object from a pickle or a copy, also one of an earlier version: angles in degrees had other names in
        AeroSandbox 4, other attributes are in the table of the class (see `aerosandbox._renamed`), and values that are now
        computed where they are used are dropped. Tensors are stored as `__setattr__()` stores them: a pickle has them as
        plain tensors.
        """
        renamed = _get_renamed(type(self))
        derived = _get_derived_attributes(type(self))
        self.__dict__.update(
            {renamed.get(k, k): np.adopt(v) for k, v in state.items() if k not in derived}
        )

    def __eq__(self, other):
        """Check if two AeroSandbox objects are value-equivalent.

        This provides a more sensible default for classes that represent
        physical objects than checking for memory equivalence. Comparison is
        done by checking if the two objects are of the same type and have
        identical ``__dict__`` contents. A NaN equals a NaN in the same place,
        and the ``opti`` of an analysis, which files do not keep, is left out.

        Parameters
        ----------
        other : object
            Another object to compare against.

        Returns
        -------
        bool
            True if the objects are equal (same type and identical attribute
            values), False otherwise.
        """
        if self is other:  # If they point to the same object in memory, they're equal
            return True

        if type(self) is not type(
            other
        ):  # If they are of different types, they cannot be equal
            return False

        def are_equal(a, b) -> bool:
            # Containers are compared item by item, since they may contain arrays.
            if isinstance(a, dict) and isinstance(b, dict):  # Such as results
                return a.keys() == b.keys() and all(are_equal(a[k], b[k]) for k in a)
            if type(a) is type(b) and isinstance(a, (list, tuple)):
                return len(a) == len(b) and all(are_equal(x, y) for x, y in zip(a, b))
            try:
                return _all_equal(a, b)
            except (ValueError, TypeError):
                # For example, NumPy raises a ValueError when comparing arrays
                # with non-broadcastable shapes; such attributes are not equal.
                return False

        def follows_a_value(obj, k: str) -> bool:
            default = inspect.getattr_static(type(obj), k, None)
            return type(default) is _Default and not default.compared_as_given

        def get_attributes(obj) -> dict[str, Any]:
            # The metadata is about the file that an object was saved to, not about the object, the flight path that a
            # `Trim` notes on its operating point is about the trim, and the `Opti` of an analysis is where it is solved,
            # which files, pickles and copies of one solved alone do not keep. An input that was not given counts as the
            # value that it follows (see `_Default`), also where an object of an earlier version (a file, a pickle) lacks it
            keys = [*obj.__dict__, *(k for k in _followed_inputs(type(obj)) if k not in obj.__dict__)]
            return {
                k: getattr(obj, k) if follows_a_value(obj, k) else obj.__dict__[k]
                for k in keys
                if k not in ("_asb_metadata", "_flight_path", "_opti")
            }

        return are_equal(get_attributes(self), get_attributes(other))

    @_renamed.renamed_arguments  # Names `allow_pickle` in its error for a 4.x call that gives it by position
    def save(
        self,
        filename: str | Path | None = None,
        verbose: bool = True,
        automatically_add_extension: bool = True,
        *,
        allow_pickle: bool = False,
    ) -> None:
        """Save the object to a ``.asb`` file, which ``aerosandbox.load()`` can read.

        The file is text (JSON) with the names and values of all attributes, so
        you can read it, compare two versions, and share it. Loading it gives an
        equal object (except for the ``opti`` of an analysis, which is not saved),
        also in another Python version or on another computer, and never runs code
        from the file.

        The file can store numbers, strings, booleans, None, NumPy arrays, lists,
        tuples, dictionaries, AeroSandbox objects, the ``analysis`` of a ``Trim``, and
        the spacing functions in ``aerosandbox.numpy`` (such as ``np.cosspace``) in
        attributes and options for these. It cannot store complex numbers, sets,
        other functions, objects of your own classes, or the analyses that run
        another program (``AVL``, ``MSES``, and ``XFoil``). See ``allow_pickle`` for
        these.

        Parameters
        ----------
        filename : str | Path | None, optional
            The filename to save this object to. Should be a ``.asb`` file.
            If None, uses the object's ``name`` attribute if available,
            otherwise defaults to "untitled".
        verbose : bool, optional
            If True, print a message to the console on successful save.
            Default is True.
        automatically_add_extension : bool, optional
            If True, automatically add the ``.asb`` extension to the filename
            if it has none. A ``filename`` with a dot, such as "wing v1.2", counts
            as having one, and stays as it is. Default is True.
        allow_pickle : bool, optional
            What to do if the object contains something that is not data, such as
            a function. If False (the default), raise an error. If True, save the
            object with the ``dill`` library instead. Loading such a file can run
            any code that its author put into it, so ``aerosandbox.load()`` also
            needs ``allow_pickle=True`` to read it. In another version of Python or
            AeroSandbox, it may not load, or load wrongly without an error (as an
            object whose internal attributes that version names otherwise).

        Returns
        -------
        None
            Writes the object to disk.

        Raises
        ------
        TypeError
            If the object contains something that is not data, and ``allow_pickle``
            is False. The message names the attribute.
        ValueError
            If the object contains CasADi expressions, such as optimization
            variables, and ``allow_pickle`` is False. Save the solved object
            instead: ``sol(airplane).save()``. (With ``allow_pickle=True``, CasADi
            can save them within ``with casadi.global_pickle_context():``, and load
            them within ``with casadi.global_unpickle_context():``.)

        Examples
        --------
        >>> wing = asb.Wing(name="Main Wing", symmetric=True)
        >>> wing.save("wing.asb")
        >>> asb.load("wing.asb", verbose=False) == wing
        True
        """
        if filename is None:
            try:
                filename = self.name
            except AttributeError:
                filename = "untitled"
            if automatically_add_extension and Path(filename).suffix != ".asb":
                filename = f"{filename}.asb"  # Also if the name contains a dot

        filename = _path(filename)

        if filename.suffix == "" and automatically_add_extension:
            filename = filename.with_suffix(".asb")

        import aerosandbox as asb
        from aerosandbox import _data_format

        metadata = {
            "asb_version": asb.__version__,
            "python_version": platform.python_version(),
        }
        try:
            contents = _data_format.dumps(self, metadata).encode()
        except (TypeError, ValueError) as e:
            if not allow_pickle:
                if isinstance(e, ValueError):
                    raise
                raise TypeError(
                    f"Cannot save this object as data, because {e}.\n"
                    f"To save it anyway, use `save(allow_pickle=True)`. Only `asb.load(allow_pickle=True)` can load "
                    f"such a file. That can run code, so others should only do it if they trust you."
                ) from e
            self._asb_metadata = metadata
            import dill  # Slow to load, so only when used

            contents = dill.dumps(self)

        if verbose:
            print(f"Saving {str(self)} to:\n\t{filename}...")

        _to_write(filename).write_bytes(contents)

    def copy(self) -> Self:
        """
        Return a copy of the object, which shares nothing that can change with it.

        Its lists, dictionaries, NumPy arrays, and the AeroSandbox objects in it are copies, too, so changing the copy, such
        as the chord of a cross-section of a copied wing, leaves the original as it is. The variables of an `Opti`,
        tensors of PyTorch, and arrays of JAX stay the same, so that the copy is part of the same optimization problem, and
        of the same graph of derivatives. So do the other things in it that are fixed, such as functions. A copy of an
        airplane that an analysis has (`analysis.airplane`) shares its parts, which are read-only; a copy of one of
        these parts can change.
        """
        _make(
            type(self)
        )  # Registers the classes with JAX and PyTorch if they were imported since
        return _copy(self, {})

    def deepcopy(self) -> Self:
        """Do the same as ``copy()``, which now copies all parts that can change.

        .. deprecated::
            Use ``copy()``.
        """
        warnings.warn(
            "`x.deepcopy()` is now the same as `x.copy()`, and works until version 6. Use `x.copy()`." + _renamed.guide(),
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        return self.copy()

    def substitute_solution(
        self,
        sol: OptiSol,
        inplace: bool = True,
    ):
        """Do the same as ``sol(self)``, the older way.

        .. deprecated::
            Use ``sol(x)``, which also works for lists and dictionaries of objects.

        Parameters
        ----------
        sol : OptiSol
            The solution of an optimization problem.
        inplace : bool, optional
            If True (the default), change this object. If False, return a new one.
        """
        import warnings

        warnings.warn(
            "`x.substitute_solution(sol)` is deprecated, and works until version 6. Use `x = sol(x)`." + _renamed.guide(),
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        solved = sol(self)
        if not inplace:
            return solved
        self.__dict__ = solved.__dict__


class _Batched(AeroSandboxObject):
    """
    An object whose inputs can be arrays, for a batch of items: their shapes broadcast together, as in NumPy, into the
    shape of the batch (in `torch.vmap()` and `jax.vmap()`, that of each case). `[i]` selects items as NumPy does in an
    array of that shape, and `len()` and iteration go along its first axis. An object without a batch is one item, as a
    0-d array: `[...]` and `[()]` give it, and so do `[0]` and `[-1]`; any other index raises an `IndexError`.
    """

    # The inputs whose values have axes of their own after those of the batch, such as a matrix for each item: how many
    _own_axes: dict[str, int] = {}

    @abstractmethod
    def _inputs(self) -> list[tuple[Any, str]]:
        """The inputs that can have a value for each item of the batch: (object, attribute name)."""

    def _shapes(self) -> tuple[list[tuple[Any, str]], list, list[tuple[tuple[int, ...], tuple[int, ...]]]]:
        """The inputs, their values, and the shape of the batch of each and that of its own axes."""
        inputs = self._inputs()
        values = [getattr(obj, name) for obj, name in inputs]
        shapes = []
        for (obj, name), value in zip(inputs, values):
            shape = value.shape if type(value) is np.ndarray else () if type(value) is float else np.shape(value)
            n = max(len(shape) - obj._own_axes.get(name, 0), 0)
            shapes.append((shape[:n], shape[n:]))
        return inputs, values, shapes

    def _batch_shape(self, of: tuple | None = None) -> tuple[int, ...]:
        """Return the shape of the batch: that of all inputs together, by NumPy's rule of broadcasting."""
        inputs, _, shapes = self._shapes() if of is None else of
        batches = [batch for batch, _ in shapes]
        distinct = set(batches) - {()}
        if len(distinct) <= 1:  # Quicker than NumPy, for the usual batch
            return tuple(distinct.pop()) if distinct else ()
        return _broadcast_batches(type(self).__name__, [(f"`{name}`", shape) for (_, name), shape in zip(inputs, batches)])

    def _map(self, f: Callable[[Any, tuple[int, ...], tuple[int, ...]], Any], of: tuple | None = None) -> Self:
        """Return a copy, with `f(x, batch, own)` for each input `x`, the shape of its batch, and that of its own axes."""
        inputs, values, shapes = self._shapes() if of is None else of
        new_values = [f(value, batch, own) for value, (batch, own) in zip(values, shapes)]
        # The copy takes the new NumPy arrays in place of the old ones, which it doesn't copy; the rest are set after
        copies: dict[int, Any] = {id(v): w for v, w in zip(values, new_values) if w is not v and type(v) is np.ndarray}
        _make(type(self))  # Registers the classes with JAX and PyTorch if they were imported since
        new = _copy(self, copies)
        for (obj, name), value, new_value in zip(inputs, values, new_values):
            if new_value is not value and type(value) is not np.ndarray:
                setattr(copies[id(obj)], name, new_value)
        return new

    def _map_inputs(self, f: Callable[[Any], Any], *, scalars: bool = False) -> Self:
        """Return a copy, with `f(x)` for each input `x` that has a batch. Scalars stay as they are, unless `scalars`."""
        return self._map(lambda x, batch, own: f(x) if scalars or batch else x)

    def __getitem__(self, index: Any) -> Self:
        """
        Return the items at an index, as NumPy selects them in an array of the batch's shape; e.g.,:

        >>> op_point = asb.OperatingPoint(velocity=20, alpha_deg=np.linspace(-5, 10, 16))
        >>> first_op_point = op_point[0]
        """
        return self._at(index, self._shapes())

    def _at(self, index: Any, of: tuple) -> Self:
        """The items at an index, with the inputs, values and shapes of `_shapes()`."""
        shape = self._batch_shape(of)
        if shape == ():
            try:
                if (
                    index is ...
                    or type(index) is tuple and not index
                    or not isinstance(index, (bool, np.bool_)) and operator.index(index) in (0, -1)
                ):
                    return self.copy()
            except TypeError:
                pass
            raise IndexError(
                f"This {type(self).__name__} is a single item, as its inputs are scalars: `[0]`, `[-1]`, `[...]` and "
                f"`[()]` give it, but not `[{index!r}]`."
            )
        index = index if isinstance(index, tuple) else (index,)
        _check_index(index, shape)

        def select(x, batch, own):
            if not batch:
                return x
            if type(x) is not np.ndarray:  # Also pandas, whose index would be its labels
                x = np.broadcast_to(x, shape + own)
            elif batch != shape:
                x = _numpy.broadcast_to(x, shape + own)
            item = x[index + (slice(None),) * len(own)]
            # A part of the array, which must not change with it: a copy, also of an `Opti`'s, whose parts see later writes
            if type(item) is np.ndarray:
                return item if item.flags.owndata else item.copy()
            return item.copy() if np.library_of(item) == "unsolved" else item

        return self._map(select, of)

    def __len__(self) -> int:
        """The length of the first axis of the batch, or 1 for an object without a batch."""
        shape = self._batch_shape()
        return shape[0] if shape else 1

    def __iter__(self) -> Iterator[Self]:
        """The items along the first axis of the batch, as `[i]` gives them; an object without a batch is one item."""
        of = self._shapes()
        shape = self._batch_shape(of)
        return (self._at(i, of) for i in range(shape[0] if shape else 1))


def _check_index(index: tuple, shape: tuple[int, ...]) -> None:
    """
    Raise NumPy's `IndexError` for an index outside of a batch of this shape, where JAX would take the nearest item. An
    index of tensors or other arrays, such as a traced one in `jax.jit()`, is left to their library.
    """
    if len(index) == 1 and type(index[0]) is int:  # The usual one, quickly
        if not -shape[0] <= index[0] < shape[0]:
            raise IndexError(f"index {index[0]} is out of bounds for axis 0 with size {shape[0]}")
        return
    plain = (int, bool, slice, type(None), type(...), np.integer, np.bool_)
    if all(
        isinstance(i, plain)
        or type(i) is np.ndarray
        or type(i) is list and all(isinstance(j, (int, np.integer, np.bool_)) for j in i)
        for i in index
    ):
        _numpy.broadcast_to(False, shape)[index]


@_renamed.renamed_arguments  # Names `allow_pickle` in its error for a 4.x call that gives it by position
def load(
    filename: str | Path,
    verbose: bool = True,
    *,
    allow_pickle: bool = False,
) -> AeroSandboxObject:
    """Load an AeroSandbox object from a ``.asb`` file.

    By default, this is safe for files that you do not trust: it only reads
    data, creates only AeroSandbox objects, and never runs code from the file.
    But a hostile file can still have any values, also of a wrong type or size: it
    can make loading it take all of your time or memory, and what you do with the
    object afterwards can fail, give wrong results, or use a file path that it names
    (as ``save()`` without a filename does with ``name``).

    Files from AeroSandbox 4.2 and earlier, and files saved with
    ``save(allow_pickle=True)``, are different: loading one can run any code that
    its author put into it. So these raise an error, unless you set
    ``allow_pickle=True``.

    Parameters
    ----------
    filename : str | Path
        The filename to load from. Should be a ``.asb`` file.
    verbose : bool, optional
        If True, print a message to the console on successful load.
        Default is True.
    allow_pickle : bool, optional
        If True, also load files that can run code (see above). Only use this for
        files that you made yourself, or got from someone you trust.
        Default is False.

    Returns
    -------
    AeroSandboxObject
        The object from the file.

    Raises
    ------
    ValueError
        If the file is damaged, needs a newer version of AeroSandbox, or can run
        code while ``allow_pickle`` is False.

    Warnings
    --------
    UserWarning
        If the AeroSandbox version used to save the file (or, for files that can
        run code, the Python version) differs from the current version, a warning
        is raised about potential compatibility issues.

    Examples
    --------
    Save an airplane, and load it again:

    >>> airplane.save("airplane.asb")
    >>> airplane = asb.load("airplane.asb")

    Convert all your files from AeroSandbox 4.2 and earlier in a folder:

    >>> from pathlib import Path
    >>> for file in Path("my_designs").glob("*.asb"):
    ...     asb.load(file, allow_pickle=True).save(file)
    """
    import aerosandbox as asb
    from aerosandbox import _data_format

    filename = _path(filename)
    contents = filename.read_bytes()

    is_data = contents.lstrip().startswith(b"{")  # No pickle starts like this.

    if is_data:
        try:
            obj, metadata = _data_format.loads(contents)
        except (
            ArithmeticError,
            AttributeError,
            LookupError,
            RecursionError,
            TypeError,
            ValueError,
        ) as e:
            reason = e if isinstance(e, ValueError) else f"it is damaged ({e!r})"
            raise _renamed.with_guide(ValueError(f"Cannot load '{filename}': {reason}.")) from e
        obj._asb_metadata = metadata
    elif allow_pickle:
        import dill  # Slow to load, so only when used

        obj = dill.loads(contents)
    else:
        error = ValueError(
            f"'{filename}' was saved with AeroSandbox 4.2 or earlier, or with `save(allow_pickle=True)`, or it is "
            f"not an AeroSandbox file.\n"
            f"Loading such a file can run any code that its author put into it. If you made it yourself, or trust "
            f"the person who did, use `asb.load(filename, allow_pickle=True)`.\n"
            f"To convert it to the safe format, `save()` the loaded object again."
        )
        raise _renamed.with_guide(error)

    # At this point, the object is loaded
    metadata = getattr(obj, "_asb_metadata", None)
    if metadata is None:
        warnings.warn(
            "This object was saved without metadata. This may cause compatibility issues.",
            stacklevel=_user_stacklevel(),
        )
        return obj

    # Check if the Python version is different
    if not is_data:
        try:
            saved_python_version = metadata["python_version"]
            current_python_version = platform.python_version()

            if (
                saved_python_version.split(".")[:2]
                != current_python_version.split(".")[:2]
            ):
                warnings.warn(
                    f"This object was saved with Python {saved_python_version}, but you are currently using Python {current_python_version}.\n"
                    f"This may cause compatibility issues.",
                    stacklevel=_user_stacklevel(),
                )

        except KeyError:
            warnings.warn(
                "This object was saved without Python version info metadata. This may cause compatibility issues.",
                stacklevel=_user_stacklevel(),
            )

    # Check if the AeroSandbox version is different
    try:
        saved_asb_version = metadata["asb_version"]

        if saved_asb_version != asb.__version__:
            warnings.warn(
                f"This object was saved with AeroSandbox {saved_asb_version}, but you are currently using AeroSandbox {asb.__version__}.\n"
                f"This may cause compatibility issues.",
                stacklevel=_user_stacklevel(),
            )

    except KeyError:
        warnings.warn(
            "This object was saved without AeroSandbox version info metadata. This may cause compatibility issues.",
            stacklevel=_user_stacklevel(),
        )

    if verbose:
        # Not `str(obj)`, which would run code on values that may be hostile
        print(f"Loaded {type(obj).__qualname__} from:\n\t{filename}")

    return obj


def _get_defaults_and_own_options(
    analysis: AeroSandboxObject, geometry_object: AeroSandboxObject
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Return the options that an analysis knows for an object, and those that the object has for the analysis: for its
    class, or else for the nearest of its bases, so that a subclass of `AeroBuildup` gets the options for `AeroBuildup`.
    """
    table = getattr(analysis, "default_analysis_specific_options", {})
    classes = type(geometry_object).__mro__
    defaults = next((table[cls] for cls in classes if cls in table), {})
    own = getattr(geometry_object, "analysis_specific_options", None) or {}
    return defaults, next((own[cls] for cls in type(analysis).__mro__ if cls in own), {})


def _check_options(
    analysis: AeroSandboxObject, geometry_object: AeroSandboxObject
) -> None:
    """Raise an error if an object has options for an analysis that the analysis does not know."""
    defaults, own = _get_defaults_and_own_options(analysis, geometry_object)
    unknown = [name for name in own if name not in defaults]
    if unknown:
        table = getattr(analysis, "default_analysis_specific_options", {})
        options = [f"for {cls.__name__}: {', '.join(table[cls])}" for cls in table]
        raise TypeError(
            f"{type(geometry_object).__name__} got unexpected option(s) for {type(analysis).__name__} in "
            f"`analysis_specific_options`: {', '.join(map(repr, unknown))}. The options of {type(analysis).__name__} are "
            f"{'; '.join(options) or 'none'}."
        )


class ExplicitAnalysis(AeroSandboxObject):
    """Base class for explicitly-solved analyses.

    An explicit analysis is one that can be computed directly from its inputs
    without requiring iteration or solving a system of equations. Examples
    include simple aerodynamic panel methods or lookup-table-based models.

    Using an analysis made from this class, such as ``AeroBuildup``, is stable.
    Subclassing it is experimental: its names, arguments and results may change in any 5.x release.

    A subclass can rely on what every ``AeroSandboxObject`` does (copies, ``save()``
    and ``load()``, ``sol(analysis)`` after an optimization, and trees of numbers for
    JAX and PyTorch), on errors that name the arguments of its ``__init__()`` for
    unknown or old ones, and on ``get_options()`` with
    ``default_analysis_specific_options``. The decorators with which AeroSandbox's own
    analyses take batches of operating points are private.

    Its attributes are stored as given, integers too. Under ``jax.jit()``, ``vmap()``,
    ``grad()`` and ``torch.func`` of the analysis itself, its integers are traced too,
    so a count that ``range()`` or a shape needs fails there: make the analysis inside
    the transformed function instead.

    This class provides the "analysis-specific options" feature, which allows
    geometry objects to be tagged with flags that change how different analyses
    act on them.

    Attributes
    ----------
    default_analysis_specific_options : dict[type, dict[str, Any]]
        Default values for analysis-specific options, keyed by geometry type.
        Subclasses should override this to specify their default options.

    Examples
    --------
    An example of what ``default_analysis_specific_options`` might look like
    for a vortex-lattice method aerodynamic analysis:

    >>> default_analysis_specific_options = {
    ...     asb.Airplane: dict(
    ...         profile_drag_coefficient=0
    ...     ),
    ...     asb.Wing: dict(
    ...         spanwise_resolution=12,
    ...         spanwise_spacing="cosine",
    ...         chordwise_resolution=12,
    ...         chordwise_spacing="cosine",
    ...     )
    ... }
    """

    default_analysis_specific_options: dict[type, dict[str, Any]] = {}

    def get_options(
        self,
        geometry_object: AeroSandboxObject,
    ) -> dict[str, Any]:
        """Retrieve analysis-specific options for a geometry object.

        Combine this analysis's default options for the given geometry type
        with any options declared on the geometry object itself. Geometry
        options override the analysis defaults.

        Parameters
        ----------
        geometry_object : AeroSandboxObject
            An instance of an AeroSandbox geometry object, such as an Airplane,
            Wing, etc. For this function to be useful, the geometry object
            should have ``analysis_specific_options`` defined. See the
            ``asb.Airplane`` constructor for an example.

        Returns
        -------
        dict[str, Any]
            A dictionary combining this analysis's default options with the
            geometry's declared options. Keys are option names (strings),
            and values are the option values.

        Raises
        ------
        TypeError
            If the geometry object declares an option for this analysis that
            is not in this analysis's defaults, unless it has no defaults at all.
        """
        if self.default_analysis_specific_options:
            _check_options(self, geometry_object)
        defaults, own = _get_defaults_and_own_options(self, geometry_object)
        return {**copy.deepcopy(defaults), **own}


def _forget_opti(x: Any, opti: Opti, seen: set[int] | None = None) -> None:
    """Let each analysis in a data structure that has `opti`, solved alone, keep no `Opti`, as after `asb.load()`."""
    seen = set() if seen is None else seen
    if id(x) in seen:
        return
    seen.add(id(x))
    if isinstance(x, ImplicitAnalysis) and x.__dict__.get("_opti") is opti:
        x.__dict__["_opti"] = None
    if isinstance(x, AeroSandboxObject):
        x = x.__dict__
    for item in x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else ():
        _forget_opti(item, opti, seen)


class ImplicitAnalysis(AeroSandboxObject):
    """Base class for implicitly-solved analyses.

    An implicit analysis requires solving a system of equations (e.g., via
    iteration or numerical optimization) to determine the solution. Examples
    include nonlinear aerodynamic solvers or coupled aerostructural analyses.

    This class provides infrastructure for working with AeroSandbox's ``Opti``
    optimization environment. Subclasses should use the ``@ImplicitAnalysis.initialize``
    decorator on their ``__init__`` methods.

    Writing your own is stable, as using one is, such as a flight condition with a wing bent by its own load (see the
    guide "One flight condition, written once"). A subclass can rely on what every ``AeroSandboxObject`` does, as
    ``ExplicitAnalysis`` lists, and on this, which ``@ImplicitAnalysis.initialize`` on its ``__init__()`` gives it:

    1. **In a problem, or alone.** ``__init__()`` takes ``opti`` by keyword (declare it, ``opti: Opti | None = None``,
       so that type checkers know it; ``__init__()`` itself gets None). With an ``Opti``, given or found from the
       variables among the arguments, ``self.opti`` is it, ``self.opti_provided`` is True, and the analysis only adds
       its unknowns and equations to it. Without one, the analysis makes its own, solves it after ``__init__()`` if it
       has variables, and its attributes are the solution's numbers; a solve that fails raises ``Opti.SolveError``.
       Then it keeps no ``Opti``: ``self.opti`` is a new, empty one, as after ``asb.load()``.
    2. **Checked with numbers.** In ``Opti.require(check_over=...)``, it runs with the numbers of the solution and
       solves itself at the points checked; where that fails, the point is missed, with the error as the reason.
    3. **Names.** Its variables and constraints are named after the scopes of ``Opti.named()`` that it is made in,
       as ``"glide[ratio=1.4]/twist"``. Made more than once in one problem, each goes in a scope of its own, so that
       the ``name`` of a constraint is given once, and records start each one.
    4. **Its own unknowns.** The design comes in through its arguments, as variables of the problem; what its
       ``__init__()`` declares is solved for, from the equations that it adds there. These unknowns are states, as
       those of ``Trim``: ``explain()`` lets them follow their equations, and ``Opti.analyze()`` solves for them with
       the design held. So declare there only what its own equations determine, as many equations as unknowns.
    5. **Derivatives** through it, by PyTorch and JAX, come from its equations, with nothing more to write. Under
       ``jax.jit()``, ``vmap()``, ``grad()`` and ``torch.func`` of the analysis itself, its integers are traced too, so
       a count that ``range()`` or a shape needs fails there: make the analysis inside the transformed function
       instead.
    6. **Copies.** ``copy()`` and ``copy.copy()`` work always; ``copy.deepcopy()`` and ``pickle``, once it is solved
       alone. In a problem, its ``Opti`` can't be copied: ``copy()`` gives a copy in the same problem, and the others
       raise a ``TypeError`` that says so. A file: ``save(allow_pickle=True)`` writes one of your own class, once it
       is solved alone, as for any class that is not AeroSandbox's own, and ``asb.load(allow_pickle=True)`` reads it.

    A batch, of speeds or masses that differ by numbers, is an array in one analysis where the analysis takes one;
    what differs in kind, or has unknowns of its own at each point, such as a bent wing, is one analysis for each.
    AeroSandbox's own analyses may solve in other ways, such as in ``run()``.

    So a subclass has derivatives with nothing more to write: by tensors of PyTorch and JAX, and
    by what ``np.gradient_of()`` differentiates by, also nested. Its own ``Opti`` then solves with
    numbers wherever they are evaluated, as at each iteration of an outer problem, and the
    derivatives of the solution come from its equations (see ``Opti.solve()``). With variables of
    an ``Opti`` among the arguments, the equations go into that problem, except where a
    ``np.gradient_of()`` differentiates by them: there, the analysis solves its own problem.

    Notes
    -----
    The key difference from ``ExplicitAnalysis`` is that implicit analyses
    require an optimization environment (``asb.Opti``) to solve. If the user
    doesn't provide one, a new one is created and the problem is solved
    automatically. If the user provides an existing ``Opti`` environment, the
    analysis is added to it but not solved (allowing multi-disciplinary coupling).
    """

    _private_data = ("_opti", "_opti_provided")  # `save()` writes no `Opti`, but None

    @staticmethod
    def initialize(init_method):
        """Decorate the ``__init__`` method of ImplicitAnalysis subclasses.

        This decorator ensures that every ImplicitAnalysis has an ``opti``
        property pointing to an optimization environment (``asb.Opti``), and gives the
        analysis what the class ``ImplicitAnalysis`` lists.

        Parameters
        ----------
        init_method : callable
            The ``__init__`` method to be decorated.

        Returns
        -------
        callable
            The wrapped ``__init__`` method with ``opti`` parameter handling.

        Examples
        --------
        >>> class MyAnalysis(ImplicitAnalysis):
        ...
        ...     @ImplicitAnalysis.initialize
        ...     def __init__(self):
        ...         self.a = self.opti.variable(init_guess=1)
        ...         self.b = self.opti.variable(init_guess=2)
        ...         self.opti.subject_to(self.a == self.b ** 2)

        Notes
        -----
        The decorator adds an optional ``opti`` parameter to the ``__init__``
        method:

        - If ``opti`` is not provided, a new ``asb.Opti`` environment is
          created, the analysis is solved, and results are substituted in-place.
        - If the arguments contain variables of an ``Opti``, that is the environment.
        - If ``opti`` is provided, the analysis is added to that environment
          but not solved (user must call ``opti.solve()`` later).

        A property ``opti_provided`` is also set to indicate which case applies.
        """

        @functools.wraps(init_method)
        def init_wrapped(self, *args, opti=None, **kwargs):
            if opti is None:
                opti = _find_in([args, kwargs], _get_opti)
            if opti is not None and _is_differentiated([args, kwargs]):
                opti = None  # Its own problem, whose solution has the derivatives (see `_is_differentiated()`)
            if opti is None:
                self.opti = Opti()
                self.opti_provided = False
            else:
                self.opti = opti
                self.opti_provided = True

            if self.opti_provided:
                with self.opti._adding_states():  # Its unknowns, as a `Trim`'s
                    init_method(self, *args, **kwargs)
            else:
                init_method(self, *args, **kwargs)

            if not self.opti_provided and self.opti.nx > 0:
                opti = self.opti
                sol = opti.solve(verbose=False)
                self.__dict__ = sol(self.__dict__)
                _forget_opti(self, opti)  # Its results are numbers now: no `Opti`, so that it can be copied and pickled

        # Its own module, not that of `__init__`: else, `dill` pickles it, in the class of a script, with a copy of the
        # globals of this module, and fails (`save(allow_pickle=True)`)
        init_wrapped.__module__ = __name__
        return init_wrapped

    def __getstate__(self) -> dict:
        """For `copy.deepcopy()` and `pickle`: an analysis solved alone keeps no `Opti`, as after `asb.load()`."""
        state = dict(self.__dict__)
        if not state.get("_opti_provided", True):
            state["_opti"] = None
        return state

    def save(self, *args, **kwargs) -> None:
        """Save the analysis to a file, without its optimization environment.

        See `AeroSandboxObject.save()` for the arguments. All results of a solved
        analysis are kept.
        """
        analysis = self.copy()
        for key, value in self.__dict__.items():
            if isinstance(value, (Opti, OptiSol)):
                setattr(analysis, key, None)
        super(ImplicitAnalysis, analysis).save(*args, **kwargs)

    class ImplicitAnalysisInitError(Exception):
        """Exception raised when an ImplicitAnalysis is not properly initialized.

        This error occurs when an ImplicitAnalysis subclass's ``__init__`` method
        was not decorated with ``@ImplicitAnalysis.initialize``.
        """

        def __init__(
            self,
            message="""
    Your ImplicitAnalysis object doesn't have an `opti` property!
    This is almost certainly because you didn't decorate your object's __init__ method with 
    `@ImplicitAnalysis.initialize`, which you should go do.
                     """,
        ):
            self.message = message
            super().__init__(self.message)

    @property
    def opti(self):
        """Return the optimization environment for this analysis.

        Returns
        -------
        Opti
            The ``asb.Opti`` optimization environment.

        Raises
        ------
        ImplicitAnalysisInitError
            If the ``__init__`` method was not decorated with
            ``@ImplicitAnalysis.initialize``.
        """
        try:
            if (
                self._opti is None
            ):  # If this analysis was loaded from a file; see `save()`
                self._opti = Opti()
            return self._opti
        except AttributeError:
            raise self.ImplicitAnalysisInitError()

    @opti.setter
    def opti(self, value: Opti):
        self._opti = value

    @property
    def opti_provided(self):
        """Return whether an ``Opti`` environment was provided by the user.

        Returns
        -------
        bool
            True if the user provided an ``Opti`` environment, False if one
            was created automatically.

        Raises
        ------
        ImplicitAnalysisInitError
            If the ``__init__`` method was not decorated with
            ``@ImplicitAnalysis.initialize``.
        """
        try:
            return self._opti_provided
        except AttributeError:
            raise self.ImplicitAnalysisInitError()

    @opti_provided.setter
    def opti_provided(self, value: bool):
        self._opti_provided = value
