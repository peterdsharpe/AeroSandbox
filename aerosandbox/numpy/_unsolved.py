"""
The unknowns of an `Opti`: arrays whose values are known only after `opti.solve()`.

An `Unsolved` array behaves as a NumPy array, but records what is done to it. It holds its value at the initial guess, so
NumPy itself decides every shape, index and error. NumPy's own protocols (`__array_ufunc__`, `__array_function__`) bring
each call here, so `import numpy as np` works, too. An engine, which the optimization layer provides (see `load_engine`),
turns the record into its own graph.

An `Unsolved` array owns its elements: `x[i] = 5` changes `x`, but no other array. Where NumPy would change another one,
too, there is an error: in `x[:3][0] = 5`, and in `y = x[:3]; x[0] = 5`, where `y` raises when something uses it (see
`_written`). The exception is `y = x; y += 1`, which leaves `x` as it is, as for numbers.
"""

import contextlib
import functools
import hashlib
import inspect
import itertools
import math
import operator
import string
import sys
import threading
import types
import warnings
import weakref
from collections.abc import Generator
from typing import TYPE_CHECKING, Any, Callable, Iterator, NoReturn, Self

import numpy as np

from aerosandbox._renamed import with_guide
from aerosandbox.numpy import _dispatch
from aerosandbox.numpy._dispatch import _libraries, library_of


def _no_engine() -> types.ModuleType:
    """
    Return the engine of `Opti`, the module that turns records into graphs of its library, CasADi. The numerics do not
    import the optimization layer above them: `aerosandbox.optimization._engine` puts its own function here when it is
    imported, and `import aerosandbox` imports it. The engine loads CasADi, so it is loaded only when something needs it.

    The numerics need from the engine `jacobian()` (for `gradient()`), `known_value()`, the graphs of their own
    `Operation`s (`make_interpolant()`, `solve_ode()`, `stop_derivatives()`), and, for matrices of CasADi that users mix
    in, `adopt()` and `to_casadi()`.
    """
    raise RuntimeError(
        "This needs the engine of `Opti`, but the optimization layer, `aerosandbox.optimization`, is not loaded."
    )


load_engine: Callable[[], types.ModuleType] = _no_engine


class NoValueYet(TypeError, RuntimeError):
    """Something needs the value of an unsolved array. (CasADi raised a `RuntimeError` in this case.)"""

    black_box: str | None = None  # The name of the `asb.black_box()` without derivatives of its own that raised it


NO_VALUE_HERE = (
    "This depends on a {}, which has no value here. Either there is no solution yet, or this belongs to another `Opti`, or "
    "it was added after `opti.solve()`."
)


class Node:
    """
    The result of `fn(*args, **kwargs)`, whose arrays are nodes, too; an input has `fn=None`. `inputs` are the nodes in
    `args` and `kwargs`, in their order, found once: these never change.
    """

    __slots__ = (
        "__weakref__", "_domains", "args", "fn", "inputs", "is_variable", "kwargs", "library", "matrix", "name",
        "redo", "translation", "value",
    )  # fmt: skip

    def __init__(
        self,
        value,
        fn=None,
        args: tuple = (),
        kwargs: dict | None = None,
        name: str | None = None,
        translation=None,
        inputs: list | None = None,
    ):
        self.value, self.fn, self.args, self.kwargs = value, fn, args, kwargs or {}
        self.name = name
        self.translation = translation  # What an engine made of it
        # Whether this is a variable of an `Opti`, and the library if it is an array of PyTorch or JAX. Both pass on to what
        # depends on it.
        self.is_variable, self.library = False, None
        # (`inputs`, if given, are those nodes, found by the caller already)
        self.inputs = tuple(nodes_of([self.args, self.kwargs]) if inputs is None else inputs)
        for node in self.inputs:
            self.is_variable |= node.is_variable
            self.library = self.library or node.library


if TYPE_CHECKING:

    class _Operators(np.lib.mixins.NDArrayOperatorsMixin):
        """
        The arithmetic of NumPy's mixin, as type checkers should see it for the arrays here and in `_dual.py`: each operator
        gives an array of the same class. The mixin's stubs say `Any`, and pyright keeps that type for an assignment in a
        subclass, such as `__add__ = _operator`, so each is declared here.
        """

        def __add__(self, other: Any) -> Self: ...
        def __radd__(self, other: Any) -> Self: ...
        def __iadd__(self, other: Any) -> Self: ...
        def __sub__(self, other: Any) -> Self: ...
        def __rsub__(self, other: Any) -> Self: ...
        def __isub__(self, other: Any) -> Self: ...
        def __mul__(self, other: Any) -> Self: ...
        def __rmul__(self, other: Any) -> Self: ...
        def __imul__(self, other: Any) -> Self: ...
        def __matmul__(self, other: Any) -> Self: ...
        def __rmatmul__(self, other: Any) -> Self: ...
        def __imatmul__(self, other: Any) -> Self: ...
        def __truediv__(self, other: Any) -> Self: ...
        def __rtruediv__(self, other: Any) -> Self: ...
        def __itruediv__(self, other: Any) -> Self: ...
        def __pow__(self, other: Any) -> Self: ...
        def __rpow__(self, other: Any) -> Self: ...
        def __ipow__(self, other: Any) -> Self: ...
        def __neg__(self) -> Self: ...
        def __pos__(self) -> Self: ...

else:
    _Operators = np.lib.mixins.NDArrayOperatorsMixin


class Unsolved(_Operators):
    """
    An array whose value is known only after `opti.solve()`.

    Its operators give unsolved arrays, comparisons too: `x > 0` is an array of unknown booleans, True where `x > 0`
    holds, which is what `opti.subject_to()` takes as a constraint.
    """

    __slots__ = ("node",)
    # So that pandas defers to these operators in `series + x`, as NumPy does through `__array_ufunc__()`. Otherwise
    # pandas would put the result into a series, which needs its values.
    __pandas_priority__ = 5000

    def __init__(self, node: Node):
        self.node = node

    def __array_namespace__(self, *, api_version=None):
        """Return the module with the functions for these arrays, as Python's array API standard asks."""
        import aerosandbox.numpy

        return aerosandbox.numpy

    def __neuralfoil__(self, inputs: list, model_size: str, include_boundary_layer: bool, **options):
        """
        NeuralFoil's outputs as one step, for its public functions with unsolved inputs: see `compute_neuralfoil`. Else
        NotImplemented, and NeuralFoil computes them in its own steps.
        """
        return compute_neuralfoil(inputs, model_size, include_boundary_layer, **options)

    def __reduce__(self):
        # By default, `pickle` refuses an object whose `__class__` is not its type
        return Unsolved, (self.node,)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs) -> Any:
        out = kwargs.pop("out", None)
        if out is not None:
            result = getattr(ufunc, method)(*inputs, **kwargs)
            _dispatch.invalidate(out[0], inputs)
            return result
        if method == "reduce" and ufunc in REDUCTIONS:
            kwargs.setdefault("axis", 0)
            return record(REDUCTIONS[ufunc], *inputs, **kwargs)
        if method == "accumulate" and ufunc in ACCUMULATIONS:
            kwargs.setdefault("axis", 0)
            return record(ACCUMULATIONS[ufunc], *inputs, **kwargs)
        if method != "__call__":
            raise TypeError(
                f"np.{ufunc.__name__}.{method}() does not work on unsolved arrays."
            )
        return record(ufunc, *map(as_array, inputs), **kwargs)

    def __array_function__(self, func, types, args, kwargs) -> Any:
        return record(func, *args, **kwargs)

    def _no_value(self, *_, hint: str = "", **__) -> NoReturn:
        error = NoValueYet(
            f"This needs a number, but {self!r} is known only after `opti.solve()`.\n"
            "In formulas, use `np.where()` instead of `if`, `np.maximum()` instead of `max()`, and `np.sin()` instead of "
            "`math.sin()`; join arrays with `np.stack()`. To see a value of the solution, use `sol(x)`." + hint
        )
        raise with_guide(error)  # As `if np.any(x < 0):`, which version 4 skipped

    def __bool__(self) -> NoReturn:
        hint = ""
        if self.node.fn in (np.less, np.less_equal, np.greater, np.greater_equal):  # As Python's `0 <= x <= 1` needs
            hint = (
                "\nFor `0 <= x <= 1`, write `opti.bounded(0, x, 1)`, or give the variable `lower=` and `upper=`."
            )
        self._no_value(hint=hint)

    __hash__ = object.__hash__

    def __array__(self, *_, **__):
        error = NoValueYet(
            f"NumPy cannot put {self!r} into one of its arrays. To join variables, write `np.stack([x, y])`, or use "
            "`import aerosandbox.numpy as np`, where `np.array([x, y])` works, too. To see a value of the solution, use "
            "`sol(x)`."
        )
        raise with_guide(error)  # As a function of plain NumPy, which took matrices of CasADi in version 4

    __float__ = __int__ = __index__ = __complex__ = __dlpack__ = item = tolist = _no_value
    device = "cpu"  # As the array API standard asks, and as array-api-compat says for NumPy's arrays

    def to_device(self, device, /, *, stream=None) -> "Unsolved":
        if device != "cpu":
            raise ValueError(f"An unsolved array is on the CPU, and cannot go to {device!r}.")
        return self

    __format__ = lambda self, spec: self._no_value() if spec else str(self)
    __round__ = lambda self, ndigits=0: np.round(self, ndigits)
    __copy__ = copy = lambda self: record(np.copy, self)
    __deepcopy__ = lambda self, memo: record(np.copy, self)

    def __MX__(self):
        """CasADi calls this if one of its own functions gets this array, such as `casadi.vertcat(x, y)`."""
        # CasADi 3.7 takes no reference to the result, so it must stay alive, or Python crashes
        self.node.matrix = load_engine().export(self)
        return self.node.matrix

    def __getitem__(self, i) -> "Unsolved":
        if is_unsolved(i):
            if any(
                np.asarray(j).dtype == bool
                for j in (value_of(i) if isinstance(i, tuple) else [value_of(i)])
            ):
                raise TypeError(
                    "Which elements this selects is known only after `opti.solve()`. Use `np.where()`."
                )
            return lookup(self, i)
        try:
            return record(operator.getitem, self, i)
        except IndexError as error:  # As `x[:, 0]` of a vector, which version 4 made a column
            with_guide(error)
            raise

    def __setitem__(self, i, new):
        if is_unsolved(i):
            raise TypeError(
                "Which elements this changes is known only after `opti.solve()`. Make a new array with `np.where()`: instead "
                "of `x[x > 1] = 0`, write `x = np.where(x > 1, 0, x)`."
            )
        sources = value_of([Unsolved(n) for n in nodes_of(self.node.args)])
        value = self.node.value
        if (type(value) is np.ndarray and id(value.base) in _written) or any(  # (A part of an array written into since)
            np.shares_memory(value, part)
            for source in sources  # The source of a part from `np.split()` is a list of parts
            for part in (source if isinstance(source, (list, tuple)) else [source])
        ):
            raise TypeError(
                "This array is a part of another one, and with NumPy's arrays, this would change both. Set the elements "
                "of the other one, as in `A[0, 1] = 5` instead of `A[0][1] = 5`, or make a copy first: `np.array(x)`."
            )
        old = self.node
        self.node = record(put, self, i, as_array(new)).node
        if type(value) is np.ndarray:
            _note_write(old, self.node, i)

    def fill(self, value) -> None:
        self[...] = value

    def sort(self, axis=-1) -> None:
        self[...] = np.sort(self, axis)

    def __len__(self) -> int:
        return len(self.node.value)

    def __iter__(self) -> Iterator["Unsolved"]:
        return (self[i] for i in range(len(self)))

    if not TYPE_CHECKING:  # Type checkers should still find a wrong name

        def __getattr__(self, name: str) -> NoReturn:
            """Python calls this only for names that it did not find, such as `x.numel()` of CasADi before version 5."""
            error = AttributeError(f"'Unsolved' object has no attribute {name!r}", name=name, obj=self)
            raise error if name.startswith("_") else with_guide(error)

    def __repr__(self) -> str:
        kind = self.node.name or (self.node.fn.__name__ if self.node.fn else "input")
        guess = np.array2string(np.asarray(self.node.value), precision=4, threshold=6)
        return f"<unsolved {kind}, shape {self.shape}, initially {guess}>"

    def astype(self, dtype, **_) -> "Unsolved":
        if np.dtype(dtype).kind not in "f":
            raise TypeError(
                f"Unsolved arrays contain floats, and cannot become {dtype}."
            )
        return self * 1.0  # A copy, and numbers instead of True and False

    if TYPE_CHECKING:  # What the lambdas here and the loops below give
        shape: tuple[int, ...]
        ndim: int
        size: int
        dtype: np.dtype
        T: "Unsolved"
        mT: "Unsolved"
        real: "Unsolved"
        flat: Iterator["Unsolved"]

        def _method(self, *args: Any, **kwargs: Any) -> "Unsolved": ...

        # The operators of `_Operators`, and these (each declared, for the reason there)
        def __floordiv__(self, other: Any) -> "Unsolved": ...
        def __rfloordiv__(self, other: Any) -> "Unsolved": ...
        def __ifloordiv__(self, other: Any) -> "Unsolved": ...
        def __mod__(self, other: Any) -> "Unsolved": ...
        def __rmod__(self, other: Any) -> "Unsolved": ...
        def __imod__(self, other: Any) -> "Unsolved": ...
        def __and__(self, other: Any) -> "Unsolved": ...
        def __rand__(self, other: Any) -> "Unsolved": ...
        def __iand__(self, other: Any) -> "Unsolved": ...
        def __or__(self, other: Any) -> "Unsolved": ...
        def __ror__(self, other: Any) -> "Unsolved": ...
        def __ior__(self, other: Any) -> "Unsolved": ...
        def __xor__(self, other: Any) -> "Unsolved": ...
        def __rxor__(self, other: Any) -> "Unsolved": ...
        def __ixor__(self, other: Any) -> "Unsolved": ...
        def __lt__(self, other: Any) -> "Unsolved": ...
        def __le__(self, other: Any) -> "Unsolved": ...
        def __gt__(self, other: Any) -> "Unsolved": ...
        def __ge__(self, other: Any) -> "Unsolved": ...
        # Element by element, as `ndarray.__eq__()` of NumPy, whose stubs say so the same way: not the bool of `object`
        def __eq__(self, other: Any) -> "Unsolved": ...  # ty: ignore[incompatible-method-override]
        def __ne__(self, other: Any) -> "Unsolved": ...  # ty: ignore[incompatible-method-override]
        def __abs__(self) -> "Unsolved": ...
        def __invert__(self) -> "Unsolved": ...

        sum = mean = max = min = prod = cumsum = cumprod = transpose = _method
        ravel = squeeze = swapaxes = diagonal = trace = repeat = take = _method
        clip = dot = all = any = round = std = var = conj = conjugate = _method
        searchsorted = flatten = compress = reshape = _method
        argmax = argmin = argsort = argpartition = nonzero = _no_value  # They raise
        __round__ = copy = __copy__ = __deepcopy__ = _method
    else:
        shape = property(lambda self: np.shape(self.node.value))
        ndim = property(lambda self: np.ndim(self.node.value))
        size = property(lambda self: np.size(self.node.value))
        dtype = property(lambda self: np.asarray(self.node.value).dtype)
        T = property(lambda self: np.transpose(self))
        mT = property(lambda self: np.matrix_transpose(self))
        real = property(lambda self: self)
        flat = property(lambda self: iter(np.ravel(self)))
        flatten = lambda self, order="C": np.ravel(self, order).copy()

        def compress(self, condition, axis=None):
            return np.compress(condition, self, axis)

        def reshape(self, *shape, **kwargs):
            return np.reshape(self, shape[0] if len(shape) == 1 else shape, **kwargs)

        def transpose(self, *axes):
            return np.transpose(self, axes[0] if len(axes) == 1 else axes or None)


for _name in (
    "sum mean max min prod cumsum cumprod ravel squeeze swapaxes diagonal trace repeat take clip dot all any round "
    "std var conj conjugate searchsorted argmax argmin argsort argpartition nonzero"
).split():
    setattr(
        Unsolved, _name, lambda self, *a, _f=getattr(np, _name), **k: _f(self, *a, **k)
    )


def _operator(operate):
    @functools.wraps(operate)
    def call_operator(self, other):
        if library_of(other) is None and np.asarray(other).dtype == object:
            return NotImplemented  # So Python asks the class of `other`
        return operate(self, other)

    return call_operator


def _in_place(operate):
    """
    `x += y` and the others: a new array, as for numbers, so `y = x; x += 1` leaves `y`. With NumPy's arrays, this
    writes all elements of `x`, so parts of it taken before raise where they are used, as after `x[...] = ...`.
    """

    @functools.wraps(operate)
    def call_in_place(self, other):
        old = self.node
        result = operate(self, other)
        # (Not of a part, as `row` in `row = A[0]; row += 1`, a view: `A` stays as it is, as in version 4)
        if type(result) is Unsolved and type(old.value) is np.ndarray and old.value.base is None:
            _note_write(old, result.node, ...)
        return result

    return call_in_place


for _name in "add sub mul matmul truediv floordiv mod pow and or xor".split():
    for _prefix in ("", "r"):
        _original = getattr(Unsolved, f"__{_prefix}{_name}__")
        setattr(Unsolved, f"__{_prefix}{_name}__", _operator(_original))
    setattr(Unsolved, f"__i{_name}__", _in_place(getattr(Unsolved, f"__{_name}__")))
for _name in "eq ne lt le gt ge".split():
    setattr(Unsolved, f"__{_name}__", _operator(getattr(Unsolved, f"__{_name}__")))


_libraries[Unsolved] = "unsolved"


def is_unsolved(x) -> bool:
    """Return whether `x` is, or contains, an unsolved array."""
    return library_of(x) == "unsolved"


class Operation:
    """
    A function that NumPy lacks, and that is a single step for an optimizer.

    `compute` gives its value for NumPy arrays, `to_casadi` its graph for matrices of CasADi, and `formula` does the same
    as `compute` with the functions of `aerosandbox.numpy` only, for PyTorch and JAX. `forward`, if given, does it for
    numbers with derivatives (see `_dual.py`), faster than `formula`.
    """

    def __init__(self, name: str, compute, to_casadi, formula=None, forward=None):
        self.__name__, self.compute, self.to_casadi = name, compute, to_casadi
        self.formula, self.forward = formula or compute, forward

    def __call__(self, *args):
        library = library_of(args)
        if library == "unsolved":
            return record(self, *args)
        if library is None:
            return self.compute(*args)
        if library == "dual" and self.forward is not None:
            return self.forward(*args)
        return self.formula(*args)


def put(x, i, new):
    """Return a copy of `x` with `x[i] = new`."""
    x = np.array(x, dtype=float)
    x[i] = new
    return x


def lookup(table, i):
    """Return `table[i]`, where the index `i` may be an unsolved array. (NumPy's `np.take()` does not pass that on.)"""
    return record(
        operator.getitem, table if isinstance(table, Unsolved) else np.asarray(table), i
    )


def tree(f, x):
    """Apply `f` to all arrays and numbers in lists, tuples and dictionaries."""
    if isinstance(x, (list, tuple)):
        items = [tree(f, i) for i in x]
        return type(x)(*items) if hasattr(x, "_fields") else type(x)(items)
    if isinstance(x, dict):
        return {k: tree(f, v) for k, v in x.items()}
    return f(x)


value_of = functools.partial(tree, lambda x: x.node.value if type(x) is Unsolved else x)


def _node_or_copy(x):
    if type(x) is Unsolved:
        return x.node
    # NumPy's arrays may change before an engine reads them
    return x.copy() if type(x) is np.ndarray else x


node_of = functools.partial(tree, _node_or_copy)


def as_array(x):
    """Turn a matrix of CasADi, or a list that contains unsolved arrays, into an array, as `np.array()` would."""
    if type(x) is Unsolved or not is_unsolved(x):
        return x
    if not isinstance(x, (list, tuple)):
        return adopt(x)
    items = [as_array(i) for i in x]
    return record(np.stack, items) if is_unsolved(items) else np.array(items)


# Types of arguments that are neither containers nor arrays of a library, nor nodes: the walks below take them at once
_LEAVES = {float, int, bool, np.float64, np.ndarray, str, slice, type(None), type(Ellipsis)}


def _values_and_nodes(x, inputs: list) -> tuple:
    """Return `value_of(x)` and `node_of(x)`, and add the nodes that `x` contains to `inputs` in their order, in one walk."""
    kind = type(x)
    if kind is Unsolved:
        inputs.append(x.node)
        return x.node.value, x.node
    if kind in _LEAVES:
        return x, _node_or_copy(x)
    if kind is Node:
        inputs.append(x)
        return x, x
    if isinstance(x, (list, tuple)):
        values, nodes = [], []
        for i in x:  # (Arrays and numbers at once: they are most items)
            if type(i) is Unsolved:
                value, node = i.node.value, i.node
                inputs.append(node)
            elif type(i) in _LEAVES:
                value, node = i, _node_or_copy(i)
            else:
                value, node = _values_and_nodes(i, inputs)
            values.append(value)
            nodes.append(node)
        if hasattr(x, "_fields"):
            return kind(*values), kind(*nodes)
        return kind(values), kind(nodes)
    if isinstance(x, dict):
        pairs = {k: _values_and_nodes(v, inputs) for k, v in x.items()}
        return {k: v for k, (v, _) in pairs.items()}, {k: n for k, (_, n) in pairs.items()}
    if kind.__module__ == "aerosandbox.numpy._dual":
        raise NoValueYet(
            "Numbers with derivatives of the first order, as `jacobian_of()` of numbers makes, cannot go into a formula "
            "with unknowns, such as of an `Opti` that solves: its solution needs derivatives of a higher order. Take "
            "`np.gradient_of()` by each input instead, or give a tensor of PyTorch or an array of JAX."
        )
    return x, _node_or_copy(x)


def _check_shapes(values):
    """
    Raise an error for a column and a vector of the same length, which CasADi's matrices took element by element: in the
    user's code, which version 4 may have written so. AeroSandbox's own lines combine batches by NumPy's rule on purpose,
    such as masses (3, 1) with speeds (3,), as they do with numbers.
    """
    shapes = [x.shape if type(x) is np.ndarray else np.shape(x) for x in values]
    for column in shapes:
        if len(column) == 2 and column[1] == 1 < column[0] and column[:1] in shapes and not _is_own_step():
            n = column[0]
            error = ValueError(
                f"An array of shape ({n}, 1) and one of shape ({n},) give one of shape ({n}, {n}) in NumPy, with all pairs "
                "of their elements. To go element by element, make the first one a vector, too: `x[:, 0]`. For all "
                "pairs, say so: `x[:, None] - y[None, :]`."
            )
            raise with_guide(error)


def _is_own_step() -> bool:
    """
    Whether the step that is recorded now is one of AeroSandbox's own lines: the first frame outside its array layer
    (`aerosandbox.numpy`), NumPy and the standard library is in one of its own modules, not the user's code or a test.
    """
    from aerosandbox._callers import _is_own_module

    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_globals.get("__name__", "")
        top = name.split(".")[0]
        if not ((_is_own_module(name) and name.startswith("aerosandbox.numpy")) or top == "numpy"
                or top in sys.stdlib_module_names):  # fmt: skip
            return _is_own_module(name)
        frame = frame.f_back
    return False


# All steps that something still refers to, by their function and arguments. Physics asks for the same things many times,
# such as the area of a wing, so more than half of its steps are repetitions. An engine gets each of them only once.
_steps = weakref.WeakValueDictionary()


def _weakly(x):
    """
    A weak reference to `x` if it takes one, for the keys of `_steps`: its steps hold their function and arguments, so
    these live as long as an entry. A key that held them would keep its step alive wherever they refer to the step, as
    the function of `call_later()` does through a solution of an `Opti` (and so the `Opti`, forever).
    """
    try:
        return weakref.ref(x)
    except TypeError:  # (Such as NumPy's functions, which live as long as NumPy)
        return x


def _key(x):
    """Return something to compare the arguments of two steps with. It is equal only if they are the same."""
    kind = type(x)
    if kind is Unsolved:
        return weakref.ref(x.node)  # Weakly, as all nodes in keys of `_steps`: see `_weakly()`
    if isinstance(x, (float, np.floating)):
        return kind, x, math.copysign(1, x)  # Since 0.0 == -0.0
    if isinstance(x, (list, tuple)):
        return kind, *map(_key, x)
    if kind is dict:
        return tuple((name, _key(value)) for name, value in x.items())
    if kind is slice:
        return kind, x.start, x.stop, x.step
    if isinstance(x, np.ndarray) and not x.dtype.hasobject:
        return kind, x.dtype, x.shape, hashlib.blake2b(x.tobytes()).digest()
    if x is None or x is Ellipsis or isinstance(x, (int, str, np.generic, type)):
        return kind, x
    return object()  # Equal to nothing else


def _with_tensors_and_key(x) -> tuple:
    """Return `tree(record_tensor, x)` and its `_key()`, in one walk; raise an error if a part in it is stale."""
    kind = type(x)
    if kind is Unsolved:
        if _written:
            _check_fresh(x.node)
        return x, weakref.ref(x.node)
    if kind in _LEAVES:
        return x, _key(x)
    if isinstance(x, (list, tuple)):
        items: list = []
        key: list[Any] = [kind]
        for i in x:  # (Arrays and numbers at once: they are most items)
            if type(i) is Unsolved:
                if _written:
                    _check_fresh(i.node)
                items.append(i)
                key.append(weakref.ref(i.node))
            elif type(i) in _LEAVES:
                items.append(i)
                key.append(_key(i))
            else:
                i, k = _with_tensors_and_key(i)
                items.append(i)
                key.append(k)
        return kind(*items) if hasattr(x, "_fields") else kind(items), tuple(key)
    if isinstance(x, dict):
        pairs = {k: _with_tensors_and_key(v) for k, v in x.items()}
        return {k: v for k, (v, _) in pairs.items()}, tuple((k, key) for k, (_, key) in pairs.items())
    if _libraries[kind] in ("torch", "jax"):
        x = record_tensor(x)
        return x, weakref.ref(x.node)
    return x, _key(x)


def record_tensor(x):
    """Return an array of PyTorch or JAX as an input that knows its value. Anything else stays."""
    if _libraries[type(x)] not in ("torch", "jax"):
        return x
    # The same tensor always gets the same node, which keeps it alive, so that no other one can get its id
    key = "tensor", id(x)
    node = _steps.get(key)
    if node is None:
        node = Node(value_of_tensor(x), args=(x,), name="tensor")
        node.library = _libraries[type(x)]
        _steps[key] = node
    return Unsolved(node)


def value_of_tensor(x) -> np.ndarray:
    """Return the present value of a tensor. (JAX knows it later if it traces a function. Until then, it is NaN.)"""
    return np.array(_dispatch.get_value(x), float)[()]


def record(fn, *args, **kwargs):
    """Return the result of a step as an unsolved array. If the same step was recorded before, it is the same node."""
    args = _dispatch.with_list_first(fn.__name__, args, kwargs)
    if not args and kwargs:  # As in `np.sum(a=x)`
        args = (kwargs.pop(next(iter(inspect.signature(fn).parameters))),)
    args, args_key = _with_tensors_and_key(args)
    kwargs, kwargs_key = _with_tensors_and_key(kwargs) if kwargs else ({}, ())
    key = _weakly(fn), args_key, kwargs_key
    node = _steps.get(key)
    if node is None or (_written and _is_stale(node.value)):  # (Through another array of the node written into: anew)
        result = _record_new(fn, args, kwargs)
        node = result.node if type(result) is Unsolved else result
        if type(node) is not Node:
            return node
        _steps[key] = node
    if isinstance(node.value, (list, tuple)):
        parts = [_get_part(node, i) for i in range(len(node.value))]
        kind = type(node.value)
        return kind(*parts) if hasattr(kind, "_fields") else kind(parts)
    return Unsolved(node)


def _get_part(node: Node, i: int) -> Unsolved:
    """Return one of several results of a step, such as `np.split()`."""
    key = operator.getitem, weakref.ref(node), i
    part = _steps.get(key)
    if part is None or (_written and _is_stale(part.value)):
        part = _steps[key] = Node(node.value[i], operator.getitem, (node, i))
    return Unsolved(part)


class _Writes:
    """The writes into one array, such as `A`: when each of its elements was last written, and where each write is."""

    __slots__ = ("times", "places", "last")

    def __init__(self, shape: tuple):
        self.times, self.places, self.last = np.zeros(shape, np.int64), {}, 0


# With NumPy's arrays, a write such as `A[0, 1] = 5` changes the parts of `A` taken before, such as `A[0]`, `A.T` or
# `A.reshape(-1)`, views of its memory. Here each write gives `A` a new value, so these keep the old one: a step, or `sol()`,
# that uses one where it shares an element written since raises (`_check_fresh()`), and one never used again costs nothing.
# This holds the values of arrays written into, whose views are such parts: by the `id()` of the NumPy array that owns the
# memory, a reference to it that takes the entry out once it is gone; where in that memory the elements of `A` are (the
# offset, shape and strides, in elements); the writes into `A`; and when this value was made (a count of the writes).
_written: dict[int, tuple["weakref.ref[np.ndarray]", tuple, _Writes, int]] = {}
_clock = itertools.count(1)
_OWN_FILES = {__file__}  # Of the arrays that note writes: the place of a write is the first frame outside them
# In each thread: while its `depth` is above 0, uses of such parts don't raise, in steps that AeroSandbox takes apart,
# which were made before the write
_old_steps = threading.local()


def _note_write(old: Node, new: Node, i) -> None:
    """Note the write of the elements `i` of the array of the node `old`, whose value is `new`'s now, in `_written`."""
    note_write(old.value, new.value, i)
    old.value = old.value.copy()  # So that what another array of this node takes later (the same formula) is new


def note_write(value: np.ndarray, new, i) -> None:
    """Note in `_written` that a write changed the elements `i` of an array whose value was `value`, now `new`."""
    owner = value.base if isinstance(value.base, np.ndarray) else value
    entry = _written.get(id(owner))
    if entry is None or entry[0]() is not owner:  # The first write into this array
        entry = _note_value(value, None, 0)
    writes, time = entry[2], next(_clock)
    frame = sys._getframe(1)
    while frame.f_code.co_filename in _OWN_FILES and frame.f_back is not None:  # As in `x.fill()`
        frame = frame.f_back
    writes.times[i] = writes.last = time
    writes.places[time] = frame.f_code.co_filename, frame.f_lineno
    if type(new) is np.ndarray and new.shape == value.shape:
        _note_value(new, writes, time)


def _note_value(value: np.ndarray, writes: _Writes | None, time: int) -> tuple:
    """Note in `_written` that `value` holds the elements of the array of `writes` (else new) from `time` on."""
    owner = value.base if isinstance(value.base, np.ndarray) else value
    size = value.itemsize
    offset = 0 if owner is value else (_address(value) - _address(owner)) // size  # (A write's own value is new)
    key = id(owner)
    entry = (
        weakref.ref(owner, lambda _: _written.pop(key, None)),
        (offset, value.shape, tuple(s // size for s in value.strides)),
        _Writes(value.shape) if writes is None else writes,
        time,
    )
    _written[key] = entry
    return entry


def _address(x: np.ndarray) -> int:
    """The address of the first element of an array."""
    return x.__array_interface__["data"][0]


def _in_map(map: np.ndarray, layout: tuple) -> np.ndarray:
    """The elements of `map`, one for each element of an owner of memory, at the places of a view with this `layout`."""
    offset, shape, strides = layout
    return np.lib.stride_tricks.as_strided(map[offset:], shape, [s * map.itemsize for s in strides])


def _is_stale(value) -> tuple[str, int] | None:
    """If `value` is a view of the values of an array that shares an element written since (see `_written`), where."""
    if type(value) is not np.ndarray or (entry := _written.get(id(value.base))) is None:
        return None
    ref, layout, writes, time = entry
    owner = ref()
    if owner is not value.base or writes.last <= time or not value.size:
        return None
    times = np.zeros(owner.size, np.int64)
    _in_map(times, layout)[...] = writes.times
    size = value.itemsize
    offset = (_address(value) - _address(owner)) // size
    latest = int(_in_map(times, (offset, value.shape, tuple(s // size for s in value.strides))).max())
    return writes.places[latest] if latest > time else None


class StalePartError(Exception):
    """
    A part of an array, taken before a write into that array changed its elements, is used (see `_written`). Of no
    class that the layers above catch around values, such as `TypeError`, so that no `sol(x)` of an object keeps it.
    """


def _check_fresh(node: Node) -> None:
    """Raise an error if this array is a part of another one taken before a write changed it (see `_written`)."""
    check_value(node.value)


def check_value(value) -> None:
    """Raise an error if this value is of a part of another array taken before a write changed it (see `_written`)."""
    place = _is_stale(value)
    if place is not None and not getattr(_old_steps, "depth", 0):
        raise StalePartError(
            f"This array is a part of another one, as `A[0]`, `A.T` or `A.reshape(-1)`, taken before a write into that "
            f"one ({place[0]}, line {place[1]}) changed its elements. With NumPy's arrays, the write would change this "
            f"one, too. Take the part after the write, or copy it before: `A[0].copy()`. (Two arrays of the same "
            f"formula, such as `a = x * 1.0` and `b = x * 1.0`, are one here: if you wrote into the other one, copy "
            f"this part as you take it.)"
        )


def check_fresh(x) -> None:
    """For `sol(x)`: raise an error if `x` is a part of another array taken before a write changed it (see `_written`)."""
    if _written and type(x) is Unsolved:
        _check_fresh(x.node)


@contextlib.contextmanager
def old_steps() -> Generator[None, None, None]:
    """Within this, steps made before a write that use its parts can be taken apart again (see `_old_steps`)."""
    _old_steps.depth = getattr(_old_steps, "depth", 0) + 1
    try:
        yield
    finally:
        _old_steps.depth -= 1


def _record_new(fn, args, kwargs):
    if fn in WRITERS or kwargs.get("out") is not None:
        raise TypeError(
            f"`np.{fn.__name__}()` cannot write its result into an array here. Use what it returns, or `x[i] = ...`."
        )
    if fn in INDICES:
        raise TypeError(
            f"`{path_of(fn)}()` gives positions, which are known only after `opti.solve()` and have no derivatives. For "
            "the position at the solution, use `sol(x)` as its input. For values, use `np.max()`, `np.min()`, `np.sort()`, "
            "`np.where()` or `np.interp()`."
        )
    if fn in REFUSED:
        raise NotImplementedError(
            f"`{path_of(fn)}()` {REFUSED[fn]}, so it cannot be in an optimization. For the value at the solution, use "
            "`sol(x)` as its input."
        )
    if type(fn) is np.ufunc and fn.__name__ in SPECIAL and fn is _special(fn.__name__):
        return SPECIAL[fn.__name__](*args, **kwargs)
    if fn in COMPOSITES:
        if fn not in LISTS:
            args = [np.array(x) if type(x) is list else x for x in map(as_array, args)]
            kwargs = {
                k: np.array(v) if type(v) is list else v for k, v in kwargs.items()
            }
        with (
            np.errstate(all="ignore"),
            contextlib.suppress(np.linalg.LinAlgError, NoValueYet),
        ):
            fn(*value_of(args), **value_of(kwargs))  # So NumPy checks the arguments
        result = COMPOSITES[fn](*args, **kwargs)
        if fn in SWITCHING_COMPOSITES:
            mark(result, [args, kwargs], path_of(fn), is_known=fn is np.sort)
        if result is not NotImplemented:
            return result
    inputs = []
    values, args = _values_and_nodes(args, inputs)
    kwvalues, kwargs = _values_and_nodes(kwargs, inputs) if kwargs else ({}, {})
    if fn is np.concatenate and any(np.ndim(x) == 0 for x in values[0]):
        error = ValueError(
            "`np.concatenate()` joins arrays, but got a single number. Put it into a list: `np.concatenate([[s], x])`."
        )
        raise with_guide(error)
    elementwise = fn is np.where or (isinstance(fn, np.ufunc) and fn is not np.matmul)
    if elementwise:
        _check_shapes(values)
    # (Steps that compute no numbers have no floating-point errors to hide, but a cast's, as in NumPy: most are moves.)
    with _QUIET if fn.__name__ in NO_ARITHMETIC else np.errstate(all="ignore"):
        try:
            value = fn(*values, **kwvalues)
        except np.linalg.LinAlgError:  # Singular at the initial guess
            matrix, *others = values
            regular = np.broadcast_to(np.eye(*np.shape(matrix)[-2:]), np.shape(matrix))
            value = fn(regular, *others) * np.nan
        except ValueError as error:
            if elementwise:  # Shapes that don't broadcast, as a matrix and a vector with an element for each row
                with_guide(error)
            raise
    if fn in ONLY_SHAPE:
        return value
    return Node(value, fn, args, kwargs, inputs=inputs)


# The results of functions that `opti.check()` tests as a whole for kinks, as `mark()` notes them: by their node, their
# name, their inputs, and whether their kinks are known and kept
units: "weakref.WeakKeyDictionary[Node, tuple[str, tuple, bool]]" = weakref.WeakKeyDictionary()


def mark(result, inputs, name: str, is_known: bool = False):
    """
    Note that `result` is that of a function of `inputs`, named `name`, which `opti.check()` tests as a whole where a step
    in it can kink or jump (so that a smooth one, such as `np.softmax()`, passes), or, if `is_known`, lists apart as a
    known kink of the library, such as its piecewise-linear geometry. Return `result`. This costs nothing for numbers.
    """
    if type(result) is Unsolved:
        units[result.node] = name, tuple(nodes_of(inputs)), is_known
    return result


def make_input(value, name: str) -> Unsolved:
    """Return an array that depends on nothing else."""
    return Unsolved(Node(np.array(value, float)[()], name=name))


_fixed = weakref.WeakSet()


def make_fixed(value, name: str) -> Unsolved:
    """
    Return an input that stands for its value everywhere, like a parameter that keeps it, but by which an engine can
    differentiate. So one record gives a formula and its derivatives by this input, see `jacobian()`.
    """
    x = make_input(value, name)
    _fixed.add(x.node)
    return x


def is_fixed(node: Node) -> bool:
    """Return whether this is an input of `make_fixed()`."""
    return node in _fixed


# The inputs that `gradient()` and `jacobian()` differentiate by, which stand for other arrays: a result never keeps them
_by_value = weakref.WeakSet()


def stands_for_value(node: Node) -> bool:
    """
    Return whether this input stands for a value while a `gradient()` or `jacobian()` differentiates by it, which belongs
    to no `Opti`: an `Opti` whose problem depends on one solves at its value, and at each other one that it takes where it
    is evaluated (see `call_later()`). An input of `make_fixed()` does so only while one differentiates by it: afterwards,
    it stays in the results, and a problem that they go into takes its value.
    """
    return node in _by_value or (node in _fixed and node in _differentiating)


ONLY_SHAPE = {
    np.shape,
    np.ndim,
    np.size,
    np.zeros_like,
    np.ones_like,
    np.empty_like,
    np.result_type,
    np.can_cast,
    np.iscomplexobj,
    np.iscomplex,
    np.isreal,
    np.isscalar,
}
# The steps that compute no numbers, but only move elements or give shapes. NumPy reports no floating-point errors of them,
# except in a cast to a narrower `dtype` (a join with `dtype=`, an `insert` into a float32 array), which warns as NumPy does.
NO_ARITHMETIC = _dispatch.MOVES | _dispatch.JOINS | {"broadcast_to", "broadcast_arrays"} | {f.__name__ for f in ONLY_SHAPE}
_QUIET = contextlib.nullcontext()
WRITERS = {np.copyto, np.put, np.putmask, np.place, np.fill_diagonal, np.put_along_axis}
REDUCTIONS = {
    np.add: np.sum,
    np.multiply: np.prod,
    np.maximum: np.max,
    np.minimum: np.min,
    np.fmax: np.nanmax,
    np.fmin: np.nanmin,
}


LISTS = {np.block}  # Their arguments stay lists


def accumulate_max(x, axis):
    return np.maximum.accumulate(x, axis)


def accumulate_min(x, axis):
    return np.minimum.accumulate(x, axis)


ACCUMULATIONS = {
    np.add: np.cumsum,
    np.multiply: np.cumprod,
    np.maximum: accumulate_max,
    np.minimum: accumulate_min,
}
INDICES = {
    np.argmax, np.argmin, np.argsort, np.argpartition, np.lexsort, np.nonzero, np.flatnonzero, np.argwhere, np.unique,
    np.unique_all, np.unique_counts, np.unique_inverse, np.unique_values, np.nanargmax, np.nanargmin,
}  # fmt: skip
# The functions that no formula of an optimization gives, and why
REFUSED = {
    **dict.fromkeys(
        [np.linalg.eig, np.linalg.eigh, np.linalg.eigvals, np.linalg.eigvalsh, np.linalg.svd, np.linalg.svdvals, np.linalg.qr],
        "needs a decomposition of a matrix, which CasADi does not have",
    ),
    np.linalg.matrix_rank: "gives a whole number, which has no derivatives",
    **dict.fromkeys([np.left_shift, np.right_shift], "shifts the bits of integers, and the unknowns are floats"),
}  # fmt: skip


def path_of(fn) -> str:
    """Return the name of a function with its module, as users write it, such as `np.linalg.vector_norm`."""
    name = fn.__name__
    if type(fn) is np.ufunc and getattr(np, name, None) is not fn and fn is _special(name):
        return f"scipy.special.{name}"
    return ("np.linalg." if "linalg" in (getattr(fn, "__module__", None) or "") else "np.") + name


def _special(name: str):
    """Return the function of `scipy.special` of this name, if SciPy has it loaded (it is slow to load, so only if used)."""
    return getattr(sys.modules.get("scipy.special"), name, None)

# Functions that are written with others, once, so that no engine has to know them.


def _root(x, n):
    """Return the nth root, but with a derivative of zero at zero, where it is infinite."""
    is_zero = x == 0
    return np.where(is_zero, 0, np.where(is_zero, 1, x) ** (1 / n))


def _norm(x, ord=None, axis=None, keepdims=False):
    axes = tuple(range(np.ndim(x))) if axis is None else axis
    axes = axes if isinstance(axes, tuple) else (axes,)
    if ord is None or (ord, len(axes)) in ((2, 1), ("fro", 2)):
        return _root(np.sum(x**2, axis=axes, keepdims=keepdims), 2)
    if len(axes) == 1 and ord == 0:
        return np.sum(x != 0, axis=axes, keepdims=keepdims)
    if len(axes) == 1 and not isinstance(ord, str) and np.isfinite(ord):
        return _root(np.sum(np.abs(x) ** ord, axis=axes, keepdims=keepdims), ord)
    if ord not in (1, -1, np.inf, -np.inf):
        raise NotImplementedError(
            f"The norm of a matrix with {ord=} needs its singular values, which CasADi does not have, so it cannot be in an "
            "optimization."
        )
    sizes = np.abs(x)
    if len(axes) == 2:
        sizes = np.sum(sizes, axis=axes[0 if abs(ord) == 1 else 1], keepdims=True)
    return (np.max if ord > 0 else np.min)(sizes, axis=axes, keepdims=keepdims)


def _diff(a, n=1, axis=-1, prepend=None, append=None):
    ends = [np.shape(a)[i] if i != axis % np.ndim(a) else 1 for i in range(np.ndim(a))]
    parts = [
        np.broadcast_to(x, ends) if np.ndim(x) == 0 else x
        for x in (prepend, a, append)
        if x is not None
    ]
    a = np.concatenate(parts, axis=axis) if len(parts) > 1 else a
    a = np.moveaxis(a, axis, 0) if np.ndim(a) > 1 else a
    for _ in range(n):
        a = a[1:] - a[:-1]
    return np.moveaxis(a, 0, axis) if np.ndim(a) > 1 else a


def _cross(a, b, axis=-1, axisa=None, axisb=None, axisc=None):
    axisa, axisb, axisc = (axis if i is None else i for i in (axisa, axisb, axisc))
    a, b = np.moveaxis(a, axisa, 0), np.moveaxis(b, axisb, 0)
    return np.stack(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        axis=axisc,
    )


def _clip(a, a_min=None, a_max=None, *, min=None, max=None):
    lower, upper = a_min if min is None else min, a_max if max is None else max
    a = a if lower is None else np.where(a < lower, lower, a)
    return a if upper is None else np.where(a > upper, upper, a)


def _dot(a, b):
    if np.ndim(a) == 0 or np.ndim(b) == 0:
        return a * b
    return np.tensordot(a, b, (-1, -2)) if np.ndim(b) > 2 else np.matmul(a, b)


def _matmul(a, b):
    if np.ndim(b) <= 2:  # One product of two matrices
        return NotImplemented
    if np.ndim(a) == 1:
        return np.matmul(a[None, :], b)[..., 0, :]
    return np.sum(a[..., None] * b[..., None, :, :], axis=-2)


def _einsum(subscripts, *operands, optimize=None):
    if not isinstance(subscripts, str):  # `np.einsum(a, [0, 1], b, [1, 2], [0, 2])`
        items = [subscripts, *operands]
        *terms, output = [
            "".join("..." if i is Ellipsis else string.ascii_letters[i] for i in x)
            for x in items[1::2] + [items[-1]] * (len(items) % 2)
        ] + ["?"] * (1 - len(items) % 2)
        subscripts = ",".join(terms) + ("" if output == "?" else f"->{output}")
        operands = items[: len(items) // 2 * 2 : 2]
    terms, arrow, output = subscripts.replace(" ", "").partition("->")
    terms = terms.split(",")

    ### Give the axes that "..." stands for letters, too
    spare = [c for c in string.ascii_letters if c not in subscripts]
    n_more = [np.ndim(x) - len(t) + 3 for x, t in zip(operands, terms) if "..." in t]
    more = "".join(spare[: max(n_more, default=0)])
    terms = [
        t.replace("...", more[len(more) - (np.ndim(x) - len(t) + 3) :])
        for x, t in zip(operands, terms)
    ]
    if not arrow:
        used = "".join(terms)
        output = "..." + "".join(
            sorted(c for c in {*used} if used.count(c) == 1 and c not in more)
        )
    output = output.replace("...", more)

    ### Multiply the arrays one after the other. Sum along an axis as soon as nothing else needs it.
    result, letters = None, ""
    for i, (x, term) in enumerate(zip(operands, terms)):
        while repeated := [c for c in term if term.count(c) > 1]:
            first, second = [n for n, c in enumerate(term) if c == repeated[0]][:2]
            x = np.diagonal(x, axis1=first, axis2=second)
            term = term[:first] + term[first + 1 : second] + term[second + 1 :]
            term += repeated[0]
        later = output + "".join(terms[i + 1 :])
        x, term = _sum_letters(x, term, letters + later)
        if result is None:
            result, letters = x, term
            continue
        result, letters = _sum_letters(result, letters, term + later)
        result, letters = _contract(result, letters, x, term, later)
    result, letters = _sum_letters(result, letters, output)
    return np.transpose(result, [letters.index(c) for c in output])


def _sum_letters(x, letters, needed):
    axes = tuple(i for i, c in enumerate(letters) if c not in needed)
    if not axes:
        return x, letters
    return np.sum(x, axis=axes), "".join(c for c in letters if c in needed)


def _contract(a, a_letters, b, b_letters, needed):
    """Multiply two arrays whose axes have letters, and sum along the axes that both have and that are not needed later."""
    size = dict(zip(a_letters + b_letters, np.shape(a) + np.shape(b)))
    both = [c for c in a_letters if c in b_letters]
    gone = [c for c in both if c not in needed]
    a_own, b_own = ([c for c in t if c not in both] for t in (a_letters, b_letters))
    a_shape = dict(zip(a_letters, np.shape(a)))
    if gone and gone == both and all(a_shape[c] == size[c] for c in both):
        a = np.transpose(a, [a_letters.index(c) for c in a_own + gone])
        b = np.transpose(b, [b_letters.index(c) for c in gone + b_own])
        rows, n, columns = (math.prod(size[c] for c in t) for t in (a_own, gone, b_own))
        product = np.matmul(np.reshape(a, (rows, n)), np.reshape(b, (n, columns)))
        letters = a_own + b_own
        return np.reshape(product, [size[c] for c in letters]), "".join(letters)
    letters = [c for c in needed if c in a_letters + b_letters]
    letters = [*dict.fromkeys(letters), *gone]
    a, b = (
        np.transpose(x, [t.index(c) for c in letters if c in t])[
            tuple(slice(None) if c in t else None for c in letters)
        ]
        for x, t in ((a, a_letters), (b, b_letters))
    )
    return _sum_letters(a * b, "".join(letters), needed)


def _tensordot(a, b, axes: Any = 2):
    n, m = np.ndim(a), np.ndim(b)
    if np.ndim(axes) == 0:
        axes = range(n - axes, n), range(axes)
    pairs = zip(*(np.atleast_1d(i) for i in axes))
    b_letters = list(range(n, n + m))
    for i, j in pairs:
        b_letters[j] = range(n)[i]
    kept = [i for i in range(n + m) if (i < n) != (i in b_letters)]
    return _einsum(a, range(n), b, b_letters, kept)


def _kron(a, b):
    n = max(np.ndim(a), np.ndim(b))
    a, b = (np.reshape(x, (1,) * (n - np.ndim(x)) + np.shape(x)) for x in (a, b))
    a_shape = [i for size in np.shape(a) for i in (size, 1)]
    b_shape = [i for size in np.shape(b) for i in (1, size)]
    return np.reshape(
        np.reshape(a, a_shape) * np.reshape(b, b_shape),
        [i * j for i, j in zip(np.shape(a), np.shape(b))],
    )


def _sort(a, axis=-1, kind=None, *, stable=None):
    """
    Sort by comparing pairs in a fixed order (Batcher's network), so that the formula is right for any values.

    The derivatives are those of the elements that end up at each place. They jump where two elements are equal.
    """
    x = np.ravel(a) if axis is None else np.moveaxis(a, axis, 0)
    n = len(x)
    p = top = 2 ** math.ceil(math.log2(max(n, 2))) // 2
    while p > 0:
        q, r, d = top, 0, p
        while True:
            low = np.array([i for i in range(n - d) if i & p == r], int)
            if len(low):
                others = np.setdiff1d(np.arange(n), [low, low + d])
                a, b = x[low], x[low + d]
                is_later = (b < a) | np.isnan(a)  # NaN goes last, as in NumPy
                x = np.concatenate([np.where(is_later, b, a), np.where(is_later, a, b), x[others]])
                x = x[np.argsort(np.concatenate([low, low + d, others]))]
            if q == p:
                break
            d, q, r = q - p, q // 2, p
        p //= 2
    return x if axis is None else np.moveaxis(x, 0, axis)


def _quantile(a, q, axis=None, keepdims=False, *, ignore_nan=False):
    axes = range(np.ndim(a)) if axis is None else np.atleast_1d(axis) % np.ndim(a)
    kept = [i for i in range(np.ndim(a)) if i not in axes]
    shape = [np.shape(a)[i] for i in kept]
    n = math.prod(np.shape(a)[i] for i in axes)
    x = np.reshape(np.transpose(a, [*axes, *kept]), (n, *shape))
    x = _sort(x, axis=0)
    if ignore_nan:
        # Of the elements that are not NaN, which `_sort()` puts last; how many there are is known only after a solve.
        # So each element gets its weight by its distance to the place of `q` among them.
        count = np.sum(~np.isnan(x), axis=0)
        place = np.reshape(q, np.shape(q) + (1,) * np.ndim(x)) * (count - 1)
        numbers = np.reshape(np.arange(n), (1,) * np.ndim(q) + (n,) + (1,) * len(kept))
        weights = np.maximum(0, 1 - np.abs(numbers - place))
        result = np.sum(weights * np.where(np.isnan(x), 0, x), axis=np.ndim(q))
        result = np.where(count == 0, np.nan, result)
    else:
        place = np.asarray(q) * (len(x) - 1)
        below = np.floor(place).astype(int)
        weight = (place - below).reshape(np.shape(q) + (1,) * len(kept))
        result = (1 - weight) * x[below] + weight * x[np.ceil(place).astype(int)]
        result = np.where(np.isnan(x[-1]), np.nan, result)  # NaN if one is, as in NumPy: `_sort()` puts it last
    if keepdims:
        shape = [1 if i in axes else n for i, n in enumerate(np.shape(a))]
        result = np.reshape(result, (*np.shape(q), *shape))
    return result


def _apply_along_axis(func1d, axis, arr, *args, **kwargs):
    x = np.moveaxis(arr, axis, 0)
    columns = np.reshape(x, (len(x), -1))
    results = [
        as_array(func1d(columns[:, i], *args, **kwargs))
        for i in range(columns.shape[1])
    ]
    shape = np.shape(results[0])
    result = np.reshape(np.stack(results, axis=-1), shape + np.shape(x)[1:])
    axis = axis % np.ndim(arr)
    return np.moveaxis(result, range(len(shape)), range(axis, axis + len(shape)))


def _average(a, axis=None, weights=None, *, keepdims=False):
    if weights is None:
        return _mean(a, axis, keepdims=keepdims)
    if np.shape(weights) != np.shape(a):
        if axis is None:  # As NumPy
            raise TypeError("Axis must be specified when shapes of a and weights differ.")
        weights = np.reshape(weights, [-1 if i == axis % np.ndim(a) else 1 for i in range(np.ndim(a))])  # fmt: skip
    total = np.sum(weights * np.ones(np.shape(a)), axis=axis, keepdims=keepdims)
    return np.sum(a * weights, axis=axis, keepdims=keepdims) / total


def _convolve(a, v, mode="full"):
    n, m = np.size(a), np.size(v)
    numbers = np.arange(n + m - 1)[:, None] - np.arange(n)
    inside = (numbers >= 0) & (numbers < m)
    result = np.where(inside, np.ravel(v)[np.clip(numbers, 0, m - 1)], 0) @ np.ravel(a)
    length = {"full": n + m - 1, "same": max(n, m), "valid": abs(n - m) + 1}[mode]
    start = (n + m - 1 - length) // 2
    return result[start : start + length]


def _cov(m, y=None, rowvar=True, bias=False, ddof=None):
    m, *others = [
        np.reshape(x, (1, -1)) if np.ndim(x) < 2 else x if rowvar else np.transpose(x)
        for x in (m, y)
        if x is not None
    ]
    m = np.concatenate([m, *others]) if others else m
    m = m - _mean(m, 1, keepdims=True)
    ddof = (0 if bias else 1) if ddof is None else ddof
    return np.squeeze(m @ np.transpose(m)) / (np.shape(m)[1] - ddof)


def _corrcoef(x, y=None, rowvar=True):
    covariance = _cov(x, y, rowvar)
    sizes = np.diagonal(covariance) ** 0.5
    return covariance / (sizes[:, None] * sizes[None, :])


def _meshgrid(*xi, copy=True, sparse=False, indexing="xy"):
    order = list(range(len(xi)))
    if indexing == "xy":
        order[:2] = order[:2][::-1]
    shapes = [[1] * len(xi) for _ in xi]
    for x, shape, i in zip(xi, shapes, order):
        shape[i] = np.size(x)
    result = [np.reshape(x, shape) for x, shape in zip(xi, shapes)]
    return result if sparse else _broadcast_arrays(*result)


def _broadcast_arrays(*args, subok=False):
    shape = np.broadcast_shapes(*map(np.shape, args))
    return tuple(np.broadcast_to(x, shape) for x in args)


def _block(arrays):
    def depth(x):
        return 1 + depth(x[0]) if isinstance(x, list) else 0

    def leaves(x):
        return [leaf for i in x for leaf in leaves(i)] if isinstance(x, list) else [x]

    n = max(depth(arrays), *(np.ndim(x) for x in leaves(arrays)))

    def join(x, axis):
        if isinstance(x, list):
            return np.concatenate([join(i, axis + 1) for i in x], axis=axis)
        return np.reshape(x, (1,) * (n - np.ndim(x)) + np.shape(x))

    return join(arrays, n - depth(arrays))


def _matrix_power(a, n):
    if n < 0:
        a, n = np.linalg.inv(a), -n
    if n == 0:
        return np.broadcast_to(np.eye(np.shape(a)[-1]), np.shape(a))
    half = _matrix_power(a, n // 2) if n > 1 else None
    square = a if half is None else half @ half
    return square @ a if n > 1 and n % 2 else square


def _slogdet(a):
    det = np.linalg.det(a)
    return np.sign(det), np.log(np.abs(det))


def _interp_plain(x, xp, fp):
    return np.interp(x, xp, fp)


def _interp(x, xp, fp, left=None, right=None, period=None):
    if period is not None and type(xp) is not Unsolved:
        period = np.abs(period)
        x, xp = np.mod(x, period), np.mod(xp, period)
        order = np.argsort(xp)
        xp, fp = xp[order], lookup(fp, order)
        xp = np.concatenate([xp[-1:] - period, xp, xp[:1] + period])
        fp = np.concatenate([fp[-1:], fp, fp[:1]])
        return record(_interp_plain, x, xp, fp)
    if period is not None:
        # Find the closest points below and above each `x`, so that the order of `xp` does not matter
        x, xp = _pairs(x, xp)
        below = np.mod(x - xp, np.abs(period))
        above = np.abs(period) - below
        weights = []
        for distance in (below, above):
            is_closest = distance == np.min(distance, axis=-1, keepdims=True)
            weights.append(is_closest / np.sum(is_closest, axis=-1, keepdims=True))
        below, above = np.min(below, axis=-1), np.min(above, axis=-1)
        f_below, f_above = (np.sum(w * fp, axis=-1) for w in weights)
        return (f_below * above + f_above * below) / (below + above)
    f = record(_interp_plain, x, xp, fp)
    f = f if left is None else np.where(x < xp[0], left, f)
    return f if right is None else np.where(x > xp[-1], right, f)


def _linspace(start, stop, num=50, endpoint=True):
    start, stop = np.expand_dims(start, 0), np.expand_dims(stop, 0)
    f = np.linspace(0, 1, num, endpoint).reshape(
        -1, *[1] * (max(start.ndim, stop.ndim) - 1)
    )
    return (1 - f) * start + f * stop


def _count(a, total, axis, keepdims, where):
    """Return how many elements of `a` gave each of the sums `total`: those where `where` is true."""
    if where is True:
        return np.size(a) / max(np.size(total), 1)
    return np.sum(np.broadcast_to(where, np.shape(a)), axis=axis, keepdims=keepdims)


# (These and the other formulas compute in float64, whatever `dtype` asks, as `astype()` does.)
def _mean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    total = np.sum(a if where is True else np.where(where, a, 0), axis=axis, keepdims=keepdims)
    return total / _count(a, total, axis, keepdims, where)


def _trapezoid(y, x=None, dx=1.0, axis=-1):
    y = np.moveaxis(y, axis, -1)
    if x is not None:
        dx = _diff(np.moveaxis(x, axis, -1) if np.ndim(x) > 1 else x)
    return np.sum(dx * (y[..., 1:] + y[..., :-1]) / 2, axis=-1)


def _polyval(p, x):
    y = 0 * x
    for i in range(len(p)):
        y = y * x + p[i]
    return y


def _round(a, decimals=0):
    a = a * 10.0**decimals
    up = np.floor(a + 0.5)
    is_odd = up != 2 * np.floor(up / 2)
    # In the middle between two numbers, NumPy takes the even one
    return np.where((up - a == 0.5) & is_odd, up - 1, up) / 10.0**decimals


def _nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
    largest = np.finfo(float).max
    x = np.where(np.isnan(x), nan, x)
    x = np.where(x == np.inf, largest if posinf is None else posinf, x)
    return np.where(x == -np.inf, -largest if neginf is None else neginf, x)


def _logaddexp(a, b):
    # Both cases have the same derivatives where `a == b`
    is_larger, difference = a > b, a - b
    larger = b + np.where(is_larger, difference, 0)
    return larger + np.log1p(np.exp(np.where(is_larger, -difference, difference)))


def _isclose(a, b, rtol=1e-05, atol=1e-08):
    return np.abs(a - b) <= atol + rtol * np.abs(b)


def _var(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, mean=None, correction=None):
    mean = _mean(a, axis, keepdims=True, where=where) if mean is None else mean
    squares = (a - mean) ** 2
    total = np.sum(squares if where is True else np.where(where, squares, 0), axis=axis, keepdims=keepdims)
    left = _count(a, total, axis, keepdims, where) - (ddof if correction is None else correction)
    if isinstance(left, (int, float, np.number)) and left <= 0:  # As NumPy: inf, or NaN for no spread
        warnings.warn("Degrees of freedom <= 0 for slice", RuntimeWarning, stacklevel=3)
    return total / np.maximum(left, 0)


def _vector_norm(x, /, *, axis=None, keepdims=False, ord=2):
    axes = tuple(range(np.ndim(x))) if axis is None else axis if isinstance(axis, tuple) else (axis,)
    if ord in (np.inf, -np.inf):
        return (np.max if ord > 0 else np.min)(np.abs(x), axis=axes, keepdims=keepdims)
    if ord == 0:
        return np.sum(x != 0, axis=axes, keepdims=keepdims)
    return _root(np.sum(x**2 if ord == 2 else np.abs(x) ** ord, axis=axes, keepdims=keepdims), ord)


def _cumulative_sum(x, /, *, axis=None, dtype=None, include_initial=False):
    axis = 0 if axis is None else axis
    total = np.cumsum(x, axis=axis)
    if not include_initial:
        return total
    shape = list(np.shape(total))
    shape[axis] = 1
    return np.concatenate([np.zeros(shape), total], axis=axis)


def _pad(a, pad_width, mode="constant", constant_values=0):
    if mode not in ("constant", "edge", "reflect", "symmetric", "wrap"):
        raise NotImplementedError(f"np.pad() with {mode=}")
    numbers = np.arange(np.size(a)).reshape(np.shape(a))
    kwargs: dict[str, Any] = {"constant_values": -1} if mode == "constant" else {}
    numbers = np.pad(numbers, pad_width, mode, **kwargs)
    return np.where(numbers < 0, constant_values, np.ravel(a)[numbers])


def _pairs(x, xp):
    """Reshape an array and a table, so that a formula with both gives all pairs, along a new last axis."""
    return np.expand_dims(x, -1), np.reshape(xp, (1,) * np.ndim(x) + (-1,))


def _searchsorted(a, v, side="left"):
    v, a = _pairs(v, a)
    return np.sum(a < v if side == "left" else a <= v, axis=-1)


def _digitize(x, bins, right=False):
    side = "left" if right else "right"
    first, *_, last = np.append(_dispatch.get_value(bins), 0)[[0, -2]]
    if first > last:  # The bins fall
        return np.size(bins) - _searchsorted(np.ravel(bins)[::-1], x, side)
    return _searchsorted(bins, x, side)


def _ignore_nan(reduce, neutral, combine):
    """NumPy's `reduce` of the elements not NaN, and of `where`; `combine` takes `initial` into the result."""

    def apply(a, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=True):
        known = _not_nan(a, where)
        result = reduce(np.where(known, a, neutral), axis=axis, keepdims=keepdims)
        if initial is not None:
            return combine(result, initial)
        if np.isfinite(neutral):
            return result
        return np.where(np.any(known, axis=axis, keepdims=keepdims), result, np.nan)  # NaN where all are

    return apply


def _trunc(x):
    return np.sign(x) * np.floor(np.abs(x))


def _not_nan(a, where=True):
    """Where `a` is not NaN, and `where` is true."""
    return ~np.isnan(a) if where is True else ~np.isnan(a) & where


def _nanvar(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, mean=None, correction=None):
    ddof, known = ddof if correction is None else correction, _not_nan(a, where)
    # (Without NaN in what is left out, so that none comes into derivatives of PyTorch)
    variance = _var(np.where(known, a, 0), axis, ddof=ddof, keepdims=keepdims, where=known, mean=mean)
    return np.where(_count(a, variance, axis, keepdims, known) > ddof, variance, np.nan)  # NaN without enough elements


COMPOSITES: dict[Any, Callable[..., Any]] = {
    np.linspace: _linspace,
    np.logspace: lambda a, b, num=50: 10 ** _linspace(a, b, num),
    np.geomspace: lambda a, b, num=50: a * np.exp(_linspace(0, np.log(b / a), num)),
    np.linalg.norm: _norm, np.diff: _diff, np.cross: _cross, np.clip: _clip, np.dot: _dot, np.interp: _interp,
    np.pad: _pad, np.searchsorted: _searchsorted, np.mean: _mean, np.polyval: _polyval, **dict.fromkeys([np.round, np.around, np.rint], _round), np.trapezoid: _trapezoid,
    np.isclose: _isclose, np.allclose: lambda *a, **k: np.all(_isclose(*a, **k)),
    np.var: _var, np.std: lambda *a, **k: _root(_var(*a, **k), 2),
    np.outer: lambda a, b: np.reshape(a, (-1, 1)) * np.reshape(b, (1, -1)),
    np.inner: lambda a, b: a * b if np.ndim(a) == 0 or np.ndim(b) == 0 else _tensordot(a, b, (-1, -1)),
    np.matmul: _matmul, np.einsum: _einsum, np.tensordot: _tensordot, np.kron: _kron,
    **dict.fromkeys([np.vecdot, np.linalg.vecdot], lambda a, b, axis=-1: np.sum(np.moveaxis(a, axis, -1) * np.moveaxis(b, axis, -1), axis=-1)),
    np.linalg.vector_norm: _vector_norm,
    np.linalg.matrix_norm: lambda x, /, *, keepdims=False, ord="fro": _norm(x, ord, (-2, -1), keepdims),
    np.cumulative_sum: _cumulative_sum, np.astype: lambda x, dtype, /, *, copy=True, device=None: x.astype(dtype),
    np.linalg.trace: lambda x, /, *, offset=0, dtype=None: np.sum(np.diagonal(x, offset, -2, -1), axis=-1),
    np.imag: lambda val: np.zeros(np.shape(val)), np.bitwise_xor: lambda a, b: np.logical_xor(a, b) if np.result_type(a, b) == bool else NotImplemented,
    np.trace: lambda a, offset=0, axis1=0, axis2=1: np.sum(np.diagonal(a, offset, axis1, axis2), axis=-1),
    np.sort: _sort, np.quantile: _quantile,
    np.median: lambda a, axis=None, keepdims=False: _quantile(a, 0.5, axis, keepdims),
    np.percentile: lambda a, q, axis=None, *, keepdims=False: _quantile(a, np.divide(q, 100), axis, keepdims),
    np.nanquantile: lambda a, q, axis=None, *, keepdims=False: _quantile(a, q, axis, keepdims, ignore_nan=True),
    np.nanpercentile: lambda a, q, axis=None, *, keepdims=False: _quantile(a, np.divide(q, 100), axis, keepdims, ignore_nan=True),
    np.nanmedian: lambda a, axis=None, *, keepdims=False: _quantile(a, 0.5, axis, keepdims, ignore_nan=True),
    np.nanmean: lambda a, axis=None, dtype=None, out=None, keepdims=False, *, where=True: _mean(a, axis, keepdims=keepdims, where=_not_nan(a, where)),
    np.nanvar: _nanvar, np.nanstd: lambda *a, **k: _root(_nanvar(*a, **k), 2),
    np.ptp: lambda a, axis=None, keepdims=False: np.max(a, axis=axis, keepdims=keepdims) - np.min(a, axis=axis, keepdims=keepdims),
    np.apply_along_axis: _apply_along_axis, np.meshgrid: _meshgrid, np.broadcast_arrays: _broadcast_arrays,
    np.compress: lambda condition, a, axis=None: np.take(a, np.flatnonzero(condition), axis=axis),
    np.nan_to_num: _nan_to_num,
    np.nansum: _ignore_nan(np.sum, 0, np.add), np.nanprod: _ignore_nan(np.prod, 1, np.multiply),
    np.nanmax: _ignore_nan(np.max, -np.inf, np.maximum), np.nanmin: _ignore_nan(np.min, np.inf, np.minimum),
    np.nancumsum: lambda a, axis=None: np.cumsum(np.where(np.isnan(a), 0, a), axis=axis),
    np.average: _average, np.convolve: _convolve, np.cov: _cov, np.corrcoef: _corrcoef, np.digitize: _digitize,
    np.vdot: lambda a, b: np.sum(np.ravel(a) * np.ravel(b)),
    np.count_nonzero: lambda a, axis=None, *, keepdims=False: np.sum(a != 0, axis=axis, keepdims=keepdims),
    np.isin: lambda x, test: np.any(np.equal(*_pairs(x, np.ravel(test))), axis=-1),
    np.ediff1d: lambda a, to_end=None, to_begin=None: np.concatenate([np.ravel(x) for x in (to_begin, _diff(np.ravel(a)), to_end) if x is not None]),
    np.vander: lambda x, N=None, increasing=False: x[:, None] ** (np.arange(np.size(x) if N is None else N)[None, :: 1 if increasing else -1]),
    **dict.fromkeys([np.trunc, np.fix], _trunc), np.modf: lambda x: (x - _trunc(x), _trunc(x)),
    np.divmod: lambda a, b: (np.floor_divide(a, b), np.mod(a, b)), np.heaviside: lambda x, h: np.where(x > 0, 1, np.where(x < 0, 0, np.where(x == 0, h, x))),
    np.copysign: lambda x, y: np.abs(x) * np.where(np.signbit(y), -1, 1), np.signbit: lambda x: (x < 0) | (1 / x < 0),  # (-0.0 too)
    np.exp2: lambda x: 2.0**x, np.ldexp: lambda x, i: x * 2.0**i, np.logical_xor: lambda a, b: (a != 0) != (b != 0),
    np.logaddexp2: lambda a, b: _logaddexp(a * np.log(2), b * np.log(2)) / np.log(2),
    np.linalg.matrix_power: _matrix_power, np.linalg.slogdet: _slogdet,
    np.isinf: lambda x: np.abs(x) == np.inf, np.array_equal: lambda a, b: np.shape(a) == np.shape(b) and np.all(a == b),
    # (NumPy's `A.real` is `A`, so a part)
    np.conjugate: lambda x: x, **dict.fromkeys([np.real, np.real_if_close], lambda x, tol=100: x[...]),
    np.block: _block,
    np.linalg.tensordot: np.tensordot, np.linalg.cross: np.cross, np.linalg.outer: np.outer,
    np.append: lambda a, b, axis=None: np.concatenate([np.ravel(a), np.ravel(b)] if axis is None else [a, b], axis=axis or 0),
    np.logaddexp: _logaddexp, np.log2: lambda x: np.log(x) / np.log(2),
    np.full_like: lambda a, fill, **k: np.ones(np.shape(a)) * fill,
}  # fmt: skip
# The ufuncs of `scipy.special` that are written with others, by their names: SciPy is slow to load, so it is not loaded
# for them. (The engine knows `erf`, a step of CasADi, and `cbrt`, `expm1` and `log1p`, by their names. CasADi's `erfinv`
# is off by up to 1e-5, so `erfinv` stays out, and so does `erfc`: `1 - erf(x)` loses its digits past x = 4, and gives 0 past
# 6, where `log(erfc(x))` then is infinite.)
SPECIAL = {
    "expit": lambda x: np.exp(-np.logaddexp(0, -x)),
    "log_expit": lambda x: -np.logaddexp(0, -x),
    "logit": lambda p: np.log(p) - np.log1p(-p),
    "xlogy": lambda x, y: x * np.log(np.where((x == 0) & (y <= 0), 1, y)),  # 0 where x is 0
    "exp2": COMPOSITES[np.exp2],
}


# The steps that can kink or jump where a variable moves them. (`np.where()` only if its condition is a comparison of
# variables, which `opti.check()` finds.) Most other ones are written with these, see `COMPOSITES`: those of
# `SWITCHING_COMPOSITES` are tested as a whole.
SWITCHES = {
    np.absolute, np.maximum, np.minimum, np.fmax, np.fmin, np.max, np.min, np.amax, np.amin, np.where, np.floor, np.ceil,
    np.sign, np.mod, np.fmod, np.floor_divide, np.less, np.less_equal, np.greater, np.greater_equal, _interp_plain,
}  # fmt: skip
SWITCHING_COMPOSITES = {
    np.clip, np.sort, np.quantile, np.median, np.percentile, np.nanquantile, np.nanpercentile, np.nanmedian,
    np.round, np.around, np.rint, np.logaddexp, np.logaddexp2, np.interp,
    np.linalg.norm, np.heaviside, np.copysign, np.trunc, np.fix, np.ptp, np.nanmax, np.nanmin, np.digitize,
    np.searchsorted, np.isclose, np.allclose, np.signbit, np.linalg.vector_norm, np.linalg.matrix_norm,
}  # fmt: skip


def nodes_of(x) -> list[Node]:
    """Return the nodes that `x`, or an array in it, contains."""
    if type(x) is Unsolved:
        return [x.node]
    if type(x) is Node:
        return [x]
    if isinstance(x, dict):
        x = x.values()
    elif not isinstance(x, (list, tuple)):
        return []
    return [node for i in x for node in nodes_of(i)]


def in_order(outputs, is_done=lambda node: False, origins: bool = False) -> list:
    """
    Return all nodes that `outputs` depend on, each one after those that it needs itself. With `origins`, also the steps
    that derivatives were taken of (`taken_of`), as for what a result was built on.
    """
    order, seen = [], set()
    stack: list[Any] = nodes_of(outputs)  # Nodes to visit, and below each `_READY` the node whose inputs are above it
    while stack:
        node = stack.pop()
        if node is _READY:  # The node below it has all that it needs
            order.append(stack.pop())
        elif node not in seen and not is_done(node):
            seen.add(node)
            stack += (node, _READY)
            stack += node.inputs
            if origins and node in taken_of:
                stack += taken_of[node]
    return order


# What a derivative was taken of, by its node: the engine's derivative has only inputs in its graph, so these are the steps
# outside of it that the differentiated result was computed from. Walks that look for what a result was built on, such as
# `Opti`'s for the held choices that a problem uses (`built_on_args` of `hold()`), follow them (`in_order(origins=True)`).
taken_of: "weakref.WeakKeyDictionary[Node, tuple[Node, ...]]" = weakref.WeakKeyDictionary()


def name_origins(derivatives, y, by: list) -> Any:
    """
    Return the arrays `derivatives`, of `y` by the inputs `by`, with what they were taken of in `taken_of`: the steps of
    `y` that don't depend on `by` and that its steps that do depend on.
    """
    arrays = [d for d in (derivatives if isinstance(derivatives, list) else [derivatives]) if type(d) is Unsolved]
    if not arrays:
        return derivatives
    inside = set(nodes_of(by))
    found: dict = {}
    for node in in_order(y, origins=True):
        sources = node.inputs + taken_of.get(node, ())
        if node in inside or any(s in inside for s in sources):
            inside.add(node)
            found.update((s, None) for s in sources if s not in inside)  # (Each comes before its users: outside for good)
    if found:
        for d in arrays:
            taken_of[d.node] = tuple(found)
    return derivatives


_READY = object()  # Of `in_order()`


def get_inputs(outputs) -> list[Unsolved]:
    """Return the arrays that `outputs` depend on, and that depend on nothing else, such as variables."""
    return [Unsolved(node) for node in in_order(outputs) if node.fn is None]


def with_added(outputs, node: Node, change: "Unsolved") -> list:
    """
    Return `outputs` (a list of arrays and numbers) as if `change` had been added to the array of `node` where it was made:
    every step that uses this node, directly or through others, uses `node + change` instead. The other steps stay.
    """
    new = {node: (Unsolved(node) + change).node}

    def swap(x):
        return new.get(x, x) if type(x) is Node else x

    for step in in_order(outputs):
        if step.fn is not None and any(i in new for i in step.inputs):
            args, kwargs = tree(swap, step.args), tree(swap, step.kwargs)
            new[step] = Node(step.value, step.fn, args, kwargs, inputs=[swap(i) for i in step.inputs])
    return [Unsolved(swap(x.node)) if type(x) is Unsolved else x for x in outputs]


def gradient(f, x):
    """Return the derivatives of the number `f(x)` by `x`, also if `x` or anything in `f` is an unknown."""
    ### Differentiate by an input of its own, and then put `x` in its place
    x = as_array(x)
    x = x if type(x) is Unsolved else np.asarray(x, float)
    symbol = make_input(value_of(x), "x")
    _by_value.add(symbol.node)
    _differentiating.append(symbol.node)
    try:
        y = as_array(f(symbol))
    finally:
        _differentiating.pop()
    if np.size(y) != 1:
        raise ValueError(
            f"`f(x)` must be one number, but has the shape {np.shape(y)}. If each element depends only on the same element of "
            "`x`, take the sum: `np.gradient_of(lambda x: np.sum(f(x)), x)`."
        )
    if type(y) is not Unsolved:  # It does not depend on `x`
        return np.zeros(np.shape(x))
    return _derivatives_at(y, x, False, symbol, np.shape(x))


_differentiating = []  # The inputs by which the calls of `gradient()` and `jacobian()` that are running differentiate


class _MoreOrders(threading.local):
    """How many calls of `more_exact()` are running in this thread."""

    count = 0


_more_orders = _MoreOrders()


def n_newton_steps() -> int:
    """
    Return how many Newton steps with a fixed Jacobian give a root of equations all the derivatives that are needed: one
    for each order. An optimizer needs the second ones, and each `gradient()` or `jacobian()` that is running needs one
    more, as does each `more_exact()`, for a derivative of an expression that exists already, such as `opti.jacobian()`.
    """
    return 2 + len(_differentiating) + _more_orders.count


_roots: "weakref.WeakSet[Node]" = weakref.WeakSet()  # Those of `redo_later()` that live: if none, `more_exact()` has nothing to do


def redo_later(x, make: Callable[[int, Callable[[list], list]], Any], start=None):
    """
    Note that the derivatives of the array `x` are exact only to the orders that were needed where it was made, such as
    those of a root of `np.differentiate_root()`, and that `make(k, rebuild)` makes it again with those of `k` more orders
    exact, where `rebuild(outputs)` gives arrays made before with those of `k` more orders exact, too (see `more_exact()`).
    For a root, `start` is where its steps begin, such as the values of a solver of numbers: the steps are made again from
    there. Return `x`.
    """
    if type(x) is Unsolved:
        x.node.redo = _more_orders.count, make, tuple(nodes_of(start))
        if start is not None:
            _roots.add(x.node)
    return x


def more_exact(outputs: list) -> list:
    """
    Return `outputs` (a list of arrays and numbers) with the same values, but with derivatives exact to one more order, for
    a derivative of them: each array of `redo_later()` is made again (a root with one more Newton step, a derivative of
    such roots), and each step that uses one, directly or through others, uses the new one instead. The steps made here
    are as exact as they need to be, since `n_newton_steps()` counts this call.
    """
    if not _roots:  # (Derivatives of what has no roots are exact at each order)
        return list(outputs)
    _more_orders.count += 1
    depth, running = _more_orders.count, set()  # The arrays whose `redo` runs

    def rebuild(x: Node, new: dict) -> Node:
        """`x` with each node in `new` as it maps there, and the others made again where they depend on those."""
        stack = [x]
        while stack:
            node = stack[-1]
            if node in new:
                stack.pop()
                continue
            redo = getattr(node, "redo", None)
            if redo is not None and redo[0] < depth and node not in running:  # Made where fewer orders were needed
                # What it makes, with `depth - redo[0]` orders more, has its own map: it may contain the array as it was,
                # and steps that use it, the same as those here (a step is recorded once), which are steps from it there.
                # Inside, the array is a step as any other, of the arrays before it made more exact, too, from its start.
                within = {**new, **{start: start for start in redo[2]}}
                running.add(node)
                try:
                    made = as_array(redo[1](depth - redo[0], lambda outputs: rebuild_all(outputs, within)))
                    new[node] = rebuild(made.node, within) if type(made) is Unsolved else node
                finally:
                    running.discard(node)
                stack.pop()
                continue
            missing = [i for i in node.inputs if i not in new]
            if missing:
                stack += missing
                continue
            stack.pop()
            if all(new[i] is i for i in node.inputs):
                new[node] = node
            else:
                swap = lambda i: new.get(i, i) if type(i) is Node else i  # noqa: E731
                args, kwargs = tree(swap, node.args), tree(swap, node.kwargs)
                new[node] = Node(node.value, node.fn, args, kwargs, inputs=[new[i] for i in node.inputs])
                if redo is not None:
                    new[node].redo = redo
                    if redo[2]:
                        _roots.add(new[node])
        return new[x]

    def rebuild_all(outputs: list, new: dict) -> list:
        return [Unsolved(rebuild(x.node, new)) if type(x) is Unsolved else x for x in outputs]

    try:
        return rebuild_all(outputs, {})
    finally:
        _more_orders.count -= 1


def _rebuilt_within(y: "Unsolved", symbol: "Unsolved", rebuild: Callable[[list], list]) -> "Unsolved":
    """`rebuild([y])[0]` of `more_exact()`, for a `y` made within a derivative by `symbol`: its roots made then, too."""
    _differentiating.append(symbol.node)
    try:
        return rebuild([y])[0]
    finally:
        _differentiating.pop()


def _derivatives_at(y: "Unsolved", x, is_number: bool, symbol: "Unsolved", shape: tuple):
    """
    The derivatives of `y` by the input `symbol`, at `x`, in this shape, for `gradient()` and `jacobian()`: they can be
    made again from `y` with its roots one order more exact, for a derivative of them (see `more_exact()`).
    """
    rows, columns, entries = load_engine().jacobian(np.reshape(y, -1), [symbol])
    if len(rows) == 0:  # No derivatives, as of a function that is linear in `x`, differentiated again
        return np.zeros(shape)
    entries = _at_x(entries, x, is_number, symbol)
    numbers = np.full((np.size(y), np.size(x)), len(rows))  # The others are zero
    numbers[rows, columns] = np.arange(len(rows))
    result = name_origins(np.append(entries, 0)[np.reshape(numbers, shape)], y, [symbol])
    return redo_later(
        result, lambda _, rebuild: _derivatives_at(_rebuilt_within(y, symbol, rebuild), x, is_number, symbol, shape)
    )


def _run_on_symbol(f, x, has_aux: bool):
    """Return `x`, whether it is numbers, the input that stands for it, and `f` of that (and its second result)."""
    x = as_array(x)
    is_number = type(x) is not Unsolved
    x = np.asarray(x, float) if is_number else x
    symbol = make_fixed(x, "x") if is_number else make_input(value_of(x), "x")
    if not is_number:
        _by_value.add(symbol.node)
    _differentiating.append(symbol.node)
    try:
        y, aux = f(symbol) if has_aux else (f(symbol), None)
    finally:
        _differentiating.pop()
    return x, is_number, symbol, as_array(y), aux


def _at_x(entries, x, is_number: bool, symbol):
    """
    The derivatives at `x`. If they depend on variables, they stay a formula of the input that stands for `x`, which the
    results of `f` share, so that the graph of a problem contains the analysis only once. Without variables, they are
    numbers: at the values of all inputs that stand for theirs, unless a `jacobian()` outside of this one differentiates by
    them.
    """
    inputs = get_inputs(entries)
    if not is_number or all(is_fixed(i.node) for i in inputs):
        values = {i.node: i for i in inputs}
        for node in values:
            if is_fixed(node) and node not in _differentiating:
                values[node] = node.value
        entries = evaluate(entries, {**values, symbol.node: x})
    return entries


def jacobian(f, x, has_aux: bool = False):
    """
    Return the derivatives of `f(x)` by `x`, in the shape of `f(x)` and then that of `x`. See `gradient()`.

    With `has_aux=True`, `f` returns a pair, of which only the first is differentiated, and this returns the derivatives and
    the second one. For numbers `x`, both come from a single run of `f`, on an input that stands for them (`make_fixed()`).
    """
    x, is_number, symbol, y, aux = _run_on_symbol(f, x, has_aux)
    shape = np.shape(y) + np.shape(x)
    if type(y) is not Unsolved:  # It does not depend on `x`
        return (np.zeros(shape), aux) if has_aux else np.zeros(shape)
    result = _derivatives_at(y, x, is_number, symbol, shape)
    return (result, aux) if has_aux else result


def jacobian_columns(f, x, has_aux: bool = False) -> list | tuple[list, Any]:
    """
    Return the derivatives of `f(x)` by each of the numbers `x`, as a list of arrays in the shape of `f(x)`. Like
    `jacobian()`, but an optimizer then differentiates only along the numbers whose derivatives a problem uses, such as
    the stability derivatives of a constraint on Cnb alone (see `jacobian_columns()` of the engine).
    """
    x, is_number, symbol, y, aux = _run_on_symbol(f, x, has_aux)
    if not is_number:
        raise TypeError("`jacobian_columns()` takes numbers.")
    if type(y) is not Unsolved:  # It does not depend on `x`
        columns = [np.zeros(np.shape(y)) for _ in range(np.size(x))]
    else:
        columns = _columns_at(y, x, symbol)
    return (columns, aux) if has_aux else columns


def _columns_at(y: "Unsolved", x, symbol: "Unsolved") -> list:
    """The columns of `jacobian_columns()`, which can be made again as in `_derivatives_at()`."""
    engine = load_engine()
    if hasattr(engine, "jacobian_columns"):
        columns = engine.jacobian_columns(np.reshape(y, -1), symbol)
        columns = [np.reshape(_at_x(c, x, True, symbol), np.shape(y)) for c in columns]
    else:
        rows, numbers, entries = engine.jacobian(np.reshape(y, -1), [symbol])
        entries = _at_x(entries, x, True, symbol)
        places = np.full((np.size(y), np.size(x)), len(rows))  # The others are zero
        places[rows, numbers] = np.arange(len(rows))
        columns = [np.reshape(np.append(entries, 0)[places[:, i]], np.shape(y)) for i in range(np.size(x))]
    columns = name_origins(columns, y, [symbol])
    runs: "weakref.WeakKeyDictionary[Callable, list]" = weakref.WeakKeyDictionary()  # All columns at once, for each rebuild

    def again(i: int, rebuild: Callable[[list], list]) -> Any:
        if rebuild not in runs:
            runs[rebuild] = _columns_at(_rebuilt_within(y, symbol, rebuild), x, symbol)
        return runs[rebuild][i]

    return [redo_later(c, lambda _, rebuild, i=i: again(i, rebuild)) for i, c in enumerate(columns)]


def jacobian_formula(y, x) -> "Unsolved | np.ndarray":
    """
    Return the derivatives of `y` by the input `x`, as a formula of shape (size of `y`, size of `x`), in which all other
    inputs, such as variables, stay what they are. As exact as `y` is, at each order (see `more_exact()`).
    """
    y = as_array(y)
    if type(y) is not Unsolved:
        return np.zeros((np.size(y), np.size(value_of(x))))
    [y] = more_exact([y])
    rows, columns, entries = load_engine().jacobian(np.reshape(y, -1), [x])
    numbers = np.full((np.size(y), x.size), len(rows))  # The others are zero
    numbers[rows, columns] = np.arange(len(rows))
    return redo_later(name_origins(np.append(entries, 0)[numbers], y, [x]), lambda *_: jacobian_formula(y, x))


def _get_function(fn):
    """Return a function that does the same as `fn`, for arrays of all libraries."""
    if fn is put:
        return lambda x, i, new: _dispatch.put_item(x, new, i)
    if fn is _interp_plain:
        return _dispatch.numpy.interp
    if isinstance(fn, Operation) or fn is operator.getitem:
        return fn
    module = _dispatch.numpy.linalg if "linalg" in fn.__module__ else _dispatch.numpy
    return getattr(module, fn.__name__, fn)


def evaluate(outputs, values: dict, keep: bool = False):
    """
    Compute `outputs` again, with other values for some nodes, among them all inputs that this depends on.

    The values can be arrays of any library. Those of PyTorch and JAX in the record stand for themselves. With `keep`,
    `values` gets the values of the steps, too, for the next call.
    """
    done = values if keep else dict(values)

    def get(x):
        return tree(lambda i: done[i] if type(i) is Node else i, node_of(x))

    with np.errstate(all="ignore"):
        for node in in_order(outputs, is_done=done.__contains__):
            if node.fn is None:
                if is_fixed(node):
                    done[node] = node.value
                    continue
                if node.library is None:
                    raise NoValueYet(NO_VALUE_HERE.format(node.name))
                done[node] = node.args[0]
            else:
                fn = _get_function(node.fn)
                done[node] = fn(*get(node.args), **get(node.kwargs))
    return get(outputs)


##### What `aerosandbox.numpy._dispatch` asks each library for


def _array(x, dtype=None):
    if dtype is None:
        return as_array(x).copy()
    if np.dtype(dtype) != object:
        return as_array(x).astype(dtype)
    result = np.empty(len(x), dtype=object)
    for i, item in enumerate(x):
        result[i] = item
    return result


def _asarray(x, dtype=None):
    """`np.asarray()`, which refuses a `dtype` of integers for unsolved arrays, as `np.array()` does."""
    x = as_array(x)
    if dtype is None or type(x) is not Unsolved or np.dtype(dtype).kind in "fO" or np.dtype(dtype) == x.dtype:
        return x
    return x.astype(dtype)  # (Which raises)


_CONVERSIONS = {  # NumPy never hands these over
    "array": _array,
    "asarray": _asarray,
    "asanyarray": _asarray,
    "full": lambda shape, x, dtype=None: np.ones(shape) * _asarray(x, dtype),
    "full_like": lambda a, x, dtype=None: np.ones(as_array(a).shape) * _asarray(x, dtype),
}


def call(path: str, *args, **kwargs):
    if path in _CONVERSIONS:
        return _CONVERSIONS[path](*args, **kwargs)
    function = operator.attrgetter(path)(np)
    if function in LISTS:
        return function(*args, **kwargs)
    if path in _dispatch.JOINS:
        args = ([as_array(x) for x in args[0]], *args[1:])
    else:
        args = [as_array(x) for x in args]
    kwargs = {k: as_array(v) for k, v in kwargs.items()}
    return function(*args, **kwargs)


def is_symbolic(x) -> bool:
    return True


def get_value(x):
    return value_of(as_array(x))


def adopt(x) -> Unsolved | np.ndarray:
    """Turn a matrix or an expression of CasADi, which users may mix in, into an array."""
    if type(x) is Unsolved:
        return x
    return load_engine().adopt(x)


def known_value(x):
    return load_engine().known_value(as_array(x))


def _hold_nowhere(decide, args, decision, message: str, same, built_on_args: bool) -> None:
    """
    Note a choice of `_dispatch.hold()`, to check after each solve of the `Opti` that `args` belong to. The optimization
    layer puts its own function here, as for `load_engine`.
    """


hold: Callable[..., None] = _hold_nowhere


def _no_neuralfoil(inputs: list, model_size: str, include_boundary_layer: bool, **options) -> Any:
    """
    Return NeuralFoil's outputs for its inputs, in one step, for `Unsolved.__neuralfoil__()`, or NotImplemented. The geometry
    layer puts its own function here, as the optimization layer does for `hold`: see
    `aerosandbox.geometry.airfoil._neuralfoil_block.evaluate_for_neuralfoil()`.
    """
    return NotImplemented


compute_neuralfoil: Callable[..., Any] = _no_neuralfoil


def _check_nowhere(problem, args, along=None) -> None:
    """Note a check of `_dispatch.check_at_solution()`, to make at each solution of the `Opti` that `args` (or `along`)
    belong to. The optimization layer puts its own function here, as for `hold`."""


check: Callable[..., None] = _check_nowhere


def _no_start_values(args) -> list | None:
    """
    Return the values of the arrays `args` at the initial guess of the `Opti` that they belong to, as it is now, for
    `_dispatch.hold()`, or None for those of `get_value()`. The optimization layer puts its own function here, as for `hold`.
    """
    return None


start_values: Callable[..., list | None] = _no_start_values


stop_derivatives = Operation(
    "stop_derivatives",
    lambda x: x,
    lambda x: load_engine().stop_derivatives(x),
    _dispatch.stop_derivatives,
)


def convert_like(x, like):
    return x  # Numbers go into formulas as they are


def call_later(f, shapes: tuple, inputs: list) -> tuple:
    """
    Return arrays with these shapes, the results of `f` for the values of the inputs, without derivatives: one step, which
    computes them again wherever the inputs take other values, as at each iterate of an optimizer, so that `f` can be a
    solver of numbers. An engine evaluates it with the values of its inputs; outside of a solve, an error of `f` stays
    an error, and within one, the results are NaN, as for a model that has none there (see `failures`).
    """
    inputs = [as_array(x) for x in inputs]
    sizes = [math.prod(shape) for shape in shapes]
    input_shapes = [np.shape(value_of(x)) for x in inputs]

    def compute(*values):
        results = f(*[np.reshape(np.asarray(v, float), s) for v, s in zip(values, input_shapes)])
        return np.concatenate([np.ravel(np.asarray(r, float)) for r in results] or [np.zeros(0)])

    def to_casadi(*columns):
        return load_engine().call_later(compute, columns, sum(sizes))

    def formula(*values):  # For arrays of PyTorch or JAX among its inputs
        return _dispatch.call_later(lambda *v: (compute(*v),), ((sum(sizes),),), list(values))[0]

    step = Operation("call_later", compute, to_casadi, formula)
    whole = record(step, *[np.ravel(x) if np.ndim(value_of(x)) > 1 else x for x in inputs])
    ends = np.cumsum([0, *sizes])
    return tuple(np.reshape(whole[a:b], shape) for a, b, shape in zip(ends[:-1], ends[1:], shapes))


class _Failures(threading.local):
    """
    The errors of the steps of `call_later()` that an engine turned into NaN within a solve in this thread, the newest last
    (up to 10), and how many there were: a solve that fails can say why. As text: an error would keep the frames of its
    traceback alive, and so the problem inside.
    """

    def __init__(self):
        self.errors: list[str] = []
        self.count = 0


failures = _Failures()


def _solve_sparse(entries, b, rows=None, columns=None):
    return _dispatch.factorize(rows, columns, entries).solve(np.asarray(b, float))


def solve_sparse(rows, columns, entries, b):
    """
    `x` for `A @ x = b`, with a sparse matrix `A` whose entries have no derivatives (as from `call_later()`), and `b` an
    unsolved array: one step, linear in `b`.
    """
    rows, columns = np.asarray(rows), np.asarray(columns)
    step = Operation(
        "solve_sparse",
        lambda entries, b: _solve_sparse(entries, b, rows, columns),
        lambda entries, b: load_engine().solve_sparse(rows, columns, entries, b),
        lambda entries, b: _dispatch.solve_sparse(rows, columns, _dispatch.get_value(entries), b),
    )
    return record(step, as_array(entries), as_array(b))
