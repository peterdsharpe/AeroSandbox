"""
The unknowns of an `Opti`: arrays whose values are known only after `opti.solve()`.

An `Unsolved` array behaves as a NumPy array, but records what is done to it. It holds its value at the initial guess, so
NumPy itself decides every shape, index and error. NumPy's own protocols (`__array_ufunc__`, `__array_function__`) bring
each call here, so `import numpy as np` works, too. An engine, such as `aerosandbox.optimization._casadi_engine`, turns
the record into its own graph.

An `Unsolved` array owns its elements: `x[i] = 5` changes `x`, but no other array. Where NumPy would change another one,
too, there is an error. The exceptions are `y = x; y += 1`, which leaves `x` as it is, as for numbers, and `y = x[:3]`, which
keeps its elements when `x` changes later.
"""

import functools
import hashlib
import math
import operator
import weakref

import numpy as np

from aerosandbox.numpy import _dispatch
from aerosandbox.numpy._dispatch import _libraries, library_of


class NoValueYet(TypeError, RuntimeError):
    """Something needs the value of an unsolved array. (CasADi raised a `RuntimeError` in this case.)"""


class Node:
    """The result of `fn(*args, **kwargs)`, whose arrays are nodes, too; an input has `fn=None`."""

    __slots__ = ("__weakref__", "args", "fn", "kwargs", "name", "translation", "value")

    def __init__(
        self, value, fn=None, args=(), kwargs=None, name=None, translation=None
    ):
        self.value, self.fn, self.args, self.kwargs = value, fn, args, kwargs or {}
        self.name = name
        self.translation = translation  # What an engine made of it


class Unsolved(np.lib.mixins.NDArrayOperatorsMixin):
    """An array whose value is known only after `opti.solve()`."""

    __slots__ = ("node",)
    reported_class = None  # An engine sets the class of its own expressions

    def __init__(self, node: Node):
        self.node = node

    @property
    def __class__(self):
        """
        The class that `isinstance()` accepts besides the real one: `isinstance(x, casadi.MX)` is true, so that scripts
        from before version 5 keep working. To tell the two apart, ask for `type(x)`.
        """
        return self.reported_class or type(self)

    def __reduce__(self):
        # By default, `pickle` refuses an object whose `__class__` is not its type
        return Unsolved, (self.node,)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out = kwargs.pop("out", None)
        if out is not None:
            result = getattr(ufunc, method)(*inputs, **kwargs)
            _dispatch.give_up(out[0], inputs)
            return result
        if method == "reduce" and ufunc in REDUCTIONS:
            kwargs.setdefault("axis", 0)
            return record(REDUCTIONS[ufunc], *inputs, **kwargs)
        if method != "__call__":
            raise TypeError(
                f"np.{ufunc.__name__}.{method}() does not work on unsolved arrays."
            )
        return record(ufunc, *map(as_array, inputs), **kwargs)

    def __array_function__(self, func, types, args, kwargs):
        return record(func, *args, **kwargs)

    def _no_value(self, *_, **__):
        raise NoValueYet(
            f"This needs a number, but {self!r} is known only after `opti.solve()`.\n"
            "In formulas, use `np.where()` instead of `if`, `np.maximum()` instead of `max()`, and `np.sin()` instead of "
            "`math.sin()`; join arrays with `np.stack()`. To see a value of the solution, use `sol(x)`."
        )

    __hash__ = object.__hash__

    def __array__(self, *_, **__):
        raise NoValueYet(
            f"NumPy cannot put {self!r} into one of its arrays. To join variables, write `np.stack([x, y])`, or use "
            "`import aerosandbox.numpy as np`, where `np.array([x, y])` works, too. To see a value of the solution, use "
            "`sol(x)`."
        )

    __bool__ = __float__ = __int__ = __index__ = _no_value
    __round__ = lambda self, ndigits=0: np.round(self, ndigits)
    __copy__ = copy = lambda self: record(np.copy, self)
    __deepcopy__ = lambda self, memo: record(np.copy, self)

    def __MX__(self):
        """CasADi calls this if one of its own functions gets this array, such as `casadi.vertcat(x, y)`."""
        from aerosandbox.optimization._casadi_engine import to_casadi

        return to_casadi(self)

    def __getitem__(self, i):
        if is_unsolved(i):
            if any(
                np.asarray(j).dtype == bool
                for j in (value_of(i) if isinstance(i, tuple) else [value_of(i)])
            ):
                raise TypeError(
                    "Which elements this selects is known only after `opti.solve()`. Use `np.where()`."
                )
            return lookup(self, i)
        return record(operator.getitem, self, i)

    def __setitem__(self, i, new):
        sources = value_of([Unsolved(n) for n in nodes_of(self.node.args)])
        if any(
            np.shares_memory(self.node.value, part)
            for source in sources  # The source of a part from `np.split()` is a list of parts
            for part in (source if isinstance(source, (list, tuple)) else [source])
        ):
            raise TypeError(
                "This array is a part of another one, and with NumPy's arrays, this would change both. Set the elements "
                "of the other one, as in `A[0, 1] = 5` instead of `A[0][1] = 5`, or make a copy first: `np.array(x)`."
            )
        self.node = record(put, self, i, as_array(new)).node

    def __len__(self):
        return len(self.node.value)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __repr__(self):
        kind = self.node.name or (self.node.fn.__name__ if self.node.fn else "input")
        guess = np.array2string(np.asarray(self.node.value), precision=4, threshold=6)
        return f"<unsolved {kind}, shape {self.shape}, initially {guess}>"

    def reshape(self, *shape, **kwargs):
        return np.reshape(self, shape[0] if len(shape) == 1 else shape, **kwargs)

    def astype(self, dtype, **_):
        if np.dtype(dtype).kind not in "f":
            raise TypeError(
                f"Unsolved arrays contain floats, and cannot become {dtype}."
            )
        return self

    shape = property(lambda self: np.shape(self.node.value))
    ndim = property(lambda self: np.ndim(self.node.value))
    size = property(lambda self: np.size(self.node.value))
    dtype = property(lambda self: np.asarray(self.node.value).dtype)
    T = property(lambda self: np.transpose(self))
    flat = property(lambda self: iter(np.ravel(self)))


for _name in "sum mean max min prod cumsum transpose ravel squeeze dot all any round std var".split():
    setattr(
        Unsolved, _name, lambda self, *a, _f=getattr(np, _name), **k: _f(self, *a, **k)
    )
Unsolved.flatten = lambda self, order="C": np.ravel(self, order).copy()


def _operator(operate):
    @functools.wraps(operate)
    def call_operator(self, other):
        if library_of(other) is None and np.asarray(other).dtype == object:
            return NotImplemented  # So Python asks the class of `other`
        return operate(self, other)

    return call_operator


for _name in "add sub mul matmul truediv floordiv mod pow and or xor".split():
    for _prefix in ("", "r"):
        _original = getattr(Unsolved, f"__{_prefix}{_name}__")
        setattr(Unsolved, f"__{_prefix}{_name}__", _operator(_original))
    setattr(Unsolved, f"__i{_name}__", getattr(Unsolved, f"__{_name}__"))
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
    as `compute` with the functions of `aerosandbox.numpy` only, for PyTorch and JAX.
    """

    def __init__(self, name: str, compute, to_casadi, formula=None):
        self.__name__, self.compute, self.to_casadi = name, compute, to_casadi
        self.formula = formula or compute

    def __call__(self, *args):
        library = library_of(args)
        if library == "unsolved":
            return record(self, *args)
        return self.compute(*args) if library is None else self.formula(*args)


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


def _check_shapes(args):
    """Raise an error for a column and a vector of the same length, which CasADi's matrices took element by element."""
    shapes = [np.shape(x) for x in value_of(args)]
    for column in shapes:
        if len(column) == 2 and column[1] == 1 < column[0] and column[:1] in shapes:
            n = column[0]
            raise ValueError(
                f"An array of shape ({n}, 1) and one of shape ({n},) give one of shape ({n}, {n}) in NumPy, with all pairs "
                "of their elements. To go element by element, make the first one a vector, too: `x[:, 0]`. For all "
                "pairs, say so: `x[:, None] - y[None, :]`."
            )


# All steps that something still refers to, by their function and arguments. Physics asks for the same things many times,
# such as the area of a wing, so more than half of its steps are repetitions. An engine gets each of them only once.
_steps = weakref.WeakValueDictionary()


def _key(x):
    """Return something to compare the arguments of two steps with. It is equal only if they are the same."""
    kind = type(x)
    if kind is Unsolved:
        return x.node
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


def record(fn, *args, **kwargs):
    """Return the result of a step as an unsolved array. If the same step was recorded before, it is the same node."""
    args = _dispatch.with_list_first(fn.__name__, args, kwargs)
    key = fn, _key(args), _key(kwargs)
    node = _steps.get(key)
    if node is None:
        result = _record_new(fn, args, kwargs)
        node = result.node if type(result) is Unsolved else result
        if type(node) is not Node:
            return node
        _steps[key] = node
    if isinstance(node.value, (list, tuple)):
        return type(node.value)(_get_part(node, i) for i in range(len(node.value)))
    return Unsolved(node)


def _get_part(node: Node, i: int) -> Unsolved:
    """Return one of several results of a step, such as `np.split()`."""
    key = operator.getitem, node, i
    part = _steps.get(key) or Node(node.value[i], operator.getitem, (node, i))
    _steps[key] = part
    return Unsolved(part)


def _record_new(fn, args, kwargs):
    # (NumPy itself would take a tensor without derivatives as numbers.)
    items = [i for x in args for i in (x if isinstance(x, (list, tuple)) else [x])]
    if {"torch", "jax"} & {_libraries[type(i)] for i in items}:
        raise TypeError(
            "The variables of an `Opti` do not work together with arrays of PyTorch or JAX. Pass numbers, such as from "
            "`aerosandbox.numpy.get_value(x)`."
        )
    if fn in WRITERS or kwargs.get("out") is not None:
        raise TypeError(
            f"`np.{fn.__name__}()` cannot write its result into an array here. Use what it returns, or `x[i] = ...`."
        )
    if fn in COMPOSITES:
        return COMPOSITES[fn](*map(as_array, args), **kwargs)
    if fn is np.where or (isinstance(fn, np.ufunc) and fn is not np.matmul):
        _check_shapes(args)
    with np.errstate(all="ignore"):
        try:
            value = fn(*value_of(args), **value_of(kwargs))
        except np.linalg.LinAlgError:  # Singular at the initial guess
            value = np.full(np.shape(value_of(args[-1])), np.nan)
    if fn in ONLY_SHAPE:
        return value
    return Node(value, fn, node_of(args), node_of(kwargs))


def make_input(value, name: str) -> Unsolved:
    """Return an array that depends on nothing else."""
    return Unsolved(Node(np.array(value, float)[()], name=name))


ONLY_SHAPE = {
    np.shape,
    np.ndim,
    np.size,
    np.zeros_like,
    np.ones_like,
    np.empty_like,
    np.result_type,
    np.iscomplexobj,
    np.isscalar,
}
WRITERS = {np.copyto, np.put, np.putmask, np.place, np.fill_diagonal, np.put_along_axis}
REDUCTIONS = {
    np.add: np.sum,
    np.multiply: np.prod,
    np.maximum: np.max,
    np.minimum: np.min,
    np.fmax: np.max,
    np.fmin: np.min,
}

# Functions that are written with others, once, so that no engine has to know them.


def _norm(x, ord=None, axis=None, keepdims=False):
    axes = tuple(range(np.ndim(x))) if axis is None else axis
    axes = axes if isinstance(axes, tuple) else (axes,)
    if ord is None or (ord, len(axes)) in ((2, 1), ("fro", 2)):
        return np.sum(x**2, axis=axes, keepdims=keepdims) ** 0.5
    if len(axes) == 1 and ord == 0:
        return np.sum(x != 0, axis=axes, keepdims=keepdims)
    if len(axes) == 1 and not isinstance(ord, str) and np.isfinite(ord):
        return np.sum(np.abs(x) ** ord, axis=axes, keepdims=keepdims) ** (1 / ord)
    if ord not in (1, -1, np.inf, -np.inf):
        raise NotImplementedError(f"np.linalg.norm() of a matrix with {ord=}")
    sizes = np.abs(x)
    if len(axes) == 2:
        sizes = np.sum(sizes, axis=axes[0 if abs(ord) == 1 else 1], keepdims=True)
    return (np.max if ord > 0 else np.min)(sizes, axis=axes, keepdims=keepdims)


def _diff(a, n=1, axis=-1):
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


def _clip(a, a_min=None, a_max=None, **kw):
    lower, upper = kw.get("min", a_min), kw.get("max", a_max)
    a = a if lower is None else np.where(a < lower, lower, a)
    return a if upper is None else np.where(a > upper, upper, a)


def _dot(a, b):
    return a * b if np.ndim(a) == 0 or np.ndim(b) == 0 else np.matmul(a, b)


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


def _linspace(start, stop, num=50, **kw):
    if kw:
        raise NotImplementedError(f"np.linspace() with {list(kw)}")
    start, stop = np.expand_dims(start, 0), np.expand_dims(stop, 0)
    f = np.linspace(0, 1, num).reshape(-1, *[1] * (max(start.ndim, stop.ndim) - 1))
    return (1 - f) * start + f * stop


def _mean(a, axis=None, keepdims=False):
    total = np.sum(a, axis=axis, keepdims=keepdims)
    return total / (np.size(a) / np.size(total))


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
    return np.floor(a * 10.0**decimals + 0.5) / 10.0**decimals


def _isclose(a, b, rtol=1e-05, atol=1e-08):
    return np.abs(a - b) <= atol + rtol * np.abs(b)


def _var(a, axis=None, ddof=0, keepdims=False):
    total = np.sum((a - _mean(a, axis, True)) ** 2, axis=axis, keepdims=keepdims)
    return total / (np.size(a) / np.size(total) - ddof)


def _pad(a, pad_width, mode="constant", constant_values=0):
    if mode not in ("constant", "edge", "reflect", "symmetric", "wrap"):
        raise NotImplementedError(f"np.pad() with {mode=}")
    numbers = np.arange(np.size(a)).reshape(np.shape(a))
    kwargs = {"constant_values": -1} if mode == "constant" else {}
    numbers = np.pad(numbers, pad_width, mode, **kwargs)
    return np.where(numbers < 0, constant_values, np.ravel(a)[numbers])


def _pairs(x, xp):
    """Reshape an array and a table, so that a formula with both gives all pairs, along a new last axis."""
    return np.expand_dims(x, -1), np.reshape(xp, (1,) * np.ndim(x) + (-1,))


def _searchsorted(a, v, side="left"):
    v, a = _pairs(v, a)
    return np.sum(a < v if side == "left" else a <= v, axis=-1)


COMPOSITES = {
    np.linspace: _linspace,
    np.logspace: lambda a, b, num=50: 10 ** _linspace(a, b, num),
    np.geomspace: lambda a, b, num=50: np.exp(_linspace(np.log(a), np.log(b), num)),
    np.linalg.norm: _norm, np.diff: _diff, np.cross: _cross, np.clip: _clip, np.dot: _dot, np.interp: _interp,
    np.pad: _pad, np.searchsorted: _searchsorted, np.mean: _mean, np.polyval: _polyval, np.round: _round, np.trapezoid: _trapezoid,
    np.isclose: _isclose, np.allclose: lambda *a, **k: np.all(_isclose(*a, **k)),
    np.var: _var, np.std: lambda *a, **k: _var(*a, **k) ** 0.5,
    np.outer: lambda a, b: np.reshape(a, (-1, 1)) * np.reshape(b, (1, -1)),
    np.inner: lambda a, b: np.matmul(a, np.transpose(b)) if np.ndim(b) > 1 else np.matmul(a, b),
    np.append: lambda a, b, axis=None: np.concatenate([np.ravel(a), np.ravel(b)] if axis is None else [a, b], axis=axis or 0),
    np.logaddexp: lambda a, b: np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b))),
    np.log2: lambda x: np.log(x) / np.log(2), np.exp2: lambda x: 2.0**x,
    np.isfinite: lambda x: x - x == 0, np.logical_xor: lambda a, b: (a != 0) != (b != 0),
    np.full_like: lambda a, fill, **k: np.ones(np.shape(a)) * fill,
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


def in_order(outputs, is_done=lambda node: False) -> list:
    """Return all nodes that `outputs` depend on, each one after those that it needs itself."""
    order, seen, stack = [], set(), [(n, False) for n in nodes_of(outputs)]
    while stack:
        node, ready = stack.pop()
        if ready:
            order.append(node)
        elif node not in seen and not is_done(node):
            seen.add(node)
            stack.append((node, True))
            stack.extend((n, False) for n in nodes_of([node.args, node.kwargs]))
    return order


def get_inputs(outputs) -> list[Unsolved]:
    """Return the arrays that `outputs` depend on, and that depend on nothing else, such as variables."""
    return [Unsolved(node) for node in in_order(outputs) if node.fn is None]


def evaluate(outputs, value_of_input):
    """Compute `outputs` again, with new values for the inputs."""
    done = {}

    def get(x):
        return tree(lambda i: done[i] if type(i) is Node else i, node_of(x))

    with np.errstate(all="ignore"):
        for node in in_order(outputs):
            if node.fn is None:
                done[node] = value_of_input(node)
            else:
                done[node] = node.fn(*get(node.args), **get(node.kwargs))
    return get(outputs)


##### What `aerosandbox.numpy._dispatch` asks each library for


def _array(x, dtype=None):
    if dtype is None or np.dtype(dtype) != object:
        return as_array(x).copy()
    result = np.empty(len(x), dtype=object)
    for i, item in enumerate(x):
        result[i] = item
    return result


_CONVERSIONS = {  # NumPy never hands these over
    "array": _array,
    "asarray": lambda x, dtype=None: as_array(x),
    "asanyarray": lambda x, dtype=None: as_array(x),
    "full": lambda shape, x, dtype=None: np.ones(shape) * x,
    "full_like": lambda a, x, dtype=None: np.ones(np.shape(a)) * x,
}


def call(path: str, *args, **kwargs):
    if path in _CONVERSIONS:
        return _CONVERSIONS[path](*args, **kwargs)
    if path in _dispatch.JOINS:
        args = ([as_array(x) for x in args[0]], *args[1:])
    else:
        args = [as_array(x) for x in args]
    kwargs = {k: as_array(v) for k, v in kwargs.items()}
    return operator.attrgetter(path)(np)(*args, **kwargs)


def is_symbolic(x) -> bool:
    return True


def get_value(x):
    return value_of(as_array(x))


def adopt(x) -> Unsolved | np.ndarray:
    """Turn a matrix or an expression of CasADi, which users may mix in, into an array."""
    if type(x) is Unsolved:
        return x
    from aerosandbox.optimization._casadi_engine import adopt

    return adopt(x)


def known_value(x):
    from aerosandbox.optimization._casadi_engine import known_value

    return known_value(as_array(x))


def _stop_derivatives_in_casadi(x):
    import casadi as cas

    # `cas.stop_diff(x, 1)` alone would evaluate everything that `x` depends on once more
    symbol = cas.MX.sym("x", *x.shape)
    return cas.Function("stop", [symbol], [cas.stop_diff(symbol, 1)])(x)


stop_derivatives = Operation(
    "stop_derivatives",
    lambda x: x,
    _stop_derivatives_in_casadi,
    _dispatch.stop_derivatives,
)
