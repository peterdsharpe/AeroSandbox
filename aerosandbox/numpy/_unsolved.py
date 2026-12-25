"""
The unknowns of an `Opti`: arrays whose values are known only after `opti.solve()`.

An `Unsolved` array behaves as a NumPy array, but records what is done to it. It holds its value at the initial guess, so
NumPy itself decides every shape, index and error. NumPy's own protocols (`__array_ufunc__`, `__array_function__`) bring
each call here, so `import numpy as np` works, too. An engine, such as `aerosandbox.optimization._casadi_engine`, turns
the record into its own graph.
"""

import functools
import operator

import numpy as np

from aerosandbox.numpy import _dispatch
from aerosandbox.numpy._dispatch import _libraries, library_of


class NoValueYet(TypeError, RuntimeError):
    """Something needs the value of an unsolved array. (CasADi raised a `RuntimeError` in this case.)"""


class Node:
    """The result of `fn(*args, **kwargs)`, whose arrays are nodes, too; an input has `fn=None`."""

    __slots__ = ("args", "fn", "kwargs", "name", "translation", "value")

    def __init__(
        self, value, fn=None, args=(), kwargs=None, name=None, translation=None
    ):
        self.value, self.fn, self.args, self.kwargs = value, fn, args, kwargs or {}
        self.name = name
        self.translation = translation  # What an engine made of it


class Unsolved(np.lib.mixins.NDArrayOperatorsMixin):
    """An array whose value is known only after `opti.solve()`."""

    __slots__ = ("node",)

    def __init__(self, node: Node):
        self.node = node

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        kwargs.pop(
            "out", None
        )  # For `a += x`, with a NumPy array `a`: Python then binds `a` to the result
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

    __bool__ = __float__ = __int__ = __index__ = __array__ = _no_value
    __hash__ = object.__hash__
    __copy__ = copy = lambda self: Unsolved(self.node)

    def __MX__(self):
        """CasADi calls this if one of its own functions gets this array, such as `casadi.vertcat(x, y)`."""
        from aerosandbox.optimization._casadi_engine import to_casadi

        return to_casadi(self)

    def __deepcopy__(self, memo):
        return Unsolved(self.node)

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
Unsolved.flatten = Unsolved.ravel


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
node_of = functools.partial(tree, lambda x: x.node if type(x) is Unsolved else x)


def as_array(x):
    """Turn a matrix of CasADi, or a list that contains unsolved arrays, into an array, as `np.array()` would."""
    if type(x) is Unsolved or not is_unsolved(x):
        return x
    if not isinstance(x, (list, tuple)):
        return adopt(x)
    items = [as_array(i) for i in x]
    return record(np.stack, items) if is_unsolved(items) else np.array(items)


def record(fn, *args, **kwargs):
    if fn in COMPOSITES:
        return COMPOSITES[fn](*map(as_array, args), **kwargs)
    with np.errstate(all="ignore"):
        try:
            value = fn(*value_of(args), **value_of(kwargs))
        except np.linalg.LinAlgError:  # Singular at the initial guess
            value = np.full(np.shape(value_of(args[-1])), np.nan)
        except (TypeError, RuntimeError) as error:
            if {"torch", "jax"} & {library_of(x) for x in args}:
                raise TypeError(
                    "The variables of an `Opti` do not work together with arrays of PyTorch or JAX. Pass numbers, such as "
                    "from `aerosandbox.numpy.get_value(x)`."
                ) from error
            raise
    if fn in ONLY_SHAPE:
        return value
    node = Node(value, fn, node_of(args), node_of(kwargs))
    if isinstance(value, (list, tuple)):
        return type(value)(
            Unsolved(Node(v, operator.getitem, (node, i))) for i, v in enumerate(value)
        )
    return Unsolved(node)


def make_input(value, name: str) -> Unsolved:
    """Return an array that depends on nothing else."""
    return Unsolved(Node(np.asarray(value, float)[()], name=name))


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
    if axis is None and np.ndim(x) == 2 and ord not in (None, "fro"):
        if ord not in (1, np.inf):
            raise NotImplementedError(f"np.linalg.norm() of a matrix with {ord=}")
        return np.max(np.sum(np.abs(x), axis=0 if ord == 1 else 1), keepdims=keepdims)
    if ord == np.inf:
        return np.max(np.abs(x), axis=axis, keepdims=keepdims)
    if ord in (None, 2, "fro"):
        return np.sum(x**2, axis=axis, keepdims=keepdims) ** 0.5
    if isinstance(ord, str):
        raise ValueError(f"np.linalg.norm() with {ord=}")
    return np.sum(np.abs(x) ** ord, axis=axis, keepdims=keepdims) ** (1 / ord)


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
    if period is not None:
        period = np.abs(period)
        x, xp = np.mod(x, period), np.mod(xp, period)
        order = np.argsort(value_of(xp))
        xp, fp = xp[order], fp[order]
        xp = np.concatenate([xp[-1:] - period, xp, xp[:1] + period])
        fp = np.concatenate([fp[-1:], fp, fp[:1]])
        return record(_interp_plain, x, xp, fp)
    f = record(_interp_plain, x, xp, fp)
    f = f if left is None else np.where(x < xp[0], left, f)
    return f if right is None else np.where(x > xp[-1], right, f)


def _linspace(start, stop, num=50, **kw):
    if kw:
        raise NotImplementedError(f"np.linspace() with {list(kw)}")
    f = np.linspace(0, 1, num).reshape(-1, *[1] * max(np.ndim(start), np.ndim(stop)))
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


def _var(a, axis=None, ddof=0, **kw):
    n = np.size(a) if axis is None else np.shape(a)[axis]
    return np.sum((a - _mean(a, axis, keepdims=axis is not None)) ** 2, axis=axis) / (
        n - ddof
    )


COMPOSITES = {
    np.linspace: _linspace,
    np.logspace: lambda a, b, num=50: 10 ** _linspace(a, b, num),
    np.geomspace: lambda a, b, num=50: np.exp(_linspace(np.log(a), np.log(b), num)),
    np.linalg.norm: _norm, np.diff: _diff, np.cross: _cross, np.clip: _clip, np.dot: _dot, np.interp: _interp,
    np.mean: _mean, np.polyval: _polyval, np.round: _round, np.trapezoid: _trapezoid,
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


def nodes_of(x) -> list:
    """Return the nodes and arrays that `x` contains."""
    found = []
    tree(
        lambda i: (
            found.append(i.node if type(i) is Unsolved else i)
            if type(i) in (Unsolved, Node)
            else None
        ),
        x,
    )
    return found


def in_order(outputs, is_done=lambda node: False) -> list:
    """Return all nodes that `outputs` depend on, each one after those that it needs itself."""
    order, seen, stack = [], set(), [(n, False) for n in nodes_of(outputs)]
    while stack:
        node, ready = stack.pop()
        if ready:
            order.append(node)
        elif id(node) not in seen and not is_done(node):
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((n, False) for n in nodes_of([node.args, node.kwargs]))
    return order


def get_inputs(outputs) -> list[Unsolved]:
    """Return the arrays that `outputs` depend on, and that depend on nothing else, such as variables."""
    return [Unsolved(node) for node in in_order(outputs) if node.fn is None]


def evaluate(
    outputs, value_of_input, apply=lambda fn, args, kwargs: fn(*args, **kwargs)
):
    """Compute `outputs` again, with new values for the inputs. `apply` computes each step, by default with NumPy."""
    done = {}
    get = functools.partial(
        tree,
        lambda x: (
            done[id(x.node if type(x) is Unsolved else x)]
            if type(x) in (Unsolved, Node)
            else x
        ),
    )
    with np.errstate(all="ignore"):
        for node in in_order(outputs):
            done[id(node)] = (
                value_of_input(node)
                if node.fn is None
                else apply(node.fn, get(node.args), get(node.kwargs))
            )
    return get(outputs)


##### What `aerosandbox.numpy._dispatch` asks each library for


# NumPy's protocols hand over calls with arrays, but not with lists that contain them, except for these functions
_JOINS = {"stack", "concatenate", "vstack", "hstack", "dstack", "column_stack"}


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
}


def call(path: str, *args, **kwargs):
    if path in _CONVERSIONS:
        return _CONVERSIONS[path](*args, **kwargs)
    if path in _JOINS:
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


def try_values(x, n: int = 8):
    """See `aerosandbox.numpy.try_values()`. This computes them one by one, when they are needed."""
    x = as_array(x)
    if not np.any(np.isnan(value_of(x))):  # Expressions of CasADi have no initial guess
        yield value_of(x)
    for seed in range(n):
        rng = np.random.default_rng(seed)
        values = {}

        def draw(node):
            if node not in values:
                shape = np.shape(node.value)
                values[node] = 10 ** rng.uniform(-2, 3, shape) * rng.choice([-1, 1])
            return values[node]

        yield evaluate(x, draw)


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
