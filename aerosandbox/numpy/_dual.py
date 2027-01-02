"""
Numbers with their exact derivatives along a few directions: automatic differentiation in forward mode, with NumPy.

A `Dual` array holds a value, a NumPy array, and its derivatives along k directions, the `tangent`, of the shape
(k, *shape of the value). The directions lead, so NumPy's broadcasting, indexing and reductions take them as one more axis in
front of the batch. NumPy's own protocols bring each call here, as for the unknowns of an `Opti` (see `_unsolved.py`): NumPy
computes the value, and the rule of the function computes the derivatives from it. The rules of the ufuncs are in one table,
`UFUNCS`. Functions that only move elements, such as `np.stack()` and indexing, move the derivatives the same way, and
functions that `_unsolved.COMPOSITES` writes with others use those.

This stays inside AeroSandbox: `run_with_stability_derivatives()` gives an analysis such arrays, and takes plain arrays out of
its results again. A step that has derivatives of its own, such as NeuralFoil in one block, says so with an `Operation`'s
`forward`.
"""

import math
import operator
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from aerosandbox.numpy import _dispatch, _unsolved
from aerosandbox.numpy._dispatch import _libraries
from aerosandbox.numpy._unsolved import (
    ACCUMULATIONS,
    COMPOSITES,
    INDICES,
    ONLY_SHAPE,
    NoValueYet,
    REDUCTIONS,
    WRITERS,
    _Operators,
    tree,
)


class Dual(_Operators):
    """An array of numbers, with their derivatives along some directions, `tangent[i]` along the ith one."""

    __slots__ = ("value", "tangent")

    def __init__(self, value, tangent):
        self.value, self.tangent = value, tangent

    def __array_namespace__(self, *, api_version=None):
        import aerosandbox.numpy

        return aerosandbox.numpy

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out = kwargs.pop("out", None)
        if out is not None:  # As for `a += x`, with a NumPy array `a`
            result = getattr(ufunc, method)(*inputs, **kwargs)
            _dispatch.invalidate(out[0], inputs)
            return result
        if method == "reduce" and ufunc in REDUCTIONS:
            kwargs.setdefault("axis", 0)
            return REDUCTIONS[ufunc](*inputs, **kwargs)
        if method == "accumulate" and ufunc in _ACCUMULATIONS:
            kwargs.setdefault("axis", 0)
            return _ACCUMULATIONS[ufunc](*inputs, **kwargs)
        if method != "__call__":
            raise TypeError(
                f"np.{ufunc.__name__}.{method}() has no derivatives here. Write it with other functions."
            )
        return apply_ufunc(ufunc, inputs, kwargs)

    def __array_function__(self, func, types, args, kwargs):
        if _unsolved._written:
            _check(args)
        rule = FUNCTIONS.get(func)
        if rule is not None:
            return rule(*args, **kwargs)
        if func in VALUES_ONLY:
            return func(*values(args), **values(kwargs))
        if func in MOVES:
            return move(func, args, kwargs)
        if func in COMPOSITES:
            return COMPOSITES[func](*args, **kwargs)
        if func in WRITERS:
            raise TypeError(
                f"`np.{func.__name__}()` cannot write into an array here. Use what it returns, or `x[i] = ...`."
            )
        raise NotImplementedError(
            f"`np.{func.__name__}()` has no rule for its derivatives in `aerosandbox.numpy._dual` yet."
        )

    def __array__(self, *_, **__):
        raise NoValueYet(
            "NumPy cannot put an array with derivatives into one of its own. Use `import aerosandbox.numpy as np`, where "
            "`np.array([x, y])` works, or `np.stack([x, y])`."
        )

    def _no_number(self, *_, **__):
        raise NoValueYet(
            "This needs a plain number, which would lose the derivatives. In formulas, use `np.where()` instead of `if`, "
            "and `np.sin()` instead of `math.sin()`."
        )

    __float__ = __int__ = __index__ = __complex__ = item = tolist = _no_number
    __hash__ = object.__hash__

    def __bool__(self):
        return bool(self.value)

    def __format__(self, spec):
        return format(self.value, spec)

    def __repr__(self):
        return f"Dual({self.value!r}, tangent={self.tangent!r})"

    def __getitem__(self, i):
        if _unsolved._written:
            _unsolved.check_value(self.value)
        if type(i) is tuple and any(type(j) is Dual for j in i) or type(i) is Dual:
            i = values(i)
        value = self.value[i]
        index = i if type(i) is tuple else (i,)
        if len(index) > 1 and any(isinstance(j, (list, np.ndarray)) for j in index):
            # NumPy may put the axes of several arrays in the index first. So take the derivatives of the elements that this
            # selects, by their numbers.
            numbers = np.arange(self.value.size).reshape(self.value.shape)[i]
            return Dual(value, self.tangent.reshape(len(self.tangent), -1)[:, numbers])
        return Dual(value, self.tangent[(slice(None), *index)])

    def __setitem__(self, i, new):
        # Like an unsolved array, this owns its elements: parts taken before raise where they are used (see
        # `_unsolved._written`), as tangents are shared by identity (`x + 1`), so they can't follow a write in place.
        i = values(i)
        old = self.value
        if type(old) is np.ndarray and id(old.base) in _unsolved._written:
            raise TypeError(
                "This array is a part of another one, and with NumPy's arrays, this would change both. Set the "
                "elements of the other one, as in `A[0, 1] = 5` instead of `A[0][1] = 5`, or make a copy first: "
                "`np.array(x)`."
            )
        value = np.array(self.value, dtype=float)
        value[i] = values(new)
        numbers = np.arange(value.size).reshape(value.shape)[i]
        tangent = np.array(self.tangent, dtype=float).reshape(len(self.tangent), -1)
        tangent[:, numbers] = (
            _lift(new.tangent, np.ndim(numbers)) if type(new) is Dual else 0.0
        )
        self.value, self.tangent = value, tangent.reshape(self.tangent.shape)
        if type(old) is np.ndarray and old.base is None:  # (Not of a part, whose value is a view: as `row += 1`)
            _unsolved.note_write(old, value, i)

    def fill(self, value):
        self[...] = value

    def __len__(self):
        return len(self.value)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __copy__(self):
        return Dual(self.value.copy(), self.tangent.copy())

    copy = __copy__

    def __deepcopy__(self, memo):
        return self.__copy__()

    def __reduce__(self):
        return Dual, (self.value, self.tangent)

    def reshape(self, *shape, **kwargs):
        return np.reshape(self, shape[0] if len(shape) == 1 else shape, **kwargs)

    def astype(self, dtype, **_):
        if np.dtype(dtype).kind != "f":
            raise TypeError(
                f"Arrays with derivatives contain floats, and cannot become {dtype}."
            )
        return self

    def __round__(self, ndigits=0):
        return np.round(self, ndigits)

    if TYPE_CHECKING:  # What the lambdas here and the loops below give
        shape: tuple[int, ...]
        ndim: int
        size: int
        dtype: np.dtype
        T: "Dual"
        mT: "Dual"
        real: "Dual"
        flat: "Dual"

        def _method(self, *args: Any, **kwargs: Any) -> "Dual": ...
        def _plain(self, *args: Any, **kwargs: Any) -> np.ndarray | np.generic: ...
        def nonzero(self) -> tuple[np.ndarray, ...]: ...

        sum = mean = max = min = prod = cumsum = cumprod = transpose = _method
        ravel = squeeze = swapaxes = diagonal = trace = repeat = take = _method
        clip = dot = std = var = conj = conjugate = flatten = _method
        # Without derivatives: they are constant between jumps
        all = any = round = searchsorted = argmax = argmin = argsort = _plain
        argpartition = _plain  # Its operators: see `_Operators`
    else:
        shape = property(lambda self: np.shape(self.value))
        ndim = property(lambda self: np.ndim(self.value))
        size = property(lambda self: np.size(self.value))
        dtype = property(lambda self: np.asarray(self.value).dtype)
        T = property(lambda self: np.transpose(self))
        mT = property(lambda self: np.matrix_transpose(self))
        real = property(lambda self: self)
        flat = property(lambda self: np.ravel(self))
        flatten = lambda self, order="C": np.ravel(self, order).copy()
        transpose = lambda self, *axes: np.transpose(self, axes[0] if len(axes) == 1 else axes or None)
        __neg__ = lambda self: Dual(-self.value, -self.tangent)
        __pos__ = lambda self: self


for _name in (
    "sum mean max min prod cumsum cumprod ravel squeeze swapaxes diagonal trace repeat take clip dot all any round "
    "std var conj conjugate searchsorted argmax argmin argsort argpartition nonzero"
).split():
    setattr(Dual, _name, lambda self, *a, _f=getattr(np, _name), **k: _f(self, *a, **k))

_libraries[Dual] = "dual"


def values(x: Any) -> Any:
    """Return the values of the arrays in `x`, also in lists, tuples and dictionaries."""
    if type(x) is Dual:
        return x.value
    if isinstance(x, (list, tuple, dict)):
        return tree(lambda i: i.value if type(i) is Dual else i, x)
    return x


def _check(args) -> None:
    """Raise an error if an array in `args` is a part taken before a write changed it (see `_unsolved._written`)."""
    for x in args:
        if type(x) is Dual:
            _unsolved.check_value(x.value)
        elif isinstance(x, (list, tuple)):
            _check(x)


_unsolved._OWN_FILES.add(__file__)


def _lift(tangent, ndim: int):
    """Return the tangent of an array, with axes of length 1 after the directions, for a result with `ndim` axes."""
    n = ndim + 1 - tangent.ndim
    return (
        tangent
        if n <= 0
        else tangent.reshape(tangent.shape[:1] + (1,) * n + tangent.shape[1:])
    )


def _result(value, tangent):
    """Return a `Dual`, with the tangent broadcast to the shape of the value."""
    shape = tangent.shape[:1] + np.shape(value)
    if tangent.shape != shape:
        tangent = np.broadcast_to(tangent, shape)
    return Dual(value, tangent)


def _n_directions(args) -> int:
    for x in args:
        if type(x) is Dual:
            return len(x.tangent)
        if isinstance(x, (list, tuple)) and (n := _n_directions(x)):
            return n
    return 0


def _tangent(x, k: int):
    """Return the tangent of `x`, of zeros along the k directions if it is a plain array."""
    return x.tangent if type(x) is Dual else np.zeros((k,) + np.shape(x))


##### Ufuncs

LN2, LN10 = math.log(2), math.log(10)

# For each ufunc, the partial derivative of its result y by each input, from y and the inputs. A float is a constant one.
UFUNCS: dict[np.ufunc, tuple[float | Callable[..., Any], ...]] = {
    np.add: (1.0, 1.0),
    np.subtract: (1.0, -1.0),
    np.multiply: (lambda y, a, b: b, lambda y, a, b: a),
    np.divide: (lambda y, a, b: 1 / b, lambda y, a, b: -y / b),
    np.power: (lambda y, a, b: b * a ** (b - 1), lambda y, a, b: y * np.log(a)),
    np.float_power: (lambda y, a, b: b * a ** (b - 1), lambda y, a, b: y * np.log(a)),
    np.maximum: (
        lambda y, a, b: np.greater_equal(a, b),
        lambda y, a, b: np.logical_not(np.greater_equal(a, b)),
    ),
    np.minimum: (
        lambda y, a, b: np.less_equal(a, b),
        lambda y, a, b: np.logical_not(np.less_equal(a, b)),
    ),
    np.fmax: (
        lambda y, a, b: (a >= b) | np.isnan(b),
        lambda y, a, b: (a < b) | np.isnan(a),
    ),
    np.fmin: (
        lambda y, a, b: (a <= b) | np.isnan(b),
        lambda y, a, b: (a > b) | np.isnan(a),
    ),
    np.arctan2: (
        lambda y, a, b: b / (a * a + b * b),
        lambda y, a, b: -a / (a * a + b * b),
    ),
    np.hypot: (lambda y, a, b: a / y, lambda y, a, b: b / y),
    np.remainder: (1.0, lambda y, a, b: -np.floor(a / b)),
    np.fmod: (1.0, lambda y, a, b: -np.trunc(a / b)),
    np.copysign: (lambda y, a, b: np.copysign(1.0, a) * np.copysign(1.0, b), 0.0),
    np.logaddexp: (lambda y, a, b: np.exp(a - y), lambda y, a, b: np.exp(b - y)),
    np.logaddexp2: (lambda y, a, b: 2.0 ** (a - y), lambda y, a, b: 2.0 ** (b - y)),
    np.ldexp: (lambda y, a, b: 2.0**b, 0.0),
    np.negative: (-1.0,),
    np.positive: (1.0,),
    np.conjugate: (1.0,),
    np.sin: (lambda y, x: np.cos(x),),
    np.cos: (lambda y, x: -np.sin(x),),
    np.tan: (lambda y, x: 1 + y * y,),
    np.arcsin: (lambda y, x: 1 / np.sqrt(1 - x * x),),
    np.arccos: (lambda y, x: -1 / np.sqrt(1 - x * x),),
    np.arctan: (lambda y, x: 1 / (1 + x * x),),
    np.sinh: (lambda y, x: np.cosh(x),),
    np.cosh: (lambda y, x: np.sinh(x),),
    np.tanh: (lambda y, x: 1 - y * y,),
    np.arcsinh: (lambda y, x: 1 / np.sqrt(x * x + 1),),
    np.arccosh: (lambda y, x: 1 / np.sqrt(x * x - 1),),
    np.arctanh: (lambda y, x: 1 / (1 - x * x),),
    np.exp: (lambda y, x: y,),
    np.exp2: (lambda y, x: y * LN2,),
    np.expm1: (lambda y, x: y + 1,),
    np.log: (lambda y, x: 1 / x,),
    np.log2: (lambda y, x: 1 / (x * LN2),),
    np.log10: (lambda y, x: 1 / (x * LN10),),
    np.log1p: (lambda y, x: 1 / (1 + x),),
    np.sqrt: (lambda y, x: 0.5 / y,),
    np.cbrt: (lambda y, x: 1 / (3 * y * y),),
    np.square: (lambda y, x: 2 * x,),
    np.reciprocal: (lambda y, x: -y * y,),
    np.absolute: (lambda y, x: np.sign(x),),
    np.fabs: (lambda y, x: np.sign(x),),
    np.deg2rad: (math.pi / 180,),
    np.radians: (math.pi / 180,),
    np.rad2deg: (180 / math.pi,),
    np.degrees: (180 / math.pi,),
}
# Their results are constant between jumps, so they have no derivatives: comparisons, rounding, logic
FLAT = {
    np.floor, np.ceil, np.trunc, np.rint, np.sign, np.floor_divide, np.heaviside, np.signbit, np.isnan, np.isinf,
    np.isfinite, np.less, np.less_equal, np.greater, np.greater_equal, np.equal, np.not_equal, np.logical_and,
    np.logical_or, np.logical_xor, np.logical_not, np.bitwise_and, np.bitwise_or, np.bitwise_xor, np.invert, np.spacing,
}  # fmt: skip


# Functions whose slope can be infinite or NaN where their inputs are finite, as that of `np.sqrt()` at 0, or that of
# `np.exp()` above about 709, where it overflows. Only these pay for `_slope()` and `_times()`; the others multiply as they
# are.
SINGULAR = {
    np.sqrt, np.cbrt, np.arcsin, np.arccos, np.arccosh, np.arctanh, np.log, np.log2, np.log10, np.log1p, np.reciprocal,
    np.divide, np.power, np.float_power, np.arctan2, np.hypot, np.remainder, np.fmod,
    np.exp, np.exp2, np.expm1, np.sinh, np.cosh, np.ldexp,
}  # fmt: skip


def _times(tangent, slope):
    """
    The tangent times the slope of a function. Where the slope is infinite or NaN, as that of `np.sqrt()` at 0, a zero
    tangent stays zero, as CasADi's structural zeros do: so `sqrt(b**2) + a` has the derivative 1 in `a` at b = 0.

    A tangent that is zero only at that point counts as no change too, as `2 * x` at x = 0: there the result is 0 where the
    engine gives NaN, as for `sqrt(2 * x**2)` at a kink, and 0 for `cbrt(x**3)`, whose derivative is 1. Numbers carry no
    structure that could tell the two apart.
    """
    if np.isfinite(slope).all():  # (A method is faster than `np.all()` on small arrays)
        return tangent * slope
    with np.errstate(invalid="ignore", over="ignore"):
        return np.where(tangent == 0, 0.0, tangent * slope)


def _slope(rule, *args):
    """A rule's slope, without NumPy's warning where it is infinite or NaN: `_times()` takes care of those."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return rule(*args)


def apply_ufunc(ufunc, inputs, kwargs):
    if _unsolved._written:
        _check(inputs)
    rules = UFUNCS.get(ufunc)
    if rules is None:
        return _apply_other_ufunc(ufunc, inputs, kwargs)
    if len(inputs) == 1:  # The result has the shape of the input
        (x,) = inputs
        y = ufunc(x.value, **kwargs)
        rule = rules[0]
        if not callable(rule):
            return Dual(y, x.tangent if rule == 1.0 else x.tangent * rule)
        if ufunc in SINGULAR:
            return Dual(y, _times(x.tangent, _slope(rule, y, x.value)))
        return Dual(y, x.tangent * rule(y, x.value))
    a, b = inputs
    a_value = a.value if type(a) is Dual else a
    b_value = b.value if type(b) is Dual else b
    y = ufunc(a_value, b_value, **kwargs)
    ndim, tangent = y.ndim, None
    for x, rule in zip(inputs, rules):
        if type(x) is not Dual:
            continue
        t = x.tangent
        if t.ndim <= ndim:
            t = _lift(t, ndim)
        if not callable(rule):
            if rule == 0.0:
                continue
            if rule != 1.0:
                t = t * rule
        elif ufunc in SINGULAR:
            t = _times(t, _slope(rule, y, a_value, b_value))
        else:
            t = t * rule(y, a_value, b_value)
        tangent = t if tangent is None else tangent + t
    if tangent is None:
        return y
    if tangent.shape[1:] != y.shape:
        tangent = np.broadcast_to(tangent, tangent.shape[:1] + y.shape)
    return Dual(y, tangent)


def _apply_other_ufunc(ufunc, inputs, kwargs):
    if ufunc is np.matmul:
        return matmul(*inputs)
    if ufunc is np.vecdot:
        return np.sum(inputs[0] * inputs[1], axis=kwargs.get("axis", -1))
    y = ufunc(*values(inputs), **kwargs)
    if ufunc in FLAT or ufunc.nout > 1:
        return y
    if ufunc in COMPOSITES:
        return COMPOSITES[ufunc](*inputs, **kwargs)
    raise NotImplementedError(
        f"`np.{ufunc.__name__}()` has no rule for its derivatives in `aerosandbox.numpy._dual` yet."
    )


def _operator(ufunc, reflected=False):
    if reflected:
        return lambda self, other: apply_ufunc(ufunc, (other, self), {})
    return lambda self, other: apply_ufunc(ufunc, (self, other), {})


def _in_place(ufunc):
    """`x += y` and the others: a new array, as for unsolved ones, that writes all of `x` (see `__setitem__`)."""

    def operate(self, other):
        result = apply_ufunc(ufunc, (self, other), {})
        old = self.value
        if type(old) is np.ndarray and old.base is None:
            _unsolved.note_write(old, values(result), ...)
            self.value = old.copy()  # So that another name of it, as `y` in `y = x; x += 1`, gives new parts later
        return result

    return operate


for _name, _ufunc in dict(
    add=np.add, sub=np.subtract, mul=np.multiply, truediv=np.divide, pow=np.power
).items():
    setattr(Dual, f"__{_name}__", _operator(_ufunc))
    setattr(Dual, f"__r{_name}__", _operator(_ufunc, reflected=True))
    setattr(Dual, f"__i{_name}__", _in_place(_ufunc))


def matmul(a, b):
    """`a @ b`: each part of the derivatives as a product, with vectors as matrices of one row or column."""
    a_value, b_value = values(a), values(b)
    y = np.matmul(a_value, b_value)
    a_is_vector, b_is_vector = np.ndim(a_value) == 1, np.ndim(b_value) == 1
    a2 = a_value[None, :] if a_is_vector else a_value
    b2 = b_value[:, None] if b_is_vector else b_value
    ndim = max(np.ndim(a2), np.ndim(b2))
    tangent: Any = 0.0
    if type(a) is Dual:
        ta = a.tangent[:, None, :] if a_is_vector else a.tangent
        tangent = tangent + np.matmul(_lift(ta, ndim), b2)
    if type(b) is Dual:
        tb = b.tangent[..., None] if b_is_vector else b.tangent
        tangent = tangent + np.matmul(a2, _lift(tb, ndim))
    if b_is_vector:
        tangent = tangent[..., 0]
    if a_is_vector:
        tangent = tangent[..., 0, :] if not b_is_vector else tangent[..., 0]
    return _result(y, tangent)


##### Functions


def _axes(axis, ndim: int):
    """Return the axes of the tangent for those of the value."""
    if axis is None:
        return tuple(range(1, ndim + 1))
    if isinstance(axis, (tuple, list)):
        return tuple(i % ndim + 1 for i in axis)
    return axis % ndim + 1


def _sum(a, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
    if out is not None or kwargs:
        raise NotImplementedError("np.sum() with `out` or `where`")
    if type(a) is not Dual:
        a = as_array(a)
        if type(a) is not Dual:
            return np.sum(a, axis=axis, keepdims=keepdims)
    y = np.sum(a.value, axis=axis, keepdims=keepdims)
    return Dual(
        y, np.sum(a.tangent, axis=_axes(axis, np.ndim(a.value)), keepdims=keepdims)
    )


def _mean(a, axis=None, dtype=None, out=None, keepdims=False, **kwargs):
    total = _sum(a, axis, keepdims=keepdims, **kwargs)
    return total / (np.size(values(a)) / max(np.size(values(total)), 1))


def _extreme(choose):
    """`np.max()` or `np.min()`: the derivatives of the first element that has the value."""

    def extreme(a, axis=None, out=None, keepdims=False, initial=None, where=None):
        if out is not None or initial is not None or where is not None:
            raise NotImplementedError(
                "np.max() or np.min() with `out`, `initial` or `where`"
            )
        value, ndim = a.value, np.ndim(a.value)
        axes = (
            tuple(range(ndim))
            if axis is None
            else tuple(np.atleast_1d(axis) % max(ndim, 1))
        )
        y = (np.max if choose is np.argmax else np.min)(
            value, axis=axis, keepdims=keepdims
        )
        if ndim == 0:
            return Dual(y, a.tangent)
        kept = [i for i in range(ndim) if i not in axes]
        order = [*kept, *axes]
        rows = np.transpose(value, order).reshape([value.shape[i] for i in kept] + [-1])
        tangent = np.transpose(a.tangent, [0, *(i + 1 for i in order)])
        tangent = tangent.reshape(tangent.shape[: 1 + len(kept)] + (-1,))
        i = choose(rows, axis=-1)[None, ..., None]
        tangent = np.take_along_axis(tangent, i, -1)[..., 0]
        return Dual(y, tangent.reshape(tangent.shape[:1] + np.shape(y)))

    return extreme


def _prod(a, axis=None, dtype=None, out=None, keepdims=False):
    if axis is None:
        return _prod(np.ravel(a), 0, keepdims=keepdims)
    if isinstance(axis, (tuple, list)):  # One axis after the other, the last first: the others keep their numbers
        for i in sorted(np.atleast_1d(axis) % np.ndim(values(a)), reverse=True):
            a = _prod(a, int(i), keepdims=keepdims)
        return a
    x = np.moveaxis(a, axis, -1)
    # The product of all others, for each element: of those before it and of those after it
    ones = np.ones(x.shape[:-1] + (1,))
    before = np.cumprod(np.concatenate([ones, x.value[..., :-1]], axis=-1), axis=-1)
    after = np.cumprod(np.concatenate([ones, x.value[..., :0:-1]], axis=-1), axis=-1)[
        ..., ::-1
    ]
    y = np.prod(x.value, axis=-1)
    tangent = np.sum(x.tangent * (before * after), axis=-1)
    if keepdims:
        y, tangent = (
            np.expand_dims(y, axis),
            np.expand_dims(tangent, _axes(axis, np.ndim(y) + 1)),
        )
    return Dual(y, tangent)


def _cumsum(a, axis=None, dtype=None, out=None):
    if axis is None:
        a = _ravel(a)
        axis = 0
    return Dual(
        np.cumsum(a.value, axis), np.cumsum(a.tangent, _axes(axis, np.ndim(a.value)))
    )


def _cumprod(a, axis=None, dtype=None, out=None):
    if axis is None:
        a = np.ravel(a)
        axis = 0
    x = _moveaxis(a, axis, -1)
    n = x.shape[-1]
    # Element j is the product of elements 0 to j: its derivative by element i <= j is that of the others
    y = np.cumprod(x.value, axis=-1)
    tangent = np.zeros_like(x.tangent)
    for i in range(n):
        others = np.concatenate(
            [x.value[..., :i], np.ones(x.shape[:-1] + (1,)), x.value[..., i + 1 :]],
            axis=-1,
        )
        tangent[..., i:] += (
            x.tangent[..., i : i + 1] * np.cumprod(others, axis=-1)[None, ..., i:]
        )
    return _moveaxis(Dual(y, tangent), -1, axis)


def _accumulate(ufunc):
    """`ufunc.accumulate()`: one element after the other, by the rule of `ufunc`."""

    def accumulate(x, axis=0, dtype=None, out=None):
        x = np.moveaxis(as_array(x), axis, 0)
        results = [x[0]]
        for item in x[1:]:
            results.append(ufunc(results[-1], item))
        return np.moveaxis(np.stack(results), 0, axis)

    return accumulate


# (Those of `_unsolved.py` for the maximum and minimum call `np.maximum.accumulate()` again, which would come back here)
_ACCUMULATIONS = {**ACCUMULATIONS, np.maximum: _accumulate(np.maximum), np.minimum: _accumulate(np.minimum)}


def _sinc(x):
    value = np.sinc(x.value)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(x.value == 0, 0.0, (np.cos(np.pi * x.value) - value) / x.value)
    return Dual(value, x.tangent * slope)


def _where(condition, x=None, y=None):
    if x is None:
        return np.where(values(condition))
    condition = values(condition)
    value = np.where(condition, values(x), values(y))
    if type(x) is not Dual and type(y) is not Dual:
        return value
    ndim = np.ndim(value)
    tx = _lift(x.tangent, ndim) if type(x) is Dual else 0.0
    ty = _lift(y.tangent, ndim) if isinstance(y, Dual) else 0.0
    return _result(value, np.where(condition, tx, ty))


def _reshape(a, shape=None, order="C", **kwargs):
    shape = kwargs.pop("newshape", shape)
    if type(a) is not Dual:
        return np.reshape(as_array(a), shape, order=order)
    if order != "C":
        return move(np.reshape, (a, shape), {"order": order})
    y = np.reshape(a.value, shape)
    return Dual(y, a.tangent.reshape(a.tangent.shape[:1] + np.shape(y)))


def _same_order(function):
    """A function that changes only the shape, not the order of the elements."""

    def apply(a, *args, **kwargs):
        if type(a) is not Dual:
            return function(as_array(a), *args, **kwargs)
        y = function(a.value, *args, **kwargs)
        return Dual(y, a.tangent.reshape(a.tangent.shape[:1] + np.shape(y)))

    return apply


def _ravel(a, order="C"):
    if order != "C":
        return move(np.ravel, (a,), {"order": order})
    return _same_order(np.ravel)(a)


def _transpose(a, axes=None):
    ndim = np.ndim(a.value)
    axes = range(ndim)[::-1] if axes is None else [i % ndim for i in axes]
    return Dual(
        np.transpose(a.value, axes),
        np.transpose(a.tangent, [0, *(i + 1 for i in axes)]),
    )


def _moveaxis(a, source, destination) -> "Dual":
    ndim = np.ndim(a.value)
    source, destination = (
        _axes(np.atleast_1d(i).tolist(), ndim) for i in (source, destination)
    )
    return Dual(np.moveaxis(a.value, [i - 1 for i in source], [i - 1 for i in destination]),
                np.moveaxis(a.tangent, source, destination))  # fmt: skip


def _swapaxes(a, axis1, axis2):
    ndim = np.ndim(a.value)
    return Dual(
        np.swapaxes(a.value, axis1, axis2),
        np.swapaxes(a.tangent, *_axes((axis1, axis2), ndim)),
    )


def _broadcast_to(array, shape, subok=False):
    y = np.broadcast_to(values(array), shape)
    if type(array) is not Dual:
        return y
    return Dual(
        y,
        np.broadcast_to(
            _lift(array.tangent, y.ndim), array.tangent.shape[:1] + y.shape
        ),
    )


def _stack(arrays, axis=0, out=None, **kwargs):
    arrays = [as_array(x) for x in arrays]
    y = np.stack(values(arrays), axis=axis)
    k = _n_directions(arrays)
    if not k:
        return y
    return Dual(y, np.stack([_tangent(x, k) for x in arrays], axis=axis % y.ndim + 1))


def _concatenate(arrays, axis=0, out=None, **kwargs):
    arrays = [as_array(x) for x in arrays]
    if axis is None:
        return _concatenate([np.ravel(x) for x in arrays])
    y = np.concatenate(values(arrays), axis=axis)
    k = _n_directions(arrays)
    if not k:
        return y
    return Dual(
        y, np.concatenate([_tangent(x, k) for x in arrays], axis=axis % y.ndim + 1)
    )


def _solve(a, b):
    """`np.linalg.solve()`: x = a^-1 b, so dx = a^-1 (db - da x)."""
    y = np.linalg.solve(values(a), values(b))
    is_vector = np.ndim(values(b)) == 1
    x = y[:, None] if is_vector else y
    change = 0.0
    if type(b) is Dual:
        change = b.tangent[..., None] if is_vector else b.tangent
    if type(a) is Dual:
        change = change - np.matmul(a.tangent, x)
    if np.ndim(change) == 0:
        return y
    n = np.shape(change)[0]
    ndim = max(np.ndim(values(a)), np.ndim(x))
    change = _lift(change, ndim)
    tangent = np.linalg.solve(values(a), change)
    return Dual(
        y, tangent[..., 0] if is_vector else tangent.reshape((n,) + np.shape(y))
    )


def _inv(a):
    y = np.linalg.inv(a.value)
    return Dual(y, -(y @ a.tangent @ y))


def _det(a):
    y = np.linalg.det(a.value)
    # d det = det * trace(a^-1 da)
    inverse = np.linalg.inv(a.value)
    return Dual(y, y * np.sum(np.swapaxes(inverse, -1, -2) * a.tangent, axis=(-2, -1)))


def _interp(x, xp, fp, left=None, right=None, period=None):
    """Linear interpolation: the derivatives are those of the segment of each `x`, and linear in `fp`."""
    if period is not None or type(xp) is Dual:
        raise NotImplementedError(
            "np.interp() with `period`, or with derivatives of `xp`"
        )
    x_value, xp, fp_value = values(x), np.asarray(xp, float), values(fp)
    y = np.interp(x_value, xp, fp_value, left=values(left), right=values(right))
    # The position of each `x` among the data points, and its segment
    place = np.interp(x_value, xp, np.arange(len(xp), dtype=float))
    i = np.clip(np.floor(place).astype(int), 0, max(len(xp) - 2, 0))
    j = np.minimum(i + 1, len(xp) - 1)
    weight = place - i
    is_inside = (x_value >= xp[0]) & (x_value <= xp[-1])
    tangent = 0.0
    if type(x) is Dual and len(xp) > 1:
        fp_plain = np.asarray(fp_value, float)
        slope = np.where(is_inside, (fp_plain[j] - fp_plain[i]) / (xp[j] - xp[i]), 0.0)
        tangent = tangent + x.tangent * slope
    if type(fp) is Dual:
        weighted = fp.tangent[:, i] * (1 - weight) + fp.tangent[:, j] * weight
        if left is not None:
            weighted = np.where(x_value < xp[0], 0.0, weighted)
        if right is not None:
            weighted = np.where(x_value > xp[-1], 0.0, weighted)
        tangent = tangent + weighted
    for x_end, end, is_out in (
        (left, xp[0], x_value < xp[0]),
        (right, xp[-1], x_value > xp[-1]),
    ):
        if type(x_end) is Dual:
            tangent = tangent + np.where(is_out, _lift(x_end.tangent, np.ndim(y)), 0.0)
    if np.ndim(tangent) == 0:
        return y
    return _result(y, tangent)


def _sort(a, axis=-1, kind=None, order=None, *, stable=None):
    if axis is None:
        a, axis = _ravel(a), 0
    order = np.argsort(a.value, axis=axis, kind="stable")
    return Dual(
        np.take_along_axis(a.value, order, axis),
        np.take_along_axis(a.tangent, order[None], _axes(axis, np.ndim(a.value))),
    )


def _flat(function):
    """A function whose result is constant between jumps."""
    return lambda *args, **kwargs: function(*values(args), **values(kwargs))


FUNCTIONS = {
    np.sum: _sum, np.mean: _mean, np.max: _extreme(np.argmax), np.amax: _extreme(np.argmax),
    np.min: _extreme(np.argmin), np.amin: _extreme(np.argmin), np.prod: _prod, np.cumsum: _cumsum, np.cumprod: _cumprod,
    np.where: _where, np.reshape: _reshape, np.ravel: _ravel, np.transpose: _transpose, np.moveaxis: _moveaxis,
    np.swapaxes: _swapaxes, np.broadcast_to: _broadcast_to, np.stack: _stack, np.concatenate: _concatenate,
    np.concat: _concatenate, np.squeeze: _same_order(np.squeeze), np.expand_dims: _same_order(np.expand_dims),
    np.copy: _same_order(np.copy), np.linalg.solve: _solve, np.linalg.inv: _inv, np.linalg.det: _det,
    np.interp: _interp, np.sort: _sort, np.matmul: matmul,
    np.sinc: _sinc,
}  # fmt: skip
VALUES_ONLY = {
    *ONLY_SHAPE, *INDICES, np.isclose, np.allclose, np.array_equal, np.count_nonzero, np.isin, np.searchsorted,
    np.digitize, np.round, np.around, np.fix, np.isreal, np.iscomplex, np.all, np.any, np.shares_memory,
    np.may_share_memory, np.histogram, np.bincount,
}  # fmt: skip

# Functions that only move elements: the derivatives move the same way. The first argument is the array, except for joins,
# which take a list of them, and `np.insert()`, whose third argument is one, too.
MOVES = {
    getattr(np, name)
    for name in (
        "matrix_transpose rollaxis unstack split array_split hsplit vsplit dsplit tile repeat resize roll flip flipud "
        "fliplr rot90 diag diagflat diagonal tril triu atleast_1d atleast_2d atleast_3d take take_along_axis delete "
        "insert vstack hstack dstack column_stack block"
    ).split()
} | {np.lib.stride_tricks.sliding_window_view}


def move(func, args, kwargs):
    """
    Apply a function that moves elements: to the values, and to the numbers of the elements, which then say where the
    derivatives go. Number 0 stands for zero derivatives, of plain arrays and of new elements, as from `np.tril()`.
    """
    args = list(args)
    k = _n_directions([args, list(kwargs.values())])
    parts, start = [np.zeros((k, 1))], 1

    def number(x):
        nonlocal start
        x = as_array(x)
        if type(x) is not Dual:
            return np.zeros(np.shape(x), dtype=np.intp)
        parts.append(x.tangent.reshape(k, -1))
        numbers = np.arange(start, start + x.value.size).reshape(x.value.shape)
        start += x.value.size
        return numbers

    numbered = list(args)
    if func.__name__ in _dispatch.JOINS or func is np.block:
        numbered[0] = (
            tree(number, args[0]) if func is np.block else [number(x) for x in args[0]]
        )
        args[0] = (
            values([as_array(x) for x in args[0]])
            if func is not np.block
            else values(args[0])
        )
    else:
        numbered[0] = number(args[0])
        if func is np.insert and len(args) > 2:
            numbered[2] = number(args[2])
    y = func(*values(args), **values(kwargs))
    numbers = func(*numbered, **values(kwargs))
    tangents = np.concatenate(parts, axis=1)
    if isinstance(y, (list, tuple)):
        return type(y)(Dual(v, tangents[:, n]) for v, n in zip(y, numbers))
    return Dual(y, tangents[:, numbers])


##### What `aerosandbox.numpy._dispatch` asks each library for


def as_array(x):
    """Turn a list that contains arrays with derivatives into one such array, as `np.array()` would."""
    if type(x) is Dual or not isinstance(x, (list, tuple)):
        return x
    items = [as_array(i) for i in x]
    if any(type(i) is Dual for i in items):
        return _stack(items)
    return np.array(items)


def _array(x, dtype=None, **_):
    x = as_array(x)
    if type(x) is Dual:
        if dtype is not None and np.dtype(dtype).kind != "f":
            raise TypeError(
                f"Arrays with derivatives contain floats, and cannot become {dtype}."
            )
        return Dual(np.array(x.value, dtype=float), x.tangent)
    return np.array(x, dtype=dtype)


def _put_item(x, new, i):
    """`x[i] = new`, but in a copy."""
    x = as_array(x)
    x = (
        Dual(np.array(x.value, float), x.tangent)
        if type(x) is Dual
        else np.array(x, float)
    )
    if type(x) is not Dual:
        x = Dual(x, _tangent(x, _n_directions([new])))
    x[i] = new
    return x


_CONVERSIONS = {  # NumPy never hands these over
    "array": _array,
    "asarray": lambda x, dtype=None, **_: as_array(x),
    "asanyarray": lambda x, dtype=None, **_: as_array(x),
    "full": lambda shape, x, dtype=None: np.ones(shape) * x,
    "full_like": lambda a, x, dtype=None: np.ones(np.shape(values(a))) * x,
    "put_item": _put_item,
}


_functions = {}


def call(path: str, *args, **kwargs):
    if path in _CONVERSIONS:
        return _CONVERSIONS[path](*args, **kwargs)
    function = _functions.get(path)
    if function is None:
        function = _functions[path] = operator.attrgetter(path)(np)
    if path in _dispatch.JOINS:
        args = ([as_array(x) for x in args[0]], *args[1:])
    elif function is not np.block and any(
        type(x) is list or type(x) is tuple for x in args
    ):
        args = [as_array(x) for x in args]
    if kwargs:  # A tuple of axes stays one
        kwargs = {k: v if k == "axis" else as_array(v) for k, v in kwargs.items()}
    if type(function) is np.ufunc and not kwargs and all(type(x) is Dual for x in args):
        return apply_ufunc(function, args, kwargs)
    return function(*args, **kwargs)


def is_symbolic(x) -> bool:
    return False


def get_value(x):
    return values(as_array(x))


def stop_derivatives(x):
    return get_value(x)


def needs_derivatives(x) -> bool:
    return True


def adopt(x):
    return x


def convert_like(x, like):
    return x


def jacobian(f, x, has_aux: bool = False):
    """Return the derivatives of `f(x)` by numbers `x`, in the shape of `f(x)` and then that of `x`: one run of `f`."""
    x = np.asarray(x, dtype=float)
    directions = np.eye(x.size).reshape((x.size,) + x.shape)
    y, aux = f(Dual(x, directions)) if has_aux else (f(Dual(x, directions)), None)
    y = as_array(y)
    jacobian = np.moveaxis(tangent_of(y, x.size), 0, -1).reshape(
        np.shape(values(y)) + x.shape
    )
    return (jacobian, values(aux)) if has_aux else jacobian


def make(value, tangent) -> Dual:
    """Return an array with these derivatives, of the shape (number of directions, ...the shape of the value)."""
    value = np.asarray(value, dtype=float)
    return Dual(value, np.broadcast_to(tangent, (len(tangent),) + value.shape))


def tangent_of(x, n_directions: int):
    """Return the derivatives of a result along the directions, the first axis. A plain array has none."""
    x = as_array(x)
    if type(x) is Dual:
        return np.asarray(x.tangent)
    return np.zeros((n_directions,) + np.shape(x))


def call_later(f, shapes: tuple, inputs: list) -> tuple:
    """The results of `f` for the values of the inputs, without derivatives."""
    return tuple(f(*[np.asarray(values(x), float) for x in inputs]))
