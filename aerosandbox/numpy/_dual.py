"""
Numbers with their exact derivatives along a few directions: automatic differentiation in forward mode, with NumPy.

A `Dual` array holds a value, a NumPy array, and its derivatives along k directions, the `tangent`, of the shape
(k, *shape of the value). The directions lead, so NumPy's broadcasting, indexing and reductions take them as one more axis in
front of the batch. NumPy's own protocols bring each call here: NumPy computes the value, and the rule of the function
computes the derivatives from it. The rules of the ufuncs are in one table, `UFUNCS`. Functions that only move elements, such
as `np.stack()` and indexing, move the derivatives the same way.

This stays inside AeroSandbox: `run_with_stability_derivatives()` gives an analysis such arrays, and takes plain arrays out of
its results again. Whatever would drop the derivatives, such as `float()` or NumPy's own arrays, raises `NoValue`, and
`run_with_stability_derivatives()` then takes CasADi's derivatives instead. A step that has derivatives of its own, such as
NeuralFoil in one block, says so with `apply_jacobian()`.
"""

import math

import numpy as np

from aerosandbox import _version5


class NoValue(Exception):
    """This would lose the derivatives."""


def tree(function, x):
    """Apply a function to each item in nested lists, tuples and dictionaries."""
    if hasattr(
        type(x), "_map_values"
    ):  # Results and their vectors, which keep their kind (see `aerosandbox.common`)
        return x._map_values(lambda i: tree(function, i))
    if isinstance(x, (list, tuple)):
        return type(x)(tree(function, i) for i in x)
    if isinstance(x, dict):
        return {k: tree(function, v) for k, v in x.items()}
    return function(x)


def contains(x) -> bool:
    """Whether `x`, or an item in it (in lists, tuples and dictionaries), is a `Dual`."""
    if type(x) is Dual:
        return True
    if isinstance(x, (list, tuple)):
        return any(contains(i) for i in _version5.items(x))
    if isinstance(x, dict):
        return any(contains(i) for i in x.values())
    return False


class Dual(np.lib.mixins.NDArrayOperatorsMixin):
    """An array of numbers, with their derivatives along some directions, `tangent[i]` along the ith one."""

    __slots__ = ("value", "tangent")
    __array_priority__ = 100

    def __init__(self, value, tangent):
        self.value, self.tangent = value, tangent

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if kwargs.get("out") is not None or method != "__call__":
            raise NoValue(f"np.{ufunc.__name__}.{method}() with `out`")
        return apply_ufunc(ufunc, inputs, kwargs)

    def __array_function__(self, func, types, args, kwargs):
        rule = FUNCTIONS.get(func)
        if rule is not None:
            return rule(*args, **kwargs)
        if func in VALUES_ONLY:
            return func(*values(args), **values(kwargs))
        if func in MOVES:
            return move(func, args, kwargs)
        raise NoValue(f"`np.{func.__name__}()` has no rule for its derivatives.")

    def __array__(self, *_, **__):
        raise NoValue("NumPy cannot put an array with derivatives into one of its own.")

    def _no_number(self, *_, **__):
        raise NoValue("This needs a plain number, which would lose the derivatives.")

    __float__ = __int__ = __index__ = __complex__ = item = tolist = _no_number
    __hash__ = object.__hash__

    def __bool__(self):
        return bool(self.value)

    def __format__(self, spec):
        return format(self.value, spec)

    def __repr__(self):
        return f"Dual({self.value!r}, tangent={self.tangent!r})"

    def __getitem__(self, i):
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
        i = values(i)
        value = np.array(self.value, dtype=float)
        value[i] = values(new)
        numbers = np.arange(value.size).reshape(value.shape)[i]
        tangent = np.array(self.tangent, dtype=float).reshape(len(self.tangent), -1)
        tangent[:, numbers] = (
            _lift(new.tangent, np.ndim(numbers)) if type(new) is Dual else 0.0
        )
        self.value, self.tangent = value, tangent.reshape(self.tangent.shape)

    def __len__(self):
        return len(self.value)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __copy__(self):
        return Dual(np.copy(self.value), np.copy(self.tangent))

    copy = __copy__

    def __deepcopy__(self, memo):
        return self.__copy__()

    def reshape(self, *shape, **kwargs):
        return np.reshape(self, shape[0] if len(shape) == 1 else shape, **kwargs)

    def astype(self, dtype, **_):
        if np.dtype(dtype).kind != "f":
            raise NoValue(f"Arrays with derivatives contain floats, not {dtype}.")
        return self

    shape = property(lambda self: np.shape(self.value))
    ndim = property(lambda self: np.ndim(self.value))
    size = property(lambda self: np.size(self.value))
    dtype = property(lambda self: np.asarray(self.value).dtype)
    T = property(lambda self: np.transpose(self))
    flat = property(lambda self: np.ravel(self))


for _name in "sum mean max min transpose ravel squeeze dot".split():
    setattr(Dual, _name, lambda self, *a, _f=getattr(np, _name), **k: _f(self, *a, **k))
Dual.flatten = lambda self: np.ravel(self).copy()


def values(x):
    """Return the values of the arrays in `x`, also in lists, tuples and dictionaries."""
    if type(x) is Dual:
        return x.value
    if isinstance(x, (list, tuple, dict)):
        return tree(lambda i: i.value if type(i) is Dual else i, x)
    return x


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
UFUNCS = {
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
    np.logical_or, np.logical_xor, np.logical_not,
}  # fmt: skip


# Functions whose slope can be infinite or NaN where their inputs are finite: as that of `np.sqrt()` at 0, or those of
# `np.exp()` above about 709 and of `np.ldexp()`, which overflow. Only these pay for `_slope()` and `_times()`; the others
# multiply as they are.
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
    if np.isfinite(slope).all():
        return tangent * slope
    with np.errstate(invalid="ignore", over="ignore"):
        return np.where(tangent == 0, 0.0, tangent * slope)


def _slope(rule, *args):
    """A rule's slope, without NumPy's warning where it is infinite or NaN: `_times()` takes care of those."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return rule(*args)


def apply_ufunc(ufunc, inputs, kwargs):
    if kwargs:
        raise NoValue(f"np.{ufunc.__name__}() with {list(kwargs)}")
    rules = UFUNCS.get(ufunc)
    if rules is None:
        if ufunc is np.matmul:
            return matmul(*inputs)
        if ufunc in FLAT:
            return ufunc(*values(inputs))
        raise NoValue(f"`np.{ufunc.__name__}()` has no rule for its derivatives.")
    if len(inputs) == 1:  # The result has the shape of the input
        (x,) = inputs
        y = ufunc(x.value)
        rule = rules[0]
        if type(rule) is float:
            return Dual(y, x.tangent if rule == 1.0 else x.tangent * rule)
        if ufunc in SINGULAR:
            return Dual(y, _times(x.tangent, _slope(rule, y, x.value)))
        return Dual(y, x.tangent * rule(y, x.value))
    a, b = inputs
    a_value = a.value if type(a) is Dual else a
    b_value = b.value if type(b) is Dual else b
    y = ufunc(a_value, b_value)
    ndim, tangent = np.ndim(y), None
    for x, rule in zip(inputs, rules):
        if type(x) is not Dual:
            continue
        t = x.tangent
        if t.ndim <= ndim:
            t = _lift(t, ndim)
        if type(rule) is float:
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
    return _result(y, tangent)


def matmul(a, b):
    """`a @ b`: each part of the derivatives as a product, with vectors as matrices of one row or column."""
    a_value, b_value = values(a), values(b)
    y = np.matmul(a_value, b_value)
    a_is_vector, b_is_vector = np.ndim(a_value) == 1, np.ndim(b_value) == 1
    a2 = a_value[None, :] if a_is_vector else a_value
    b2 = b_value[:, None] if b_is_vector else b_value
    ndim = max(np.ndim(a2), np.ndim(b2))
    tangent = 0.0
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
        raise NoValue("np.sum() with `out` or `where`")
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
            raise NoValue("np.max() or np.min() with `out`, `initial` or `where`")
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


def _cumsum(a, axis=None, dtype=None, out=None):
    if axis is None:
        a = np.ravel(a)
        axis = 0
    return Dual(
        np.cumsum(a.value, axis), np.cumsum(a.tangent, _axes(axis, np.ndim(a.value)))
    )


def _where(condition, x=None, y=None):
    if x is None:
        return np.where(values(condition))
    condition = values(condition)
    value = np.where(condition, values(x), values(y))
    if type(x) is not Dual and type(y) is not Dual:
        return value
    ndim = np.ndim(value)
    tx = _lift(x.tangent, ndim) if type(x) is Dual else 0.0
    ty = _lift(y.tangent, ndim) if type(y) is Dual else 0.0
    return _result(value, np.where(condition, tx, ty))


def _reshape(a, shape=None, order="C", **kwargs):
    shape = kwargs.pop("newshape", shape)
    a = as_array(a)
    if type(a) is not Dual:
        return np.reshape(a, shape, order=order)
    if order != "C":
        return move(np.reshape, (a, shape), {"order": order})
    y = np.reshape(a.value, shape)
    return Dual(y, a.tangent.reshape(a.tangent.shape[:1] + np.shape(y)))


def _same_order(function):
    """A function that changes only the shape, not the order of the elements."""

    def apply(a, *args, **kwargs):
        a = as_array(a)
        if type(a) is not Dual:
            return function(a, *args, **kwargs)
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


def _broadcast_arrays(*args, subok=False):
    shape = np.broadcast_shapes(*(np.shape(values(x)) for x in args))
    return [_broadcast_to(x, shape) for x in args]


def _stack(arrays, axis=0, out=None, **kwargs):
    arrays = [as_array(x) for x in arrays]
    y = np.stack(values(arrays), axis=axis)
    k = _n_directions(arrays)
    if not k:
        return y
    tangents = [np.broadcast_to(_tangent(x, k), (k,) + np.shape(x)) for x in arrays]
    return Dual(y, np.stack(tangents, axis=axis % y.ndim + 1))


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


def _cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None):
    """`np.cross()`: d(a x b) = da x b + a x db."""
    if axis is not None:
        axisa = axisb = axisc = axis
    a_value, b_value = values(a), values(b)
    y = np.cross(a_value, b_value, axisa=axisa, axisb=axisb, axisc=axisc)
    # Along the tangents, with one more axis in front
    axes = {
        name: i if i < 0 else i + 1
        for name, i in dict(axisa=axisa, axisb=axisb, axisc=axisc).items()
    }
    tangent = 0.0
    if type(a) is Dual:
        tangent = tangent + np.cross(a.tangent, np.asarray(b_value)[None], **axes)
    if type(b) is Dual:
        tangent = tangent + np.cross(np.asarray(a_value)[None], b.tangent, **axes)
    return _result(y, tangent)


def _norm(x, ord=None, axis=None, keepdims=False):
    """`np.linalg.norm()`, only the 2-norm of vectors, or the Frobenius norm."""
    if not (
        ord is None or (ord == 2 and (np.ndim(values(x)) == 1 or isinstance(axis, int)))
    ):
        raise NoValue(f"np.linalg.norm() with ord={ord}")
    return np.sqrt(_sum(x * x, axis=axis, keepdims=keepdims))


def _solve(a, b):
    """`np.linalg.solve()`: x = a^-1 b, so dx = a^-1 (db - da x)."""
    if type(a) is not Dual and type(b) is Dual and np.ndim(a) == 2 and b.ndim <= 2:
        # One factorization of `a`, for the values and the derivatives together
        n, k = len(a), len(b.tangent)
        value = np.reshape(b.value, (n, -1))
        m = value.shape[1]
        tangent = np.moveaxis(b.tangent.reshape(k, n, m), 0, 1).reshape(n, k * m)
        x = np.linalg.solve(a, np.concatenate([value, tangent], axis=1))
        tangent = np.moveaxis(x[:, m:].reshape(n, k, m), 1, 0)
        return Dual(x[:, :m].reshape(b.shape), tangent.reshape(b.tangent.shape))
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
    n = len(change)
    change = _lift(change, max(np.ndim(values(a)), np.ndim(x)))
    tangent = np.linalg.solve(values(a), change)
    return Dual(
        y, tangent[..., 0] if is_vector else tangent.reshape((n,) + np.shape(y))
    )


def _inv(a):
    y = np.linalg.inv(a.value)
    return Dual(y, -(y @ a.tangent @ y))


def _interp(x, xp, fp, left=None, right=None, period=None):
    """Linear interpolation, with derivatives only of `x`: those of the segment of each `x`."""
    if period is not None or contains([xp, fp, left, right]):
        raise NoValue("np.interp() with `period`, or with derivatives of `xp` or `fp`")
    xp, fp = np.asarray(xp, float), np.asarray(fp, float)
    y = np.interp(x.value, xp, fp, left=left, right=right)
    if len(xp) < 2:
        return y
    place = np.interp(x.value, xp, np.arange(len(xp), dtype=float))
    i = np.clip(np.floor(place).astype(int), 0, len(xp) - 2)
    slope = (fp[i + 1] - fp[i]) / (xp[i + 1] - xp[i])
    slope = np.where((x.value >= xp[0]) & (x.value <= xp[-1]), slope, 0.0)
    return _result(y, x.tangent * slope)


FUNCTIONS = {
    np.sum: _sum, np.mean: _mean, np.max: _extreme(np.argmax), np.amax: _extreme(np.argmax),
    np.min: _extreme(np.argmin), np.amin: _extreme(np.argmin), np.cumsum: _cumsum, np.where: _where,
    np.reshape: _reshape, np.ravel: _ravel, np.transpose: _transpose, np.broadcast_to: _broadcast_to, np.broadcast_arrays: _broadcast_arrays, np.stack: _stack,
    np.concatenate: _concatenate, np.squeeze: _same_order(np.squeeze), np.expand_dims: _same_order(np.expand_dims),
    np.atleast_1d: _same_order(np.atleast_1d), np.copy: _same_order(np.copy), np.cross: _cross, np.linalg.norm: _norm, np.linalg.solve: _solve,
    np.linalg.inv: _inv, np.interp: _interp, np.matmul: matmul,
}  # fmt: skip
VALUES_ONLY = {
    np.shape, np.ndim, np.size, np.zeros_like, np.ones_like, np.empty_like, np.argmax, np.argmin, np.argsort,
    np.nonzero, np.flatnonzero, np.isclose, np.allclose, np.array_equal, np.all, np.any, np.result_type,
    np.searchsorted,
}  # fmt: skip

# Functions that only move elements: the derivatives move the same way. The first argument is the array, except for joins,
# which take a list of them.
JOINS = {np.vstack, np.hstack, np.dstack, np.column_stack}
MOVES = JOINS | {
    getattr(np, name)
    for name in (
        "tile repeat roll flip diag diagonal tril triu atleast_2d take take_along_axis delete swapaxes moveaxis split"
    ).split()
}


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
        parts.append(
            np.broadcast_to(x.tangent, (k,) + np.shape(x.value)).reshape(k, -1)
        )
        numbers = np.arange(start, start + x.value.size).reshape(x.value.shape)
        start += x.value.size
        return numbers

    numbered = list(args)
    if func in JOINS:
        numbered[0] = [number(x) for x in args[0]]
        args[0] = values([as_array(x) for x in args[0]])
    else:
        numbered[0] = number(args[0])
    y = func(*values(args), **values(kwargs))
    numbers = func(*numbered, **values(kwargs))
    tangents = np.concatenate(parts, axis=1)
    if isinstance(y, (list, tuple)):
        return type(y)(Dual(v, tangents[:, n]) for v, n in zip(y, numbers))
    return Dual(y, tangents[:, numbers])


def as_array(x):
    """Turn a list that contains arrays with derivatives into one such array, as `np.array()` would."""
    if type(x) is Dual or not isinstance(x, (list, tuple)):
        return x
    items = [as_array(i) for i in x]
    if any(type(i) is Dual for i in items):
        return _stack(items)
    return np.array(items)


def apply_jacobian(function, jacobian, x):
    """
    Apply a step that has derivatives of its own to arrays with derivatives: `function(value)` gives the result, and
    `jacobian(value)` its derivatives by each element of the input, of the shape (*result's shape, *input's shape).
    """
    if type(x) is not Dual:
        return function(x)
    y = function(x.value)
    J = jacobian(x.value)
    n = np.ndim(x.value)
    tangent = np.tensordot(
        x.tangent, J, axes=(tuple(range(1, n + 1)), tuple(range(J.ndim - n, J.ndim)))
    )
    return Dual(y, tangent)


def make(value, tangent) -> Dual:
    """Return an array with these derivatives, of the shape (number of directions, ...the shape of the value)."""
    value = np.asarray(value, dtype=float)
    tangent = np.asarray(tangent, dtype=float)
    return Dual(
        value,
        np.broadcast_to(_lift(tangent, value.ndim), tangent.shape[:1] + value.shape),
    )


def tangent_of(x, n_directions: int):
    """Return the derivatives of a result along the directions, the first axis. A plain array has none."""
    x = as_array(x)
    if type(x) is Dual:
        return np.asarray(x.tangent)
    return np.zeros((n_directions,) + np.shape(x))


_SCALARS = (float, int, np.float64)


def _is_scalar(x) -> bool:
    return type(x) in _SCALARS


def _same_shapes(a, b) -> bool:
    return type(b) is Dual and a.tangent.shape == b.tangent.shape


# The operators, without NumPy's dispatch, and the most common cases first: they take most of the time of a run.
def _add(self, other):
    if _same_shapes(self, other):
        return Dual(self.value + other.value, self.tangent + other.tangent)
    if _is_scalar(other):
        return Dual(self.value + other, self.tangent)
    return apply_ufunc(np.add, (self, other), {})


def _subtract(self, other):
    if _same_shapes(self, other):
        return Dual(self.value - other.value, self.tangent - other.tangent)
    if _is_scalar(other):
        return Dual(self.value - other, self.tangent)
    return apply_ufunc(np.subtract, (self, other), {})


def _reverse_subtract(self, other):
    if _is_scalar(other):
        return Dual(other - self.value, -self.tangent)
    return apply_ufunc(np.subtract, (other, self), {})


def _multiply(self, other):
    if _same_shapes(self, other):
        return Dual(
            self.value * other.value,
            self.tangent * other.value + other.tangent * self.value,
        )
    if _is_scalar(other):
        return Dual(self.value * other, self.tangent * other)
    return apply_ufunc(np.multiply, (self, other), {})


def _divide(self, other):
    if _same_shapes(self, other):
        y = self.value / other.value
        return Dual(y, (self.tangent - other.tangent * y) / other.value)
    if _is_scalar(other):
        return Dual(self.value / other, self.tangent / other)
    return apply_ufunc(np.divide, (self, other), {})


def _reverse_divide(self, other):
    if _is_scalar(other):
        y = other / self.value
        return Dual(y, self.tangent * (-y / self.value))
    return apply_ufunc(np.divide, (other, self), {})


def _power(self, other):
    if _is_scalar(other):
        return Dual(
            self.value**other,
            _times(self.tangent, _slope(lambda: other * self.value ** (other - 1))),
        )
    return apply_ufunc(np.power, (self, other), {})


# `x += y` makes a new array, as for numbers: arrays with derivatives are not changed in place.
Dual.__add__ = Dual.__radd__ = Dual.__iadd__ = _add
Dual.__sub__ = Dual.__isub__ = _subtract
Dual.__rsub__ = _reverse_subtract
Dual.__mul__ = Dual.__rmul__ = Dual.__imul__ = _multiply
Dual.__truediv__ = Dual.__itruediv__ = _divide
Dual.__rtruediv__ = _reverse_divide
Dual.__pow__ = Dual.__ipow__ = _power
Dual.__rpow__ = lambda self, other: apply_ufunc(np.power, (other, self), {})
Dual.__neg__ = lambda self: Dual(-self.value, -self.tangent)
Dual.__pos__ = lambda self: self
