"""PyTorch's functions with NumPy's names and arguments."""

import functools
import operator

import numpy as np
import torch

from aerosandbox.numpy._dispatch import JOINS, factorize, give_up, library_of


class Array(torch.Tensor):
    """A tensor that also works together with NumPy arrays: they become tensors of its device and precision.

    A plain tensor raises an error for `ndarray * tensor`. Everything else stays as in `torch.Tensor`.
    """

    # For masks and indices: the type of the floats that they were made from
    precision: torch.dtype | None = None

    @classmethod
    def __torch_function__(cls, function, types, args=(), kwargs=None):
        result = super().__torch_function__(function, types, args, kwargs or {})
        if type(result) is cls:
            with torch._C.DisableTorchFunctionSubclass():
                if not result.is_floating_point():
                    result.precision = _get_precision(_find(args))
        return result

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """NumPy calls this for `ndarray * tensor`."""
        if library_of(inputs) == "unsolved":
            return NotImplemented  # So NumPy asks the unknown of the `Opti`
        out = kwargs.pop("out", None)
        if out is not None:
            result = getattr(ufunc, method)(*inputs, **kwargs)
            give_up(out[0], inputs)
            return result
        if method != "__call__":
            raise TypeError(f"np.{ufunc.__name__}.{method}() does not work on tensors.")
        return call(ufunc.__name__, *inputs, **kwargs)


def _wrap(result, args):
    """Turn the tensors in the result of an operation into `Array`. Its arguments give the precision of masks and indices."""
    if isinstance(result, (list, tuple)):
        return type(result)(_wrap(x, args) for x in result)
    if type(result) is torch.Tensor:
        result = result.as_subclass(Array)
    if type(result) is Array and not result.is_floating_point():
        result.precision = _get_precision(_find(args))
    return result


def _apply(function, args, kwargs=None):
    """Call a function of PyTorch. Results of integers and masks have NumPy's precision, such as `np.sum(x > 0) / 3`."""
    kwargs = kwargs or {}
    result = function(*args, **kwargs)
    if isinstance(result, torch.Tensor) and result.is_floating_point():
        source = _find(args)
        if source is not None and not source.is_floating_point():
            dtype = _get_precision(source) or torch.float64
            args = [x.to(dtype) if isinstance(x, torch.Tensor) else x for x in args]
            result = function(*args, **kwargs)
    args = [*args, *kwargs.values()]
    if type(result) is torch.Tensor and id(result) not in map(id, args):
        # This is new, so nobody else has it. `as_subclass()` would be one more step to differentiate.
        result.__class__ = Array
    return _wrap(result, args)


_OPERATORS = (
    "add sub mul truediv rtruediv floordiv mod pow matmul lt le gt ge eq ne and or"
)

for _name in _OPERATORS.split():

    def _operator(self, other, _original=getattr(torch.Tensor, f"__{_name}__")):
        if library_of(other) == "unsolved":
            return NotImplemented
        with torch._C.DisableTorchFunctionSubclass():
            if isinstance(other, (np.ndarray, np.generic)):
                other = _tensor(other, self)
                # PyTorch does not multiply matrices of integers and floats
                if _original.__name__ == "__matmul__":
                    self, other = _promote([self, other])
            return _apply(_original, [self, other])

    setattr(Array, f"__{_name}__", _operator)

for _name in "add sub mul truediv pow".split():
    # `x += y` makes a new tensor, as for a NumPy number. In PyTorch, it would also change all other names of `x`.
    setattr(Array, f"__i{_name}__", getattr(Array, f"__{_name}__"))

# PyTorch refuses to copy the result of a calculation
Array.__deepcopy__ = lambda self, memo: self.clone()
# PyTorch formats only its own class, as in `f"{x:.3f}"`
Array.__format__ = lambda self, spec: format(self.as_subclass(torch.Tensor), spec)


def _getitem(self, index):
    """Also take slices with a negative step, such as `x[::-1]`, as in NumPy and JAX."""
    with torch._C.DisableTorchFunctionSubclass():
        return _apply(_get_item, [self, index])


def _get_item(self, index):
    indices = list(index) if isinstance(index, tuple) else [index]
    axis = 0
    for k, i in enumerate(indices):
        if i is Ellipsis:  # Count the axes from the end
            axis = -sum(j is not None for j in indices[k + 1 :])
        elif i is not None:
            if isinstance(i, slice) and i.step is not None and i.step < 0:
                numbers = torch.arange(*i.indices(self.shape[axis]), device=self.device)
                self, indices[k] = torch.index_select(self, axis, numbers), slice(None)
            axis += 1
    return torch.Tensor.__getitem__(
        self, tuple(indices) if isinstance(index, tuple) else indices[0]
    )


Array.__getitem__ = _getitem


def _without_derivatives(x):
    while torch._C._functorch.is_gradtrackingtensor(x):  # In `torch.func.grad()`
        x = torch._C._functorch.get_unwrapped(x)
    return x


def is_symbolic(x) -> bool:
    return torch._C._functorch.is_batchedtensor(_without_derivatives(x))


def get_value(x) -> np.ndarray:
    if is_symbolic(x):
        return np.full(x.shape, np.nan)
    with torch._C._DisableFuncTorch():
        return _without_derivatives(x).detach().cpu().numpy()


def needs_derivatives(x) -> bool:
    return (
        (torch.is_grad_enabled() and x.requires_grad)
        or torch._C._functorch.is_functorch_wrapped_tensor(x)
        or torch.autograd.forward_ad.unpack_dual(x).tangent is not None
    )


def change_precision(x, dtype=None):
    return x.to(dtype or torch.float64) if x.is_floating_point() else x


def adopt(x) -> Array:
    return x if isinstance(x, Array) else x.as_subclass(Array)


def stop_derivatives(x):
    return x.detach()


def gradient(f, x: torch.Tensor) -> Array:
    return torch.func.grad(lambda x: f(adopt(x)))(x)


vectorize = torch.vmap


class _Solve(torch.autograd.Function):
    """
    Solve linear equations with a sparse matrix that SciPy factorized.

    The solution is linear in `b`, so its derivatives are the solutions for the derivatives of `b`. For `b == 0`, this needs
    no factors, so that an error comes only if somebody needs derivatives.
    """

    @staticmethod
    def forward(b, get_factors, trans):
        if not b.any():
            return torch.zeros_like(b)
        columns = b.detach().cpu().numpy().astype(float).reshape(len(b), -1)
        x = get_factors().solve(columns, trans).reshape(b.shape)
        return torch.as_tensor(x, dtype=b.dtype, device=b.device)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.settings = inputs[1:]

    @staticmethod
    def backward(ctx, gradient):
        get_factors, trans = ctx.settings
        x = _Solve.apply(gradient, get_factors, "N" if trans == "T" else "T")
        return x, None, None

    @staticmethod
    def jvp(ctx, tangent, *_):
        return _Solve.apply(tangent, *ctx.settings)

    @staticmethod
    def vmap(info, in_dims, b, *settings):
        return _Solve.apply(b.movedim(in_dims[0], -1), *settings), b.ndim - 1


def solve_sparse(rows, columns, entries, b: torch.Tensor) -> Array:
    get_factors = functools.cache(lambda: factorize(rows, columns, entries))
    return adopt(_Solve.apply(b, get_factors, "N"))


def call_later(f, shapes: tuple, inputs: list) -> tuple:
    raise NotImplementedError(
        "`torch.vmap()` cannot go through a solver. Use a loop, or `torch.stack([f(x) for x in xs])`."
    )


def convert_like(x, like) -> Array:
    return adopt(_tensor(x, _find(like)))


def _find(x):
    """Return a tensor in `x`, if possible one of floats: its device and its precision count for all constants."""
    if isinstance(x, torch.Tensor):
        return x
    found = None
    if isinstance(x, (list, tuple)):
        for i in x:
            tensor = _find(i)
            if tensor is not None and tensor.is_floating_point():
                return tensor
            found = tensor if found is None else found
    return found


def _get_precision(x) -> torch.dtype | None:
    if x is None or x.is_floating_point():
        return x if x is None else x.dtype
    return getattr(x, "precision", None)


def _tensor(x, like: torch.Tensor):
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (list, tuple)) and _find(x) is not None:
        return torch.stack(torch.broadcast_tensors(*[_tensor(i, like) for i in x]))
    x = np.asarray(x)
    if x.dtype.kind == "f":
        return torch.as_tensor(x.copy(), dtype=_get_precision(like), device=like.device)
    return torch.as_tensor(x.copy(), device=like.device)


def _promote(tensors):
    """Convert all to the most general type among them. PyTorch does that for elementwise operations only."""
    dtype = functools.reduce(torch.promote_types, [t.dtype for t in tensors])
    return [t.to(dtype) for t in tensors]


def _convert(x, dtype):
    if dtype is None or np.dtype(dtype).kind == "f" and x.is_floating_point():
        return x
    kinds = {"f": _get_precision(x) or torch.float64, "i": torch.int64, "b": torch.bool}
    return x.to(kinds[np.dtype(dtype).kind])


def _reduction(function):
    def reduce(x, axis=None, keepdims=False):
        if x.dtype == torch.bool and function not in (torch.any, torch.all):
            x = x.long()
        if function is torch.mean and not x.is_floating_point():
            x = _convert(x, float)
        if axis is None:
            result = function(x)
            return result.reshape([1] * x.ndim) if keepdims else result
        return function(x, axis, keepdim=keepdims)

    return reduce


def _prod(x, axis=None, keepdim=False):
    if axis is None:
        return torch.prod(x)
    for i in sorted(np.atleast_1d(axis) % x.ndim, reverse=True):
        x = torch.prod(x, int(i), keepdim)
    return x


def _join(function):
    def join(arrays, axis=0):
        like = _find(arrays)
        return function(_promote([_tensor(i, like) for i in arrays]), axis)

    return join


def _interp(x, xp, fp, left=None, right=None, period=None):
    x, xp, fp = _promote([x, xp, fp])
    if period is not None:
        left = right = None  # As in NumPy
        x, xp = x % period, xp % period
        order = torch.argsort(xp)
        xp, fp = xp[order], fp[order]
        xp = torch.cat([xp[-1:] - period, xp, xp[:1] + period])
        fp = torch.cat([fp[-1:], fp, fp[:1]])
    i = torch.clamp(
        torch.searchsorted(
            xp.detach().contiguous(), x.detach().contiguous(), right=True
        )
        - 1,
        0,
        len(xp) - 2,
    )
    slope = (fp[i + 1] - fp[i]) / (xp[i + 1] - xp[i])
    y = fp[i] + slope * (torch.clamp(x, xp[0], xp[-1]) - xp[i])
    y = y if left is None else torch.where(x < xp[0], left, y)
    return y if right is None else torch.where(x > xp[-1], right, y)


def _linspace(start, stop, num=50):
    start, stop = torch.broadcast_tensors(*_promote([start, stop]))
    t = torch.linspace(0, 1, num, dtype=start.dtype, device=start.device).reshape(
        -1, *[1] * start.ndim
    )
    return start + (stop - start) * t


def _transpose(x, axes=None):
    return torch.permute(x, axes or tuple(range(x.ndim))[::-1])


def _reshape(x, shape, order="C"):
    shape = (shape,) if isinstance(shape, int) else tuple(int(i) for i in shape)
    if order != "F":
        return x.reshape(shape)
    return _transpose(_transpose(x).reshape(shape[::-1]))


def _unique(x, return_inverse=False):
    values, inverse = torch.unique(x.detach(), return_inverse=True)
    # `torch.unique` has no gradient, so take each value from `x` itself
    first = torch.stack(
        [torch.nonzero(inverse.reshape(-1) == i)[0, 0] for i in range(len(values))]
    )
    values = x.reshape(-1)[first]
    return (values, inverse) if return_inverse else values


def _cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None):
    if axis is not None:
        axisa = axisb = axisc = axis
    a, b = torch.broadcast_tensors(a.movedim(axisa, -1), b.movedim(axisb, -1))
    return torch.linalg.cross(a, b, dim=-1).movedim(-1, axisc)


def _norm(x, ord=None, axis=None, keepdims=False):
    return torch.linalg.norm(x, ord=ord, dim=axis, keepdim=keepdims)


def _put_item(x, new, i):
    x = x.clone()
    x[i] = new
    return x


# Those whose name or arguments differ, after conversion of all arguments to tensors
_FUNCTIONS = dict(
    array=lambda x, dtype=None: _convert(x, dtype).clone(),
    asarray=lambda x, dtype=None: _convert(x, dtype),
    copy=torch.clone,
    concatenate=_join(torch.cat),
    stack=_join(
        lambda arrays, axis: torch.stack(torch.broadcast_tensors(*arrays), axis)
    ),
    hstack=lambda x: _join(torch.cat)(
        [torch.atleast_1d(i) for i in x], 0 if x[0].ndim < 2 else 1
    ),
    vstack=lambda x: _join(torch.cat)([torch.atleast_2d(i) for i in x], 0),
    column_stack=lambda x: _join(torch.cat)(
        [i[:, None] if i.ndim == 1 else i for i in x], 1
    ),
    expand_dims=torch.unsqueeze,
    shape=lambda x: tuple(x.shape),
    ndim=lambda x: x.ndim,
    size=lambda x, axis=None: x.numel() if axis is None else x.shape[axis],
    reshape=_reshape,
    ravel=lambda x, order="C": _reshape(x, -1, order),
    transpose=_transpose,
    matrix_transpose=lambda x: x.mT,
    tile=lambda x, reps: torch.tile(
        x, (reps,) if isinstance(reps, int) else tuple(reps)
    ),
    repeat=lambda x, n, axis=None: torch.repeat_interleave(x, n, axis),
    roll=lambda x, shift, axis=None: torch.roll(
        x, shift if np.ndim(axis) == np.ndim(shift) else (shift,) * len(axis), axis
    ),
    take=lambda x, i, axis=None: (
        x.reshape(-1)[i]
        if axis is None
        else torch.movedim(torch.movedim(x, axis, 0)[i], 0, axis)
    ),
    flip=lambda x, axis=None: torch.flip(
        x, tuple(range(x.ndim)) if axis is None else (axis,)
    ),
    broadcast_arrays=torch.broadcast_tensors,
    sum=_reduction(torch.sum),
    mean=_reduction(torch.mean),
    prod=_reduction(_prod),
    any=_reduction(torch.any),
    all=_reduction(torch.all),
    max=_reduction(torch.amax),
    min=_reduction(torch.amin),
    argmax=lambda x, axis=None: torch.argmax(x, axis),
    argmin=lambda x, axis=None: torch.argmin(x, axis),
    cumsum=lambda x, axis=None: torch.cumsum(
        x.reshape(-1) if axis is None else x, axis or 0
    ),
    std=lambda x, axis=None, ddof=0, keepdims=False: torch.std(
        x, axis, correction=ddof, keepdim=keepdims
    ),
    var=lambda x, axis=None, ddof=0, keepdims=False: torch.var(
        x, axis, correction=ddof, keepdim=keepdims
    ),
    median=lambda x, axis=None: torch.quantile(x, 0.5, axis),
    sort=lambda x, axis=-1: torch.sort(x, dim=axis).values,
    diff=lambda x, n=1, axis=-1: torch.diff(x, n, axis),
    abs=torch.abs,
    round=lambda x, decimals=0: torch.round(x, decimals=decimals),
    clip=lambda x, a=None, b=None: torch.clamp(x, a, b),
    mod=torch.remainder,
    power=lambda a, b: a**b,
    degrees=torch.rad2deg,
    radians=torch.deg2rad,
    cbrt=lambda x: torch.sign(x) * torch.abs(x) ** (1 / 3),
    invert=torch.logical_not,
    interp=_interp,
    full=lambda shape, x: x * torch.ones(shape, dtype=x.dtype, device=x.device),
    linspace=_linspace,
    logspace=lambda start, stop, num=50: 10 ** _linspace(start, stop, num),
    geomspace=lambda start, stop, num=50: torch.exp(
        _linspace(torch.log(start), torch.log(stop), num)
    ),
    trapezoid=lambda y, x=None, dx=1.0, axis=-1: torch.trapezoid(
        y, **({"dx": dx} if x is None else {"x": x}), dim=axis
    ),
    dot=lambda a, b: a * b if a.ndim == 0 or b.ndim == 0 else a @ b,
    cross=_cross,
    fabs=torch.abs,
    equal=torch.eq,
    asanyarray=lambda x: x,
    nonzero=lambda x: torch.nonzero(x, as_tuple=True),
    meshgrid=lambda *x, indexing="xy": torch.meshgrid(*x, indexing=indexing),
    isscalar=lambda x: x.ndim == 0,
    flatnonzero=lambda x: torch.nonzero(x.reshape(-1))[:, 0],
    polyval=lambda p, x: sum(c * x ** (len(p) - 1 - i) for i, c in enumerate(p)),
    einsum=lambda subscripts, *x: torch.einsum(subscripts, *x),
    diag=lambda x, k=0: torch.diag(x, k),
    diagonal=lambda x, k=0, axis1=0, axis2=1: torch.diagonal(x, k, axis1, axis2),
    moveaxis=lambda x, *axes: torch.movedim(
        x, *[i if isinstance(i, int) else tuple(i) for i in axes]
    ),
    take_along_axis=torch.take_along_dim,
    unique=_unique,
    may_share_memory=lambda a, b: False,
    put_item=_put_item,
)
_FUNCTIONS["linalg.norm"] = _norm
_FUNCTIONS["linalg.lstsq"] = lambda A, b, rcond=None: (
    torch.linalg.pinv(A, rtol=rcond) @ b,
    None,
    None,
    None,
)
_FUNCTIONS["linalg.pinv"] = lambda A, rcond=None: torch.linalg.pinv(A, rtol=rcond)
# PyTorch wants the arguments of these to have the same type
_SAME_TYPE = {
    "cross",
    "dot",
    "matmul",
    "inner",
    "outer",
    "kron",
    "allclose",
    "isclose",
    "linalg.solve",
    "linalg.inv",
}
# How many of the arguments are arrays, if not all: the others are shapes, axes, or numbers of repetitions
_N_ARRAYS = {
    "put_item": 2,
    "full": 0,
    "linspace": 2,
    "logspace": 2,
    "geomspace": 2,
} | dict.fromkeys(
    "reshape tile transpose roll expand_dims sum mean prod any all max min argmax argmin cumsum std var sort diff round flip "
    "moveaxis swapaxes diag diagonal repeat take squeeze broadcast_to rot90 tril triu ravel size shape linalg.norm".split(),
    1,
)
_ARRAY_KEYWORDS = {
    "x",
    "y",
    "xp",
    "fp",
    "a",
    "b",
    "left",
    "right",
    "a_min",
    "a_max",
    "min",
    "max",
}


def call(path: str, *args, **kwargs):
    with torch._C.DisableTorchFunctionSubclass():
        like = _find(args)
        if like is None:
            like = _find(tuple(kwargs.values()))

        def convert(x):
            return x if x is None or isinstance(x, str) else _tensor(x, like)

        kwargs = {
            k: convert(v) if k in _ARRAY_KEYWORDS else v
            for k, v in kwargs.items()
            if v is not None
        }
        if path.endswith("_like"):
            kwargs = {}
        if path in JOINS:
            args = ([_tensor(x, like) for x in args[0]], *args[1:])
        else:
            n = _N_ARRAYS.get(path, len(args))
            args = [*map(convert, args[:n]), *args[n:]]
            if path in _SAME_TYPE:
                args = _promote(args)
        function = _FUNCTIONS.get(path) or operator.attrgetter(path)(torch)
        return _apply(function, args, kwargs)
