"""
Compares the functions that `aerosandbox.numpy` offers for arrays of PyTorch and JAX with those of NumPy.

A function of these libraries can share only the name with one of NumPy. So each function that takes tensors needs a line
here, and all others raise an error. (`test_matches_numpy.py` checks derivatives, for fewer functions.)
"""

from typing import Any

import importlib

import numpy as onp
import pytest

import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision

rng = onp.random.default_rng(0)
V, A, C = [2 * rng.normal(size=shape) for shape in [(4,), (3, 4), (2, 3, 4)]]
Q = rng.normal(size=(2, 3, 3)) + 3 * onp.eye(3)  # Regular matrices
Q = Q + Q.mT
A[0, 0], A[1, 2] = 0, 2.5
SPECIAL = onp.array([-onp.inf, -1.5, -0.5, 0, 0.5, 2.5, onp.inf, onp.nan])
AXES = [None, 0, -1]
# PyTorch has none that does the same. (Nobody needed a formula of our own yet.)
NOT_WITH_PYTORCH = (
    "correlate cumulative_prod extract matvec select unwrap vecmat linalg.diagonal linalg.matmul linalg.multi_dot"
).split()

OF_ONE = (
    "absolute arccos arccosh arcsin arcsinh arctan arctanh cbrt ceil conjugate copy cos cosh deg2rad degrees exp exp2 expm1 "
    "fabs fix floor isfinite isinf isnan log log10 log1p log2 logical_not nan_to_num negative positive rad2deg radians real "
    "reciprocal rint round around sign signbit sin sinh sqrt square tan tanh trunc zeros_like ones_like array asarray "
    "asanyarray ndim size shape atleast_1d atleast_2d atleast_3d argwhere flatnonzero"
)
OF_TWO = (
    "add arctan2 copysign divide equal float_power floor_divide fmax fmin fmod greater greater_equal heaviside hypot isclose "
    "less less_equal logaddexp logical_and logical_or logical_xor maximum minimum multiply not_equal power remainder subtract "
    "divmod"
)
REDUCTIONS = "sum mean prod any all max min amax amin nanmean nansum median std var ptp count_nonzero"

# For each function of NumPy, one of the module and of arrays with the shapes (4,), (3, 4), (2, 3, 4) and (2, 3, 3)
CASES = {
    **{
        name: lambda np, v, a, c, q, f=name: [
            getattr(np, f)(x) for x in (v, a, np.asarray(q[0, 0, 0]))
        ]
        for name in OF_ONE.split()
    },
    **{
        name: lambda np, v, a, c, q, f=name: [
            getattr(np, f)(x, y) for x, y in [(a, v), (a[:, None], a), (a, 2), (2, v)]
        ]
        for name in OF_TWO.split()
    },
    **{
        name: lambda np, v, a, c, q, f=name: [
            getattr(np, f)(c, axis=axis, keepdims=keepdims)
            for axis in (*AXES, (0, 2))
            for keepdims in (False, True)
        ]
        for name in REDUCTIONS.split()
    },
    "sinc": lambda np, v, a, c, q: np.sinc(a),
    "isscalar": lambda np, v, a, c, q: np.isscalar(v),
    "nonzero": lambda np, v, a, c, q: np.nonzero(a > 0),
    # Shapes
    "reshape": lambda np, v, a, c, q: [
        np.reshape(c, (4, -1)),
        np.reshape(c, (4, 6), order="F"),
        np.reshape(c, -1),
    ],
    "ravel": lambda np, v, a, c, q: [np.ravel(c), np.ravel(c, order="F")],
    "expand_dims": lambda np, v, a, c, q: [
        np.expand_dims(a, 1),
        np.expand_dims(a, (0, -1)),
    ],
    "squeeze": lambda np, v, a, c, q: [
        np.squeeze(a[None, :, None]),
        np.squeeze(a[None, :, None], axis=0),
    ],
    "transpose": lambda np, v, a, c, q: [
        np.transpose(c),
        np.transpose(c, (1, 0, 2)),
        np.permute_dims(c, (1, 0, 2)),
    ],
    "matrix_transpose": lambda np, v, a, c, q: np.matrix_transpose(c),
    "swapaxes": lambda np, v, a, c, q: np.swapaxes(c, 0, -1),
    "moveaxis": lambda np, v, a, c, q: [
        np.moveaxis(c, 0, -1),
        np.moveaxis(c, (0, 1), (-1, 0)),
    ],
    "rollaxis": lambda np, v, a, c, q: np.rollaxis(c, 2),
    "broadcast_to": lambda np, v, a, c, q: np.broadcast_to(v, (3, 4)),
    "broadcast_arrays": lambda np, v, a, c, q: np.broadcast_arrays(a, v, 2.0),
    "meshgrid": lambda np, v, a, c, q: [
        *np.meshgrid(v, a[0]),
        *np.meshgrid(v, a[:, 0], indexing="ij"),
    ],
    # Parts and copies
    "split": lambda np, v, a, c, q: [
        *np.split(a, 3),
        *np.split(a, [1, 3], axis=1),
        *np.split(a, 2, 1),
    ],
    "array_split": lambda np, v, a, c, q: np.array_split(a, 3, axis=1),
    "hsplit": lambda np, v, a, c, q: [*np.hsplit(a, 2), *np.hsplit(v, 2)],
    "vsplit": lambda np, v, a, c, q: np.vsplit(a, [1]),
    "dsplit": lambda np, v, a, c, q: np.dsplit(c, 2),
    "unstack": lambda np, v, a, c, q: [*np.unstack(a), *np.unstack(a, axis=1)],
    "delete": lambda np, v, a, c, q: [
        np.delete(a, 1),
        np.delete(a, [0, 2], axis=1),
    ],
    "diag": lambda np, v, a, c, q: [np.diag(v), np.diag(v, 1), np.diag(a, -1)],
    "diagflat": lambda np, v, a, c, q: np.diagflat(a, 1),
    "diagonal": lambda np, v, a, c, q: [
        np.diagonal(c),
        np.diagonal(c, 1, axis1=1, axis2=2),
    ],
    "tril": lambda np, v, a, c, q: [np.tril(a), np.tril(c, 1)],
    "triu": lambda np, v, a, c, q: [np.triu(a), np.triu(c, -1)],
    "flip": lambda np, v, a, c, q: [np.flip(c), np.flip(c, axis=(0, 2))],
    "fliplr": lambda np, v, a, c, q: np.fliplr(a),
    "flipud": lambda np, v, a, c, q: np.flipud(a),
    "rot90": lambda np, v, a, c, q: [np.rot90(a), np.rot90(c, 3, (0, 2))],
    "roll": lambda np, v, a, c, q: [
        np.roll(a, 1),
        np.roll(a, (1, -2), axis=(0, 1)),
    ],
    "repeat": lambda np, v, a, c, q: [
        np.repeat(a, 2),
        np.repeat(a, [1, 0, 2], axis=0),
    ],
    "tile": lambda np, v, a, c, q: [np.tile(a, 2), np.tile(v, (2, 3))],
    "resize": lambda np, v, a, c, q: np.resize(a, (5, 3)),
    "take": lambda np, v, a, c, q: [
        np.take(a, [5, -1]),
        np.take(a, [[0, 1], [2, 0]], axis=1),
        np.take(c, 1, axis=-1),
    ],
    "take_along_axis": lambda np, v, a, c, q: np.take_along_axis(
        a, np.argsort(a, axis=1), axis=1
    ),
    "compress": lambda np, v, a, c, q: np.compress([True, False, True], a, axis=0),
    "extract": lambda np, v, a, c, q: np.extract(a > 0, a),
    "append": lambda np, v, a, c, q: [
        np.append(a, v),
        np.append(a, v[None], axis=0),
    ],
    "pad": lambda np, v, a, c, q: [
        np.pad(a, 1),
        np.pad(a, ((1, 0), (0, 2)), mode="edge"),
    ],
    # Joining
    "concatenate": lambda np, v, a, c, q: [
        np.concatenate([a, a[:1]]),
        np.concatenate([a, 2 * a], axis=1),
        np.concatenate([a, v], axis=None),
        np.concat([v, v]),
    ],
    "stack": lambda np, v, a, c, q: [np.stack([a, 2 * a]), np.stack([a, a], axis=-1)],
    "hstack": lambda np, v, a, c, q: [np.hstack([v, v]), np.hstack([a, a[:, :1]])],
    "vstack": lambda np, v, a, c, q: np.vstack([a, v]),
    "dstack": lambda np, v, a, c, q: np.dstack([a, 2 * a]),
    "column_stack": lambda np, v, a, c, q: [
        np.column_stack([a, a[:, 0]]),
        np.column_stack([v[0], 1.0]),
    ],
    "block": lambda np, v, a, c, q: [
        np.block([[a, a], [v, 2 * v]]),
        np.block([v, 1.0]),
    ],
    # Making arrays
    "full": lambda np, v, a, c, q: np.full((2, 4), v),
    "full_like": lambda np, v, a, c, q: np.full_like(a, 3.0),
    "linspace": lambda np, v, a, c, q: [
        np.linspace(v, 3 + v, 5),
        np.linspace(0, v[0], 4, endpoint=False),
    ],
    "logspace": lambda np, v, a, c, q: np.logspace(0, v, 3),
    "geomspace": lambda np, v, a, c, q: np.geomspace(1, np.abs(v), 3),
    "vander": lambda np, v, a, c, q: [np.vander(v), np.vander(v, 3, increasing=True)],
    # Choices and orders
    "where": lambda np, v, a, c, q: [
        np.where(a > 0, v, 0.0),
        *np.where(a > 0),
        np.where(v, 1.0, v),
    ],
    "select": lambda np, v, a, c, q: np.select([v > 1, v > 0], [v, v**2], default=-1.0),
    "clip": lambda np, v, a, c, q: [
        np.clip(a, 0, 1),
        np.clip(a, None, v),
        np.clip(a, a_min=0, a_max=None),
        np.clip(a, min=0.5),
    ],
    "sort": lambda np, v, a, c, q: [np.sort(a, axis=axis) for axis in AXES],
    "argsort": lambda np, v, a, c, q: [np.argsort(a, axis=axis) for axis in AXES],
    "argmax": lambda np, v, a, c, q: [
        np.argmax(a),
        np.argmax(a, axis=1, keepdims=True),
    ],
    "argmin": lambda np, v, a, c, q: [
        np.argmin(a),
        np.argmin(a, axis=1, keepdims=True),
    ],
    "unique": lambda np, v, a, c, q: np.unique(np.concatenate([v, v])),
    "isin": lambda np, v, a, c, q: np.isin(a, [0.0, 2.5]),
    "searchsorted": lambda np, v, a, c, q: [
        np.searchsorted([-1.0, 0, 2.5], a),
        np.searchsorted([-1.0, 0, 2.5], a, side="right"),
        np.searchsorted(np.sort(v), 1.0),
    ],
    "digitize": lambda np, v, a, c, q: np.digitize(a, [-1.0, 0, 2.5]),
    "quantile": lambda np, v, a, c, q: [
        np.quantile(a, 0.3),
        np.quantile(a, [0.1, 0.8], axis=1, keepdims=True),
    ],
    "percentile": lambda np, v, a, c, q: np.percentile(a, [10, 80], axis=0),
    "median and quantile of integers": lambda np, v, a, c, q: [
        np.median((a > 0) * 1),
        np.quantile((c > 0) * 1, 0.3, axis=1),
    ],
    # With NaN, where `c > 1`
    "nanquantile": lambda np, v, a, c, q: [
        np.nanquantile(np.where(c > 1, np.nan, c), [0.1, 0.8], axis=axis, keepdims=keepdims)
        for axis, keepdims in [(None, False), (1, True), ((0, 2), False)]
    ],
    "nanpercentile": lambda np, v, a, c, q: np.nanpercentile(np.where(c > 1, np.nan, c), 30, axis=1),
    "nanmedian": lambda np, v, a, c, q: [np.nanmedian(np.where(c > 1, np.nan, c), axis=axis) for axis in AXES],
    **{
        name: lambda np, v, a, c, q, f=name: [
            getattr(np, f)(np.where(c > 1, np.nan, c), axis=axis, ddof=ddof) for axis in AXES for ddof in (0, 1)
        ]
        for name in "nanvar nanstd".split()
    },
    "reductions with NumPy's other arguments, also by position": lambda np, v, a, c, q: [
        np.sum(a, 0, float),
        np.sum(a, axis=1, initial=2.0, where=a > 0),
        np.sum(a, 1, None, None, True, 2.0),
        np.max(a, axis=0, initial=3.0),
        np.max(a, 1, None, True, -1.0, a < 0),
        np.mean(c, axis=(0, 2), where=c > 0),
        np.mean((a > 0) * 1, 1),
        np.nanmean(np.where(a > 1, np.nan, a), axis=1, where=a > -1),
        np.prod(a, 0, None, None, True, 0.5, a > 0),
        np.any(a > 1, axis=1, where=a < 2),
        np.all(a > -3, 0, None, True),
    ],
    "norms of integers": lambda np, v, a, c, q: [
        np.linalg.norm((a > 0) * 1),
        np.linalg.vector_norm((c > 0) * 1, axis=(0, 1)),
    ],
    "allclose": lambda np, v, a, c, q: [
        np.allclose(a, a + 1e-12),
        np.allclose(a, v, atol=0.1),
    ],
    "array_equal": lambda np, v, a, c, q: [np.array_equal(a, a), np.array_equal(a, v)],
    "bitwise_and": lambda np, v, a, c, q: (a > 0) & (a < 1),
    "bitwise_or": lambda np, v, a, c, q: np.bitwise_or(a > 1, a < 0),
    "bitwise_xor": lambda np, v, a, c, q: np.bitwise_xor(a > 1, a > 0),
    "invert": lambda np, v, a, c, q: np.invert(a > 0),
    # Sums along an axis, and interpolation
    "cumsum": lambda np, v, a, c, q: [np.cumsum(a, axis=axis) for axis in AXES],
    "cumprod": lambda np, v, a, c, q: [np.cumprod(a, axis=axis) for axis in AXES],
    "cumulative_sum": lambda np, v, a, c, q: [
        np.cumulative_sum(a, axis=1),
        np.cumulative_sum(v, include_initial=True),
    ],
    "cumulative_prod": lambda np, v, a, c, q: np.cumulative_prod(a, axis=1),
    "diff": lambda np, v, a, c, q: [np.diff(a), np.diff(c, n=2, axis=1)],
    "ediff1d": lambda np, v, a, c, q: np.ediff1d(a),
    "gradient": lambda np, v, a, c, q: [
        *np.gradient(c, 0.5, 2.0, axis=(0, 2)),
        np.gradient(a, np.array([0.0, 1, 3, 4]), axis=1, edge_order=2),
    ],
    "trapezoid": lambda np, v, a, c, q: [
        np.trapezoid(a),
        np.trapezoid(a, v),
        np.trapezoid(v, x=[0, 1, 3, 4]),
    ],
    "average": lambda np, v, a, c, q: [
        np.average(a, axis=0),
        np.average(a, axis=1, weights=[1, 2, 3, 4]),
    ],
    "interp": lambda np, v, a, c, q: [
        np.interp(a, [-1.0, 0, 2], [1.0, 3, 2]),
        np.interp(v, np.sort(v), v, left=-7.0, right=9.0),
        np.interp(a, [2, 0.3, 0.7], v[:3], period=1.5),
    ],
    "polyval": lambda np, v, a, c, q: np.polyval(v, a),
    "convolve": lambda np, v, a, c, q: np.convolve(v, v[:2]),
    "correlate": lambda np, v, a, c, q: np.correlate(v, v[:2]),
    **{
        name: lambda np, v, a, c, q, f=name: getattr(np, f)(np.log(a - 1), axis=0)
        for name in ("nanmax", "nanmin", "nanprod", "nancumsum")
    },
    "cov": lambda np, v, a, c, q: [np.cov(a), np.cov(v, 2 * v, ddof=0)],
    "corrcoef": lambda np, v, a, c, q: np.corrcoef(c[0]),
    "real_if_close": lambda np, v, a, c, q: np.real_if_close(a),
    "logaddexp2": lambda np, v, a, c, q: np.logaddexp2(a, v),
    "modf": lambda np, v, a, c, q: list(np.modf(a)),
    "ldexp": lambda np, v, a, c, q: np.ldexp(v, np.array([0, 1, 2, -1])),
    "unwrap": lambda np, v, a, c, q: np.unwrap(3 * v),
    "apply_along_axis": lambda np, v, a, c, q: np.apply_along_axis(np.sum, 0, a),
    # Products
    "dot": lambda np, v, a, c, q: [np.dot(a, v), np.dot(c, np.matrix_transpose(c))],
    "matmul": lambda np, v, a, c, q: [
        a @ v,
        v @ np.transpose(a),
        np.matmul(q, a),
        q @ q,
    ],
    "matvec": lambda np, v, a, c, q: np.matvec(c, v),
    "vecmat": lambda np, v, a, c, q: np.vecmat(a[:, 0], c),
    "vecdot": lambda np, v, a, c, q: np.vecdot(c, v),
    "vdot": lambda np, v, a, c, q: np.vdot(a, 2 * a),
    "inner": lambda np, v, a, c, q: np.inner(c, a),
    "outer": lambda np, v, a, c, q: np.outer(a, v),
    "kron": lambda np, v, a, c, q: np.kron(a, q[0]),
    "tensordot": lambda np, v, a, c, q: [
        np.tensordot(c, a, ([1, 2], [0, 1])),
        np.tensordot(a, c, ([0], [1])),
    ],
    "einsum": lambda np, v, a, c, q: np.einsum("ijk,jk->i", c, a),
    "cross": lambda np, v, a, c, q: [
        np.cross(q[0], q[1]),
        np.cross(q, q[0, 0], axis=-1),
        np.cross(q[0], q[1], axis=0),
    ],
    "trace": lambda np, v, a, c, q: [np.trace(a), np.trace(c, 1, 1, 2)],
    "astype": lambda np, v, a, c, q: [np.astype(a, np.float32), np.astype(a > 0, np.float64)],
    "imag": lambda np, v, a, c, q: np.imag(a),
    # Linear algebra
    "linalg.solve": lambda np, v, a, c, q: [
        np.linalg.solve(q, a),
        np.linalg.solve(q[0], a[:, 0]),
        np.linalg.solve(q, a[:, 0]),
        np.linalg.solve(q[0], c),
    ],
    "linalg.lstsq": lambda np, v, a, c, q: np.linalg.lstsq(
        np.transpose(a), v, rcond=None
    )[0],
    "linalg.norm": lambda np, v, a, c, q: [
        np.linalg.norm(a),
        np.linalg.norm(v, 1),
        np.linalg.norm(a, axis=0, keepdims=True),
        np.linalg.norm(c, axis=(0, 1)),
        np.linalg.norm(a, 2),
        np.linalg.norm(a, onp.inf, axis=1),
    ],
    "linalg.vector_norm": lambda np, v, a, c, q: [
        np.linalg.vector_norm(c),
        np.linalg.vector_norm(c, axis=(0, 1), ord=1),
    ],
    "linalg.matrix_norm": lambda np, v, a, c, q: [
        np.linalg.matrix_norm(c),
        np.linalg.matrix_norm(c, ord=1, keepdims=True),
        np.linalg.matrix_norm(q, ord=-np.inf),
    ],
    "linalg.trace": lambda np, v, a, c, q: [np.linalg.trace(c), np.linalg.trace(c, offset=1)],
    "linalg.svd": lambda np, v, a, c, q: np.linalg.svd(a, compute_uv=False),
    "linalg.eigh": lambda np, v, a, c, q: np.linalg.eigh(q)[0],
    "linalg.eigvals": lambda np, v, a, c, q: np.sort(np.linalg.eigvals(q[0]).real),
    "linalg.qr": lambda np, v, a, c, q: np.matmul(*np.linalg.qr(a)),
    "linalg.slogdet": lambda np, v, a, c, q: list(np.linalg.slogdet(q)),
    "linalg.cholesky": lambda np, v, a, c, q: np.linalg.cholesky(q @ q),
    "linalg.matrix_power": lambda np, v, a, c, q: [
        np.linalg.matrix_power(q, n) for n in (-1, 0, 3)
    ],
    **{
        f"linalg.{name}": lambda np, v, a, c, q, f=name: getattr(np.linalg, f)(q)
        for name in "cond det eigvalsh inv matrix_rank pinv svdvals diagonal trace".split()
    },
    "linalg.multi_dot": lambda np, v, a, c, q: np.linalg.multi_dot([q[0], a, v]),
    "linalg.matmul": lambda np, v, a, c, q: np.linalg.matmul(q, a),
    "linalg.outer": lambda np, v, a, c, q: np.linalg.outer(v, a[0]),
    "linalg.cross": lambda np, v, a, c, q: np.linalg.cross(q[0], q[1]),
    "linalg.vecdot": lambda np, v, a, c, q: np.linalg.vecdot(c, a),
    "linalg.tensordot": lambda np, v, a, c, q: np.linalg.tensordot(q, a, axes=1),
}


def _make_tensor(x):
    return np.adopt(pytest.importorskip("torch").tensor(x))


def _make_jax_array(x):
    return pytest.importorskip("jax").numpy.asarray(x)


def _name(function) -> str:
    """Return NumPy's own name: `np.concat()` is `np.concatenate()`."""
    is_linalg = "linalg" in getattr(function, "__module__", "")
    return "linalg." * is_linalg + function.__name__


@pytest.mark.parametrize("make_array", [_make_tensor, _make_jax_array])
@pytest.mark.parametrize("name", CASES)
@pytest.mark.filterwarnings("ignore")
def test_functions(name, make_array):
    inputs = [V, SPECIAL if name in OF_ONE.split() else A, C, Q]
    if make_array is _make_jax_array:  # Its default
        inputs = [x.astype(onp.float32) for x in inputs]
    arrays = [make_array(x) for x in inputs]
    if make_array is _make_jax_array and name in ("fix", "real_if_close"):
        with pytest.raises(NotImplementedError, match="JAX has no function"):
            getattr(np, name)(arrays[0])
        return
    if make_array is _make_tensor and name in NOT_WITH_PYTORCH:
        with pytest.raises(NotImplementedError, match="does not take tensors"):
            CASES[name](np, *arrays)
        return
    module = np if name == "gradient" else onp
    expected, results = CASES[name](module, *inputs), CASES[name](np, *arrays)
    if not isinstance(expected, (list, tuple)):
        expected, results = [expected], [results]
    assert len(results) == len(expected)
    for x, y in zip(results, expected):
        assert onp.shape(x) == onp.shape(y)
        y = onp.asarray(y, float)
        tolerance = 1e-9 if make_array is _make_tensor else 1e-4
        assert onp.asarray(x, float) == pytest.approx(
            y, rel=tolerance, abs=tolerance, nan_ok=True
        )


def test_all_other_functions_refuse_tensors():
    """Then none of them goes to a function of PyTorch that only has the same name."""
    x = _make_tensor(V)
    from aerosandbox.numpy import _torch

    for prefix, module in (("", onp), ("linalg.", onp.linalg)):
        for name in set(module.__all__) - {"test", "testing"}:
            function = getattr(module, name)
            if not callable(function) or isinstance(function, type):
                continue
            if _name(function) not in CASES:
                with pytest.raises(NotImplementedError, match="does not take tensors"):
                    _torch.call(prefix + name, x)


def _make_indices():
    items: list[Any] = [
        0,
        -1,
        slice(None),
        slice(1, None),
        slice(None, None, -1),
        None,
        ...,
    ]
    items += [[1, 0], onp.array([-1, 0]), onp.array([True, False])]
    for i in items:
        yield i
        for j in items:
            if not (i is ... and j is ...):
                yield i, j
                yield 0, i, j


def test_indices_of_tensors():
    x = onp.arange(24.0).reshape(2, 2, 6)
    n = 0
    for index in _make_indices():
        y, result = x.copy(), _make_tensor(x)
        try:
            expected = y[index].copy()
        except IndexError:
            continue
        n += 1
        assert onp.array_equal(result[index], expected), index
        y[index] = result[index] = 5 if isinstance(index, tuple) else expected[::-1]
        assert onp.array_equal(result, y), index
    assert n > 100


def test_writing_to_the_same_place_twice():
    torch = pytest.importorskip("torch")
    new = torch.tensor([2.0, 3.0], requires_grad=True)
    x = _make_tensor(onp.zeros(3))
    x[[-1, 2]] = new
    assert x.tolist() == [0, 0, 3]
    assert torch.autograd.grad(x.sum(), new)[0].tolist() == [0, 1]


@pytest.mark.parametrize("make_array", [_make_tensor, _make_jax_array])
def test_interp_beyond_a_vertical_end(make_array):
    """Beyond an end whose segment is vertical, the end's value, as in NumPy, with finite derivatives."""
    x, xp, fp = onp.array([-1.0, 0, 0.5, 2, 3]), onp.array([0.0, 0, 1, 2, 2]), onp.array([5.0, 0, 1, 2, 7])
    expected = onp.interp(x, xp, fp)
    assert onp.isfinite(expected).all()
    if make_array is _make_jax_array:
        jax = pytest.importorskip("jax")
        with jax_in_double_precision():
            assert onp.asarray(np.interp(make_array(x), make_array(xp), make_array(fp))).tolist() == expected.tolist()
            slopes = jax.grad(lambda p: np.sum(np.interp(make_array(x), p, make_array(fp))))(make_array(xp))
        assert onp.isfinite(slopes).all()
        return
    torch = pytest.importorskip("torch")
    t = torch.tensor(xp, requires_grad=True)
    y = np.interp(make_array(x), np.adopt(t), make_array(fp))
    assert y.tolist() == expected.tolist()
    assert torch.isfinite(torch.autograd.grad(np.sum(y), t)[0]).all()


def test_formulas_check_their_arguments():
    """As NumPy does. PyTorch would broadcast one of these arrays."""
    with pytest.raises(ValueError, match="mismatch"):
        np.vecdot(_make_tensor(onp.ones((2, 1))), _make_tensor(onp.ones((2, 4))))


def test_plain_numpy_and_scipy():
    """NumPy itself converts a tensor for the functions that we have no version of, unless it needs derivatives."""
    from scipy import special

    x = _make_tensor(V)
    assert onp.array_equal(onp.histogram(x)[0], onp.histogram(V)[0])
    with pytest.raises(RuntimeError, match="requires grad"):
        onp.histogram(x.requires_grad_())
    with pytest.raises(NotImplementedError, match="erf.*does not take tensors"):
        special.erf(x)


def test_operators_of_tensors_with_pandas_and_python():
    """A series of pandas counts as its values, on either side, as in an `Opti`; Python's `divmod()` works, too."""
    pd = pytest.importorskip("pandas")
    torch = pytest.importorskip("torch")
    x, series = _make_tensor(V).to(torch.float32), pd.Series(A[0])
    for result in (series * x, x * series, series - x, x + pd.DataFrame({"a": A[0]})["a"]):
        assert type(result) is type(x) and result.dtype == torch.float32
    assert np.get_value(series - x) == pytest.approx(A[0] - V, rel=1e-6)
    quotient, remainder = divmod(x, 0.7)
    assert np.get_value(quotient) == pytest.approx(V // 0.7)
    assert np.get_value(remainder) == pytest.approx(V % 0.7, abs=1e-5)
    assert np.get_value(divmod(3.0, _make_tensor(V))[1]) == pytest.approx(3.0 % V)


def _array_namespace(x):
    """The functions for `x`, as the array API standard gives them (PyTorch's tensors need array-api-compat for that)."""
    try:
        array_namespace = importlib.import_module("array_api_compat").array_namespace
    except ImportError:  # JAX's arrays and the unknowns of an `Opti` have it. NumPy's lacks `sort(descending=)`.
        return np if isinstance(x, onp.ndarray) else x.__array_namespace__()
    return array_namespace(x)


def _written_for_the_array_api(x):
    xp = _array_namespace(x)
    s = xp.where(x > 0.4, xp.sin(x) * xp.exp(-x), xp.pow(x, 2.0))
    ends = xp.cumulative_sum(xp.sort(x, descending=True), include_initial=True)
    return (
        xp.sum(s * s)
        + xp.linalg.vector_norm(xp.concat([x, xp.flip(x)]))
        + xp.linalg.vecdot(x, x)
        + xp.std(x, correction=1)
        + xp.max(ends * ends)
    )


@pytest.mark.parametrize("library", ["numpy", "torch", "jax", "opti"])
def test_a_function_written_for_the_array_api(library):
    """It gives the same results and derivatives with NumPy, PyTorch, JAX, and in an optimization."""
    x0 = onp.array([0.3, 0.5, 0.7])
    expected = _written_for_the_array_api(x0)
    h = 1e-6
    slopes = [(_written_for_the_array_api(x0 + h * e) - _written_for_the_array_api(x0 - h * e)) / (2 * h) for e in onp.eye(3)]
    if library == "numpy":
        result, gradient = expected, onp.array(slopes)
    elif library == "torch":
        torch = pytest.importorskip("torch")
        pytest.importorskip("array_api_compat")
        x = torch.tensor(x0, requires_grad=True)
        y = _written_for_the_array_api(x)
        result, gradient = y.item(), torch.autograd.grad(y, x)[0].numpy()
    elif library == "jax":
        with jax_in_double_precision():
            jax = pytest.importorskip("jax")
            x = jax.numpy.asarray(x0)
            result, gradient = float(_written_for_the_array_api(x)), onp.asarray(jax.grad(_written_for_the_array_api)(x))
    else:
        import aerosandbox as asb

        opti = asb.Opti()
        x = opti.variable(init_guess=x0 + 0.1)
        y = _written_for_the_array_api(x)
        opti.minimize(np.sum((x - x0) ** 2))
        sol = opti.solve(verbose=False)
        result, gradient = sol(y), sol(np.gradient_of(_written_for_the_array_api, x))
    assert result == pytest.approx(expected, rel=1e-12)
    assert gradient == pytest.approx(slopes, rel=1e-6)
