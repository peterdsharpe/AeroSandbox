"""Compares aerosandbox.numpy with NumPy, over many functions, shapes, axes, and backends.

To add a function, add a line to `CASES` (if NumPy has it, too) or to `AEROSANDBOX_CASES`
(if it only exists in AeroSandbox; then, add its definition to `Definitions`, too). Each line has
a name, a function of the module to use and its inputs, and the shapes of the inputs to try.
For each of these, the test checks:

- that aerosandbox.numpy gives the same result (value and shape) as NumPy for NumPy inputs;
- that it gives the same result if any one or all of the inputs are unknowns of an optimization; and
- that the first derivatives from CasADi match finite differences of the NumPy result.

A second test does the same with tensors of PyTorch.
"""

import operator
from typing import Any
import gc
import pickle
import subprocess
import sys

import casadi as cas
import numpy as onp
import pytest
import scipy

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy._unsolved import StalePartError, Unsolved
from aerosandbox.optimization._casadi_engine import WRONG_WITH_ONE_NUMBER, from_casadi, to_casadi

S = ()  # Shapes: a scalar, vectors, and matrices
V = (4,)
V3 = (3,)
M = (3, 4)
SQ = (3, 3)
COL = (3, 1)

ONE = [(S,), (V,), (M,), (SQ,)]
ARRAYS = [(V,), (M,), (SQ,)]
PAIRS = [(S, S), (S, V), (V, S), (V, V), (S, M), (M, S), (M, M), (COL, M), (M, COL)]

X = onp.array([0.0, 1.0, 2.5, 4.0])  # An uneven grid, with 4 points like V
TABLE = onp.array([1.0, 3.0, 2.0, 5.0])
MASK = onp.array([[1, 0, 0, 1], [0, 0, 1, 0], [1, 1, 0, 1]], dtype=bool)  # Like M


def _set_elements_of_mask(np, x):
    x = x + 0  # A copy
    x[X > 1] = 7
    return x


### Functions that NumPy has, too: (name, function of the module and the inputs, shapes)
CASES = [
    # Elementwise functions of one input
    *[
        (name, lambda np, x, name=name: getattr(np, name)(x), ONE)
        for name in [
            "sin",
            "cos",
            "tan",
            "arcsin",
            "arccos",
            "arctan",
            "sinh",
            "cosh",
            "tanh",
            "arcsinh",
            "arctanh",
            "exp",
            "log",
            "log10",
            "log1p",
            "expm1",
            "sqrt",
            "abs",
            "fabs",
            "floor",
            "ceil",
            "sign",
            "degrees",
            "radians",
            "rad2deg",
            "deg2rad",
        ]
    ],
    ("arccosh", lambda np, x: np.arccosh(1 + x), ONE),
    ("round", lambda np, x: np.round(x, 1), ONE),
    ("round to integers", lambda np, x: np.round(4 * x - 2), ONE),
    ("clip", lambda np, x: np.clip(x, 0.4, 0.6), ONE),
    ("clip, no lower limit", lambda np, x: np.clip(x, None, 0.6), ONE),
    ("where", lambda np, x: np.where(x > 0.5, x**2, -x), ONE),
    # Operators, whose result depends on which side has the CasADi type
    ("x - y", lambda np, x, y: x - y, PAIRS[:7]),
    ("x / y", lambda np, x, y: x / y, PAIRS[:7]),
    ("x ** y", lambda np, x, y: x**y, PAIRS[:7]),
    ("power", lambda np, x, y: np.power(x, y), PAIRS[:7]),
    ("x < y", lambda np, x, y: np.where(x < y, 1, 0) + (x >= y), PAIRS[:7]),
    ("x @ y", lambda np, x, y: x @ y, [(M, V), (SQ, M), (SQ, SQ)]),
    ("indexing", lambda np, x: [x[0], x[-1], x[1:], x[:-1], x[::2], x[::-1]], [(V,)]),
    ("indexing 2D", lambda np, x: [x[1, -1], x[:, 0], x[1:, ::-1]], [(M,), (SQ,)]),
    ("interp", lambda np, x: np.interp(9 * x - 2, X, TABLE), ONE),
    (
        "interp left, right",
        lambda np, x: np.interp(9 * x - 2, X, TABLE, left=-7, right=9),
        ONE,
    ),
    ("interp period", lambda np, x: np.interp(40 * x, X, TABLE, period=5), ONE),
    (
        "interp period, unsorted knots",  # Some of them move past the period
        lambda np, x, dx: np.interp(40 * x, X[::-1] + 9 * dx, TABLE, period=5),
        [(S, S), (V, S), (V3, V)],
    ),
    (
        "interp period, lists",
        lambda np, x: np.interp(40 * x, [0, 1, 2.5], [1, 3, 2], period=5),
        [(S,), (V,)],
    ),
    ("polyval", lambda np, p, x: np.polyval(p, x), [(V, S), (V, V), (V3, V), (V, M)]),
    ("interp fp", lambda np, fp: np.interp([-1, 0.7, 3, 9], X, fp), [(V,)]),
    ("interp xp", lambda np, dx: np.interp([-1, 0.7, 3, 9], X + dx, TABLE), [(V,)]),
    # Elementwise functions of two inputs
    *[
        (name, lambda np, x, y, name=name: getattr(np, name)(x, y), PAIRS)
        for name in ["add", "multiply", "hypot", "maximum", "minimum", "fmax", "fmin"]
    ],
    ("mod", lambda np, x, y: np.mod(9 * x, y), [(S, S), (V, S), (V, V), (M, S)]),
    ("mod, negative", lambda np, x, y: np.mod(9 * x, -y), [(S, S), (V, S), (V, V)]),
    ("remainder", lambda np, x, y: np.remainder(-9 * x, y), [(S, S), (V, S), (V, V)]),
    ("arctan2", lambda np, x, y: np.arctan2(x, y - 0.5), [(S, S), (V, S), (S, V), (V, V), (M, M)]),
    # Reductions
    *[
        (
            f"{name}, axis={axis}",
            lambda np, x, name=name, axis=axis: getattr(np, name)(x, axis=axis),
            ARRAYS if axis != 1 else [(M,), (SQ,)],
        )
        for name in ["sum", "mean", "prod", "max", "min", "cumsum"]
        for axis in (None, 0, 1, -1)
    ],
    *[
        (
            f"norm, ord={ord}, axis={axis}",
            lambda np, x, ord=ord, axis=axis: np.linalg.norm(x, ord=ord, axis=axis),
            ARRAYS if axis != 1 else [(M,), (SQ,)],
        )
        for ord in (None, 1, 3, onp.inf, -onp.inf)
        for axis in (0, 1, -1)
    ],
    ("norm", lambda np, x: np.linalg.norm(x), ARRAYS),
    *[
        (f"norm, {ord=}", lambda np, x, ord=ord: np.linalg.norm(x, ord=ord), [(V,)])
        for ord in (0, 1, 2, 3, onp.inf, -onp.inf)
    ],
    *[
        (
            f"norm of a matrix, {ord=}, {axis=}",
            lambda np, x, ord=ord, axis=axis: np.linalg.norm(x, ord=ord, axis=axis),
            [(M,), (SQ,)],
        )
        for ord in ("fro", 1, -1, onp.inf, -onp.inf)
        for axis in (None, (0, 1), (1, 0))
    ],
    *[
        (
            f"{name}, {axis=}, {keepdims=}",
            lambda np, x, name=name, axis=axis, keepdims=keepdims: getattr(np, name)(
                x, axis=axis, keepdims=keepdims
            ),
            [(M,), (SQ,)],
        )
        for name in ("std", "var")
        for axis in (None, 0, 1)
        for keepdims in (False, True)
    ],
    ("var, ddof", lambda np, x: np.var(x, ddof=1), ARRAYS),
    # The array API's names and arguments
    ("std, correction", lambda np, x: np.std(x, axis=0, keepdims=True, correction=1), [(M,)]),
    ("var, where", lambda np, x: np.var(x, axis=1, where=MASK, correction=0.5), [(M,)]),
    ("var, mean", lambda np, x: np.var(x, axis=1, mean=onp.full((3, 1), 0.4)), [(M,)]),
    *[
        (
            f"vector_norm, {ord=}, {axis=}",
            lambda np, x, ord=ord, axis=axis: np.linalg.vector_norm(x, ord=ord, axis=axis, keepdims=axis == 1),
            [(V,), (M,)] if axis is None else [(M,)],
        )
        for ord in (2, 1, 3, -1, onp.inf, -onp.inf)
        for axis in (None, 1, (1, 0))
    ],
    *[
        (
            f"matrix_norm, {ord=}",
            lambda np, x, ord=ord: np.linalg.matrix_norm(x, ord=ord, keepdims=ord == 1),
            [(M,), (SQ,)],
        )
        for ord in ("fro", 1, -1, onp.inf, -onp.inf)
    ],
    ("linalg.vecdot", lambda np, x, y: np.linalg.vecdot(x, y, axis=0), [(M, M), (COL, M)]),
    ("linalg.trace", lambda np, x: np.linalg.trace(x, offset=1), [(M,), (SQ,)]),
    ("cumulative_sum", lambda np, x: np.cumulative_sum(x, include_initial=True), [(V,)]),
    ("cumulative_sum, axis", lambda np, x: np.cumulative_sum(x, axis=1, include_initial=True), [(M,)]),
    ("cholesky, upper", lambda np, x: np.linalg.cholesky(x @ x.T + onp.eye(3), upper=True), [(SQ,)]),
    (
        "sum of comparisons",  # True + True is True
        lambda np, x: ((x > 0.2) + (x > 0.5)) * x,
        ARRAYS,
    ),
    *[
        (
            f"searchsorted, {side}",
            lambda np, x, side=side: (
                np.searchsorted([0.2, 0.5, 0.6, 0.8], x, side=side) * x
            ),
            [(S,), (V,)],
        )
        for side in ("left", "right")
    ],
    *[
        (
            f"norm, keepdims, axis={axis}",
            lambda np, x, axis=axis: np.linalg.norm(x, axis=axis, keepdims=True),
            [(M,), (SQ,)],
        )
        for axis in (None, 0, 1)
    ],
    ("sum, axis=-2", lambda np, x: np.sum(x, axis=-2), [(M,), ((3, 2),)]),
    ("sum of a list", lambda np, x, y: np.sum([x, y], axis=0), [(V, V)]),
    ("max of a list", lambda np, x, y: np.max([x, y], axis=0), [(V, V)]),
    ("sum, keepdims", lambda np, x: np.sum(x, axis=1, keepdims=True), [(M,), (SQ,)]),
    ("max, keepdims", lambda np, x: np.max(x, axis=0, keepdims=True), ARRAYS),
    ("norm of a list", lambda np, x, y: np.linalg.norm([x, y], axis=0), [(V, V)]),
    # Making and changing arrays
    ("array of scalars", lambda np, x, y: np.array([x, y, 1.0]), [(S, S)]),
    ("array, nested", lambda np, x, y: np.array([[x, 1.0], [2.0, y]]), [(S, S)]),
    ("array of vectors", lambda np, x, y: np.array([x, y, 2 * x]), [(V, V)]),
    ("ravel", lambda np, x: np.ravel(x), ARRAYS),
    ("ravel, order=F", lambda np, x: np.ravel(x, order="F"), ARRAYS),
    *[
        (
            f"reshape to {newshape}, order={order}",
            lambda np, x, newshape=newshape, order=order: np.reshape(
                x, newshape, order=order
            ),
            [((12,),), ((12, 1),), ((1, 12),), (M,)],
        )
        for newshape in [-1, (-1,), (4, 3), (2, -1), (12, 1), (-1, 12)]
        for order in "CF"
    ],
    ("transpose", lambda np, x: np.transpose(x), [(M,), (SQ,)]),
    ("tile", lambda np, x: np.tile(x, 2), ARRAYS),
    ("tile 2D", lambda np, x: np.tile(x, (2, 3)), [(M,), (SQ,)]),
    ("diag", lambda np, x: np.diag(x), [(V,), (SQ,)]),
    ("diag, k=1", lambda np, x: np.diag(x, k=1), [(V,), (SQ,)]),
    ("diag, k=-1", lambda np, x: np.diag(x, k=-1), [(V,), (SQ,)]),
    ("concatenate", lambda np, x, y: np.concatenate([x, y[1:]]), [(V, V)]),
    *[
        (
            f"concatenate, axis={axis}",
            lambda np, x, y, axis=axis: np.concatenate([x, y], axis=axis),
            [(M, M), (COL, M)] if axis == 1 else [(V, V), (M, M)],
        )
        for axis in (0, 1, -1)
    ],
    *[
        (
            f"stack, axis={axis}",
            lambda np, x, y, axis=axis: np.stack([x, y], axis=axis),
            [(V, V)],
        )
        for axis in (0, 1, -1)
    ],
    *[
        (
            f"roll, axis={axis}",
            lambda np, x, axis=axis: np.roll(x, 1, axis=axis),
            ARRAYS if axis != 1 else [(M,), (SQ,)],
        )
        for axis in (None, 0, 1, -1)
    ],
    *[
        (
            f"roll by {shift}, axis={axis}",
            lambda np, x, shift=shift, axis=axis: np.roll(x, shift, axis=axis),
            [(M,), (SQ,)],
        )
        for shift, axis in [(-1, 1), (9, 0), (3, 0), ((1, 2), (0, 1)), (1, (0, 1))]
    ],
    # Spacing
    *[
        (
            name,
            lambda np, x, y, name=name: getattr(np, name)(x, 3 + y, 5),
            [(S, S), (S, V), (V, S), (V, V)],
        )
        for name in ["linspace", "logspace", "geomspace"]
    ],
    # Calculus
    *[
        (
            f"diff, n={n}, axis={axis}",
            lambda np, x, n=n, axis=axis: np.diff(x, n=n, axis=axis),
            ARRAYS if axis != 1 else [(M,), (SQ,)],
        )
        for n in (1, 2)
        for axis in (0, 1, -1)
    ],
    ("gradient", lambda np, x: np.gradient(x), ARRAYS),
    *[
        (
            f"gradient, axis={axis}, edge_order={edge_order}",
            lambda np, x, axis=axis, edge_order=edge_order: np.gradient(
                x, 0.3, axis=axis, edge_order=edge_order
            ),
            ARRAYS if axis != 1 else [(M,), (SQ,)],
        )
        for axis in (0, 1, -1)
        for edge_order in (1, 2)
    ],
    (
        "gradient, x given",
        lambda np, y, dx: np.gradient(y, X + dx, axis=-1),
        [(V, V), (M, V)],
    ),
    # Linear algebra
    (
        "dot",
        lambda np, x, y: np.dot(x, y),
        [(S, V), (V, V), (M, V), (V3, M), (SQ, M), (SQ, SQ), ((2, 2), (2, 2))],
    ),
    ("outer", lambda np, x, y: np.outer(x, y), [(V, V), (V, V3)]),
    ("cross", lambda np, x, y: np.cross(x, y), [(V3, V3), (SQ, SQ), ((4, 3), (4, 3))]),
    (
        "cross, axis=-1",
        lambda np, x, y: np.cross(x, y, axis=-1),
        [(V3, V3), ((4, 3), (4, 3))],
    ),
    ("cross, axis=1", lambda np, x, y: np.cross(x, y, axis=1), [((4, 3), (4, 3))]),
    (
        "cross, axis=0",
        lambda np, x, y: np.cross(x, y, axis=0),
        [(V3, V3), (M, M), (SQ, SQ)],
    ),
    (
        "solve",
        lambda np, A, b: np.linalg.solve(A + 2 * onp.eye(3), b),
        [(SQ, V3), (SQ, M)],
    ),
    (
        "solve, triangular matrix",
        lambda np, A, b: np.linalg.solve(np.tril(A) + 2 * onp.eye(3), b),
        [(SQ, V3)],
    ),
    (
        "inv",
        lambda np, A: np.linalg.inv(A + 2 * onp.eye(A.shape[0])),
        [(SQ,), ((1, 1),)],
    ),
    ("pinv", lambda np, A: np.linalg.pinv(A), [((4, 2),), ((2, 4),), ((1, 1),)]),
    ("det", lambda np, A: np.linalg.det(A), [(SQ,), ((2, 2),)]),
    ("solve, diagonal", lambda np, x, y: np.linalg.solve(np.diag(x), y), [(V, V)]),
    ("inv, triangular", lambda np, A: np.linalg.inv(np.triu(A)), [(SQ,)]),
    # Other functions
    ("round, in the middle", lambda np, x: np.round(np.floor(9 * x) + 0.5), ONE),
    ("geomspace, negative", lambda np, x, y: np.geomspace(-x, -y, 5), [(S, S), (V, V)]),
    ("log2", lambda np, x: np.log2(x), ONE),
    ("logaddexp", lambda np, x, y: np.logaddexp(x, y), PAIRS),
    ("logaddexp, equal", lambda np, x: np.logaddexp(x, x[1]), [(V,)]),
    ("isclose", lambda np, x: np.isclose(x, 0.5, 0.1, atol=0.1) * x, ONE),
    (
        "comparisons of whole arrays",
        lambda np, x: [f(x, 1 * x) * x for f in (np.allclose, np.array_equal)],
        [(V,)],
    ),
    (
        "isnan, isinf, isfinite",
        lambda np, x: [
            f(np.where(x > 0.6, np.inf, np.log(x - 0.4))) * x
            for f in (np.isnan, np.isinf, np.isfinite)
        ],
        [(V,), (M,)],
    ),
    (
        "nan_to_num",
        lambda np, x: [
            np.nan_to_num(np.where(x > 0.6, sign * np.inf, np.log(x - 0.4)), **options)
            for sign in (1, -1)
            for options in ({}, {"nan": 2, "posinf": 7, "neginf": -3})
        ],
        [(V,), (M,)],
    ),
    ("nansum", lambda np, x: np.nansum(np.log(x - 0.4), axis=0), ARRAYS),
    ("ptp", lambda np, x: np.ptp(x, axis=0), ARRAYS),
    *[
        (
            f"{name} with NaN, axis={axis}",
            lambda np, x, name=name, axis=axis: getattr(np, name)(
                np.log(x - 0.3), axis=axis
            ),
            ARRAYS,
        )
        for name in ("nanmax", "nanmin", "nanprod", "nancumsum", "nanmean", "nanvar", "nanstd", "nanmedian")
        for axis in (None, 0)
    ],
    ("percentile", lambda np, x: np.percentile(x, [30, 80], axis=0), ARRAYS),
    ("nanquantile with NaN", lambda np, x: np.nanquantile(np.log(x - 0.3), [0.3, 0.8], axis=0), ARRAYS),
    (
        "nanquantile of as many q as elements",
        lambda np, x: [np.nanquantile(np.log(x - 0.3), q, axis=0) for q in ([0, 0.2, 0.7, 1], [0.1, 0.5, 0.95])],
        ARRAYS,
    ),
    (
        "nan-reductions with initial and where",
        lambda np, x: [
            np.nansum(np.log(x - 0.3), axis=0, initial=2, where=x > 0.2),
            np.nanmax(np.log(x - 0.3), axis=0, initial=-5),
            np.nanmin(np.log(x - 0.3), axis=0, initial=5, where=x < 0.9),
            np.nanprod(np.log(x - 0.3), axis=0, where=x > 0.2),
        ],
        ARRAYS,
    ),
    *[
        (name, lambda np, x, name=name: getattr(np, name)(5 * x - 2), ONE)
        for name in ("around", "rint", "trunc", "fix", "exp2")
    ],
    ("signbit", lambda np, x: np.signbit(x - 0.5) * x, ONE),
    *[
        (name, lambda np, x, y, name=name: getattr(np, name)(x - 0.5, y), PAIRS)
        for name in ("copysign", "heaviside", "logaddexp2")
    ],
    ("heaviside at 0", lambda np, x: np.heaviside(np.floor(2 * x) - 1, 0.3) * x, ONE),
    (
        "logical_xor",
        lambda np, x, y: np.logical_xor(x > 0.5, y > 0.5) * x,
        [(V, V), (M, S)],
    ),
    ("ldexp", lambda np, x: np.ldexp(x, [0, 1, 2, -1]), [(V,), (M,)]),
    ("modf", lambda np, x: np.modf(5 * x - 2)[0], [(V,), (M,)]),
    ("divmod", lambda np, x, y: np.divmod(9 * x, y)[1], [(V, S), (V, V)]),
    (
        "digitize",
        lambda np, x: [
            np.digitize(x, bins, right) * x
            for bins in ([0.2, 0.5, 0.6], [0.6, 0.5, 0.2])
            for right in (False, True)
        ],
        [(V,)],
    ),
    ("isin", lambda np, x: np.isin(np.floor(5 * x), [1, 3]) * x, ARRAYS),
    # As many values as elements: a column of the elements and a vector of the values would be an ambiguous pair
    ("isin, as many values", lambda np, x: np.isin(np.floor(5 * x), [1, 3, 4, 7]) * x, [(V,)]),
    ("count_nonzero", lambda np, x: np.count_nonzero(x > 0.5, axis=0) * x[0], ARRAYS),
    ("average", lambda np, x, w: np.average(x, axis=-1, weights=w), [(V, V), (M, V)]),
    *[
        (
            f"convolve, {mode}",
            lambda np, x, y, mode=mode: np.convolve(x, y, mode),
            [(V, V3), (V3, V), (V, (2,))],
        )
        for mode in ("full", "same", "valid")
    ],
    ("cov", lambda np, x, y: np.cov(x, y, ddof=0), [(V, V)]),
    ("cov and corrcoef", lambda np, x: [np.cov(x), np.corrcoef(x)], [(M,), (SQ,)]),
    ("vdot", lambda np, x, y: np.vdot(x, y), [(V, V), (M, M)]),
    ("ediff1d", lambda np, x: np.ediff1d(x, to_end=3), ARRAYS),
    ("vander", lambda np, x: np.vander(x, 3), [(V,)]),
    ("slogdet", lambda np, A: list(np.linalg.slogdet(A)), [(SQ,)]),
    (
        "matrix_power",
        lambda np, A: [np.linalg.matrix_power(A + 2 * onp.eye(3), n) for n in (3, -2)],
        [(SQ,)],
    ),
    (
        "reductions of a number",
        lambda np, x: [np.sum(x, axis=0), np.cumsum(x, axis=0), np.any(x) * x],
        [(S,)],
    ),
    ("trapezoid, x is a list", lambda np, y: np.trapezoid(y, [0, 1, 3, 4]), [(V,)]),
    ("real, conjugate", lambda np, x: [np.real(x), np.conjugate(x)], [(V,)]),
    ("append", lambda np, x, y: np.append(x, y), [(V, S), (M, V)]),
    ("append, axis=1", lambda np, x, y: np.append(x, y, axis=1), [(M, M)]),
    ("full_like", lambda np, x: np.full_like(x, 3) * x, ARRAYS),
    ("meshgrid", lambda np, x, y: np.stack(np.meshgrid(x, y)), [(V, V3)]),
    (
        "meshgrid, ij",
        lambda np, x, y: np.stack(np.meshgrid(x, y, indexing="ij")),
        [(V, V3)],
    ),
    ("pad", lambda np, x: np.pad(x, 1), ARRAYS),
    ("trace", lambda np, x: np.trace(x, 1), [(M,), (SQ,)]),
    ("vecdot", lambda np, x, y: np.vecdot(x, y), [(M, M), (M, V)]),
    (
        "products in np.linalg",
        lambda np, x, y: [
            np.linalg.outer(x, y),
            np.linalg.cross(x, y),
            np.linalg.tensordot(x, y, axes=1),
        ],
        [(V3, V3)],
    ),
    # What CasADi's own matrices do in another way, or simplify too far
    ("mask", lambda np, x: x[X > 1], [(V,), ((4, 2),)]),
    ("mask as a list", lambda np, x: x[[False, True, True, False]], [(V,)]),
    ("mask and index", lambda np, x: x[X > 1, 1], [((4, 2),)]),
    ("mask of the elements of a matrix", lambda np, x: x[MASK], [(M,)]),
    ("assignment to a mask", _set_elements_of_mask, [(V,), ((4, 2),)]),
    *[
        (f"{name}, {kind}", lambda np, x, s, f=f, g=g: g(np, f(x, s)), [(V, S), (M, S)])
        for name, f in {
            "(x + s) - x": lambda x, s: (x + s) - x,
            "(x - 0.3) - x": lambda x, s: (x - 0.3) - x + s,
            "(s - x) + x": lambda x, s: (s - x) + x,
            "(x * s) / x": lambda x, s: (x * s) / x,
            "x - x + s": lambda x, s: x - x + s,
            "x**0 * s": lambda x, s: x**0 * s,
        }.items()
        for kind, g in {
            "alone": lambda np, y: y,
            "sum": lambda np, y: np.sum(y),
            "norm": lambda np, y: np.linalg.norm(y),
            "cumsum": lambda np, y: np.cumsum(y),
            "stack": lambda np, y: np.stack([y, y + 1]),
            "diff": lambda np, y: np.diff(y, axis=0),
        }.items()
    ],
    ("subtract", lambda np, x, s: np.sum(np.subtract(x + s, x)), [(V, S)]),
    ("maximum(x + s, x) - x", lambda np, x, s: np.maximum(x + s, x) - x, [(V, S)]),
    ("cumsum, diag", lambda np, x: np.cumsum(np.diag(x), axis=0), [(V,)]),
    ("cumsum, triu", lambda np, x: np.cumsum(np.triu(x), axis=1), [(SQ,)]),
]


class Definitions:
    """The functions that only AeroSandbox has, written down independently, as references.

    Where one is missing, the reference is AeroSandbox's own result for NumPy inputs.
    """

    def __getattr__(self, name):
        return getattr(np, name)

    sind = staticmethod(lambda x: onp.sin(x * onp.pi / 180))
    cosd = staticmethod(lambda x: onp.cos(x * onp.pi / 180))
    tand = staticmethod(lambda x: onp.tan(x * onp.pi / 180))
    arcsind = staticmethod(lambda x: onp.arcsin(x) * 180 / onp.pi)
    arccosd = staticmethod(lambda x: onp.arccos(x) * 180 / onp.pi)
    arctan2d = staticmethod(lambda y, x: onp.arctan2(y, x) * 180 / onp.pi)
    centered_mod = staticmethod(lambda x, y: x - abs(y) * onp.round(x / abs(y)))

    @staticmethod
    def softplus(x, softness=None, hardness=1.0):
        hardness = 1 / softness if softness is not None else hardness
        return onp.log(1 + onp.exp(hardness * x)) / hardness

    @staticmethod
    def swish(x, softness=None, hardness=1.0):
        hardness = 1 / softness if softness is not None else hardness
        return x / (1 + onp.exp(-hardness * x))

    @staticmethod
    def sigmoid(x, sigmoid_type="tanh"):
        """All have the same slope at x = 0."""
        return {
            "tanh": lambda: 1 / (1 + onp.exp(-2 * x)),
            "arctan": lambda: 0.5 + onp.arctan(onp.pi / 2 * x) / onp.pi,
            "polynomial": lambda: 0.5 + 0.5 * x / onp.sqrt(1 + x**2),
        }[sigmoid_type]()

    @staticmethod
    def softmax(x, y, softness=1.0, hardness=None):
        """See https://www.johndcook.com/soft_maximum.pdf"""
        if hardness is not None:
            softness = 1 / hardness
        return softness * onp.log(onp.exp(x / softness) + onp.exp(y / softness))

    @classmethod
    def softmin(cls, x, y, **kwargs):
        return x + y - cls.softmax(x, y, **kwargs)  # For two numbers

    @classmethod
    def softmax_scalefree(cls, x, y, relative_softness=0.01):
        return cls.softmax(x, y, softness=relative_softness * onp.sqrt(x**2 + y**2))

    @classmethod
    def softmin_scalefree(cls, x, y, relative_softness=0.01):
        return x + y - cls.softmax_scalefree(x, y, relative_softness)

    @staticmethod
    def blend(switch, high, low):
        return low + (high - low) / (1 + onp.exp(-2 * switch))

    @staticmethod
    def cosspace(start, stop, num):
        angles = onp.linspace(0, onp.pi, num).reshape(
            (-1,) + (1,) * onp.ndim(start + stop)
        )
        return start + (stop - start) * (1 - onp.cos(angles)) / 2

    @staticmethod
    def sinspace(start, stop, num, reverse_spacing=False):
        angles = onp.linspace(0, onp.pi / 2, num).reshape(
            (-1,) + (1,) * onp.ndim(start + stop)
        )
        weights = onp.sin(angles) if reverse_spacing else 1 - onp.cos(angles)
        return start + (stop - start) * weights

    @staticmethod
    def rotation_matrix_3D(angle, axis):
        return scipy.spatial.transform.Rotation.from_rotvec(
            angle * axis / onp.linalg.norm(axis)
        ).as_matrix()

    trapezoid = staticmethod(scipy.integrate.trapezoid)
    cumulative_trapezoid = staticmethod(scipy.integrate.cumulative_trapezoid)
    sort = staticmethod(
        lambda a, axis=-1, descending=False: onp.flip(onp.sort(a, axis), axis) if descending else onp.sort(a, axis)
    )


DEFINITIONS = Definitions()

### Functions that only AeroSandbox has. The references are in `Definitions`.
AEROSANDBOX_CASES = [
    ("sort, descending", lambda np, x: np.sort(x, axis=0, descending=True), [(V,), (M,)]),
    *[
        (name, lambda np, x, name=name: getattr(np, name)(x), ONE)
        for name in [
            "sind",
            "cosd",
            "tand",
            "arcsind",
            "arccosd",
            "softplus",
            "swish",
        ]
    ],
    ("softplus at 0", lambda np, x: np.softplus(x - x[1]), [(V,)]),
    ("softplus, hardness=3", lambda np, x: np.softplus(x, hardness=3), ONE),
    ("softplus, softness=0.5", lambda np, x: np.softplus(x, softness=0.5), ONE),
    ("swish, hardness=3", lambda np, x: np.swish(x, hardness=3), ONE),
    ("swish, softness=0.5", lambda np, x: np.swish(x, softness=0.5), ONE),
    *[
        (
            f"sigmoid, {kind}",
            lambda np, x, kind=kind: np.sigmoid(x - 0.5, sigmoid_type=kind),
            ONE,
        )
        for kind in ("tanh", "arctan", "polynomial")
    ],
    ("arctan2d", lambda np, x, y: np.arctan2d(x, y), [(S, S), (V, V)]),
    ("centered_mod", lambda np, x: np.centered_mod(9 * x, 0.7), ONE),
    ("centered_mod, negative", lambda np, x: np.centered_mod(9 * x, -0.7), ONE),
    *[
        (name, lambda np, x, y, name=name: getattr(np, name)(x, y), PAIRS[:7])
        for name in ["softmax", "softmin", "softmax_scalefree", "softmin_scalefree"]
    ],
    ("softmax, softness", lambda np, x, y: np.softmax(x, y, softness=0.1), [(V, V)]),
    ("softmin, hardness", lambda np, x, y: np.softmin(x, y, hardness=9), [(V, V)]),
    (
        "softmax_scalefree, softness",
        lambda np, x, y: np.softmax_scalefree(x, y, relative_softness=0.3),
        [(V, V)],
    ),
    ("blend", lambda np, x, y: np.blend(x, y, y**2), [(S, S), (V, V)]),
    ("inner", lambda np, x, y: np.linalg.inner(x, y), [(V, V), (M, V), (V, M), (M, M)]),
    ("diff, period", lambda np, x: np.diff(9 * x, period=2), [(V,), (M,)]),
    ("gradient, period", lambda np, x: np.gradient(9 * x, X, period=2), [(V,)]),
    *[
        (
            f"gradient, n=2, axis={axis}",
            lambda np, x, axis=axis: np.gradient(x, 0.3, axis=axis, n=2),
            ARRAYS if axis != 1 else [(M,)],
        )
        for axis in (0, 1, -1)
    ],
    *[
        (
            name,
            lambda np, x, y, name=name: getattr(np, name)(x, 3 + y, 5),
            [(S, S), (S, V), (V, S), (V, V)],
        )
        for name in ["cosspace", "sinspace"]
    ],
    (
        "sinspace, reversed",
        lambda np, x, y: np.sinspace(x, 3 + y, 5, reverse_spacing=True),
        [(S, S), (V, V)],
    ),
    ("trapezoid", lambda np, y: np.trapezoid(y, dx=0.3), ARRAYS),
    ("trapezoid, x given", lambda np, y, dx: np.trapezoid(y, X + dx), [(V, V), (M, V)]),
    *[
        (
            f"cumulative_trapezoid, axis={axis}, initial={initial}",
            lambda np, y, axis=axis, initial=initial: np.cumulative_trapezoid(
                y, X[:3] if axis == 0 else X, axis=axis, initial=initial
            ),
            [(M,)] if axis != -1 else [(V,), (M,)],
        )
        for axis in (0, 1, -1)
        for initial in (0, None)
    ],
    (
        "cumulative_trapezoid, x given",
        lambda np, y, x: np.cumulative_trapezoid(y, x),
        [(V, V), (M, V), (M, M)],
    ),
    *[
        (
            f"integrate_discrete_intervals, {method}",
            lambda np, y, dx, method=method: np.integrate_discrete_intervals(
                y, onp.arange(y.shape[0]) + dx, method=method
            ),
            [(V, V)] if method != "hermite_simpson" else [((5,), (5,))],
        )
        for method in [
            "forward_euler",
            "backward_euler",
            "trapezoidal",
            "forward_simpson",
            "backward_simpson",
            "cubic",
            "hermite_simpson",
        ]
    ],
    (
        "integrate_discrete_intervals, periodic",
        lambda np, y, dx: np.integrate_discrete_intervals(
            y * onp.array([1, 1, 1, 1, 0]) + y[0] * onp.array([0, 0, 0, 0, 1]),
            onp.arange(5) + dx,
            method="cubic",
            method_endpoints="periodic",
        ),
        [((5,), (5,))],
    ),
    *[
        (
            f"integrate_discrete_squared_curvature, {method}",
            lambda np, y, method=method: np.integrate_discrete_squared_curvature(
                y, X[: y.shape[0]], method=method
            ),
            [(V,), (V3,)],
        )
        for method in ["cubic", "simpson", "hybrid_simpson_cubic"]
    ],
    *[
        (
            f"interpn, {method}",
            lambda np, x, y, method=method: np.interpn(
                (X, X),
                onp.outer(TABLE, TABLE**2),
                np.stack([5 * x - 0.5, 5 * y - 0.5], axis=1),
                method=method,
                bounds_error=False,
                fill_value=None,
            ),
            [(V, V)],
        )
        for method in ("linear", "bspline")
    ],
    (
        "rotation_matrix_3D",
        lambda np, angle, axis: np.rotation_matrix_3D(angle, axis),
        [(S, V3)],
    ),
]


def _make_input(shape: tuple, seed: int) -> onp.ndarray:
    """Values in (0.1, 0.9), where all functions are defined, and without ties."""
    return onp.random.default_rng(seed).uniform(0.1, 0.9, size=shape)


def _as_list(result) -> list:
    return list(result) if isinstance(result, (list, tuple)) else [result]


def _make_unknown(value: onp.ndarray) -> tuple[cas.MX, Unsolved]:
    """An array that is known only after solving, and the column of CasADi behind it."""
    symbol = cas.MX.sym("x", value.size)
    return symbol, from_casadi(symbol, value)


def _evaluate(function, inputs) -> onp.ndarray:
    """All results of the function as one long vector."""
    return onp.concatenate(
        [
            onp.asarray(result, dtype=float).ravel()
            for result in _as_list(function(*inputs))
        ]
    )


# Elementwise steps of CasADi with two arguments
BINARY = {
    getattr(cas, f"OP_{name}")
    for name in "ADD SUB MUL DIV POW CONSTPOW LT LE EQ NE AND OR IF_ELSE_ZERO FMIN FMAX ATAN2 FMOD REMAINDER HYPOT COPYSIGN".split()
}
# The Jacobian in forward mode, and in reverse mode with several directions at once
FORWARD, REVERSE = ({"helper_options": {"ad_weight": mode}} for mode in (0, 1))
# The steps whose derivatives have steps of `WRONG_WITH_ONE_NUMBER` between a vector and a single number, if an argument is one
WRONG_ONE_ORDER_LATER = {cas.OP_ATAN2}


@pytest.mark.parametrize("step", sorted(BINARY))
def test_steps_with_one_number_in_reverse_mode(step):
    """
    Of the steps between a vector and a single number that depends on several variables, CasADi up to 3.8.2 gets the
    Jacobians of `WRONG_WITH_ONE_NUMBER` wrong in reverse mode with several directions, and the second derivatives of
    `WRONG_ONE_ORDER_LATER`, whose derivatives have such steps. Only before these does the translation repeat the number (see
    `_casadi_engine._spread()`): the others broadcast it themselves, in less time.
    """
    vector, others = cas.MX.sym("vector", 4), cas.MX.sym("others", 3)
    number, x = cas.sum1(others), cas.vertcat(vector, others)
    wrong, wrong_later = [], []
    for args in ((vector, number), (number, vector)):
        result = cas.MX.binary(step, *args)
        first = [cas.jacobian(result, x, mode) for mode in (FORWARD, REVERSE)]
        second = [cas.jacobian(cas.vec(first[0]), x, mode) for mode in (FORWARD, REVERSE)]
        forward, reverse, forward_2, reverse_2 = cas.Function("f", [x], [*first, *second])(onp.linspace(0.6, 1.4, 7))
        wrong.append(not onp.allclose(forward.full(), reverse.full(), rtol=1e-12, atol=1e-12))
        wrong_later.append(not onp.allclose(forward_2.full(), reverse_2.full(), rtol=1e-12, atol=1e-12))
    assert any(wrong) == (step in WRONG_WITH_ONE_NUMBER)
    assert any(wrong_later) == (step in WRONG_ONE_ORDER_LATER)


def _steps_with_one_number(function: cas.Function) -> list[str]:
    """
    Return the elementwise steps of a function between a single number that is not a constant and more numbers, of which
    CasADi up to 3.8.2 gets the derivatives wrong in reverse mode with several directions (see `_casadi_engine._spread()`).
    """
    steps = []
    for i in range(function.n_instructions()):
        if function.instruction_id(i) in WRONG_WITH_ONE_NUMBER | WRONG_ONE_ORDER_LATER:
            x, y = (function.instruction_MX(i).dep(j) for j in range(2))
            if any(a.numel() == 1 < b.numel() and not a.is_constant() for a, b in ((x, y), (y, x))):
                steps.append(str(function.instruction_MX(i)))
    return steps


def _finite_differences(function, inputs, i: int, step: float = 1e-6) -> onp.ndarray:
    """The Jacobian of all results with respect to input number `i`."""
    columns = []
    for j in range(inputs[i].size):
        sides = []
        for sign in (1, -1):
            flat = inputs[i].ravel().copy()
            flat[j] += sign * step
            moved = list(inputs)
            moved[i] = flat.reshape(inputs[i].shape)
            sides.append(_evaluate(function, moved))
        columns.append((sides[0] - sides[1]) / (2 * step))
    return onp.stack(columns, axis=1)


ALL_CASES = [
    pytest.param(module, function, shapes, id=f"{name}-{shapes}")
    for module, cases in ((onp, CASES), (DEFINITIONS, AEROSANDBOX_CASES))
    for name, function, all_shapes in cases
    for shapes in all_shapes
]


@pytest.mark.parametrize("module, function, shapes", ALL_CASES)
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_matches_numpy(module, function, shapes):
    inputs = [_make_input(shape, seed=i) for i, shape in enumerate(shapes)]

    def reference_function(*args):
        return function(module, *args)

    references = _as_list(reference_function(*inputs))

    ### AeroSandbox on NumPy inputs
    results = _as_list(function(np, *inputs))
    assert len(results) == len(references)
    for result, reference in zip(results, references):
        assert onp.shape(result) == onp.shape(reference)
        assert result == pytest.approx(reference, rel=1e-12, abs=1e-12)

    ### AeroSandbox on unknowns, where one or all of the inputs are unknown
    selections = {(i,) for i in range(len(inputs))} | {tuple(range(len(inputs)))}
    for selection in sorted(selections):
        symbols = []
        args: list[Any] = [*inputs]
        for i in selection:
            symbol, args[i] = _make_unknown(inputs[i])
            symbols.append(symbol)
        results = _as_list(function(np, *args))
        assert len(results) == len(references)
        for result, reference in zip(results, references):
            assert isinstance(result, Unsolved)
            assert result.shape == onp.shape(reference)
            assert np.get_value(result) == pytest.approx(
                reference, rel=1e-12, abs=1e-12
            )

        vector = cas.veccat(*[to_casadi(result, flat=True) for result in results])
        assert _steps_with_one_number(cas.Function("f", symbols, [vector])) == []
        evaluate = cas.Function(
            "f",
            symbols,
            [
                vector,
                *[cas.jacobian(vector, s) for s in symbols],
                *[cas.jacobian(vector, s, REVERSE) for s in symbols],
            ],
        )
        value, *jacobians = evaluate.call(
            [cas.DM(inputs[i].ravel()) for i in selection]
        )
        assert value.full()[:, 0] == pytest.approx(
            _evaluate(reference_function, inputs), rel=1e-9, abs=1e-9
        )
        for i, jacobian, reverse in zip(selection, jacobians, jacobians[len(selection) :]):
            assert jacobian.full() == pytest.approx(
                _finite_differences(reference_function, inputs, i), rel=1e-5, abs=1e-5
            )
            assert reverse.full() == pytest.approx(jacobian.full(), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("module, function, shapes", ALL_CASES)
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_pytorch_matches_numpy(module, function, shapes):
    torch = pytest.importorskip("torch")
    inputs = [_make_input(shape, seed=i) for i, shape in enumerate(shapes)]

    def reference_function(*args):
        return function(module, *args)

    references = _as_list(reference_function(*inputs))
    tensors = [np.adopt(torch.tensor(x, requires_grad=True)) for x in inputs]
    results = _as_list(function(np, *tensors))
    assert len(results) == len(references)
    for result, reference in zip(results, references):
        assert tuple(result.shape) == onp.shape(reference)
        assert np.get_value(result) == pytest.approx(reference, rel=1e-9, abs=1e-9)

    ### Compare the gradient of a sum of all results, with random weights
    weights = [_make_input(onp.shape(x), seed=i) for i, x in enumerate(references)]
    total = sum(np.sum(result * w) for result, w in zip(results, weights))
    if not total.requires_grad:  # A comparison has no gradient
        return
    gradients = torch.autograd.grad(total, tensors, materialize_grads=True)
    weights = onp.concatenate([w.ravel() for w in weights])
    for i, gradient in enumerate(gradients):
        expected = weights @ _finite_differences(reference_function, inputs, i)
        assert np.get_value(gradient).ravel() == pytest.approx(
            expected, rel=1e-5, abs=1e-5
        )


### Functions of a matrix and a 1D array, which is a row here, as in NumPy
MATRIX_AND_ROW_CASES = {
    **{
        name: lambda np, x, y, name=name: getattr(np, name)(x, y)
        for name in ["add", "multiply", "hypot", "maximum", "minimum", "mod"]
    },
    "where": lambda np, x, y: np.where(onp.arange(y.shape[-1]) % 2 == 0, x, y),
    "clip": lambda np, x, y: np.clip(x, y, y + 0.1),
    "clip, only one limit is an array": lambda np, x, y: np.clip(x, 0.2, y),
    "centered_mod": lambda np, x, y: np.centered_mod(9 * x, y),
    "softmax": lambda np, x, y: np.softmax(x, y),
    "softmax_scalefree": lambda np, x, y: np.softmax_scalefree(x, y),
}


@pytest.mark.parametrize("matrix_first", [True, False])
@pytest.mark.parametrize("shape", [M, SQ])
@pytest.mark.parametrize("name", MATRIX_AND_ROW_CASES)
def test_unknown_matrix_with_1D_array(name, shape, matrix_first):
    """Only a square matrix shows the difference: CasADi would read the array as a column."""
    function = MATRIX_AND_ROW_CASES[name]
    matrix = _make_input(shape, seed=0)
    row = _make_input(shape[1:], seed=1)
    symbol, unknown = _make_unknown(matrix)

    expected = function(np, *((matrix, row) if matrix_first else (row, matrix)))
    result = function(np, *((unknown, row) if matrix_first else (row, unknown)))
    result = to_casadi(result)
    value = cas.Function("f", [symbol], [result])(matrix.ravel())
    assert value.shape == expected.shape
    assert value.full() == pytest.approx(expected)


### Calls with arguments that not all functions for other arrays take
NUMPY_ONLY_CALLS = {
    "sum": lambda np, x: np.sum(x, axis=1, keepdims=True),
    "sum, by position": lambda np, x: np.sum(x, 1, float),
    "sum, a=": lambda np, x: np.sum(a=x, axis=(0, 1)),
    "mean": lambda np, x: np.mean(x, axis=0, keepdims=True),
    "max": lambda np, x: np.max(x, axis=0, initial=0.7),
    "min": lambda np, x: np.min(x, axis=1, keepdims=True),
    "prod": lambda np, x: np.prod(x, axis=1, where=x > 0.5),
    "cumsum": lambda np, x: np.cumsum(x, axis=1, dtype=float),
    "all": lambda np, x: np.all(x > 0.5, axis=0),
    "any": lambda np, x: np.any(x > 0.5, axis=1),
    "where": lambda np, x: np.where(x > 0.5),
    "clip": lambda np, x: np.clip(x, a_min=0.4, a_max=0.6),
    "linspace": lambda np, x: np.linspace(0, 1, 5, endpoint=False),
    "linspace, by position": lambda np, x: np.linspace(0, 1, 5, False),
    "logspace": lambda np, x: np.logspace(0, 1, 5, base=2),
    "geomspace": lambda np, x: np.geomspace(1, 2, 5, endpoint=False),
    "diff": lambda np, x: np.diff(x, prepend=0),
    "array": lambda np, x: np.array(x, ndmin=3),
    "asarray": lambda np, x: np.asarray(x),
    "concatenate": lambda np, x: np.concatenate((x, x), axis=None, dtype=float),
    "stack": lambda np, x: np.stack((x, x), dtype=float),
    "logical_and": lambda np, x: np.logical_and(x, x, dtype=bool),
    "maximum": lambda np, x: np.maximum(x, 0.5, dtype=float),
    "add": lambda np, x: np.add(x, 0.5, dtype=float),
    "cross": lambda np, x: np.cross(x[:, :3], x[:, 1:], axis=1),
    "pinv": lambda np, x: np.linalg.pinv(x, rcond=1e-3),
    "degrees of a list": lambda np, x: np.degrees([1, 2]),
}


@pytest.mark.parametrize("name", NUMPY_ONLY_CALLS)
def test_numpy_inputs_accept_all_numpy_arguments(name):
    function = NUMPY_ONLY_CALLS[name]
    x = _make_input(M, seed=0)
    results = _as_list(function(np, x))
    references = _as_list(function(onp, x))
    assert len(results) == len(references)
    for result, reference in zip(results, references):
        assert onp.shape(result) == onp.shape(reference)
        assert onp.array_equal(result, reference)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: np.max(x, axis=0, initial=0.7),
        lambda x: np.sum(x, where=x > 0.5),
        lambda x: np.add(x, 1, where=onp.eye(3, 4) == 1),
    ],
)
def test_arguments_that_casadi_lacks_raise(function):
    """They must not be ignored silently."""
    _, x = _make_unknown(_make_input(M, seed=0))
    with pytest.raises(NotImplementedError):
        to_casadi(function(x))


PADS = [{}, {"constant_values": 5}, *({"mode": m} for m in ("edge", "reflect", "wrap"))]


@pytest.mark.parametrize("kwargs", PADS)
@pytest.mark.parametrize("shape, width", [(V, 1), (V, (0, 2)), (M, ((1, 0), (2, 1)))])
def test_pad(shape, width, kwargs):
    symbol, x = _make_unknown(value := _make_input(shape, seed=0))
    result = np.pad(x, width, **kwargs)
    evaluate = cas.Function("f", [symbol], [to_casadi(result)])
    expected = onp.pad(value, width, **kwargs)
    assert result.shape == expected.shape
    assert onp.reshape(
        evaluate(value.ravel()), expected.shape, order="F"
    ) == pytest.approx(expected)


def test_formulas_check_their_arguments():
    """They must not give a result where NumPy raises an error."""
    A, x = [_make_unknown(_make_input(shape, seed=0))[1] for shape in (M, V)]
    for wrong in (
        lambda: A[None, :, :1] @ onp.ones((2, 5, 4, 3)),
        lambda: np.diff(x, axis=1),
        lambda: np.dot(A, onp.ones(3)),
        lambda: np.clip(x, 0, 1, extrapolate=True),
        lambda: np.linspace(x, 1, -5),
    ):
        with pytest.raises((ValueError, TypeError)):
            wrong()


def test_index_that_is_an_unknown():
    table_symbol, table = _make_unknown(onp.array([[1.0, 2], [3, 4]]))
    symbol, x = _make_unknown(onp.full(6, 2.5))
    result = table[1, np.searchsorted([1, 2, 3, 4, 5], x) - 3]
    evaluate = cas.Function("f", [table_symbol, symbol], [to_casadi(result)])
    result = evaluate([1, 2, 3, 4], [0, 1.5, 2.5, 3.5, 4.5, 9]).full()[:, 0]
    # The index goes from -3 to 2. The table ends at -2 and 1
    assert result == pytest.approx([onp.nan, 3, 4, 3, 4, onp.nan], nan_ok=True)


def test_astype():
    x = asb.Opti().variable(init_guess=onp.ones(3))
    y = x.astype(float)
    y[0] = 50
    assert np.get_value(x) == pytest.approx([1, 1, 1])
    is_large = (x > 0).astype(float)
    symbols, total = cas.symvar(to_casadi(x)), to_casadi(is_large + is_large)
    assert cas.Function("f", symbols, [total])([1, 1, 1]).full() == pytest.approx(2)
    for convert in (np.array, np.asarray, lambda x, dtype: np.full(3, x[0], dtype=dtype)):  # Unknowns are floats
        with pytest.raises(TypeError, match="contain floats"):
            convert(x, dtype=int)
    assert np.asarray(x > 0, dtype=bool).dtype == bool and np.asarray(x, dtype=float) is x


def test_functions_that_write_into_arrays_raise():
    """They would write the initial guess, or nothing."""
    A = asb.Opti().variable(init_guess=onp.ones((3, 3)))
    x, zeros = A[0, 0], onp.zeros((3, 3))
    modules: list[Any] = [np, onp]  # Wrong arguments on purpose
    for module in modules:
        for write in (
            lambda: module.copyto(zeros, x),
            lambda: module.copyto(A, 5),
            lambda: module.put(zeros, [0], x),
            lambda: module.put(A, [0], 5),
            lambda: module.putmask(zeros, zeros == 0, x),
            lambda: module.fill_diagonal(A, 0),
            lambda: module.place(A, zeros == 0, [5]),
            lambda: module.add(A, 1, out=A),
            lambda: module.sum(A, axis=0, out=zeros[0]),
            lambda: module.clip(A, 0, 1, out=A),
            lambda: module.add(zeros, x, out=onp.ones((3, 3))),
        ):
            with pytest.raises(TypeError):
                write()
    assert onp.all(zeros == 0)


def test_writing_into_a_part_of_an_array_raises():
    """With NumPy's arrays, all of these change `A`."""
    A = asb.Opti().variable(init_guess=onp.ones((3, 3)))
    for part in (A[0], A.T, A.reshape(-1), A[:, 1:], np.diagonal(A), next(iter(A))):
        with pytest.raises(TypeError, match="part of another one"):
            part[0] = 5
    x = A.flatten()
    with pytest.raises(TypeError, match="part of another one"):
        np.split(x, 3)[1][0] = 5
    for copy in (np.array(A[0]), A[0].copy(), 2 * A[0], A[[0, 1]], A.flatten()):
        copy[0] = 5
    A[0, 1] = 5
    A[0, 1] = 6
    assert np.get_value(A)[0] == pytest.approx([1, 6, 1])


def test_a_part_taken_before_a_write_raises_where_it_is_used():
    """With NumPy's arrays, a write into `A` changes the parts taken of it before, too, where they share elements."""
    opti = asb.Opti()
    A = opti.variable(init_guess=onp.zeros((2, 3)))
    opti.minimize(np.sum((A - 1) ** 2))
    copy, twice, first, other_row, end = A[0].copy(), 2 * A[0], A[0, 0], A[1], A[0, 2:]
    stale = [A[0], A[:, 1], A.reshape(-1), A.T, np.split(A, 3, axis=1)[1], A[0][1:], next(iter(A)), np.real(A)]
    unused = A[0]  # noqa: F841 (Never used again, so no error)
    held = asb.OperatingPoint(velocity=A[0])  # sol() of an object that holds one raises, too
    same, alias = 1.0 * A, 1.0 * A  # One formula, one node
    same[0, 0] = 7
    A[0, 1] = 5
    for part in stale:
        for use in (lambda: 2 * part, lambda: np.sum(part), lambda: part[0], lambda: opti.subject_to(part >= 0)):
            with pytest.raises(StalePartError, match="taken before a write"):
                use()
        with pytest.raises(TypeError, match="part of another one"):
            part[0] = 1
    A[0, 1:] = A[0, :-1]  # NumPy reads the right side first; the second write changes `end`
    for i in range(2):
        A[1, i + 1] = A[1, i] + 1
    kept = A[1, :1]
    A += 0.0  # Writes all elements, as in NumPy
    row = A[0]  # Taken after the writes
    sol = opti.solve(verbose=False)
    assert sol(row) == pytest.approx([1, 1, 5]) and sol(A[1]) == pytest.approx([1, 2, 3])
    assert sol(copy) == pytest.approx([1, 1, 1]) and sol(twice) == pytest.approx([2, 2, 2])
    assert sol(first) == pytest.approx(1)
    assert sol(same[0]) == pytest.approx([7, 1, 1]) and sol(alias[0]) == pytest.approx([1, 1, 1])
    for holder in (stale[0], end, other_row, kept, held, [held]):
        with pytest.raises(StalePartError, match=r"before a write into that one \(.*test_matches_numpy.py, line \d+\)"):
            sol(holder)


def test_other_names_of_a_changed_array():
    """NumPy can't write `x` into `a`, so `a += x` makes a new array. No other name may keep the old values."""
    x = asb.Opti().variable(init_guess=2.0)
    a = onp.ones(3)
    same_array = a
    a += x
    assert np.get_value(a) == pytest.approx([3, 3, 3])
    assert onp.all(onp.isnan(same_array))


def test_formulas_keep_their_numbers():
    """A NumPy array may change after it was used."""
    opti = asb.Opti()
    x, a = opti.variable(init_guess=2.0), onp.ones(3)
    y = a * x
    a[0] = 100
    assert opti.value(y, opti.initial()) == pytest.approx([2, 2, 2])


def test_repeated_steps_are_recorded_once():
    """So the graph for the optimizer is no longer if a script asks for the span of a wing in many places."""
    opti = asb.Opti()
    x = opti.variable(init_guess=[1.0, 2.0, 3.0], scale=1)
    weights = onp.array([3.0, 4.0, 5.0])

    def formula():
        a, b, c = np.split(np.sin(x) * weights, 3)
        return np.linalg.norm(np.stack([a[0], b[0], c[0]])) + x[0] ** 2

    first = formula()
    assert formula().node is first.node
    n_instructions = [
        cas.Function("f", [opti.casadi(x)], [opti.casadi(y)]).n_instructions()
        for y in (first, first + formula())
    ]
    assert n_instructions[1] == n_instructions[0] + 1

    ### Similar arguments are not the same
    assert (x * 0.0).node is not (x * -0.0).node
    assert (x**2).node is not (x**2.0).node
    before = x * weights
    weights[0] = 7
    assert (x * weights).node is not before.node
    y, z = np.array(x), np.array(x)
    y[0] = 5
    assert onp.array_equal(np.get_value(z), [1, 2, 3])
    for _ in range(2):  # Matrices of CasADi cannot be compared
        onp.clip(x, cas.MX(opti.casadi(x)), 9)


def test_steps_know_their_inputs():
    """Engines walk the graph by the inputs of each step, found once: those in its arguments, in their order."""
    from aerosandbox.numpy._unsolved import in_order, nodes_of

    opti = asb.Opti()
    x, y = opti.variable(init_guess=[1.0, 2.0]), opti.variable(init_guess=3.0)
    a, b = np.split(x * y, 2)
    f = np.sum(np.stack([a, b, y * onp.ones(1)]), axis=0) + np.where(x > y, x, y)
    before = f.node
    f[1] = y  # A new step: those before it stay as they are
    assert f.node.inputs == (before, y.node) and before.inputs == tuple(nodes_of([before.args, before.kwargs]))
    with cas.global_pickle_context():
        saved = pickle.dumps(f)
    with cas.global_unpickle_context():
        copied = pickle.loads(saved)
    for g in (f, copied):
        nodes = in_order(g)
        assert len(nodes) > 10
        for i, node in enumerate(nodes):
            assert node.inputs == tuple(nodes_of([node.args, node.kwargs]))
            assert set(node.inputs) <= set(nodes[:i])
    assert copied.node is not f.node and len(in_order(copied)) == len(in_order(f))


def test_unused_steps_are_forgotten():
    from aerosandbox.numpy import _unsolved

    x = asb.Opti().variable(init_guess=2.0)
    gc.collect()
    n = len(_unsolved._steps)
    y = x
    for _ in range(10_000):  # As in a long trajectory
        y = np.sin(y) + 1
    assert len(_unsolved._steps) >= n + 20_000
    del y
    assert len(_unsolved._steps) <= n


def test_broadcasting_matrices_needs_no_lists_of_elements():
    """In a vortex lattice, each derivative of such a list would take as much memory as the matrix."""
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.arange(1.0, 6.0), scale=1)
    y = x[:, None] - x[None, :] * onp.ones((5, 5))
    f = cas.Function("f", [opti.casadi(x)], [opti.casadi(y)])
    assert cas.OP_GETNONZEROS not in [
        f.instruction_id(i) for i in range(f.n_instructions())
    ]


def test_column_and_vector_of_the_same_length_raise():
    opti = asb.Opti()
    x, y = opti.variable(init_guess=onp.ones((3, 1))), opti.variable(shape=3)
    for f in (
        lambda: x - y,
        lambda: y >= x,
        lambda: np.maximum(x, y),
        lambda: np.where(y > 0, x, 0),
        lambda: onp.ones((3, 1)) * y,
        lambda: x * onp.ones(3),
    ):
        with pytest.raises(ValueError, match=r"\(3, 1\).*\(3,\).*x\[:, 0\]"):
            f()
    assert (x[:, 0] - y).shape == (3,)
    assert (y[:, None] - y[None, :]).shape == (3, 3)
    assert (x - opti.variable(shape=2)).shape == (3, 2)
    assert (x[:1] - y[:1]).shape == (1, 1)


def test_classes_with_their_own_operators():
    class Reversed:
        def __rmul__(self, other):
            return "__rmul__"

        __radd__ = __rmul__

        def __lt__(self, other):
            return "__lt__"

    x = asb.Opti().variable(init_guess=[1, 2])
    assert x * Reversed() == x + Reversed() == "__rmul__"
    assert (x > Reversed()) == "__lt__"
    with pytest.raises(TypeError):
        x - Reversed()


@pytest.mark.parametrize("name", ["sin", "sum", "where", "linalg.norm", "linalg.inv"])
def test_functions_can_be_pickled(name):
    function = operator.attrgetter(name)(np)
    assert pickle.loads(pickle.dumps(function)) is function


def test_tensors_of_masks():
    torch = pytest.importorskip("torch")
    x = np.adopt(torch.tensor([[1.0, 2, 3], [4, 0, 6]], dtype=torch.float64))
    y = onp.array(x.tolist())
    assert [i.tolist() for i in np.nonzero(x > 1.5)] == [
        i.tolist() for i in onp.nonzero(y > 1.5)
    ]
    for f in (  # Integers become float64, not PyTorch's float32
        lambda x: (x > 1.5).sum() / 3,
        lambda x: 1 / (x > 1.5).sum(),
        lambda x: (x > 1.5).sum() ** 0.5,
        lambda x: (0.1 * (x > 1.5)).sum(),
    ):
        result = f(x)
        assert result.dtype == torch.float64
        assert result.item() == pytest.approx(f(y), rel=1e-15)
    for name in ("sum", "mean"):
        result = np.sqrt(getattr(np, name)(x > 1.5))
        assert result.item() == pytest.approx(getattr(onp, name)(y > 1.5) ** 0.5)
    assert ((x.float() > 1.5).sum() / 3).dtype == torch.float32


def test_joining_unknowns_with_plain_numpy():
    x = asb.Opti().variable(init_guess=1.0)
    with pytest.raises(TypeError, match=r"np\.stack\(\[x, y\]\)"):
        onp.array([x, 2 * x])
    for module in (np, onp):
        for joined in (module.stack([x, 2 * x]), module.stack(arrays=[x, 2 * x])):
            assert np.get_value(joined) == pytest.approx([1, 2])


def test_nan_and_negative_zero():
    """As NumPy: NaN stays NaN in a maximum, and goes last in a sort; -0.0 has a sign. Before a solve, and after it."""
    torch = pytest.importorskip("torch")
    values = onp.array([1.0, onp.nan, -2.0, 3.0, -0.0])
    cases = {
        **{name: lambda np, x, f=name: getattr(np, f)(x) for name in "max min amax ptp sort median".split()},
        "fmax.reduce": lambda np, x: np.fmax.reduce(x),
        "fmin.reduce": lambda np, x: np.fmin.reduce(x),
        "heaviside": lambda np, x: np.heaviside(x, 0.5),
        "copysign": lambda np, x: np.copysign(2.0, x),
        "signbit": lambda np, x: np.signbit(x) * 1.0,
        "any and all of no axes": lambda np, x: [np.any(x, axis=()) * 1.0, np.all(x, axis=()) * 1.0],
        "cov, whose ddof counts over bias": lambda np, x: np.cov(np.nan_to_num(x), bias=True, ddof=1),
    }
    symbol, x = _make_unknown(values)
    for name, f in cases.items():
        expected = onp.concatenate([onp.ravel(r) for r in _as_list(f(onp, values))])
        results = _as_list(f(np, x))
        graph = cas.Function("f", [symbol], [cas.veccat(*[to_casadi(r, flat=True) for r in results])])
        assert graph(values).full().ravel() == pytest.approx(expected, nan_ok=True), name
        initially = onp.concatenate([onp.ravel(np.get_value(r)) for r in results])
        assert initially == pytest.approx(expected, nan_ok=True), name
        if "reduce" not in name:
            tensors = _as_list(f(np, np.adopt(torch.tensor(values))))
            on_tensors = onp.concatenate([onp.ravel(np.get_value(r)) for r in tensors])
            assert on_tensors == pytest.approx(expected, nan_ok=True), name
    assert onp.signbit(np.get_value(np.copysign(0.0, x)))[-1]  # (`approx` takes -0.0 for 0.0)
    # Over zero, as NumPy: CasADi made `y / 0` NaN for a vector and infinity for one number, whatever `y` was
    column = onp.array([1.0, -2.0, 0.0])
    other, y = _make_unknown(column)
    with onp.errstate(all="ignore"):
        quotients = (lambda y: y / 0, lambda y: y[1] / 0.0, lambda y: y / onp.zeros(3))
        for f in (*quotients, lambda y: np.var(y[None], axis=1, ddof=3)):
            graph = cas.Function("f", [other], [to_casadi(f(y), flat=True)])
            assert graph(column).full().ravel() == pytest.approx(onp.ravel(f(column)), nan_ok=True)
    # Infinities are kept apart from NaN, but where a maximum (minimum) has infinity (minus infinity) and NaN: infinity
    infinities = {(onp.inf, -onp.inf, 1.0): [onp.inf, -onp.inf], (-onp.inf, onp.nan): [onp.nan, -onp.inf]}
    for column, want in infinities.items():
        other, y = _make_unknown(onp.array(column))
        graph = cas.Function("f", [other], [cas.vertcat(to_casadi(np.max(y)), to_casadi(np.min(y)))])
        assert graph(onp.array(column)).full().ravel() == pytest.approx(want, nan_ok=True), column
    with pytest.warns(RuntimeWarning, match="Degrees of freedom <= 0"):  # No more elements than `ddof`: inf, or NaN
        few = [np.var(x[3:], ddof=2), np.std(x[3:] * 0, ddof=3)]
    with pytest.warns(RuntimeWarning, match="Degrees of freedom <= 0"):
        t = np.adopt(torch.tensor(values))
        few_of_tensors = [np.var(t[3:], ddof=2), np.std(t[3:] * 0, ddof=3)]
    graph = cas.Function("f", [symbol], [cas.veccat(*[to_casadi(r, flat=True) for r in few])])
    for got in (graph(values).full().ravel(), [np.get_value(r) for r in few], [float(r) for r in few_of_tensors]):
        assert got == pytest.approx([onp.inf, onp.nan], nan_ok=True)


def test_round():
    x = asb.Opti().variable(init_guess=2.345)
    assert np.get_value(round(x, 1)) == pytest.approx(2.3)
    assert np.get_value(round(x)) == pytest.approx(2)


def test_array_copies_tensors():
    torch = pytest.importorskip("torch")
    x = np.adopt(torch.tensor([1.0, 2, 3]))
    y = np.array(x)
    y[0] = 5
    assert x[0] == 1
    assert np.array(torch.tensor([1, 2]), dtype=float).is_floating_point()


def test_deg2rad_and_rad2deg_keep_other_types():
    """They are NumPy's functions, which keep a masked array or a column of pandas."""
    masked = np.ma.array([1, 999], mask=[False, True])
    assert np.rad2deg(np.deg2rad(masked)).mean() == pytest.approx(1)


def test_all_names_of_numpy_are_available():
    """Also those that are loaded when they are used, and the integrators of SciPy, which `np` has always had."""
    import numpy as onp

    for name in [*onp.__all__, "odeint", "simpson"]:
        assert hasattr(np, name), name
    assert "testing" in dir(np)
    assert not hasattr(np, "not_a_function")
    assert np.spacing(1.0) == onp.spacing(1.0)  # Not the module of `cosspace()`
    assert not {"Any", "Callable", "Literal", "overload", "types"} & set(dir(np))  # What our modules import

    names = {}
    exec("from aerosandbox.numpy import *", names)
    public = {name for name in onp.__all__ if not name.startswith("_")}
    assert names.keys() >= public | {"odeint", "simpson", "softmax"}
    assert names["interp"] is np.interp


def test_import_does_not_load_slow_packages():
    """These take much longer to load than AeroSandbox itself, so they are loaded where they are used."""
    code = "import aerosandbox, sys; print(*sys.modules)"
    modules = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    slow = {"matplotlib", "pandas", "neuralfoil", "numpy.f2py", "numpy.testing"}
    slow |= {"scipy.integrate", "scipy.interpolate", "scipy.optimize", "scipy.special"}
    slow |= {"scipy", "dill"}
    assert slow.isdisjoint(modules)


SCIPY_SPECIAL = {
    "erf": lambda special, x: special.erf(x),
    "expit": lambda special, x: special.expit(20 * x - 10),
    "log_expit": lambda special, x: special.log_expit(20 * x - 10),
    "logit": lambda special, x: special.logit(x),
    "xlogy": lambda special, x: special.xlogy(x, 2 * x),
    "exp2": lambda special, x: special.exp2(x),
}


@pytest.mark.parametrize("name", SCIPY_SPECIAL)
def test_scipy_special(name):
    """The ufuncs of `scipy.special` that CasADi has, or that are written with its steps, with exact derivatives."""
    from scipy import special

    function = SCIPY_SPECIAL[name]
    value = _make_input(V, seed=0)
    symbol, x = _make_unknown(value)
    result = to_casadi(function(special, x))
    y, jacobian = cas.Function("f", [symbol], [result, cas.jacobian(result, symbol)])(value)
    assert y.full()[:, 0] == pytest.approx(function(special, value), rel=1e-12)
    expected = _finite_differences(lambda v: function(special, v), [value], 0)
    assert jacobian.full() == pytest.approx(expected, rel=1e-5, abs=1e-5)


def test_scipy_special_far_out():
    """Without overflow, and with `xlogy(0, 0) == 0`, as in SciPy."""
    from scipy import special

    value = onp.array([-800.0, 0.0, 800.0])
    symbol, x = _make_unknown(value)
    results = [special.expit(x), special.log_expit(x), special.xlogy(x * 0, x)]
    results = [to_casadi(r) for r in results]
    f = cas.Function("f", [symbol], [*results, *[cas.diag(cas.jacobian(r, symbol)) for r in results]])
    expit, log_expit, xlogy, *slopes = [r.full()[:, 0] for r in f(value)]
    assert expit == pytest.approx(special.expit(value)) and xlogy == pytest.approx([0, 0, 0])
    assert log_expit == pytest.approx(special.log_expit(value))
    assert slopes[0] == pytest.approx([0, 0.25, 0]) and slopes[1] == pytest.approx([1, 0.5, 0])


@pytest.mark.parametrize(
    "function",
    [
        lambda x: np.linalg.eigvalsh(x @ x.T),
        lambda x: np.linalg.svd(x, compute_uv=False),
        lambda x: np.linalg.qr(x),
        lambda x: np.linalg.matrix_rank(x),
        lambda x: np.linalg.matrix_norm(x, ord=2),
        lambda x: np.linalg.vector_norm(x, ord=2) + np.linalg.matrix_norm(x, ord="nuc"),
    ],
)
def test_functions_without_formulas_raise_when_recorded(function):
    """At once, with the reason, and not only when the problem is solved."""
    _, x = _make_unknown(_make_input(SQ, seed=0))
    with pytest.raises(NotImplementedError, match="CasADi does not have|whole number"):
        function(x)


def test_errors_name_the_module_of_the_function():
    from scipy import special

    _, x = _make_unknown(_make_input(SQ, seed=0))
    with pytest.raises(NotImplementedError, match=r"`np\.linalg\.cond\(\)` does not work"):
        to_casadi(np.linalg.cond(x))
    with pytest.raises(NotImplementedError, match=r"`scipy\.special\.gammaln\(\)` does not work"):
        to_casadi(special.gammaln(x))
    # Not as `1 - erf(x)`, which loses its digits past x = 4
    with pytest.raises(NotImplementedError, match=r"`scipy\.special\.erfc\(\)` does not work"):
        to_casadi(special.erfc(x))


def test_array_api_attributes():
    x = asb.Opti().variable(init_guess=onp.ones(3))
    assert np.__array_api_version__ == "2023.12"
    assert x.__array_namespace__(api_version="2023.12") is np
    assert x.device == "cpu" and x.to_device("cpu") is x
    y = np.astype(x > 0.5, np.float64) + np.astype(x, np.float32, copy=False)
    symbols = cas.symvar(to_casadi(x))
    assert cas.Function("f", symbols, [to_casadi(y)])([0, 1, 2]).full()[:, 0] == pytest.approx([0, 2, 3])
