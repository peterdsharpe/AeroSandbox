"""Compares aerosandbox.numpy with NumPy, over many functions, shapes, axes, and backends.

To add a function, add a line to `CASES` (if NumPy has it, too) or to `AEROSANDBOX_CASES`
(if it only exists in AeroSandbox; then, add its definition to `Definitions`, too). Each line has
a name, a function of the module to use and its inputs, and the shapes of the inputs to try.
For each of these, the test checks:

- that aerosandbox.numpy gives the same result (value and shape) as NumPy for NumPy inputs;
- that it gives the same result if any one or all of the inputs are CasADi types; and
- that the first derivatives from CasADi match finite differences of the NumPy result.

CasADi arrays always have two dimensions, so there, an array of shape (N,) is N x 1.
"""

import subprocess
import sys
import warnings

import casadi as cas
import numpy as onp
import pytest
import scipy

import aerosandbox.numpy as np
from aerosandbox._version5 import AeroSandboxFutureWarning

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
    ("arctan2", lambda np, x, y: np.arctan2(x, y - 0.5), [(S, S), (V, V), (M, M)]),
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
        (
            f"norm of all, ord={ord}",
            lambda np, x, ord=ord: np.linalg.norm(x, ord=ord),
            shapes,
        )
        for ord, shapes in {
            1: ARRAYS,  # For a matrix, the largest sum of a column
            onp.inf: ARRAYS,  # For a matrix, the largest sum of a row
            "fro": [(M,), (SQ,)],
            2: [(V,)],
            3: [(V,)],
        }.items()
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
        "inv",
        lambda np, A: np.linalg.inv(A + 2 * onp.eye(A.shape[0])),
        [(SQ,), ((1, 1),)],
    ),
    ("pinv", lambda np, A: np.linalg.pinv(A), [((4, 2),), ((2, 4),), ((1, 1),)]),
    ("det", lambda np, A: np.linalg.det(A), [(SQ,), ((2, 2),)]),
    # What CasADi's own types silently do in another way (see `_casadi_repairs.py`)
    ("mask", lambda np, x: x[X > 1], [(V,), ((4, 2),)]),
    ("mask as a list", lambda np, x: x[[False, True, True, False]], [(V,)]),
    ("mask and index", lambda np, x: x[X > 1, 1], [((4, 2),)]),
    ("mask of the elements of a matrix", lambda np, x: x[MASK], [(M,)]),
    ("assignment to a mask", _set_elements_of_mask, [(V,), ((4, 2),)]),
    ("(x + y) - x", lambda np, x, y: np.sum((x + y) - x), [(V, S), (M, S)]),
    ("(y - x) + x", lambda np, x, y: np.sum((y - x) + x), [(V, S), (M, S)]),
    ("subtract", lambda np, x, y: np.sum(np.subtract(x + y, x)), [(V, S)]),
    ("cumsum, diag", lambda np, x: np.cumsum(np.diag(x), axis=0), [(V,)]),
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
    def softplus(x, beta=1):
        return onp.log(1 + onp.exp(beta * x)) / beta

    @staticmethod
    def swish(x, beta=1):
        return x / (1 + onp.exp(-beta * x))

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


DEFINITIONS = Definitions()

### Functions that only AeroSandbox has. The references are in `Definitions`.
AEROSANDBOX_CASES = [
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
    ("softplus, beta=3", lambda np, x: np.softplus(x, beta=3), ONE),
    ("swish, beta=3", lambda np, x: np.swish(x, beta=3), ONE),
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


def _as_2D(array) -> onp.ndarray:
    array = onp.asarray(array, dtype=float)
    return array.reshape(-1, 1) if array.ndim < 2 else array


def _evaluate(function, inputs) -> onp.ndarray:
    """All results of the function as one long vector."""
    return onp.concatenate(
        [_as_2D(result).ravel(order="F") for result in _as_list(function(*inputs))]
    )


def _finite_differences(function, inputs, i: int, step: float = 1e-6) -> onp.ndarray:
    """The Jacobian of all results with respect to input number `i`."""
    columns = []
    for j in range(inputs[i].size):
        sides = []
        for sign in (1, -1):
            flat = inputs[i].ravel(order="F").copy()
            flat[j] += sign * step
            moved = list(inputs)
            moved[i] = flat.reshape(inputs[i].shape, order="F")
            sides.append(_evaluate(function, moved))
        columns.append((sides[0] - sides[1]) / (2 * step))
    return onp.stack(columns, axis=1)


@pytest.mark.parametrize(
    "module, function, shapes",
    [
        pytest.param(module, function, shapes, id=f"{name}-{shapes}")
        for module, cases in ((onp, CASES), (DEFINITIONS, AEROSANDBOX_CASES))
        for name, function, all_shapes in cases
        for shapes in all_shapes
    ],
)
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

    ### AeroSandbox on CasADi inputs, where one or all of the inputs are symbolic
    selections = {(i,) for i in range(len(inputs))} | {tuple(range(len(inputs)))}
    for selection in sorted(selections):
        symbols = [cas.MX.sym(f"x{i}", *_as_2D(inputs[i]).shape) for i in selection]
        args = list(inputs)
        for i, symbol in zip(selection, symbols):
            args[i] = symbol
        results = _as_list(function(np, *args))
        assert len(results) == len(references)
        for result, reference in zip(results, references):
            assert isinstance(result, cas.MX)
            assert result.shape == _as_2D(reference).shape

        vector = cas.veccat(*results)
        evaluate = cas.Function(
            "f", symbols, [vector, *[cas.jacobian(vector, s) for s in symbols]]
        )
        value, *jacobians = evaluate.call(
            [cas.DM(_as_2D(inputs[i])) for i in selection]
        )
        assert value.full()[:, 0] == pytest.approx(
            _evaluate(reference_function, inputs), rel=1e-9, abs=1e-9
        )
        for i, jacobian in zip(selection, jacobians):
            assert jacobian.full() == pytest.approx(
                _finite_differences(reference_function, inputs, i), rel=1e-5, abs=1e-5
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
def test_casadi_matrix_with_1D_array(name, shape, matrix_first):
    """Only a square matrix shows the difference: CasADi would read the array as a column."""
    function = MATRIX_AND_ROW_CASES[name]
    matrix = _make_input(shape, seed=0)
    row = _make_input(shape[1:], seed=1)
    symbol = cas.MX.sym("matrix", *shape)

    expected = function(np, *((matrix, row) if matrix_first else (row, matrix)))
    result = function(np, *((symbol, row) if matrix_first else (row, symbol)))
    value = cas.Function("f", [symbol], [result])(matrix)
    assert value.shape == expected.shape
    assert value.full() == pytest.approx(expected)


### Calls with arguments that only work for NumPy inputs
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
    "asarray": lambda np, x: np.asarray(x, order="F"),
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


def test_deg2rad_and_rad2deg_keep_other_types():
    """For all but CasADi types, they are NumPy's functions, which keep a masked array or a column of pandas."""
    masked = np.ma.array([1, 999], mask=[False, True])
    assert np.rad2deg(np.deg2rad(masked)).mean() == pytest.approx(1)


def test_numpy_only_arguments_raise_for_casadi_inputs():
    """These must not be ignored silently."""
    with pytest.raises(TypeError, match="keepdims"):
        np.sum(cas.MX.sym("x", 3, 4), axis=1, keepdims=True)


@pytest.mark.parametrize("make", [onp.array, cas.DM], ids=["numpy", "casadi"])
def test_names_of_arguments_in_version_5(make):
    """AeroSandbox 5.0 takes those of NumPy, which work here, too. Ours warn, with the same results."""
    x, b = make([[1.0, 2.0], [3.0, 5.0]]), make([1.0, 2.0])
    calls = {  # Ours, and NumPy's
        "sum": (lambda: np.sum(x=x, axis=0), lambda: np.sum(a=x, axis=0)),
        "mean": (lambda: np.mean(x=x), lambda: np.mean(a=x)),
        "prod": (lambda: np.prod(x=x, axis=1), lambda: np.prod(a=x, axis=1)),
        "cumsum": (lambda: np.cumsum(x=x, axis=0), lambda: np.cumsum(a=x, axis=0)),
        "solve": (lambda: np.linalg.solve(A=x, b=b), lambda: np.linalg.solve(a=x, b=b)),
        "inv": (lambda: np.linalg.inv(A=x), lambda: np.linalg.inv(a=x)),
        "reshape": (
            lambda: np.reshape(x, newshape=(1, 4)),
            lambda: np.reshape(x, shape=(1, 4)),
        ),
        "where": (
            lambda: np.where(condition=x > 2, value_if_true=x, value_if_false=0),
            lambda: np.where(x > 2, x, 0),
        ),
    }
    for name, (ours, numpys) in calls.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error", AeroSandboxFutureWarning)
            expected = numpys()
        with pytest.warns(
            AeroSandboxFutureWarning, match=rf"np\.(linalg\.)?{name}\(.*AeroSandbox 5\.0"
        ):
            result = ours()
        assert type(result) is type(expected), name
        assert onp.array_equal(onp.array(result), onp.array(expected)), name


def test_all_names_of_numpy_are_available():
    """Also those that are loaded when they are used, and the integrators of SciPy, which `np` has always had."""
    import numpy as onp

    for name in [*onp.__all__, "odeint", "simpson"]:
        assert hasattr(np, name), name
    assert "testing" in dir(np)
    assert not hasattr(np, "not_a_function")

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
    assert slow.isdisjoint(modules)


def test_modules_that_are_gone_in_version_5_warn_on_import():
    """Only where users import them: AeroSandbox itself imports none."""
    code = """
import importlib, importlib.util, warnings
warnings.filterwarnings("error", ".*AeroSandbox 5.0")
import aerosandbox, aerosandbox.numpy as np
from aerosandbox._version5 import AeroSandboxFutureWarning

modules = [
    *[f"aerosandbox.numpy.{name}" for name in ["determine_type", "logicals", "conditionals", "arithmetic_monadic"]],
    "aerosandbox.aerodynamics.aero_3D.linear_potential_flow",
    "aerosandbox.visualization.carpet_plot_utils",
    "aerosandbox.dynamics.utilities.lti_systems",
    "aerosandbox.geometry.airfoil.default_airfoil_aerodynamics",
]
if importlib.util.find_spec("sympy") and importlib.util.find_spec("IPython"):
    modules.append("aerosandbox.tools.sympy_interactive")
assert aerosandbox.AeroSandboxFutureWarning is AeroSandboxFutureWarning
for name in modules:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        importlib.import_module(name)
    # At the line that imports it, here
    assert [(w.category, name in str(w.message), w.filename) for w in caught] == [(AeroSandboxFutureWarning, True, "<string>")], (
        name,
        caught,
    )

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    assert np.linalg_top_level.dot is np.dot
    from aerosandbox.numpy import arithmetic_dyadic
    assert arithmetic_dyadic.mod is np.mod
assert [w.category for w in caught] == [AeroSandboxFutureWarning] * 2, caught
"""
    subprocess.run([sys.executable, "-c", code], check=True)
