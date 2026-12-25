"""Compares aerosandbox.numpy with NumPy, over many functions, shapes, axes, and backends.

To add a function, add a line to `CASES` (if NumPy has it, too) or to `AEROSANDBOX_CASES`
(if it only exists in AeroSandbox). Each line has a name, a function of the module to use
and its inputs, and the shapes of the inputs to try. For each of these, the test checks:

- that aerosandbox.numpy gives the same result (value and shape) as NumPy for NumPy inputs;
- that it gives the same result if any one or all of the inputs are unknowns of an optimization; and
- that the first derivatives from CasADi match finite differences of the NumPy result.

A second test does the same with tensors of PyTorch.
"""

import subprocess
import sys

import casadi as cas
import numpy as onp
import pytest

import aerosandbox.numpy as np
from aerosandbox.numpy._unsolved import Unsolved
from aerosandbox.optimization._casadi_engine import from_casadi, to_casadi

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
        ]
    ],
    ("round", lambda np, x: np.round(x, 1), ONE),
    ("clip", lambda np, x: np.clip(x, 0.4, 0.6), ONE),
    ("clip, no lower limit", lambda np, x: np.clip(x, None, 0.6), ONE),
    ("where", lambda np, x: np.where(x > 0.5, x**2, -x), ONE),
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
        for name in ["add", "multiply", "hypot", "maximum", "minimum"]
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
        for ord in (None, 1, 3, onp.inf)
        for axis in (0, 1, -1)
    ],
    ("norm", lambda np, x: np.linalg.norm(x), ARRAYS),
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
    ("reshape", lambda np, x: np.reshape(x, (2, -1)), [(V,), (M,)]),
    ("reshape, order=F", lambda np, x: np.reshape(x, (2, -1), order="F"), [(V,), (M,)]),
    ("transpose", lambda np, x: np.transpose(x), [(M,), (SQ,)]),
    ("tile", lambda np, x: np.tile(x, 2), ARRAYS),
    ("tile 2D", lambda np, x: np.tile(x, (2, 3)), [(M,), (SQ,)]),
    ("diag", lambda np, x: np.diag(x), [(V,), (SQ,)]),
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
        [(S, V), (V, V), (M, V), (V3, M), (SQ, M), (SQ, SQ)],
    ),
    ("outer", lambda np, x, y: np.outer(x, y), [(V, V), (V, V3)]),
    ("cross", lambda np, x, y: np.cross(x, y), [(SQ, SQ), ((4, 3), (4, 3))]),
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
    ("inv", lambda np, A: np.linalg.inv(A + 2 * onp.eye(3)), [(SQ,)]),
    ("pinv", lambda np, A: np.linalg.pinv(A), [((4, 2),)]),
    ("det", lambda np, A: np.linalg.det(A), [(SQ,), ((2, 2),)]),
]

### Functions that only AeroSandbox has. The reference is its own result for NumPy inputs.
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
            "sigmoid",
            "swish",
        ]
    ],
    ("arctan2d", lambda np, x, y: np.arctan2d(x, y), [(S, S), (V, V)]),
    ("centered_mod", lambda np, x: np.centered_mod(9 * x, 0.7), ONE),
    ("centered_mod, negative", lambda np, x: np.centered_mod(9 * x, -0.7), ONE),
    *[
        (name, lambda np, x, y, name=name: getattr(np, name)(x, y), PAIRS[:7])
        for name in ["softmax", "softmin", "softmax_scalefree", "softmin_scalefree"]
    ],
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
                y, onp.arange(len(X)) + dx, method=method
            ),
            [(V, V)],
        )
        for method in [
            "forward_euler",
            "backward_euler",
            "trapezoidal",
            "forward_simpson",
            "backward_simpson",
            "cubic",
        ]
    ],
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
            onp.asarray(result, dtype=float).ravel(order="F")
            for result in _as_list(function(*inputs))
        ]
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


ALL_CASES = [
    pytest.param(module, function, shapes, id=f"{name}-{shapes}")
    for module, cases in ((onp, CASES), (np, AEROSANDBOX_CASES))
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
        args = list(inputs)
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
        evaluate = cas.Function(
            "f", symbols, [vector, *[cas.jacobian(vector, s) for s in symbols]]
        )
        value, *jacobians = evaluate.call(
            [cas.DM(inputs[i].ravel(order="F")) for i in selection]
        )
        assert value.full()[:, 0] == pytest.approx(
            _evaluate(reference_function, inputs), rel=1e-9, abs=1e-9
        )
        for i, jacobian in zip(selection, jacobians):
            assert jacobian.full() == pytest.approx(
                _finite_differences(reference_function, inputs, i), rel=1e-5, abs=1e-5
            )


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
    gradients = torch.autograd.grad(total, tensors, materialize_grads=True)
    weights = onp.concatenate([w.ravel(order="F") for w in weights])
    for i, gradient in enumerate(gradients):
        expected = weights @ _finite_differences(reference_function, inputs, i)
        assert np.get_value(gradient).ravel(order="F") == pytest.approx(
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
    value = cas.Function("f", [symbol], [result])(matrix.ravel(order="F"))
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
