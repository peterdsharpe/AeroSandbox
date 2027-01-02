"""What `test_matches_numpy.py` does not cover, which compares these functions with NumPy."""

import warnings
from typing import Any

import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import numpy as onp
import pytest


@pytest.mark.parametrize("to_array", [np.array, cas.DM])
def test_second_derivative_of_a_parabola(to_array):
    """It is exact on uneven grids. (NumPy cannot do this: its derivative of a derivative is not.)"""
    x = np.array([0.0, 1.0, 1.5, 4.0, 4.1])
    second_derivative = onp.array(np.gradient(to_array(3 * x**2 - x), x, n=2))
    assert second_derivative.reshape(-1) == pytest.approx(6)
    # With `edge_order=2`, the ends are of second order, so exact for a cubic: they were those of the next points
    ends = onp.array(np.gradient(to_array(x**3), x, n=2, edge_order=2)).reshape(-1)[[0, -1]]
    assert ends == pytest.approx(6 * x[[0, -1]], abs=1e-12)

    y = x[:4]
    f = to_array(3 * x[:, None] ** 2 + 5 * y[None, :] ** 2)
    along_x, along_y = np.gradient(f, x, y, n=2)
    assert along_x.shape == along_y.shape == (5, 4)
    assert onp.array(along_x) == pytest.approx(6)
    assert onp.array(along_y) == pytest.approx(10)


@pytest.mark.parametrize("to_array", [np.array, cas.DM])
def test_differences_of_angles(to_array):
    """With a period of 360, the step from 350 to 10 degrees is 20 degrees, not -340."""
    angle = to_array([330, 350, 10, 0, 350])
    difference = onp.array(np.diff(angle, period=360))
    assert difference.reshape(-1) == pytest.approx([20, 20, -10, -10])
    gradient = onp.array(np.gradient(angle, 2, period=360))
    assert gradient.reshape(-1) == pytest.approx([10, 10, 2.5, -5, -5])
    # NumPy's fourth argument is `prepend`, and AeroSandbox 4's was `period`: by name only, so neither is taken for the other
    assert np.diff([1.0, 4.0], 1, -1, prepend=0).tolist() == [1, 3]
    with pytest.raises(TypeError, match="by name"):
        np.diff(angle, 1, -1, 360)


def test_gradient_two_points():
    for x in ([0.0, 2.0], cas.DM([0.0, 2.0])):
        assert np.gradient(cas.DM([1.0, 5.0]), x) == pytest.approx(2)
        with pytest.raises(ValueError, match="at least 3 points"):
            np.gradient(cas.DM([1.0, 5.0]), x, n=2)


@pytest.mark.filterwarnings(r"ignore:`np.trapz\(\)` is deprecated:DeprecationWarning")
def test_trapz():
    """`trapz(y)` gives the integral of each interval, but `trapz(y, x)` the total, as in NumPy."""
    y = np.array([1.0, 2.0, 4.0])
    x = np.array([0.0, 1.0, 3.0])
    assert np.trapz(y) == pytest.approx([1.5, 3])
    assert np.trapz(y, modify_endpoints=True) == pytest.approx([2, 5])
    assert np.trapz(y, x) == pytest.approx(7.5)
    assert np.trapz(y, x=x) == pytest.approx(7.5)
    assert np.trapz(y, dx=2) == pytest.approx(9)
    with pytest.raises(TypeError, match="modify_endpoints"):  # By position in AeroSandbox 4, where NumPy has `x`
        np.trapz(y, True)
    assert float(np.trapz(cas.DM(y), x)) == pytest.approx(7.5)


def test_jacobian_by_forward_mode():
    """
    For numbers, `jacobian_of()` runs the function once, on arrays that carry their derivatives (`_dual.py`). Its rules for
    NumPy's functions give the derivatives of CasADi, and those of central differences.
    """
    from aerosandbox.numpy._dispatch import jacobian_of

    rng = onp.random.default_rng(0)
    A, B = rng.uniform(0.5, 1.5, (3, 4)), rng.uniform(0.5, 1.5, 4)
    M = rng.uniform(0.5, 1.5, (4, 4)) + 4 * onp.eye(4)

    def f(x):
        y = np.array(x * 2)
        y[0, 1:3] = x[1, :2] ** 2  # In a copy
        parts = [
            np.sin(x) * np.exp(x) / (1 + x**2) - np.arctan2(x, 2.0) + np.hypot(x, 1.0),
            np.maximum(x, 1.0) + np.log(x) ** 2 + np.sqrt(x) + np.tanh(x) + np.abs(-x) + x**x,
            np.sum(x, axis=0), np.max(x, axis=1), np.min(x, keepdims=True), np.prod(x, axis=1),
            np.cumsum(x, axis=1), np.mean(x, axis=-1), np.cumprod(x, axis=0), x.T, y,
            np.stack([x, A], axis=1), np.moveaxis(x[None], 0, -1), np.tile(x, 2), np.tril(x),
            np.hstack([x[:, 0], [1.0]]), x[[0, 2], :][:, [1, 3]], x[0, [1, 2]], x[1:, ::2], np.flip(x, 0),
            np.diff(np.ravel(x)), x @ B, B @ x.T, x.T @ x, np.linalg.solve(M + x[0, 0], B * x[1, 1]),
            np.linalg.inv(M * x[2, 2]), np.linalg.det(M + x[0, 1]), np.linalg.norm(x), np.cross(x[:, :3], A[:, :3]),
            np.where(x > 1, x**2, 3.0), np.clip(x, 0.8, 1.2), np.interp(x, [0.5, 1.0, 1.5], [1.0, 2.0, 5.0]),
            np.sort(x, axis=0), np.array([[x[0, 0], 1.0], [x[1, 1], x[2, 3]]]), np.dot(x[0], B), np.einsum("ij,j->i", x, B),
            np.sinc(x), onp.maximum.accumulate(x, axis=1), onp.minimum.accumulate(x), onp.multiply.reduce(x, axis=(0, 1)),
        ]  # fmt: skip
        return np.concatenate([np.ravel(part) for part in parts])

    x = A.copy()
    jacobian = jacobian_of(f, x)
    assert jacobian.shape == onp.shape(f(x)) + x.shape
    assert jacobian == pytest.approx(
        jacobian_of(f, x, like=asb.Opti().variable(x)), rel=1e-12, abs=1e-12
    )
    step = 1e-6
    for i in onp.ndindex(x.shape):
        change = step * (
            onp.arange(x.size).reshape(x.shape) == onp.ravel_multi_index(i, x.shape)
        )
        difference = (f(x + change) - f(x - change)) / (2 * step)
        assert jacobian[(...,) + i] == pytest.approx(difference, rel=1e-6, abs=1e-6)


def test_a_part_taken_before_a_write_raises_in_forward_mode():
    """
    As for unknowns, numbers with derivatives (as a function of `added_velocity` gets them in the stability derivatives)
    raise where a part taken before a write into its array, `x[i] = ...` or `x += ...`, is used: NumPy would change it.
    """
    from aerosandbox.numpy._dispatch import jacobian_of
    from aerosandbox.numpy._unsolved import StalePartError

    def fill(x, keep):
        field = np.stack([x, 2 * x])
        kept, other, same = field[0], field[1, :1], field
        field[0, 1] = 5 * x[2]
        field += 1
        parts = [kept] if keep == "row" else [other] if keep == "other" else [field[0], field[1], same[0]]
        return np.concatenate(parts)

    for keep in ("row", "other"):
        with pytest.raises(StalePartError, match="taken before a write"):
            jacobian_of(lambda x: fill(x, keep), onp.ones(3))
    row = onp.eye(3) * [1, 0, 1] + [[0, 0, 0], [0, 0, 5], [0, 0, 0]]
    expected = onp.concatenate([row, 2 * onp.eye(3), row])  # (`same` is the array before `+=`, after the write)
    assert jacobian_of(lambda x: fill(x, "after"), onp.ones(3)) == pytest.approx(expected)


@pytest.mark.parametrize("library", ["numbers", "Opti", "torch", "torch.vmap", "jax"])
def test_jacobian_with_aux(library):
    """With `has_aux`, one run of the function gives the derivatives and its other results, as values; strings stay."""
    from aerosandbox.numpy._dispatch import jacobian_of

    runs = []

    def f(x):
        runs.append(1)
        y = np.stack([x[0] * x[1], np.sin(x[1])])
        return y, {"y": y, "x": [x, 2.0], "name": "f"}

    x, like = onp.array([2.0, 3.0]), None
    if library == "Opti":
        like = asb.Opti().variable(onp.zeros(2))
    elif library == "jax":
        x = pytest.importorskip("jax").numpy.asarray(x)
    elif library != "numbers":
        x = pytest.importorskip("torch").tensor(x)

    def get(x):
        jacobian, aux = jacobian_of(f, x, like=like, has_aux=True)
        assert aux["x"][1] == 2.0 and aux["name"] == "f"
        return jacobian, aux["y"]

    if library == "torch.vmap":
        jacobian, y = [i[0] for i in pytest.importorskip("torch").vmap(get)(x[None])]
    else:
        jacobian, y = get(x)
    assert np.get_value(jacobian).ravel() == pytest.approx([3, 2, 0, onp.cos(3)])
    assert np.get_value(y) == pytest.approx([6, onp.sin(3)])
    assert len(runs) == (2 if library == "torch" else 1)  # PyTorch's own forward mode: once for each input


def test_forward_mode_keeps_single_precision():
    """A product of single-precision arrays keeps the precision of its derivatives, too."""
    from aerosandbox.numpy._dual import Dual

    a = onp.ones((2, 2), dtype=onp.float32)
    x = Dual(a, a[None])
    products: list[Any] = [
        x @ a,
        a @ x,
        x @ x,
        x[0] @ a,
        a @ x[0],
    ]  # (NumPy's types say `a @ x` is an array)
    assert [p.tangent.dtype for p in products] == [onp.float32] * 5


def test_forward_mode_zero_changes_stay_zero_where_slopes_are_infinite():
    """At 0, `sqrt()` and the others have infinite slopes, but a zero change of their input gives none, as in CasADi."""
    from aerosandbox.numpy import _dual

    cases = {
        "sqrt(x^2)": lambda x: np.sqrt(x**2),
        "arctan2(0, 0) + x": lambda x: np.arctan2(0 * x, 0 * x) + x,
        "0^0.5 + x": lambda x: (0 * x) ** 0.5 + x,
        "1 / (1 + exp(800 + 0 x)) + x": lambda x: 1 / (1 + np.exp(800 + 0 * x)) + x,  # The slope of exp overflows
    }
    x = _dual.make(0.0, onp.eye(1)[0])
    symbol = cas.MX.sym("x")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # No NumPy warnings from the infinite slopes
        warnings.filterwarnings("ignore", "overflow encountered in exp")  # That of the value, as in NumPy itself
        for name, f in cases.items():
            expected = cas.Function("f", [symbol], [cas.jacobian(f(symbol), symbol)])(0)
            assert _dual.tangent_of(f(x), 1).ravel() == pytest.approx(onp.ravel(expected)), name


def test_gradient_of_a_function():
    """A limit on a slope, and slopes by numbers, with another variable in the function, and of a slope."""
    assert np.gradient_of(lambda x: x**4, 2.0) == pytest.approx(32)
    assert np.gradient_of(lambda x: 3.0, [1.0, 2.0]) == pytest.approx([0, 0])

    opti = asb.Opti()
    x = opti.variable(init_guess=[3.0, 1.0, 2.0])
    a = opti.variable(init_guess=1.0)
    slopes = np.gradient_of(lambda x: a * np.sum(x[:2] ** 3), x)
    second = np.gradient_of(
        lambda a: np.gradient_of(lambda x: a**2 * np.sum(x**3), x)[0], a
    )
    opti.subject_to([slopes[:2] == [12, 24], a == 2, x[2] == 5, x >= 0])
    sol = opti.solve(verbose=False)
    assert sol(x) == pytest.approx([2**0.5, 2, 5])
    assert sol(slopes) == pytest.approx([12, 24, 0])
    assert sol(second) == pytest.approx(2 * 2 * 3 * 2)
    with pytest.raises(ValueError, match="take the sum"):
        np.gradient_of(lambda x: x**2, x)


def test_gradient_with_symbols_of_casadi():
    """Slopes of functions with the user's symbols of CasADi in them, and in `x`: those symbols alone stay free."""
    x, m = cas.MX.sym("x"), cas.MX.sym("m", 2, 3)
    slope = cas.MX(np.gradient_of(lambda a: a**2 * x, 3.0 + x))
    f = cas.Function("f", [x], [slope, cas.jacobian(slope, x)])
    assert [float(y) for y in f(2.0)] == pytest.approx([2 * 5 * 2, 2 * 2 + 2 * 5])
    values = onp.arange(6.0).reshape(2, 3)
    slopes = np.gradient_of(lambda a: np.sum(a**2 * m), values + 0 * m)
    assert cas.Function("f", [m], [cas.MX(slopes)])(values).full() == pytest.approx(2 * values**2)
