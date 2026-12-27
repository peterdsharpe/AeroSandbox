"""Tests numbers with derivatives (`aerosandbox.numpy._dual`) against NumPy's values and against CasADi's derivatives."""

import numpy as onp
import pytest

from aerosandbox.numpy import _dual


def test_norm():
    """The 2-norm of vectors and the Frobenius norm have derivatives; other norms raise `NoValue`."""
    x = _dual.make(onp.array([3.0, -4.0]), onp.eye(2))
    norm = onp.linalg.norm(x)
    assert norm.value == 5
    assert norm.tangent == pytest.approx([0.6, -0.8])
    assert onp.linalg.norm(x, ord=2, axis=0).value == 5
    matrix = _dual.make(onp.array([[3.0, 0], [-4.0, 1]]), onp.ones((1, 2, 2)))
    assert onp.linalg.norm(matrix, ord=2, axis=0).value == pytest.approx([5, 1])
    for ord in (1, onp.inf, -1, "fro", "nuc"):
        with pytest.raises(_dual.NoValue):
            onp.linalg.norm(x, ord=ord, axis=0)
    with pytest.raises(_dual.NoValue):
        onp.linalg.norm(matrix, ord=2)  # The largest singular value


def test_zero_tangents_stay_zero_where_slopes_are_infinite():
    """At 0, `sqrt()` and the others have infinite slopes, but a zero change of their input gives none, as in CasADi."""
    import casadi as cas

    import aerosandbox.numpy as np

    cases = {
        "sqrt(x^2)": lambda x: np.sqrt(x**2),
        "norm([0, 0]) + x": lambda x: np.linalg.norm(np.stack([0 * x, 0 * x])) + x,
        "arctan2(0, 0) + x": lambda x: np.arctan2(0 * x, 0 * x) + x,
        "0^0.5 + x": lambda x: (0 * x) ** 0.5 + x,
        "1 / (1 + exp(800 + 0 x)) + x": lambda x: 1 / (1 + np.exp(800 + 0 * x)) + x,  # The slope of exp overflows
    }
    x = _dual.make(0.0, onp.eye(1)[0])
    symbol = cas.MX.sym("x")
    for name, f in cases.items():
        expected = cas.Function("f", [symbol], [cas.jacobian(f(symbol), symbol)])(0)
        assert _dual.tangent_of(f(x), 1).ravel() == pytest.approx(
            onp.ravel(expected)
        ), name
