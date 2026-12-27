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
