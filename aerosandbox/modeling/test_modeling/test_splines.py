from typing import TypedDict

import aerosandbox.numpy as np
import casadi as cas
import pytest

from aerosandbox.modeling.splines import (
    cosine_hermite_patch,
    cubic_hermite_patch,
    linear_hermite_patch,
)
from aerosandbox.modeling.splines.bezier import quadratic_bezier_patch_from_tangents


class Ends(TypedDict):
    x_a: float
    x_b: float


class Tangents(TypedDict):
    f_a: float
    f_b: float
    dfdx_a: float
    dfdx_b: float


ENDS = Ends(x_a=1, x_b=4)


def test_quadratic_bezier_patch():
    """
    The tangents at the ends (1, 2) and (4, 3) meet in the point (1.8, 3.6), by hand:
    2 + 2 * (x - 1) == 3 - 3 / 11 * (x - 4). The middle of the curve is the average of the points,
    with weights 1/4, 1/2, 1/4.
    """
    dydx_a, dydx_b = 2, (3 - 3.6) / (4 - 1.8)
    t = np.array([0, 0.5, 1, 1e-6, 1 - 1e-6])
    x, y = quadratic_bezier_patch_from_tangents(
        t=t, **ENDS, y_a=2, y_b=3, dydx_a=dydx_a, dydx_b=dydx_b
    )
    assert x[:3] == pytest.approx([1, (1 + 2 * 1.8 + 4) / 4, 4])
    assert y[:3] == pytest.approx([2, (2 + 2 * 3.6 + 3) / 4, 3])

    # The slopes at the ends
    assert (y[3] - y[0]) / (x[3] - x[0]) == pytest.approx(dydx_a, rel=1e-5)
    assert (y[4] - y[2]) / (x[4] - x[2]) == pytest.approx(dydx_b, rel=1e-5)

    ### With optimization variables
    slope = cas.MX.sym("slope")
    f = cas.Function(
        "f",
        [slope],
        quadratic_bezier_patch_from_tangents(
            t=t, **ENDS, y_a=2, y_b=3, dydx_a=slope, dydx_b=dydx_b
        ),
    )
    assert f(dydx_a)[0].full()[:, 0] == pytest.approx(x)
    assert f(dydx_a)[1].full()[:, 0] == pytest.approx(y)


def test_quadratic_bezier_patch_parallel_tangents_raises():
    """This used to divide by zero, or to return NaN for arrays."""
    with pytest.raises(ValueError, match="parallel"):
        quadratic_bezier_patch_from_tangents(
            t=0.5, **ENDS, y_a=0, y_b=5, dydx_a=0.5, dydx_b=0.5
        )


def test_linear_hermite_patch():
    x = np.array([1, 2, 4, 5])
    assert linear_hermite_patch(x, **ENDS, f_a=2, f_b=8) == pytest.approx([2, 4, 8, 10])


def test_cubic_hermite_patch():
    """It is the only cubic polynomial with these values and slopes at the ends."""
    polynomial = np.polynomial.Polynomial([1, -2, 3, 0.5])
    slope = polynomial.deriv()
    kwargs = Tangents(
        f_a=polynomial(1), f_b=polynomial(4), dfdx_a=slope(1), dfdx_b=slope(4)
    )
    x = np.array([0, 1, 1.5, 3, 4, 6])
    assert cubic_hermite_patch(x, **ENDS, **kwargs) == pytest.approx(polynomial(x))
    clipped = cubic_hermite_patch(x, **ENDS, **kwargs, extrapolation="clip")
    assert clipped == pytest.approx(polynomial(np.clip(x, 1, 4)))
    with pytest.raises(ValueError, match="'continue', 'clip'"):
        cubic_hermite_patch(x, **ENDS, **kwargs, extrapolation="linear")  # ty: ignore[invalid-argument-type]  # Not an option here, on purpose


def test_cosine_hermite_patch():
    """It goes from one tangent to the other: halfway, it is in the middle between them."""
    kwargs = Tangents(f_a=2, f_b=3, dfdx_a=-1, dfdx_b=5)
    step = 1e-6
    x = np.array([1, 4, 2.5, 1 + step, 4 - step])
    f = cosine_hermite_patch(x, **ENDS, **kwargs)
    assert f[:3] == pytest.approx([2, 3, ((2 - 1.5) + (3 - 5 * 1.5)) / 2])
    assert (f[3] - f[0]) / step == pytest.approx(-1, rel=1e-4)
    assert (f[1] - f[4]) / step == pytest.approx(5, rel=1e-4)

    x = np.array([0, 6])
    linear = cosine_hermite_patch(x, **ENDS, **kwargs, extrapolation="linear")
    assert linear == pytest.approx([2 + 1, 3 + 5 * 2])
    with pytest.raises(ValueError, match="'continue', 'linear'"):
        cosine_hermite_patch(x, **ENDS, **kwargs, extrapolation="clip")  # ty: ignore[invalid-argument-type]  # Not an option here, on purpose
