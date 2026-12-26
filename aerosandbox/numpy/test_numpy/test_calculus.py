"""What `test_matches_numpy.py` does not cover, which compares these functions with NumPy."""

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


def test_gradient_two_points():
    for x in ([0.0, 2.0], cas.DM([0.0, 2.0])):
        assert np.gradient(cas.DM([1.0, 5.0]), x) == pytest.approx(2)
        with pytest.raises(ValueError, match="at least 3 points"):
            np.gradient(cas.DM([1.0, 5.0]), x, n=2)


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")
def test_trapz():
    """`trapz(y)` gives the integral of each interval, but `trapz(y, x)` the total, as in NumPy."""
    y = np.array([1.0, 2.0, 4.0])
    x = np.array([0.0, 1.0, 3.0])
    assert np.trapz(y) == pytest.approx([1.5, 3])
    assert np.trapz(y, modify_endpoints=True) == pytest.approx([2, 5])
    assert np.trapz(y, x) == pytest.approx(7.5)
    assert np.trapz(y, x=x) == pytest.approx(7.5)
    assert np.trapz(y, dx=2) == pytest.approx(9)
    assert float(np.trapz(cas.DM(y), x)) == pytest.approx(7.5)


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
