import casadi as cas
import pytest
from numpy import pi

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_2D.singularities import (
    calculate_induced_velocity_line_singularities,
)


def test_circulation_and_flux():
    """
    Around the panels, the circulation (clockwise) is the sum of the vortex strengths, and the outflow is that of the
    source strengths. For several panels at any angle.
    """
    x_panels, y_panels = np.array([-0.5, 0.3, 0.6]), np.array([-0.2, 0.4, 0.1])
    gamma, sigma = np.array([1.0, 3.0, -1.0]), np.array([2.0, -1.0, 4.0])
    angle = (np.arange(200) + 0.5) * 2 * pi / 200
    x, y = 2 * np.cos(angle), 2 * np.sin(angle)
    u, v = calculate_induced_velocity_line_singularities(
        x_field=x,
        y_field=y,
        x_panels=x_panels,
        y_panels=y_panels,
        gamma=gamma,
        sigma=sigma,
    )
    # The lengths are 1 and 0.3 * 2^0.5
    assert np.mean(u * y - v * x) * 2 * pi == pytest.approx(2 + 0.3 * 2**0.5)
    assert np.mean(u * x + v * y) * 2 * pi == pytest.approx(0.5 + 0.45 * 2**0.5)


@pytest.mark.parametrize("gamma, sigma", [([-1, 2], [0, 0]), ([0, 0], [-1, 2])])
def test_on_the_panel(gamma, sigma):
    """
    On the panel, the velocity is the mean of that on both sides. Across it, the tangential velocity jumps by the
    vortex strength, and the normal velocity by the source strength.
    """
    x, angle = 0.3, np.radians(40)
    on, above, below = [
        np.ravel(
            calculate_induced_velocity_line_singularities(
                x_field=x * np.cos(angle) - y * np.sin(angle),
                y_field=x * np.sin(angle) + y * np.cos(angle),
                x_panels=[0, np.cos(angle)],
                y_panels=[0, np.sin(angle)],
                gamma=gamma,
                sigma=sigma,
            )
        )
        for y in (0, 1e-6, -1e-6)
    ]
    assert on == pytest.approx((above + below) / 2, abs=1e-5)
    jump = above - below
    tangential = jump[0] * np.cos(angle) + jump[1] * np.sin(angle)
    normal = -jump[0] * np.sin(angle) + jump[1] * np.cos(angle)
    assert tangential == pytest.approx(gamma[0] + 0.3 * (gamma[1] - gamma[0]), abs=1e-4)
    assert normal == pytest.approx(sigma[0] + 0.3 * (sigma[1] - sigma[0]), abs=1e-4)


def test_vortex_limit():
    eps = 1e-6
    u, v = calculate_induced_velocity_line_singularities(
        x_field=1,
        y_field=0,
        x_panels=[0, eps],
        y_panels=[0, 0],
        gamma=[1 / eps, 1 / eps],
        sigma=[0, 0],
    )
    assert u == pytest.approx(0, abs=eps**0.5)
    assert v == pytest.approx(-1 / (2 * pi), abs=eps**0.5)


def test_source_limit():
    eps = 1e-6
    u, v = calculate_induced_velocity_line_singularities(
        x_field=1,
        y_field=0,
        x_panels=[0, eps],
        y_panels=[0, 0],
        sigma=[1 / eps, 1 / eps],
        gamma=[0, 0],
    )
    assert u == pytest.approx(1 / (2 * pi), abs=eps**0.5)
    assert v == pytest.approx(0, abs=eps**0.5)


@pytest.mark.parametrize("gamma, sigma", [([-1, 2], [0, 0]), ([0, 0], [-1, 2])])
def test_linearly_varying_strength(gamma, sigma):
    """Compare with the summed influence of many point vortices or sources along the panel."""
    x_field, y_field = 0.3, 0.7
    u, v = calculate_induced_velocity_line_singularities(
        x_field=x_field,
        y_field=y_field,
        x_panels=[0, 1],
        y_panels=[0, 0],
        gamma=gamma,
        sigma=sigma,
    )
    x = (np.arange(10000) + 0.5) / 10000
    dx, dy = x_field - x, y_field
    g = gamma[0] + (gamma[1] - gamma[0]) * x
    s = sigma[0] + (sigma[1] - sigma[0]) * x
    scale = 1 / (2 * pi * (dx**2 + dy**2))
    assert u == pytest.approx(np.mean((s * dx + g * dy) * scale), abs=1e-7)
    assert v == pytest.approx(np.mean((s * dy - g * dx) * scale), abs=1e-7)


def test_strengths_as_variables():
    """
    With symbolic strengths, the coefficients of all panels come from one evaluation with NumPy, and with a symbolic
    geometry, the loop over the panels runs with CasADi. Both must agree with numbers.
    """
    x_panels, y_panels = np.array([1, 0.4, 0, 0.6]), np.array([0, 0.2, 0, -0.1])
    # A grid, which keeps its shape, with points on a panel and on a node
    x_field = np.array([[0.7, 0.2], [0.4, -3], [1, 1]])
    y_field = np.array([[0.1, 0.1], [0.2, 2], [3, -1]])
    gamma, sigma = np.array([1, 3, -2, 0.5]), np.array([0.2, -1, 4, 2])
    expected = calculate_induced_velocity_line_singularities(
        x_field, y_field, x_panels, y_panels, gamma, sigma
    )

    g, s, scale = cas.MX.sym("g", 4), cas.MX.sym("s", 4), cas.MX.sym("scale")
    for geometry_scale in (1, scale):
        velocities = calculate_induced_velocity_line_singularities(
            x_field, y_field, x_panels, y_panels * geometry_scale, g, s
        )
        function = cas.Function("f", [g, s, scale], velocities)
        for value, reference in zip(function(gamma, sigma, 1), expected, strict=True):
            np.testing.assert_allclose(value.full(), reference, atol=1e-12)


def test_zero_length_case():
    """Airfoils with a sharp trailing edge can have such a panel. It has no effect, and gives no NaN."""
    u, v = calculate_induced_velocity_line_singularities(
        x_field=1,
        y_field=1,
        x_panels=[0, 0],
        y_panels=[0, 0],
        sigma=[1, 1],
        gamma=[1, 1],
    )

    assert u == pytest.approx(0)
    assert v == pytest.approx(0)
