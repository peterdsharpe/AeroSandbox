"""Tests of `isentropic_flow.py` and `choked_flow.py`."""

import pytest

import aerosandbox.numpy as np
from aerosandbox.atmosphere.thermodynamics.choked_flow import mass_flow_rate
from aerosandbox.atmosphere.thermodynamics.isentropic_flow import (
    area_over_choked_area,
    density_over_total_density,
    pressure_over_total_pressure,
    temperature_over_total_temperature,
)


def test_isentropic_flow():
    """
    Compare with NACA Report 1135, "Equations, Tables, and Charts for Compressible Flow", 1953, Tables I and II, for a
    ratio of specific heats of 1.4.
    """
    mach, pressure, density, temperature, area = np.array(
        [
            [0.5, 0.8430, 0.8852, 0.9524, 1.3398],
            [1.0, 0.5283, 0.6339, 0.8333, 1.0000],
            [2.0, 0.1278, 0.2300, 0.5556, 1.6875],
            [3.0, 0.02722, 0.07623, 0.3571, 4.2346],
        ]
    ).T
    assert pressure_over_total_pressure(mach) == pytest.approx(pressure, rel=3e-4)
    assert density_over_total_density(mach) == pytest.approx(density, rel=3e-4)
    assert temperature_over_total_temperature(mach) == pytest.approx(
        temperature, rel=3e-4
    )
    assert area_over_choked_area(mach) == pytest.approx(area, rel=3e-4)


def test_other_ratio_of_specific_heats():
    """For helium, with 5/3, at Mach 1: T/T_t = 2 / (5/3 + 1) = 0.75, and p/p_t = 0.75^2.5. The area ratio is 1."""
    assert temperature_over_total_temperature(1, gamma=5 / 3) == pytest.approx(0.75)
    assert pressure_over_total_pressure(1, gamma=5 / 3) == pytest.approx(0.75**2.5)
    assert density_over_total_density(1, gamma=5 / 3) == pytest.approx(0.75**1.5)
    assert area_over_choked_area(1, gamma=5 / 3) == pytest.approx(1)


def test_mass_flow_rate():
    """
    Choked air: mdot * sqrt(T_t) / (A * p_t) = 0.04042 sqrt(K) s / m (e.g., Anderson, "Fundamentals of Aerodynamics"). At
    another Mach number, the same flow needs an area that is larger by A / A*. Also, it is density * velocity * area.
    """
    flow = mass_flow_rate(1, area=0.2, total_pressure=3e5, total_temperature=400)
    assert flow == pytest.approx(0.04042 * 0.2 * 3e5 / 400**0.5, rel=3e-4)

    mach = np.array([0.3, 2.5])
    area = 0.2 * area_over_choked_area(mach)
    assert mass_flow_rate(mach, area, 3e5, 400) == pytest.approx(flow)

    R = 8.31432 / 28.9644e-3
    temperature = 400 * temperature_over_total_temperature(mach)
    density = 3e5 * pressure_over_total_pressure(mach) / (R * temperature)
    velocity = mach * np.sqrt(1.4 * R * temperature)
    assert density * velocity * area == pytest.approx(flow)
