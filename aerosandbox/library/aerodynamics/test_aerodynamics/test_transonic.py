import pytest

import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics import transonic
from aerosandbox.library.aerodynamics.normal_shock_relations import (
    density_ratio_across_normal_shock,
    mach_number_after_normal_shock,
    pressure_ratio_across_normal_shock,
    temperature_ratio_across_normal_shock,
    total_pressure_ratio_across_normal_shock,
)


@pytest.mark.parametrize("radius, length", [(0.5, 10.0), (5.0, 100.0)])
def test_sears_haack_drag(radius, length):
    """
    Drag area of a Sears-Haack body: 9 pi^3 R^4 / (2 L^2) = 128 V^2 / (pi L^4), with a volume of
    3 pi^2 / 16 * R^2 * L. (https://en.wikipedia.org/wiki/Sears%E2%80%93Haack_body) The
    first form used to return the drag coefficient, 0.111 for both of these bodies.
    """
    volume = 3 * np.pi**2 / 16 * radius**2 * length
    CDA = 9 * np.pi**3 * radius**4 / (2 * length**2)
    assert transonic.sears_haack_drag(radius, length) == pytest.approx(CDA)
    assert transonic.sears_haack_drag_from_volume(volume, length) == pytest.approx(CDA)


def test_mach_crit_Korn():
    """
    Korn's equation: M_dd = kappa / cos - (t/c) / cos^2 - CL / (10 cos^3), and
    M_crit = M_dd - (0.1 / 80)^(1/3). For kappa = 0.95, t/c = 0.12, CL = 0.5, no sweep:
    M_dd = 0.78, and M_crit = 0.672.
    """
    assert transonic.mach_crit_Korn(
        CL=0.5, t_over_c=0.12, sweep=0, kappa_A=0.95
    ) == pytest.approx(0.672, abs=1e-3)


def test_normal_shock_at_mach_2():
    """NACA Report 1135, "Equations, Tables, and Charts for Compressible Flow", Table II."""
    assert mach_number_after_normal_shock(2.0) == pytest.approx(0.5774, abs=1e-4)
    assert pressure_ratio_across_normal_shock(2.0) == pytest.approx(4.500, abs=1e-3)
    assert density_ratio_across_normal_shock(2.0) == pytest.approx(2.667, abs=1e-3)
    assert temperature_ratio_across_normal_shock(2.0) == pytest.approx(1.687, abs=1e-3)
    assert total_pressure_ratio_across_normal_shock(2.0) == pytest.approx(
        0.7209, abs=1e-4
    )


def test_wave_drag():
    """
    Lock's law, 20 (M - M_crit)^4, above the critical Mach number of Korn's equation, 0.672 for the
    airfoil of the test above. `approximate_CD_wave` gives the supersonic value at Mach 1.05 and 1.2,
    1.22 times this at Mach 1.1, and 0.8 times this at high Mach numbers (Raymer).
    """
    M_crit = 0.95 - 0.12 - 0.05 - (0.1 / 80) ** (1 / 3)
    kwargs = {"Cl": 0.5, "t_over_c": 0.12, "sweep": 0, "kappa_A": 0.95}
    assert transonic.Cd_wave_Korn(mach=0.6, **kwargs) == 0
    assert transonic.Cd_wave_Korn(mach=0.8, **kwargs) == pytest.approx(
        20 * (0.8 - M_crit) ** 4, rel=0.01
    )

    for mach, ratio in [(0.6, 0), (1.05, 1), (1.1, 1.22), (1.2, 1), (5, 0.8)]:
        assert transonic.approximate_CD_wave(
            mach, mach_crit=0.7, CD_wave_at_fully_supersonic=0.02
        ) == pytest.approx(0.02 * ratio, rel=0.01, abs=1e-6)


if __name__ == "__main__":
    pytest.main([__file__])
