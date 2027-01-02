import casadi as cas
import pytest

import aerosandbox as asb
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


def test_wave_drag_area_from_series():
    """
    The series of the area distribution of a Sears-Haack body, S = S_max sin^3(phi), has only A_2 = 3 S_max / L, and
    the drag of its formula. Coefficients from a quadrature, here.
    """
    radius, length = 0.5, 10.0
    phi, weights = np.polynomial.legendre.leggauss(40)
    phi, weights = np.pi / 2 * (phi + 1), np.pi / 2 * weights
    # dS/dX = dS/dphi / (dX/dphi), with X = (L / 2) (1 - cos(phi))
    slope = 3 * np.pi * radius**2 * np.sin(phi) ** 2 * np.cos(phi) / (length / 2 * np.sin(phi))
    A = np.array([2 / np.pi * np.sum(weights * slope * np.sin(n * phi)) for n in range(1, 9)])
    assert A == pytest.approx([0, 3 * np.pi * radius**2 / length, 0, 0, 0, 0, 0, 0], abs=1e-12)
    assert transonic.wave_drag_area_from_series(A) == pytest.approx(
        transonic.sears_haack_drag(radius, length)
    )
    # Along the last axis, and with more drag for each other term
    more = np.stack([A, A + np.array([0, 0, 0.01, 0, 0, 0, 0, 0])])
    drags = transonic.wave_drag_area_from_series(more)
    assert drags[1] - drags[0] == pytest.approx(np.pi / 4 * 3 * 0.01**2)


def test_mach_crit_Korn():
    """
    Korn's equation: M_dd = kappa / cos - (t/c) / cos^2 - CL / (10 cos^3), and
    M_crit = M_dd - (0.1 / 80)^(1/3), with the last term 0.1077 (Mason, "Configuration Aerodynamics", Ch. 7). For
    kappa = 0.95, t/c = 0.12, CL = 0.5: M_dd = 0.78 without sweep, and 0.8600 with 30 degrees.
    """
    kwargs = {"CL": 0.5, "t_over_c": 0.12, "kappa_A": 0.95}
    assert transonic.mach_crit_Korn(**kwargs) == pytest.approx(0.6723, abs=1e-4)
    assert transonic.mach_crit_Korn(**kwargs, sweep_deg=30) == pytest.approx(
        0.7523, abs=1e-4
    )
    # Lift in either direction costs the same
    kwargs["CL"] = -0.5
    assert transonic.mach_crit_Korn(**kwargs) == pytest.approx(0.6723, abs=1e-4)


def test_normal_shock():
    """NACA Report 1135, "Equations, Tables, and Charts for Compressible Flow", Table II."""
    for function, at_mach_1, at_mach_2, at_mach_3 in [
        (mach_number_after_normal_shock, 1, 0.5774, 0.4752),
        (pressure_ratio_across_normal_shock, 1, 4.500, 10.33),
        (density_ratio_across_normal_shock, 1, 2.667, 3.857),
        (temperature_ratio_across_normal_shock, 1, 1.687, 2.679),
        (total_pressure_ratio_across_normal_shock, 1, 0.7209, 0.3283),
    ]:
        assert function(np.array([1.0, 2.0, 3.0])) == pytest.approx(
            [at_mach_1, at_mach_2, at_mach_3], rel=5e-4
        )

    # For another gas, the limit of the density ratio is (gamma + 1) / (gamma - 1), and the ideal gas law holds
    assert density_ratio_across_normal_shock(1e4, gamma=5 / 3) == pytest.approx(4)
    assert pressure_ratio_across_normal_shock(3, gamma=1.3) == pytest.approx(
        density_ratio_across_normal_shock(3, gamma=1.3)
        * temperature_ratio_across_normal_shock(3, gamma=1.3)
    )


def test_wave_drag():
    """
    Lock's law, 20 (M - M_crit)^4, above the critical Mach number of Korn's equation, 0.672 for the
    airfoil of the test above. `approximate_CD_wave` gives the supersonic value at Mach 1.05 and 1.2,
    1.22 times this at Mach 1.1, and 0.8 times this at high Mach numbers (Raymer).
    """
    M_crit = 0.95 - 0.12 - 0.05 - (0.1 / 80) ** (1 / 3)
    kwargs = {"CL": 0.5, "t_over_c": 0.12, "sweep_deg": 0, "kappa_A": 0.95}
    assert transonic.Cd_wave_Korn(mach=0.6, **kwargs) == 0
    assert transonic.Cd_wave_Korn(mach=0.8, **kwargs) == pytest.approx(
        20 * (0.8 - M_crit) ** 4, rel=0.01
    )
    # With 30 degrees of sweep, the critical Mach number is 0.7523 (see above)
    kwargs["sweep_deg"] = 30
    assert transonic.Cd_wave_Korn(mach=0.85, **kwargs) == pytest.approx(
        20 * (0.85 - 0.7523) ** 4, rel=0.01
    )
    # The name of version 4, `Cl`, as that of `mach_crit_Korn()`, works until version 6
    with pytest.warns(DeprecationWarning, match="`Cl` is now `CL`"):
        assert transonic.Cd_wave_Korn(Cl=0.5, t_over_c=0.12, mach=0.8) == transonic.Cd_wave_Korn(0.5, 0.12, 0.8)  # ty: ignore[missing-argument, unknown-argument]  # On purpose

    for mach, ratio in [(0.6, 0), (1.05, 1), (1.1, 1.22), (1.2, 1), (5, 0.8)]:
        assert transonic.approximate_CD_wave(
            mach, mach_crit=0.7, CD_wave_at_fully_supersonic=0.02
        ) == pytest.approx(0.02 * ratio, rel=0.01, abs=1e-6)


def test_transonic_drag_rise_is_smooth():
    """The pieces of `approximate_CD_wave` have the same value and the same slope where they meet."""
    mach = cas.MX.sym("mach")
    CD = transonic.approximate_CD_wave(mach, 0.7, CD_wave_at_fully_supersonic=1)
    get_value_and_slope = cas.Function("f", [mach], [CD, cas.gradient(CD, mach)])
    mach_dd = 0.7 + (0.1 / 80) ** (1 / 3)
    for joint in [0.7, mach_dd, 1.05, 1.2]:
        below, above = (
            [float(x) for x in get_value_and_slope(joint + step)]
            for step in (-5e-6, 5e-6)
        )
        assert above[0] == pytest.approx(below[0], abs=2e-4)
        assert above[1] == pytest.approx(below[1], abs=5e-3)
    # The slope that defines the drag-divergence Mach number
    assert float(get_value_and_slope(mach_dd)[1]) == pytest.approx(0.1, abs=1e-3)


def test_optimize_cruise_mach_number():
    """The best compromise between a drag that falls with speed and the drag rise."""

    def get_CD(mach):
        return 0.1 / mach + transonic.approximate_CD_wave(
            mach, mach_crit=0.7, CD_wave_at_fully_supersonic=1
        )

    opti = asb.Opti()
    mach = opti.variable(init_guess=0.8)
    opti.minimize(get_CD(mach))
    sol = opti.solve(verbose=False)

    grid = np.linspace(0.5, 1.5, 100_001)
    best = grid[np.argmin(get_CD(grid))]
    assert sol(mach) == pytest.approx(best, abs=1e-4)
    assert 0.8 < best < 0.85
