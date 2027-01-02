import numpy as onp
import pytest

import aerosandbox as asb
from aerosandbox.library.propulsion_small_solid_rocket import (
    burn_rate_coefficient,
    c_star,
    _dubious_min_combustion_pressure,
    expansion_ratio_from_pressure,
    gamma,
    thrust_coefficient,
)


def test_thrust_coefficient_defaults():
    """
    Regression test: thrust_coefficient() used to raise TypeError when p_a and
    er were left at their default of None, despite the docstring promising
    matched-expansion behavior in that case.
    """
    C_F = thrust_coefficient(2e6, 1e5, 1.2)
    assert C_F == pytest.approx(1.4084408756881703)

    # Matched expansion (p_a == exit_pressure) must equal the default case,
    # since the pressure-thrust term is zero.
    C_F_matched = thrust_coefficient(2e6, 1e5, 1.2, p_a=1e5, er=5.0)
    assert C_F_matched == pytest.approx(C_F)


def test_thrust_coefficient_pressure_thrust_term():
    C_F_matched = thrust_coefficient(2e6, 1e5, 1.2)

    # Underexpanded nozzle (p_a < exit_pressure): pressure thrust adds.
    C_F_under = thrust_coefficient(2e6, 1e5, 1.2, p_a=5e4, er=5.0)
    assert C_F_under == pytest.approx(C_F_matched + 5.0 * (1e5 - 5e4) / 2e6)


def test_thrust_coefficient_rejects_partial_arguments():
    with pytest.raises(ValueError):
        thrust_coefficient(2e6, 1e5, 1.2, p_a=1e5)
    with pytest.raises(ValueError):
        thrust_coefficient(2e6, 1e5, 1.2, er=5.0)


def test_nozzle_against_isentropic_flow():
    """
    Expansion ratio and thrust coefficient of a matched nozzle, by way of the exit Mach number (Sutton
    & Biblarz, "Rocket Propulsion Elements", 8th Ed., Chapter 3).
    """
    g, p_c, p_e = 1.24, 1.5e6, 5e4
    mach = (2 / (g - 1) * ((p_c / p_e) ** ((g - 1) / g) - 1)) ** 0.5
    area_ratio = (2 / (g + 1) * (1 + (g - 1) / 2 * mach**2)) ** (
        (g + 1) / 2 / (g - 1)
    ) / mach
    assert expansion_ratio_from_pressure(p_c, p_e, g) == pytest.approx(area_ratio)

    # A nozzle that is not choked is outside of both formulas: an error for numbers. In an optimization, the formula
    # continues as that of subsonic flow, whose expansion ratio rises again: a solve that ends there warns, and the
    # validity report says how far. 4.x counted a chamber pressure below 1.5 times the exit pressure, or below the lowest
    # at which the propellant burns steadily, as that, without notice.
    critical = ((g + 1) / 2) ** (g / (g - 1))
    assert expansion_ratio_from_pressure(critical * p_e, p_e, g) == pytest.approx(1)  # A sonic exit
    for f in (
        lambda p_c: expansion_ratio_from_pressure(p_c, p_e, g),
        lambda p_c: thrust_coefficient(p_c, p_e, g),
    ):
        with pytest.raises(ValueError, match="choked"):
            f(onp.array([2, 0.99]) * critical * p_e)
        opti = asb.Opti()
        opti.minimize(f(opti.variable(init_guess=1.5 * p_e)))
        distances = [row["distance"] for row in opti.initial().validity_report()["domains"]]
        assert distances == [pytest.approx(critical / 1.5 - 1)]
    opti = asb.Opti()
    p = opti.variable(init_guess=1.5 * p_e)
    opti.minimize((expansion_ratio_from_pressure(p, p_e, g) - 2) ** 2)
    with pytest.warns(UserWarning, match="subsonic"):  # It converges on that branch, at 1.06 times the exit pressure
        assert opti.solve(verbose=False)(p) < critical * p_e

    # The propellant does not count: its argument warns, and changes nothing
    with pytest.warns(DeprecationWarning, match="oxamide_fraction"):
        assert expansion_ratio_from_pressure(1e5, 5e4, g, 0.1) == expansion_ratio_from_pressure(1e5, 5e4, g)
    assert _dubious_min_combustion_pressure(0.1) > 1e5  # Where 4.x took the chamber pressure as that

    # Thrust is the momentum flux at the exit, rho * V^2 * A = gamma * p * M^2 * A.
    exit_momentum_flux = g * p_e * mach**2 * area_ratio
    assert thrust_coefficient(p_c, p_e, g) == pytest.approx(exit_momentum_flux / p_c)


def test_propellant_properties():
    """
    The model of an AP/HTPB propellant with oxamide, at its anchor points. Without oxamide: it burns
    at 3.43 mm/s * 1.15 at 1 MPa, has a characteristic velocity of 1380 m/s, and a ratio of specific
    heats of 1.238. Oxamide slows down the burning, by (1 - w) / (1 + 6.20 w).
    """
    assert burn_rate_coefficient(0.0) * 1e6**0.402 == pytest.approx(3.43e-3 * 1.15)
    assert burn_rate_coefficient(0.1) / burn_rate_coefficient(0.0) == pytest.approx(
        0.9 / 1.62
    )
    # Smooth through zero, the end of its range, where 4.x held it, with a kink
    assert burn_rate_coefficient(-0.01) / burn_rate_coefficient(0.0) == pytest.approx(
        1.01 / 0.938
    )
    assert c_star(0.0) == pytest.approx(1380.2)
    assert c_star(0.1) == pytest.approx(1274.9, abs=0.1)
    assert gamma(0.0) == pytest.approx(1.238)
    assert gamma(0.1) == pytest.approx(1.2561, abs=1e-4)

    # Values of version 4.3, in pascals
    assert _dubious_min_combustion_pressure(0.0) == pytest.approx(7.65e3, rel=1e-3)
    assert _dubious_min_combustion_pressure(0.1) == pytest.approx(121.05e3, rel=1e-4)
    with pytest.warns(DeprecationWarning, match="_dubious_min_combustion_pressure"):  # Its name of before 5.0
        from aerosandbox.library.propulsion_small_solid_rocket import dubious_min_combustion_pressure
    assert dubious_min_combustion_pressure is _dubious_min_combustion_pressure


def test_nozzle_under_torch_compile():
    """Both formulas compile as one graph, without the check of values, which holds without compiling."""
    torch = pytest.importorskip("torch")
    if not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile() does not work with this Python")
    p_c = torch.tensor([2e6, 3e6], dtype=torch.float64)
    for f in (expansion_ratio_from_pressure, thrust_coefficient):
        torch._dynamo.reset()
        want = f(p_c, 1e5, 1.2)  # (Once without compiling, as PyTorch was imported after AeroSandbox)
        torch.testing.assert_close(torch.compile(f, backend="eager", fullgraph=True)(p_c, 1e5, 1.2), want)
        with pytest.raises(ValueError, match="choked"):
            f(torch.tensor([1.5e5]), 1e5, 1.2)


if __name__ == "__main__":
    pytest.main([__file__])
