import pytest

import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics.inviscid import (
    CL_over_Cl,
    induced_drag,
    induced_drag_ratio_from_ground_effect,
    optimal_taper_ratio,
    oswalds_efficiency,
)


def test_oswalds_efficiency_valid_methods():
    for method in ["nita_scholz", "kroo"]:
        e = oswalds_efficiency(
            taper_ratio=0.5,
            aspect_ratio=8,
            sweep=10,
            method=method,
        )
        assert 0 < e <= 1


def test_oswalds_efficiency_invalid_method_raises_value_error():
    """Used to raise UnboundLocalError instead of ValueError."""
    with pytest.raises(ValueError):
        oswalds_efficiency(
            taper_ratio=0.5,
            aspect_ratio=8,
            method="raymer",
        )


def test_oswalds_efficiency_of_jet_transport():
    """
    A Boeing 737-800 with winglets removed: aspect ratio 9.45, taper ratio 0.24, 25 degrees of
    sweep. Jet transports have Oswald efficiencies of 0.7 to 0.85. The Kroo method,
    1 / (Q + 0.38 * CD0 * pi * A), used to take the friction coefficient of a flat plate as CD0,
    which gave 0.92.
    """
    kwargs = {
        "taper_ratio": 0.24,
        "aspect_ratio": 9.45,
        "sweep": 25,
        "fuselage_diameter_to_span_ratio": 0.11,
    }
    assert 0.7 < oswalds_efficiency(**kwargs) < 0.85
    assert 0.7 < oswalds_efficiency(**kwargs, method="kroo") < 0.85

    # The viscous term
    e_1 = oswalds_efficiency(**kwargs, method="kroo", CD0=0.01)
    e_2 = oswalds_efficiency(**kwargs, method="kroo", CD0=0.03)
    assert 1 / e_2 - 1 / e_1 == pytest.approx(0.38 * 0.02 * np.pi * 9.45)


def test_induced_drag():
    """An elliptically-loaded wing: CDi = CL^2 / (pi AR). Here, S = 20, AR = 5, q = 500."""
    CL = 0.6
    CDi = CL**2 / (np.pi * 5)
    assert induced_drag(
        lift=CL * 500 * 20, span=10, dynamic_pressure=500
    ) == pytest.approx(CDi * 500 * 20)


def test_optimal_taper_ratio():
    """Unswept wings: 0.45 (Hoerner; quoted by Nita & Scholz). Sweep lowers it."""
    assert optimal_taper_ratio(0) == pytest.approx(0.45)
    assert optimal_taper_ratio(30) == pytest.approx(0.146, abs=1e-3)


def test_CL_over_Cl():
    """
    Limits of the Helmbold/DATCOM formula: at high aspect ratio, the 2D lift slope; at low
    aspect ratio, that of slender-wing theory, pi / 2 * AR, i.e., CL / Cl = AR / 4.
    """
    assert CL_over_Cl(1e4) == pytest.approx(1, abs=1e-2)
    assert CL_over_Cl(0.05) == pytest.approx(0.05 / 4, rel=0.01)
    assert CL_over_Cl(8) == pytest.approx(8 / (2 + (4 + 8**2) ** 0.5), rel=0.02)


def test_induced_drag_ratio_from_ground_effect():
    """
    Against the formula of McCormick, "Aerodynamics, Aeronautics, and Flight Mechanics", 1979:
    (16 h/b)^2 / (1 + (16 h/b)^2).
    """
    for h_over_b in [0.1, 0.2, 0.5, 1.0]:
        mccormick = (16 * h_over_b) ** 2 / (1 + (16 * h_over_b) ** 2)
        assert induced_drag_ratio_from_ground_effect(h_over_b) == pytest.approx(
            mccormick, abs=0.09
        )


if __name__ == "__main__":
    pytest.main([__file__])
