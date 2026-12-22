import pytest

from aerosandbox.library.mass_structural import mass_hpa_wing


def test_mass_hpa_wing_leading_edge_sheeting():
    """
    Regression test: the leading edge sheeting mass used the span instead of the wing area.

    Compares the secondary structure with the formulas in Table 2 of Cruz, "Weight Analysis of
    the Daedalus Human Powered Aircraft", with the geometry of the Daedalus wing.
    """
    span, area, n_ribs, t_over_c = 34.1, 30.9, 98, 0.128
    chord = area / span
    rib_spacing_to_chord = span**2 / (n_ribs * area)

    ribs = n_ribs * (chord**2 * t_over_c * 5.50e-2 + chord * 1.91e-3)
    end_ribs = 8 * (chord**2 * t_over_c * 6.62e-1 + chord * 6.57e-3)
    leading_edge = 0.456 * (area**2 * rib_spacing_to_chord ** (4 / 3) / span)
    trailing_edge = span * 2.77e-2
    covering = area * 3.08e-2

    assert mass_hpa_wing(
        span=span,
        chord=chord,
        vehicle_mass=104.1,
        n_ribs=n_ribs,
        n_wing_sections=5,
        t_over_c=t_over_c,
        include_spar=False,
    ) == pytest.approx(ribs + end_ribs + leading_edge + trailing_edge + covering)


if __name__ == "__main__":
    pytest.main([__file__])
