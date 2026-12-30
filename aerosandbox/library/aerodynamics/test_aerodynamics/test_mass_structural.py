from typing import Any

import pytest

from aerosandbox.library.mass_structural import (
    mass_hpa_stabilizer,
    mass_hpa_tail_boom,
    mass_hpa_wing,
    mass_surface_balsa_monokote_cf,
    mass_surface_solid,
    mass_wing_spar,
)


def test_mass_hpa_wing_leading_edge_sheeting():
    """
    Regression test: the leading edge sheeting mass used the span instead of the wing area.

    Compares the secondary structure with the formulas in Table 2 of Cruz, "Weight Analysis of
    the Daedalus Human Powered Aircraft", with the geometry of the Daedalus wing.
    """
    span, area, n_ribs, t_over_c = 34.1, 30.9, 98, 0.14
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


def test_mass_hpa_wing_of_daedalus():
    """
    The wing of the Daedalus human-powered airplane weighs 18.99 kg (Cruz, "Weight Analysis of the
    Daedalus Human Powered Aircraft").
    """
    assert mass_hpa_wing(
        span=34.1,
        chord=0.906,
        vehicle_mass=104.1,
        n_ribs=98,
        n_wing_sections=5,
        type="one-wire",
    ) == pytest.approx(18.99, rel=0.05)


@pytest.mark.parametrize(
    "bracing, a, b",
    [
        ("cantilevered", 1.17e-1, 1.10e-2),
        ("one-wire", 3.10e-2, 7.56e-3),
        ("multi-wire", 1.35e-1, 1.68e-3),
    ],
)
def test_mass_hpa_wing_spar(bracing, a, b):
    """
    Cruz's main spars (same source): a * span + b * span^2, for a load of 2 * 100 kg, and 25% more
    for 3 * 100 kg. The rest of the primary structure adds 23%, as on Daedalus.
    """
    kwargs: dict[str, Any] = {"span": 30, "chord": 1, "n_ribs": 90, "vehicle_mass": 100}
    ribs_and_skin = mass_hpa_wing(**kwargs, include_spar=False)
    for ultimate_load_factor, factor in [(2, 1), (3, 1.25)]:
        assert mass_hpa_wing(
            **kwargs, ultimate_load_factor=ultimate_load_factor, type=bracing
        ) - ribs_and_skin == pytest.approx(
            factor * (a * 30 + b * 30**2) * 11382.3 / 9222.2
        )


def test_bad_options_raise():
    with pytest.raises(ValueError, match="type"):
        mass_hpa_wing(30, 1, 100, 90, type="strutted")  # ty: ignore[invalid-argument-type]  # On purpose
    with pytest.raises(ValueError, match="n_booms"):
        mass_wing_spar(40, 200, n_booms=4)


def test_mass_hpa_stabilizer_and_tail_boom():
    """
    The formulas of Cruz (same source), at a dynamic pressure times area of 78.5 N, where their load
    factors are 1, and at twice that, where they are 1.5. The masses of the fittings of Daedalus
    scale the stabilizer up, by 10%.
    """
    for dynamic_pressure, factor in [(39.25, 1), (78.5, 1.5)]:
        assert mass_hpa_tail_boom(
            length_tail_boom=8,
            dynamic_pressure_at_manuever_speed=dynamic_pressure,
            mean_tail_surface_area=2,
        ) == pytest.approx(factor * (8 * 0.114 + 64 * 0.0196))

    span, chord, n_ribs = 5.0, 0.5, 20
    spar = span * 4.15e-2 + span**2 * 3.91e-3
    ribs = n_ribs * (chord**2 * 0.10 * 1.16e-1 + chord * 4.01e-3)
    leading_edge = 0.174 * 2.5**2 * (span / n_ribs / chord) ** (4 / 3) / span
    covering = 2.5 * 1.93e-2
    fittings = (537.8 / (537.8 - 23.7 - 15.1) * 623.3 / (623.3 - 63.2 - 8.1)) ** 0.5
    assert fittings == pytest.approx(1.10, abs=0.01)
    for dynamic_pressure, factor in [(31.4, 1), (62.8, 1.5)]:
        assert mass_hpa_stabilizer(
            span, chord, dynamic_pressure, n_ribs=n_ribs, t_over_c=0.10
        ) == pytest.approx(fittings * (factor * spar + ribs + leading_edge + covering))
    assert mass_hpa_stabilizer(
        span, chord, 31.4, n_ribs=n_ribs, t_over_c=0.10, include_spar=False
    ) == pytest.approx(fittings * (ribs + leading_edge + covering))


def test_mass_wing_spar():
    """
    The fits give their first coefficient at a span of 40 m and 300 kg of supported mass times load
    factor. More booms make the spar lighter. The powers of the span and of the load are those of
    version 4.3.
    """
    for n_booms, mass, span_power, load_power in [
        (1, 20.71, 1.6156, 0.3779),
        (2, 12.32, 1.5670, 0.4342),
        (3, 10.09, 1.5614, 0.4377),
    ]:
        assert mass_wing_spar(
            40, 200, ultimate_load_factor=1.5, n_booms=n_booms
        ) == pytest.approx(mass, abs=0.01)
        for span, load, factor in [(80, 200, 2**span_power), (40, 400, 2**load_power)]:
            assert mass_wing_spar(span, load, n_booms=n_booms) / mass_wing_spar(
                40, 200, n_booms=n_booms
            ) == pytest.approx(factor, rel=1e-4)


def test_mass_surfaces():
    """Solid aluminum: volume times density. Balsa: skin, ribs, spar, and 20% of glue."""
    assert mass_surface_solid(chord=0.2, span=1) == pytest.approx(
        0.2 * 1 * 0.016 * 2700
    )
    assert mass_surface_solid(0.2, 1, density=30, mean_t_over_c=0.1) == pytest.approx(
        0.2 * 1 * 0.020 * 30
    )

    skin = 0.061 * 2 * 0.2
    ribs = 10 * 0.020 * 0.2 * 0.003 * 200
    spar = 0.2113 * 1.5 * (0.020 / 0.0254) ** 2
    assert mass_surface_balsa_monokote_cf(
        chord=0.2, span=1, mean_t_over_c=0.10
    ) == pytest.approx(1.2 * (skin + ribs + spar))


if __name__ == "__main__":
    pytest.main([__file__])
