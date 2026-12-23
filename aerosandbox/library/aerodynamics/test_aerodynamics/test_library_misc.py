"""Known values for the small modules of the library."""

import pytest

import aerosandbox.tools.units as u
from aerosandbox.library.airfoils import diamond_airfoil
from aerosandbox.library.landing_gear import tire_size
from aerosandbox.library.regulations.far_part_23 import limit_load_factors


@pytest.mark.parametrize(
    "aircraft_type, mass, diameter, width",
    [
        # Boeing 737-800 main gear: H44.5x16.5-21 tires; 93% of 79,016 kg on 4 of them
        ("transport/bomber", 0.93 * 79016 / 4, 44.5, 16.5),
        # Cessna 172 main gear: 6.00-6 tires; 80% of 1,111 kg on 2 of them
        ("general_aviation", 0.80 * 1111 / 2, 17.5, 6.3),
    ],
)
def test_tire_size(aircraft_type, mass, diameter, width):
    """Raymer's regression (5th Ed., Table 11.1), against tires of real airplanes [in]."""
    diameter_model, width_model = tire_size(mass, aircraft_type)
    assert diameter_model / u.inch == pytest.approx(diameter, rel=0.1)
    assert width_model / u.inch == pytest.approx(width, rel=0.2)


def test_limit_load_factors():
    """
    FAR 23.337: 2.1 + 24000 / (W + 10000), but not more than 3.8, in the normal category; 4.4 in
    the utility category; 6.0 in the acrobatic category. Negative: -0.4 times this, or -0.5 times in
    the acrobatic category.
    """
    assert limit_load_factors(2000 * u.lbm) == pytest.approx((3.8, -1.52), abs=0.01)
    assert limit_load_factors(12500 * u.lbm) == pytest.approx(
        (3.1667, -1.2667), abs=0.01
    )
    assert limit_load_factors(2000 * u.lbm, "utility") == pytest.approx((4.4, -1.76))
    assert limit_load_factors(2000 * u.lbm, "acrobatic") == pytest.approx((6.0, -3.0))


def test_diamond_airfoil():
    """A rhombus with a chord of 1: its area is half of its thickness."""
    airfoil = diamond_airfoil(t_over_c=0.10, n_points_per_panel=11)
    assert airfoil.max_thickness() == pytest.approx(0.10, rel=0.01)
    assert airfoil.area() == pytest.approx(0.05)


if __name__ == "__main__":
    pytest.main([__file__])
