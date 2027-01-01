"""Known values for the small modules of the library."""

import pytest

import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox.library.airfoils import diamond_airfoil
from aerosandbox.library.landing_gear import tire_size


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


@pytest.mark.parametrize(
    "aircraft_type, diameter, width",
    [
        ("general_aviation", 1.51 * 4000**0.349, 0.7150 * 4000**0.312),
        ("business_twin", 2.69 * 4000**0.251, 1.170 * 4000**0.216),
        ("transport/bomber", 1.63 * 4000**0.315, 0.1043 * 4000**0.480),
        ("fighter/trainer", 1.59 * 4000**0.302, 0.0980 * 4000**0.467),
    ],
)
def test_tire_size_by_hand(aircraft_type, diameter, width):
    """The same table, for 4000 lb on each tire [in]."""
    assert tire_size(4000 * u.lbm, aircraft_type) == pytest.approx(
        (diameter * u.inch, width * u.inch)
    )


def test_tire_size_bad_type_raises():
    with pytest.raises(ValueError, match="aircraft_type"):
        tire_size(1000, "glider")  # ty: ignore[invalid-argument-type]  # On purpose


def test_diamond_airfoil():
    """
    A rhombus with a chord of 1: its area is half of its thickness. The points go from the trailing
    edge over the upper side, as for all airfoils.
    """
    airfoil = diamond_airfoil(t_over_c=0.10, n_points_per_panel=11)
    assert airfoil.max_thickness() == pytest.approx(0.10, rel=0.01)
    assert airfoil.area() == pytest.approx(0.05)
    coordinates = airfoil.coordinates
    assert coordinates is not None
    assert coordinates[[0, 10, 20, 30, 40]] == pytest.approx(
        np.array([[1, 0], [0.5, 0.05], [0, 0], [0.5, -0.05], [1, 0]])
    )


def test_names_that_are_gone_say_what_to_write():
    """Names of AeroSandbox 3 that are gone raise an error that names the replacement."""
    with pytest.raises(ImportError, match=r'asb\.Airfoil\("naca0008"\)'):
        from aerosandbox.library.airfoils import naca0008  # noqa: F401
    with pytest.raises(ImportError, match="Cl_flat_plate"):
        from aerosandbox.library.airfoils import flat_plate  # noqa: F401
    with pytest.raises(ImportError, match="altitude.*sea level"):
        from aerosandbox.library.power_solar import solar_flux_on_horizontal  # noqa: F401
    with pytest.raises(ImportError, match="solar_elevation_angle_deg"):  # An angle in degrees, renamed in 5.0
        from aerosandbox.library.power_solar import solar_elevation_angle  # noqa: F401
    with pytest.raises(ImportError, match="mass_fuselage_simple"):  # Of 4.x, which always raised
        from aerosandbox.library.weights.torenbeek_weights import mass_fuselage  # noqa: F401
    import aerosandbox.library.power_solar as power_solar

    with pytest.raises(AttributeError):
        power_solar.no_such_function


if __name__ == "__main__":
    pytest.main([__file__])
