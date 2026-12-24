import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.power_solar import (
    airmass,
    declination_angle,
    length_day,
    mass_MPPT,
    peak_sun_hours_per_day_on_horizontal,
    solar_azimuth_angle,
    solar_elevation_angle,
    solar_flux,
    solar_flux_outside_atmosphere_normal,
)


def test_solar_flux_basic_call():
    """Smoke test: a plain call with defaults returns a physically-sensible flux."""
    flux = solar_flux(latitude=40, day_of_year=180, time=3600)
    assert 0 < flux < 1400  # Physically-sensible bounds [W/m^2]


def test_solar_flux_rejects_unknown_kwargs():
    """
    Regression test: solar_flux() used to silently swallow any unrecognized
    keyword argument via **deprecated_kwargs, so a misspelled kwarg (e.g.
    panel_azimut_angle) produced silently-wrong results computed with defaults.
    """
    with pytest.raises(TypeError, match="panel_azimut_angle"):
        solar_flux(
            latitude=40,
            day_of_year=180,
            time=3600,
            panel_azimut_angle=90,  # [sic]: misspelled
        )


def test_solar_flux_warns_on_deprecated_kwargs():
    with pytest.warns(DeprecationWarning, match="scattering"):
        flux_legacy = solar_flux(
            latitude=40,
            day_of_year=180,
            time=3600,
            scattering=True,  # Deprecated: scattering is now always modeled.
        )

    flux = solar_flux(latitude=40, day_of_year=180, time=3600)
    assert flux_legacy == pytest.approx(flux)


def test_sun_position():
    """Closed-form values at the solstices and equinoxes, for an obliquity of 23.44 degrees."""
    june_solstice = 172
    assert declination_angle(june_solstice) == pytest.approx(23.44, abs=0.01)

    # The noon sun is at 90 - latitude + declination, in the south.
    assert solar_elevation_angle(40, june_solstice, 0) == pytest.approx(73.44, abs=0.01)
    assert solar_azimuth_angle(40, june_solstice, 0) == pytest.approx(180, abs=0.01)

    # At the equator at an equinox, it rises in the east, 6 hours before noon.
    assert solar_elevation_angle(0, 81, 18 * 3600) == pytest.approx(0, abs=0.5)
    assert solar_azimuth_angle(0, 81, 18.5 * 3600) == pytest.approx(90, abs=0.5)

    # Day length at 40 deg N: 24 h / 180 deg * arccos(-tan(40 deg) * tan(23.44 deg)) = 14.84 h
    assert length_day(40, june_solstice) / 3600 == pytest.approx(14.84, abs=0.01)

    # The solar constant of 1367 W/m^2, +- 3.4% from the ellipticity of Earth's orbit
    assert solar_flux_outside_atmosphere_normal(3) == pytest.approx(1413, abs=1)
    assert solar_flux_outside_atmosphere_normal(185) == pytest.approx(1321, abs=1)


def test_solar_flux_against_clear_sky_model():
    """
    Global horizontal irradiance on a clear day, against the model of Ineichen & Perez, "A new
    airmass independent formulation for the Linke turbidity coefficient", Solar Energy 73(3),
    2002, Eq. 8, for an extraterrestrial flux of 1367 W/m^2, and Linke turbidities of 3 at sea
    level and 2.5 at 1600 m, with the enhancement term for a low sun, exp(0.01 * airmass^1.8). This
    model was itself fitted to measurements at 7 stations. At a
    solar elevation of 5 degrees, `solar_flux` used to be 55% (sea level) and 79% (1600 m) too
    high.
    """
    day_of_year = 365.25 / 4  # Where the extraterrestrial flux is 1367 W/m^2
    solar_elevation = np.array([5, 10, 20, 30, 50])
    times = np.linspace(0, 43200, 20001)
    times = np.interp(
        -solar_elevation, -solar_elevation_angle(0, day_of_year, times), times
    )
    for altitude, expected in {
        0: [61, 134, 310, 487, 794],
        1600: [62, 148, 345, 541, 879],
    }.items():
        assert solar_flux(0, day_of_year, times, altitude) == pytest.approx(
            np.array(expected), rel=0.09
        )


@pytest.mark.parametrize("altitude", [0, 18e3])
@pytest.mark.parametrize("air_quality", ["clean", "typical", "polluted"])
def test_horizontal_panel_gets_no_more_than_arrives_from_space(altitude, air_quality):
    """
    With the sun on the horizon at 18 km, a horizontal panel used to get 122 W/m^2, and still
    69 W/m^2 with the sun at -3 degrees.
    """
    time = np.linspace(0, 86400, 1001)
    flux = solar_flux(40, 355, time, altitude, air_quality=air_quality)
    flux_from_space = solar_flux_outside_atmosphere_normal(355) * np.sind(
        solar_elevation_angle(40, 355, time)
    )
    assert np.all(flux >= 0)
    assert np.all(flux <= np.maximum(flux_from_space, 0) + 1e-9)


def test_airmass():
    """
    Known values at sea level: 1 at the zenith, and 31.7 at the horizon (Young, 1994). Elsewhere,
    against an integral of the density along a straight ray. (Refraction, and the lower
    temperature at altitude, explain most of the differences near the horizon.)
    """
    assert airmass(90) == pytest.approx(1, rel=1e-3)
    assert airmass(0) == pytest.approx(31.7, abs=0.1)

    def airmass_by_integration(solar_elevation, altitude):
        earth_radius = 6371e3
        distance = np.linspace(0, 1.2e6, 10001)
        ray_altitude = (
            (earth_radius + altitude) ** 2
            + distance**2
            + 2 * (earth_radius + altitude) * distance * np.sind(solar_elevation)
        ) ** 0.5 - earth_radius
        assert np.all(ray_altitude > -1e-3)
        density = asb.Atmosphere(altitude=ray_altitude).density()
        return np.sum(np.trapz(density) * np.diff(distance)) / (101325 / 9.80665)

    for solar_elevation, altitude, tolerance in [
        (30, 0, 0.02),
        (5, 0, 0.02),
        (30, 18e3, 0.02),
        (5, 18e3, 0.05),
        (0, 18e3, 0.25),
        (-1, 18e3, 0.25),
        (-3, 18e3, 0.25),
        (-4, 18e3, 0.25),
        (-2, 10e3, 0.25),
    ]:
        assert airmass(solar_elevation, altitude) == pytest.approx(
            airmass_by_integration(solar_elevation, altitude), rel=tolerance
        )


def test_sun_is_visible_below_the_horizontal_at_altitude():
    """
    At 18 km, the horizon is arccos(6371 / 6389) = 4.3 degrees below the horizontal. A panel that
    tracks the sun used to lose its direct light when the sun reached the horizontal.
    """

    def flux_on_tracking_panel(solar_elevation, altitude):
        # On this day, the declination is 0. At the equator, the sun then moves by 15 deg/hour.
        day_of_year = 365.25 / 4 - 10
        time = (90 - solar_elevation) / 360 * 86400
        return solar_flux(
            latitude=0,
            day_of_year=day_of_year,
            time=time,
            altitude=altitude,
            panel_tilt_angle=90 - solar_elevation,
            panel_azimuth_angle=solar_azimuth_angle(0, day_of_year, time),
        )

    assert flux_on_tracking_panel(0.01, 18e3) == pytest.approx(730, rel=0.02)
    assert flux_on_tracking_panel(-0.01, 18e3) == pytest.approx(
        flux_on_tracking_panel(0.01, 18e3), rel=0.01
    )
    assert flux_on_tracking_panel(-2, 18e3) > 200
    assert flux_on_tracking_panel(-6, 18e3) == 0
    assert flux_on_tracking_panel(-1, 0) == 0


@pytest.mark.parametrize(
    "power, mass",
    [
        (400, 0.6),  # Smart MPPT 1175
        (560, 1.15),  # Rosefinch S RF48-20
        (780, 1.35),  # Triron 3210N
        (3200, 3.6),  # Victory-Smart ML Series
    ],
)
def test_mass_MPPT(power, mass):
    """
    Products from the dataset of the regression, `studies/SolarMPPTMasses/OTS_MPPTs.xlsx`. These
    scatter widely.
    """
    assert mass / 2.5 < mass_MPPT(power) < mass * 2.5


def test_peak_sun_hours_per_day_on_horizontal():
    """The energy of a day divided by the flux at noon, on a sunny summer day: 8 to 9 hours."""
    with pytest.warns(DeprecationWarning) as record:
        hours = peak_sun_hours_per_day_on_horizontal(latitude=40, day_of_year=172)
    assert record[0].filename == __file__  # Python only shows it if it is in user code
    time = np.linspace(-43200, 43200, 2001)
    flux = solar_flux(40, 172, time)
    expected = np.sum(np.trapz(flux) * np.diff(time)) / solar_flux(40, 172, 0) / 3600
    assert hours == pytest.approx(expected, rel=1e-3)
    assert 8 < hours < 9.5


if __name__ == "__main__":
    pytest.main([__file__])
