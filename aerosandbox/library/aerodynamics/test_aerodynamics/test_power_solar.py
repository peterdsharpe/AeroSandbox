from typing import Any

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.library.power_solar as power_solar
from aerosandbox.library.power_solar import (
    airmass,
    declination_angle_deg,
    length_day,
    mass_MPPT,
    peak_sun_hours_per_day_on_horizontal,
    solar_azimuth_angle_deg,
    solar_elevation_angle_deg,
    solar_energy_per_day,
    solar_flux,
    solar_flux_outside_atmosphere_normal,
)


def test_solar_flux_rejects_unknown_kwargs():
    """
    Regression test: solar_flux() used to silently swallow any unrecognized
    keyword argument via **deprecated_kwargs, so a misspelled kwarg (e.g.
    panel_azimut_angle) produced silently-wrong results computed with defaults.
    """
    with pytest.raises(TypeError, match="panel_azimut_angle"):
        solar_flux(
            latitude_deg=40,
            day_of_year=180,
            time=3600,
            panel_azimut_angle=90,  # [sic]: misspelled
        )


def test_solar_flux_warns_on_deprecated_kwargs():
    with pytest.warns(DeprecationWarning, match="scattering"):
        flux_legacy = solar_flux(
            latitude_deg=40,
            day_of_year=180,
            time=3600,
            scattering=True,  # Deprecated: scattering is now always modeled.
        )

    flux = solar_flux(latitude_deg=40, day_of_year=180, time=3600)
    assert flux_legacy == pytest.approx(flux)


def test_sun_position():
    """Closed-form values at the solstices and equinoxes, for an obliquity of 23.44 degrees."""
    june_solstice = 172
    assert declination_angle_deg(june_solstice) == pytest.approx(23.44, abs=0.01)

    # The noon sun is at 90 - latitude + declination, in the south.
    assert solar_elevation_angle_deg(
        latitude_deg=40, day_of_year=june_solstice, time=0
    ) == pytest.approx(73.44, abs=0.01)
    assert solar_azimuth_angle_deg(
        latitude_deg=40, day_of_year=june_solstice, time=0
    ) == pytest.approx(180, abs=0.01)

    # At the equator at an equinox, it rises in the east, 6 hours before noon.
    assert solar_elevation_angle_deg(
        latitude_deg=0, day_of_year=81, time=18 * 3600
    ) == pytest.approx(0, abs=0.5)
    assert solar_azimuth_angle_deg(
        latitude_deg=0, day_of_year=81, time=18.5 * 3600
    ) == pytest.approx(90, abs=0.5)

    # Day length at 40 deg N: 24 h / 180 deg * arccos(-tan(40 deg) * tan(23.44 deg)) = 14.84 h
    assert length_day(
        latitude_deg=40, day_of_year=june_solstice
    ) / 3600 == pytest.approx(14.84, abs=0.01)

    # The solar constant of 1367 W/m^2, +- 3.4% from the ellipticity of Earth's orbit
    assert solar_flux_outside_atmosphere_normal(3) == pytest.approx(1413, abs=1)
    assert solar_flux_outside_atmosphere_normal(185) == pytest.approx(1321, abs=1)


@pytest.mark.parametrize("latitude", [-35, 20, 60])
def test_sun_direction(latitude):
    """
    The unit vector to the sun, from the angles, must be that of the celestial sphere turned by the
    hour angle and the latitude (in the axes east, north, and up).
    """
    day_of_year = 172
    time = np.linspace(0, 86400, 25)[1:-1]
    elevation = solar_elevation_angle_deg(
        latitude_deg=latitude, day_of_year=day_of_year, time=time
    )
    azimuth = solar_azimuth_angle_deg(
        latitude_deg=latitude, day_of_year=day_of_year, time=time
    )
    declination, hour_angle = declination_angle_deg(day_of_year), 360 * time / 86400
    towards_pole = np.sind(declination)
    towards_noon = np.cosd(declination) * np.cosd(hour_angle)

    assert np.cosd(elevation) * np.sind(azimuth) == pytest.approx(
        -np.cosd(declination) * np.sind(hour_angle), abs=1e-6
    )
    assert np.cosd(elevation) * np.cosd(azimuth) == pytest.approx(
        towards_pole * np.cosd(latitude) - towards_noon * np.sind(latitude), abs=1e-6
    )
    assert np.sind(elevation) == pytest.approx(
        towards_pole * np.sind(latitude) + towards_noon * np.cosd(latitude), abs=1e-6
    )
    assert np.all((0 <= azimuth) & (azimuth <= 360))


def test_azimuth_is_smooth_through_solar_noon():
    """
    The azimuth's slope in time at solar noon is that of central differences, not 0, and the flux of a panel facing
    east is smooth there. By an arccosine, it was 0, and the flux jumped by 2.8e-5 W/m^2.
    """
    from aerosandbox.numpy._dispatch import gradient_of

    azimuth = lambda t: solar_azimuth_angle_deg(latitude_deg=40, day_of_year=172, time=t)
    h = 1e-3
    assert float(gradient_of(azimuth, onp.array(0.0))) == pytest.approx((azimuth(h) - azimuth(-h)) / (2 * h), rel=1e-8)
    flux = lambda t: solar_flux(latitude_deg=40, day_of_year=172, time=t, panel_tilt_angle_deg=60, panel_azimuth_angle_deg=90)
    h = 1e-6
    assert (flux(h) - flux(0.0)) / h == pytest.approx((flux(0.0) - flux(-h)) / h, rel=1e-4)


def test_length_day_near_the_poles():
    """The sun does not set in summer, and does not rise in winter."""
    assert length_day(latitude_deg=80, day_of_year=172) == pytest.approx(
        86400, rel=1e-4
    )
    assert length_day(latitude_deg=-80, day_of_year=172) == pytest.approx(0, abs=10)


@pytest.mark.parametrize(
    "zenith_angle, lowest, highest",
    [
        (0, 840, 1130),
        (30, 780, 1100),
        (60, 560, 970),
        (80, 200, 660),
        (85, 85, 480),
    ],
)
def test_solar_flux_against_measured_range(zenith_angle, lowest, highest):
    """
    The light on a panel that faces the sun, at sea level on a clear day, from polluted to clean air:
    "Planning and Installing Photovoltaic Systems", Earthscan, 2008, Table 1.1, by way of Wikipedia,
    "Air mass (solar energy)". That page has more rows, but it interpolated those with the formula of
    `solar_flux`. (The flux from space is 0.6% higher here than its mean over the year.)
    """
    day_of_year = 365.25 / 4 - 10  # Where the declination is 0
    polluted, typical, clean = [
        solar_flux(
            latitude_deg=0,
            day_of_year=day_of_year,
            time=zenith_angle / 360 * 86400,
            panel_tilt_angle_deg=zenith_angle,
            panel_azimuth_angle_deg=270,
            air_quality=air_quality,
        )
        for air_quality in ["polluted", "typical", "clean"]
    ]
    assert 0.95 * lowest < polluted < typical < clean < 1.04 * highest


def test_solar_flux_on_tilted_panels():
    """
    Tilting over the zenith by more than 180 degrees is the same as tilting less in the opposite
    direction. A panel that faces down only gets the light that the ground reflects.
    """
    def flux_on(**panel):
        return solar_flux(latitude_deg=40, day_of_year=100, time=3000, **panel)

    for tilt, azimuth in [(30, 200), (90, 0), (150, 90)]:
        flux = flux_on(panel_tilt_angle_deg=tilt, panel_azimuth_angle_deg=azimuth)
        for same_tilt, same_azimuth in [
            (360 - tilt, azimuth + 180),
            (-tilt, azimuth + 180),
            (tilt + 360, azimuth),
        ]:
            assert flux_on(
                panel_tilt_angle_deg=same_tilt,
                panel_azimuth_angle_deg=same_azimuth,
            ) == pytest.approx(flux)

    facing_down = {
        albedo: flux_on(panel_tilt_angle_deg=180, albedo=albedo)
        for albedo in [0, 0.2, 0.8]
    }
    assert facing_down[0] == pytest.approx(0, abs=1e-9)
    assert facing_down[0.8] == pytest.approx(4 * facing_down[0.2])
    assert flux_on(albedo=0.8) == pytest.approx(flux_on())

    with pytest.raises(ValueError, match="air_quality"):
        flux_on(air_quality="foggy")


def test_solar_flux_diffuse_light_on_tilted_panels():
    """
    A panel that faces away from the sun only gets diffuse light. Compare this with the integral of
    the light from a uniform sky and a uniform ground over the hemisphere that the panel faces.
    """
    kwargs: dict = {"latitude_deg": 40, "day_of_year": 355, "time": 0, "panel_azimuth_angle_deg": 0}
    albedo = 0.2
    diffuse_horizontal = solar_flux(**kwargs, panel_tilt_angle_deg=180, albedo=1)

    # Midpoint rule, with angles relative to the panel normal
    theta = (np.arange(400) + 0.5) * (np.pi / 2) / 400
    phi = (np.arange(400) + 0.5) * (2 * np.pi) / 400
    theta, phi = np.meshgrid(theta, phi)
    weights = np.cos(theta) * np.sin(theta)
    weights = weights / np.sum(weights)

    for tilt in [70, 90, 120, 150]:
        sees_sky = (
            np.cos(theta) * np.cosd(tilt) + np.sin(theta) * np.cos(phi) * np.sind(tilt)
            > 0
        )
        expected = diffuse_horizontal * np.sum(weights * np.where(sees_sky, 1, albedo))
        assert solar_flux(
            **kwargs, panel_tilt_angle_deg=tilt, albedo=albedo
        ) == pytest.approx(expected, rel=2e-3)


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
        -solar_elevation,
        -solar_elevation_angle_deg(latitude_deg=0, day_of_year=day_of_year, time=times),
        times,
    )
    for altitude, expected in {
        0: [61, 134, 310, 487, 794],
        1600: [62, 148, 345, 541, 879],
    }.items():
        assert solar_flux(
            latitude_deg=0, day_of_year=day_of_year, time=times, altitude=altitude
        ) == pytest.approx(np.array(expected), rel=0.09)


@pytest.mark.parametrize("altitude", [0, 18e3])
@pytest.mark.parametrize("air_quality", ["clean", "typical", "polluted"])
def test_horizontal_panel_gets_no_more_than_arrives_from_space(altitude, air_quality):
    """
    With the sun on the horizon at 18 km, a horizontal panel used to get 122 W/m^2, and still
    69 W/m^2 with the sun at -3 degrees. Within the sun's radius of the horizontal, the bound is
    the light of its top edge.
    """
    time = np.linspace(0, 86400, 1001)
    flux = solar_flux(
        latitude_deg=40,
        day_of_year=355,
        time=time,
        altitude=altitude,
        air_quality=air_quality,
    )
    elevation = solar_elevation_angle_deg(latitude_deg=40, day_of_year=355, time=time)
    flux_from_space = solar_flux_outside_atmosphere_normal(355) * np.sind(
        np.where(np.abs(elevation) < 16 / 60, elevation + 16 / 60, elevation)
    )
    assert np.all(flux >= 0)
    assert np.all(flux <= np.maximum(flux_from_space, 0) + 1e-9)


def test_airmass():
    """
    Known values at sea level: 1 at the zenith, and 31.7 at the horizon (Young, 1994). Elsewhere,
    against an integral of the density along a straight ray. (Refraction, and the lower
    temperature at altitude, explain most of the differences near the horizon.)
    """
    assert airmass(solar_elevation_angle_deg=90) == pytest.approx(1, rel=1e-3)
    with pytest.raises(ValueError, match="method"):
        airmass(solar_elevation_angle_deg=90, method="Old")  # ty: ignore[invalid-argument-type]  # On purpose
    assert airmass(solar_elevation_angle_deg=0) == pytest.approx(31.7, abs=0.1)

    def airmass_by_integration(solar_elevation, altitude):
        earth_radius = 6371e3
        distance = np.linspace(0, 1.2e6, 2001)
        ray_altitude = (
            (earth_radius + altitude) ** 2
            + distance**2
            + 2 * (earth_radius + altitude) * distance * np.sind(solar_elevation)
        ) ** 0.5 - earth_radius
        assert np.all(ray_altitude > -1e-3)
        density = np.where(
            ray_altitude < 80e3,  # Up to here, the atmosphere model is valid
            asb.Atmosphere(altitude=np.minimum(ray_altitude, 80e3)).density(),
            0,
        )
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
        assert airmass(
            solar_elevation_angle_deg=solar_elevation, altitude=altitude
        ) == pytest.approx(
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
            latitude_deg=0,
            day_of_year=day_of_year,
            time=time,
            altitude=altitude,
            panel_tilt_angle_deg=90 - solar_elevation,
            panel_azimuth_angle_deg=solar_azimuth_angle_deg(
                latitude_deg=0, day_of_year=day_of_year, time=time
            ),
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
        hours = peak_sun_hours_per_day_on_horizontal(latitude_deg=40, day_of_year=172)
    assert record[0].filename == __file__  # Python only shows it if it is in user code
    time = np.linspace(-43200, 43200, 2001)
    flux = solar_flux(latitude_deg=40, day_of_year=172, time=time)
    expected = (
        np.sum(np.trapz(flux) * np.diff(time))
        / solar_flux(latitude_deg=40, day_of_year=172, time=0)
        / 3600
    )
    assert hours == pytest.approx(expected, rel=1e-3)
    assert 8 < hours < 9.5


@pytest.mark.parametrize(
    "place",
    [
        dict(latitude_deg=35, day_of_year=172, altitude=18e3),  # Horizontal, high
        dict(latitude_deg=35, day_of_year=172, panel_tilt_angle_deg=60, panel_azimuth_angle_deg=90),
        dict(latitude_deg=-20, day_of_year=10, altitude=5e3, panel_tilt_angle_deg=120, panel_azimuth_angle_deg=200),
        dict(latitude_deg=75, day_of_year=172, panel_tilt_angle_deg=80),  # The sun never sets
        # The sun's center dips to 0.1 deg below the horizontal at midnight: the diffuse light, from its upper part
        dict(latitude_deg=90 - 23.44 - 0.1, day_of_year=172, panel_tilt_angle_deg=90, panel_azimuth_angle_deg=0),
        # The sun lingers within its radius of the geometric horizon (-4.97 deg), down to -5.22 deg
        dict(
            latitude_deg=79.25, day_of_year=250.09, altitude=24291.6, panel_tilt_angle_deg=77, panel_azimuth_angle_deg=3.7
        ),
    ],
)
def test_solar_energy_per_day_is_the_integral_of_the_flux(place):
    """The day's energy equals the integral of `solar_flux()` by fine samples."""
    time = np.linspace(-43200, 43200, 200_001)
    sampled = np.trapezoid(solar_flux(time=time, **place), time)
    assert solar_energy_per_day(**place) == pytest.approx(sampled, rel=1e-6)


def test_solar_energy_per_day_of_numbers_is_that_of_all_pieces():
    """With numbers, the flux is evaluated only on the pieces of nonzero width: the energy is that of all of them."""
    rng = onp.random.default_rng(0)
    n = 200
    latitude, day, altitude = rng.uniform(-89, 89, n), rng.uniform(0, 365, n), rng.uniform(0, 25e3, n)
    latitude[:2], day[:2] = 85, [355, 172]  # The polar night and day
    tilt, azimuth = rng.uniform(0, 180, n), rng.uniform(0, 360, n)

    def energy(f):
        return solar_energy_per_day(
            latitude_deg=f(latitude),
            day_of_year=f(day),
            altitude=f(altitude),
            panel_tilt_angle_deg=f(tilt),
            panel_azimuth_angle_deg=f(azimuth),
        )

    opti = asb.Opti()  # Which evaluates all pieces
    assert energy(lambda x: x) == pytest.approx(opti.value(energy(opti.parameter)), rel=1e-12, abs=1e-6)
    assert solar_energy_per_day(latitude_deg=85, day_of_year=355) == 0  # Each piece is empty


@pytest.mark.parametrize("library", ["opti", "torch", "jax"])
def test_solar_energy_per_day_has_exact_derivatives(library, request):
    """Its derivatives in latitude, day, tilt, azimuth and altitude equal central differences, in each library."""
    import numpy as onp

    from aerosandbox.numpy._dispatch import gradient_of

    x0 = onp.array([50.0, 120.0, 40.0, 200.0, 15e3])
    x, like = x0, None
    if library == "opti":
        like = asb.Opti().variable(onp.zeros(5))
    elif library == "torch":
        x = pytest.importorskip("torch").tensor(x0)
    else:
        jax = pytest.importorskip("jax")
        request.getfixturevalue("jax_with_double_precision")
        x = jax.numpy.asarray(x0)

    def energy(x):  # [MJ/m^2]
        return solar_energy_per_day(
            latitude_deg=x[0],
            day_of_year=x[1],
            panel_tilt_angle_deg=x[2],
            panel_azimuth_angle_deg=x[3],
            altitude=x[4],
        ) / 1e6

    steps = 1e-5 * onp.maximum(onp.abs(x0), 1)
    differences = [(energy(x0 + step) - energy(x0 - step)) / (2 * step[i]) for i, step in enumerate(onp.diag(steps))]
    gradient = np.get_value(gradient_of(energy, x, like=like))
    assert onp.asarray(gradient, dtype=float) == pytest.approx(differences, rel=1e-6)


def test_solar_flux_fades_as_the_sun_sets():
    """
    The direct light fades with the part of the sun's disk that is above the horizon, refraction included. It jumped to
    zero where the center of the sun set (from 22.5 W/m^2, on a panel facing the sun at sea level).
    """
    day_of_year = 365.25 / 4 - 10  # The declination is 0; at the equator, the sun moves by 15 deg/hour

    def flux_on_tracking_panel(solar_elevation):
        time = (90 - solar_elevation) / 360 * 86400
        return solar_flux(
            latitude_deg=0,
            day_of_year=day_of_year,
            time=time,
            panel_tilt_angle_deg=90 - solar_elevation,
            panel_azimuth_angle_deg=solar_azimuth_angle_deg(latitude_deg=0, day_of_year=day_of_year, time=time),
        )

    center_sets, radius = -0.56, 16 / 60
    above, below = flux_on_tracking_panel(center_sets + 1e-7), flux_on_tracking_panel(center_sets - 1e-7)
    assert below == pytest.approx(above, rel=1e-4)
    assert 5 < above < 20
    assert flux_on_tracking_panel(center_sets - radius + 1e-3) > 0
    assert flux_on_tracking_panel(center_sets - radius - 1e-9) == 0


def time_of_elevation(latitude_deg: float, day_of_year: float, elevation_deg: float) -> float:
    """The time after solar noon [s] at which the sun sets through the given true elevation."""
    declination = onp.radians(declination_angle_deg(day_of_year))
    latitude = onp.radians(latitude_deg)
    cosine = (onp.sin(onp.radians(elevation_deg)) - onp.sin(declination) * onp.sin(latitude)) / (
        onp.cos(declination) * onp.cos(latitude)
    )
    return float(86400 / (2 * onp.pi) * onp.arccos(cosine))


# At sunset at 30 m, the disk crosses the horizontal and the geometric horizon, 0.18 deg below it, at once.
SWITCHES: dict[str, tuple[dict[str, Any], float | None]] = {
    "sunset, sea level, panel facing north": (
        dict(latitude_deg=40, day_of_year=172, panel_tilt_angle_deg=90, panel_azimuth_angle_deg=0), 0.0
    ),
    "geometric horizon, 15 km, panel facing west": (
        dict(latitude_deg=40, day_of_year=172, altitude=15e3, panel_tilt_angle_deg=90, panel_azimuth_angle_deg=270),
        None,
    ),
    "geometric horizon, 30 m, panel facing west": (
        dict(latitude_deg=40, day_of_year=172, altitude=30.0, panel_tilt_angle_deg=90, panel_azimuth_angle_deg=270),
        None,
    ),
}


def time_of_switch(place: dict, elevation_deg: float | None) -> float:
    if elevation_deg is None:  # The geometric horizon
        elevation_deg = -float(power_solar._dip_of_horizon_deg(place["altitude"]))
    return time_of_elevation(place["latitude_deg"], place["day_of_year"], elevation_deg)


@pytest.mark.parametrize("name", SWITCHES)
def test_flux_is_smooth_in_time_where_the_sun_crosses_a_horizon(name):
    """
    One-sided slopes in time agree. With a point sun, they jumped: at sunset on the panel facing north, from -0.049 to
    -0.036 W/m^2/s (the diffuse light ended with a kink); at the geometric horizon of 15 km, from -0.030 to -0.0003
    (below it, the lowest point of the ray stayed at the ground).
    """
    place, elevation = SWITCHES[name]
    t, h = time_of_switch(place, elevation), 1e-3
    flux = lambda time: float(solar_flux(time=time, **place))
    left, right = (flux(t) - flux(t - h)) / h, (flux(t + h) - flux(t)) / h
    assert left < 0
    assert right == pytest.approx(left, rel=1e-4)


@pytest.mark.parametrize("library", ["opti", "torch", "jax"])
def test_flux_has_exact_derivatives_where_the_sun_crosses_a_horizon(library, request):
    """Derivatives in time, latitude and altitude at the switches equal central differences, in each library."""
    from aerosandbox.numpy._dispatch import gradient_of

    if library == "torch":
        torch = pytest.importorskip("torch")
    elif library == "jax":
        jax = pytest.importorskip("jax")
        request.getfixturevalue("jax_with_double_precision")

    for name, (place, elevation) in SWITCHES.items():
        x0 = onp.array([time_of_switch(place, elevation), place["latitude_deg"], place.get("altitude", 100.0)])
        others = {k: v for k, v in place.items() if k not in ("latitude_deg", "altitude")}

        def flux(x):
            return solar_flux(time=x[0], latitude_deg=x[1], altitude=x[2], **others)

        x, like = x0, None
        if library == "opti":
            like = asb.Opti().variable(onp.zeros(3))
        elif library == "torch":
            x = torch.tensor(x0)
        else:
            x = jax.numpy.asarray(x0)
        steps = onp.diag([1e-3, 1e-6, 1e-3])
        differences = [(flux(x0 + step) - flux(x0 - step)) / (2 * step[i]) for i, step in enumerate(steps)]
        gradient = onp.asarray(np.get_value(gradient_of(flux, x, like=like)), dtype=float)
        assert gradient == pytest.approx(differences, rel=1e-4, abs=1e-9), name  # Differences, by rounding of R + h


@pytest.mark.parametrize("library", ["opti", "torch", "jax"])
def test_flux_is_smooth_where_the_sun_passes_behind_the_panel(library, request):
    """
    Where the sun passes behind a vertical panel facing south-east (azimuth 120) in the afternoon, the direct light fades
    over the sun's disk: one-sided slopes in time agree, and derivatives equal central differences. With a point sun,
    the slope jumped from -0.056 W/m^2/s to -0.0003 (the diffuse light).
    """
    from scipy.optimize import brentq

    from aerosandbox.numpy._dispatch import gradient_of

    place: dict[str, Any] = dict(latitude_deg=40, day_of_year=172, panel_tilt_angle_deg=90, panel_azimuth_angle_deg=120)
    cosine = lambda t: float(power_solar._flux_parts(time=t, altitude=0.0, air_quality="typical", albedo=0.2, **place)[1])
    t = brentq(cosine, 0, 20000, xtol=1e-9)
    flux = lambda time: solar_flux(time=time, **place)
    h = 1e-4
    left, right = (flux(t) - flux(t - h)) / h, (flux(t + h) - flux(t)) / h
    assert left < -0.01
    assert right == pytest.approx(left, rel=1e-3)

    x, like = onp.array(t), None
    if library == "opti":
        like = asb.Opti().variable(0.0)
    elif library == "torch":
        x = pytest.importorskip("torch").tensor(onp.array(t))
    else:
        jax = pytest.importorskip("jax")
        request.getfixturevalue("jax_with_double_precision")
        x = jax.numpy.asarray(t)
    gradient = float(onp.asarray(np.get_value(gradient_of(flux, x, like=like)), dtype=float))
    assert gradient == pytest.approx((flux(t + 1e-3) - flux(t - 1e-3)) / 2e-3, rel=1e-5)


def test_flux_away_from_the_sun_s_disk_is_that_of_a_point_sun(monkeypatch):
    """
    Farther than the sun's radius (16') from the horizontal, from the geometric horizon and from the panel's plane, the
    flux is the same, bit for bit, as with a point sun, and within 1.4 W/m^2 of it nearer.
    """
    rng = onp.random.default_rng(0)
    n = 20_000
    place: dict[str, Any] = dict(
        latitude_deg=rng.uniform(-80, 80, n),
        day_of_year=rng.uniform(0, 365, n),
        time=rng.uniform(-43200, 43200, n),
        altitude=onp.where(rng.uniform(size=n) < 0.2, 0.0, rng.uniform(0, 25e3, n)),
        panel_azimuth_angle_deg=rng.uniform(0, 360, n),
        panel_tilt_angle_deg=rng.uniform(0, 180, n),
    )
    elevation = power_solar.solar_elevation_angle_deg(
        latitude_deg=place["latitude_deg"], day_of_year=place["day_of_year"], time=place["time"]
    )
    dip = power_solar._dip_of_horizon_deg(place["altitude"])
    _, cosine, _ = power_solar._flux_parts(**place, air_quality="typical", albedo=0.2)
    near = (
        (onp.abs(elevation) < power_solar._SUN_RADIUS)
        | (onp.abs(elevation + dip) < power_solar._SUN_RADIUS)
        | (onp.abs(cosine) < onp.radians(power_solar._SUN_RADIUS))  # Passing behind the panel
    )
    flux = solar_flux(**place)
    monkeypatch.setattr(power_solar, "_rounding_of_ramp_by_sun", lambda u: 0 * u)
    flux_of_point_sun = solar_flux(**place)
    assert onp.array_equal(flux[~near], flux_of_point_sun[~near])
    assert onp.sum(near) > 50
    # Up to the light from space, 1361 W/m^2, times the sun's radius [rad] times 2 / (3 pi), behind the panel
    assert onp.abs(flux - flux_of_point_sun)[near].max() < 1.4


@pytest.mark.parametrize("library", ["opti", "torch", "jax"])
def test_solar_energy_per_day_is_smooth_where_the_sun_first_sets(library, request):
    """
    On day 150, south of -68.87 degrees, the sun's center no longer rises above the horizon with refraction. As its
    light fades with the part of its disk that is up, the energy has no infinite slope there (the slopes by latitude
    were 77 and 1.7e7 J/m^2/deg on the two sides). At altitude 0, where the dip of the horizon has an infinite slope,
    its derivative is that from below, not NaN, so that an optimization with a bound of 0 on the altitude can use it.
    """
    import numpy as onp

    from aerosandbox.numpy._dispatch import gradient_of

    def energy(x):  # [J/m^2], of a panel facing north
        return solar_energy_per_day(
            latitude_deg=x[0], day_of_year=150, panel_tilt_angle_deg=60, altitude=x[1]
        )

    latitude = float(declination_angle_deg(150)) - 90 - 0.56
    h = 1e-4
    x0 = onp.array([latitude, 0.0])
    left = (energy(x0) - energy(x0 - [h, 0])) / h
    right = (energy(x0 + [h, 0]) - energy(x0)) / h
    assert left == pytest.approx(right, rel=1e-3)

    x, like = x0, None
    if library == "opti":
        like = asb.Opti().variable(onp.zeros(2))
    elif library == "torch":
        x = pytest.importorskip("torch").tensor(x0)
    else:
        jax = pytest.importorskip("jax")
        request.getfixturevalue("jax_with_double_precision")
        x = jax.numpy.asarray(x0)
    gradient = onp.asarray(np.get_value(gradient_of(energy, x, like=like)), dtype=float)
    from_below = (energy(x0) - energy(x0 - [0, 1e-3])) / 1e-3
    assert gradient == pytest.approx([(left + right) / 2, from_below], rel=1e-3)


if __name__ == "__main__":
    pytest.main([__file__])
