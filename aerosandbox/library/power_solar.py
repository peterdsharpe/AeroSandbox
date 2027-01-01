import warnings
from aerosandbox._callers import _user_stacklevel

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy import _unsolved
from aerosandbox._renamed import module_getattr, renamed_arguments
from aerosandbox.numpy.typing import Vectorizable
from typing import Callable, Literal
from aerosandbox.atmosphere import Atmosphere

"""
Welcome to the AeroSandbox solar energy library!

The function you're probably looking for is `solar_flux()`, which summarizes this entire module and computes the 
realized solar flux on a given surface as a function of many different parameters.
"""


_EARTH_RADIUS = 6371e3  # [m]
_REFRACTION_AT_HORIZON = 0.56  # [deg], of the sun's light by the air
# [deg], the sun's mean semidiameter, 16' (the Astronomical Almanac, whose sunrise and sunset are where the center of
# the sun is 50' below the horizon: 34' of refraction and this). It varies by 1.7% over a year.
_SUN_RADIUS = 16 / 60

# The amounts of pollution in the air of `solar_flux()`
_AirQuality = Literal["typical", "clean", "polluted"]


def _dip_of_horizon_deg(altitude: Vectorizable) -> Vectorizable:
    """
    The angle by which the horizon lies below the horizontal, for an observer at an altitude above the ground [deg]:
    arccos(R / (R + altitude)), about the square root of 2 altitude / R. Its slope is infinite at altitude 0, which
    belongs to it. Here, that slope is 0 at altitude 0, and the dip is 0 below, so that an optimization whose altitude is
    bounded at 0 gets no NaN in its derivatives there; above 0, the values are those of the formula.
    """
    ratio = _EARTH_RADIUS / (_EARTH_RADIUS + np.fmax(altitude, 0))
    is_above = ratio < 1
    return np.where(is_above, np.arccosd(np.where(is_above, ratio, 0)), 0)


def _visible_fraction_of_sun(
    solar_elevation_angle_deg: Vectorizable, altitude: Vectorizable, dip: Vectorizable | None = None
) -> Vectorizable:
    """
    The fraction of the sun's disk that is above the horizon, refraction included, as it rises or sets: of a uniform disk
    of radius `_SUN_RADIUS`, whose center has the given true elevation [deg] and lies u radii above the horizon, it is
    1/2 + (u sqrt(1 - u^2) + arcsin(u)) / pi. Its slope goes to zero at u = -1 and 1, where it meets 0 and 1, so it is
    C^1 (its curvature is infinite there, as the edge of the disk crosses the horizon). `dip` is
    `_dip_of_horizon_deg(altitude)`, if known.
    """
    if dip is None:
        dip = _dip_of_horizon_deg(altitude)
    u = (solar_elevation_angle_deg + _REFRACTION_AT_HORIZON + dip) / _SUN_RADIUS
    return _fraction_of_disk_above(u)


def _within_disk(u: Vectorizable, inside: Callable, outside: Vectorizable) -> Vectorizable:
    """
    `inside(u)` where |u| < 1, while a disk of unit radius whose center lies u above a line crosses it, and `outside`
    elsewhere (where u is 0 if it is a function of u). With numbers, `inside` is computed only for the samples within the
    disk, and not at all where none are, which is most often, as the values outside are those of the formula.
    """
    is_crossing = np.fabs(u) < 1
    if not np.is_number(u):
        return np.where(is_crossing, inside(np.where(is_crossing, u, 0)), outside)
    value = onp.where(is_crossing, 0.0, outside)
    if onp.any(is_crossing):
        value[is_crossing] = inside(onp.broadcast_to(u, value.shape)[is_crossing])
    return value


def _fraction_of_disk_above(u: Vectorizable) -> Vectorizable:
    """Of a uniform disk of unit radius whose center lies u above a straight line, the fraction above the line."""
    return _within_disk(
        u,
        lambda u: 0.5 + (u * (1 - u**2) ** 0.5 + np.arcsin(u)) / np.pi,
        np.where(u > 0, 1.0, 0.0),
    )


def _rounding_of_ramp_by_sun(u: Vectorizable) -> Vectorizable:
    """
    The mean of max(u + v, 0) over a uniform disk of unit radius, v being the height of its points above its center,
    less max(u, 0): u F(u) + 2 (1 - u^2)^(3/2) / (3 pi) - max(u, 0), with F the fraction of the disk above v = -u, which
    is (u arcsin(u) + (2 + u^2) sqrt(1 - u^2) / 3) / pi + u / 2 - max(u, 0).

    A quantity that is a ramp in the elevation of a point source, J max(e - e0, 0) near e0, becomes that plus
    J r `_rounding_of_ramp_by_sun((e - e0) / r)` for a sun of angular radius r [rad], to first order in r: the slope
    of this jumps by -1 at u = 0, which cancels the ramp's kink, and it and its slope are zero for |u| >= 1. So the sum is
    C^1, and equal to the ramp bit for bit outside the disk. At the disk's edges, it is C^2: the sum's second derivative,
    (2 / pi) sqrt(1 - u^2), goes to 0 there, and only the third is infinite. Clip the ramp by `np.where(u > 0, ...)` with
    the same u, as here, so that derivatives at u = 0 take the same side.
    """
    return _within_disk(
        u,
        lambda u: (u * np.arcsin(u) + (2 + u**2) * (1 - u**2) ** 0.5 / 3) / np.pi
        + u / 2
        - np.where(u > 0, u, 0),
        0.0,
    )


def _prepare_for_inverse_trig(x: Vectorizable) -> Vectorizable:
    """
    Ensure that a value is within the open interval (-1, 1), for use with inverse trig functions.

    This is so that if you call an inverse trig function on the result (e.g., arcsin, arccos),
    you won't get an infinity or NaN.

    Parameters
    ----------
    x : Vectorizable
        A floating-point number or an array of such. If an array, this function acts elementwise.

    Returns
    -------
    Vectorizable
        A clipped version of the number, constrained to be in the open interval (-1, 1).
    """
    return np.nextafter(1, -1) * np.clip(x, -1, 1)


def solar_flux_outside_atmosphere_normal(
    day_of_year: Vectorizable,
) -> Vectorizable:
    """
    Compute the normal solar flux at the top of the atmosphere ("Airmass 0").

    This varies due to Earth's orbital eccentricity (elliptical orbit).

    Source:
    https://www.itacanet.org/the-sun-as-a-source-of-energy/part-2-solar-energy-reaching-the-earths-surface/#2.1.-The-Solar-Constant

    Parameters
    ----------
    day_of_year : Vectorizable
        Julian day (1 == Jan. 1, 365 == Dec. 31).

    Returns
    -------
    Vectorizable
        The normal solar flux [W/m^2] at the top of the atmosphere.
    """
    return 1367 * (1 + 0.034 * np.cosd(360 * (day_of_year) / 365.25))


def declination_angle_deg(
    day_of_year: Vectorizable,
) -> Vectorizable:
    """
    Compute the solar declination angle, in degrees, as a function of day of year.

    Accounts for the Earth's obliquity.

    Source: https://www.pveducation.org/pvcdrom/properties-of-sunlight/declination-angle

    Parameters
    ----------
    day_of_year : Vectorizable
        Julian day (1 == Jan. 1, 365 == Dec. 31).

    Returns
    -------
    Vectorizable
        Solar declination angle [deg].
    """
    return -23.4398 * np.cosd(360 / 365.25 * (day_of_year + 10))


@renamed_arguments
def solar_elevation_angle_deg(
    *,
    latitude_deg: Vectorizable,
    day_of_year: Vectorizable,
    time: Vectorizable,
) -> Vectorizable:
    """
    Compute the elevation angle of the sun [degrees] for a local observer.

    Solar elevation angle is the angle between the Sun's position and the local horizon plane.
    (Solar elevation angle) = 90 deg - (solar zenith angle)

    Source: https://www.pveducation.org/pvcdrom/properties-of-sunlight/elevation-angle

    Parameters
    ----------
    latitude_deg : Vectorizable
        Local geographic latitude [degrees]. Positive for north, negative for south.
    day_of_year : Vectorizable
        Julian day (1 == Jan. 1, 365 == Dec. 31).
    time : Vectorizable
        Time after local solar noon [seconds].

    Returns
    -------
    Vectorizable
        Solar elevation angle [degrees] (angle between horizon and sun). Returns negative values
        if the sun is below the horizon.
    """
    declination = declination_angle_deg(day_of_year)

    sin_solar_elevation_angle = np.sind(declination) * np.sind(latitude_deg) + np.cosd(
        declination
    ) * np.cosd(latitude_deg) * np.cosd(time / 86400 * 360)

    solar_elevation_angle_deg = np.arcsind(
        _prepare_for_inverse_trig(sin_solar_elevation_angle)
    )  # in degrees
    return solar_elevation_angle_deg


@renamed_arguments
def solar_azimuth_angle_deg(
    *,
    latitude_deg: Vectorizable,
    day_of_year: Vectorizable,
    time: Vectorizable,
) -> Vectorizable:
    """
    Compute the azimuth angle of the sun [degrees] for a local observer.

    Source: https://www.pveducation.org/pvcdrom/properties-of-sunlight/azimuth-angle

    Parameters
    ----------
    latitude_deg : Vectorizable
        Local geographic latitude [degrees]. Positive for north, negative for south.
    day_of_year : Vectorizable
        Julian day (1 == Jan. 1, 365 == Dec. 31).
    time : Vectorizable
        Time after local solar noon [seconds].

    Returns
    -------
    Vectorizable
        Solar azimuth angle [degrees] (the compass direction from which the sunlight is coming).

        * 0 corresponds to North, 90 corresponds to East.

        * Output ranges from 0 to 360 degrees.
    """
    return _solar_azimuth_angle_deg(latitude_deg=latitude_deg, day_of_year=day_of_year, time=time)


def _solar_azimuth_angle_deg(
    *,
    latitude_deg: Vectorizable,
    day_of_year: Vectorizable,
    time: Vectorizable,
) -> Vectorizable:
    """
    `solar_azimuth_angle_deg()`: the angle of the sun's direction from north toward east, by the arctangent of its east
    and north parts, which is exact and smooth through solar noon and midnight (an arccosine of the north part had a
    slope of zero there, and an error of about 1e-6 degrees).
    """
    declination = declination_angle_deg(day_of_year)
    hour_angle = time / 86400 * 360
    east = -np.cosd(declination) * np.sind(hour_angle)
    north = np.sind(declination) * np.cosd(latitude_deg) - np.cosd(declination) * np.sind(latitude_deg) * np.cosd(
        hour_angle
    )
    return np.mod(np.arctan2d(east, north), 360)


@renamed_arguments
def airmass(
    *,
    solar_elevation_angle_deg: Vectorizable,
    altitude: Vectorizable = 0.0,
    method: Literal["Young"] = "Young",
) -> Vectorizable:
    """
    Compute the (relative) airmass as a function of the (true) solar elevation angle and altitude.

    Includes refractive (e.g. curving) effects due to atmospheric density gradient.

    Airmass is the line integral of air density along an upwards-pointed ray, extended to
    infinity. As a raw calculation of "absolute airmass", this would have units of kg/m^2. It
    varies primarily as a function of solar elevation angle and observer altitude. (Higher
    altitude means less optical absorption.) However, "airmass" usually refers to the "relative
    airmass", which is the absolute airmass of a given scenario divided by the absolute airmass
    of a reference scenario. This reference scenario is when the sun is directly overhead (solar
    elevation angle of 90 degrees) and the observer is at sea level.

    Therefore:

    * Outer space has a (relative) airmass of 0 (regardless of solar elevation angle).

    * Sea level with the sun directly overhead has a (relative) airmass of 1.

    * Sea level with the sun at the horizon has a (relative) airmass of ~31.7. (Not infinity,
      since the Earth is spherical, so the ray eventually reaches outer space.) Some models
      will say that this relative airmass at the horizon should be ~38; that is only true if
      one uses the *apparent* solar elevation angle, rather than the *true* (geometric) one.
      The discrepancy comes from the fact that light refracts (curves) as it passes through
      the atmosphere's density gradient, with the difference between true and apparent
      elevation angles reaching a maximum of 0.56 degrees at the horizon.

    Solar elevation angle is the angle between the Sun's position and the horizon.
    (Solar elevation angle) = 90 deg - (solar zenith angle)

    From high altitude, the sun can be seen below the horizontal (at 18 km, by 4.3 degrees). Its
    rays then pass through lower, denser air: they descend to a lowest point, and climb again to
    the observer. The airmass of such a ray is twice that of the horizontal ray through its lowest
    point, less that of a ray that leaves the observer at the opposite elevation angle. (This
    neglects refraction. It is within 25% of an integral of density along the ray.) Below the
    geometric horizon, the lowest point is the ground. Within the sun's radius (16') of the
    geometric horizon, it is the mean of those of the rays from the sun's disk, to first order in
    its radius, so that the airmass has no kink there (higher by up to 0.21 times the sun's
    radius times the distance to the horizon: 550 m at 24 km).

    Refraction also keeps the sun visible for another 0.56 degrees below the horizon, at any
    altitude. Below that, the Earth blocks the sun, and the airmass is theoretically infinite. This
    function returns 1e100 in lieu of this here. (`solar_flux()` takes the airmass without this
    jump, and dims the light by the part of the sun's disk that has set.)

    Sources:

    Young model: Young, A. T. 1994. Air mass and refraction. Applied Optics. 33:1108–1110.
    doi: 10.1364/AO.33.001108. Reproduced at https://en.wikipedia.org/wiki/Air_mass_(astronomy)

    Parameters
    ----------
    solar_elevation_angle_deg : Vectorizable
        Solar elevation angle [degrees] (angle between horizon and sun). Note that we use the
        true solar elevation angle, rather than the apparent one. The discrepancy comes from the
        fact that light refracts (curves) as it passes through the atmosphere's density gradient,
        with the difference between true and apparent elevation angles reaching a maximum of
        0.56 degrees at the horizon.
    altitude : Vectorizable
        Altitude of the observer [meters] above sea level.
    method
        A string that determines which model to use.

    Returns
    -------
    Vectorizable
        The relative airmass [unitless] as a function of the (true) solar elevation angle and
        observer altitude.

        * Always ranges from 0 to Infinity
    """
    if method != "Young":
        raise ValueError("Bad value of `method`!")

    sun_is_visible = (
        _lowest_altitude_of_ray(
            _unsolved.mark(  # A known kink of the solar flux
                np.fmin(solar_elevation_angle_deg + _REFRACTION_AT_HORIZON, 0), [solar_elevation_angle_deg], "airmass()", is_known=True
            ),
            altitude,
        )
        >= 0
    )

    return _airmass_of_ray(solar_elevation_angle_deg, altitude) + np.where(
        sun_is_visible,
        0,
        1e100,  # Essentially, infinity.
    )


def _lowest_altitude_of_ray(
    elevation_angle: Vectorizable, altitude: Vectorizable
) -> Vectorizable:
    """Of a straight ray that arrives from below the horizontal at an observer [m]."""
    return (_EARTH_RADIUS + np.fmax(altitude, 0)) * np.cosd(
        elevation_angle
    ) - _EARTH_RADIUS


def _sea_level_airmass(elevation_angle: Vectorizable) -> Vectorizable:
    """Young's airmass at sea level, of a true elevation angle above the horizontal [deg]."""
    cos_zt = np.sind(elevation_angle)  # Cosine of the true zenith angle

    numerator = 1.002432 * cos_zt**2 + 0.148386 * cos_zt + 0.0096467
    denominator = cos_zt**3 + 0.149864 * cos_zt**2 + 0.0102963 * cos_zt + 0.000303978
    return numerator / denominator


_SEA_LEVEL_AIRMASS_AT_HORIZON = _sea_level_airmass(0.0)


def _pressure_ratio(altitude: Vectorizable) -> Vectorizable:
    return Atmosphere(altitude=altitude).pressure() / 101325.0


def _airmass_of_ray(
    solar_elevation_angle_deg: Vectorizable,
    altitude: Vectorizable,
    dip: Vectorizable | None = None,
) -> Vectorizable:
    """
    `airmass()` by Young's model, also where the Earth blocks the sun: that of the ray that would reach the observer.
    `dip` is `_dip_of_horizon_deg(altitude)`, if known.
    """
    # The lowest point of the ray is the ground below the geometric horizon (the ray that reaches the observer from there
    # is bent by refraction to graze it), with a kink there: its slope by elevation jumps by the distance to the
    # horizon, (R + altitude) sin(dip) = sqrt(altitude (2 R + altitude)). Over the sun's disk, the lowest point is the
    # mean of those of its rays.
    is_upwards = solar_elevation_angle_deg >= 0
    if dip is None:
        dip = _dip_of_horizon_deg(altitude)
    u = (solar_elevation_angle_deg + dip) / _SUN_RADIUS
    height = np.fmax(altitude, 0)
    is_above = height > 0  # So that derivatives at altitude 0 are those from below, as those of the dip
    distance_to_horizon = np.where(
        is_above, (np.where(is_above, height, 1) * (2 * _EARTH_RADIUS + height)) ** 0.5, 0
    )
    lowest_altitude = np.where(
        is_upwards,
        altitude,
        np.where(u > 0, _lowest_altitude_of_ray(solar_elevation_angle_deg, altitude), 0),
    ) + distance_to_horizon * np.radians(_SUN_RADIUS) * _rounding_of_ramp_by_sun(u)

    if np.is_number([altitude, lowest_altitude]):
        # The pressures at both altitudes in one call, and at the lowest point only where it is not the observer's
        lowest_altitude = onp.asarray(lowest_altitude, dtype=float)
        here = onp.asarray(altitude, dtype=float)
        is_lower = onp.broadcast_to(lowest_altitude != here, lowest_altitude.shape)
        pressures = _pressure_ratio(onp.concatenate([here.ravel(), lowest_altitude[is_lower]]))
        pressure_ratio_here = pressures[: here.size].reshape(here.shape)
        pressure_ratio_lowest = onp.array(onp.broadcast_to(pressure_ratio_here, lowest_altitude.shape))
        pressure_ratio_lowest[is_lower] = pressures[here.size :]
    else:
        pressure_ratio_here = _pressure_ratio(altitude)
        pressure_ratio_lowest = _pressure_ratio(lowest_altitude)

    airmass_upwards = _sea_level_airmass(np.fabs(solar_elevation_angle_deg)) * (
        pressure_ratio_here
    )
    airmass_downwards = 2 * _SEA_LEVEL_AIRMASS_AT_HORIZON * pressure_ratio_lowest - airmass_upwards

    return np.where(
        is_upwards,
        # Where the sun's disk reaches below the geometric horizon, which dips less than its radius below 69 m
        airmass_upwards
        + 2 * _SEA_LEVEL_AIRMASS_AT_HORIZON * (pressure_ratio_lowest - pressure_ratio_here),
        airmass_downwards,
    )


@renamed_arguments
def solar_flux(
    *,
    latitude_deg: Vectorizable,
    day_of_year: Vectorizable,
    time: Vectorizable,
    altitude: Vectorizable = 0.0,
    panel_azimuth_angle_deg: Vectorizable = 0.0,
    panel_tilt_angle_deg: Vectorizable = 0.0,
    air_quality: _AirQuality = "typical",
    albedo: Vectorizable = 0.2,
    **deprecated_kwargs,
) -> Vectorizable:
    """
    Compute the solar power flux (power per unit area) on a flat (possibly tilted) panel.

    Accounts for atmospheric absorption, scattering, and re-scattering (e.g. diffuse
    illumination), all as a function of panel altitude.

    Fully vectorizable.

    Source for atmospheric absorption:

    * Planning and installing photovoltaic systems: a guide for installers, architects and
      engineers, 2nd Ed. (2008), Table 1.1, Earthscan with the International Institute for
      Environment and Development, Deutsche Gesellschaft für Sonnenenergie.
      ISBN 1-84407-442-0., accessed via
      https://en.wikipedia.org/wiki/Air_mass_(solar_energy)

    Parameters
    ----------
    latitude_deg : Vectorizable
        Local geographic latitude [degrees]. Positive for north, negative for south.
    day_of_year : Vectorizable
        The day of the year, represented in the Julian day format (i.e., 1 == Jan. 1,
        365 == Dec. 31). This accounts for seasonal variations in the sun's position in the sky.
    time : Vectorizable
        The time of day, measured as the time elapsed after local solar noon [seconds]. Should
        range from 0 to 86,400 (the number of seconds in a day). Local solar noon is the time of
        day when the sun is at its highest point in the sky, directly above the observer's local
        meridian. This is the time when the sun's rays are most directly overhead and solar flux
        is at its peak for a given location. Solar noon does not necessarily occur at exactly
        12:00 PM local standard time, as it depends on your longitude, the equation of time,
        and the time of year. (Also, don't forget to account for Daylight Savings Time, if that's
        a relevant consideration for your location and season.) Typically, local solar noon is
        +- 15 minutes from 12:00 PM local standard time.
    altitude : Vectorizable
        Altitude of the panel above sea level [meters]. This affects atmospheric absorption and
        scattering characteristics.
    panel_azimuth_angle_deg : Vectorizable
        The azimuth angle of the panel normal [degrees] (the compass direction in which the
        panel normal is tilted). Irrelevant if the panel tilt angle is 0 (e.g., the panel is
        horizontal).

        * 0 corresponds to North, 90 corresponds to East.

        * Input ranges from 0 to 360 degrees.
    panel_tilt_angle_deg : Vectorizable
        The angle between the panel normal and vertical (zenith) [degrees].

        * Note: this angle convention is different than the solar elevation angle convention!

        * A horizontal panel has a tilt angle of 0, and a vertical panel has a tilt angle of
          90 degrees.

        If the angle between the panel normal and the sun direction is ever more than 90 degrees
        (e.g. the panel is pointed the wrong way), we assume that the panel receives no direct
        irradiation. (However, it may still receive minor amounts of power due to diffuse
        irradiation from re-scattering.) Where the sun rises or sets on the panel, as where it
        crosses the horizontal and the horizon, the flux is C^1, as the light comes from the sun's
        disk (radius 16'), not a point. For the energy of a day, `solar_energy_per_day()` is
        more accurate than a sum of samples, and with numbers as fast as 250 of them.
    air_quality : Literal["typical", "clean", "polluted"]
        Indicates the amount of pollution in the air. A string, one of:

        * 'clean': Pristine atmosphere conditions.

        * 'typical': Corresponds to "rural aerosol loading" following ASTM G-173.

        * 'polluted': Urban atmosphere conditions.

        Note: in very weird edge cases, a polluted atmosphere can actually result in slightly
        higher solar flux than clean air, due to increased back-scattering. For example, imagine
        it's near sunset, with the sun in the west, and your panel normal vector points east.
        Increased pollution can, in some edge cases, result in enough increased back-scattering
        (multipathing) that you have a smidge more illumination.
    albedo : Vectorizable
        The fraction of light that hits the ground that is reflected. Affects illumination from
        re-scattering when panels are tilted. Typical values for general terrestrial surfaces
        are 0.2, which is the default here.

        * Other values, taken from the Earthscan source (citation above):

            * Grass (July, August): 0.25
            * Lawn: 0.18 - 0.23
            * Dry grass: 0.28 - 0.32
            * Milled fields: 0.26
            * Barren soil: 0.17
            * Gravel: 0.18
            * Clean concrete: 0.30
            * Eroded concrete: 0.20
            * Clean cement: 0.55
            * Asphalt: 0.15
            * Forests: 0.05 - 0.18
            * Sandy areas: 0.10 - 0.25
            * Water: Strongly dependent on incidence angle; 0.05 - 0.22
            * Fresh snow: 0.80 - 0.90
            * Old snow: 0.45 - 0.70

    Returns
    -------
    Vectorizable
        The solar power flux [W/m^2] on the panel.

        * Note: does not account for any potential reflectivity of the solar panel's coating
          itself.
    """
    if deprecated_kwargs:
        deprecated_kwarg_names = {
            "scattering",  # Scattering is now always modeled; this old on/off switch is ignored.
        }
        unrecognized_kwargs = [
            key for key in deprecated_kwargs if key not in deprecated_kwarg_names
        ]
        if unrecognized_kwargs:
            raise TypeError(
                f"solar_flux() got unexpected keyword argument(s): "
                f"{', '.join(repr(key) for key in unrecognized_kwargs)}"
            )
        warnings.warn(
            f"solar_flux() received deprecated keyword argument(s) "
            f"{', '.join(repr(key) for key in deprecated_kwargs)}, which are ignored, and work until version 6: leave them out.",
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )

    direct_normal_irradiance, cosine_of_angle_between_panel_normal_and_sun, diffuse_irradiance = _flux_parts(
        latitude_deg=latitude_deg,
        day_of_year=day_of_year,
        time=time,
        altitude=altitude,
        panel_azimuth_angle_deg=panel_azimuth_angle_deg,
        panel_tilt_angle_deg=panel_tilt_angle_deg,
        air_quality=air_quality,
        albedo=albedo,
    )
    flux_on_panel = (
        direct_normal_irradiance * _facing_part(cosine_of_angle_between_panel_normal_and_sun)
        + diffuse_irradiance
    )

    return flux_on_panel


def _facing_part(cosine: Vectorizable) -> Vectorizable:
    """
    The mean, over the sun's disk, of the cosine between the panel's normal and its points, clipped at zero where they
    are behind the panel's plane: from the cosine at the disk's center, which is the sine of its elevation above that
    plane. As the sun passes behind the panel, the clipped cosine is a ramp in that elevation, rounded by the disk as at
    the horizon (`_rounding_of_ramp_by_sun()`): C^1, and the cosine itself, or 0, bit for bit while the disk is wholly in
    front of the panel's plane, or behind it.
    """
    radius = np.radians(_SUN_RADIUS)
    u = cosine / radius
    return np.where(u > 0, cosine, 0) + radius * _rounding_of_ramp_by_sun(u)


def _flux_parts(
    *,
    latitude_deg: Vectorizable,
    day_of_year: Vectorizable,
    time: Vectorizable,
    altitude: Vectorizable,
    panel_azimuth_angle_deg: Vectorizable,
    panel_tilt_angle_deg: Vectorizable,
    air_quality: _AirQuality,
    albedo: Vectorizable,
) -> tuple:
    """
    The parts of `solar_flux()`: the direct normal irradiance [W/m^2] (zero where the sun is hidden), the cosine of the
    angle between the panel's normal and the sun (negative where the sun is behind the panel), and the diffuse
    irradiance on the panel [W/m^2].
    """
    flux_outside_atmosphere = solar_flux_outside_atmosphere_normal(
        day_of_year=day_of_year
    )

    location = dict(latitude_deg=latitude_deg, day_of_year=day_of_year, time=time)
    solar_elevation = solar_elevation_angle_deg(**location)
    solar_azimuth = _solar_azimuth_angle_deg(**location)

    dip = _dip_of_horizon_deg(altitude)
    direct_normal_irradiance = _direct_normal_irradiance(
        solar_elevation, flux_outside_atmosphere, altitude, dip, air_quality
    )  # This is zero once the sun has set below the horizon, refraction included.
    diffuse_irradiance = _diffuse_irradiance(
        solar_elevation, direct_normal_irradiance, flux_outside_atmosphere, panel_tilt_angle_deg, albedo
    )

    cosine_of_angle_between_panel_normal_and_sun = np.cosd(solar_elevation) * np.sind(
        panel_tilt_angle_deg
    ) * np.cosd(panel_azimuth_angle_deg - solar_azimuth) + np.sind(
        solar_elevation
    ) * np.cosd(panel_tilt_angle_deg)
    # Source: https://www.pveducation.org/pvcdrom/properties-of-sunlight/arbitrary-orientation-and-tilt
    # Author of this code (Peter Sharpe) has manually verified correctness of this vector math.

    return (
        direct_normal_irradiance,
        cosine_of_angle_between_panel_normal_and_sun,
        diffuse_irradiance,
    )


def _direct_normal_irradiance(
    solar_elevation: Vectorizable,
    flux_outside_atmosphere: Vectorizable,
    altitude: Vectorizable,
    dip: Vectorizable,
    air_quality: _AirQuality,
) -> Vectorizable:
    """
    Of `_flux_parts()`: the direct normal irradiance [W/m^2] at a true solar elevation [deg], from the flux outside the
    atmosphere, with `dip` as `_dip_of_horizon_deg(altitude)`.
    """
    relative_airmass = _airmass_of_ray(solar_elevation, altitude, dip)

    # Source: "Planning and installing..." Earthscan. Full citation in the docstring of `solar_flux()`.
    if air_quality == "typical":
        atmospheric_transmission_fraction = 0.70 ** (relative_airmass**0.678)
    elif air_quality == "clean":
        atmospheric_transmission_fraction = 0.76 ** (relative_airmass**0.618)
    elif air_quality == "polluted":
        atmospheric_transmission_fraction = 0.56 ** (relative_airmass**0.715)
    else:
        raise ValueError(
            f"{air_quality=!r} is not a valid option. "
            f"Valid options are: 'typical', 'clean', 'polluted'."
        )

    return (
        flux_outside_atmosphere
        * atmospheric_transmission_fraction
        * _visible_fraction_of_sun(solar_elevation, altitude, dip)
    )


def _diffuse_irradiance(
    solar_elevation: Vectorizable,
    direct_normal_irradiance: Vectorizable,
    flux_outside_atmosphere: Vectorizable,
    panel_tilt_angle_deg: Vectorizable,
    albedo: Vectorizable,
) -> Vectorizable:
    """Of `_flux_parts()`: the diffuse irradiance on the panel [W/m^2], from the light scattered out of the direct beam."""
    u = solar_elevation / _SUN_RADIUS
    absorption_and_scattering_losses = (flux_outside_atmosphere - direct_normal_irradiance) * (
        _unsolved.mark(  # A known kink of the solar flux, at sunrise
            np.where(u > 0, np.sind(solar_elevation), 0), [u, solar_elevation], "solar_flux()", is_known=True
        )
        + np.radians(_SUN_RADIUS) * _rounding_of_ramp_by_sun(u)
    )
    # Per unit of horizontal area, over which a beam from a low sun spreads out: the sine of the elevation of the sun's
    # disk, as a mean over its part above the horizontal. While the disk crosses it, this adds up to 0.5 W/m^2 to the
    # diffuse light (at a true elevation of 0, at sea level), and it starts where the disk's top rises above it, 16'
    # before the center, rather than with a kink.

    scattering_losses = absorption_and_scattering_losses * (10.0 / 28.0)
    # Source: https://www.pveducation.org/pvcdrom/properties-of-sunlight/air-mass
    # Indicates that absorption and scattering happen in a 18:10 ratio, at least in AM1.5 conditions. We extrapolate
    # this to all conditions.

    fraction_of_panel_facing_sky = (1 + np.cosd(panel_tilt_angle_deg)) / 2
    # The view factor from a tilted panel to a uniformly bright sky (Liu & Jordan, 1963).

    diffuse_irradiance = scattering_losses * (
        fraction_of_panel_facing_sky + albedo * (1 - fraction_of_panel_facing_sky)
    )
    # We assume that all light that is scattered out of the direct beam arrives at the panel's altitude as diffuse
    # irradiance. A horizontal panel thus never receives more than arrives at the top of the atmosphere, and the sum
    # of direct and diffuse light is within 7% of the clear-sky model of Ineichen & Perez (2002) for solar elevations
    # above 5 degrees (at sea level, with a Linke turbidity of 3; at 1600 m, with one of 2.5). This is with their
    # enhancement term for a low sun, exp(0.01 * airmass^1.8). Without it, their model gives less light at low sun
    # than this one: at sea level, by a factor of 1.1 at 15 degrees, 1.2 at 10, and 1.8 at 5.

    return diffuse_irradiance


_NODES, _WEIGHTS = onp.polynomial.legendre.leggauss(24)  # On [-1, 1]


@renamed_arguments
def solar_energy_per_day(
    *,
    latitude_deg: Vectorizable,
    day_of_year: Vectorizable,
    altitude: Vectorizable = 0.0,
    panel_azimuth_angle_deg: Vectorizable = 0.0,
    panel_tilt_angle_deg: Vectorizable = 0.0,
    air_quality: _AirQuality = "typical",
    albedo: Vectorizable = 0.2,
) -> Vectorizable:
    """
    Compute the solar energy per unit area [J/m^2] that a flat (possibly tilted) panel receives in one day: the integral
    of `solar_flux()` over a full turn of the Earth, with the day of the year held. The parameters are those of
    `solar_flux()`.

    The flux on the panel is C^1 in time, but not C^2 where the sun rises or sets on the panel, and on the horizon, so
    that an integral by samples of `solar_flux()` converges slowly. Here, the times where the sun's disk passes the
    panel's plane are found in closed form, as the angle between the panel and the sun has a cosine A + B cos(h) +
    C sin(h) in the hour angle h, and the sun's elevation one of A' + B' cos(h). Between these times, and those where
    the sun crosses the horizon, the flux is smooth, and Gauss-Legendre quadrature of it with 24 nodes on each piece
    is within about 1e-8 of the energy (the median of random places, days and panels), and
    3e-6 at most, where the sun lingers below the horizontal of a high panel near the poles (its light then passes
    lower air, whose pressure is a cubic spline in altitude), and 5e-6 for a panel that faces down, whose light comes
    mostly while the sun sets. So the energy is smooth in all parameters, for optimizers,
    as its derivatives are those of the quadrature: the moving ends add no kinks, since the direct light on the panel is
    zero where the sun has set on it, and continues on the next piece where the disk starts to pass its plane, and the
    diffuse light where the top of the sun's disk crosses the horizontal
    (the diffuse light has pieces of its own while the disk crosses it). The direct light fades smoothly as the sun's
    disk sets below the horizon (refraction included), and is zero where it has set, which is an end of pieces too.
    Exceptions, from the flux model itself: the horizon dips by about
    the square root of the altitude, so at altitude 0 the slope in altitude is infinite from above (its derivative
    there is that from below, without the dip, so that a bound of 0 on the altitude gives no NaN). Where the panel
    starts to turn its back to the sun at some time of the day, and where the sun's disk first touches the horizon
    on a day (near the polar nights and days), the energy is C^1, not C^2, as the integral of a clipped cosine is. At
    the poles, the hour angle is not defined.

    A trapezoidal sum of 250 samples of `solar_flux()` over the day is off by about 1e-5 of the energy (the median of
    random places, days and panels), and up to 1e-2, and its second derivatives vary sharply wherever the sun rises or
    sets on the panel or the horizon at a sample. With numbers, this takes about as long as those samples, as it
    evaluates the flux only on the pieces that are not empty. In an optimization, all 22 pieces of 24 nodes move with
    the variables, so its derivatives take about 3 times as long as those of 250 samples. Use it rather than a sum of
    samples, unless the time series is needed, as for the charge of a battery.

    Returns
    -------
    Vectorizable
        The solar energy per unit area [J/m^2] on the panel in one day.
    """
    declination = declination_angle_deg(day_of_year)
    sin_dec, cos_dec = np.sind(declination), np.cosd(declination)
    sin_lat, cos_lat = np.sind(latitude_deg), np.cosd(latitude_deg)
    sin_tilt, cos_tilt = np.sind(panel_tilt_angle_deg), np.cosd(panel_tilt_angle_deg)
    sin_az, cos_az = np.sind(panel_azimuth_angle_deg), np.cosd(panel_azimuth_angle_deg)

    def half_width(a, b, level):
        """Of the arc of hour angles, about h = 0, where a + b cos(h) > level, with b >= 0 [rad]."""
        return np.arccos(_prepare_for_inverse_trig((level - a) / b))

    # The sun's elevation, sin(e) = a + b cos(h), above the horizon, the geometric horizon of an observer above the
    # ground (below which `airmass()` takes the rays that pass below the observer), and where the sun's disk has set
    # below the horizon with refraction. (Where its top edge starts to set, the flux is C^1 in time. A piece of its own
    # would cost 15% more, and change the energy by 1e-8 of a day's mostly, 5e-6 for a panel facing down at 1 km, whose
    # light comes mostly at sunrise and sunset: 0.3 J/m^2.)
    a, b = sin_dec * sin_lat, cos_dec * cos_lat
    dip = _dip_of_horizon_deg(altitude)
    up, geometric, down = (
        half_width(a, b, np.sind(e))
        for e in (0 * dip, -dip, -dip - _REFRACTION_AT_HORIZON - _SUN_RADIUS)
    )
    starts = [-up, up, -geometric, geometric, -down]
    stops = [up, geometric, -up, down, -geometric]

    # The cosine between the panel's normal (east, north, up) and the sun, A + B cos(h) + C sin(h), is above the sun's
    # radius r [rad] on the arc of half-width `facing` about `center` (and its copies a turn before and after), so that
    # the sun's disk is wholly in front of the panel. On the bands between `facing` and `edge`, where it is within -r
    # and r, it is rounded by the disk (`_facing_part()`): with pieces of their own, within the sun's whole arc above
    # the horizon, as the light on them is small (1e-6 of a day's, typically).
    A = sin_dec * (sin_tilt * cos_az * cos_lat + cos_tilt * sin_lat)
    B = cos_dec * (cos_tilt * cos_lat - sin_tilt * cos_az * sin_lat)
    C = -cos_dec * sin_tilt * sin_az
    amplitude = (B**2 + C**2) ** 0.5
    center = np.arctan2(C, B)
    radius = np.radians(_SUN_RADIUS)
    facing, edge = (np.arccos(_prepare_for_inverse_trig((level - A) / amplitude)) for level in (radius, -radius))

    lows, highs = [], []
    for start, stop in zip(starts, stops):
        for turn in (-2 * np.pi, 0, 2 * np.pi):
            lows.append(np.fmax(start, center - facing + turn))
            highs.append(np.fmin(stop, center + facing + turn))
    for low, high, turn in ((center - edge, center - facing, 2 * np.pi), (center + facing, center + edge, -2 * np.pi)):
        for turn in (0, turn):  # The copies that can reach the hours from -pi to pi
            lows.append(np.fmax(-down, low + turn))
            highs.append(np.fmin(down, high + turn))
    # The diffuse light, while the sun's disk is above the horizontal, as it rises, is up, and sets
    top_up, bottom_up = (half_width(a, b, np.sind(e)) for e in (-_SUN_RADIUS, _SUN_RADIUS))
    lows.extend([-top_up, -bottom_up, bottom_up])
    highs.extend([-bottom_up, bottom_up, top_up])
    try:
        lows, highs = np.stack(lows, axis=-1), np.stack(highs, axis=-1)
    except (ValueError, TypeError, RuntimeError):  # Ends that depend on less than the batch: to the shape of all
        shape = onp.broadcast_shapes(*(np.shape(x) for x in lows + highs))
        lows, highs = (np.stack([x * np.ones(shape) for x in ends], axis=-1) for ends in (lows, highs))
    widths = np.fmax(highs - lows, 0)  # At 0, a neighbouring piece takes up the end, or the flux there is zero
    hours = (lows + highs)[..., None] / 2 + widths[..., None] / 2 * _NODES  # [..., piece, node]
    cos_hours = np.cos(hours)

    def per_node(x):
        return np.asarray(x)[..., None, None]

    def light(cos_hours, a, b, outside, altitude, dip):
        """The sun's elevation [deg] and the direct normal irradiance [W/m^2] at these nodes, as in `solar_flux()`."""
        elevation = np.arcsind(_prepare_for_inverse_trig(a + b * cos_hours))
        return elevation, _direct_normal_irradiance(elevation, outside, altitude, dip, air_quality)

    outside = solar_flux_outside_atmosphere_normal(day_of_year)
    point = (a, b, outside, altitude, dip)
    if np.is_number([hours, *point]):
        # Only at the nodes of the pieces of nonzero width, which are few for most panels, as the others weigh nothing
        is_used = onp.broadcast_to((widths > 0)[..., None], hours.shape)
        elevation, direct = onp.full(hours.shape, -90.0), onp.zeros(hours.shape)
        elevation[is_used], direct[is_used] = light(
            cos_hours[is_used], *(onp.broadcast_to(per_node(x), hours.shape)[is_used] for x in point)
        )
    else:
        elevation, direct = light(cos_hours, *map(per_node, point))
    diffuse = _diffuse_irradiance(
        elevation[..., -3:, :], direct[..., -3:, :], per_node(outside), per_node(panel_tilt_angle_deg), per_node(albedo)
    )
    cosine = per_node(A) + per_node(B) * cos_hours[..., :19, :] + per_node(C) * np.sin(hours[..., :19, :])
    sums = np.sum(_WEIGHTS * direct[..., :15, :] * cosine[..., :15, :], axis=-1)  # [..., piece]
    band_sums = np.sum(_WEIGHTS * direct[..., 15:19, :] * _facing_part(cosine[..., 15:19, :]), axis=-1)
    diffuse_sums = np.sum(_WEIGHTS * diffuse, axis=-1)
    integral = (
        np.sum(widths[..., :15] / 2 * sums, axis=-1)
        + np.sum(widths[..., 15:19] / 2 * band_sums, axis=-1)
        + np.sum(widths[..., -3:] / 2 * diffuse_sums, axis=-1)
    )
    return integral * (86400 / (2 * np.pi))


@renamed_arguments
def peak_sun_hours_per_day_on_horizontal(
    *, latitude_deg: Vectorizable, day_of_year: Vectorizable
) -> Vectorizable:
    """
    Compute how many hours of equivalent peak sun you get per day.

    Deprecated: use the `solar_flux()` function instead and integrate,
    which allows far greater granularity.

    Parameters
    ----------
    latitude_deg : Vectorizable
        Latitude [degrees].
    day_of_year : Vectorizable
        Julian day (1 == Jan. 1, 365 == Dec. 31).

    Returns
    -------
    Vectorizable
        Duration of equivalent peak sun per day [hours].
    """
    import warnings

    warnings.warn(
        "`peak_sun_hours_per_day_on_horizontal()` is deprecated and works until version 6. Integrate `solar_flux()` "
        "over the day instead, which allows far greater granularity.",
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )
    time = np.linspace(0, 86400, 1000)  # Along a last axis, after those of a batch
    fluxes = solar_flux(
        latitude_deg=np.asarray(latitude_deg)[..., None], day_of_year=np.asarray(day_of_year)[..., None], time=time
    )
    energy_per_area = np.sum((fluxes[..., 1:] + fluxes[..., :-1]) / 2 * np.diff(time), axis=-1)

    duration_of_equivalent_peak_sun = energy_per_area / solar_flux(
        latitude_deg=latitude_deg, day_of_year=day_of_year, time=0.0
    )

    sun_hours = duration_of_equivalent_peak_sun / 3600

    return sun_hours


@renamed_arguments
def length_day(
    *, latitude_deg: Vectorizable, day_of_year: Vectorizable
) -> Vectorizable:
    """
    Give the duration where the sun is above the horizon on a given day.

    Parameters
    ----------
    latitude_deg : Vectorizable
        Local geographic latitude [degrees]. Positive for north, negative for south.
    day_of_year : Vectorizable
        Julian day (1 == Jan. 1, 365 == Dec. 31).

    Returns
    -------
    Vectorizable
        The duration where the sun is above the horizon on a given day [seconds].
    """
    dec = declination_angle_deg(day_of_year)

    constant = (
        -np.sind(dec) * np.sind(latitude_deg) / (np.cosd(dec) * np.cosd(latitude_deg))
    )

    sun_time_nondim = 2 * np.arccos(_prepare_for_inverse_trig(constant))
    sun_time = sun_time_nondim / (2 * np.pi) * 86400

    return sun_time


def mass_MPPT(power: Vectorizable) -> Vectorizable:
    """
    Estimate the mass of a Maximum Power Point Tracking (MPPT) unit for solar energy collection.

    Based on regressions at AeroSandbox/studies/SolarMPPTMasses.

    Parameters
    ----------
    power : Vectorizable
        Power of MPPT [watts].

    Returns
    -------
    Vectorizable
        Estimated MPPT mass [kg].
    """
    constant = 0.066343
    exponent = 0.515140
    return constant * power**exponent


__getattr__ = module_getattr(
    globals(),
    gone={
        "solar_flux_on_horizontal": "Use `solar_flux(latitude_deg=..., day_of_year=..., time=..., altitude=...)`, whose "
        "panel is horizontal by default. Give the `altitude`: it defaults to 0, sea level, where less sunlight arrives.",
    },
)

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    # plt.switch_backend('WebAgg')

    base_color = p.palettes["categorical"][0]
    quality_colors: dict[_AirQuality, tuple[float, float, float]] = {
        "clean": p.adjust_lightness(base_color, amount=1.2),
        "typical": p.adjust_lightness(base_color, amount=0.7),
        "polluted": p.adjust_lightness(base_color, amount=0.2),
    }

    ##### Plot solar_flux() over the course of a day
    time = np.linspace(0, 86400, 86401)
    hour = time / 3600

    base_kwargs = dict(
        latitude_deg=23.5,
        day_of_year=172,
        time=time,
    )

    fig, ax = plt.subplots(2, 1, figsize=(7, 6.5))
    plt.sca(ax[0])
    plt.title(
        "Solar Flux on a Horizontal Surface Over A Day\n(Tropic of Cancer, Summer Solstice, Sea Level)"
    )
    for q in quality_colors.keys():
        plt.plot(
            hour,
            solar_flux(**base_kwargs, air_quality=q),
            color=quality_colors[q],
            label=f"ASB Model: {q.capitalize()} air",
        )

    plt.sca(ax[1])
    plt.title(
        "Solar Flux on a Sun-Tracking Surface Over A Day\n(Tropic of Cancer, Summer Solstice, Sea Level)"
    )
    for q in quality_colors.keys():
        plt.plot(
            hour,
            solar_flux(
                **base_kwargs,
                panel_tilt_angle_deg=90 - solar_elevation_angle_deg(**base_kwargs),
                panel_azimuth_angle_deg=solar_azimuth_angle_deg(**base_kwargs),
                air_quality=q,
            ),
            color=quality_colors[q],
            label=f"ASB Model: {q.capitalize()} air",
        )

    for a in ax:
        plt.sca(a)
        plt.xlabel("Time after Local Solar Noon [hours]")
        plt.ylabel("Solar Flux [$W/m^2$]")
        plt.xlim(0, 24)
        plt.ylim(-10, 1200)
        p.set_ticks(3, 0.5, 200, 50)

    plt.sca(ax[0])
    p.show_plot()

    ##### Plot solar_flux() as a function of elevation angle, and compare to data to validate.
    # Source: Ed. (2008), Table 1.1, Earthscan with the International Institute for Environment and Development, Deutsche Gesellschaft für Sonnenenergie. ISBN 1-84407-442-0.
    # Via: https://en.wikipedia.org/wiki/Air_mass_(solar_energy)#Solar_intensity

    # Values here give lower and upper bounds for measured solar flux on a typical clear day, varying primarily due
    # to pollution.
    raw_data = """\
z [deg],AM [-],Solar Flux Lower Bound [W/m^2],Solar Flux Upper Bound [W/m^2]
0,1,840,1130
23,1.09,800,1110
30,1.15,780,1100
45,1.41,710,1060
48.2,1.5,680,1050
60,2,560,970
70,2.9,430,880
75,3.8,330,800
80,5.6,200,660
85,10,85,480
90,38,6,34
"""
    import pandas as pd
    from io import StringIO

    delimiter = "\t"
    df = pd.read_csv(StringIO(raw_data), delimiter=",")
    df["Solar Flux [W/m^2]"] = (
        df["Solar Flux Lower Bound [W/m^2]"] + df["Solar Flux Upper Bound [W/m^2]"]
    ) / 2

    fluxes = solar_flux(
        **base_kwargs,
        panel_tilt_angle_deg=90 - solar_elevation_angle_deg(**base_kwargs),
        panel_azimuth_angle_deg=solar_azimuth_angle_deg(**base_kwargs),
        air_quality="typical",
    )
    elevations = solar_elevation_angle_deg(**base_kwargs)

    fig, ax = plt.subplots()
    for q in quality_colors.keys():
        plt.plot(
            solar_elevation_angle_deg(**base_kwargs),
            solar_flux(
                **base_kwargs,
                panel_tilt_angle_deg=90 - solar_elevation_angle_deg(**base_kwargs),
                panel_azimuth_angle_deg=solar_azimuth_angle_deg(**base_kwargs),
                air_quality=q,
            ),
            color=quality_colors[q],
            label=f"ASB Model: {q.capitalize()} air",
            zorder=3,
        )

    data_color = p.palettes["categorical"][1]

    plt.fill_between(
        x=90 - df["z [deg]"].values,
        y1=df["Solar Flux Lower Bound [W/m^2]"],
        y2=df["Solar Flux Upper Bound [W/m^2]"],
        color=data_color,
        alpha=0.4,
        label="Experimental Data Range\n(due to Pollution)",
        zorder=2.9,
    )
    for d in ["Lower", "Upper"]:
        plt.plot(
            90 - df["z [deg]"].values,
            df[f"Solar Flux {d} Bound [W/m^2]"],
            ".",
            color=data_color,
            alpha=0.7,
            zorder=2.95,
        )

    plt.annotate(
        text='Data: "Planning and Installing Photovoltaic Systems".\nEarthscan (2008), ISBN 1-84407-442-0.',
        xy=(0.02, 0.98),
        xycoords="axes fraction",
        ha="left",
        va="top",
        fontsize=9,
    )
    plt.xlim(-5, 90)
    p.set_ticks(15, 5, 200, 50)

    p.show_plot(
        "Sun Position vs. Solar Flux on a Sun-Tracking Surface",
        "Solar Elevation Angle [deg]",
        "Solar Flux [$W/m^2$]",
    )
