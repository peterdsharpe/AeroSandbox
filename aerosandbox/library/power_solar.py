import warnings

import aerosandbox.numpy as np
from aerosandbox._renamed import module_getattr, renamed_arguments
from aerosandbox.numpy.typing import Vectorizable
from typing import Literal
from aerosandbox.atmosphere import Atmosphere

"""
Welcome to the AeroSandbox solar energy library!

The function you're probably looking for is `solar_flux()`, which summarizes this entire module and computes the 
realized solar flux on a given surface as a function of many different parameters.
"""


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
    declination = declination_angle_deg(day_of_year)
    sdec = np.sind(declination)
    cdec = np.cosd(declination)
    slat = np.sind(latitude_deg)
    clat = np.cosd(latitude_deg)
    ctime = np.cosd(time / 86400 * 360)

    elevation = solar_elevation_angle_deg(
        latitude_deg=latitude_deg, day_of_year=day_of_year, time=time
    )
    cele = np.cosd(elevation)

    cos_azimuth = (sdec * clat - cdec * slat * ctime) / cele

    azimuth_raw = np.arccosd(_prepare_for_inverse_trig(cos_azimuth))

    is_solar_morning = np.mod(time, 86400) > 43200

    solar_azimuth_angle_deg = np.where(is_solar_morning, azimuth_raw, 360 - azimuth_raw)

    return solar_azimuth_angle_deg


@renamed_arguments
def airmass(
    *,
    solar_elevation_angle_deg: Vectorizable,
    altitude: Vectorizable = 0.0,
    method="Young",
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
    neglects refraction. It is within 25% of an integral of density along the ray.)

    Refraction also keeps the sun visible for another 0.56 degrees below the horizon, at any
    altitude. Below that, the Earth blocks the sun, and the airmass is theoretically infinite. This
    function returns 1e100 in lieu of this here.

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
    if method == "Young":

        def sea_level_airmass(elevation_angle):
            cos_zt = np.sind(elevation_angle)  # Cosine of the true zenith angle

            numerator = 1.002432 * cos_zt**2 + 0.148386 * cos_zt + 0.0096467
            denominator = (
                cos_zt**3 + 0.149864 * cos_zt**2 + 0.0102963 * cos_zt + 0.000303978
            )
            return numerator / denominator

    else:
        raise ValueError("Bad value of `method`!")

    def pressure_ratio(altitude):
        return Atmosphere(altitude=altitude).pressure() / 101325.0

    def lowest_altitude_of_ray(elevation_angle):
        # For rays that arrive from below the horizontal
        return (earth_radius + np.fmax(altitude, 0)) * np.cosd(
            elevation_angle
        ) - earth_radius

    earth_radius = 6371e3  # [m]
    refraction_at_horizon = 0.56  # [deg]

    airmass_upwards = sea_level_airmass(np.fabs(solar_elevation_angle_deg)) * (
        pressure_ratio(altitude)
    )
    airmass_downwards = (
        2
        * sea_level_airmass(0)
        * pressure_ratio(np.fmax(lowest_altitude_of_ray(solar_elevation_angle_deg), 0))
        - airmass_upwards
    )
    sun_is_visible = (
        lowest_altitude_of_ray(
            np.fmin(solar_elevation_angle_deg + refraction_at_horizon, 0)
        )
        >= 0
    )

    return np.where(
        solar_elevation_angle_deg >= 0, airmass_upwards, airmass_downwards
    ) + np.where(
        sun_is_visible,
        0,
        1e100,  # Essentially, infinity.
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
    air_quality: Literal["typical", "clean", "polluted"] = "typical",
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
        irradiation from re-scattering.)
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
            f"{', '.join(repr(key) for key in deprecated_kwargs)}, which are ignored.",
            DeprecationWarning,
            stacklevel=3,  # Past `renamed_arguments`
        )

    flux_outside_atmosphere = solar_flux_outside_atmosphere_normal(
        day_of_year=day_of_year
    )

    location = dict(latitude_deg=latitude_deg, day_of_year=day_of_year, time=time)
    solar_elevation = solar_elevation_angle_deg(**location)
    solar_azimuth = solar_azimuth_angle_deg(**location)

    relative_airmass = airmass(
        solar_elevation_angle_deg=solar_elevation,
        altitude=altitude,
    )

    # Source: "Planning and installing..." Earthscan. Full citation in docstring above.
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

    direct_normal_irradiance = (
        flux_outside_atmosphere * atmospheric_transmission_fraction
    )  # This is zero if the sun is below the horizon, since the airmass is then infinite.

    absorption_and_scattering_losses = (
        flux_outside_atmosphere - direct_normal_irradiance
    ) * np.fmax(np.sind(solar_elevation), 0)
    # Per unit of horizontal area, over which a beam from a low sun spreads out.

    scattering_losses = absorption_and_scattering_losses * (10.0 / 28.0)
    # Source: https://www.pveducation.org/pvcdrom/properties-of-sunlight/air-mass
    # Indicates that absorption and scattering happen in a 18:10 ratio, at least in AM1.5 conditions. We extrapolate
    # this to all conditions.

    panel_tilt_angle_deg = np.mod(panel_tilt_angle_deg, 360)
    fraction_of_panel_facing_sky = np.where(
        panel_tilt_angle_deg < 180,
        1 - panel_tilt_angle_deg / 180,
        -1 + panel_tilt_angle_deg / 180,
    )

    diffuse_irradiance = scattering_losses * (
        fraction_of_panel_facing_sky + albedo * (1 - fraction_of_panel_facing_sky)
    )
    # We assume that all light that is scattered out of the direct beam arrives at the panel's altitude as diffuse
    # irradiance. A horizontal panel thus never receives more than arrives at the top of the atmosphere, and the sum
    # of direct and diffuse light is within 7% of the clear-sky model of Ineichen & Perez (2002) for solar elevations
    # above 5 degrees (at sea level, with a Linke turbidity of 3; at 1600 m, with one of 2.5). This is with their
    # enhancement term for a low sun, exp(0.01 * airmass^1.8). Without it, their model gives less light at low sun
    # than this one: at sea level, by a factor of 1.1 at 15 degrees, 1.2 at 10, and 1.8 at 5.

    cosine_of_angle_between_panel_normal_and_sun = np.cosd(solar_elevation) * np.sind(
        panel_tilt_angle_deg
    ) * np.cosd(panel_azimuth_angle_deg - solar_azimuth) + np.sind(
        solar_elevation
    ) * np.cosd(panel_tilt_angle_deg)
    cosine_of_angle_between_panel_normal_and_sun = np.fmax(
        cosine_of_angle_between_panel_normal_and_sun, 0
    )  # Accounts for if you have a downwards-pointing panel while the sun is above you.

    # Source: https://www.pveducation.org/pvcdrom/properties-of-sunlight/arbitrary-orientation-and-tilt
    # Author of this code (Peter Sharpe) has manually verified correctness of this vector math.

    flux_on_panel = (
        direct_normal_irradiance * cosine_of_angle_between_panel_normal_and_sun
        + diffuse_irradiance
    )

    return flux_on_panel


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
        "Use `solar_flux()` function from this module instead and integrate, which allows far greater granularity.",
        DeprecationWarning,
        stacklevel=3,  # Past `renamed_arguments`
    )
    time = np.linspace(0, 86400, 1000)
    fluxes = solar_flux(latitude_deg=latitude_deg, day_of_year=day_of_year, time=time)
    energy_per_area = np.sum(np.trapz(fluxes) * np.diff(time))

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


__getattr__ = module_getattr(globals())  # Renamed functions by their old names, with a warning

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    # plt.switch_backend('WebAgg')

    base_color = p.palettes["categorical"][0]
    quality_colors = {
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
