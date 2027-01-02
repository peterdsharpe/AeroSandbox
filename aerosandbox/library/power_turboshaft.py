import aerosandbox.numpy as np
from aerosandbox._renamed import old_keywords
from aerosandbox.performance import OperatingPoint
from aerosandbox.numpy.typing import Vectorizable


def overall_pressure_ratio_turboshaft_technology_limit(
    mass_turboshaft: Vectorizable,
) -> Vectorizable:
    """
    Estimate the maximum-practically-achievable overall pressure ratio (OPR) of a turboshaft
    engine, as a function of its mass. A regression to historical data.

    Based on an envelope of data for both civilian and military turboshafts (including RC-scale
    turboshafts), available in: `aerosandbox/library/datasets/turbine_engines/data.xlsx`

    See study in `/AeroSandbox/studies/TurboshaftStudies/make_fit_overall_pressure_ratio.py` for
    model details.

    Parameters
    ----------
    mass_turboshaft : Vectorizable
        The mass of the turboshaft engine [kg].

    Returns
    -------
    Vectorizable
        The maximum-practically-achievable overall pressure ratio (OPR) of the turboshaft
        engine [-].
    """
    p = {
        "scl": 1.0222956615376533,
        "cen": 1.6535195257959798,
        "high": 23.957335474997656,
    }
    return np.blend(
        np.log10(mass_turboshaft) / p["scl"] - p["cen"],
        value_switch_high=p["high"],
        value_switch_low=1,
    )


def power_turboshaft(
    mass_turboshaft: Vectorizable,
    overall_pressure_ratio: Vectorizable | None = None,
) -> Vectorizable:
    """
    Estimate the maximum rated power of a turboshaft engine, given its mass. A regression to
    historical data.

    Based on data for both civilian and military turboshafts, available in:
    `aerosandbox/library/datasets/turbine_engines/data.xlsx`

    See studies in `/AeroSandbox/studies/TurboshaftStudies/make_fit_power.py` for model details.

    Parameters
    ----------
    mass_turboshaft : Vectorizable
        The mass of the turboshaft engine [kg].
    overall_pressure_ratio : Vectorizable | None
        The overall pressure ratio of the turboshaft engine [-]. If unspecified, a sensible
        default based on the technology envelope (with a 0.7x knockdown) will be used.

    Returns
    -------
    Vectorizable
        The maximum (rated takeoff) power of the turboshaft engine [W].
    """
    if overall_pressure_ratio is None:
        overall_pressure_ratio = (
            overall_pressure_ratio_turboshaft_technology_limit(mass_turboshaft) * 0.7
        )

    p = {
        "a": 1674.9411795202134,
        "OPR": 0.5090953411025091,
        "Weight [kg]": 0.9418482117552568,
    }
    return (
        p["a"]
        * mass_turboshaft ** p["Weight [kg]"]
        * overall_pressure_ratio ** p["OPR"]
    )


@old_keywords(throttle_setting="throttle")
def thermal_efficiency_turboshaft(
    mass_turboshaft: Vectorizable,
    overall_pressure_ratio: Vectorizable | None = None,
    throttle: Vectorizable = 1,
) -> Vectorizable:
    """
    Estimate the thermal efficiency of a turboshaft engine. A regression to historical data.

    Based on data for both civilian and military turboshafts, available in:
    `aerosandbox/library/datasets/turbine_engines/data.xlsx`

    See studies in `/AeroSandbox/studies/TurboshaftStudies/make_fit_thermal_efficiency.py` for model
    details.

    Thermal efficiency knockdown at partial power is based on:
    Ingmar Geiß, "Sizing of the Series Hybrid-electric Propulsion System of General Aviation
    Aircraft", 2020. PhD Thesis, University of Stuttgart. Page 18, Figure 3.2.

    Parameters
    ----------
    mass_turboshaft : Vectorizable
        The mass of the turboshaft engine [kg].
    overall_pressure_ratio : Vectorizable | None
        The overall pressure ratio of the turboshaft engine [-]. If unspecified, a sensible
        default based on the technology envelope (with a 0.7x knockdown) will be used.
    throttle : Vectorizable
        The throttle setting of the turboshaft engine [-]. 1 is full throttle, 0 is no throttle, as the
        `throttle` of `turboshaft_performance()`. Its name before version 5, `throttle_setting`, works until
        version 6, with a `DeprecationWarning`.

    Returns
    -------
    Vectorizable
        The thermal efficiency of the turboshaft engine [-].
    """
    if overall_pressure_ratio is None:
        overall_pressure_ratio = (
            overall_pressure_ratio_turboshaft_technology_limit(mass_turboshaft) * 0.7
        )

    p = {"a": 0.12721246565294902, "wcen": 2.679474077211383, "wscl": 4.10824884208311}

    ideal_efficiency = 1 - (1 / overall_pressure_ratio) ** ((1.4 - 1) / 1.4)

    thermal_efficiency_at_full_power = np.blend(
        p["a"] + (np.log10(mass_turboshaft) - p["wcen"]) / p["wscl"],
        value_switch_high=ideal_efficiency,
        value_switch_low=0,
    )

    p = {
        "B0": 0.0592,  # Modified from Geiß thesis such that B values sum to 1 by construction. Orig: 0.05658
        "B1": 2.567,
        "B2": -2.612,
        "B3": 0.9858,
    }

    thermal_efficiency_knockdown_from_partial_power = (
        p["B0"]
        + p["B1"] * throttle
        + p["B2"] * throttle**2
        + p["B3"] * throttle**3
    )

    return (
        thermal_efficiency_at_full_power
        * thermal_efficiency_knockdown_from_partial_power
    )


def turboshaft_performance(
    op_point: OperatingPoint,
    power_static: float,
    throttle: float = 1.0,
    power_specific_fuel_consumption_static: float | None = None,
) -> dict[str, float]:
    """
    Compute the shaft power and fuel flow of a turboshaft or turboprop engine in flight, from its
    rating at sea level.

    For subsonic flight, from takeoff to cruise. All inputs can be arrays or optimization variables.
    For the thrust of a turboprop, multiply the power by the efficiency of the propeller, and divide
    by the airspeed. (The exhaust jet adds a few percent, which is not included.)

    The available power is proportional to p0 / T0, the total pressure over the total temperature of
    the air. This is the rule for an engine at its limit of turbine temperature: the airflow is
    proportional to p0 / sqrt(T0), and the work per unit airflow falls with T0. The fuel consumption
    is proportional to sqrt(T) / (1 + 0.2 * Mach^2), with the temperature of the air T.

    Many turboprops are flat-rated: the gearbox limits them to less than what their turbine could do
    at sea level (their "thermodynamic power"; by a factor of 1.15 to 1.35 for the PW100 family). For
    those, give the thermodynamic power here, and limit the power yourself, as in the example. With
    the flat rating instead, the power at altitude is too low by that factor.

    Accuracy:

    * Power of the Allison XT38 in NACA's altitude wind tunnel, at the rated speed and turbine
      temperature, 5,000 to 45,000 ft, Mach 0.3 to 0.6: within 13%. The real engine lost power
      faster with altitude (from 12% too low here at 15,000 ft to 13% too high at 35,000 ft, at
      Mach 0.3), and with the temperature of the air: in air 50 K colder, it had 40% more power,
      not 20%. So on hot days, real engines may lose up to twice as much power as here. Its fuel
      consumption rose by 20 to 35% from 5,000 to 35,000 ft, unlike here and unlike that of the
      modern engines below. (NACA RM E53L18a, 1954, Table I.)

    * Two engine decks from NASA's Aviary, above the altitude where their flat rating ends. An
      engine of 4,465 hp has 1.40 to 1.49 times the power given here: a constant ratio, as
      expected for a flat-rated engine. An engine of 1,120 hp has 1.08 times the power given
      here at Mach 0.2, and 1.30 times at Mach 0.6. Fuel consumption of both at full throttle,
      relative to the static one: within 8%.

    * Fuel flow at part throttle, relative to full throttle: 6% above the first of these decks
      and 2% below the second, on average, at 30 to 70% throttle. For the PW127F at sea level
      (data by ATR), 8% below at 30% of the rated power.

    * The estimate of the static fuel consumption, for 612 engines in
      `aerosandbox/library/datasets/turbine_engines/data.xlsx`: 11% standard deviation. Recent
      engines are at the low end.

    See `/AeroSandbox/studies/EngineLapseStudies/compare_turboshaft.py` for details.

    Parameters
    ----------
    op_point : OperatingPoint
        The operating point: airspeed and atmosphere.
    power_static : float
        The maximum shaft power that the turbine of one engine allows, static at sea level [W]. The
        results are for one engine, too.
    throttle : float
        The power, as a fraction of the available power at this operating point [-]. 0 is idle.
    power_specific_fuel_consumption_static : float | None
        The fuel flow over shaft power at this power, static at sea level [kg/J]. (1 lb/(hp hr) is
        1.690e-7 kg/J.) If not given, it is estimated from the power.

    Returns
    -------
    dict[str, float]
        A dictionary with the following keys:

        - "power": The shaft power at this throttle [W].

        - "power_available": The shaft power at full throttle [W].

        - "fuel_flow": The fuel flow at this throttle [kg/s].

    Examples
    --------
    A PW127, with 3,200 hp of thermodynamic power and a gearbox limit of 2,750 hp, at 20,000 ft:

    >>> import aerosandbox as asb
    >>> import aerosandbox.tools.units as u
    >>> from aerosandbox.library.power_turboshaft import turboshaft_performance
    >>> cruise = asb.OperatingPoint(asb.Atmosphere(altitude=20000 * u.foot), velocity=140)
    >>> pw127 = dict(
    ...     power_static=3200 * u.hp,
    ...     power_specific_fuel_consumption_static=0.459 * u.lbm / u.hp / u.hour,
    ... )
    >>> power_available = turboshaft_performance(cruise, **pw127)["power_available"]
    >>> power = min(power_available, 2750 * u.hp)
    >>> engine = turboshaft_performance(cruise, **pw127, throttle=power / power_available)
    >>> print(f"{power / u.hp:.0f} hp, {engine['fuel_flow'] * 3600:.0f} kg/hr")
    1878 hp, 349 kg/hr
    """
    ram_temperature_ratio = 1 + 0.2 * op_point.mach() ** 2
    temperature_ratio = op_point.atmosphere.temperature() / 288.15

    power_available = (
        power_static
        * (op_point.total_pressure() / 101325)
        / (temperature_ratio * ram_temperature_ratio)
    )

    if power_specific_fuel_consumption_static is None:
        # Fit to the dataset; for example, 0.56 lb/(hp hr) at 1000 hp.
        power_specific_fuel_consumption_static = (
            9.47e-8 * (power_static / 745.7e3) ** -0.115
        )

    power_specific_fuel_consumption = (
        power_specific_fuel_consumption_static
        * temperature_ratio**0.5
        / ram_temperature_ratio
    )
    idle = 0.22  # Fuel flow at zero power, as a fraction of that at full throttle

    return {
        "power": throttle * power_available,
        "power_available": power_available,
        "fuel_flow": (
            (idle + (1 - idle) * throttle)
            * power_available
            * power_specific_fuel_consumption
        ),
    }


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import aerosandbox.tools.pretty_plots as p

    fig, ax = plt.subplots()
    x = np.linspace(0, 1)
    plt.plot(
        x,
        thermal_efficiency_turboshaft(1000, throttle=x)
        / thermal_efficiency_turboshaft(1000),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    p.set_ticks(0.1, 0.05, 0.1, 0.05)

    p.show_plot(
        "Turboshaft: Thermal Efficiency at Partial Power",
        "Throttle Setting [-]",
        r"Thermal Efficiency Knockdown relative to Design Point [-] $\eta / \eta_\mathrm{max}$",
    )

    ##### Do Weight/OPR Efficiency Plot #####

    fig, ax = plt.subplots()
    mass = np.geomspace(1e0, 1e4, 300)
    opr = np.geomspace(1, 100, 500)

    Mass, Opr = np.meshgrid(mass, opr)

    Mask = overall_pressure_ratio_turboshaft_technology_limit(Mass) > Opr

    cont, contf, cbar = p.contour(
        Mass,
        Opr,
        thermal_efficiency_turboshaft(Mass, Opr),
        mask=Mask,
        linelabels_format=lambda x: f"{x:.0%}",
        x_log_scale=True,
        colorbar_label="Thermal Efficiency [%]",
        cmap="turbo_r",
    )

    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    p.set_ticks(None, None, 5, 1)

    p.show_plot(
        "Turboshaft Model: Thermal Efficiency vs. Weight and OPR",
        "Engine Weight [kg]",
        "Overall Pressure Ratio [-]",
        dpi=300,
    )
