import aerosandbox.numpy as np
from aerosandbox.performance import OperatingPoint

# Fit of `thrust_turbofan()`: thrust [N] = a * (mass [kg]) ** w
_thrust_from_mass_fit = {"a": 71.88451016206513, "w": 0.9353861810025565}


def thrust_turbofan(
    mass_turbofan: float,
) -> float:
    """
    Estimate the maximum rated dry thrust of a turbofan engine. A regression to historical data.

    Based on data for both civilian and military turbofans, available in:
    `aerosandbox/library/datasets/turbine_engines/data.xlsx`

    Applicable to both turbojets and turbofans, and with sizes ranging from micro-turbines
    (<1 kg) to large transport aircraft turbofans.

    See studies in `/AeroSandbox/studies/TurbojetStudies/make_fit_thrust.py` for model details.

    Parameters
    ----------
    mass_turbofan : float
        The mass of the turbofan engine [kg].

    Returns
    -------
    float
        The maximum (rated takeoff) dry thrust of the turbofan engine [N].
    """
    p = _thrust_from_mass_fit

    return p["a"] * mass_turbofan ** p["w"]


def thrust_specific_fuel_consumption_turbofan(
    mass_turbofan: float,
    bypass_ratio: float,
) -> float:
    """
    Estimate the thrust-specific fuel consumption (TSFC) of a turbofan engine. A regression to
    historical data.

    Based on data for both civilian and military turbofans, available in:
    `aerosandbox/library/datasets/turbine_engines/data.xlsx`

    Applicable to both turbojets and turbofans, and with sizes ranging from micro-turbines
    (<1 kg) to large transport aircraft turbofans.

    See studies in `/AeroSandbox/studies/TurbojetStudies/make_fit_tsfc.py` for model details.

    Parameters
    ----------
    mass_turbofan : float
        The mass of the turbofan engine [kg].
    bypass_ratio : float
        The bypass ratio (BPR) of the turbofan engine [-].

    Returns
    -------
    float
        The thrust-specific fuel consumption (TSFC) of the turbofan engine.
    """
    p = {
        "a": 3.2916082331121034e-05,
        "Weight [kg]": -0.07792863839756586,
        "BPR": -0.3438158689838915,
        "BPR2": 0.29880079602955967,
    }

    return (
        p["a"]
        * mass_turbofan ** p["Weight [kg]"]
        * (bypass_ratio + p["BPR2"]) ** p["BPR"]
    )


def turbofan_performance(
    op_point: OperatingPoint,
    thrust_static: float,
    bypass_ratio: float,
    throttle: float = 1.0,
    thrust_specific_fuel_consumption_static: float | None = None,
) -> dict[str, float]:
    """
    Compute the thrust and fuel flow of a turbofan in flight, from its rating at sea level.

    For subsonic turbofans without afterburner (up to about Mach 0.9), with bypass ratios from about
    0.7 to 13, from takeoff to cruise. All inputs can be arrays or optimization variables.

    The available thrust is that of a jet with a constant pressure ratio, minus the ram drag. The
    static jet velocity follows from the bypass ratio. The thrust is proportional to the total
    pressure of the air, as in Mattingly's model, except that engines are limited to their rating
    near sea level, and so give up to 29% more than that higher up. The fuel consumption is
    proportional to sqrt(T) * (1 + k * Mach), again as in Mattingly's model, but here k follows from
    the bypass ratio.

    Accuracy (mean error, and standard deviation):

        * Cruise thrust of 118 turbofans in `aerosandbox/library/datasets/turbine_engines/data.xlsx`
          (Mach 0.5 to 0.85, 20,000 to 40,000 ft): +3%, 14%. By family: CFM56 0%, 12%; CF6 -1%, 6%;
          GE90 +1%, 7%; JT8D +3%, 4%; JT9D -2%, 3%; RB211 and Tay +5%, 6%; Spey +13%, 7%; TFE731
          -17%, 3%; PW2000 +32%, 7%; Trent +46%, 12%; PW4098
          (one engine) +53%.

          Most of this scatter comes from the ratings: members of a family often have the same
          thrust in cruise, but not at takeoff. If you know the available thrust in cruise, scale
          `thrust_static` to match it, and limit the takeoff thrust to the rating yourself.

        * Cruise fuel consumption of 83 of these engines, given the static one: +1%, 6%. Of two
          families that were not used to fit the constants: V2500 +5%, CF34-3 -10%.
          With the static fuel consumption estimated from thrust and bypass ratio (the default), for
          108 engines: 0%, 9%, at worst 28% too high.

        * Five engine decks from NASA's Aviary, from takeoff to cruise: the thrust of each has a mean
          error of -11% to +4%, and a standard deviation of 2 to 7%. Fuel consumption, given the
          static one: -2% to +1%, and 1 to 4%. The bypass ratios of these engines are not published;
          they were estimated from the thrust per unit airflow with this model, as 7 to 16.

        * Fuel flow at part throttle, for these decks, and for the 322 turbofans of the ICAO engine
          emissions databank when static: 5% at 30% throttle and more. Below, up to about 15%.

    For comparison, Mattingly's thrust model for high bypass ratios, which does not depend on the
    bypass ratio, has a mean error of -9% and a standard deviation of 15% for the same cruise
    thrusts (JT8D: -19%, 2%).

    Not included: bleed air, power for accessories, and the losses of an installed inlet and nozzle.

    Sources:

        * Form of the model: Mattingly, Heiser, and Pratt, "Aircraft Engine Design", 2nd Ed., 2002,
          Section 2.3.2 (thrust) and Section 3.3.2 (fuel consumption).

        * Constants: fits to the data above.

    See `/AeroSandbox/studies/EngineLapseStudies/compare_turbofan.py` for details.

    Parameters
    ----------
    op_point : OperatingPoint
        The operating point: airspeed and atmosphere. If the air is warmer than ISA + 15 K, the
        available thrust falls by about 1% per Kelvin beyond that (the usual flat rating).
    thrust_static : float
        The rated takeoff thrust of one engine, static at sea level [N]. The results are for one
        engine, too.
    bypass_ratio : float
        The bypass ratio (BPR) [-].
    throttle : float
        The thrust, as a fraction of the available thrust at this operating point [-]. 0 is idle.
    thrust_specific_fuel_consumption_static : float | None
        The thrust-specific fuel consumption (TSFC) at the rated takeoff thrust, static at sea level
        [kg/(N s)]. (1 lb/(lbf hr) is 2.833e-5 kg/(N s).) If not given, it is estimated with
        `thrust_specific_fuel_consumption_turbofan()`.

    Returns
    -------
    dict[str, float]
        A dictionary with the following keys:

        - "thrust": The thrust at this throttle [N].

        - "thrust_available": The thrust at full throttle [N].

        - "fuel_flow": The fuel flow at this throttle [kg/s].

    Examples
    --------
    A CFM56-7B27, in cruise at Mach 0.785 and 35,000 ft, with a thrust of 20 kN:

    >>> import aerosandbox as asb
    >>> import aerosandbox.tools.units as u
    >>> from aerosandbox.library.propulsion_turbofan import turbofan_performance
    >>> atmosphere = asb.Atmosphere(altitude=35000 * u.foot)
    >>> cruise = asb.OperatingPoint(atmosphere, velocity=0.785 * atmosphere.speed_of_sound())
    >>> cfm56 = dict(thrust_static=121.4e3, bypass_ratio=5.1)
    >>> thrust_available = turbofan_performance(cruise, **cfm56)["thrust_available"]
    >>> engine = turbofan_performance(cruise, **cfm56, throttle=20e3 / thrust_available)
    >>> print(f"{thrust_available / 1e3:.1f} kN, {engine['fuel_flow'] * 3600:.0f} kg/hr")
    26.6 kN, 1228 kg/hr
    """
    mach = op_point.mach()
    ram_temperature_ratio = 1 + 0.2 * mach**2
    temperature = op_point.atmosphere.temperature()

    # Velocity of the jet when static (which is the thrust per unit airflow), over the speed of sound
    jet_mach = 1.80 * (1 + bypass_ratio) ** -0.37

    ### Thrust over total pressure, relative to static: jet velocity at a constant pressure ratio of
    ### the engine, with a jet 1.2 times as hot as by compression alone; minus the flight velocity.
    expansion = jet_mach**2 / (5 * 1.2)  # Temperature drop in the jet, relative
    jet_velocity_ratio = (
        (1 - (1 - expansion) / ram_temperature_ratio) / expansion
    ) ** 0.5
    thrust_ratio = jet_velocity_ratio - mach / (ram_temperature_ratio**0.5 * jet_mach)

    ### Limits of the engine
    pressure_ratio = op_point.atmosphere.pressure() / 101325
    rating_limit = 1 + 0.29 * (1 - pressure_ratio**2)

    temperature_flat_rating = (
        temperature - op_point.atmosphere.temperature_deviation
    ) + 15
    hot_day_limit = (
        np.softmax(temperature, temperature_flat_rating, softness=2)
        / temperature_flat_rating
    ) ** -2.7

    thrust_available = (
        thrust_static
        * (op_point.total_pressure() / 101325)
        * thrust_ratio
        * rating_limit
        * hot_day_limit
    )

    ### Fuel flow
    if thrust_specific_fuel_consumption_static is None:
        p = _thrust_from_mass_fit
        thrust_specific_fuel_consumption_static = (
            thrust_specific_fuel_consumption_turbofan(
                mass_turbofan=(thrust_static / p["a"]) ** (1 / p["w"]),
                bypass_ratio=bypass_ratio,
            )
        )

    thrust_specific_fuel_consumption = (
        thrust_specific_fuel_consumption_static
        * (temperature / 288.15) ** 0.5
        * (1 + 1.12 * mach / jet_mach)
    )

    idle = 0.04 + 0.10 * mach
    curvature = 0.24 - 0.15 * mach
    fuel_flow_ratio = idle + (1 - idle - curvature) * throttle + curvature * throttle**2

    return {
        "thrust": throttle * thrust_available,
        "thrust_available": thrust_available,
        "fuel_flow": (
            fuel_flow_ratio * thrust_available * thrust_specific_fuel_consumption
        ),
    }


def mass_turbofan(
    m_dot_core_corrected,
    overall_pressure_ratio,
    bypass_ratio,
    diameter_fan,
):
    """
    Compute the combined mass of a bare turbofan, nacelle, and accessory and pylon weights.

    Bare weight depends on m_dot, OPR, and BPR.

    Nacelle weight is a function of various areas and fan diameter.

    From TASOPT documentation by Mark Drela, available here:
    http://web.mit.edu/drela/Public/web/tasopt/TASOPT_doc.pdf
    Section: "Turbofan Weight Model from Historical Data"

    Parameters
    ----------
    m_dot_core_corrected
        The mass flow of the core only, corrected to standard conditions [kg/s].
    overall_pressure_ratio
        The overall pressure ratio (OPR) [-].
    bypass_ratio
        The bypass ratio (BPR) [-].
    diameter_fan
        The diameter of the fan [m].

    Returns
    -------
    float
        The total engine mass [kg].
    """
    kg_to_lbm = 2.20462262
    m_to_ft = 1 / 0.3048

    ##### Compute bare turbofan weight
    m_dot_core_corrected_lbm_per_sec = (
        m_dot_core_corrected * kg_to_lbm
    )  # Converts from kg/s to lbm/s

    ### Parameters determined via least-squares fitting by Drela in TASOPT doc.
    b_m = 1
    b_pi = 1
    b_alpha = 1.2
    W_0_lbm = 1684.5
    W_pi_lbm = 17.7
    W_alpha_lbm = 1662.2

    W_bare_lbm = (m_dot_core_corrected_lbm_per_sec / 100) ** b_m * (
        W_0_lbm
        + W_pi_lbm * (overall_pressure_ratio / 30) ** b_pi
        + W_alpha_lbm * (bypass_ratio / 5) ** b_alpha
    )
    W_bare = W_bare_lbm / kg_to_lbm

    ##### Compute nacelle weight

    ### Nondimensional parameters, given by Drela in TASOPT doc.
    r_s_nace = 12
    f_inlet = 0.4
    f_fan = 0.2
    f_exit = 0.4
    r_core = 12

    ### Fan size in imperial units
    d_fan_ft = diameter_fan * m_to_ft
    d_fan_in = d_fan_ft * 12

    ### Compute the diameter of the LPC based on fan diameter and BPR.
    d_LPC_ft = d_fan_ft * (bypass_ratio) ** -0.5

    ### Models from Drela in TASOPT
    S_nace_sqft = r_s_nace * np.pi * (d_fan_ft / 2) ** 2

    A_inlet_sqft = f_inlet * S_nace_sqft
    A_fan_sqft = f_fan * S_nace_sqft
    A_exit_sqft = f_exit * S_nace_sqft
    A_core_sqft = r_core * np.pi * (d_LPC_ft / 2) ** 2

    W_inlet_lbm = A_inlet_sqft * (2.5 + 0.0238 * d_fan_in)
    W_fan_lbm = A_fan_sqft * 1.9
    W_exit_lbm = A_exit_sqft * (2.5 + 0.0363 * d_fan_in)
    W_core_lbm = A_core_sqft * 1.9

    W_nace_lbm = W_inlet_lbm + W_fan_lbm + W_exit_lbm + W_core_lbm
    W_nace = W_nace_lbm / kg_to_lbm

    ##### Compute accessory and pylon weights

    ### Nondimensional parameters, given by Drela in TASOPT doc
    f_add = 0.10
    f_pylon = 0.10

    W_add = f_add * W_bare
    W_pylon = f_pylon * (W_bare + W_add + W_nace)

    ##### Compute the total weight
    W_engine = W_bare + W_add + W_nace + W_pylon

    return W_engine


def m_dot_corrected_over_m_dot(
    temperature_total_2,
    pressure_total_2,
):
    """
    Compute the ratio `m_dot_corrected / m_dot`.

    Here:

        * `m_dot_corrected` is the corrected mass flow rate, where corrected refers to correction
          to ISO 3977 standard temperature and pressure conditions (15C, 101325 Pa).

        * `m_dot` is the raw mass flow rate, at some other conditions.

    Parameters
    ----------
    temperature_total_2
        The total temperature at the compressor inlet face, at the conditions to be
        evaluated [K].
    pressure_total_2
        The total pressure at the compressor inlet face, at the conditions to be evaluated [Pa].

    Returns
    -------
    float
        The ratio `m_dot_corrected / m_dot`.
    """
    temperature_standard = 273.15 + 15
    pressure_standard = 101325
    return (temperature_total_2 / temperature_standard) ** 0.5 / (
        pressure_total_2 / pressure_standard
    )


if __name__ == "__main__":
    import aerosandbox as asb

    atmo = asb.Atmosphere(altitude=10668)
    op_point = asb.OperatingPoint(atmo, velocity=0.80 * atmo.speed_of_sound())
    m_dot_corrected_over_m_dot_ratio = m_dot_corrected_over_m_dot(
        temperature_total_2=op_point.total_temperature(),
        pressure_total_2=op_point.total_pressure(),
    )

    ### CFM56-2 engine test
    mass_cfm56_2 = mass_turbofan(  # Data here from Wikipedia, cross-referenced to other sources for sanity check.
        m_dot_core_corrected=364 / (5.95 + 1),
        overall_pressure_ratio=31.2,
        bypass_ratio=5.95,
        diameter_fan=1.73,
    )  # real mass: (2139 to 2200 kg bare, ~3400 kg installed)
