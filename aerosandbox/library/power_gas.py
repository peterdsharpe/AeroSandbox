import aerosandbox.numpy as np
from aerosandbox.atmosphere import Atmosphere
from aerosandbox.performance import OperatingPoint


def mass_gas_engine(max_power):
    """
    Estimate the mass of a small piston-driven motor.

    Source:
    https://docs.google.com/spreadsheets/d/103VPDwbQ5PfIE3oQl4CXxM5AP6Ueha-zbw7urElkQBM/edit#gid=0

    Parameters
    ----------
    max_power
        Maximum power output [W].

    Returns
    -------
    float
        Estimated motor mass [kg].
    """
    max_power_hp = max_power / 745.7
    mass_lbm = 6.12 * max_power_hp**0.588
    mass = mass_lbm * 0.453592  # to kilograms

    return mass


def piston_engine_performance(
    op_point: OperatingPoint,
    power_static: float,
    throttle: float = 1.0,
    critical_altitude: float | None = None,
    power_specific_fuel_consumption_static: float = 7.27e-8,
) -> dict[str, float]:
    """
    Compute the shaft power and fuel flow of a piston engine in flight, from its rating at sea level.

    For constant engine speed, up to about 15 km without a turbocharger: above 17 km, friction takes
    more than the cylinders give, and the available power is negative. All inputs can be arrays or
    optimization variables. For the thrust, multiply the power by the efficiency of the propeller,
    and divide by the airspeed.

    The available power follows Gagg and Ferrar. In their formula, the power inside the cylinders is
    proportional to the density of the air, and friction takes a constant 1 / 7.55 of the rated power
    off it. Here, the fuel flow is proportional to the power inside the cylinders, too. So the fuel
    consumption per unit of shaft power rises at part throttle and at altitude.

    Accuracy:

        * Power: within 3% of the rated power, for three Liberty 12 engines measured in flight, up to
          12,000 ft. (Gove, "The Variation in Engine Power with Altitude Determined from
          Measurements in Flight with a Hub Dynamometer", NACA TR 295, 1928, Fig. 2.)

        * Fuel flow with the default fuel consumption: 1% more than the Lycoming O-235 uses in
          economy cruise (5.8 gal/hr for 77 hp, 65% of its power); 13% more than the Rotax 912 UL
          uses at 75% power (15 L/hr for 44.7 kW).

    Source: Gagg, R. F., and Ferrar, E. V., "Altitude Performance of Aircraft Engines Equipped with
    Gear-Driven Superchargers", SAE Transactions, Vol. 29, 1934.

    Parameters
    ----------
    op_point : OperatingPoint
        The operating point. Only the density of the air matters; the ram pressure at the intake is
        neglected.
    power_static : float
        The rated shaft power of one engine at sea level [W]. The results are for one engine, too.
    throttle : float
        The power, as a fraction of the available power at this operating point [-]. 0 is idle.
    critical_altitude : float | None
        For engines with a turbocharger: the highest altitude at which it can hold the rated power
        [m]. If None, the engine has no turbocharger.
    power_specific_fuel_consumption_static : float
        The fuel flow over shaft power at the rated power [kg/J]. (1 lb/(hp hr) is 1.690e-7 kg/J.)
        The default is for a gasoline engine with the mixture leaned for cruise, 0.43 lb/(hp hr).
        With the rich mixture of takeoff, engines use more, typically 0.5 to 0.55 lb/(hp hr).

    Returns
    -------
    dict[str, float]
        A dictionary with the following keys:

        - "power": The shaft power at this throttle [W].

        - "power_available": The shaft power at full throttle [W].

        - "fuel_flow": The fuel flow at this throttle [kg/s].

    Examples
    --------
    A Lycoming O-360 of 180 hp, at full throttle at 8,000 ft:

    >>> import aerosandbox as asb
    >>> import aerosandbox.tools.units as u
    >>> from aerosandbox.library.power_gas import piston_engine_performance
    >>> cruise = asb.OperatingPoint(asb.Atmosphere(altitude=8000 * u.foot), velocity=65)
    >>> engine = piston_engine_performance(cruise, power_static=180 * u.hp)
    >>> print(f"{engine['power'] / u.hp:.0f} hp, {engine['fuel_flow'] * 3600:.1f} kg/hr")
    136 hp, 27.6 kg/hr
    """
    friction = 1 / 7.55  # Power lost to friction, as a fraction of the rated power

    if critical_altitude is None:
        intake_density_ratio = op_point.atmosphere.density() / 1.225
    else:
        intake_density_ratio = np.softmin(
            op_point.atmosphere.density() / Atmosphere(critical_altitude).density(),
            1,
            softness=0.01,
        )

    power_available = power_static * ((1 + friction) * intake_density_ratio - friction)
    power = throttle * power_available

    return {
        "power": power,
        "power_available": power_available,
        "fuel_flow": (
            power_specific_fuel_consumption_static
            * (power + friction * power_static)
            / (1 + friction)
        ),
    }
