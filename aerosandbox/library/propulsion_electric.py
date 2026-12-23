import warnings

import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.tools import units as u
from aerosandbox.performance.operating_point import OperatingPoint


def motor_electric_performance(
    voltage: Vectorizable | None = None,
    current: Vectorizable | None = None,
    rpm: Vectorizable | None = None,
    torque: Vectorizable | None = None,
    kv: float = 1000.0,  # rpm/volt
    resistance: float = 0.1,  # ohms
    no_load_current: float = 0.4,  # amps
) -> dict[str, Vectorizable]:
    """
    Predict the performance of an electric motor.

    Performance equations based on Mark Drela's First Order Motor Model:
    http://web.mit.edu/drela/Public/web/qprop/motor1_theory.pdf

    Instructions: Input EXACTLY TWO of the following parameters: voltage, current, rpm, torque.

    Exception: You cannot supply the combination of current and torque - this makes for an
    ill-posed problem.

    Note that this function is fully vectorized, so arrays can be supplied to any of the inputs.

    Parameters
    ----------
    voltage : Vectorizable | None
        Voltage across motor terminals [Volts].
    current : Vectorizable | None
        Current through motor [Amps].
    rpm : Vectorizable | None
        Motor rotation speed [rpm].
    torque : Vectorizable | None
        Motor torque [N m].
    kv : float
        Voltage constant [rpm/volt].
    resistance : float
        Resistance [ohms].
    no_load_current : float
        No-load current [amps].

    Returns
    -------
    dict[str, Vectorizable]
        A dictionary where keys are:

            "voltage",
            "current",
            "rpm",
            "torque",
            "shaft power",
            "electrical power",
            "efficiency",
            "waste heat"

        And values are corresponding quantities in SI units.

        Note that "efficiency" is just (shaft power) / (electrical power), and hence implicitly
        assumes that the motor is operating as a motor (electrical -> shaft power), and not a
        generator (shaft power -> electrical). If you want to know the efficiency of the motor as
        a generator, you can simply calculate it as (electrical power) / (shaft power).
    """
    # Validate inputs
    voltage_known = voltage is not None
    current_known = current is not None
    rpm_known = rpm is not None
    torque_known = torque is not None

    if not (voltage_known + current_known + rpm_known + torque_known == 2):
        raise ValueError("You must give exactly two input arguments.")

    if current_known and torque_known:
        raise ValueError(
            "You cannot supply the combination of current and torque - this makes for an ill-posed problem."
        )

    kv_rads_per_sec_per_volt = kv * np.pi / 30  # rads/sec/volt

    ### Iterate through the motor equations until all quantities are known.
    while not (voltage_known and current_known and rpm_known and torque_known):
        if rpm_known:
            if current_known and not voltage_known:
                speed = rpm * np.pi / 30  # rad/sec
                back_EMF_voltage = speed / kv_rads_per_sec_per_volt
                voltage = back_EMF_voltage + current * resistance
                voltage_known = True

        if torque_known:
            if not current_known:
                current = torque * kv_rads_per_sec_per_volt + no_load_current
                current_known = True

        if voltage_known:
            if rpm_known and not current_known:
                speed = rpm * np.pi / 30  # rad/sec
                back_EMF_voltage = speed / kv_rads_per_sec_per_volt
                current = (voltage - back_EMF_voltage) / resistance
                current_known = True
            if not rpm_known and current_known:
                back_EMF_voltage = voltage - (current * resistance)
                speed = back_EMF_voltage * kv_rads_per_sec_per_volt
                rpm = speed * 30 / np.pi
                rpm_known = True

        if current_known:
            if not torque_known:
                torque = (current - no_load_current) / kv_rads_per_sec_per_volt
                torque_known = True

    shaft_power = (rpm * np.pi / 30) * torque
    electrical_power = voltage * current
    efficiency = shaft_power / electrical_power
    waste_heat = np.fabs(electrical_power - shaft_power)

    return {
        "voltage": voltage,
        "current": current,
        "rpm": rpm,
        "torque": torque,
        "shaft power": shaft_power,
        "electrical power": electrical_power,
        "efficiency": efficiency,
        "waste heat": waste_heat,
    }


def electric_propeller_propulsion_analysis(
    total_thrust: float,
    n_engines: int,
    propeller_diameter: float,
    op_point: OperatingPoint,
    motor_kv: float,
    motor_no_load_current: float,
    motor_resistance: float,
    wire_resistance: float,
    battery_voltage: float,
    propeller_tip_mach: float = 0.50,
    gearbox_ratio: float = 1,
    gearbox_efficiency: float = 1,
    esc_efficiency: float = 0.98,
    battery_discharge_efficiency: float = 0.985,
) -> dict[str, float]:
    """
    Perform a propulsion analysis for an electric propeller-driven aircraft.

    May be used for single-engine or multi-engine aircraft, so long as all engines / propellers
    are identical.

    Parameters
    ----------
    total_thrust : float
        Total thrust force produced by all engines at the cruise operating point [N].
    n_engines : int
        Number of engines on the aircraft.
    propeller_diameter : float
        Diameter of each of the propellers [m].
    op_point : OperatingPoint
        The cruise operating point. Must be an AeroSandbox OperatingPoint object.
    motor_kv : float
        Motor voltage constant [rpm/volt].
    motor_no_load_current : float
        Motor no-load current [amps].
    motor_resistance : float
        Motor resistance [ohms].
    wire_resistance : float
        Round-trip resistance of the wires connecting the ESC to the battery [ohms].
    battery_voltage : float
        Battery voltage [volts].
    propeller_tip_mach : float
        Rotational Mach number of the propeller tip, i.e., (angular speed * radius) / (speed of
        sound); it sets the propeller's rpm. Defaults to 0.50. From a propulsive efficiency
        perspective, you want this to be as high as possible while still keeping the helical tip
        speed (hypotenuse of the velocity triangle of rotational speed and airspeed) below the
        critical Mach number of the propeller blade airfoil. This is because motor efficiency and specific power tend to be better at
        high-speed low-torque conditions, and also the propeller aerodynamics tend to be better
        at low solidity. But there may be reasons to lower this, such as propeller structural
        considerations or noise considerations (with noise being a *strong* function of tip
        Mach).
    gearbox_ratio : float
        Gearbox reduction ratio. Defaults to 1 (no gearbox). For example, a `gearbox_ratio` of 5
        is a 5:1 reduction, meaning that the propeller turns 5 times slower than the motor.
    gearbox_efficiency : float
        Gearbox efficiency. Defaults to 1, only because the `gearbox_ratio` defaults to 1 (no
        gearbox), and so this represents no losses. If you have a gearbox, you should probably
        use a value of 0.98 or so.
    esc_efficiency : float
        Efficiency of the electronic speed controller (ESC), sometimes called the inverter.
        Defaults to 0.98, which is a reasonable value for a high-quality ESC at a large (>5 kW)
        scale. Small components will have lower efficiencies than this.
    battery_discharge_efficiency : float
        Coulombic efficiency of the battery in discharge only (i.e., not round-trip). Defaults to
        0.985, which is a reasonable value for a high-quality lithium-polymer battery. Other
        battery chemistries will have different values.

    Returns
    -------
    dict[str, float]
        A dictionary of all the local variables of the analysis (i.e., `locals()`), keyed by
        name. This includes every input argument (e.g., "total_thrust", "op_point") as well as
        every intermediate quantity computed during the analysis. Note that a few values are not
        floats: "op_point" is the given OperatingPoint object, "motor_parameters_per_motor" is
        the dictionary returned by `motor_electric_performance()`, and
        "propeller_shaft_power_from_thrust" is an (internal) function reference.

        Of particular note are the following keys:

        * "air_power": The power delivered to the air (thrust * velocity) [W]
        * "shaft_power": The power at the propeller shaft (after the gearbox; rotational speed *
          torque) [W]
        * "motor_electrical_power": The electrical power input to the motor [W]
        * "esc_electrical_power": The electrical power input to the ESC [W]
        * "battery_power": The power draw from the battery [W]
        * "battery_current": The current draw from the battery [A]

        * "propeller_efficiency": The propulsive efficiency of the propeller, defined as
          (air_power / shaft_power).
        * "motor_efficiency": The efficiency of the motor, defined as
          (shaft_power / motor_electrical_power).
        * "wire_efficiency": The efficiency of the ESC-to-battery wiring, accounting for
          resistive losses.
        * "overall_efficiency": The overall efficiency of the propulsion system, defined as
          (air_power / battery_power).

        Other intermediate keys include "propulsive_area_per_propeller",
        "propulsive_area_total", "propeller_wake_dynamic_pressure", "propeller_wake_velocity",
        "propeller_tip_speed", "propeller_rads_per_sec", "propeller_rpm",
        "propeller_advance_ratio", "motor_rpm", "motor_rads_per_sec", "motor_torque_per_motor",
        and "wire_power_loss".
    """

    ### Propeller Analysis
    propulsive_area_per_propeller = (np.pi / 4) * propeller_diameter**2
    propulsive_area_total = propulsive_area_per_propeller * n_engines

    propeller_wake_dynamic_pressure = (
        op_point.dynamic_pressure() + total_thrust / propulsive_area_total
    )
    propeller_wake_velocity = (
        # Derived from the above pressure jump relation, with adjustments to avoid singularity at zero velocity
        2 * total_thrust / (propulsive_area_total * op_point.atmosphere.density())
        + op_point.velocity**2
    ) ** 0.5

    propeller_tip_speed = propeller_tip_mach * op_point.atmosphere.speed_of_sound()
    propeller_rads_per_sec = propeller_tip_speed / (propeller_diameter / 2)
    propeller_rpm = propeller_rads_per_sec * 60 / (2 * np.pi)

    propeller_advance_ratio = op_point.velocity / propeller_tip_speed

    air_power = total_thrust * op_point.velocity

    from aerosandbox.library.propulsion_propeller import (
        propeller_shaft_power_from_thrust,
    )

    shaft_power = propeller_shaft_power_from_thrust(
        thrust_force=total_thrust,
        area_propulsive=propulsive_area_total,
        airspeed=op_point.velocity,
        rho=op_point.atmosphere.density(),
        propeller_coefficient_of_performance=0.90,
    )

    propeller_efficiency = air_power / shaft_power

    ### Motor Analysis
    motor_rpm = propeller_rpm * gearbox_ratio
    motor_rads_per_sec = motor_rpm * 2 * np.pi / 60

    motor_torque_per_motor = (
        shaft_power / n_engines / motor_rads_per_sec / gearbox_efficiency
    )

    motor_parameters_per_motor = motor_electric_performance(
        rpm=motor_rpm,
        torque=motor_torque_per_motor,
        kv=motor_kv,
        no_load_current=motor_no_load_current,
        resistance=motor_resistance,
    )

    motor_electrical_power = motor_parameters_per_motor["electrical power"] * n_engines

    motor_efficiency = shaft_power / motor_electrical_power

    ### ESC Analysis
    esc_electrical_power = motor_electrical_power / esc_efficiency

    ### Wire Analysis
    wire_power_loss = (esc_electrical_power / battery_voltage) ** 2 * wire_resistance
    wire_efficiency = esc_electrical_power / (esc_electrical_power + wire_power_loss)

    ### Battery Analysis
    battery_power = (
        esc_electrical_power + wire_power_loss
    ) / battery_discharge_efficiency
    battery_current = battery_power / battery_voltage

    ### Overall
    overall_efficiency = air_power / battery_power

    return locals()


def motor_resistance_from_no_load_current(no_load_current):
    """
    Estimate the internal resistance of a motor from its no-load current.

    Gates quotes R^2=0.93 for this model, on the motors of one maker. On 146 motors of other makers,
    it is off by a factor of 2.4 (one standard deviation). `motor_electric_constants()`, which uses
    the kv and the maximum torque, is off by a factor of 1.5 on these.

    Source: Gates, et. al., "Combined Trajectory, Propulsion, and Battery Mass Optimization for
    Solar-Regen..."
    https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=3932&context=facpub

    Parameters
    ----------
    no_load_current
        No-load current [amps].

    Returns
    -------
    float
        Motor internal resistance [ohms].
    """
    return 0.0467 * no_load_current**-1.892


def motor_electric_constants(
    kv_rpm_volt: Vectorizable,
    max_torque: Vectorizable,
) -> dict[str, Vectorizable]:
    """
    Estimate the resistance and the no-load current of a brushless electric motor from its size.

    Use this to size a motor and its propeller together, with `motor_electric_performance()`:

    >>> motor_electric_performance(
    >>>     voltage=24, torque=1.0, kv=300, **motor_electric_constants(300, max_torque=1.5)
    >>> )

    These are fits to 146 brushless outrunners with maximum torques of 0.02 to 17 N m (see
    `studies/MotorMassFits`). The resistance falls with the square of kv, as it does when a motor of
    a given size gets another winding. One standard deviation of the data is a factor of 1.5 for the
    resistance, and of 1.6 for the no-load current. Outside of the data, the resistance is within
    -50% and +10% of that of EMRAX motors with 100 to 1000 N m.

    Parameters
    ----------
    kv_rpm_volt : Vectorizable
        Voltage constant of the motor [rpm/volt].
    max_torque : Vectorizable
        Maximum torque of the motor (i.e., at its short-term maximum current) [N m]. This stands for
        the size of the motor.

    Returns
    -------
    dict[str, Vectorizable]
        A dictionary with these keys, which are also the names of the inputs of
        `motor_electric_performance()`:

        * "resistance": Resistance [ohms]

        * "no_load_current": No-load current [amps]
    """
    max_current = max_torque * kv_rpm_volt * np.pi / 30

    return {
        "resistance": 8171 * kv_rpm_volt**-2 * max_torque**-1.467,
        "no_load_current": 0.02444 * max_current,
    }


def mass_ESC(
    max_power,
):
    """
    Estimate the mass of an ESC.

    Informal correlation I did to Hobbyking ESCs in the 8S LiPo, 100A range.

    Parameters
    ----------
    max_power
        Maximum power [W].

    Returns
    -------
    float
        Estimated ESC mass [kg].
    """
    return 2.38e-5 * max_power


def mass_battery_pack(
    battery_capacity_Wh,
    battery_cell_specific_energy_Wh_kg=240,
    battery_pack_cell_fraction=0.7,
):
    """
    Estimate the mass of a lithium-polymer battery.

    Parameters
    ----------
    battery_capacity_Wh
        Battery capacity, in Watt-hours [W*h].
    battery_cell_specific_energy_Wh_kg
        Specific energy of the battery at the CELL level [W*h/kg].
    battery_pack_cell_fraction
        Fraction of the battery pack that is cells, by weight.

        * Note: Ed Lovelace, a battery engineer for Aurora Flight Sciences, gives this figure as
          0.70 in a Feb. 2020 presentation for MIT 16.82.

    Returns
    -------
    float
        Estimated battery mass [kg].
    """
    return (
        battery_capacity_Wh
        / battery_cell_specific_energy_Wh_kg
        / battery_pack_cell_fraction
    )


def mass_motor_electric(
    max_power,
    kv_rpm_volt=None,  # This is in rpm/volt, not rads/sec/volt!
    voltage=None,
    method="hobbyking",
):
    r"""
    Estimate the mass of a brushless DC electric motor.

    The mass of a motor follows from its torque, not from its power. So, if the speed of the motor
    is a design choice (for example, if you size a propeller that the motor drives directly), use
    `method="ndarc"`. The default, "hobbyking", only looks at the power: it assumes that the motor
    turns as fast as hobby motors of that power usually do. It makes slow motors many times too
    light, and an optimizer will find that out.

    Example
    -------
    A motor that gives 600 W at 25 rpm/V and 50 V, and so has a torque of 4.6 N m:

    >>> mass_motor_electric(max_power=600, kv_rpm_volt=25, voltage=50, method="ndarc")  # 0.66 kg

    Parameters
    ----------
    max_power : float
        Maximum power [W]. This is the short-term maximum that makers quote, and not the power that
        the motor can sustain.
    kv_rpm_volt : float
        Voltage constant of the motor, measured in rpm/volt, not rads/sec/volt! [rpm/volt]
        Only the "ndarc" and "astroflight" methods use this. "ndarc" requires it; the default for
        "astroflight" is 1000.
    voltage : float
        Operating voltage of the motor [V]. Only the "ndarc" and "astroflight" methods use this.
        "ndarc" requires it; the default for "astroflight" is 20.
    method : str
        Method to use. One of:

        * "ndarc": From the maximum torque. This is the law for motors with a high ratio of torque
          to weight in Johnson, "NDARC: NASA Design and Analysis of Rotorcraft", NASA/TP-2015-218751,
          Section 22-4, which was fitted to 64 motors (average error: 28%). On 146 hobby and drone
          motors from 11 g to 2 kg, it is 17% too light in the median, with a scatter of 30%; on
          EMRAX motors from 7 to 43 kg, it is 10% to 40% too heavy (see `studies/MotorMassFits`).
          For motors with a low ratio of torque to weight, such as industrial ones, Johnson gives
          2.6 times this mass. The torque is that at the maximum current, max_power / voltage.

        * "hobbyking" (default): From the power. Curve fit to scraped Hobbyking BLDC motor data as
          of 2/24/2020, for 50 < max_power < 10000. Use this only for motors at the usual speeds of
          model airplanes and multirotors.

        * "burton": From the power, with a constant ratio of power to mass.
          Source: https://dspace.mit.edu/handle/1721.1/112414

        * "astroflight": From the maximum current and kv, which is a torque too, with a constant of
          0.37 kg. So, it makes small motors too heavy.
          Source: Gates, et. al., "Combined Trajectory, Propulsion, and Battery Mass
          Optimization for Solar-Regen..."
          https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=3932&context=facpub

            * Validity claimed from 1.5 kW to 15 kW, kv from 32 to 1355.

    Returns
    -------
    float
        Estimated motor mass [kg].
    """
    if method in ("burton", "hobbyking") and not (
        kv_rpm_volt is None and voltage is None
    ):
        warnings.warn(
            f"`mass_motor_electric(method={method!r})` ignores `kv_rpm_volt` and `voltage`; it only "
            "uses `max_power`. To size a motor by its torque, use `method='ndarc'`.",
            stacklevel=2,
        )

    if method == "burton":
        return (
            max_power / 4128
        )  # Less sophisticated model. 95% CI (3992, 4263), R^2 = 0.866
    elif method == "hobbyking":
        return 10 ** (0.8205 * np.log10(max_power) - 3.155)  # More sophisticated model
    elif method == "ndarc":
        if kv_rpm_volt is None or voltage is None:
            raise ValueError(
                "`method='ndarc'` needs both `kv_rpm_volt` and `voltage`, to compute the torque."
            )
        max_torque = max_power / voltage * (30 / np.pi / kv_rpm_volt)
        return 0.5382 * (max_torque / (u.lbf * u.foot)) ** 0.8129 * u.lbm
    elif method == "astroflight":
        if kv_rpm_volt is None:
            kv_rpm_volt = 1000
        if voltage is None:
            voltage = 20
        max_current = max_power / voltage
        return (
            2.464 * max_current / kv_rpm_volt + 0.368
        )  # Even more sophisticated model
    else:
        raise ValueError(f"Bad value of `method`: {method!r}")


def mass_wires(
    wire_length,
    max_current,
    allowable_voltage_drop,
    material="aluminum",
    insulated=True,
    max_voltage=600,
    wire_packing_factor=1,
    insulator_density=1700,
    insulator_dielectric_strength=12e6,
    insulator_min_thickness=0.2e-3,  # silicone wire
    return_dict: bool = False,
):
    """
    Estimate the mass of wires used for power transmission.

    Materials data from:
    https://en.wikipedia.org/wiki/Electrical_resistivity_and_conductivity#Resistivity-density_product
    All data measured at STP; beware, as this data (especially resistivity) can be a strong
    function of temperature.

    Parameters
    ----------
    wire_length : float
        Length of the wire [m].
    max_current : float
        Max current of the wire [Amps].
    allowable_voltage_drop : float
        How much is the voltage allowed to drop along the wire?
    material : str
        Conductive material of the wire ("aluminum"). Determines density and resistivity.
        One of:

        * "sodium"

        * "lithium"

        * "calcium"

        * "potassium"

        * "beryllium"

        * "aluminum"

        * "magnesium"

        * "copper"

        * "silver"

        * "gold"

        * "iron"
    insulated : bool
        Should we add the mass of the wire's insulator coating? Usually you'll want to leave
        this True.
    max_voltage : float
        Maximum allowable voltage (used for sizing insulator). 600 is a common off-the-shelf
        rating.
    wire_packing_factor : float
        What fraction of the enclosed cross section is conductor? This is 1 for solid wire,
        and less for stranded wire.
    insulator_density : float
        Density of the insulator [kg/m^3].
    insulator_dielectric_strength : float
        Dielectric strength of the insulator [V/m]. The default value of 12e6 corresponds to
        rubber.
    insulator_min_thickness : float
        Minimum thickness of the insulator [m]. This is essentially a gauge limit. The default
        value is 0.2 mm.
    return_dict : bool
        If True, returns a dictionary of all local variables. If False, just returns the wire
        mass as a float. Defaults to False.

    Returns
    -------
    float | dict
        If `return_dict` is False (default), returns the wire mass as a single number. If
        `return_dict` is True, returns a dictionary of all local variables.
    """
    if (
        material == "sodium"
    ):  # highly reactive with water & oxygen, low physical strength
        density = 970  # kg/m^3
        resistivity = 47.7e-9  # ohm-meters
    elif (
        material == "lithium"
    ):  # highly reactive with water & oxygen, low physical strength
        density = 530  # kg/m^3
        resistivity = 92.8e-9  # ohm-meters
    elif (
        material == "calcium"
    ):  # highly reactive with water & oxygen, low physical strength
        density = 1550  # kg/m^3
        resistivity = 33.6e-9  # ohm-meters
    elif (
        material == "potassium"
    ):  # highly reactive with water & oxygen, low physical strength
        density = 890  # kg/m^3
        resistivity = 72.0e-9  # ohm-meters
    elif material == "beryllium":  # toxic, brittle
        density = 1850  # kg/m^3
        resistivity = 35.6e-9  # ohm-meters
    elif material == "aluminum":
        density = 2700  # kg/m^3
        resistivity = 26.50e-9  # ohm-meters
    elif material == "magnesium":  # worse specific conductivity than aluminum
        density = 1740  # kg/m^3
        resistivity = 43.90e-9  # ohm-meters
    elif (
        material == "copper"
    ):  # worse specific conductivity than aluminum, moderately expensive
        density = 8960  # kg/m^3
        resistivity = 16.78e-9  # ohm-meters
    elif material == "silver":  # worse specific conductivity than aluminum, expensive
        density = 10490  # kg/m^3
        resistivity = 15.87e-9  # ohm-meters
    elif (
        material == "gold"
    ):  # worse specific conductivity than aluminum, very expensive
        density = 19300  # kg/m^3
        resistivity = 22.14e-9  # ohm-meters
    elif material == "iron":  # worse specific conductivity than aluminum
        density = 7874  # kg/m^3
        resistivity = 96.1e-9  # ohm-meters
    else:
        raise ValueError("Bad value of 'material'!")

    # Conductor mass
    resistance = allowable_voltage_drop / max_current
    area_conductor = resistivity * wire_length / resistance
    volume_conductor = area_conductor * wire_length
    mass_conductor = volume_conductor * density

    # Insulator mass
    if insulated:
        insulator_thickness = np.softmax(
            4.0 * max_voltage / insulator_dielectric_strength,
            insulator_min_thickness,
            softness=0.005 * u.inch,
        )
        radius_conductor = (area_conductor / wire_packing_factor / np.pi) ** 0.5
        radius_insulator = radius_conductor + insulator_thickness
        area_insulator = np.pi * radius_insulator**2 - area_conductor
        volume_insulator = area_insulator * wire_length
        mass_insulator = insulator_density * volume_insulator
    else:
        mass_insulator = 0

    # Total them up
    mass_total = mass_conductor + mass_insulator

    if return_dict:
        return locals()
    else:
        return mass_total


if __name__ == "__main__":
    print(motor_electric_performance(rpm=100, current=3))
    print(motor_electric_performance(rpm=4700, torque=0.02482817))

    print(mass_battery_pack(100))

    pows = np.logspace(2, 5, 300)
    mass_mot_burton = mass_motor_electric(pows, method="burton")
    mass_mot_hobbyking = mass_motor_electric(pows, method="hobbyking")
    mass_mot_astroflight = mass_motor_electric(pows, method="astroflight")

    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.8), dpi=200)
    plt.loglog(pows, np.array(mass_mot_burton), "-", label="Burton Model")
    plt.plot(pows, np.array(mass_mot_hobbyking), "--", label="Hobbyking Model")
    plt.plot(pows, np.array(mass_mot_astroflight), "-.", label="Astroflight Model")
    p.show_plot(
        "Small Electric Motor Mass Models\n(500 kv, 100 V)",
        "Motor Power [W]",
        "Motor Mass [kg]",
    )

    print(
        mass_wires(
            wire_length=1,
            max_current=100,
            allowable_voltage_drop=1,
            material="aluminum",
        )
    )
