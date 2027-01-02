import warnings
from aerosandbox._callers import _user_stacklevel
from aerosandbox._renamed import old_keywords, with_guide

import aerosandbox.numpy as np
from typing import Any, Literal
from aerosandbox.common import (
    _find_in, _inputs_left_out, _is_captured, _Results, _solve_at_reference, _solve_later, _solve_with_numbers,
)  # fmt: skip
from aerosandbox.numpy._dispatch import convert_like
from aerosandbox.numpy.calculus import _find_root_near
from aerosandbox.modeling.validity import declare_domain
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.tools import units as u
from aerosandbox.optimization.opti import Opti, _get_opti
from aerosandbox.performance.operating_point import OperatingPoint
from aerosandbox.propulsion import BladeElementMomentum, Propeller


class _MotorResults(_Results):
    """
    The results of the motor's functions, whose keys had spaces before version 5, such as "shaft power": such a key raises
    a `KeyError` that names the new one, "shaft_power".
    """

    _guide = ""  # The docstrings list the keys

    def _is_renamed(self, key) -> bool:
        return super()._is_renamed(key) or (
            isinstance(key, str) and " " in key and dict.__contains__(self, key.replace(" ", "_"))
        )

    def __missing__(self, key):
        if isinstance(key, str) and " " in key and dict.__contains__(self, key.replace(" ", "_")):
            raise with_guide(KeyError(f"{key!r} is now {key.replace(' ', '_')!r}."))
        return super().__missing__(key)


def motor_electric_performance(
    voltage: Vectorizable | None = None,
    current: Vectorizable | None = None,
    rpm: Vectorizable | None = None,
    torque: Vectorizable | None = None,
    kv: Vectorizable = 1000.0,  # rpm/volt
    resistance: Vectorizable = 0.1,  # ohms
    no_load_current: Vectorizable = 0.4,  # amps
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
    kv : Vectorizable
        Voltage constant [rpm/volt].
    resistance : Vectorizable
        Resistance [ohms].
    no_load_current : Vectorizable
        No-load current [amps].

    Returns
    -------
    dict[str, Vectorizable]
        A dictionary where keys are:

        - "voltage"
        - "current"
        - "rpm"
        - "torque"
        - "shaft_power"
        - "electrical_power"
        - "efficiency"
        - "waste_heat"

        And values are corresponding quantities in SI units, except "rpm" [revolutions per minute].

        Note that "efficiency" is just (shaft power) / (electrical power), and hence implicitly
        assumes that the motor is operating as a motor (electrical -> shaft power), and not a
        generator (shaft power -> electrical). If you want to know the efficiency of the motor as
        a generator, you can simply calculate it as (electrical power) / (shaft power).
    """
    # Validate inputs
    if sum(x is not None for x in (voltage, current, rpm, torque)) != 2:
        raise ValueError("You must give exactly two input arguments.")

    if current is not None and torque is not None:
        raise ValueError(
            "You cannot supply the combination of current and torque - this makes for an ill-posed problem."
        )

    kv_rads_per_sec_per_volt = kv * np.pi / 30  # rads/sec/volt

    ### Iterate through the motor equations until all quantities are known.
    while voltage is None or current is None or rpm is None or torque is None:
        if rpm is not None:
            if current is not None and voltage is None:
                speed = rpm * np.pi / 30  # rad/sec
                back_EMF_voltage = speed / kv_rads_per_sec_per_volt
                voltage = back_EMF_voltage + current * resistance

        if torque is not None:
            if current is None:
                current = torque * kv_rads_per_sec_per_volt + no_load_current

        if voltage is not None:
            if rpm is not None and current is None:
                speed = rpm * np.pi / 30  # rad/sec
                back_EMF_voltage = speed / kv_rads_per_sec_per_volt
                current = (voltage - back_EMF_voltage) / resistance
            if rpm is None and current is not None:
                back_EMF_voltage = voltage - (current * resistance)
                speed = back_EMF_voltage * kv_rads_per_sec_per_volt
                rpm = speed * 30 / np.pi

        if current is not None:
            if torque is None:
                torque = (current - no_load_current) / kv_rads_per_sec_per_volt

    shaft_power = (rpm * np.pi / 30) * torque
    electrical_power = voltage * current
    efficiency = shaft_power / electrical_power
    waste_heat = np.fabs(electrical_power - shaft_power)

    return _MotorResults({
        "voltage": voltage,
        "current": current,
        "rpm": rpm,
        "torque": torque,
        "shaft_power": shaft_power,
        "electrical_power": electrical_power,
        "efficiency": efficiency,
        "waste_heat": waste_heat,
    })


def motor_propeller_battery_performance(
    propeller: Propeller,
    op_point: OperatingPoint,
    battery_voltage: Vectorizable,
    kv: Vectorizable,
    resistance: Vectorizable,
    no_load_current: Vectorizable,
    throttle: Vectorizable | None = None,
    thrust: Vectorizable | None = None,
    battery_resistance: Vectorizable = 0.0,
    esc_efficiency: Vectorizable = 0.98,
    opti: Opti | None = None,
) -> dict[str, Any]:
    """
    Find the operating point at which a motor, its propeller, and its battery match.

    Instructions: input EXACTLY ONE of `throttle` and `thrust`. With a throttle, this gives the
    thrust. With a thrust, it gives the throttle that you need.

    The propeller is analyzed with `asb.BladeElementMomentum`, and the motor with
    `motor_electric_performance()`. The electronic speed controller (ESC) acts like an ideal
    transformer with a constant efficiency: it gives the motor a voltage of (throttle * battery
    voltage).

    This is for one motor with one propeller. If the battery feeds several of them, multiply the
    battery's current and power by their number, and multiply `battery_resistance` by it as well,
    since the voltage drops with the total current.

    For a gearbox that makes the propeller turn G times slower than the motor, use kv / G.

    Parameters
    ----------
    propeller : Propeller
        The propeller.
    op_point : OperatingPoint
        The operating point: airspeed [m/s] and atmosphere. For hover, use a velocity of 0.
    battery_voltage : Vectorizable
        Voltage of the battery without load [volts]. About 3.7 to 3.8 per cell on average for
        lithium-polymer batteries, and 4.2 when full.
    kv : Vectorizable
        Voltage constant of the motor [rpm/volt].
    resistance : Vectorizable
        Resistance of the motor [ohms]. May include that of the ESC and the wires to the motor.
    no_load_current : Vectorizable
        No-load current of the motor [amps].
    throttle : Vectorizable | None
        Throttle, from 0 to 1. It must be enough to turn the propeller: in hover, the current through the
        motor at standstill, (throttle * battery_voltage / resistance), must be more than its no-load
        current. At a high throttle, thrust depends strongly on all resistances. With
        only the resistance from a motor's data sheet, it is typically 15 to 50% too high at full
        throttle: published tests of small motors suggest about 0.2 ohms more, for the ESC, the wires,
        and the battery or power supply.
    thrust : Vectorizable | None
        Wanted thrust of the propeller [N]. In hover, this must be positive, also as an initial guess.
    battery_resistance : Vectorizable
        Resistance of the battery and its wires [ohms]. Defaults to zero.
    esc_efficiency : Vectorizable
        Efficiency of the ESC. Defaults to 0.98, as in `electric_propeller_propulsion_analysis()`.
        Small ones can have lower efficiencies, especially at a low throttle.
    opti : Opti | None
        The asb.Opti of the inputs, if any of them is an optimization variable or parameter. Not needed:
        this finds it in them. Then, this adds the rpm and the propeller's inflow angles to it as
        variables, with their governing equations as constraints. The rpm starts where motor and
        propeller match at the initial guess, so give initial guesses for which the throttle is below 1
        (this warns if not), and constrain `result["throttle"] <= 1`.

    Returns
    -------
    dict[str, Any]
        A dictionary, with arrays as values if any input is an array:

        - "rpm" : rotation speed of the propeller [rpm]
        - "thrust" : [N]
        - "torque" : [N m]
        - "throttle" : if it is more than 1, the battery's voltage is too low for the wanted
          thrust. Without `opti`, this gives a warning.
        - "motor_voltage", "motor_current" : [volts], [amps]
        - "battery_voltage" : under load [volts]
        - "battery_current" : [amps]
        - "shaft_power" : from the motor to the propeller [W]
        - "battery_power" : power that the battery's cells give, including the losses in the
          battery's own resistance [W]
        - "propeller_efficiency" : (thrust * airspeed) / shaft power. Zero in hover. As with all
          efficiencies here, it means nothing if the propeller brakes or windmills.
        - "motor_efficiency" : shaft power / electrical power of the motor
        - "battery_efficiency" : voltage under load / voltage without load
        - "overall_efficiency" : (thrust * airspeed) / battery power. Zero in hover.
        - "propeller" : all outputs of `asb.BladeElementMomentum.run()`

    Examples
    --------
    One of the four motors of a quadcopter of 1.2 kg, in hover:

    >>> performance = motor_propeller_battery_performance(
    ...     propeller=asb.Propeller.from_diameter_and_pitch(
    ...         diameter=10 * u.inch,
    ...         pitch=4.5 * u.inch,
    ...         xyz_normal=[0, 0, 1],
    ...     ),
    ...     op_point=asb.OperatingPoint(velocity=0),
    ...     battery_voltage=11.1,
    ...     kv=920,
    ...     resistance=0.12,
    ...     no_load_current=0.5,
    ...     thrust=1.2 * 9.81 / 4,
    ... )
    >>> hover_power = 4 * performance["battery_power"]
    """
    if (throttle is None) == (thrust is None):
        raise ValueError("You must give exactly one of `throttle` and `thrust`.")
    if isinstance(throttle, (list, tuple)):
        throttle = np.array(throttle)
    if isinstance(thrust, (list, tuple)):
        thrust = np.array(thrust)

    inputs = {
        "propeller": propeller,
        "op_point": op_point,
        "battery_voltage": battery_voltage,
        "kv": kv,
        "resistance": resistance,
        "no_load_current": no_load_current,
        "throttle": throttle,
        "thrust": thrust,
        "battery_resistance": battery_resistance,
        "esc_efficiency": esc_efficiency,
    }
    if opti is None:
        opti = _find_in(inputs, _get_opti)
    motor = {"kv": kv, "no_load_current": no_load_current}

    def get_imbalance(propeller_performance, rpm):
        """
        Get a quantity that is positive if the propeller has to turn faster.
        """
        if thrust is not None:
            return thrust - propeller_performance["thrust"]
        assert throttle is not None  # One of the two is given
        # Seen from the motor, the battery's resistance adds to its own
        motor_torque = motor_electric_performance(
            voltage=throttle * battery_voltage,
            rpm=rpm,
            resistance=resistance + throttle**2 * battery_resistance / esc_efficiency,
            **motor,
        )["torque"]
        return motor_torque - propeller_performance["torque"]

    def get_imbalance_at_rpm(rpm):
        return get_imbalance(BladeElementMomentum(propeller, op_point, rpm).run(), rpm)

    def get_max_rpm():
        """The rpm of a sonic tip speed, in the shape of the inputs."""
        max_rpm = op_point.atmosphere.speed_of_sound() / propeller.radius * 30 / np.pi
        given = (battery_voltage, kv, resistance, no_load_current, throttle, thrust)
        for value in (*given, battery_resistance, esc_efficiency, op_point.velocity):
            if value is not None:
                max_rpm = max_rpm + 0 * value  # Broadcast to the shape of the inputs
        return max_rpm

    # Whether the inputs' values are known now: not for unknowns, nor where they are traced or captured
    has_values = opti is None
    if opti is not None:
        initial = motor_propeller_battery_performance(**opti.initial()(inputs))
        with opti._adding_states():  # The speed and its balance, which `opti.analyze()` solves for
            rpm = opti.variable(init_guess=initial["rpm"], log_transform=True)
            propeller_performance = BladeElementMomentum(
                propeller, op_point, rpm, opti=opti
            ).run()
            opti.subject_to(
                get_imbalance(propeller_performance, rpm)
                / np.mean(np.fabs(initial["torque" if thrust is None else "thrust"]))
                == 0
            )

    elif (library := _find_in(inputs, np.library_of)) in ("torch", "jax", "dual", "unsolved"):
        def solve(inputs):
            return motor_propeller_battery_performance(**inputs)["rpm"]

        if _is_captured(inputs):  # In a CUDA graph
            has_values = False
            start = _solve_at_reference(inputs, solve, "motor_propeller_battery_performance()")
            root = _find_root_near(get_imbalance_at_rpm, start, None, scale=np.max(start))
        elif library == "unsolved" or _find_in(inputs, lambda x: np.is_symbolic(x) or None):
            # Unknowns of an outer problem, as of `np.gradient_of()`, or in `jax.jit()`, `torch.vmap()` or `jax.vmap()`: for
            # each case
            has_values = False
            (root,) = _solve_later(inputs, lambda numbers: (solve(numbers),), (np.shape(get_max_rpm()),))
        else:
            root = _solve_with_numbers(inputs, solve)
        # The root as an array of that library, as the inputs' arrays don't multiply NumPy's
        like = _find_in(inputs, lambda x: x if np.library_of(x) in ("torch", "jax") else None)
        rpm = np.differentiate_root(get_imbalance_at_rpm, root if like is None else convert_like(root, like))
        propeller_performance = BladeElementMomentum(propeller, op_point, rpm).run()

    else:
        if throttle is not None and not np.all((0 <= throttle) & (throttle <= 1)):
            raise ValueError("`throttle` must be between 0 and 1.")

        ### Look for the rpm between (almost) standstill and a sonic tip speed
        max_rpm = get_max_rpm()

        def get_imbalance_of_subset(rpm_subset, subset):
            # The solver drops elements as they converge, but the analysis needs all of them.
            rpm = np.array(max_rpm)
            rpm.flat[subset] = rpm_subset
            return np.array(get_imbalance_at_rpm(rpm)).flat[subset]

        from scipy.optimize import elementwise  # Here, as it is slow to load

        solution = elementwise.find_root(
            get_imbalance_of_subset,
            (1e-3 * max_rpm, max_rpm),
            args=(np.arange(np.size(max_rpm)).reshape(np.shape(max_rpm)),),
            tolerances={"xrtol": 1e-9},
        )
        if not np.all(solution.success):
            failed = ~np.atleast_1d(solution.success)
            key, value = (
                ("throttle", throttle) if thrust is None else ("thrust", thrust)
            )
            assert value is not None  # One of the two is given
            value = np.unique(np.broadcast_to(value, np.shape(max_rpm) or (1,))[failed])
            raise ValueError(
                f"Found no rpm at which the motor and the propeller match, for {key} = "
                f"{', '.join(f'{v:.4g}' for v in value)}. "
                + (
                    "Either the motor's current is too low to overcome its no-load current, so the "
                    "propeller does not turn, or the blade tips would be faster than sound."
                    if thrust is None
                    else "This thrust is out of the propeller's reach at this airspeed, with blade tips "
                    "slower than sound."
                )
            )
        rpm = solution.x
        propeller_performance = BladeElementMomentum(propeller, op_point, rpm).run()

    ### Work back from the propeller to the battery
    motor_performance = motor_electric_performance(
        rpm=rpm,
        torque=propeller_performance["torque"],
        resistance=resistance,
        **motor,
    )
    motor_voltage = motor_performance["voltage"]
    motor_current = motor_performance["current"]

    # By another name: `get_imbalance()`, which `np.differentiate_root()` may run again, holds `throttle`. Bound to the
    # throttle found here, the root's steps would hold their own results, and stay in memory for good
    applied_throttle = throttle
    if throttle is None:
        # Solve: throttle * (battery_voltage - battery_resistance * battery_current) == motor_voltage,
        # where battery_current == throttle * motor_current / esc_efficiency.
        discriminant = (
            battery_voltage**2
            - 4 * battery_resistance * motor_current * motor_voltage / esc_efficiency
        )
        if has_values and not np.all(discriminant >= 0):
            raise ValueError(
                "The battery can't give the power for the wanted thrust (at least at one operating "
                "point): its voltage is too low, or its resistance too high."
            )
        applied_throttle = 2 * motor_voltage / (battery_voltage + discriminant**0.5)

        if has_values and np.any(applied_throttle > 1):
            import warnings

            warnings.warn(
                "The wanted thrust needs a throttle of more than 1 (at least at one operating point), "
                "so the battery's voltage, or the motor's kv, is too low.",
                stacklevel=_user_stacklevel(),
            )

    battery_current = applied_throttle * motor_current / esc_efficiency
    battery_voltage_under_load = battery_voltage - battery_resistance * battery_current
    battery_power = battery_voltage * battery_current
    overall_efficiency = (
        propeller_performance["efficiency"]
        * motor_performance["shaft_power"]
        / battery_power
    )

    return _MotorResults({
        "rpm": rpm,
        "thrust": propeller_performance["thrust"],
        "torque": propeller_performance["torque"],
        "throttle": applied_throttle,
        "motor_voltage": motor_voltage,
        "motor_current": motor_current,
        "battery_voltage": battery_voltage_under_load,
        "battery_current": battery_current,
        "shaft_power": motor_performance["shaft_power"],
        "battery_power": battery_power,
        "propeller_efficiency": propeller_performance["efficiency"],
        "motor_efficiency": motor_performance["efficiency"],
        "battery_efficiency": battery_voltage_under_load / battery_voltage,
        "overall_efficiency": overall_efficiency,
        "propeller": propeller_performance,
    })


@old_keywords(motor_kv="kv", motor_no_load_current="no_load_current", motor_resistance="resistance")
def electric_propeller_propulsion_analysis(
    total_thrust: float,
    n_engines: int,
    propeller_diameter: float,
    op_point: OperatingPoint,
    kv: float,
    no_load_current: float,
    resistance: float,
    wire_resistance: float,
    battery_voltage: float,
    propeller_tip_mach: float = 0.50,
    gearbox_ratio: float = 1,
    gearbox_efficiency: float = 1,
    esc_efficiency: float = 0.98,
    battery_discharge_efficiency: float = 0.985,
) -> dict[str, Any]:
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
    kv : float
        Motor voltage constant [rpm/volt]. Its name before version 5, `motor_kv`, works until version 6, with a
        `DeprecationWarning`.
    no_load_current : float
        Motor no-load current [amps]. Before version 5: `motor_no_load_current`, likewise.
    resistance : float
        Motor resistance [ohms]. Before version 5: `motor_resistance`, likewise.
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
    dict[str, Any]
        A dictionary, with arrays as values if any input is an array. Powers are of all engines together:

        * "air_power": The power delivered to the air (thrust * velocity) [W]
        * "shaft_power": The power at the propeller shafts (after the gearboxes; rotational speed *
          torque) [W]
        * "motor_electrical_power": The electrical power input to the motors [W]
        * "esc_electrical_power": The electrical power input to the ESCs [W]
        * "wire_power_loss": The power lost in the wires [W]
        * "battery_power": The power draw from the battery [W]
        * "battery_current": The current draw from the battery [A]

        * "propeller_efficiency": The propulsive efficiency of the propellers, defined as
          (air_power / shaft_power).
        * "motor_efficiency": The efficiency of the motors, defined as
          (shaft_power / motor_electrical_power).
        * "wire_efficiency": The efficiency of the ESC-to-battery wiring, accounting for
          resistive losses.
        * "overall_efficiency": The overall efficiency of the propulsion system, defined as
          (air_power / battery_power).

        * "propulsive_area_per_propeller", "propulsive_area_total": The areas of the propeller disks,
          of one and of all [m^2]
        * "propeller_wake_velocity" [m/s], "propeller_wake_dynamic_pressure" [Pa]: Far behind the
          disks, by momentum theory
        * "propeller_tip_speed": The rotational speed of the blade tips [m/s]
        * "propeller_rads_per_sec" [rad/s], "propeller_rpm" [rpm]: The rotation speed of the propellers
        * "J": The advance ratio, V / (n D), with n in revolutions per second, as the "J" of
          `asb.BladeElementMomentum`. Before version 5, the key "propeller_advance_ratio" was
          V / (omega R), pi times less.
        * "motor_rpm" [rpm], "motor_rads_per_sec" [rad/s]: The rotation speed of the motors
        * "motor_torque_per_motor": [N m]
        * "motor_parameters_per_motor": The results of `motor_electric_performance()` for one motor

        Before version 5, the inputs were keys too, and the function `propeller_shaft_power_from_thrust`: these
        raise a `KeyError` that says what to use.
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

    J = op_point.velocity / (propeller_rpm / 60 * propeller_diameter)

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
        kv=kv,
        no_load_current=no_load_current,
        resistance=resistance,
    )

    motor_electrical_power = motor_parameters_per_motor["electrical_power"] * n_engines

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

    return _PropulsionAnalysis(
        air_power=air_power,
        shaft_power=shaft_power,
        motor_electrical_power=motor_electrical_power,
        esc_electrical_power=esc_electrical_power,
        wire_power_loss=wire_power_loss,
        battery_power=battery_power,
        battery_current=battery_current,
        propeller_efficiency=propeller_efficiency,
        motor_efficiency=motor_efficiency,
        wire_efficiency=wire_efficiency,
        overall_efficiency=overall_efficiency,
        propulsive_area_per_propeller=propulsive_area_per_propeller,
        propulsive_area_total=propulsive_area_total,
        propeller_wake_velocity=propeller_wake_velocity,
        propeller_wake_dynamic_pressure=propeller_wake_dynamic_pressure,
        propeller_tip_speed=propeller_tip_speed,
        propeller_rads_per_sec=propeller_rads_per_sec,
        propeller_rpm=propeller_rpm,
        J=J,
        motor_rpm=motor_rpm,
        motor_rads_per_sec=motor_rads_per_sec,
        motor_torque_per_motor=motor_torque_per_motor,
        motor_parameters_per_motor=motor_parameters_per_motor,
    )


class _PropulsionAnalysis(_Results):
    """
    The results of `electric_propeller_propulsion_analysis()`. Before version 5, they were all of its local variables:
    those that are gone raise a `KeyError` that says what to use.
    """

    _guide = ""  # Its docstring lists the keys
    _old_keys = {
        "propeller_advance_ratio": "'J', V / (n D) as in `BladeElementMomentum`, which is pi times its value, V / "
        "(omega R)",
        "propeller_shaft_power_from_thrust": "left out, as it is a function: import it from "
        "`aerosandbox.library.propulsion_propeller`",
    } | _inputs_left_out(
        "total_thrust", "n_engines", "propeller_diameter", "op_point", "motor_kv", "motor_no_load_current",
        "motor_resistance", "wire_resistance", "battery_voltage", "propeller_tip_mach", "gearbox_ratio",
        "gearbox_efficiency", "esc_efficiency", "battery_discharge_efficiency",
    )  # fmt: skip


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


@old_keywords(kv_rpm_volt="kv")
def motor_electric_constants(
    kv: Vectorizable,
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
    kv : Vectorizable
        Voltage constant of the motor [rpm/volt]. Its name before version 5, `kv_rpm_volt`, works until version 6,
        with a `DeprecationWarning`.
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
    max_current = max_torque * kv * np.pi / 30

    return {
        "resistance": 8171 * kv**-2 * max_torque**-1.467,
        "no_load_current": 0.02444 * max_current,
    }


def mass_ESC(
    max_power,
):
    """
    Estimate the mass of the ESC of a model airplane or a drone, of 0.3 to 27 kW.

    A fit to 19 ESCs of T-Motor, from 25 A at 3S to 300 A at 24S (0.3 to 27 kW), with their cables,
    which `OptiSol.validity_report()` checks. The data are from the pages of the products at
    https://store.tmotor.com in December 2026. The masses scatter around the fit by a factor of 1.4
    (root mean square).

    Parameters
    ----------
    max_power
        Maximum power [W]. In the fit, this is the peak current (for 3 to 10 seconds) times the highest
        nominal voltage of the battery (3.7 V per cell). The continuous power is about half of it.

    Returns
    -------
    float
        Estimated ESC mass [kg].
    """
    declare_domain(
        "mass_ESC",
        {"max_power": (max_power, 25 * 3 * 3.7, 300 * 24 * 3.7)},
        source="The data of its fit, 19 ESCs of T-Motor (December 2026)",
    )
    return 0.0134 + 3.41e-5 * max_power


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


@old_keywords(kv_rpm_volt="kv")
def mass_motor_electric(
    max_power,
    kv=None,  # This is in rpm/volt, not rads/sec/volt!
    voltage=None,
    method: Literal["ndarc", "hobbyking", "burton", "astroflight"] = "hobbyking",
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

    >>> mass_motor_electric(max_power=600, kv=25, voltage=50, method="ndarc")  # 0.66 kg

    Parameters
    ----------
    max_power : float
        Maximum power [W]. This is the short-term maximum that makers quote, and not the power that
        the motor can sustain.
    kv : float
        Voltage constant of the motor, measured in rpm/volt, not rads/sec/volt! [rpm/volt]
        Its name before version 5, `kv_rpm_volt`, works until version 6, with a `DeprecationWarning`.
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
        kv is None and voltage is None
    ):
        warnings.warn(
            f"`mass_motor_electric(method={method!r})` ignores `kv` and `voltage`; it only "
            "uses `max_power`. To size a motor by its torque, use `method='ndarc'`.",
            stacklevel=_user_stacklevel(),
        )

    if method == "burton":
        return (
            max_power / 4128
        )  # Less sophisticated model. 95% CI (3992, 4263), R^2 = 0.866
    elif method == "hobbyking":
        declare_domain(
            "mass_motor_electric(method='hobbyking')",
            {"max_power": (max_power, 50, 10000)},
            source="The data of its fit, Hobbyking's BLDC motors as of 2/24/2020",
        )
        return 10 ** (0.8205 * np.log10(max_power) - 3.155)  # More sophisticated model
    elif method == "ndarc":
        if kv is None or voltage is None:
            raise ValueError(
                "`method='ndarc'` needs both `kv` and `voltage`, to compute the torque."
            )
        max_torque = max_power / voltage * (30 / np.pi / kv)
        return 0.5382 * (max_torque / (u.lbf * u.foot)) ** 0.8129 * u.lbm
    elif method == "astroflight":
        if kv is None:
            kv = 1000
        if voltage is None:
            voltage = 20
        declare_domain(
            "mass_motor_electric(method='astroflight')",
            {
                "max_power": (max_power, 1500, 15000),
                "kv": (kv, 32, 1355),
            },
            source="Gates, et. al., 'Combined Trajectory, Propulsion, and Battery Mass Optimization for Solar-Regen...'",
        )
        max_current = max_power / voltage
        return (
            2.464 * max_current / kv + 0.368
        )  # Even more sophisticated model
    else:
        raise ValueError(f"Bad value of `method`: {method!r}")


def mass_wires(
    wire_length,
    max_current,
    allowable_voltage_drop,
    material: Literal[
        "sodium",
        "lithium",
        "calcium",
        "potassium",
        "beryllium",
        "aluminum",
        "magnesium",
        "copper",
        "silver",
        "gold",
        "iron",
    ] = "aluminum",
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
        and less for stranded wire. The rest, the gaps between the strands, is air: the
        insulator is a ring around them.
    insulator_density : float
        Density of the insulator [kg/m^3].
    insulator_dielectric_strength : float
        Dielectric strength of the insulator [V/m]. The default value of 12e6 corresponds to
        rubber.
    insulator_min_thickness : float
        Minimum thickness of the insulator [m]. This is essentially a gauge limit. The default
        value is 0.2 mm.
    return_dict : bool
        If True, returns a dictionary of the parts of the calculation. If False, just returns the
        wire mass as a float. Defaults to False.

    Returns
    -------
    float | dict
        If `return_dict` is False (default), returns the wire mass as a single number. If
        `return_dict` is True, returns a dictionary with the same keys whether insulated or not:
        "mass_total", "mass_conductor" and "mass_insulator" [kg]; "density" [kg/m^3], "resistivity"
        [ohm m] and "resistance" [ohm] of the conductor; "area_conductor" [m^2] and
        "volume_conductor" [m^3] of its metal; "insulator_thickness", "radius_conductor" (of the
        strands, gaps included) and "radius_insulator" [m]; "area_insulator" [m^2] and
        "volume_insulator" [m^3]. Without insulation, these are 0 and "radius_insulator" is
        "radius_conductor". Before version 5, the inputs were keys too: these raise a `KeyError`
        that says so.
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

    # Insulator mass (none, if not insulated)
    insulator_thickness = (
        np.softmax(
            4.0 * max_voltage / insulator_dielectric_strength,
            insulator_min_thickness,
            softness=0.005 * u.inch,
        )
        if insulated
        else 0
    )
    radius_conductor = (area_conductor / wire_packing_factor / np.pi) ** 0.5  # Of the strands, gaps included
    radius_insulator = radius_conductor + insulator_thickness
    area_insulator = np.pi * (radius_insulator**2 - radius_conductor**2)
    volume_insulator = area_insulator * wire_length
    mass_insulator = insulator_density * volume_insulator

    # Total them up
    mass_total = mass_conductor + mass_insulator

    if return_dict:
        return _WireMasses(
            density=density, resistivity=resistivity, resistance=resistance, area_conductor=area_conductor,
            volume_conductor=volume_conductor, mass_conductor=mass_conductor, insulator_thickness=insulator_thickness,
            radius_conductor=radius_conductor, radius_insulator=radius_insulator, area_insulator=area_insulator,
            volume_insulator=volume_insulator, mass_insulator=mass_insulator, mass_total=mass_total,
        )  # fmt: skip
    else:
        return mass_total


class _WireMasses(_Results):
    """The results of `mass_wires(return_dict=True)`, which before version 5 were all of its local variables."""

    _guide = ""  # Its docstring lists the keys
    _old_keys = _inputs_left_out(
        "wire_length", "max_current", "allowable_voltage_drop", "material", "insulated", "max_voltage",
        "wire_packing_factor", "insulator_density", "insulator_dielectric_strength", "insulator_min_thickness",
        "return_dict",
    )  # fmt: skip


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
