"""
Which motor, propeller and battery does my electric airplane need?

Gets the thrust for cruise and climb from a simple drag estimate, finds the speed and
torque that each propeller of a size range needs for it, and picks the propeller and motor
with the least mass of motor and battery. The propeller model is blade-element momentum
theory with an assumed blade; its efficiency is within 3 points of the University of
Illinois wind-tunnel tests of APC 10x7 and 11x8 propellers at 6000 rpm. The motors are made
up: replace them with real ones. Motor cooling and takeoff are not checked.
"""

from itertools import product

from scipy import optimize

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library import propulsion_electric as electric
from aerosandbox.library.propulsion_propeller import propeller_shaft_power_from_thrust

### Inputs: airplane and mission
weight = 2.0 * 9.81  # of 2 kg, with motor and battery [N]
wing_area, span = 0.36, 1.9  # m^2, m
CD0 = 0.035  # drag coefficient at zero lift (assumption: fixed gear, average finish)
oswald_efficiency = 0.8  # assumption
cruise_speed = 18.0  # m/s
climb_speed, climb_rate = 14.0, 3.0  # m/s
endurance = 45.0  # in cruise [min]
reserve = 0.25  # part of the battery kept for climb, wind and landing

### Inputs: components
diameters = range(9, 14)  # inches; ground clearance sets the largest
pitches = range(5, 11)  # inches per turn; steeper blades stall at takeoff
max_blade_cl = 1.2  # in climb, to stay clear of blade stall (assumption)
motors = {  # Kv [rpm/V], resistance [ohm], no-load current [A], max. current [A], mass [kg]
    "A": (1250, 0.070, 1.2, 30, 0.072),
    "B": (900, 0.050, 1.0, 35, 0.110),
    "C": (700, 0.055, 0.9, 40, 0.140),
    "D": (500, 0.080, 0.7, 35, 0.160),
    "E": (380, 0.100, 0.6, 30, 0.200),
}
cell_voltage = 3.6  # lithium-polymer cell, average under load [V]
cell_voltage_low = 3.4  # nearly empty, under climb load [V]
esc_efficiency = 0.95  # electronic speed controller (assumption)

### Thrust
op_cruise = asb.OperatingPoint(velocity=cruise_speed)
rho = op_cruise.atmosphere.density()


def drag(speed):
    q = 0.5 * rho * speed**2
    CL = weight / (q * wing_area)
    CD = CD0 + CL**2 / (np.pi * oswald_efficiency * span**2 / wing_area)
    return q * wing_area * CD


thrust_cruise = drag(cruise_speed)
thrust_climb = drag(climb_speed) + weight * climb_rate / climb_speed


### Propeller
def propeller(rpm, thrust, speed, diameter, pitch):
    """Thrust, torque and losses of a two-blade propeller, from 15 blade elements."""
    # Momentum theory: thrust = 2 * density * disk area * axial speed * induced velocity
    disk_area = np.pi / 4 * diameter**2
    induced_velocity = (np.sqrt(speed**2 + 2 * thrust / (rho * disk_area)) - speed) / 2
    axial_speed = speed + induced_velocity

    edges = np.linspace(0.15, 0.97, 16) * diameter / 2  # from the hub to the tip
    r = (edges[1:] + edges[:-1]) / 2
    omega = rpm * np.pi / 30  # rad/s
    inflow_angle = np.arctan2(axial_speed, omega * r)
    # Assumed blade: chord of 15% of the radius, zero lift at -3 deg, and the lift slope and
    # drag of a thin airfoil at a Reynolds number near 1e5
    cl = 5.7 * (np.arctan(pitch / (2 * np.pi * r)) + np.radians(3) - inflow_angle)
    cd = 0.03 + 0.02 * (cl - 0.4) ** 2
    local_speed = np.sqrt(axial_speed**2 + (omega * r) ** 2)
    q_area = 0.5 * rho * local_speed**2 * 2 * (0.15 * diameter / 2) * np.diff(edges)
    sin, cos = np.sin(inflow_angle), np.cos(inflow_angle)
    return {
        "rpm": rpm,
        "thrust": np.sum(q_area * (cl * cos - cd * sin)),
        "torque": np.sum(q_area * (cl * sin + cd * cos) * r),
        "slipstream loss": thrust * induced_velocity,
        "friction loss": np.sum(q_area * cd * local_speed),
        "max cl": np.max(cl),
    }


def match_thrust(*args):
    """The state of a propeller at the speed where it gives the required thrust."""
    rpm = optimize.brentq(
        lambda rpm: propeller(rpm, *args)["thrust"] - args[0], 1000, 30000
    )
    return propeller(rpm, *args)


### Try every pair. A small propeller loses power by speeding up the air a lot, a large one
### by blade friction. A low Kv needs less current, but the motor is heavier.
pairs = []
for diameter, pitch in product(diameters, pitches):
    size = (diameter * 0.0254, pitch * 0.0254)  # m
    cruise = match_thrust(thrust_cruise, cruise_speed, *size)
    climb = match_thrust(thrust_climb, climb_speed, *size)
    for name, (kv, resistance, no_load_current, max_current, mass) in motors.items():
        motor, motor_climb = [
            electric.motor_electric_performance(
                rpm=state["rpm"],
                torque=state["torque"],
                kv=kv,
                resistance=resistance,
                no_load_current=no_load_current,
            )
            for state in [cruise, climb]
        ]
        if climb["max cl"] > max_blade_cl or motor_climb["current"] > max_current:
            continue
        battery_power = motor["electrical power"] / esc_efficiency
        energy = battery_power * endurance / 60 / (1 - reserve)  # Wh
        total_mass = mass + electric.mass_battery_pack(energy)
        pairs.append(
            (
                total_mass,
                name,
                diameter,
                pitch,
                battery_power,
                cruise,
                motor,
                motor_climb,
            )
        )

print("Best propeller for each motor")
for name in motors:
    total_mass, _, diameter, pitch, battery_power, *_ = min(
        (pair for pair in pairs if pair[1] == name), key=lambda pair: pair[0]
    )
    print(
        f"  {name}, Kv {motors[name][0]:4}: {diameter:2} x {pitch:2} in, battery power "
        f"{battery_power:.1f} W, motor and battery {total_mass:.3f} kg"
    )

### The choice
_, name, diameter, pitch, battery_power, cruise, motor, motor_climb = min(
    pairs, key=lambda pair: pair[0]
)
kv, resistance, no_load_current, _, _ = motors[name]
# The speed controller can only lower the voltage, so the climb sets the number of cells.
cells = int(np.ceil(motor_climb["voltage"] / cell_voltage_low))
energy = battery_power * endurance / 60 / (1 - reserve)  # Wh
capacity = np.ceil(energy / (cells * cell_voltage) / 0.5) * 0.5  # in steps of 0.5 Ah
endurance_result = (
    60 * capacity * cells * cell_voltage * (1 - reserve) / battery_power
)  # min
useful_power = thrust_cruise * cruise_speed

print(f"\nChoice: motor {name}, Kv {kv} rpm/V; propeller {diameter} x {pitch} in")
print(f"  battery: {cells} cells in series, {capacity:.1f} Ah")
print(f"  endurance: {endurance_result:.0f} min in cruise, with {reserve:.0%} left")
print(f"Cruise at {cruise_speed:.0f} m/s: thrust {thrust_cruise:.2f} N")
print(f"  propeller {cruise['rpm']:.0f} rpm, {cruise['torque']:.3f} N m")
print(f"  motor {motor['voltage']:.1f} V, {motor['current']:.1f} A")
print(
    f"  efficiency: propeller {useful_power / motor['shaft power']:.1%}"
    f" x motor {motor['efficiency']:.1%} x controller {esc_efficiency:.1%}"
    f" = {useful_power / battery_power:.1%}"
)
print(f"Climb at {climb_rate:.0f} m/s: thrust {thrust_climb:.2f} N")
print(f"  motor {motor_climb['voltage']:.1f} V, {motor_climb['current']:.1f} A")

### Check 1: each loss follows from its own cause. Together with the useful power, they must
### add up to the power from the battery, which was found from the torque and speed.
powers = {
    "useful, thrust x airspeed": useful_power,
    "slipstream": cruise["slipstream loss"],
    "blade friction": cruise["friction loss"],
    "motor windings": motor["current"] ** 2 * resistance,
    "motor at no load": no_load_current * cruise["rpm"] / kv,
    "speed controller": battery_power * (1 - esc_efficiency),
}
balance_error = abs(sum(powers.values()) / battery_power - 1)
print("\nCheck: power balance in cruise")
for label, power in powers.items():
    print(f"  {label:26}{power:6.1f} W")
print(f"  {'sum':26}{sum(powers.values()):6.1f} W")
print(
    f"  {'from the battery':26}{battery_power:6.1f} W, difference {balance_error:.1%}"
)

### Check 2: a textbook estimate of the shaft power, 80% of the efficiency of an ideal propeller
shaft_power_estimate = propeller_shaft_power_from_thrust(
    thrust_force=thrust_cruise,
    area_propulsive=np.pi / 4 * (diameter * 0.0254) ** 2,
    airspeed=cruise_speed,
    rho=rho,
    propeller_coefficient_of_performance=0.8,
)
difference = shaft_power_estimate / motor["shaft power"] - 1
print("\nCheck: shaft power in cruise")
print(f"  {'blade elements':26}{motor['shaft power']:6.1f} W")
print(
    f"  {'80% of ideal':26}{shaft_power_estimate:6.1f} W, difference {difference:.1%}"
)
