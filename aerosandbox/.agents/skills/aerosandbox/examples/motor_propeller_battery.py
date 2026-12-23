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
# Largest lift coefficient on the blades, to stay clear of blade stall (assumption). This
# limit decides the answer here: without it, a smaller and steeper 9 x 10 propeller wins.
max_blade_cl = 1.2
motors = {  # Kv [rpm/V], resistance [ohm], no-load current [A], max. current [A], mass [kg]
    "A": (1250, 0.070, 1.2, 30, 0.072),
    "B": (900, 0.050, 1.0, 35, 0.110),
    "C": (700, 0.055, 0.9, 40, 0.140),
    "D": (500, 0.080, 0.7, 35, 0.160),
    "E": (380, 0.100, 0.6, 30, 0.200),
}
cell_voltage = 3.6  # lithium-polymer cell, average under load [V]
cell_voltage_low = 3.4  # nearly empty, under load [V]
battery_specific_energy = 168  # of the whole pack [Wh/kg] (assumption)
esc_efficiency = 0.95  # electronic speed controller (assumption)
max_mass_share = 0.5  # of motor and battery in the airplane's mass (assumption)

### Thrust
rho = asb.Atmosphere(altitude=0).density()  # kg/m^3


def drag(speed):
    q = 0.5 * rho * speed**2
    CL = weight / (q * wing_area)
    CD = CD0 + CL**2 / (np.pi * oswald_efficiency * span**2 / wing_area)
    return q * wing_area * CD


thrust_cruise = drag(cruise_speed)
thrust_climb = drag(climb_speed) + weight * climb_rate / climb_speed


### Propeller
def propeller(rpm, required_thrust, speed, diameter, pitch):
    """Thrust and torque of a two-blade propeller, from 15 blade elements."""
    # Momentum theory: the air gets half of its extra speed ahead of the propeller.
    disk_area = np.pi / 4 * diameter**2
    slipstream_speed = np.sqrt(speed**2 + 2 * required_thrust / (rho * disk_area))
    axial_speed = (speed + slipstream_speed) / 2  # at the propeller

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
        "max cl": np.max(cl),
    }


def match_thrust(*args):
    """The state of a propeller at the speed where it gives the required thrust."""
    rpm = optimize.brentq(
        lambda rpm: propeller(rpm, *args)["thrust"] - args[0], 1000, 30000
    )
    return propeller(rpm, *args)


### Try every pair. A small propeller loses power by speeding up the air a lot, a large one
### by blade friction. A motor with a lower Kv needs less current, but more voltage.
battery_hours = endurance / 60 / (1 - reserve)  # at cruise power, from full to empty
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
        # Either cruise or climb can be the harder case.
        current = max(motor["current"], motor_climb["current"])
        blade_cl = max(cruise["max cl"], climb["max cl"])
        if current > max_current or blade_cl > max_blade_cl:
            continue
        energy = motor["electrical power"] / esc_efficiency * battery_hours  # Wh
        pairs.append(
            {
                "name": name,
                "diameter": diameter,
                "pitch": pitch,
                "cruise": cruise,
                "motor": motor,
                "motor climb": motor_climb,
                "energy": energy,
                "mass": mass + energy / battery_specific_energy,
            }
        )
if not pairs:
    raise ValueError(
        "No pair stays within the current and blade-stall limits: add larger motors or "
        "propellers, or reduce the weight, climb rate or speed."
    )

### The choice
best = min(pairs, key=lambda pair: pair["mass"])
cruise, motor, motor_climb = best["cruise"], best["motor"], best["motor climb"]
mass_share = best["mass"] * 9.81 / weight
if mass_share > max_mass_share:
    raise ValueError(
        f"Motor and battery take {best['mass']:.1f} kg, {mass_share:.0%} of the airplane "
        f"(limit {max_mass_share:.0%}): reduce the speed, drag or endurance."
    )
# The speed controller can only lower the voltage, so a nearly empty battery must still give
# the highest voltage that the motor needs.
voltage = max(motor["voltage"], motor_climb["voltage"])
cells = int(np.ceil(voltage / cell_voltage_low))
capacity = best["energy"] / (cells * cell_voltage)  # Ah
battery_power = motor["electrical power"] / esc_efficiency
useful_power = thrust_cruise * cruise_speed

print(f"Motor {best['name']}, Kv {motors[best['name']][0]} rpm/V")
print(f"Propeller {best['diameter']} x {best['pitch']} in")
print(f"Battery of {cells} cells in series, {capacity:.1f} Ah")
print(f"  for {endurance:.0f} min in cruise, with {reserve:.0%} left")
print(f"Motor and battery: {best['mass']:.2f} kg, {mass_share:.0%} of the airplane")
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

### Check: a textbook estimate of the shaft power, 80% of the efficiency of an ideal propeller
shaft_power_estimate = propeller_shaft_power_from_thrust(
    thrust_force=thrust_cruise,
    area_propulsive=np.pi / 4 * (best["diameter"] * 0.0254) ** 2,
    airspeed=cruise_speed,
    rho=rho,
    propeller_coefficient_of_performance=0.8,
)
difference = shaft_power_estimate / motor["shaft power"] - 1
print("\nCheck: shaft power in cruise")
print(f"  blade elements {motor['shaft power']:.1f} W")
print(f"  80% of ideal   {shaft_power_estimate:.1f} W, difference {difference:.1%}")
