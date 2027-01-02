"""
Which motor, propeller and battery does my electric airplane need?

Gets the thrust for cruise and climb from a simple drag estimate, and finds the rpm and
torque that each propeller of a size range needs for it, with blade element momentum
theory. Then it picks the propeller and motor with the least mass of motor and battery.
Only the diameter and pitch of a propeller are known, so the script assumes a typical
blade. Compared with wind-tunnel tests of 77 propellers, half of the results for thrust
and power in flight are off by more than 12 to 20%, and 1 in 10 by more than 35% (50%
near the best efficiency). The motors are made up: replace them with real ones. Motor
cooling and takeoff are not checked. The script runs for about a minute.
"""

from itertools import product
from typing import Any

from scipy.interpolate import PchipInterpolator

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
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
altitude = 0.0  # m

### Inputs: components
diameters = range(9, 14)  # inches; ground clearance sets the largest
pitches = [6, 7, 8, 9, 10, 12]  # inches per turn; steeper blades stall at takeoff
# APC's limit for thin electric propellers [rpm x inches]
max_rpm_times_diameter = 150_000
# Angle of attack on the outer 60% of the blades, to avoid stall [deg] (assumption)
max_blade_alpha = 10.0
motors = {  # Kv [rpm/V], resistance [ohm], no-load and max. current [A], mass [kg]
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
atmosphere = asb.Atmosphere(altitude=altitude)


def drag(speed):
    q = 0.5 * atmosphere.density() * speed**2
    CL = weight / (q * wing_area)
    CD = CD0 + CL**2 / (np.pi * oswald_efficiency * span**2 / wing_area)
    return q * wing_area * CD


# From here on, arrays with two values are for cruise and climb.
speeds = np.array([cruise_speed, climb_speed])
thrusts = np.array(
    [drag(cruise_speed), drag(climb_speed) + weight * climb_rate / climb_speed]
)


### Propeller
def match_thrusts(diameter, pitch):
    """Get rpm, torque and blade angle of attack where a propeller gives the thrusts."""
    # Analyze a range of rpm, from windmilling to the largest, at both speeds, and then
    # interpolate. One station in each part of the blade is enough here, and saves time.
    rpm = np.geomspace(
        30 * min(speeds) / (pitch * u.inch), max_rpm_times_diameter / diameter, 10
    )
    aero = asb.BladeElementMomentum(
        asb.Propeller.from_diameter_and_pitch(diameter * u.inch, pitch * u.inch),
        asb.OperatingPoint(atmosphere, velocity=np.repeat(speeds, len(rpm))),
        rpm=np.tile(rpm, 2),
        radial_resolution=1,
    ).run()
    outer_blade = aero["r"] > 0.4 * diameter * u.inch / 2
    alpha = np.max(aero["alpha_deg"][:, outer_blade], axis=1)

    matches = []
    for i, thrust in enumerate(thrusts):
        thrust_curve, torque_curve, alpha_curve = [
            PchipInterpolator(rpm, np.reshape(y, (2, -1))[i])
            for y in [aero["thrust"], aero["torque"], alpha]
        ]
        solutions = thrust_curve.solve(thrust, extrapolate=False)
        # Without a solution, the propeller is too small for this thrust.
        x = solutions[0] if len(solutions) else np.nan
        matches.append([x, torque_curve(x), alpha_curve(x)])
    return np.transpose(matches)


### Try every pair. A small propeller loses power by speeding up the air a lot, a large
### one by blade friction. A motor with a lower Kv needs less current, but more voltage.
battery_hours = endurance / 60 / (1 - reserve)  # at cruise power, from full to empty
pairs: list[dict[str, Any]] = []  # Of each pair that works: its name, sizes, energy and mass
for diameter, pitch in product(diameters, pitches):
    rpm, torque, blade_alpha = match_thrusts(diameter, pitch)
    if not np.all(blade_alpha <= max_blade_alpha):  # Also if there is no solution
        continue
    for name, (kv, resistance, no_load_current, max_current, mass) in motors.items():
        motor = electric.motor_electric_performance(
            rpm=rpm,
            torque=torque,
            kv=kv,
            resistance=resistance,
            no_load_current=no_load_current,
        )
        # Either cruise or climb can be the harder case.
        if max(motor["current"]) > max_current:
            continue
        energy = motor["electrical_power"][0] / esc_efficiency * battery_hours  # Wh
        pairs.append(
            {
                "name": name,
                "diameter": diameter,
                "pitch": pitch,
                "energy": energy,
                "voltage": max(motor["voltage"]),
                "mass": mass + energy / battery_specific_energy,
            }
        )
if not pairs:
    raise ValueError(
        "No pair stays within the limits on current, blade stall and rpm: add larger "
        "motors or propellers, or reduce the weight, climb rate or speed."
    )

### The choice
best = min(pairs, key=lambda pair: pair["mass"])
mass_share = best["mass"] * 9.81 / weight
if mass_share > max_mass_share:
    raise ValueError(
        f"Motor and battery take {best['mass']:.1f} kg, {mass_share:.0%} of the weight"
        f" (limit {max_mass_share:.0%}): reduce the speed, drag or endurance."
    )
# The speed controller can only lower the voltage, so a nearly empty battery must still
# give the highest voltage that the motor needs.
cells = int(np.ceil(best["voltage"] / cell_voltage_low))
capacity = best["energy"] / (cells * cell_voltage)  # Ah

# Analyze the chosen pair once more, with its battery and without interpolation.
kv, resistance, no_load_current, *_ = motors[best["name"]]
diameter, pitch = best["diameter"] * u.inch, best["pitch"] * u.inch
final = electric.motor_propeller_battery_performance(
    propeller=asb.Propeller.from_diameter_and_pitch(diameter, pitch),
    op_point=asb.OperatingPoint(atmosphere, velocity=speeds),
    thrust=thrusts,
    battery_voltage=cells * cell_voltage,
    kv=kv,
    resistance=resistance,
    no_load_current=no_load_current,
    esc_efficiency=esc_efficiency,
)

print(f"Motor {best['name']}, Kv {kv} rpm/V")
print(f"Propeller {best['diameter']} x {best['pitch']} in")
at_edge = best["diameter"] in (min(diameters), max(diameters))
if at_edge or best["pitch"] in (min(pitches), max(pitches)):
    print("  This is at the end of the range of sizes: try a wider range.")
print(f"Battery of {cells} cells in series, {capacity:.1f} Ah")
print(f"  for {endurance:.0f} min in cruise, with {reserve:.0%} left")
print(f"Motor and battery: {best['mass']:.2f} kg, {mass_share:.0%} of the airplane\n")
print(f"{'':25}    Cruise    Climb")
for label, values, digits in [
    ("Speed [m/s]", speeds, 1),
    ("Thrust [N]", final["thrust"], 2),
    ("Propeller [rpm]", final["rpm"], 0),
    ("Torque [N m]", final["torque"], 3),
    ("Motor voltage [V]", final["motor_voltage"], 1),
    ("Motor current [A]", final["motor_current"], 1),
    ("Throttle", final["throttle"], 2),
    ("Power from battery [W]", final["battery_power"], 1),
    ("Propeller efficiency", final["propeller_efficiency"], 3),
    ("Motor efficiency", final["motor_efficiency"], 3),
    ("Overall efficiency", final["overall_efficiency"], 3),
]:
    print(f"{label:25}{values[0]:10.{digits}f}{values[1]:9.{digits}f}")

### Check: a textbook estimate, 80% of the efficiency of an ideal propeller
shaft_power = final["shaft_power"][0]
shaft_power_estimate = propeller_shaft_power_from_thrust(
    thrust_force=thrusts[0],
    area_propulsive=np.pi / 4 * diameter**2,
    airspeed=cruise_speed,
    rho=atmosphere.density(),
    propeller_coefficient_of_performance=0.8,
)
print("\nCheck: shaft power in cruise")
print(f"  blade elements {shaft_power:.1f} W")
print(f"  80% of ideal   {shaft_power_estimate:.1f} W", end="")
print(f", difference {shaft_power_estimate / shaft_power - 1:.1%}")
