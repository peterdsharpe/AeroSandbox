"""How far does my airplane fly, and how much fuel or battery does that take?

Flies a climb, a cruise, a reserve and a descent with `asb.Mission`, at many speeds and
altitudes, and finds the longest range. The drag is a parabola, with assumed
coefficients. The engine is the piston engine of AeroSandbox's library. For a battery,
set `electric` to True. The propeller has a constant efficiency, which is optimistic in
the climb. The inputs are for a Cessna 172S. The check is Breguet's range equation, with
the same drag and engine. Not covered: wind, taxi and takeoff.
"""

from typing import TypedDict, Unpack

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.power_gas import piston_engine_performance

##### Inputs: change these for your airplane
mass_empty = 762.0  # kg, without payload, fuel and battery
payload = 240.0  # kg, people and baggage
mass_takeoff_max = 1157.0  # kg
wing_area = 16.2  # m^2
span = 11.0  # m
CD0 = 0.033  # drag coefficient at zero lift, of the whole airplane (assumption)
oswald_efficiency = 0.75  # for the drag due to lift (assumption)
CL_max = 1.5  # of the airplane without flaps (assumption)

engine_power = 134e3  # W, rated shaft power at sea level, all engines together
propeller_efficiency = 0.76  # in cruise, of a fixed-pitch propeller (assumption)
critical_altitude = None  # m, up to which a turbocharger holds the rated power
fuel_capacity = 144.0  # kg, usable: 201 L of gasoline
fuel_per_energy = 7.27e-8  # kg/J at full power (262 g/kWh); small engines need more

electric = False  # True: a battery and a motor, instead of the fuel and the engine
battery_mass = 144.0  # kg
battery_specific_energy = 200.0  # Wh/kg, whole pack (assumption)
usable_battery = 0.80  # part of the energy
motor_efficiency = 0.90  # with the controller and the wiring (assumption)

altitudes = [1000.0, 2000.0, 3000.0, 4000.0]  # m, of the cruise; to compare
altitude_start = 0.0  # m, of takeoff and landing
slowest_cruise = 1.2  # times the stall speed; the longest range may lie at this limit
fastest_cruise = 66.0  # m/s on the airspeed indicator, for the structure
descent_rate = 2.5  # m/s
reserve_time = 45 * 60  # s, at the speed and altitude of the cruise
trip_distance = 500e3  # m, of a flight for which you want to know the fuel
g = 9.81  # m/s^2


##### Drag [N], engine and motor. Replace them if you have better models.
def drag(op_point, lift):
    q_area = op_point.dynamic_pressure() * wing_area
    CL = lift / q_area
    return q_area * (CD0 + CL**2 / (np.pi * oswald_efficiency * span**2 / wing_area))


def engine(op_point, throttle=1.0):
    return piston_engine_performance(
        op_point, engine_power, throttle, critical_altitude, fuel_per_energy
    )


def thrust_available(op_point):
    power = engine_power if electric else engine(op_point)["power_available"]
    return propeller_efficiency * power / op_point.velocity


def fuel_flow(op_point, thrust):  # kg/s, for the total thrust [N]
    return engine(op_point, thrust / thrust_available(op_point))["fuel_flow"]


def electric_power(op_point, thrust):  # W, from the battery
    return thrust * op_point.velocity / (propeller_efficiency * motor_efficiency)


##### Masses. Fuel fills the tanks, up to the takeoff mass limit.
class Known(TypedDict, total=False):  # What `Mission.run()` is told of the flight
    mass_initial: float
    mass_final: float
    energy: float
    distance: float


mass_dry = mass_empty + payload
room = mass_takeoff_max - mass_dry
if room <= 0 or (electric and room < battery_mass):
    raise ValueError(f"Below `mass_takeoff_max`, {room:.4g} kg are left for energy.")
if electric:
    mass_takeoff = mass_dry + battery_mass
    energy = 3600 * battery_mass * battery_specific_energy * usable_battery  # J
    known_mass, limit = Known(mass_initial=mass_takeoff), Known(energy=energy)
else:
    mass_takeoff = mass_dry + min(fuel_capacity, room)
    known_mass, limit = Known(mass_final=mass_dry), Known(mass_initial=mass_takeoff)


##### The flight. Speeds are equivalent airspeeds: what the airspeed indicator shows.
def fly(speed, altitude, **limit: Unpack[Known]):  # The cruise is as long as the limit allows
    mission = asb.Mission(
        drag,
        fuel_flow=None if electric else fuel_flow,
        electric_power=electric_power if electric else None,
        thrust_available=thrust_available,
        altitude=altitude_start,
    )
    mission.climb(altitude, equivalent_airspeed=climb_speed)  # at full power
    mission.cruise(equivalent_airspeed=speed)
    mission.loiter(reserve_time, equivalent_airspeed=speed)
    mission.descend(altitude_start, descent_rate, equivalent_airspeed=speed)
    flight = mission.run(**(known_mass | limit))
    hours = (flight["time"] - reserve_time) / 3600
    return {**flight, "speed": speed, "altitude": altitude, "hours": hours}


def used(flight):  # Fuel [kg] or energy [kWh]
    return flight["energy"] / 3.6e6 if electric else flight["fuel"]


stall_speed = np.sqrt(2 * mass_takeoff * g / (1.225 * wing_area * CL_max))
climb_speed = 1.3 * stall_speed
speeds = np.arange(slowest_cruise * stall_speed, fastest_cruise, 0.07 * stall_speed)

print("            Longest range                Fastest cruise")
print("Altitude    Range  True speed   Time     Range  True speed   Time")
flights = []
for altitude in altitudes:
    found, problem = [], None
    for speed in speeds:
        try:
            found.append(fly(speed, altitude, **limit))
        except ValueError as error:  # Not enough power, fuel or energy
            problem = problem or error
    line = f"{altitude:6.0f} m"
    if found:
        for flight in max(found, key=lambda flight: flight["distance"]), found[-1]:
            cruise = flight["segments"][1]
            line += f"{flight['distance'] / 1e3:7.0f} km"
            line += f"{cruise['distance'] / cruise['time']:8.1f} m/s"  # true airspeed
            line += f"{flight['hours']:5.1f} h"
    problem = problem or f"`fastest_cruise` < {slowest_cruise * stall_speed:.0f} m/s."
    print(line if found else f"{line}   Not possible. {problem}")
    flights += found
if not flights:
    raise ValueError("No altitude is possible: see the reasons in the table above.")

##### The longest flight, and the trip
best = max(flights, key=lambda flight: flight["distance"])
reserve = best["segments"][2]
unit = "kWh" if electric else "kg of fuel"
print(f"\nLongest range: {best['distance'] / 1e3:.0f} km at {best['altitude']:.0f} m,")
print(f"  with {best['speed']:.1f} m/s on the airspeed indicator")
print(f"  {used(best) - used(reserve):.4g} {unit}, and {used(reserve):.4g} in reserve")
shortest = best["distance"] - best["segments"][1]["distance"]  # without the cruise
if shortest < trip_distance < best["distance"]:
    trip = fly(best["speed"], best["altitude"], distance=trip_distance)
    trip_used = used(trip) - used(trip["segments"][2])
    print(f"Trip of {trip_distance / 1e3:.0f} km at the same speed and altitude:")
    print(f"  {trip_used:.4g} {unit}, {trip['hours']:.1f} h")
else:
    print(f"`trip_distance` is not between {shortest / 1e3:.0f} km (climb and descent)")
    print("  and the longest range. Change it, or `altitudes`.")

##### Check: Breguet's range equation, with the values from the middle of the cruise
history = best["history"]
i = np.argmin(np.abs(history["distance"] - best["distance"] / 2))
lift_to_drag = history["mass"][i] * g / history["drag"][i]
power = history["thrust"][i] * history["velocity"][i]
if electric:
    energy_per_weight = (best["energy"] - reserve["energy"]) / (mass_takeoff * g)
    breguet = power / history["electric_power"][i] * lift_to_drag * energy_per_weight
else:
    mass_ratio = mass_takeoff / (mass_takeoff - best["fuel"] + reserve["fuel"])
    breguet = power / history["fuel_flow"][i] * lift_to_drag / g * np.log(mass_ratio)
print(f"\nCheck: Breguet's equation, without climb and descent: {breguet / 1e3:.0f} km")
print(f"  Difference: {breguet / best['distance'] - 1:+.1%}")
