"""
Compares `turboshaft_performance()` with public data.
"""

import numpy as np
import pandas as pd
from get_data import turboshaft_decks

import aerosandbox as asb
import aerosandbox.tools.units as u
from aerosandbox.library.power_turboshaft import turboshaft_performance

### NASA's engine decks, above the altitude where their flat rating ends
decks = turboshaft_decks().reset_index(drop=True)
altitude_flat_rating = decks["engine"].map(
    {"turboshaft_4465hp": 25000, "turboshaft_1120hp": 20000}
)
decks = decks[(decks["Altitude"] >= altitude_flat_rating) & (decks["mach"] >= 0.2)]
group = decks.groupby(["engine", "mach", "altitude"])
decks["throttle"] = decks["power"] / group["power"].transform("max")

atmosphere = asb.Atmosphere(decks["altitude"].values, method="isa")
engine = turboshaft_performance(
    asb.OperatingPoint(
        atmosphere, velocity=decks["mach"].values * atmosphere.speed_of_sound()
    ),
    power_static=decks["power_static"].values,
    throttle=decks["throttle"].values,
    power_specific_fuel_consumption_static=decks["psfc_static"].values,
)
decks["power / model"] = decks["power"] / engine["power"]
decks["psfc / model"] = (decks["fuel_flow"] / decks["power"]) / (
    engine["fuel_flow"] / engine["power"]
)
rated = decks[decks["throttle"] == 1]
for column in ["power / model", "psfc / model"]:
    print(f"\nFull throttle, {column}:")
    print(
        rated.pivot(index=["engine", "Altitude"], columns="mach", values=column).round(
            2
        )
    )
throttle = pd.cut(decks["throttle"], [0.1, 0.3, 0.5, 0.7, 0.99])
print("\nPart throttle:")
print(
    decks.groupby(["engine", throttle], observed=True)["psfc / model"].agg(
        ["mean", "std"]
    )
)

### Allison XT38 in an altitude wind tunnel: NACA RM E53L18a, 1954, Table I. The two hottest runs at
### each condition give the power at the rated turbine inlet temperature of 2060 deg R, by linear
### interpolation or extrapolation. The rated speed is 14,300 rpm, and the static power at sea level
### 2520 hp. The air in the tunnel was between 33 K colder and 25 K warmer than in the standard atmosphere.
### The turbine was replaced before the runs at 15,000 and 45,000 ft, which raised the power by about a tenth.
xt38 = pd.DataFrame(
    [
        [14310, 5000, 0.30, 1871, 540, 1950, 1641, 2023, 1957],  # Runs 13, 8
        [14310, 5000, 0.30, 1867, 449, 1870, 2224, 2000, 2725],  # Runs 19, 20
        [14310, 15000, 0.30, 1267, 475, 1903, 1505, 1993, 1712],  # Runs 59, 60
        [14310, 25000, 0.30, 825, 436, 1755, 705, 1975, 1025],  # Runs 98, 95
        [14310, 35000, 0.31, 518, 434, 1843, 454, 2083, 675],  # Runs 134, 130
        [14310, 35000, 0.59, 613, 436, 1970, 760, 2090, 900],  # Runs 219, 214
        [14310, 45000, 0.29, 312, 440, 1960, 343, 2113, 419],  # Runs 249, 250
        [14018, 15000, 0.30, 1264, 476, 1937, 1555, 2020, 1755],  # Runs 66, 67
        [14018, 25000, 0.30, 823, 437, 1788, 816, 2010, 1116],  # Runs 102, 100
        [14018, 35000, 0.31, 519, 434, 1957, 578, 2103, 713],  # Runs 138, 137
        [14018, 35000, 0.44, 566, 446, 1970, 658, 2103, 809],  # Runs 180, 179
        [14018, 35000, 0.52, 588, 435, 1983, 769, 2083, 877],  # Runs 201, 200
        [14018, 35000, 0.58, 607, 442, 1937, 758, 2070, 885],  # Runs 225, 220
        [14018, 45000, 0.29, 313, 442, 1940, 338, 2067, 398],  # Runs 258, 259
    ],
    columns=[
        "rpm",
        "altitude_ft",
        "mach",
        "p0",
        "T0",
        "T4_a",
        "power_a",
        "T4_b",
        "power_b",
    ],
)
slope = (xt38["power_b"] - xt38["power_a"]) / (xt38["T4_b"] - xt38["T4_a"])
xt38["power"] = xt38["power_b"] + slope * (2060 - xt38["T4_b"])
mach, altitude = xt38["mach"].values, xt38["altitude_ft"].values * u.foot
warmer = (
    xt38["T0"].values / 1.8 / (1 + 0.2 * mach**2)
    - asb.Atmosphere(altitude, method="isa").temperature()
)
atmosphere = asb.Atmosphere(altitude, method="isa", temperature_deviation=warmer)
op_point = asb.OperatingPoint(atmosphere, velocity=mach * atmosphere.speed_of_sound())
model = turboshaft_performance(op_point, 2520 * u.hp)["power"] / u.hp
# The power is proportional to the total pressure, which differs a little from the nominal one.
model *= xt38["p0"].values * u.lbf / u.foot**2 / op_point.total_pressure()
xt38["model / data"] = model / xt38["power"]
print("\nXT38 at the rated turbine inlet temperature:")
print(xt38[["rpm", "altitude_ft", "mach", "T0", "power", "model / data"]].round(3))

### Fuel flow of the PW127F at sea level [hp, kg/min], from "ATR: The Optimum Choice for a Friendly
### Environment", Avions de Transport Regional, 2001, by way of Wikipedia. Relative to 90% power.
data = np.array([[192, 3.06], [825, 5.15], [2132, 8.28], [2192, 8.38], [2475, 9.22]])
engine = turboshaft_performance(
    asb.OperatingPoint(velocity=0), 3200 * u.hp, throttle=data[:, 0] / 3200
)
print(
    "\nPW127F, fuel flow of model / data, at 7, 30, 78, 80 and 90% of the rated power:"
)
ratio = engine["fuel_flow"] / data[:, 1]
print((ratio / ratio[-1]).round(3))
