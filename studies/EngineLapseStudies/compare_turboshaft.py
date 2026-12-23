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
