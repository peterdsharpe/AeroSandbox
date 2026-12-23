"""
Compares `turbofan_performance()` and Mattingly's thrust lapse with public data. The constants of
`turbofan_performance()` were fitted to these data, all at once.
"""

import numpy as np
import pandas as pd
from get_data import (
    cruise_points_of_turbofans,
    turbofan_decks,
    turbofans_at_part_throttle_when_static,
)

import aerosandbox as asb
from aerosandbox.library.propulsion_turbofan import turbofan_performance


def run(df, throttle=1.0, tsfc_static="given"):
    atmosphere = asb.Atmosphere(df["altitude"].values, method="isa")
    op_point = asb.OperatingPoint(
        atmosphere, velocity=df["mach"].values * atmosphere.speed_of_sound()
    )
    engine = turbofan_performance(
        op_point,
        thrust_static=df["thrust_static"].values,
        bypass_ratio=df["bypass_ratio"].values,
        throttle=throttle,
        thrust_specific_fuel_consumption_static=(
            df["tsfc_static"].values if tsfc_static == "given" else tsfc_static
        ),
    )
    M = df["mach"].values
    theta_0 = op_point.total_temperature() / 288.15
    mattingly = (op_point.total_pressure() / 101325) * (
        1 - 0.49 * M**0.5 - 3 * np.maximum(theta_0 - 1, 0) / (1.5 + M)
    )
    return engine, mattingly * df["thrust_static"].values


def summarize(title, ratio, engines):
    error = (ratio - 1).groupby(np.asarray(engines)).agg(["mean", "std", "count"])
    print(f"\n{title}\n{error.round(3)}")


cruise = cruise_points_of_turbofans()
decks = turbofan_decks().reset_index(drop=True)
decks["throttle"] = decks["thrust"] / decks.groupby(["engine", "mach", "altitude"])[
    "thrust"
].transform("max")
rated = decks[(decks["throttle"] == 1) & (decks["mach"] + decks["altitude"] > 0)]

for name, df in {"cruise points": cruise, "decks": rated}.items():
    engines = (
        df["engine"]
        if name == "decks"
        else np.where(df["bypass_ratio"] < 2, "BPR < 2", "BPR > 2")
    )
    engine, mattingly = run(df)
    summarize(f"Thrust, {name}", engine["thrust"] / df["thrust"], engines)
    summarize(f"Thrust by Mattingly, {name}", mattingly / df["thrust"], engines)
    tsfc = engine["fuel_flow"] / engine["thrust"]
    summarize(f"TSFC, {name}", tsfc / (df["fuel_flow"] / df["thrust"]), engines)

engine, mattingly = run(cruise)
families = (
    cruise["engine"]
    .astype(str)
    .str.extract("(CFM56|CF34|CF6|GE90|PW[24]|TFE731|Trent|JT8D|JT9D|RB|Spey)")[0]
)
tsfc = engine["fuel_flow"] / engine["thrust"]
for title, ratio in {
    "thrust": engine["thrust"] / cruise["thrust"],
    "thrust by Mattingly": mattingly / cruise["thrust"],
    "TSFC": tsfc / cruise["tsfc"],
}.items():
    summarize(f"All cruise points, {title}", ratio, np.full(len(cruise), "all"))
    summarize(f"Families, {title}", ratio, families)

### With the built-in estimate of the static TSFC
with_tsfc = cruise[cruise["tsfc"].notna()]
engine, _ = run(with_tsfc, tsfc_static=None)
ratio = engine["fuel_flow"] / engine["thrust"] / with_tsfc["tsfc"]
summarize("TSFC from the estimated static TSFC", ratio, np.full(len(ratio), "all"))
print(f"Lowest and highest: {ratio.min() - 1:+.3f}, {ratio.max() - 1:+.3f}")

### Families that are not among the data for the fit: static TSFC, bypass ratio, and cruise TSFC, from
### Wikipedia, "Thrust-specific fuel consumption" and "General Electric CF34". At Mach 0.8, 35,000 ft.
others = pd.DataFrame(
    [
        ["V2500", 26500.0, 0.355, 5.0, 0.578],
        ["CF34-3", 9220.0, 0.35, 6.2, 0.69],
    ],
    columns=["engine", "thrust_static", "tsfc_static", "bypass_ratio", "tsfc"],
).assign(mach=0.8, altitude=35000 * 0.3048)
engine, _ = run(others)
ratio = engine["fuel_flow"] / engine["thrust"] / others["tsfc"]
summarize("Other families, TSFC", ratio, others["engine"])

### Part throttle
part = decks[(decks["throttle"] > 0.1) & (decks["throttle"] < 0.95)]
full = decks[decks["throttle"] == 1].groupby(["engine", "mach", "altitude"])[
    "fuel_flow"
]
keys = pd.MultiIndex.from_frame(part[["engine", "mach", "altitude"]])
part = part.assign(
    fuel_flow_ratio=part["fuel_flow"] / full.first().reindex(keys).values
)
part = pd.concat([part, turbofans_at_part_throttle_when_static()])
part[["altitude", "bypass_ratio"]] = part[["altitude", "bypass_ratio"]].fillna(0)
part[["thrust_static", "tsfc_static"]] = 1.0
model = (
    run(part, throttle=part["throttle"].values)[0]["fuel_flow"]
    / run(part)[0]["fuel_flow"]
)
for low, high in [(0.05, 0.3), (0.3, 1)]:
    i = (part["throttle"] >= low) & (part["throttle"] < high)
    summarize(
        f"Fuel flow at {low:.0%} to {high:.0%} throttle",
        (model / part["fuel_flow_ratio"])[i.values],
        part["engine"][i],
    )
