"""
Checks the motor mass laws of `aerosandbox.library.propulsion_electric`, and fits the resistance and
no-load current in `motor_electric_constants()`.

Usage:

    python make_fit.py path/to/motors.csv

Data:

    motors.csv: Not in this repository, since the source below has no license. The fits used 146
    brushless outrunners by T-Motor and KDE Direct, from 11 g to 2.1 kg, with the specifications of
    their makers. These are the motors of AircraftVerse (Cobb et al., "AircraftVerse: A Large-Scale
    Multimodal Dataset of Aerial Vehicle Designs", 2023). Their values are from the motor library of
    the same UAV design challenge, as copied in https://github.com/Jack020945/personal-project
    (Motors.json, read on 2026-12-23). For 8 of the T-Motor motors, they were compared with the
    pages of the maker's store, and agree.

    The file needs one row per motor, and these columns (in Motors.json, they are called WEIGHT, KV,
    INTERNAL_RESISTANCE, which is in milliohms, IO_IDLE_CURRENT_10V, and MAX_CURRENT):

        "Mass [kg]", "kv [rpm/V]", "Resistance [ohm]", "No-load current [A]", "Max current [A]"

    emrax: 5 axial-flux motors, from 7 to 43 kg, from the maker's datasheets v1.7 (2026,
    https://emrax.com/e-motors/). These are not in the fits. The resistance is twice the "internal
    phase resistance", i.e., that between two phases, in the high-voltage winding.
"""

import sys

import pandas as pd

import aerosandbox.numpy as np
from aerosandbox.library.propulsion_electric import (
    mass_motor_electric,
    motor_electric_constants,
)

if len(sys.argv) != 2:
    sys.exit("Usage: python make_fit.py path/to/motors.csv")

df = pd.read_csv(sys.argv[1])
emrax = pd.DataFrame(
    columns=["Name", "Mass [kg]", "Max torque [N m]", "kv [rpm/V]", "Resistance [ohm]"],
    data=[
        ("EMRAX 188", 7.1, 100, 17.73, 2 * 14.24e-3),
        ("EMRAX 208", 9.4, 150, 15.53, 2 * 12.77e-3),
        ("EMRAX 228", 12.9, 220, 10.14, 2 * 16.09e-3),
        ("EMRAX 268", 21.4, 500, 5.83, 2 * 22.62e-3),
        ("EMRAX 348", 43.1, 1000, 3.18, 2 * 30.21e-3),
    ],
)

torque_constant = 30 / np.pi / df["kv [rpm/V]"]  # [N m / A]
df["Max torque [N m]"] = torque_constant * (
    df["Max current [A]"] - df["No-load current [A]"]
)


def report(name, ratio):
    print(
        f"{name:45s} median {np.median(ratio):.2f}, "
        f"standard deviation of the log {np.std(np.log(ratio)):.2f}"
    )


### Fit the resistance. At a given size, the winding sets R * kv^2.
exponent, log_coefficient = np.polyfit(
    np.log(df["Max torque [N m]"]),
    np.log(df["Resistance [ohm]"] * df["kv [rpm/V]"] ** 2),
    1,
)
print(f"resistance = {np.exp(log_coefficient):.4g} * kv^-2 * max_torque^{exponent:.4g}")

### Fit the no-load current
fraction = np.exp(np.mean(np.log(df["No-load current [A]"] / df["Max current [A]"])))
print(f"no-load current = {fraction:.4g} * max current")

### Check everything
for name, data in {"motors.csv": df, "EMRAX": emrax}.items():
    kv, torque = data["kv [rpm/V]"].values, data["Max torque [N m]"].values
    constants = motor_electric_constants(kv, torque)
    mass = mass_motor_electric(
        max_power=torque * kv * np.pi / 30, kv_rpm_volt=kv, voltage=1, method="ndarc"
    )
    report(f"{name}: mass, model / data", mass / data["Mass [kg]"].values)
    report(
        f"{name}: resistance, model / data",
        constants["resistance"] / data["Resistance [ohm]"].values,
    )
    if "No-load current [A]" in data:
        report(
            f"{name}: no-load current, model / data",
            constants["no_load_current"] / data["No-load current [A]"].values,
        )

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    import aerosandbox.tools.pretty_plots as p

    fig, ax = plt.subplots()
    for name, data in {"T-Motor and KDE Direct": df, "EMRAX": emrax}.items():
        plt.plot(data["Max torque [N m]"], data["Mass [kg]"], ".", label=name)
    torque = np.geomspace(1e-2, 1e3, 100)
    plt.plot(
        torque,
        mass_motor_electric(torque, 30 / np.pi, 1, method="ndarc"),
        label="NDARC model",
    )
    plt.xscale("log")
    plt.yscale("log")
    p.show_plot("Mass of Electric Motors", "Maximum Torque [N m]", "Mass [kg]")
