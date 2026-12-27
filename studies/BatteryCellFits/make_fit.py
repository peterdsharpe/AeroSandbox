"""
Fits the resistances, the RC pair and the thermal numbers of `aerosandbox.library.power_battery.LG_M50` to
measured discharges, and reports the errors on these and on held-out ones.

Usage:

    python make_fit.py path/to/a/folder/for/the/data

Data, downloaded into that folder at the first run (about 20 MB), not in this repository:

    Catenaro, E. and Onori, S., "Experimental data of three lithium-ion batteries under galvanostatic discharge tests
    at different C-rates and operating temperatures", Mendeley Data, v2 (2021), doi:10.17632/kxsbr4x3j2.2, licensed
    CC BY 4.0. Described in Data in Brief 35, 106894 (2021). Cell 1 of their LG M50 (INR21700-M50, "NMC"), discharged
    at 5, 10, 15 and 25 A (1, 2, 3 and 5C) in a thermal chamber at 5, 25 and 35 C, after a full charge and a rest of
    one hour. Voltage, current and skin temperature, each second.

    Chen, C.-H. et al., "Experimental data for 'Development of Experimental Techniques for Parameterization of
    Multi-scale Lithium-ion Battery Models'", Zenodo (2020), doi:10.5281/zenodo.4032561, licensed CC BY 4.0. Three LG
    M50 cells, discharged at 0.5, 2.5, 5 and 7.5 A (C/10 to 1.5C) at about 27 C, each after a full charge and a rest
    of two hours. Voltage, current, skin and chamber temperatures.

    The open-circuit voltage's fits (`open_circuit_voltage_LG_M50()`) are checked against the measured potentials of
    the electrodes that come with PyBaMM (BSD-3-Clause license, copyright (c) 2018, the PyBaMM team).

The fit: the cell's capacity, R_0, the RC pair (R_1, C_1), the activation energy, the heat capacity, and the heat
conductance of Chen's chamber, all at once, to Chen's discharges at C/2 to 1.5C. These are the cells whose electrodes
give the open-circuit voltage. Each discharge starts at the state of charge whose open-circuit voltage is that at the
end of the rest before it, with the RC voltage at zero, and at the measured temperature. The ambient temperature is
the chamber's (Chen), or that of the cell at the end of the rest (Catenaro). In an `asb.Opti`, the states are
variables every 10 s (or at each sample, if these are farther apart), joined by `opti.constrain_derivative()`. The fit
maximizes the likelihood of Gaussian errors of the voltage and the temperature with unknown standard deviations, so it
weighs the two by no number of ours.

The activation energy comes from the self-heating within Chen's runs (from 27 C to up to 55 C). The script shows how
much worse the fit gets with half or twice the value, and fits Catenaro's cell at its three ambient temperatures for a
second estimate.

Held out: Chen's discharges at C/10, and all of Catenaro's. Catenaro's cell differs from Chen's: at 1C, its voltage
drops by about 25 mOhm times the current more in the first 10 s, and it gives about 4.5% less charge. Its tests at
25, 35 and 5 C were made in that order, a month apart (September to November 2019), so aging and temperature are
mixed in them. Its chambers are not Chen's either, so their heat conductances are fitted, with the cell's numbers
held. All runs are reported as a simulation with `scipy.integrate.solve_ivp`, at the data's own times, and also with
the measured temperature, which needs no heat conductance.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.power_battery import (
    BatteryCell,
    _negative_electrode_potential_LG_M50,
    _positive_electrode_potential_LG_M50,
    open_circuit_voltage_LG_M50,
)

if len(sys.argv) != 2:
    sys.exit("Usage: python make_fit.py path/to/a/folder/for/the/data")
folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)

# Mendeley's site refuses Python's own user agent
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}


def download(url: str, path: Path, sha256: str | None = None) -> Path:
    if not path.exists():
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=HEADERS), timeout=120
        ) as response:
            data = response.read()
        if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError(f"{path.name} is not the published file.")
        path.write_bytes(data)
    return path


### Catenaro and Onori's discharges of cell 1, and Chen et al.'s three cells
catenaro = json.loads(
    download(
        "https://data.mendeley.com/public-api/datasets/kxsbr4x3j2",
        folder / "catenaro.json",
    ).read_text(encoding="utf-8")
)
assert catenaro["data_licence"]["short_name"] == "CC BY 4.0"
for file in catenaro["files"]:
    name = file["filename"]
    if name.startswith("NMC_k1_") and "_0_05C_" not in name:
        download(
            file["content_details"]["download_url"],
            folder / name,
            file["content_details"]["sha256_hash"],
        )
for cell in ("02", "03", "04"):
    download(
        f"https://zenodo.org/api/records/4032561/files/LGM50_cell{cell}.csv/content",
        folder / f"LGM50_cell{cell}.csv",
    )
pybamm = "https://raw.githubusercontent.com/pybamm-team/PyBaMM/f0c3b29de4d478ca7f0a12c40fdc9879f4bfd57f/packages/pybamm/src/pybamm/input/parameters/lithium_ion/data"


def get_initial_state_of_charge(rest_voltage: float) -> float:
    return brentq(lambda s: open_circuit_voltage_LG_M50(s) - rest_voltage, -0.2, 1.2)


def make_run(name, chamber, time, current, voltage, temperature, rest_voltage, ambient):
    return {
        "name": name,
        "chamber": chamber,
        "time": np.array(time - time[0]),
        "current": float(np.mean(current)),  # Constant within the noise
        "voltage": np.array(voltage),
        "temperature": np.array(temperature) + 273.15,
        "initial_state_of_charge": get_initial_state_of_charge(rest_voltage),
        "ambient_temperature": ambient + 273.15,
    }


runs = []
for c_rate in (1, 2, 3, 5):
    for celsius in (5, 25, 35):
        df = pd.read_excel(folder / f"NMC_k1_{c_rate}C_{celsius:02d}degC.xlsx")
        rest, discharge = (
            df[df["Step_Index"] == i] for i in (4, 5)
        )  # Each file: rest, charge, rest, discharge, rest
        assert (discharge["Current(A)"] < 0).all() and (rest["Current(A)"] == 0).all()
        runs.append(
            make_run(
                f"Catenaro, {c_rate}C, {celsius} C",
                f"Catenaro's chamber at {celsius} C",
                discharge["Test_Time(s)"].to_numpy(),
                -discharge["Current(A)"].to_numpy(),  # Positive in discharge
                discharge["Voltage(V)"].to_numpy(),
                discharge["Surface_Temp(degC)"].to_numpy(),
                rest["Voltage(V)"].iloc[-1],
                rest["Surface_Temp(degC)"].iloc[-1],
            )
        )
for cell in ("02", "03", "04"):
    df = pd.read_csv(folder / f"LGM50_cell{cell}.csv", skiprows=13)
    steps = df.groupby("Step", sort=True)
    modes = steps["Md"].first()
    for step, mode in modes.items():
        # A discharge after a rest after a charge: the cell was full
        if mode == "D" and modes.get(step - 1) == "R" and modes.get(step - 2) == "C":
            discharge, rest = steps.get_group(step), steps.get_group(step - 1)
            runs.append(
                make_run(
                    f"Chen, cell {cell}, {discharge['Current [A]'].mean():.1f} A",
                    "Chen's chamber",
                    discharge["Test Time [s]"].to_numpy(),
                    discharge["Current [A]"].to_numpy(),
                    discharge["Voltage [V]"].to_numpy(),
                    discharge["Temperature Cell [degC]"].to_numpy(),
                    rest["Voltage [V]"].iloc[-1],
                    discharge["Temperature Chamber [degC]"].mean(),
                )
            )
CELL = ("capacity", "series_resistance", "rc_resistance", "rc_capacitance", "activation_energy", "heat_capacity")
GUESSES = dict(
    capacity=5 * 3600,
    series_resistance=0.02,
    rc_resistance=0.01,
    rc_capacitance=3e3,
    activation_energy=3e4,
    heat_capacity=70,
)


def make_cell(p) -> BatteryCell:
    return BatteryCell(
        capacity=p["capacity"],
        open_circuit_voltage=open_circuit_voltage_LG_M50,
        series_resistance=p["series_resistance"],
        rc_resistances=[p["rc_resistance"]],
        rc_capacitances=[p["rc_capacitance"]],
        activation_energy=p["activation_energy"],
        reference_temperature=298.15,
        heat_capacity=p["heat_capacity"],
    )


def get_heat_conductance(run, parameters):
    """That of the run's chamber, which belongs to the installation, not to the cell."""
    return parameters[f"heat_conductance in {run['chamber']}"]


def simulate(run, parameters, measured_temperature: bool = False):
    """
    The voltage, temperature, state of charge and RC voltage at the run's times; with `measured_temperature`, the
    others at the measured temperature.
    """
    cell = make_cell(parameters)
    environment = dict(
        ambient_temperature=run["ambient_temperature"],
        heat_conductance=get_heat_conductance(run, parameters),
    )

    def get_rates(t, y):
        if measured_temperature:
            y = [y[0], np.interp(t, run["time"], run["temperature"]), y[2]]
        p = cell.performance(run["current"], y[0], y[1], [y[2]], **environment)
        return [
            p["state_of_charge_rate"],
            0 if measured_temperature else p["temperature_rate"],
            p["rc_voltage_rates"][0],
        ]

    solution = solve_ivp(
        get_rates,
        (0, run["time"][-1]),
        [run["initial_state_of_charge"], run["temperature"][0], 0],
        t_eval=run["time"],
        rtol=1e-8,
        atol=1e-10,
        max_step=10,  # Not across the steps of the measured temperature
    )
    state_of_charge, temperature, rc_voltage = solution.y
    if measured_temperature:
        temperature = run["temperature"]
    voltage = cell.performance(
        run["current"], state_of_charge, temperature, [rc_voltage], **environment
    )["voltage"]
    return voltage, temperature, state_of_charge, rc_voltage


def fit(
    fitted: list[dict], fixed: dict | None = None, guesses: dict | None = None
) -> tuple[dict, float]:
    """
    Fit the cell and the heat conductance of each chamber to some runs, with the numbers in `fixed` held. Return all
    numbers, and the negative logarithm of the likelihood per point.
    """
    fixed = fixed or {}
    guesses = {
        **GUESSES,
        **{f"heat_conductance in {run['chamber']}": 0.1 for run in fitted},
        **(guesses or {}),
    }
    opti = asb.Opti()
    parameters = {
        key: fixed[key]
        if key in fixed
        else opti.variable(init_guess=guess, log_transform=True)
        for key, guess in guesses.items()
    }
    cell = make_cell(parameters)
    squared_errors = {"voltage": 0, "temperature": 0}
    n_points = 0
    for run in fitted:
        # The states every 10 s, or at each sample if these are farther apart
        every = slice(None, None, max(1, round(10 / np.median(np.diff(run["time"])))))
        time = run["time"][every]
        n = len(time)
        n_points += n
        # Start from a simulation with the guesses
        _, *guess = (x[every] for x in simulate(run, {**guesses, **fixed}))
        temperature = opti.variable(init_guess=guess[0], scale=300)
        state_of_charge = opti.variable(init_guess=guess[1])
        rc_voltage = opti.variable(init_guess=guess[2], scale=0.05)
        performance = cell.performance(
            current=run["current"],
            state_of_charge=state_of_charge,
            temperature=temperature,
            rc_voltages=[rc_voltage],
            ambient_temperature=run["ambient_temperature"],
            heat_conductance=get_heat_conductance(run, parameters),
        )
        for variable, rate in [
            (state_of_charge, performance["state_of_charge_rate"]),
            (temperature, performance["temperature_rate"]),
            (rc_voltage, performance["rc_voltage_rates"][0]),
        ]:
            opti.constrain_derivative(
                derivative=rate, variable=variable, with_respect_to=time
            )
        opti.subject_to(
            [
                state_of_charge[0] == run["initial_state_of_charge"],
                temperature[0] == run["temperature"][0],
                rc_voltage[0] == 0,
            ]
        )
        squared_errors["voltage"] += np.sum(
            (performance["voltage"] - run["voltage"][every]) ** 2
        )
        squared_errors["temperature"] += np.sum(
            (temperature - run["temperature"][every]) ** 2
        )
    # The negative logarithm of the likelihood, per point, with the standard deviations of the errors as unknowns. (At
    # their optimum, this is the sum of the logarithms of the squared errors. Written so, the Hessian would be dense.)
    deviations = {
        "voltage": opti.variable(init_guess=0.05, log_transform=True),
        "temperature": opti.variable(init_guess=2, log_transform=True),
    }
    objective = sum(
        squared_errors[key] / (2 * n_points * deviation**2) + np.log(deviation)
        for key, deviation in deviations.items()
    )
    opti.minimize(objective)
    sol = opti.solve(max_iter=500, max_runtime=1200, verbose=False)
    return {k: float(v) for k, v in sol(parameters).items()}, float(sol(objective))


def describe(parameters: dict) -> str:
    p = parameters
    return (
        f"Q = {p['capacity'] / 3600:.3f} A h, R_0 = {1e3 * p['series_resistance']:.1f} mOhm, "
        f"R_1 = {1e3 * p['rc_resistance']:.1f} mOhm, C_1 = {p['rc_capacitance']:.4g} F "
        f"(tau = {p['rc_resistance'] * p['rc_capacitance']:.0f} s), E_a = {p['activation_energy'] / 1e3:.1f} kJ/mol, "
        f"m c_p = {p['heat_capacity']:.1f} J/K, "
        + ", ".join(
            f"hA {key.removeprefix('heat_conductance ')} = {value:.3f} W/K"
            for key, value in p.items()
            if key.startswith("heat_conductance")
        )
    )


chen = [r for r in runs if r["name"].startswith("Chen")]
catenaro = [r for r in runs if r["name"].startswith("Catenaro")]
fitted = [r for r in chen if r["current"] > 1]  # C/2 to 1.5C; C/10 is held out
parameters, likelihood = fit(fitted)
print("Fitted to Chen et al.'s three cells at C/2 to 1.5C:")
print("    " + describe(parameters))
print("    " + ", ".join(f"{k}={parameters[k]:.4g}" for k in CELL))

### How well these runs determine the activation energy: the same fit with it held at other values
print("With E_a held at other values, the increase of the negative log-likelihood per point:")
for factor in (0, 0.5, 2):
    held, held_likelihood = fit(
        fitted, {"activation_energy": factor * parameters["activation_energy"]}
    )
    print(f"    E_a = {held['activation_energy'] / 1e3:5.1f} kJ/mol: +{held_likelihood - likelihood:.4f}")

### A second estimate, from Catenaro's cell at three ambient temperatures, with its own resistances and capacity. (Its
# fit has more than one optimum; this one is the nearest to Chen's cell.)
others, _ = fit(
    [r for r in catenaro if r["current"] < 20],
    guesses={k: parameters[k] for k in CELL},
)
print("Fitted, instead, to Catenaro's cell 1 at 1 to 3C and 5, 25 and 35 C:")
print("    " + describe(others))

### Catenaro's chambers are not Chen's: their heat conductances, for the cell of Chen's fit
chambers, _ = fit(
    [r for r in catenaro if r["current"] < 20], {k: parameters[k] for k in CELL}, others
)
parameters |= chambers


### The errors, by a simulation of each run
def get_rms(error, run, start=0.0, end=1.0):
    """The RMS of the error from one fraction of the run's duration to another."""
    fraction = run["time"] / run["time"][-1]
    return np.sqrt(np.mean(error[(start <= fraction) & (fraction <= end)] ** 2))


rows = []
for run in runs:
    voltage, temperature, *_ = simulate(run, parameters)
    voltage_at_measured_temperature, *_ = simulate(
        run, parameters, measured_temperature=True
    )
    rise = run["temperature"] - run["temperature"][0]
    rows.append(
        {
            "run": run["name"],
            "set": "fitted"
            if any(run is r for r in fitted)
            else "held out: Chen, C/10"
            if run in chen
            else "held out: Catenaro, 5C"
            if run["current"] > 20
            else "held out: Catenaro, 1-3C",
            "duration [s]": round(run["time"][-1]),
            "voltage RMS error [mV]": 1e3 * get_rms(voltage - run["voltage"], run),
            "same, first 90% of the time [mV]": 1e3
            * get_rms(voltage - run["voltage"], run, end=0.9),
            "same, last 10% [mV]": 1e3 * get_rms(voltage - run["voltage"], run, start=0.9),
            "same, at the measured temperature [mV]": 1e3
            * get_rms(voltage_at_measured_temperature - run["voltage"], run),
            "measured rise [K]": rise[-1],
            "error of the rise at the end [K]": temperature[-1]
            - run["temperature"][0]
            - rise[-1],
            "temperature RMS error [K]": get_rms(temperature - run["temperature"], run),
        }
    )
table = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(table.round(2).to_string(index=False))
for name, group in table.groupby("set"):
    print(
        f"{name}: the RMS of their voltage errors is",
        f"{np.sqrt(np.mean(group['voltage RMS error [mV]'] ** 2)):.1f} mV",
        f"({np.sqrt(np.mean(group['same, first 90% of the time [mV]'] ** 2)):.1f} mV in the first 90% of the time)",
    )

### The open-circuit voltage's fits against the electrodes' measured potentials, within the cell's stoichiometries
for electrode, potential, low, high in [
    ("graphite", _negative_electrode_potential_LG_M50, 0.0279, 0.9014),
    ("nmc", _positive_electrode_potential_LG_M50, 0.2661, 0.9084),
]:
    measured = pd.read_csv(
        download(
            f"{pybamm}/{electrode}_LGM50_ocp_Chen2020.csv",
            folder / f"{electrode}_LGM50_ocp_Chen2020.csv",
        ),
        comment="#",
        names=["stoichiometry", "potential"],
    )
    measured = measured[measured["stoichiometry"].between(low, high)]
    error = potential(measured["stoichiometry"].to_numpy()) - measured["potential"].to_numpy()
    print(
        f"Fit of the {electrode} electrode's potential, from {low} to {high}: RMS error "
        f"{1e3 * np.sqrt(np.mean(error**2)):.1f} mV, largest {1e3 * np.max(np.abs(error)):.1f} mV, "
        f"over {len(error)} points"
    )
