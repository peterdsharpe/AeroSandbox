"""
Public data of engines in flight, as tables with the columns:

    * engine: name [str]
    * mach [-], altitude [m]
    * thrust [N] or power [W]; fuel_flow [kg/s]
    * thrust_static [N] or power_static [W]; tsfc_static [kg/(N s)] or psfc_static [kg/J]
    * bypass_ratio [-]

Sources:

    * Cruise points of turbofans: the dataset in `aerosandbox/library/datasets/turbine_engines/`.
    * Engine decks: NASA's Aviary (Apache License 2.0). Their bypass ratio is not given; it is the one
      whose typical specific thrust equals that of the deck.
    * Fuel flow at 100, 85, 30 and 7% thrust: ICAO engine emissions databank, as shipped with OpenAP.
"""

import io
import re
import urllib.request

import pandas as pd

import aerosandbox as asb
import aerosandbox.tools.units as u

aviary = "https://raw.githubusercontent.com/OpenMDAO/Aviary/0f69aa989c5d906059bc2905e411098473c74378/aviary/models/engines/"
openap = "https://raw.githubusercontent.com/junzis/openap/a19a1cd559aa51c2ff385a71ee1884a53d866a33/openap/data/engine/engines.csv"


def cruise_points_of_turbofans() -> pd.DataFrame:
    data = pd.read_excel(
        asb._asb_root / "library" / "datasets" / "turbine_engines" / "data.xlsx",
        sheet_name="Civilian Turbojets",
    )
    columns = {
        "Thrust (dry) [lbf]": ("thrust_static", u.lbf),
        "SFC (dry) [lb/lbf hr]": ("tsfc_static", u.lbm / u.lbf / u.hour),
        "Airflow (static) [lb/s]": ("airflow_static", u.lbm),
        "BPR (static)": ("bypass_ratio", 1),
        "Thrust (cruise) [lbf]": ("thrust", u.lbf),
        "SFC (cruise) [lb/lbf hr]": ("tsfc", u.lbm / u.lbf / u.hour),
        "Cruise Speed [M]": ("mach", 1),
        "Cruise Altitude [ft]": ("altitude", u.foot),
    }
    df = pd.DataFrame(
        {
            name: pd.to_numeric(data[column], errors="coerce") * unit
            for column, (name, unit) in columns.items()
        }
    )
    df["engine"] = data["Model"]
    keys = ["thrust", "mach", "altitude", "thrust_static", "bypass_ratio"]
    df = df[(df["mach"] < 0.95) & df[keys].notna().all(axis=1)].drop_duplicates(keys)
    df["fuel_flow"] = df["tsfc"] * df["thrust"]
    return df


def _read_deck(name: str) -> pd.DataFrame:
    text = urllib.request.urlopen(aviary + name + ".csv").read().decode()
    lines = [line for line in text.splitlines() if line.strip() and line[0] != "#"]
    names = [
        c.strip().replace("_", " ")
        for c in re.sub(r"\([^)]*\)", "", lines[0]).split(",")
    ]
    df = pd.read_csv(
        io.StringIO("\n".join(lines[1:])), names=names, skipinitialspace=True
    ).rename(columns={"Mach Number": "mach"})
    df["altitude"] = df["Altitude"] * u.foot
    df["fuel_flow"] = df["Fuel Flow"] * u.lbm / u.hour
    df["engine"] = name
    return df


def turbofan_decks() -> pd.DataFrame:
    """
    Decks made with the program GASP extrapolate their tables, with odd values at speeds and
    altitudes where nobody flies. Those are left out here.
    """
    dfs = []
    for name, airflow_static in {
        "turbofan_22k": None,
        "turbofan_28k": None,
        "PAX300_baseline_ENGDEK": None,
        "turbofan_24k_2": 926.2 * u.lbm,
        "turbofan_gasp_bwb": 1087.97 * u.lbm,
    }.items():
        df = _read_deck(name)
        h, M = df["Altitude"], df["mach"]
        if airflow_static is None:
            df["thrust"] = (df["Gross Thrust"] - df["Ram Drag"]) * u.lbf
            ram_drag = df["Ram Drag"][(h == 0) & (M == 0.2)].max() * u.lbf
            airflow_static = ram_drag / (0.2 * 340.3)
        else:
            df["thrust"] = df["Thrust"] * u.lbf
            takeoff = (h <= 5000) & (M <= 0.3)
            if name == "turbofan_24k_2":
                df = df[takeoff | (h >= 20000) & (h < 43000) & M.between(0.4, 0.85)]
            else:
                df = df[takeoff | (h >= 15000) & M.between(0.4, 0.85)]
        df = df[df["thrust"] > 0]
        static = df[(df["Altitude"] == 0) & (df["mach"] == 0)]
        static = static.loc[static["thrust"].idxmax()]
        df["thrust_static"] = static["thrust"]
        df["tsfc_static"] = static["fuel_flow"] / static["thrust"]
        jet_mach = static["thrust"] / airflow_static / 340.3
        df["bypass_ratio"] = (jet_mach / 1.80) ** (-1 / 0.37) - 1
        dfs.append(df)
    return pd.concat(dfs)


def turboshaft_decks() -> pd.DataFrame:
    dfs = []
    for name in ["turboshaft_4465hp", "turboshaft_1120hp"]:
        df = _read_deck(name)
        atmosphere = asb.Atmosphere(df["altitude"].values, method="isa")
        ram = 1 + 0.2 * df["mach"] ** 2
        delta = atmosphere.pressure() / 101325 * ram**3.5
        theta = atmosphere.temperature() / 288.15 * ram
        corrected = delta * theta**0.5
        df["power"] = df["Shaft Power Corrected"] * u.hp * corrected
        df["fuel_flow"] *= corrected
        static = df[(df["Altitude"] == 0) & (df["mach"] == 0)]
        static = static.loc[static["power"].idxmax()]
        df["power_static"] = static["power"]
        df["psfc_static"] = static["fuel_flow"] / static["power"]
        dfs.append(df)
    return pd.concat(dfs)


def turbofans_at_part_throttle_when_static() -> pd.DataFrame:
    data = pd.read_csv(openap)
    data = data[data["type"] == "TF"]
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "engine": "ICAO databank",
                    "mach": 0.0,
                    "throttle": throttle,
                    "fuel_flow_ratio": data[column] / data["ff_to"],
                }
            )
            for throttle, column in {
                0.85: "ff_co",
                0.30: "ff_app",
                0.07: "ff_idl",
            }.items()
        ]
    )
