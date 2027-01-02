"""
Compare `asb.RotorNoise` with the blade passing tone of an APC 11x4.7 SF rotor in hover, measured by Zawodny, Boyd and
Burley (NASA, 2016) in the SALT anechoic chamber; see `zawodny2016_apcsf_bpf.csv`.

The blade's chord and twist are those of the UIUC Propeller Database (Brandt and Selig, apcsf_11x4.7_geom.txt), which
the paper used too. The airfoil is not known: the paper blends an Eppler 63 at the hub into a Clark Y at the tip. This
runs both that blend and NACA 4412 blades (the usual choice of `BladeElementMomentum` when the airfoil is not known).
"""

from pathlib import Path

import pandas as pd

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u

# r/R, c/R, twist [deg]: UIUC Propeller Database, Vol. 1, https://m-selig.ae.illinois.edu/props/propDB.html
geometry = np.array(
    [
        [0.15, 0.112, 19.64],
        [0.20, 0.137, 21.81],
        [0.25, 0.160, 22.45],
        [0.30, 0.181, 21.88],
        [0.35, 0.198, 20.73],
        [0.40, 0.211, 19.14],
        [0.45, 0.221, 17.30],
        [0.50, 0.227, 15.58],
        [0.55, 0.230, 14.06],
        [0.60, 0.228, 12.71],
        [0.65, 0.222, 11.53],
        [0.70, 0.213, 10.47],
        [0.75, 0.199, 9.53],
        [0.80, 0.181, 8.63],
        [0.85, 0.158, 7.71],
        [0.90, 0.132, 6.61],
        [0.95, 0.084, 5.28],
        [1.00, 0.035, 3.93],
    ]
)
radius = 11 * u.inch / 2
measured_thrust = {3600: 0.642 * u.lbf, 4200: 0.903 * u.lbf, 4800: 1.246 * u.lbf}
data = pd.read_csv(Path(__file__).parent / "zawodny2016_apcsf_bpf.csv", comment="#")
distance = 1.905  # [m]


def make_rotor(airfoils) -> asb.Propeller:
    return asb.Propeller(
        n_blades=2,
        xyz_normal=[0, 0, 1],  # Thrust upwards
        xsecs=[
            asb.PropellerXSec(
                radius=r * radius,
                chord=c * radius,
                twist_deg=twist,
                airfoil=airfoils(r),
            )
            for r, c, twist in geometry
        ],
    )


e63, clark_y = (
    asb.Airfoil("e63").to_kulfan_airfoil(),
    asb.Airfoil("clarky").to_kulfan_airfoil(),
)
rotors = {
    "NACA 4412": make_rotor(lambda r: asb.Airfoil("naca4412")),
    "E63 to Clark Y": make_rotor(
        lambda r: e63.blend_with_another_airfoil(clark_y, (r - 0.15) / 0.85)
    ),
}

theta = np.radians(data["theta_deg"].to_numpy())
observers = np.stack(
    [distance * np.cos(theta), 0 * theta, distance * np.sin(theta)], axis=1
)


def compare(rotor: asb.Propeller, at_measured_thrust: bool) -> np.ndarray:
    """Print and return the errors of the blade passing tone [dB], one row per rpm. With `at_measured_thrust`, the loads
    of `BladeElementMomentum` are scaled to the measured thrust (torque and pitching moment by the same factor), to see the error of the
    acoustics alone."""
    errors = []
    for rpm in (3600, 4200, 4800):
        analysis = asb.BladeElementMomentum(
            propeller=rotor, op_point=asb.OperatingPoint(velocity=0), rpm=rpm
        )
        aero = dict(analysis.run())
        thrust = aero["thrust"]
        if at_measured_thrust:
            factor = measured_thrust[rpm] / thrust
            for key in (
                "thrust",
                "torque",
                "thrust_per_length",
                "torque_per_length",
                "CM",
            ):
                aero[key] = aero[key] * factor
        noise = asb.RotorNoise(
            analysis=analysis,
            analysis_results=aero,
            observer_positions=observers,
            n_harmonics=2,
        ).run()
        error = noise["tone_SPL"][:, 0] - data[f"SPL_{rpm}rpm"].to_numpy()
        errors.append(error)
        thickness = 10 * np.log10(noise["tone_mean_square_thickness"][:, 0] / 20e-6**2)
        print(
            f"  {rpm} rpm: thrust of BEM {thrust:.2f} N ({thrust / measured_thrust[rpm] - 1:+.0%} of measured); "
            "error at theta = "
            + ", ".join(f"{t:g}: {e:+.1f}" for t, e in zip(data["theta_deg"], error))
            + " dB; thickness noise alone "
            + ", ".join(f"{t:.1f}" for t in thickness)
            + " dB"
        )
    errors = np.array(errors)
    print(
        f"  Error of the BPF tone: mean {np.mean(errors):+.1f} dB, from {np.min(errors):+.1f} to {np.max(errors):+.1f} "
        f"dB, RMS {np.sqrt(np.mean(errors**2)):.1f} dB"
    )
    return errors


broadband = pd.read_csv(
    Path(__file__).parent / "zawodny2016_apcsf_broadband.csv", comment="#"
)
overall = pd.read_csv(
    Path(__file__).parent / "zawodny2016_apcsf_oaspl.csv", comment="#"
)


def compare_broadband(rotor: asb.Propeller) -> dict:
    """Print and return the errors [dB] of the broadband spectrum at -45 degrees, and of the OASPL and dBA."""
    below = np.radians(-45)
    microphone = np.array([[distance * np.cos(below), 0, distance * np.sin(below)]])
    errors = {"spectrum": [], "OASPL": [], "dBA": []}
    for rpm in (3600, 4200, 4800):
        analysis = asb.BladeElementMomentum(
            propeller=rotor, op_point=asb.OperatingPoint(velocity=0), rpm=rpm
        )
        aero = analysis.run()
        spectrum = asb.RotorNoise(
            analysis=analysis,
            analysis_results=aero,
            observer_positions=microphone,
            band_frequencies=broadband["band_Hz"].to_numpy(),
        ).run()["broadband_SPL"][0]
        error = spectrum - broadband[f"SPL_{rpm}rpm"].to_numpy()
        noise = asb.RotorNoise(
            analysis=analysis, analysis_results=aero, observer_positions=observers
        ).run()
        errors["spectrum"].append(error)
        errors["OASPL"].append(noise["OASPL"] - overall[f"OASPL_{rpm}rpm"].to_numpy())
        errors["dBA"].append(noise["dBA"] - overall[f"dBA_{rpm}rpm"].to_numpy())
        print(
            f"  {rpm} rpm, broadband at -45 deg, calculated - measured [dB] from "
            f"{broadband['band_Hz'].iloc[0]} Hz: "
            + " ".join(f"{e:+.1f}" for e in error)
        )
    for key, value in errors.items():
        value = np.concatenate(value)
        print(
            f"  {key}: mean {np.mean(value):+.1f} dB, from {np.min(value):+.1f} to {np.max(value):+.1f} dB, "
            f"RMS {np.sqrt(np.mean(value**2)):.1f} dB"
        )
    return errors


if __name__ == "__main__":
    for name, rotor in rotors.items():
        for at_measured_thrust in (False, True):
            print(
                f"{name} blades, "
                + (
                    "loads scaled to the measured thrust"
                    if at_measured_thrust
                    else "as computed"
                )
            )
            compare(rotor, at_measured_thrust)
        print(f"{name} blades, broadband (BPM)")
        compare_broadband(rotor)
