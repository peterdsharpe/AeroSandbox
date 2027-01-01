"""
BPM against the UCI "Airfoil Self-Noise" data: the smooth forms of `aerosandbox.library.aeroacoustics`, BPM's piecewise
model (`bpm_piecewise.py`), and the smooth model with boundary layers from NeuralFoil instead of BPM's correlations.

The data (doi:10.24432/C5VW2C, CC BY 4.0, in `aerosandbox/library/datasets/airfoil_self_noise/`) are BPM's measured
1/3-octave spectra of its tripped NACA 0012 models (RP-1218 figs. 11 to 43): 106 spectra, 1,503 bands. Their angle is
BPM's alpha*, their displacement thickness is BPM's tripped correlation (eqs. 3 and 12) exactly, and their "scaled"
sound pressure level is SPL_1/3 - 10 log10(delta*_s M^5 L / r_e^2), with BPM's set-up: span L = 45.72 cm, observer at
r_e = 1.22 m beside the trailing edge, speed of sound 340.46 m/s and kinematic viscosity 1.4529e-5 m^2/s (RP-1218's
listing). This script shows these by the errors it prints.

Run from the repository's root: `python studies/AirfoilSelfNoise/uci_validation.py` (about a minute, for NeuralFoil).
"""

import sys
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).parent))
import bpm_piecewise as bpm

import aerosandbox as asb
import aerosandbox.library.aeroacoustics as aa

path = Path(aa.__file__).parent / "datasets/airfoil_self_noise/airfoil_self_noise.dat"
f, alpha, chord, U, delta_star_s_data, scaled_spl = onp.loadtxt(
    path, encoding="utf-8"
).T
nu, c0, span, distance = 1.4529e-5, 340.46, 0.4572, 1.22
Re = U * chord / nu
M = U / c0
scaling = 10 * onp.log10(delta_star_s_data * M**5 * span / distance**2)
spl = scaled_spl + scaling  # Measured SPL_1/3 [dB]


def summary(name, error):
    print(
        f"{name:62s} mean {error.mean():6.2f}  rms {onp.sqrt(onp.mean(error**2)):5.2f}  max {onp.abs(error).max():6.2f} dB"
    )


if __name__ == "__main__":
    bl = aa.naca0012_boundary_layer_thicknesses(Re, alpha_deg=alpha, chord=chord, tripped=True)
    delta_star_bpm = bpm.boundary_layer_thicknesses(Re, alpha, chord, True)[:3]
    print(
        "BPM's tripped delta*_s against the data's: largest ratio - 1:",
        f"{onp.abs(delta_star_bpm[1] / delta_star_s_data - 1).max():.1e} (piecewise),",
        f"{onp.abs(bl['displacement_thickness_suction'] / delta_star_s_data - 1).max():.1e} (smooth)",
    )
    piecewise = bpm.airfoil_self_noise(
        f, U, chord, span, alpha, *delta_star_bpm, distance
    )["total"]
    smooth = aa.airfoil_self_noise(f, U, chord, span, alpha_deg=alpha, **bl, distance=distance)[
        "total"
    ]
    attached = alpha < bpm.alpha0(M)
    gamma0, gamma = 23.43 * M + 4.651, 27.094 * M + 3.31
    in_blends = (
        ((alpha > bpm.alpha0(M) - 0.5) & (alpha < bpm.alpha0(M) + 0.5))
        | (
            (alpha > -0.5) & (alpha < 0.5) & (alpha != 0)
        )  # At 0, both sides are the same
        | ((alpha > gamma0 - gamma) & (alpha < gamma0 - gamma + 1))
        | ((alpha > gamma0 + gamma - 1) & (alpha < gamma0 + gamma))
    )
    print(
        f"{len(onp.unique(onp.stack([alpha, U, chord])[:, in_blends], axis=1).T)} spectra are in the blends of regimes"
    )
    summary("Smooth BPM - piecewise BPM", smooth - piecewise)
    summary(
        "Smooth BPM - piecewise BPM, outside the blends of regimes",
        (smooth - piecewise)[~in_blends],
    )
    summary("Piecewise BPM - data", piecewise - spl)
    summary("Smooth BPM - data", smooth - spl)
    summary("Smooth BPM - data, attached (alpha* < alpha*_0)", (smooth - spl)[attached])
    for c in onp.unique(chord):
        summary(
            f"Smooth BPM - data, chord {100 * c:5.2f} cm", (smooth - spl)[chord == c]
        )

    ### Boundary layers from NeuralFoil, at its last station (x/c = 0.98), for BPM's heavy trip from 0 to 20% chord
    cases, index = onp.unique(
        onp.stack([alpha, Re, chord]), axis=1, return_inverse=True
    )
    for xtr in (0.0, 0.2):
        aero = asb.Airfoil("naca0012").get_aero_from_neuralfoil(
            alpha_deg=cases[0], Re=cases[1], mach=0.0, xtr_upper=xtr, xtr_lower=xtr
        )
        thickness = {}
        for side, name in (("upper", "suction"), ("lower", "pressure")):
            theta, H = aero[f"{side}_bl_theta_31"], aero[f"{side}_bl_H_31"]
            thickness[f"displacement_thickness_{name}"] = (H * theta * cases[2])[
                index.ravel()
            ]
            thickness[f"boundary_layer_thickness_{name}"] = (
                (theta * (3.15 + 1.72 / (H - 1)) + H * theta) * cases[2]
            )[index.ravel()]
        for key, value in thickness.items():
            ratio = value / bl[key]
            print(
                f"NeuralFoil (xtr = {xtr}) / BPM, {key:36s}: median {onp.median(ratio):.2f}, from {ratio.min():.2f} to {ratio.max():.2f}"
            )
        with_neuralfoil = aa.airfoil_self_noise(
            f, U, chord, span, alpha_deg=alpha, **thickness, distance=distance
        )["total"]
        summary(
            f"Smooth BPM with NeuralFoil's boundary layers (xtr = {xtr}) - data",
            with_neuralfoil - spl,
        )
        summary("   the same, attached", (with_neuralfoil - spl)[attached])
