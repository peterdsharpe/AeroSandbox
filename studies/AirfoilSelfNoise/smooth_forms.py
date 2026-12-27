"""
The transition widths of the smooth forms of BPM's piecewise functions in `aerosandbox.library.aeroacoustics`.

Each smooth form keeps BPM's published pieces (NASA RP-1218), joined by logistic switches of one width per function.
A least-squares fit can't choose that width: the hard switch, of zero width, fits the published function exactly. So
each width is the largest for which the smooth form stays within a budget of the published function, on a fine grid
over the function's whole range: 0.1 dB for levels, 0.001 for base-10 logarithms of lengths, Strouhal and Reynolds
numbers (0.1 dB at 100 dB per decade, the steepest slope of BPM's spectral shapes), and 0.01 degrees for the stall
angle. Where the published function jumps, half of the jump adds to the budget.

Run from the repository's root: `python studies/AirfoilSelfNoise/smooth_forms.py`. It prints the widths, to paste into
`_WIDTHS`, and the largest error of each smooth form with the widths in the module.
"""

import sys
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).parent))
import bpm_piecewise as bpm  # noqa: E402

import aerosandbox.library.aeroacoustics as aa  # noqa: E402

log10 = onp.log10
a = onp.linspace(-1.5, 1.5, 300001)
Rc = 10 ** onp.linspace(4, 8, 200001)
alpha = onp.linspace(0, 25, 250001)
mach = onp.linspace(0.01, 0.8, 200001)
x = onp.linspace(-1.5, 1.5, 300001)

# name: (budget, the largest error of the smooth form)
cases = {
    "A_min": (0.1, lambda: aa._A_min(a) - bpm.A_min(a)),
    "A_max": (0.1, lambda: aa._A_max(a) - bpm.A_max(a)),
    "B_min": (0.1, lambda: aa._B_min(a) - bpm.B_min(a)),
    "B_max": (0.1, lambda: aa._B_max(a) - bpm.B_max(a)),
    # BPM's a0 jumps by 0.0046 at Re_c = 9.52e4, where its parabola doesn't quite meet the constant: half of the jump
    # adds to the budget
    "a0": (0.001 + abs(-9.57e-13 * (9.52e4 - 8.57e5) ** 2 + 1.13 - 0.57) / 2, lambda: aa._a0(Rc) - bpm.a0(Rc)),
    "b0": (0.001, lambda: aa._b0(Rc) - bpm.b0(Rc)),
    "K1": (0.1, lambda: aa._K1(Rc) - bpm.K1(Rc)),
    "delta_K1": (0.1, lambda: aa._delta_K1(12.5, Rc / 1e3) - bpm.delta_K1(12.5, Rc / 1e3)),
    "St2": (0.001, lambda: aa._log10_St2_over_St1(alpha) - log10(bpm.St2_over_St1(alpha))),
    "alpha0": (0.01, lambda: aa._alpha0_deg(mach) - bpm.alpha0(mach)),
    "St1_prime": (0.001, lambda: aa._log10_St1_prime(Rc) - log10(bpm.St1_prime(Rc))),
    "Rc0": (0.001, lambda: aa._log10_Rc0(alpha) - log10(bpm.Rc0(alpha))),
    "G1": (0.1, lambda: aa._G1(x) - bpm.G1(10**x)),
    "G2": (0.1, lambda: aa._G2(x) - bpm.G2(10**x)),
    "delta_star_0": (
        0.001,
        lambda: log10(
            aa.naca0012_boundary_layer_thicknesses(Rc, 0.0, chord=1.0, tripped=True)["displacement_thickness_pressure"]
            / bpm.boundary_layer_thicknesses(Rc, 0.0, 1.0, True)[0]
        ),
    ),
    "delta_star_suction_tripped": (
        0.001,
        lambda: log10(
            aa.naca0012_boundary_layer_thicknesses(1e6, alpha, chord=1.0, tripped=True)["displacement_thickness_suction"]
            / bpm.boundary_layer_thicknesses(1e6, alpha, 1.0, True)[1]
        ),
    ),
    "delta_star_suction_untripped": (
        0.001,
        lambda: log10(
            aa.naca0012_boundary_layer_thicknesses(1e6, alpha, chord=1.0, tripped=False)["displacement_thickness_suction"]
            / bpm.boundary_layer_thicknesses(1e6, alpha, 1.0, False)[1]
        ),
    ),
}


def largest_error(name):
    return float(onp.nanmax(onp.abs(cases[name][1]())))


if __name__ == "__main__":
    in_module = dict(aa._WIDTHS)
    print(f"{'function':30s} {'width':>10s} {'error (module)':>15s} {'budget':>8s}")
    for name, (budget, _) in cases.items():
        low, high = 1e-7, 1.0  # Bisection, in the logarithm of the width
        for _ in range(50):
            aa._WIDTHS[name] = (low * high) ** 0.5
            if largest_error(name) > budget:
                high = aa._WIDTHS[name]
            else:
                low = aa._WIDTHS[name]
        width = float(f"{low * 0.995:.3g}")  # Rounded down
        aa._WIDTHS[name] = in_module[name]
        print(f"{name:30s} {width:10.3g} {largest_error(name):15.4f} {budget:8.3g}")
