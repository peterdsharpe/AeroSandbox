"""
How `ClosedSurface.wave_drag_area()` converges with its two resolutions, `n_roll_angles` and `n_terms`, at 20,000
triangles: this picks their defaults (16 and 64).

Three airplanes: a Sears-Haack body (length 10 m, radius 0.5 m: 0.0872 m^2 by its formula), a delta-wing airplane of
sharp trailing edges with a 65-degree leading edge, and the worst case, a straight wing whose edges are supersonic.

Results (D/q [m^2]; rows: roll angles, columns: 16, 32, 64, 128 terms):

- Sears-Haack body: 0.0866 to 0.0872 at all resolutions and Mach numbers (the triangles have 0.7% less volume).
- Delta wing at Mach 1.2, 1.6, 2.0: within 0.5% of the converged value from 16 roll angles on, for each number of
  terms; 64 terms give 1% to 5% less than 128 (D_N - D_{N/2} is the estimate of that).
- Straight wing: the drag of each roll angle has a peak, about c / (beta b) wide, where the Mach planes contain the
  leading and trailing edges; the roll angles converge as 1 / n_roll_angles, so that it takes 256 for 6%. Its terms
  converge from 32 on.
"""

import numpy as onp

import aerosandbox as asb
from aerosandbox.library.aerodynamics.transonic import wave_drag_area_from_series


def sears_haack():
    xi = 0.5 - 0.5 * onp.cos(onp.linspace(0, onp.pi, 41))
    xsecs = [asb.FuselageXSec([10 * x, 0, 0], radius=0.5 * (4 * x * (1 - x)) ** 0.75) for x in xi]
    return asb.Airplane(fuselages=[asb.Fuselage(xsecs=xsecs)])


def delta():
    foil = asb.Airfoil("naca0004").set_TE_thickness(0)
    tip_x = 6 + 3.5 * onp.tan(onp.radians(65))
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec([5, 0, 0], tip_x + 1.5 - 5, airfoil=foil),
            asb.WingXSec([tip_x, 3.5, 0], 1.5, airfoil=foil),
        ],
    )
    fin = asb.Wing(
        xsecs=[
            asb.WingXSec([10.5, 0, 0.3], 4, airfoil=foil),
            asb.WingXSec([14, 0, 3], 1.2, airfoil=foil),
        ]
    )
    xi = 0.5 - 0.5 * onp.cos(onp.linspace(0, onp.pi, 25))
    xsecs = [asb.FuselageXSec([16 * x, 0, 0], radius=0.8 * (4 * x * (1 - x)) ** 0.75) for x in xi]
    return asb.Airplane(wings=[wing, fin], fuselages=[asb.Fuselage(xsecs=xsecs)])


def straight_wing():
    x = 0.5 - 0.5 * onp.cos(onp.linspace(0, onp.pi, 41))
    upper = onp.stack([x, 0.1 * x * (1 - x)], axis=1)  # Biconvex, 5% thick
    airfoil = asb.Airfoil(coordinates=onp.concatenate([upper[::-1], upper[1:] * [1, -1]]))
    xsecs = [asb.WingXSec([0, y, 0], 1, airfoil=airfoil) for y in (0, 3)]
    return asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs)])


if __name__ == "__main__":
    all_roll_angles, all_terms = (4, 8, 16, 32, 64), (16, 32, 64, 128)
    for name, airplane, machs in (
        ("Sears-Haack body", sears_haack(), (1.0, 1.5, 2.0)),
        ("Delta wing", delta(), (1.2, 1.6, 2.0)),
        ("Straight wing", straight_wing(), (2.0,)),
    ):
        surface = airplane.closed_surface(triangles=20_000)
        for mach in machs:
            print(f"{name}, Mach {mach}:")
            for n_roll_angles in all_roll_angles + ((128, 256) if "Straight" in name else ()):
                # As wave_drag_area() does, all numbers of terms at once
                angles = -90 + (onp.arange(n_roll_angles) + 0.5) * 180 / n_roll_angles
                A = surface.area_series(mach, angles, all_terms[-1])[0]
                drags = [wave_drag_area_from_series(A[:, :n]).mean() for n in all_terms]
                print(f"  {n_roll_angles:4d}", "  ".join(f"{d:.4f}" for d in drags))
