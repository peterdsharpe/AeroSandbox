"""
How `ClosedSurface.wave_drag_area()` converges with its two resolutions, `n_roll_angles` and `n_terms`, at 20,000
triangles: this picks their defaults (16 and 64).

Three airplanes: a Sears-Haack body (length 10 m, radius 0.5 m: 0.0872 m^2 by its formula), a delta-wing airplane of
sharp trailing edges with a 65-degree leading edge, and the worst case, a straight wing whose edges are supersonic.

It prints D/q [m^2] for each number of roll angles (rows) and of terms (columns: 16, 32, 64, 128). Results:

- Sears-Haack body: 0.0867 to 0.0880, at all roll angles from 8 and all terms to 64, at Mach 1, 1.5 and 2 (the
  triangles have 0.3% less volume). 128 terms give 0.5% more at Mach 1.5 and 2, and 7% more at Mach 1, where the kinks
  between the cross-sections lie in the Mach planes.
- Delta wing at Mach 1.2, 1.6, 2.0: 16 roll angles are within 0.7% of 64, for each number of terms; 64 terms give
  1% to 5% less than 128, and 32 terms 1.5% to 5% less than 64. But at Mach 1.6, each doubling up to 256 adds about
  the same: at 30,000 triangles, 0.392 with 64 terms, 0.411 with 128, 0.425 with 256 and 0.434 with 1024 (from the
  review of 2026-12-27). Nearly all of it comes from roll angles near 90 degrees, where the fin's leading edge
  (dx/dz = 1.30, beta = 1.25) is near the Mach cone. So D_N - D_{N/2} estimates the error only where it shrinks with N.
  The default stays at 64: where 64 falls short, 128 does too.
- Straight wing: the drag of each roll angle has a peak, about c / (beta b) wide, where the Mach planes contain the
  leading and trailing edges; the roll angles converge as 1 / n_roll_angles: 0.0408 at 64 angles, 0.0434 at 128 and
  0.0447 at 256, against 0.046 of linear theory without the tips. Its terms converge from 32 on.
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
                A = surface.area_series(mach, roll_angles_deg=angles, n_terms=all_terms[-1])[0]
                drags = [wave_drag_area_from_series(A[:, :n]).mean() for n in all_terms]
                print(f"  {n_roll_angles:4d}", "  ".join(f"{d:.4f}" for d in drags))
