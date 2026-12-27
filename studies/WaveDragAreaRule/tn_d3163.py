"""
`ClosedSurface.wave_drag_area()` against the measured wave drag of three Haack-Adams bodies of revolution with a base,
A_base / A_max = 0.532, and fineness ratios 7, 10 and 13 (NASA TN D-3163, Fig. 8; the data in `tn_d3163_fig8.csv`).

The measured drag leaves out the base, where a sting held the models. So the closed surface leaves out its flat base,
here: then the series is that of the body followed by a cylinder of the base's area, and its A_1 = 4 S_base / (pi L)
gives the base's term of slender-body theory (Eminton and Lord).

Results (C_D,w = D / (q A_max), at 20,000 triangles; slender-body theory in the paper's figure: 0.120, 0.059, 0.035):

        l/d      M  measured  area rule  (32 terms)
          7   1.00        -     0.1188
          7   1.20     0.108     0.1140  (0.1138)
          7   1.61     0.097     0.1104  (0.1096)
          7   2.01     0.091     0.1124  (0.1086)
          7   2.50     0.078     0.1256  (0.1170)
          7   2.96     0.075     0.1314  (0.1245)
          7   3.95     0.066     0.1676  (0.1497)
         10   1.00        -     0.0582
         10   1.20     0.062     0.0566  (0.0565)
         10   1.61     0.050     0.0551  (0.0549)
         10   2.01     0.045     0.0541  (0.0538)
         10   2.50     0.044     0.0542  (0.0530)
         10   2.96     0.041     0.0570  (0.0537)
         10   3.95     0.037     0.0632  (0.0607)
         13   1.00        -     0.0345
         13   1.20     0.035     0.0337  (0.0336)
         13   1.61     0.030     0.0330  (0.0329)
         13   2.01     0.025     0.0324  (0.0323)
         13   2.50     0.026     0.0320  (0.0318)
         13   2.96     0.026     0.0319  (0.0314)
         13   3.95     0.024     0.0353  (0.0322)

- At Mach 1, the area rule gives the paper's slender-body theory, within 1.5%, about how well the figure reads.
- Near Mach 1.2, it is within 10% of the measurements, as slender-body theory is.
- With the base closed, as `closed_surface()` makes it, the base is a sudden closure: for l/d 10, D / (q A_max) = 247
  at Mach 1 with 32 terms (growing as n_terms^4), 1.12 at Mach 1.2 and 0.22 at Mach 2.
- At higher Mach numbers, it is too high, as the paper found for slender-body theory, and more so: by 20% to 30% at
  Mach 2.01 for all three fineness ratios (+24%, +20%, +30%), and by 2.5 times for the shortest body at Mach 3.95,
  where the measured drag is 40% less than at Mach 1.2. This is linear theory's known limit where beta * d / l is not
  small (0.55 for l/d 7 at Mach 3.95). The nose of these bodies starts
  with an infinite slope, blunter than the Mach cone, and the series converges slowly there (64 terms against 32:
  12% more drag).
"""

import copy
import csv
from pathlib import Path

import numpy as onp

import aerosandbox as asb

with open(Path(__file__).parent / "tn_d3163_fig8.csv", encoding="utf-8") as file:
    data = [
        {key: float(value) for key, value in row.items()}
        for row in csv.DictReader(line for line in file if not line.startswith("#"))
    ]


def haack_adams(fineness_ratio: float) -> asb.Airplane:
    """The body of TN D-3163, eq. for A_base / A_max = 0.532, of length 1 m."""
    xi = 0.5 - 0.5 * onp.cos(onp.linspace(0, onp.pi, 81))  # x / l
    s = 2 * xi - 1
    radii = (
        0.70700 * (1 - s**2) ** 1.5
        + 0.16934 * s * (1 - s**2) ** 0.5
        + 0.16934 * onp.arccos(-s)
    ) ** 0.5
    radii *= 1 / (2 * fineness_ratio) / radii.max()
    xsecs = [asb.FuselageXSec([x, 0, 0], radius=r) for x, r in zip(xi, radii)]
    return asb.Airplane(fuselages=[asb.Fuselage(xsecs=xsecs)])


if __name__ == "__main__":
    print("    l/d      M  measured  area rule  (32 terms)")
    for fineness_ratio in (7, 10, 13):
        surface = haack_adams(fineness_ratio).closed_surface(triangles=20_000)
        corners = surface.points[surface.faces]
        is_base = onp.all(onp.abs(corners[:, :, 0] - 1) < 1e-9, axis=1)
        surface = copy.copy(surface)
        surface.faces = surface.faces[~is_base]  # Open at the base
        surface._bases = []  # So no warning of a flat base
        area_max = onp.pi / (2 * fineness_ratio) ** 2
        drag = surface.wave_drag_area(1.0, n_roll_angles=1)
        print(f"  {fineness_ratio:5d}   1.00        -  {drag / area_max:9.4f}")
        for row in data:
            if row["fineness_ratio"] != fineness_ratio or row["mach"] < 1.1:
                continue
            drags = [
                surface.wave_drag_area(row["mach"], n_roll_angles=4, n_terms=n) / area_max
                for n in (64, 32)
            ]
            print(
                f"  {fineness_ratio:5d}  {row['mach']:5.2f}  {row['CD_wave']:8.3f}  {drags[0]:9.4f}  ({drags[1]:.4f})"
            )
