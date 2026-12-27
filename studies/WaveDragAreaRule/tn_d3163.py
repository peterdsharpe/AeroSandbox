"""
`ClosedSurface.wave_drag_area()` against the measured wave drag of three Haack-Adams bodies of revolution with a base,
A_base / A_max = 0.532, and fineness ratios 7, 10 and 13 (NASA TN D-3163, Fig. 8; the data in `tn_d3163_fig8.csv`).

The measured drag leaves out the base, where a sting held the models: it was "adjusted to correspond to a base
pressure equal to free-stream static pressure". So does the closed surface, by default: its flat base is open, and the
series is that of the body followed by a cylinder of the base's area, whose A_1 = 4 S_base / (pi L) gives the base's
term of slender-body theory (Eminton and Lord), as in Harris's program (NASA TM X-947). The last column closes the base,
as a sudden closure, through the private `_ends` of the surface.

Results (C_D,w = D / (q A_max), at 20,000 triangles; slender-body theory in the paper's figure: 0.120, 0.059, 0.035):

    l/d      M  measured  area rule  (32 terms)  base closed
      7   1.00        -     0.1188                      5623
      7   1.20     0.108     0.1140  (0.1138)        1.249
      7   1.61     0.097     0.1104  (0.1096)       0.4426
      7   2.01     0.091     0.1124  (0.1086)       0.3026
      7   2.50     0.078     0.1256  (0.1170)       0.2509
      7   2.96     0.075     0.1314  (0.1245)       0.2272
      7   3.95     0.066     0.1676  (0.1497)       0.2306
     10   1.00        -     0.0582                      3281
     10   1.20     0.062     0.0566  (0.0565)        1.182
     10   1.61     0.050     0.0551  (0.0549)       0.3731
     10   2.01     0.045     0.0541  (0.0538)        0.227
     10   2.50     0.044     0.0542  (0.0530)       0.1611
     10   2.96     0.041     0.0570  (0.0537)        0.135
     10   3.95     0.037     0.0632  (0.0607)       0.1127
     13   1.00        -     0.0345                      2071
     13   1.20     0.035     0.0337  (0.0336)        1.153
     13   1.61     0.030     0.0330  (0.0329)       0.3464
     13   2.01     0.025     0.0324  (0.0323)       0.1996
     13   2.50     0.026     0.0320  (0.0318)       0.1322
     13   2.96     0.026     0.0319  (0.0314)       0.1027
     13   3.95     0.024     0.0353  (0.0322)      0.07781

- At Mach 1, the area rule gives the paper's slender-body theory, within 1.5%, about how well the figure reads.
- Near Mach 1.2, it is within 10% of the measurements, as slender-body theory is.
- With the base closed, the base is a sudden closure: for l/d 10, D / (q A_max) = 3281 at Mach 1 with 64 terms (growing
  as n_terms^4), 1.18 at Mach 1.2 and 0.23 at Mach 2.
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
    print("    l/d      M  measured  area rule  (32 terms)  base closed")
    for fineness_ratio in (7, 10, 13):
        surface = haack_adams(fineness_ratio).closed_surface(triangles=20_000)
        closed = copy.copy(surface)
        closed._ends = 0 * surface._ends  # The triangles of the base back in the sums
        area_max = onp.pi / (2 * fineness_ratio) ** 2
        drags = [s.wave_drag_area(1.0, n_roll_angles=1) / area_max for s in (surface, closed)]
        print(f"  {fineness_ratio:5d}   1.00        -  {drags[0]:9.4f}               {drags[1]:11.4g}")
        for row in data:
            if row["fineness_ratio"] != fineness_ratio or row["mach"] < 1.1:
                continue
            drags = [
                s.wave_drag_area(row["mach"], n_roll_angles=4, n_terms=n) / area_max
                for s, n in ((surface, 64), (surface, 32), (closed, 64))
            ]
            print(
                f"  {fineness_ratio:5d}  {row['mach']:5.2f}  {row['CD_wave']:8.3f}  {drags[0]:9.4f}  ({drags[1]:.4f})"
                f"  {drags[2]:11.4g}"
            )
