"""
How is the lift spread over my wing, what drag does that cause, and where does it stall?

A vortex lattice covers the wing with flat panels, and gives the induced drag, and the
lift, shear force and bending moment along the span, of a wing with any number of
cross-sections. Then the script slows the airplane down in level flight, until the first
part of the wing reaches the maximum lift coefficient of its airfoil. That comes from
NeuralFoil and is often 10 to 30% too high for NACA airfoils, so trust the place of the
stall more than its speed. Left out are profile drag, dihedral, winglets, the fuselage,
and the drift of the boundary layer towards the tips of a swept-back wing, which lets
them stall earlier. The script holds up to about Mach 0.7.
"""

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics import CL_over_Cl, high_lift_wing

### Inputs
tip_twist = 0.0  # tip angle relative to the root; negative is nose-down (washout) [deg]
sections = [  # The right half, from the centerline to the tip. Add rows between them.
    # x and y of the leading edge [m], chord [m], twist [deg], airfoil
    (0.0, 0.0, 2.0, 0.0, "naca2412"),
    (3.1, 6.0, 0.8, tip_twist, "naca2412"),
]
velocity = 60.0  # in cruise [m/s]
alpha = 5.0  # angle of attack in cruise [deg]
altitude = 0.0  # m
spanwise_panels = 20  # on each half of the wing, at least

### Wing
y_sections = np.array([y for _, y, *_ in sections])
if y_sections[0] != 0 or np.any(np.diff(y_sections) <= 0):
    raise ValueError("Give the sections from the centerline (y = 0) to the right tip.")
wing = asb.Wing(
    symmetric=True,
    xsecs=[
        asb.WingXSec(
            [x, y, 0], chord=chord, twist_deg=twist, airfoil=asb.Airfoil(airfoil)
        )
        for x, y, chord, twist, airfoil in sections
    ],
)
airplane = asb.Airplane(wings=[wing])  # Takes its reference area and span from the wing
span, area = wing.span(), wing.area()
aspect_ratio = span**2 / area


def analyze(velocity, alpha):
    return asb.VortexLatticeMethod(
        airplane,
        asb.OperatingPoint(
            asb.Atmosphere(altitude), velocity=velocity, alpha_deg=alpha
        ),
        spanwise_resolution=int(np.ceil(spanwise_panels / (len(sections) - 1))),
    )


### Cruise
vlm = analyze(velocity, alpha)
aero = vlm.run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
loads = vlm.get_spanwise_loads(wing)  # Arrays, from the root to the tip
CL, lift, y = aero["CL"], aero["L"], loads["y"]
if CL <= 0:
    raise ValueError("The wing gives no upward lift in cruise: raise alpha.")
# For a given span and lift, a flat wing has the least induced drag with an elliptical
# loading. The span efficiency is this least drag divided by that of the wing.
elliptical = 4 * lift / (np.pi * span) * np.sqrt(1 - (2 * y / span) ** 2)
span_efficiency = CL**2 / (np.pi * aspect_ratio * aero["CD"])

### Stall
# In level flight the lift stays the same, so a slower airplane needs a higher angle.
alphas = np.linspace(alpha, 45, 12)
velocities = velocity * np.sqrt(CL / (CL + aero["CLa"] * np.radians(alphas - alpha)))
sweep = analyze(velocities, alphas).get_spanwise_loads(wing, include_stall_margin=True)
# The margin is the maximum lift coefficient of the airfoil minus the local one,
# averaged over about half a chord. It has a row for each angle and a column for each
# strip.
margins = sweep["stall_margin"]
alpha_stall = min(np.interp(0, -margin, alphas) for margin in margins.T)  # First zero
if alpha_stall <= alpha:
    raise ValueError("Part of the wing stalls in cruise: lower alpha, and fly faster.")
if alpha_stall >= alphas[-1]:
    raise ValueError(f"No part of the wing stalls up to {alphas[-1]:.0f} degrees.")
velocity_stall = np.interp(alpha_stall, alphas, velocities)
vlm_stall = analyze(velocity_stall, alpha_stall)
stall = vlm_stall.get_spanwise_loads(wing, include_stall_margin=True)
CL_stall = vlm_stall.run()["CL"]
y_stall = y[np.argmin(stall["stall_margin"])]

### Results
print(f"Wing area              {area:8.2f} m^2, aspect ratio {aspect_ratio:.2f}")
digits = max(0, 3 - int(np.log10(lift)))  # More decimals for a small wing
print(f"Lift in cruise         {lift:8.{digits}f} N,   CL  = {CL:.3f}")
print(f"Induced drag           {aero['D']:8.{digits}f} N,   CDi = {aero['CD']:.5f}")
print(f"Span efficiency        {span_efficiency:8.3f}     (elliptical loading: 1)")
print(f"Root bending moment    {loads['root_bending_moment']:8.{digits}f} N m")
print(f"First stall            {alpha_stall:8.1f} deg, CL  = {CL_stall:.3f}")
print(f"  at a distance of     {y_stall:8.2f} m from the centerline")
print(f"  at a speed of        {velocity_stall:8.1f} m/s in level flight")

print("\n          In cruise                                      At the first stall")
print("  y [m]   lift per span   elliptical   shear   bending   local CL      margin")
print("                  [N/m]        [N/m]     [N]     [N m]")
for i in np.linspace(0, len(y) - 1, 7).round().astype(int):
    print(
        f"{y[i]:7.2f}{loads['lift_per_span'][i]:16.{digits}f}"
        f"{elliptical[i]:13.{digits}f}"
        f"{loads['shear'][i]:8.{digits}f}{loads['bending_moment'][i]:10.{digits}f}"
        f"{stall['CL'][i]:11.3f}{stall['stall_margin'][i]:12.3f}"
    )

### Checks
# 1. The span efficiency from the loading, with Prandtl's lifting-line theory: as a sum
#    of sine waves in the angle theta, with y = span / 2 * cos(theta), only the first
#    wave carries lift (it is the elliptical loading). The others only add drag.
n = np.arange(1, 16, 2)  # Symmetry leaves only the odd waves
sines = np.sin(np.outer(np.arccos(2 * y / span), n))
waves = np.linalg.lstsq(sines, loads["lift_per_span"], rcond=None)[0]
span_efficiency_from_loading = waves[0] ** 2 / np.sum(n * waves**2)
# 2. The lift slope from the DATCOM formula, meant for wings with straight edges
sweep_angle = wing.mean_sweep_angle_deg(x_nondim=0.5)
lift_slope_formula = (2 * np.pi) * CL_over_Cl(
    aspect_ratio, vlm.op_point.mach(), sweep_deg=sweep_angle, Cl_is_compressible=False
)
# 3. The lift at the first stall with DATCOM's charts, from wind-tunnel tests of NACA
#    airfoils: a poor check for others, and at Reynolds numbers below about 500,000
charts = high_lift_wing(wing, vlm_stall.op_point, Cl_max_method="datcom")

print("\nChecks                                result   second method   difference")
for label, value, check in [
    ("Lift [N], from first wave", lift, np.pi / 4 * span * waves[0]),
    ("Span eff., from all waves", span_efficiency, span_efficiency_from_loading),
    ("Lift slope, from formula", aero["CLa"], lift_slope_formula),
    ("CL at first stall, charts", CL_stall, charts["CL_max"]),
]:
    print(f"{label:28}{value:16.3f}{check:16.3f}{check / value - 1:13.1%}")

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fig, (ax_loading, ax_CL) = plt.subplots(2, 1, sharex=True, layout="constrained")
    ax_loading.plot(y, loads["lift_per_span"], label="This wing, in cruise")
    ax_loading.plot(y, elliptical, "--", label="Elliptical, same lift")
    ax_loading.set_ylabel("Lift per unit span [N/m]")
    ax_loading.legend()
    ax_CL.plot(y, stall["CL"], label="At the first stall")
    ax_CL.plot(y, stall["CL_max"], "--", label="Largest of the airfoil")
    ax_CL.set_ylabel("Local lift coefficient")
    ax_CL.set_xlabel("Distance from the centerline [m]")
    ax_CL.legend()
    plt.show()
