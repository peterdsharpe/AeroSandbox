"""
How is the lift spread over my wing, what drag does that cause, and where does it stall?

A vortex lattice covers the wing with flat panels, and gives the lift, shear force and
bending moment along the span of a wing with any number of cross-sections. The induced
drag follows from how far the lift is from the elliptical loading, the best one for a
flat wing. Then the script slows the airplane down in level flight, until the first part
of the wing reaches the largest lift coefficient of its airfoil. That comes from
NeuralFoil and is often 10 to 30% too high for NACA airfoils, so trust the place of the
stall more than its speed. Left out are profile drag, dihedral, winglets, the fuselage,
and the drift of the boundary layer towards the tips of a swept-back wing, which lets
them stall earlier. The script holds up to about Mach 0.6.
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
chordwise_panels = 8
spanwise_panels = 25  # on each half of the wing, at least

### Wing
y_sections = np.array([y for _, y, *_ in sections])
if y_sections[0] != 0 or np.any(np.diff(y_sections) <= 0):
    raise ValueError("Give the sections from the centerline (y = 0) to the right tip.")
wing = asb.Wing(
    symmetric=True,
    xsecs=[
        asb.WingXSec([x, y, 0], chord=chord, twist=twist, airfoil=asb.Airfoil(airfoil))
        for x, y, chord, twist, airfoil in sections
    ],
)
airplane = asb.Airplane(wings=[wing])  # Takes its reference area and span from the wing
span, area = wing.span(), wing.area()
aspect_ratio = span**2 / area


def analyze(velocity, alpha):
    return asb.VortexLatticeMethod(
        airplane,
        asb.OperatingPoint(asb.Atmosphere(altitude), velocity=velocity, alpha=alpha),
        chordwise_resolution=chordwise_panels,
        spanwise_resolution=int(np.ceil(spanwise_panels / (len(sections) - 1))),
        # Even strips, as the sum of waves below gives each of them the same weight
        spanwise_spacing_function=np.linspace,
    )


### Cruise
vlm = analyze(velocity, alpha)
aero = vlm.run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
loads = vlm.get_spanwise_loads(wing)  # Arrays, from the root to the tip
CL, lift, y = aero["CL"], aero["L"], loads["y"]
if CL <= 0:
    raise ValueError("The wing gives no upward lift in cruise: raise alpha.")
elliptical = 4 * lift / (np.pi * span) * np.sqrt(1 - (2 * y / span) ** 2)

### Induced drag
# Prandtl's lifting-line theory writes the loading as a sum of sine waves in the angle
# theta, with y = span / 2 * cos(theta). The first wave is the elliptical loading and
# carries all the lift; the others only add drag. Symmetry leaves only the odd waves.
n = np.arange(1, 16, 2)
theta = np.arccos(2 * y / span)
sines = np.sin(np.outer(theta, n))
waves = np.linalg.lstsq(sines, loads["lift_per_span"], rcond=None)[0]
span_efficiency = waves[0] ** 2 / np.sum(n * waves**2)
CD_induced = CL**2 / (np.pi * aspect_ratio * span_efficiency)
induced_drag = CD_induced * vlm.op_point.dynamic_pressure() * area

### Stall
# In level flight the lift stays the same, so a slower airplane needs a higher angle.
alphas = np.linspace(alpha, 45, 12)
velocities = velocity * np.sqrt(CL / (CL + aero["CLa"] * np.radians(alphas - alpha)))
sweep = analyze(velocities, alphas).get_spanwise_loads(wing, include_stall_margin=True)
# The margin is the largest lift coefficient of the airfoil minus the actual one, with a
# row for each strip and a column for each angle. Average it over about half a chord, as
# very narrow strips, such as between two close rows of `sections`, can have false peaks.
distances = [(y[:, None] - center) / loads["chord"][:, None] for center in (y, -y)]
weights = loads["width"] * sum(np.exp(-((2 * d) ** 2)) for d in distances)
weights /= np.sum(weights, axis=1, keepdims=True)
margins = weights @ sweep["stall_margin"]
alpha_stall = min(np.interp(0, -margin, alphas) for margin in margins)  # First zero
if alpha_stall <= alpha:
    raise ValueError("Part of the wing stalls in cruise: lower alpha, and fly faster.")
if alpha_stall >= alphas[-1]:
    raise ValueError(f"No part of the wing stalls up to {alphas[-1]:.0f} degrees.")
velocity_stall = np.interp(alpha_stall, alphas, velocities)
vlm_stall = analyze(velocity_stall, alpha_stall)
stall = vlm_stall.get_spanwise_loads(wing, include_stall_margin=True)
CL_stall = vlm_stall.run()["CL"]
CL_local, CL_local_max = weights @ stall["CL"], weights @ stall["CL_max"]
y_stall = y[np.argmin(CL_local_max - CL_local)]

### Results
print(f"Wing area              {area:8.2f} m^2, aspect ratio {aspect_ratio:.2f}")
digits = max(0, 3 - int(np.log10(lift)))  # More decimals for a small wing
print(f"Lift in cruise         {lift:8.{digits}f} N,   CL  = {CL:.3f}")
print(f"Induced drag           {induced_drag:8.{digits}f} N,   CDi = {CD_induced:.5f}")
print(f"Span efficiency        {span_efficiency:8.3f}     (elliptical loading: 1)")
print(f"Root bending moment    {loads['root_bending_moment']:8.{digits}f} N m")
print(f"First stall            {alpha_stall:8.1f} deg, CL  = {CL_stall:.3f}")
print(f"  at a distance of     {y_stall:8.2f} m from the centerline")
print(f"  at a speed of        {velocity_stall:8.1f} m/s in level flight")

print("\n          In cruise                                      At the first stall")
print("  y [m]   lift per span   elliptical   shear   bending   local CL  largest CL")
print("                  [N/m]        [N/m]     [N]     [N m]")
for i in np.linspace(0, len(y) - 1, 7).round().astype(int):
    print(
        f"{y[i]:7.2f}{loads['lift_per_span'][i]:16.{digits}f}{elliptical[i]:13.{digits}f}"
        f"{loads['shear'][i]:8.{digits}f}{loads['bending_moment'][i]:10.{digits}f}"
        f"{CL_local[i]:11.3f}{CL_local_max[i]:12.3f}"
    )

### Checks
# 1. The span efficiency from the drag of the panels. This is only a check: that drag is
#    the small remainder of large forces that nearly cancel. It drifts with the number
#    of panels, and can give a span efficiency above 1, which a flat wing cannot have.
span_efficiency_from_panels = CL**2 / (np.pi * aspect_ratio * aero["CD"])
# 2. The lift slope from the DATCOM formula, meant for wings with straight edges
sweep_angle = wing.mean_sweep_angle(x_nondim=0.5)
lift_slope_formula = (2 * np.pi) * CL_over_Cl(
    aspect_ratio, vlm.op_point.mach(), sweep_angle, Cl_is_compressible=False
)
# 3. The lift at the first stall with DATCOM's charts, from wind-tunnel tests of NACA
#    airfoils: a poor check for others, and at Reynolds numbers below about 500,000
charts = high_lift_wing(wing, vlm_stall.op_point, Cl_max_method="datcom")

print("\nChecks                                result   second method   difference")
for label, value, check in [
    ("Lift [N], from first wave", lift, np.pi / 4 * span * waves[0]),
    ("Span eff., from panel drag", span_efficiency, span_efficiency_from_panels),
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
    ax_CL.plot(y, CL_local, label="At the first stall")
    ax_CL.plot(y, CL_local_max, "--", label="Largest of the airfoil")
    ax_CL.set_ylabel("Local lift coefficient")
    ax_CL.set_xlabel("Distance from the centerline [m]")
    ax_CL.legend()
    plt.show()
