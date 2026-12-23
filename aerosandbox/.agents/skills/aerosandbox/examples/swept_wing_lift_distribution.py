"""
What are the lift, induced drag and spanwise loading of a swept, tapered wing?

A vortex lattice covers the wing with flat panels and gives the force on each one. The
script sums them over the chord into the lift per unit span and the local lift
coefficient, and compares the loading with the elliptical one, which has the least
induced drag for a given span and lift. The flow is inviscid and incompressible: there is
no profile drag and no stall, and the result holds below about Mach 0.3. The induced drag
comes from the spanwise loading, and changes by a percent or two with the number of panels.
"""

import aerosandbox as asb
import aerosandbox.numpy as np

### Inputs
span = 12.0  # m
root_chord = 2.0  # m
tip_chord = 0.8  # m
sweep = 25.0  # of the quarter-chord line [deg]
tip_twist = 0.0  # tip angle relative to the root; negative is nose-down (washout) [deg]
airfoil = asb.Airfoil("naca2412")
velocity = 60.0  # m/s
alpha = 5.0  # angle of attack [deg]
altitude = 0.0  # m
chordwise_panels = 8
spanwise_panels = 25  # on each half of the wing

### Analysis
x_tip = span / 2 * np.tand(sweep) + (root_chord - tip_chord) / 4  # tip leading edge [m]
wing = asb.Wing(
    symmetric=True,
    xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=root_chord, airfoil=airfoil),
        asb.WingXSec(
            xyz_le=[x_tip, span / 2, 0],
            chord=tip_chord,
            twist=tip_twist,
            airfoil=airfoil,
        ),
    ],
)
airplane = asb.Airplane(wings=[wing])  # Takes its reference area and span from the wing
area = airplane.s_ref
aspect_ratio = span**2 / area
op_point = asb.OperatingPoint(
    atmosphere=asb.Atmosphere(altitude=altitude), velocity=velocity, alpha=alpha
)
vlm = asb.VortexLatticeMethod(
    airplane,
    op_point,
    spanwise_resolution=spanwise_panels,
    chordwise_resolution=chordwise_panels,
)
aero = vlm.run_with_stability_derivatives(beta=False, p=False, q=False, r=False)
CL = aero["CL"]

### Spanwise loading
# Lift is perpendicular to the airflow, not to the wing, so turn the forces to wind axes,
# where lift points along -z.
panel_lift = -op_point.convert_axes(
    *vlm.forces_geometry.T, from_axes="geometry", to_axes="wind"
)[2]
# The panels are stored strip by strip, from the leading to the trailing edge.
strip_lift = np.sum(np.reshape(panel_lift, (-1, chordwise_panels)), axis=1)
y_right = vlm.front_right_vertices[::chordwise_panels, 1]
y_left = vlm.front_left_vertices[::chordwise_panels, 1]
order = np.argsort(y_left)  # from the left tip to the right tip
y = ((y_left + y_right) / 2)[order]
lift_per_span = (strip_lift / (y_right - y_left))[order]
local_chord = np.interp(
    np.abs(y),
    [xsec.xyz_le[1] for xsec in wing.xsecs],
    [xsec.chord for xsec in wing.xsecs],
)
local_CL = lift_per_span / (op_point.dynamic_pressure() * local_chord)

# The elliptical loading with the same total lift
elliptical = 4 * aero["L"] / (np.pi * span) * np.sqrt(1 - (2 * y / span) ** 2)

### Induced drag
# Prandtl's lifting-line theory writes the loading as a sum of sine waves in the angle theta,
# with y = span / 2 * cos(theta). The first wave is the elliptical loading and carries all of
# the lift; the others only add induced drag.
theta = np.arccos(2 * y / span)
n = np.arange(1, 16, 2)  # A symmetric loading has only the odd waves.
waves = np.linalg.lstsq(np.sin(np.outer(theta, n)), lift_per_span, rcond=None)[0]
span_efficiency = waves[0] ** 2 / np.sum(n * waves**2)
CD_induced = CL**2 / (np.pi * aspect_ratio * span_efficiency)
induced_drag = CD_induced * op_point.dynamic_pressure() * area

### Checks
# 1. The same two results from the other source: the lift from the first wave, and the span
#    efficiency from the drag of the panels. The panel drag is only a check, because it is
#    the small remainder of large forces that nearly cancel. It drifts with the number of
#    panels, and can give a span efficiency above 1, which a flat wing cannot have.
lift_from_loading = np.pi / 4 * span * waves[0]
span_efficiency_from_panels = CL**2 / (np.pi * aspect_ratio * aero["CD"])

# 2. The lift slope from the DATCOM formula (Polhamus), for a wing with straight edges at low
#    speed
tan_sweep_half_chord = np.tand(sweep) - (root_chord - tip_chord) / (2 * span)
lift_slope_formula = (2 * np.pi * aspect_ratio) / (
    2 + np.sqrt(4 + aspect_ratio**2 * (1 + tan_sweep_half_chord**2))
)

print(f"Wing area              {area:8.2f} m^2, aspect ratio {aspect_ratio:.2f}")
print(f"Lift                   {aero['L']:8.0f} N,   CL  = {CL:.3f}")
print(f"Induced drag           {induced_drag:8.1f} N,   CDi = {CD_induced:.5f}")
print(
    f"Span efficiency        {span_efficiency:8.3f}     (1 for the elliptical loading)"
)
print(f"Lift slope             {aero['CLa']:8.3f} per radian")

print("\n  y [m]   lift per span [N/m]   elliptical [N/m]   local lift coefficient")
for y_station in np.linspace(0, 0.95, 6) * span / 2:
    print(
        f"{y_station:7.2f}"
        f"{np.interp(y_station, y, lift_per_span):18.0f}"
        f"{np.interp(y_station, y, elliptical):20.0f}"
        f"{np.interp(y_station, y, local_CL):20.3f}"
    )
y_peak = np.abs(y[np.argmax(local_CL)])
print(
    f"The local lift coefficient peaks at {np.max(local_CL):.3f}, {y_peak:.1f} m from the "
    "center.\nThe wing is likely to stall near there first. Washout (a negative tip_twist) "
    "moves\nthe peak inboard, but less so at the high angles of attack where a wing stalls."
)

print("\nChecks                                result   second method   difference")
for label, value, check in [
    ("Lift [N], from loading", aero["L"], lift_from_loading),
    ("Span eff., from panel drag", span_efficiency, span_efficiency_from_panels),
    ("Lift slope, from formula", aero["CLa"], lift_slope_formula),
]:
    print(f"{label:28}{value:16.3f}{check:16.3f}{check / value - 1:13.1%}")

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    fig, (ax_loading, ax_CL) = plt.subplots(2, 1, sharex=True, layout="constrained")
    ax_loading.plot(y, lift_per_span, label="Vortex lattice")
    ax_loading.plot(y, elliptical, "--", label="Elliptical, same lift")
    ax_loading.set_ylabel("Lift per unit span [N/m]")
    ax_loading.legend()
    ax_CL.plot(y, local_CL)
    ax_CL.set_ylabel("Local lift coefficient")
    ax_CL.set_xlabel("Spanwise position [m]")
    plt.show()
