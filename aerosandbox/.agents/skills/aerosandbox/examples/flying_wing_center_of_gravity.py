"""
Where should I put the center of gravity of a flying wing?

Finds the neutral point of a swept, tapered, radio-controlled flying wing with a vortex
lattice, places the center of gravity ahead of it by a chosen static margin, and finds the
angle of attack and the elevon deflection that hold level flight at cruise. The flow is
inviscid and stall is not modeled, so a trim at a high lift coefficient may not exist in
flight. The wing is alone: a body or nose pod moves the neutral point forward, the unsafe
direction, so with one, put the center of gravity farther forward too. The propeller is
also left out. The center of gravity is the reliable result. The elevon deflection is only
good to about 2 degrees, because it depends on the small pitching moment of the airfoil,
which friction and the number of panels both change.
"""

from scipy import optimize

import aerosandbox as asb
import aerosandbox.numpy as np

### Inputs: a 1.4 m radio-controlled flying wing
mass = 1.1  # kg
velocity = 15.0  # cruise speed [m/s]
span = 1.4  # m
root_chord = 0.30  # m
tip_chord = 0.18  # m
sweep = 25.0  # of the leading edge [deg]
washout = 2.0  # the tip is turned nose-down by this much, relative to the root [deg]
airfoil = asb.Airfoil("mh60")  # reflexed: it has almost no nose-down pitching moment
elevon_start = 0.4  # inboard end of the elevons, as a fraction of the half-span
elevon_hinge = 0.75  # hinge line, as a fraction of the chord
# In mean aerodynamic chords. More is more stable, but takes more elevon and drag to trim;
# 0.05 to 0.10 is a usual starting range (assumption).
static_margin = 0.08
max_CL = 0.9  # roughly where a small wing like this stalls (assumption)

### Geometry. The origin is the leading edge at the root; x points aft.


def make_airplane(x_cg, elevon):
    """The flying wing, with the elevon deflection in degrees (positive is down)."""
    xsecs = []
    for fraction in sorted({0, elevon_start, 1}):  # of the half-span
        y = fraction * span / 2
        xsecs.append(
            asb.WingXSec(
                xyz_le=[y * np.tand(sweep), y, 0],
                chord=root_chord + fraction * (tip_chord - root_chord),
                twist=-washout * fraction,
                airfoil=airfoil,
            )
        )
    # A control surface runs from its cross-section to the next one outboard.
    xsecs[-2].control_surfaces = [
        asb.ControlSurface(
            name="Elevon", hinge_point=elevon_hinge, deflection=elevon, symmetric=True
        )
    ]
    wing = asb.Wing(symmetric=True, xsecs=xsecs)
    return asb.Airplane(wings=[wing], xyz_ref=[x_cg, 0, 0])


def make_vlm(x_cg, alpha, elevon):
    return asb.VortexLatticeMethod(
        make_airplane(x_cg, elevon),
        asb.OperatingPoint(velocity=velocity, alpha=alpha),
        spanwise_resolution=8,
        chordwise_resolution=16,
    )


def imbalance(alpha_and_elevon, x_cg):
    """Lift minus weight, over the weight; and the pitching moment coefficient."""
    aero = make_vlm(x_cg, *alpha_and_elevon).run()
    return [aero["L"] / (mass * 9.81) - 1, aero["Cm"]]


### Neutral point: where a change in lift acts, so it does not depend on the center of gravity.
airplane = make_airplane(x_cg=0, elevon=0)
chord = airplane.c_ref  # mean aerodynamic chord
aero = make_vlm(x_cg=0, alpha=3, elevon=0).run_with_stability_derivatives(
    beta=False, p=False, q=False, r=False
)
x_np = aero["x_np"]
x_cg = x_np - static_margin * chord

### Trim: the lift carries the weight, with no pitching moment about the center of gravity.
alpha_trim, elevon_trim = optimize.root(imbalance, x0=[3, 0], args=(x_cg,)).x
CL = make_vlm(x_cg, alpha_trim, elevon_trim).run()["CL"]

### Check: the neutral point of a wing alone is close to the quarter-chord point of its mean
### aerodynamic chord, which follows from the shape of the wing only.
x_quarter_chord = airplane.wings[0].aerodynamic_center(chord_fraction=0.25)[0]
x_leading_edge = airplane.wings[0].aerodynamic_center(chord_fraction=0)[0]
difference = (x_np - x_quarter_chord) / chord

print("All positions are distances behind the leading edge at the root.\n")
print(f"Center of gravity                    {1000 * x_cg:6.0f} mm")
print(f"  static margin                      {static_margin:6.1%} of the mean chord")
print(f"  moves forward by                   {10 * chord:6.1f} mm per extra 1%")
print(f"  position along the mean chord      {(x_cg - x_leading_edge) / chord:6.1%}")
print(f"Neutral point                        {1000 * x_np:6.0f} mm")
print(f"Mean aerodynamic chord               {1000 * chord:6.0f} mm")
print(f"\nLevel flight at {velocity:.0f} m/s, lift coefficient {CL:.2f}")
print(f"  angle of attack of the root        {alpha_trim:6.1f} deg")
direction = "up" if elevon_trim < 0 else "down"
print(
    f"  elevons, trailing edge {direction:4}        {abs(elevon_trim):6.1f} deg (within about 2)"
)
if CL > max_CL:
    print(f"  WARNING: the wing probably stalls: lift coefficient above {max_CL}.")
print("\nCheck of the neutral point")
print(f"  vortex lattice                     {1000 * x_np:6.0f} mm")
print(f"  quarter point of the mean chord    {1000 * x_quarter_chord:6.0f} mm")
print(f"  difference                         {difference:6.1%} of the mean chord")
