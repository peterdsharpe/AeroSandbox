"""
What are my airplane's stability derivatives, neutral point and static margin?

A vortex lattice gives the wing and the tails, including the downwash that the wing
leaves at the tail. It has no model of the fuselage, which makes an airplane less stable,
so the fuselage's share comes from AeroBuildup, run with and without the fuselage. The
two are added, which neglects how the wing's flow changes the flow along the fuselage.
The result holds for small angles in attached flow, with the controls fixed; propeller
effects are not included.
"""

import aerosandbox as asb
import aerosandbox.numpy as np

### Inputs: a four-seat, low-wing light airplane. The origin is the leading edge of the wing
### root; x points aft, y to the right and z up.
x_cg = 0.50  # center of gravity [m]
velocity = 55.0  # m/s
alpha = 2.0  # angle of attack [deg]
airfoil_wing = asb.Airfoil("naca2412")
airfoil_tail = asb.Airfoil("naca0010")

wing = asb.Wing(
    name="Wing",
    symmetric=True,
    xsecs=[
        asb.WingXSec(xyz_le=[0, 0, -0.4], chord=1.6, airfoil=airfoil_wing),
        asb.WingXSec(xyz_le=[0.1, 5.4, 0.1], chord=1.2, airfoil=airfoil_wing),
    ],
)
horizontal_tail = asb.Wing(
    name="Horizontal tail",
    symmetric=True,
    xsecs=[
        asb.WingXSec(xyz_le=[4.6, 0, 0.1], chord=1.0, airfoil=airfoil_tail),
        asb.WingXSec(xyz_le=[4.8, 1.7, 0.1], chord=0.7, airfoil=airfoil_tail),
    ],
)
vertical_tail = asb.Wing(
    name="Vertical tail",
    xsecs=[
        asb.WingXSec(xyz_le=[4.2, 0, 0.2], chord=1.5, airfoil=airfoil_tail),
        asb.WingXSec(xyz_le=[4.9, 0, 1.7], chord=0.8, airfoil=airfoil_tail),
    ],
)
fuselage = asb.Fuselage(
    name="Fuselage",
    xsecs=[
        asb.FuselageXSec(xyz_c=[-1.8, 0, 0], radius=0.0),
        asb.FuselageXSec(xyz_c=[-1.6, 0, 0], radius=0.3),
        asb.FuselageXSec(xyz_c=[-0.5, 0, 0], radius=0.5),
        asb.FuselageXSec(xyz_c=[0.5, 0, 0], radius=0.6),
        asb.FuselageXSec(xyz_c=[1.8, 0, 0], radius=0.5),
        asb.FuselageXSec(xyz_c=[5.6, 0, 0], radius=0.1),
    ],
)

### Analysis. The first wing sets the reference area, chord and span of all coefficients.
airplane = asb.Airplane(
    wings=[wing, horizontal_tail, vertical_tail],
    fuselages=[fuselage],
    xyz_ref=[x_cg, 0, 0],  # moments are taken about the center of gravity
)
airplane_without_fuselage = asb.Airplane(wings=airplane.wings, xyz_ref=airplane.xyz_ref)
op_point = asb.OperatingPoint(velocity=velocity, alpha=alpha)

vlm = asb.VortexLatticeMethod(airplane, op_point).run_with_stability_derivatives()
buildup = asb.AeroBuildup(airplane, op_point).run_with_stability_derivatives()
buildup_without_fuselage = asb.AeroBuildup(
    airplane_without_fuselage, op_point
).run_with_stability_derivatives()

# The fuselage model leaves out the damping of rotation, so its Cmq, Clp and Cnr are zero.
derivatives = {}
print("Stability derivatives (angles in radians; rates as pb/2V, qc/2V, rb/2V)")
print(f"{'':6}{'wing + tails':>14}{'fuselage':>12}{'airplane':>12}")
for name in ["CLa", "Cma", "Cmq", "CYb", "Clb", "Cnb", "Clp", "Cnr"]:
    lifting_surfaces = vlm[name]
    body = buildup[name] - buildup_without_fuselage[name]
    derivatives[name] = lifting_surfaces + body
    print(f"{name:6}{lifting_surfaces:14.3f}{body:12.3f}{derivatives[name]:12.3f}")

# At the neutral point, a change of angle of attack changes the lift but not the moment.
# The static margin is its distance behind the center of gravity, in mean chords.
chord = airplane.c_ref
x_np = x_cg - derivatives["Cma"] / derivatives["CLa"] * chord
static_margin = (x_np - x_cg) / chord
x_np_without_fuselage = vlm["x_np"]

# Do not take the static margin from AeroBuildup alone. It analyzes each surface by itself,
# so it misses that the wing's downwash cancels part of any change in the tail's angle of
# attack. Its tail is then too effective, and its static margin too high.
static_margin_buildup = (buildup["x_np"] - x_cg) / chord

### Check: the classic tail-volume formula, for the wing and the horizontal tail. It assumes
### an aft tail, in the downwash of the wing. It does not hold for a canard, whose own
### downwash acts on the wing instead.


def lift_slope(surface):
    """Helmbold's equation for the lift slope of a straight wing [1/rad]."""
    aspect_ratio = surface.aspect_ratio()
    return 2 * np.pi * aspect_ratio / (2 + np.sqrt(4 + aspect_ratio**2))


x_wing = wing.aerodynamic_center()[0]
x_tail = horizontal_tail.aerodynamic_center()[0]
# Downwash angle per angle of attack, far behind a wing with elliptical loading
downwash_slope = 2 * lift_slope(wing) / (np.pi * wing.aspect_ratio())
tail_volume = horizontal_tail.area() * (x_tail - x_wing) / (wing.area() * chord)
# Lift slope of the tail times its area, relative to the wing's
tail_share = (
    lift_slope(horizontal_tail)
    * (1 - downwash_slope)
    * horizontal_tail.area()
    / (lift_slope(wing) * wing.area())
)
x_np_formula = x_wing + tail_share / (1 + tail_share) * (x_tail - x_wing)
difference = (x_np_formula - x_np_without_fuselage) / chord

print(f"\nMean aerodynamic chord            {chord:7.3f} m")
print(f"Center of gravity                 {x_cg:7.3f} m behind the root leading edge")
print(f"Neutral point                     {x_np:7.3f} m")
print(f"Static margin                     {static_margin:7.1%} of the mean chord")
if static_margin < 0:
    print("  UNSTABLE: the center of gravity is behind the neutral point")
print(f"  from AeroBuildup alone          {static_margin_buildup:7.1%} (too high)")
print(f"Center of gravity for a 10% margin{x_np - 0.10 * chord:7.3f} m")
print(
    f"\nCheck of the neutral point without the fuselage (tail volume {tail_volume:.2f})"
)
print(f"  vortex lattice                  {x_np_without_fuselage:7.3f} m")
print(f"  tail-volume formula             {x_np_formula:7.3f} m (assumes an aft tail)")
print(f"  difference                      {difference:7.1%} of the mean chord")
