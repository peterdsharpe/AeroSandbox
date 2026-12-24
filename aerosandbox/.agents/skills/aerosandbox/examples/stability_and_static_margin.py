"""
What are my airplane's stability derivatives, neutral point and static margin?

AeroBuildup analyzes the whole airplane at once. It includes the downwash that the wing
leaves at the tail, and the fuselage, which makes an airplane less stable. The result
holds for small angles in attached flow, with the controls fixed; propeller effects are
not included. Expect the static margin to be right within a few percent of the chord. For
small airplanes, with a tail at a Reynolds number around 100,000 or below, it can be wrong
by 10%: see the check at the end. The yaw stability (Cnb) usually comes out too low,
because the wing and the fuselage affect each other in ways that are not modeled.
"""

import aerosandbox as asb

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
op_point = asb.OperatingPoint(velocity=velocity, alpha=alpha)
aero = asb.AeroBuildup(airplane, op_point).run_with_stability_derivatives()

# At the neutral point, a change of angle of attack changes the lift but not the moment.
# The static margin is its distance behind the center of gravity, in mean chords.
chord = airplane.c_ref
x_np = aero["x_np"]
static_margin = (x_np - x_cg) / chord

print(f"Mean aerodynamic chord            {chord:7.3f} m")
print(f"Center of gravity                 {x_cg:7.3f} m behind the root leading edge")
print(f"Neutral point                     {x_np:7.3f} m")
print(f"Static margin                     {static_margin:7.1%} of the mean chord")
print(f"Center of gravity for a 10% margin{x_np - 0.10 * chord:7.3f} m")

print("\nStability derivatives (angles in radians; rates as pb/2V, qc/2V, rb/2V)")
for name, stable_sign, meaning in [
    ("CLa", +1, "lift from angle of attack"),
    ("Cma", -1, "pitching moment from angle of attack"),
    ("Cmq", -1, "pitching moment from pitch rate"),
    ("Cnb", +1, "yawing moment from sideslip"),
    ("Cnr", -1, "yawing moment from yaw rate"),
    ("Clb", -1, "rolling moment from sideslip"),
    ("Clp", -1, "rolling moment from roll rate"),
]:
    verdict = "stable" if aero[name] * stable_sign > 0 else "UNSTABLE"
    print(f"  {name}{aero[name]:9.3f}  {verdict:9} {meaning}")

### Check: the neutral point of the wing and the tails, without the fuselage, compared with
### a vortex lattice, which has no model of fuselages. If the difference is positive, subtract
### it from the static margin to be safe.
airplane_without_fuselage = asb.Airplane(wings=airplane.wings, xyz_ref=airplane.xyz_ref)
x_np_buildup, x_np_lattice = [
    method(airplane_without_fuselage, op_point).run_with_stability_derivatives()["x_np"]
    for method in [asb.AeroBuildup, asb.VortexLatticeMethod]
]
print("\nCheck of the neutral point without the fuselage")
print(f"  AeroBuildup                     {x_np_buildup:7.3f} m")
print(f"  vortex lattice                  {x_np_lattice:7.3f} m")
print(
    f"  difference                      {(x_np_buildup - x_np_lattice) / chord:7.1%} of the mean chord"
)
