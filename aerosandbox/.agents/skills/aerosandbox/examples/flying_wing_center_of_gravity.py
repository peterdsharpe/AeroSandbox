"""
Where should I put the center of gravity of a flying wing?

Finds the neutral point of a swept, tapered, radio-controlled flying wing, with its
body or nose pod if it has one, and places the center of gravity ahead of it by a
chosen static margin. Then `asb.Trim` finds the angle of attack and the elevon
deflection for level flight, at cruise and near the stall. Both use `asb.AeroBuildup`,
because it includes bodies, the stall, and the friction on the airfoil. A vortex
lattice includes none of these. The neutral point is an average over the useful range
of lift. At a single speed it can be 5% of the mean chord or more away from there, so
look at the static margin at each speed too. The elevon deflection is a rough estimate:
on the example wing at cruise, `asb.LiftingLine` differs by 1.0 degree. Below a
Reynolds number of about 150,000 (chord times speed below about 2 m^2/s), or near the
stall, it can be wrong by 10 degrees or more. Winglets and the propeller are left out,
and so is the effect of a body on the flow over the wing.
"""

from functools import partial

import aerosandbox as asb
import aerosandbox.numpy as np

### Inputs: a 1.4 m radio-controlled flying wing. The origin is the leading edge of the
### wing at the root; x points aft.
mass = 1.1  # kg
velocity = 15.0  # cruise speed [m/s]
span = 1.4  # m
root_chord = 0.30  # m
tip_chord = 0.18  # m
sweep = 25.0  # of the leading edge [deg]; a negative sweep needs elevons at the root
washout = 2.0  # the tip is turned nose-down by this much, relative to the root [deg]
airfoil = asb.Airfoil("mh60")  # reflexed: it has almost no nose-down pitching moment
elevon_start = 0.4  # inboard end of the elevons, as a fraction of the half-span
elevon_hinge = 0.75  # hinge line, as a fraction of the chord
# A body or nose pod: a list of circles from nose to tail, each as (x, radius) in m,
# such as [(-0.2, 0), (-0.15, 0.04), (0, 0.05), (0.2, 0.04), (0.3, 0)]. Empty: no body.
body = []
# In mean aerodynamic chords. More is more stable, but takes more elevon and drag to
# trim; 0.05 to 0.10 is a usual starting range (assumption).
static_margin = 0.08

### Geometry. AeroBuildup sees taper and twist only at the cross-sections, so use a few.
xsecs = []
for fraction in np.unique(  # of the half-span
    np.concatenate([np.linspace(0, elevon_start, 3), np.linspace(elevon_start, 1, 4)])
):
    y = fraction * span / 2
    elevon = asb.ControlSurface(name="Elevon", hinge_point=elevon_hinge)
    xsecs.append(
        asb.WingXSec(
            xyz_le=[y * np.tand(sweep), y, 0],
            chord=root_chord + fraction * (tip_chord - root_chord),
            twist_deg=-washout * fraction,
            airfoil=airfoil,
            # A control surface runs from its cross-section to the next one outboard.
            control_surfaces=[elevon] if fraction >= elevon_start else [],
        )
    )
wing = asb.Wing(symmetric=True, xsecs=xsecs)
fuselage = asb.Fuselage(
    xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=radius) for x, radius in body]
)
wing_alone = asb.Airplane(wings=[wing])
airplane = asb.Airplane(wings=[wing], fuselages=[fuselage] if body else [])
chord = airplane.c_ref  # mean aerodynamic chord

### Neutral point: where a change in lift acts, so it does not depend on the center of
### gravity. Friction makes it wander by a few percent of the chord from one angle of
### attack to the next, so fit one straight line to the whole range of useful lift.
# A larger neural network for the airfoils than AeroBuildup's default, "small": its
# pitching moments are closer to XFoil's, which a flying wing needs.
analysis = partial(asb.AeroBuildup, model_size="medium")
op_points = asb.OperatingPoint(velocity=velocity, alpha_deg=np.linspace(-5, 20, 51))


def neutral_point(airplane):
    """Return the neutral point [m] and the highest lift coefficient."""
    aero = analysis(airplane, op_points, xyz_ref=[0, 0, 0]).run()
    stall = np.argmax(aero["CL"])
    CL, Cm, CL_max = aero["CL"][:stall], aero["Cm"][:stall], aero["CL"][stall]
    useful = (CL > 0.1) & (CL < 0.7 * CL_max)
    return -np.polyfit(CL[useful], Cm[useful], 1)[0] * chord, CL_max


x_np, CL_max = neutral_point(airplane)
x_cg = x_np - static_margin * chord
x_leading_edge = wing.aerodynamic_center(chord_fraction=0)[0]  # of the mean chord
x_np_wing, _ = neutral_point(wing_alone)

print("All positions are distances behind the leading edge at the root.\n")
print(f"Center of gravity                    {1000 * x_cg:6.0f} mm")
print(f"  static margin                      {static_margin:6.1%} of the mean chord")
print(f"  moves forward by                   {10 * chord:6.1f} mm per extra 1%")
print(f"  position along the mean chord      {(x_cg - x_leading_edge) / chord:6.1%}")
print(f"Neutral point                        {1000 * x_np:6.0f} mm")
print(f"  moved forward by the body          {1000 * (x_np_wing - x_np):6.1f} mm")
print(f"Mean aerodynamic chord               {1000 * chord:6.0f} mm")

### Trim: the lift carries the weight, with no moment about the center of gravity.
density = asb.Atmosphere(altitude=0).density()
stall_speed = (2 * mass * 9.81 / (density * airplane.s_ref * CL_max)) ** 0.5
print("\nLevel flight       Speed      Lift  Angle of attack  Elevons [deg],  Static")
print("                   [m/s]  coeff.  of the root [deg]   trailing edge  margin")
for name, speed in [("Cruise", velocity), ("1.3 x stall speed", 1.3 * stall_speed)]:
    try:
        trim = asb.Trim(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=speed),
            mass_props=asb.MassProperties(mass=mass, x_cg=x_cg),
            controls=["Elevon"],
            analysis=analysis,
        )
    except RuntimeError as error:  # there is no such state; the second line says why
        print(f"{name:17}{speed:7.1f}  NO TRIM. {str(error).splitlines()[1]}")
        continue
    CL, alpha, elevon = (
        trim.aero["CL"],
        trim.op_point.alpha_deg,
        trim.deflections_deg["Elevon"],
    )
    direction = "up" if elevon < 0 else "down"
    print(
        f"{name:17}{speed:7.1f}{CL:8.2f}{alpha:19.1f}{abs(elevon):11.1f} {direction:4}"
        f"{trim.static_margin:8.1%}"
    )

### Check of the neutral point, for the wing alone: a vortex lattice, and a rule of
### thumb, the quarter-chord point of the mean aerodynamic chord.
x_np_lattice = asb.VortexLatticeMethod(
    wing_alone,
    asb.OperatingPoint(velocity=velocity, alpha_deg=5),
    spanwise_resolution=4,
).run_with_stability_derivatives(beta=False, p=False, q=False, r=False)["x_np"]
x_quarter_chord = wing.aerodynamic_center(chord_fraction=0.25)[0]
print("\nCheck of the neutral point, for the wing alone")
print(f"  AeroBuildup, with friction         {1000 * x_np_wing:6.0f} mm")
for name, x in [
    ("vortex lattice, no friction", x_np_lattice),
    ("quarter point of mean chord", x_quarter_chord),
]:
    difference = (x - x_np_wing) / chord
    print(f"  {name}        {1000 * x:6.0f} mm ({difference:+.1%} of the mean chord)")
