"""
Which elevator deflection trims my airplane at each speed, and does it settle by itself?

`asb.Trim` finds the angle of attack and the elevator deflection for level flight at
several speeds. At one of them, `trim.linearize().modes()` gives the five natural
motions of the airplane after a small disturbance, such as a gust, with the controls
held still, in level flight and in a climb, where they differ.
`asb.AeroBuildup` computes the forces, and `mass_properties()` the center of gravity and
the inertia from the weights of the parts. Propeller effects and the drag of a landing
gear are left out. With a fuselage, AeroBuildup finds too little yaw stability: the real
Dutch roll is faster and less damped, and the real spiral is less stable. Where the
script gives many minutes or says that it settles, the bank may double within a minute.
"""

import aerosandbox as asb
import aerosandbox.numpy as np

### Inputs: a four-seat, low-wing light airplane. The origin is the leading edge of the
### wing root; x points aft, y to the right and z up.
speeds = [28, 30, 35, 40, 45, 50, 55, 60, 65, 70]  # for the trim [m/s]
speed_modes = 55  # for the natural motions [m/s]
altitude = 1000  # m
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
elevator = asb.ControlSurface(name="Elevator", hinge_point=0.6)  # fraction of the chord
horizontal_tail = asb.Wing(
    name="Horizontal tail",
    symmetric=True,
    xsecs=[
        asb.WingXSec(
            xyz_le=[4.6, 0, 0.1],
            chord=1.0,
            airfoil=airfoil_tail,
            control_surfaces=[elevator],  # from here to the next cross-section
        ),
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
airplane = asb.Airplane(
    wings=[wing, horizontal_tail, vertical_tail], fuselages=[fuselage]
)

### Weights: the structure with what is built into it, in kg per m^2 of its surface, and
### the rest as points (assumptions). If you know all three inertias, give them instead:
### mass_props = asb.MassProperties(mass=, x_cg=, z_cg=, Ixx=, Iyy=, Izz=)
mass_props = (
    wing.mass_properties(areal_density=4)
    + horizontal_tail.mass_properties(areal_density=3)
    + vertical_tail.mass_properties(areal_density=3)
    + fuselage.mass_properties(areal_density=9)
    + asb.MassProperties(mass=200, x_cg=-1.35)  # engine and propeller
    + asb.MassProperties(mass=160, x_cg=0.5)  # pilot and passenger in front
    + asb.MassProperties(mass=160, x_cg=1.3)  # two passengers in the back
    + asb.MassProperties(mass=50, x_cg=0.5, y_cg=1.5, z_cg=-0.3)  # fuel, right
    + asb.MassProperties(mass=50, x_cg=0.5, y_cg=-1.5, z_cg=-0.3)  # fuel, left
)
if not min(mass_props.Ixx, mass_props.Iyy, mass_props.Izz) > 0:
    raise ValueError("The natural motions need the inertias Ixx, Iyy and Izz.")


def trim_at(speed):
    return asb.Trim(
        airplane=airplane,
        op_point=asb.OperatingPoint(asb.Atmosphere(altitude=altitude), velocity=speed),
        mass_props=mass_props,  # no pitching moment about its center of gravity
        controls=["Elevator"],
    )


### Natural motions, from the derivatives of the equations of motion in the trim. If this
### speed is too low, or the elevator too small, asb.Trim stops and says so.
trim = trim_at(speed_modes)
modes = trim.linearize().modes()  # Experimental; also for climbs and turns
static_margin = trim.static_margin  # Of the mean chord, about the center of gravity
aero = asb.AeroBuildup(trim.airplane, trim.op_point).run_with_stability_derivatives()

inertia = [f"{x:.4g}" for x in (mass_props.Ixx, mass_props.Iyy, mass_props.Izz)]
print(f"Mass                        {mass_props.mass:.2f} kg")
print(f"Center of gravity           {mass_props.x_cg:.3f} m aft of root leading edge")
print(f"Inertia (roll, pitch, yaw)  {', '.join(inertia)} kg m^2")
print(f"Static margin               {static_margin:.1%} of the mean chord")

print("\nLevel flight at each speed (elevator: positive is trailing edge down)")
print(" Speed  Lift coefficient  Angle of attack  Elevator")
print(" [m/s]                              [deg]     [deg]")
trims = []
for speed in speeds:
    try:
        trims.append(trim_at(speed))
    except RuntimeError as error:  # there is no such state; the second line says why
        print(f"{speed:6.1f}  NO TRIM. {str(error).splitlines()[1]}")
        continue
    CL, alpha = trims[-1].aero["CL"], trims[-1].op_point.alpha_deg
    print(
        f"{speed:6.1f}{CL:18.2f}{alpha:17.1f}{trims[-1].deflections_deg['Elevator']:10.1f}"
    )


def duration(seconds):
    return f"{seconds:.2g} s" if seconds < 60 else f"{seconds / 60:.1f} min"


print(f"\nNatural motions at {speed_modes} m/s, with the controls held still")
for name, feel in {
    "phugoid": "The nose slowly rises and sinks; speed turns into height and back.",
    "short_period": "A quick nod after a gust, or after a pull on the stick.",
    "dutch_roll": "The nose swings left and right, and the wings rock with it.",
    "roll_subsidence": "A roll comes to rest once the ailerons are back to neutral.",
    "spiral": "A small bank slowly levels out, or slowly grows. A rough estimate.",
}.items():
    decay = -float(modes[name]["eigenvalue_real"])  # 1/s
    frequency = float(modes[name]["eigenvalue_imag"])  # rad/s; zero if it does not oscillate
    text = f"time constant {duration(1 / abs(decay))}"
    if frequency > 0:
        text = f"period {duration(2 * np.pi / frequency)}, "
        text += f"damping ratio {modes[name]['damping_ratio']:.2f}"
    verdict = "settles, halved after" if decay > 0 else "GROWS, doubled after"
    print(f"{name.replace('_', ' ').capitalize():17}{text}")
    print(f"{'':17}{verdict} {duration(np.log(2) / abs(decay))}\n{'':17}{feel}")

### Check: the period of the phugoid by hand. Lanchester's formula, pi * sqrt(2) * V /
### g, holds for a large static margin. With a small one, the phugoid is slower.
if static_margin > 0 and modes["phugoid"]["eigenvalue_imag"] > 0:
    density = trim.op_point.atmosphere.density()
    mass_ratio = 4 * mass_props.mass / (density * airplane.s_ref * airplane.c_ref)
    slower = (1 - aero["Cmq"] / mass_ratio / static_margin) ** 0.5
    period_by_hand = np.pi * 2**0.5 * speed_modes / 9.81 * slower
    period = 2 * np.pi / modes["phugoid"]["eigenvalue_imag"]
    print("\nCheck of the period of the phugoid")
    print(f"  linearize().modes() {period:5.1f} s")
    print(f"  formula by hand     {period_by_hand:5.1f} s")
    print(f"  difference          {period_by_hand / period - 1:5.1%}")
elif static_margin <= 0:
    print("\nUNSTABLE in pitch: move the center of gravity forward.")

### In a climb of 8 degrees, the same airplane has other modes: the thrust and the path's
### angle change how a bank grows. Level flight's modes don't tell this. (The phugoid is left
### out: here the thrust stays the same as the speed changes, which can make it grow.)
climb = asb.Trim(
    airplane, asb.OperatingPoint(asb.Atmosphere(altitude=altitude), velocity=40), mass_props,
    controls=["Elevator"], flight_path_angle_deg=8,
)
climbing = climb.linearize().modes()
print(f"\nIn a climb of 8 deg at 40 m/s (thrust {climb.thrust:.0f} N)")
decay = -float(climbing["spiral"]["eigenvalue_real"])  # 1/s
verdict = "settles, halved after" if decay > 0 else "GROWS, doubled after"
print(f"  Spiral {verdict} {duration(np.log(2) / abs(decay))}")
