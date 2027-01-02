"""How do I hold requirements at every speed and loading, and check a design before I show it?

Sizes the tail of a small glider, and places its center of gravity, for the least sink rate,
in the order of work of the skill: each requirement named, with why it is there and where its
limit comes from: the static margin by two analyses, as flown, and the elevator's throw for
both loadings. The solve holds each at a few speeds, the slow analysis at one; the check after
the solve looks at more, and each requirement that it finds missed is held at all of those.
Then the reports that a person should never have to ask for, a record of the run, and the
modes in a climb under power.
Assumptions: the wing is fixed, the masses are given, the motor's thrust acts along the
flight path. Not covered: the structure, the motor and propeller, turns, and gusts.
"""

import functools
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np

wing_airfoil = asb.Airfoil("sd7037")
tail_airfoil = asb.Airfoil("naca0009")
# Where the check after the solve looks at each requirement: it trims all these points at once, about 0.3 s a
# requirement and a few hundredths more a point. A point held costs more: the solve holds each first at a few, the slow
# analysis at one, where its check finds its margin least
checked = asb.OperatingPoint(velocity=np.linspace(6, 13, 11))  # m/s: from the slowest glide to the launch
held = {"static margin by AeroBuildup": checked.velocity[::5], "elevator": checked.velocity[::5],  # 6, 9.5, 13
        "static margin by LiftingLine": [10.2]}


def design(held, start=None):
    """Build the problem with each requirement held at its speeds, `held[name]`, and solve it, from a record if given."""
    opti = asb.Opti()
    tail_chord = opti.variable(init_guess=0.12, log_transform=True, name="tail chord")  # m
    tail_span = opti.variable(init_guess=0.5, lower=0.2, upper=0.7, log_transform=True, name="tail span")  # m
    tail_mass = 0.6 * 0.85 * tail_chord * tail_span  # kg: balsa and film, 0.6 kg/m^2
    x_cg = opti.variable(init_guess=0.06, name="x_cg")  # m, behind the wing's leading edge
    speed = opti.variable(init_guess=8, upper=13, log_transform=True, name="glide speed")  # m/s, within those checked
    opti.subject_to(speed >= 6, name="slowest speed checked", why="the requirements hold only where checked",
                    source="judged")  # It binds: to glide slower, check slower speeds, down to the stall
    opti.subject_to(tail_chord >= 0.06, name="tail chord", why="balsa ribs of 1.5 mm, a spar of 3 mm", source="stock")
    opti.subject_to(tail_chord <= 0.12, name="tail chord, at most", source="judged",
                    why="no deeper than the wing's tip: deeper, it is stubby, with little lift for its weight")  # It
    # also rules out other optima, with deep tails and nearly the same sink rate: a limit set anyway can do that

    airplane = asb.Airplane(
        name="Glider",
        wings=[
            asb.Wing(name="Wing", symmetric=True, xsecs=[
                asb.WingXSec([0, 0, 0], 0.2, twist_deg=2, airfoil=wing_airfoil),
                asb.WingXSec([0.05, 0.75, 0.06], 0.12, airfoil=wing_airfoil),
            ]),
            asb.Wing(name="Tail", symmetric=True, xsecs=[
                asb.WingXSec([0.75, 0, 0], tail_chord, airfoil=tail_airfoil,
                             control_surfaces=[asb.ControlSurface("Elevator", symmetric=True)]),
                asb.WingXSec([0.75 + 0.2 * tail_chord, tail_span / 2, 0], 0.7 * tail_chord, airfoil=tail_airfoil),
            ]),
            asb.Wing(name="Fin", xsecs=[
                asb.WingXSec([0.72, 0, 0], 0.12, airfoil=tail_airfoil),
                asb.WingXSec([0.78, 0, 0.13], 0.07, airfoil=tail_airfoil),
            ]),
        ],
        fuselages=[asb.Fuselage(name="Pod", xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r)
            for x, r in [(-0.2, 0), (-0.15, 0.025), (0.1, 0.02), (0.75, 0.005)]
        ])],
    )
    # Two loadings at once, as a batch of shape (2, 1): as flown, and with a 100 g camera in the nose
    loadings = asb.MassProperties(
        mass=0.42 + tail_mass + np.array([[0.0], [0.1]]), x_cg=x_cg + np.array([[0.0], [-0.03]]),
        Ixx=0.02, Iyy=0.02, Izz=0.04,
    )
    light = asb.MassProperties(mass=0.42 + tail_mass, x_cg=x_cg, Ixx=0.02, Iyy=0.02, Izz=0.04)

    # The objective: the sink rate of the trimmed glide, as flown
    glide = asb.Trim(airplane, asb.OperatingPoint(velocity=speed), light, controls=["Elevator"], thrust=0)
    sink_rate = -speed * np.sind(glide.flight_path_angle_deg)  # m/s
    opti.minimize(sink_rate)

    def static_margin(analysis):
        """
        The static margin by an analysis, over a range of angles, as the lift curve jumps at low Reynolds numbers. As
        flown: the camera in the nose moves the center of gravity forward, which only adds to the margin.
        """
        return lambda op_point: asb.Trim(
            airplane, op_point, light, controls=["Elevator"], thrust=0, analysis=analysis
        ).get_static_margin(alpha_step_deg=2)

    def elevator(op_point):
        return asb.Trim(airplane, op_point, loadings, controls=["Elevator"], thrust=0).deflections_deg["Elevator"]

    def at(name):  # The speeds where the solve holds it, each with the loadings of its function
        return asb.OperatingPoint(velocity=np.asarray(held[name]))

    second = functools.partial(asb.LiftingLine, spanwise_resolution=1)  # A second opinion, coarse to be quick
    for name, analysis in [("AeroBuildup", asb.AeroBuildup), ("LiftingLine", second)]:
        name = f"static margin by {name}"
        opti.require(name, static_margin(analysis), lower=0.08, at=at(name), check_over=checked,
                     why="holds its pitch in gusts, hands off", source="judged")
    opti.require("elevator", elevator, lower=-12, upper=12, at=at("elevator"), check_over=checked,
                 why="the servo's throw", source="stock")
    if start is not None:
        opti.set_initial(start)  # Each variable by its name, from the record of a run before
    sol = opti.solve(verbose=False)
    return sol, locals()


##### Solve; hold each requirement that the check finds missed at all speeds checked, and solve again
runs = Path("runs")  # The records of the runs
sol, d = design(held)
sol.save(runs / "first.npz")
missed = {row["name"]: row for row in sol.requirements().rows if row["name"] in held and not row["met"]}
for name, row in missed.items():  # A speed added often moves the dip elsewhere: hold it at all those checked
    where = ", ".join(f"{key} {value:.3g}" for key, value in (row["worst_point"] or {}).items())
    print(f"{name}: missed between the speeds held, worst at {where or 'a point'}, by {-row['margin']:.2g}")
if missed:
    sol, d = design(held | {name: checked.velocity for name in missed}, start=runs / "first.npz")

##### Before anyone sees it: the reports, the review, and a record of the run with its reports
print(sol.requirements())  # Each requirement met, MISSED or NOT KNOWN over the speeds checked, where least
print(sol.sensitivity_report())  # What each limit costs in sink rate: a stock size or a judged margin
print(sol.validity_report())  # Models used outside of their data, and NeuralFoil's lowest confidence
airplane, light = sol(d["airplane"]), sol(d["light"])
glide = asb.Trim(airplane, sol(d["glide"].op_point), light, controls=["Elevator"], thrust=0)  # With numbers
review = asb.review(glide.airplane, glide.op_point, light)
print(review)  # Worth a look, three analyses at the same lift, the modes of linearize(), and sizes in mm
sink_rate, tail_chord, x_cg = d["sink_rate"], d["tail_chord"], d["x_cg"]
sol.save(runs / "final.npz", reports=True, outputs={"sink rate": sink_rate, "tail chord": tail_chord})

##### The modes by linearize(), as in the review (with how the forces change with the speed): in the glide, and in a climb
gliding = glide.linearize().modes()
climb = asb.Trim(airplane, asb.OperatingPoint(velocity=9.0), light, controls=["Elevator"], flight_path_angle_deg=15)
spiral = climb.linearize().modes()["spiral"]["eigenvalue_real"]  # 1/s; positive if it diverges
print(f"Sink {1000 * sol(sink_rate):.0f} mm/s at {sol(d['speed']):.1f} m/s; tail chord {1000 * sol(tail_chord):.0f} "
      f"mm, span {1000 * sol(d['tail_span']):.0f} mm; center of gravity {1000 * sol(x_cg):.0f} mm behind the leading edge")
print(f"In the glide: phugoid {gliding['phugoid']['eigenvalue_real']:+.3f} 1/s, "
      f"spiral {gliding['spiral']['eigenvalue_real']:+.3f} 1/s (negative: it dies out)")
print(f"Spiral in a climb of 15 degrees at 9 m/s: {spiral:+.3f} 1/s ({'diverges' if spiral > 0 else 'stable'})")
