---
name: aerosandbox
description: Sizes, analyzes and optimizes airplanes in Python with AeroSandbox, a tested library of aerodynamics (vortex lattice, lifting lines, viscous drag, airfoil polars), stability, propulsion, weight and atmosphere models with a gradient-based optimizer, and reviews the design it finds. Use for any script about an airplane, UAV, RC plane, glider or wing, such as sizing, lift, drag and spanwise loading, static margin and center of gravity, trim, dynamic modes, motor, propeller and battery choice, endurance, range, glide and climb performance, or airfoil choice and shape, instead of writing textbook formulas, a vortex lattice or a SciPy optimization by hand.
---

# AeroSandbox

`pip install "aerosandbox>=5.0"`. Add `[full]` only for 3D drawing or CAD export.

```python
import functools

import aerosandbox as asb
import aerosandbox.numpy as np  # instead of numpy wherever optimization variables flow through
```

Units are SI. Angles in degrees have `_deg` in their names (`alpha_deg`, `twist_deg`); a name without it is SI, so radians. Arguments in degrees are given by name. Geometry axes: x aft, y right, z up. A script for AeroSandbox 4: follow `MIGRATING_TO_V5.md`, in the folder of the installed `aerosandbox`.

## The order of work

An optimizer goes where the model is wrong, and a requirement held at one speed is missed at the next. In every design task, unasked:

1. **Write down every requirement, where it must hold, and why**, before the model: each speed from the launch or the stall to the fastest, each loading, both ends of the range of the center of gravity (each end is a loading), the launch and the climb under power, the construction's smallest sizes. Give each limit a `name=`, `why=` and `source=` (`"rule"`, `"wish"`, `"physics"`, `"stock"` or `"judged"`), in `subject_to()` and `require()`.
2. **Hold each over its whole range.** Speeds of shape `(n,)` and loadings of shape `(m, 1)` are `m x n` states in one `Trim` or analysis. `opti.require()` holds a quantity at a few points in the solve and checks it at many after it. Where analyses can disagree, as on static margins, hold it by each, one requirement for each:
   ```python
   loadings = asb.MassProperties(mass=np.array([[0.45], [0.55]]), x_cg=x_cg + np.array([[0.0], [-0.02]]), Iyy=0.02)
   checked = asb.OperatingPoint(velocity=np.linspace(6, 13, 22))
   second = functools.partial(asb.LiftingLine, spanwise_resolution=1)  # A second opinion, coarse to be quick
   for name, analysis, held in [("AeroBuildup", asb.AeroBuildup, checked.velocity[::7]), ("LiftingLine", second, [9.0])]:
       def static_margin(op, analysis=analysis):  # Over ±2°, as the lift curve jumps at low Reynolds numbers
           return asb.Trim(airplane, op, loadings, ["Elevator"], analysis=analysis).get_static_margin(alpha_step_deg=2)
       opti.require(f"static margin by {name}", static_margin, lower=0.08, why="hands-off in gusts", source="judged",
                    at=asb.OperatingPoint(velocity=np.array(held)), check_over=checked)
   ```
   The design's own states belong in the range: bound a speed variable by the speeds checked (`lower=` the slowest), and hold each requirement at its own trim (the best glide, the cruise) too. Where the check finds a requirement missed between the points held, hold it at every point checked (`at=check_over`): one more point often only moves the dip. The check trims all points checked, and those held, at once, with numbers: about 0.3 s a requirement by `AeroBuildup` or by a `LiftingLine` of `spanwise_resolution=1`, and 0.01 to 0.03 s more for each point (the default resolution, about three times that); a point held by the `LiftingLine` costs about 0.3 s more in each solve. So hold the quick analysis at a few of the points checked and the slow one at one, then each at all of them where its check finds it missed. If a second analysis makes the solve infeasible, the margin is not known to that accuracy: say so. Unknowns of their own at each point (a wing that twists under its load, flaps down) make a flight condition, an `asb.ImplicitAnalysis`: see https://peterdsharpe.github.io/AeroSandbox/guides/flight-conditions.md.
3. **Build from records.** Name each variable (`opti.variable(init_guess=0.12, lower=0.06, name="tail chord")`); save each run with its reports, `sol.save("runs/v3.npz", outputs={"sink": sink}, reports=True)`; start the next from it, `opti.set_initial("runs/v3.npz")`; compare runs with `asb.load_records("runs/*.npz")`. If a solve fails: `print(opti.check())`, then `print(opti.explain_infeasibility())`.
4. **Look at every result before a person sees it**, and act on it:
   ```python
   print(sol.requirements())        # Each requirement met, MISSED or NOT KNOWN over check_over, where least
   print(sol.sensitivity_report())  # What each tight limit costs; a wish that binds is a trade to show
   print(sol.validity_report())     # Models used outside of their data; NeuralFoil's lowest confidence
   review = asb.review(sol(glide.airplane), sol(glide.op_point), sol(mass_props))  # `glide`: the design's own Trim
   print(review)                    # Worth a look, 3 analyses at the same lift, sizes in mm
   ```
   and, where parts are made, `mfg.check(sol(airplane))` (`import aerosandbox.manufacturing as mfg`). Every warning, and each line of the review's "Worth a look" (`review["findings"]`), is a finding: repair it in the model, or say why it stands. A result exactly at a limit (a deflection, a size) is a limit that binds: say what holds it there. An analysis of the review that gives less than a requirement: hold the requirement by that analysis too, or say why it is wrong there. Before you report a number or a claim, find it in the printout of the last run: say only what the printout says.
5. **Suspect an optimum that gains from the model** (https://peterdsharpe.github.io/AeroSandbox/guides/before-you-trust-an-optimum.md). For each variable, name what gets worse if it grows and if it shrinks. A variable on a bound that you made up, a result better than the best of its kind, a chord pinched or shrunk to nothing, different designs equally good (`opti.solve_multistart()`): each names a missing requirement or effect, often one that an engineer sets anyway (in the example, a tail no deeper than the wing's tip rules out other optima). Add it and solve again. A warning of choices held at the initial guess: build again from the solution, as it says, until a solve gives none.
6. **Report** only what a saved run of the delivered script shows, run from its start (what no run computed is an estimate: say so), and a list of what was not checked: effects the model leaves out, requirements not held, findings that stand.

`examples/requirements_and_review.py` does all of this on a small glider.

## Traps

- **A climb under power** is a state of its own: trim it, `asb.Trim(..., flight_path_angle_deg=15, propulsors={"Motor": 1.0})` (the thrust along the airplane's `asb.Propulsor` of that name, off the center of gravity), with its elevator within its throw, and take its modes from `climb.linearize().modes()` (experimental): the spiral that is stable in a glide often diverges in a climb. Take the modes of level flight from `linearize()` too, or from the review of the trim (`asb.review(trim.airplane, trim.op_point, mass_props)`), which has its equations: `get_modes()` leaves out how the forces change with the speed, which at low Reynolds numbers can turn a phugoid that dies out into one that diverges.
- **Low Reynolds numbers** (below about 1e5: small wings and tails, slow flight): margins over a range of angles, as above, at every speed; `AeroBuildup`'s neutral point can be several % of the chord off there. The smallest margin of the analyses is the safe one. A control surface's power changes with the Reynolds number there, so trimmed deflections by NeuralFoil's analyses and by `VortexLatticeMethod` can differ by degrees: size the throw by the largest.
- **Flying wings and swept elevons:** trim with `analysis=functools.partial(asb.VortexLatticeMethod, include_profile_drag=True)` as well; model the fins, and check that `Cnb` is positive by each analysis of the review.
- **Airfoils given by few points**, such as a plate by its corners: give many points or a `KulfanAirfoil`, and check `airfoil.max_thickness()`.
- **Wings covered in film:** the film spans straight between ribs, so where a side is hollow the wing flies another section than its ribs' (where a `mfg.Film` covers the wing, `mfg.check()` lists such hollows). Under load, the taut film and a trailing-edge strip twist a wing nose up: one of balsa, film and strip can diverge near its flight speeds (about 10 m/s for a glider of 1.9 m, by a model of its walls), where `asb.AeroelasticAnalysis` and beam theory give ten times that. No model of AeroSandbox gives this yet: say so, and close a torsion box (a sheeted D-box) in the design.

## Which tool

| Task | Use | Know this |
|---|---|---|
| Whole airplane: forces, derivatives, neutral point | `asb.AeroBuildup(airplane, op_point).run()`, `.run_with_stability_derivatives()` (local; `alpha_step_deg=2`, `beta_step_deg=2`: secants) | Viscous; with fuselages and the wing's downwash on the tail. `model_size="medium"` where drag must be right to a few percent. |
| Lift along the span, induced drag, where it stalls first (at the slowest speed, heaviest loading) | `asb.VortexLatticeMethod`, `asb.LiftingLine`; `.get_spanwise_loads(wing, include_stall_margin=True)` | The lattice's `CD` is induced only, unless `include_profile_drag=True`. No fuselages. |
| Trim, static margin | `asb.Trim(airplane, op_point, mass_props, controls=["Elevator"])` | `.op_point.alpha_deg`, `.deflections_deg`, `.thrust`, `.static_margin` (local); `.get_static_margin(alpha_step_deg=2)` over ±2°, to hold in an optimization; `thrust=0` glides; `flight_path_angle_deg=`, `bank_angle_deg=`. |
| Modes | `trim.linearize().modes()` (experimental), in level flight, climbs, glides and turns | It differentiates the analysis by the speed too, which `asb.get_modes()` gets only from `run_with_stability_derivatives(u=True)`. The thrust is held as the speed changes, which can make the phugoid grow in a climb: for a propeller's, see the example of `Trim.linearize()`. Constrain `"damping_ratio"` and `"natural_frequency"` (roll and spiral: `"eigenvalue_real"`), which are smooth. |
| Mass, center of gravity, inertia | `airplane.mass_properties(density=, areal_density=)`, `asb.MassProperties(mass=, x_cg=, Ixx=, ...)` | Add them with `+`. |
| Airfoils | `asb.Airfoil("sd7037").get_aero_from_neuralfoil(alpha_deg=, Re=)`; `asb.find_airfoils(CL=, Re=, min_thickness=)` | Works inside an optimization (not `find_airfoils`, which ranks 2,174 airfoils in about 20 s). |
| Motor, propeller, battery | `motor_propeller_battery_performance(...)` in `aerosandbox.library.propulsion_electric` | With `asb.Propeller.from_diameter_and_pitch(diameter, pitch)`. |
| Range, endurance | `asb.Mission(drag=, fuel_flow=)`, or `electric_power=` | Segments; each input a function of `(op_point, lift)` or `(op_point, thrust)`. |
| Trajectories | `asb.DynamicsPointMass2DSpeedGamma`, `asb.DynamicsRigidBody3DBodyEuler`, ... | `add_force(..., axes="wind")` (always name the axes), `add_gravity_force()`, then `constrain_derivatives(opti, time)`. Altitude is `-z_e`. |
| Any optimization | `asb.Opti` | Analyses find their `Opti` from the variables in their inputs. |

`help(asb.Trim)` and the like say what a tool includes and leaves out, with an example that runs. Set `xyz_ref` to the center of gravity (or use `Trim`, which does); `s_ref`, `c_ref` and `b_ref` are those of the first wing unless you name the main one, `asb.Airplane(..., main_wing="Wing")`.

## Geometry

```python
wing = asb.Wing(name="Wing", symmetric=True, xsecs=[  # root to tip; mirrored about y = 0
    asb.WingXSec(xyz_le=[0, 0, 0], chord=0.3, airfoil=asb.Airfoil("sd7037"),
                 control_surfaces=[asb.ControlSurface(name="Aileron", symmetric=False, hinge_point=0.75)]),
    asb.WingXSec(xyz_le=[0.05, 1, 0], chord=0.2, airfoil=asb.Airfoil("sd7037")),
])
fuselage = asb.Fuselage(name="Fuselage", xsecs=[  # nose to tail; xyz_c: center of each circle
    asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r) for x, r in [(-0.3, 0), (0, 0.05), (1, 0.02)]
])
airplane = asb.Airplane(wings=[wing], fuselages=[fuselage], xyz_ref=[0.08, 0, 0])  # xyz_ref: the CG
```

A control surface runs from its cross-section to the next one outboard; a positive deflection is trailing edge down, in degrees. Any input can be an optimization variable; in the model, use `np.where`, `np.minimum` and `np.maximum` instead of `if`, `min` and `max`, and give positive quantities `log_transform=True`.

## Complete examples

Tested scripts in `examples/`, next to this file (else: `python -c "import aerosandbox; print(aerosandbox.__path__[0] + '/.agents/skills/aerosandbox/examples')"`). Read the one that fits, then change its inputs:

| Script | Question it answers |
|---|---|
| `requirements_and_review.py` | How do I hold requirements at every speed and loading, and check a design before I show it? |
| `size_electric_uav.py` | How do I size a small electric fixed-wing UAV for a given payload and flight time? |
| `motor_propeller_battery.py` | Which motor, propeller and battery does my electric airplane need? |
| `choose_airfoil.py` | Which airfoil should my airplane use? |
| `swept_wing_lift_distribution.py` | How is the lift spread over my wing, what drag does that cause, and where does it stall? |
| `stability_and_static_margin.py` | What are my airplane's stability derivatives, neutral point and static margin? |
| `trim_and_dynamic_modes.py` | Which elevator deflection trims my airplane at each speed, and does it settle by itself? |
| `flying_wing_center_of_gravity.py` | Where should I put the center of gravity of a flying wing? |
| `minimum_time_climb.py` | What is the fastest way to climb to a given altitude? |
| `range_and_fuel.py` | How far does my airplane fly, and how much fuel or battery does that take? |
| `hand_launched_glider.py` | Which wing area and aspect ratio give a hand-launched glider the lowest sink rate? |
| `glide_into_headwind.py` | How far can a sailplane glide into a headwind, and how fast should it fly? |
