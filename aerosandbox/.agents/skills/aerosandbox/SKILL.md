---
name: aerosandbox
description: Sizes, analyzes and optimizes airplanes in Python with AeroSandbox, a tested library of aerodynamics (vortex lattice, viscous drag, airfoil polars), stability, propulsion, weight and atmosphere models with a gradient-based optimizer. Use for any script about an airplane, UAV, RC plane, glider or wing, such as sizing, lift, drag and spanwise loading, static margin and center of gravity, stability derivatives, trim, motor, propeller and battery choice, endurance, range, glide and climb performance, or airfoil shape, instead of writing textbook formulas, a vortex lattice or a SciPy optimization by hand.
---

# AeroSandbox

`pip install "aerosandbox>=4.3"`. Add `[full]` only for 3D drawing or CAD export.

```python
import aerosandbox as asb
import aerosandbox.numpy as np  # instead of numpy wherever optimization variables flow through
```

Units are SI. Angles of attack, sideslip and control deflections are in degrees. Geometry axes: x aft, y right, z up.

## Which tool

| Task | Use | Know this |
|---|---|---|
| Airfoil CL, CD, CM | `asb.Airfoil("naca2412").get_aero_from_neuralfoil(alpha=, Re=, mach=)` | Viscous; takes arrays; works inside an optimization. Other keys: `Cpmin`, `Top_Xtr`, `Bot_Xtr`, `analysis_confidence`. |
| Wing lift, induced drag, spanwise loading, static margin | `asb.VortexLatticeMethod(airplane, op_point).run()` or `.run_with_stability_derivatives()` | Inviscid: its `CD` and `D` are the induced drag only. Leaves out fuselages, which usually makes the static margin too high. After `run()`, `forces_geometry` and `vortex_centers` hold each panel's force and position. |
| Whole-airplane lift and drag, fast | `asb.AeroBuildup(airplane, op_point).run()` or `.run_with_stability_derivatives()` | Viscous. Leaves out the wing's downwash on the tail, so its static margin is too high. |
| Sizing, trajectories, any optimization | `asb.Opti` | Below. |
| Equations of motion | `asb.DynamicsPointMass2DSpeedGamma`, `asb.DynamicsRigidBody3DBodyEuler`, ... | You supply the forces: `add_force(Fx, Fy, Fz, axes="wind")` (always name the axes: the default differs between classes) and `add_gravity_force()`, then call `constrain_derivatives(opti, time)`. Earth axes are z-down: altitude is `-z_e`. |
| Atmosphere, weights, motors, batteries, propellers | `asb.Atmosphere(altitude=)`, `aerosandbox.library.*` | Differentiable. |

Results for airplanes are dictionaries: `CL`, `CD`, `Cm`, `L`, `D`. (For airfoils, the moment coefficient is `CM`.) `run_with_stability_derivatives()` adds derivatives such as `CLa` and `Cma`, per radian, and the neutral point `x_np`. The static margin is `(x_np - airplane.xyz_ref[0]) / airplane.c_ref`, so set `xyz_ref` to the center of gravity (the default is the origin). For an airplane with a fuselage, `examples/stability_and_static_margin.py` combines both methods. `s_ref`, `c_ref` and `b_ref`, the reference area, chord and span, are attributes, not methods. Only `AeroBuildup` and NeuralFoil take an array of `alpha`; loop over it for the others.

## Geometry

```python
wing = asb.Wing(
    name="Wing",
    symmetric=True,  # mirrored about y = 0
    xsecs=[  # root to tip
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.3, airfoil=asb.Airfoil("sd7037")),
        asb.WingXSec(xyz_le=[0.05, 1, 0], chord=0.2, airfoil=asb.Airfoil("sd7037")),
    ],
)
fuselage = asb.Fuselage(
    name="Fuselage",
    xsecs=[  # nose to tail; xyz_c is the center of each circular section
        asb.FuselageXSec(xyz_c=[-0.3, 0, 0], radius=0),
        asb.FuselageXSec(xyz_c=[0, 0, 0], radius=0.05),
        asb.FuselageXSec(xyz_c=[1, 0, 0], radius=0.02),
    ],
)
airplane = asb.Airplane(  # xyz_ref: center of gravity
    wings=[wing], fuselages=[fuselage], xyz_ref=[0.08, 0, 0]
)
aero = asb.VortexLatticeMethod(airplane, asb.OperatingPoint(velocity=15, alpha=3)).run()
```

An aileron, elevator or flap belongs to a cross-section and runs to the next one outboard: `asb.WingXSec(..., control_surfaces=[asb.ControlSurface(name="Elevator", hinge_point=0.75, deflection=-5, symmetric=True)])`. A positive deflection is trailing edge down, in degrees; ailerons have `symmetric=False`.

## Optimization

```python
opti = asb.Opti()
span = opti.variable(init_guess=2, lower_bound=0.5, upper_bound=3)
chord = opti.variable(init_guess=0.2, lower_bound=0.05)
speed = opti.variable(init_guess=15, log_transform=True)  # for positive quantities
alpha = opti.variable(init_guess=5, lower_bound=-5, upper_bound=12)

atmo = asb.Atmosphere(altitude=0)
Re = atmo.density() * speed * chord / atmo.dynamic_viscosity()
aero = asb.Airfoil("sd7037").get_aero_from_neuralfoil(alpha=alpha, Re=Re)
q = 0.5 * atmo.density() * speed**2
CD = aero["CD"] + 0.015 + aero["CL"] ** 2 / (np.pi * 0.9 * span / chord)

opti.subject_to([q * span * chord * aero["CL"] >= 40, span / chord <= 14])
opti.minimize(q * span * chord * CD * speed)  # Power to fly
sol = opti.solve(verbose=False)
print(sol(span), sol(chord), sol(speed))  # sol(x) works on numbers, lists, and whole Airplane objects
```

Any input above, geometry included, can be a variable. Variables have no value until the solve, so in the model, use `np.where`, `np.minimum` and `np.maximum` instead of `if`, `min` and `max`. Make sure something bounds the design (without the span limit above, a bigger wing is always better). If a solve fails, `print(opti.check())` finds mistakes in the model, and `print(opti.explain_infeasibility())` names the constraints that conflict. Otherwise, improve the guesses and log-transform positive quantities.

For a trajectory, make each state a variable with `n_vars=N`, time a `np.linspace(0, t_final, N)` with `t_final` a variable, and check the result with a finer mesh.

## Complete examples

The folder `examples/`, next to this file, has tested scripts. If one answers the question at hand, read it first, then change its inputs:

| Script | Question it answers |
|---|---|
| `size_electric_uav.py` | How do I size a small electric fixed-wing UAV? |
| `motor_propeller_battery.py` | Which motor, propeller and battery does my electric airplane need? |
| `swept_wing_lift_distribution.py` | What are the lift, induced drag and spanwise loading of a swept, tapered wing? |
| `stability_and_static_margin.py` | What are my airplane's stability derivatives, neutral point and static margin? |
| `flying_wing_center_of_gravity.py` | Where should I put the center of gravity of a flying wing? |
| `minimum_time_climb.py` | What is the fastest way to climb to a given altitude? |
| `hand_launched_glider.py` | Which wing area and aspect ratio give a hand-launched glider the lowest sink rate? |
| `glide_into_headwind.py` | How far can a sailplane glide into a headwind, and how fast should it fly? |
