AeroSandbox Changelog
=====================

This log keeps track of any major or breaking changes to AeroSandbox. It is not intended to be a comprehensive log of all changes (for that, see [the commit history](https://github.com/peterdsharpe/AeroSandbox/commits/master)), but attempts to catalog all highlights major changes that practical industry users might care about. For this reason, patch versions might have no changelog entries at all.

#### Guidance for writing code that doesn't break

Note that AeroSandbox development makes a good effort to adhere to [semantic versioning](https://semver.org/), so significant breaking changes will be accompanied by a major version bump (e.g., 3.x.x -> 4.x.x). If a breaking change is extremely minor, it might only be accompanied by a minor version bump (e.g., 4.0.x -> 4.1.x). Every effort will be made to keep breaking changes out of patch version (e.g., 4.0.0 -> 4.0.1), but this is impossible to guarantee, especially since Python is dynamically typed and lets you do whatever you want with it. So, it's recommended that serious industrial users write a test or two and run them after updating AeroSandbox. (If you find a breaking change, please [open an issue on GitHub](https://github.com/peterdsharpe/AeroSandbox/issues)!)

Note that AeroSandbox does not consider reordering keyword arguments or adding new ones to be a breaking change - so use keyword arguments whenever possible! (This is a good practice anyway, since it makes your code more readable.) In other words, replace this:

```python
def my_function(a, b):
    pass


my_function(1, 2)
```

with this:

```python
def my_function(a, b):
    pass


my_function(
    a=1,
    b=2
)
```

Also, for at least one version before a breaking change, AeroSandbox development will make a good effort to provide a deprecation warning for any breaking changes.

# In-progress (develop) version

- **Changes numeric output:** AeroSandbox now needs NeuralFoil 0.4, whose neural networks are new, faster, and more accurate. For 12 airfoils at Reynolds numbers of 1e5 to 6e6 and angles of attack up to 8 degrees, the median change is at most 0.006 in `CL` and 1.4% in `CD`. At Reynolds numbers around 1e5, single points can change much more, where the flow is about to separate. For airfoils with flaps (766 points from XFoil), the RMS error of the lift falls from 0.050 to 0.042, and that of the drag from 12% to 10%.
- **Changes numeric output:** the default `model_size` is one size smaller everywhere, since each size of NeuralFoil 0.4 is more accurate than its predecessor: "xsmall" in `AeroBuildup`, "small" in `LiftingLine` and for the profile drag in `VortexLatticeMethod`, and "medium" in `get_aero_from_neuralfoil()`, `find_airfoils()`, `NonlinearLiftingLine` and `BladeElementMomentum`. The defaults take about as long as before, or less. There are now five sizes, "xsmall" to "xlarge". The old names "xxsmall", "xxlarge" and "xxxlarge" still work, and give "xsmall", "large" and "xlarge", but please change them, as a later version may not know them. Python hides the `DeprecationWarning` about them unless you run it with `-W default`, or in pytest. If you choose a size yourself, note that "large" and "xlarge" are now bigger networks, which take longer. For small aircraft, at Reynolds numbers below about 200,000, "medium" is a better choice in `AeroBuildup` than its default: the lift of an airfoil at a Reynolds number of 50,000 then differs from XFoil by 0.014 instead of 0.05 (RMS).
- `AeroBuildup` takes about half the time of before for many operating points as NumPy arrays, such as 1,000 for a Cessna 152: it no longer evaluates the boundary layer at Mach numbers up to 0.2, where it does not need it.
- The correction for Mach number is still AeroSandbox's own, for all analyses. NeuralFoil 0.4 can also take a Mach number, as XFoil does, but this is not better: for an RAE 2822 airfoil below its critical Mach number, more advanced methods (MSES and XFoil 7) give a constant drag, as AeroSandbox does, while that of XFoil 6 and NeuralFoil rises by 10%.
- **Changed output type:** for scalar inputs, `Airfoil.get_aero_from_neuralfoil()`, `KulfanAirfoil.get_aero_from_neuralfoil()` and `AeroBuildup` now give floats, instead of arrays of length 1. So `float(aero["CL"])`, which NumPy 2.4 made an error for such arrays, works again. Array inputs still give arrays. In existing code:
  - `aero["CL"][0]` still works for now, with a `DeprecationWarning`. It does not work on values that you compute from the results, such as `(aero["CL"] / aero["CD"])[0]`.
  - Where you need an array, such as for `len()`, iteration or `np.concatenate()`, use `np.atleast_1d(aero["CL"])`. For a table, use `pd.DataFrame([aero])` instead of `pd.DataFrame(aero)`.
  - `np.array(aero["F_g"])`, and the same for the other forces and moments, now has shape `(3,)` instead of `(3, 1)`.
  - The components in `aero["wing_aero_components"]` and `aero["fuselage_aero_components"]`, and the results of `get_modes()`, are floats too, but indexing those with `[0]` is an error.
- `LiftingLine.vortex_strengths` now has shape `(n,)`, as in `NonlinearLiftingLine`, instead of `(n, 1)`.
- **New:** `asb.Airplane.from_AVL("my_airplane.avl")` and `asb.Airplane.from_XFLR5("my_airplane.xml")` read airplanes from AVL and XFLR5, and `asb.MassProperties.from_AVL()` and `asb.MassProperties.from_XFLR5()` read their masses. If AeroSandbox cannot represent something in such a file, one warning lists it, with line numbers.
- In the `analysis_specific_options` for `asb.AVL`, the spacings of vortices (such as `spanwise_spacing`) can now also be AVL's own numbers, as floats; for example, `-1.1`.
- Airfoil names are now found in any case, and with or without spaces, hyphens and underscores: `asb.Airfoil("NACA 2412")`, `"SD7037"` and `"Clark Y"` work. An analysis of an airfoil whose name is not known now raises a clear `ValueError`, instead of a `TypeError` about `NoneType`.
- **Bugfix:** `Airfoil` now reads `*.dat` files in the Lednicer format, which lists the upper and the lower surface separately. Many airfoils on the UIUC website come in this format. Before, AeroSandbox read them in the wrong order, without an error, and the aerodynamics were nonsense.
- **Changes numeric output:** in `LiftingLine` and `NonlinearLiftingLine`, the influence of one wing's wake on another wing (e.g., on the tail) now uses a wider vortex core: 1% of the mean length of the bound legs, instead of 1e-8 m. Before, the lift and the neutral point could be badly wrong when a trailing vortex of one wing passed close to a control point of another. Other results for airplanes with several wings change slightly; airplanes with a single wing are not affected. To get the old behavior, pass `vortex_core_radius=1e-8`.
- `NonlinearLiftingLine` and `LiftingLine` now evaluate all wing sections in one call of NeuralFoil. `NonlinearLiftingLine` takes seconds instead of minutes: for a wing with a tail and a fin (42 sections), about 10 seconds instead of 150. It also starts from the solution of `LiftingLine`, so it finds solutions near stall more often. If it finds none, its error now says so, and names alternatives.
- **Changes numeric output:** the results of `asb.AVL` are now in the axes that the other aerodynamics analyses use, so that every key means the same: wind axes for `CL`, `CD`, `CY` and their derivatives, and body axes for `Cl`, `Cm`, `Cn` and theirs. Before, `CD` was in stability axes, `CY` in body axes, and the derivatives of `Cl` and `Cn` in stability axes. For a typical airplane at an angle of attack of 7 degrees, `Cnp` changes by up to 0.07, and `Clr` as much. `F_b` and `F_g` used to be off in sideslip. The derivatives of `CD` (`CDa`, `CDb`, `CDp`, etc.) are new, and `CY_b` has the old `CY`.
- **Changes numeric output:** with rotation rates (`p`, `q`, `r`), `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine` now turn the airplane about `xyz_ref`, instead of about the origin of the geometry axes. If `xyz_ref` is not at the origin, all rate derivatives change: for 40 random airplanes with a tail, `CLq` was off by 9.7 and `Cmq` by 5.4 (medians), and now by 0.02 and 0.04, compared to AVL.
- **Changes numeric output:** in `LiftingLine`, rotation rates now change the angle of attack, the Reynolds number and the Mach number of each section. Before, roll, pitch and yaw had almost no damping: `Clp`, `Cmq` and `Cnr` were at most 4% of AVL's.
- `LiftingLine.run_with_stability_derivatives()` no longer changes the values in your `OperatingPoint` if they are NumPy arrays, such as `alpha=np.array(3.0)`. Before, this also gave wrong derivatives, except for those by `alpha`.
- **Changes numeric output:** `LiftingLine` and `NonlinearLiftingLine` now give swept wings the right lift, by simple sweep theory. Before, a wing with 40 degrees of sweep lost about 20% of its lift. For an aspect ratio of 8 at an angle of attack of 4 degrees, `CL` was 0.214, is now 0.280, and is 0.272 in AVL. The maximum lift falls with the cosine of the sweep angle: for a NACA 2412 airfoil and 45 degrees of sweep, `CL` peaked at 0.65, and now at 1.19. Wings with little sweep barely change at small angles of attack; near stall, `NonlinearLiftingLine` gives up to 5% more lift.
- **Bugfix, changes numeric output:** `LiftingLine` and `NonlinearLiftingLine` now work for wings with a step in chord or a strake, because each wing section feels the sweep averaged over half a chord. Before, a step from 1 m to 0.7 m, drawn over a span of 1 mm, gave a `CL` of 4.54; it is now 0.364, as for a gradual change, and 0.354 in the vortex-lattice method. With more than 60 degrees of sweep, these methods are less accurate.
- **Changes numeric output:** in `LiftingLine` and `NonlinearLiftingLine`, the lift of a swept wing now hardly depends on the mesh, and its lift along the span is closer to that of the vortex-lattice method. Near each wing section, the lifting line is now at right angles to the chord. For a tapered wing with 35 degrees of sweep, `CL` was 0.319 with 4 strips per side and 0.292 with 16; it is now 0.385 and 0.379, and 0.370 in AVL. For a wing with a strake, it was 0.292 and 0.270; it is now 0.380 and 0.377, and 0.358 in AVL. (These methods also give about 7% more lift than AVL without sweep.) Unswept wings do not change.
- **Changes numeric output:** in `LiftingLine` and `NonlinearLiftingLine`, a pitch or yaw rate now changes the lift of a wing section by the angle of attack at 3/4 of its chord, as thin-airfoil theory says, instead of at 1/4. Before, a wing that pitches about its quarter chord got no lift from it: `CLq` of a rectangular wing with an aspect ratio of 8 was 0, is now 5.2, and is 4.8 in the vortex-lattice method.
- **Changes numeric output:** `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine` now include the force on the chordwise legs of the horseshoe vortices, from the bound vortex to the trailing edge, as AVL does. This matters in sideslip and with roll and yaw rates: `Clb` of an unswept wing without dihedral, with an aspect ratio of 8 at an angle of attack of 6 degrees, was 0, and is now -0.047, as in AVL. With 30 degrees of sweep, it was -0.062 in `VortexLatticeMethod`, and is now -0.104. In symmetric flight, lift, drag and pitching moment do not change.
- **Changes numeric output:** `VortexLatticeMethod` now gives the right lift for cambered airfoils with any number of chordwise panels, even one. Before, it lost a share of it, of about 1/`chordwise_resolution`. For a rectangular wing with an aspect ratio of 8 and a NACA 4412 airfoil, at zero angle of attack and with 8 chordwise panels, `CL` was 0.319, and is now 0.357, as in AVL. Wings with symmetric airfoils do not change.
- **Changes numeric output:** `LiftingLine` now solves for the lift of each section with the lift curve of its airfoil, instead of the slope of thin-airfoil theory. So it no longer stalls too early, and agrees with `NonlinearLiftingLine`: the maximum `CL` of a rectangular wing with an SD7037 airfoil was 1.05, and is now 1.28. At small angles of attack, `CL` changes by about 1%. The maximum lift is now as accurate as NeuralFoil's 2D data, which is often too high for thick airfoils: for the four wings with a taper ratio of 2.5 in NACA TN 1270, it is 11 to 29% above the measurements, and was 16% below to 5% above. Past stall, results change a lot: for a rectangular wing with an aspect ratio of 8 and a NACA 2412 airfoil at 20 degrees, `CL` / `CD` was 0.92 / 0.09, and is now 1.52 / 0.20. `LiftingLine` now warns if it does not converge. A single run takes about half as long as before in attached flow, but an optimization with `LiftingLine` takes 2 to 4 times as long.
- `LiftingLine` now also works if the air comes from the side or from behind (at 90 degrees or more of `alpha` or `beta`). At zero airspeed, its forces and moments are now zero; the coefficients stay undefined there. All of these used to be NaN.
- New `get_spanwise_loads(wing)` in `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine`: the loads along the span of a wing. It gives the local lift coefficient, Reynolds number, lift, drag and torque per meter of span, and the shear, bending moment and torque inside the wing, at each strip and at the root. For example, `loads["root_bending_moment"]` sizes a spar. With `include_stall_margin=True`, it shows where the wing stalls first ([#122](https://github.com/peterdsharpe/AeroSandbox/discussions/122), [#125](https://github.com/peterdsharpe/AeroSandbox/discussions/125)).
- New `high_lift_wing()` in `aerosandbox.library.aerodynamics`: the maximum lift of a wing, with or without flaps and slats, and what these add to its lift at zero angle of attack, its drag and its pitching moment. Flaps can be plain, split, slotted, double-slotted or Fowler flaps, and leading edges can have flaps or slats: for example, `high_lift_wing(wing, op_point, devices={"Flap": "slotted"})["CL_max"]`. The methods are those of the USAF Datcom. For wings with older NACA airfoils, choose `Cl_max_method="datcom"`: then, the maximum lift of seven wings without flaps in NACA TN 1270 is 3 to 10% below the measurements, and that of four light airplanes, with flaps up and down, has an RMS error of 13% (at worst, 22% too low). With the default, meant for modern airfoils, the wings are 5 to 25% too high, and the airplanes have an RMS error of 18%. `high_lift_airfoil()` does the same for airfoils. All of this works in optimizations.
- New `Cl_max_airfoil()` in `aerosandbox.library.aerodynamics`: the maximum lift coefficient of an airfoil. For NACA 4-digit, 5-digit and 6-series airfoils, NeuralFoil's maximum lift is too high at high Reynolds numbers, as XFoil's is. The option `method="datcom"` uses charts instead: for 55 of these airfoils at a Reynolds number of 9e6, the RMS error is 4.5% instead of 20%. For modern airfoils, keep the default, NeuralFoil: the charts are up to 30% too low there.
- `LiftingLine` and `NonlinearLiftingLine` now say that they need a single operating point, if you pass longer arrays, instead of raising an error about shapes. Arrays of length 1, such as `alpha=np.array([5.0])`, count as a single one, and the results are then floats.
- `VortexLatticeMethod` now takes arrays of operating points, such as `asb.OperatingPoint(velocity=20, alpha=np.linspace(-5, 10, 50))`, as `AeroBuildup` does. The results are then arrays. This is much faster than a loop, since operating points with the same Mach number share one influence matrix. `run_with_stability_derivatives()` uses it, too, so it is about 5 times faster.
- `VortexLatticeMethod` now models ground effect, with the same arguments as `asb.AVL`: `ground_effect=True, ground_effect_height=-3` puts the ground 3 m below the origin of the airplane's geometry. For fast hydrofoils, `free_surface_height=0.5` puts the water surface 0.5 m above it; use `asb.UniformFluid` for the water. Both agree with AVL within 1% in lift and drag.
- **Changes numeric output:** `VortexLatticeMethod` now includes compressibility, with the Prandtl-Glauert equation, as `asb.AVL` does. Before, its coefficients did not change with the Mach number at all. For an unswept wing with an aspect ratio of 9 and a tail, `CL` rises by 0.1% at Mach 0.05, 3.5% at Mach 0.3, 17% at Mach 0.6 and 42% at Mach 0.8; with 35 degrees of sweep, by 27% at Mach 0.8. All of these agree with AVL within 0.3%. Supersonic speeds now raise an error.
- `VortexLatticeMethod(..., include_profile_drag=True)` adds the profile drag of the wings, from NeuralFoil: that of each strip's airfoil at its own angle of attack. `CD` is then the whole drag of the wings, and the results have `D_profile` and `D_induced`. For four wings in NACA TN 1270, the minimum drag is 15 to 23% below the measurements, and the maximum lift-to-drag ratio 10 to 20% above, because NeuralFoil's 2D drag is lower than NACA's measurements for these thick airfoils.
- **Bugfix, changes numeric output:** `VortexLatticeMethod` gave wild results for cambered wings with a sudden change in chord, such as a step drawn with a transition of 1 cm (e.g., `CL` = -327). The vortices now lie on the flat surface between the leading and trailing edge, as in AVL, and the camber only turns the normal vectors. Wings with symmetric airfoils do not change. Other cambered wings change, too, most of all in induced drag: with NACA 2412 or 4412 airfoils and an aspect ratio of 8, by up to about 0.2% in lift and 1% in drag; with an aspect ratio of 2, by up to 3% and 8%. With strong or aft camber it is more: up to 6% in lift and 23% in drag for a DAE11 airfoil at an aspect ratio of 2, and up to 6% and 10% for an S1223 at an aspect ratio of 8. If the chord or the twist changes within a very short span, such as a chord step of 0.3 m within less than 6 cm, results can still be badly wrong, but you now get a warning: put the two cross-sections at the same place instead, or make the transition longer if the twist changes.
- **Changes numeric output:** control surfaces now change an airfoil's pitching moment, and no longer give far too much drag ([#170](https://github.com/peterdsharpe/AeroSandbox/issues/170)). `get_aero_from_neuralfoil(control_surfaces=...)`, and so `AeroBuildup`, `LiftingLine`, and `NonlinearLiftingLine`, now bend the airfoil's camber line at the hinge; before, a deflection only shifted the angle of attack. For example, 10 degrees of a 30%-chord flap on a NACA 0012 at 2 degrees and a Reynolds number of 1e6 changes the CM by -0.104 (before: -0.004; XFoil: -0.099) and gives a CD of 0.0113 (before: 0.0177; XFoil: 0.0115). Leading-edge control surfaces now work here too; before, they acted as trailing-edge ones. As in `AVL` and `VortexLatticeMethod`, a positive deflection turns the leading edge up. Results without deflection do not change.
- **Changes numeric output:** `Airfoil.add_control_surface()` now also gives the change in pitching moment and drag to an airfoil's polar functions (e.g., from `Airfoil.generate_polars()`). For airfoils without coordinates, these changes are those of a NACA 0012.
- **Changes numeric output:** transonic lift, drag, and moment of airfoils in `get_aero_from_neuralfoil()`, and so in `AeroBuildup`, `LiftingLine`, and `NonlinearLiftingLine`, for most airfoils above about Mach 0.5 (and at high lift from about Mach 0.35). The drag-divergence Mach number now follows from the pressure at the airfoil's crest, instead of from its suction peak, which gave far too much drag and too little lift at angles of attack above about 1.5 degrees. For example, an RAE 2822 at Mach 0.73 and a lift coefficient that was measured as 0.80 (CD = 0.0168) now has a CL of 0.70 and a CD of 0.0115; before, it had 0.35 and 0.069. For the NACA 0012 at Mach 0.5 to 0.8 (38 points of NASA TM-81927), the RMS errors fall from 0.24 to 0.03 (CL), and from 0.032 to 0.008 (CD). The new model is not better everywhere: at lift coefficients above about 0.5, the drag-divergence Mach number of the SC1095 and SC1095-R8 airfoils is now about 0.09 too high (before: 0.01), so check optimized designs that operate there with another tool; and for the RAE 2822 at an angle of attack of 1 degree, drag and moment now agree less well with RANS results just above drag divergence (e.g., CD = 0.0073 at Mach 0.77, where SU2 gives 0.0168, and the old model gave 0.0157). The output `mach_crit` keeps its meaning, but wave drag now begins at a fixed distance below `mach_dd`.
- `get_aero_from_neuralfoil()` now also returns the wave drag alone, as `CD_wave`. (`CD` includes it, as before.)
- **Changes numeric output:** more fixes to airfoil aerodynamics:
  - `get_aero_from_neuralfoil()` now includes the wave drag due to lift at supersonic speeds. For example, a NACA 0012 at Mach 1.5 and 2 degrees gets 0.0049 more drag than at 0 degrees (before: 0.0002; linear theory: 0.0044).
  - `get_aero_from_neuralfoil()` now gives 0.45% more lift and pitching moment at all subsonic speeds, as its compressibility correction was not exactly 1 at Mach 0.
  - `AirfoilInviscid.Cl` is now a coefficient at any airspeed and chord; before, it was right only at an airspeed of 1 m/s and a chord of 1 m. With several airfoils, the chord is that of the first one. The plots of Cp and of the airspeed ratio had the same fault.
  - `AirfoilInviscid` now handles trailing edges as XFoil does. Before, the lift was up to 6% too low for airfoils whose open trailing edge is not perpendicular to its bisector (e.g., many supercritical airfoils), and 2 to 4% too low for cusped trailing edges.
  - The velocity due to a line source whose strength varies along the panel, in `calculate_induced_velocity_line_singularities()`, had a sign error. `AirfoilInviscid` was not affected.
  - `KulfanAirfoil.TE_angle()` was too large for thick trailing edges, and `KulfanAirfoil.LE_radius()` was too small, especially for cambered airfoils (e.g., 0.0019 instead of 0.016 for the NACA 23012).
- The airfoils `naca23021` and `mh112` in the database were broken: the first had lost the end of its upper surface, and the second was a different, truncated airfoil.
- `get_aero_from_neuralfoil()` now also takes lists of operating points, and gives a clear error for empty and 2-dimensional arrays.
- **Bugfix, changes numeric output:** `AeroBuildup.run_with_stability_derivatives()` gave wrong derivatives for arrays of operating points, and changed the arrays that you passed: after a call with `alpha=[0, 3, 6]`, your array was `[0.001, 3.001, 6.001]`, and `Cnb` was up to 80% off. Derivatives at a single operating point do not change.
- **Bugfix, changes numeric output:** `Opti.variable(log_transform=True)` without a `scale` could report success far from the optimum if the variable was large, such as a battery energy in joules: in 5 of 14 solves of an airliner sizing problem, and in one case at the initial guess itself. The default `scale` is now the initial guess, as documented, so that the solver sees the logarithm of the variable as it is. Right optima stay the same, but the path to them changes: with random initial guesses, about half more solves succeed for two aircraft sizing problems that we tried, but fewer for the solar airplane in the book (40 of 66 instead of 48). To get the old behavior, pass `scale=1`.

- **Bugfix:** some mistakes in `Opti` problems and `Dynamics` objects gave wrong results without a message:
  - `opti.subject_to()` dropped constraints that were given as a generator, such as `opti.subject_to(x_i >= 0 for x_i in x)`.
  - `opti.derivative_of()` gave wrong derivatives if `derivative_scale` was an array.
  - `dyn[i]`, `dyn[1:5]`, and `for d in dyn` lost the forces and moments that were applied to `dyn`.
  - The rigid-body classes rounded small negative angles to zero, so finite differences (e.g., for a linear stability analysis) could be off by half.
- **Bugfix:** trajectories now solve from initial guesses of zero with `DynamicsPointMass3DCartesian`, `DynamicsRigidBody2DBody` and `DynamicsRigidBody3DBodyEuler`. Before, derivatives of the speed, track, and angles of attack and sideslip were NaN at rest, and the solver stopped with "Invalid_Number_Detected".
- **Bugfix:** `opti.constrain_derivative()` and `dyn.constrain_derivatives()` accept derivatives and states that are the same at all points, such as a constant thrust that is a single optimization variable.
- **Bugfix:** `sol(x)` crashed Python if `x` contained a NumPy array of strings (or of other things that are not real numbers), even deep inside of an object. It now also converts frozen dataclasses, named tuples, arrays of objects, and objects that refer to each other, and leaves arrays of integers and booleans as they are, instead of making them floats.

- **Bugfix:** constraints and bounds that depend only on parameters and frozen variables are now checked again at each `opti.solve()`, with the values of that solve. Before, they were checked only when you declared them, so a solve or a sweep with other values (or with values from a cache file) silently ignored them. **Such a solve now raises a RuntimeError that names the violated constraints, and `opti.solve_sweep()` counts it as a failed run.** If you do want to ignore them, use `Opti(ignore_violated_parametric_constraints=True)`.
- `opti.variable()` without an initial guess now starts within the `lower_bound` and `upper_bound`, instead of at 0 (or 1) in any case.
- `opti.subject_to()` is much faster for problems with many separate constraints: 1,600 of them now take 1 s to declare, instead of 11 s. One constraint on a vector is still faster than many constraints on its elements.

- **Changes numeric output:** `OperatingPoint.indicated_airspeed()` now accounts for compressibility, as airspeed indicators do. It used to be too high: by 0.5% at Mach 0.2, and by 2% at Mach 0.78 at 35,000 ft (264 knots, not 270). Its derivative at zero speed is now finite, too.
- `opti.explain_infeasibility()` and `opti.solve_multistart()` no longer print the warnings of CasADi about NaN at points that the solver tries, which could bury their answers under thousands of lines.
- **Bugfix:** smaller problems with `Opti`:
  - `opti.solve_sweep()` raises an error if the problem is invalid, instead of returning `None` for each run. With `return_callable=True`, it also works for vectors.
  - `parameter_mapping` accepts what `opti.parameter()` does: lists, and scalars for vector parameters.
  - `save_to_cache_on_solve=True` saves only solutions, and no longer the last point of a failed solve. It works if the problem has unused variables.
  - A `callback` is called only in the solve that you give it to, not in later ones.
  - `opti.find_variable_declaration(index)` counts variables as `opti.x` does, so it finds the right one if the problem has unused variables.
- **Bugfix:** `get_new_instance_with_state()` of `Dynamics` objects and `OperatingPoint` raises an error if a state variable does not exist (e.g., because of a typo), instead of ignoring it.
- **Changes numeric output:** the induced drag of `AeroBuildup` is now 16% lower. It used to include a statistical factor for the viscous drag due to lift, which the profile drag from NeuralFoil already contains. For plain wings, the induced drag is now within 2% to 12% of AVL's, instead of 21% to 35%. `aerosandbox.library.aerodynamics.oswalds_efficiency()` still includes the factor, since it is meant for drag polars with a constant profile drag.
- **Bugfix, changes numeric output:** in `AeroBuildup`, the induced drag now also contributes to the moments. It used to be missing from them, so `Cm` was wrong when the reference point was far above or below the wing: by up to 0.05 at a distance of about 2 chords.
- **Changes numeric output:** `AeroBuildup` now applies its finite-wing correction to all of the lift, not only to the part that comes from the angle of attack. Lift from camber and from flaps, elevators and ailerons used to be too high: for wings with an aspect ratio of 4 to 8, a 5-degree flap gave 19% to 40% more lift than in AVL, and is now within 6% of it. The lift of a NACA 4412 wing with an aspect ratio of 8, at zero angle of attack, falls from 0.47 to 0.38 (AVL: 0.36).
- **Changes numeric output:** wing sweep now has a dihedral effect in `AeroBuildup`: in sideslip, the wing on the windward side makes more lift. `Clb` used to have no contribution from sweep. For a wing with an aspect ratio of 8 and 30 degrees of sweep, at an angle of attack of 4 degrees, it changes from 0 to -0.046 (AVL: -0.069).
- **Bugfix, changes numeric output:** `AeroBuildup` was not left-right symmetric at high Mach numbers in sideslip or with roll or yaw rates: at Mach 0.8 and 6 degrees of sideslip, the drag of a swept wing depended on the side that the wind came from. It used the sweep of the right wing for the left wing.
- **New physics, changes numeric output:** `AeroBuildup` now includes the flow that the wings of an airplane induce on each other, such as the downwash of the wing on the tail. Before, static margins were too high. On 36 random airplanes with a tail, the median absolute difference from AVL falls from 14% to 2% of the chord (`VortexLatticeMethod`: 1.7%), and the largest from 21% to 9%. It is larger for wings that leave a gap at the fuselage, and for tails at low Reynolds numbers, whose airfoils have a nonlinear lift curve. An airplane that you trimmed or balanced with an earlier version will come out with less stability and other tail settings.
- **New physics, changes numeric output:** `AeroBuildup` now treats dihedral correctly, up to V-tails and twin fins. Loads that are equal on both halves of a wing (lift) and loads that are opposite (due to sideslip, roll rate or ailerons) shed different wakes, so each now has its own effective aspect ratio, from the exact flow around a V.
  - The roll due to dihedral (`Clb`) used to be up to 95% too strong, and is now within 13% of AVL's. It agrees within 17% with five wings that NACA measured, with dihedral over the whole span.
  - V-tails had up to 39% too little lift slope and 45% to 90% too much side force. Both are now within 9% of AVL's, up to 60 degrees of dihedral. Behind a wing, a V-tail with 35 degrees of dihedral gives a static margin of 18.3% (AVL: 18.8%; before: 15.7%).
  - Ailerons make less roll. It was 33% to 48% more than in AVL, and is now between 19% less and 10% more.
  - Roll damping (`Clp`) is smaller, by 20% to 50% for wings with many sections and aspect ratios of 12 to 3. For wings with one section from root to tip, two changes compete (see the item on strips below): for taper ratios of 0.5 to 1, `Clp` changes by about -25% at an aspect ratio of 3, 0% at 8, and +7% to +14% at 12. More taper adds up to 14% more.
  - Loads that are opposite now have induced drag, which was missing for a wing that rolls. So do twin fins that are toed or cambered.
  - Winglets and polyhedral wings save less induced drag at the same lift, or cost more. A vertical winglet with a height of 10% of the half span now saves 10% instead of 16% (AVL: 11%), and one of 20% saves 19% instead of 27% (AVL: 19%). At low lift, a winglet can now raise the total drag, where it used to lower it.
  - Wings that fold back over themselves, such as a C-wing or a box wing, are better drawn as separate wings. Drawn as one `Wing`, their induced drag for a given lift is about right (within 16% of AVL's for C-wings), but their lift is 20% to 35% too high.
  - Lift, drag and `Cm` of flat wings in symmetric flight do not change.
- `import aerosandbox` is about 3 times faster: 0.8 s instead of 2.8 s, of which NumPy and CasADi take 0.5 s. Matplotlib, pandas and most of SciPy are now loaded when they are used.
- `Airfoil.get_aero_from_neuralfoil()` now fits Kulfan parameters to an airfoil only once, as long as its coordinates stay the same. This saves about 2 ms per call.
- `AeroBuildup` is about as fast as in 4.2.12 for few operating points, although it now does more. NeuralFoil analyzes all wings and operating points together, and only one side of the airplane in symmetric flight; the stability derivatives share their work. For a Cessna 152 at one operating point, an analysis takes about 0.6 to 0.7 times as long as in 4.2.12, and less than half with stability derivatives. In an optimization with 100 operating points, the functions and their derivatives take 20% to 30% longer; for a single wing, 30% less. Large sweeps with NumPy arrays take longer: with 10,000 points in sideslip, an airplane with wing, tail and fin takes 2 to 3 times as long as in 4.2.12, mostly since each airfoil is now analyzed twice, to find the downwash on the tail.
- If you have a subclass of `AeroBuildup` that overrides `wing_aerodynamics()`: `run()` does not call that method anymore, since it analyzes all wings together. Override `run()` instead, and change its results.
- **Bugfix, changes numeric output:** `LiftingLine` and `NonlinearLiftingLine` treated leading-edge control surfaces (`trailing_edge=False`) as trailing-edge ones.
- **Changes numeric output:** in `AeroBuildup`, each section of a wing now consists of two strips, an inner and an outer one, which see the flow at their own position. The velocities due to roll and yaw rates used to be taken at the center of each section, so that wings with one section from root to tip, as most are drawn, lost 25% to 30% of `Clp` and `Clr`, and a third of `Cnp` (more if the taper ratio is below 0.5). Now, a wing with one airfoil gives the same results for any number of sections (within 5% if its tip is pointed). On 18 random airplanes, the median error against AVL falls from 0.030 to 0.005 for `Cnp`, and from 0.024 to 0.005 for `Clr`. Without rates, wings with one airfoil and a constant chord do not change. Tapered ones in one section change a little, as if they had many sections before: for a NACA 2412 at an angle of attack of 3 degrees and aspect ratios of 3 to 12, `Cm` changes by -0.002 at a taper ratio of 0.5, -0.006 at 0.3 and -0.012 at 0.1; `CL` by up to -0.2%, -0.5% and -1.3%; and `CD` by up to -0.5%, -1% and -2.5%. If the airfoils at the two ends of a tapered section differ, the one at the wider end now counts for a little less than before.
- **Changes numeric output:** the induced drag of airplanes with several wings now comes from the lift of each wing, and from the influence of the wings on each other in the Trefftz plane. Before, `AeroBuildup` used the total lift and the largest span only. This makes a biplane better (a gap of half the span: 40% less induced drag), and a tail with much lift or down-force worse (in our checks, up to 54% more). Both agree with AVL within 14%. Airplanes with a single wing are not affected.
- `AeroBuildup` now returns the wave drag (`D_wave`, which was a hidden part of `D_profile`), and the lowest confidence that NeuralFoil has in any airfoil of the airplane (`analysis_confidence`). `get_aero_from_neuralfoil()` returns the wave drag as `CD_wave`.
- **New physics, changes numeric output:** in `AeroBuildup`, a fuselage now acts as an end plate for a fin (or any other wing with `symmetric=False`) whose first cross-section lies on its surface. Such a fin makes about 50% more side force.
- **New physics, changes numeric output:** the moments on fuselages in `AeroBuildup` now account for flow separation on the tail and for the finite length of the fuselage. Before, fuselages destabilized an airplane too much, by about 50% in a comparison with a measured body. Fuselages now also have some more lift and side force. The fuselages in `LiftingLine` change in the same way, since it uses the same model. Together with the end-plate effect, this makes airplanes with a fin much more stable in yaw: `Cnb` of the Boeing 747 changes from -0.03 to 0.06 (measured: 0.15). On the four airplanes that we checked, it is still 45% to 77% too low. The new fuselage model makes `Cma` of the 747 worse (-1.80 instead of -1.48; measured: -1.26), and that of the Lockheed JetStar better (-0.87 instead of -0.57; measured: -0.80).
- **Bugfix:** `AeroBuildup` works for wings with a pointed tip (a chord of 0), where it used to return NaN.
- **Bugfix:** at zero airspeed, such as at the start of a takeoff, `AeroBuildup` returns forces and moments of zero, instead of NaN. (The coefficients, such as `CL`, are undefined there.)
- **Bugfix:** the gradients of `AeroBuildup` in an optimization are no longer NaN if the flow is exactly normal to a wing, such as the fin at a sideslip angle of 90 degrees.

- **Changes numeric output:** `get_modes()` now returns the exact eigenvalues of the linearized equations of motion, instead of textbook approximations that were often off by a factor of 1.5 to 2 (and more for the short period of light aircraft, whose lift damping was left out). It agrees within 1% with published data for the Boeing 747 and the Navion, and with AVL where the mass of the surrounding air is negligible. (AVL includes that mass: for a glider of 0.84 kg, its roll subsidence is 14% slower.) The call and the returned keys are the same. The modes are more accurate if `aero` has all derivatives (as from `run_with_stability_derivatives()`), but the previously required ones are still enough. It is now also available as `asb.get_modes()`.
- Added `asb.get_linearized_dynamics()`, which gives the system matrices of the longitudinal and lateral dynamics, e.g. for control design.
- Added `asb.Trim`, which finds the angle of attack, control deflections, and thrust for steady flight: level, climbing, gliding, or turning. It takes arrays of speeds, and runs with `AeroBuildup` (the default), `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine` and `AVL`. With all but the last two, it can be part of a larger optimization problem (with `opti=`). It also gives the static margin (except with `AeroelasticAnalysis`, which has no derivatives).
- New collocation method for trajectories, `method="hermite_simpson"`, in `Opti.constrain_derivative()`, `Opti.derivative_of()`, `dyn.constrain_derivatives()`, and `np.integrate_discrete_intervals()`. It is fourth-order accurate, so smooth trajectories need far fewer points: on a standard test problem with 161 points, its error in the objective is 1,600 times smaller than that of the default trapezoidal method. It needs an odd number of points.

- New `dyn.simulate(time, add_forces, controls)`, for all `Dynamics` classes: flies the controls of a trajectory through an accurate ODE solver, so that you can check whether an optimized trajectory really obeys the equations of motion ([#139](https://github.com/peterdsharpe/AeroSandbox/discussions/139)).

- New `sol.sensitivity(parameter)`: how much the optimum changes with a parameter (or a frozen variable), without solving again ([#126](https://github.com/peterdsharpe/AeroSandbox/discussions/126)). `print(sol.sensitivity_report())` shows a table of these for all parameters, and the constraints that drive the design. `Opti.parameter()` accepts a `name` for this table; by default, it shows the name of the Python variable.

- New `print(opti.check())`: looks for mistakes in a model without solving it, and names the lines of code. It finds NaN and infinite values and derivatives, variables without any effect, and sets of equations with more equations than variables (as in [#154](https://github.com/peterdsharpe/AeroSandbox/issues/154)). When `opti.solve()` fails, its error now points to this.

- New `opti.solve_multistart()`: solves from several initial guesses, and returns the distinct local optima, with the best one first.

- New `print(opti.explain_infeasibility())`: for a problem that the solver finds infeasible, this names the constraints that conflict with each other, and a small change that would resolve it.

- `opti.set_initial_from_sol(sol, initialize_duals=True)` now makes the next solves start from the dual variables of `sol`, too. The solver used to ignore them. This saves iterations if the new solution is close to `sol`, but the solve can fail if it is not, so the default is now `initialize_duals=False`, which does what all calls did before.

- `np.integrate_discrete_intervals()` now supports `method_endpoints="periodic"`, which was documented, but raised an error.
- **Changes numeric output:** `np.interp` with CasADi types now matches NumPy: outside the table it holds the first and last values, as documented. It used to extrapolate, so an optimizer could find values that the table does not have. With `period=`, the last data point now connects to the first one. A vector of symbolic `x`, and an `np.float64` `x` with a symbolic `fp`, no longer raise errors.
- **Changes numeric output:** more functions in `aerosandbox.numpy` now give the same results for CasADi types (such as optimization variables) as for NumPy arrays:
  - `np.array([a, b])` makes each CasADi vector a row, so that `np.sum([a, b], axis=0)` and similar calls work. It used to join the vectors end to end; use `np.concatenate` for that.
  - `np.dot` and `np.linalg.inner` with a matrix give the matrix product, instead of one number.
  - `np.diff` of a matrix works along the last axis, instead of the first one, and accepts `axis`.
  - `np.remainder` has the sign of the divisor, like `np.mod`. (The operator `%` belongs to CasADi, and still doesn't.)
  - `np.all` and `np.any` work for numbers other than 0 and 1.
  - `np.interpn` and `InterpolatedModel` with `method="linear"` and `fill_value=None` extrapolate, as documented, instead of holding the value at the edge.
  - `np.roll`, `np.linalg.norm`, and others with `axis=-1` treat a CasADi vector as 1D.
  - `np.linspace` and `np.logspace` between vectors give one row for each step.
  - `np.clip`, `np.maximum`, and `np.minimum` keep a NaN, instead of hiding it.
  - `np.where`, `np.maximum`, `np.minimum`, `np.clip`, `np.mod`, and `np.softmax` of a CasADi matrix and a 1D NumPy array read the array as a row. Operators like `+` and functions like `np.arctan2` belong to CasADi, and still read it as a column; reshape the array to `(1, -1)` to be sure.
- **Changes numeric output:** `np.softmax_scalefree` and `np.softmin_scalefree` of arrays set the softness for each element by itself, not by the size of the whole array. Results for scalars are the same.
- `np.integrate.solve_ivp` with a CasADi expression now asks for `y_variables` if there is more than one state. It used to guess their order, often wrongly.
- `np.integrate_discrete_intervals(method="cubic")` works for two points, where it returned an empty array. `np.integrate_discrete_squared_curvature` raises an error for fewer than three points, instead of returning an empty array.
- For NumPy inputs, functions in `aerosandbox.numpy` now accept all arguments that NumPy accepts, like `np.sum(x, keepdims=True)`, `np.any(x, axis=1)`, and `np.linspace(0, 1, 10, endpoint=False)`. On the other hand, `np.hypot` and `np.remainder` are no longer ufuncs, so they have no `.reduce()`.
- These no longer fail for CasADi types: `np.add`, `np.multiply`, and `np.hypot` with a 1D NumPy array; `np.prod` in an optimization where an element is 0; `np.linalg.det` in an optimization; `np.gradient` of a matrix; `np.geomspace`; `np.outer`; `np.trapezoid`; `np.cosspace` and `np.sinspace` between vectors; `axis=-1` in many functions; and `solve_ivp` with a free final time.
- New for CasADi types: `np.cumsum`, and `np.cumulative_trapezoid`, for example to get the shear and the bending moment along a wing from its lift distribution.
- `InterpolatedModel` and `np.interpn` with `method="bspline"` are much faster: the spline of a table is fitted only once, and by SciPy. For example, `library.winds.wind_speed_world_95` took about 10 seconds per call, and now takes milliseconds. Results are the same to within round-off, except for tables with three or more very unevenly spaced axes, where CasADi's spline could miss the data points.
- Drawings (`draw()`, `draw_three_view()`, `draw_wireframe()`) and CAD exports (STEP files) now show the deflections of control surfaces. Leading-edge devices are still shown undeflected. The meshes from `Wing.mesh_body()` and `Wing.mesh_thin_surface()`, which analyses use, stay undeflected, and results do not change.
- **Changes numeric output:** `Fuselage.area_wetted()` now includes the slope of the skin and flat ends. It is 0.9% higher for an airliner (424.1 to 427.7 m² for a length of 40 m), which raises the drag of its fuselage in `AeroBuildup` by 0.8%. It is about 4% higher for a pod with a length of 3 diameters, and up to about 30% higher for blunt bodies, such as a sphere, or for modeled flat ends. The Raymer and Torenbeek fuselage weights rise with it.
- **Changes numeric output:** `Fuselage.volume()` is now exact when width and height change by different ratios (before, it was up to 21% too low, e.g., for a tail that ends in a vertical edge). It is unchanged for round fuselages. Volume and wetted area are now also right for tilted fuselages, e.g., a vertical pod.
- **Changes numeric output:** The reference span `b_ref` (and `include_centerline_distance`) of a wing that is not symmetric no longer includes the distance to the centerline. A wing given from tip to tip without a cross-section at its center had a reference span that was 1.5 times too large.
- **Changes numeric output:** `Wing.span()` and `Wing.area()` in projection ("x", "y", "z", "xy", "xz") are now always positive. Before, they were negative for a wing given towards -y, and the two sides of a V-shaped wing canceled.
- **Bugfix:** `FuselageXSec` and `Propulsor` have the right size in every direction. Before, tilted ones shrank, and a lift rotor that points straight up had no size at all and crashed some drawings.
- **Bugfix:** `Airplane.draw()` and `Airplane.draw_wireframe()` now show propulsors with a length (as cylinders), all backends show propulsors, and the limits of the axes include them. Airplanes with only propulsors can now be drawn. With the Matplotlib backend, `draw()` now uses the `color` of each component, and returns the axis. `draw_three_view()` accepts `axs` with more than 2 rows or columns.
- **Bugfix:** Wings may start at a pointed tip (a chord of 0), and may have a step in chord (two cross-sections at the same place). Before, the first raised a ZeroDivisionError, and the second gave NaN for areas and forces. A wing whose cross-sections all have the same y and z now raises a clear error, instead of giving NaN.
- `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine` name the wing if it has no cross-sections, instead of raising an unclear error.
- **Bugfix:** All faces of `Wing.mesh_body()` now point outward. Before, the tip, the trailing edge, and the mirrored half were inside out.
- **Bugfix:** `Airplane.export_cadquery_geometry()` (STEP files) now gives a valid, closed solid for every wing, also with pointed tips. Before, wings were open shells, and pointed tips raised an error. (A wing with a step, in chord or at the end of a deflected control surface, becomes several solids that touch.) Wings with a sharp bend, such as a winglet, now have their full thickness at the bend, and fuselages with tilted cross-sections their right shape. Propulsors are now included, as disks or cylinders; before, they were left out.
- **Bugfix:** `Airplane.export_XFLR5_xml()` now gives XFLR5 the right shape of wings with dihedral, winglets, twist, or a gap at the center. Before, dihedral made wings smaller, and vertical winglets vanished (an area of 4.00 instead of 5.74 m² in an example). The exported root twist of wings with dihedral also changes: XFLR5 twists the root about the y-axis, whatever the dihedral, so it now gets as much more twist as the first panel needs for the same incidence. For a V-tail with 37° of dihedral and a twist of -4°, that is -5.0°; at 5° of dihedral, the change is 0.4%. If this turns the root chord sideways by more than 1°, there is a warning. A mirrored pair of fins is now a double fin, instead of one fin that extends to both sides of its root.
- **Bugfix:** `Airplane.aerodynamic_center()` no longer ignores its `chord_fraction`.
- **Bugfix:** AVL now finds the airfoil and fuselage files of an airplane in every `working_directory`, and after `Airplane.export_AVL()` into another folder. Before, with a relative or very long path, AVL silently used flat airfoils and no fuselages (e.g., a CL of 0.23 instead of 0.52). The `.avl` file now refers to these files by their bare names, so start AVL in the folder of the `.avl` file. `asb.AVL` raises an error if AVL could not open one of the files.
- **Bugfix:** `asb.AVL` can now read AVL's results for an airplane with a long, non-ASCII name. Before, it raised a UnicodeDecodeError if AVL cut off the name within a character.
- **Bugfix:** AVL now reads all numbers of `MassProperties.export_AVL_mass_file()`. Before, it read `Iyz` as 0, as the line was too long.
- **Bugfix:** `AirfoilInviscid` no longer modifies the airfoil that it is given (after which that airfoil, and airplanes that used it, could not be saved).
- **Bugfix:** `Airfoil.generate_polars()` accepts lists for `alphas` and `Res`.
- **Bugfix:** `aerosandbox.tools.python.importing.lazy_import()` returns a module that is already loaded, instead of putting a second copy in its place.
- **Bugfix:** `asb.MSES` uses `mset_alpha`, the angle of attack for its first mesh. It used to ignore it. By default, this is still the first angle of attack that you run.
- The nosecone shapes can now be imported from their package: `from aerosandbox.geometry.nosecone_shapes import karman`.
- Removed two modules that did nothing: `aerodynamics.aero_2D.IBL2`, an empty class, and `aerodynamics.aero_2D.airfoil_optimizer`, a script that no longer ran. To optimize an airfoil, see the tutorial "NeuralFoil Optimization".
- **Bugfix:** Solved `NonlinearLiftingLine` and `AirfoilInviscid` analyses can now be saved with `.save()`.
- **Bugfix:** Saving an object no longer makes it unequal to its earlier copies, objects whose `analysis_specific_options` contain arrays can now be equal, and `asb.load()` can load files without metadata.
- **Bugfix:** `Wing.translate()` and `WingXSec.translate()` now copy the control surfaces. Before, deflecting the control surfaces of the translated wing also deflected those of the original. If you keep your own reference to a `ControlSurface` and set its `deflection` later, this no longer affects translated wings; use `Wing.set_control_surface_deflections()` or `Airplane.with_control_deflections()`.
- **Bugfix:** `Fuselage.subdivide_sections()` now keeps the normal vectors of tilted cross-sections. It and `Wing.subdivide_sections()` also keep the color.
- **Bugfix:** `MassProperties.is_physically_possible()` now allows for round-off. Before, it was False for most rods and many flat plates.
- **Bugfix:** `MassProperties.generate_possible_set_of_point_masses()`, which the XFLR5 export uses, now has a closed form that works for every real body. Before, its optimization sometimes failed. Its result is a different, but equivalent, set of masses.
- **Bugfix:** Iterating over a scalar `MassProperties` object now ends.
- New: the load factors that size a wing. `aerosandbox.library.regulations.far_part_23.flight_envelope()` gives the flight envelope (V-n diagram) from maneuvers, gusts and stall, with the highest and lowest load factor, which you can also constrain in an optimization. `plot_flight_envelope()` draws it. `gust_load_factors()` gives the load factors in a gust (Pratt's formula), and `design_gust_velocity()` the gust that Part 23 prescribes. For transports, `far_part_25.limit_load_factors()` gives the maneuvering load factors.
- New: `aerosandbox.library.aerodynamics.unsteady.airplane_response_to_gust()` gives the load factor of a rigid airplane over time, as it heaves in a one-minus-cosine gust of any length.
- **Security:** `asb.load()` no longer runs code from a file ([#199](https://github.com/peterdsharpe/AeroSandbox/issues/199)). `.save()` now writes `.asb` files that contain only data, as text (JSON) that you can read and compare. In AeroSandbox 4.2 and earlier, a `.asb` file from someone else could run any code on your computer when you loaded it. In existing code:
  - Files from AeroSandbox 4.2 and earlier need `asb.load(filename, allow_pickle=True)`; without it, you get an error. Only do this for files that you made yourself, or got from someone you trust. To convert a file, save the loaded object again.
  - `.save()` raises an error that names the attribute if an object contains something that is not data: a function (e.g., in a `FittedModel`, or in an `Airfoil` after `generate_polars()`), an object of your own subclass, or an `AVL`, `MSES` or `XFoil` analysis. `.save(allow_pickle=True)` saves these in the old way.
  - AeroSandbox 4.2 and earlier cannot read the new files.
  - The forces on single wings and fuselages, in the results of `AeroBuildup` and `LiftingLine`, and `PerfectGas` are now AeroSandbox objects, so that they can be saved too. `==` compares them by value, also if they contain arrays.
- **Changes numeric output:** `UnstructuredInterpolatedModel` now gives all axes the same spread before it resamples the data, so its accuracy no longer depends on the units. With Mach number and Reynolds number as axes, the result was useless; now the error is about 0.1%. Other models change a little. Of nine test functions, eight became more accurate or stayed the same, and one, x + y²/10, less (typical error 0.02% of the spread of the data, instead of 0.01%). In the polars of `Airfoil.generate_polars()`, lift changes by less than 1% and drag by about 1% at 4 degrees, and the error at points left out of the fit falls by 10 to 50%.
- **Bugfix:** `UnstructuredInterpolatedModel` mixed up its axes if `x_data_resample` listed them in another order than `x_data`.
- **Bugfix:** `InterpolatedModel` takes an optimization variable for one input together with an array for another, and can be pickled and copied.
- **Bugfix:** `FittedModel(put_residuals_in_logspace=True)` raises an error if the fitted model is not positive, as documented. It used to return your parameter guesses as if the fit had converged. `residual_norm_type="Linf"` now finds the optimum for large datasets, too (it missed it by 6% with 10,000 points). `x_data` can be a pandas `Series`, and NaNs in the data get a clear error.
- `black_box()` now takes vectors as inputs (`n_in=[5, 1]` is for a vector of 5 numbers and a scalar), gives `n_out` outputs as a vector, and uses your own derivatives if you pass them with the new `jacobian` argument, such as those from a CFD code with an adjoint solver ([#145](https://github.com/peterdsharpe/AeroSandbox/issues/145)). On a standard test problem with 7 variables and 5 outputs, the optimizer then calls the function 65 times and `jacobian` 283 times, instead of the function 78,000 times. The function now gets its scalar inputs as floats, instead of as CasADi `DM` matrices, so remove any `x.full()` or `x[0]` from it.
- **Bugfix:** `black_box()` works if you don't keep a reference to the wrapped function, for example if you wrap it inside of your own model function. `fd_method="smoothed"` works, too, now under CasADi's name "smoothing". The docs now say that "forward" and "backward" need `opti.solve(options={"ipopt.hessian_approximation": "limited-memory"})`.
- `TubeSparBendingStructure` takes optimization variables for its load and its length. This used to raise an error, although the docs allowed it, so the spar could not be part of a sizing problem where the mass of the airplane is unknown.
- `TubeSparBendingStructure(bending_point_forces={1.5: -200})` adds point loads, such as rotor booms, engines and batteries (location [m]: force [N]). Both can be optimization variables.
- `TubeSparBendingStructure` finds an optimum much more often if the diameter is an optimization variable, above all for spars under 1 m, or if you leave both diameter and wall thickness free (also set a minimum diameter, see the docs). It also solves loads whose net force is zero. In the docstring example, the stress limit now also covers downward loads: `stress_axial <= 500e6` alone does nothing for them, so check your own code for that.
- **Changes numeric output:** `plate_buckling_critical_load(side_boundary_condition_type="free-free")` now is for a plate with both sides free, which buckles as a wide column, and depends on `length`. It used to give the load for one pinned and one free side, which was too high, by a factor of 12 for a plate of 1 m x 0.2 m. For that case, use the new option "pin-free".
- **Changes numeric output:** the default `Atmosphere` is closer to the International Standard Atmosphere where airplanes cruise. Its temperature was up to 3.2 K too high at 11 km, and 2 K too low at 8 km; now it is within 0.2 K below 18 km, except for up to 1 K between 10.5 and 11.5 km. The density error falls from 1.4% to 0.5%, and its average up to 20 km from 0.3% to 0.05%. Its second derivatives are still continuous.
- **Changes numeric output:** `Atmosphere.density_altitude()` is right above 11 km, too: on a standard day it gave 15,591 m at 15,000 m. `method="exact"` now works, and gives the same.
- `Atmosphere` warns about altitudes above 80 km or below -5 km, where its results are extrapolated. Optimization variables give no warning.
- **Bugfix:** the default `Atmosphere` takes 2D arrays of altitudes, as `method="isa"` does.
- **Changes numeric output:** the default specific heats of `PerfectGas` now agree with its gas constant: 1004.685 and 717.632 J/(kg K), instead of 1006 and 717. Speeds of sound change by 0.1%, work and heat by up to 0.7%.
- **Bugfix:** `patch_nans()`, for carpet plots, no longer fills gaps at the right edge with values from the left edge.
- **Bugfix:** `show_plot()` puts the automatic legend on the axes that have labels, if the last axes have none. `contour(X, Y, Z, levels)` works, as documented, and `plot_smooth()` works with 2 or 3 points.
- **Bugfix:** `spy()` no longer changes the matrix that you give it.
- **Bugfix:** drawings with Plotly no longer switch all later Plotly figures to open in a browser tab, such as those in a Jupyter notebook. If you want that, set `plotly.io.renderers.default = "browser"`.
- **Bugfix:** `eng_string(999.6, unit="N")` gives "1 kN" instead of "1e+03 N", and infinity no longer raises an error.
- **Bugfix:** `codegen()` reproduces NumPy scalars, NaN, infinity, `float32` arrays, and long arrays, all with full precision. `np.int64(3)` used to become 0.
- **Bugfix:** `read_webplotdigitizer_csv()` accepts blank lines, such as at the end of the file.
- **Changes numeric output:** `slug`, `lbf`, `psi`, `psf` and `horsepower` in `aerosandbox.tools.units` have their exact values. They were off by a factor of 2e-7.
- Added propeller analysis. `asb.Propeller` describes a propeller by its blade's cross-sections (`asb.PropellerXSec`: radius, chord, twist, airfoil), or by its size with `asb.Propeller.from_diameter_and_pitch()`. It is a `Propulsor`, so it can be part of an `Airplane`. `asb.BladeElementMomentum` gives its thrust, torque, power, efficiency, and the loads along the blade, from hover to windmilling, for arrays of airspeed and rpm, or as part of an optimization problem.
- Added `motor_propeller_battery_performance()` to `aerosandbox.library.propulsion_electric`. For a given throttle, or a wanted thrust, it finds the rpm at which a motor and its propeller match, with the current, the voltage, the power from the battery, and the efficiency of each part.
- **Changes numeric output:** `electric_propeller_propulsion_analysis` applied `gearbox_ratio` the wrong way around. As documented, a ratio of 5 now means that the motor turns 5 times faster than the propeller.
- **Changes numeric output:** `thrust_turbofan` returned a thrust that was 168 times too high (a unit error in the regression behind it).
- **Changes numeric output:** Torenbeek's `mass_propeller` now takes the square root of the number of blades inside the power law, as the source does. Propellers get lighter: by 35% with 2 blades, and by 57% with 4.
- `propeller_shaft_power_from_thrust` and `electric_propeller_propulsion_analysis` now work at zero airspeed (hover and static thrust), where they raised an error or returned NaN.
- **Changes numeric output:** `solar_flux` no longer creates energy when the sun is low. Scattered light now follows the light that the atmosphere above the panel really loses, so that a horizontal panel never gets more than arrives from space. On a horizontal panel at 18 km, this lowers the energy per day by 12% at 40° N in winter and by 3% in summer; at sea level, by 11% in winter, and hardly in summer. With a high sun, there is slightly more scattered light than before: at sea level, the total rises by up to 4%.
- **Changes numeric output:** `airmass` and `solar_flux` now account for the lower horizon at altitude: at 18 km, a panel that tracks the sun keeps direct light until the sun is 4.3° below the horizontal.
- **Changes numeric output:** `sears_haack_drag` now returns the drag area, as documented; it returned a drag coefficient based on frontal area.
- **Changes numeric output:** the added-mass lift in the unsteady library (`added_mass_due_to_pitching`, `pitching_through_transverse_gust`, `TransverseGustPitchControl`) is now that of Theodorsen's theory; it was half of that.
- **Changes numeric output:** `TransverseGustPitchControl` now gives correct lift histories for uneven time steps. (On even time steps, only the added mass changes.) The Duhamel integrals of the unsteady library no longer miss gusts that are short in comparison to the time before them, and accept integer arrays; `calculate_reduced_time` accepts NumPy scalars.
- **Changes numeric output:** `calculate_lift_due_to_pitching_profile` had a mistyped coefficient. Its lift coefficient changes by less than 0.02%.
- **Changes numeric output:** in `Cd_cylinder`, and so in the crossflow drag of fuselages in `AeroBuildup`, the drag crisis now fades out between Mach 0.4 and 0.8. At supersonic crossflow and Reynolds numbers above 300,000, the drag was about 4 times too low.
- **Changes numeric output:** `oswalds_efficiency(method="kroo")` has a new input `CD0` (default: 0.02) in place of a friction coefficient of 0.004. With the default, the efficiency of a jet transport is about 0.13 lower. The default method does not change.
- **Changes numeric output:** `Cf_flat_plate` is now more accurate at high Reynolds numbers: by default, the friction drops by 2% at Re = 1e6, by 6% at 1e8, and by 12% at 1e9. The method `"hybrid-sharpe-nonconvex"` changes too: by -8% at Re = 5e5, and -19% at 1e9.
- **Changes numeric output:** Raymer's cargo/transport `mass_wing`, `mass_flight_controls` and `mass_hydraulics` no longer return 0 kg for airplanes without `ControlSurface` objects: they then assume a typical control surface area and number of functions. `mass_wing` also has a new input `control_surface_area`.
- **Changes numeric output:** in Raymer's general aviation weights, fixed landing gear now saves 1.4% of the takeoff mass in comparison to retractable gear, as in the source, instead of 0.7%. Also, `mass_vstab` changes by about 1%, because of a mistyped exponent.
- **Changes numeric output:** Raymer's cargo/transport `mass_nacelles` now uses the sides, top and bottom of the nacelle as its wetted area, instead of the sides and the end faces. (737-class nacelles get 7% heavier.)
- New optional inputs for the weight models; the defaults keep the earlier results: `thickness_to_chord` for Raymer's wings and tails, `gear_load_factor` for his landing gears, `design_mass_TOGW` and `K_h` for the general aviation `mass_hydraulics` (which returns almost nothing without them), and `k_e` for Torenbeek's `mass_wing`.
- **Changes numeric output:** Raymer's cargo/transport `mass_hstab` now takes a horizontal tail without `ControlSurface` objects for a conventional one, not for an all-moving one, so it gets 12.5% lighter. For an all-moving tail, add a `ControlSurface` with `hinge_point=0`, which gives the old mass back. Tails that already have one get 6.7% lighter, since their whole area no longer counts as an elevator, too.
- Raymer's general aviation `mass_hydraulics` warns if you leave out `design_mass_TOGW`, since the result is then almost nothing.
- `mass_motor_electric` has a new method `"ndarc"`, which sizes a motor by its torque, after NASA's NDARC. Use it if the speed of the motor is a design choice: the default method only looks at the power, and so makes slow, large motors many times too light. The methods `"hobbyking"` and `"burton"` now warn if you give them a `kv_rpm_volt` or a `voltage`, which they ignore.
- New function `motor_electric_constants`, which estimates the resistance and the no-load current of a motor from its kv and its maximum torque, for use with `motor_electric_performance`.
- `field_length_analysis_torenbeek` now accepts arrays of designs of which some cannot climb: their results are NaN. It raises an error only if none can climb. This function and `field_length_analysis` also accept arrays of `n_engines`.
- `wind_speed_world_95` now raises an error if all altitudes are below 9,126 m, where its data start. It returned NaN there without a warning. In arrays that also have higher altitudes, the low ones still give NaN.
- **New:** thrust or power, and fuel flow, of engines in flight, from their rating at sea level, over speed, altitude and throttle: `turbofan_performance()` in `aerosandbox.library.propulsion_turbofan`, `turboshaft_performance()` (also for turboprops) in `aerosandbox.library.power_turboshaft`, and `piston_engine_performance()` in `aerosandbox.library.power_gas`. They work in optimizations. Compared with the published cruise ratings of 118 turbofans, the thrust is 3% too high on average, with a standard deviation of 14%; the fuel consumption is 1% too high, with a standard deviation of 6%.
- **New:** `jet_transport_direct_operating_cost_analysis()` in `aerosandbox.library.costs`: the cost of one flight of an airliner, for crew, fuel, maintenance, fees and ownership, with NASA's method of 1995.
- **New:** `asb.Mission` flies an airplane through climbs, cruises, descents, and loiters, and gives the fuel or battery energy, time, distance, and mass, for the whole flight, per segment, and over time. You bring the drag and the engine as functions: any analysis, a fitted polar, or a constant lift-to-drag ratio. It answers "how much fuel does this range need?" (`mission.run(mass_final=..., distance=...)`) as well as "how far does it go?", and `mission.payload_range()` gives the payload-range diagram, with reserves. All of it also works inside an `Opti` problem. The integration matches Breguet's range equation to rounding, so the accuracy is that of your drag and engine. With a published model of the Boeing 737-800, and reserves read off Boeing's payload-range diagram, the range is within 5% of that diagram.
- New: `mass_properties()` of wings, fuselages, and airplanes computes the mass, center of gravity, and inertia from their shape: `wing.mass_properties(density=30, areal_density=0.1, linear_density=0.05)` is a foam core [kg/m³], with a skin [kg/m²] and a spar along the quarter chord [kg/m]. The result is an `asb.MassProperties`, so you can add other parts with `+`, and optimize with it.
- New: `aerosandbox.library.mass_structural` has tables of typical densities, with their sources: `material_densities` (foams, balsa, laminates, printed plastics) and `material_areal_densities` (covering films).
- If you misspell an argument of a geometry class, `OperatingPoint`, `Atmosphere`, or most analyses, such as in `asb.Airplane(S_ref=1)`, the error now names the arguments that the class takes. `Wing` and `Airfoil` now raise this error, too. They used to ignore unknown arguments, so such code ran without doing what it says.
- You may see warnings that Python used to hide, about parts of AeroSandbox that will be removed, such as `Airplane.export_XFLR()` (now `export_XFLR5_xml()`), `peak_sun_hours_per_day_on_horizontal()`, and old arguments of `Airfoil()` and `get_kulfan_coordinates()`. This code still works.
- Drawings and CAD exports that need a package that is not installed now tell you to run `pip install "aerosandbox[full]"`.
- New `asb.find_airfoils(CL=[0.9, 0.3], Re=[100e3, 200e3])`: a table of the airfoils in the database that have the least drag at the lift coefficients and Reynolds numbers that you want, within limits on the thickness, the moment coefficient, and NeuralFoil's confidence. `asb.airfoil_names()` lists all 2,174 airfoils.
- New `asb.UniformFluid`: any fluid, given by its density, viscosity, speed of sound and pressure, for use wherever an `Atmosphere` is. With it, you can analyze hydrofoils in water, airplanes on Mars, and models in a wind tunnel. Its docs show how to check for cavitation.
- **Bugfix, changes numeric output:** `Fuselage.length()`, `Fuselage.area_projected()` and `Fuselage.x_centroid_projected()` now work for fuselages in any direction. Before, they counted only the extent in `x`, so a vertical pod had a length of 0, and `AeroBuildup` gave it a drag of NaN. (`AeroBuildup` still gives a vertical pod some lift in level flow, where it should have none, so only use its drag.) For a fuselage whose tail is higher than its nose, the length is now the distance between their centers. In a nacelle that is drawn with its inner duct, the projected area of the duct now counts twice (before, it was subtracted; neither is right).
- **Bugfix, changes numeric output:** `induced_drag_ratio_from_ground_effect()` had a wrong factor of 2 in its formula, and so gave much too little ground effect: at a height of 0.25 spans, the induced drag is now 77% of that in free air, instead of 91% (`VortexLatticeMethod`: 75%).
- **Bugfix, changes numeric output:** `Wing.get_control_surface_names()` lists each name once. Before, a flap that spans two sections counted twice, so that `mass_flight_controls()` and `mass_hydraulics()` of the Raymer cargo/transport weights were too high.
- **Bugfix, changes numeric output:** `Wing.subdivide_sections()` now keeps the shape of sections that have both taper and twist: their trailing edge stays straight. Before, it interpolated the twist angle, which twisted the outer part of the section too little or too much. `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine` subdivide wings with it, so their results change for such sections: for a taper ratio of 0.47 and 3 degrees of washout, `CL` rises by about 0.03; for a taper ratio of 0.2 and 10 degrees of washout, by about 0.2 below stall (e.g., with NACA 0012 airfoils, from 0.50 to 0.70 in `VortexLatticeMethod`, where AVL gives 0.69). If you want another distribution of twist, add cross-sections.
- **Bugfix, changes numeric output:** files that `asb.AVL.write_avl()` and `Airplane.export_AVL()` write, and so the results of `asb.AVL`, now have the airfoils as they are, if they have at most 300 points (which is all that AVL has room for). Before, a spline replaced their points by 99 others, which changed `CL`, `CD` and `Cm` by up to 2%. The files also have the names of the control surfaces, as comments, and `asb.Airplane.from_AVL()` reads them. `export_AVL(include_fuselages=False)` now leaves out the fuselages; before, it had no effect.
- **Bugfix, changes numeric output:** `Airfoil.repanel()` now keeps the straight edges of airfoils that are polygons, such as a flat plate cut from sheet, or a diamond or stepped airfoil. Before, splines through their few points gave them up to 13 times their area. This also concerns drawings and STL files of wings, and `Airfoil.blend_with_another_airfoil()`, and so analyses of wings with several such airfoils. All airfoils in the database stay the same. But smooth airfoils with very few points (up to about 7 on each side) now also get straight edges, and so lose up to 10% of their area: give them more points.
- **Changes numeric output:** the area of fuselage cross-sections with a `shape` other than 1 or 2, such as rounded boxes, is now accurate to 0.02%, instead of 0.6%. This changes `Fuselage.volume()` and the drag of such fuselages by up to 0.6%.
- **Bugfix:** wings with a step in chord (two cross-sections at the same `y` and `z`) now also work if their geometry has optimization variables, as long as both have the same expression for `y` and `z`. Before, `LiftingLine`, `VortexLatticeMethod`, `AeroBuildup`, `Wing.mass_properties()` and `Wing.aerodynamic_center()` returned NaN for them, and the gradients of `Wing.span()` and `Wing.volume()` were NaN.
- New `np.polyval()` in `aerosandbox.numpy`: it evaluates a polynomial, such as a drag polar from `np.polyfit()`, also with optimization variables.
- **Changes numeric output:** `mass_ESC()` is a new fit to 19 ESCs of 0.3 to 27 kW. The old one was far too light for small airplanes: an ESC for 1.2 kW now has 54 g, instead of 29 g.
- New `aerosandbox.structures.CantileverBeam`: a spar that bends up and down, bends fore and aft, and twists, under distributed loads, point loads (such as engines and batteries), and its own weight at a load factor. All inputs can be optimization variables, and it adds no unknowns to the problem.
- New cross-sections for spars and wings in `aerosandbox.structures`: `TubeSection`, `BoxSection`, `IBeamSection`, and `SkinSection` (the skin of an airfoil, or a D-box). Each gives its area, mass per length, bending stiffness `EI` and torsional stiffness `GJ`, and, for given loads, its stresses and how close it is to breaking and to buckling. `laminate()` gives the stiffness and strength of carbon fiber with plies at 0, 45 and 90 degrees.
- New `asb.AeroelasticAnalysis`: an airplane with a flexible wing. It finds the shape of the wing in flight, with the air loads from `VortexLatticeMethod` in balance with the bending and twist of the spar, and gives lift, drag, deflection, and the loads inside the wing. It also gives the speeds at which the wing diverges (`get_divergence_speed()`) and starts to flutter (`get_flutter_speed()`, a first estimate). The wing may be swept, carry engines and batteries, and bend a lot: for the Pazy wing, a wind-tunnel benchmark, the tip deflection at up to 46% of the span is within 2% of the nonlinear code SHARPy, and 6 to 9% below the measurements. It works on its own, inside an `Opti` problem, and as the `analysis` of `asb.Trim`.
- New `Wing.deform(displacements, twist, axis_x_over_c)`: moves and twists the cross-sections of a wing about an axis along it, such as its spar.
- The examples in the docstrings now run, and a test checks them. Some need an import of the function that they describe, or an airplane of your own. The user guide (`aerosandbox/README.md`) now says which angles are in degrees and which are in radians.
- **Bugfix:** the finite-difference steps of `asb.black_box()` no longer grow with the `scale` of a variable. For the second derivatives, which `Opti` uses by default, a `fd_step` of 0.001 and a `scale` of 10,000 used to call your function up to 1,000 units away from the point, instead of 0.1.
- **Bugfix:** `asb.get_modes()`, `asb.get_linearized_dynamics()` and the rigid-body `Dynamics` classes now raise a clear error if a moment of inertia is zero, as in `asb.MassProperties(mass=1)`. Before, the modes that depend on it were NaN.
- **Bugfix:** `dyn.draw()` of point masses now shows the angle of attack. Before, the vehicle was drawn along its flight path.
- `asb.AirfoilInviscid` no longer prints the log of the solver, and `opti.solve_sweep()` no longer lets warnings of NumPy such as "divide by zero encountered in run (vectorized)" through.
- `opti.explain_infeasibility()` now says that the constraints conflict near the initial guess: a nonconvex problem can have a solution elsewhere.
- **Changes numeric output:** with `asb.AVL`, the derivatives by control deflections (`CLd01`, `Cmd01`, etc.) are now separate for each wing. Before, those of a flap and an elevator were one sum. If you use `avl.run(run_command=...)`, check the numbers of the control variables: `d1` used to move the first control surface of every wing, and now only that of the first wing. For a wing with a flap and an aileron, and an elevator on the tail, `"d1 pm 0"` becomes `"d3 pm 0"`. Nothing changes if all control surfaces are on one wing.
- `get_spanwise_loads(include_stall_margin=True)` now averages the stall margin over about half a chord along the span. Before, `VortexLatticeMethod` could show stall at the root of a forward-swept wing far too early, if the strips there were narrow: in one case at 10 degrees, instead of 17. For wings with little or backward sweep, the angle of stall changes by about 0.1 degrees.
- **Bugfix:** `opti.solve_multistart()` no longer counts one optimum several times if a log-transformed variable goes to zero there.
- `asb.BladeElementMomentum` and `motor_propeller_battery_performance()` now call NeuralFoil less than half as often. For several operating points at once, they take about half the time.
- **Changes numeric output:** `VortexLatticeMethod(..., include_profile_drag=True)` now takes the drag of cambered airfoils and flaps at low Reynolds numbers at the right angle of attack. For a wing with an SD7037 airfoil and a chord of 0.08 m at 10 m/s, the profile drag was up to 45% too high, and now agrees with `LiftingLine` within 9%. For highly cambered airfoils such as the S1223, it is still off by up to about 25% at Reynolds numbers of 2e5 to 7e5, and by much more below. The warning about sections with a wrong lift now names low Reynolds numbers as a possible cause, not only stall.
- **Bugfix:** at zero airspeed, the gradients of `LiftingLine` are zero in an optimization, instead of NaN. For airplanes with fuselages, the forces of `LiftingLine` are now zero there, too, and so are the gradients of `AeroBuildup`, if the airplane does not rotate.
- **Changes numeric output:** `calculate_induced_velocity_point_source()` now smooths the flow within `viscous_radius`, as documented, instead of within its square root. The results of the analyses do not change.
- New `NonlinearLiftingLine.run_with_stability_derivatives()`, as in the other aerodynamics analyses. So `asb.Trim` also gives the static margin with `NonlinearLiftingLine`.

<!-- - **Bugfix:** Fixed `Wing.aerodynamic_center()` to properly account for twist angle when computing the AC location. Previously, the AC offset vector was not rotated by the local twist, causing incorrect AC positions for twisted wings. -->

-----

# Latest (master / release), and previous versions

#### 4.2.12

**Fixes that change numeric outputs** (if you've calibrated against previous values, re-check):

- `Airfoil.get_aero_from_neuralfoil()` now gives the right `CM`, about the point (0.25, 0), for airfoils that are not drawn from (0, 0) to (1, 0). It used to ignore the angle of attack and the chord when it moved the moment to that point: for a NACA 4412 shifted by half a chord, at 8 degrees, `CM` was off by 0.09. For the airfoils in AeroSandbox's database, it changes by at most 0.004.

**Dependencies:**

- AeroSandbox now needs Python 3.11 or newer, since [Python 3.10 has reached its end of life](https://devguide.python.org/versions/). On Python 3.10, `pip` keeps installing AeroSandbox 4.2.11.

#### 4.2.11

**Fixes that change numeric outputs** (if you've calibrated against previous values, re-check):

- `VortexLatticeMethod` now models control surface deflections, which it used to ignore ([#134](https://github.com/peterdsharpe/AeroSandbox/issues/134)). They act as in AVL: a deflection tilts the normal vectors of the panels on the control surface about the hinge line.
- The AVL interface now gives each control surface of a wing its own deflection. Before, a deflection could also act on the neighboring sections, so that, for example, a flap next to an aileron gave the wrong lift. Neighboring surfaces now have control variables of their own: in the results, `deflections_0_0`, etc. replace `all_deflections`, and there are control derivatives for each (`CLd01`, `CLd02`, etc.). In a `run_command`, `d1` now sets only the first of these variables; the others are `d2`, `d3`, etc.
- `aerosandbox.library.mass_structural.mass_hpa_wing()` now computes the leading-edge sheeting mass from the wing area squared, as its source does (Cruz, "Weight Analysis of the Daedalus Human Powered Aircraft", Table 2). It used the span squared, so this mass was off by a factor of 1 / chord², with the chord in meters.

**Crash fixes:**

- CAD export and `AirfoilInviscid` now work with a `KulfanAirfoil`; both raised a `TypeError` ([#192](https://github.com/peterdsharpe/AeroSandbox/issues/192)).
- XFoil interface: the default settings now work with every official release of XFoil from 6.97 to 6.996. All but the Windows version of 6.99 used to fail with "XFoil output file is malformed" ([#183](https://github.com/peterdsharpe/AeroSandbox/issues/183)). The results have the columns that XFoil reports, which depend on its version: `Top_Itr` and `Bot_Itr` are new, and only 6.99 for Windows has `Xcpmin`.
- `wagners_function()` and `kussners_function()` now return 0 instead of NaN at large negative reduced times.
- AVL interface: on Windows, the `.avl` file now refers to its airfoil and fuselage files with forward slashes.

**New:**

- `aerosandbox.tools.pretty_plots.set_style()` applies AeroSandbox's plot style again, for example after you have changed Matplotlib's settings ([#193](https://github.com/peterdsharpe/AeroSandbox/pull/193)).
- The package now includes a skill for AI coding agents; see "Installation" in the README.

**Dependencies:**

- With CasADi 3.8 and later, using `aerosandbox.numpy` functions on optimization variables no longer prints a CasADi `FutureWarning`: importing AeroSandbox now switches CasADi from its default NumPy mode, 0, to -1, which gives the same results without the warning. This applies to the whole Python process. To see the warning in your own CasADi code, call `casadi.GlobalOptions.setNumpyMode(0)` after you import AeroSandbox.

#### 4.2.10

This release includes the results of a systematic, test-verified audit of the whole library (~200 fixes, each with a regression test), plus all-new documentation. Highlights that practical users should know about:

**Removed:** `aerosandbox.structures.legacy` (the old `beams.py` / `simple_beam_opt` modules, unmaintained for years) is deleted. It was never exported through the public namespace; use `aerosandbox.structures.tube_spar_bending.TubeSparBendingStructure` and `aerosandbox.structures.buckling` instead.

**New documentation.** [The AeroSandbox Book](https://peterdsharpe.github.io/AeroSandbox/) is the new canonical documentation: a 20-chapter executable guide covering optimization foundations through complete multidisciplinary design studies (coupled aerostructural wing, 777-class transport sizing with an LH2 conversion, solar HALE sizing). It supersedes (and greatly extends) the tutorial notebooks, which remain available as runnable companions.

**Fixes that change numeric outputs** (if you've calibrated against previous values, re-check):

- Raymer weight buildups, verified line-by-line against the Raymer text: `mass_instruments` and `mass_hydraulics` (transport) used $L_f \cdot B_w$ where Raymer specifies $(L_f + B_w)$ — previously ~7.5× / ~45× too heavy for a 737-class aircraft; `mass_nacelles` returned lbm while documented as kg (~2.2× heavy); general-aviation landing-gear terms divided length by 12 twice (~2.8–8× too light).
- TASOPT turbofan nacelle weight: exit-cowl unit-weight term multiplied where the source adds (verified against the TASOPT documentation).
- The ISA atmosphere now uses standard gravity $g_0 = 9.80665$ m/s² (was 9.81), matching the US Standard Atmosphere 1976 to <2e-7 relative in layer-base pressures. Outputs shift by up to ~0.03%.
- `plate_buckling_critical_load()` double-counted the $\pi^2 / (12(1-\nu^2))$ factor, giving loads ~9.5% low.
- **AVL interface: `ControlSurface.deflection` values are now actually applied.** Since early 2024, all user deflections were silently ignored (the first control surface was always deflected exactly 1°, all others 0°) — this restores the intended behavior discussed in issue #134. Output dictionary keys for control derivatives revert to the `all_deflections` form.
- `Polygon.J()` now computes the polar moment about the centroid, as documented (was about the origin). `Fuselage.fineness_ratio(assumed_shape="sears-haack")` was 2× too large.
- Deprecated arguments that were silently *ignored* now work and emit proper `DeprecationWarning`s: `WingXSec(control_surface_*=...)` and `Fuselage(symmetric=...)`.
- `aerosandbox.numpy` CasADi-backend corrections: `geomspace()` returned *linearly*-spaced values; `linalg.norm()` matrix norms (`ord=1`/`inf`), `axis`, and `keepdims` handling; `mod()` sign convention; `mean(axis=None)`; `diff(n=...)`; periodic `interp()` with negative inputs; `solve_ivp` now honors `t_eval`; `np.round()` now works on CasADi types; `asb.numpy.integrate` now resolves to the AeroSandbox submodule (scipy names still work via fallback).
- `patch_nans()` now returns a patched copy instead of mutating its input array.

**Crash fixes:**

- `LiftingLine` and `NonlinearLiftingLine` crashed with `NameError` on any symmetric wing; both fixed and now under test.
- A base `pip install aerosandbox` (without `[full]`) failed to import due to an eager plotly import; imports are now lazy.
- `Wing.aerodynamic_center()` crashed when wing geometry was built from optimization variables.
- XFoil interface: `hinge_point_x=None` works as documented; alpha/CL inputs are no longer force-sorted when `start_at=None` (order matters for XFoil convergence); crash diagnostics (segfault, not-on-PATH, etc.) are now actually reachable.
- NumPy 2.x compatibility: `dyn.draw()`, `MassProperties.__array__`, and friends.
- `asb.Opti`: clear error messages for invalid `log_transform` bounds, invalid `behavior_on_failure`, string-valued `variable_categories_to_freeze`, and `show_infeasibilities()` with a single scalar constraint.
- `aerosandbox.numpy.prod()` returned `nan` for arrays containing negative numbers; now uses a sign-magnitude decomposition correct for negative values with O(1) CasADi graph complexity.

**Packaging and infrastructure:**

- CI now tests Python 3.10–3.13 (with a fix for a Python 3.13 incompatibility); PyPI publishing is gated on passing tests; the stale `requirements.txt` is removed (`pyproject.toml` + `uv.lock` are canonical).
- Fixes to `aerosandbox.tools.pretty_plots.formatting.show_plot()`, to allow for more flexible labeling of axes; assorted `pretty_plots` fixes (matplotlib ≥3.12 compatibility, `legend_inline`, `pie`).
- Dependency pin updates.

#### 4.2.9
- Fixed over 1500 ruff errors and warnings.
- Modernized type hints throughout the codebase
- Better error handling and messages throughout
- Minor change in CadQuery exports to export via assemblies rathr than individual parts
- Switched over to `pyproject.toml` for package management from `setup.py`. Totally `uv`-compatible now! :)

#### 4.2.8

- Fixes minor bug that could occur with various functions in `aerosandbox.tools.inspect_tools`, where having `stacklevel` too high could cause the frame to pop off the top of the stack.

#### 4.2.7

- Fixes an AVL bug found by @JohannesKimphove.
- Adds version compatibility with NeuralFoil 0.3.0, which offers large speed improvements using caching of neural network parameters.
- Drops support for Python 3.8, to allow better typing and f-strings.

#### 4.2.6

- Verified compatibility with NumPy 2.0.0+; version pin removed.
- Converted formatting to Black, for improved readability.
- Fixed a bunch of minor things using Ruff; removed dead code branches.

#### 4.2.5

- Improvements to AeroSandbox plotting tools (`aerosandbox.tools.pretty_plots`)
- New features in AeroSandbox profiling tools (`aerosandbox.tools.code_benchmarking`)
- In tutorials, added new validation studies for aerodynamics solvers including wind tunnel data

#### 4.2.4

- Fixed a bug in `aerosandbox.numpy.gradient` which resulted in inconsistent answers with `numpy.gradient` (dropped an argument). Added fix for the `period` argument.
- Adds a new tutorial on visualizing flight test data.
- Adds a new tutorial on aircraft noise impact minimization.
- Improved accuracy of transonic modeling with `asb.Airfoil.get_aero_from_neuralfoil()` based on correlation to full-potential and RANS solutions.
- Adds `softmax_scalefree` and `softmin_scalefree` as new surrogate modeling tools. Similar to softmax and softmin, but with a scale dependent on arguments.
- Adds in ability to do `.leading_edge_radius()` calculations in `asb.Airfoil` and `asb.KulfanAirfoil`, which can be used during optimization to prevent sharp leading edges from forming.
- Adds `softplus` and `swish` functions to support neural surrogate modeling.
- Adds preparations for NumPy 2.0 by fixing soon-to-be-deprecated calls.

#### 4.2.3

- Synchronized update: ASB 4.2.3 and NeuralFoil 0.2.0.

#### 4.2.2

- Added Python 3.12 support, after completing investigation of small floating-point math differences between Python 3.11 and 3.12 (caused by backend changes in NumPy 1.24.3 and 1.25.0).
- Updated version pins in `requirements.txt` to match those used in local pre-commit testing.
- Breaking change from 4.2.1: in `asb.XFoil`, to access boundary layer data (new feature from 4.2.1), give `include_bl_data=True` in the `asb.XFoil` constructor rather than in `asb.XFoil.alpha()`.
- In `asb.XFoil`, added more aggressive suppression of pop-up window generation from X11, allowing it to run in the background more reliably.
- Increased the default `asb.XFoil` paneling resolution to 320 points when `xfoil_repanel=True` is given.
- Fixed gimbal lock singularity issues in the solar energy library (`aerosandbox.library.power_solar`), which could cause optimization to fail when the sun is directly overhead.

#### 4.2.1

- Added ability to extract boundary layer data from XFoil via the `asb.XFoil` interface. See `asb.XFoil.alpha(alpha, include_bl_data=True)` for details. This is useful for boundary layer analysis, especially for high-lift devices.
- Added geometry export capabilities to OpenVSP using the *.vspscript interface. Accessible via `asb.Airplane.export_OpenVSP_vspscript(filename="/path/to/my/file.vspscript")`. To import into OpenVSP, use this function to generate a VSPscript file, and then import it via File -> Run Script... in OpenVSP.
- Overhaul of the airfoil database at `aerosandbox.geometry.airfoil.airfoil_database`. This includes the addition of around 500 new high-quality airfoils, the removal of around 15 exceptionally-low-quality airfoils from the UIUC database, the correction of some airfoil coordinates for transcription errors, and fixes for file encodings that caused errors on Linux.

#### 4.2.0

- Fixed I/O error with XFoil. XFoil outputs may have mislabeled columns if both CP and hinge moments are requested. This is a bug in XFoil, but AeroSandbox now detects and corrects for it.
- Added `Atmosphere.density_altitude()`, which returns the density altitude.
- Added a `Timer` context manager in `aerosandbox.tools.code_benchmarking`, for code profiling.
- Improved visualization of Dynamics-class instances with PyVista; now, an altitude drape, ground plane, and wingtip ribbon can be drawn.
- Fixed a bug in `asb.AeroBuildup` where wave drag could continue to be added via airfoil aerodynamics even if the user specified `include_wave_drag=False`.
- Added a `period` argument to `asb.numpy.diff()` which allows for `diff`ing periodic variables (e.g., heading angle) without wraparound error.
- Added `asb.numpy.integrate_discrete` module, which has higher-order integrators for pre-sampled functions (e.g., useful when doing direct collocation trajectory optimization).
- Added `asb.numpy.integrate` module, which copies `scipy.integrate` and provides `quad` (quadrature) and `solve_ivp` (ODE solve) functions.
- Added `asb.numpy.gradient()` as a new function.
- Fixed a bug in the `asb.numpy.mod()` function, which previous had slight discrepancies against NumPy's implementation for negative inputs.
- Fixed singularities in some dynamics instances when converting to speed-gamma-track representations due to zero-speed points.
- Added new tools for uncertainty quantification of time-series datasets, available in `aerosandbox.tools.statistics`.
- Fixed an issue where trying to put `asb.OperatingPoint` objects into a NumPy object array would result in an infinite recursion (due to iterability of singleton `OperatingPoint` objects). Same fix applied to `asb.MassProperties` and ASB Dynamics-class instances.
- Added support for `order` argument in `asb.numpy.reshape()`.

-----

#### 4.1.7

- Minimal changes; mostly more documentation and backend upgrades (e.g., new PyPI upload process).
- Minor refactoring of `np.reshape` methods from array methods to functions, for clarity.
- Exploring reasons why NumPy 1.25.0 seems to have different optimization behavior than versions preceding. Currently ASB is pinned to NumPy<1.25.0a0; hoping to release pin in upcoming version.

#### 4.1.6

- Fixed I/O error with AVL, where too many digits of precision would cause AVL to read .mass files incorrectly
- Added `asb.Opti.maximize()`, a convenience function that is a simple pass-through to `.minimize(-1 * x)`. Improves readability for users who are less familiar with optimization.
- Added support for the `keepdims` argument in aerosandbox.numpy.linalg.norm().
- Added optimization benchmarks in the tutorials, in `/tutorials/01 - Optimization and Math/01 - Optimization Benchmark Problems/`

#### 4.1.5

- PENDING DEPRECATION added: `asb.Airplane.export_XFLR()` has been renamed to `asb.Airplane.export_XFLR5_xml()`. This clarifies that the output is an XFLR5 XML file (which needs to be imported through the Plane menu in XFLR5), not an XFLR5 .xfl file - a point of user confusion. For now, both will work, but the old name will trigger a warning, and eventually will be removed.
- Added improvements to `asb.LiftingLine` to ensure mixed-backend compatibility.

#### 4.1.4

- Public release of `asb.NonlinearLiftingLine`, which is a new 3D aerodynamics analysis method implemented by Yashil Choony (@yashil99) at Politecnico di Milano. It is implicitly solved (i.e., by iteration), subclassing `asb.ImplicitAnalysis`. This is a nonlinear lifting line theory method (with sweep and dihedral accounting), where the CL(alpha) function used to drive the nonlinear closure loop is taken from NeuralFoil. Fuselage influences can be optionally handled using a source-line (i.e. nonlifting) method. Preliminary testing on full-aircraft configurations indicates good agreement with other solvers, but production use should likely wait until more testing is performed in future versions.
- Added `asb.LiftingLine`, which is an experimental new 3D aerodynamics analysis method. It is explicitly solved by linearizing about the "naive" incidence angle on each surface, then doing a linear solve. Basic method is a lifting line theory method (with sweep and dihedral accounting), where the linearized sectional data is taken from NeuralFoil results for improved accuracy. Fuselage modeling is handled through a semi-empirical method (essentially, falling back on `asb.AeroBuildup`). Preliminary testing on full-aircraft configurations indicates good agreement with other solvers, but production use should likely wait until more testing is performed in future versions. Stability derivatives with respect to alpha and beta appear accurate, but rate derivatives (p, q, r) are not yet tested.
- Added save/load capabilities for AeroSandboxObjects (parent class of Airplane, Wing, Airfoil, etc.) via `AeroSandboxObject.save()` and `asb.load()`.

#### 4.1.3

- Various plotting-related syntax changes to address deprecation warnings in Matplotlib 3.8.0.

#### 4.1.2

- Added cost modeling capabilities for electric aircraft, in `aerosandbox.library.costs`.
- Rework of fuselage aerodynamics calculation to be much more accurate in moment prediction (and stability derivative prediction). This involves a much more precise moment integration based on slender body theory (potential flow around a line-source-doublet), and removing various unnecessary coordinate system conversions.
- Added deprecation warning on `/aerosandbox/geometry/airfoil/default_airfoil_aerodynamics.py`, which is superseded by `asb.Airfoil.get_aero_from_neuralfoil()`.
- BREAKING: In aircraft cost model (the DAPCA IV model in `/aerosandbox/library/costs.py`, adjusted key names on the dictionary output to be consistent with each other. This is a breaking change, but because this is a relatively new feature and buried very deep into the cost library, it's expected that this will affect very few users.

#### 4.1.1

- Added `asb.KulfanAirfoil`, which is a new subclass of `asb.Airfoil` with the underlying parameterization as Kulfan (CST) parameters rather than a coordinate array. Useful for design optimization, as CST parameters can be optimized through, but raw coordinate arrays cannot.
- Added transonic airfoils from TASOPT to the AeroSandbox airfoil database. See them, for example, with `asb.Airfoil("tasopt-c090")`.
- Extend capabilities for `aerosandbox.numpy` functions `np.max`, `np.min`, `np.diag`.
- Added new tutorials on airfoil analysis and airfoil shape optimization. (Roughly in the path `/tutorials/Aerodynamics/...2D Aero Tools/NeuralFoil`)
- Begin work on a unified potential flow model for 3D aerodynamics, which will allow easy switching between different modeling assumptions.
- Added an improvement to Airplane geometry export to STEP thanks to @Zcaic, which now makes a leading-edge line part of each Wing. Improves STEP accuracy.

#### 4.1.0

- In general, uses NeuralFoil throughout instead of XFoil. `asb.Airfoil` no longer needs to have its `generate_polars()` method called before assembling an airplane object. In general, the old "polar functions" of `Airfoil` (e.g., `Airfoil.CL_function()`) are no longer used.
- Added `asb.Airfoil.get_aero_from_neuralfoil()`, which is the standard rapid airfoil aerodynamics analysis method in AeroSandbox now.
- Significant backend change in `asb.AeroBuildup` to use NeuralFoil instead of XFoil for airfoil analysis. This is a significant mathematical change, but it should be transparent to the user. Nevertheless, bumping minor version because this change has the potential to cause differences in power-users' workflows (i.e., if they're hacking Airfoil.xfoil_data or Airfoil.generate_polars() to make custom polars).
- Made a change in `asb.AeroBuildup` within the `.fuselage_aerodynamics()` method that causes fuselage potential flow lift (via slender body theory) to act in the local-wind-normal direction, not halfway between the body-axes-$z$ and wind-axes-$z$ vector as before. The new implementation agrees with Drela's Flight Vehicle Aerodynamics (and intuition), but disagrees with Jorgensen 1977, a NASA TR on fuselage aero. In general, new aero predictions are verified as more realistic (no longer generate a suction force from potential flow in edge cases, satisfying d'Alembert). In general, this results in slightly higher (~5%) fuselage drag prediction, and negligible changes to fuselage lift prediction. For most airplanes this will make negligible difference, but for lifting-body-type aircraft this may be perceptible. As a bonus, optimization should be better-behaved through `asb.AeroBuildup` analyses with fuselages now.
- Added lots of new tools for computing drag of various miscellaneous components in `aerosandbox.library.aerodynamics.components`.

-----

#### 4.0.11

- Fixed a bug in `asb.Airfoil.add_control_surface()` that resulted in duplicated leading-edge nodes.
- Added new ability to draw shaded 3D renderings of airplanes with Matplotlib backend, using Matplotlib 3.7.0 features. Available through `asb.Airplane.draw_three_view()` or `asb.Airplane.draw(backend="matplotlib", ...)`.
- Recast the Kulfan airfoil parameterization problem as a least-squares problem, resulting in a 20x speedup in converting an airfoil coordinate set to CST parameters. Available in `aerosandbox.geometry.airfoil.airfoil_families` in `get_kulfan_parameters()`. New behavior is added as the default, but the old behavior is still available as `get_kulfan_parameters(method="opti")` (as opposed to `"least_squares"`).

#### 4.0.10

- Added lots of new tools and refinements to support airfoil conversion between raw coordinates and Kulfan (CST) coefficients, in `aerosandbox/geometry/airfoil/airfoil_families.py`. Conversions are now bidirectional to/from coordinates and CST coefficients.
- Lots of modifications to the airfoil database stored in `aerosandbox/geometry/airfoil/airfoil_database`. A few (<5) particularly unusable airfoils were removed. With many others (~50), airfoil coordinates were tweaked to prevent self-intersection (i.e., parts of the airfoil where the upper and lower surfaces cross each other). Generally, modifications were near the trailing edge, and on the lower surface when possible (less sensitive boundary layer), and no more than 0.1% of the chord. Several airfoils with duplicated coordinates had these removed. Several airfoils that were egregiously not normalized (e.g., scaled for x/c from 0 to 100, not 0 to 1) were rescaled appropriately. Added new unit tests for airfoil database validity.
- Reworked the `asb.Airfoil.repanel()` method to use `scipy.interpolate.CubicSpline` rather than `PChipInterpolator`. This allows for more precise control over LE/TE boundary conditions, so that it is less likely (but not impossible) to produce self-intersecting geometries when repaneling very-low-resolution airfoils. Upsampled airfoils will be ever-so-slightly different, which may have miniscule but nonzero changes on existing code. Also rewrote code for better readability.
- Improved the plate buckling structural model in `aerosandbox/structures/buckling.py` to take into account Poisson ratio.

#### 4.0.9

- Added turboshaft modeling capabilities in `aerosandbox.library.power_turboshaft`. Added turbine engine database in `aerosandbox/library/datasets/turbine_engines`.
- Added tools for uncertainty quantification of time-series datasets.
- BREAKING: Renamed `aerosandbox.library.propulsion_jet` to `propulsion_turbofan` for clarification. Very minor change, as the old module only contained one function (`mass_turbofan`) that was not used in any other modules or known production code.
- Added turbofan/turbojet modeling capabilities in `aerosandbox.library.power_turbofan`.
- Better docs throughout.

#### 4.0.8

- Added first experimental ability to support black-box functions in optimization, available in `aerosandbox.modeling.black_box`. This is a very early prototype, and the API is subject to change.
- Fixed a bug in `asb.Airplane` auto-generation of s_ref, c_ref, and b_ref that would cause hard-coded s_ref values in the constructor to not be applied to the Airplane instance. Also, adds the capability for auto-generation of reference values from fuselages, if no wing is present.
- Fixed a bug within `asb.AeroBuildup` effective span calculation for symmetric wings that were used to represent doubled vertical stabilizers. Now, if you create an aircraft with twin vertical stabilizers, the Trefftz-plane wake will correctly not carry over between the two vstabs. (If you have a symmetric horizontal stabilizer, it will still carry over - currently this is a function of effective dihedral angle.)
- Fixed Torenbeek wing weight model to use a simpler model for speedbrake / spoiler weight. This resolves a (possible?) error in the wing weight model due to an ambiguity in the source text (Torenbeek's "Synthesis of Subsonic Airplane Design", Appendix C) about what area they were referring to.
- Fixed a bug with uncertainty bootstrapping in `aerosandbox.tools.pretty_plots`, when normalizing input data.

#### 4.0.7

- BREAKING: Critical bugfix in `asb.OperatingPoint.compute_rotation_matrix_wind_to_geometry()`, which in turn affects `asb.OperatingPoint.compute_freestream_direction_geometry_axes()`: A sign was reversed in the rotation matrix calculation for the sideslip angle beta. This resulted in the sign convention for beta (sideslip) being flipped, ultimately causing a sign error. In practice, this bug affected `asb.VortexLatticeMethod` analyses with nonzero beta, causing flipped signs for `CY, Cn`, etc. This bug was introduced in AeroSandbox v4.0.0, and was present in all versions of AeroSandbox v4.0.0-v4.0.6. This bug did not affect `asb.AeroBuildup` or any other aerodynamics analysis methods. (Thanks to @carlitador for catching this.)
- Added `asb.AVL.open_interactive()`, to interactively launch an AVL session.
- Improved `__repr__` methods throughout for better readability.
- Updated `asb.AeroBuildup` to add induced drag on a whole-airplane level, not per-lifting-object. In general, this will result in slightly higher induced drag, and also improves optimization pressure - for example, tandem-wing configurations are no longer unrealistically attractive, since the induced drag scales superlinearly with respect to total lift.
- Improved `asb.Airfoil.generate_polars()` to not error out when a cache filename is provided where the containing directory does not yet exist. (Instead, it now creates the directory.) Fixed a bug in `generate_polars()` that now allows any Reynolds number input list to be specified when calling XFoil.
- Added `asb.Airfoil.plot_polars()` to make polar functions more interpretable.
- Added an optional `color` attribute to `Wing`, `Fuselage`, and `Propulsor` objects, which can be set during instantiation or manually set afterwards. This will control the color that the component is drawn with during visualization; currently only works with the `Airplane.draw_wireframe()` and `Airplane.draw_three_view()` methods, but will be extended to others later.
- Updated pinned CasADi version to 3.6.1. Note that CasADi MUST be v3.6.0 or higher, otherwise automatic differentiation errors may occur due to undefined primitives. This shouldn't be an issue, as this is now pinned in ASB's setup.py.

#### 4.0.6

- Better documentation. Added a hotfix to support CasADi 3.6.0, which made a breaking change by removing `casadi.mod`.

#### 4.0.5

- Better documentation only, improved README, etc.

#### 4.0.4

- Baseline version for changelog (started tracking here)

#### 4.0.2

- [Online-hosted documentation](https://aerosandbox.readthedocs.io/en/master/) set up