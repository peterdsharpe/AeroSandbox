AeroSandbox Changelog
=====================

This log keeps track of any major or breaking changes to AeroSandbox. It is not intended to be a comprehensive log of all changes (for that, see [the commit history](https://github.com/peterdsharpe/AeroSandbox/commits/main)), but attempts to catalog all highlights major changes that practical industry users might care about. For this reason, patch versions might have no changelog entries at all.

## Guidance for writing code that doesn't break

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

# Unreleased

This version makes the variables of an optimization behave like NumPy's arrays, and takes the arrays of PyTorch and JAX. It renames the angles in degrees, such as `alpha` to `alpha_deg`, and an old name is an error that names the new one. Apart from that, most scripts for 4.4 give the same results without changes. But some solve a different problem, without an error, so check yours: the guide [Move a script to AeroSandbox 5](https://peterdsharpe.github.io/AeroSandbox/guides/move-to-version-5.html) shows how, in a few minutes.

It needs NeuralFoil 0.4.8 or newer, since its optimizations run the steps of NeuralFoil's own block; pip installs it with it. With NeuralFoil 0.5 or newer, whose steps may change, optimizations use NeuralFoil's own functions instead, with a warning: the results are the same, but slower; a newer AeroSandbox runs the steps again. NeuralFoil 0.4.5 joins the clips at the limits of its inputs by blends with continuous slopes, so results change within 0.01 of a limit, as a forced transition near 0 or 1 (by up to 0.0015 of the chord) or a trailing-edge thickness near 0, and an airfoil whose sides cross gets a lower `analysis_confidence`, which falls smoothly as the crossing deepens (in 0.4.7; in 0.4.5 and 0.4.6 it fell so steeply that an optimization could not find its way out). NeuralFoil 0.4.8 also finds sides that cross near the leading edge (from 1/2048 to 1/128 of the chord), where 0.4.7 missed them; the results of airfoils whose sides don't cross are the same. Keep the sides of a `KulfanAirfoil` apart with `opti.subject_to(airfoil.local_thickness() > 0)`.

It needs CasADi 3.8.1 or newer, which pip installs with it. On Macs with Apple processors, older versions crash Python in large problems, such as a trajectory with 3,000 points ([casadi#4374](https://github.com/casadi/casadi/issues/4374)).

It no longer installs `sortedcontainers`, which nothing in AeroSandbox used, and `aerosandbox[full]` no longer installs `sympy`, which only scripts for deriving formulas used. If your own code imports one of them, install it yourself.

### What is new

- **Variables are arrays.** The variables of `Opti`, and all formulas with them, have the shapes, indices, and functions of NumPy's arrays, with any number of dimensions. For example, `opti.variable(init_guess=np.ones((5, 20)))` is a table, and `for row in A:`, `np.vstack()`, and `np.median()` work. If you print one, you see its shape and its initial guess. Most functions of plain NumPy work with them, too.
- **Tensors of PyTorch and arrays of JAX.** The analyses take them for any number in the geometry, the operating point, or an airfoil, and return the same kind, with gradients, also in single precision. This includes analyses that contain a solver, such as `Trim` and `NonlinearLiftingLine`, and `np.solve_ivp()`. It does not include `XFoil`, `AVL`, and `MSES`, which are other programs, or `black_box()` of a function without `library`. Under `torch.vmap()`, also with derivatives inside it, indexing, `x[i] = new`, `np.take()`, `np.take_along_axis()`, `np.interp()`, and `np.interpn()` take indices of the batch as NumPy does (except masks, and positions written twice, see the guide "Thousands of different airplanes at once"), and so do the atmosphere and the operating point; functions that need the values of their other arguments, such as `np.repeat()`, say so. The guide [Gradients with PyTorch and JAX](https://peterdsharpe.github.io/AeroSandbox/guides/gradients-pytorch-jax.html) has examples and limits. JAX is experimental.
- **Derivatives of an optimum.** The formulas and bounds of an `Opti` problem can contain tensors of PyTorch and arrays of JAX. `Opti` solves with their present values, and the results of `sol(...)` have first and second derivatives with respect to them. (Higher ones are wrong.) The value of an `opti.parameter()` must still be a number: use the tensor itself instead.
- **Your own PyTorch or JAX functions in an optimization:** `asb.black_box(network, n_in=[8], library="torch")` puts a function of PyTorch (or JAX, with `library="jax"`), such as a neural network, into the objective and the constraints, with exact first and second derivatives from the library. Called with many points at once, it is one step, whose derivatives connect each point only with itself. A network trained in float32 runs in float64 there, and its weights may need gradients. For the 6 inputs of a small network, this solves in 0.05 s, against 0.42 s with finite differences and 0.15 s with a gradient of your own.
- **A faster linear solver for large problems, if you install it:** with `pip install "aerosandbox[smf]"` (not part of `[full]`), `Opti` lets IPOPT use smf-solver instead of MUMPS for every problem, on Linux (glibc 2.27 or newer; on musl the extra fails to install), Windows, and Macs with Apple processors and macOS 14 or newer. For trajectories with thousands of points, IPOPT's own work took up to seven times less time; with fewer than a few hundred variables, or where NeuralFoil or a vortex lattice takes the time, little changes. Where IPOPT's steps fail with it, MUMPS solves again. `sol.stats()["linear_solver"]` says which one gave the result, and `options={"ipopt.linear_solver": "mumps"}` keeps MUMPS. See the guide [Speed up a slow optimization](https://peterdsharpe.github.io/AeroSandbox/guides/speed-up-a-solve.html#smf-solver).
- **Solver settings are arguments:** `opti.solve(tolerance=1e-10, exact_hessian=False)` instead of `options={"ipopt.tol": ..., "ipopt.hessian_approximation": "limited-memory"}`. `options` still go to CasADi and IPOPT unchanged.
- `black_box()` uses finite differences only for a function without derivatives, such as another program. `opti.solve(jit=True)` is ignored, with a warning, for any problem with a `black_box()` (or NeuralFoil), which CasADi cannot compile. It failed with a compiler error.
- **No `opti=opti` needed.** Analyses such as `Trim`, `BladeElementMomentum`, and `AeroelasticAnalysis`, and also `motor_propeller_battery_performance()`, find the problem of the variables in their inputs by themselves.
- **Slopes of your own functions:** `np.gradient_of(f, x)` is the derivative of `f` at `x`, also for a variable `x`. So a limit on a slope no longer needs CasADi: `opti.subject_to(np.gradient_of(drag, airspeed) >= 50)`.
- **OpenVSP:** `asb.Airplane.from_OpenVSP()` reads OpenVSP models (`.vsp3`), and `airplane.export_OpenVSP()` writes them, without OpenVSP. Propellers become disks; control surfaces, hollow bodies, and meshes are left out, with a warning.
- **Flight conditions of any shape:** the inputs of `asb.OperatingPoint` combine as in NumPy: `velocity` of shape `(3,)` and `alpha` of shape `(2, 1)` give results of shape `(2, 3)` in `AeroBuildup`, `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine` (which no longer need a loop of yours), NeuralFoil's `get_aero_from_neuralfoil()`, and the axes conversions of `OperatingPoint`. A batch of one keeps its axis, also in `NonlinearLiftingLine`, which gave a single point, and in `get_spanwise_loads()` after it. `Trim` refuses batches of two or more axes, `get_spanwise_loads()` batches other than a vector in `VortexLatticeMethod`, and the analyses other than `AeroBuildup` refuse arrays in the airplane, with a message that says what to do.
- **One table of results:** the same names, units, and shapes in all analyses of an airplane, in the new guide "Results of the analyses". Forces and moments (`F_g`, `M_b`, ...) are arrays whose last axis is xyz, of shape `(..., 3)`, also those of each wing and fuselage (`aero["wing_aero_components"][0].F_g`). `LiftingLine` gives `"wing_aero_components"`, the results of each wing, as `AeroBuildup` does. `"CD_profile"` and `"CD_induced"` come with `"D_profile"` and `"D_induced"`.
- **Exact stability derivatives:** `run_with_stability_derivatives()` of `AeroBuildup`, `VortexLatticeMethod`, `LiftingLine`, and `NonlinearLiftingLine` differentiates the analysis automatically, in forward mode, instead of taking finite differences over 0.001 degrees, which were off by up to 2.7% relative on small derivatives (on a glider in 4.5.0: 1.8e-3 in `Cma`, 1.5e-4 in `CLq`, 8.7e-5 in `CLa`). With numbers, a single run carries the derivatives along, and takes at most as long as the differences did: up to 20% less for `AeroBuildup`, 15% to 35% less for `VortexLatticeMethod` and `LiftingLine`, and 70% less for `NonlinearLiftingLine`, which gets them from its equations. Variables of an `Opti` get CasADi's derivatives, and tensors those of PyTorch or JAX, also in `torch.vmap()` and `jax.jit()`. `NonlinearLiftingLine` gets them from its equations: with tensors, it solves with numbers and differentiates the solution as `np.differentiate_root()` does, and with `opti=`, the derivatives are formulas of your problem. NeuralFoil and `black_box(library=...)` give IPOPT the third derivatives that a limit on a stability derivative needs, so such a problem no longer falls back to NeuralFoil's own graph. With `AeroBuildup`, it takes less CPU time, but the exact derivatives can change the number of iterations, either way (our transport airplane: 22 instead of 18); per iteration, IPOPT's evaluations of the model take 0.9 to 1.02 times as long, at 1 to 30 operating points. A problem that needs fourth derivatives of NeuralFoil, such as a limit on a `gradient_of()` of a stability derivative, gets them from NeuralFoil's own formulas. `Trim` and `AeroelasticAnalysis` take exact Jacobians in their steps, too, for any analysis but AVL. Only an airfoil whose own `get_aero_from_neuralfoil()` needs numbers, and an analysis of yours that does, use differences, with a warning; and AVL, another program. `NonlinearLiftingLine` can't solve with such an airfoil, and says so.
- **Many airplanes at once:** `torch.vmap()` and `jax.vmap()` run the geometry, `AeroBuildup`, `VortexLatticeMethod`, and `LiftingLine` for a batch of different airplanes of the same layout, with a loop's results. A batch whose airplanes differ in the layout, such as in whether a wing crosses y = 0, raises an error, and so do analyses with a solver under `torch.vmap()`. Within `jax.jit()`, the moments of `AeroBuildup` can differ by up to about 1%. See the guide "Thousands of different airplanes at once".
- `opti.derivative_of()` and `opti.constrain_derivative()` take arrays with any number of dimensions. For two or more, the argument `axis` says which one is time: `axis=0` for a trajectory of vectors of shape `(n, 3)`.
- **Transition of the boundary layer in the 3D analyses:** `AeroBuildup`, `LiftingLine`, `NonlinearLiftingLine`, and `VortexLatticeMethod` and `AeroelasticAnalysis` (for their profile drag) take `n_crit`, `xtr_upper` and `xtr_lower`, as NeuralFoil does, and `BladeElementMomentum` takes the two forced transitions as well as `n_crit`. One value holds for all wings or blades; it can be an optimization variable. The defaults, 9, 1 and 1, give the results of before. An airfoil with its own `get_aero_from_neuralfoil()` gets these arguments only where they differ from the defaults, so one that sets its own trip keeps working; if the analysis sets the same argument too, that is a `TypeError`.
- **Noise of propellers and rotors:** `asb.RotorNoise` gives the noise of a propeller at microphones in the far field: its tones at the blade passing frequency and its harmonics, by Hanson's method, from the loads and pitching moments of `BladeElementMomentum` (which now gives `"CM"` per station) and the thickness of its blades; and its broadband noise, by BPM for each piece of each blade around a revolution, with NeuralFoil's boundary layers and the Doppler shift, its directivity's sharp factor near the blades' chord lines integrated exactly over the revolution (16 azimuths give every band within 0.01 dB of 4,096); in 1/3-octave bands, overall and A-weighted, with exact derivatives, also in an optimization. For an APC 11x4.7 rotor in hover, the first tone is 1.2 dB lower than measured on average, the overall level 2.4 dB and the A-weighted one 3.1 dB, where BPM's stall model shapes the broadband noise. Underneath, `aerosandbox.library.aeroacoustics` has `airfoil_self_noise()`, the airfoil self-noise model of Brooks, Pope and Marcolini (NASA RP-1218) in smooth forms (C-infinity, with exact derivatives in all libraries), within 0.27 dB of BPM's published model outside its regime switches and, against the UCI data, mean -1.7 dB and RMS 5.1 dB, as for BPM's own model; and `a_weighting_dB()`, `third_octave_band_centers()` and `third_octave_band_weights()`. `airfoil_self_noise(direction=...)` takes the direction to the observer in the section's axes instead of angles, C-infinity, with BPM's high-frequency directivity blended with its mean over the azimuth within 1 degree of the chord line, where BPM's form has no limit, and exact outside; a trailing-edge thickness of zero is allowed, and gives no bluntness noise. See the guide "Noise of propellers and rotors".
- **Slipstreams, gusts, and formation flight:** `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine`, and `AeroBuildup` take `added_velocity`, a function from points (shape `(..., 3)`, geometry axes, m) to the velocity of the air there in addition to the freestream and the rotation (m/s). It counts wherever the freestream does, so a uniform field gives the loads of the same change of the freestream; the trailing vortices keep their direction. Its derivatives are exact, also by variables of an `Opti` and tensors of PyTorch or JAX in it. Without it, all results are as before, bit for bit. See the guide "Vortex lattice and lifting-line methods". In `AeroBuildup`, each strip meets the field on its own: gusts and wide wakes give changes of lift close to `LiftingLine`'s, but a propeller's slipstream gives rough results there (a quarter to a half of the lift it adds in `VortexLatticeMethod`, up to ten times the thrust from its swirl, and a rolling moment that can have the wrong sign), so use the vortex methods for slipstreams.
- **Propeller slipstreams:** `asb.PropellerSlipstream(propeller, op_point, results)` makes such a field from the results of `BladeElementMomentum`: the axial velocity and swirl of each annulus (thrust and torque exactly those of the blade elements), grown from the disk by Conway's linearized actuator-disk solution, narrowed by momentum theory, and skewed at an angle of attack (Coleman). The field is smooth everywhere, with exact derivatives. `Propeller` takes `rotation="right"` (clockwise seen from behind) or `"left"`; the mirror image of a symmetric part turns the other way. Its radial profiles are projections on `n_terms` smooth functions (default 48), so the loads on a wing converge as it grows. Against NACA TR 1263, the lift slope of a wing behind two propellers is within 6% with `VortexLatticeMethod` up to a thrust coefficient of 0.71, and 11% too high near static thrust.
- **Speed:** `AeroBuildup` with numbers takes about a third less time than in 4.4 for a small airplane. Problems with many constraints are built faster. Large scripts take about as long as before, or less: our largest one, a transport airplane with limits on its stability derivatives, takes about 37% less CPU time than in 4.5 to build and solve (4.8 s instead of 7.5 s, and 7.9 s instead of 12.8 s on a busier machine; 0.62 times as long per iteration, in 22 iterations instead of 18) and 30% less memory. `VortexLatticeMethod` with numbers takes about as long as in 4.5 (a wing with flap and aileron and a tail, 360 panels: 46-61 ms against 48-65): the smooth solid cores are computed only where a point is within one, which is rare, with the same results to the last bit. `LiftingLine` with numbers takes the lift of its sections and its slopes in each step from one run of NeuralFoil, and takes a tenth to a fifth less time than in 4.5 (a glider: 26-32 ms against 32-42 on a busy machine; 0.89 times as long in a second measurement). Under `jax.jit()`, `PropellerSlipstream`, `ClosedSurface.wave_drag_area()` and `airplane_response_to_gust()` compile each of their long recurrences as one step, so JAX compiles the gradient of a slipstream at a point in about 4 s instead of 100 s, that of the wave drag of 3,000 triangles in 5 s instead of 19 s, and that of a gust response in 2 s instead of 93 s. With tensors of PyTorch or JAX arrays, an analysis fits each airfoil given by coordinates once per run, not again for each strip and each blend: for a glider, `torch.func.grad_and_value()` of a moment takes 1.8 s instead of 4.8 through `LiftingLine`, 2.1 s instead of 4.7 through `NonlinearLiftingLine`, and 0.9 s instead of 2.3 through `AeroBuildup` (float64 on a processor, with the same results to round-off), and each tensor operation of `aerosandbox.numpy` costs about 1.5 µs less (`x * y` 2.5 µs instead of 3.9).
- `Airplane(main_wing="Main Wing")` names the wing that the reference area, chord, and span come from. If you name none, and the first wing is smaller than another, you get a warning.
- `opti.explain_infeasibility()` and `opti.check()` take a `parameter_mapping`, to look into a solve that failed with one.
- Ctrl-C stops `opti.solve_sweep()` and `opti.solve_multistart()`. They went on with the next run.
- `opti.set_initial()` works for variables with `log_transform=True`.
- Messages name an element of an array with several dimensions by its index, such as `[1, 2, 0]`.
- **Objects are trees of numbers for PyTorch and JAX:** `torch.func.grad(f)(airplane)` and `jax.grad(f)(airplane)` give an airplane of the derivatives of `f` by each number in it, `torch.vmap(f)` takes a batch of airplanes as one airplane whose numbers have an axis more, and `jax.jit(f)` compiles a function of an airplane once for all airplanes of the same layout. Numbers and arrays are the leaves, integers too, as in JAX; objects store integers as floats, also in lists, tuples, dictionaries, and files from before, except booleans and counts. Names, flags, functions, counts such as `spanwise_resolution`, options, and the exponents `N1` and `N2` of a `KulfanAirfoil` stay fixed. This holds for all AeroSandbox objects, analyses too: `torch.func.grad`, `jacrev` and `jacfwd` take a `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine` or `AeroBuildup` object whose function calls `run()`. An object's data are its attributes, except the results that its methods keep for later queries, such as `vlm.vortex_strengths` after `run()`: these stay readable, but are not part of its data for these transforms, so its tree is the same before and after `run()`. AeroSandbox imports neither library: import it before you make the objects that you pass to it. See the guide "Thousands of different airplanes at once".
- **Parts as a tree:** each part (a wing, fuselage, propulsor, or volume) has a `frame`, where it sits in its parent, and `parts`, which follow it, as in OpenVSP: a rotor on a nacelle on the tip of a wing tilts with the nacelle, and moves out with the tip when the span grows. `asb.Frame(xyz, axis, angle_deg, about, on)` turns a part about a hinge and moves it; `asb.On(span, chord, side)` attaches it to a place on a parent wing, in the wing's own axes there; `asb.Group` is a hinge without a shape, for landing gear that folds. Children follow their parent's mirror image (`symmetric=None`, the new default of `Wing`, `Fuselage`, and `Propulsor`, follows the parent; `symmetric=False` opts out). Angles, positions, and places may be variables of `Opti`, tensors, or batches, also under `jax.grad()` and `torch.vmap()`. A turned wing is a rigid copy, and a turned fuselage gets an up direction for each cross-section (`FuselageXSec(xyz_up=...)`), so that cross-sections of any outline turn with it. Analyses, mass properties, drawings, meshes, and exports read the parts placed in airplane axes; airplanes without frames give the same results, bit for bit. See the new guide "Parts and frames".
- **Volumes that the air never sees:** `asb.Volume(shape, mass=... or density=...)`, of the shapes `asb.Box`, `asb.Cylinder`, `asb.Ellipsoid`, `asb.Mesh` (any closed mesh), and `asb.SparBox` (what fills a wing between two spars: a fuel tank). Each has a volume, mass properties, a mesh, and a signed distance, and is drawn. `airplane.mass_properties()` includes their masses; the aerodynamics, `closed_surface()`, and the exports to AVL, XFLR5, and OpenVSP leave them out.
- **Smooth surfaces between cross-sections:** `Wing(loft="smooth")` and `Fuselage(loft="smooth")` run through every cross-section along cubic curves (a cubic Hermite interpolation whose tangent at a cross-section is the mean of the slopes on both sides, weighted by their squared lengths; it stays near the straight line for any spacing, also at a step), with no crease at the cross-sections, and each point depends on the 4 nearest ones. `WingXSec(crease=True)` and `FuselageXSec(crease=True)` keep the surface straight next to a cross-section, and the curves beyond meet it tangentially: a blended winglet given by 5 cross-sections is then within 1.1 mm of its true shape, and 19 mm off without the creases. The root of a symmetric wing is an end of the curve. The analyses, meshes, drawings, and exports see 4 straight pieces per part between two cross-sections (`subdivide_sections()`, which follows the curve), and a `spanwise_resolution` counts per part of the curve, but at least 4; span, areas, volumes, the mean aerodynamic chord and its position, and the mass, center of gravity and inertia of the inside (`mass_properties(density=...)`) are those of the curve, converged to rounding (Gauss quadrature with 16 points per part); so `volume()` is `mass_properties(density=1).mass` to rounding, and both are the volume inside the surface of `signed_distance()`, also at the root of a symmetric wing (within 4e-13 of an independent integral of that surface, on winglets with one or two airfoils, and fuselages of ellipses). The skin and the line of `mass_properties()` are those of the pieces. Against the first version of smooth lofts, on a winglet of 4 cross-sections: `volume()` -1.1e-3 to -1.9e-3 (it integrated the blended size of the cross-sections), `mass_properties(density=1)` +2.5e-4 (-4.1e-4 with the root cut: it was that of the pieces); on a bent fuselage of 5 cross-sections, `volume()` unchanged and the mass +7.5e-3 (an ellipsoid of 7: +2.4e-3); span, areas, the mean aerodynamic chord and its position by up to 1.5e-9, and a fuselage's wetted area by 1.5e-8 (5 points per part). A smooth fuselage's cross-sections have the area of `xsec_area()`, and in `mass_properties()` the second moments of its polygons of 360 points; the straight parts beside a crease are as in a straight fuselage, whose `volume()` and mass differ by those polygons (5e-5). In an optimization, `volume()` and `mass_properties()` of a smooth wing add terms in the number of cross-sections only, from moments of the airfoils kept as numbers: per call, a volume and a center-of-gravity constraint are 11 to 140 times faster, their Jacobian 30 to 380 times, the Hessian 26 to 300 times (a wing of 3 cross-sections, one airfoil or two). `signed_distance()` of a smooth part is exact: where it curves, for the surface the pieces approach (they differ from it by about 1/n² for n pieces), and next to a crease, for the straight loft's ruled surface (around a curved interval, it needs one airfoil or Kulfan airfoils, and raises a `NotImplementedError` otherwise), with exact first and second derivatives in every array library, and `split_ends` works; three boxes in a smooth fuselage solve from 10 of 10 first guesses at 0.13 s per iteration, and with 32 pieces between two cross-sections instead, from 7 of 10 at 0.36 s. The default, `loft="straight"`, gives the same numbers as before, bit for bit, at no cost: the same formulas, and in an optimization the same graph. With 7 cross-sections of an ellipsoid of revolution, the smooth loft's volume is 12 times closer to the ellipsoid's than the straight one's. OpenVSP files get the pieces, not tangents: how OpenVSP scales the strengths of its tangents is not documented.
- **`Fuselage(symmetric=True)`** gives a fuselage a mirror image, as for a wing: a nacelle on each side. It raised an error.
- **One closed surface of the airplane:** `airplane.closed_surface()` joins the wings and fuselages into one closed mesh of triangles, for CFD, 3D printing, or a neural surrogate, and writes it as STL, OBJ, PLY, GLB, or VTP. Its points have derivatives by the airplane's dimensions in PyTorch, JAX, and `Opti`. It needs `manifold3d`, now in `aerosandbox[full]`.
- **Does it fit?** `signed_distance(points)` of an `Airplane`, `Wing`, `Fuselage`, or `Propulsor`: how far points are from the surface, negative inside. As a constraint, it packs batteries and spars into an airplane, or keeps propellers clear. See the guide "Does it fit?". The distance to an airplane is the smallest of its parts', with a kink where two parts are equally near: to keep things away, constrain each part, as `Airplane.signed_distance()` shows.
- **The halves of a symmetric wing meet at its root** (one whose root is on the XZ plane): `mesh_body()`, `volume()`, `signed_distance()`, mass properties, and `closed_surface()` cut the root's cross-section by the plane of symmetry, each point moved along the first section's span onto y = 0. Before, the root lay in the plane across that span, so with dihedral the halves overlapped above and left a gap below (up to 3.6% of the root chord on a 35° V-tail), and signed distances near the root had wrong signs. The twist at the root keeps its meaning (about the first section's span, as in AVL), so the analyses and the exports are the same, bit for bit; without root twist, the skin is that of the same wing drawn from tip to tip. A smooth loft that curves at its root is cut there as its straight pieces are: over the first of them, in `signed_distance()`, `volume()` and `mass_properties()` too. **A skin that folds over** beside a sharp kink in dihedral (a section shorter than about half the airfoil's thickness, such as a short transition panel of a winglet, or a smooth loft's bend of a small radius) makes `volume()` and `closed_surface()` raise a `ValueError` that names the wing, the section, and how long it needs to be; `mesh_body()`, the drawings, and `signed_distance()` warn.
- **Glides in `Trim`:** `asb.Trim(..., thrust=0)` finds the flight path angle, `trim.flight_path_angle_deg`, instead of taking it: a glide, or, with another thrust (also an array), a climb or descent. With numbers, it is one solve, with exact derivatives; with `opti=`, one more unknown. Before, this took a variable and `opti.subject_to(trim.thrust == 0)`, or a loop of trims.
- **`Trim` ends at the trim itself:** its solver stops on the size of the errors, which left a weak control (an elevator at a low Reynolds number) up to 3e-6 degrees from the trim on our test airplane, and 6e-5 on another; one last Newton step, with no extra run of the analysis, leaves about 2e-8. So derivatives of a trim by differences agree with those of PyTorch and JAX, which differentiate the trim's equations.
- **A `Trim` of many speeds, of which some have no trim,** raises `Trim.TrimError` (a `RuntimeError`, as before), whose message lists them, and whose `trim` holds the trims of the others, with NaN for these.
- **Static margin over a range of angles of attack:** `trim.get_static_margin(alpha_step_deg=2)` is `-ΔCm/ΔCL` between 2 degrees below and above the trim. At Reynolds numbers below about 100,000, lift curves can jump, and the local margin (`trim.static_margin`, unchanged) can change sign between nearby speeds.
- **A variable equal to a formula:** `opti.variable(equal_to=formula)` adds a variable with the shape and value of the formula, and the constraint that they are equal. A result that many parts of a model share then makes a smaller problem: see the guide "Speed up a solve".
- `asb.mass_properties_of_rod(mass, start, end)`: a slender rod between two points.
- **A day's solar energy on a panel for optimizers:** `power_solar.solar_energy_per_day()` integrates `solar_flux()` over a day between the times where the sun rises and sets on the panel and on the horizon, found in closed form, with Gauss quadrature between them (within about 1e-8 of a fine sampling; 3e-6 at most). A sum of samples has kinks in the latitude, day, tilt and azimuth wherever such a time passes a sample; this has none. Use `solar_flux()` where you need the time series, as for a battery.
- **Battery cells:** `aerosandbox.library.power_battery.BatteryCell` gives a lithium-ion cell's voltage, heat, and the rates of its state of charge, temperature, and RC voltages, from an equivalent circuit (open-circuit voltage, series resistance, RC pairs) whose resistances follow the temperature, with a lumped heat balance. The states go into `opti.constrain_derivative()`, and the pack's voltage and resistance into `motor_propeller_battery_performance()`. `LG_M50` is an example cell, fitted to measured discharges (`studies/BatteryCellFits`).
- **Wave drag of the whole airplane:** `airplane.closed_surface().wave_drag_area(mach)` is the zero-lift wave drag area D/q (m²) by the supersonic area rule, for Mach 1 and above, from the triangles of the closed surface (no slices), with exact derivatives in PyTorch, JAX, and `Opti`. Against NASA TN D-3163's bodies, it is within 10% at Mach 1.2 and 20 to 30% high at Mach 2, as linear theory is. The flat ends of fuselages are open, as in Harris's program: the body continues with the area of its end to infinity, which gives the base's term of slender-body theory and leaves out the base drag, as measured wave drags do; a nacelle with an area at both ends is open at both.
- **Dynamic modes for constraints:** `get_modes()` gives the phugoid, the short period, and the Dutch roll a `"natural_frequency"`, and their `"damping_ratio"` comes from the same quadratic factor of the characteristic polynomial, s² + 2ζω s + ω². Both are smooth (C∞) also where a mode starts or stops to oscillate, where the eigenvalues have a kink of infinite slope; so an optimizer can hold a damping ratio of 1, or move through it. The roll subsidence and the spiral are each a root, smooth while it stays real. In an optimization, which eigenvalues make which mode is decided at the initial guess, and holds. The eigenvalues stay, for analysis.
- **Failure indices for constraints:** `get_failure_indices()` of all sections gives each index for each case, along a new last axis: for each sign of each load (a moment that changes sign must be carried both ways), and for each point of the section where the stress can be largest, such as each corner of a box. Each case is smooth, and their maximum, `np.max(index, axis=-1)`, is the index of 4.x, to the last bit, for reports. `opti.subject_to(index <= 1)` constrains all cases. That maximum has a kink where a load changes sign, so constraints on it could stall an optimizer, for example at a station where the torque passes zero.
- **The V-n diagram for constraints:** `flight_envelope()` of FAR 23 gives `"n_max_cases"` and `"n_min_cases"`, the load factors of the maneuvers and the gusts at each corner of the envelope, and where a falling gust line meets the stall line. A structure that carries each of them carries the envelope. Each is smooth and exact; which branch of the envelope it is on, such as whether stall limits it, is decided at the initial guess, and holds: such a branch is never below the true load factor. `"n_max"` and `"n_min"` stay, for reports and plots, within 0.02 of the envelope. A held branch can be far on the safe side at the solution: compare the cases with those of `flight_envelope()` with the solution's numbers, and if they differ, build the problem again from the solution.
- **Choices that a model holds,** such as the names of the modes of `get_modes()`, the branches of FAR 23 and which way a wing runs, are made where the solver starts: at the initial guess of the `Opti` as it is when the model is built, also for formulas made before an `opti.set_initial()`. If the initial guess or a parameter changes after that (also by `parameter_mapping`, `solve_sweep()` or `solve_multistart()`), `opti.solve()` warns before it starts of each choice that is another one there: set the initial guess first, or build the problem again in a new `Opti`. `np.interpolate_cubic()` holds no choice: in an `Opti` and under tracing, each point takes its piece of the spline where it is, at each evaluation (exact, and C2 across the knots); it took the piece at the values that its formula was made with.
- **Where NeuralFoil's drag overflows** (an extreme airfoil at a large angle of attack), a zero times its infinite drag is 0, as in NeuralFoil 0.4.7: the other outputs, and all derivatives of a model that does not use the drag, stay finite, in optimizations too. They were NaN. `np.blend()` at a weight of exactly 1 or 0 gives the one value, also if the other is infinite or NaN; so where the flow is all separated, `get_aero_from_neuralfoil()` gives the drag of separated flow, not NaN.
- `asb.AeroSandboxFutureWarning`, the warning of 4.6 about what changes in version 5, stays as a class that nothing raises, so that filters of it written for 4.6 still work.

### What can change a model without an error

To find these, compare the number of constraints (`opti.ng`) and the objective with 4.4 and with this version. `opti.ng` now also counts constraints in which no variable is left, such as `0 * x <= 1`.

- **`aero["F_g"][0]` of a batch of flight conditions is the vector of the first one.** It was the x-components of all. Write `aero["F_g"][..., 0]`. The same holds for the other vectors of the results, and for those of each wing and fuselage, such as `aero["wing_aero_components"][0].F_g`. `dyn.add_force(*aero["F_w"], axes="wind")` for a trajectory of exactly three points passes its three vectors without an error: write `dyn.add_force(*np.unstack(aero["F_w"], axis=-1), axes="wind")`.
- **`A[0]` of a matrix `A` is a row.** It was one element. The same goes for `A[-1]` and `A[1:]`. For one element, write `A[0, 0]`.
- **`A * x`, for a square matrix `A` and a vector `x`,** multiplies each column by an element of `x`, as in NumPy. It was each row. The same goes for `+`, `-`, `/`, and comparisons. For the old result, write `A * x[:, None]`. If the matrix is not square, this is an error now. `A @ x` stays.
- **`x @ x.T` of a vector is a number.** It was a matrix: write `np.outer(x, x)`.
- **The order of the elements** of `opti.x`, `opti.g`, and their limits and dual variables follows NumPy, with the last axis fastest. CasADi counted along columns. These are always vectors now, also with one element.
- **A value in `opti.solve(parameter_mapping=...)` or `opti.solve_sweep()` holds only for that solve.** The parameter kept it before, so later solves used it, too. To change it for good, use `opti.set_value()`. `opti.value()` and `opti.debug` give the values of the last solve.
- **`s_ref`, `c_ref`, and `b_ref` of an airplane follow its geometry,** unless you set them. They were computed once, when the airplane was made. If you change a wing afterwards, the coefficients now refer to the new shape. Airplanes from old files keep their values.
- **What follows from the inputs of an object is computed where it is used:** the area, mass and stiffnesses of a section, the default `xyz_ref` of an analysis, the beam of `AeroelasticAnalysis`, and the data of an `InterpolatedModel`. They were computed once, when the object was made, so a change of an input after that did not reach them, and derivatives through the object, as in `jax.grad(f)(section)`, missed them, without an error. Results without such changes stay the same, to the last digit.
  - `area`, `mass_per_length`, `EI`, `EI_chordwise`, and `GJ` of `TubeSection`, `BoxSection`, `IBeamSection` and `SkinSection`, and `enclosed_area` of `SkinSection`, follow the dimensions and materials, and can't be set. `Material.transverse_modulus`, `web_material` of a box or an I-beam, and `web_thickness` and `panel_width` of a `SkinSection` follow `elastic_modulus`, `cap_material`, `skin_thickness`, and the chord, unless you give them.
  - `VortexLatticeMethod`, `AeroBuildup`, `LiftingLine`, `NonlinearLiftingLine`, `AVL` and `AeroelasticAnalysis` without `xyz_ref` use `analysis.airplane.xyz_ref`, also when you replace `analysis.airplane`.
  - `AeroelasticAnalysis` makes its beam from its inputs as they are in `run()`, `get_divergence_speed()` and `get_flutter_speed()`, so that a change of `EI`, `mass_per_length`, or the airplane reaches them.
  - `InterpolatedModel.x_data`, `y_data` and `x_data_coordinates_values` follow `x_data_coordinates` and `y_data_structured`, and can't be set.
  - Files and pickles of earlier versions load without these values. A `SkinSection` of before 5.0 did not keep `x_over_c_start` and `x_over_c_end`, so one from such a file raises an error when used: make it again.
- **Several local optima:** the solver may end at another one, sometimes much better or much worse, since it sees its variables in another order, and rounds differently. This often happens with the shape of an airfoil. Compare the results from several first guesses, for example with `opti.solve_multistart()`.
- **The dual variable of `opti.bounded(a, x, b)`** is one number for each element of `x`: positive at the upper limit, negative at the lower one. It was two numbers.
- **`NonlinearLiftingLine.run()` with `opti=`** adds its equations to that problem. It used to solve the problem.
- `a += x`, for an array of numbers `a` and a variable `x`, makes a new array. Other names of the old one then contain NaN, or, if it contains integers, the old values.
- **Copies share nothing that can change.** `copy()` was shallow, so changing the chord of a cross-section of a copied wing changed the original, too. The objects that `translate()`, `subdivide_sections()`, and `deform()` of wings and fuselages, `normalize()` and `set_TE_thickness()` of a `KulfanAirfoil`, and `2 * mass_props` return shared airfoils, arrays, or options with the original. Now their lists, dictionaries, NumPy arrays, and AeroSandbox objects are copies, too. Variables of an `Opti`, tensors of PyTorch (with their gradients), and arrays of JAX stay the same, so a copy is part of the same problem. `deepcopy()` is now the same as `copy()`, with a `DeprecationWarning`, and will go.
- **An analysis keeps the airplane as it was when you made the analysis.** `analysis.airplane` is a copy, with its parts placed in airplane axes; it was the airplane itself. So a change to your airplane after you make an analysis, such as a new chord or `xyz_ref`, does not reach that analysis, and its results are those of the old airplane, without an error. Change the airplane first, and make the analysis after. (A change to the `op_point` that you gave still reaches it.)
- **Placed parts know their parent's mirror image:** a fuselage, propulsor, or wing that is a part of a symmetric wing has a mirror image unless it says `symmetric=False`. (Before, parts could not have parts.)
- **A wing whose cross-sections run toward -y is no longer upside down.** Positive twist is nose-up, the camber is up, and a positive flap deflection moves the trailing edge down, whatever the order of the cross-sections: each wing's axes point the way that it runs from its first cross-section to its last, or the opposite way if that is toward -y (for a fin, downward). So a left wing given from root to tip is the left half of a symmetric wing, and a fin is the same drawn upward or downward. In 4.x, such a wing had its twist, camber and flaps upside down: a script that gave a left wing the opposite twist, or an upside-down airfoil, to make up for it now gets the wrong wing. AVL, XFLR5 and OpenVSP files get such wings from their other end.
- `sol(x)` gives the initial guess of a variable that the problem does not use. It was NaN or an error. `opti.check()` lists such variables.
- **The damping ratio of a mode that does not oscillate** (`get_modes()`, for the phugoid, the short period, and the Dutch roll) is that of its two real eigenvalues, p / (2 √q): above 1 if both are stable, and NaN if one of them is unstable (q < 0). It was 1, or -1 for an unstable one. A constraint such as `damping_ratio >= 0.3` holds as before, but from an initial guess with q < 0 the solve now stops at once with `Invalid_Number_Detected` (it stopped with `Infeasible_Problem_Detected`); one such as `damping_ratio <= 1` now means what it says. In an optimization that moves two eigenvalues of different modes until they merge, such as from a statically unstable initial guess toward stability, the outputs of these modes are NaN: start from an initial guess whose modes are of the same kind as at the solution. If all four lateral eigenvalues are real, the Dutch roll is the pair of the two that are neither roll subsidence nor spiral, with the same rules for these as before; in an optimization, the names are decided at the initial guess and stay, also when a mode starts to oscillate.
- **Failure indices have a last axis more,** one entry for each case (see "What is new"). `plt.plot(y, index)` draws a line for each case, and `np.sum(index)` and `np.mean(index)` include all cases. For the old index, write `np.max(index, axis=-1)`.
- **Whether a wing has two halves comes from the initial guess** in `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine` and `AeroBuildup`, and holds while the optimizer moves the geometry, so that the results have no jumps there. A wing whose tip the optimizer moves across y = 0 keeps the layout of its initial guess, and the `Opti` warns after the solve: start from the layout that you want.

### What gives an error now

**Angles in degrees** have `_deg` in their names, so that a name without a suffix is SI (radians for an angle). An old name, as an argument, attribute, key of results, method, or function, raises an error that names the new one. Arguments in degrees, and those after them, are given by name only: `asb.OperatingPoint(atmosphere, 20, 5)` is an error. Values and units do not change, nor do the stability derivatives (per radian), `np.sind()` and its family, or the angles in radians, such as `p`, `q`, `r` and the angles of the `Dynamics` classes. `.asb` files and pickles of 4.x load with the new names, and so do the polar caches of `Airfoil.generate_polars()`. The table is in the guide "Move a script to AeroSandbox 5":

| Version 4 | Version 5 | Where |
|---|---|---|
| `alpha`, `beta` | `alpha_deg`, `beta_deg` | `OperatingPoint` (also its `state`), the point-mass `Dynamics` classes, `get_aero_from_neuralfoil()`, `XFoil.alpha()`, `MSES.run()`, `airfoil_coefficients_post_stall()`, the fits of `library.aerodynamics.viscous`; results of `AVL`, `XFoil`, and `BladeElementMomentum` |
| `alphas` | `alphas_deg` | `Airfoil.generate_polars()` and `plot_polars()`; the attribute of `LiftingLine` and `NonlinearLiftingLine` |
| `twist`, `twist_angle` | `twist_deg` | `WingXSec`, `PropellerXSec`, `Wing.deform()`, `CantileverBeam`; results of `BladeElementMomentum` and `AeroelasticAnalysis` |
| `deflection` | `deflection_deg` | `ControlSurface`, `Airfoil.add_control_surface()`, `high_lift_airfoil()` |
| `control_surface_mappings`, `control_surface_deflection_mappings`, `deflections` | `deflections_deg` | `Wing.set_control_surface_deflections()`, `Airplane.with_control_deflections()`, and the attribute of `Trim` |
| `bank_angle`, `flight_path_angle` | `bank_angle_deg`, `flight_path_angle_deg` | `Trim` |
| `phi` | `phi_deg` | results of `BladeElementMomentum` |
| `alfa` | `alpha_deg` | results of `MSES` |
| `mset_alpha` | `mset_alpha_deg` | `MSES` |
| `sectional_alphas_zero_lift` | `sectional_alphas_zero_lift_deg` | the results of each wing of `AeroBuildup` |
| `rotation_angle` | `rotation_angle_deg` | `Airfoil.normalize(return_dict=True)` |
| `TE_angle()` | `TE_angle_deg()` | `Airfoil`, `KulfanAirfoil` |
| `mean_twist_angle()`, `mean_sweep_angle()`, `mean_dihedral_angle()` | `mean_twist_angle_deg()`, `mean_sweep_angle_deg()`, `mean_dihedral_angle_deg()` | `Wing` |
| `sweep` | `sweep_deg` | `oswalds_efficiency()`, `optimal_taper_ratio()`, `CL_over_Cl()`, `mach_crit_Korn()`, `Cd_wave_Korn()`, `Cd_wave_e216()`, `Cd_wave_rae2822()` |
| `angle_of_attack`, `gaussian_pitch()`, `linear_ramp_pitch()` | `angle_of_attack_deg`, `gaussian_pitch_deg()`, `linear_ramp_pitch_deg()` | `library.aerodynamics.unsteady` |
| `flap_deflection_angle` | `flap_deflection_angle_deg` | `mass_wing()` and `mass_wing_high_lift_devices()` of `library.weights.torenbeek_weights` |
| `latitude` | `latitude_deg` | `library.power_solar` and `library.winds` |
| `panel_azimuth_angle`, `panel_tilt_angle` | `panel_azimuth_angle_deg`, `panel_tilt_angle_deg` | `solar_flux()` |
| `solar_elevation_angle()`, `solar_azimuth_angle()`, `declination_angle()` | `solar_elevation_angle_deg()`, `solar_azimuth_angle_deg()`, `declination_angle_deg()` | `library.power_solar`; also the argument `solar_elevation_angle` of `airmass()` |
| `alpha_0`, `alpha_1`, ... | `alpha_deg_0`, `alpha_deg_1`, ... | the table of `find_airfoils()` |

**Changes through `airplane.wings`:** `airplane.wings`, `.fuselages`, `.propulsors`, and the new `.volumes` are tuples of read-only copies of the parts, placed in airplane axes, also for airplanes without frames. They were the lists that you gave. So `airplane.wings.append(wing)`, `airplane.wings[0] = wing`, and `airplane.wings[0].xsecs[1].chord = 2` raise an error that says what to do: change the parts as given, in `airplane.parts` (in the order wings, fuselages, propulsors, then `parts=`) or through your own names for them, as in `airplane.parts.append(wing)` and `airplane.parts[0].xsecs[1].chord = 2`. Setting `airplane.wings = [...]` still replaces all wings. `asb.Airplane(wings=..., fuselages=..., propulsors=...)` works as before, and files of 4.x load into `airplane.parts`. `get_spanwise_loads(wing)` takes a wing as given, or any placed copy of it.

**The shapes of arrays**

- **Results with one element stay arrays,** such as `sol(x)` for a variable from `n_vars=1` or `init_guess=[3]`, and `sol(aero["CD"])` at an angle of attack `alpha=np.array([5])`. So `f"{sol(x):.2f}"` and `float(sol(x))` fail. Write `sol(x)[0]`, or make the variable a number.
- Vectors have one dimension: write `x` for `x[:, 0]`, `x[0]` for `x[0, 0]`, and `1` for `x.shape[1]`.
- An array of shape `(n, 1)` with one of shape `(n,)`, such as `np.reshape(x, (-1, 1)) * y`. NumPy combines all pairs, but CasADi went element by element. Write `x * y` for elements, or `x[:, None] * y[None, :]` for pairs.
- `np.concatenate((s, x))` with a number `s`: write `[s]`.
- The failure indices of `get_failure_indices()` have a last axis more, one entry for each case, so `f"{index:.2f}"` and `float(index)` fail for a section of one station, and so does `index * w` with `w` of the shape of the stations, unless it has as many elements as there are cases. Write `np.max(index, axis=-1)` for the worst case.
- `numpy.array([x, y])` with plain NumPy: write `np.stack([x, y])`, or use `aerosandbox.numpy`, where `np.array([x, y])` works.
- Writing into a part of an array: `A[0][1] = 5` must be `A[0, 1] = 5`. The same goes for `out=`, `np.copyto()`, `np.put()`, `np.putmask()`, `np.place()`, and `np.fill_diagonal()`.

**The names of arguments** are those of NumPy, also for arrays of numbers. Of ours, these are gone: `np.where(condition=, value_if_true=, value_if_false=)`, `x=` in `np.sum()`, `np.mean()`, `np.prod()`, and `np.cumsum()`, `A=` in `np.linalg.solve()` and `np.linalg.inv()`, and `newshape=` in `np.reshape()`. `np.linspace(num=5)` needs its limits. If you leave out the names, the calls work in both versions.

**Airplanes and airfoils**

- `NonlinearLiftingLine.run()["CDi"]`: write `"CD_induced"`. `LiftingLine.run()["wing_aero"]`, which held all wings together: write `"wing_aero_components"`, a list with one for each wing. `AVL.run()["Xnp"]`: write `"x_np"`. Each old key raises a `KeyError` with the new one.
- `opti.derivative_of()` and `opti.constrain_derivative()` of an array with two or more axes need `axis=`, the axis of time. They took the last one.
- `NonlinearLiftingLine.run()["CDp"]`: write `"CD_profile"`. `"CDp"` is the derivative with respect to the roll rate, as in the other analyses.
- `airfoil.TE_thickness()`: write `airfoil.TE_thickness`, as for a `KulfanAirfoil`.
- Misspelled arguments of `Wing`, `Airfoil`, and `get_kulfan_coordinates()`, such as `Wing(symetric=True)`. They were ignored, with a warning.
- The methods `span()`, `area()`, and `mean_aerodynamic_chord()` of a wing no longer take a vector as a chord, not even with one element. (`AeroBuildup` never did.) With `_sectional=True`, they return arrays, not lists.
- Misspelled options in `analysis_specific_options`, such as `{asb.AVL: {"chordwse_resolution": 12}}`. They were ignored, with a warning.
- `Airplane.with_control_deflections()` with a name that no control surface has, such as a typing error. In 4.5, this was a warning.
- `high_lift_wing()`, if the formulas of the wing do not show that the dihedral angle of its last section is fixed, or if this section has no size at the initial guess.
- Six modules that no project used are gone: `aerodynamics.aero_3D.linear_potential_flow` (unfinished), `visualization.carpet_plot_utils`, `dynamics.utilities.lti_systems`, `geometry.airfoil.default_airfoil_aerodynamics` (use `Airfoil.get_aero_from_neuralfoil()`), `tools.sympy_interactive`, and the script `geometry.airfoil.airfoil_database.utils.convert_all_files_to_ascii`.

**Values of variables**

- A check of inputs such as `if np.any(x < 0): raise ...`. For variables, it was skipped, since `np.any()` and `np.all()` returned False. Write `if np.is_number(x) and np.any(x < 0):`.
- `opti.subject_to(x)` without a comparison is a `TypeError` on this line. It was a `RuntimeError`.
- `opti.subject_to(-1 <= (x <= 1))`. Write `opti.bounded(-1, x, 1)`.
- A variable of another `Opti` in a formula is an error in `opti.solve()`, which names the line of the variable. It was an error in `opti.subject_to()`.

**`Opti` is a class of our own.** It no longer inherits from `casadi.Opti`, so CasADi's changes to that class no longer change it. These names stay: `opti.debug`, `set_initial()`, `set_value()`, `value()`, `initial()`, `bounded()`, `dual()`, `x`, `f`, `g`, `p`, `lam_g`, `lbg`, `ubg`, `nx`, and `ng`. These are gone:

| Gone | Instead |
|---|---|
| `opti.solver(...)`, which had no effect | `opti.solve(options=...)` |
| `opti.callback()` | `opti.solve(callback=...)` |
| `opti.stats()`, `opti.return_status()` | `sol.stats()`, or `opti.debug.stats()` after a failed solve. Both have `"return_status"`. |
| `opti.copy()`, `copy.copy(opti)` | Make the problem again, for example in a function that returns it. |
| `opti.solve_limited()` | `opti.solve(behavior_on_failure="return_last")` |
| `opti.value_parameters()`, `opti.value_variables()` | `opti.value(p)` for a parameter `p`, and `opti.initial()` |
| `sol.value_variables()`, `sol.value_parameters()`, as in `opti.set_initial(sol.value_variables())` | `opti.set_initial_from_sol(sol)` to start from a solution, and `sol(p)` for the value of a parameter `p` |
| `opti.to_function()` | A function that returns `opti.solve({p: value})(x)` |
| `opti.set_domain()` | IPOPT has no integer variables: solve once for each integer, for example with `opti.solve_sweep()`. |
| `opti.advanced`, `opti.np` | - |

`opti.set_initial()` takes variables, `opti.set_value()` takes parameters, and both take their elements, such as `x[0, 1]`, but no formulas, such as `2 * x`.

**Code that uses CasADi**

- Variables have the methods of NumPy's arrays, not those of `casadi.MX`: write `x.size` for `x.numel()`. `isinstance(x, casadi.MX)` is false for them: to leave out what has no variable in it, ask `np.is_symbolic(x)`. CasADi's own functions, such as `casadi.vertcat(x, y)`, still take them.
- `opti.casadi(x)` gives a matrix of CasADi, and `opti.array(expression)` turns one into an array.
- `aerosandbox.numpy` no longer takes the type `casadi.SX`. `np.quad()` and `np.solve_ivp()` take a function, not an expression of CasADi.
- CasADi does not take our `Opti` in place of its own, as in `casadi.Opti.value(opti, x)`, and `isinstance(opti, casadi.Opti)` is false.
- `np.is_casadi_type(x)` is now `np.is_symbolic(x)`. The old name still works in this version, with a warning.
- The modules `determine_type`, `logicals`, `conditionals`, `arithmetic_monadic`, `arithmetic_dyadic`, and `linalg_top_level` of `aerosandbox.numpy` are gone. Import from `aerosandbox.numpy`.

### Numbers that change

- `np.round()` and `np.around()` of a variable round halves to the even number, as NumPy does: 2.5 becomes 2. `np.round()` rounded them up, so 2.5 became 3.
- `AeroBuildup` computes fuselages whose cross-sections change their proportions, such as from a circle to a flat ellipse, with a more exact volume. Others keep their results.
- **`Wing.volume()` is the exact volume of the wing's skin**, the straight loft of the airfoils' own points (which `mesh_body()` and `closed_surface()` draw at their own resolution: 1.3e-3 less in volume for `mesh_body()`'s defaults on a wing of naca2412 airfoils), with its root cut by the plane of symmetry: equal to `mass_properties(density=1).mass` to rounding. Before, it was a formula of the airfoils' areas, exact only for a section between two parallel cross-sections of one shape. Wings with twist that varies, kinks in dihedral, or different airfoils change by about 1e-4 to 1e-3: the glider and transport of the tests by -3e-4 and +4e-4, a gull wing +4e-4, the sample airplanes' main wings -1.9e-4 (trainer.avl) to -1.0e-3 (glider.xml); a V-tail of 35° with -2° of incidence by -3.9e-3 (its root's cut); and a tail between flat plates and a diamond airfoil by +45% (the formula took the mean of a plate and an airfoil as zero). `mass_properties()` changes only by the root's cut (up to -3.9e-3 on that V-tail). For a smooth loft, the curved sections' volumes are those of the curve (see "Smooth surfaces between cross-sections").
- **A wing's airfoils join by their x/c, in every array library.** Where a wing's airfoils differ, each side (upper, lower) of each is taken at the union of all their x/c on that side, by linear interpolation (beyond its ends, its end point): an airfoil of points is piecewise linear in x/c, so each keeps its own shape and area exactly, and airfoils of the same sampling (NACA, Kulfan) join their own points. Before, different airfoils were all resampled to 100 points per side (which cut their corners: areas -1.2e-4 to -2.2e-4), and so were equal ones where their points were not numbers: under JAX (whose trees rebuild each airfoil) and for Kulfan airfoils of unknowns, `volume()` and `mass_properties()` took another formula than with numbers (a smooth wing's volume 1.8e-4 off, a straight one's too); now they agree to rounding, with derivatives. Wings with one airfoil are unchanged, bit for bit. Volumes of wings with different airfoils change, mostly as the points that meet move from equal fractions of the length along the outline to equal x/c (3 cross-sections): naca2412 with naca0012 +3.3e-4, the same as Kulfan airfoils +1.2e-4, sd7037 with e423 +3.5e-3. Coordinate airfoils whose x/c are traced by `jax.jit()` cannot be joined, and raise a `NotImplementedError`, as before. In an optimization, the inside of a straight wing's `mass_properties()` comes from moments of the airfoils kept as numbers, with as many terms as sections whatever the number of points (the same numbers to rounding): per call, a center-of-gravity constraint and its Jacobian and Hessian are 25 to 70 times faster than before (a wing of 3 cross-sections, one airfoil or two).
- Between two airfoils with the same points but different names, such as a NACA 2412 and a copy of its coordinates named "tip", the loft between them, in `subdivide_sections()` and the analyses, keeps all their points, blended point by point as between equal airfoils. Before, both were resampled to 100 points per side (199 points instead of 399): on a tapered wing of 3 cross-sections with the copy in the middle, `AeroBuildup` gives `CL` -6.8e-5, `Cm` +6.0e-5 and `CD` -7.5e-5 relative to before.
- **Fuselages' superellipses are exact.** `FuselageXSec.xsec_area()` is width * height * gamma(1 + 1/s)^2 / gamma(1 + 2/s), with Lanczos's gamma function, which works in every array library and in an `Opti`, also with the shape as a variable, smoothly for every s > 0; it was a fit, within 0.02% for s >= 1 (areas change by -1.3e-4 to +1.3e-4 for shapes 1.5 to 10, and -1.5e-3 at 0.7; circles and diamonds keep theirs). `Fuselage.volume()` is exact between cross-sections of different shapes, with the mixed term gamma(1 + 1/s0) gamma(1 + 1/s1) / gamma(1 + 1/s0 + 1/s1); it took the mean of the two shapes' areas, 0.3% low from shape 2 to 3, and 4% from 2 to 100. The inside of `mass_properties()` (its `density`) is in closed form, in Beta functions of the shapes, for straight and smooth lofts, within 2e-14 of a quadrature of the surface; it was that of polygons of 360 points: masses change by +5e-5, the inertia about the axis of a round fuselage by +1.0e-4, and others by +4e-5 to +1e-4 (and by up to 5e-3 between very different shapes). It is 12 times as fast for numbers, and in an optimization, its Hessian about 100 times. The skin (`areal_density`) keeps the polygons. `AeroBuildup` of our test airplanes with round fuselages gives the same results, bit for bit; that of the XFLR5 glider, whose body becomes shape 12.09 in place of 12.07, a CD 2.7e-6 higher.
- A wing with `symmetric=False` whose two tips are both variables gets the finer strips of a wing with two halves, whatever its initial guess. If it lies on one side of the airplane, its results change slightly (in our test, by up to 0.6%).
- A wing with `symmetric=False` whose two tips are both variables has two halves, or one, as its initial guess says, and keeps that while the optimizer moves it (as the sign of its span does). Before, the analyses blended the formulas of both cases, which jumped as a tip passed y = 0.
- The solid cores of the vortices in `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine` and the wakes of `AeroBuildup` are smooth: within a core, the velocity falls by the smooth step S(q) = 1 / (1 + exp(1/q - 1/(1-q))) of q = (distance / radius)^2, in place of Rankine's q, whose slope jumped at the edge of the core. Outside of the cores, all is as before, to the last bits. Results change only where a vortex of another wing passes within a core of a control point: for a strut whose quarter chord crosses that of a wing, CL by -0.06% to -1.6% in our tests, and a fin that slides along a wing ripples twice as much (CL by 0.014 against 0.006, out of 0.54). Where a core had two radii, such as the distances to both edges of a strip, it ends smoothly at the smaller one, in place of their minimum.
- `Cl_max_airfoil()` and the stall margins of `get_spanwise_loads()` take the exact maximum of NeuralFoil's lift from 0 to 25 degrees. One run of NeuralFoil gives the lift at the whole degrees with its slope along the angle; every local maximum of these samples, the ends included, and every interval where the slope changes sign is a candidate, so a peak between two samples is found too (NACA 4412 at Mach 0.6 and a Reynolds number of 42,100 was 3% low); Halley steps that only climb, with the lift's first three derivatives along the angle, then find each maximum to the rounding of the lift, and the largest one counts. So the angle of stall is no longer a whole number of degrees, and `Cl_max` no longer kinks or jumps where the best sample changes; it keeps the kink where two maxima of the lift are equal, which belongs to the maximum. Two maxima within 1 degree of each other are both found where the slope changes sign between them; a hump that leaves the slope at both neighbouring samples unchanged in sign can still be missed. `Cl_max` is up to 0.017 higher than the best sample (E387 at a Reynolds number of 1e5; mostly 0.0005 to 0.005), and up to 0.031 where the samples ranked two peaks wrongly (NACA 23012 at 52,710: 0.9647 at 8.7 degrees, not 0.9336 at 25). No maximum is below its best sample. In an `Opti`, the angle of the maximum is solved with numbers at each evaluation and gets exact first and second derivatives from the implicit function theorem; the candidates are held from the initial guess. In an optimization, each evaluation starts each held candidate from its angle at the last one, so it takes one or two runs. It takes longer than in 4.5, which took the best sample: about 3.5 times for one airfoil (8.9 ms against 2.6 ms), 5 times for 20 Reynolds numbers at once, 2 times for the stall margins of `get_spanwise_loads()`, and 2.3 times per iteration of an optimization with 8 of them; an optimization with one call for a vector of 8 takes less than 4.5 with 8 calls (16 ms against 23 ms per iteration).
- How well two wings are joined, such as a wing and its winglet or strut, changes smoothly with the gap and the overlap of their chords, with its derivatives: it is exactly full where an end lies on the other wing, falls by a smooth step to nothing at a gap of 10% of the chord, and is as full near a cross-section between two sections of a wing as elsewhere along it. The straightened lifting lines no longer jump where a strip is equally near two parts. Whether the offset between their lifting lines counts, as for a strut, fades by a smooth step between angles of 60 and 90 degrees. Results of joined wings change slightly: a strut that meets a wing tip end to end has CL 1.4% lower (0.4678 against 0.4743, nearer the 0.4651 of a fine mesh), and 0.9% higher at a gap of 3 cm. Wings drawn as two panels still give the symmetric wing's results to rounding errors.
- Where a strip of `VortexLatticeMethod`, `LiftingLine` or `NonlinearLiftingLine` is more than 3 times as wide as its neighbor, such as where two sections of very different spans meet, its control point moves a little toward the middle of the strip (with a neighbor 4 times as wide, from 18.75% to 20.8% of the width). The limit that keeps it in its strip now sets in smoothly; it had a kink at 5 times. Cosine and even spacing within a section stay as they were.
- **The bound vortices of `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine` and `AeroBuildup`'s wakes had a core about 7e-5 m wide, whatever the size of the airplane** (since 2021): it smoothed an area, about twice the squared distance from the vortex, by `vortex_core_radius`, a length. So panels shorter than about 3e-4 m lost part of their own influence, and small wings and fine chordwise meshes gave too much lift: a rectangular wing of aspect ratio 8 and 2 cm chord had CL 1.4% too high with 30 cosine-spaced panels along the chord, one of 10 cm 0.23% with 200. Now the core is `vortex_core_radius` wide, and that wing has CL 0.40168 at any chord from 2 cm to 10 m and with 10 to 200 panels. With the change of the solid cores in the next entry, our test airplanes change by 1.2e-6 relative or less.
- **`VortexLatticeMethod` puts a chordwise node on each hinge line**, deflected or not: the node of `chordwise_spacing_function` nearest to the hinge moves onto it, and those between it and the leading and trailing edges (or the node of another hinge) move in proportion, so that a deflection acts on whole panels. Before, the panel that a hinge crossed was deflected in part, so the slope of the results by the hinge's place jumped at each node (of CL, from -0.48 to -0.71 per unit of x/c on a test wing); now it is smooth. In an optimization, which node moves is decided at the initial guess, and holds; without one, at each run, so a sweep of the hinge steps where the nearest node changes: with 10 panels, by up to about 0.7% in CL and 2% in Cm near the trailing edge, within the mesh's own error (80 panels differ from 10 by 3 to 5% in CL and up to 11% in Cm). Where a hinge is on a node, the lattice is the same as before to the last bit, and so it is with one panel along the chord, where a hinge still deflects the part of the panel behind it. The solid core of each bound vortex ends smoothly at the nearer of its own bound vortex and the next panel's, from the nodes as they move, in place of the minimum of the two from the spacing (which let the next bound vortex fall inside the core behind a moved node: two flaps 0.02 of the chord apart had a CL 4.6% too low, and it rose and fell with their distance); this changes results only where a vortex of another wing passes within a core. Elsewhere, surfaces at 0 change CL and Cm by up to 1e-4 (0.02% and 0.1% in our tests), as much as the mesh's own error (4 times as many chordwise panels change CL by 1e-5 to 2e-4, and Cm by up to 1.4e-3); deflected ones come nearer to a fine mesh: a flap's CL by +0.4% (an error of 1.8% instead of 2.2%), an aileron's roll by 1% (an error of 3.1 to 3.3% instead of 3.9 to 4.3%). The camber of an `Airfoil` from coordinates is piecewise linear between them, so the slope still has small kinks where a node passes one (about 2% of it on a NACA 4412); a `KulfanAirfoil` has none. Where a hinge is the only geometric variable of an `Opti`, the lattice now moves with it, so its influences are no longer constant, and each evaluation takes 3.5 to 5 times as long (a flap, an aileron and an elevator on 10 by 6 panels per section: the constraints 125-138 ms against 36-42, their Jacobian 251-300 ms against 78-88, the Hessian 797-975 ms against 158-192); where other geometry is a variable too, 0 to 30% longer. Runs with numbers and optimizations with fixed hinges take as long as before.
- The default side gaps of `CDA_control_surface_gaps()` are the 100-norm of 2 mm, 0.6% of the chord and 1% of the span, AeroBuildup's smooth maximum, in place of the largest of them, so that they have no kink where two cross: at most 1.1% wider (where all three are equal; 0.7% where two are), and the same where one is 10% larger than the others.
- The fictitious center of a symmetric wing, which `b_ref`, `span(include_centerline_distance=True)`, `area(include_centerline_distance=True)` and `aspect_ratio("effective")` add, and the gap at the root in `AeroBuildup`, reach from its root's leading edge to the XZ plane, counted outward (toward the tip). It was the cross-section nearest the plane, by |y|, which kinked where an optimizer moved the root across y = 0 (`AeroBuildup`'s Cm by the root's y had the slopes -0.0225 and -0.0331 on either side; PyTorch and an `Opti` gave their mean, JAX one of them). So a root on the other side of the plane, where the two halves overlap, now takes off that overlap, and a cross-section between root and tip that is nearer the plane no longer counts. Wings whose root is the cross-section nearest the plane, on the wing's own side, without both twist and dihedral at the root, keep their results to the last bit. Where the root has both, twist turns it about its leading edge, whose axis the dihedral tilts, so its quarter chord swings off the plane: a root drawn at y = 0 lies 0.7 to 2.4 mm off it at its quarter chord on TN D-5700's wing, the Navion and the JetStar, and 17 mm on the 747's. Measured there, as 4.5.0 and earlier 5.0 builds did (the least |y| of the quarter chords), such a root had a gap that isn't there, and `include_centerline_distance=True` changed the span of a wing whose root is on the plane. Now the root's leading edge counts, so such a span, area and `aspect_ratio("effective")` are 0.05 to 0.06% smaller (a wing with 3° of twist and 7° of dihedral at the root: span 8.0624 m for 8.0673; a 747-sized one: 64.475 m for 64.510), and `AeroBuildup`'s CD 0.03% larger, CL and Cm 0.007% smaller; so do `b_ref` and the coefficients scaled by it, where the airplane takes them from such a wing (our test airplanes: vanilla, trainer.avl, glider.xml, by up to 0.1% in the effective aspect ratio of the glider's fins, whose root is off the plane).
- **A symmetric wing gives the same results drawn on the right or the left, from its root or from its tip.** Its root is the end nearer the plane of symmetry, by the y of the leading edges; where both are as near (to rounding), as for a vertical twin fin, the lower end. In an optimization, it is decided at the initial guess, and holds; the solve warns if the initial guess changes so that the other end would be the root. Before, a wing whose cross-sections run toward -y counted as given from its tip, so a wing drawn on the left, from either end, took its tip for its root: on a wing of 0.3 to 4.5 m with dihedral, twist and a flap, a taper ratio of 2.4 for 0.42, a reference span of -0.52 m for 9.08 m (so `VortexLatticeMethod`'s Cl was -17 times what it is), `AeroBuildup`'s Cm and CD off by 12% and 11%, `AeroelasticAnalysis` clamped at the tip, and `get_spanwise_loads()` summed from the tip. Also `mean_dihedral_angle_deg()` of a symmetric wing drawn on the left is its dihedral, not minus it; `signed_distance()` of one no longer folds the points onto the right side, away from the half drawn; and `get_spanwise_loads(side="right")` gives the half on the right (+y), which was the half drawn. A twin fin canted inward has its root at its top, as before when drawn on the right, and a ventral one (hanging below) has its root at its tip. Wings drawn on the right, and the fins of all our tests, keep their results to the last bit, but for the root's leading edge of the entry before.
- Stability derivatives are exact now, so they differ from those of earlier versions by the error of the finite differences: up to 2.7% relative on small derivatives, and for example 1.8e-3 in `Cma` and 1.5e-4 in `CLq` of a glider. A static margin or a dynamic mode's damping moves by as much.
- `LiftingLine` with variables or tensors gives its solution derivatives from Newton steps with the exact slopes of the airfoils. Its second derivatives, which IPOPT uses, were off by about 1e-6 relative.
- `limit_load_factors()` of FAR 23, in the normal and commuter categories, is the smaller of the regulation's formula and 3.8 exactly; in an optimization, the one that is smaller at the initial guess. It was a soft minimum, up to 0.007 lower near 4,118 lb.
- `np.differentiate_root()` and `LiftingLine` with variables take one more Newton step for each `gradient_of()` or `jacobian_of()` that is running. Before, the Hessian of a limit on a stability derivative of `LiftingLine` was off by up to 24%.
- Eight formulas had a kink in their slope, which can stall an optimizer; now they are smooth:
  - `FuselageXSec.xsec_perimeter()`, and with it `Fuselage.area_wetted()` and the friction drag of fuselages, is a new fit of the perimeter of a superellipse, within 0.09% of the exact one (the old one: 0.9%). Perimeters change by +0.02% for circles, up to 0.05% for ellipses, 0.3% for boxy sections (shape 10), and 0.6% for diamonds (shape 1).
  - `KulfanAirfoil.max_thickness()` and `max_camber()` are the crests of the curves, not the largest of 101 samples: up to 2e-5 of the chord more. (Those of an `Airfoil` from coordinates stay the largest sample.)
  - `solar_flux()` takes the diffuse light that a tilted panel gets from the sky with the view factor (1 + cos(tilt)) / 2, not 1 - tilt / 180 degrees (from #205, by Egbertjing). A day's energy on a panel tilted by 10 degrees is 0.7% more, by 45 to 60 degrees 1.8%, and by 135 degrees 21% less. Horizontal, vertical and downward panels keep theirs.
  - For forward sweep, `oswalds_efficiency()` and `optimal_taper_ratio()` continue the fit of Nita and Scholz with its value and slope at zero sweep, and the optimal taper ratio levels off at 0.55, instead of staying at that of an unswept wing. The form, `0.45 + k * s / (1 + k * s / 0.1)` for a forward sweep `s` with `k = 0.45 * 0.0375`, is fitted to a converged vortex-lattice method from 0 to -20 degrees: there, the span efficiency, relative to that of the same wing without sweep, is within 1.5% of the vortex-lattice method's (with the old clip, 4.6%); the span efficiency itself is as close as with the clip (RMS 2.1%). Its slope at zero sweep, that of the fit for aft sweep, is too steep at low taper ratios: trapezoidal wings with a straight leading edge and a taper ratio of 0.3 or less, which are swept forward by a few degrees, get a span efficiency up to 5.0% low (with the clip, 3.3%). `AeroBuildup` gives forward-swept wings more drag at low taper ratios and less at high ones: at -10 degrees, +0.3% (aspect ratio 8, taper 0.4), +1.0% (aspect ratio 10, taper 0.3) and -0.6% (aspect ratio 10, taper 1); at -25 degrees, +0.4%, +1.3% and -0.7%. Aft-swept wings keep their results.
  - Raymer's weights, without a given thickness, size a wing by a smooth minimum of its sections' thicknesses. It is exact when they are all the same, and close to the thinnest otherwise: where they differ by 1 to 3%, the mass is up to 0.1% lower for two sections, and 0.4% for ten.
  - `Fuselage.area_projected()` of a tilted fuselage, and with it the default `s_ref` and `b_ref` of an airplane without wings, takes for the end that faces the plane a smooth maximum of the cross-sections' projections, their mean weighted by exp(a / s) with s = 1% of their mean, in place of the largest, which kinked where two tied. Cylinders and level fuselages keep theirs to rounding; elsewhere the end term is a little smaller: by 0.3% for an ellipsoidal body of 100 cross-sections, which is 1.2e-4 of its area when it is tilted by 10 degrees, and 0.3% of the whole seen along its axis.
  - `Cl_max_airfoil(method="datcom")`, and `high_lift_wing(Cl_max_method="datcom")`, have no kink at the edges of the charts, 3e6 and 25e6, or where NeuralFoil's ratio reaches 1. Along the Reynolds number, the chart is a monotone cubic (Fritsch & Carlson, 1980): inside, with the slopes of SciPy's PCHIP, and at 3e6 and 25e6 with the secant of the end interval, so that the continuations follow the data's trend. The cubic through its four points overshot the data, by up to 0.024 between 6e6 and 25e6 (dy about 1.7), and fell toward 25e6 for thin noses (dy 1.5 to 2.5). Between its points, values move by -0.030 (NACA 64A010 and 0006 at 1.5e7) to +0.011 (NACA 2412 and 0012 at 1.5e7), and by up to 0.035 at a dy between airfoils' (1.79); at 3e6, 6e6, 9e6 and 25e6, and at Mach 0, they are as before, to the last bit. Above 25e6, where the chart was held, it is continued with its value and slope by a quadratic in 1 / Re that levels off: from 25e6 to 1e8 it adds +0.005 (dy 2.5, where the data level off) to +0.092 (dy 4); the NACA 2412 +0.064, the NACA 64A010 +0.026. The charts, and NeuralFoil's Cl_max at Mach 0 that it is compared with, are taken at a smooth maximum of Re and 3e6: 3e6 up to 3e6, Re from 6e6 (the chart's second point), and between, a cubic in ln(Re) that meets both with its value and slope (it was a hard maximum, with a kink at 3e6). So below 3e6, as before, the chart at 3e6 is scaled by NeuralFoil's loss from 3e6, with the same results to the last bit, and Cl_max falls with Re no more than NeuralFoil's own Cl_max does (0.001 at most, for thin airfoils). Between 3e6 and 6e6, values move by up to 0.023 (NACA 0004; NACA 2412 0.017), with the chart's change above. From 6e6 up, at Mach 0, Cl_max is the chart: at 6e6, 9e6 and 25e6 as before, to the last bit. From 3e6 up, at Mach 0, Cl_max rises with the Reynolds number, as the charts' data do. A gain from NeuralFoil, which it gives at Mach 0.1 to 0.3, and between 3e6 and 6e6 also at Mach 0, where the reference Reynolds number is below Re (up to +0.9% for the NACA 64A010), was cut off by a hard minimum of the ratio and 1, with a kink at 1; now the ratio is kept where it is at most 1 (a loss: the same results, to the last bit), and above it is 1 + w tanh((ratio - 1) / w), which rises with the ratio, is C2 at 1, and stays under 1 + w. A cap that is C1 and exactly 1 at 1 must let some gain through, so it needs a width: w = 1% is a choice. Values are up to 0.019 higher than with the hard minimum (NACA 2412 at Mach 0.3 and Re 1e9). Cl_max now falls with Re only where NeuralFoil's ratio falls, by at most the chart times that fall: where the ratio falls from a gain to about 1, Cl_max falls with it, by up to 0.013 (NACA 0005 above 1.5e8 at Mach 0.3), where the hard minimum hid part of that fall.
  - The other charts of the Datcom in `high_lift.py` (the maximum lift of airfoils by their thickness, the positions of maximum thickness and camber, and camber; the lift, maximum lift and drag of flaps and slats; the lift slope by the Reynolds number; the factor of the aspect ratio) held their edge's value beyond their range, and so kinked there, often where optimizers go: at 30% for the position of maximum thickness (NACA 4- and 5-digit airfoils are at 29.8%), at about 15% thickness, below a Reynolds number of 1e6, for flap chords of 0.1 and 0.4, split flaps below 5 degrees, slotted flaps below 15, and aspect ratios above 8. Inside the charts, values are as before to the last bit; beyond them, each continues C1 by its physics, as its docstring says, with the edge's value and slope: on in a straight line where the trend holds over the range users reach (the lift slope below 1e6: -0.035 to -0.064 at 3e5; split flaps below 5 degrees, to 0.42-0.70 at 0, as thin-airfoil theory's 0.40-0.75; negative camber), to a physical value (a split flap's lift per degree vanishes at zero chord; a flap's drag is zero at zero deflection; leading-edge flaps gain nothing on blunt noses and at large deflections; the correction for the position of maximum thickness is zero forward of 30%) by a cubic over the chart's end interval, toward 1 as 1 / AR (the factor of the aspect ratio: up to -0.11 at AR 16), or else levelling off over the end interval, half of the edge's slope times it above the held value. The camber factor of the correction for the position of maximum thickness is 3t^2 - 2t^3 of t = camber / 1% (0 for no or negative camber, 1 from 1%), not t clipped to [0, 1]. Datcom's Cl_max at 9e6 moves by -0.0002 to +0.0015 for NACA 0009-0012 and 2412, +0.014 for the NACA 4415, -0.017 for the 23021 and -0.061 for the 4421 (21% thick); a slotted flap of 25% at 65 degrees on the tests' wing adds 0.054 more to CL_max, a slotted flap of 40% on the NACA 23012 at 40 degrees +0.011 (1.263; the Datcom's measurement 1.30), a split flap of 40% on the NACA 23021 +0.019.
- `AeroBuildup` splits a wing from tip to tip (one that crosses the plane of symmetry) at the middle of its middle section whatever its airfoils, as it said it did, so that no strip lies on both halves. Before, it did only where the airfoils of that section were the same, so a wing whose two airfoils differ there changes: a naca2412 tip and a naca0012 tip gave a rolling moment 1.1% smaller and CL 5e-5 smaller.
- `solar_flux()` no longer jumps to zero where the center of the sun sets below the horizon (with refraction): the direct light fades with the part of the sun's disk, of radius 16', that is still up, which is C^1 in time and in all parameters. It changes only while the disk crosses the horizon, by up to 11 W/m^2 (half of the light, at sea level, where the center sets), and a day's energy by at most 4e-5. So `solar_energy_per_day()` no longer has an infinite slope where the sun first sets on a day near the polar nights (by latitude, 77 and 1.7e7 J/m^2/deg on the two sides at -68.87 degrees on day 150; now 1.86e5 on both). Its derivative in altitude at 0, where the dip of the horizon has an infinite slope, is that from below instead of NaN, so an optimization whose altitude is bounded at 0 solves; above 0, the values are as before. `airmass()` is unchanged.
- `solar_flux()` has no kink in time where the sun crosses the horizontal, or the geometric horizon of a high observer, as the light comes from the sun's disk, of radius 16', not from a point. The diffuse light no longer starts with a kink as the sun's center rises above the horizontal, but as its top does, 16' before, with the mean of the sine of the elevation over the part of the disk above the horizontal (up to 0.5 W/m^2 more while the disk crosses it, at sea level). Below the geometric horizon of a high observer, where a straight ray would pass through the ground, the airmass takes the ray that grazes the ground; within 16' of it, the lowest point of the ray is the mean of those of the disk's rays, so `airmass()` changes there too, and the flux by less than 1 W/m^2 (more light; 0.83 at most in 200,000 random cases). On a vertical panel at sunset at 40 degrees N in June, the slopes in time on the two sides were -0.049 and -0.036 W/m^2/s at sea level, and -0.030 and -0.0003 at the geometric horizon of 15 km; now -0.042 and -0.018 on both. Elsewhere, the flux is as before, to the last bit. A day's energy changes by 5e-6 (median) and at most 2e-4, where the sun lingers near the geometric horizon of a high panel near the poles. With numbers, `solar_flux()` and `solar_energy_per_day()` take no longer than before (and less than in 4.5.0); in an optimization, which has the time as an unknown and must keep the terms of the sun's disk, its derivatives take 5 to 35% longer than before.

<!-- - **Bugfix:** Fixed `Wing.aerodynamic_center()` to properly account for twist angle when computing the AC location. Previously, the AC offset vector was not rotated by the local twist, causing incorrect AC positions for twisted wings. -->

-----

# Released versions

## 4.6.1

This version requires NeuralFoil 0.4.8 or newer. Optimizations use AeroSandbox's own fast copy of NeuralFoil, which now gets NeuralFoil's smooth limits and its lower confidence for airfoils whose sides cross, so they give the same results as NeuralFoil itself. If you optimized a design with 4.6.0, check its airfoils for crossings (below). Each iteration takes about as long as before: within the noise in a transport-aircraft optimization, and about 10% longer for NeuralFoil's part of a small problem. Compared with 4.6.0 on NeuralFoil 0.4.8, other results change at most by rounding, except those of `VortexLatticeMethod` on panels shorter than about a millimeter or with a `vortex_core_radius` of your own (see below). Rounding can still change an optimizer's path and, where a problem has several local optima, the one it ends at. An air race optimization now ends at another local optimum, 2.7% worse in its objective of lap time and mean altitude. An optimization of a glider's best glide ends at other local optima from two of four starting speeds, with sink rates 0.8% and 2.7% higher.

- **The confidence of an airfoil whose sides cross is lower,** by a factor that falls smoothly with the depth of the crossing: for example 0.023 times the confidence in 4.6.0 where the lower side lies up to 2.8% of the chord above the upper one, and 0.98 times for 0.24%. 4.6.0 didn't lower the confidence of such airfoils, so a design that it optimized with sides that cross by more than a few tenths of a percent of the chord may no longer meet a floor on the confidence unless its airfoil changes. Crossings by less than 0.1% of the chord, as fits of thin trailing edges can have, don't count: the confidence of all other airfoils stays the same. The confidence stays above 0 and keeps a slope toward shapes that don't cross, so a floor on it, such as `analysis_confidence >= 0.9`, gives an optimizer a direction out of a deep crossing. It doesn't keep the sides apart, though: in a small airfoil optimization started at the 2.8% crossing, IPOPT raised the confidence from 0.022 to that floor, and the sides still crossed by 0.15% at the end. To keep them apart, constrain the local thickness, such as `airfoil.local_thickness() > 0`.
- **`AeroBuildup`'s induced drag misses twist and the shape of the chords between root and tip,** as its documentation now says. A wing's own induced drag follows from its lift, aspect ratio, taper ratio and sweep. An elliptical wing of aspect ratio 11 gets 18% too much induced drag. An optimized glider wing whose chords narrow from 32 cm at the root to under 2 cm near the tip and widen again gets too little: `VortexLatticeMethod` gives it 1.5 times the induced drag of `AeroBuildup`. Optimizations that shape the twist or the chords along the span should check their induced drag with `LiftingLine` or `VortexLatticeMethod`.
- **`VortexLatticeMethod`'s CL no longer depends on the size of the wing or the fineness of the mesh along the chord:** with the default `vortex_core_radius` of 1e-8 m, the bound vortices had a core about 7e-5 m wide, whatever the size of the airplane (since 2021). So panels shorter than about a millimeter lost part of their own influence, and CL came out too high. A rectangular wing of aspect ratio 8 at 5° with cosine spacing along the chord had CL 0.40717 with a chord of 2 cm and 30 panels along it, and 0.40242 with a chord of 10 cm and 100 panels, where a chord of 1 m gives 0.40168 (1.4% and 0.18% too high). Now the core is `vortex_core_radius` wide, and that wing has CL 0.40168 at any chord from 2 cm to 10 m. This affects wings with a chord of a few centimeters and fine meshes along the chord (our test glider of 2 m span, with chords of 6 to 18 cm and 30 panels along them: CL 0.003% lower, Cm 0.08% more negative). It also affects `AeroelasticAnalysis`, which uses `VortexLatticeMethod`, and a `vortex_core_radius` that you chose yourself: with 0.01 m, the bound vortices had a core about 0.07 m wide, and now 0.01 m. `LiftingLine`, `NonlinearLiftingLine` and `AeroBuildup` change only by rounding, since their solid cores keep the bound vortices away from the control points.
- **Results change smoothly at NeuralFoil's limits,** so that an optimizer's slopes don't jump there. Inputs just beyond a limit, within 0.01 in NeuralFoil's scaled units (a trailing-edge thickness down to 0.0002 below zero, an `n_crit` down to 0.045 below zero, or an `xtr_upper` or `xtr_lower` within 0.01 below 0 or above 1), now blend smoothly into the results at the limit. So do the transitions `Top_Xtr` and `Bot_Xtr` within 0.01 of 0 or 1, which change by at most 0.0015 in x/c. Valid inputs, and inputs and transitions farther away, give the same results as before.
- **Optimizations that don't use CD no longer stop where it overflows:** an optimizer can try extreme airfoils, such as Kulfan weights of about 900 at 30° angle of attack, where CD is infinite. In 4.6.0, all derivatives of AeroSandbox's fast copy of NeuralFoil were then NaN, also those of CL and the confidence, and IPOPT stopped with `Invalid_Number_Detected`. Now outputs that the problem doesn't use don't affect the derivatives, as in NeuralFoil's own graph.
- **Stability derivatives outside an optimization are faster:** `run_with_stability_derivatives()` of `AeroBuildup` takes 13% less time on a test airplane, with the same results.
- **`run_python_file()` finds a file written just before,** such as the script that `run_all_python_files()` makes of a notebook. Before, on some file systems, Python could still use its older listing of the folder and raise `ModuleNotFoundError`, now and then.

## 4.6.0

This version prepares for AeroSandbox 5.0. Scripts for 4.5 run unchanged, with the same results, except for what is listed under "What changes from 4.5 without a warning" below. `.asb` files and pickles that 4.6 writes can't be used by 4.5, so upgrade together with everyone you share them with.

Scripts print warnings, though: at each line where 5.0 would raise an error or give other results, as far as 4.6 can detect, an `AeroSandboxFutureWarning` (a `FutureWarning`) says what to write instead. An older script can print many, such as one for each `alpha=`, `twist=` and `deflection=`. Apart from the changes listed below, nothing has to change until you move to 5.0. A script that runs on 4.6 without these warnings gives the same results on 5.0, except for the few cases marked **Not warned** below. To find each place to change, put `warnings.simplefilter("error", asb.AeroSandboxFutureWarning)` at the top of your script, or run your tests with `pytest -W error::aerosandbox.AeroSandboxFutureWarning`. (Python's own `-W` can't name it, but `python -W error::FutureWarning` works, though it also stops at the FutureWarnings of other libraries.) To hide the warnings for now, use `"ignore"` instead of `"error"`. If your tests turn all warnings into errors, add `ignore::aerosandbox.AeroSandboxFutureWarning` to pytest's `filterwarnings`, after `error`.

4.6 also brings features of 5.0: transition arguments for the 3D analyses, exact stability derivatives, and some forms of `Opti`.

### New

- **Transition of the boundary layer in the 3D analyses, as in AeroSandbox 5.0:** `AeroBuildup`, `LiftingLine`, `NonlinearLiftingLine`, `VortexLatticeMethod` and `AeroelasticAnalysis` (the last two for their profile drag) take `n_crit`, `xtr_upper` and `xtr_lower`, as NeuralFoil does, and `BladeElementMomentum`, which had `n_crit`, now also takes `xtr_upper` and `xtr_lower`. One value holds for all wings or blades; it can be an optimization variable. The defaults, 9, 1 and 1, give the results of before. A subclass of `Airfoil` that overrides `get_aero_from_neuralfoil()` gets these arguments only where they differ from the defaults, so one that sets its own trip keeps working. If your method fixes one of them itself, as in `super().get_aero_from_neuralfoil(**kwargs, xtr_upper=0.1)`, or takes no `**kwargs`, giving the analysis another value for it raises a `TypeError`.
- **Stability derivatives are exact,** in `run_with_stability_derivatives()` of `AeroBuildup`, `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine`, and so is the Jacobian of `Trim`: by automatic differentiation, not finite differences, for numbers and for variables of an `Opti`, whose optimizer gets exact first and second derivatives of them. `run()`'s results stay the same. On the test airplanes, derivatives larger than 0.01 move by up to 0.6% (`CDq`), smaller ones by up to 2.7% (`Clq`), the neutral points by up to 0.002% of the reference chord, and derivatives that are zero by symmetry (such as `CLb` and `CDp` in symmetric flight) are now zero, where they were up to 2e-5. Finite differences remain only where a solver needs plain numbers: `AVL`, `NonlinearLiftingLine` and `AeroelasticAnalysis` in `Trim`, and a subclass of `Airfoil` whose `get_aero_from_neuralfoil()` needs plain numbers, which then warns. **What this costs:** in our optimizations that constrain stability derivatives of `AeroBuildup`, a whole optimization took 0.7 to 1.6 times as long as in 4.5.0, since the number of iterations can change. Each iteration took 0.6 to 1.0 times as long where the constraints use the derivatives along one or two directions (such as alpha and beta), and up to 1.5 times as long where they use all five.
- **Forms of AeroSandbox 5.0 that work here, too:** `opti.check()` and `opti.explain_infeasibility()` take `parameter_mapping=`, to look into a solve that failed with it; as in 5.0, its values hold only for that call. And `opti.solve()` takes `tolerance=...` and `exact_hessian=False`, the same as `options={"ipopt.tol": ...}` and `options={"ipopt.hessian_approximation": "limited-memory"}`.

### Warnings for 5.0

- **Angles in degrees end in `_deg`, as in AeroSandbox 5.0:** `alpha_deg`, `beta_deg`, `twist_deg`, `deflection_deg`, `mean_sweep_angle_deg()`, and so on. The old names still work here, and the warning names the new one: for arguments, attributes, methods, functions, keys of results, and methods of your own classes that override AeroSandbox's. Results give the same numbers. An angle in degrees given by position also warns, and so does every argument after it, since 5.0 takes them only by name (except the single angle of methods that run an external program, such as `XFoil.alpha(5)`). `.asb` files are written with the new names, and files and pickles of earlier versions load as before.
- **Keys of results:** `CDi` and the profile drag `CDp` of `NonlinearLiftingLine` are now `CD_induced` and `CD_profile`, `Xnp` of `AVL` is now `x_np`, and `LiftingLine` gives `wing_aero_components`, a list with each wing, in place of `wing_aero`, which had all wings together. The old keys, also of angles (such as `alpha` of `XFoil`), can still be read, with the warning, but are no longer among the keys, as in 5.0 (see "What changes from 4.5 without a warning").
- **What else 5.0 changes in `Opti` and `aerosandbox.numpy` also warns.** Results stay the same.
  - **A value in `opti.solve(parameter_mapping=...)` or `opti.solve_sweep()`** holds only for that solve in 5.0. A later `solve()`, `check()`, or `explain_infeasibility()` that still uses it warns. To keep a value, use `opti.set_value()`.
  - `opti.derivative_of()` and `opti.constrain_derivative()` of an array with two axes need `axis=` in 5.0, the axis of time. 4.x has no `axis=` and takes only vectors, so this warning has no form that works in both versions.
  - **Methods of `Opti` that 5.0 does not have:** `opti.solver()` (use `opti.solve(options=...)`), `opti.callback()` (`opti.solve(callback=...)`), `opti.stats()` and `opti.return_status()` (`sol.stats()`, or `opti.debug.stats()` after a failed solve), `opti.copy()` and `copy.copy(opti)` (make the problem again, for example in a function that returns it), `opti.solve_limited()` (`opti.solve(behavior_on_failure="return_last")`), `opti.value_parameters()` and `opti.value_variables()` (`opti.value(p)` for a parameter `p`, and `opti.initial()`), `opti.to_function()` (a function that returns `opti.solve({p: value})(x)`), `opti.set_domain()`, `opti.advanced`, and `opti.np`. Of the solution, `sol.value_parameters()` and `sol.value_variables()` (`sol(p)` and `sol(x)`).
- **`aerosandbox.numpy` takes NumPy's names of arguments,** also for variables: `a=` in `np.sum()`, `np.mean()`, `np.prod()`, `np.cumsum()`, `np.linalg.solve()`, and `np.linalg.inv()`, and `shape=` in `np.reshape()`. Ours (`x=`, `A=`, and `newshape=`) warn, as do `np.where(condition=, value_if_true=, value_if_false=)`: give these by position. If you leave out the names, the calls work in both versions.
- **`np.is_symbolic(x)`** is the new name of `np.is_casadi_type(x)`, which warns. It has no argument `recursive`, as in 5.0.
- **Modules that are gone in 5.0 warn when you import them:** `aerodynamics.aero_3D.linear_potential_flow`, `visualization.carpet_plot_utils`, `dynamics.utilities.lti_systems`, `geometry.airfoil.default_airfoil_aerodynamics` (use `Airfoil.get_aero_from_neuralfoil()`), `tools.sympy_interactive`, and the script `geometry.airfoil.airfoil_database.utils.convert_all_files_to_ascii`. So do the modules `determine_type`, `logicals`, `conditionals`, `arithmetic_monadic`, `arithmetic_dyadic`, and `linalg_top_level` of `aerosandbox.numpy`: import their functions from `aerosandbox.numpy`. (Pickles of their functions from earlier versions still load, with the warning.)
- **Vectors of results, such as `aero["F_g"]`, are arrays of shape `(..., 3)` in AeroSandbox 5.0,** whose last axis is x, y, and z; here, they stay lists of their three components. Write `aero["F_g"][..., 0]` for the x-component, and `np.unstack(aero["F_w"], axis=-1)` for all three, as in `dyn.add_force(*np.unstack(aero["F_w"], axis=-1), axes="wind")`. These work in both versions. (`np.unstack()` is new in `aerosandbox.numpy`, for NumPy arrays and CasADi, too.) For a single flight condition, both give the same. For a batch (arrays in the `OperatingPoint`, also with one element), they don't, so these warn here: an index, such as `aero["F_g"][0]`, which is the vector of the first flight condition in 5.0, and anything that unpacks or iterates over the vector, such as `Fx, Fy, Fz = aero["F_g"]` or `np.array(aero["F_g"])`, which gives one vector per flight condition in 5.0. This holds for all force and moment vectors of the analyses that take batches (`AeroBuildup`, `VortexLatticeMethod`, `Trim`), of each of their wings and fuselages, and of results loaded from `.asb` files. **Not warned:** `len()`, which is 3 here and the number of flight conditions in 5.0, and `LiftingLine` and `NonlinearLiftingLine` with a batch of one flight condition, which give results for a single one here, but keep the axis of the batch in 5.0.
- **`s_ref`, `c_ref`, and `b_ref` of an airplane follow its geometry in AeroSandbox 5.0,** unless you set them. Here, as before, they keep the values of the airplane when it was made. So if you change a wing afterwards, the coefficients differ between the versions: then an analysis warns. For the same results in both, give the values that you want, with `Airplane(..., s_ref=...)` or `airplane.s_ref = ...` (also `airplane.s_ref = airplane.s_ref`, to keep the old one), or make the airplane after changing its wings. Values that you set never warn, nor do airplanes from files, which keep their values in 5.0, too. **Not warned,** though 5.0 differs: changing a wing of an airplane that `sol(airplane)` returned, and a wing whose geometry was an optimization variable when the airplane was made. Set `s_ref`, `c_ref` and `b_ref` yourself for those.
- **`airplane.wings`, `.fuselages`, and `.propulsors` are tuples of read-only copies of the parts in AeroSandbox 5.0,** placed in airplane axes. Here, they stay lists, but what raises an error in 5.0 warns: changing them in place (`append()`, `extend()`, `insert()`, `pop()`, `remove()`, `clear()`, `sort()`, `reverse()`, `[i] = ...`, `del [i]`, `+=`, and `*=`), `+` with a list, `.copy()`, and `==` or `!=` with a list, which is never equal in 5.0. To add, remove, or replace parts in both versions, set a new list: `airplane.wings = [*airplane.wings, new_wing]`. Reading them, `+` of two of them (as in `airplane.wings + airplane.fuselages`), `list(airplane.wings)`, and copies of the airplane don't warn, and pickles and `.asb` files hold plain lists, as before.
  - **Not warned: changing a part reached through them,** such as `airplane.wings[0].xsecs[0].chord = 2` or `airplane.wings[0].analysis_specific_options[asb.AVL] = ...`. Here, that changes the wing, which is the one you gave. In 5.0, it raises an error, since `airplane.wings[0]` is a read-only copy. For both versions, change the wing you gave (`wing.xsecs[0].chord = 2`), before you set `airplane.wings = ...` (which makes copies of the wings already there in 5.0), or make the changed wing and set the list, as in `airplane.wings = [new_wing, *airplane.wings[1:]]`.
- **`NonlinearLiftingLine(..., opti=opti).run()`** solves `opti` here, but only adds its equations to it in AeroSandbox 5.0, so it warns. For the same in both, write `aero = analysis.run(solve=False)` and `opti.subject_to(aero["residuals"] == 0)`, then solve.
- **Wings that are upside down in 4.x:** a wing whose cross-sections run toward −y (a left wing given from root to tip, or a symmetric wing given from tip to root), or toward −z where y doesn't change (a fin drawn downward). In 4.x, a positive `twist_deg` turns its nose down, and its camber and control surfaces act upside down too. In 5.0, every wing is upright, whichever way its cross-sections run. So if such a wing has twist, a cambered airfoil or a control surface, its results change in 5.0, and the first analysis of it warns (`AeroBuildup`, `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine`, `AVL`, `Trim`, `AeroelasticAnalysis`). To get 5.0's upright wing in both versions, list its cross-sections in the other order. To keep 4.x's results in both, also negate `twist_deg` and `deflection_deg`, and turn the airfoil over with `airfoil.scale(1, -1)`. The reader of AVL files in 4.x builds a surface drawn toward −y upside down, so such a file warns too: reverse the order of that surface's sections in the AVL file.

### What changes from 4.5 without a warning

- **The stability derivatives,** now exact: by up to 2.7%, and optimizations that constrain them can take another number of iterations, 0.7 to 1.6 times as long, and end at another local optimum (see above).
- **CasADi 3.8.1 or newer is required.** With CasADi 3.7 on Apple processors, large optimizations could crash Python, in the linear solver MUMPS ([casadi/casadi#4374](https://github.com/casadi/casadi/issues/4374), repaired in 3.8.1). If you had 3.7, optimizations can take another number of iterations, and end at another local optimum where there are several.
- **Old keys of results are no longer among the keys,** so a table of the results drops them: `pd.DataFrame(xfoil.alpha(5))["alpha"]` raises a `KeyError`; write `["alpha_deg"]`. And `"CDi" in aero` is `False`, so a check such as `if "CDi" in aero:` takes the other branch. `dict(results)` drops them too, and so do results saved in a `.asb` file and loaded again, which load as a plain dictionary, as in 5.0.
- **Columns of `find_airfoils()`:** `alpha_0`, `alpha_1`, ... are now `alpha_deg_0`, `alpha_deg_1`, ...; the old names raise a `KeyError` of pandas.
- **An airplane keeps its own list of wings, fuselages and propulsors, as in 5.0.** Changing the list you passed after making the airplane no longer changes the airplane.
- **`Wing.mean_twist_angle_deg()` weights each part of the wing by its chord,** as its docstring said ([#204](https://github.com/peterdsharpe/AeroSandbox/pull/204), by Egbertjing). On a tapered wing whose twist changes along the span, the value changes, such as from −2.0° to −0.8° on a wing with a taper ratio of 0.25, and it hardly changes any more when the wing is subdivided. No analysis uses it.
- **`AeroBuildup`'s `analysis_confidence` is a smooth minimum,** so that an optimizer can differentiate it also where another strip of a wing becomes the lowest; the hard minimum of 4.5 had a kink there. It is never above the lowest strip's confidence, and at most 0.01 below it: by 0.01 where all strips are the same, such as 0.99 for airfoils whose own method gives 1. On our test airplanes, it is up to 0.008 lower than in 4.5. So a constraint such as `aero["analysis_confidence"] >= 0.9` still holds for every strip, and is up to 0.01 stricter. The airplane's value is taken over all strips of all wings at once, and each wing's in `wing_aero_components` over its own. **New:** each wing's results also give the confidence of each strip, `sectional_analysis_confidences`, in the order of `sectional_loads`; constraining these is exact.
- **Two more switches in `AeroBuildup` are smooth,** for the same reason. The lift factor of a swept wing in sideslip, which reaches zero where the flow runs along one half of the wing, as at 60° of sideslip on a wing swept 30°, goes to zero along a parabola below 0.01, in place of a hard maximum. This moves the forces and moments only near that point, by up to 0.35%. And the smooth maximum of the spans of the wakes, and of a fuselage's widths and heights, no longer takes its softness from a hard maximum. This moves results by less than 0.02%, and those of our test airplanes by less than 1e-9. In our optimizations of airplanes, the optima stay the same.
- **Diffuse light on tilted solar panels:** `solar_flux()` takes the view factor of a uniformly bright sky, (1 + cos(tilt)) / 2, in place of 1 − tilt / 180 ([#205](https://github.com/peterdsharpe/AeroSandbox/pull/205), by Egbertjing). Horizontal and vertical panels don't change. Panels tilted by 15° to 45° get about 1% to 2% more energy over a day, and up to 10.4% more if they get little or no direct light (14% with `albedo=0`). Panels tilted past vertical, which face the ground, get up to 24% less with the default albedo, at a tilt of about 150°. The old form also had a kink at a tilt of 0.
- **`AeroBuildup`'s second derivatives of the lift by the sweep of an unswept wing** (a usual first guess), drawn symmetric or on one side, were almost zero, so IPOPT's exact Hessian was wrong there. Values don't change, but optimizations of the sweep can take another path. (The induced drag still has a kink at a sweep of 0: 4.x gives forward-swept wings the span efficiency of an unswept one.)
- **Files that 4.6 writes can't be used by 4.5 and earlier.** `.asb` files and pickles load there, but fail at their first use, such as `AttributeError: 'WingXSec' object has no attribute 'twist'`, since those versions don't know the new names. Files of earlier versions load and work in 4.6.

## 4.5.0

This version corrects how AeroSandbox fills in wings and fuselages between their cross-sections, and repairs the exports to AVL, OpenVSP, STEP, and XFLR5. Your results change if a wing changes its airfoil from one cross-section to the next (in all analyses, and most if the wing is tapered), if a wing changes its twist from one cross-section to the next (in `AeroBuildup`), or if a fuselage turns past vertical. Code for 4.4 runs unchanged, except for one new error and one new warning, below, and the meaning of the controls in the AVL files that AeroSandbox writes.

- **Changes numeric output: wings whose airfoil changes along the span,** most if they are tapered, had the wrong airfoils between two cross-sections, in `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine`, `AeroBuildup`, and `Wing.subdivide_sections()`. Between two cross-sections, each airfoil now counts in proportion to its chord, not only to its distance, as in AVL.
  - A wing with a taper ratio of 0.3 from a NACA 4412 to a NACA 0012 had a `CL` of 0.50 at 3 degrees in the vortex lattice, and now has 0.573, as in AVL. A swept wing with more camber at the tip had 0.413, and now has 0.336, also as in AVL. A finer mesh did not help. In both lifting lines, `CL` of these wings changes by 16% and -20%.
  - In `AeroBuildup`, each half of the part between two cross-sections had the airfoil of its end. The first wing had a `CL` of 0.270 at 0 degrees, and now has 0.317, as when it is made of 20 exact cross-sections.
  - Of the airplanes in our tutorials, examples, and tests, this gives a Cessna 152 0.004 to 0.007 more `CL` at every angle of attack: 1% to 2% more at 3 degrees, but 4% to 7% more at 0 degrees. A trainer from an AVL file gets 1% less lift in `AeroBuildup`. The others change by less than 0.5% from this.
  - `high_lift_wing()` uses this lift. For seven wings that get thinner towards the tip (NACA TN 1270), its maximum lift falls by 0.5% to 6% with `Cl_max_method="datcom"`, to 7% to 14% below the measurements (before: 3% to 11%), and by about 1% with "neuralfoil", to 5% to 23% above them.
  - For NeuralFoil, all analyses blend the Kulfan parameters of the airfoils, and `VortexLatticeMethod` blends their camber, both with numbers and with optimization variables. So an optimum gives the same results when you evaluate it again with numbers.
  - Such wings take longer: in `AeroBuildup`, about 20% longer on average, with numbers and in an optimization. If their chords are optimization variables, the airfoils in between depend on them now, and each step of an optimization with `LiftingLine` takes about 1.5 times as long as in 4.4.1. Other wings take as long as before.
- **Changes numeric output in `AeroBuildup`: wings whose twist changes from one cross-section to the next,** also with one airfoil. Both halves of the part between two cross-sections had its mean twist. Now each strip has the twist of the straight surface where it lies. With 4 degrees of washout, a wing with 30 degrees of sweep had a `Cm` of -0.429, and now has -0.370, as when it is made of 40 cross-sections. Lift changes less, by up to 2% on our test wings. In our example of a flying wing, the elevator angle at 1.3 times the stall speed changes from 9.4 to 9.2 degrees up. This does not change wings with the same twist at every cross-section.
- **Changes numeric output: fuselages that turn past vertical,** such as a pipe that rises and runs back, were pinched shut at that point. A tube bent into an arch had 8% too little volume.
- **`Fuselage.subdivide_sections()`** keeps the shape between cross-sections with different `shape`s, within 0.7% in volume on average. Before, the volume was 4% too large on average, and up to 42% in extreme cases.
- **OpenVSP export:**
  - Vertical fins had no surface at all, and steep ones were stretched.
  - Fuselages folded through themselves where cross-sections are close to each other. Lines between cross-sections are now straight, as in AeroSandbox. For a Cessna 152, the areas and volumes in OpenVSP 3.57.1 now agree with those of AeroSandbox within 0.2%.
  - Names, the directions of cross-sections (`xyz_normal`), the length of propulsors, and the deflections of control surfaces were left out.
  - A wheel, or a duct that ends where it starts, no longer stops the export.
- **`Airplane.export_AVL()`:** control surfaces have their names, and the control variables in AVL are their deflections in degrees. A flap over several sections is one control. Before, the names were such as `deflections_0_0`, and the gain was the deflection, so that controls without one did nothing. If you set these variables to 1 in AVL, now set them to the deflection. (`asb.AVL` itself gave the right results.)
- **STEP export:** flat plates, diamond airfoils, and fuselages with `shape`s other than 2 keep their corners. A plate of 4% thickness became 28% thick, and boxy fuselages had up to 9% too much volume. In OpenVSP, plates and diamond airfoils keep their shape, too.
- **`draw()`** uses the `color` of wings, fuselages, and propulsors with PyVista (the default), Plotly, and trimesh, too.
- `Airplane.with_control_deflections()` warns about a name that no control surface has, such as a typing error. It names those that the airplane has.
- **New error, where results were meaningless:** `AeroBuildup` with a fuselage that folds back on itself, such as a U-shaped body, or a duct that is drawn with its inner side (leave that out). Its drag was NaN, or had a `CD` as large as 1e8.
- `Wing.subdivide_sections()` copies the control surfaces: a deflection of the new wing no longer changes the old one.
- `Airplane.export_XFLR5_xml()` works if the name of the airplane contains `&` or `<`.
- **New tutorial:** [Which way is up?](https://peterdsharpe.github.io/AeroSandbox/tutorials/key-concepts.html) shows the axes, signs, and units of AeroSandbox on a model glider.
- **Known fault, not new:** at Reynolds numbers of about 100,000, such as on model airplanes, `AeroBuildup` can give a rudder too little effect, and on a fin alone with a NACA 0012 airfoil even the wrong sign. Check the rudders of small airplanes with `LiftingLine` ([why](https://peterdsharpe.github.io/AeroSandbox/guides/aerobuildup.html#how-it-works-and-what-it-leaves-out)).

## 4.4.1

- **Fixed: five faults that gave wrong results without an error.** All come from CasADi, which AeroSandbox uses for optimization, and earlier versions have most of them, too. We found no wrong result in our tutorials, examples, and tests, but please look for these in your own code:
  - **Boolean masks for variables, or for what is calculated from them,** such as `x[time > 2]`, only selected from the first two elements, also in assignments. So `opti.subject_to(x[time > 2] >= 5)` limited the wrong elements. Now they select as in NumPy. A mask that depends on variables, such as in `x[x > 0]`, gives an error: use `np.where()` instead.
  - **A vector plus or minus a number, minus the same vector,** was only the number, without the shape of the vector. With `x_te = x_le + chord`, `np.sum(x_te - x_le)` was one chord instead of the sum for all sections.
  - **Some optimizations reported success, but had not found the optimum.** The result met all constraints, but a better one existed: 4% less drag in our example, a wing with 12 variable chords that carries its weight in three flight conditions (`opti.subject_to(lift >= weight)`). Your problem may be affected if both are true:
    1. A constraint, or the calculation behind it, adds, subtracts, or compares a vector and a single number that is a variable or depends on variables, like this weight. (`lift / weight >= 1`, or one constraint for each element in a loop, was right.)
    2. One constraint depends on more than twice as many variables as there are constraints with this number. Each element of a vector counts: here, each constraint depends on 13 variables (12 chords and a lift coefficient), and 3 constraints contain the weight. So trajectories are rarely affected, unless a constraint sums over many points, such as for the total energy.
  - **`np.linalg.solve()` with a triangular matrix of variables,** such as from `np.tril()`, could have wrong derivatives, and `np.linalg.inv()` and `np.linalg.pinv()` of a 1x1 matrix always had, so that optimizations could miss the optimum. (With `expand=True`, a triangular matrix now gives an error, as most matrices do: leave `expand` out.)
  - **`np.cumsum(..., axis=...)` of a matrix of variables from `np.diag()`, `np.tril()`, or `np.triu()`** lost elements.
- **If one of these is in your code, or if you are unsure,** solve your problem again with this version, from your old result as the first guess. If the optimum stays the same, your result was right. If it changes and your code has one of these, use the new one, even if it is worse: the old one may have broken your constraints. If it is worse although your code has none of these, the solver found another local optimum (see below).
- **Large trajectories converge more often, and faster.** The gain is largest with CasADi 3.8: a quadcopter flip with 600 to 2,500 points was solved within 300 iterations in 9 of 40 runs, and now in all 40 (with CasADi 3.7: in 29, and now in 36). Problems with fewer than about 500 points hardly change. But where a problem has several local optima, such as the shape of an airfoil, the solver may end at another one, sometimes much better or much worse: compare the results from several first guesses. (The solver now scales each matrix anew: `ipopt.mumps_permuting_scaling=0`.)
- **Optimizations that evaluate NeuralFoil at thousands of points** need less time and memory: with 9,600 points, about half the time or less, and two thirds of the memory. The results are the same up to rounding, but see the note on local optima above.

## 4.4.0

This version is faster, most of all in optimizations with airplanes and airfoils, and corrects several models. It comes with [new documentation](https://peterdsharpe.github.io/AeroSandbox/). Scripts for 4.3 run unchanged, except for the points under "What to check in your code".

### What is new

- **New documentation** at [peterdsharpe.github.io/AeroSandbox](https://peterdsharpe.github.io/AeroSandbox/): 19 new tutorials, 40 guides, 17 examples, comparisons with wind tunnels and other programs, and an API reference by task. It replaces the AeroSandbox Book, Read the Docs, and the notebooks in `tutorial/`. The old notebooks say where their topics have moved.
- **Faster optimizations** with NeuralFoil, and so with `AeroBuildup`, which uses it: about 7 times in the tutorial on turning back after an engine failure, and 4 times for the shape of an airfoil with the "large" model.
- **Faster repeated solves:** `Opti` keeps its solver while the problem and the settings stay the same. For an airplane with `AeroBuildup`, each further solve, also in `opti.solve_sweep()`, takes 0.2 s instead of 0.7 s.
- **Faster analyses:** `AeroBuildup` with numbers takes half the time (36 ms instead of 69 ms for a small airplane), `LiftingLine` a third less, `VortexLatticeMethod` a sixth less, and `AirfoilInviscid` a tenth (1.5 s instead of 15 s for a NACA airfoil).
- **`AirfoilInviscid`** can optimize the shape and the position of its airfoils. This gave an error.
- **`InterpolatedModel` and `UnstructuredInterpolatedModel`** take columns and tables of pandas, such as `InterpolatedModel(df["alpha"], df["CD"])`.
- **Drawings:** `draw(backend="plotly")` shows light and shade instead of a mesh of black lines. `draw_three_view()` works with Matplotlib's constrained layout.
- **Messages:** `opti.solve(verbose=False)` prints nothing. It still printed warnings about steps from which the solver recovers. The texts of `opti.check()` and `opti.explain_infeasibility()` fit into a notebook. About 200 docstrings are clearer or corrected.

### What to check in your code

- **Integrals with `np.integrate.quad` in an optimization.** It now uses fixed points: 336, denser near both limits. Smooth functions become more accurate (typically 10 digits instead of 5), also with a far upper limit. But functions with more than about 100 waves in the range, a narrow peak away from the limits, or a jump can now be off: add up the integrals of several parts of the range, with limits at the peaks and jumps. If the second output, the estimated error, is not small compared with the result, do not trust the result. `quad` no longer takes an array of upper limits, which worked by accident, and `full_output=True` gives only the number of evaluations.
- **Several local optima:** the optimizer may now end at another one, since the faster code rounds differently.
- **`opti.solve(max_runtime=...)`** counts seconds on the clock, not of processor time. So it also stops a model that waits for another program. The status is then `Maximum_WallTime_Exceeded`, not `Maximum_CpuTime_Exceeded`.
- **No C code from models with NeuralFoil:** `opti.solve(options={"jit": True})` fails for them, and `jit=True` has no effect. A `casadi.Function` with NeuralFoil and variables of an `Opti` can no longer be saved: that gives no error, but loading does. Write such a function with symbols of its own (`casadi.MX.sym`) instead.
- **A derivative of an airfoil's results inside a model**, such as a limit on `dCL/dalpha`, makes it slower, by up to 1.6 times in our tests.
- **Products of inertia:** the classes for rigid-body dynamics take `Ixy` and `Iyz` of `mass_props` in geometry axes, as `asb.Trim` and `draw()` do. They took them as if in body axes, where both have the opposite sign. This matters only for airplanes whose left and right sides differ. If you gave them in body axes, change their signs.
- **New errors, where results were meaningless or wrong:**
  - An airfoil whose points do not reach the trailing edge on one side. Without the last 5% of one side, lift was up to 19% off.
  - Airfoils that overlap, or cross the ground, in `AirfoilInviscid`. (An angle of attack in ground effect gives a warning, since the air then flows through the ground.)
  - Unknown keyword arguments of an `asb.black_box()` function. A typing error in a name silently left the default value.
  - `np.linalg.norm()` of a matrix of variables with an order that it does not have, such as 3 and -1.
- AeroSandbox needs NeuralFoil 0.4.2 or newer.

### Numbers that change

- **Airfoils made of points**, and airplanes with them, are more accurate near stall. The leading edge mostly lies between two of the points, and is now found there. Until now, it was the nearest point, which gave a slightly wrong angle of attack and nose shape.
  - At 12 degrees, the mean difference from XFoil falls from 0.030 to 0.025 in `CL`, and from 8.3% to 6.3% in `CD` (109 random airfoils of the database, Reynolds numbers of 200,000 and 2 million). Up to 5 degrees, it stays about the same: 0.010 and 2.8%.
  - How much your airfoil changes depends on its points at the nose. For half of the airfoils in the database, it is below 0.0004 in `CL` and 0.2% in `CD` up to 5 degrees, and below 0.005 and 1.3% at 12 degrees. For 1 in 20, it is above 0.09 and 25% at 12 degrees. A wing with the `e387` changes by up to 0.06 in `CL` and 4.5% in `CD`, and one with the `naca2412` by less than 0.001 and 0.2%.
  - The boundary layer and the `analysis_confidence` near stall change more than `CL` and `CD`.
  - The parameters that `to_kulfan_airfoil()` gives change much more than the shape: for the `e387`, the `leading_edge_weight` is 0.35, not 0.64. If you compare such parameters, or start an optimization from them, compute them again. Coordinates made of Kulfan parameters (8 per side) still give these back.
- **`AeroBuildup`, wings with a tip wider than the root:** the induced drag was 2 to 3 times too high at a taper ratio of 2. Now it is within 10% of AVL up to 3, without sweep. `oswalds_efficiency()` had the same fault.
- **`AeroBuildup`, wings on one side of the airplane,** such as a fin, or an oblique wing: it no longer matters from which end you draw them. A wing with a taper ratio of 0.4 had 3.6 times the induced drag if you drew it from its tip to its root, and a fin drawn from the top down could lose a third of its side force. (If a chord is an optimization variable, the first cross-section still counts as the root.) Other wings on one side change, too:
  - The neutral point of a swept one moves, by up to 12% of its chord at 30 degrees of sweep. `Cm` of an oblique wing changes by up to 0.08.
  - A fin with its tip in a second fuselage, such as the bullet fairing of a T-tail, had far too much side force since 4.3.0. In one of our airplanes, that of the whole airplane is 27% smaller now.
  - A fuselage at the tip of a wing, such as a nacelle on a pylon, gives it more side force.
- **`np.integrate.quad` and `np.solve_ivp` in optimizations** have the right derivatives. They were wrong if the integrand or the ODE depended on time, so optimizations failed, or ended at a wrong optimum and reported success: moving a block in the best time took 3.10 s instead of 2.45 s. With two or more variables in an integrand, Python could crash.
- **`AirfoilInviscid`** in ground effect gave too much lift: 5% to 11% at a height of half a chord, and 18% to 24% at 0.15 chords, the more the airfoil is cambered. With several airfoils, the share of each one was wrong: that of a flap by 19% in one case. Their sum hardly changes.
- **`stall_margin`** of `get_spanwise_loads()` is negative on a stalled wing with `LiftingLine` and `NonlinearLiftingLine`, too. It was positive there, as if the wing had a reserve.
- **NeuralFoil beyond a physical limit** takes the limit, in optimizations too: a negative trailing-edge thickness or `n_crit` counts as 0, and a forced transition before 0 or after 1 as 0 or 1. These gave absurd results. Give such optimization variables bounds, since beyond a limit their derivatives are zero.
- **`AeroBuildup.fuselage_aerodynamics()`** includes the moment of the induced drag, and a span efficiency of 0.95, as `run()` does.
- **`MSES`** trips the boundary layer on the right side: `xtr_upper` and `xtr_lower` were swapped.
- **Costs:** `electric_aircraft_direct_operating_cost_analysis()` takes $1.20 of landing fees per 1000 lb, not per 1000 kg (1.5% more for a 9-seat airplane), and `modified_DAPCA_IV_production_cost_analysis()` gives dollars of 2024, not of 2023 (2.9% more).
- **An `Airfoil` with the deprecated polar arguments,** but without a lift function, has more lift at a higher Mach number, not less.
- **The old tutorials** had errors. If you used them, check these: the friction on both sides of the wing (wing drag: the "optimal" wing of the first, deliberately naive model has an aspect ratio of 170 and a lift-to-drag ratio of 89, not 296 and 155), a true airspeed that rises with altitude (aircraft noise), what the optimal turnback after an engine failure asks of the pilot, no flow through the walls (flow in a room), and the profile drag in the best lift-to-drag ratio (vortex lattice method).

### Repairs

- `AeroBuildup` and `LiftingLine` can optimize the shape of a fuselage at an angle of attack of exactly 0. The solver stopped with `Invalid_Number_Detected`.
- `XFoil(include_bl_data=True)` gives the right boundary layer data with XFoil 6.99, too. That version writes more columns than older ones, which shifted all data by up to four columns, without an error.
- `Airplane.from_AVL()` puts the two copies of a body with `YDUPLICATE` on both sides, not both on the left.
- `Airfoil.scale()` with a negative `scale_x` keeps a blunt trailing edge.
- `AirfoilInviscid.draw_streamlines()` works with the newest NumPy, `np.deg2rad()` and `np.rad2deg()` take optimization variables with CasADi 3.7, and order `-inf` of `np.linalg.norm()` of a vector of variables is right.
- `Airplane.export_cadquery_geometry()` takes a `Path`, `Polygon.contains_points()` a number together with an array, and `calculate_fuselage_influences()` of both lifting lines several fuselages.
- `draw()` works for a level turn without bank, `qp(x, y, show=False)` keeps the labels of its axes, and `asb.Wing(name="Wing v1.2").save()` adds `.asb` to the name of the file.
- `time_function(repeats=3)` runs the function 3 times (and once to warm up), not 4 times. `po210_specific_power()` is finished. An `InterpolatedModel` that needs a dictionary says so if it gets a number.

## 4.3.3

- `sol(...)` is much faster for a whole airplane or another structure with many variables in it: it evaluates the model once, and no longer once for each number. A script that sizes a small glider takes half the time.
- **Changes numeric output:** `Airfoil` accepts points in the opposite order, which start on the lower surface, and turns them around. You also get these if you flip an airfoil upside down with `coordinates * [1, -1]`. Until now, such an airfoil had a negative thickness and area, and wrong results without an error: a NACA 2412 wing lost 3% of its lift in `AeroBuildup`, and 17% in `LiftingLine`. Coordinates can also be a DataFrame, a `np.matrix`, or text: they become an array of floats.
- **Changes numeric output:** `AeroBuildup` works again for a wing that is drawn as several wings side by side, such as a center section and two outer panels, or a wing and its tip extension. Since 4.3.0, lift and drag could be far off without a warning: a tapered wing in two pieces had a `CL` of -0.18 instead of 0.53. Now, the lift is within 9% of that of the same wing in one piece (13% with 30 degrees of sweep), and the induced drag within about 20%. But a short piece at the tip still gets too much lift: if it has an eighth of the half span, the induced drag is 35% to 60% too high. So if you can, draw such a wing as one `Wing`.
  - The same fault changed the lift of wings that pass closer to each other than a quarter of the chord. Twin fins on a wing, canted by 50 degrees, changed its `CL` by 0.15, and now by about 0.01. A biplane with a gap of a tenth of the chord has 7% to 12% less lift.
  - Other airplanes hardly change: the side force of the fin by up to 2%, and `Cm` by about 0.001 if the wing has a gap at the fuselage.

## 4.3.2

- Airfoils with fewer than about 22 points no longer get absurd shapes when they are converted to a `KulfanAirfoil`, which every analysis with NeuralFoil does. A NACA 4412 with 19 points had a `CL` of 800 at zero angle of attack, and now has 0.41 (with all its points: 0.49). Fits with many weights are smooth now, too: with 12 or 40 per side, they could miss the airfoil by several chords. The airfoils in the database keep their results.
- `.dat` files with a title of two numbers, such as "64 215", no longer take it as the first point of the airfoil.
- `Wing` warns about a control surface that only its last cross-section has. It has no effect, since control surfaces extend to the next cross-section.
- `NonlinearLiftingLine` gives `D_induced` and `D_profile`, like the other analyses. Its `CDp` is the profile drag in `run()`, but the derivative of `CD` by the roll rate in `run_with_stability_derivatives()`.
- `to_kulfan_airfoil(normalize_coordinates=False)` works for repaneled airfoils. It often failed with "SVD did not converge", because of a leading edge at a slightly negative `x`. If the airfoil does not go from 0 to 1, you get a clear error.

## 4.3.1

- **Changes numeric output:** `AeroBuildup` now gives a wing from tip to tip (`symmetric=False`, with cross-sections on both sides of the airplane) the results of the same wing with `symmetric=True`. In 4.3.0, that was only true for flat wings with the same lift on both sides. Wings with `symmetric=True`, and wings on one side of the airplane, such as fins, keep their results. In our checks:
  - `CD` rises by 2% with 10 degrees of dihedral, by 7% with 20 degrees, and by 11% with winglets of a quarter of the half span. `CL` changes by less than 1%.
  - The side force in sideslip, the roll damping, and the roll from ailerons get 18% to 27% smaller.
  - V-tails change more: at 47 degrees of dihedral, `CL` rises by 5% and `CD` by 18%, and the side force and the roll damping get 38% smaller.
  - The two halves can differ, as in an oblique wing.
  - If the root has both twist and dihedral, lift and drag agree within 0.2%, since the two ways to draw the wing give slightly different shapes there.
  - In an optimization, write the y coordinate of the left tip as `-y`, not as a variable of its own. Otherwise, the wing is divided more coarsely, which changed `Cm` by up to 2%, and the small `Cn` in a roll by up to 8%.
- The agent skill says more about the limits of its tools: how to find stall, which drag the vortex lattice leaves out, how to trim flying wings, which moments a rigid body needs, and what needs `opti=opti`.

## 4.3.0

This version covers more of an aircraft design: trim, missions, propellers and engines, flexible wings, flaps and slats, and masses from the geometry. It also corrects many existing models, most of all `AeroBuildup`, control surfaces, and the vortex-lattice and lifting-line methods. Most scripts for 4.2.12 run unchanged, but **many results change**. The largest changes are in `AeroBuildup`: airplanes with a tail have a smaller static margin, and induced drag is about 16% lower.

To finish a project with the old numbers, stay on the old version: `pip install aerosandbox==4.2.12`.

### What is new

- **Trim:** `asb.Trim(airplane, op_point, mass_props, controls=["Elevator"])` finds the angle of attack, control deflections and thrust for steady flight, and the static margin. It solves at once, without `.run()`: read `trim.op_point.alpha`, `trim.deflections["Elevator"]`, `trim.thrust` and `trim.static_margin`.
- **Missions:** `asb.Mission` takes two or three functions of yours, for the drag and the engine, and gives the fuel or battery energy, time and range for climbs, cruises, descents and loiters. `mission.payload_range()` gives the payload-range diagram.
- **Airplanes from other programs:** `asb.Airplane.from_AVL("my_airplane.avl")` and `asb.Airplane.from_XFLR5("my_airplane.xml")`.
- **Loads along the span:** `get_spanwise_loads(wing)` in the vortex-lattice and lifting-line methods gives the local lift, shear, bending moment and torque.
- **`VortexLatticeMethod`** takes arrays of operating points, and models compressibility, ground effect, a water surface, and profile drag.
- **Maximum lift:** `high_lift_wing()` in `aerosandbox.library.aerodynamics`, with or without flaps and slats.
- **Propellers:** `asb.Propeller` and `asb.BladeElementMomentum`, and `motor_propeller_battery_performance()` to match a propeller with a motor and a battery.
- **Engines in flight:** `turbofan_performance()`, `turboshaft_performance()` and `piston_engine_performance()` give thrust or power, and fuel flow, over speed, altitude and throttle.
- **Flexible wings:** `asb.AeroelasticAnalysis` finds the shape of a wing in flight, and the speeds of divergence and flutter. `aerosandbox.structures.CantileverBeam` sizes a spar.
- **Masses from geometry:** `wing.mass_properties(density=30, areal_density=0.1)`, also for fuselages and airplanes.
- **Load factors:** `flight_envelope()` in `aerosandbox.library.regulations.far_part_23` gives the V-n diagram, from maneuvers, gusts and stall.
- **Help with optimization:** `opti.check()` finds mistakes in a model, `opti.explain_infeasibility()` names the constraints that conflict, `opti.solve_multistart()` looks for other optima, and `sol.sensitivity(parameter)` tells how much a parameter matters.
- **Trajectories:** the collocation method `"hermite_simpson"` needs far fewer points, and `dyn.simulate(time, add_forces, controls)` checks a solution with an accurate ODE solver.
- **Airfoil finder:** `asb.find_airfoils(CL=[0.9, 0.3], Re=[100e3, 200e3])` lists the airfoils with the least drag at these conditions.
- **NeuralFoil 0.4:** its new neural networks are closer to XFoil, most of all for airfoils with flaps.
- **Any fluid:** `asb.UniformFluid` replaces the `Atmosphere`, for hydrofoils, wind tunnels, or Mars.

### What to check in your code

- **Floats instead of arrays of length 1.** For one operating point, `AeroBuildup` and `get_aero_from_neuralfoil()` now return floats, so `float(aero["CL"])` works with NumPy 2.4, too. Remove `[0]` after results:
  - `aero["CL"][0]` still works, with a `DeprecationWarning`. `(aero["CL"] / aero["CD"])[0]` fails, and so does `[0]` on results of wing or fuselage components and of `get_modes()`.
  - `len()`, `max()`, `.tolist()[0]`, `np.concatenate()`, `pd.DataFrame({"CL": aero["CL"]})` and loops fail on a float. Use `np.atleast_1d(aero["CL"])` where you need an array, and `pd.DataFrame([aero])` for a table.
  - Shapes lose the axis of length 1: `CL` collected from `n` runs is `(n,)` instead of `(n, 1)`, `np.array(aero["F_g"])` is `(3,)`, and `LiftingLine.vortex_strengths` is `(n,)`.
- **`.asb` files from 4.2 or earlier:** convert each file once, with `asb.load("plane.asb", allow_pickle=True).save("plane.asb")`. Do this only with files that you trust, since old files can run code. AeroSandbox 4.2 cannot read the new files. For functions, your own subclasses, and `AVL`, `MSES` and `XFoil` analyses, use `.save(allow_pickle=True)`; `.save()` raises an error.
- **Misspelled arguments** of `Wing` and `Airfoil` give a `FutureWarning`, and will be an error in a later version. As before, they have no effect. Unknown states in `get_new_instance_with_state()` raise a `ValueError`; they used to be ignored.
- **Small airplanes** (Reynolds numbers below about 200,000): use `asb.AeroBuildup(airplane, op_point, model_size="medium")`. At a Reynolds number of 50,000, the RMS error of `CL` for airfoils, against XFoil, is then 0.014, instead of 0.05 with the default size. An optimization takes about 3 times as long.
- **`model_size`:** NeuralFoil now has the sizes "xsmall", "small", "medium", "large" and "xlarge". Change "xxsmall" to "xsmall", "xxlarge" to "large", and "xxxlarge" to "xlarge"; the old names still work for now. The defaults are one size smaller than before, and at least as accurate.
- **Airfoil classes with your own `get_aero_from_neuralfoil()`**, such as one that trips the boundary layer, still work in `AeroBuildup`. The lifting lines, which ignored your method, now use it, and so does the profile drag of `VortexLatticeMethod`. Your method must accept CasADi expressions in every optimization, and always in `NonlinearLiftingLine`. Between two different airfoils, it is not used, and you get a warning.
- **`VortexLatticeMethod` at Mach 1 and above** raises an error. Use `AeroBuildup`.
- **Constraints that the solver cannot change**, because they contain only parameters and frozen variables: `opti.solve()` now checks them with the current values, and raises a `RuntimeError` if one is violated; `opti.solve_sweep()` counts that run as failed. To solve anyway, use `asb.Opti(ignore_violated_parametric_constraints=True)`.
- **Variables with `log_transform=True`** are now scaled by their initial guess. If 4.2.12 solved your problem and 4.3.0 does not, first give these variables `scale=1`, as before.
- **`asb.AVL` results** now use the axes of the other analyses: wind axes for `CL`, `CD` and `CY`, body axes for `Cl`, `Cm` and `Cn`, and the same for their derivatives. If your code converts them, remove that. The old `CY`, in body axes, is now `CY_b`. To run an exported `.avl` file yourself, start AVL in its folder.
- **AVL's control variables** (`d1` in a `run_command`, `CLd01` in the results) now belong to one wing each. Take a wing with a flap and an aileron, and a tail with an elevator. Before, `d1` moved the flap and the elevator together. Now, the flap is `d1`, the aileron `d2`, and the elevator `d3`, so you trim with `"d3 pm 0"`. Nothing changes if only one wing has control surfaces.
- **`aerosandbox.numpy` with optimization variables:** `np.array([a, b])` makes each vector a row, so `np.array([0, x, 1])` with a vector `x` raises an error (to join them end to end, use `np.concatenate([0, x, 1])`), `np.interp` no longer extrapolates, and `np.dot`, `np.diff` and others follow NumPy. If you give `np.integrate.solve_ivp` an expression instead of a function, and its states are separate variables, add `y_variables=[x, v]`, in the order of `y0`: their order could be wrong before, without an error.
- **Workarounds:** `thrust_turbofan`, `sears_haack_drag`, `AirfoilInviscid` and `gearbox_ratio` had errors that are now fixed. If your code corrects for them, remove that.
- **Control surfaces of a translated wing:** `Wing.translate()` now copies them. If you change your `ControlSurface` afterwards, the translated wing keeps the old deflection. Use `airplane = airplane.with_control_deflections({"Elevator": 5})`.
- **Leading-edge surfaces** (`trailing_edge=False`): a positive deflection turns the edge up, so a drooped slat has a negative one. Before, `AeroBuildup` and the lifting lines treated them as trailing-edge surfaces.
- **All-moving tails** in Raymer's transport weights need `asb.ControlSurface(hinge_point=0)` in their cross-sections. Without it, `mass_hstab` is that of a conventional tail, 12.5% lighter.
- **`black_box()`** passes scalars to your function as floats: remove `x.full()` and `x[0]`.
- **`TubeSparBendingStructure`:** `beam.stress_axial <= 500e6` limits the stress for upward loads only, as before. Our old example had only this line. Add `beam.stress_axial >= -500e6` for downward loads.
- **Subclasses of `AeroBuildup`:** `run()` no longer calls `wing_aerodynamics()`. Override `run()`.
- **Removed:** `aerodynamics.aero_2D.IBL2`, an empty class, and `aerodynamics.aero_2D.airfoil_optimizer`, a script that no longer ran. See the tutorial "NeuralFoil Optimization".
- **NeuralFoil's version** has no upper limit any more, so `pip` can install a later one, which can change your results. To keep them, fix the versions of both packages in your project.
- **New warnings** about old code that still works: `Airplane.export_XFLR()` (now `export_XFLR5_xml()`), `peak_sun_hours_per_day_on_horizontal()`, and old arguments of `Airfoil()` and `get_kulfan_coordinates()`.

### Numbers that change

Check again what you calibrated with earlier results. "Before" means 4.2.12. We compare with AVL, a widely used vortex-lattice program.

`Clb` is the change of the roll coefficient `Cl` with sideslip. The last letter tells what changes: `a` is the angle of attack, `b` the sideslip, and `p`, `q` and `r` are the roll, pitch and yaw rates. Derivatives are per radian. An airplane is stable with negative `Cma` and `Clb`, and positive `Cnb`.

#### `AeroBuildup`

An airplane with a tail is less stable in pitch than 4.2.12 said. Check its center of gravity, and trim it again.

| What | Change | Accuracy |
|---|---|---|
| Static margin with a tail | Lower: the wings now feel each other's flow, such as the downwash on the tail. | 36 random airplanes: the median difference from AVL falls from 14% to 2% of the chord, the largest from 21% to 9%. Expect larger differences if the wing has a gap at the fuselage, or the tail has a low Reynolds number. |
| Induced drag | 16% lower. Before, it included some viscous drag, which was then counted twice. | Plain wings: 2% to 12% from AVL (before: 21% to 35%). |
| Induced drag of several wings | From the lift of each wing. At the same lift, a biplane with a gap of half the span has about half of before, including the 16% above; a tail with much lift or down-force adds up to 54%. | Within 14% of AVL. |
| Lift from camber and control surfaces | Lower: it now gets the finite-wing correction. NACA 4412, aspect ratio 8, zero angle of attack: `CL` = 0.38 (before: 0.47). | AVL: 0.36. With a flap at 5 degrees, within 6% of AVL (before: 19% to 40% too high). |
| `Cm` | Includes the moment of the induced drag: up to 0.05, if the reference point is 2 chords above or below the wing. | |
| `Clb` from sweep | Was missing. Aspect ratio 8, 30 degrees of sweep, 4 degrees angle of attack: -0.046. | AVL: -0.069. |
| `Clb` from dihedral | Weaker; it was up to 95% too strong. | Within 13% of AVL, and 17% of five wings that NACA measured. |
| V-tails | They had up to 39% too little lift slope, and 45% to 90% too much side force. | Within 9% of AVL, up to 60 degrees of dihedral. |
| Roll from ailerons | Smaller; it was at least 33% too high. | 19% below to 10% above AVL. |
| `Clp` (roll damping) | Wings drawn with many sections: 20% to 50% less damping. Wings drawn with one section and without taper: 30% less at an aspect ratio of 3, 3% less at 8, and 7% more at 12. A taper ratio of 0.5 adds about 10 percentage points, and one of 0.3 about 20. | |
| `Clr`, `Cnp` | Larger for wings drawn with one section, which lost 25% to 30% of `Clr` and a third of `Cnp`. | 18 random airplanes: median difference from AVL of 0.005. |
| Tapered wings drawn with one section | As with many sections. For a NACA 2412 at 3 degrees and a taper ratio of 0.5, `Cm` changes by -0.002, `CL` by up to -0.2%, and `CD` by up to -0.5%; at 0.1, by -0.012, -1.3%, and -2.5%. | |
| Winglets | A vertical winglet of 10% of the half span saves 10% of the induced drag (before: 16%), one of 20% saves 19% (before: 27%). At low lift, it can raise the total drag. | AVL: 11% and 19%. |
| Induced drag of rolling wings, and of toed or cambered twin fins | Was missing. | |
| Derivatives by `p`, `q` and `r` | A finer step. `CDq` of a light airplane was 32% off, the others by up to 1.5%. The same in the vortex-lattice and lifting-line methods. | Within 0.6% of central differences. |
| Fuselages, also in `LiftingLine` | They destabilize less. In yaw, the effect was about 50% too large. In pitch, the moment around the middle of the body falls by 40% to 70%; around a point far away, such as the nose, it can change much more. | Boeing 747: `Cma` = -1.81 (before: -3.16; measured: -1.26). |
| Fins on a fuselage (`symmetric=False`) | About 50% more side force, so more stability in yaw. | Boeing 747, with both changes: `Cnb` = 0.08 (before: -0.03; measured: 0.15). On four airplanes, it is still 38% to 72% too low. |

Also in `AeroBuildup`: `run_with_stability_derivatives()` was wrong for arrays of operating points (`Cnb` by up to 80%), and changed your arrays.

#### Airfoils

Most of these are changes of `get_aero_from_neuralfoil()`, and so also of `AeroBuildup` and the lifting lines.

- **Airfoil files in the Lednicer format**, as many on the UIUC website, were read in the wrong order, without an error. Repeat analyses with such files.
- **NeuralFoil 0.4:** for 12 airfoils at Reynolds numbers of 100,000 to 6 million and up to 8 degrees, the median change is at most 0.006 in `CL` and 1.4% in `CD`. With flaps, the RMS error against XFoil falls from 0.050 to 0.042 in `CL`, and from 12% to 10% in `CD`. At Reynolds numbers below about a million, the lift curve of thin airfoils is as uneven near zero lift as that of XFoil, so stability derivatives can change a lot there, and with `model_size`.
- **Control surfaces** now change the pitching moment, and no longer give far too much drag ([#170](https://github.com/peterdsharpe/AeroSandbox/issues/170)), since a deflection bends the camber line. For a NACA 0012 at 2 degrees and a Reynolds number of 1e6, 10 degrees of a 30%-chord flap change `CM` by -0.104 (before: -0.004; XFoil: -0.099), and `CD` is 0.0113 (before: 0.0177; XFoil: 0.0115). Leading-edge surfaces used to act as trailing-edge ones.
- **Lift due to control surfaces** changes, too: it rises by up to about 20% at small deflections (54% for a flap of 10% of the chord), and falls by up to 11% at large ones. In 14 cases (NACA 0012, NACA 2412 and SD7037; -10 to 20 degrees), it is within 11% of XFoil, and mostly within 4% (before: 35% too low to 23% too high).
- **Transonic flow**, from about Mach 0.5, and at high lift from Mach 0.35: more lift and much less drag above about 1.5 degrees. For the NACA 0012 at Mach 0.5 to 0.8, the RMS error against NASA's measurements falls from 0.24 to 0.03 in `CL`, and from 0.032 to 0.008 in `CD`. Two cases are worse, so check designs there with another tool: for the SC1095 and SC1095-R8 airfoils above a lift coefficient of 0.5, the drag rises at a Mach number about 0.09 too high (before: 0.01), and for the RAE 2822 at 1 degree and Mach 0.77, `CD` is 0.0073 (before: 0.0157; the CFD code SU2: 0.0168).
- **Subsonic lift and pitching moment** are 0.45% higher, since the compressibility correction was not exactly 1 at Mach 0.
- **Supersonic drag** includes the wave drag due to lift. At Mach 1.5 and 2 degrees, a NACA 0012 has 0.0049 more `CD` than at 0 degrees (before: 0.0002; linear theory: 0.0044).

#### `VortexLatticeMethod`

- **Lift and induced drag** are as accurate on the default mesh as on a fine one. For ten wings without a tail, `CL` is within 0.3% and `CD` within 1.1% of AVL on a fine mesh (before: up to 10% and 20% off). The lattice now has the control points of AVL, and the drag that a wing causes by itself is that of its wake far downstream. For 40 random airplanes, 4 x 4 panels per section are now more accurate than 10 x 10 were. An optimized wing with 2 or 3 strips per section really has the drag that the optimizer claims, within 0.5%.
- **Several wings:** lift and drag could be badly wrong where the wake of a wing passes close to a tail or a canard at the same height. Now each strip feels about the mean of the flow over its width there.
- **New warnings:** `run()` tells you if two wings overlap in the same plane, such as a wing and its flap, which gives wild results. It also does if there is a small gap between two wings, or if a fin stands on a wing between two cross-sections of the wing: then the force on the fin is up to 50% too small. A cross-section there cures it.
- **Compressibility**, by the Prandtl-Glauert equation, as in AVL: for an unswept wing with a tail, `CL` rises by 3.5% at Mach 0.3, 17% at Mach 0.6, and 41% at Mach 0.8 (27% with 35 degrees of sweep), within 0.3% of AVL.
- **Camber:** a share of the lift of about 1/`chordwise_resolution` was lost. For a NACA 4412 wing with an aspect ratio of 8 at zero angle of attack, `CL` is 0.348, as in AVL (before: 0.325). With `chordwise_resolution=1`, the lift of cambered airfoils can more than double: it was far too low. Now it can be too high, by about 17% for a DAE11 wing at 4 degrees, so use 4 panels or more.
- **Steps in chord, sweep or twist** no longer give wild results, even if you draw them as a transition of 1 cm. If a transition is much shorter still, you get a warning: put the two cross-sections at the same place instead.
- **Sideslip and rates** include the force on the chordwise vortices. With 30 degrees of sweep, an aspect ratio of 8 and an angle of attack of 6 degrees, `Clb` is -0.100 (before: -0.062); without sweep, -0.046 (before: 0). Lift, drag and pitching moment in symmetric flight do not change.
- **Rotation rates** (`p`, `q`, `r`) turn the airplane about `xyz_ref`, instead of the origin. For 40 random airplanes, `CLq` was off by 9.7 and `Cmq` by 5.0 (medians against AVL), and now by 0.01 and 0.02.
- **Wings with taper and twist** in one section keep their shape when they are divided into strips. With 3 degrees of washout and a taper ratio of 0.47, `CL` rises by about 0.03; with 10 degrees and 0.2, by about 0.2 (from 0.50 to 0.69, as in AVL). For another distribution of twist, add cross-sections.

#### `LiftingLine` and `NonlinearLiftingLine`

The changes to airfoils, sideslip, rotation rates, and wings with taper and twist apply here, too. In addition:

- **Swept wings** have the right lift, by simple sweep theory. With an aspect ratio of 8 and 40 degrees of sweep, at 4 degrees, `CL` is 0.278 (before: 0.225; AVL: 0.263). Maximum lift falls with the cosine of the sweep: with 45 degrees, a NACA 2412 wing reaches 1.17 (before: 0.66).
- **Steps in chord and strakes** work. A step from 1 m to 0.7 m within 1 mm gave a `CL` of 4.49, and now 0.360 (vortex lattice: 0.345). Above 60 degrees of sweep, these methods are less accurate.
- **The number of strips** hardly matters any more. For a tapered wing with 35 degrees of sweep, `CL` is 0.376 with 4 strips per section and 0.375 with 16 (before: 0.317 and 0.290; AVL: 0.364). With 4, the induced drag of 11 of 12 wings is within 3% of that on a fine mesh, and that of the other within 6%. Unswept, these methods also give about 7% more lift than AVL.
- **Several wings:** lift and neutral point could be badly wrong where the wake of one wing passes close to another, such as the tail. This is cured as in the vortex lattice. Other airplanes with several wings change slightly.
- **Corners and joints**, such as a winglet, a root with much dihedral, or a fin or strut on a wing, no longer add drag that grows with the number of strips. A winglet has the same effect as a part of the wing and as a `Wing` of its own. Before, a strut under a wing could give any lift, depending on where it ends.
- **Stall in `LiftingLine`** no longer comes too early: a rectangular SD7037 wing reaches a `CL` of 1.24 (before: 1.04), about as in `NonlinearLiftingLine` (1.22). NeuralFoil's maximum lift is often too high for thick airfoils, so four wings in NACA TN 1270 are 8% to 29% above the measurements (before: -16% to +5%). At small angles, `CL` is about 4% lower. Past stall, a NACA 2412 wing at 20 degrees has a `CL` of 1.47 and a `CD` of 0.20 (before: 0.92 and 0.09).
- **Rotation rates in `LiftingLine`** change the angle of attack of each section. `Clp`, `Cmq` and `Cnr` were at most 4% of AVL's.
- **Pitch and yaw rates** act at 3/4 of the chord, as thin-airfoil theory says. `CLq` of a rectangular wing with an aspect ratio of 8 is 5.1 (before: 0; vortex lattice: 4.7).

#### `asb.AVL`

- With the new axes (see above), `Cnp` and `Clr` of a typical airplane at 7 degrees change by up to 0.07. `F_b` and `F_g` were wrong in sideslip.
- With a relative `working_directory`, or a very long path, AVL used flat airfoils and no fuselages, without an error. Repeat such runs.
- Files have the airfoils as they are, up to 300 points, instead of a spline through 99. `CL`, `CD` and `Cm` change by up to 2%.

#### Other analyses and geometry

- **`get_modes()`:** Exact eigenvalues, instead of approximations that were often off by a factor of 1.5 to 2. Within 1% of published data for the Boeing 747 and the Navion.
- **`Atmosphere` (default):** Closer to the standard atmosphere: the temperature was up to 3.2 K off, and is within 0.2 K below 18 km (1 K near 11 km). The density error falls from 1.4% to 0.5%.
- **`indicated_airspeed()`:** Includes compressibility. It was 0.5% too high at Mach 0.2, and 2% at Mach 0.78 at 35,000 ft.
- **`density_altitude()`:** Right above 11 km. It gave 15,591 m at 15,000 m.
- **`PerfectGas`:** Specific heats that agree with the gas constant: 1004.685 and 717.632 J/(kg K). Work and heat change by up to 0.7%.
- **`Fuselage.area_wetted()`:** Includes the slope of the skin and flat ends: +0.9% for an airliner (+0.8% fuselage drag in `AeroBuildup`), +4% for a pod 3 diameters long, up to +30% for blunt bodies. Raymer's and Torenbeek's fuselages get heavier.
- **`Fuselage.volume()`:** Was too low if width and height change by different ratios: by up to a third for a body that ends in an edge. Rounded boxes change by up to 0.6%, also in drag.
- **`Fuselage.length()`, `area_projected()`, `x_centroid_projected()`:** Work in any direction. A vertical pod had a length of 0.
- **Reference span `b_ref`:** A wing that is not symmetric, given from tip to tip, had 1.5 times its span.
- **`Wing.span(type="z")`, `Wing.area(type="xy")`, etc.:** Always positive. The two sides of a V-shaped wing canceled.
- **Wings given from tip to tip** (`symmetric=False`, with cross-sections on both sides of the airplane): `mean_sweep_angle()`, `taper_ratio()` and `mean_dihedral_angle()` compared the two tips, so the sweep was 0. `AeroBuildup` gave such a wing 11% too much lift at 35 degrees of sweep; now its results are those of the same wing with `symmetric=True`, if the wing is flat and both halves have the same lift.
- **`Airfoil.repanel()`:** Keeps the straight edges of polygons, such as flat plates, which got up to 13 times their area. Smooth airfoils with 7 points per side or fewer lose up to 10%: give them more points.
- **`AirfoilInviscid`:** `Cl` was right only at 1 m/s and a chord of 1 m. With open or cusped trailing edges, lift was up to 6% too low.
- **`KulfanAirfoil`:** `TE_angle()` was too large for thick trailing edges, and `LE_radius()` too small (NACA 23012: 0.0019, now 0.017).
- **Airfoils `naca23021`, `mh112`:** Their coordinates in the database were broken.

#### Library functions

- **`thrust_turbofan`:** 168 times lower (a unit error).
- **`electric_propeller_propulsion_analysis`:** A `gearbox_ratio` of 5 means that the motor turns 5 times faster than the propeller, as documented. It was the other way around.
- **`mass_ESC`:** New fit: 54 g for 1.2 kW (before: 29 g).
- **Torenbeek's `mass_propeller`:** 35% lighter with 2 blades, 57% with 4.
- **Raymer's transport weights:** Without `ControlSurface` objects, `mass_wing`, `mass_flight_controls` and `mass_hydraulics` assume typical ones (before: 0 kg), and `mass_hstab` a conventional tail (12.5% lighter). Tails that already have an all-moving surface are 6.7% lighter, and `mass_nacelles` of a 737 is 7% heavier. A flap over several sections counts once: `mass_flight_controls` gets 20% lighter with 2 sections, and 40% with 4.
- **Raymer's general aviation weights:** Fixed landing gear saves 1.4% of the takeoff mass (before: 0.7%). `mass_vstab` changes by about 1%.
- **`Cf_flat_plate`:** 2% lower at a Reynolds number of 1e6, 6% at 1e8, 12% at 1e9. `"hybrid-sharpe-nonconvex"`: 8% lower at 5e5, 19% at 1e9.
- **`Cd_cylinder`:** Higher at supersonic crossflow and Reynolds numbers above 300,000: about 4 times at 500,000, and 1.6 times above 10 million, also for fuselages in `AeroBuildup`.
- **`sears_haack_drag`:** Returns the drag area, as documented.
- **`induced_drag_ratio_from_ground_effect`:** At a height of 0.25 spans, 77% of the induced drag remains (before: 91%; vortex lattice: 79%).
- **`oswalds_efficiency(method="kroo")`:** New input `CD0`, by default 0.02: about 0.13 lower for a jet transport.
- **`solar_flux`, `airmass`:** Less light when the sun is low: a horizontal panel at 18 km and 40° N gets 12% less energy per day in winter, 3% less in summer; at sea level, 11% less in winter. With a high sun, up to 4% more at sea level. At altitude, the sun sets later (4.3° below the horizontal at 18 km).
- **Unsteady lift:** The added-mass lift doubles, as in Theodorsen's theory (`added_mass_due_to_pitching`, `pitching_through_transverse_gust`, `TransverseGustPitchControl`). `TransverseGustPitchControl` is right for uneven time steps.
- **`plate_buckling_critical_load`:** `"free-free"` is for a plate with both sides free. It gave the load for one pinned side, 12 times too high for 1 m x 0.2 m; for that case, use `"pin-free"`.

#### Interpolation and `aerosandbox.numpy`

- `UnstructuredInterpolatedModel` no longer depends on the units of its inputs. With Mach and Reynolds number, it was useless, and now has an error of about 0.1%. In polars from `Airfoil.generate_polars()`, lift and drag change by up to about 1% at 4 degrees.
- `np.softmax_scalefree` and `np.softmin_scalefree` set the softness for each element of an array by itself.

### All changes by area

For reference: read the parts that you use.

#### `AeroBuildup`

- New results: the wave drag `D_wave` (part of `D_profile`), and `analysis_confidence`, NeuralFoil's lowest confidence in any airfoil.
- At high Mach numbers, in sideslip or with roll or yaw rates, the drag of a swept wing no longer depends on the side of the wind.
- Pointed wing tips work, forces are 0 at zero airspeed (coefficients stay undefined), and gradients are finite with flow normal to a wing. All were NaN. A negative airspeed or chord still gives NaN, so that an optimizer backs off.
- Draw C-wings and box wings as separate wings; as one `Wing`, they get 20% to 35% too much lift. For vertical pods, use only the drag.

#### Vortex lattice and lifting lines

- `VortexLatticeMethod` takes arrays, such as `alpha=np.linspace(-5, 10, 50)`, much faster than a loop. Stability derivatives are about 5 times faster.
- `ground_effect=True, ground_effect_height=-3` puts the ground 3 m below the origin of the geometry, as in `asb.AVL`. For fast hydrofoils, `free_surface_height=0.5` puts a water surface 0.5 m above it. Both agree with AVL within 1%.
- `include_profile_drag=True` adds NeuralFoil's profile drag. For four thick wings in NACA TN 1270, the minimum drag is 15% to 23% below the measurements.
- `get_spanwise_loads(wing)` gives loads per meter of span, and those inside the wing, e.g., `loads["root_bending_moment"]`. With `include_stall_margin=True`, it shows where the wing stalls first ([#122](https://github.com/peterdsharpe/AeroSandbox/discussions/122), [#125](https://github.com/peterdsharpe/AeroSandbox/discussions/125)).
- `NonlinearLiftingLine` takes about 10 s instead of 150 s for an airplane with 42 sections, and finds solutions near stall more often. It has `run_with_stability_derivatives()`.
- If `NonlinearLiftingLine` finds no solution, its error names alternatives. `LiftingLine` warns if it does not converge.
- A run of `LiftingLine` takes a fifth of the time of before in attached flow, but an optimization takes 1.5 to 4 times as long.
- `LiftingLine` works at zero airspeed, and with air from the side or from behind (it gave NaN). `run_with_stability_derivatives()` no longer changes an `OperatingPoint` with NumPy arrays, which gave wrong derivatives.
- Errors are clear for wings without cross-sections, and for arrays of operating points in the lifting lines.
- `calculate_induced_velocity_point_source()` smooths the flow within its `viscous_radius`; it used to do so within the square root of it.

#### Airfoils

- `Airfoil` finds names in any case, with or without spaces, hyphens and underscores, such as `"Clark Y"`. An unknown one raises a clear `ValueError` when you analyze it.
- `asb.find_airfoils()` can limit the thickness, the moment, and NeuralFoil's confidence. `asb.airfoil_names()` lists all 2,174 airfoils.
- AeroSandbox keeps its own correction for compressibility, and does not use NeuralFoil's new input for the Mach number: up to the critical Mach number, its drag is closer to that of MSES and XFoil 7.
- `get_aero_from_neuralfoil()` returns the wave drag `CD_wave` (part of `CD`), and takes lists. Wave drag now begins at a fixed distance below `mach_dd`; `mach_crit` keeps its meaning.
- `Airfoil.add_control_surface()` also changes the moment and drag of polar functions (without coordinates, as for a NACA 0012). `generate_polars()` accepts lists.
- `Cl_max_airfoil()` and `high_lift_airfoil()` give the maximum lift of airfoils. For NACA 4-digit, 5-digit and 6-series airfoils at high Reynolds numbers, choose `method="datcom"` in the first: over 55 airfoils, the RMS error is 4.5%, against 20% with NeuralFoil, the default. For modern airfoils, these charts are up to 30% too low.
- `high_lift_wing(wing, op_point, devices={"Flap": "slotted"})["CL_max"]` takes plain, split, slotted, double-slotted and Fowler flaps, and leading-edge flaps and slats, by the USAF Datcom. With `Cl_max_method="datcom"`, for older NACA airfoils, seven wings in NACA TN 1270 are 3% to 10% too low, and four light airplanes have an RMS error of 13%; with the default, 5% to 25% too high, and 18%.
- `AirfoilInviscid` no longer changes your airfoil, or prints the log of the solver. `calculate_induced_velocity_line_singularities()` had a sign error for sources that vary along the panel. `asb.MSES` uses `mset_alpha`, which it ignored.

#### AVL, XFLR5, and CAD files

- `asb.MassProperties.from_AVL()` and `from_XFLR5()` read masses. A warning lists what AeroSandbox cannot represent.
- `asb.AVL` returns the derivatives of `CD`, such as `CDa`. Vortex spacings in `analysis_specific_options` can be AVL's own numbers, such as `-1.1`.
- `.avl` files name the control surfaces in comments. `export_AVL(include_fuselages=False)` has an effect. Long, non-ASCII airplane names work. AVL no longer reads `Iyz` as 0 from `export_AVL_mass_file()`.
- `export_XFLR5_xml()` gives the right shape of wings with dihedral, winglets, twist, or a gap at the center, and makes a mirrored pair of fins a double fin. It changes the root twist of wings with dihedral, because XFLR5 twists the root about the y-axis (with 37° of dihedral, -4° becomes -5.0°), and warns if this turns the root chord sideways by more than 1°.
- `export_cadquery_geometry()` (STEP files) gives closed solids, also with pointed tips, and right shapes at winglets and tilted fuselage sections. It includes control deflections and propulsors. A wing with a step becomes several solids.

#### Airplanes and geometry

- Wings may start at a pointed tip, and may have a step in chord (two cross-sections at the same place), also with optimization variables. A wing without any span raises a clear error, instead of giving NaN.
- Tilted `FuselageXSec` and `Propulsor` objects have the right size; they shrank.
- Drawings show control deflections (except leading-edge ones), and propulsors in all backends. With Matplotlib, `draw()` uses the `color` of components and returns the axis. `draw_three_view()` accepts larger arrays of `axs`. The meshes for analyses stay undeflected.
- `Wing.deform(displacements, twist, axis_x_over_c)` moves and twists the cross-sections of a wing.
- `subdivide_sections()` keeps the color, the direction of tilted fuselage sections, and the shape of tapered, twisted wing sections.
- `Airplane.aerodynamic_center()` uses its `chord_fraction`. `Wing.get_control_surface_names()` lists each name once. The faces of `Wing.mesh_body()` all point outward. `WingXSec.translate()` copies control surfaces, too.
- If you misspell an argument of most classes, the error names those that exist.
- Nosecone shapes can be imported from `aerosandbox.geometry.nosecone_shapes`.

#### Flight dynamics, trim, and loads

- `asb.Trim` also climbs, glides and turns, for arrays of speeds. It runs with `AeroBuildup` (the default), `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine` and `AVL`. With the first three, it can be part of an optimization (`opti=`).
- `asb.get_modes()` and the rigid-body `Dynamics` classes raise a clear error if a moment of inertia is zero, as in `asb.MassProperties(mass=1)`; modes were NaN. `dyn.draw()` shows the angle of attack of point masses.
- `asb.get_modes()` is more accurate if `aero` has all derivatives, as from `run_with_stability_derivatives()`. Unlike AVL, it leaves out the mass of the surrounding air, which matters for light gliders. `asb.get_linearized_dynamics()` gives the system matrices for control design.
- `plot_flight_envelope()`, `gust_load_factors()` and `design_gust_velocity()` are in `aerosandbox.library.regulations.far_part_23`, and `limit_load_factors()` for transports is in `far_part_25`. `airplane_response_to_gust()` in `aerosandbox.library.aerodynamics.unsteady` gives the load factor over time.
- `dyn.simulate()` works for all `Dynamics` classes ([#139](https://github.com/peterdsharpe/AeroSandbox/discussions/139)). `dyn[i]` and `for d in dyn` keep the forces and moments that you applied. Rigid-body classes no longer round small negative angles to zero.
- `DynamicsPointMass3DCartesian`, `DynamicsRigidBody2DBody` and `DynamicsRigidBody3DBodyEuler` solve from initial guesses of zero, without "Invalid_Number_Detected".

#### Propulsion

- `asb.Propeller` consists of blade cross-sections (`asb.PropellerXSec`), or comes from `from_diameter_and_pitch()`. It can be part of an `Airplane`. `asb.BladeElementMomentum` gives thrust, torque, power, efficiency and blade loads, from hover to windmilling.
- `motor_propeller_battery_performance()` in `aerosandbox.library.propulsion_electric` takes a throttle or a thrust, and gives rpm, current, voltage and efficiencies.
- The engine models are in `propulsion_turbofan`, `power_turboshaft` (also for turboprops) and `power_gas` of `aerosandbox.library`, and start from the sea-level rating. For 118 turbofans, the cruise thrust is 3% too high on average, with a standard deviation of 14%, and the fuel consumption 1%, with 6%.
- `mass_motor_electric(method="ndarc")` sizes a motor by its torque. The default makes slow, large motors many times too light. `"hobbyking"` and `"burton"` warn about a `kv_rpm_volt` or `voltage`, which they ignore.
- `motor_electric_constants()` estimates a motor's resistance and no-load current. `propeller_shaft_power_from_thrust` and `electric_propeller_propulsion_analysis` work at zero airspeed.

#### Structures and masses

- `CantileverBeam` bends in both directions and twists, under distributed loads, point loads, and its own weight.
- `TubeSection`, `BoxSection`, `IBeamSection` and `SkinSection` (an airfoil's skin, or a D-box) in `aerosandbox.structures` give mass, stiffness, stresses, and margins to breaking and buckling. `laminate()` gives the properties of carbon fiber with plies at 0, 45 and 90 degrees.
- `asb.AeroelasticAnalysis` uses `VortexLatticeMethod`, and works inside an `Opti` problem and as the `analysis` of `asb.Trim`. `get_divergence_speed()` and `get_flutter_speed()` (a first estimate) give the critical speeds. For the Pazy wing, a wind-tunnel benchmark that bends by up to 46% of its span, the deflection is within 3% of the nonlinear code SHARPy, and 5% to 11% below the measurements.
- `TubeSparBendingStructure` takes point loads, such as `bending_point_forces={1.5: -200}` (location [m]: force [N]), and optimization variables for loads and length. It solves much more often, above all for spars under 1 m, and also with a net force of zero. If diameter and wall thickness are both free, set a minimum diameter.
- `mass_properties()` takes a `density` [kg/m³], an `areal_density` for the skin [kg/m²], and a `linear_density` for a spar [kg/m]. `aerosandbox.library.mass_structural` has typical `material_densities` and `material_areal_densities`.
- New inputs for weight models: `thickness_to_chord` (Raymer's wings and tails), `control_surface_area` (his transport `mass_wing`), `gear_load_factor` (his landing gears), `design_mass_TOGW` and `K_h` (his general aviation `mass_hydraulics`, which is almost nothing without them, and warns), and `k_e` (Torenbeek's `mass_wing`).

#### Missions and costs

- `asb.Mission` takes the drag and the engine as functions: any analysis, a fitted polar, or a constant lift-to-drag ratio. `mission.run(mass_final=..., distance=...)` gives the fuel for a range. It works inside `Opti`. For a Boeing 737-800, the range is within 5% of Boeing's payload-range diagram.
- `jet_transport_direct_operating_cost_analysis()` in `aerosandbox.library.costs` gives the cost of an airliner's flight, by NASA's method of 1995.
- `field_length_analysis_torenbeek` gives NaN for designs that cannot climb, and an error only if none can. Like `field_length_analysis`, it accepts arrays of `n_engines`.

#### Optimization

- `print(opti.check())` looks for NaN, variables without effect, and too many equations ([#154](https://github.com/peterdsharpe/AeroSandbox/issues/154)), and names the lines of code.
- `opti.explain_infeasibility()` also suggests a small change. `print(sol.sensitivity_report())` shows the parameters and constraints that matter most ([#126](https://github.com/peterdsharpe/AeroSandbox/discussions/126)). `Opti.parameter()` accepts a `name` for it.
- `method="hermite_simpson"` works in `constrain_derivative()`, `derivative_of()`, `dyn.constrain_derivatives()` and `np.integrate_discrete_intervals()`, and needs an odd number of points. On a test problem with 161 points, its error is 1,600 times smaller than the default's.
- Problems with large variables with `log_transform=True`, such as an energy in joules, could report success far from the optimum. Right optima stay the same, but some problems solve more often and some less.
- `set_initial_from_sol(sol, initialize_duals=True)` has an effect: it saves iterations close to `sol`, but can fail further away.
- `opti.variable()` without an initial guess starts within its bounds.
- `opti.subject_to()` accepts generators, which it dropped, and is about 10 times faster for many separate constraints.
- `opti.derivative_of()` works with arrays as `derivative_scale`. The functions for derivatives accept values that are the same at all points.
- `opti.solve_sweep()` raises an error for an invalid problem, and no longer lets NumPy's warnings through, such as "divide by zero". `parameter_mapping` accepts lists, and `return_callable=True` works for vectors.
- `save_to_cache_on_solve=True` saves only solutions. A `callback` is called only in its own solve. `find_variable_declaration()` finds the right variable if some are unused.
- A loop over many solutions no longer fills the memory: each solution whose values you read stayed there for a long time (18 MB each for a small vortex-lattice problem).
- `sol(x)` no longer crashes Python on arrays of strings. It converts frozen dataclasses, named tuples and arrays of objects, and leaves arrays of integers and booleans as they are.
- `black_box()` takes and returns vectors (`n_in=[5, 1]`, `n_out`), and uses your own derivatives (`jacobian=`), such as from an adjoint CFD code ([#145](https://github.com/peterdsharpe/AeroSandbox/issues/145)). A problem with 7 variables took 65 calls and 283 of `jacobian`, instead of 78,000.
- The `fd_step` of `black_box()` no longer grows with the `scale` of a variable. For second derivatives, which `Opti` uses by default, a step of 0.001 and a scale of 10,000 called your function up to 1,000 units away from the point, instead of 0.1.
- `black_box()` can wrap a function inside your own model function, and `fd_method="smoothed"` works. `"forward"` and `"backward"` need `opti.solve(options={"ipopt.hessian_approximation": "limited-memory"})`.

#### Interpolation and fitting

- `InterpolatedModel` and `np.interpn` with `method="bspline"` fit the spline once, so `wind_speed_world_95` takes milliseconds instead of 10 s. Results change only for three or more very unevenly spaced axes.
- `InterpolatedModel` takes an optimization variable together with an array, and can be copied. With `method="linear"` and `fill_value=None`, it extrapolates, as documented.
- `UnstructuredInterpolatedModel` no longer mixes up axes if `x_data_resample` has another order.
- `FittedModel(put_residuals_in_logspace=True)` raises an error if the model is not positive; it returned your guesses. `residual_norm_type="Linf"` works for large datasets, and `x_data` can be a pandas `Series`.

#### `aerosandbox.numpy`

With CasADi types, such as optimization variables:

- `np.array([a, b])` makes each vector a row, so that `np.sum([a, b], axis=0)` works.
- `np.interp` holds the first and last values outside the table. With `period=`, the last point connects to the first.
- `np.dot` and `np.linalg.inner` with a matrix give the matrix product. `np.diff` works along the last axis, and accepts `axis`. `np.linspace` and `np.logspace` between vectors give one row for each step.
- `np.remainder` has the sign of the divisor (CasADi's `%` does not). `np.all` and `np.any` work for all numbers. `np.clip`, `np.maximum` and `np.minimum` keep a NaN.
- Functions with `axis=-1`, such as `np.roll` and `np.linalg.norm`, treat a vector as 1D.
- `np.where`, `np.maximum`, `np.minimum`, `np.clip`, `np.mod` and `np.softmax` of a matrix and a 1D array read the array as a row. Operators like `+`, and functions like `np.arctan2`, read it as a column: reshape it to `(1, -1)` to be sure.
- No longer fail: `np.add`, `np.multiply`, `np.hypot`, `np.prod`, `np.linalg.det`, `np.gradient` of a matrix, `np.geomspace`, `np.outer`, `np.trapezoid`, `np.cosspace`, `np.sinspace`, and `solve_ivp` with a free final time.
- New: `np.cumsum`, `np.cumulative_trapezoid`, and `np.polyval`, for example for a drag polar from `np.polyfit()`.

With NumPy types, too:

- Functions accept all arguments of NumPy's, like `np.sum(x, keepdims=True)`. `np.hypot` and `np.remainder` have no `.reduce()` any more.
- `np.integrate_discrete_intervals()` supports `method_endpoints="periodic"`, and `method="cubic"` for two points. `np.integrate_discrete_squared_curvature` raises an error for fewer than three points.

#### Atmosphere and wind

- `Atmosphere` warns above 80 km and below -5 km, and takes 2D arrays. `density_altitude(method="exact")` works.
- `wind_speed_world_95` raises an error if all altitudes are below 9,126 m, where its data start.
- The docs of `asb.UniformFluid` show how to check for cavitation.
- The integrals over gusts in the unsteady library no longer miss short gusts, and accept integer arrays. `calculate_reduced_time` accepts NumPy scalars.

#### Saving and loading

- **Security:** `asb.load()` no longer runs code from a file ([#199](https://github.com/peterdsharpe/AeroSandbox/issues/199)). Files now contain only data, as text (JSON) that you can read and compare.
- `PerfectGas`, results of `AeroBuildup` and `LiftingLine`, and solved `NonlinearLiftingLine` and `AirfoilInviscid` analyses can be saved.

#### Plots and tools

- Plotly drawings no longer make all later figures open in a browser tab. To get that back, set `plotly.io.renderers.default = "browser"`.
- `show_plot()` puts the legend on axes with labels. `contour(X, Y, Z, levels)` works, and `plot_smooth()` with 2 or 3 points. `patch_nans()` no longer copies values from the left edge to the right. `spy()` no longer changes your matrix.
- `eng_string(999.6, unit="N")` gives "1 kN", and infinity works. `codegen()` keeps full precision, NumPy scalars, and NaN. `read_webplotdigitizer_csv()` accepts blank lines.
- `lazy_import()` returns a module that is already loaded. If a drawing or CAD export needs a missing package, the error says how to install it.

#### Speed and documentation

- `import aerosandbox` takes 0.4 s instead of 2.6 s.
- For a light airplane, `AeroBuildup` takes half as long as in 4.2.12, and a fifth with stability derivatives. A sweep of 10,000 points takes 20% less time, but 40% more above Mach 0.2. An optimization with 100 points takes up to 30% longer (for a single wing, half as long), and 1.4 to 2.2 times as long with stability derivatives, since sideslip, roll and yaw now need both sides of each wing.
- [The AeroSandbox Book](https://peterdsharpe.github.io/AeroSandbox/) covers the new functions, and has eleven worked examples: scripts that each answer one question. All code that it shows now runs when you copy it ([#184](https://github.com/peterdsharpe/AeroSandbox/discussions/184)).
- The docstring examples run. `aerosandbox/README.md` says which angles are in degrees and which in radians.

#### Dependencies

- AeroSandbox needs NeuralFoil 0.4 or newer, and Python 3.11 or newer, as before.
- Older versions of the other packages work, too, such as NumPy 2.0, SciPy 1.15, pandas 2.2.2 and Matplotlib 3.8.4.
- With CasADi 3.8, most analyses failed if you gave them a number in CasADi's own format (`cas.DM`), such as the output of a `cas.Function`. AeroSandbox's objects now store it as a float or a NumPy array.

## 4.2.12

**Fixes that change numeric outputs** (if you've calibrated against previous values, re-check):

- `Airfoil.get_aero_from_neuralfoil()` now gives the right `CM`, about the point (0.25, 0), for airfoils that are not drawn from (0, 0) to (1, 0). It used to ignore the angle of attack and the chord when it moved the moment to that point: for a NACA 4412 shifted by half a chord, at 8 degrees, `CM` was off by 0.09. For the airfoils in AeroSandbox's database, it changes by at most 0.004.

**Dependencies:**

- AeroSandbox now needs Python 3.11 or newer, since [Python 3.10 has reached its end of life](https://devguide.python.org/versions/). On Python 3.10, `pip` keeps installing AeroSandbox 4.2.11.

## 4.2.11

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

## 4.2.10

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

## 4.2.9
- Fixed over 1500 ruff errors and warnings.
- Modernized type hints throughout the codebase
- Better error handling and messages throughout
- Minor change in CadQuery exports to export via assemblies rathr than individual parts
- Switched over to `pyproject.toml` for package management from `setup.py`. Totally `uv`-compatible now! :)

## 4.2.8

- Fixes minor bug that could occur with various functions in `aerosandbox.tools.inspect_tools`, where having `stacklevel` too high could cause the frame to pop off the top of the stack.

## 4.2.7

- Fixes an AVL bug found by @JohannesKimphove.
- Adds version compatibility with NeuralFoil 0.3.0, which offers large speed improvements using caching of neural network parameters.
- Drops support for Python 3.8, to allow better typing and f-strings.

## 4.2.6

- Verified compatibility with NumPy 2.0.0+; version pin removed.
- Converted formatting to Black, for improved readability.
- Fixed a bunch of minor things using Ruff; removed dead code branches.

## 4.2.5

- Improvements to AeroSandbox plotting tools (`aerosandbox.tools.pretty_plots`)
- New features in AeroSandbox profiling tools (`aerosandbox.tools.code_benchmarking`)
- In tutorials, added new validation studies for aerodynamics solvers including wind tunnel data

## 4.2.4

- Fixed a bug in `aerosandbox.numpy.gradient` which resulted in inconsistent answers with `numpy.gradient` (dropped an argument). Added fix for the `period` argument.
- Adds a new tutorial on visualizing flight test data.
- Adds a new tutorial on aircraft noise impact minimization.
- Improved accuracy of transonic modeling with `asb.Airfoil.get_aero_from_neuralfoil()` based on correlation to full-potential and RANS solutions.
- Adds `softmax_scalefree` and `softmin_scalefree` as new surrogate modeling tools. Similar to softmax and softmin, but with a scale dependent on arguments.
- Adds in ability to do `.leading_edge_radius()` calculations in `asb.Airfoil` and `asb.KulfanAirfoil`, which can be used during optimization to prevent sharp leading edges from forming.
- Adds `softplus` and `swish` functions to support neural surrogate modeling.
- Adds preparations for NumPy 2.0 by fixing soon-to-be-deprecated calls.

## 4.2.3

- Synchronized update: ASB 4.2.3 and NeuralFoil 0.2.0.

## 4.2.2

- Added Python 3.12 support, after completing investigation of small floating-point math differences between Python 3.11 and 3.12 (caused by backend changes in NumPy 1.24.3 and 1.25.0).
- Updated version pins in `requirements.txt` to match those used in local pre-commit testing.
- Breaking change from 4.2.1: in `asb.XFoil`, to access boundary layer data (new feature from 4.2.1), give `include_bl_data=True` in the `asb.XFoil` constructor rather than in `asb.XFoil.alpha()`.
- In `asb.XFoil`, added more aggressive suppression of pop-up window generation from X11, allowing it to run in the background more reliably.
- Increased the default `asb.XFoil` paneling resolution to 320 points when `xfoil_repanel=True` is given.
- Fixed gimbal lock singularity issues in the solar energy library (`aerosandbox.library.power_solar`), which could cause optimization to fail when the sun is directly overhead.

## 4.2.1

- Added ability to extract boundary layer data from XFoil via the `asb.XFoil` interface. See `asb.XFoil.alpha(alpha, include_bl_data=True)` for details. This is useful for boundary layer analysis, especially for high-lift devices.
- Added geometry export capabilities to OpenVSP using the *.vspscript interface. Accessible via `asb.Airplane.export_OpenVSP_vspscript(filename="/path/to/my/file.vspscript")`. To import into OpenVSP, use this function to generate a VSPscript file, and then import it via File -> Run Script... in OpenVSP.
- Overhaul of the airfoil database at `aerosandbox.geometry.airfoil.airfoil_database`. This includes the addition of around 500 new high-quality airfoils, the removal of around 15 exceptionally-low-quality airfoils from the UIUC database, the correction of some airfoil coordinates for transcription errors, and fixes for file encodings that caused errors on Linux.

## 4.2.0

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

## 4.1.7

- Minimal changes; mostly more documentation and backend upgrades (e.g., new PyPI upload process).
- Minor refactoring of `np.reshape` methods from array methods to functions, for clarity.
- Exploring reasons why NumPy 1.25.0 seems to have different optimization behavior than versions preceding. Currently ASB is pinned to NumPy<1.25.0a0; hoping to release pin in upcoming version.

## 4.1.6

- Fixed I/O error with AVL, where too many digits of precision would cause AVL to read .mass files incorrectly
- Added `asb.Opti.maximize()`, a convenience function that is a simple pass-through to `.minimize(-1 * x)`. Improves readability for users who are less familiar with optimization.
- Added support for the `keepdims` argument in aerosandbox.numpy.linalg.norm().
- Added optimization benchmarks in the tutorials, in `/tutorials/01 - Optimization and Math/01 - Optimization Benchmark Problems/`

## 4.1.5

- PENDING DEPRECATION added: `asb.Airplane.export_XFLR()` has been renamed to `asb.Airplane.export_XFLR5_xml()`. This clarifies that the output is an XFLR5 XML file (which needs to be imported through the Plane menu in XFLR5), not an XFLR5 .xfl file - a point of user confusion. For now, both will work, but the old name will trigger a warning, and eventually will be removed.
- Added improvements to `asb.LiftingLine` to ensure mixed-backend compatibility.

## 4.1.4

- Public release of `asb.NonlinearLiftingLine`, which is a new 3D aerodynamics analysis method implemented by Yashil Choony (@yashil99) at Politecnico di Milano. It is implicitly solved (i.e., by iteration), subclassing `asb.ImplicitAnalysis`. This is a nonlinear lifting line theory method (with sweep and dihedral accounting), where the CL(alpha) function used to drive the nonlinear closure loop is taken from NeuralFoil. Fuselage influences can be optionally handled using a source-line (i.e. nonlifting) method. Preliminary testing on full-aircraft configurations indicates good agreement with other solvers, but production use should likely wait until more testing is performed in future versions.
- Added `asb.LiftingLine`, which is an experimental new 3D aerodynamics analysis method. It is explicitly solved by linearizing about the "naive" incidence angle on each surface, then doing a linear solve. Basic method is a lifting line theory method (with sweep and dihedral accounting), where the linearized sectional data is taken from NeuralFoil results for improved accuracy. Fuselage modeling is handled through a semi-empirical method (essentially, falling back on `asb.AeroBuildup`). Preliminary testing on full-aircraft configurations indicates good agreement with other solvers, but production use should likely wait until more testing is performed in future versions. Stability derivatives with respect to alpha and beta appear accurate, but rate derivatives (p, q, r) are not yet tested.
- Added save/load capabilities for AeroSandboxObjects (parent class of Airplane, Wing, Airfoil, etc.) via `AeroSandboxObject.save()` and `asb.load()`.

## 4.1.3

- Various plotting-related syntax changes to address deprecation warnings in Matplotlib 3.8.0.

## 4.1.2

- Added cost modeling capabilities for electric aircraft, in `aerosandbox.library.costs`.
- Rework of fuselage aerodynamics calculation to be much more accurate in moment prediction (and stability derivative prediction). This involves a much more precise moment integration based on slender body theory (potential flow around a line-source-doublet), and removing various unnecessary coordinate system conversions.
- Added deprecation warning on `/aerosandbox/geometry/airfoil/default_airfoil_aerodynamics.py`, which is superseded by `asb.Airfoil.get_aero_from_neuralfoil()`.
- BREAKING: In aircraft cost model (the DAPCA IV model in `/aerosandbox/library/costs.py`, adjusted key names on the dictionary output to be consistent with each other. This is a breaking change, but because this is a relatively new feature and buried very deep into the cost library, it's expected that this will affect very few users.

## 4.1.1

- Added `asb.KulfanAirfoil`, which is a new subclass of `asb.Airfoil` with the underlying parameterization as Kulfan (CST) parameters rather than a coordinate array. Useful for design optimization, as CST parameters can be optimized through, but raw coordinate arrays cannot.
- Added transonic airfoils from TASOPT to the AeroSandbox airfoil database. See them, for example, with `asb.Airfoil("tasopt-c090")`.
- Extend capabilities for `aerosandbox.numpy` functions `np.max`, `np.min`, `np.diag`.
- Added new tutorials on airfoil analysis and airfoil shape optimization. (Roughly in the path `/tutorials/Aerodynamics/...2D Aero Tools/NeuralFoil`)
- Begin work on a unified potential flow model for 3D aerodynamics, which will allow easy switching between different modeling assumptions.
- Added an improvement to Airplane geometry export to STEP thanks to @Zcaic, which now makes a leading-edge line part of each Wing. Improves STEP accuracy.

## 4.1.0

- In general, uses NeuralFoil throughout instead of XFoil. `asb.Airfoil` no longer needs to have its `generate_polars()` method called before assembling an airplane object. In general, the old "polar functions" of `Airfoil` (e.g., `Airfoil.CL_function()`) are no longer used.
- Added `asb.Airfoil.get_aero_from_neuralfoil()`, which is the standard rapid airfoil aerodynamics analysis method in AeroSandbox now.
- Significant backend change in `asb.AeroBuildup` to use NeuralFoil instead of XFoil for airfoil analysis. This is a significant mathematical change, but it should be transparent to the user. Nevertheless, bumping minor version because this change has the potential to cause differences in power-users' workflows (i.e., if they're hacking Airfoil.xfoil_data or Airfoil.generate_polars() to make custom polars).
- Made a change in `asb.AeroBuildup` within the `.fuselage_aerodynamics()` method that causes fuselage potential flow lift (via slender body theory) to act in the local-wind-normal direction, not halfway between the body-axes-$z$ and wind-axes-$z$ vector as before. The new implementation agrees with Drela's Flight Vehicle Aerodynamics (and intuition), but disagrees with Jorgensen 1977, a NASA TR on fuselage aero. In general, new aero predictions are verified as more realistic (no longer generate a suction force from potential flow in edge cases, satisfying d'Alembert). In general, this results in slightly higher (~5%) fuselage drag prediction, and negligible changes to fuselage lift prediction. For most airplanes this will make negligible difference, but for lifting-body-type aircraft this may be perceptible. As a bonus, optimization should be better-behaved through `asb.AeroBuildup` analyses with fuselages now.
- Added lots of new tools for computing drag of various miscellaneous components in `aerosandbox.library.aerodynamics.components`.

-----

## 4.0.11

- Fixed a bug in `asb.Airfoil.add_control_surface()` that resulted in duplicated leading-edge nodes.
- Added new ability to draw shaded 3D renderings of airplanes with Matplotlib backend, using Matplotlib 3.7.0 features. Available through `asb.Airplane.draw_three_view()` or `asb.Airplane.draw(backend="matplotlib", ...)`.
- Recast the Kulfan airfoil parameterization problem as a least-squares problem, resulting in a 20x speedup in converting an airfoil coordinate set to CST parameters. Available in `aerosandbox.geometry.airfoil.airfoil_families` in `get_kulfan_parameters()`. New behavior is added as the default, but the old behavior is still available as `get_kulfan_parameters(method="opti")` (as opposed to `"least_squares"`).

## 4.0.10

- Added lots of new tools and refinements to support airfoil conversion between raw coordinates and Kulfan (CST) coefficients, in `aerosandbox/geometry/airfoil/airfoil_families.py`. Conversions are now bidirectional to/from coordinates and CST coefficients.
- Lots of modifications to the airfoil database stored in `aerosandbox/geometry/airfoil/airfoil_database`. A few (<5) particularly unusable airfoils were removed. With many others (~50), airfoil coordinates were tweaked to prevent self-intersection (i.e., parts of the airfoil where the upper and lower surfaces cross each other). Generally, modifications were near the trailing edge, and on the lower surface when possible (less sensitive boundary layer), and no more than 0.1% of the chord. Several airfoils with duplicated coordinates had these removed. Several airfoils that were egregiously not normalized (e.g., scaled for x/c from 0 to 100, not 0 to 1) were rescaled appropriately. Added new unit tests for airfoil database validity.
- Reworked the `asb.Airfoil.repanel()` method to use `scipy.interpolate.CubicSpline` rather than `PChipInterpolator`. This allows for more precise control over LE/TE boundary conditions, so that it is less likely (but not impossible) to produce self-intersecting geometries when repaneling very-low-resolution airfoils. Upsampled airfoils will be ever-so-slightly different, which may have miniscule but nonzero changes on existing code. Also rewrote code for better readability.
- Improved the plate buckling structural model in `aerosandbox/structures/buckling.py` to take into account Poisson ratio.

## 4.0.9

- Added turboshaft modeling capabilities in `aerosandbox.library.power_turboshaft`. Added turbine engine database in `aerosandbox/library/datasets/turbine_engines`.
- Added tools for uncertainty quantification of time-series datasets.
- BREAKING: Renamed `aerosandbox.library.propulsion_jet` to `propulsion_turbofan` for clarification. Very minor change, as the old module only contained one function (`mass_turbofan`) that was not used in any other modules or known production code.
- Added turbofan/turbojet modeling capabilities in `aerosandbox.library.power_turbofan`.
- Better docs throughout.

## 4.0.8

- Added first experimental ability to support black-box functions in optimization, available in `aerosandbox.modeling.black_box`. This is a very early prototype, and the API is subject to change.
- Fixed a bug in `asb.Airplane` auto-generation of s_ref, c_ref, and b_ref that would cause hard-coded s_ref values in the constructor to not be applied to the Airplane instance. Also, adds the capability for auto-generation of reference values from fuselages, if no wing is present.
- Fixed a bug within `asb.AeroBuildup` effective span calculation for symmetric wings that were used to represent doubled vertical stabilizers. Now, if you create an aircraft with twin vertical stabilizers, the Trefftz-plane wake will correctly not carry over between the two vstabs. (If you have a symmetric horizontal stabilizer, it will still carry over - currently this is a function of effective dihedral angle.)
- Fixed Torenbeek wing weight model to use a simpler model for speedbrake / spoiler weight. This resolves a (possible?) error in the wing weight model due to an ambiguity in the source text (Torenbeek's "Synthesis of Subsonic Airplane Design", Appendix C) about what area they were referring to.
- Fixed a bug with uncertainty bootstrapping in `aerosandbox.tools.pretty_plots`, when normalizing input data.

## 4.0.7

- BREAKING: Critical bugfix in `asb.OperatingPoint.compute_rotation_matrix_wind_to_geometry()`, which in turn affects `asb.OperatingPoint.compute_freestream_direction_geometry_axes()`: A sign was reversed in the rotation matrix calculation for the sideslip angle beta. This resulted in the sign convention for beta (sideslip) being flipped, ultimately causing a sign error. In practice, this bug affected `asb.VortexLatticeMethod` analyses with nonzero beta, causing flipped signs for `CY, Cn`, etc. This bug was introduced in AeroSandbox v4.0.0, and was present in all versions of AeroSandbox v4.0.0-v4.0.6. This bug did not affect `asb.AeroBuildup` or any other aerodynamics analysis methods. (Thanks to @carlitador for catching this.)
- Added `asb.AVL.open_interactive()`, to interactively launch an AVL session.
- Improved `__repr__` methods throughout for better readability.
- Updated `asb.AeroBuildup` to add induced drag on a whole-airplane level, not per-lifting-object. In general, this will result in slightly higher induced drag, and also improves optimization pressure - for example, tandem-wing configurations are no longer unrealistically attractive, since the induced drag scales superlinearly with respect to total lift.
- Improved `asb.Airfoil.generate_polars()` to not error out when a cache filename is provided where the containing directory does not yet exist. (Instead, it now creates the directory.) Fixed a bug in `generate_polars()` that now allows any Reynolds number input list to be specified when calling XFoil.
- Added `asb.Airfoil.plot_polars()` to make polar functions more interpretable.
- Added an optional `color` attribute to `Wing`, `Fuselage`, and `Propulsor` objects, which can be set during instantiation or manually set afterwards. This will control the color that the component is drawn with during visualization; currently only works with the `Airplane.draw_wireframe()` and `Airplane.draw_three_view()` methods, but will be extended to others later.
- Updated pinned CasADi version to 3.6.1. Note that CasADi MUST be v3.6.0 or higher, otherwise automatic differentiation errors may occur due to undefined primitives. This shouldn't be an issue, as this is now pinned in ASB's setup.py.

## 4.0.6

- Better documentation. Added a hotfix to support CasADi 3.6.0, which made a breaking change by removing `casadi.mod`.

## 4.0.5

- Better documentation only, improved README, etc.

## 4.0.4

- Baseline version for changelog (started tracking here)

## 4.0.2

- [Online-hosted documentation](https://aerosandbox.readthedocs.io/en/master/) set up