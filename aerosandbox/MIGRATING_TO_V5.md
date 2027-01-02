# Move a script to AeroSandbox 5

This is the page https://peterdsharpe.github.io/AeroSandbox/guides/move-to-version-5.html of the documentation site. The links lead to its other pages, each of which also exists as Markdown: replace `.html` by `.md` in its address.

Version 5 renames the angles in degrees: `alpha` is now `alpha_deg`, `twist` is now `twist_deg`, and so on. A script with an old name stops with an error that names the new one; see [Angles in degrees](#angles-in-degrees). Apart from that, most scripts give the same results with version 5 without any change. While we developed it, we ran 34 public projects that use AeroSandbox with both versions: 31 of them gave the same results. A few scripts need small changes, and some of these solve a different problem, without an error. This page shows how to find out in a few minutes, and what to write instead. If you have no time for it now, go back to version 4: `pip install "aerosandbox[full]<5"`.

One change is behind almost all others. In version 4, the variables of an `asb.Opti` were matrices of [CasADi](https://web.casadi.org/), the library that computes the derivatives for the optimizer. Its matrices always have two dimensions. In version 5, variables are arrays, with the shapes and the indices of NumPy.

This page also comes with AeroSandbox 5, as the file `MIGRATING_TO_V5.md` in its folder, so that you can give it to a coding agent: it is the guide of the version that you have. An error that a script for version 4 is likely to meet ends with the path of this file.

## The steps, for you or a coding agent

1. **See which version you have:** `python -c "import aerosandbox; print(aerosandbox.__version__)"`. A script for version 4 needs these steps with version 5 and later. The version that the script was written for may be in its `requirements.txt` or `pyproject.toml`: for version 3 or older, read [this section](#a-script-for-version-3-or-older) first.
2. **Run the script with version 5, and fix what each error names.** Most errors say what to write; [the list](#errors-and-what-to-write) has the most common ones, also those that NumPy raises, which can't name this guide. Run it again after each fix, until it runs to the end. To see most of them at once, run the script with version 4.6 first (`"aerosandbox[full]==4.6.2"`): it runs there as before, and warns at each line where version 5 stops or computes something else, as far as it can tell.
3. **Then look for the changes without an error.** A script that runs can still compute something else: [these changes](#changes-without-an-error) give no error. Search the script for each of them, such as `[0]` of a result for several flight conditions, `x @ x.T` of a vector, `A * x` of a matrix and a vector, `parameter_mapping=`, `copy()`, or a change to the airplane after the analysis was made.
4. **Compare the results of both versions** with [`compare.py`](#compare-both-versions): the size of each optimization, its objective, and what the script prints.
5. **Know what may differ.** Every result of `AeroBuildup` changes, since it has [a new model](#a-new-model-in-aerobuildup). Other models change by less, such as the maximum lift of an airfoil, by about 0.1%, or 0.2% to 0.3% with DATCOM's charts: the section "Numbers that change" of the [changelog](https://github.com/peterdsharpe/AeroSandbox/blob/main/CHANGELOG.md) lists them. An optimization with several local optima may end at another one. Anything else that differs comes from a change of step 3, or is a bug: please [report it](https://github.com/peterdsharpe/AeroSandbox/issues).
6. **Don't** bring back the old names or behavior with code of your own (a shim, a wrapper, a patch of AeroSandbox), don't pin `aerosandbox<5` without saying so, and don't loosen a constraint, tolerance, check, or test, or silence a warning, so that the script runs. If a change is unclear, say so, rather than guess.

## Compare both versions

Save this script as `compare.py`, in the same folder as your script. It runs your script, and prints the size of each optimization problem, and its objective where the solver starts and where it ends:

```python
import contextlib
import runpy
import sys
import warnings

import aerosandbox as asb

solve = asb.Opti.solve


def solve_and_print(opti, *args, **kwargs):
    print(f">>> {opti.nx} variables, {opti.ng} constraints", flush=True)
    try:
        return solve(opti, *args, **kwargs)
    finally:  # Also if the solver fails
        with contextlib.suppress(Exception), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = opti.stats()["iterations"]["obj"]
            print(f">>> objective: {f[0]:.6g} at the start, {f[-1]:.6g} at the end")


asb.Opti.solve = solve_and_print
sys.argv = sys.argv[1:]  # Your script sees its own arguments
runpy.run_path(sys.argv[0], run_name="__main__")
```

Run it with each version. With [uv](https://docs.astral.sh/uv/), you don't have to install either version:

```bash
uv run --no-project --with "aerosandbox[full]<5" compare.py my_script.py
uv run --no-project --with "aerosandbox[full]>=5" compare.py my_script.py
```

If your script needs more packages, add them, as in `--with pandas`. Without uv, make a virtual environment for each version ([the commands](https://peterdsharpe.github.io/AeroSandbox/get-started/installation.html#if-something-goes-wrong)).

| What you see | What it means |
|---|---|
| All numbers agree in about four digits | The optimization is very probably the same. Two things can still differ: a constraint that has no effect on this optimum, and what your script computes from the solution. So also compare the results that it prints. |
| An error, only with version 5 | It usually says what to write. See [the list](#errors-and-what-to-write). |
| `Solver failed`, only with version 5 | Compare the numbers of constraints, and the objectives at the start. If they differ, the problem has changed: see the next row. If they agree, the solver probably took another path, since version 5 uses [another linear solver](https://peterdsharpe.github.io/AeroSandbox/guides/speed-up-a-solve.html#smf-solver). Try version 4's, with `opti.solve(options={"ipopt.linear_solver": "mumps"})`, or [other initial guesses](https://peterdsharpe.github.io/AeroSandbox/guides/design-sweeps.html#sec-solvers-multistart), or [look for the cause](https://peterdsharpe.github.io/AeroSandbox/guides/when-a-solve-fails.html). |
| A different number of constraints, or a different objective at the start | The problem has changed: see [the next section](#changes-without-an-error). One difference is harmless: version 5 also counts constraints without a variable in them, such as `0 * x <= 1`. |
| Only the objective at the end differs | If a matrix or vector starts with equal elements, the problem can still have changed: see [the next section](#changes-without-an-error). Otherwise, it probably has several local optima, and version 5's [other linear solver](https://peterdsharpe.github.io/AeroSandbox/guides/speed-up-a-solve.html#smf-solver) may have led to another one. Compare them with [`opti.solve_multistart()`](https://peterdsharpe.github.io/AeroSandbox/guides/design-sweeps.html#sec-solvers-multistart). |

If your script doesn't optimize anything, only its printed results count. They change in few cases, which are in the [changelog](https://github.com/peterdsharpe/AeroSandbox/blob/main/CHANGELOG.md), but every result of [`AeroBuildup`](#a-new-model-in-aerobuildup) changes.

## A new model in `AeroBuildup`

`AeroBuildup` now sets the load along the span of each wing by a lifting line, with each airfoil's own lift slope, and takes the induced drag from the wake of that load. So all of its results change. Twist and the shape of the chords now change the induced drag, as in a vortex lattice. Five changes matter most:

- **Neutral points move,** mostly forward: by 1.3% to 1.9% of the chord on the airplanes of our examples (with the airfoil model of version 4). Check the static margin of your design again. A design that was just stable may now be unstable at the initial guess of an optimization; then the damping ratio of its short period is NaN, and the solver stops at once.
- **Induced drag moves:** little for usual wings (the best transport airplane of one of our projects needs 0.6% more fuel, with an L/D 0.6% lower), and more for wings with much twist or uneven chords, whose span efficiency version 4 could overestimate by more than half.
- **It takes longer:** about 1.5 times as long as version 4.5 for one run of a glider, and 0.9 to 1.8 times as long per iteration of an optimization in our tests; 3 times for a large design with several surfaces near each other. An optimization can also take more iterations to the same optimum.
- **A larger airfoil model by default:** `model_size="small"`, as in `LiftingLine`, since the lift slopes of `"xsmall"` are far off below a Reynolds number of about 50,000. This moves the neutral point of a small glider by 4.7% of its chord and its drag by 3.5%, and takes up to 1.11 times as long per iteration. `model_size="xsmall"` gives the size of version 4.
- **Under `jax.jit()`,** it raises a `ValueError`, since the traced geometry has no values: it can't tell which wings join. Compile `jax.jit(np.hold_at(f, *reference))`, with `reference` the arguments of `f` for one design. Eager JAX, `jax.grad()` and `jax.vmap()` need nothing.

For box wings, draw one `Wing`, not one per part: [the known limitations](https://peterdsharpe.github.io/AeroSandbox/guides/aerobuildup.html#sec-aerobuildup-limitations) say why.

## Changes without an error

These change what a script computes, and give no error. The most likely come first. Each shows a line that version 4 understood one way and version 5 another, and what to write instead.

**Forces and moments are arrays whose last axis is $x$, $y$, $z$.** `aero["F_g"]` and the other vectors of the analyses were lists of three components, and so were `.F_g`, `.M_g`, `.F_w`, and the others of each wing and fuselage in `aero["wing_aero_components"]`. For a single flight condition, `aero["F_g"][0]` is still the $x$-component. For a batch, such as `alpha_deg=np.linspace(0, 10, 3)`, it is now the vector of the first flight condition.

```python
Fx = aero["F_g"][0]  # Version 4: the x-components. Version 5, for a batch: the first vector
Fx = aero["F_g"][..., 0]  # The x-components in version 5
```

To pass a vector on, write `dyn.add_force(force=aero["F_w"], axes="wind")` (and `add_moment(moment=aero["M_b"], axes="body")`). `*aero["F_w"]` of a batch would pass its vectors as the components; `add_force()` raises an error for it, as for all arrays by position (see [below](#errors-and-what-to-write)). `op_point.convert_axes(*aero["F_g"], from_axes="geometry", to_axes="wind")` of exactly three flight conditions would do so without an error: write `convert_axes(*np.unstack(aero["F_g"], axis=-1), ...)`, or take `aero["F_w"]`, since the analyses give each vector in geometry, body, and wind axes. [The table of results](https://peterdsharpe.github.io/AeroSandbox/guides/results.html) has all names and shapes.

**A value for one solve holds only for this solve.** In version 4, a parameter kept the last value from `opti.solve(parameter_mapping=...)` or `opti.solve_sweep()`, so the next solve used it, too.

```python
opti.solve(parameter_mapping={payload: 200})
opti.solve()  # Version 4: with a payload of 200. Version 5: with the value from before
```

To change a value for good, use `opti.set_value(payload, 200)`. This works in both versions.

**`A[0]` of a matrix is a row.** This concerns matrices that contain variables, also those made with `np.reshape()` or `np.array([[x, 1], [2, y]])`, as do the next two changes. `A[0]` was a single number, and `A[1:]` a list of all numbers but the first. Now `A[0]` is the same as `A[0, :]`.

```python
opti.subject_to(points[0] == 0)  # Version 4: one constraint. Version 5: one for each column
opti.subject_to(points[0, 0] == 0)  # One constraint in both versions
```

**`A * x` multiplies each column of a square matrix by an element of the vector.** It was each row. The same goes for `+`, `-`, `/`, and comparisons. If the matrix is not square, such as a 3x2 table with 3 weights, version 5 gives an error instead. The product `A @ x` stays as it was.

```python
weighted = table * weights  # Version 4: row i times weights[i]. Version 5: column i
weighted = table * weights[:, None]  # Rows in version 5
```

**`x @ x.T` of a vector is a number.** NumPy's vectors have no rows or columns, so `x.T` is `x`. In version 4, this was the matrix of all products.

```python
products = x @ x.T  # Version 4: a matrix. Version 5: the sum of the squares
products = np.outer(x, x)  # A matrix in both versions
```

This is what version 5 does:

```python
import aerosandbox as asb
import aerosandbox.numpy as np

opti = asb.Opti()
A = opti.variable(init_guess=np.ones((3, 3)))
x = opti.variable(init_guess=np.array([1, 2, 3]))

print("A[0]:     ", A[0])
print("A * x:    ", (A * x)[0])  # Its first row
print("x @ x.T:  ", x @ x.T)
```

`<unsolved ...>` stands for an array whose value is known only after the solve. What you see is the last step of its formula, its shape, and its value at the initial guess. The shape `()` is a single number.

**An analysis keeps the airplane as it was when you made the analysis.** It makes its own copy then, with the parts placed in airplane axes. A change to your airplane after that, such as a chord or `xyz_ref`, does not reach the analysis, and it gives the results of the old airplane. A change to the `op_point` that you gave still reaches it. So change the airplane first, then make the analysis.

```python
vlm = asb.VortexLatticeMethod(airplane, op_point)
airplane.parts[0].xsecs[1].chord = 2  # The first wing
vlm.run()  # Version 4: with the new chord. Version 5: with the old one
```

For the same reason, `airplane.wings`, `.fuselages`, and `.propulsors` are now the parts placed in airplane axes: a tuple of read-only copies, also for an airplane without frames ([Parts and frames](https://peterdsharpe.github.io/AeroSandbox/guides/parts-and-frames.html)). A change to one raises an error ([the list](#errors-and-what-to-write)). Change the part as given instead, in `airplane.parts` (wings first, then fuselages, then propulsors) or by your own name for it. A copy is not the part that you gave, so `wing in airplane.wings`, `airplane.wings[0] is wing`, and `airplane.wings == [wing, tail]` are now `False`, without an error; `wing in airplane.parts` is `True`.

**The reference area, chord, and span follow the wing.** They turn forces into coefficients, such as `CL`. In version 4, `asb.Airplane` computed them once, so they did not change if you changed the wing later. The forces stay the same. If you give `s_ref`, `c_ref`, and `b_ref` yourself, nothing changes.

```python
airplane = asb.Airplane(wings=[wing])
wing.xsecs[0].chord = 2  # Version 4: s_ref stays the area of the old wing. Version 5: it is the new one's
```

**What follows from the inputs of an object is computed where it is used:** the area, mass and stiffnesses of a section of `aerosandbox.structures`, the default `xyz_ref` of an analysis, the beam of `AeroelasticAnalysis`, and the data of an `InterpolatedModel`. Version 4 computed them once, when you made the object, so a change of an input after that did not reach them. A `SkinSection` from a file of version 4 raises an error when it is used: make it again.

```python
spar = asb.structures.TubeSection(diameter=0.03, wall_thickness=1e-3, material=carbon)
spar.diameter = 0.04
spar.EI  # Version 4: of a diameter of 0.03. Version 5: of 0.04
```

**Copies share no parts.** `copy()` copied only the object itself, so a copied wing had the same cross-sections as the original. The objects that methods such as `translate()` and `subdivide_sections()` return shared airfoils, arrays, and options with the original. Now a change to a copy never changes the original. If your script relied on this, change the original itself. The variables of an `Opti` and the tensors of PyTorch stay the same in a copy, so it is part of the same problem. `deepcopy()` is now the same as `copy()`, with a `DeprecationWarning`.

```python
tail = wing.copy()
tail.xsecs[0].chord = 0.5  # Version 4: the wing's root chord is 0.5, too. Version 5: only the tail's
```

**`airplane.draw_three_view()` draws the dimensioned three-view,** a sheet of paper with the front, top and side views in mm (in m for an airplane over 2 m) and a title block (`mfg.ThreeView`), and returns that sheet.

```python
airplane.draw_three_view()  # Version 4: a shaded 3D rendering. Version 5: the dimensioned three-view
airplane.draw_three_view(style="3d")  # The shaded 3D rendering in version 5 (or style="wireframe")
```

**Drawings leave Matplotlib's settings as they were.** In version 4, the first drawing of AeroSandbox with Matplotlib (such as `airfoil.draw()` or `airplane.draw(backend="matplotlib")`) gave all later plots of the script its style, fonts, grid and a dpi of 200. Now the drawing has that style, and your plots keep your settings. For the style in your own plots, import `aerosandbox.tools.pretty_plots`, which sets it, or call `set_style()` from it.

```python
import aerosandbox.tools.pretty_plots as p  # Version 5: your plots in AeroSandbox's style, as the first drawing gave in version 4
```

**A wing whose cross-sections run toward −y is no longer upside down.** In version 4, a wing turned its twist about the axis from each cross-section to the next. So a wing with `symmetric=False` given from its root to a tip on the left had its twist, its camber and its flaps upside down: the same panel with `twist_deg=3` lifted down. Now positive twist is nose-up, the camber is up, and positive deflections move the trailing edge down, whatever the order. Each wing's axes point the way that it runs from its first cross-section to its last, or the opposite way if that is toward −y (for a fin, downward). A left wing is then the left half of a symmetric one, and a fin drawn downward is the same fin drawn upward. If your script gave a left wing the opposite twist, an upside-down airfoil, or the opposite deflection to make up for it, remove that. A wing whose direction passes through vertical, such as a fin whose cant passes 90 degrees, turns over there.

```python
# Version 4: nose-down. Version 5: nose-up, as on a right wing
left = asb.Wing(xsecs=[asb.WingXSec([0, y, 0], 0.1, twist_deg=3) for y in (0, -0.3)])
```

**`BladeElementMomentum`'s results along the blade have the batch first.** For a vector of operating points, `aero["CL"]`, `aero["phi_deg"]`, `aero["thrust_per_length"]` and the others along the blade had one row per station. Now they have one row per operating point, and their last axis goes along the blade, as for a batch of any shape, `(..., n_stations)`. A single operating point gives the same as before.

```python
CL = aero["CL"][:, i]  # Version 4: the stations of operating point i. Version 5: station i of each point
CL = aero["CL"][i]  # The stations of operating point i in version 5
```

**Inertia tensors of a batch have the batch first.** For a `MassProperties` with arrays, such as a mass for each point of a trajectory, `inertia_tensor`, `inv_inertia_tensor()` and `get_inertia_tensor_about_point()` are of shape `(n, 3, 3)`; they were `(3, 3, n)`, and an error if some inertias were numbers and others arrays. A single mass gives the same as before, and `xyz_cg` is still a tuple of components.

```python
# Version 4: element (i, j) of each point. Version 5: row i of the tensor of point j
I = mass_props.inertia_tensor[i, j]

# Element (i, j) of each point in version 5
I = mass_props.inertia_tensor[..., i, j]
```

**`get_spanwise_loads()` has the batch first, too.** For a vector of operating points, in `VortexLatticeMethod` and `LiftingLine`, `loads["CL"]`, `loads["shear"]` and the others had one row per strip; now they have one row per operating point, `(..., N)`, and the vectors, by new keys, `(..., N, 3)` (see the errors below). A single operating point gives the same as before.

```python
CL = loads["CL"][:, i]  # Version 4: the strips of operating point i. Version 5: strip i of each point
CL = loads["CL"][i]  # The strips of operating point i in version 5
```

These changes are less common:

- **The reference area includes the gap at the centerline,** as the reference span did already, where the main wing is symmetric and its root is off *y* = 0, such as a wing on each side of a fuselage: by default, `s_ref` is `wing.area(include_centerline_distance=True)`. The coefficients of such an airplane are smaller by the ratio of the two areas, and its forces stay. For version 4's coefficients, write `asb.Airplane(..., s_ref=wing.area())`.
- **Wings drawn from the tip, or on the left.** The root of a wing is its first cross-section, as in version 4, unless the wing is symmetric and only its last cross-section lies on *y* = 0: then that one is. So a wing drawn from its tip to a root on *y* = 0 now has the taper ratio, sweep, dihedral and spanwise loads of the same wing drawn from its root; version 4 took its tip for its root. If you draw a symmetric wing from its tip with a gap at its root, its taper ratio and dihedral are those from its tip, as in version 4, and its spanwise loads are summed from its tip and `AeroelasticAnalysis` clamps it there, with a warning: draw it from its root. The gap that the reference span and area include is measured at the end nearer *y* = 0, as in version 4. `mean_dihedral_angle_deg()` counts *y* away from the plane of symmetry (with `symmetric=False`, from the root toward the tip), so a wing drawn on the left, symmetric or not, has 10 degrees where version 4 gave 170.
- **`isinstance(x, casadi.MX)` is false for variables.** They were matrices of CasADi. Code that picks out what has a variable in it this way, as in `[r == 0 for r in residuals if isinstance(r, cas.MX)]`, now finds nothing. Write `np.is_symbolic(r)` (in version 4, `np.is_casadi_type(r)`). CasADi's own functions, such as `casadi.vertcat(x, y)` or a `casadi.interpolant()` of your own, still take variables, but they return a `casadi.MX`, and the type of what follows then depends on the order: with `h` such a result, `h + x` is a `casadi.MX` of CasADi's shapes, and `x + h` an array. Make it an array at once, `h = opti.array(f(x))`, or use `asb.InterpolatedModel` or `np.interpn()` for a table.
- **The order of `opti.x` and `opti.g`,** the lists of all variables and constraints. For a matrix, they now go row by row, and not column by column. Use `sol(A)` instead of positions in `opti.x`.
- **The dual variable of `opti.bounded(low, x, high)`** is one number for each element of `x`, positive at the upper limit and negative at the lower one. It was two numbers.
- **`asb.NonlinearLiftingLine(..., opti=opti).run()`** adds its equations to your problem. In version 4, it solved the problem.
- **`asb.AVL(..., ground_effect_height=h)` without `ground_effect=True` models the ground.** Version 4 ignored the height without the flag. Leave the height out for no ground.
- **Shapes are those of NumPy.** A vector of variables has the shape `(3,)`, and a single variable `()`; they were `(3, 1)` and `(1, 1)`, as CasADi's. So `x.shape == (3, 1)` is now `False`. `sol(x)` of a variable or array with one element, such as `opti.variable(init_guess=[3.0])` or `n_vars=1`, gives an array of shape `(1,)`, not a float: leave out `n_vars=1` (or write `init_guess=3.0`) for a number.
- **Two lists of indices pick elements,** as in NumPy: for a matrix with variables, `A[[0, 2], [1, 2]]` gives `A[0, 1]` and `A[2, 2]`. It was the 2x2 block of rows 0 and 2 and columns 1 and 2, which is now `A[np.ix_([0, 2], [1, 2])]`.
- **AeroSandbox no longer changes CasADi's own types.** Since 4.4.1, importing it made a boolean mask of a `casadi.MX`, as in `x[[True, False, True]]`, select elements, for all CasADi code in the program. Variables are no longer CasADi's, so version 5 leaves CasADi as it is: in your own CasADi code, such a mask again indexes by 1 and 0, so that this `x[[True, False, True]]` is `[x[1], x[0], x[1]]`. Write the indices, `x[[0, 2]]`, or `x[np.flatnonzero(mask).tolist()]`.
- **`a += x` makes a new array** if `a` is an array of numbers and `x` contains a variable. Other names of the old array, as `b` after `b = a`, then contain NaN (or, for integers, the old values). Write `a = a + x`, and use `a` afterwards.
- **`get_failure_indices()` of a section has a last axis more,** one entry for each case of stress. `np.sum(index)` and `np.mean(index)` then include all cases. For the old index, write `np.max(index, axis=-1)`.
- **Raymer's landing gears are heavier by default,** by 11% to 86%: `gear_load_factor` of `mass_main_landing_gear()` and `mass_nose_landing_gear()`, in `raymer_general_aviation_weights` and `raymer_cargo_transport_weights`, is 3 by default, Raymer's typical value. Version 4 used `n_gear`, which it documented as the number of gears, as the load factor: 2 for the main gear, and 1 for the nose gear. `n_gear=` still gives the load factor, with a `DeprecationWarning`. For the numbers of version 4, write `gear_load_factor=2` for the main gear, and `gear_load_factor=1` for the nose gear.
- **Options for an analysis reach its subclasses.** A part's `analysis_specific_options={asb.AeroBuildup: {...}}` now also hold when a subclass of `AeroBuildup` runs, unless the part has options for the subclass itself. In version 4, a subclass ignored them.
- **Rotation matrices of a batch have the batch first,** of shape `(..., 3, 3)`: `np.rotation_matrix_3D()`, `np.rotation_matrix_2D()` and `np.rotation_matrix_from_euler_angles()` gave `(3, 3, N)` for N angles. Write `R[i]` for `R[:, :, i]`, and `R @ v[..., None]` turns each vector. A batch of axes has the shape `(..., 3)`, or is a list `[x, y, z]` of arrays, as in 4.x: for an array of shape `(3, N)`, write `list(axis)` or `np.moveaxis(axis, 0, -1)`.
- **More functions take arrays with the batch first,** and some of version 4 put it elsewhere: `np.finite_difference_coefficients(x, x0)` of an array `x0` gives the coefficients along the last axis, of shape `x0.shape + (len(x),)` (was `(len(x),) + x0.shape`); `np.integrate_discrete_intervals(f, x)` of an array `f` with two or more axes integrates along its last axis, each row alone (was the first axis: for the columns of `f`, pass `f.T`, and `x` of shape `(N,)`; columns of `f` and `x` of shape `(N, 1)`, an `x` of shape `(N, M)` that does not increase along its last axis, and an `f` of two or more axes without `x` or with `multiply_by_dx=False` raise an error that says so, but `f` of shape `(N, M)` with `x` of shape `(M,)` is integrated along its rows without an error); `calculate_lift_due_to_transverse_gust()` and `pitching_through_transverse_gust()` of `aerosandbox.library.aerodynamics.unsteady` with an array of `plate_velocity` give the time history along the last axis (was the first); `calculate_induced_velocity_line_singularities()` at a single field point gives numbers (was arrays of shape `(1,)`); and `asb.black_box()` of a function of numbers, called with arrays of two or more axes, gives their shape (was a vector). See [Arrays in, arrays out](https://peterdsharpe.github.io/AeroSandbox/guides/arrays-in-arrays-out.html) for the rule.
- **`get_linearized_dynamics()` keeps the axes of the batch,** `(..., 4, 4)`: inputs of shape `(1,)` give `(1, 4, 4)`, which was `(4, 4)`, and a batch of two axes is no longer flattened. Write `A[0]` for the matrix of a batch of one.
- **A reference point given as an array of shape `(1, 3)`, or as `[[x], [y], [z]]`, is a batch of one.** The lattice and the lifting lines of version 4 read it as one point and gave numbers; now results such as `CL` have the shape `(1,)`, with the same values, so that `f"{CL:.3f}"` fails. Write `xyz_ref=[x, y, z]` for one point.
- **`MSES.run()` broadcasts its inputs as in NumPy:** `alpha_deg` of shape `(3, 1)` with `Re` of shape `(3,)` runs 9 cases; version 4 paired them, 3 cases. For pairs, give both the same shape.
- **`calculate_induced_velocity_horseshoe()` takes only the direction of `trailing_vortex_direction`:** it scales the vector to unit length. Version 4 took a longer or shorter one as it was, which gave the field of no vortex. A vector of zeros raises a `ValueError`, and so does any other shape than one vector of 3 components: version 4 also took one direction per point, as an array of shape (3, N), which its documentation did not promise; call it once for each direction instead.
- **`TubeSparBendingStructure.bending_moment` is positive if it bends the tip up,** as the bending moment of `CantileverBeam` and of `AeroelasticAnalysis`. It had the opposite sign, so a constraint such as `beam.bending_moment >= -limit` now limits the moment of the other direction. Its stresses, shear and deflections stay. Write `-beam.bending_moment` for the old sign.
- **A vortex core is as wide all along a trailing vortex.** Its radius, `vortex_core_radius`, now means what it says, in `VortexLatticeMethod`, `LiftingLine`, `NonlinearLiftingLine` and `calculate_induced_velocity_horseshoe()`: version 4's core widened downstream, to about sqrt(2 x r) at x behind the wing. With the default radius, single wings move by less than 1e-5; airplanes with a tail or a canard by up to about 1% in CL and Cma, as the wake of one wing meets the other with a core of its own (see the changelog). A radius of your own that is not much smaller than the narrowest strip changes more: 1 cm on a wing of 0.25 m chord raises its CL by 14% over no core, where version 4 gave 24%. `vortex_core_radius=0` works.

## Errors, and what to write

Most errors say what to do. These are the ones that a script is most likely to meet, by the words in the message:

| Error | Why | Write |
|-----------------|-----------------|-----------------|
| `unsupported format string`, or `only 0-dimensional arrays can be converted` | `sol()` made a number of each vector with one element. Now it stays a vector, such as a variable with `shape=1` or `init_guess=[5]`, and all results that depend on it. | `sol(x)[0]`, or make the variable a number: `init_guess=5` |
| `too many indices for array`, or `tuple index out of range` | A vector has one dimension. | `x` for `x[:, 0]`, `x[0]` for `x[0, 0]`, `1` for `x.shape[1]` |
| `taken before a write into that one` | With NumPy's arrays, a write into `A` changes the parts taken of it before, such as `row = A[0]`. Version 4 kept their old values. | `row = A[0].copy()` before the write, or `row = A[0]` after it |
| `'Sheet' object is not subscriptable` | `airplane.draw_three_view()` draws the dimensioned three-view on a sheet of paper (front, top and side views in mm or m, with a title block) and returns that `mfg.Sheet`. It drew a shaded 3D rendering and returned its axes. | `airplane.draw_three_view(style="3d")[1, 1]` for the 3D rendering's axes, or `sheet.fig` for the sheet's figure |
| `An array of shape (3, 1) and one of shape (3,)` | NumPy combines each element with each other one. Version 4 went element by element. | `x * y`, without `np.reshape(x, (-1, 1))` |
| `operands could not be broadcast together` | A matrix that is not square, and a vector with one element for each row. | `A * x[:, None]` |
| `unsupported format string`, or `operands could not be broadcast together`, with a result of `get_failure_indices()` | Each index has a last axis more, one entry for each case: each point of the section where the stress can be largest, and each case of each load: one for a plain number or NumPy array (its magnitude), two (the load and its negative) for an unknown of an `Opti` or a PyTorch or JAX array, but one for both signs of a shear that a buckling index squares where the torque or shear it adds to is a plain zero. Each case is smooth, for constraints: `opti.subject_to(index <= 1)` holds them all. | `np.max(index, axis=-1)`, the worst case, for reports and plots |
| `joins arrays, but got a single number` | `np.concatenate()` joins only lists and vectors, as in NumPy. | `np.concatenate([[start], x])` |
| ``np.diff(): give `prepend`, `append` and `period` by name`` | Version 4 took `period` as the fourth argument, where NumPy takes `prepend`. | `np.diff(x, period=360)` |
| ``np.trapz(): the second argument is `x` `` or ``np.quad(): the fourth argument is `args` `` | Version 4 took `modify_endpoints` and `full_output` there, where NumPy and SciPy take `x` and `args`. | `np.trapz(y, modify_endpoints=True)`, `np.quad(f, a, b, full_output=True)` |
| ``np.solve_ivp() takes a function `fun(t, y)` ``, or `np.quad()` with `variable_of_integration` | Expressions of CasADi, with `t_variable` and `y_variables` or `variable_of_integration`, are gone. | A function: `np.solve_ivp(lambda t, y: ..., t_span, y0)` |
| `keyword argument`, from a function in `np` | All arguments have NumPy's names now. | [The table below](#errors-and-what-to-write), or no name: `np.sum(x)` |
| `NumPy cannot put <unsolved ...> into one of its arrays` | `np` is plain NumPy. | `import aerosandbox.numpy as np` |
| `Some choices of the model were made at the initial guess`, a warning after a solve | A model chose something from the numbers of the initial guess, such as which roots are the Dutch roll, and would choose otherwise at the solution. | If your problem uses the result, [solve again from the solution](https://peterdsharpe.github.io/AeroSandbox/guides/before-you-trust-an-optimum.html#sec-held-choices). If you only print it, the optimum is right: compute it again from the solution's numbers, such as `get_modes(sol(airplane), sol(op_point), ...)` |
| `` `aero` has no "CLu", "CDu" or "Cmu" ``, a warning of `get_modes()` | Its equations take the coefficients as fixed when the speed changes. At low Reynolds numbers and near Mach 1 they are not, and the phugoid can be several times off: version 4 gave such modes without a word. | `run_with_stability_derivatives(u=True)`, or `trim.linearize().modes()` |
| `This needs a number, but <unsolved ...> is known only after` | An `if`, `max()`, or `float()` needs the value of a variable. A check such as `if np.any(x < 0):` was skipped in version 4. | [`np.where()` and others](https://peterdsharpe.github.io/AeroSandbox/guides/aerosandbox-numpy.html#sec-faq-no-if). For the check: `if np.is_number(x) and np.any(x < 0):` |
| ``the argument `alpha` is now `alpha_deg` ``, and the same for other angles, attributes, keys, and functions | Names of angles in degrees end in `_deg`. | The name in the message; see [Angles in degrees](#angles-in-degrees) |
| ``give `alpha_deg`, `beta_deg`, `p`, `q`, `r` by name`` | Angles in degrees are given by name only, and so are the arguments after them. | `asb.OperatingPoint(atmosphere, velocity, alpha_deg=5)` |
| ``give `diameter_function`, `wall_thickness_function`, ... by name``, from `TubeSparBendingStructure` | Its options are given by name only. | `TubeSparBendingStructure(length, diameter_function=0.1, n_points=50)` |
| ``give `allow_pickle` by name``, from `asb.load()` or `save()` | They take `allow_pickle` by name only, so that each call that can run the code of a file says so. | `asb.load(path, allow_pickle=True)` |
| ``give `n_gear`, `is_retractable`, ... by name``, and the same for the other functions of `library.weights`, `library.costs` and `library.field_lengths` | Their options, the arguments with a default, are given by name only (but `kind` of `mass_seat()`, `aircraft_type` of `mass_lavatories()`, and `atmosphere` of the field lengths). Siblings had different options at one position: `mass_fuel_system(volume, 2, 1)` of the transports read the 1, the number of engines in the order of the light airplanes, as the fraction of fuel in integral tanks. | `mass_fuel_system(volume, 2, fraction_in_integral_tanks=1)`, `field_length_analysis(..., atmosphere, approach_angle_deg=3)` |
| `mass_hydraulics() missing 1 required positional argument: 'design_mass_TOGW'`, from `raymer_general_aviation_weights` | Raymer's formula needs the takeoff mass. Without it, version 4 put the width of the fuselage in feet where the weight in pounds belongs, and gave a mass near zero, with a warning. The width is ignored, as it was. | `mass_hydraulics(fuselage_width, cruise_op_point, design_mass_TOGW)` |
| ``give `per_section` by name``, from `volume()`, `span()`, `area()` or `aerodynamic_center()` | The values by section are `per_section=True`, by name only. | `wing.volume(per_section=True)` |
| ``AeroSandbox no longer calls `wing_aerodynamics` ``, and the same for `save_solution` and other methods, when a subclass is defined | The method is private since version 5, and the class calls it by the new name, which the message names. | `def _wing_aerodynamics(self, ...)` |
| ``give `radial_resolution`, `n_crit`, `xtr_upper`, `xtr_lower`, `model_size`, `opti` by name`` | The options of `BladeElementMomentum` are given by name only: `model_size` moved after `xtr_upper` and `xtr_lower`. | `asb.BladeElementMomentum(propeller, op_point, rpm, model_size="large")` |
| ``give `model_size`, `include_wave_drag`, ... by name``, and the same for the other analyses and `run_with_stability_derivatives()` | The options of an analysis, all arguments after `xyz_ref` (in `AeroelasticAnalysis`, after `axis_x_over_c`), are given by name only: the same position meant another option in each. | `asb.AeroBuildup(airplane, op_point, model_size="small")`, `run_with_stability_derivatives(beta=False)` |
| ``give `start_at` by name``, from `XFoil.cl()` | `start_at` is an option, given by name only, as in `XFoil.alpha()`. | `xfoil.cl(0.5, start_at=0)` |
| `KeyError: 'force_per_span' is now 'F_g_per_span'`, and the same for `'internal_force'`, `'internal_moment'`, `'root_force'` and `'root_moment'`, from `get_spanwise_loads()` | Vectors along the span are arrays of shape `(..., N, 3)`, with the strips before xyz. | `loads["F_g_per_span"][:, 2]` for `loads["force_per_span"][2]`, the z-components |
| `boolean index did not match indexed array`, `fp and xp are not of the same length`, or another error about shapes, with a result along the blade of `BladeElementMomentum` or along the span of `get_spanwise_loads()` | For several operating points, these results have one row per operating point now, and the stations or strips last, `(..., n)`: see [the changes without an error](#changes-without-an-error). | `np.max(aero["alpha_deg"][:, outer], axis=-1)` for `np.max(aero["alpha_deg"][outer, :], axis=0)`: the axis changes, too. And `loads["CL"].T` to go strip by strip |
| ``the attribute `sectional_D_induced` is now `strip_D_induced`, an array with the strips last``, and the same for the other lists of each strip | The results of each strip of a wing of `AeroBuildup` are arrays with the strips last, `(..., n_strips)` (experimental). | `wing.strip_D_induced`, `wing.strip_analysis_confidences[i]` for the strip `i` of one operating point |
| ``with `ground_effect=True`, give the z-location of the ground``, from `asb.AVL` or `VortexLatticeMethod` | The ground has no default height; in `asb.AVL`, it was at z = 0. The height alone turns the ground on, and `ground_effect` is deprecated. | `asb.AVL(airplane, op_point, ground_effect_height=-1.5)` |
| `` `xyz_ref` is an array of shape (3, 3) ``, or of a shape whose last axis is not 3, or `` is a list of lists of three `` | An array of reference points is points now, `(..., 3)`, with xyz last. Version 4 read an array `(3, n)` as the rows x, y and z, so an array of three points is ambiguous. A list stays `[x, y, z]`. | `xyz_ref=list(xyz)` for the rows x, y and z, as version 4 read them; `xyz_ref=list(points.T)` for three points |
| `invalid index to scalar variable`, from `aero["CL"][0]` | Results of one operating point are numbers; 4.3 to 4.6 warned. | `aero["CL"]` |
| `` is a single item, as its inputs are scalars ``, from `atmo[i]` or `atmo[:]` | An `Atmosphere`, `OperatingPoint`, `MassProperties` or dynamics whose inputs are all numbers is one item, as a 0-d array of NumPy: `[0]`, `[-1]`, `[...]` and `[()]` give it. Version 4 gave the object for every index of an `Atmosphere`, `OperatingPoint` or dynamics. | `atmo` for `atmo[i]` and `atmo[:]`, or inputs that are arrays |
| `KeyError: 'CDi' is now 'CD_induced'`, and the same for `'wing_aero'` and `'Xnp'`, also from `"CDi" in aero` and `aero.get("CDi")` | One name for one quantity in all analyses: see [the table of results](https://peterdsharpe.github.io/AeroSandbox/guides/results.html). | The name in the message |
| `KeyError: 'xtr_top' is now 'Top_Xtr'`, and the same for `'xtr_bot'`, from `MSES.run()` | The transitions have the names of those of `XFoil`. | `result["Top_Xtr"]`, `result["Bot_Xtr"]` |
| ``add_force() takes the components of a force by position only as numbers``, and the same for `add_moment()` | The vectors of a batch are arrays of shape `(n, 3)` now, so `*aero["F_w"]` passes the points, not the components. This also holds for `*np.unstack(aero["F_w"], axis=-1)` of a batch, which 4.6 recommended. | `add_force(force=aero["F_w"], axes="wind")` for a vector, `add_force(Fx=thrust - drag, Fz=-lift, axes="wind")` for arrays of components |
| ``add_force(): give `axes` by name``, and the same for `add_moment()` | `axes` is an option, given by name only. | `add_force(1, 0, 2, axes="wind")` |
| ``give the one that belongs to `with_respect_to` as `axis=` `` | `opti.derivative_of()` used the last axis of an array with two or more. A trajectory of vectors has the shape `(n, 3)`, with time first. | `axis=0` |
| `KeyError: 'propeller_advance_ratio' is now 'J'`, or `is now left out`, from `electric_propeller_propulsion_analysis()`, or from `mass_wires()`, `mass_wing()` or `mass_wing_basic_structure()` with `return_dict=True` | They return the keys that their docstrings list, not all of their local variables, so not the inputs. Its advance ratio is V / (n D), as in `BladeElementMomentum`, pi times the old V / (omega R). | `result["J"]`, or `result["J"] / np.pi` for the old value; your own inputs, such as `op_point` |
| `KeyError: 'shaft power' is now 'shaft_power'`, and the same for the other keys with spaces, from `motor_electric_performance()` or `motor_propeller_battery_performance()` | Keys have underscores, as everywhere else. | The key in the message, such as `match["battery_power"]` |
| ``is for a choked nozzle``, from `expansion_ratio_from_pressure()` or `thrust_coefficient()` | Their formulas hold only where the chamber pressure is at least 1.79 times the exit pressure (for gamma = 1.238). Version 4 took a lower chamber pressure as a higher one, without notice. In an optimization, a start at or below the exit pressure (as a variable without `init_guess`) gives NaN, and the solve fails at its first step; below 1.79 times, a solve can end on the subsonic branch, and warns. | A higher chamber pressure, or a lower exit pressure; in an optimization, `init_guess` above 1.79 times the exit pressure, or a bound there |
| `KeyError: 'CDp'` | In the results of `asb.NonlinearLiftingLine`, this was the profile drag. In the others, it is the derivative with respect to the roll rate. | `"CD_profile"` |
| `'numpy.float64' object is not callable` | The thickness of an airfoil's trailing edge is a number, and no longer a method. | `airfoil.TE_thickness` |
| ``The parts of an airplane by kind, such as `airplane.wings`, are a tuple of read-only copies``, or `it is a read-only copy of a part` | `airplane.wings`, `.fuselages`, and `.propulsors` are copies of the parts, placed in airplane axes (see [Parts and frames](https://peterdsharpe.github.io/AeroSandbox/guides/parts-and-frames.html)). A change to them would change nothing. | Change the part as given: `airplane.parts[0].xsecs[1].chord = 2` for the first wing, `airplane.parts.append(wing)` to add one |
| `` `wings=` takes a list of `Wing` objects, but item 1 ('Body') is of class `Fuselage` ``, and the same for `fuselages=`, `propulsors=`, `xsecs=` and `control_surfaces=` | An object of another class of AeroSandbox where a list of one class goes. Version 4 took it, and failed later or gave other numbers. | `asb.Airplane(wings=[wing], fuselages=[fuselage])`, with each part in the list of its kind |
| `can't decide ... JAX traces the arrays without values, as in jax.jit()` | `AeroBuildup` decides at the values of the geometry which wings join or pair, and `jax.jit()` traces them without values. | `jax.jit(np.hold_at(f, *reference))`, with `reference` the arguments of `f` for one design |
| `` `init_guess` doesn't fit a variable of the shape (5,) ``, from `opti.variable(guess, 5)` | The second argument is the shape now, as `shape=5`, and the guess must broadcast to it. Version 4 took it as the number of elements, so a guess of five in another shape, such as `(5, 1)`, kept its shape. | `opti.variable(guess)`, or `opti.variable(guess, shape=(5, 1))` |
| `` `init_guess` of a new variable must not depend on an existing Opti variable, also after a solve `` | After a solve, version 4 took such a guess at the solution; before one, it raised this error. | `opti.variable(init_guess=opti.value(2 * x))`, or `sol(2 * x)` |
| ``give `max_iter`, `max_runtime`, `callback` by name``, and the same for other methods of `Opti` and `OptiSol` | The options of `Opti()`, `opti.variable()`, `opti.parameter()`, `opti.solve()`, `opti.solve_sweep()`, `opti.solve_multistart()`, `opti.derivative_of()`, `opti.constrain_derivative()`, `sol.value()`, `sol.sensitivity()` and `sol.show_infeasibilities()` are given by name only: only what defines the problem, such as `init_guess` and `shape`, goes by position. In version 4, `opti.solve(None, 1000, 60, callback)` was possible. | `opti.solve(max_iter=1000, max_runtime=60, callback=callback)` |
| `` `Opti` has no attribute `` | `Opti` was based on a class of CasADi, with more methods. | `opti.stats()["return_status"]` for `opti.return_status()` (`opti.status` says it in AeroSandbox's own words, such as `"converged"`), and `opti.solve(options=...)` for `opti.solver(...)` |
| `'OptiSol' object has no attribute 'value_variables'` | The same, for solutions. | `opti.set_initial(sol)` for `opti.set_initial(sol.value_variables())`, and `sol(p)` for the value of a parameter |
| `'Unsolved' object has no attribute` | Variables have the methods of arrays, not those of CasADi. | `x.size` for `x.numel()` |
| `Wing.deform(): give xyz_displacements, ... by name`, or `unexpected keyword argument 'displacements'` | `deform()` takes the displacements as points, an array (n_xsecs, 3) with one row for each cross-section, as everywhere. Version 4 took a list of the x, y, and z components. | `wing.deform(xyz_displacements=np.stack([0 * dz, 0 * dz, dz], axis=-1))` for `wing.deform([0, 0, dz])`, and `wing.deform(xyz_displacements=[0, 0, 1])` for `wing.deform([0, 0, 1])` |
| `object has no attribute 'streamlines'`, after `draw()` of `VortexLatticeMethod`, `LiftingLine` or `NonlinearLiftingLine` | `draw()` no longer keeps its streamlines on the analysis. They come from `trace_streamlines()`, of shape (n, n_steps, 3), with xyz last. `calculate_streamlines()`, of shape (n, 3, n_steps), still works until version 6, with a `DeprecationWarning`, and `draw()` draws what it keeps in `streamlines`. | `streamlines = analysis.trace_streamlines()`, and `analysis.draw(streamlines=streamlines[:40:3])` to draw some |
| `` `lower_weights` must be one vector of weights `` | The weights of one `KulfanAirfoil` are one vector. An array (8, n) for n airfoils would be read as n weights of 8 airfoils, by the rule of the batch first. | `torch.vmap()` or `jax.vmap()` of a function of one airfoil, or a loop |
| ``turns back in x, so it has no x/c`` (a straight wing: ``joins different airfoils between cross-sections``; a smooth one: ``a smooth wing can't join it to a different airfoil``) | A wing now joins two airfoils at the same x/c of each side, and a side whose x runs back (a hooked nose, a vertical step) has none. Version 4 joined the points by the fraction of the length along each side. | `airfoil.to_kulfan_airfoil()` for that airfoil, or points that run from the leading edge to the trailing edge; a wing of that airfoil alone works as before |
| `An airfoil is one shape` | An array of `TE_thickness` or `leading_edge_weight` of a `KulfanAirfoil`, or of the deflection of `add_control_surface()`, would be a batch of airfoils. | `torch.vmap()` or `jax.vmap()` of a function of one airfoil, or a loop; for a wing, `AeroBuildup` takes arrays of deflections |
| ``The operating point has `beta_deg` = 5 deg, but with 3 `controls` ... the trim finds the sideslip angle itself``, or the same for `p`, `q` or `r`, from `asb.Trim` | With two or three controls and a bank angle, a trim finds the sideslip angle, and it sets the angular rates itself: version 4 dropped the given ones without a word. | `bank_angle_deg=None, turning=False` with three controls, to trim at that sideslip; else `beta_deg=0` |

These arguments, methods and keys have other names:

| Version 4 | Version 5 |
|---|---|
| `np.where(condition=c, value_if_true=a, value_if_false=b)` | `np.where(c, a, b)` |
| `np.sum(x=x)`, and the same for `mean`, `prod`, and others | `np.sum(x)` |
| `np.linalg.solve(A=A, b=b)` | `np.linalg.solve(A, b)` |
| `np.reshape(x, newshape=(3, 2))` | `np.reshape(x, (3, 2))` |
| `np.linspace(num=5)` | `np.linspace(0, 1, 5)` |
| `opti.variable(init_guess=0, n_vars=5)`, `opti.parameter(value=1, n_params=5)` | `opti.variable(init_guess=0, shape=5)`, `opti.parameter(value=1, shape=5)`, also with more axes: `shape=(5, 3)` |
| `opti.variable(lower_bound=0, upper_bound=1)` | `opti.variable(lower=0, upper=1)` |
| `asb.Opti(variable_categories_to_freeze=["wing"])` | `asb.Opti(freeze=["wing"])` |
| `opti.solve(behavior_on_failure="return_last")`, `"return_best"` | `opti.solve(on_failure="last")`, `"best"` |
| `opti.set_initial_from_sol(sol)`, `opti.set_initial_from_checkpoint(path)` | `opti.set_initial(sol)`, `opti.set_initial(path)` |
| `solve_sweep(..., update_initial_guesses_between_solves=True)` | `solve_sweep(..., warm_start=True)`, which starts each run from the variables and also the dual variables of the run before (version 4: from its variables alone), so it often takes fewer iterations. If such a run fails, it is solved again from the variables alone. Afterwards, the initial guess is as before the sweep (version 4: the last solution, which the old name still gives): to start the next solve there, `opti.set_initial(sweep[-1])`. |
| `solve_sweep(..., solve_kwargs={"max_iter": 500})`, and the same for `solve_multistart()` | `solve_sweep(..., max_iter=500)` |
| `opti.solve_sweep(..., return_callable=True)` | `opti.solve_sweep(...)`, whose result can be called. Of a list, tuple or dictionary, as in `sweep([x, y])`, it gives one of arrays, one for each element; the old spelling still gives an entry for each run, as in version 4 |
| `opti.debug.value(x)`, `opti.debug.stats()`, and the other methods of `opti.debug` | `opti.value(x)`, `opti.stats()`, and so on: the same point, where the solver is (in a callback), stopped, or starts |
| `sol.stats()["success"]`, `["iter_count"]` | `sol.success`, `sol.iterations`; and `sol.status`, which says how the solve ended in words that don't depend on the solver, such as `"converged"` for IPOPT's `"Solve_Succeeded"` in `sol.stats()["return_status"]` |

On the right is what works in both versions, except for `Opti`: its old names still work in version 5, with a `DeprecationWarning` (the keys of `sol.stats()` without one). The [changelog](https://github.com/peterdsharpe/AeroSandbox/blob/main/CHANGELOG.md) has the complete list, also for code that uses CasADi directly.

`airplane.export_OpenVSP_vspscript()` works as in version 4, but is experimental now, as are `Airplane.from_OpenVSP()` and `airplane.export_OpenVSP()`: a 5.x release may change them. The [API reference](https://peterdsharpe.github.io/AeroSandbox/reference/) marks the parts that are experimental.

## Angles in degrees

Each angle in degrees has `_deg` in its name: arguments, attributes, keys of results, and methods and functions that return one. A name without a suffix is SI, so radians for an angle, such as `p`, `q`, and `r`, and the angles of the `Dynamics` classes (`gamma`, `phi`, `bank`). The stability derivatives, such as `CLa`, stay per radian. The functions of `aerosandbox.numpy` for degrees, such as `np.sind()`, keep their names.

The values do not change, only the names. An old name raises an error that names the new one, so a script cannot use one by mistake:

```python
import aerosandbox as asb

asb.OperatingPoint(velocity=20, alpha=5)
```

Arguments in degrees are given by name only, and so are the arguments after them: `asb.OperatingPoint(atmosphere, 20, 5)` is an error, `asb.OperatingPoint(atmosphere, 20, alpha_deg=5)` works. The exception is `xfoil.alpha(5)`, named for XFoil's own angle, which XFoil defines in degrees.

To update a script, run it and change the name in each error, or replace the names in this table. `.asb` files and pickles of version 4 load with the new names. Search also for old names in strings: `getattr(x, "alpha", None)` returns `None` and `hasattr(x, "alpha")` returns `False`, without an error.

| Version 4 | Version 5 | Where |
|---|---|---|
| `alpha`, `beta` | `alpha_deg`, `beta_deg` | `OperatingPoint` (also its `state`), the point-mass `Dynamics` classes, `get_aero_from_neuralfoil()`, the polar functions of `Airfoil.generate_polars()` and `add_control_surface()` (`CL_function()`, `CD_function()` and `CM_function()`, which take `Re` and `mach` by name, too), `XFoil.alpha()`, `MSES.run()`, `airfoil_coefficients_post_stall()`, the fits of `library.aerodynamics.viscous`; results of `AVL`, `XFoil`, and `BladeElementMomentum` |
| `alphas` | `alphas_deg` | `Airfoil.generate_polars()` and `plot_polars()`; the attribute of `LiftingLine` and `NonlinearLiftingLine` |
| `twist`, `twist_angle` | `twist_deg` | `WingXSec`, `PropellerXSec`, `Wing.deform()`, `CantileverBeam`; results of `BladeElementMomentum` and `AeroelasticAnalysis` |
| `deflection` | `deflection_deg` | `ControlSurface`, `Airfoil.add_control_surface()`, `high_lift_airfoil()` |
| `control_surface_mappings`, `control_surface_deflection_mappings`, `deflections` | `deflections_deg` | `Wing.set_control_surface_deflections()`, `Airplane.with_control_deflections()`, and the attribute of `Trim` |
| `bank_angle`, `flight_path_angle` | `bank_angle_deg`, `flight_path_angle_deg` | `Trim` |
| `phi` | `phi_deg` | results of `BladeElementMomentum` |
| `alfa` | `alpha_deg` | results of `MSES` |
| `mset_alpha` | `mset_alpha_deg` | `MSES` |
| `rotation_angle` | `rotation_angle_deg` | `Airfoil.normalize(return_dict=True)` |
| `TE_angle()` | `TE_angle_deg()` | `Airfoil`, `KulfanAirfoil` |
| `mean_twist_angle()`, `mean_sweep_angle()`, `mean_dihedral_angle()` | `mean_twist_angle_deg()`, `mean_sweep_angle_deg()`, `mean_dihedral_angle_deg()` | `Wing` |
| `sweep` | `sweep_deg` | `oswalds_efficiency()`, `optimal_taper_ratio()`, `CL_over_Cl()`, `mach_crit_Korn()`, `Cd_wave_Korn()`, `Cd_wave_e216()`, `Cd_wave_rae2822()` |
| `angle_of_attack`, `gaussian_pitch()`, `linear_ramp_pitch()` | `alpha_deg`, `gaussian_pitch_deg()`, `linear_ramp_pitch_deg()` | `library.aerodynamics.unsteady`, where 4.6's `angle_of_attack_deg` works until version 6, with a `DeprecationWarning` |
| `flap_deflection_angle` | `flap_deflection_angle_deg` | `mass_wing()` and `mass_wing_high_lift_devices()` of `library.weights.torenbeek_weights` |
| `latitude` | `latitude_deg` | `library.power_solar` and `library.winds` |
| `panel_azimuth_angle`, `panel_tilt_angle` | `panel_azimuth_angle_deg`, `panel_tilt_angle_deg` | `solar_flux()` |
| `solar_elevation_angle()`, `solar_azimuth_angle()`, `declination_angle()` | `solar_elevation_angle_deg()`, `solar_azimuth_angle_deg()`, `declination_angle_deg()` | `library.power_solar`; also the argument `solar_elevation_angle` of `airmass()` |
| `alpha_0`, `alpha_1`, ... | `alpha_deg_0`, `alpha_deg_1`, ... | the table of `find_airfoils()` |

## A script for version 3 or older

Compare it with the version that it was written for, not with version 4: some models changed between 3 and 4, without an error. For example, for version 3.2, which needs an old Python, CasADi and NumPy (and perhaps old versions of other packages that your script uses):

```bash
uv run --no-project --python 3.9 --with "aerosandbox==3.2.*" --with "casadi<3.6" --with "numpy<2" compare.py my_script.py
```

Then follow the steps above. These changes are older than version 5, and gave no error, or one that does not say everything:

- **`mass_motor_electric()`** takes another model by default, `method="hobbyking"`, which ignores `kv` (before 5.0 `kv_rpm_volt`) and `voltage`. For the model of version 3, write `method="astroflight"`.
- **`oswalds_efficiency()`** also counts the drag of the airfoils that grows with lift: 0.80 instead of 0.96 for a long wing of one project. If your script adds that drag itself, write `method="kroo", CD0=0`, which gives the number of version 3.
- **`solar_flux()`**, in the place of `solar_flux_on_horizontal()`, is at sea level unless you give the `altitude`: 20% less energy in a day than at 19 km.
- **The airfoils of `aerosandbox.library.airfoils`**, such as `naca0008`, had lift and drag as functions, `airfoil.CL_function(alpha, Re, mach, deflection)`. `asb.Airfoil("naca0008")` has only the shape: use `airfoil.get_aero_from_neuralfoil(alpha_deg=..., Re=..., mach=...)`, or, to keep the old numbers, copy the functions from the old version into your script.

Several fits of `aerosandbox.library` were also made again, such as the masses of wires and motor controllers. If you need to know which function moves a result, print what each one gives at the initial guess, with both versions.

## What you can delete

Some detours are no longer necessary. They still work, so there is no hurry.

| Before | Now |
|---|---|
| `np.reshape(x, (3, 2))` of a vector of variables | `opti.variable(init_guess=np.ones((3, 2)))` |
| `opti=opti` in analyses, such as `asb.Trim` | Nothing, if you pass a variable: they find its problem. |
| `cas.gradient()` of CasADi, for the slope of a function | [`np.gradient_of()`](https://peterdsharpe.github.io/AeroSandbox/guides/constrain-a-derivative.html) |
| A filter of 4.6's warnings, such as `warnings.simplefilter("error", asb.AeroSandboxFutureWarning)` | Nothing: version 5 gives none of them. The class stays, so the line still works. |
| `ground_effect=True` next to `ground_effect_height`, in `VortexLatticeMethod` and `asb.AVL` | Nothing: the height alone turns the ground on. `ground_effect` works until version 6, with a `DeprecationWarning`. |
| `run_symmetric_if_possible=False`, in `VortexLatticeMethod`, `LiftingLine` and `NonlinearLiftingLine` | Nothing: it never did anything, and True raised. It works until version 6, with a `DeprecationWarning`. |

## Related pages

- [Why `aerosandbox.numpy` instead of NumPy?](https://peterdsharpe.github.io/AeroSandbox/guides/aerosandbox-numpy.html): how variables behave, and what to write instead of `if`.
- [Which version do I have, and what can an update change?](https://peterdsharpe.github.io/AeroSandbox/guides/faq.html#sec-api-reference-versioning): what stays the same within version 5, and how to keep a version.
- [When a solve fails](https://peterdsharpe.github.io/AeroSandbox/guides/when-a-solve-fails.html): if version 5 finds no solution where version 4 did.
