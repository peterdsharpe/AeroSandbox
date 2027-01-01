# Contributing

Wow! So you're interested in contributing - thank you so much!

First, read the AeroSandbox roadmap in `AeroSandbox/aerosandbox/README.md`.

After reading that, here's what else you need to know before contributing:

## On Installation and Git Conventions

If you're developing, install AeroSandbox in editable mode. In other words:

1. First:
	* For most developers (i.e. those that haven't yet been officially added as collaborators to the ASB repository):
		1. Fork the repository on GitHub.
		2. Clone your forked repository from GitHub to your computer.
	* For developers that have been officially added as collaborators to the ASB repository on GitHub:
		1. Clone the AeroSandbox repository from GitHub to your computer.
2. Then, do these steps:
	1. On your computer, open up a terminal in the AeroSandbox root directory. (To check that you're in the right place, view your current directory with either `dir` or `ls` depending on your OS; you should see a file called `pyproject.toml`.)
	2. If you already have an AeroSandbox installation on your computer, first uninstall that (`pip uninstall aerosandbox`).
	3. Install the cloned copy of your repository in editable mode (`-e`), and with all optional dependencies (`pip install -e ".[full,test]"`). Alternatively, if you use [uv](https://docs.astral.sh/uv/), run `uv sync --all-extras` to create a `.venv` with an editable install and all optional dependencies.
	4. Create a new branch for your changes (`git checkout -b insert-your-feature-name-here`).
3. From here, you can make your changes. After you are finished:
	1. Make sure that your branch passes tests by running [pytest](https://docs.pytest.org/) from terminal (`pytest`).
	2. Verify that your code (at least loosely) follows the coding standards in this document.
	3. Check the types with [ty](https://docs.astral.sh/ty/), in the environment of the job "Types (ty)" in `.github/workflows/run-pytest.yml`: `uv sync --frozen --python 3.14 --extra test --extra full`, then `UV_TORCH_BACKEND=cpu uv pip install torch==2.16.0 jax==0.12.2 jaxlib==0.12.2 ml-dtypes==0.7.0`, then `uvx ty@1.5.0 check --python .venv/bin/python`. It must find no diagnostic. Some depend on the installed packages, hence this environment. The job then checks the examples of the skill (`aerosandbox/.agents/skills/aerosandbox/examples/`) and `aerosandbox/numpy/test_numpy/user_code_with_types.py` with ty and with pyright, as a user who installed the built package sees them: neither may find anything. An ignore (`# ty: ignore[rule]`) is only for a stub of another package that is wrong, a test that passes a wrong value on purpose, or an `__eq__()` that compares element by element, as NumPy's own does, with the reason beside it. After changing the imports of `aerosandbox/numpy/__init__.py`, run `python -m aerosandbox.numpy._make_stub` there, too.
	4. Make sure your work is committed and pushed.
	5. Create a pull request on GitHub. All tests run there, and a core developer reviews it.

There is one long-lived branch, `main`. It has the newest state, in which all tests pass, and every branch starts from it and returns to it. Released versions are [tags](https://github.com/peterdsharpe/AeroSandbox/releases), such as `v4.4.0`.

Some other guidelines:

* Commit often. In general, commit after every "unit" of work or anytime the code base returns to a "working" (i.e. tests passing) state. If you find yourself working for more than an hour or writing >100 lines since your last commit, consider whether a "unit" of work has been done. (Perhaps it has, perhaps it hasn't - just think about it.)

* Write concise but descriptive commit messages - think "Google search" type language. Examples:

	* "add method is_red to class House in house.py" (preferred)
	* "add is_red to House" (acceptable)
	* "add methods to house.py" (acceptable)
	* "blah" (not acceptable)

  One exception to the rule: if you're just adding/changing comments or documentation with no code changes, you can just write "docs" (or similar) as your commit message and be done.

### Releases

For core developers. Releasing a version takes two steps:

1. Commit "Version X.Y.Z" to `main`: set the version in `pyproject.toml`, run `uv lock`, and give the entries under "Unreleased" in `CHANGELOG.md` a heading with the version.
2. When the tests of this commit have passed, [draft a new release](https://github.com/peterdsharpe/AeroSandbox/releases/new) with the new tag `vX.Y.Z`, copy its entries from the changelog, and publish it. (Or: `gh release create vX.Y.Z --notes-file ...`)

Publishing starts [a workflow](https://github.com/peterdsharpe/AeroSandbox/actions/workflows/release.yml) that builds the package, tests it with the oldest and the newest dependencies, and uploads it to PyPI.

### Documentation

The pages of [the documentation](https://peterdsharpe.github.io/AeroSandbox/) are in `docs/` (Quarto files) and `tutorial/` (notebooks without stored results). `python docs/build.py` runs all their code and builds the site; its first lines say what to install, and how to preview a single page. For a small correction, just edit the file: every pull request that changes a page gets a build, which you can download from the run on GitHub.

The code on the pages runs with the latest AeroSandbox from PyPI, since that is what readers have. So a page about a new function must wait for the release. After each release, the site is updated by itself. In between, core developers can start [the workflow](https://github.com/peterdsharpe/AeroSandbox/actions/workflows/docs.yml) on `main`. The site only goes online with the version that PyPI gives. While `pyproject.toml` has a version that is not released yet, its pages run with the code of the repository, and are only checked.

## On Project Structure

* Some AeroSandbox-specific notes:

	* Use `aerosandbox.numpy` functions everywhere where possible. If this throws an error during testing or if you do not find the function you need here, notify a core developer.

	* Write each formula once, with the functions of `aerosandbox.numpy`. It then works for NumPy, for tensors of PyTorch, for arrays of JAX, and for the variables of `Opti`. You should never need to import any of these libraries, or CasADi, in engineering code. A value may only decide what a formula leaves out if it is a plain number, so write `if np.is_number(x) and x == 0`: a tensor that is zero still has derivatives, and a variable has no value yet. Never decide from the initial guess of a variable. `np.known_value(x)` returns a value only if the formula of `x` shows that it is always the same. To cover a new function with PyTorch, add a line to `aerosandbox/numpy/test_numpy/test_pytorch.py`.

	* AeroSandbox code is extensively documented; if you're ever not sure how to use something, call `help()` on it in console! E.g. `help(asb.Airplane)`.

* All new classes should extend one of the classes in the top-level file `common.py`. In particular, all explicit analyses (e.g. workbook-style aero buildups) should extend `ExplicitAnalysis` and all implicit analyses (i.e. analyses that involve iteratively solving nonlinear systems of equations) should extend `ImplicitAnalysis`. All other classes should extend `AeroSandboxObject`. Also, all user-facing classes should contain a `__repr__` method.

* Write unit tests for all new functionality using `pytest`. Make sure the tests pass before submitting a pull request.

## On the Public Interface

Within version 5, users rely on [these rules](https://peterdsharpe.github.io/AeroSandbox/guides/faq.html#sec-api-reference-versioning). For the code, they mean:

* **Public is what `docs/great-docs.yml` shows.** Give everything else a leading underscore. `docs/test_reference.py` fails if a public name is missing from the reference, or if the reference shows a name that does not exist.

* **Keep what is stable until version 6:** each public name, argument, position, default, shape of a result, and type of a result. Add instead: a function, a class, a method, a key of results, or an argument with a default.

* **What defines the problem may be given by position, and options only by name.** Put a bare `*` before the options of a new function or class, and add new options after it. An argument that 4.6 took by position keeps its position until version 6. Angles in degrees are given by name, such as `alpha_deg=`; the exceptions are functions of an angle, such as `np.sind()`, and those that 4.6 took by position (`XFoil.alpha()`, `field_length_analysis(approach_angle_deg=...)`). The functions of `aerosandbox.numpy` use the names of NumPy's arguments, and their docstrings say where they take others; 5.x need not follow later changes of NumPy. Some experimental parts of `aerosandbox.manufacturing` take angles in degrees by position, too.

* **A default that only sets how accurately a number is computed belongs to the model,** such as `model_size`, `n_crit`, a resolution or a core radius: it may change in a 5.x release, with a line in `CHANGELOG.md` that says by how much results move. Keep every other default.

* **A renamed argument or function** keeps its old name until version 6, with a `DeprecationWarning` that names the new one. Where the old name would now mean something else, it raises an error that names the new one instead, as `aerosandbox/_renamed.py` does for angles in degrees.

* **A model may get more accurate in any 5.x release.** Say in `CHANGELOG.md` which results move, and by how much.

* **A part whose design may still change is experimental.** The last line of the summary of its docstring is `Experimental: its names, arguments and results may change in any 5.x release.`, and the text of its section in `docs/great-docs.yml` marks it (`docs/test_reference.py` says how, and checks both). An experimental argument of a stable function says `Experimental: may change in any 5.x release.` in its entry. A stable part can't become experimental before version 6.

* **What belongs to the solver is outside these rules:** `options=` of `Opti.solve()`, the keys of `stats()`, `Opti.casadi()`, and `opti.x`, `opti.g`, and the like. Their docstrings say so. What users need for their work gets an argument or a result of its own.

## On Code Style for Scientific Computing

This is all pretty standard across all scientific computing in Python:

* As far as code style goes, we use standard Python PEP8 naming conventions:

    1. `variable_names_use_snake_case`
    2. `def function_names_also_use_snake_case():`
    3. `class ClassNamesUsePascalCase:`

* Use long, descriptive variable names. Use `temperature` instead of `T`. Use `wing_tip_coordinate_x` instead of `wtx`. In the age of modern IDEs with autocomplete and one-click refactoring, there is no reason not to obfuscate meaning with short variable names. Long variable names also force you to split complicated expressions onto multiple lines; this is a good thing (see the following point).

  * Spread expressions across multiple lines based on natural groupings of ideas. Generally, all functions with multiple input parameters should have each parameter on a new line unless it exceptionally short (something like `range(3,10)`, for example). Some examples of discouraged and encouraged coding standards:

      ```python
      ### This is discouraged:
      distance = ((x_start - x_end) ** 2 + (y_start - y_end) ** 2) ** 0.5
    
      ### Instead, do this:
      distance = (
          (x_start - x_end) ** 2 +
          (y_start - y_end) ** 2
      ) ** 0.5
      ```

      ```python
      ### This is discouraged:
      plt.plot(time, temperature, ".-", color='lightgrey', alpha=0.6, label="Temperature over time")
    
      ### Instead, do this:
      plt.plot(
              time, 
            temperature, 
            ".-", 
            color='lightgrey', 
            alpha=0.6, 
            label="Temperature over time"
      )
      ```

* All engineering quantities (i.e. quantities with units) used anywhere in AeroSandbox are expressed in base metric units, or derived units thereof (meters, newtons, meters per second, kilograms, etc.).

    * This is true even for quantities that are traditionally expressed in non-base-metric units. Some common "gotchas":
        * `battery_capacity` is in units of joules (not watt-hours)
        * `temperature` is in Kelvin (not Celsius)
        * `elastic_modulus` is in units of pascals (not GPa)
        * `altitude` is in meters (not feet)
        * `radio_frequency` is in Hz (not MHz)

  The only exception is when units are explicitly noted as a suffix in a variable name: for example `battery_capacity_watt_hours` is in units of watt-hours, and `altitude_ft` is in units of feet.

* Every new user-facing function needs a docstring in [NumPy style](https://numpydoc.readthedocs.io/en/latest/format.html), with no exceptions. It becomes a page of the [API reference](https://peterdsharpe.github.io/AeroSandbox/reference/index.html), so add the new name to `docs/great-docs.yml` too, under `reference:` (a test tells you if you forget). It is highly recommended (but not required) that you also do the following:

    * Document the purpose, function, and expected input type(s) of every input parameter within this docstring.
    * [Type hint](https://realpython.com/lessons/type-hinting/) all functions that you write.

  **Type Hinting Guidelines:**
  
  * Use built-in types (`list`, `dict`, `tuple`) directly instead of `List`, `Dict`, `Tuple` from `typing`
  * Use the `|` operator for unions: `float | np.ndarray` instead of `Union[float, np.ndarray]`
  * Use `X | None` instead of `Optional[X]`
  * Use `Sequence[T]` or `Iterable[T]` from `typing` for input parameters that are only iterated or indexed (not mutated)
  * Use specific types (`list[T]`, `dict[K, V]`) for return types when the function explicitly returns those types
  * As a general principle: input type hints should be as broad as possible while still being useful; output type hints should be as narrow as possible while still being useful

  We illustrate both of these requirements with the following example:
    ```python
    from typing import Sequence
    # Note: For type hints, use built-in types (list, dict, tuple) directly, or Sequence/Iterable from typing
    # Use the | operator for unions instead of Union from typing
    # Use X | None instead of Optional[X]
    
   
    def is_my_dog_happy(
        temperature: float,  # <-- this is a type hint for a parameter!
        n_boats: int,  # note that Python doesn't enforce the type you specify, they're just "hints" for the user
        coffee_brands: Sequence[str]  # Use Sequence for input parameters that are only iterated/indexed
    ) -> bool:  # <-- this is a type hint for a return!
        """
        Tell me if my dog is happy today.

        Parameters
        ----------
        temperature : float
            The temperature outside [K].
        n_boats : int
            The number of boats I see on the Charles River.
        coffee_brands : Sequence[str]
            The names of various brands of coffee.

        Returns
        -------
        bool
            Whether or not my dog is happy.

        Examples
        --------
        >>> if is_my_dog_happy(300, 10, ["Illy", "Peet's"]):
        >>>     celebrate()
        """
        return True  # Of course my dog is always happy!
    ```
    * Also notice that in this example above, we put each parameter on its own line. Generally, do this.
    * Include usage examples in runnable Python in for each function in its docstring (demarcated by `>>>`)
    
    Here's another example showing unions and optional types:
    ```python
    import aerosandbox.numpy as np
    
    def compute_dynamic_pressure(
        velocity: float | np.ndarray,  # Can accept either a float or an array
        density: float | None = None,   # Optional parameter using | None instead of Optional
    ) -> float | np.ndarray:  # Returns the same type as the input
        """
        Compute the dynamic pressure.

        Parameters
        ----------
        velocity : float | np.ndarray
            The airspeed [m/s].
        density : float | None
            The air density [kg/m^3]. If None, that of the standard atmosphere at sea level.

        Returns
        -------
        float | np.ndarray
            The dynamic pressure [Pa].
        """
        if density is None:
            density = 1.225  # Standard sea level density
        return 0.5 * density * velocity ** 2
    ```

  **AeroSandbox Type Aliases:**
  
  AeroSandbox provides type aliases in `aerosandbox.numpy.typing` for common patterns. Most functions take arrays of several libraries.
  
  *Naming Conventions:*
  - Types WITHOUT prefix: **Hybrid** (NumPy, or any other library) - `Scalar`, `Array`, `Vectorizable`
  - Types WITH `Concrete` prefix: **NumPy-only** (for external tools, I/O, plotting) - `ConcreteScalar`, `ConcreteArray`
  - Types WITH `Like` suffix: **Permissive inputs** (accept scalars, sequences, arrays) - `ArrayLike`, `VectorLike`
  
  *Type Hierarchy:*
  
  Hybrid types extend their Concrete counterparts by adding other arrays:
  ```
  ConcreteScalar → Scalar (adds other arrays)
  ConcreteArray → Array (adds other arrays)
  ConcreteVectorizable → Vectorizable (adds other arrays)
  ConcreteArrayLike → ArrayLike (adds other arrays)
  ```
  
  *When to Use Each Type:*
  
  | Type | Use For | Example |
  |------|---------|---------|
  | `Scalar` | Single numeric value (may be symbolic) | Function returning a single result |
  | `Array` | N-dimensional array output | `np.linspace(...)` return type |
  | `Vectorizable` | Parameters that optionally broadcast element-wise along 1 dimension | `OperatingPoint(velocity=..., alpha_deg=...)` |
  | `ArrayLike` | Permissive array input (converted via `asarray()`) | `np.sum(x)` input |
  | `ConcreteScalar` | External tool numeric input | XFoil alpha parameter |
  | `ConcreteArray` | External tool array I/O | Interpolation lookup table |
  
  *Example Usage:*
  ```python
  from aerosandbox.numpy.typing import ArrayLike, Array, Vectorizable
  
  def my_function(
      data: ArrayLike,           # Accepts scalars, lists, arrays of any library
      scale: Vectorizable = 1.0, # Broadcasts element-wise
  ) -> Array:
      """Process data with optional scaling."""
      from aerosandbox.numpy import asarray
      data = asarray(data)       # Convert permissive input to array
      return data * scale
  ```
  
  For the full type definitions and documentation, see `aerosandbox/numpy/typing.py`.

* With rare exceptions, do not type the same sequence of characters more than twice. For example:

    ``` python
    ### This is discouraged:
    print(sol(x))
    print(sol(y))
    print(sol(z))
    
    ### Instead, do this:
    for var in [x, y, z]:
        print(sol(var))
    ```
  
* Use keyword arguments for functions, unless those functions are exceptionally simple, well-known, or self-explanatory. For example:

    ```python
  import aerosandbox as asb
  
  ### This is discouraged:
  atmosphere = asb.Atmosphere(7000)
  
  ### Instead, do this:    
  atmosphere = asb.Atmosphere(altitude=7000)
    ```

* When defining a new function: never, never make the default value of a parameter a mutable data type. Common culprits are empty lists `[]` and empty dicts `{}`. Debugging this common mistake is often very difficult and wastes other devs' time. For an explanation of why this is such bad practice, read this article: ["Python Mutable Defaults are the Source of All Evil"](https://florimond.dev/en/posts/2018/08/python-mutable-defaults-are-the-source-of-all-evil/).

	Any IDE worth its salt will likely yell at you if you do this - listen to it!

    * As an example of what **NOT** to do:
	``` python
	def bad_function(
			my_parameter=[],  # Don't do this
			another_param={},  # Or this!!!
	):
		pass
	
	
	### Instead, do this:
	def good_function(
			my_parameter: list | None = None,
			another_param: dict | None = None,
	):
		### Set defaults
		if my_parameter is None:
			my_parameter = []
		if another_param is None:
			another_param = {}
	```

## Intellectual Property Ownership

As a condition of contribution to this repository, contributors agree to transfer all right, title, and interest in their contributions to the Core Developers of this repository. The Core Developers are defined as the set of individuals who, at any time, simultaneously fulfill all three criteria: a) They are authorized as a collaborator on this GitHub repository, b) their name is listed in the `README.md` as an author, and c) their total number of Git commits to this repository is at least 20% that of the individual with the highest number of commits to this repository. This is not intended to impede the ability of contributors to use their own contributions, but rather to allow Core Developers to make timely decisions for the project without tracking down all contributors who have made minor commits many years ago. Notably, the Core Developers grant both the contributor and other entities the broad rights described in `LICENSE.txt`.

# Code of Conduct

There is just one rule when interacting with this project:

1. Be **respectful** to **everyone**.

Breaking this up:

* "respectful":
	* Use kind and welcoming language.
	* Respect different viewpoints and the experiences that lead to them.
	* Gracefully accept constructive criticism.
	* Do not waste others' time by trolling or arguing in bad faith.
	* Do not insult, harass, or dox others.
	* Stay respectful even when others may be disrespectful.
* "everyone": Everyone means everyone, regardless of age, body size, disability, ethnicity, sex characteristics, gender identity and expression, level of experience, education, socio-economic status, nationality, personal appearance, race, religion, or sexual identity and orientation.

### Attribution

This Code of Conduct is loosely adapted from the [Contributor Covenant](https://www.contributor-covenant.org/version/1/4/code-of-conduct.html).
