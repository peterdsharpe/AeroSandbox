from pathlib import Path
from typing import Callable, Any, Iterator, Literal, Sequence
import ast
import contextlib
import functools
import json
import linecache
import textwrap
import types
import casadi as cas
import aerosandbox.numpy as np
from aerosandbox import _version5
from aerosandbox.tools import inspect_tools
from sortedcontainers import SortedDict
import copy
from aerosandbox.numpy.typing import ArrayLike, Scalar, Vectorizable


def _get_jacobian_options(g: cas.MX, x: cas.MX) -> dict:
    """
    Return the options for CasADi's Jacobian of g by x: use the mode of differentiation that needs fewer directions.

    Reverse mode takes one direction at a time. With several, CasADi up to 3.8.2 gets the Jacobian of `vector + number`
    wrong: only the first row has the derivatives by the number. Then IPOPT can stop at a wrong point and report success.
    Forward mode is right, and faster with several directions, up to twice for `AeroBuildup` at many operating points.

    Remove this once we require a CasADi with https://github.com/casadi/casadi/pull/4542, planned for 3.8.3.
    """
    # The two modes need about as many directions as the fullest row and the fullest column have entries. As in CasADi,
    # a direction costs twice as much in reverse mode.
    entries = cas.DM.ones(cas.jacobian_sparsity(g, x))
    forward = np.max(cas.sum2(entries).full(), initial=0)
    reverse = np.max(cas.sum1(entries).full(), initial=0)
    if forward <= 2 * reverse:
        return {"helper_options": {"ad_weight": 0}}
    return {"helper_options": {"ad_weight": 1, "max_num_dir": 1}}


class _ViolatedParametricConstraint(RuntimeError):
    """
    A constraint between parameters or frozen variables does not hold, so the problem is infeasible.
    """


class _Report(dict):
    """
    A dictionary of results that is shown as readable text, both by `print()` and at an interactive prompt.
    """

    def __init__(self, text: str, **results):
        super().__init__(**results)
        self._text = text

    def __repr__(self) -> str:
        return self._text


def _wrap(text: str) -> str:
    """Wrap long lines, which a notebook would cut off. Indented lines are items of a list, and stay recognizable."""
    return "\n".join(
        textwrap.fill(
            line,
            width=88,
            subsequent_indent=" " * 8 if line.startswith(" ") else "",
            break_long_words=False,
            break_on_hyphens=False,
        )
        for line in text.split("\n")
    )


def _format_table(rows: list[Sequence[str]], align: str) -> list[str]:
    """
    Pads the cells of a table to columns. `align` has one character ("<" or ">") per column.
    """
    widths = [max(len(cell) for cell in column) for column in zip(*rows)]
    return [
        "  ".join(f"{cell:{a}{w}}" for cell, a, w in zip(row, align, widths)).rstrip()
        for row in rows
    ]


@functools.lru_cache(maxsize=8)
def _find_calls(source: str) -> dict[int, list[tuple[ast.Call, ast.AST | None]]]:
    """
    Finds the function calls in some source code, by line number.

    With each call, this gives the statement `name = call()`, the statement `call()`, or the keyword argument
    `name=call()` that it is the whole value of, if there is one.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):  # For example, a notebook cell with `%magic`
        return {}

    parents = {
        node.value: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.Expr, ast.keyword))
    }
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            calls.setdefault(node.lineno, []).append((node, parents.get(node)))
    return calls


def _describe_declaration(
    declaration: tuple, list_index: int | None = None
) -> tuple[str, str]:
    """
    Describe something that was declared in the user's code, in a few words.

    Parameters
    ----------
    declaration : tuple
        A (filename, lineno, code_context, ...) tuple, as in `Opti._constraint_declarations`.
    list_index : int | None
        If this is a constraint that was given in a list, `opti.subject_to([...])`: its index
        in this list.

    Returns
    -------
    tuple[str, str]
        The description and the location. The description is the name for a variable or
        parameter that is assigned to one ("wing_area"), and the expression for a constraint
        ("wing_area >= 10"); if these cannot be found, the source line. The location is, for
        example, "wing.py:12".
    """
    filename, lineno, code_context = declaration[:3]

    description = code_context
    calls = _find_calls("".join(linecache.getlines(str(filename)))).get(lineno, [])
    calls = (
        # Calls of these methods, or else (in a function that calls them on behalf of its caller) the whole statement
        [
            (call, parent)
            for call, parent in calls
            if getattr(call.func, "attr", None)
            in ("variable", "parameter", "derivative_of", "subject_to")
        ]
        or [
            (call, parent)
            for call, parent in calls
            if isinstance(parent, (ast.Assign, ast.Expr))
        ]
    )

    # If there are several calls on this line, this cannot know which one it is.
    if len(calls) == 1:
        call, parent = calls[0]
        if isinstance(parent, ast.Assign) and len(parent.targets) == 1:
            description = ast.unparse(parent.targets[0])  # `S = opti.variable(...)`
        elif isinstance(parent, ast.keyword) and parent.arg is not None:
            description = parent.arg  # `S=opti.variable(...)`, in a call
        elif getattr(call.func, "attr", None) == "subject_to" and call.args:
            constraint = call.args[0]
            if (
                isinstance(constraint, (ast.List, ast.Tuple))
                and list_index is not None
                and list_index < len(constraint.elts)
            ):
                constraint = constraint.elts[list_index]
            description = ast.unparse(constraint)
        elif isinstance(parent, ast.Expr):
            description = ast.unparse(call)

    description = " ".join(description.split())
    if len(description) > 60:
        description = description[:57] + "..."

    return description, f"{filename.name}:{lineno}"


def _warn_if_without_axis(*arrays) -> None:
    """Warn if one of these arrays has two axes: in AeroSandbox 5.0, `derivative_of()` then needs `axis=`."""
    for x in arrays:
        if isinstance(x, (cas.MX, cas.DM, cas.SX)):
            shape = x.shape if min(x.shape) > 1 else ()  # Otherwise, a vector
        else:  # (A list of variables is a vector.)
            shape = () if np.is_symbolic(x) else np.shape(x)
        if len(shape) >= 2:
            _version5.warn(
                f"An array of shape {shape}: in AeroSandbox 5.0, `opti.derivative_of()` and "
                "`opti.constrain_derivative()` of arrays with two axes need `axis=`, the axis that belongs to "
                "`with_respect_to`, such as `axis=0` for a trajectory of shape (n, 3)."
            )
            return


def _gone(name: str, instead: str) -> Callable:
    """A method of `casadi.Opti` that `Opti` of AeroSandbox 5.0 does not have, which warns and says what to use."""
    method = getattr(cas.Opti, name)

    @functools.wraps(method)
    def warn_and_call(self, *args, **kwargs):
        _version5.warn(f"`opti.{name}()` is gone in AeroSandbox 5.0: {instead}")
        return method(self, *args, **kwargs)

    return warn_and_call


def _count(n: int, noun: str, plural: str | None = None) -> str:
    return f"{n} {noun if n == 1 else plural or noun + 's'}"


def _describe_elements(
    description: str, location: str, elements: Sequence[int], size: int
) -> str:
    """
    Describe some elements of a variable or constraint, such as "`speed` (element 0 of 100, flip.py:14)".
    """
    if size == 1:
        which = ""
    elif len(elements) == size:
        which = f"all {size} elements, "
    elif len(elements) == 1:
        which = f"element {elements[0]} of {size}, "
    else:
        which = f"{len(elements)} of {size} elements, the first is {elements[0]}, "
    return f"`{description}` ({which}{location})"


class Opti(cas.Opti):
    """
    An optimization problem: its variables, its constraints, and its objective.

    For detailed usage, see the docstrings in its key methods:

    * `Opti.variable()`
    * `Opti.subject_to()`
    * `Opti.parameter()`
    * `Opti.solve()`

    Examples
    --------
    >>> opti = asb.Opti() # Initializes an optimization environment
    >>> x = opti.variable(init_guess=5) # Initializes a new variable in that environment
    >>> f = x ** 2 # Evaluates a (in this case, nonlinear) function based on a variable
    >>> opti.subject_to(x > 3) # Adds a constraint to be enforced
    >>> opti.minimize(f) # Sets the objective function as f
    >>> sol = opti.solve() # Solves the problem using CasADi and IPOPT backend
    >>> print(sol(x)) # Prints the value of x at the optimum.
    """

    def __init__(
        self,
        variable_categories_to_freeze: Sequence[str] | str | None = None,
        cache_filename: Path | str | None = None,
        load_frozen_variables_from_cache: bool = False,
        save_to_cache_on_solve: bool = False,
        ignore_violated_parametric_constraints: bool = False,
        freeze_style: Literal["parameter", "float"] = "parameter",
    ):
        """
        Initialize a new optimization environment.

        Parameters
        ----------
        variable_categories_to_freeze : Sequence[str] | str | None
            A list of variable categories (as named via the `category` argument of
            `Opti.variable()`) that should be "frozen" (i.e., fixed rather than optimized).
            You can also pass a single category as a bare string, or the special string "all"
            to freeze every category.

            Frozen variables take on the value of their `init_guess` - unless
            `load_frozen_variables_from_cache` is True, in which case their values are loaded
            from the cache file at solve time. For more information on freezing, see the
            docstring of `Opti.variable()`.
        cache_filename : Path | str | None
            A path to a JSON file used to save and load solved values of variables (by
            category). Required if you use `load_frozen_variables_from_cache` or
            `save_to_cache_on_solve`; also used by `Opti.save_solution()` and
            `Opti.get_solution_dict_from_cache()`.
        load_frozen_variables_from_cache : bool
            If True, then upon calling `Opti.solve()`, the values of all frozen variables (in
            the categories given by `variable_categories_to_freeze`) will be loaded from the
            cache file at `cache_filename`, rather than using their `init_guess`. (Variables
            manually frozen with `Opti.variable(freeze=True)` keep their `init_guess` value.)
        save_to_cache_on_solve : bool
            If True, then upon a successful `Opti.solve()`, the solved values of all
            variables will be saved to the cache file at `cache_filename` (equivalent to
            calling `Opti.save_solution()` after solving).
        ignore_violated_parametric_constraints : bool
            Determines what happens when a constraint that contains no decision variables
            (e.g., one between frozen variables only) evaluates False. If False (default), a
            RuntimeError is raised at `Opti.subject_to()`, since the problem is infeasible
            as-written, or at `Opti.solve()`, if it is the values of parameters or frozen
            variables given there that violate it. If True, such constraints are silently ignored,
            which is useful when freezing variables would otherwise make some constraints trivially
            violated.
        freeze_style : Literal["parameter", "float"]
            Determines how frozen variables are implemented under the hood. Options are:

            * "parameter" (default): frozen variables become CasADi parameters. Their values
              can then be swapped after declaration (e.g., when loading from a cache, or via
              `parameter_mapping`).

            * "float": frozen variables become literal floats (or arrays). This simplifies
              the resulting expression graphs, but their values are baked in permanently at
              declaration - so this is incompatible with `load_frozen_variables_from_cache`.
        """
        # Default arguments
        if variable_categories_to_freeze is None:
            variable_categories_to_freeze = []

        # Parent class initialization
        super().__init__()

        # Initialize class variables
        self.variable_categories_to_freeze = variable_categories_to_freeze
        self.cache_filename = cache_filename
        self.load_frozen_variables_from_cache = (
            load_frozen_variables_from_cache  # TODO load and start tracking
        )
        self.save_to_cache_on_solve = save_to_cache_on_solve
        self.ignore_violated_parametric_constraints = (
            ignore_violated_parametric_constraints
        )
        self.freeze_style = freeze_style

        # The symbols of the decision variables, by hash
        self._variable_symbols = {}

        # Constraints without decision variables. These are checked when solving.
        self._parametric_constraints = []

        # Start tracking variables and categorize them.
        self.variables_categorized = {}  # category name [str] : list of variables [list]

        # Track variable declaration locations, useful for debugging
        self._variable_declarations = (
            SortedDict()
        )  # first index in super().x : (filename, lineno, code_context, n_vars)
        self._constraint_declarations = (
            SortedDict()
        )  # first index in super().g : (filename, lineno, code_context, n_cons)
        self._variable_index_counter = 0
        self._constraint_index_counter = 0

        # One (filename, lineno, code_context, name) per parameter, in order of declaration
        self._parameter_declarations = []

        # For log-transformed variables, first index of all declared variables : scale of the logarithm
        self._log_scales = {}

        # For some constraints, first index in super().g : ...
        self._constraint_list_indices = {}  # ... index in the list that was given to `subject_to()`
        self._constraint_roles = {}  # ... what it does for a variable, such as "lower bound"
        # ... size of a change by 1, in units of that variable (or of its logarithm, if it is in `_log_bounds`)
        self._constraint_units = {}
        self._log_bounds = {}  # ... the bound itself, for bounds of log-transformed variables

        # Was the objective given to `maximize()`, rather than `minimize()`?
        self._maximize = False

        # Should the solver start from the initial values of the dual variables?
        self._warm_start_duals = False

        self._solver_call = None  # The arguments of the last call of `solver()`

        # The parameters that `parameter_mapping` of a solve set, and that have not been set since, by hash. In
        # AeroSandbox 5.0, such a value holds only for its solve, and later ones use the value set before.
        self._mapped_parameters = {}
        self._set_values = {}  # The values of parameters from `parameter()` and `set_value()`, by hash

    ### Primary Methods

    def variable(
        self,
        init_guess: Vectorizable | None = None,
        n_vars: int | None = None,
        scale: Vectorizable | None = None,
        freeze: bool = False,
        log_transform: bool = False,
        category: str = "Uncategorized",
        lower_bound: Vectorizable | None = None,
        upper_bound: Vectorizable | None = None,
        _stacklevel: int = 1,
    ) -> cas.MX | float | np.ndarray:
        """
        Initialize a new decision variable (or vector of decision variables).

        You should pass an initial guess (`init_guess`) upon defining a new variable.
        Dimensionality is inferred from this initial guess, but it can be overridden; see
        below for syntax.

        It is highly, highly recommended that you provide a scale (`scale`) for each
        variable, especially for nonconvex problems, although this is not strictly required.

        When using vector variables, individual components of this vector of variables can be
        accessed via normal indexing. Example:

        >>> opti = asb.Opti()
        >>> my_var = opti.variable(n_vars = 5)
        >>> opti.subject_to(my_var[3] >= my_var[2])  # This is a valid way of indexing
        >>> my_sum = np.sum(my_var)  # This will sum up all elements of `my_var`

        Parameters
        ----------
        init_guess : Vectorizable | None
            Initial guess for the optimal value of the variable being initialized. This is
            where in the design space the optimizer will start looking.

            This can be either a float or a NumPy ndarray; the dimension of the variable
            (i.e., scalar, vector) that is created will be automatically inferred from the
            shape of the initial guess you provide here. (Although it can also be overridden
            using the `n_vars` parameter; see below.)

            If not specified, this is 0 (or 1 if `log_transform`), or the closest value within
            `lower_bound` and `upper_bound`. A guess of your own is almost always better.

            For scalar variables, your initial guess should be a float:

            >>> opti = asb.Opti()
            >>> scalar_var = opti.variable(init_guess=5)
            >>> # Initializes a scalar variable at a value of 5.

            For vector variables, your initial guess should be either:

            * a float, in which case you must pass the length of the vector as `n_vars`,
              otherwise a scalar variable will be created:

              >>> opti = asb.Opti()
              >>> vector_var = opti.variable(init_guess=5, n_vars=10)
              >>> # Initializes a vector variable of length 10, with all 10 elements set to
              >>> # an initial guess of 5.

            * a NumPy ndarray, in which case each element will be initialized to the
              corresponding value in the given array:

              >>> opti = asb.Opti()
              >>> vector_var = opti.variable(init_guess=np.linspace(0, 5, 10))
              >>> # Initializes a vector variable of length 10, with all 10 elements
              >>> # initialized to linearly vary between 0 and 5.

            In the case where the variable is to be log-transformed (see `log_transform`),
            the initial guess should not be log-transformed as well - just supply the initial
            guess as usual. (Log-transform of the initial guess happens under the hood.) The
            initial guess must, of course, be a positive number in this case.
        n_vars : int | None
            [Optional] Used to manually override the dimensionality of the variable to
            create; if not provided, the dimensionality of the variable is inferred from the
            initial guess `init_guess`.

            The only real case where you need to use this argument would be if you are
            initializing a vector variable to a scalar value, but you don't feel like using
            `init_guess=value * np.ones(n_vars)`. For example:

            >>> opti = asb.Opti()
            >>> vector_var = opti.variable(init_guess=5, n_vars=10)
            >>> # Initializes a vector variable of length 10, with all 10 elements set to an
            >>> # initial guess of 5.
        scale : Vectorizable | None
            [Optional] Approximate scale of the variable.

            For example, if you're optimizing the design of an automobile and setting the
            tire diameter as an optimization variable, you might choose `scale=0.5`,
            corresponding to 0.5 meters.

            Properly scaling your variables can have a huge impact on solution speed (or even
            if the optimizer converges at all). Although most modern second-order optimizers
            (such as IPOPT, used here) are theoretically scale-invariant, numerical precision
            issues due to floating-point arithmetic can make solving poorly-scaled problems
            really difficult or impossible. See here for more info:
            https://web.casadi.org/blog/nlp-scaling/

            If not specified, the code will try to pick a sensible value by defaulting to the
            `init_guess`.
        freeze : bool
            [Optional] This boolean tells the optimizer to "freeze" the variable at a
            specific value. In order to determine the value to freeze the variable at, the
            optimizer will use the following logic:

            * If you initialize a new variable with the parameter `freeze=True`: the
              optimizer will freeze the variable at the value of the initial guess.

              >>> opti = Opti()
              >>> my_var = opti.variable(init_guess=5, freeze=True)
              >>> # This will freeze my_var at a value of 5.

            * If the Opti instance is associated with a cache file, and you told it to freeze
              a specific category(s) of variables that your variable is a member of, and you
              didn't manually specify to freeze the variable: the variable will be frozen
              based on the value in the cache file (and ignore the `init_guess`). Example:

              >>> opti = Opti(cache_filename="my_file.json",
              ...             variable_categories_to_freeze=["Wheel Sizing"])
              >>> # Assume, for example, that `my_file.json` was from a previous run where
              >>> # my_var=10.
              >>> my_var = opti.variable(init_guess=5, category="Wheel Sizing")
              >>> # This will freeze my_var at a value of 10 (from the cache file, not the
              >>> # init_guess)

            * If the Opti instance is associated with a cache file, and you told it to freeze
              a specific category(s) of variables that your variable is a member of, but you
              then manually specified that the variable should be frozen: the variable will
              once again be frozen at the value of `init_guess`:

              >>> opti = Opti(cache_filename="my_file.json",
              ...             variable_categories_to_freeze=["Wheel Sizing"])
              >>> # Assume, for example, that `my_file.json` was from a previous run where
              >>> # my_var=10.
              >>> my_var = opti.variable(init_guess=5, category="Wheel Sizing", freeze=True)
              >>> # This will freeze my_var at a value of 5 (`freeze` overrides category
              >>> # loading.)

            Motivation for freezing variables:

            The ability to freeze variables is exceptionally useful when designing
            engineering systems. Let's say we're designing an airplane. In the beginning of
            the design process, we're doing "clean-sheet" design - any variable is up for
            grabs for us to optimize on, because the airplane doesn't exist yet! However, the
            farther we get into the design process, the more things get "locked in" - we may
            have ordered jigs, settled on a wingspan, chosen an engine, et cetera. So, if
            something changes later (let's say that we discover that one of our assumptions
            was too optimistic halfway through the design process), we have to make up for
            that lost margin using only the variables that are still free. To do this, we
            would freeze the variables that are already decided on.

            By categorizing variables, you can also freeze entire categories of variables.
            For example, you can freeze all of the wing design variables for an airplane but
            leave all of the fuselage variables free.

            This idea of freezing variables can also be used to look at off-design
            performance - freeze a design, but change the operating conditions.
        log_transform : bool
            [Optional] Advanced use only. A flag of whether to internally-log-transform this
            variable before passing it to the optimizer. Good for known positive engineering
            quantities that become nonsensical if negative (e.g., mass). Log-transforming
            these variables can also help maintain convexity.
        category : str
            [Optional] What category of variables does this belong to? You can freeze all variables
            of a category; see `variable_categories_to_freeze` in the constructor of `Opti`.
        lower_bound : Vectorizable | None
            [Optional] If provided, defines a bounds constraint on the new variable that
            keeps the variable above a given value.
        upper_bound : Vectorizable | None
            [Optional] If provided, defines a bounds constraint on the new variable that
            keeps the variable below a given value.
        _stacklevel : int
            Optional and advanced, purely used for debugging. Allows users to correctly track
            where variables are declared in the event that they are subclassing
            `aerosandbox.Opti`. Modifies the stacklevel of the declaration tracked, which is
            then presented using `aerosandbox.Opti.variable_declaration()`.

        Returns
        -------
        cas.MX | float | np.ndarray
            The variable itself as a symbolic CasADi variable (MX type).
        """
        ### Set defaults
        has_init_guess = init_guess is not None
        if not has_init_guess:
            init_guess = 1 if log_transform else 0
        if n_vars is None:  # Infer dimensionality from init_guess if it is not provided
            n_vars = np.length(init_guess)
        if (
            scale is None and not log_transform
        ):  # Infer a scale from init_guess if it is not provided
            scale = np.mean(
                np.fabs(init_guess)
            )  # Initialize the scale to a heuristic based on the init_guess
            if (
                isinstance(scale, cas.MX) or scale == 0
            ):  # If that heuristic leads to a scale of 0, use a scale of 1 instead.
                scale = 1

            # scale = np.fabs(
            #     np.where(
            #         init_guess != 0,
            #         init_guess,
            #         1
            #     ))

        if not has_init_guess:
            import warnings

            # Start within the bounds: outside of them, the model may not even be defined.
            for bound, clip, reduce in (
                (lower_bound, np.fmax, np.max),
                (upper_bound, np.fmin, np.min),
            ):
                if bound is not None:
                    bound = self.debug.value(bound, self.initial())
                    init_guess = clip(
                        init_guess, reduce(bound) if n_vars == 1 else bound
                    )
            warnings.warn(
                f"No initial guess set for Opti.variable(). Defaulting to {init_guess}"
                f"{' (log-transformed variable)' if log_transform else ''}.",
                stacklevel=2,
            )

        length_init_guess = np.length(init_guess)

        if length_init_guess != 1 and length_init_guess != n_vars:
            raise ValueError(
                f"`init_guess` has length {length_init_guess}, but `n_vars` is {n_vars}!"
            )

        # Try to convert init_guess to a float or np.ndarray if it is an Opti parameter.
        try:
            init_guess = self.value(init_guess)
        except RuntimeError:
            if not (freeze and self.freeze_style == "float"):
                raise TypeError(
                    "The `init_guess` for a new Opti variable must not be a function of an existing Opti variable."
                )

        # Validate the inputs
        if log_transform:
            if np.any(init_guess <= 0):
                raise ValueError(
                    "If you are initializing a log-transformed variable, the initial guess(es) must all be positive."
                )
            if scale is None:
                # The solver then sees the logarithm itself, which is of order 1 whatever the units are.
                scale = init_guess
        if np.any(scale <= 0):
            raise ValueError("The 'scale' argument must be a positive number.")

        # If the variable is in a category to be frozen, fix the variable at the initial guess.
        is_manually_frozen = freeze
        if (
            category in self.variable_categories_to_freeze
            or category == self.variable_categories_to_freeze
            or self.variable_categories_to_freeze == "all"
        ):
            freeze = True

        # If the variable is to be frozen, return the initial guess. Otherwise, define the variable using CasADi symbolics.
        if freeze:
            if self.freeze_style == "parameter":
                var = self.parameter(
                    n_params=n_vars, value=init_guess, _stacklevel=_stacklevel + 1
                )
            elif self.freeze_style == "float":
                if n_vars == 1:
                    var = init_guess
                else:
                    var = init_guess * np.ones(n_vars)
            else:
                raise ValueError("Bad value of `Opti.freeze_style`!")
        else:
            symbol = super().variable(n_vars)
            self._variable_symbols[hash(symbol)] = symbol
            if not log_transform:
                var = scale * symbol
                self.set_initial(var, init_guess)
            else:
                log_scale = scale / init_guess
                self._log_scales[self._variable_index_counter] = log_scale
                log_var = log_scale * symbol
                var = np.exp(log_var)
                self.set_initial(log_var, np.log(init_guess))

            # Track where this variable was declared in code.
            filename, lineno, code_context = inspect_tools.get_caller_source_location(
                stacklevel=_stacklevel + 1,
                truncate_stacklevel=True,
            )
            self._variable_declarations[self._variable_index_counter] = (
                filename,
                lineno,
                code_context,
                n_vars,
            )
            self._variable_index_counter += n_vars

        # Track the category of the variable
        if (
            category not in self.variables_categorized
        ):  # Add a category if it does not exist
            self.variables_categorized[category] = []
        self.variables_categorized[category].append(var)
        try:
            var.is_manually_frozen = is_manually_frozen
        except AttributeError:
            pass

        # Apply bounds
        def add_bound(constraint, role: str, bound) -> None:
            first_index = self._constraint_index_counter
            n_parametric = len(self._parametric_constraints)
            self.subject_to(constraint, _stacklevel=_stacklevel + 2)
            for entry in self._parametric_constraints[n_parametric:]:
                entry["role"] = role
            if first_index in self._constraint_declarations:
                self._constraint_roles[first_index] = role
                if log_transform and not freeze:
                    self._constraint_units[first_index] = log_scale
                    self._log_bounds[first_index] = bound
                else:
                    self._constraint_units[first_index] = scale

        if not (freeze and self.ignore_violated_parametric_constraints):
            if (not log_transform) or (freeze):
                if lower_bound is not None:
                    add_bound(
                        var / scale >= lower_bound / scale, "lower bound", lower_bound
                    )
                if upper_bound is not None:
                    add_bound(
                        var / scale <= upper_bound / scale, "upper bound", upper_bound
                    )
            else:
                if lower_bound is not None:
                    if not np._is_symbolic(lower_bound, recursive=False) and np.any(
                        np.array(lower_bound) < 0
                    ):
                        raise ValueError(
                            "You can't give a negative `lower_bound` to a log-transformed variable, since a "
                            "log-transformed variable is always positive. (Taking the log of this bound would "
                            "create an invalid constraint.)\n"
                            "Either remove the `lower_bound`, or don't log-transform this variable."
                        )
                    add_bound(
                        log_var / log_scale >= np.log(lower_bound) / log_scale,
                        "lower bound",
                        lower_bound,
                    )
                if upper_bound is not None:
                    if not np._is_symbolic(upper_bound, recursive=False) and np.any(
                        np.array(upper_bound) <= 0
                    ):
                        raise ValueError(
                            "You can't give a non-positive `upper_bound` to a log-transformed variable, since a "
                            "log-transformed variable is always positive. (This constraint could never be "
                            "satisfied.)\n"
                            "Either change the `upper_bound`, or don't log-transform this variable."
                        )
                    add_bound(
                        log_var / log_scale <= np.log(upper_bound) / log_scale,
                        "upper bound",
                        upper_bound,
                    )

        return var

    def subject_to(
        self,
        constraint: Vectorizable
        | bool
        | Sequence["Vectorizable | bool"]
        | Iterator["Vectorizable | bool"],  # TODO add scale
        _stacklevel: int = 1,
    ) -> cas.MX | None | list[cas.MX | None]:
        """
        Initialize a new equality or inequality constraint(s).

        Parameters
        ----------
        constraint : Vectorizable | bool | Sequence["Vectorizable | bool"] | Iterator["Vectorizable | bool"]
            A constraint that you want to hold true at the optimum.

            Inequality example:

            >>> x = opti.variable()
            >>> opti.subject_to(x >= 5)

            Equality example; also showing that you can directly constrain functions of
            variables:

            >>> x = opti.variable()
            >>> f = np.sin(x)
            >>> opti.subject_to(f == 0.5)

            You can also pass in multiple constraints as a sequence (list, tuple, etc.) or a
            generator:

            >>> x = opti.variable()
            >>> opti.subject_to([
            >>>     x >= 5,
            >>>     x <= 10
            >>> ])
        _stacklevel : int
            Optional and advanced, purely used for debugging. Allows users to correctly track
            where constraints are declared in the event that they are subclassing
            `aerosandbox.Opti`. Modifies the stacklevel of the declaration tracked, which is
            then presented using `aerosandbox.Opti.constraint_declaration()`.

        Returns
        -------
        cas.MX | None | list[cas.MX | None]
            The dual variable associated with the new constraint. If the `constraint` input
            is a list, returns a list of dual variables.
        """
        ### Handle sequences of constraints by recursively applying each one
        if isinstance(constraint, Iterator):  # For example, a generator expression
            constraint = list(constraint)
        # Exclude str (iterable but not a constraint list) and array-like types
        # (np.ndarray, cas.MX, etc.) which represent single vectorized constraints.
        is_constraint_sequence = isinstance(constraint, Sequence) and not isinstance(
            constraint, (str, np.ndarray, cas.MX, cas.DM, cas.SX)
        )
        if is_constraint_sequence:
            # Note: use a plain for-loop rather than a list comprehension here, so that the number of
            # stack frames between this call and the recursive `subject_to` call is the same on all
            # Python versions. (PEP 709, in Python 3.12, inlined comprehensions, removing their stack frame.)
            duals = []
            for i, each_constraint in enumerate(constraint):
                first_index = self._constraint_index_counter
                n_parametric = len(self._parametric_constraints)
                duals.append(  # return the dual of each constraint
                    self.subject_to(each_constraint, _stacklevel=_stacklevel + 1)
                )
                for index in self._constraint_declarations.irange(first_index):
                    self._constraint_list_indices[index] = i
                for entry in self._parametric_constraints[n_parametric:]:
                    entry["list_index"] = i
            return duals

        # If it's a proper constraint (MX-type and non-parametric),
        # pass it into the parent class Opti formulation and be done with it.
        # (`self.advanced.is_parametric()` would copy the whole problem at each call.)
        if isinstance(constraint, cas.MX) and any(
            hash(symbol) in self._variable_symbols for symbol in cas.symvar(constraint)
        ):
            # constraint = cas.cse(constraint)
            super().subject_to(constraint)
            dual = self.dual(constraint)

            # Track where this constraint was declared in code.
            n_cons = np.length(constraint)
            filename, lineno, code_context = inspect_tools.get_caller_source_location(
                stacklevel=_stacklevel + 1,
                truncate_stacklevel=True,
            )
            self._constraint_declarations[self._constraint_index_counter] = (
                filename,
                lineno,
                code_context,
                n_cons,
            )
            self._constraint_index_counter += np.length(constraint)

            return dual
        else:  # Constraint is not valid because it is not MX type or is parametric.
            is_parametric = isinstance(constraint, cas.MX)

            # If the frozen variables are loaded from a cache, their values are unknown until then.
            constraint_satisfied = (
                is_parametric and self.load_frozen_variables_from_cache
            ) or self._is_satisfied(constraint)

            if constraint_satisfied or self.ignore_violated_parametric_constraints:
                # If the constraint(s) always evaluates True (e.g. if you enter "5 > 3"), skip it.
                # This allows you to toggle frozen variables without causing problems with setting up constraints.
                # But if it depends on parameters, their values can change until the problem is solved, so check it again.
                if is_parametric:
                    self._parametric_constraints.append(
                        {
                            "constraint": constraint,
                            "declaration": inspect_tools.get_caller_source_location(
                                stacklevel=_stacklevel + 1,
                                truncate_stacklevel=True,
                            ),
                            "list_index": None,
                            "role": None,
                        }
                    )
                return None  # dual of an always-true constraint doesn't make sense to evaluate.
            else:
                # If any of the constraint(s) are always False (e.g. if you enter "5 < 3"), raise an error.
                # This indicates that the problem is infeasible as-written, likely because the user has frozen too
                # many decision variables using the Opti.variable(freeze=True) syntax.
                raise RuntimeError(
                    """The problem is infeasible due to a constraint that always evaluates False. 
                This can happen if you've frozen too many decision variables, leading to an overconstrained problem."""
                )

    def _is_satisfied(self, constraint: Vectorizable | bool) -> bool:
        """
        Determine if a constraint without decision variables is true, for the current values of the parameters.
        """
        try:
            is_satisfied = self.value(constraint)
        except Exception as e:
            raise TypeError(
                f"""Opti.subject_to could not determine the truthiness of your constraint, and it
                    doesn't appear to be a symbolic type or a boolean type. You supplied the following constraint:
                    {constraint}"""
            ) from e

        if np.all(is_satisfied) or not isinstance(constraint, cas.MX):
            return bool(np.all(is_satisfied))

        # Determine if each element of the constraint is *almost* true. Values from a cache are a solution, where some
        # constraints are at their limits. IPOPT leaves these violated by up to 1e-4 (its default `constr_viol_tol`): its
        # stricter tolerance applies to the problem after its internal scaling.
        try:
            LHS_value = self.value(constraint.dep(0))
            RHS_value = self.value(constraint.dep(1))
        except Exception:
            raise ValueError(
                """Could not evaluate the LHS and RHS of the constraint - are you sure you passed in a comparative expression?"""
            )
        is_almost_satisfied = np.isclose(
            LHS_value,
            RHS_value,
            atol=1e-4 if self.load_frozen_variables_from_cache else 1e-8,
        )
        return bool(np.all(np.logical_or(is_satisfied, is_almost_satisfied)))

    def _check_parametric_constraints(self) -> None:
        """
        Raise an error if any constraint without decision variables is violated.
        """
        if self.ignore_violated_parametric_constraints:
            return

        violated = []
        for entry in self._parametric_constraints:
            if not self._is_satisfied(entry["constraint"]):
                description, location = _describe_declaration(
                    entry["declaration"], entry["list_index"]
                )
                if entry["role"] is not None:  # Then, this describes a variable.
                    description += f" ({entry['role']})"
                violated.append(f"    `{description}` ({location})")

        if violated:
            raise _ViolatedParametricConstraint(
                "The problem is infeasible: these constraints contain no variables that the solver can change, and "
                "they do not hold for the current values of the parameters and frozen variables:\n"
                + "\n".join(violated)
                + "\nChange these values, or free some of the frozen variables. To solve anyway, use "
                "`Opti(ignore_violated_parametric_constraints=True)`."
            )

    def minimize(
        self,
        f: Scalar,
    ) -> None:
        """
        Set the objective function that the optimizer will attempt to minimize upon `Opti.solve()`.

        Parameters
        ----------
        f : Scalar
            The objective: a scalar expression, typically a function of the optimization
            variables.

            For best solver performance, scale the objective so that it is of order ~1 at the
            optimum (analogous to the guidance for the `scale` argument of `Opti.variable()`).

        Returns
        -------
        None
            Sets the objective in-place.
        """
        # f = cas.cse(f)
        super().minimize(f)
        self._maximize = False

    def maximize(
        self,
        f: Scalar,
    ) -> None:
        """
        Set the objective function that the optimizer will attempt to maximize upon `Opti.solve()`.

        This is syntactic sugar for `opti.minimize(-f)`; see `Opti.minimize()` for details.

        Parameters
        ----------
        f : Scalar
            The objective: a scalar expression, typically a function of the optimization
            variables.

        Returns
        -------
        None
            Sets the objective in-place.
        """
        # f = cas.cse(f)
        super().minimize(-1 * f)
        self._maximize = True

    def parameter(
        self,
        value: float | int | np.ndarray = 0.0,
        n_params: int | None = None,
        name: str | None = None,
        _stacklevel: int = 1,
    ) -> cas.MX:
        """
        Initialize a new parameter (or vector of parameters).

        You must pass a value (`value`) upon defining a new parameter. Dimensionality is
        inferred from this value, but it can be overridden; see below for syntax.

        Parameters
        ----------
        value : float | int | np.ndarray
            Value to set the new parameter to.

            This can either be a float or a NumPy ndarray; the dimension of the parameter
            (i.e., scalar, vector) that is created will be automatically inferred from the
            shape of the value you provide here. (Although it can be overridden using the
            `n_params` parameter; see below.)

            For scalar parameters, your value should be a float:

            >>> opti = asb.Opti()
            >>> scalar_param = opti.parameter(value=5)
            >>> # Initializes a scalar parameter and sets its value to 5.

            For vector parameters, your value should be either:

            * a float, in which case you must pass the length of the vector as `n_params`,
              otherwise a scalar parameter will be created:

              >>> opti = asb.Opti()
              >>> vector_param = opti.parameter(value=5, n_params=10)
              >>> # Initializes a vector parameter of length 10, with all 10 elements set to
              >>> # a value of 5.

            * a NumPy ndarray, in which case each element will be set to the corresponding
              value in the given array:

              >>> opti = asb.Opti()
              >>> vector_param = opti.parameter(value=np.linspace(0, 5, 10))
              >>> # Initializes a vector parameter of length 10, with all 10 elements set to
              >>> # a value varying from 0 to 5.
        n_params : int | None
            [Optional] Used to manually override the dimensionality of the parameter to
            create; if not provided, the dimensionality of the parameter is inferred from
            `value`.

            The only real case where you need to use this argument would be if you are
            initializing a vector parameter to a scalar value, but you don't feel like using
            `value=my_value * np.ones(n_vars)`. For example:

            >>> opti = asb.Opti()
            >>> vector_param = opti.parameter(value=5, n_params=10)
            >>> # Initializes a vector parameter of length 10, with all 10 elements set to a
            >>> # value of 5.
        name : str | None
            [Optional] A name for the parameter, such as "Landing speed [m/s]", which
            `OptiSol.sensitivity_report()` then shows. By default, this is the name of the
            Python variable that you assign the parameter to.
        _stacklevel : int
            Optional and advanced, purely used for debugging. Allows users to correctly track
            where parameters are declared in the event that they are subclassing
            `aerosandbox.Opti`.

        Returns
        -------
        cas.MX
            The parameter itself as a symbolic CasADi variable (MX type).
        """
        # Infer dimensionality from value if it is not provided
        if n_params is None:
            n_params = np.length(value)

        # Create the parameter
        param = super().parameter(n_params)

        # Set the value of the parameter
        self.set_value(param, value)

        # Track where this parameter was declared in code.
        self._parameter_declarations.append(
            (
                *inspect_tools.get_caller_source_location(
                    stacklevel=_stacklevel + 1,
                    truncate_stacklevel=True,
                ),
                name,
            )
        )

        return param

    def set_value(self, *args) -> None:
        """Set the value of a parameter, as `casadi.Opti.set_value()` does. It holds for later solves."""
        if len(args) != 2:
            return super().set_value(*args)
        expression, value = args
        # Also keep the value of each whole parameter, as AeroSandbox 5.0 has it: without values from `parameter_mapping`
        for p in cas.symvar(expression):
            if hash(p) in self._set_values:
                now = super().value(p)
                super().set_value(p, self._set_values[hash(p)])
                super().set_value(expression, value)
                self._set_values[hash(p)] = super().value(p)
                super().set_value(p, now)
        super().set_value(expression, value)
        for p in cas.symvar(expression):
            self._set_values.setdefault(hash(p), super().value(p))

    def solve(
        self,
        parameter_mapping: dict[cas.MX, float] | None = None,
        max_iter: int = 1000,
        max_runtime: float = 1e20,
        callback: Callable[[int], Any] | None = None,
        verbose: bool = True,
        jit: bool = False,  # TODO document, add unit tests for jit
        detect_simple_bounds: bool = False,  # TODO document
        expand: bool = False,  # TODO document
        options: dict | None = None,  # TODO document
        behavior_on_failure: Literal["raise", "return_last"] = "raise",
        tolerance: float = 1e-8,
        exact_hessian: bool = True,
    ) -> "OptiSol":
        """
        Solve the optimization problem using CasADi with IPOPT backend.

        Parameters
        ----------
        parameter_mapping : dict[cas.MX, float] | None
            [Optional] Allows you to specify values for parameters. Dictionary where the key
            is the parameter and the value is the value to be set to. (For a vector parameter,
            this is an array, or a scalar for all elements.) A parameter keeps its value, also in
            later solves, until you set it again. In AeroSandbox 5.0, the value holds only for this
            solve, so a later solve that still uses it warns: use `Opti.set_value()` to keep it.

            Example:

            >>> opti = asb.Opti()
            >>> x = opti.variable(init_guess=10)
            >>> p = opti.parameter()
            >>> opti.minimize(x ** 2)
            >>> opti.subject_to(x >= p)
            >>> sol = opti.solve(
            >>>     {
            >>>         p: 5 # Sets the value of parameter p to 5, then solves.
            >>>     }
            >>> )
        max_iter : int
            [Optional] The maximum number of iterations allowed before giving up.
        max_runtime : float
            [Optional] Gives the maximum allowable runtime before giving up, in seconds. The solver
            looks at the clock after each iteration. (Before AeroSandbox 4.4, only processor time
            counted.)
        callback : Callable[[int], Any] | None
            [Optional] A function to be called at each iteration of the optimization
            algorithm. Useful for printing progress or displaying intermediate results.

            The callback function `func` should have the syntax `func(iteration_number)`,
            where `iteration_number` is an integer corresponding to the current iteration
            number. In order to access intermediate quantities of optimization variables
            (e.g., for plotting), use the `Opti.debug.value(x)` syntax for each variable `x`.
        verbose : bool
            Controls the verbosity of the solver. If True, IPOPT will print its progress to
            the console, and CasADi warns if a value of the model is invalid (NaN or infinite).
        jit : bool
            Experimental. If True, the optimization problem will be compiled to C++ and then
            JIT-compiled using the CasADi JIT compiler. This can lead to significant
            speedups, but may also lead to unexpected behavior, and may not work on all
            platforms. This has no effect if the problem contains NeuralFoil, which runs in fast
            NumPy code that cannot be compiled to C++. (For the same reason, such a problem fails
            with a compiler error if you pass `options={"jit": True}` instead.)
        detect_simple_bounds : bool
            Passed through to the CasADi solver interface as the `detect_simple_bounds`
            option.
        expand : bool
            Passed through to the CasADi solver interface as the `expand` option.
        options : dict | None
            [Optional] A dictionary of options to pass to IPOPT. See the IPOPT documentation
            for a list of available options.

            `{"ipopt.mu_strategy": "monotone"}` is worth a try if a solve fails, or if you optimize
            the shape of an airfoil.
        behavior_on_failure : Literal["raise", "return_last"]
            [Optional] What should we do if the optimization fails? Options are:

            * "raise": Raise an exception. This is the default behavior.

            * "return_last": Returns the solution from the last iteration, and raises a
              warning.

              NOTE: The returned solution may not be feasible! (It also may not be optimal.)
        tolerance : float
            [Optional] The relative tolerance of the solver: IPOPT's `tol`, which applies to the
            largest error of the optimality conditions of the scaled problem. Smaller values take
            more iterations. (As in AeroSandbox 5.0, which takes it in place of
            `options={"ipopt.tol": ...}`.)
        exact_hessian : bool
            [Optional] If False, the solver approximates the second derivatives from the change of
            the first ones (limited-memory BFGS). This usually takes more iterations, but each is
            faster: worth it if second derivatives are slow, such as those of a black box with
            finite differences, or not needed, as for solving equations. (As in AeroSandbox 5.0,
            which takes it in place of `options={"ipopt.hessian_approximation": "limited-memory"}`.)

        Returns
        -------
        OptiSol
            An `OptiSol` object that contains the solved optimization problem. To extract
            values, use `my_optisol(variable)`.

            Example:

            >>> sol = opti.solve({p: 5})
            >>> x_opt = sol(x) # Get the value of variable x at the optimum.
        """
        if parameter_mapping is None:
            parameter_mapping = {}

        mapped_by_user = parameter_mapping

        ### If you're loading frozen variables from cache, do it here:
        if self.load_frozen_variables_from_cache:
            solution_dict = self.get_solution_dict_from_cache()

            # Normalize `variable_categories_to_freeze` to a list of category names. (A bare string is
            # allowed - `Opti.variable()` handles that case too - and "all" means every category.)
            if isinstance(self.variable_categories_to_freeze, str):
                if self.variable_categories_to_freeze == "all":
                    categories_to_freeze = list(self.variables_categorized.keys())
                else:
                    categories_to_freeze = [self.variable_categories_to_freeze]
            else:
                categories_to_freeze = self.variable_categories_to_freeze

            for category in categories_to_freeze:
                if category not in self.variables_categorized:
                    continue  # There is nothing to freeze.
                if category not in solution_dict:
                    raise RuntimeError(
                        f'Cannot load frozen variables from the cache "{self.cache_filename}", since it has no '
                        f'variables of the category "{category}". It has: {list(solution_dict)}.\n'
                        f"Re-run the original optimization study to regenerate the cached solution."
                    )

                category_variables = self.variables_categorized[category]
                category_values = solution_dict[category]

                if len(category_variables) != len(category_values):
                    raise RuntimeError(
                        """Problem with loading cached solution: it looks like new variables have been
                    defined since the cached solution was saved (or variables were defined in a different order). 
                    Because of this, the cache cannot be loaded. 
                    Re-run the original optimization study to regenerate the cached solution."""
                    )

                for var, val in zip(category_variables, category_values):
                    if not np._is_symbolic(var, recursive=False):
                        # This happens when `freeze_style="float"`: frozen variables are stored as
                        # literal floats/arrays, whose values are baked in at declaration and cannot
                        # be overridden here. (Previously, this crashed with an opaque AttributeError.)
                        raise RuntimeError(
                            f'Cannot load frozen variables from the cache, since `freeze_style="float"` was used: '
                            f'variables in category "{category}" were frozen as literal constants at declaration, '
                            f"so their values can no longer be replaced with cached ones.\n"
                            f'Use `freeze_style="parameter"` (the default) if you want to load frozen variables '
                            f"from a cache file."
                        )
                    if not var.is_manually_frozen:
                        parameter_mapping = {**parameter_mapping, var: val}

        ### Map any parameters to needed values
        for k, v in parameter_mapping.items():
            if not np._is_symbolic(k, recursive=False):
                raise TypeError(
                    f"All keys in `parameter_mapping` must be CasADi parameters; you gave an object of type '{type(k).__name__}'.\n"
                    f"In general, make sure all keys are the result of calling `opti.parameter()`."
                )

            size_k = np.prod(k.shape)
            size_v = np.prod(v.shape) if hasattr(v, "shape") else np.length(v)
            # As in `Opti.parameter()`, a scalar sets all elements. (But a cached value should have the same length.)
            is_scalar = size_v == 1 and not self.load_frozen_variables_from_cache
            if size_k != size_v and not is_scalar:
                message = (
                    f"Problem with a parameter mapping: a parameter has {size_k} element(s), "
                    f"but the value given for it has {size_v} element(s)."
                )
                if self.load_frozen_variables_from_cache:
                    message += (
                        "\nSince frozen variables are being loaded from a cache, it looks like the length of a "
                        "vectorized variable has changed since the cached solution was saved (or variables were "
                        "defined in a different order). Because of this, the cache cannot be loaded. "
                        "Re-run the original optimization study to regenerate the cached solution."
                    )
                raise RuntimeError(message)

            # Not `self.set_value()`, which in AeroSandbox 5.0 holds also for later solves
            super().set_value(k, v)

        self._warn_if_mapped_values_are_used("This solve", parameter_mapping)
        self._mapped_parameters.update(
            {hash(p): p for k in mapped_by_user for p in cas.symvar(k)}
        )

        self._check_parametric_constraints()

        ### Set solver settings.
        from aerosandbox.geometry.airfoil import _neuralfoil_block

        if options is None:
            options = {}

        default_options = {
            "ipopt.sb": "yes",  # Hide the IPOPT banner.
            "ipopt.max_iter": max_iter,
            "ipopt.max_wall_time": max_runtime,
            "ipopt.tol": tolerance,
            "ipopt.mu_strategy": "adaptive",
            "ipopt.fast_step_computation": "yes",
            # Scale each matrix anew. By default, MUMPS keeps the scaling of the first one.
            "ipopt.mumps_permuting_scaling": 0,
            "specific_options": {"nlp_jac_g": _get_jacobian_options(self.g, self.x)},
            "detect_simple_bounds": detect_simple_bounds,
            "expand": expand,
            # Warnings about invalid numbers, such as at a step too far, from which IPOPT recovers.
            "show_eval_warnings": verbose,
        }
        if not exact_hessian:
            default_options["ipopt.hessian_approximation"] = "limited-memory"
        if self._warm_start_duals:  # Otherwise, IPOPT ignores their initial values.
            default_options["ipopt.warm_start_init_point"] = "yes"

        if jit and not _neuralfoil_block.is_in_graph(cas.veccat(self.f, self.g)):
            default_options["jit"] = True
            # options["compiler"] = "shell"  # Recommended by CasADi devs, but doesn't work on my machine
            default_options["jit_options"] = {
                "flags": ["-O3"],
                # "verbose": True
            }

        if verbose:
            default_options["ipopt.print_level"] = 5  # Verbose, per-iteration printing.
        else:
            default_options["print_time"] = False  # No time printing
            default_options["ipopt.print_level"] = 0  # No printing from IPOPT

        self._set_solver(
            "ipopt",
            {
                **default_options,
                **options,
            },
        )

        # Set the callback
        if callback is not None:
            super().callback(callback)

        # Do the actual solve
        if behavior_on_failure not in ("raise", "return_last"):
            raise ValueError(
                f"Invalid value of `behavior_on_failure`: got {behavior_on_failure!r}, "
                f'but it must be one of "raise" or "return_last".'
            )
        try:
            sol = OptiSol(opti=self, cas_optisol=super().solve())
        except RuntimeError as e:
            if not self.debug.solved():
                raise  # The solver did not even start, since the problem is invalid.

            advice = (
                "To look for mistakes in the model, run `print(opti.check())`. To find out which constraints "
                "conflict, run `print(opti.explain_infeasibility())`."
            )
            if behavior_on_failure == "raise":
                e.add_note(advice)
                raise

            import warnings

            warnings.warn(f"Optimization failed. Returning last solution. {advice}")
            sol = OptiSol(opti=self, cas_optisol=self.debug)
        finally:
            _neuralfoil_block.newest_runs.results.clear()  # To free their memory
            _neuralfoil_block.newest_runs.tensors.clear()
            if callback is not None:
                super().callback()  # Otherwise, later solves would call it, too.

        if self.save_to_cache_on_solve and sol.stats()["success"]:
            self.save_solution()

        return sol

    @contextlib.contextmanager
    def _parameters_set_to(self, parameter_mapping: dict | None) -> Iterator[None]:
        """Set parameters to these values only within this context, as `parameter_mapping` does in AeroSandbox 5.0."""
        parameter_mapping = parameter_mapping or {}
        value = super().value  # Not in the comprehension, which is a function of its own before Python 3.12
        values = {k: value(k) for k in parameter_mapping}
        try:
            for k, v in parameter_mapping.items():
                super().set_value(k, v)
            yield
        finally:
            for k, v in values.items():
                super().set_value(k, v)

    def _warn_if_mapped_values_are_used(
        self, user: str, parameter_mapping: dict | None = None
    ) -> None:
        """
        Warn if `user` (such as "This solve") uses a value that `parameter_mapping` of an earlier solve gave to a
        parameter, rather than the value it has in AeroSandbox 5.0: its set value, with only the elements from its
        own `parameter_mapping` (already applied).
        """
        names = []
        for key, p in self._mapped_parameters.items():
            now = super().value(p)
            super().set_value(p, self._set_values[key])
            for k, v in (parameter_mapping or {}).items():
                if key in map(hash, cas.symvar(k)):
                    super().set_value(k, v)
            in_version_5 = super().value(p)
            super().set_value(p, now)
            if np.array_equal(now, in_version_5):
                continue
            declaration = self._parameter_declarations[self.debug.get_meta(p).i]
            description, location = _describe_declaration(declaration)
            names.append(
                f"`{description}` ({location})"
                if description
                else f"the parameter of {location}"
            )
        if names:
            _version5.warn(
                f"{user} uses the value that `parameter_mapping` of an earlier solve gave to {', '.join(names)}. In "
                "AeroSandbox 5.0, a value in `parameter_mapping` holds only for its own solve: to keep it, use "
                "`opti.set_value()`."
            )

    def solver(self, name: str, options: dict | None = None, *args) -> None:
        """
        Set the solver, as `casadi.Opti.solver()` does. This has no effect, since `Opti.solve()` sets it again, and
        is gone in AeroSandbox 5.0: give the options to `Opti.solve(options=...)`.
        """
        _version5.warn(
            "`opti.solver()` is gone in AeroSandbox 5.0. It has no effect, since `opti.solve()` sets the solver "
            "again: give the options to `opti.solve(options=...)`."
        )
        self._set_solver(name, options, *args)

    def _set_solver(self, name: str, options: dict | None = None, *args) -> None:
        """
        Set the solver, as `casadi.Opti.solver()` does.

        If nothing changed since the last call, the solver is kept: a new one would differentiate the whole
        problem again.
        """
        call = (name, dict(options or {}), args)
        if call != self._solver_call:
            super().solver(name, options or {}, *args)
            self._solver_call = call

    def solve_sweep(
        self,
        parameter_mapping: dict[cas.MX, np.ndarray],
        update_initial_guesses_between_solves: bool = False,
        verbose: bool = True,
        solve_kwargs: dict | None = None,
        return_callable: bool = False,
        garbage_collect_between_runs: bool = False,
    ) -> np.ndarray | Callable[[cas.MX], np.ndarray]:
        """
        Solve the optimization problem repeatedly over a sweep of parameter values.

        The problem is solved once for each combination of parameter values given, and the
        resulting solutions are returned. Useful for parameter sweeps (e.g., a drag polar
        over a range of lift coefficients).

        Parameters
        ----------
        parameter_mapping : dict[cas.MX, np.ndarray]
            A dictionary where each key is a parameter (created via `Opti.parameter()`) and
            each value is an array of values to sweep that parameter over. If multiple
            parameters are given, the value arrays are broadcast against each other (using
            NumPy broadcasting rules), and one solve is performed for each element of the
            broadcasted result. Afterwards, each parameter keeps the last value of the sweep, also
            in a later `Opti.solve()`, until you set it again. (In AeroSandbox 5.0, it does not, so a
            later solve that still uses it warns.)
        update_initial_guesses_between_solves : bool
            If True, each successful solve is used to warm-start the next one (via
            `Opti.set_initial_from_sol()`). Useful for continuation of a sweep along a
            parameter.
        verbose : bool
            If True, prints a progress line for each run, along with its parameter values
            and whether it succeeded or failed.
        solve_kwargs : dict | None
            A dictionary of keyword arguments to pass through to each underlying
            `Opti.solve()` call. (Defaults to `dict(verbose=False, max_iter=200)`; any
            options you provide are merged on top of these.)
        return_callable : bool
            Changes the return type of this method; see below.
        garbage_collect_between_runs : bool
            If True, runs a garbage-collection pass (`gc.collect()`) before each solve,
            which can mitigate memory buildup during large sweeps.

        Returns
        -------
        np.ndarray | Callable[[cas.MX], np.ndarray]
            If `return_callable` is False (default): a NumPy object-array of `OptiSol`
            objects, with the same shape as the broadcasted parameter value arrays. Runs
            where the solver failed contain None instead of an `OptiSol`.

            If `return_callable` is True: a function which, given any expression `x` (e.g.,
            a variable or a function of variables), returns an array of that expression's
            value in each solution (i.e., elementwise `sol.value(x)`), with NaN entries for
            runs where the solver failed. If `x` is a vector, its elements are along the last
            axis of this array. If `x` is another object, such as an `Airplane`, this is an
            array of solved objects.
        """
        # Handle defaults
        if solve_kwargs is None:
            solve_kwargs = {}
        solve_kwargs = {
            **dict(
                verbose=False,
                max_iter=200,
            ),
            **solve_kwargs,
        }

        # Split parameter_mappings up so that it can be passed into run()
        keys: tuple[cas.MX] = tuple(parameter_mapping.keys())
        values: tuple[np.ndarray] = np.broadcast_arrays(*parameter_mapping.values())

        # Display an output
        if verbose:
            print("Running optimization sweep in serial...")

        n_runs = values[0].size
        run_number = 1

        def run(*args: tuple[float]) -> "OptiSol | None":
            # Collect garbage before each run, to avoid memory issues.
            if garbage_collect_between_runs:
                import gc

                gc.collect()

            # Reconstruct parameter mapping on a run-by-run basis by zipping together keys and this run's values.
            parameter_mappings_for_this_run: dict[cas.MX, float] = {
                k: v for k, v in zip(keys, args)
            }

            # Pull in run_number so that we can increment this counter
            nonlocal run_number

            # Display as needed
            if verbose:
                print(
                    "|".join(
                        [f"Run {run_number}/{n_runs}".ljust(12)]
                        + [f"{v:10.5g}" for v in args]
                        + [""]
                    ),
                    end="",  # Leave the newline off, since we'll complete the line later with a success or fail print.
                )

            run_number += 1

            import time

            start_time = time.time()

            try:
                sol = self.solve(
                    parameter_mapping=parameter_mappings_for_this_run, **solve_kwargs
                )

                if update_initial_guesses_between_solves:
                    self.set_initial_from_sol(sol)

                if verbose:
                    stats = sol.stats()
                    print(
                        f" Solved in {stats['iter_count']} iterations, {time.time() - start_time:.2f} sec."
                    )

                return sol

            except _ViolatedParametricConstraint:
                if verbose:
                    print(" Infeasible for these parameter values.")

                return None

            except RuntimeError:
                if not self.debug.solved():
                    raise  # This is a mistake in the problem, and not a solve that failed.
                if verbose:
                    stats = self.debug.stats()
                    print(
                        f" Failed in {stats['iter_count']} iterations, {time.time() - start_time:.2f} sec."
                    )

                return None

        # (Not with `np.vectorize()`, which shows a warning if CasADi divides by zero during a solve.)
        sols = np.empty(values[0].shape, dtype=object)
        for index in np.ndindex(sols.shape):
            sols[index] = run(*[v[index] for v in values])

        if return_callable:

            def get_vals(x: cas.MX) -> np.ndarray:
                values = [None if sol is None else sol.value(x) for sol in sols.flat]

                if not isinstance(x, (int, float, np.ndarray, cas.MX, cas.DM)):
                    # Another type of object, such as an airplane
                    result = np.full(sols.shape, np.nan, dtype=object)
                    for index, value in zip(np.ndindex(sols.shape), values):
                        if value is not None:
                            result[index] = value
                    return result

                solved = [value for value in values if value is not None]
                shape = np.shape(
                    solved[0] if solved else self.debug.value(x, self.initial())
                )
                return np.array(
                    [np.full(shape, np.nan) if v is None else v for v in values],
                    dtype=float,
                ).reshape(sols.shape + shape)

            return get_vals

        else:
            return sols

    def solve_multistart(
        self,
        n_starts: int = 20,
        spread: float = 0.5,
        seed: int = 0,
        verbose: bool = True,
        solve_kwargs: dict | None = None,
    ) -> list["OptiSol"]:
        """
        Solve the optimization problem from several initial guesses, and return the distinct local optima.

        IPOPT is a local optimizer: if a problem has several local optima, which one it finds
        depends on the initial guess. If this method finds only one optimum, that is a good
        sign, but not a proof that there is no better one.

        Parameters
        ----------
        n_starts : int
            The number of solves. The first one starts from your initial guesses.
        spread : float
            How far to move the initial guesses: each variable is shifted by a random amount of
            up to this many times its `scale` in either direction, which by default is the size
            of its initial guess. For example, 0.5 makes a guess of 10 vary from 5 to 15.
            Log-transformed variables are multiplied by a factor of up to exp(spread) instead.
            All elements of a vector variable are shifted together, so that the initial guess
            of a trajectory stays smooth.
        seed : int
            The seed of the random numbers (which are a Latin hypercube). With the same seed,
            you get the same initial guesses.
        verbose : bool
            If True, prints a summary of the optima found.
        solve_kwargs : dict | None
            A dictionary of keyword arguments to pass through to each underlying
            `Opti.solve()` call. (Defaults to `dict(verbose=False, max_iter=200)`; any
            options you provide are merged on top of these.)

        Returns
        -------
        list[OptiSol]
            The distinct local optima, with the best one first. Solves that fail are left out;
            if all of them fail, this raises a RuntimeError. Two solutions count as the same
            optimum if all variables agree within 0.1% of their `scale` or of their value (or for
            log-transformed variables, within 0.001 or 0.1% of their logarithm). If the objectives
            also agree within 0.1%, log-transformed variables only need to agree within 0.1% of
            their initial guess, since at an optimum at zero, the logarithm can stop anywhere.

            Afterwards, the initial guesses are as they were before. The solutions are not
            saved to the cache file.

        Examples
        --------
        >>> opti = asb.Opti()
        >>> x = opti.variable(init_guess=1)
        >>> opti.minimize((x ** 2 - 4) ** 2 + x)
        >>> sols = opti.solve_multistart(spread=3)
        >>> sols[0](x)  # -2.03, the best optimum
        >>> sols[1](x)  # 1.97, another local optimum
        """
        from scipy.stats import qmc

        solve_kwargs = {"verbose": False, "max_iter": 200, **(solve_kwargs or {})}

        ### Find the size of each element of `opti.x`: its value for one `scale`, or for one unit of the logarithm.
        problem = super().advanced.baked_copy()
        symbols = problem.active_symvar(cas.OPTI_VAR)
        sizes, is_log = [], []
        for symbol in symbols:
            first_index = self._variable_declarations.keys()[problem.get_meta(symbol).i]
            is_log += [first_index in self._log_scales] * symbol.numel()
            sizes.append(
                1 / self._log_scales.get(first_index, 1) * np.ones(symbol.numel())
            )
        sizes = np.concatenate(sizes)
        is_log = np.array(is_log)
        variable_of_element = np.repeat(
            np.arange(len(symbols)), [symbol.numel() for symbol in symbols]
        )
        samples = 2 * qmc.LatinHypercube(d=len(symbols), seed=seed).random(n_starts) - 1
        samples[0, :] = 0
        shifts = spread * samples[:, variable_of_element] * sizes

        ### Solve
        x = cas.densify(self.x)
        initial_x = np.atleast_1d(self.debug.value(x, self.initial()))
        save_to_cache_on_solve = self.save_to_cache_on_solve
        warm_start_duals = self._warm_start_duals
        self.save_to_cache_on_solve = False
        self._warm_start_duals = False

        sols = []
        error = None
        try:
            for shift in shifts:
                self.set_initial(self.x, initial_x + shift)
                try:
                    sol = self.solve(**solve_kwargs)
                except _ViolatedParametricConstraint:
                    raise  # This does not depend on the initial guess.
                except RuntimeError as e:
                    error = e
                    continue
                if sol.stats()["success"]:
                    sols.append(sol)
        finally:
            self.set_initial(self.x, initial_x)
            self.save_to_cache_on_solve = save_to_cache_on_solve
            self._warm_start_duals = warm_start_duals

        if len(sols) == 0:
            raise RuntimeError(
                f"The solve failed from each of the {n_starts} initial guesses."
            ) from error

        ### Merge the solutions that agree, starting with the best one.
        sols.sort(key=lambda sol: sol._sol.value(self.f))
        optima = []  # Elements are [solution, value of x, number of starts that lead here, ratios]
        for sol in sols:
            x_value = np.atleast_1d(sol._sol.value(x)) / sizes
            # Log-transformed variables, relative to their initial guesses
            ratios = np.exp(np.where(is_log, x_value - initial_x / sizes, 0))
            for optimum in optima:
                is_as_good = np.isclose(
                    sol._objective,
                    optimum[0]._objective,
                    rtol=1e-3,
                    atol=1e-7,  # About what IPOPT's tolerance leaves
                )
                if np.all(
                    np.isclose(x_value, optimum[1], rtol=1e-3, atol=1e-3)
                    | (
                        is_as_good
                        & is_log
                        & np.isclose(ratios, optimum[3], rtol=0, atol=1e-3)
                    )
                ):
                    optimum[2] += 1
                    break
            else:
                optima.append([sol, x_value, 1, ratios])

        if verbose:
            print(
                f"{len(sols)} of {n_starts} solves converged, to {_count(len(optima), 'local optimum', 'local optima')}:"
            )
            for sol, _, n, _ in optima:
                print(f"  Objective: {sol._objective:.6g} ({_count(n, 'start')})")

        return [sol for sol, *_ in optima]

    ### Debugging Methods
    def _describe_variables(self, indices: Sequence[int]) -> list[str]:
        """
        Describe the variables that some elements of `opti.x` belong to, in a few words each.
        """
        # `opti.x` holds only the variables that the problem depends on, so its indices are not those of
        # `_variable_declarations`.
        problem = super().advanced.baked_copy()
        symbols = problem.active_symvar(cas.OPTI_VAR)
        declarations = self._variable_declarations.values()
        ends = np.cumsum(np.array([symbol.numel() for symbol in symbols]))

        elements = {}  # index of the variable : its elements
        for index in np.unique(indices):
            i = int(np.searchsorted(ends, index, side="right"))
            start = ends[i] - symbols[i].numel()
            elements.setdefault(i, []).append(int(index - start))

        return [
            _describe_elements(
                *_describe_declaration(declarations[problem.get_meta(symbols[i]).i]),
                elements[i],
                symbols[i].numel(),
            )
            for i in elements
        ]

    def _describe_constraints(self, indices: Sequence[int]) -> list[str]:
        """
        Describe the constraints that some elements of `opti.g` belong to, in a few words each.
        """
        starts = np.array(list(self._constraint_declarations.keys()), dtype=int)

        elements = {}  # index of the first element of the constraint : its elements
        for index in np.unique(indices):
            start = int(starts[np.searchsorted(starts, index, side="right") - 1])
            elements.setdefault(start, []).append(int(index - start))

        return [
            _describe_elements(
                *self._describe_constraint(start),
                elements[start],
                self._constraint_declarations[start][3],
            )
            for start in elements
        ]

    def _describe_constraint(self, first_index: int) -> tuple[str, str]:
        """
        Describe a constraint in a few words, and give its location; see `_describe_declaration()`.
        """
        description, location = _describe_declaration(
            self._constraint_declarations[first_index],
            self._constraint_list_indices.get(first_index),
        )
        if first_index in self._constraint_roles:  # Then, this describes a variable.
            description += f" ({self._constraint_roles[first_index]})"
        return description, location

    def _get_constraint_limits(
        self, problem: cas.OptiAdvanced, value: Callable[[cas.MX], Any]
    ) -> np.ndarray:
        """
        Get the size of the limit of each element of `opti.g`, so that changes of it can be given in percent.

        For `x <= 10`, this is 10. For constraints with expressions on both sides, this is the
        size of the larger one. If the limit is zero (or if there is none, i.e., it is
        infinite), then no change of it can be given in percent, so this is NaN.

        Here, `problem` is a version of this problem in which it is "baked" (a CasADi term), and `value` is a
        function that evaluates expressions.
        """
        limits = []
        for constraint, (start, declaration) in zip(
            problem.constraints(), self._constraint_declarations.items()
        ):
            meta = problem.get_meta_con(constraint)
            if (
                start in self._log_bounds
            ):  # Then, a change of 1% is a shift of the logarithm by 0.01.
                limit = 1 / self._constraint_units[start]
            elif meta.type in (cas.OPTI_EQUALITY, cas.OPTI_INEQUALITY):
                # One side has only parameters. CasADi keeps this as the bound(s) of the constraint.
                bounds = [
                    np.abs(value(cas.densify(bound))) for bound in (meta.lb, meta.ub)
                ]
                limit = np.where(np.isfinite(bounds[0]), *bounds)
            elif meta.type == cas.OPTI_DOUBLE_INEQUALITY:
                limit = np.abs(value(cas.densify(meta.canon)))
            else:
                sides = [
                    np.abs(value(cas.densify(meta.original.dep(i)))) for i in (0, 1)
                ]
                limit = np.maximum(*sides)
            limits.append(limit * np.ones(declaration[3]))
        limits = np.concatenate(limits) if limits else np.zeros(0)
        return np.where((limits == 0) | np.isinf(limits), np.nan, limits)

    def explain_infeasibility(
        self, parameter_mapping: dict[cas.MX, float] | None = None
    ) -> _Report:
        """
        Find out which constraints conflict with each other, and a small change that would resolve it.

        Use this when `Opti.solve()` finds that a problem is infeasible.
        (`OptiSol.show_infeasibilities()` shows only which constraints were violated where the
        solver stopped, and these are often not the ones to blame.)

        This solves another optimization problem: it changes the limits of the inequality
        constraints so that all constraints can hold, and minimizes the sum of these changes.
        For a vector constraint, the limits of all elements change together. If the equality
        constraints alone conflict, it tries again with changes of these, too.

        Which constraints it changes depends on how it weighs them, and so on the initial guess:

        * Changes count relative to the size of the limit. If the limit is not a number, but an
          expression with variables, this is its size at the initial guess. For bounds of
          log-transformed variables, changes of the logarithm count.

        * Changes of a limit of zero have no relative size, so they count in the units of the
          constraint (or for bounds, relative to the `scale` of the variable).

        * For nonconvex problems, the solver finds a local optimum near the initial guess. So, the
          constraints may conflict only there: for `x ** 3 - 3 * x >= 5` with an initial guess of
          -1.2, this reports a conflict, although x = 3 is a solution.

        Citation: J. W. Chinneck, "Feasibility and Infeasibility in Optimization: Algorithms and
        Computational Methods", Springer, 2008 (on "elastic" constraints).

        Parameters
        ----------
        parameter_mapping : dict[cas.MX, float] | None
            [Optional] Values of parameters that hold only for this, as in AeroSandbox 5.0: such
            as those of a solve that failed with them.

        Returns
        -------
        dict
            A dictionary that prints as readable text, i.e., `print(opti.explain_infeasibility())`.
            For use in scripts, it contains:

            * "feasible": True if this found a point where all constraints hold after all.

            * "conflict": A list of descriptions of the constraints that conflict near the initial
              guess.

            * "changes": A list with one dictionary for each constraint that has to give, with
              the keys "constraint" (its description), "relative" (the change of the limit, as a
              fraction of the limit, or NaN if that is zero), and "absolute" (the change in the
              units of the constraint or, for a `lower_bound` or `upper_bound`, of the variable).
              If these differ between the elements of a vector constraint, they are the largest.

        Examples
        --------
        >>> opti = asb.Opti()
        >>> S = opti.variable(init_guess=10)  # Wing area
        >>> b = opti.variable(init_guess=10)  # Wing span
        >>> opti.subject_to([S >= 10.25, b <= 12, b ** 2 / S >= 15])
        >>> print(opti.explain_infeasibility())
        """
        if self.ng == 0:
            raise ValueError(
                "This problem has no constraints, so it cannot be infeasible."
            )
        with self._parameters_set_to(parameter_mapping):
            self._warn_if_mapped_values_are_used(
                "`opti.explain_infeasibility()`", parameter_mapping
            )
            return self._explain_infeasibility()

    def _explain_infeasibility(self) -> _Report:
        """See `explain_infeasibility()`."""
        self._check_parametric_constraints()  # No change of the variables can satisfy these.

        problem = super().advanced.baked_copy()

        initial_x = self.debug.value(self.x, self.initial())
        parameters = self.debug.value(self.p, self.initial())

        def evaluate(expression: cas.MX, x=initial_x) -> np.ndarray:
            function = cas.Function("evaluate", [self.x, self.p], [expression])
            return function(x, parameters).full().flatten()

        ### Express all constraints relative to the sizes of their limits.
        limits = self._get_constraint_limits(problem, evaluate)
        sizes = np.where(np.isfinite(limits), limits, 1)
        g = cas.densify(self.g) / sizes
        lbg, ubg = evaluate(self.lbg) / sizes, evaluate(self.ubg) / sizes
        is_equality = lbg == ubg

        starts = np.array(list(self._constraint_declarations.keys()), dtype=int)
        constraint_of_element = np.searchsorted(starts, np.arange(self.ng), "right") - 1

        def take(expression: cas.MX, elements: np.ndarray) -> cas.MX:
            return expression[elements.tolist()] if len(elements) > 0 else cas.MX(0, 1)

        for relax_equalities in (False, True):
            ### Solve the problem where each constraint has a change of its limit, which is an additional variable.
            can_change = relax_equalities | ~is_equality
            fixed = np.flatnonzero(~can_change)
            below = np.flatnonzero(can_change & np.isfinite(lbg))
            above = np.flatnonzero(can_change & np.isfinite(ubg))
            elements = np.concatenate((fixed, below, above)).astype(int)

            changes = cas.MX.sym("changes", len(starts))
            relaxed_x = cas.vertcat(self.x, changes)
            changes_of_elements = take(changes, constraint_of_element)
            relaxed_g = cas.vertcat(
                take(g, fixed),
                take(g + changes_of_elements, below),
                take(g - changes_of_elements, above),
            )
            solver = cas.nlpsol(
                "explain_infeasibility",
                "ipopt",
                {
                    "x": relaxed_x,
                    "p": self.p,
                    "f": cas.sum1(changes),
                    "g": relaxed_g,
                },
                {
                    "print_time": False,
                    "show_eval_warnings": False,
                    "specific_options": {
                        "nlp_jac_g": _get_jacobian_options(relaxed_g, relaxed_x)
                    },
                    "ipopt.print_level": 0,
                    "ipopt.sb": "yes",
                    "ipopt.max_iter": 1000,
                    "ipopt.mu_strategy": "adaptive",
                },
            )
            solution = solver(
                x0=cas.vertcat(initial_x, cas.DM.ones(len(starts))),
                p=parameters,
                lbx=cas.vertcat(-cas.DM.inf(self.nx), cas.DM.zeros(len(starts))),
                lbg=cas.vertcat(lbg[fixed], lbg[below], -cas.DM.inf(len(above))),
                ubg=cas.vertcat(ubg[fixed], cas.DM.inf(len(below)), ubg[above]),
            )
            if solver.stats()["success"]:
                break
        else:
            raise RuntimeError(
                "Could not explain this: even the problem where all constraints can change could not be solved from "
                f"this initial guess (status: '{solver.stats()['return_status']}').\n"
                "To look for other mistakes in the model, run `print(opti.check())`."
            )

        ### Find out which constraints change, and which ones make them change.
        # Both the changes and the multipliers are in units of the size of the limit, so that 1 is large for both.
        tolerance = 1e-5
        change_of_constraint = solution["x"][self.nx :].full().flatten()
        multipliers = np.abs(solution["lam_g"].full().flatten())
        in_conflict = np.isin(np.arange(self.ng), elements[multipliers > tolerance]) | (
            change_of_constraint[constraint_of_element] > tolerance
        )

        # If the limit is an expression, its size has changed since the initial guess.
        evaluate_solution = functools.partial(evaluate, x=solution["x"][: self.nx])
        limits = self._get_constraint_limits(problem, evaluate_solution)
        changes = []
        for start, change in zip(starts, change_of_constraint):
            if change > tolerance:
                elements = np.arange(
                    start, start + self._constraint_declarations[start][3]
                )
                unit = self._constraint_units.get(start, 1) * np.ones(len(elements))
                absolute = change * sizes[elements] * unit
                if start in self._log_bounds:
                    # Convert it from a shift of the logarithm.
                    if self._constraint_roles[start] == "lower bound":
                        relative = 1 - np.exp(-absolute)
                    else:
                        relative = np.exp(absolute) - 1
                    absolute = relative * evaluate_solution(
                        cas.MX(self._log_bounds[start])
                    )
                else:
                    relative = absolute / (limits[elements] * unit)

                has_limit = np.isfinite(lbg[elements]) | np.isfinite(ubg[elements])
                relative, absolute = relative[has_limit], absolute[has_limit]
                description, location = self._describe_constraint(start)
                changes.append(
                    {
                        "constraint": f"`{description}` ({location})",
                        "relative": (
                            float(np.nanmax(relative))
                            if np.any(np.isfinite(relative))
                            else np.nan
                        ),
                        "absolute": float(np.max(absolute)),
                    }
                )

        feasible = len(changes) == 0
        conflict = []
        if not feasible:
            for is_in_group in (~is_equality, is_equality):
                conflict += self._describe_constraints(
                    np.flatnonzero(in_conflict & is_in_group)
                )

        ### Write the text.
        max_rows = 20
        if feasible:
            lines = [
                "All constraints can hold together: this found a point where they do. So, if the solve failed, this was "
                "for another reason. Try other initial guesses, and look for mistakes with `print(opti.check())`.",
            ]
        else:
            lines = ["Near the initial guess, these constraints conflict:"]
            lines += [f"    {description}" for description in conflict[:max_rows]]
            if len(conflict) > max_rows:
                lines.append(f"    ... and {len(conflict) - max_rows} more")

            lines += ["", "One way to resolve this with small changes is to relax:"]
            for change in changes[:max_rows]:
                amount = f"{change['absolute']:.4g}"
                if np.isfinite(change["relative"]):
                    amount = f"{100 * change['relative']:.3g}%, or {amount}"
                lines.append(f"    {change['constraint']} by {amount}")
            if len(changes) > max_rows:
                lines.append(f"    ... and {len(changes) - max_rows} more")

            lines += [
                "",
                "These changes are small relative to the limits at the initial guess. Other changes can work, too. If "
                "the problem is nonconvex, there can also be a solution far from this guess, without any changes. To "
                "look for one, try other initial guesses, for example with `opti.solve_multistart()`.",
            ]

        text = _wrap("\n".join(lines))
        return _Report(text, feasible=feasible, conflict=conflict, changes=changes)

    def check(self, parameter_mapping: dict[cas.MX, float] | None = None) -> _Report:
        """
        Look for mistakes in the model that keep it from being solved, without solving it.

        Use this when a solve fails, or before the first one. It finds:

        * Values and derivatives that are NaN or infinite at the initial guess, with the
          constraint and the variables that they come from. It also looks for NaN and infinite
          values where the solver has to go: where all equality constraints on a single
          variable hold, such as `opti.subject_to(speed[0] == 0)`.

        * Variables that affect neither the objective nor any other variable, so that their
          optimal value is arbitrary.

        * Equality constraints that have more equations than variables.

        All of these are certain. If it finds none, the model can still be infeasible,
        unbounded, or badly scaled.

        Parameters
        ----------
        parameter_mapping : dict[cas.MX, float] | None
            [Optional] Values of parameters that hold only for this, as in AeroSandbox 5.0: such
            as those of a solve that failed with them.

        Returns
        -------
        dict
            A dictionary that prints as readable text, i.e., `print(opti.check())`. For use in
            scripts, its key "problems" contains a list with one dictionary per problem, each
            with the keys "kind" ("not finite", "no effect", or "overdetermined") and
            "message".

        Examples
        --------
        >>> opti = asb.Opti()
        >>> x = opti.variable(init_guess=-1)
        >>> opti.minimize(np.sqrt(x))
        >>> print(opti.check())  # Names x, and the line where it is declared.

        In a script, `assert not opti.check()["problems"]` stops if there are any.
        """
        with self._parameters_set_to(parameter_mapping):
            self._warn_if_mapped_values_are_used("`opti.check()`", parameter_mapping)
            return self._check()

    def _check(self) -> _Report:
        """See `check()`."""
        problems = []

        def add_problem(kind: str, message: str, items: Sequence[str] = ()) -> None:
            max_items = 10
            items = list(dict.fromkeys(items))  # Removes duplicates
            lines = [message, *items[:max_items]]
            if len(items) > max_items:
                lines.append(f"... and {len(items) - max_items} more")
            problems.append({"kind": kind, "message": "\n    ".join(lines)})

        ### Evaluate the model. Below, row 0 is the objective, and the other rows are the constraints.
        x = self.x
        rows = cas.densify(cas.vertcat(self.f, self.g))
        jacobian = cas.jacobian(rows, x, _get_jacobian_options(rows, x))
        entry_rows, entry_columns = (
            np.array(indices, dtype=int)
            for indices in jacobian.sparsity().get_triplet()
        )

        initial_x = np.atleast_1d(self.debug.value(cas.densify(x), self.initial()))
        parameters = self.debug.value(self.p, self.initial())

        def evaluate(expressions: list[cas.MX], x_value: np.ndarray) -> list:
            outputs = cas.Function("evaluate", [x, self.p], expressions).call(
                [x_value, parameters]
            )
            return [output.full().flatten() for output in outputs]

        def evaluate_model(x_value: np.ndarray) -> list:
            return evaluate(
                [
                    rows,
                    cas.vertcat(0, self.lbg),
                    cas.vertcat(0, self.ubg),
                    jacobian.nz[:],
                ],
                x_value,
            )

        def add_not_finite(bad_rows, bad_entries, what: str) -> None:
            """
            Adds a problem for the objective and for each constraint in these rows, with the variables of these entries.
            """
            starts = [0, *(1 + start for start in self._constraint_declarations)]
            row_groups = np.searchsorted(starts, bad_rows, side="right")

            # If the derivatives do not tell where it comes from, it can be any variable in the row.
            is_unexplained = np.isin(
                entry_rows, np.setdiff1d(bad_rows, entry_rows[bad_entries])
            )
            bad_entries = bad_entries | is_unexplained

            for group in np.unique(row_groups):
                group_rows = bad_rows[row_groups == group]
                columns = entry_columns[bad_entries & np.isin(entry_rows, group_rows)]
                if group_rows[0] == 0:
                    name = "The objective"
                else:
                    name = self._describe_constraints(group_rows - 1)[0]
                message = f"{name} {what}"
                variables = self._describe_variables(columns)
                if variables:
                    message += f". It comes from{' one of' * (len(variables) > 1)}:"
                add_problem("not finite", message, variables)

        ### Look for NaN and infinite numbers at the initial guess.
        values, lbg, ubg, derivatives = evaluate_model(initial_x)
        # Second derivatives: the derivative of each entry of the Jacobian, summed over all elements of x.
        (second_derivatives,) = evaluate(
            [cas.densify(cas.jtimes(jacobian.nz[:], x, cas.DM.ones(x.shape)))],
            initial_x,
        )

        is_reported = ~np.isfinite(values) | np.isnan(lbg) | np.isnan(ubg)
        add_not_finite(
            np.flatnonzero(is_reported),
            ~np.isfinite(derivatives),
            "is NaN or infinite at the initial guess",
        )
        for entries, name in (
            (derivatives, "derivative"),
            (second_derivatives, "second derivative"),
        ):
            is_bad = np.isin(np.arange(len(values)), entry_rows[~np.isfinite(entries)])
            add_not_finite(
                np.flatnonzero(is_bad & ~is_reported),
                ~np.isfinite(entries),
                f"has a {name} that is NaN or infinite at the initial guess",
            )
            is_reported |= is_bad

        ### Move the variables to the values that equality constraints set directly, and look again.
        is_equality = lbg == ubg
        is_equality[0] = False
        is_lone = np.bincount(entry_rows, minlength=len(values)) == 1

        setting_rows = []
        set_x = initial_x.copy()
        for row, column, derivative in zip(entry_rows, entry_columns, derivatives):
            if is_equality[row] and is_lone[row] and derivative != 0:
                set_x[column] = (
                    initial_x[column] + (lbg[row] - values[row]) / derivative
                )
                setting_rows.append(row)

        if setting_rows and np.all(np.isfinite(set_x)):
            values, _, _, derivatives = evaluate_model(set_x)
            # This Newton step is exact only for linear constraints.
            tolerance = 1e-9 * (1 + np.abs(lbg[setting_rows]))
            if np.all(np.abs(values - lbg)[setting_rows] <= tolerance):
                bad_rows = np.flatnonzero(~np.isfinite(values) & ~is_reported)
                add_not_finite(
                    bad_rows,
                    ~np.isfinite(derivatives)
                    & np.isin(entry_columns, np.flatnonzero(set_x != initial_x)),
                    "is NaN or infinite once the equality constraints on single variables hold",
                )

        ### Look for variables without any effect.
        # If there is an objective, an inequality with only one variable (i.e., a bound) is not an effect.
        is_bound = is_lone & ~is_equality & (0 in entry_rows)
        is_bound[0] = False
        has_effect = np.isin(np.arange(x.numel()), entry_columns[~is_bound[entry_rows]])

        problem = super().advanced.baked_copy()
        variables_with_effect = set()
        end = 0
        for symbol in problem.active_symvar(cas.OPTI_VAR):
            start, end = end, end + symbol.numel()
            if np.any(has_effect[start:end]):
                variables_with_effect.add(problem.get_meta(symbol).i)

        without_effect = [
            _describe_elements(
                *_describe_declaration(declaration),
                range(declaration[3]),
                declaration[3],
            )
            for i, declaration in enumerate(self._variable_declarations.values())
            if i not in variables_with_effect
        ]
        if without_effect:
            add_problem(
                "no effect",
                "These variables affect neither the objective nor any other variable, so their value is arbitrary:",
                without_effect,
            )

        ### Look for more equations than variables, in any subset of the equations.
        equality_rows = np.flatnonzero(is_equality)
        sparsity, _ = jacobian.sparsity().sub(
            equality_rows.tolist(), list(range(x.numel()))
        )
        # This is the Dulmage-Mendelsohn decomposition. Its first block has the equations that are too many for their
        # variables.
        _, row_order, _, _, _, coarse_rows, coarse_columns = sparsity.btf()
        n_equations, n_variables = coarse_rows[2], coarse_columns[1]
        if n_equations > n_variables:
            add_problem(
                "overdetermined",
                f"There are more equations than variables: {_count(n_equations, 'equation')} for "
                f"{_count(n_variables, 'variable')}. Unless some repeat others, they conflict:",
                self._describe_constraints(equality_rows[row_order[:n_equations]] - 1),
            )

        ### Write the text.
        size = f"{_count(x.numel(), 'variable')} and {_count(self.ng, 'constraint')}"
        if problems:
            lines = [f"Problems found: {len(problems)} (in a model of {size})"]
            for i, problem in enumerate(problems):
                lines += ["", f"{i + 1}. {problem['message']}"]
        else:
            lines = [
                f"No problems found (in a model of {size}).",
                "The model can still be infeasible (see `opti.explain_infeasibility()`), unbounded, or badly scaled.",
            ]

        return _Report(_wrap("\n".join(lines)), problems=problems)

    def find_variable_declaration(
        self,
        index: int,
        use_full_filename: bool = False,
        return_string: bool = False,
    ) -> str | None:
        """
        Find where in code the decision variable at a given index was declared.

        Parameters
        ----------
        index : int
            The index of the variable to look up, i.e., its position in the vector `opti.x`.
            Variables that neither the objective nor any constraint uses are not in `opti.x`;
            these come after the others, in the order of their declaration.
        use_full_filename : bool
            If True, shows the full path of the file containing the declaration; otherwise,
            shows only its filename.
        return_string : bool
            If True, returns the resulting description as a string rather than printing it.

        Returns
        -------
        str | None
            The description string if `return_string` is True; otherwise None (the
            description is printed to the console).
        """
        ### Check inputs
        if index < 0:
            raise ValueError("Indices must be nonnegative.")
        if index >= self._variable_index_counter:
            raise ValueError(
                f"The variable index exceeds the number of declared variables ({self._variable_index_counter})!"
            )

        problem = super().advanced.baked_copy()
        used = [
            problem.get_meta(symbol).i for symbol in problem.active_symvar(cas.OPTI_VAR)
        ]
        declarations = self._variable_declarations.values()
        unused = [i for i in range(len(declarations)) if i not in used]
        for i in used + unused:
            filename, lineno, code_context, n_vars = declarations[i]
            if index < n_vars:
                break
            index -= n_vars
        source = inspect_tools.get_source_code_from_location(
            filename=filename,
            lineno=lineno,
            code_context=code_context,
        ).strip("\n")
        is_scalar = n_vars == 1
        title = f"{'Scalar' if is_scalar else 'Vector'} variable"
        if not is_scalar:
            title += f" (index {index} of {n_vars})"
        string = "\n".join(
            [
                "",
                f"{title} defined in `{str(filename) if use_full_filename else filename.name}`, line {lineno}:",
                "",
                "```",
                source,
                "```",
            ]
        )

        if return_string:
            return string
        else:
            print(string)

    def find_constraint_declaration(
        self, index: int, use_full_filename: bool = False, return_string: bool = False
    ) -> str | None:
        """
        Find where in code the constraint at a given index was declared.

        Parameters
        ----------
        index : int
            The index of the constraint (i.e., its position within the vector of all
            declared constraints) to look up.
        use_full_filename : bool
            If True, shows the full path of the file containing the declaration; otherwise,
            shows only its filename.
        return_string : bool
            If True, returns the resulting description as a string rather than printing it.

        Returns
        -------
        str | None
            The description string if `return_string` is True; otherwise None (the
            description is printed to the console).
        """
        ### Check inputs
        if index < 0:
            raise ValueError("Indices must be nonnegative.")
        if index >= self._constraint_index_counter:
            raise ValueError(
                f"The constraint index exceeds the number of declared constraints ({self._constraint_index_counter})!"
            )

        index_of_first_element = self._constraint_declarations.keys()[
            self._constraint_declarations.bisect_right(index) - 1
        ]

        filename, lineno, code_context, n_cons = self._constraint_declarations[
            index_of_first_element
        ]
        source = inspect_tools.get_source_code_from_location(
            filename=filename,
            lineno=lineno,
            code_context=code_context,
        ).strip("\n")
        is_scalar = n_cons == 1
        title = f"{'Scalar' if is_scalar else 'Vector'} constraint"
        if not is_scalar:
            title += f" (index {index - index_of_first_element} of {n_cons})"
        string = "\n".join(
            [
                "",
                f"{title} defined in `{str(filename) if use_full_filename else filename.name}`, line {lineno}:",
                "",
                "```",
                source,
                "```",
            ]
        )

        if return_string:
            return string
        else:
            print(string)

    ### Advanced Methods

    def set_initial_from_sol(
        self,
        sol: cas.OptiSol,
        initialize_primals=True,
        initialize_duals=False,
    ) -> None:
        """
        Set the initial value of all variables to the solution of another Opti instance.

        Useful for warm-starting an Opti instance based on the result of another instance.

        Parameters
        ----------
        sol : cas.OptiSol
            Takes in the solution object. Assumes that `sol` corresponds to exactly the same
            optimization problem as this Opti instance, perhaps with different parameter
            values.
        initialize_primals : bool
            If True, sets the initial values of the primal (decision) variables.
        initialize_duals : bool
            If True, also sets the initial values of the dual variables, and makes the following
            solves start from these. This saves iterations if the new solution is close to `sol`,
            as in a fine sweep. If it is not, the solve can fail, or end in a worse optimum.

        Returns
        -------
        None
            Modifies this Opti instance in-place.
        """
        if initialize_primals:
            self.set_initial(self.x, sol.value(self.x))
        if initialize_duals:
            self.set_initial(self.lam_g, sol.value(self.lam_g))
        self._warm_start_duals = initialize_duals

    def save_solution(self):
        """
        Save the solved values of all variables (grouped by category) to the cache file.

        Requires that a `cache_filename` was provided when initializing this Opti instance.

        Returns
        -------
        dict
            A dictionary mapping each category name [str] to a list of the solved values of
            the variables in that category.
        """
        if self.cache_filename is None:
            raise ValueError(
                """In order to use the save feature, you need to supply a filepath for the cache upon
                   initialization of this instance of the Opti stack. For example: Opti(cache_filename = "cache.json")"""
            )

        # Write a function that tries to turn an iterable into a JSON-serializable list
        def try_to_put_in_list(iterable):
            try:
                return list(iterable)
            except TypeError:
                return iterable

        def get_value(variable):
            try:
                return self.value(variable)
            except RuntimeError:
                if not self.debug.solved():
                    raise
                # The problem does not depend on this variable, so it stays at its initial guess.
                return self.debug.value(variable, self.initial())

        # Build up a dictionary of all the variables
        solution_dict = {}
        for category, category_variables in self.variables_categorized.items():
            category_values = [
                try_to_put_in_list(get_value(variable))
                for variable in category_variables
            ]

            solution_dict[category] = category_values

        # Write the dictionary to file
        with open(self.cache_filename, "w+") as f:
            json.dump(solution_dict, fp=f, indent=4)

        return solution_dict

    def get_solution_dict_from_cache(self):
        """
        Load a dictionary of solved variable values (grouped by category) from the cache file.

        Requires that a `cache_filename` was provided when initializing this Opti instance.

        Returns
        -------
        dict
            A dictionary mapping each category name [str] to a list of the values of the
            variables in that category, with vectorized variables converted back into NumPy
            arrays.
        """
        if self.cache_filename is None:
            raise ValueError(
                """In order to use the load feature, you need to supply a filepath for the cache upon
                   initialization of this instance of the Opti stack. For example: Opti(cache_filename = "cache.json")"""
            )

        with open(self.cache_filename, "r") as f:
            solution_dict = json.load(fp=f)

        # Turn all vectorized variables back into NumPy arrays
        for category in solution_dict:
            for i, var in enumerate(solution_dict[category]):
                solution_dict[category][i] = np.array(var)

        return solution_dict

    ### Methods for Dynamics and Control Problems

    def derivative_of(
        self,
        variable: cas.MX,
        with_respect_to: ArrayLike,
        derivative_init_guess: Vectorizable,  # TODO add default
        derivative_scale: Vectorizable | None = None,
        method: str = "trapezoidal",
        explicit: bool = False,  # TODO implement explicit
        _stacklevel: int = 1,
    ) -> cas.MX | float | np.ndarray:
        """
        Return a quantity that is either defined or constrained to be a derivative of a variable.

        Parameters
        ----------
        variable : cas.MX
            The variable or quantity that you are taking the derivative of. The "numerator"
            of the derivative, in colloquial parlance.
        with_respect_to : ArrayLike
            The variable or quantity that you are taking the derivative with respect to. The
            "denominator" of the derivative, in colloquial parlance.

            In a typical example case, this `with_respect_to` parameter would be time. Please
            make sure that the value of this parameter is monotonically increasing, otherwise
            you may get nonsensical answers.
        derivative_init_guess : Vectorizable
            Initial guess for the value of the derivative. Should be either a float (in
            which case the initial guess will be a vector equal to this value) or a vector
            of initial guesses with the same length as `variable`. For more info, look at
            the docstring of `Opti.variable()`'s `init_guess` parameter.
        derivative_scale : Vectorizable | None
            Scale factor for the value of the derivative. For more info, look at the
            docstring of `Opti.variable()`'s `scale` parameter.
        method : str
            The type of integrator to use to define this derivative. (Method names are
            case-insensitive, and spaces may equivalently be given as underscores.) Options
            are:

            * "trapezoidal" or "trapezoid" (default) - a second-order-accurate trapezoidal
              method

              Citation: https://en.wikipedia.org/wiki/Trapezoidal_rule

            * "forward euler" - a first-order-accurate forward Euler method

              Citation: https://en.wikipedia.org/wiki/Euler_method

            * "backward euler" - a first-order-accurate backward Euler method

              Citation: https://en.wikipedia.org/wiki/Backward_Euler_method

            * "simpson" (equivalently, "forward simpson") or "backward simpson" - methods
              based on Simpson's rule, using a parabolic fit over each interval plus its
              forward (respectively, backward) neighboring point

              Citation: https://en.wikipedia.org/wiki/Simpson%27s_rule

            * "cubic" or "cubic spline" - a method based on a cubic fit over each interval
              plus its two neighboring points

            * "hermite simpson" - fourth-order-accurate Hermite-Simpson collocation, which
              gives smooth trajectories the same accuracy with far fewer points. Needs an
              odd number of points, since each group of three points shares one parabola.
              Integrate the objective with the same method, using
              `np.integrate_discrete_intervals()`.

            See `aerosandbox.numpy.integrate_discrete_intervals()` for the authoritative
            list of supported methods.
        explicit : bool
            If True, returns an explicit derivative rather than an implicit one. In other
            words, this *defines* the output to be a derivative of the input rather than
            *constraining* the output to be a derivative of the input.

            Explicit derivatives result in smaller, denser systems of equations that are
            more akin to shooting-type methods. Implicit derivatives result in larger,
            sparser systems of equations that are more akin to collocation methods. Explicit
            derivatives are better for simple, stable systems with few states, while
            implicit derivatives are better for complex, potentially-unstable systems with
            many states.

            (Explicit derivatives are not implemented yet.)
        _stacklevel : int
            Optional and advanced, purely used for debugging. Allows users to correctly track
            where constraints are declared in the event that they are subclassing
            `aerosandbox.Opti`. Modifies the stacklevel of the declaration tracked, which is
            then presented using `aerosandbox.Opti.variable_declaration()` and
            `aerosandbox.Opti.constraint_declaration()`.

        Returns
        -------
        cas.MX | float | np.ndarray
            A vector consisting of the derivative of the parameter `variable` with respect
            to `with_respect_to`.

        Examples
        --------
        >>> opti = Opti()
        >>> position = opti.variable(init_guess=0, n_vars=100)
        >>> time = np.linspace(0, 1, 100)
        >>> velocity = opti.derivative_of(
        ...     position, with_respect_to=time, derivative_init_guess=1
        ... )
        >>> acceleration = opti.derivative_of(
        ...     velocity, with_respect_to=time, derivative_init_guess=0
        ... )
        """
        ### Set defaults
        # if with_respect_to is None:
        #     with_respect_to = np.ones(shape=np.length(variable)) # TODO consider whether we want to even allow this...
        # if derivative_init_guess is None:
        #     raise NotImplementedError() # TODO implement default value for this

        ### Check inputs
        N = np.length(variable)
        if not np.length(with_respect_to) == N:
            # (Otherwise, `constrain_derivative()` warns.)
            _warn_if_without_axis(variable)
            raise ValueError(
                "The inputs `variable` and `with_respect_to` must be vectors of the same length!"
            )

        ### Clean inputs
        method = method.lower()

        ### Implement the derivative
        if not explicit:
            derivative = self.variable(
                init_guess=derivative_init_guess,
                n_vars=N,
                scale=derivative_scale,
                _stacklevel=_stacklevel + 1,
            )

            if derivative_scale is None:
                constraint_scale = 1
            elif np.length(derivative_scale) == 1:
                constraint_scale = derivative_scale
            else:  # There is one constraint per interval between two points.
                scales = np.array(derivative_scale)
                constraint_scale = (scales[1:] + scales[:-1]) / 2

            first_index = self._constraint_index_counter
            self.constrain_derivative(
                derivative=derivative,
                variable=variable,
                with_respect_to=with_respect_to,
                method=method,
                _scale=constraint_scale,
                _stacklevel=_stacklevel + 1,
            )
            self._constraint_roles[first_index] = "definition as a derivative"
            self._constraint_units[first_index] = constraint_scale

        else:
            raise NotImplementedError(
                "Haven't yet implemented explicit derivatives! Use implicit ones for now..."
            )

        return derivative

    def constrain_derivative(
        self,
        derivative: ArrayLike,
        variable: ArrayLike,
        with_respect_to: ArrayLike,
        method: str = "trapezoidal",
        _scale: Vectorizable = 1,
        _stacklevel: int = 1,
    ) -> cas.MX | None | list[cas.MX]:
        """
        Add a constraint such that `d(variable) / d(with_respect_to) == derivative`.

        Can be used directly; also called indirectly by `Opti.derivative_of()` for implicit
        derivative creation.

        Parameters
        ----------
        derivative : ArrayLike
            The derivative that is to be constrained here. If this is a scalar, the derivative
            is the same at all points.
        variable : ArrayLike
            The variable or quantity that you are taking the derivative of. The "numerator"
            of the derivative, in colloquial parlance. If this is a scalar optimization variable,
            it is the same at all points, so its derivative is constrained to be zero.
        with_respect_to : ArrayLike
            The variable or quantity that you are taking the derivative with respect to. The
            "denominator" of the derivative, in colloquial parlance.

            In a typical example case, this `with_respect_to` parameter would be time. Please
            make sure that the value of this parameter is monotonically increasing, otherwise
            you may get nonsensical answers.
        method : str
            The type of integrator to use to define this derivative. (Method names are
            case-insensitive, and spaces may equivalently be given as underscores.) Options
            are:

            * "trapezoidal" or "trapezoid" (default) - a second-order-accurate trapezoidal
              method

              Citation: https://en.wikipedia.org/wiki/Trapezoidal_rule

            * "forward euler" - a first-order-accurate forward Euler method

              Citation: https://en.wikipedia.org/wiki/Euler_method

            * "backward euler" - a first-order-accurate backward Euler method

              Citation: https://en.wikipedia.org/wiki/Backward_Euler_method

            * "simpson" (equivalently, "forward simpson") or "backward simpson" - methods
              based on Simpson's rule, using a parabolic fit over each interval plus its
              forward (respectively, backward) neighboring point

              Citation: https://en.wikipedia.org/wiki/Simpson%27s_rule

            * "cubic" or "cubic spline" - a method based on a cubic fit over each interval
              plus its two neighboring points

            * "hermite simpson" - fourth-order-accurate Hermite-Simpson collocation, which
              gives smooth trajectories the same accuracy with far fewer points. Needs an
              odd number of points, since each group of three points shares one parabola.
              Integrate the objective with the same method, using
              `np.integrate_discrete_intervals()`.

            See `aerosandbox.numpy.integrate_discrete_intervals()` for the authoritative
            list of supported methods.

            Note that all methods are expressed as integrators rather than differentiators;
            this prevents singularities from forming in the limit of timestep approaching
            zero. (For those coming from the PDE world, this is analogous to using finite
            volume methods rather than finite difference methods to allow shock capturing.)
        _scale : Vectorizable
            Optional and advanced. Both sides of the constraint are divided by this. Either a
            scalar, or one value per interval between two points.
        _stacklevel : int
            Optional and advanced, purely used for debugging. Allows users to correctly track
            where constraints are declared in the event that they are subclassing
            `aerosandbox.Opti`. Modifies the stacklevel of the declaration tracked, which is
            then presented using `aerosandbox.Opti.variable_declaration()` and
            `aerosandbox.Opti.constraint_declaration()`.

        Returns
        -------
        cas.MX | None | list[cas.MX]
            The dual variable(s) associated with the newly added constraint(s). (The
            constraint itself is added to the optimization problem in-place.)
        """
        _warn_if_without_axis(variable, derivative)
        if (
            np.length(variable) == 1
            and not np.is_symbolic(variable)
            and np.is_symbolic(derivative)
        ):
            raise ValueError(
                f"`variable` is the number {variable} at all points, but its derivative depends on the optimization. "
                "If you forgot to pass a state to a `Dynamics` object, pass it. If it is constant on purpose, leave it "
                "out with the argument `which` of `dyn.constrain_derivatives()`."
            )

        if np.length(derivative) == 1 and np.length(variable) == 1:
            # Both are the same at all points, so one constraint says it all.
            return self.subject_to(
                derivative / _scale == 0, _stacklevel=_stacklevel + 1
            )

        if np.length(derivative) == 1:
            derivative = np.ones(np.length(with_respect_to)) * derivative

        # TODO scale constraints by variable scale?
        # TODO make
        from aerosandbox.numpy.integrate_discrete import integrate_discrete_intervals

        integrals = integrate_discrete_intervals(
            f=derivative, x=with_respect_to, multiply_by_dx=True, method=method
        )
        change = np.diff(variable) if np.length(variable) > 1 else 0
        duals = self.subject_to(
            change / _scale == integrals / _scale, _stacklevel=_stacklevel + 1
        )

        return duals

    ### Methods of `casadi.Opti` that are gone in AeroSandbox 5.0. (Last, since `np` is one of them.)

    callback = _gone("callback", "use `opti.solve(callback=...)`.")
    stats = _gone(
        "stats",
        'use `sol.stats()`, or `opti.debug.stats()` after a failed solve. Both have "return_status".',
    )
    return_status = _gone(
        "return_status",
        'use `sol.stats()["return_status"]`, or `opti.debug.stats()["return_status"]` after a failed solve.',
    )
    copy = _gone(
        "copy", "make the problem again, for example in a function that returns it."
    )
    solve_limited = _gone(
        "solve_limited", 'use `opti.solve(behavior_on_failure="return_last")`.'
    )
    value_parameters = _gone(
        "value_parameters", "use `opti.value(p)` for a parameter `p`."
    )
    value_variables = _gone("value_variables", "use `opti.initial()`.")
    to_function = _gone(
        "to_function", "write a function that returns `opti.solve({p: value})(x)`."
    )
    set_domain = _gone(
        "set_domain",
        "IPOPT has no integer variables: solve once for each integer, for example with `opti.solve_sweep()`.",
    )

    def __copy__(self) -> "Opti":
        """`copy.copy(opti)`, which gives an empty problem. Gone in AeroSandbox 5.0."""
        import warnings

        warnings.warn(  # At the line of `copy.copy()`, which is outside of AeroSandbox
            "`copy.copy(opti)` is gone in AeroSandbox 5.0 (and gives an empty problem): make the problem again, for "
            "example in a function that returns it.",
            _version5.AeroSandboxFutureWarning,
            stacklevel=3,
        )
        return super().__copy__()

    @property
    def advanced(self) -> cas.OptiAdvanced:
        """Gone in AeroSandbox 5.0."""
        _version5.warn("`opti.advanced` is gone in AeroSandbox 5.0.")
        return super().advanced

    @property
    def np(self) -> int:
        """The number of parameters. Gone in AeroSandbox 5.0."""
        _version5.warn("`opti.np` is gone in AeroSandbox 5.0.")
        return super().np


# `OptiSol.value()` returns these as they are.
_TYPES_WITHOUT_VARIABLES = (
    bool,
    str,
    int,
    float,
    complex,
    range,
    type(None),
    bytes,
    bytearray,
    memoryview,
    type,
    types.ModuleType,
    np.generic,
    cas.Opti,
    cas.OptiSol,
)


class OptiSol:
    """
    A solution to an optimization problem, as produced by `Opti.solve()`.
    """

    def __init__(self, opti: Opti, cas_optisol: cas.OptiSol):
        """
        Initialize an OptiSol object, which represents a solution to an optimization problem.

        This class is a wrapper around CasADi's `OptiSol` class that provides convenient
        solution query utilities for various Python data types.

        Parameters
        ----------
        opti : Opti
            The `Opti` object that generated this solution.
        cas_optisol : cas.OptiSol
            The `casadi.OptiSol` object from CasADi's optimization solver.

        Returns
        -------
        OptiSol
            An `OptiSol` object.

        Examples
        --------
        >>> # Initialize an Opti object.
        >>> opti = asb.Opti()
        >>>
        >>> # Define a scalar variable.
        >>> x = opti.variable(init_guess=2.0)
        >>>
        >>> # Define an objective function.
        >>> opti.minimize(x ** 2)
        >>>
        >>> # Solve the optimization problem. `sol` is now an `OptiSol` object.
        >>> sol = opti.solve()
        >>>
        >>> # Retrieve the value of the variable x in the solution:
        >>> x_value = sol(x)
        >>>
        >>> # Or, to be more concise:
        >>> x_value = sol(x)
        """
        self.opti = opti
        self._sol = cas_optisol
        self._maximize = opti._maximize

    def __call__(
        self, x: cas.MX | np.ndarray | float | int | list | tuple | set | dict | Any
    ) -> Any:
        """
        Return the value of `x` at the solution point; a shorthand alias for `sol.value(x)`.

        See `OptiSol.value()` documentation for details.

        Parameters
        ----------
        x : cas.MX | np.ndarray | float | int | list | tuple | set | dict | Any
            A Python data structure to substitute values into, using the solution in this
            OptiSol object.

        Returns
        -------
        Any
            A copy of `x`, where all symbolic optimization variables (recursively
            substituted at unlimited depth) have been converted to float or array values.
        """
        return self.value(x)

    def _value_scalar(self, x: cas.MX | np.ndarray | float | int) -> float | np.ndarray:
        """
        Get the value of a variable at the solution point. For developer use.

        This method is basically a less-powerful version of calling `sol(x)` - if you're a
        user and not a developer, you almost-certainly want to use that method instead, as
        those are less fragile with respect to various input data types. This method exists
        only as an abstraction to make it easier for other developers to subclass OptiSol,
        if they wish to intercept the variable substitution process.

        Parameters
        ----------
        x : cas.MX | np.ndarray | float | int
            The variable or expression to evaluate at the solution point.

        Returns
        -------
        float | np.ndarray
            The value of `x` at the solution point.
        """
        return self._sol.value(x)

    def _values_together(self, x: Any) -> dict[int, cas.DM]:
        """
        Get the values of all expressions in a data structure, with one pass through the model instead of one for each.

        The keys are the hashes of the expressions. The result is empty if this is not worth it, or not possible.
        """
        expressions = {}
        seen = set()
        stack = [x]
        while stack:
            i = stack.pop()
            if isinstance(i, _TYPES_WITHOUT_VARIABLES) or id(i) in seen:
                continue
            seen.add(id(i))
            if isinstance(i, cas.MX):
                expressions[hash(i)] = i
            elif isinstance(i, dict):
                stack.extend(i.keys())
                stack.extend(i.values())
            elif isinstance(i, (list, tuple, set, frozenset)):
                stack.extend(_version5.items(i))
            elif isinstance(i, np.ndarray):
                if i.dtype == object:
                    stack.extend(i.flat)
            else:
                stack.extend(getattr(i, "__dict__", {}).values())

        is_overridden = type(self)._value_scalar is not OptiSol._value_scalar
        if len(expressions) < 2 or is_overridden:
            return {}

        # This does not use `self._sol.value()` for the expressions, since CasADi would keep every new one in memory.
        outputs = [*expressions.values()]
        try:
            symbols = cas.Function("f", [], outputs, {"allow_free": True}).free_mx()
            values = cas.Function("f", symbols, outputs).call(
                [cas.DM(self._value_scalar(symbol)) for symbol in symbols]
            )
        except (
            RuntimeError,
            NotImplementedError,
        ):  # One by one, the error says which expression it is about.
            return {}
        return dict(zip(expressions, values))

    def value(
        self,
        x: cas.MX | np.ndarray | float | int | list | tuple | set | dict | Any,
        recursive: bool = True,
        warn_on_unknown_types: bool = False,
    ) -> Any:
        """
        Get the value of a variable (or a data structure) at the solution point.

        This solution point is the optimum, if the optimization process solved successfully.

        On a computer science level, this method converts a symbolic optimization variable
        to a concrete float or array value. More generally, it converts any Python data
        structure (along with any of its contents, recursively, at unlimited depth),
        replacing any symbolic optimization variables it finds with concrete float or array
        values.

        Note that, for convenience, you can simply call `sol(x)`, if you prefer. This is
        equivalent to `sol.value(x)`.

        Parameters
        ----------
        x : cas.MX | np.ndarray | float | int | list | tuple | set | dict | Any
            A Python data structure to substitute values into, using the solution in this
            OptiSol object.
        recursive : bool
            If True, the substitution will be performed recursively. Otherwise, only the
            top-level data structure will be converted.
        warn_on_unknown_types : bool
            If True, a warning will be issued if a data type that cannot be converted or
            parsed as definitively un-convertable is encountered.

        Returns
        -------
        Any
            A copy of `x`, where all symbolic optimization variables (recursively
            substituted at unlimited depth) have been converted to float or array values.
        """
        if not recursive:
            return self._value_scalar(x)

        # For objects that refer to each other, id of an object : (the object, its copy). This keeps the object alive,
        # so that no other object can get the same id.
        converted = {}

        def convert(x):
            # If it's a CasADi type, do the conversion, and call it a day.
            if np._is_symbolic(x, recursive=False):
                if isinstance(x, cas.MX):
                    x = values.get(hash(x), x)
                return self._value_scalar(x)

            t = type(x)

            # Results of analyses, which keep their old keys, and their vectors
            if hasattr(t, "_map_values"):
                return x._map_values(convert)
            # If it's a Python iterable, recursively convert it, and preserve the type as best as possible.
            if issubclass(t, list):
                return [convert(i) for i in x]
            if issubclass(t, tuple):
                items = [convert(i) for i in x]
                return t(*items) if hasattr(t, "_fields") else tuple(items)
            if issubclass(t, frozenset):
                return frozenset(convert(i) for i in x)
            if issubclass(t, set):
                return {convert(i) for i in x}
            if issubclass(t, dict):
                return {convert(k): convert(v) for k, v in x.items()}

            # Only NumPy arrays of objects can contain optimization variables. CasADi turns integers and booleans into
            # floats, and crashes Python if it gets strings, so it may only see arrays of floats (below).
            if issubclass(t, np.ndarray) and x.dtype.kind != "f":
                new_x = x.copy()
                if x.dtype == object:
                    for index, item in np.ndenumerate(x):
                        new_x[index] = convert(item)
                return new_x

            if issubclass(t, _TYPES_WITHOUT_VARIABLES):
                return x

            # If it's any other type, try converting its attribute dictionary, if it has one:
            if id(x) in converted:
                return converted[id(x)][1]
            try:
                new_x = copy.copy(x)
                converted[id(x)] = (x, new_x)
                # This does not use `setattr()`, since that fails for frozen dataclasses.
                new_x.__dict__.update({k: convert(v) for k, v in x.__dict__.items()})
                return new_x

            except (AttributeError, TypeError):
                converted.pop(id(x), None)

            # To convert an iterator would use it up, for example an open file.
            if issubclass(t, Iterator):
                return x

            # Try converting it blindly. This will catch most NumPy-array-like types.
            try:
                return self._value_scalar(x)
            except (NotImplementedError, TypeError, ValueError):
                pass

            # At this point, we're not really sure what type the object is. Raise a warning if directed and return the
            # item, then hope for the best.
            if warn_on_unknown_types:
                import warnings

                warnings.warn(
                    f"In solution substitution, could not convert an object of type {t}.\n"
                    f"Returning it and hoping for the best.",
                    UserWarning,
                )

            return x

        values = self._values_together(x)
        result = convert(x)
        convert = None  # It refers to itself, which would keep this solution in memory
        from aerosandbox.geometry.airfoil import _neuralfoil_block

        _neuralfoil_block.newest_runs.results.clear()  # To free their memory
        _neuralfoil_block.newest_runs.tensors.clear()
        return result

    def stats(self) -> dict[str, Any]:
        """
        Return statistics from the solver run that produced this solution.

        Returns
        -------
        dict[str, Any]
            A dictionary of solver statistics (e.g., iteration count), as given by the
            underlying CasADi `OptiSol.stats()`.
        """
        return self._sol.stats()

    def value_variables(self):
        """
        Return the result of `value_variables()` from the underlying CasADi `OptiSol` object. Gone in AeroSandbox 5.0.
        """
        _version5.warn(
            "`sol.value_variables()` is gone in AeroSandbox 5.0: use `sol(x)` for a variable `x`."
        )
        return self._sol.value_variables()

    def value_parameters(self):
        """
        Return the result of `value_parameters()` from the underlying CasADi `OptiSol` object. Gone in AeroSandbox 5.0.
        """
        _version5.warn(
            "`sol.value_parameters()` is gone in AeroSandbox 5.0: use `sol(p)` for a parameter `p`."
        )
        return self._sol.value_parameters()

    @functools.cached_property
    def _solved_problem(self) -> cas.OptiAdvanced:
        """
        The problem as it was when it was solved, even if it has been modified since then.
        """
        if not self.stats()["success"]:
            raise RuntimeError(
                "Sensitivities exist only at an optimum, but this solve did not converge "
                f"(its status is '{self.stats()['return_status']}')."
            )
        return self._sol.opti.advanced

    @functools.cached_property
    def _parameter_sensitivities(self) -> dict[int, np.ndarray]:
        """
        The derivatives of the optimal objective with respect to the parameters that the problem depends on.

        The keys are the parameters' indices, in order of declaration.
        """
        opti = self._solved_problem

        # This is the gradient of the Lagrangian, f + lam * (g - bound), where the bound is the one that is active: the
        # upper one if lam > 0, and the lower one if lam < 0. As a vector-Jacobian product, it does not multiply
        # infinite bounds with zeros.
        lam_g = self._sol.value(cas.densify(opti.lam_g))
        gradient = cas.jtimes(
            cas.vertcat(opti.f, opti.g, opti.ubg, opti.lbg),
            opti.p,
            cas.vertcat(1, lam_g, -np.maximum(lam_g, 0), -np.minimum(lam_g, 0)),
            True,
        )
        gradient = np.atleast_1d(self._sol.value(cas.densify(gradient)))
        if self._maximize:
            gradient = -gradient

        # Split it up; `opti.p` holds the elements of these parameters, in this order.
        parameters = opti.active_symvar(cas.OPTI_PAR)
        splits = np.cumsum(np.array([p.numel() for p in parameters]))[:-1]
        return {
            opti.get_meta(p).i: sensitivity
            for p, sensitivity in zip(parameters, np.split(gradient, splits))
        }

    @functools.cached_property
    def _objective(self) -> float:
        """
        The value of the objective, as the user gave it to `Opti.minimize()` or `Opti.maximize()`.
        """
        f = self._sol.value(self._solved_problem.f)
        return -f if self._maximize else f

    def sensitivity(
        self, parameter: cas.MX, normalized: bool = False
    ) -> float | np.ndarray:
        """
        Return how much the optimal objective changes with a parameter: d(objective) / d(parameter).

        This is the total derivative: it accounts for the optimizer re-optimizing the design
        for the new parameter value. It takes no additional solves, since it follows from the
        solution's dual variables (it is the gradient of the Lagrangian).

        It is a local derivative. In particular, it cannot tell that a constraint that is
        loose now would become active a little further on. If you double a parameter, solve
        again. It is also not unique if constraints that are tight repeat each other.

        Parameters
        ----------
        parameter : cas.MX
            A parameter, as returned by `Opti.parameter()`, or a frozen variable (see
            `Opti.variable()`). For a frozen variable, this says what it would be worth to
            un-freeze it.
        normalized : bool
            If True, returns the percent change of the objective per percent change of the
            parameter, d(objective) / |objective| / (d(parameter) / parameter). For a
            positive objective, this is d(ln(objective)) / d(ln(parameter)).

        Returns
        -------
        float | np.ndarray
            The sensitivity, in units of the objective per unit of the parameter (or
            dimensionless, if `normalized`). Has the same shape as the parameter. Positive if
            an increase of the parameter increases the objective, both for `Opti.minimize()`
            and `Opti.maximize()`.

        Examples
        --------
        >>> opti = asb.Opti()
        >>> x = opti.variable(init_guess=1)
        >>> x_min = opti.parameter(3)
        >>> opti.subject_to(x >= x_min)
        >>> opti.minimize(x ** 2)
        >>> sol = opti.solve()
        >>> sol.sensitivity(x_min)  # The optimum is x_min ** 2, so this is 2 * x_min = 6.
        >>> sol.sensitivity(x_min, normalized=True)  # 2, since the optimum scales with x_min ** 2.
        """
        problem = self._solved_problem
        try:
            meta = problem.get_meta(parameter)
            if meta.type != cas.OPTI_PAR:
                raise TypeError
        except (NotImplementedError, TypeError, RuntimeError):
            raise ValueError(
                "`parameter` must be exactly what `Opti.parameter()` returned (or a variable that this problem "
                "froze, with the default `freeze_style`), and not a variable, a number, or an expression of it.\n"
                "For one element of a vector parameter `p`, use `sol.sensitivity(p)[i]`."
            ) from None

        sensitivity = self._parameter_sensitivities.get(
            meta.i, np.zeros(parameter.numel())
        )

        if normalized:
            if self._objective == 0:
                raise ValueError(
                    "The objective is zero at the optimum, so its relative change is undefined. Use "
                    "`normalized=False`."
                )
            sensitivity = (
                sensitivity
                * np.atleast_1d(self._sol.value(parameter))
                / abs(self._objective)
            )

        return float(sensitivity[0]) if len(sensitivity) == 1 else sensitivity

    def sensitivity_report(self) -> _Report:
        """
        Summarize what drives the optimum: its sensitivity to every parameter, and its tight constraints.

        This takes no additional solves. See `OptiSol.sensitivity()` for how to read the
        sensitivities, and for their limits.

        Returns
        -------
        dict
            A dictionary that prints as a readable table, i.e., `print(sol.sensitivity_report())`.
            For use in scripts, it contains:

            * "objective": The value of the objective.

            * "parameters": A list with one dictionary per parameter, the most important ones
              first, with the keys "parameter" (its name), "location" (where it was declared),
              "frozen" (whether it is a frozen variable), "value", "sensitivity", and
              "normalized" (see `OptiSol.sensitivity()`).

            * "constraints": A list with one dictionary per constraint, as written in the
              code, the most important ones first, with the keys "constraint", "location",
              "tight", and "normalized". The latter is how many percent of the objective it is
              worth to move the constraint's limit by 1% (as a magnitude, summed over the
              elements of a vector constraint, and over constraints from the same line of code).
              It is NaN if all these limits are zero, since 1% of them is then meaningless.
        """
        problem = self._solved_problem
        objective = self._objective

        ### Parameters
        frozen_variables = {
            hash(variable)
            for variables in self.opti.variables_categorized.values()
            for variable in variables
            if isinstance(variable, cas.MX)
        }
        parameters = []
        for symbol in problem.symvar():
            if problem.get_meta(symbol).type != cas.OPTI_PAR:
                continue
            declaration = self.opti._parameter_declarations[problem.get_meta(symbol).i]
            description, location = _describe_declaration(declaration)
            parameters.append(
                {
                    "parameter": declaration[3] or description,
                    "location": location,
                    "frozen": hash(symbol) in frozen_variables,
                    "value": self._sol.value(symbol),
                    "sensitivity": self.sensitivity(symbol),
                    "normalized": (
                        self.sensitivity(symbol, normalized=True)
                        if objective != 0
                        else np.nan * self.sensitivity(symbol)
                    ),
                }
            )

        ### Constraints
        lam_g, g, lbg, ubg = (
            np.atleast_1d(self._sol.value(cas.densify(expression)))
            for expression in (problem.lam_g, problem.g, problem.lbg, problem.ubg)
        )
        limits = self.opti._get_constraint_limits(problem, self._sol.value)
        constraints = {}
        for start, declaration in self.opti._constraint_declarations.items():
            if start >= len(g):  # This constraint was added after the solve.
                break
            elements = slice(start, start + declaration[3])

            limit = limits[elements]
            price = np.abs(lam_g[elements])
            slack = np.minimum(g[elements] - lbg[elements], ubg[elements] - g[elements])
            is_equality = np.all(lbg[elements] == ubg[elements])

            # IPOPT approaches a solution where, for each inequality, either the price or the slack is zero. To see
            # which one it is, compare them in relative units.
            size = np.where(np.isnan(limit), 1, limit)
            is_tight = is_equality or np.any(
                price * size / (abs(objective) or 1) > slack / size
            )

            description, location = self.opti._describe_constraint(start)

            # Merge constraints from the same place in the code, such as those declared in a loop.
            entry = constraints.setdefault(
                (description, location),
                {
                    "constraint": description,
                    "location": location,
                    "tight": False,
                    "normalized": np.nan,
                },
            )
            entry["tight"] = bool(entry["tight"] or is_tight)
            has_limit = np.isfinite(limit)
            if objective != 0 and np.any(has_limit):
                worth = np.sum((price * limit)[has_limit]) / abs(objective)
                entry["normalized"] = float(np.nansum([entry["normalized"], worth]))
        constraints = list(constraints.values())

        ### Put the most important ones first, and those whose importance is unknown (NaN) last.
        def importance(entry: dict) -> float:
            total = abs(np.sum(entry["normalized"]))
            return -1 if np.isnan(total) else total

        parameters.sort(key=importance, reverse=True)
        constraints.sort(key=importance, reverse=True)

        ### Write the text.
        max_rows = 20

        def percentage(entry: dict) -> str:
            total = np.sum(entry["normalized"])
            return "-" if np.isnan(total) else f"{total:+.3f}"

        lines = [
            f"Objective: {objective:.6g} ({'maximized' if self._maximize else 'minimized'})"
        ]

        if parameters:
            rows = [("Parameters:", "% per %", "per unit", "value", "")]
            for entry in parameters[:max_rows]:
                is_scalar = np.length(entry["value"]) == 1
                rows.append(
                    (
                        f"  {entry['parameter']}"
                        + (" (frozen)" if entry["frozen"] else ""),
                        percentage(entry),
                        f"{entry['sensitivity']:+.3g}" if is_scalar else "",
                        f"{entry['value']:.4g}"
                        if is_scalar
                        else f"[{np.length(entry['value'])} values]",
                        entry["location"],
                    )
                )
            lines += ["", *_format_table(rows, "<>>><")]
            if len(parameters) > max_rows:
                lines.append(f"  ... and {len(parameters) - max_rows} more")

        tight = [entry for entry in constraints if entry["tight"]]
        if tight:
            rows = [("Tight constraints:", "% per %", "")]
            for entry in tight[:max_rows]:
                rows.append(
                    (
                        f"  {entry['constraint']}",
                        percentage(entry).lstrip("+"),
                        entry["location"],
                    )
                )
            lines += ["", *_format_table(rows, "<><")]
            if len(tight) > max_rows:
                lines.append(f"  ... and {len(tight) - max_rows} more")

        if constraints:
            lines += [
                "",
                f"Loose constraints: {len(constraints) - len(tight)} of {len(constraints)}",
            ]

        if parameters or tight:
            lines += [
                "",
                '"% per %": how many percent the objective changes if you change the parameter, or the',
                "limit of the constraint, by 1% and optimize again. Valid for small changes only.",
            ]
            if any(np.isnan(entry["normalized"]) for entry in tight):
                lines.append('"-": this is undefined, since the limit is zero.')

        return _Report(
            "\n".join(lines),
            objective=objective,
            parameters=parameters,
            constraints=constraints,
        )

    def show_infeasibilities(self, tol: float = 1e-3) -> None:
        """
        Print a summary of any violated constraints in the solution.

        Parameters
        ----------
        tol : float
            The tolerance for violation. If the constraint is violated by less than this
            amount, it will not be printed.

        Returns
        -------
        None
            Prints to the console.
        """
        # Note: atleast_1d is needed since evaluating a single scalar constraint yields a plain float.
        lbg = np.atleast_1d(self(self.opti.lbg))
        ubg = np.atleast_1d(self(self.opti.ubg))

        g = np.atleast_1d(self(self.opti.g))

        constraint_violated = np.logical_or(g + tol < lbg, g - tol > ubg)

        lbg_isfinite = np.isfinite(lbg)
        ubg_isfinite = np.isfinite(ubg)

        for i in np.arange(len(g)):
            if constraint_violated[i]:
                print("-" * 50)

                if lbg_isfinite[i] and ubg_isfinite[i]:
                    if lbg[i] == ubg[i]:
                        print(
                            f"{lbg[i]} == {g[i]} (violation: {np.abs(g[i] - lbg[i])})"
                        )
                    else:
                        print(
                            f"{lbg[i]} < {g[i]} < {ubg[i]} (violation: {np.maximum(lbg[i] - g[i], g[i] - ubg[i])})"
                        )
                elif lbg_isfinite[i] and not ubg_isfinite[i]:
                    print(f"{lbg[i]} < {g[i]} (violation: {lbg[i] - g[i]})")
                elif not lbg_isfinite[i] and ubg_isfinite[i]:
                    print(f"{g[i]} < {ubg[i]} (violation: {g[i] - ubg[i]})")
                else:
                    raise ValueError(
                        "Contact the AeroSandbox developers if you see this message; it should be impossible."
                    )

                self.opti.find_constraint_declaration(index=i)


if __name__ == "__main__":
    import pytest

    # pytest.main()

    opti = Opti()  # set up an optimization environment

    a = opti.parameter(1)
    b = opti.parameter(100)

    # Define optimization variables
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)

    # Define objective
    f = (a - x) ** 2 + b * (y - x**2) ** 2
    opti.minimize(f)

    opti.subject_to([x**2 + y**2 <= 1])

    # Optimize
    sol = opti.solve()

    assert sol([x, y]) == pytest.approx([0.7864, 0.6177], abs=1e-3)
