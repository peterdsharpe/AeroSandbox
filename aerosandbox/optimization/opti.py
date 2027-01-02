from dataclasses import dataclass, field, replace
from aerosandbox._callers import _user_stacklevel
from aerosandbox._report import _Report
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Callable,
    Any,
    Concatenate,
    Generator,
    Iterator,
    Literal,
    NoReturn,
    ParamSpec,
    Sequence,
    SupportsIndex,
    TypedDict,
    TypeVar,
    Unpack,
    cast,
    get_args,
    overload,
)
import ast
import contextlib
import contextvars
import copy
import dis
import functools
import inspect
import collections
import json
import linecache
import os
import textwrap
import threading
import types
import weakref
import numpy as _onp
import aerosandbox.numpy as np
from aerosandbox._callers import _is_own_module
from aerosandbox._files import _npz, _npz_to_read, _path, _to_write
from aerosandbox._renamed import (
    OldMember, by_position_error, check_old_members, guide, with_guide, without_old_members,
)
from aerosandbox.numpy import _dispatch, _unsolved
from aerosandbox.numpy._dispatch import (
    call_later,
    convert_like,
    factorize,
    gradient_of,
    root,
    solve_sparse,
    solver_of_sparse,
    untraced,
)
from aerosandbox.numpy._unsolved import Unsolved, as_array, is_unsolved
from aerosandbox.numpy.integrate_discrete import IntegrationMethod
from aerosandbox.numpy.typing import ArrayLike, Scalar, Vectorizable
from aerosandbox.optimization import _graph_check
from aerosandbox.optimization._engine import (
    Constraint,
    Engine,
    Problem,
    Values,
    load_casadi_engine,
    plan_scaling,
)
from aerosandbox.optimization._requirements import (
    RequirementsReport,
    inputs_of_each,
    is_among_points,
    join_points,
    point_at,
    point_inputs,
    points_count,
)
from aerosandbox.optimization._starts import (
    _PendingStart,
    format_scope,
    has_location,
    is_cell,
    loose_index,
    loose_label,
    parse_label,
    remap,
    unique_names,
)
from aerosandbox.tools import _inspect_tools as inspect_tools

if TYPE_CHECKING:
    import pandas as pd


def _get_engine() -> type[Engine]:
    """Return the engine that `Opti` solves with. It loads CasADi, so only when it is needed."""
    return load_casadi_engine().CasadiEngine


_HELD_GUIDE = "https://peterdsharpe.github.io/AeroSandbox/guides/before-you-trust-an-optimum.html#sec-held-choices"
# The beginning of the reason of a requirement whose solve held choices that differ at the solution (`requirements()`)
_HELD_NOTE = "checked with the choices made here"
# Of a requirement whose check can't tell a choice that differs at the solution from something else ("known" False)
_NOT_KNOWN = "not known"


def _numbers_text(x: Any) -> str:
    """Numbers in a few characters each, for a message: 0.2668, or [0.25 0.2668]."""
    x = _onp.asarray(x, dtype=float)
    return f"{x.item():.4g}" if x.size == 1 else _onp.array2string(x, precision=4, threshold=8)
_MAPPING_HINT = (
    "If you gave a `parameter_mapping`, its values held only for that call: give it to `opti.check()` and "
    "`opti.explain_infeasibility()`, too."
)

# Where `sweep(x)` and `optima(x)` read their solutions: the held choices that each read met, for one warning in all
_held_reads: contextvars.ContextVar[list | None] = contextvars.ContextVar("held_reads", default=None)


class _UnreadChoices:
    """
    The choices of a solution that its problem does not use and that would be made otherwise there (`Opti._keep_unread()`):
    each [what is chosen, the nodes of its arrays, whether a read warned of it]; and the steps that reads found to depend
    on none of them, which the next reads skip.
    """

    __slots__ = ("entries", "clean")

    def __init__(self, entries: list[list]) -> None:
        self.entries, self.clean = entries, set()


def _warn_if_held(unread: _UnreadChoices, arrays: list) -> None:
    """
    Warn, once for each, of the choices of a solution that the problem does not use and that would be made otherwise
    there, if `arrays`, which are read now, depend on their arrays: they were built on them.
    """
    pending = [entry for entry in unread.entries if not entry[2]]
    if not pending:
        return
    targets = set().union(*(entry[1] for entry in pending))
    # What depends on them, not they themselves: their own values are right, such as the coefficients of `get_modes()`
    roots = _unsolved.nodes_of(arrays)
    found, seen, clean = set(), set(), unread.clean
    stack = [node for root in roots for node in (*root.inputs, *_unsolved.taken_of.get(root, ()))]
    stack += [root for root in roots if root not in targets]
    while stack and len(found) < len(targets):
        node = stack.pop()
        if node not in seen and node not in clean:
            seen.add(node)
            if node in targets:
                found.add(node)
            stack.extend(node.inputs)
            stack.extend(_unsolved.taken_of.get(node, ()))  # (What a derivative was taken of)
    if not found:  # The walk went through all that these depend on, and met none of them (nor will later reads)
        clean |= seen
    messages = []
    for entry in pending:
        if entry[1] & found:
            entry[2] = True
            messages.append(entry[0])
    if not messages:
        return
    reads = _held_reads.get()
    if reads is not None:
        reads.append(messages)
    else:
        _warn_held_read(messages, "this solution")


def _warn_held_read(messages: list[str], where: str) -> None:
    """Warn that what is read at `where` was built on choices of the model that would be made otherwise there."""
    import warnings

    from aerosandbox.common import _user_stacklevel

    warnings.warn(
        f"What you read at {where} was built on choices of the model that were made at the initial guess and would be made "
        "otherwise here, so it may be NaN or wrong: " + "; ".join(dict.fromkeys(messages)) + ". The problem does not "
        "use them, so the optimum is right: compute what you read again from the solution's numbers, as in "
        f"`get_modes(sol(airplane), sol(op_point), ...)`. See {_HELD_GUIDE}.",
        stacklevel=_user_stacklevel(),
    )


# Said of what shows the solver's side, such as `opti.g`, which is outside the promise of 5.x
_SOLVER_SIDE = " This shows the solver's side, and may change with the solver in any 5.x release."

# The keys of `solve(acceptable=...)`, and IPOPT's options for them
_TOLERANCE = 1e-8  # Of `Opti.solve()`, by default

_ACCEPTABLE = {
    "tolerance": "ipopt.acceptable_tol",
    "iterations": "ipopt.acceptable_iter",
    "objective_change": "ipopt.acceptable_obj_change_tol",
    "violation": "ipopt.acceptable_constr_viol_tol",
}

_OnFailure = Literal["raise", "last", "best"]  # What `Opti.solve()` does if the solve fails: see its `on_failure`
_OLD_ON_FAILURE: dict[str, _OnFailure] = {"raise": "raise", "return_last": "last", "return_best": "best"}

# How a solve ended (`OptiSol.status`), in words of AeroSandbox's own, which don't depend on the solver
_Status = Literal[
    "converged", "acceptable", "iteration_limit", "time_limit", "infeasible", "failed", "running", "interrupted"
]
# These words for IPOPT's `return_status`, and for AeroSandbox's "Running" and "Interrupted". Any other is "converged" if
# the solve succeeded, else "failed".
_STATUS: dict[str, _Status] = {
    "Solve_Succeeded": "converged",
    "Feasible_Point_Found": "converged",
    "Solved_To_Acceptable_Level": "acceptable",
    "Maximum_Iterations_Exceeded": "iteration_limit",
    "Maximum_CpuTime_Exceeded": "time_limit",
    "Maximum_WallTime_Exceeded": "time_limit",
    "Infeasible_Problem_Detected": "infeasible",
    "User_Requested_Stop": "interrupted",
    "Running": "running",
    "Interrupted": "interrupted",
}


def _renamed(old: str, new: str, old_value: Any = True, new_value: Any = None) -> Any:
    """
    Return an argument given by its new spelling `new` or, with a `DeprecationWarning` at the user's line that names the
    new one, by its old spelling `old` (if `old_value` is not None). Giving both is a `TypeError`. With the defaults, as
    for a renamed method, this only warns.
    """
    if old_value is None:
        return new_value
    if new_value is not None:
        raise with_guide(TypeError(f"Give {new} alone: {old} is its old spelling."))
    import warnings

    from aerosandbox.common import _user_stacklevel

    warnings.warn(
        f"{old} is now {new}. The old spelling works until version 6." + guide(),
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )
    return old_value


class _SolveOptions(TypedDict, total=False):
    """The keywords of `Opti.solve()` that `solve_sweep()` and `solve_multistart()` pass on to each solve."""

    max_iter: int
    max_runtime: float
    tolerance: float
    exact_hessian: bool
    callback: Callable[[int], Any] | None
    jit: bool
    detect_simple_bounds: bool
    expand: bool
    options: dict[str, Any] | None
    on_failure: _OnFailure
    feasibility_tolerance: float | None
    acceptable: dict[str, float] | None
    checkpoint: str | Path | None
    checkpoint_every: int
    auto_scale: bool
    behavior_on_failure: Literal["raise", "return_last", "return_best"] | None


class _MultistartSolveOptions(_SolveOptions, total=False):
    """The keywords of `Opti.solve()` that `solve_multistart()` passes on to each solve: also `parameter_mapping`."""

    parameter_mapping: dict[Unsolved, Vectorizable] | None


def _solve_kwargs(solve_kwargs: dict | None, solve_options: dict) -> dict:
    """The keywords of each solve of a sweep or a multistart: by default quiet, and at most 200 iterations."""
    if solve_kwargs is not None:
        _renamed("`solve_kwargs={...}`", "the keywords of `solve()` themselves, such as `max_iter=500`")
        both = solve_kwargs.keys() & solve_options.keys()
        if both:
            given = ", ".join(f"`{k}`" for k in sorted(both))
            raise TypeError(f"{given} given both directly and in `solve_kwargs`: give each once, directly.")
    return {"verbose": False, "max_iter": 200, **(solve_kwargs or {}), **solve_options}


def _is_unknown(x) -> bool:
    """Return whether this is an unsolved array, or a matrix of CasADi, which stands for one."""
    return not isinstance(x, (list, tuple, dict)) and is_unsolved(x)


def _depends_on_variables(x) -> bool:
    return type(x) is Unsolved and x.node.is_variable


def _is_tensor(x) -> bool:
    """Return whether this is an array of PyTorch or JAX, or a list that contains one, but no unknown of an `Opti`."""
    return np.library_of(x) in ("torch", "jax")


def _get_tensors(x) -> list:
    """Return the arrays of PyTorch and JAX that some unsolved arrays depend on."""
    if not any(node.library for node in _unsolved.nodes_of(x)):
        return []
    return [i.node.args[0] for i in _unsolved.get_inputs(x) if i.node.library]


def _is_traced(x) -> bool:
    """Return whether JAX traces a function now that computes one of these tensors, so that it has no value yet."""
    return any(map(np.is_symbolic, _get_tensors(x)))


# The `Opti` that each variable and parameter belongs to, by the node of its symbol
_owners = weakref.WeakKeyDictionary()


class _Solves(threading.local):
    """The solves that run in this thread, the outermost first, each by its number, and how many began."""

    def __init__(self):
        self.running: list[int] = []
        self.count = 0


_solves = _Solves()


def _get_opti(x) -> "Opti | None":
    """Return the `Opti` whose variables or parameters `x` depends on, if any."""
    stack, seen = _unsolved.nodes_of(x), set()
    while stack:
        node = stack.pop()
        if node in _owners:
            return _owners[node]()
        if node not in seen:
            seen.add(node)
            stack.extend(node.inputs)
    return None


def _hold(decide, args, decision, message: str, same, built_on_args: bool) -> None:
    """
    Note a choice of `np._dispatch.hold()` with the `Opti` that it depends on, which checks it before and after each solve.
    The same choice of the same arrays, made again, replaces the one before: a model built again holds its own.
    """
    opti = _get_opti(args)
    if opti is not None:
        # Made while a derivative is taken, its arrays may be only in the graph of what is differentiated: checked at the solve
        built_on_args = built_on_args and not _unsolved._differentiating
        opti._held[(message, _unsolved._key(args))] = [decide, args, decision, same, opti._changes_of_start, built_on_args]


def _start_values(args) -> list | None:
    """The values of the arrays `args` where the solver of their `Opti` would start now, for `np._dispatch.hold()`."""
    opti = _get_opti(args)
    if opti is None:
        return None
    # The values of all steps at the start, kept until it changes: the choices of a model share most of their steps
    if opti._start_steps[0] != opti._changes_of_start:
        opti._start_steps = opti._changes_of_start, dict(opti.initial()._values)
    try:
        return _unsolved.evaluate(list(args), opti._start_steps[1], keep=True)
    except (_unsolved.NoValueYet, RuntimeError, NotImplementedError):
        return None  # Such as of bare symbols of CasADi: those of `get_value()`


_CHECK = object()  # In the place of the choice of an entry of `Opti._held`: a check (`_check()`), not a choice
_WARNED = object()  # In the key of a check that warned when it was made, of numbers: `validity_report()` lists it


def _check(problem, args, along=None) -> None:
    """
    Note a check of `np._dispatch.check_at_solution()` with the `Opti` that it depends on, kept with its held choices, which
    makes it at each solution that converged. The same check of the same arrays, made again, replaces the one before.
    With `along`, the other inputs of its result, it is a check of numbers that warned at once, and that
    `validity_report()` lists.
    """
    opti = _get_opti(args if along is None else along)
    if opti is not None:
        key = (_CHECK if along is None else _WARNED, _unsolved._key(args))
        opti._held[key] = [problem, args, _CHECK, None, opti._changes_of_start, False]


_unsolved.hold = _hold
_unsolved.start_values = _start_values
_unsolved.check = _check


def _are_equal(held, new, *values) -> bool:
    return bool(_onp.array_equal(held, new))


_P = ParamSpec("_P")
_R = TypeVar("_R")
_T = TypeVar("_T")
_K = TypeVar("_K")


def _restores_parameters(
    method: Callable[Concatenate["Opti", _P], _R],
) -> Callable[Concatenate["Opti", _P], _R]:
    """
    Let a method set parameters for itself only: afterwards, also if it fails, they have the values from before. So, unless
    there is a new solution, the last one still holds.
    """

    @functools.wraps(method)
    def wrapped(self: "Opti", *args: _P.args, **kwargs: _P.kwargs) -> _R:
        before = [p.value.copy() for p in self._parameters]
        solution, is_solved = self._newest_values, self._is_solved
        try:
            return method(self, *args, **kwargs)
        finally:
            for p, value in zip(self._parameters, before):
                if not _onp.array_equal(p.value, value, equal_nan=True):
                    self._changes_of_start += 1
                p.value[...] = value
            if self._newest_values is solution:
                self._is_solved = is_solved

    return wrapped


def _kept(method: Callable[Concatenate["OptiSol", _P], _R]) -> Callable[Concatenate["OptiSol", _P], _R]:
    """
    Keep the last report of a method with its point, and its arguments, so that asking for it again with the same ones, as
    `save(reports=True)` does, costs nothing; one of other arguments replaces it, so a loop over `of=` keeps one. Arguments
    that can't be compared (`_unsolved._key()`) keep none.
    """
    name = cast(types.FunctionType, method).__name__

    @functools.wraps(method)
    def kept(self: "OptiSol", *args: _P.args, **kwargs: _P.kwargs) -> _R:
        key = _unsolved._key((args, kwargs))
        last = self._kept_reports.get(name)
        if last is not None and last[0] == key:
            return last[1]
        report = method(self, *args, **kwargs)
        if key == _unsolved._key((args, kwargs)):  # (Else of arguments that can't be compared)
            self._kept_reports[name] = key, report
        return report

    return kept


def _options_by_name(*old_order: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """
    Make a method that AeroSandbox 4 let take its options by position, and 5 takes by name only, name the options that a
    call gives by position: by the order of version 4, `old_order`, if it differs from that of the signature. (Python's
    own error only counts them.) The wrapper is one more frame, which the method's `_stacklevel` then counts.
    """

    def decorate(method: Callable[_P, _R]) -> Callable[_P, _R]:
        parameters = inspect.signature(method).parameters
        by_position = [p.name for p in parameters.values() if p.kind is p.POSITIONAL_OR_KEYWORD]
        options = old_order or [p.name for p in parameters.values() if p.kind is p.KEYWORD_ONLY]
        owner = f"{cast(types.FunctionType, method).__qualname__.removesuffix('.__init__')}()"

        @functools.wraps(method)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            if len(args) > len(by_position):
                given = options[: len(args) - len(by_position)]
                raise by_position_error(owner, given, by_position[1:])  # Without `self`
            if "_stacklevel" in parameters:
                named = cast(dict[str, Any], kwargs)
                named["_stacklevel"] = named.get("_stacklevel", 1) + 1
            return method(*args, **kwargs)

        return wrapped

    return decorate


def _flatten(arrays: Sequence) -> Unsolved | np.ndarray:
    """Return all elements of some arrays, one after the other."""
    return np.concatenate([np.zeros(0), *map(np.ravel, arrays)])


def _get_axis(axis: int | None, *arrays) -> int:
    """Return the axis that belongs to `with_respect_to`: for arrays with two or more axes, the caller must name it."""
    if axis is not None:
        return axis
    ndim = max(np.ndim(x) for x in arrays)
    if ndim >= 2:
        error = ValueError(
            f"This array has {ndim} axes, so give the one that belongs to `with_respect_to` as `axis=`. Batch axes come "
            "first, and those of each item last: a trajectory of n vectors has the shape (n, 3), and needs `axis=0`."
        )
        raise with_guide(error)  # Version 4 took the last axis
    return -1


def _jacobian_by_parts(y: Unsolved, parts: list[Unsolved], slope: Any, shape: tuple) -> Unsolved | np.ndarray:
    """
    `opti.jacobian()` of `y` by the inputs `parts`, one after the other, with the derivatives divided by `slope` (of the
    variable by them), in the shape `shape`. A derivative is exact to one order less than what it is taken of: so first,
    the roots in `y` get one more Newton step (see `_unsolved.more_exact()`), and the result notes how to do so again.
    """
    [y] = _unsolved.more_exact([y])
    rows, columns, entries = _get_engine().jacobian(np.reshape(y, -1), parts)
    numbers = _onp.full((y.size, sum(part.size for part in parts)), len(rows))  # The others are zero
    numbers[rows, columns] = _onp.arange(len(rows))
    result = _unsolved.name_origins(np.reshape(np.append(entries, 0)[numbers] / slope, shape), y, parts)
    return _unsolved.redo_later(result, lambda *_: _jacobian_by_parts(y, parts, slope, shape))


@overload
def _spread(x: Unsolved, shape: tuple) -> Unsolved: ...
@overload
def _spread(x: Any, shape: tuple) -> Unsolved | np.ndarray: ...
def _spread(x, shape: tuple) -> Unsolved | np.ndarray:
    """Return an array of this shape. (A list with one number also stands for that number.)"""
    x = as_array(x) if is_unsolved(x) else np.array(x, dtype=float)
    if np.shape(x) == shape:
        return x
    return np.broadcast_to(np.reshape(x, ()) if np.size(x) == 1 else x, shape)


@dataclass(eq=False)
class _Input:
    """A decision variable or a parameter."""

    symbol: Unsolved  # What the engine sees
    value: np.ndarray  # The parameter's value, or the initial guess of the symbol
    declaration: tuple  # (filename, lineno, code_context)
    name: str | None = None
    # The next ones are for variables: x = scale * symbol, or x = exp(scale * symbol)
    scale: Unsolved | np.ndarray | float = 1
    is_log: bool = False
    size: Unsolved | np.ndarray | float = 1  # Its `scale` as given, in the units of x (also if it is log-transformed)
    # Nothing says its size: declared with no `scale`, a guess of 0 and no log transform (`solve(auto_scale=True)`)
    is_free: bool = False
    # A state of an analysis of AeroSandbox, which its own equations determine, such as a `Trim`'s (see `Opti._adding_states()`)
    is_state: bool = False
    # A variable of the design that an analysis of AeroSandbox declares, such as a beam's diameter (see `Opti._adding_design()`)
    is_design: bool = False
    array: Unsolved | None = None  # x
    # The initial guess of the symbol, if JAX knows it only later
    traced_value: Any = None
    scope: str = ""  # The scopes of `Opti.named()` that it was declared in, such as "envelope[speed_ratio=1.7]/"
    axes: dict[str, list] | None = None  # As given to `variable(..., axes=...)`, as lists


@dataclass(eq=False)
class _Constraint(Constraint):
    """A constraint, and what to tell the user about it."""

    comparison: _unsolved.Node | None = None  # What the user wrote
    # The largest one is the size of the limit
    sides: list = field(default_factory=list)
    is_flipped: bool = False  # Is it `x >= limit`, so that the user's dual variable has the other sign?
    declaration: tuple = ()  # (filename, lineno, code_context)
    list_index: int | None = None  # In the list that was given to `subject_to()`
    name: str | None = None  # As given to `subject_to(..., name=...)`
    role: str | None = None  # What it does for a variable, such as "lower bound"
    # The size of a change by 1, in units of that variable (or of its logarithm, if there is a `log_bound`)
    unit: Unsolved | np.ndarray | float = 1
    # For log-transformed variables: the bound itself
    log_bound: Unsolved | np.ndarray | float | None = None
    # Its limits as written, before a `scale` (for a bound, the variable's): infinite where it has none, or where both
    # of its sides have variables
    written: tuple = (-np.inf, np.inf)
    # An equation of the states of an analysis of AeroSandbox (see `Opti._adding_states()`)
    of_states: bool = False
    scope: str = ""  # As for `_Input`; a `name` begins with it
    of_variable: str | None = None  # For a bound: the `name` of its variable, if it has one
    why: str | None = None  # As given to `subject_to(..., why=...)`
    source: "_Source | None" = None  # As given to `subject_to(..., source=...)`
    of_derivative: bool = False  # An equation of `Opti.constrain_derivative()`
    of_design: bool = False  # A constraint of the design that an analysis of AeroSandbox adds (see `Opti._adding_design()`)

    @property
    def is_own(self) -> bool:
        """
        Whether AeroSandbox added it itself, as an equation: of `derivative_of()`, or of a model of its own code, such as a
        `Trim` or a beam. No limit that a user can ease, so `sensitivity_report()` leaves it out of its printed table.
        """
        own_code = bool(self.declaration) and _is_own_file(str(self.declaration[0]))
        return self.of_derivative or self.of_states or (self.lower is self.upper and own_code)

    @property
    def has_scale(self) -> bool:
        """Whether `subject_to()` was given a `scale`: then the solver sees the constraint in units of it."""
        return self.role is None and not (isinstance(self.unit, int) and self.unit == 1)

    @property
    def user_dual(self) -> Unsolved:
        """The dual variable as `subject_to()` returns it: for the constraint as the user wrote it, without its scale."""
        dual = -self.dual if self.is_flipped else self.dual
        return (
            dual if isinstance(self.unit, int) and self.unit == 1 else dual / self.unit
        )


@dataclass(eq=False)
class _Requirement:
    """A requirement, as given to `Opti.require()`."""

    name: str
    f: Callable[..., Any]
    bounds: tuple  # (lower, upper, equal), None where not given
    quantity: Any  # `f(at)`
    dual: Any  # As `subject_to()` returns it
    at: Any
    check_over: Any
    argument: str  # The name of the function's argument, for points that are an array
    scale: Any  # As given to `subject_to()`
    declaration: tuple  # (filename, lineno, code_context)
    why: str | None = None  # As given to `require()`
    source: "_Source | None" = None
    # The choices that `hold()` made by numbers in `f(at)`, as (message, values, choice), for the check's replay
    chosen: tuple = ()


_Source = Literal["rule", "wish", "physics", "stock", "judged"]
_SOURCES: tuple[str, ...] = get_args(_Source)


def _get_margin(quantity, lower, upper, equal):
    """
    Return how far a quantity is inside its bounds, in its units: positive where it is. For `equal_to`, minus the distance.
    All are numbers, and a NaN stays one.
    """
    if equal is not None:
        return -_onp.abs(quantity - equal)
    margins = ([] if lower is None else [quantity - lower]) + ([] if upper is None else [upper - quantity])
    return functools.reduce(_onp.minimum, margins)


class _AddsToProblem(RuntimeError):
    """A requirement's function, run at the points checked, would add variables or constraints to the problem."""


_FUNCTIONS = (types.FunctionType, types.MethodType, functools.partial)


def _loaded_globals(code: types.CodeType) -> set[str]:
    """The names that some code loads as globals, also in the functions and comprehensions defined in it."""
    names, codes = set(), [code]
    while codes:
        code = codes.pop()
        for instruction in dis.get_instructions(code):
            if instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
                names.add(instruction.argval)
        codes.extend(c for c in code.co_consts if isinstance(c, types.CodeType))
    return names


def _rebind(f: Any, convert: Callable[[Any], Any], copies: dict | None = None) -> Any:
    """
    Return a copy of a function that refers to `convert(x)` of each object `x` that `f` refers to: in its closure, its
    defaults and the globals that its code loads, and so for the functions among these and the methods of objects
    with `__call__()`. Objects that `convert()` can't give a value (`NoValueYet`), such as the variables of another
    `Opti`, stay as they are. With `convert=lambda x: x`, this is what `f` refers to now, kept from later changes.
    """
    copies = {} if copies is None else copies
    if id(f) in copies:
        return copies[id(f)][1]
    # Until its copy exists, a function that refers to itself (through its globals) keeps itself. (With the original,
    # which stays alive, so that its id is no other object's.)
    copies[id(f)] = f, f

    def value(x: Any) -> Any:
        if isinstance(x, types.FunctionType) and x.__closure__ is None and _is_own_module(x.__module__ or ""):
            return x  # One of AeroSandbox's own, of its module: it refers to nothing of yours
        if isinstance(x, _FUNCTIONS):
            return _rebind(x, convert, copies)
        if isinstance(x, (types.ModuleType, type, types.BuiltinFunctionType, Opti, OptiSol)):
            return x
        try:
            return convert(x)
        except _unsolved.NoValueYet:
            return x

    if isinstance(f, types.MethodType):
        new = types.MethodType(value(f.__func__), value(f.__self__))
    elif isinstance(f, functools.partial):
        new = functools.partial(value(f.func), *value(f.args), **value(f.keywords))
    elif isinstance(f, types.FunctionType):
        namespace = dict(f.__globals__)
        for name in _loaded_globals(f.__code__) & namespace.keys():
            namespace[name] = value(namespace[name])
        cells = []
        for cell in f.__closure__ or ():
            try:
                cells.append(types.CellType(value(cell.cell_contents)))
            except ValueError:  # Empty
                cells.append(cell)
        new = types.FunctionType(f.__code__, namespace, f.__name__, value(f.__defaults__), tuple(cells))
        new.__kwdefaults__ = value(f.__kwdefaults__)
    else:  # An object with `__call__()`: that method, of its object
        new = value(types.MethodType(type(f).__call__, f))
    copies[id(f)] = f, new
    return new


def _is_tight(multiplier, slack, limit, objective: float):
    """
    Return which inequalities are tight, from their multipliers, distances to their limits, and the sizes of these.

    IPOPT approaches a solution where, for each inequality, either the multiplier or the slack is zero. To see which one it
    is, this compares them in relative units.
    """
    size = np.where(np.isnan(limit), 1, limit)
    return multiplier * size / (abs(objective) or 1) > slack / size


def _add_reasons(entry: dict[str, Any], constraint: "_Constraint") -> None:
    """Add a constraint's `source` and `why` to those of its line of code, as in a loop: each different one once, by "; "."""
    for key in ("source", "why"):
        value = getattr(constraint, key)
        if value is not None and value not in (entry[key] or "").split("; "):
            entry[key] = value if entry[key] is None else f"{entry[key]}; {value}"


@functools.cache
def _is_own_file(filename: str) -> bool:
    """Whether a file is one of AeroSandbox's own modules: in its package, and none of its tests or examples."""
    try:
        parts = Path(filename).resolve().relative_to(Path(__file__).resolve().parents[1]).parts
    except ValueError:
        return False
    return not any(part.startswith(("test_", ".")) for part in parts)


def _reason(source: str | None, why: str | None) -> str:
    """Where a limit comes from and why it is there, as `subject_to()` was given them, in a few words."""
    return ": ".join(filter(None, [source, why]))


def _sensitivity_columns(gain: float, steps: list) -> dict[str, Any]:
    """The "sensitivity_per_step" and "step" of a report, from the steps of its constraints: one number where all elements have it."""
    step = _onp.concatenate([_onp.ravel(s) for s in steps]) if steps else _onp.array([_onp.nan])
    same = _onp.allclose(step, step[0], rtol=0, atol=0, equal_nan=True)
    return {"sensitivity_per_step": float(gain), "step": float(step[0]) if same else step}


def _dependent_rows(rows: Any, first: int = 0) -> _onp.ndarray:
    """
    Return which rows of a sparse matrix, from the row `first` on, are linearly dependent: involved in a null vector of
    its transpose. The rows before `first` must be independent of each other, such as the equations of states.

    The rows are normalized, by their largest entries first, whose squares could underflow or overflow. A null vector
    lives within one connected component of the graph of rows and columns, so each component is decided alone: one of a
    single row by its norm (dependent only if it is zero), the others by a dense SVD: its rank as in
    `numpy.linalg.matrix_rank()` (singular values above the largest times max(rows, columns) times eps), and a row
    involved where the null space's component along it exceeds that space's own error, the same tolerance divided by the
    smallest nonzero singular value (Wedin's bound). A component skips the SVD where its Gram matrix's sparse symmetric
    LU has no pivot within the LU's backward error, k eps / (1 - k eps) |||L| |U|||_1 (Higham, Theorem 9.3): its rows
    are then farther from each other's span than the SVD's tolerance.
    """
    from scipy import sparse
    from scipy.sparse import csgraph, linalg

    eps = _onp.finfo(float).eps
    k = rows.shape[0]
    dependent = _onp.zeros(k, dtype=bool)
    if k <= first:
        return dependent
    largest = abs(sparse.csr_matrix(rows)).max(axis=1).toarray().ravel()
    rows = sparse.diags(1 / _onp.where(largest > 0, largest, 1)) @ rows
    norms = _onp.sqrt(_onp.asarray(rows.multiply(rows).sum(axis=1)).ravel())
    rows = (sparse.diags(1 / _onp.where(norms > 0, norms, 1)) @ rows).tocsr()
    graph = sparse.bmat([[None, rows], [rows.T, None]], format="csr")
    _, labels = csgraph.connected_components(graph != 0, directed=False)
    labels = labels[:k]  # Of the rows
    counts = _onp.bincount(labels)
    dependent[first:] = ((counts[labels] == 1) & (norms == 0))[first:]  # A row alone is dependent only if it is zero
    groups = _onp.split(_onp.argsort(labels, kind="stable"), _onp.cumsum(counts)[:-1])
    to_decide = _onp.zeros(counts.size, dtype=bool)
    to_decide[labels[first:]] = True
    for label in _onp.flatnonzero(to_decide & (counts > 1)):  # The components of several rows, with rows to decide
        members = groups[label]
        part = rows[members]
        part = part[:, _onp.unique(part.indices)]
        if csgraph.structural_rank(part) == members.size:  # Else certainly dependent
            gram = (part @ part.T).tocsc()
            shift = float(abs(gram).sum(axis=0).max()) * eps
            try:
                lu = linalg.splu(gram + shift * sparse.identity(members.size, format="csc"), permc_spec="MMD_AT_PLUS_A",
                                 diag_pivot_thresh=0, options={"SymmetricMode": True})  # fmt: skip
                n = members.size
                error = float(abs(abs(lu.L) @ abs(lu.U)).sum(axis=0).max()) * n * eps / (1 - n * eps)
                if _onp.all(_onp.abs(lu.U.diagonal() - shift) > error):
                    continue
            except RuntimeError:
                pass
        dense = part.toarray()
        if not dense.shape[1]:  # Rows without derivatives: any multiplier does
            dependent[members[members >= first]] = True
            continue
        u, singular, _ = _onp.linalg.svd(dense, full_matrices=dense.shape[0] > dense.shape[1])
        tolerance = singular.max() * max(dense.shape) * eps
        rank = int(_onp.sum(singular > tolerance))
        null = u[:, rank:]
        if not null.shape[1]:
            continue
        involved = _onp.linalg.norm(null, axis=1) > (tolerance / singular[rank - 1] if rank else 0)
        dependent[members[involved & (members >= first)]] = True
    return dependent


def _has_two_parts(constraint: Unsolved) -> bool:
    """Return whether this is `(a <= x) & (x <= b)`, as from `Opti.bounded()`."""
    name = getattr(constraint.node.fn, "__name__", None)
    return name in ("logical_and", "bitwise_and")


def _get_sides(comparison: Unsolved) -> tuple[str, Any, Any]:
    """Return "<=" or "==", and the two sides of a comparison, the smaller one first."""
    node = comparison.node
    name = getattr(node.fn, "__name__", None)
    if name in ("less", "less_equal", "greater", "greater_equal", "equal"):
        left, right = (
            Unsolved(x) if type(x) is _unsolved.Node else x for x in node.args
        )
        if name.startswith("greater"):
            left, right = right, left
        if any(type(x) is Unsolved and x.dtype == bool for x in (left, right)):
            raise TypeError(
                "One side of this constraint is a comparison itself. For limits on both sides, write "
                "`opti.bounded(lower, x, upper)`."
            )
        return "==" if name == "equal" else "<=", left, right
    advice = "Compare the elements that you want, such as `x[0] >= 1`, and pass several constraints in a list."
    if comparison.dtype != bool:
        advice = "Did you mean `opti.subject_to(... >= 0)`?"
    raise TypeError(
        f"Constraint type unknown: {comparison!r}. A constraint is a comparison with `==`, `>=` or `<=`. {advice}"
    )


def _make_constraint(comparison: Unsolved, declaration: tuple) -> _Constraint:
    """Bring a comparison into the form `lower <= g <= upper`, where only `g` depends on variables."""
    shape = comparison.shape
    no_limit = np.full(shape, np.inf)
    is_flipped = False

    node = comparison.node
    if _has_two_parts(comparison):
        parts = [_make_constraint(Unsolved(part), declaration) for part in node.args]
        parts.sort(key=lambda part: not part.is_flipped)
        if (
            parts[0].g.node is not parts[1].g.node
            or [part.is_flipped for part in parts] != [True, False]
            or parts[1].lower is parts[1].upper  # An equality
        ):
            raise TypeError(
                "Only `(lower <= x) & (x <= upper)` can be one constraint. Pass others in a list: "
                "`opti.subject_to([x >= 1, y <= 2])`."
            )
        g, lower, upper = parts[0].g, parts[0].lower, parts[1].upper
        sides = [g]
    else:
        kind, left, right = _get_sides(comparison)
        if not _depends_on_variables(left):
            g, lower, upper, sides, is_flipped = right, left, no_limit, [left], True
        elif not _depends_on_variables(right):
            g, lower, upper, sides = left, -no_limit, right, [right]
        else:
            g, lower, upper, sides = (
                left - right,
                -no_limit,
                np.zeros(shape),
                [left, right],
            )
        if kind == "==":
            is_flipped = False
            lower = upper = np.zeros(shape) if len(sides) == 2 else sides[0]

    is_equality = lower is upper
    written = (lower, upper) if len(sides) < 2 else (-np.inf, np.inf)
    lower = _spread(lower, shape)
    return _Constraint(
        g=_spread(g, shape),
        lower=lower,
        upper=lower if is_equality else _spread(upper, shape),
        dual=_unsolved.make_input(np.zeros(shape), "dual"),
        comparison=node,
        sides=sides,
        is_flipped=is_flipped,
        declaration=declaration,
        written=written,
    )


class _ViolatedParametricConstraint(RuntimeError):
    """
    A constraint between parameters or frozen variables does not hold, so the problem is infeasible.
    """


class _NoStatistics(AttributeError, RuntimeError):
    """
    The solver did not run yet, so there are no statistics, nor `status`, `success` and `iterations`: an `AttributeError`,
    so that `hasattr(opti, "status")` is False and tools that look at all attributes work, and the `RuntimeError` it was.
    """

    def __setattr__(self, key: str, value: Any) -> None:
        if key != "name":  # Which Python sets, to add "Did you mean ...?" to the message: there is no such name here
            super().__setattr__(key, value)


def _property_error(obj: Any, name: str) -> None:
    """
    For `__getattr__()`, which Python also calls where a property raised an `AttributeError`, such as `_NoStatistics`:
    raise that error again, not one that says that there is no such attribute.
    """
    if isinstance(inspect.getattr_static(type(obj), name, None), property):
        object.__getattribute__(obj, name)


class _Explanation(_Report):
    """What `OptiSol.explain()` returns: a report that prints as a table, with `to_pandas()`."""

    def to_pandas(self) -> "pd.DataFrame":
        """Return the terms as a pandas DataFrame: one row per term, one column of pushes per element of the variable."""
        import pandas as pd

        return pd.DataFrame(
            [
                {"term": t["term"], "kind": t["kind"], **dict(zip(self["elements"], _onp.ravel(t["push"]))),
                 "unique": t["unique"], "location": t["location"]}
                for t in self["terms"]
            ]
        ).set_index("term")  # fmt: skip


def _write_npz(path: Path, arrays: dict[str, Any]) -> OSError | None:
    """
    Write arrays to an `.npz` file at once: to a temporary file, synced to the disk, which then replaces the file, so that
    an interrupted write or a crash leaves the old one. Returns the error if it can't replace the file, such as on Windows
    while another program has the old file open, and then leaves the old one.
    """
    path = _to_write(path)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # Of this process: others may write the same file
    try:
        with open(temporary, "wb") as file:
            _onp.savez(file, **arrays)
            file.flush()
            os.fsync(file.fileno())  # On the disk before it replaces the old file, also if the computer crashes
    except BaseException:  # Such as a full disk
        temporary.unlink(missing_ok=True)
        raise
    try:
        os.replace(temporary, path)  # At once: a file is either the old one or the new one
    except OSError as error:
        temporary.unlink(missing_ok=True)
        return error
    try:  # And the new name on the disk, where the system can open a folder (not Windows)
        folder = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return None
    try:
        os.fsync(folder)
    except OSError:
        pass
    finally:
        os.close(folder)
    return None


def _git_state(folder: Path, is_top: bool = False) -> tuple[str | None, bool | None]:
    """
    The commit of the git repository that a folder is in, and whether its tracked files have changes since; None and None
    if it isn't in one (or `is_top` and it isn't the top folder's package), or git isn't installed.
    """
    import subprocess

    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(["git", *arguments], cwd=folder, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout if done.returncode == 0 else None

    found = git("rev-parse", "--show-toplevel", "HEAD")
    if found is None:
        return None, None
    top, commit = found.splitlines()  # (A path can have spaces)
    if is_top and Path(top).resolve() != folder.resolve().parent:  # Such as a package installed into another repository
        return None, None
    if is_top:
        return commit, None
    changes = git("status", "--porcelain", "--untracked-files=no")
    return commit, None if changes is None else bool(changes.strip())


@functools.cache
def _aerosandbox_commit() -> str | None:
    """The commit of AeroSandbox, if it runs from a checkout of its repository. (It doesn't change while it runs.)"""
    import aerosandbox

    return _git_state(Path(aerosandbox.__file__).parent, is_top=True)[0]


def _script_folder() -> Path:
    """The folder of the script that runs, or the working directory, as in a notebook."""
    import sys

    script = getattr(sys.modules.get("__main__"), "__file__", None)
    return Path(script).resolve().parent if script else Path.cwd()


def _to_json(x: Any) -> Any:
    """What JSON writes for NumPy's arrays and numbers, and for paths."""
    if isinstance(x, (_onp.ndarray, _onp.generic)):
        return x.tolist()
    if isinstance(x, os.PathLike):
        return os.fspath(x)
    raise TypeError(f"A record's `inputs` are what JSON can write, but this is of the type {type(x).__name__}: {x!r}")


def _to_json_or_text(x: Any) -> Any:
    """As `_to_json()`, and for what JSON can't write in a report, its text."""
    try:
        return _to_json(x)
    except TypeError:
        return repr(x)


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


def _format_table(rows: Sequence[Sequence[str]], align: str) -> list[str]:
    """
    Pads the cells of a table to columns. `align` has one character ("<" or ">") per column.
    """
    widths = [max(len(cell) for cell in column) for column in zip(*rows)]
    return [
        "  ".join(f"{cell:{a}{w}}" for cell, a, w in zip(row, align, widths)).rstrip()
        for row in rows
    ]


def _is_row(x) -> bool:
    """Whether this is a row of a pandas table, such as of `asb.load_records()` (without importing pandas)."""
    return type(x).__name__ == "Series" and type(x).__module__.startswith("pandas")


# In a process of `Opti.solve_multistart(processes=...)`: its `Opti` and the arguments of its solves
_in_process: list = []


def _start_process(build: Callable[[], "Opti"] | None, solve_kwargs: dict) -> None:
    """Prepare a process of `Opti.solve_multistart()`: one that was forked has its `Opti` already, else `build()` makes it."""
    if build is not None:
        opti = build()
        opti.save_to_cache_on_solve, opti._warm_start_duals, opti._held_quiet = False, False, True
        opti._checks_later = True
        _in_process[:] = [opti, solve_kwargs]


def _in_order(opti: "Opti", values: Values) -> list:
    """The values of a solution of `opti`'s problem that another process of the same problem can read: in its order."""
    problem = opti._problem
    nodes = [*(x.node for x in problem.variables), *(c.dual.node for c in problem.constraints)]
    return [values[node] for node in nodes] + [values.get(p.symbol.node) for p in opti._parameters]


def _solve_from(opti: "Opti", point: _onp.ndarray, solve_kwargs: dict) -> tuple["OptiSol | None", BaseException | None]:
    """Solve from this value of `opti.x`: the solution, also of a failed solve, and the error, if any."""
    opti.set_initial(cast(Unsolved, opti.x), point)
    opti._failures_quiet = True  # Of `on_failure="best"` or "last": its result says how each solve ended
    try:
        return opti.solve(**solve_kwargs), None
    except _ViolatedParametricConstraint:
        raise  # This does not depend on the initial guess.
    except Opti.SolveError as error:
        return OptiSol(opti, _values=opti._newest_values, _stats=opti._newest_stats), error
    except RuntimeError as error:
        return None, error
    finally:
        opti._failures_quiet = False


def _solve_in_process(point: _onp.ndarray) -> tuple[list | None, dict | None, str | None]:
    """In a process of `Opti.solve_multistart()`: solve from a start. The values in order, statistics and error as text."""
    opti, solve_kwargs = _in_process
    if _onp.size(point) != opti.nx:
        raise ValueError(f"`build()` made a problem of {opti.nx} variables (elements), not {_onp.size(point)}.")
    sol, error = _solve_from(opti, point, solve_kwargs)
    message = None if error is None else str(error)
    if sol is None:
        return None, None, message
    return _in_order(opti, sol._values), sol.stats(), message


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
        A (filename, lineno, code_context) tuple.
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
    filename, lineno, code_context = declaration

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


def _describe_variable(variable: _Input) -> tuple[str, str]:
    """Describe a variable as `_describe_declaration()` does: by its scopes and its `name`, if it has one."""
    description, location = _describe_declaration(variable.declaration)
    # (Code run from a string has no source to take a name from)
    return variable.scope + (variable.name or description or f"the variable of {location}"), location


def _name_in_list(name: str, list_index: int | None) -> str:
    """The name of a constraint, as given to `subject_to(..., name=...)`; in a list, with its index, as in `stall[2]`."""
    return name if list_index is None else f"{name}[{list_index}]"


def _count(n: int, noun: str, plural: str | None = None) -> str:
    return f"{n} {noun if n == 1 else plural or noun + 's'}"


def _ranges(numbers: list[int]) -> str:
    """Numbers in order, with three or more in a row as a range: "1 to 5, 7, 8"."""
    groups: list[list[int]] = []
    for i in numbers:
        if groups and i == groups[-1][-1] + 1:
            groups[-1].append(i)
        else:
            groups.append([i])
    return ", ".join(f"{g[0]} to {g[-1]}" if len(g) > 2 else ", ".join(map(str, g)) for g in groups)


def _get_index(element: int, shape: tuple) -> int | list[int]:
    """Return the index of an element of an array, such as 5, or [1, 2, 0] if there are several dimensions."""
    index = np.unravel_index(element, shape)
    return [int(i) for i in index] if len(shape) > 1 else element


def _describe_elements(
    description: str, location: str, elements: Sequence[int], shape: tuple
) -> str:
    """
    Describe some elements of a variable or constraint, such as "`speed` (element 0 of 100, flip.py:14)".
    """
    size = np.prod(shape, dtype=int)
    if size == 1:
        which = ""
    elif len(elements) == size:
        which = f"all {size} elements, "
    elif len(elements) == 1:
        which = f"element {_get_index(elements[0], shape)} of {size}, "
    else:
        first = _get_index(elements[0], shape)
        which = f"{len(elements)} of {size} elements, the first is {first}, "
    return f"`{description}` ({which}{location})"


def _find_overdetermined_part(
    rows: np.ndarray, columns: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, int]:
    """
    Return the equations (rows) that are too many for their variables (columns), and the number of these variables.

    This is the first block of the Dulmage-Mendelsohn decomposition: what an equation without a variable of its own can
    reach, if each other equation has a variable of its own.
    """
    from scipy import sparse

    matrix = sparse.csr_array((np.ones(len(rows)), (rows, columns)), shape=shape)
    row_of_column = sparse.csgraph.maximum_bipartite_matching(matrix, perm_type="row")
    found, queue, found_columns = set(), [], set()
    queue = list(set(range(shape[0])) - set(row_of_column))
    while queue:
        row = queue.pop()
        if row not in found:
            found.add(row)
            new = matrix.indices[matrix.indptr[row] : matrix.indptr[row + 1]]
            found_columns.update(new.tolist())
            queue.extend(row_of_column[new].tolist())
    return np.array(sorted(found), dtype=int), len(found_columns)


class Opti:
    """
    An optimization problem: its variables, its constraints, and its objective.

    For detailed usage, see the docstrings in its key methods:

    * `Opti.variable()`
    * `Opti.subject_to()`
    * `Opti.parameter()`
    * `Opti.solve()`

    The formulas and bounds can contain tensors of PyTorch and arrays of JAX. `Opti.solve()` uses their present values, and
    the solution has exact derivatives by them (see `np.differentiate_root()` for their orders). They can also contain the
    unknowns of an outer problem: the input of `np.gradient_of()`, and within it, variables of another `Opti`. Then the
    solution is a formula of these, whose values come from a solve again wherever the outer problem evaluates it, each
    from the solution before, and whose derivatives come from the equations that hold at the solution. So a function
    that solves an `Opti` can be differentiated, also within another problem.

    Zeros, also those of numbers in arrays such as `np.array([x, 0, 0])`, follow CasADi's rule: zero times or over a variable
    is +0, also where the variable is infinite or NaN or a denominator is zero (NumPy: NaN), and the sign of a zero, as in
    `np.arctan2(0 * v, -1)` or `1 / (0 * v)`, is lost. With constants, zero times infinity is NaN, as in NumPy.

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

    class SolveError(RuntimeError):
        """
        The solver ended without a solution, as `opti.solve()` raises it by default (`on_failure="raise"`). Then
        `opti.status`, `opti.stats()` and `opti.value(x)` describe where it stopped. As a `RuntimeError`, `except
        RuntimeError` catches it too; `except asb.Opti.SolveError` tells it from an error of the model.
        """

    # Members of version 4 that are private since 5.0: the old names work until version 6, with a `DeprecationWarning`
    save_solution = OldMember("_save_solution")
    get_solution_dict_from_cache = OldMember("_get_solution_dict_from_cache")
    find_variable_declaration = OldMember("_find_variable_declaration")
    find_constraint_declaration = OldMember("_find_constraint_declaration")

    def __init_subclass__(cls, **kwargs):
        """Raise an error for a subclass that defines a member by an old name, which `Opti` would never call."""
        super().__init_subclass__(**kwargs)
        check_old_members(cls)

    @_options_by_name()
    def __init__(
        self,
        freeze: Sequence[str] | str | None = None,
        *,
        cache_filename: Path | str | None = None,
        load_frozen_variables_from_cache: bool = False,
        save_to_cache_on_solve: bool = False,
        ignore_violated_parametric_constraints: bool = False,
        freeze_style: Literal["parameter", "float"] = "parameter",
        variable_categories_to_freeze: Sequence[str] | str | None = None,
    ):
        """
        Initialize a new optimization environment.

        Parameters
        ----------
        freeze : Sequence[str] | str | None
            A list of variable categories (as named via the `category` argument of
            `Opti.variable()`) that should be "frozen" (i.e., fixed rather than optimized).
            You can also pass a single category as a bare string, or the special string "all"
            to freeze every category.

            >>> opti = asb.Opti(freeze=["Wing"])

            Frozen variables take on the value of their `init_guess` - unless
            `load_frozen_variables_from_cache` is True, in which case their values are loaded
            from the cache file at solve time. For more information on freezing, see the
            docstring of `Opti.variable()`.
        cache_filename : Path | str | None
            A path to a JSON file used to save and load solved values of variables (by
            category). Required if you use `load_frozen_variables_from_cache` or
            `save_to_cache_on_solve`.
        load_frozen_variables_from_cache : bool
            If True, then upon calling `Opti.solve()`, the values of all frozen variables (in
            the categories given by `freeze`) will be loaded from the
            cache file at `cache_filename`, rather than using their `init_guess`. (Variables
            manually frozen with `Opti.variable(freeze=True)` keep their `init_guess` value, and a value given to a
            solve in its `parameter_mapping` holds over the cache's.)
        save_to_cache_on_solve : bool
            If True, then upon a successful `Opti.solve()`, the solved values of all
            variables will be saved to the cache file at `cache_filename`.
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

            * "parameter" (default): frozen variables become parameters. Their values
              can then be swapped after declaration (e.g., when loading from a cache, or via
              `parameter_mapping`).

            * "float": frozen variables become literal floats (or arrays). This simplifies
              the resulting expression graphs, but their values are baked in permanently at
              declaration - so this is incompatible with `load_frozen_variables_from_cache`.
        variable_categories_to_freeze : Sequence[str] | str | None
            The old name of `freeze`, which still works, with a `DeprecationWarning`.
        """
        freeze = _renamed("`variable_categories_to_freeze`", "`freeze`", variable_categories_to_freeze, freeze)
        self.variable_categories_to_freeze = freeze or []
        self.cache_filename = cache_filename
        self.load_frozen_variables_from_cache = load_frozen_variables_from_cache
        self.save_to_cache_on_solve = save_to_cache_on_solve
        self.ignore_violated_parametric_constraints = (
            ignore_violated_parametric_constraints
        )
        self.freeze_style = freeze_style

        self.variables_categorized = {}  # category name [str] : list of variables [list]
        self._manually_frozen = set()  # The nodes of variables with `freeze=True`

        self._variables: list[_Input] = []
        self._parameters: list[_Input] = []
        self._constraints: list[_Constraint] = []
        self._objective = 0.0
        self._objective_terms: dict[str, Any] | None = None  # The terms of the objective by name, if given so
        self._maximize = False  # Was the objective given to `maximize()`?

        # What `set_initial()` and `set_value()` can set: the array that holds the values, and the function that turns
        # the user's values into these, by the node of the user's array
        self._stores = {}

        # Constraints without decision variables. These are checked when solving.
        self._parametric_constraints = []
        self._named_duals: dict[str, Any] = {}  # What `subject_to(..., name=...)` returned, by the name
        self._requirements: list[_Requirement] = []  # See `require()`
        self._scope = ""  # See `named()`
        self._adding_refused_by: str | None = None  # The requirement checked now, see `OptiSol.requirements()`
        self._checks_later = False  # A sweep or a multistart checks the requirements of its runs together

        # Should the solver start from the initial values of the dual variables?
        self._warm_start_duals = False
        self._start: _PendingStart | None = None  # A start for variables still to come, see `set_initial()`

        self._problem_so_far = (
            None  # The `Problem`, until the user adds something to it
        )
        self._wholes = {}  # Its `x`, `g` and others, see `_whole()`
        self._evaluators = {}  # The engine's functions of the arrays of held choices, see `_changed_held()`
        self._steps_of_problem: set | None = None  # What the objective and constraints depend on, see `_changed_held()`
        self._engine = self._engine_settings = (
            None  # Kept, so that solving again does not differentiate again
        )
        # Where the solver stopped, also if it failed: the values and the statistics. (Not an `OptiSol`: that refers to this
        # `Opti`, so both would stay in memory until Python's garbage collector runs.)
        self._newest_values, self._newest_stats = {}, None
        self._newest_held_unused: "tuple[Values, _UnreadChoices | None] | None" = None  # `OptiSol._held_unused` of these
        self._is_solved = False
        self._solve_is_traced = False  # Whether JAX traces the newest solve, which so has no values yet
        # The choices that the model made from the initial guess and holds (see `_hold()`): [how to choose, from what, the
        # choice, how to compare two, `_changes_of_start` when it was checked last], by what is chosen and from what
        self._held: dict[tuple, list] = {}
        self._changes_of_start = 0  # How often the initial guess or a parameter changed
        self._held_quiet = False  # In `solve_sweep()` and `solve_multistart()`: one warning of held choices, after the runs
        self._failures_quiet = False  # In `solve_multistart()`: no warning of a failed solve, which its result reports
        self._start_steps: tuple[int, dict] = (-1, {})  # For `_start_values()`: (`_changes_of_start`, values by step)

    def _freezes(self, category: str) -> bool:
        """Whether `freeze` freezes the variables of this category: it names it, as a string alone or in a list, or is "all"."""
        categories = self.variable_categories_to_freeze
        return categories == "all" or category in ([categories] if isinstance(categories, str) else categories)

    ### Primary Methods

    @_options_by_name()
    def variable(
        self,
        init_guess: Vectorizable | None = None,
        shape: int | Sequence[int] | None = None,
        *,
        scale: Vectorizable | None = None,
        freeze: bool = False,
        log_transform: bool = False,
        category: str = "Uncategorized",
        lower: Vectorizable | None = None,
        upper: Vectorizable | None = None,
        equal_to: Vectorizable | None = None,
        name: str | None = None,
        axes: dict[str, ArrayLike | Sequence[str]] | None = None,
        _stacklevel: int = 1,
        n_vars: int | None = None,
        lower_bound: Vectorizable | None = None,
        upper_bound: Vectorizable | None = None,
    ) -> Unsolved:
        """
        Initialize a new decision variable (or vector of decision variables).

        You should pass an initial guess (`init_guess`) upon defining a new variable.
        Its shape is that of this initial guess, or `shape`; see below for syntax.

        It is highly, highly recommended that you provide a scale (`scale`) for each
        variable, especially for nonconvex problems, although this is not strictly required.

        When using vector variables, individual components of this vector of variables can be
        accessed via normal indexing. Example:

        >>> opti = asb.Opti()
        >>> my_var = opti.variable(shape=5)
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
            using the `shape` parameter; see below.)

            If not specified, this is 0 (or 1 if `log_transform`), or the closest value within
            `lower` and `upper`. A guess of your own is almost always better. A whole start given to
            the `Opti` before, such as `opti.set_initial(sol)`, replaces it where it has this
            variable; then it sets only the default `scale`.

            For scalar variables, your initial guess should be a float:

            >>> opti = asb.Opti()
            >>> scalar_var = opti.variable(init_guess=5)
            >>> # Initializes a scalar variable at a value of 5.

            For vector variables, your initial guess should be either:

            * a float, in which case you must pass the shape of the array as `shape`,
              otherwise a scalar variable will be created:

              >>> opti = asb.Opti()
              >>> vector_var = opti.variable(init_guess=5, shape=10)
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
        shape : int | Sequence[int] | None
            [Optional] The shape of the variable, with any number of axes, as in NumPy's
            `np.full(shape, init_guess)`; if not provided, it is the shape of `init_guess`
            (or of `equal_to`). The initial guess, `scale`, `lower`, `upper` and `equal_to` are
            broadcast to it as NumPy would, and a ValueError says if one of them can't be. For example:

            >>> opti = asb.Opti()
            >>> vector_var = opti.variable(init_guess=5, shape=10)
            >>> # Initializes a vector variable of length 10, with all 10 elements set to an
            >>> # initial guess of 5.
            >>> position = opti.variable(init_guess=0, shape=(5, 3))
            >>> # A 5-by-3 array of variables, all starting at 0.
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
              ...             freeze=["Wheel Sizing"])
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
              ...             freeze=["Wheel Sizing"])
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
            of a category; see `freeze` in the constructor of `Opti`.
        lower : Vectorizable | None
            [Optional] If provided, defines a bounds constraint on the new variable that
            keeps the variable above a given value.
        upper : Vectorizable | None
            [Optional] If provided, defines a bounds constraint on the new variable that
            keeps the variable below a given value.
        equal_to : Vectorizable | None
            [Optional] An expression that the variable is constrained to equal. Then it has the
            shape of the expression, and its initial guess is, if not given, the value of the
            expression at the initial guesses of the other variables. The problem stays the same,
            but a result that many parts of a model share, such as the deflection of a wing, is
            then one variable: see the guide "Speed up a solve". If the variable is frozen (also by
            its category), the expression is held at the variable's value. Otherwise it is a state,
            which its equation determines: `analyze()` solves for it, and `explain()` lets it follow.

            >>> opti = asb.Opti()
            >>> thickness = opti.variable(init_guess=np.ones(100), lower=0.1)
            >>> deflection = opti.variable(equal_to=np.mean(1 / thickness**3))
        name : str | None
            [Optional] A name for the variable, such as "twist", which labels it in checkpoints and records (see
            `Opti.set_initial()`) in place of its code and line, so that the label stays when the
            script changes. Within `with opti.named(...)`, the name of the scope comes first.
        axes : dict[str, ArrayLike | Sequence[str]] | None
            [Optional] Names for the axes of the variable, the first axis first, each with its coordinates, as in
            `axes={"station": eta}` for a twist at the spanwise stations `eta`: numbers, or labels such as
            `["cruise", "turn"]`. Records save them, so that a start from a record of other stations is
            interpolated along them (see `Opti.set_initial()`).
            Experimental: may change in any 5.x release.

            >>> opti = asb.Opti()
            >>> eta = np.linspace(0, 1, 11)
            >>> twist = opti.variable(init_guess=np.zeros(11), scale=1, name="twist", axes={"station": eta})
        _stacklevel : int
            Optional and advanced, purely used for debugging. Allows users to correctly track
            where variables are declared in the event that they are subclassing
            `aerosandbox.Opti`. Modifies the stacklevel of the declaration tracked, which is
            then presented using `aerosandbox.Opti.variable_declaration()`.
        n_vars : int | None
            The old name of `shape`, for vectors only, which still works, with a `DeprecationWarning`. It is the
            length of the variable, unless `init_guess` already has that many elements.
        lower_bound : Vectorizable | None
            The old name of `lower`, which still works, with a `DeprecationWarning`.
        upper_bound : Vectorizable | None
            The old name of `upper`, which still works, with a `DeprecationWarning`.

        Returns
        -------
        Unsolved
            The variable itself, an array with the shape of `init_guess`, or `shape`. Use it as a NumPy array;
            its values are known after solving. (A number or a NumPy array if it is frozen with
            `freeze_style="float"`, which works in the same places.)
        """
        self._refuse_while_checking()
        if name is not None and not isinstance(name, str):
            raise TypeError(f"The name of a variable is a string, not {type(name).__name__}.")
        if name is not None and parse_label(name)[1]:
            raise ValueError(f"The name {name!r} looks like one in a scope: use `with opti.named(...)` for its coordinates.")
        if n_vars is not None:  # A shape only for vectors, with its own rule, see below
            _renamed("`n_vars`", "`shape`", n_vars, shape)
        if shape is not None:
            shape = _onp.broadcast_shapes(shape)  # As NumPy: a tuple of non-negative integers
        lower = _renamed("`lower_bound`", "`lower`", lower_bound, lower)
        upper = _renamed("`upper_bound`", "`upper`", upper_bound, upper)
        if equal_to is not None:
            value = self.initial()(equal_to)
            # Of the shape of the expression
            init_guess = value if init_guess is None else np.add(init_guess, np.zeros(np.shape(value)))
        is_manually_frozen = freeze
        freeze = freeze or self._freezes(category)

        ### The solution does not depend on the initial guess and the scale. (If JAX traces them, they are unknown now.)
        traced_guess = None
        if _is_tensor(init_guess):
            if freeze:
                self._refuse_tensors(init_guess)
            if np.is_symbolic(init_guess):
                traced_guess = init_guess
            unknown = 1 if log_transform else 0
            init_guess = np.nan_to_num(np.get_value(np.array(init_guess)), nan=unknown)
        if _is_tensor(scale):
            scale = np.nan_to_num(np.get_value(np.array(scale)), nan=1)
        refusal = (
            "The `{}` of a new variable must not depend on an existing Opti variable, also after a solve. For a number "
            "from a solution, give `sol(expression)` or `opti.value(expression)`; to start all variables from a "
            "solution, `opti.set_initial(sol)`."
        )
        if is_unsolved(init_guess):  # It may depend on parameters
            try:
                init_guess = self._value_now(as_array(init_guess))
            except RuntimeError:
                if freeze and self.freeze_style == "float":
                    guess = as_array(init_guess)
                    return guess if shape is None else _spread(guess, shape)
                raise TypeError(refusal.format("init_guess")) from None
        if is_unsolved(scale):  # One of parameters stays one, and follows them
            try:
                self._value_now(scale)
            except RuntimeError:
                raise TypeError(refusal.format("scale")) from None

        if n_vars is not None:  # The rule of the old name
            shape = np.shape(init_guess) if init_guess is not None else ()
            if shape == () or n_vars != np.prod(shape):
                shape = (n_vars,)
            if init_guess is not None and np.size(init_guess) not in (1, n_vars or np.size(init_guess)):
                raise ValueError(
                    f"`init_guess` has length {np.size(init_guess)}, but `n_vars` is {n_vars}!"
                )
        elif shape is None:
            shape = np.shape(init_guess) if init_guess is not None else ()
        arguments = {"equal_to": equal_to, "init_guess": init_guess, "scale": scale, "lower": lower, "upper": upper}
        for argument, x in arguments.items():  # Each is broadcast to the shape, as NumPy would
            if x is not None and np.size(x) != 1:
                try:
                    _onp.broadcast_to(_onp.empty(np.shape(x), dtype=bool), shape)
                except ValueError as error:
                    message = f"`{argument}` doesn't fit a variable of the shape {shape}: {error}"
                    raise with_guide(ValueError(message)) from None  # As `opti.variable(guess, 5)` of version 4

        ### A start given before, by `set_initial()`: so the model's choices are made there
        declaration = self._get_declaration(_stacklevel + 1)
        start = None
        if self._start is not None and not freeze:
            start = self._start_of_new(self._start, name, self._scope, declaration, shape, axes, log_transform)

        ### Set defaults
        if init_guess is not None:
            init_guess = _spread(init_guess, shape)
        else:  # Start within the bounds: outside of them, the model may not even be defined.
            import warnings

            init_guess = np.full(shape, 1.0 if log_transform else 0.0)
            if lower is not None:
                init_guess = np.fmax(
                    init_guess, self.initial()(_spread(lower, shape))
                )
            if upper is not None:
                init_guess = np.fmin(
                    init_guess, self.initial()(_spread(upper, shape))
                )
            if start is None or not _onp.all(start[1]):  # (Else the start gives it, and this the scale)
                warnings.warn(
                    f"No initial guess set for Opti.variable(). Defaulting to {init_guess}"
                    f"{' (log-transformed variable)' if log_transform else ''}.",
                    stacklevel=_user_stacklevel(),
                )
        if log_transform and np.any(init_guess <= 0):
            raise ValueError(
                "If you are initializing a log-transformed variable, the initial guess(es) must all be positive."
            )
        is_free = scale is None and not log_transform and not np.any(init_guess)
        if scale is None:
            # The solver then sees numbers of order 1. For the logarithm, this is so whatever the units are.
            scale = init_guess if log_transform else np.size(init_guess) and np.mean(np.fabs(init_guess)) or 1  # (1 if empty)
        scale = np.asarray(scale)
        if np.any(self._value_now(scale) <= 0):
            raise ValueError("The 'scale' argument must be a positive number.")
        if np.size(scale) == 1:
            scale = as_array(np.reshape(scale, ()))[()]
        axes_lists = None if axes is None else {key: _onp.asarray(value).tolist() for key, value in axes.items()}
        if axes_lists is not None and (
            len(axes_lists) > len(shape)
            or any(_onp.ndim(c) != 1 or len(c) != n for c, n in zip(axes_lists.values(), shape))
        ):
            raise ValueError(
                f"`axes` names the axes of the variable, of the shape {shape}, the first first: each has a coordinate "
                f"for each of its elements, but their lengths are {[_onp.shape(c) for c in axes_lists.values()]}."
            )

        ### Make the variable
        if not freeze:
            var, log_var, log_scale = self._add_variable(
                init_guess, scale, log_transform, declaration, None if start is None else start[:3]
            )
            self._variables[-1].is_free = bool(is_free)
            self._variables[-1].name, self._variables[-1].axes = name, axes_lists
            if traced_guess is not None and start is None:
                _, to_symbol = self._stores[var.node]
                self._variables[-1].traced_value = to_symbol(
                    _spread(traced_guess, shape), self
                )
        elif self.freeze_style == "parameter":
            var = self._add_parameter(init_guess, declaration, name)
        elif self.freeze_style == "float":
            # Typed as `Unsolved`: what users do with that, they can do with a number or a NumPy array
            var = cast(
                Unsolved, float(init_guess) if shape == () else np.array(init_guess)
            )
        else:
            raise ValueError("Bad value of `Opti.freeze_style`!")

        self.variables_categorized.setdefault(category, []).append(var)
        if is_manually_frozen and type(var) is Unsolved:
            self._manually_frozen.add(var.node)
        if equal_to is not None:
            n_constraints = len(self._constraints)
            self.subject_to(
                var / scale == equal_to / scale, _stacklevel=_stacklevel + 1
            )
            if not freeze:  # A state, which its equation determines (see `analyze()`)
                self._variables[-1].is_state = True
                for c in self._constraints[n_constraints:]:
                    c.of_states = True

        ### Apply the bounds
        if freeze and self.ignore_violated_parametric_constraints:
            return var
        for bound, role in ((lower, "lower bound"), (upper, "upper bound")):
            if bound is None:
                continue
            bound = _spread(bound, () if np.size(bound) == 1 else shape)
            x, limit, unit, log_bound = var, bound, scale, None
            if log_transform and not freeze:
                if role == "lower bound" and np.is_number(bound) and np.any(bound < 0):
                    raise ValueError(
                        "You can't give a negative `lower` to a log-transformed variable, since a "
                        "log-transformed variable is always positive. (Taking the log of this bound would "
                        "create an invalid constraint.)\n"
                        "Either remove the `lower`, or don't log-transform this variable."
                    )
                if role == "upper bound" and np.is_number(bound) and np.any(bound <= 0):
                    raise ValueError(
                        "You can't give a non-positive `upper` to a log-transformed variable, since a "
                        "log-transformed variable is always positive. (This constraint could never be "
                        "satisfied.)\n"
                        "Either change the `upper`, or don't log-transform this variable."
                    )
                # A bound of zero is no limit. Its logarithm would have an infinite derivative
                limit = np.log(np.where(bound > 0, bound, 1))
                limit = np.where(bound > 0, limit, -np.inf)
                x, unit, log_bound = log_var, log_scale, bound

            n, n_parametric = len(self._constraints), len(self._parametric_constraints)
            if role == "lower bound":
                self.subject_to(x / unit >= limit / unit, _stacklevel=_stacklevel + 1)
            else:
                self.subject_to(x / unit <= limit / unit, _stacklevel=_stacklevel + 1)
            for entry in self._parametric_constraints[n_parametric:]:
                entry["role"], entry["of_variable"] = role, name
            for constraint in self._constraints[n:]:
                constraint.role, constraint.unit, constraint.log_bound = (
                    role,
                    unit,
                    log_bound,
                )
                constraint.written = (bound, np.inf) if role == "lower bound" else (-np.inf, bound)
                constraint.of_variable = name  # Described by it, if it has one

        return var

    @staticmethod
    def _get_declaration(stacklevel: int) -> tuple[Path, int, str]:
        """Return where in the user's code something is declared: (filename, lineno, code_context)."""
        return inspect_tools.get_caller_source_location(
            stacklevel=stacklevel + 1, truncate_stacklevel=True
        )

    def _add_variable(
        self,
        init_guess: ArrayLike,
        scale,
        log_transform: bool,
        declaration: tuple,
        start: "tuple[_onp.ndarray, _onp.ndarray, _onp.ndarray | None] | None" = None,
    ) -> tuple[Unsolved, Unsolved, Unsolved | np.ndarray | float]:
        """
        Return a new variable, its logarithm if it is log-transformed (else itself again), and the scale of that. Its scale
        comes from `init_guess`, and its value from the `start` (values, where they are known, and the solver's numbers),
        if any: then the solver sees the problem that it sees without the start.
        """
        size = scale
        if log_transform:
            scale = scale / init_guess

        # (To refer to `self` in this function would keep it in memory.)
        def to_symbol(value, opti):
            value = np.log(value) if log_transform else value
            return value / opti._value_now(scale)

        if start is not None:
            values, known, solver = start
            init_guess = _onp.where(known, values, init_guess)
        value = np.array(to_symbol(init_guess, self), dtype=float)
        if start is not None and start[2] is not None and _onp.allclose(value, start[2], rtol=1e-12, atol=0):
            value = _onp.array(start[2], dtype=float)  # The very numbers of the solver, as `set_initial(path)` gives
        name = (
            f"variable of {declaration[0].name}:{declaration[1]}"  # For error messages
        )
        symbol = _unsolved.make_input(value, name)
        symbol.node.is_variable, _owners[symbol.node] = True, weakref.ref(self)
        var = log_var = scale * symbol
        if log_transform:
            var = np.exp(log_var)
        var.node.name = "variable"

        self._variables.append(
            _Input(
                symbol,
                value,
                declaration,
                scale=scale,
                is_log=log_transform,
                size=size,
                array=Unsolved(var.node),
                scope=self._scope,
            )
        )
        self._stores[symbol.node] = value, lambda x, _: x
        self._stores[var.node] = value, to_symbol
        return var, log_var, scale

    @contextlib.contextmanager
    def named(self, name: str, /, **coordinates: float | str) -> Generator[None, None, None]:
        """
        Name what is declared within: its variables and constraints, those of analyses such as `asb.Trim` among them, are
        labelled in checkpoints and records as "envelope[speed_ratio=1.7]/alpha_deg", and a constraint's `name` and a
        requirement's begin with the scope. Scopes nest, each with coordinates of its own names.

        The coordinates place what is declared: `opti.set_initial(path)` interpolates a start along a number,
        as from a record of the speed ratios 1.4 and 2.0 to 1.7, and matches a text, such as `case="turn"`, by itself.
        A scope names and places; a variable's `category` says what to freeze.

        Experimental: its names, arguments and results may change in any 5.x release.

        Parameters
        ----------
        name : str
            The name of the scope, such as "envelope", without "/", "[" or "]".
        **coordinates : float | str
            Where in the study this is, as numbers or texts, such as `speed_ratio=1.7` or `case="turn"`.

        Examples
        --------
        >>> opti = asb.Opti()
        >>> for r in [1.0, 1.5]:
        ...     with opti.named("envelope", speed_ratio=r):
        ...         alpha = opti.variable(init_guess=5.0, name="alpha_deg")
        """
        scope = self._scope
        if repeated := set(coordinates) & set(parse_label(scope)[1]):
            raise ValueError(f"A scope around this one has the coordinates {sorted(repeated)} already: give each once.")
        self._scope = scope + format_scope(name, coordinates)
        try:
            yield
        finally:
            self._scope = scope

    @overload
    def subject_to(
        self,
        constraint: dict[str, Any],
        *,
        scale: Vectorizable | None = None,
        name: None = None,
        why: str | None = None,
        source: _Source | None = None,
        _stacklevel: int = 1,
    ) -> dict[str, Any]: ...

    @overload
    def subject_to(
        self,
        constraint: list[Any] | tuple[Any, ...] | Iterator[Any],
        *,
        scale: Vectorizable | None = None,
        name: str | None = None,
        why: str | None = None,
        source: _Source | None = None,
        _stacklevel: int = 1,
    ) -> list[Any]: ...

    @overload
    def subject_to(
        self,
        constraint: Vectorizable | bool,
        *,
        scale: Vectorizable | None = None,
        name: str | None = None,
        why: str | None = None,
        source: _Source | None = None,
        _stacklevel: int = 1,
    ) -> Unsolved | None: ...

    def subject_to(
        self,
        constraint: Vectorizable
        | bool
        | Sequence["Vectorizable | bool"]
        | Iterator["Vectorizable | bool"]
        | dict,
        *,
        scale: Vectorizable | None = None,
        name: str | None = None,
        why: str | None = None,
        source: _Source | None = None,
        _stacklevel: int = 1,
    ) -> Unsolved | list | dict | None:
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

            A dictionary names each of its constraints by its key, as `name` does, and this returns
            a dictionary of their dual variables:

            >>> duals = opti.subject_to({"x_min": x >= 5, "x_max": x <= 10})
        scale : Vectorizable | None
            [Optional] Approximate size of a change of the constraint that matters, such as
            `scale=1e3` for `lift >= weight` in N, if a few kN matter. The solver sees both sides
            divided by it, so that its tolerances fit; the solution stays the same. A number, or
            an array that broadcasts to the shape of the constraint. With a list, it applies to
            each constraint of the list. `opti.check()` shows which constraints need one. The reports
            give the objective's sensitivity to the constraint per this step: what easing it by this
            much improves the objective by (`sol.sensitivity_report()`; without a `scale`, per 1% of
            its limit).
        name : str | None
            [Optional] A name for the constraint, such as `name="LD_min"`, which the reports show
            in place of its code: `sol.sensitivity_report()`, `sol.violation`,
            `sol.show_infeasibilities()`, `opti.check()` and `opti.explain_infeasibility()`. In a
            list, the constraint `i` is `name[i]`. `opti.dual(name)` gives what this call returns.
            Each name can be given once in an `Opti`.
        why : str | None
            [Optional] Why the constraint is there, in a few words, such as `why="CS 22.65: 360 m in
            4 minutes"`. The reports show it with the constraint: `sol.requirements()`,
            `sol.sensitivity_report()`, `sol.explain()`, `opti.explain_infeasibility()`, and records
            (`sol.save()`). The solver never sees it. With a list or a dictionary, it applies to each.
            Experimental: its names, arguments and results may change in any 5.x release.
        source : Literal["rule", "wish", "physics", "stock", "judged"] | None
            [Optional] Where the limit comes from, for the same reports: "rule" (a regulation or a
            standard), "wish" (what the designer or a customer asks for), "physics" (it must hold for
            the model to be true, such as lift equal to weight), "stock" (a part or a size that can be
            bought), or "judged" (a number chosen by judgment, such as a margin). So a report can tell
            the limits that can be traded, the wishes and the judged ones, from the others.
            Experimental: its names, arguments and results may change in any 5.x release.
        _stacklevel : int
            Optional and advanced, purely used for debugging. Allows users to correctly track
            where constraints are declared in the event that they are subclassing
            `aerosandbox.Opti`. Modifies the stacklevel of the declaration tracked, which is
            then presented using `aerosandbox.Opti.constraint_declaration()`.

        Returns
        -------
        Unsolved | list | None
            The dual variable associated with the new constraint. If the `constraint` input
            is a list, returns a list of dual variables, and for a dictionary, a dictionary of them.
            (None for a constraint without variables.)
        """
        self._refuse_while_checking()
        ### The reason and the source of each constraint made here, which only the reports show
        if why is not None or source is not None:
            if why is not None and not isinstance(why, str):
                raise TypeError(f"`why` is a short text, not {type(why).__name__}.")
            if source is not None and source not in _SOURCES:
                raise ValueError(f"`source` is one of {', '.join(map(repr, _SOURCES))}, not {source!r}.")
            n, n_parametric = len(self._constraints), len(self._parametric_constraints)
            dual = self.subject_to(constraint, scale=scale, name=name, _stacklevel=_stacklevel + 1)
            for new in self._constraints[n:]:
                new.why, new.source = why, source
            for entry in self._parametric_constraints[n_parametric:]:
                entry["why"], entry["source"] = why, source
            return dual
        ### Name each constraint of a dictionary by its key. (A loop, as for lists below.)
        if isinstance(constraint, dict):
            if name is not None:
                raise TypeError("The keys of a dictionary of constraints name them, so `name` can't be given, too.")
            named: dict = {}
            for key, each_constraint in constraint.items():
                named[key] = self.subject_to(each_constraint, scale=scale, name=key, _stacklevel=_stacklevel + 1)
            return named
        if name is not None:
            if not isinstance(name, str):
                raise TypeError(f"The name of a constraint is a string, not {type(name).__name__}.")
            name = self._scope + name
            if name in self._named_duals:
                raise ValueError(
                    f"A constraint is named {name!r} already: give each name once. If a function or an analysis that is "
                    "made more than once names it, such as a flight condition at each speed, make each one in a scope "
                    "of its own, which comes before the name: `with opti.named(\"glide\", ratio=r): ...`."
                )
            n, n_parametric = len(self._constraints), len(self._parametric_constraints)
            dual = self.subject_to(constraint, scale=scale, _stacklevel=_stacklevel + 1)
            for new in self._constraints[n:]:
                new.name = name
            for entry in self._parametric_constraints[n_parametric:]:
                entry["name"] = name
            self._named_duals[name] = dual
            return dual

        ### Handle sequences of constraints by recursively applying each one
        if isinstance(constraint, (list, tuple, Iterator)):
            # Note: use a plain for-loop rather than a list comprehension here, so that the number of
            # stack frames between this call and the recursive `subject_to` call is the same on all
            # Python versions. (PEP 709, in Python 3.12, inlined comprehensions, removing their stack frame.)
            duals: list = []
            for i, each_constraint in enumerate(constraint):
                n, n_parametric = (
                    len(self._constraints),
                    len(self._parametric_constraints),
                )
                duals.append(  # return the dual of each constraint
                    self.subject_to(
                        each_constraint, scale=scale, _stacklevel=_stacklevel + 1
                    )
                )
                for new in self._constraints[n:]:
                    new.list_index = i
                for entry in self._parametric_constraints[n_parametric:]:
                    entry["list_index"] = i
            return duals

        constraint = as_array(constraint)
        if _is_tensor(constraint):
            if np.is_symbolic(constraint):
                return None  # JAX traces it, so nobody can check it now
            constraint = np.get_value(constraint)
        if _depends_on_variables(constraint) and _has_two_parts(constraint):
            parts = [Unsolved(part) for part in constraint.node.args]
            sides = [_get_sides(part)[1:] for part in parts]
            if parts[0].shape != parts[1].shape or any(
                all(map(_depends_on_variables, pair)) for pair in sides
            ):
                # As from `bounded(-h, x, h)` with a variable `h`: these are two constraints
                (left, _), (_, right) = sides
                if getattr(left, "node", None) is getattr(right, "node", self):
                    parts.reverse()  # So that the lower limit is the first one
                lower, upper = [
                    self.subject_to(part, scale=scale, _stacklevel=_stacklevel + 1)
                    for part in parts
                ]
                if not (isinstance(lower, Unsolved) and isinstance(upper, Unsolved)):
                    raise TypeError(
                        "In `(lower <= x) & (x <= upper)`, one part has no variables, and `x` has another shape than "
                        "a limit, or a limit has variables, too. Then it can't be one constraint: pass the parts in a "
                        "list, as in `opti.subject_to([lower <= x, x <= upper])`."
                    )
                return upper - lower
        if _depends_on_variables(constraint):
            with _unsolved.old_steps():  # (Its parts were made already: as NumPy, the values of then)
                new = _make_constraint(constraint, self._get_declaration(_stacklevel + 1))
            new.scope = self._scope
            if scale is not None:
                scale = np.asarray(scale)
                if np.any(self._value_now(scale) <= 0):
                    raise ValueError("The 'scale' argument must be a positive number.")
                # As for the bounds of variables: the solver sees the constraint in units of `scale`.
                scale = _spread(scale, new.g.shape)
                is_equality = new.lower is new.upper
                new.g, new.lower, new.unit = new.g / scale, new.lower / scale, scale
                new.upper = new.lower if is_equality else new.upper / scale
                new.sides = [side / scale for side in new.sides]
            self._constraints.append(new)
            self._stores[new.dual.node] = np.zeros(constraint.shape), lambda x, _: x
            self._change_problem()
            return new.user_dual

        ### This constraint has no variables.
        is_parametric = type(constraint) is Unsolved

        # If the frozen variables are loaded from a cache, their values are unknown until then.
        if not (
            (is_parametric and self.load_frozen_variables_from_cache)
            or self.ignore_violated_parametric_constraints
            or self._is_satisfied(constraint)
        ):
            raise RuntimeError(
                """The problem is infeasible due to a constraint that always evaluates False. 
            This can happen if you've frozen too many decision variables, leading to an overconstrained problem."""
            )
        # If the constraint(s) always evaluates True (e.g. if you enter "5 > 3"), skip it.
        # This allows you to toggle frozen variables without causing problems with setting up constraints.
        # But if it depends on parameters, their values can change until the problem is solved, so check it again.
        if is_parametric:
            self._parametric_constraints.append(
                {
                    "constraint": constraint,
                    "declaration": self._get_declaration(_stacklevel + 1),
                    "list_index": None,
                    "role": None,
                    "name": None,
                }
            )
        return None  # dual of an always-true constraint doesn't make sense to evaluate.

    def _refuse_while_checking(self) -> None:
        """Raise an error if a requirement is checked now, which must add nothing to the problem."""
        if self._adding_refused_by is not None:
            raise _AddsToProblem(
                f"Requirement {self._adding_refused_by!r}: its function, run with the solution's numbers at the points "
                "checked, still adds variables or constraints to this problem, as an analysis of the design's variables "
                "does (`Trim`). Either it gives an analysis this problem, as `asb.Trim(..., opti=opti)` does: leave "
                "`opti=` out, since an analysis takes the problem of the variables in its inputs, and with numbers "
                "solves itself. Or it reaches the variables through something that `sol()` can't replace: a lambda or "
                "a function defined in a function, stored in an object (such as `analysis=lambda **kw: "
                "asb.AeroBuildup(xtr_lower=x, **kw)`: write `functools.partial(asb.AeroBuildup, xtr_lower=x)`, whose "
                "arguments `sol()` replaces), an attribute of a module, or a global read by a method of another "
                "object. Pass them to it through its closure, its defaults or the globals of its own module."
            )

    def require(
        self,
        name: str,
        f: Callable[..., Any],
        *,
        lower: Vectorizable | None = None,
        upper: Vectorizable | None = None,
        equal_to: Vectorizable | None = None,
        at: Any = None,
        check_over: Any = None,
        scale: Vectorizable | None = None,
        why: str | None = None,
        source: _Source | None = None,
    ) -> Any:
        """
        Hold a quantity within bounds at some points, such as operating points, and check it at more of them after the
        solve.

        The solve enforces `lower <= f(at) <= upper` (or `f(at) == equal_to`) as a constraint named `name`, as
        `subject_to(..., name=name)` does. After a solve that converges, `f(check_over)` runs with the solution's
        numbers, and if the quantity is not within its bounds there, a warning says where it is least so, and by how
        much: a design may meet a requirement at the points where it is enforced, and miss it between them.
        `sol.requirements()` shows that check for each requirement. A sweep warns once for all its runs, and a
        multistart for the optima it returns.

        Experimental: its names, arguments and results may change in any 5.x release.

        Parameters
        ----------
        name : str
            The requirement's name, such as "static margin", which the reports show, as the `name` of
            `subject_to()` (`opti.dual(name)`, `sol.violation`, `sol.sensitivity_report()`).
        f : Callable[..., Any]
            A function of the points that returns the quantity, such as `lambda op: static_margin(op)`, one value
            per point. It may use the variables and parameters of this problem, and analyses that solve, such as
            `asb.Trim`.
        lower, upper, equal_to : Vectorizable | None
            The bounds: `lower`, `upper`, both, or `equal_to` alone, as in `variable()`. Numbers, parameters or
            expressions, or arrays that broadcast to the quantity.
        at : Any
            The points where the solve enforces it: anything that `f` takes, such as an `OperatingPoint` whose
            inputs are arrays, a dictionary of arrays, or an array. If not given, `f` takes no argument.
        check_over : Any
            [Optional] The points where it is checked after each solve that converges, of the same kind as `at`,
            such as a fine grid of speeds. Nothing of it joins the problem: after the solve, `f` runs there with
            numbers, the values of the solution, so a `Trim` in it trims the solved design with numbers. That costs
            about one more evaluation of `f` with numbers, at all of its points and at `at` at once, to cross-check it
            (apart, where the points don't join into one batch, or `f` fails at one of them; a sweep's, once for each
            run, at its end); `sol.requirements()` then shows it and runs nothing again. If not
            given, nothing runs after the solve, and the report checks the points `at`, from the solution itself. What `f` refers to is kept as it is at this call, so a
            loop may change its variables afterwards; `f` runs on copies, so what it changes there stays unchanged.
            The report checks that `f`, run with numbers at `at`, gives the solve's values there, and raises an
            error if not, unless choices that the model held from the initial guess differ at the solution and
            explain it: then it checks with the choices made there, and says which (see `OptiSol.requirements()`).
            Where `f` fails with the numbers at points of `at`, as a trim that the solve found beyond the stall where
            the numbers find none, it can't compare there: the requirement is MISSED where it misses at a point where
            `f` gives a value, else NOT KNOWN, with the reason in both cases.

            `f` gets the numbers through its closure, its defaults, its globals, and the objects, lists,
            dictionaries and `functools.partial` arguments in these, such as an airplane or
            `analysis=functools.partial(asb.AeroBuildup, xtr_lower=x)`; not through a lambda or a function
            defined in a function that an object stores. An analysis in it that solves for unknowns of its own,
            such as `asb.Trim`, solves itself there with the numbers: give it no `opti=`, as it takes the problem
            from the variables in its inputs at `at`. So does an analysis of your own with unknowns of its own, such
            as the flexed shape of a wing at each speed, if it is an `asb.ImplicitAnalysis` (see the guide "One
            flight condition, written once"). Other unknowns that `f` adds itself can't follow: `f` runs with
            numbers and must add nothing to the problem, so making them there raises an error. Where `f` raises an
            error at the points checked, such as a trim that fails at one of them, it runs at each point alone, as a
            batch of one (`check_over[i:i+1]`), so that a function written for batches works, and the points where
            it fails are missed, with its error as the reason.
        scale : Vectorizable | None
            [Optional] As for `subject_to()`: the size of a change of the quantity that matters. The report counts a
            point as met if its margin, divided by this, is within the solver's feasibility tolerance, and gives
            its sensitivity per this step: what easing it by this much improves the objective by.
        why, source : str | None
            [Optional] As for `subject_to()`: why the requirement is there, and where its limit comes from.

        Returns
        -------
        Any
            The dual variable of the requirement at the points `at`, as `subject_to()` returns it.

        Examples
        --------
        >>> opti = asb.Opti()
        >>> S = opti.variable(init_guess=1, lower=0.01)  # Wing area of a 20 N airplane
        >>> opti.minimize(S)
        >>> opti.require("lift coefficient", lambda op: 20 / (op.dynamic_pressure() * S), upper=1.2,
        >>>              at=asb.OperatingPoint(velocity=np.array([8, 12])),
        >>>              check_over=asb.OperatingPoint(velocity=np.linspace(8, 20, 50)))
        >>> sol = opti.solve()
        >>> print(sol.requirements())  # Each requirement, met or missed, and where it holds least
        """
        given = [bound for bound, value in (("lower", lower), ("upper", upper), ("equal_to", equal_to)) if value is not None]
        if given not in (["lower"], ["upper"], ["lower", "upper"], ["equal_to"]):
            raise TypeError(f"Give a requirement `lower=`, `upper=`, both, or `equal_to=` alone, not {given or 'none'}.")
        if at is None and check_over is not None:
            raise TypeError("`check_over` needs `at`: the points where the solve enforces the requirement.")
        declaration = self._get_declaration(2)
        chosen: list = []  # What `hold()` decides by numbers in it, so that the check gives those the same choices
        with _dispatch.recording(chosen):
            quantity = f() if at is None else f(at)
        if equal_to is not None:
            constraint = quantity == equal_to
        elif upper is None:
            constraint = quantity >= lower
        elif lower is None:
            constraint = quantity <= upper
        else:
            constraint = self.bounded(lower, quantity, upper)
        dual = self.subject_to(constraint, scale=scale, name=name, why=why, source=source, _stacklevel=2)
        try:
            argument = next(iter(inspect.signature(f).parameters))
        except (StopIteration, TypeError, ValueError):
            argument = "point"
        self._requirements.append(
            _Requirement(
                name=self._scope + name,
                f=_rebind(f, lambda x: x),  # What it refers to now, also if a loop changes a variable that it reads
                bounds=(lower, upper, equal_to),
                quantity=quantity,
                dual=dual,
                at=at,
                check_over=check_over,
                argument=argument,
                scale=scale,
                declaration=declaration,
                why=why,
                source=source,
                chosen=tuple(chosen),
            )
        )
        return dual

    def _is_satisfied(self, constraint: Vectorizable | bool) -> bool:
        """
        Determine if a constraint without decision variables is true, for the current values of the parameters.
        """
        if type(constraint) is Unsolved and _has_two_parts(constraint):
            return all(self._is_satisfied(Unsolved(x)) for x in constraint.node.args)
        if _is_traced(constraint):
            return True  # Nobody can check it now
        try:
            is_satisfied = np.asarray(self._value_now(constraint))
            if is_satisfied.dtype.kind not in "biuf":
                raise TypeError(type(constraint))
        except Exception as e:
            raise TypeError(
                f"""Opti.subject_to could not determine the truthiness of your constraint, and it
                    doesn't appear to be a symbolic type or a boolean type. You supplied the following constraint:
                    {constraint}"""
            ) from e

        if np.all(is_satisfied) or type(constraint) is not Unsolved:
            return bool(np.all(is_satisfied))

        # Determine if each element of the constraint is *almost* true. Values from a cache are a solution, where some
        # constraints are at their limits. IPOPT leaves these violated by up to 1e-4 (its default `constr_viol_tol`): its
        # stricter tolerance applies to the problem after its internal scaling.
        LHS_value, RHS_value = self._value_now(list(_get_sides(constraint)[1:]))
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
                description = entry.get("of_variable") or description  # A bound of a variable with a `name`
                if entry.get("name") is not None:
                    description = _name_in_list(entry["name"], entry["list_index"])
                if entry["role"] is not None:  # Then, this describes a variable.
                    description += f" ({entry['role']})"
                reason = _reason(entry.get("source"), entry.get("why"))
                violated.append(f"    `{description}` ({location})" + (f": {reason}" if reason else ""))

        if violated:
            raise _ViolatedParametricConstraint(
                "The problem is infeasible: these constraints contain no variables that the solver can change, and "
                "they do not hold for the values of the parameters and frozen variables in this call:\n"
                + "\n".join(violated)
                + "\nChange these values, or free some of the frozen variables. To solve anyway, use "
                "`Opti(ignore_violated_parametric_constraints=True)`. " + _MAPPING_HINT
            )

    def minimize(
        self,
        f: Scalar | dict[str, Scalar],
    ) -> None:
        """
        Set the objective function that the optimizer will attempt to minimize upon `Opti.solve()`.

        Parameters
        ----------
        f : Scalar | dict[str, Scalar]
            The objective: a scalar expression, typically a function of the optimization
            variables. Or a dictionary of named terms, whose sum is the objective, such as
            `{"sink": sink_rate, "build hours": 0.01 * hours}`: the reports then give each
            term's value and share (`sol.sensitivity_report()`, `sol.explain()`, records of
            `sol.save()`). Experimental: its names, arguments and results may change in any 5.x release.

            For best solver performance, scale the objective so that it is of order ~1 at the
            optimum (analogous to the guidance for the `scale` argument of `Opti.variable()`).

        Returns
        -------
        None
            Sets the objective in-place.
        """
        self._set_objective(f)
        self._maximize = False

    def maximize(
        self,
        f: Scalar | dict[str, Scalar],
    ) -> None:
        """
        Set the objective function that the optimizer will attempt to maximize upon `Opti.solve()`.

        See `Opti.minimize()` for details.

        Parameters
        ----------
        f : Scalar | dict[str, Scalar]
            The objective: a scalar expression, typically a function of the optimization
            variables, or a dictionary of named terms, whose sum is the objective.

        Returns
        -------
        None
            Sets the objective in-place.
        """
        self._set_objective(f)
        self._maximize = True

    def _set_objective(self, f: Scalar | dict[str, Scalar]) -> None:
        self._objective_terms = None
        if isinstance(f, dict):
            if not f or not all(isinstance(name, str) for name in f):
                raise TypeError("The terms of an objective are a dictionary of them by their names, which are texts.")
            terms = {}
            for name, term in f.items():
                term = _unsolved.record_tensor(as_array(term))
                if np.size(term) != 1:
                    raise ValueError(f"Each term of the objective is a single number, but {name!r} has the shape {np.shape(term)}.")
                terms[name] = np.reshape(term, ())
            f, self._objective_terms = sum(terms.values()), terms
        f = _unsolved.record_tensor(as_array(f))
        if np.size(f) != 1:
            raise ValueError(
                f"The objective must be a single number, but has the shape {np.shape(f)}: {f!r}"
            )
        self._objective = np.reshape(f, ())
        self._change_problem()

    @_options_by_name()
    def parameter(
        self,
        value: ArrayLike = 0.0,
        shape: int | Sequence[int] | None = None,
        *,
        name: str | None = None,
        _stacklevel: int = 1,
        n_params: int | None = None,
    ) -> Unsolved:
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
            `shape` parameter; see below.)

            For scalar parameters, your value should be a float:

            >>> opti = asb.Opti()
            >>> scalar_param = opti.parameter(value=5)
            >>> # Initializes a scalar parameter and sets its value to 5.

            For vector parameters, your value should be either:

            * a float, in which case you must pass the shape of the array as `shape`,
              otherwise a scalar parameter will be created:

              >>> opti = asb.Opti()
              >>> vector_param = opti.parameter(value=5, shape=10)
              >>> # Initializes a vector parameter of length 10, with all 10 elements set to
              >>> # a value of 5.

            * a NumPy ndarray, in which case each element will be set to the corresponding
              value in the given array:

              >>> opti = asb.Opti()
              >>> vector_param = opti.parameter(value=np.linspace(0, 5, 10))
              >>> # Initializes a vector parameter of length 10, with all 10 elements set to
              >>> # a value varying from 0 to 5.
        shape : int | Sequence[int] | None
            [Optional] The shape of the parameter, with any number of axes, as in NumPy's
            `np.full(shape, value)`; if not provided, it is the shape of `value`. The value is
            broadcast to it as NumPy would. For example:

            >>> opti = asb.Opti()
            >>> vector_param = opti.parameter(value=5, shape=10)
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
        n_params : int | None
            The old name of `shape`, for vectors only, which still works, with a `DeprecationWarning`.

        Returns
        -------
        Unsolved
            The parameter itself, an array with the shape of `value`, or `shape`. Use it as a NumPy array.
        """
        self._refuse_while_checking()
        shape = _renamed("`n_params`", "`shape`", n_params, shape)
        shape = np.shape(value) if shape is None else _onp.broadcast_shapes(shape)
        return self._add_parameter(
            _spread(value, shape), self._get_declaration(_stacklevel + 1), name
        )

    def _add_parameter(
        self, value: ArrayLike, declaration: tuple, name: str | None = None
    ) -> Unsolved:
        self._refuse_tensors(value)
        value = np.array(value, dtype=float)
        symbol = _unsolved.make_input(value, name or "parameter")
        _owners[symbol.node] = weakref.ref(self)
        name = None if name is None else self._scope + name
        self._parameters.append(_Input(symbol, value, declaration, name, scope=self._scope))
        self._stores[symbol.node] = value, lambda x, _: x
        return Unsolved(symbol.node)  # The user can change this one, as in `p[0] = 5`

    ### The values of variables and parameters

    @staticmethod
    def _refuse_tensors(value: Vectorizable) -> None:
        if _is_tensor(value):
            raise TypeError(
                "The value of a parameter is a number, without derivatives. Use the tensor itself in the formulas of the "
                "problem, in place of the parameter: then, the solution has derivatives by it."
            )

    def _assign(self, x: Unsolved, value: Vectorizable) -> None:
        """Set the values of variables, parameters or dual variables, or of some of their elements, such as `x[3]`."""
        x = as_array(x)
        nodes = _unsolved.in_order(x, is_done=self._stores.__contains__)
        if type(x) is not Unsolved or not all(map(self._is_selection, nodes)):
            if type(x) is Unsolved and any(
                i.node in _owners and _owners[i.node]() is not self for i in _unsolved.get_inputs(x)
            ):
                raise TypeError(
                    f"{x!r} is of another `Opti`, or of one that no longer exists: set its value there, or pass what "
                    "this `Opti`'s `variable()` or `parameter()` returned."
                )
            raise TypeError(
                f"To set a value or an initial guess, pass what `opti.variable()` or `opti.parameter()` returned, or some "
                f"elements of it, but not {x!r}."
            )

        ### Number the elements that it can consist of. NumPy says where each one goes.
        sources, numbers, end = (
            {x.node, *(i for n in nodes for i in n.inputs)},  # (A selection has no arrays in its kwargs)
            {},
            0,
        )
        for node in sources & self._stores.keys():
            start, end = end, end + np.size(node.value)
            numbers[node] = np.arange(start, end).reshape(np.shape(node.value))
        selected = np.ravel(_unsolved.evaluate(x, numbers)).astype(int)
        values = np.full(end, np.nan)
        values[selected] = np.ravel(np.get_value(_spread(value, x.shape)))
        for variable in self._variables:  # As for `init_guess`: a logarithm of a value of 0 or less is no guess
            if variable.is_log and variable.array is not None and variable.array.node in numbers:
                new = values[numbers[variable.array.node]][np.isin(numbers[variable.array.node], selected)]
                if np.any(new <= 0):
                    description, location = _describe_variable(variable)
                    raise ValueError(
                        f"The initial guess of the log-transformed variable {description} ({location}) must be positive, "
                        f"not {new[new <= 0].flat[0]:g}."
                    )
        self._changes_of_start += 1

        for node, own_numbers in numbers.items():
            is_selected = np.isin(own_numbers, selected)
            stored, to_stored = self._stores[node]
            stored[is_selected] = np.asarray(to_stored(values[own_numbers], self))[
                is_selected
            ]
            for variable in self._variables:
                if variable.value is stored:
                    variable.traced_value = None
        self._is_solved = False

    @staticmethod
    def _is_selection(node: _unsolved.Node) -> bool:
        """Return whether a step only moves elements of its arrays, without any numbers of its own."""
        if getattr(node.fn, "__name__", None) in ("concatenate", "stack"):
            return all(
                type(x) is _unsolved.Node or np.size(x) == 0 for x in node.args[0]
            )
        names = ("getitem", "reshape", "ravel", "transpose", "copy")
        return getattr(node.fn, "__name__", None) in names

    def set_value(self, x: Unsolved, value: Vectorizable) -> None:
        """Set the value of a parameter, or of some of its elements."""
        self._refuse_tensors(value)
        if _depends_on_variables(x):
            raise TypeError(
                "`opti.set_value()` is for parameters. For the initial guess of a variable, use `opti.set_initial()`; to keep "
                "a variable at a value, declare it with `freeze=True`."
            )
        self._assign(x, value)

    # A variable, or some of its elements, and its value
    @overload
    def set_initial(self, x: Unsolved, value: Vectorizable) -> None: ...

    # A whole start: a solution of this problem
    @overload
    def set_initial(
        self, x: "OptiSol", /, *, initialize_primals: bool = ..., initialize_duals: bool = ...
    ) -> None: ...

    # A whole start: a checkpoint or record file, a dictionary of initial guesses by label, or a row of a table
    @overload
    def set_initial(
        self,
        x: "str | Path | dict[str, Any] | pd.Series",
        /,
        *,
        initialize_primals: bool = ...,
        initialize_duals: bool = ...,
        verbose: bool = ...,
    ) -> None: ...

    def set_initial(
        self,
        x: "Unsolved | OptiSol | str | Path | dict[str, Any] | pd.Series",
        value: Vectorizable | None = None,
        *,
        initialize_primals: bool = True,
        initialize_duals: bool = False,
        verbose: bool = False,
    ) -> None:
        """
        Set the initial guess: of a variable, or some of its elements, with `opti.set_initial(x, value)`; or the whole
        start, with one argument:

        * `opti.set_initial(sol)`: the variables of a solution, perhaps with other parameter values, such as to start
          the next solve from it. Of this `Opti`, each variable and constraint that the solution has takes its value (one
          made since keeps its own); of another `Opti`, they are taken in order where all have the same labels and
          shapes, as the same script makes them, and otherwise found by label, as from a record (below).
        * `opti.set_initial(path)`: an iterate that `opti.solve(checkpoint=path)` saved, or a record of `sol.save()`,
          for example to resume a solve that stopped when the computer ran out of memory; also a dictionary of initial
          guesses by label, or a row of `asb.load_records()` as it is, `table.loc[i]` (its variables, without those
          that its record has not).

        Given before the model is built, as the first line after `opti = asb.Opti()`, a whole start is for the variables
        made afterwards too: each one starts there as it is made, so that the model makes its choices there, also those
        of the unknowns that `Trim` and other analyses add. So, to solve again from a solution, as after the warning of
        choices made at the initial guess, build the problem again with `opti.set_initial(sol, initialize_duals=True)`
        first, or in a script, `sol.save(path)` and then `opti.set_initial(path, initialize_duals=True)` first. The
        variables that exist already take theirs as after the build (below). Each one made afterwards is found by its
        label, also one made more than once by its count ("... #2"), as the same script makes them; one without a name
        whose line moved, by its code and file and its count among those of the same (in a notebook, by its code
        alone), where the start has that many; and one with a name or a scope as below. A name is found whatever else changes. Its
        `init_guess` then sets only its scale; a value of 0 or less is not known for a log-transformed one, and a frozen
        variable keeps its value. When the next solve begins, the constraints made since take their duals, found in the
        same way, and if the start fitted no variable, the solve raises the error below (and so does each one until you
        give another start).

        A whole start, with `initialize_duals=True`, also sets the dual variables, and then the following solves start
        from these too. This saves iterations if the new solution is close to the start, as in a fine sweep. If it is
        not, the solve can fail, or end in a worse optimum. A checkpoint does not restore the rest of the solver's state
        at that iterate, such as its barrier parameter or the memory of L-BFGS, so a resumed solve takes other steps,
        and usually more iterations, than one that was not interrupted.

        In a checkpoint or a record, the variables and the constraints are found by their labels: a `name`, such as
        `"twist"` or `"LD_min"`, or else the code and where it is, such as `"span (design.py:12)"`, each after the scopes
        of `Opti.named()` that it is in, as in `"envelope[speed_ratio=1.7]/alpha_deg"`. If some labels differ, as after
        an edit of the script above them or in a notebook whose kernel restarted, but the file has as many of them,
        made in the same order and of the same shapes, they are found by that order, with a warning that lists the old
        and the new labels. (Not where two names differ: these are other variables.)

        Otherwise, the start is fitted to this problem, as after a change of the study, by name alone:

        * A variable with a `name`, or in a scope of `Opti.named()`, takes the start of the one of the same label but for
          the numbers of its scopes, and with the same texts, such as `case="turn"`. Never by a count or an order: a
          variable without either keeps your guess, and so does a label made more than once ("... #2"), here or there,
          as by a helper or a loop outside of a scope. Give such variables a `name`.
        * If the numbers of its scopes differ, as for a new speed ratio of 1.7, its start is interpolated linearly between
          the nearest ones of the file on both sides of the first such number, and held at the ends.
        * Along its named `axes`, as for other stations, the start is interpolated linearly in the coordinates, and
          held at the ends; with texts as coordinates, matched by label (a new one keeps your guess).
        * Interpolation is in the units that the solver sees, but for the `scale`: in the logarithm, for a
          log-transformed variable.
        * Other variables keep your initial guess. The dual variables are set only for the constraints with a `name` or a
          scope of the same label and size, made once, and the others keep theirs.

        With `verbose`, this prints what was copied, interpolated, kept, and left out (in the file, but not in this
        problem). If nothing fits, or no constraint has a name or a scope for the duals, this raises an error that names
        what differs, as for problems without names before. All of this is checked before any value
        changes, so after an error, the initial guess is as it was.

        Parameters
        ----------
        x : Unsolved | OptiSol | str | Path | dict[str, Any] | pandas.Series
            A variable, or some of its elements, such as `x[2:]`; or a whole start: a solution, a checkpoint or record
            file, a dictionary of initial guesses by label (in your units), or a row of `asb.load_records()`, or its
            "variables".
        value : Vectorizable | None
            For a variable: its initial guess, an array of its shape or a number for all elements. Not for a whole start.
        initialize_primals : bool
            For a whole start: if True, sets the initial values of the variables. From a checkpoint, where the scale of a
            variable is the same as when it was saved, its values are the solver's own numbers, bit for bit.
        initialize_duals : bool
            For a whole start: if True, also sets the initial values of the dual variables of the constraints.
        verbose : bool
            For a checkpoint: if True, prints what was copied, interpolated, kept, and left out, if the start was fitted
            to this problem.

        Examples
        --------
        >>> import tempfile
        >>> path = f"{tempfile.mkdtemp()}/run.npz"
        >>> def solve(stations):
        ...     opti = asb.Opti()
        ...     eta = np.linspace(0, 1, stations)
        ...     twist = opti.variable(init_guess=np.zeros(stations), scale=1, name="twist", axes={"station": eta})
        ...     opti.minimize(np.sum((twist - 4 * eta) ** 2))
        ...     return opti
        >>> solve(9).solve(verbose=False).save(path)
        >>> opti = solve(11)  # More stations
        >>> opti.set_initial(path, verbose=True)  # Interpolated along them
        """
        if isinstance(x, OptiSol):
            if value is not None or verbose:
                raise TypeError("`opti.set_initial(sol)` takes a solution alone, without a value or `verbose`.")
            self._start = None
            self._set_initial_from_sol(x, initialize_primals, initialize_duals)
        elif isinstance(x, (str, Path, dict)) or _is_row(x):
            if value is not None:
                raise TypeError("`opti.set_initial(path)` takes a checkpoint, record or dictionary alone, without a value.")
            path = cast("str | Path | dict[str, Any] | pd.Series", x)
            self._start = None
            self._start_from(*self._read_start(path, initialize_duals), initialize_primals, initialize_duals, verbose)
        elif value is None:
            raise TypeError(
                "`opti.set_initial(x, value)` needs a value for a variable. A whole start, alone, is a solution, a "
                "checkpoint or record file, a dictionary of initial guesses by label, or a row of `asb.load_records()`."
            )
        else:
            self._assign(cast(Unsolved, x), value)

    def _get_values(self, inputs: Sequence[_Input]) -> Values:
        return {i.symbol.node: i.value.copy() for i in inputs}

    def initial(self) -> "OptiSol":
        """Return the point where the solver would start. For example, `opti.initial()(x)` is the initial guess of `x`."""
        duals = [c.dual.node for c in self._constraints]
        return OptiSol(
            self,
            _values={
                **self._get_values(self._variables),
                **self._get_values(self._parameters),
                **{node: self._stores[node][0].copy() for node in duals},
            },
        )

    @contextlib.contextmanager
    def _keeping_initial(self) -> Generator[None, None, None]:
        """
        Let a start given to a solve or a sweep hold for it only: afterwards, also after an error or Ctrl-C, the initial
        guesses of the variables and of the dual variables are as before, and so is whether solves start from the duals.
        """
        variables = [(v, v.value.copy(), v.traced_value) for v in self._variables]
        duals = [(stored, stored.copy()) for stored in (self._stores[c.dual.node][0] for c in self._constraints)]
        warm_start_duals = self._warm_start_duals
        try:
            yield
        finally:
            for v, value, traced_value in variables:
                if not _onp.array_equal(v.value, value, equal_nan=True):
                    self._changes_of_start += 1
                v.value[...], v.traced_value = value, traced_value
            for stored, value in duals:
                stored[...] = value
            self._warm_start_duals = warm_start_duals

    # As `OptiSol.__call__()`: an unknown, or a container that may hold some, gives values; anything else, such as an
    # airplane, a copy of its type
    @overload
    def value(
        self,
        x: Unsolved | list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any] | dict[Any, Any] | None,
        at: "OptiSol | None" = None,
    ) -> Any: ...

    @overload
    def value(self, x: _T, at: "OptiSol | None" = None) -> _T: ...

    def value(self, x: Any, at: "OptiSol | None" = None) -> Any:
        """
        Return the value of `x` at the point where the solver is, as `sol(x)` does: also of a list, a dictionary or an
        object such as an airplane, as a copy with values.

        The point is, by one rule, the newest one of the solver:

        * during `opti.solve()`, as in its `callback`: the newest iterate;
        * after a solve: where it ended, whether it converged or failed (or the newest iterate, if the callback raised
          an error or Ctrl-C or an error of the model stopped it; without a callback or checkpoint the newest iterate
          is not known, so the point is the start of the interrupted solve, with 0 iterations);
        * after `opti.solve_multistart()`: the best optimum that it found, with one process or several;
        * before any solve: the initial guess, `opti.initial()`.

        The statistics, `opti.stats()`, are those of the same point: during a solve, of the solve so far.

        Inside `jax.jit()`, where JAX traces a solve, there are no values yet: this raises, and `sol(x)` gives them.

        Parameters have the values that the solver used for that point: after a solve, those of that solve, also if
        `opti.set_value()` changed them since (`opti.initial()` has the new ones). The point stays where the solver was
        when the problem changes after a solve, such as by a new constraint: a variable added since has its initial guess.

        `at` gives the value at another point instead, such as `opti.value(x, at=opti.initial())`.
        """
        return (self._point() if at is None else at).value(x)

    def _point(self) -> "OptiSol":
        """The point where the solver is or was last, with its statistics, if any: see `value()`."""
        if self._solve_is_traced or any(
            v.traced_value is not None and v.symbol.node not in self._newest_values for v in self._variables
        ):
            raise _unsolved.NoValueYet(
                "JAX traces this, as in `jax.jit()`, so the solver has no values yet: use `sol(x)`, where `sol` is what "
                "`opti.solve()` returned."
            )
        point = OptiSol(self, _values={**self.initial()._values, **self._newest_values}, _stats=self._newest_stats)
        if self._newest_held_unused is not None and self._newest_held_unused[0] is self._newest_values:
            point._held_unused = self._newest_held_unused[1]  # (Not of an iterate, as in a callback)
        return point

    def stats(self) -> dict[str, Any]:
        """`sol.stats()` of the point where the solver is or was last (see `value()`), such as after a failed solve."""
        return self._point().stats()

    @property
    def success(self) -> bool:
        """`sol.success` of the point where the solver is or was last (see `value()`): during a solve, False."""
        return self._point().success

    @property
    def status(
        self,
    ) -> Literal["converged", "acceptable", "iteration_limit", "time_limit", "infeasible", "failed", "running", "interrupted"]:
        """
        `sol.status` of the point where the solver is or was last (see `value()`): during a solve, "running"; after one
        that a callback's error, an error of the model or Ctrl-C stopped, "interrupted" (without a callback or
        checkpoint, at the start of that solve, since its newest iterate is not known).
        """
        return self._point().status

    @property
    def iterations(self) -> int:
        """`sol.iterations` of the point where the solver is or was last (see `value()`): during a solve, so far."""
        return self._point().iterations

    @property
    def best_iteration(self) -> int | None:
        """`sol.best_iteration` of the point where the solver is or was last (see `value()`)."""
        return self._point().best_iteration

    @property
    def objective(self) -> Any:
        """`sol.objective` of the point where the solver is or was last (see `value()`), as `opti.value(f)`."""
        return self._point().objective

    @property
    def violation(self) -> _Report:
        """`sol.violation` of the point where the solver is or was last (see `value()`): the largest violation."""
        return self._point().violation

    @_options_by_name()
    def infeasibilities(self, of: Any = None, *, tol: float = 1e-3) -> _Report:
        """`sol.infeasibilities()` of the point where the solver is or was last (see `value()`)."""
        return self._point().infeasibilities(of, tol=tol)

    @_options_by_name()
    def show_infeasibilities(self, *, tol: float = 1e-3) -> None:
        """`sol.show_infeasibilities()` of the point where the solver is or was last (see `value()`)."""
        self._point().show_infeasibilities(tol=tol)

    def validity_report(self) -> _Report:
        """`sol.validity_report()` of the point where the solver is or was last (see `value()`)."""
        return self._point().validity_report()

    def explain(
        self, variable: Vectorizable, states: Sequence[Vectorizable] | None = None
    ) -> _Explanation:
        """
        `sol.explain()` of the point where the solver is or was last (see `value()`): what sets a variable there. Where
        the solver did not converge, the multipliers are fitted.

        Experimental: its names, arguments and results may change in any 5.x release.
        """
        return self._point().explain(variable, states)

    def _value_now(self, x: Any) -> Any:
        """
        Return the value of an expression of parameters, with their present values. An expression of variables has none:
        this raises a `RuntimeError`, before a solve as after one.
        """
        return OptiSol(self, _values=self._get_values(self._parameters))(x)

    @property
    def debug(self) -> "_Debug":
        """
        The point where the solver is or was last, also if it failed; before the first solve, the initial guess.

        .. deprecated::
            `opti.value(x)`, `opti.stats()`, `opti.explain()` and the others give the same, at the same point.
        """
        import warnings

        from aerosandbox.common import _user_stacklevel

        warnings.warn(
            "`opti.debug` is deprecated, and works until version 6: `opti.value(x)` is `opti.debug.value(x)`, and "
            "`opti.stats()`, `opti.explain()`, `opti.violation`, `opti.show_infeasibilities()` and `opti.validity_report()` "
            "are those of `opti.debug`."
            + guide(),
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        point = self._point()
        debug = _Debug(self, _values=point._values, _stats=point._stats)
        debug._held_unused = point._held_unused
        return debug

    def dual(self, constraint: Unsolved | str) -> Any:
        """
        Return the dual variable of a constraint, as `subject_to()` does. Then, `sol()` gives its value.

        `constraint` is the comparison that was given to `subject_to()`, or the `name` that it was given, such as
        `opti.dual("LD_min")`: then, this is what that call returned (for a list, a list of dual variables).
        """
        if isinstance(constraint, str):
            if constraint not in self._named_duals:
                raise KeyError(
                    f"No constraint is named {constraint!r}. The names are: {', '.join(map(repr, self._named_duals))}."
                )
            return self._named_duals[constraint]
        for c in self._constraints:
            if c.comparison is as_array(constraint).node:
                return c.user_dual
        raise ValueError(f"{constraint!r} is not a constraint of this problem.")

    def __dir__(self) -> list[str]:
        """Without the names that will go (`debug`, and those of version 4), which warn when read."""
        return [name for name in without_old_members(self, super().__dir__()) if name != "debug"]

    def __copy__(self) -> None:
        raise TypeError(
            "A copy of an `Opti` would share its constraints with the original. Make the problem again, for example in a "
            "function that returns it."
        )

    def _refuse_copy(self, how: str) -> None:
        """Raise an error if the problem has anything in it: a copy of it would copy the whole problem."""
        if self._variables or self._parameters or self._constraints or self._requirements:
            raise TypeError(
                f"{how} of an `Opti`, or of something in its problem, such as an analysis made with its variables, "
                "would copy the whole problem. For a copy in the same problem, use the object's `copy()`; for another "
                "problem, make it again, for example in a function that returns it."
            )

    def __deepcopy__(self, memo: dict) -> "Opti":
        self._refuse_copy("`copy.deepcopy()`")
        new = object.__new__(type(self))  # An empty problem, as before: all of it copied
        memo[id(self)] = new
        new.__dict__.update(copy.deepcopy(self.__dict__, memo))
        return new

    def __reduce_ex__(self, protocol: SupportsIndex) -> Any:
        self._refuse_copy("`pickle`")
        return super().__reduce_ex__(protocol)

    @staticmethod
    def bounded(lower: Vectorizable, x: Unsolved, upper: Vectorizable) -> Unsolved:
        """Return the constraint `lower <= x <= upper`."""
        return np.logical_and(np.less_equal(lower, x), np.less_equal(x, upper))

    ### The whole problem, as vectors

    def _change_problem(self) -> None:
        self._problem_so_far = self._engine = None
        self._is_solved = False
        self._wholes, self._evaluators = {}, {}
        self._steps_of_problem = None

    def _whole(self, name: str, arrays: Callable[[], Sequence]) -> Unsolved | np.ndarray:
        """
        Return all elements of some arrays of the problem, one after the other: until the problem changes, arrays of the
        same node, so that evaluating it again, as a callback does in each iteration, needs no new graph.
        """
        if name not in self._wholes:
            whole = _flatten(arrays())
            if not is_unsolved(whole):
                return whole  # NumPy's, which the user may change
            self._wholes[name] = whole
        return Unsolved(self._wholes[name].node)  # Its own: `x[0] = 1` or `x.fill(1)` changes only it

    def _is_outer(self, node: _unsolved.Node) -> bool:
        """
        Whether an input of the problem is an unknown of an outer problem: of `np.gradient_of()` or `np.jacobian_of()`, or,
        while one of these runs, a variable or parameter of another `Opti` that exists: then this problem is part of the
        function that it differentiates. Its solution is then a function of these, with derivatives by them (see
        `_outer_inputs()`). Otherwise, a variable of another `Opti` is an error, since it is usually a mistake: one
        problem built with the variables of another.
        """
        if _unsolved.stands_for_value(node):
            return True
        if not _unsolved._differentiating:
            return False
        owner = _owners[node]() if node in _owners else self
        return owner is not None and owner is not self

    def _outer_inputs(self, problem: Problem) -> list[Unsolved]:
        """
        The parameters of a problem that are unknowns of an outer problem (see `_is_outer()`). A solve solves at their
        values, and gives a solution with derivatives by them, whose values come from a solve again wherever the outer
        problem takes other values: at each of its iterates, starting from the solution before (see `_differentiate()`).
        """
        return [p for p in problem.parameters if not p.node.library and self._is_outer(p.node)]

    @property
    def _problem(self) -> Problem[_Constraint]:
        """The problem in the form that an engine solves."""
        if self._problem_so_far is None:
            f = -1 * self._objective if self._maximize else self._objective
            constraints = list(self._constraints)
            parts = [[c.g, c.lower, c.upper] for c in constraints]
            used = {x.node: x for x in _unsolved.get_inputs([f, parts])}
            variables, parameters = [
                [i.symbol for i in own if used.pop(i.symbol.node, None) is not None]
                for own in (self._variables, self._parameters)
            ]
            # Arrays of PyTorch and JAX, inputs that stand for their values (see `_unsolved.make_fixed()`), and unknowns of an
            # outer problem: of `np.gradient_of()` and of another `Opti`, which are parameters here (see `_outer_inputs()`)
            tensors = [
                x
                for x in used.values()
                if x.node.library or _unsolved.is_fixed(x.node) or self._is_outer(x.node)
            ]
            if len(tensors) < len(used):
                foreign = [x for x in used.values() if x not in tensors]
                # By the `Opti` that each belongs to: None if it no longer exists, and `self` if it belongs to none
                owners = [_owners[x.node]() if x.node in _owners else self for x in foreign]
                advice = (
                    ". Substitute its solution first (`sol(x)`, e.g. `sol(airplane)`), or keep that `Opti` and pass it "
                    "(`opti=`)."
                )
                for kind, is_kind, ending in [
                    ("{} of an `Opti` that no longer exists", lambda owner: owner is None, advice),
                    ("{} of another `Opti`", lambda owner: owner is not None and owner is not self, advice),
                    ("something that does not belong to this `Opti`", lambda owner: owner is self, ""),
                ]:
                    chosen = [x for x, owner in zip(foreign, owners) if is_kind(owner)]
                    if chosen:
                        are_variables = {x.node.is_variable for x in chosen}
                        names = {True: "variables", False: "parameters"}
                        kind = kind.format(" and ".join(names[b] for b in (True, False) if b in are_variables))
                        raise ValueError(
                            f"The objective or a constraint depends on {kind}: " + ", ".join(map(repr, chosen)) + ending
                        )
            self._problem_so_far = Problem(
                variables, parameters + tensors, f, constraints
            )
        return self._problem_so_far

    x = property(lambda self: self._whole("x", lambda: self._problem.variables), doc="All variables that the problem depends on, as the solver sees them: scaled. A variable that neither the objective nor any constraint uses is not in it." + _SOLVER_SIDE)  # fmt: skip
    p = property(
        lambda self: self._whole("p", lambda: self._problem.parameters),
        doc="All parameters that the problem depends on. A parameter that neither the objective nor any constraint uses is not in it." + _SOLVER_SIDE,
    )
    f = property(lambda self: self._problem.f, doc="What the solver minimizes." + _SOLVER_SIDE)
    g = property(
        lambda self: self._whole("g", lambda: [c.g for c in self._constraints]),
        doc="All constraints: `lbg <= g <= ubg`." + _SOLVER_SIDE,
    )
    lbg = property(
        lambda self: self._whole("lbg", lambda: [c.lower for c in self._constraints]),
        doc="The lower limits of `g`." + _SOLVER_SIDE,
    )
    ubg = property(
        lambda self: self._whole("ubg", lambda: [c.upper for c in self._constraints]),
        doc="The upper limits of `g`." + _SOLVER_SIDE,
    )
    lam_g = property(
        lambda self: self._whole("lam_g", lambda: [c.dual for c in self._constraints]),
        doc="The dual variables of `g`." + _SOLVER_SIDE,
    )
    nx = property(
        lambda self: sum(x.size for x in self._problem.variables),
        doc="The size of `x`." + _SOLVER_SIDE,
    )
    ng = property(
        lambda self: sum(c.g.size for c in self._constraints), doc="The size of `g`." + _SOLVER_SIDE
    )

    def __getattr__(self, name: str):
        """
        Say what to use instead of the methods of `casadi.Opti`, which `Opti` inherited before version 5.
        """
        advice = {
            "solver": "Pass the settings to `opti.solve(tolerance=1e-6)`.",
            "callback": "Pass the function to `opti.solve(callback=...)`.",
            "np": "Use `opti.p.size`.",
            "advanced": "Use `opti.x`, `opti.f`, `opti.g` and `opti.casadi()`.",
            "value_variables": "Use `opti.initial()` for the initial guess, or `sol(x)`.",
            "value_parameters": "Use `opti.initial()(p)` for the present value of a parameter `p`.",
            "return_status": "Use `opti.stats()['return_status']` for IPOPT's word, such as 'Solve_Succeeded', or `opti.status` "
            "for AeroSandbox's own, such as 'converged' (also `sol.stats()` and `sol.status`).",
            "solve_limited": "Use `opti.solve(on_failure='last')`.",
            "to_function": "Write a function that returns `opti.solve({p: value})(x)`.",
            "copy": "Make the problem again, for example in a function that returns it.",
            "set_domain": "IPOPT has no integer variables: solve once for each integer, as with `opti.solve_sweep()`.",
        }.get(name)
        _property_error(self, name)
        message = f"`Opti` has no attribute `{name}`."
        if advice:
            message += f" Before version 5, this was CasADi's. {advice}"
        error = AttributeError(message, name=name, obj=self)
        raise error if name.startswith("_") else with_guide(error)

    def casadi(self, x: Vectorizable):
        """
        Return an array as a matrix of CasADi, for what only CasADi can do. See `array()` for the way back.

        This shows the solver's side, and may change with the solver in any 5.x release.
        """
        import casadi as cas

        return cas.MX(load_casadi_engine().export(x))

    def array(self, expression) -> Unsolved:
        """Return an expression of CasADi as an array. With one column, it has one dimension; with one element, none."""
        return as_array(expression)

    def _set_parameters(
        self, parameter_mapping: dict[Unsolved, Vectorizable] | None
    ) -> None:
        """Set the parameters to these values, and those of frozen variables to the ones from the cache, if asked for."""
        if parameter_mapping is None:
            parameter_mapping = {}

        ### If you're loading frozen variables from cache, do it here:
        if self.load_frozen_variables_from_cache:
            solution_dict = self._get_solution_dict_from_cache()

            for category in [c for c in self.variables_categorized if self._freezes(c)]:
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
                    if not _is_unknown(var):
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
                    if var.node not in self._manually_frozen:  # (A value given for it here holds over the cache's)
                        parameter_mapping = {var: val, **parameter_mapping}

        ### Map any parameters to needed values
        for k, v in parameter_mapping.items():
            if not _is_unknown(k):
                raise TypeError(
                    f"All keys in `parameter_mapping` must be parameters; you gave an object of type '{type(k).__name__}'.\n"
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

            self.set_value(k, v)

    @_options_by_name(
        "max_iter", "max_runtime", "callback", "verbose", "jit", "detect_simple_bounds", "expand", "options", "on_failure",
        "tolerance", "exact_hessian",
    )
    @_restores_parameters
    def solve(
        self,
        parameter_mapping: dict[Unsolved, Vectorizable] | None = None,
        *,
        max_iter: int = 1000,
        max_runtime: float = 1e20,
        tolerance: float = _TOLERANCE,
        exact_hessian: bool = True,
        callback: Callable[[int], Any] | None = None,
        verbose: bool = True,
        jit: bool = False,
        detect_simple_bounds: bool = False,
        expand: bool = False,
        options: dict[str, Any] | None = None,
        on_failure: _OnFailure = "raise",
        feasibility_tolerance: float | None = None,
        acceptable: dict[str, float] | None = None,
        warm_start: "OptiSol | None" = None,
        checkpoint: str | Path | None = None,
        checkpoint_every: int = 25,
        auto_scale: bool = False,
        behavior_on_failure: Literal["raise", "return_last", "return_best"] | None = None,
    ) -> "OptiSol":
        """
        Solve the optimization problem with IPOPT.

        Parameters
        ----------
        parameter_mapping : dict[Unsolved, Vectorizable] | None
            [Optional] Allows you to specify values for parameters. Dictionary where the key
            is the parameter and the value is the value to be set to. (For a vector parameter,
            this is an array, or a scalar for all elements.) These hold only for this solve and
            its solution. To change a parameter for good, use `opti.set_value()`.

            Example:

            >>> opti = asb.Opti()
            >>> x = opti.variable(init_guess=10)
            >>> p = opti.parameter()
            >>> opti.minimize(x ** 2)
            >>> opti.subject_to(x >= p)
            >>> sol = opti.solve(
            >>>     {
            >>>         p: 5 # Solves with a value of 5 for the parameter p.
            >>>     }
            >>> )
        max_iter : int
            [Optional] The maximum number of iterations allowed before giving up.
        max_runtime : float
            [Optional] Gives the maximum allowable runtime before giving up, in seconds. The solver
            looks at the clock after each iteration, so a slow model, such as an analysis that solves its
            own problem inside `np.gradient_of()`, can run past it by an iteration. (Before AeroSandbox
            4.4, only processor time counted.)
        tolerance : float
            [Optional] The relative tolerance of the solver: IPOPT's `tol`, which applies to the
            largest error of the optimality conditions of the scaled problem. Smaller values take
            more iterations. Constraints can still be violated by about 1e-8 relative to their
            limits, which IPOPT relaxes by that much.
        exact_hessian : bool
            [Optional] If False, the solver approximates the second derivatives from the change of
            the first ones (limited-memory BFGS). This usually takes more iterations, but each is
            faster: worth it if second derivatives are slow, such as those of a black box with
            finite differences, or not needed, as for solving equations.
        callback : Callable[[int], Any] | None
            [Optional] A function to be called at each iteration of the optimization
            algorithm. Useful for printing progress or displaying intermediate results.

            The callback function `func` should have the syntax `func(iteration_number)`,
            where `iteration_number` is an integer corresponding to the current iteration
            number. In order to access intermediate quantities of optimization variables
            (e.g., for plotting), use `opti.value(x)`: in a callback, it gives the value of `x`
            at the newest iterate. There, `opti.stats()` describes the solve so far: its
            `opti.iterations`, the objective of each iteration (`["iterations"]["obj"]`), the
            largest violation ("violation"), and `opti.status`, "running". If the callback raises
            an error, or Ctrl-C stops the solve, the newest iterate stays, with `opti.status`
            "interrupted".
        verbose : bool
            Controls the verbosity of the solver. If True, IPOPT will print its progress to
            the console, and CasADi warns if a value of the model is invalid (NaN or infinite).
        jit : bool
            [Optional] If True, the optimization problem will be compiled to C++ and then
            JIT-compiled using the CasADi JIT compiler. This can lead to significant
            speedups, but may also lead to unexpected behavior, and may not work on all
            platforms. This has no effect, with a warning, if the problem contains a function of
            Python: a `black_box()`, or NeuralFoil, which runs in fast NumPy code. These cannot be
            compiled to C++. (For the same reason, such a problem fails with a compiler error if
            you pass `options={"jit": True}` instead.) Compiling takes seconds to minutes, once per
            problem, so it pays off for many solves of the same problem, as in a sweep.
            This shows the solver's side, and may change with the solver in any 5.x release.
        detect_simple_bounds : bool
            [Optional] If True, IPOPT gets each element of a constraint that is a positive
            multiple of one element of a variable, with limits that are numbers, such as
            `x >= 0.1`, `x[2:] <= 10` or a variable's `lower`, as a bound of that
            variable instead of a constraint, which is faster. IPOPT then moves an initial
            guess on or beyond such a bound slightly inside it. Not equalities, limits that
            depend on parameters, or elements whose bounds meet or cross; and a constraint of
            which any element is not such a multiple stays a constraint in all its elements.
            Duals are those of the constraints as written, either way; where two constraints
            bound the same element, their sum is, and how it is shared may differ.
            This shows the solver's side, and may change with the solver in any 5.x release.
        expand : bool
            [Optional] If True, the problem is rewritten into CasADi's scalar form (`SX`) before it
            solves: CasADi's option `expand`. Steps that have no such form, linear solves (as in
            `np.linalg.solve()`), `black_box()` and NeuralFoil, stay as they are, and all around them
            is expanded. It pays off for models of many steps on single numbers, such as a loop over
            the elements of a variable: 4 to 13 times faster per iteration on two such problems. For
            models of whole arrays, as AeroSandbox's analyses are, it is slower: 1.6 to 5 times per
            iteration on a trajectory, a `VortexLatticeMethod` and an `AeroBuildup`. Building takes
            longer, too. So time a solve with it before you keep it.
            This shows the solver's side, and may change with the solver in any 5.x release.
        options : dict | None
            [Optional] The escape hatch: options that go to the engine unchanged, and override the
            arguments above. The engine is CasADi's `nlpsol()` with IPOPT, whose own options begin
            with `ipopt.`, such as `{"ipopt.mu_strategy": "monotone"}`, which is worth a try if a
            solve fails, or if you optimize the shape of an airfoil. See the IPOPT documentation for
            a list of them. Code that uses them depends on the engine, so prefer the arguments here:
            these show the solver's side, and may change with the solver in any 5.x release.
        on_failure : Literal["raise", "last", "best"]
            [Optional] What should we do if the optimization fails? Options are:

            * "raise": Raise an exception, an `Opti.SolveError` (a `RuntimeError`). This is the default
              behavior.

            * "last": Returns the solution from the last iteration, and raises a
              warning.

              NOTE: The returned solution may not be feasible! (It also may not be optimal.)

            * "best": Returns, with a warning, the iterate of least objective among those
              whose largest constraint violation is at most `feasibility_tolerance`, unless the
              last one is as good. This is for solves that wander off a good point, as L-BFGS
              (`exact_hessian=False`) can near an optimum. The solver's own iterates are
              compared, so this evaluates nothing more. If no iterate is feasible, this returns
              the last one. `sol.best_iteration` says which iterate it is, if not the
              last; `sol.violation` gives its largest violation, and `opti.value()` is at this
              point, too.
        feasibility_tolerance : float | None
            [Optional] For `on_failure="best"` only (otherwise, giving it is an error): the largest
            violation of a constraint that an iterate may have: the violation divided by the
            constraint's `scale`, also with `auto_scale` (whose own sizes the solver
            sees, not this). So with `auto_scale`, an iterate that IPOPT finds feasible may still
            exceed it on a large constraint. By default, IPOPT's `constr_viol_tol` (1e-4).
            `sol.violation["scaled"]` is in the same units.
        acceptable : dict[str, float] | None
            [Optional] When the solver may stop short of `tolerance`, at an "acceptable" point:
            once this many iterations in a row met all of these looser tolerances. Its status is
            then "acceptable" (IPOPT's "Solved_To_Acceptable_Level"), which counts as a success. Its keys, all
            optional (IPOPT's defaults in brackets):

            * "tolerance": the looser `tolerance` [1e-6].
            * "iterations": how many iterations in a row [15]; 0 turns this stop off.
            * "objective_change": the largest relative change of the objective in one iteration [inf].
            * "violation": the largest violation of a constraint, as for `feasibility_tolerance` [1e-2].

            Example, for a solve whose second derivatives are approximated, which reaches an
            optimum's objective and then sits about it: `acceptable=dict(tolerance=5e-2,
            iterations=15, objective_change=1e-4)`.
        warm_start : OptiSol | None
            [Optional] Start from this solution (possibly with other parameter values, or of a problem
            that has changed since): from its variables and dual variables, as `opti.set_initial(sol,
            initialize_duals=True)` sets them, but for this solve only: afterwards, also after an
            error or Ctrl-C, the initial guess is as before. The solver moves this start off the bounds by only
            1e-9, so that it stays at the point it is given rather than moving inside first. (IPOPT:
            `warm_start_init_point` and the `warm_start_*_push` options, the same for every warm
            start, so that the solver is not built again.) The barrier parameter starts as IPOPT's
            adaptive strategy chooses it, from the point.

            For example, a quick solve with approximated second derivatives, then a polish with
            exact ones, kept only if it is better:

            >>> rough = opti.solve(exact_hessian=False, acceptable=dict(tolerance=5e-2, objective_change=1e-4),
            >>>                    on_failure="best", feasibility_tolerance=1e-3)
            >>> polished = opti.solve(warm_start=rough, max_iter=200, on_failure="best",
            >>>                       feasibility_tolerance=1e-3)
            >>> is_better = polished.success or (
            >>>     polished(opti.f) < rough(opti.f) and polished.violation["scaled"] <= 1e-3
            >>> )
            >>> sol = polished if is_better else rough
        checkpoint : str | Path | None
            [Optional] A file (`.npz`, added to a name without it) where the iterate is saved every `checkpoint_every`
            iterations, from iteration 0 on, and once more where the solve ends, as it is or fails
            (also a solve that JAX traces, when it runs), each time over the last one.
            `opti.set_initial(path)` resumes from it; `numpy.load()` reads it. Its arrays:

            * The values of each variable in your units, named by the variable and where it was
              declared, such as `"span (design.py:12)"` (`"... #2"` for the second one declared
              there), and as the solver sees them, under `"span (design.py:12) [solver]"`.
            * `"variables"`: these names, in the order in which the variables were made.
            * `"duals [solver]"`: the dual variables of all constraints, one after the other, as the
              solver sees them; `"dual sizes"`: the size of each constraint; and `"constraints"`:
              their labels, by their `name` or their code and where they were declared, such as
              `"LD_min (design.py:40)"`.
            * `"iteration"`: the number of the iterate.

            It is written to a temporary file, which is synced to the disk and then replaces the
            file, so that an interrupted write or a crash leaves the last complete one.
        checkpoint_every : int
            [Optional] How many iterations apart the checkpoints are.
        auto_scale : bool
            [Optional] If True, AeroSandbox scales the problem for the solver itself, at the start
            of each solve, from the derivatives at the initial guess:

            * Each constraint (each element) is divided by its size: the largest of its steepest
              slope, per unit of the variables' `scale`, its limit, and for an equality its value
              at the start. This brings every constraint's slope to at most 1, also those far below
              1, which IPOPT's own scaling never enlarges. One with no slope at the start stays.
            * A variable declared with no `scale`, an initial guess of 0 and no `log_transform`,
              about whose size nothing is known, gets a unit: from its bounds (constraints on it
              alone), else the change that moves some constraint by its size. Other variables
              keep their `scale`.
            * The objective is only ever shrunk, to a slope of at most 1.

            Try it when a solve fails or stops at "Solved_To_Acceptable_Level" on a problem
            whose constraints differ in size by orders of magnitude, or with variables declared
            without a guess. `print(opti.check())` shows what it would do. A constraint then
            counts as met within `tolerance` of its own size, not absolutely: a stress limit of
            380e6 Pa may be off by 1e-8 of that, 4 Pa. Results, the dual variables, `sol.violation`
            and `feasibility_tolerance` stay in your units, as without it. The sizes are numbers
            of each solve, so a solve with other parameter values or a warm start doesn't build
            the problem again. It costs one evaluation of the constraints' derivatives per solve.
        behavior_on_failure : Literal["raise", "return_last", "return_best"] | None
            The old name of `on_failure`, whose values were "return_last" and "return_best". It still
            works, with a `DeprecationWarning`.

        Returns
        -------
        OptiSol
            An `OptiSol` object that contains the solved optimization problem. To extract
            values, use `my_optisol(variable)`.

            If the problem contains tensors of PyTorch or arrays of JAX, the values have derivatives
            by them. The first and second ones are exact. Third and higher ones are wrong.

            Example:

            >>> sol = opti.solve()
            >>> x_opt = sol(x) # Get the value of variable x at the optimum.
        """
        self._finish_start()
        self._set_parameters(parameter_mapping)
        self._check_parametric_constraints()

        if behavior_on_failure is not None:
            if behavior_on_failure not in _OLD_ON_FAILURE:
                raise ValueError(
                    f"Invalid value of `behavior_on_failure`: got {behavior_on_failure!r}, "
                    f'but it must be one of "raise", "return_last" or "return_best".'
                )
            new = _OLD_ON_FAILURE[behavior_on_failure]
            on_failure = _renamed(
                f"`behavior_on_failure={behavior_on_failure!r}`",
                f"`on_failure={new!r}`",
                new,
                None if on_failure == "raise" else on_failure,
            )
        if on_failure not in ("raise", "last", "best"):
            raise ValueError(
                f'Invalid value of `on_failure`: got {on_failure!r}, but it must be one of "raise", "last" or "best".'
            )
        ### The settings in IPOPT's terms, which `options` overrides
        engine_options = {}
        if acceptable is not None:
            unknown = acceptable.keys() - _ACCEPTABLE.keys()
            if unknown:
                raise ValueError(f"`acceptable` has the keys {', '.join(map(repr, _ACCEPTABLE))}, not {unknown}.")
            engine_options.update({_ACCEPTABLE[k]: v for k, v in acceptable.items()})
        if warm_start is None:
            start = self.initial()._values
        else:
            with self._keeping_initial():  # For this solve only
                self.set_initial(warm_start, initialize_duals=True)
                start = self.initial()._values
            # Constants, so that the solver is kept from one warm start to the next
            engine_options.update({f"ipopt.warm_start_{k}_push": 1e-9 for k in ("bound", "slack_bound", "mult_bound")})
        engine_options.update(options or {})
        keep_best = None
        if feasibility_tolerance is not None and on_failure != "best":
            raise ValueError('`feasibility_tolerance` is for `on_failure="best"`.')
        if on_failure == "best":
            keep_best = feasibility_tolerance
            if keep_best is None:
                keep_best = engine_options.get("ipopt.constr_viol_tol", 1e-4)
        if checkpoint is not None:
            checkpoint = _npz(_path(checkpoint))
            if checkpoint_every < 1:
                raise ValueError("`checkpoint_every` is a number of iterations, at least 1.")

        settings = {
            "max_iter": max_iter,
            "max_runtime": max_runtime,
            "tolerance": tolerance,
            "exact_hessian": exact_hessian,
            # The function goes to `engine.solve()`
            "callback": callback is not None or checkpoint is not None,
            "verbose": verbose,
            "warm_start_duals": self._warm_start_duals or warm_start is not None,
            "jit": jit,
            "detect_simple_bounds": detect_simple_bounds,
            "expand": expand,
            "options": engine_options,
            "keep_best": keep_best,
            # For each variable, whether nothing says its size
            "auto_scale": self._free_variables() if auto_scale else None,
        }
        for p in self._problem.parameters:
            if (
                p.node.library
            ):  # As the values of parameters, those of tensors can change until now
                start[p.node] = _unsolved.value_of_tensor(p.node.args[0])
        outer = self._outer_inputs(self._problem)
        for p in outer:  # Where the outer problem is now: of another `Opti`, at its start
            owner = _owners[p.node]() if p.node in _owners else None
            start[p.node] = p.node.value if owner is None else owner.initial()._values[p.node]

        self._start_steps = (-1, {})  # Mostly for building: not kept in memory
        self._check_held_at_start(start, "parameters" if parameter_mapping else "guess")

        on_iteration = None
        unsaved: list = []  # The last iterate, if it is not in the checkpoint yet: (iteration, values)
        if callback is not None or checkpoint is not None:

            def on_iteration(iteration: int, values: Values, stats: dict) -> None:
                self._newest_values, self._newest_stats = {**start, **values}, stats
                if checkpoint is not None:
                    unsaved[:] = [(iteration, self._newest_values)]
                    if iteration % checkpoint_every == 0:
                        self._save_checkpoint(checkpoint, self._newest_values, iteration)
                        unsaved.clear()
                if callback is not None:
                    callback(iteration)

        # If nothing changed, the engine is kept: a new one would differentiate the whole problem again.
        if self._engine is None or settings != self._engine_settings:
            self._engine = _get_engine()(self._problem, **settings)
            self._engine_settings = settings

        def save_the_last() -> None:  # Where the solve ended, as it is or fails, also when JAX runs it later
            if checkpoint is not None and unsaved:
                self._save_checkpoint(checkpoint, unsaved[0][1], unsaved[0][0])
                unsaved.clear()

        run = functools.partial(
            self._run,
            self._engine,
            on_failure,
            callback=on_iteration,
            on_end=save_the_last,
        )
        used = {x.node for x in self._problem.variables}
        traced = {
            i.symbol.node: i.traced_value
            for i in self._variables
            if i.traced_value is not None and i.symbol.node in used
        }
        if traced or _is_traced(self._problem.parameters):
            # `jax.jit()` or `jax.vmap()` traces a function now. This solves when that function runs.
            run = functools.partial(run, has_derivatives=False)
            self._solve_is_traced = True
            return OptiSol(self, _values={**start, **traced}, _has_derivatives=True, _run_later=run)
        if outer:
            # Unknowns of an outer problem: a solve now, at their values, and again wherever they take others (see
            # `_differentiate()`), without printing: an optimizer may evaluate it many times
            sol = run(start, has_derivatives=False)
            quiet = {"engine": None if verbose else self._engine}

            def later(values: Values) -> OptiSol:
                if quiet["engine"] is None:
                    quiet["engine"] = _get_engine()(self._problem, **{**settings, "verbose": False})
                return self._run(
                    quiet["engine"], on_failure, values, has_derivatives=False, callback=on_iteration, on_end=save_the_last
                )

            setattr(later, "start", start)  # Where each outer solve starts it (see `_differentiate()`)
            return OptiSol(self, _values=sol._values, _stats=sol._stats, _has_derivatives=True, _run_later=later)
        sol = run(start)
        if not self._checks_later:
            self._warn_missed([(None, sol)])
        return sol

    def _warn_missed(self, runs: "Sequence[tuple[str | None, OptiSol | None]]", what: str = "") -> None:
        """
        After solves that converged, check each requirement with `check_over` there, and warn once if any is missed:
        which, where it is worst and by how much, and the cure. `runs` are (a label, such as "[2]", and the solution).
        """
        if not any(r.check_over is not None for r in self._requirements):
            return
        import warnings

        missed: dict[str, list[tuple[str | None, dict]]] = {}
        unknown: dict[str, list[tuple[str | None, dict]]] = {}  # Those whose check can't tell (`_run_with_numbers()`)
        failed: list[tuple[str | None, Exception]] = []
        for label, sol in runs:
            if sol is None or not sol.success:
                continue
            try:
                rows = sol._requirement_rows(sol._feasibility_tolerance)
            except Exception as error:  # Said as a warning here, and raised by `sol.requirements()`
                failed.append((label, error))
                continue
            for r, row in zip(sol._requirements, rows):
                if r.check_over is not None and not row["known"]:
                    unknown.setdefault(row["name"], []).append((label, row))
                elif r.check_over is not None and not row["met"]:
                    missed.setdefault(row["name"], []).append((label, row))
        if failed:
            label, error = failed[0]
            message = str(error).splitlines()[0] if str(error) else ""
            where = f" {label}" if label else ""
            if len(runs) > 1:
                where += f" ({len(failed)} of {len(runs)} {what or 'runs'})"
            which = "The requirements"
            if (r := getattr(error, "_requirement", None)) is not None:
                reason = _reason(r.source, r.why)
                which = f"The requirement {r.name!r}" + (f" ({reason})" if reason else "")
            warnings.warn(
                f"{which} could not be checked after the solve{where}: {type(error).__name__}: {message}",
                stacklevel=_user_stacklevel(),
            )
        for name, found in unknown.items():
            where = "" if len(runs) == 1 else f" ({len(found)} of {len(runs)} {what or 'runs'})"
            reason = (found[0][1]["reason"] or "").removeprefix(f"{_NOT_KNOWN}: ")
            if reason.startswith("the solve held it"):
                text = (
                    "the solve held it with choices made at the initial guess, which differ there, and its check can't "
                    "tell these from something that its function reads and that changed since `require()`. Solve again "
                    "from the solution: build the problem again, with `opti.set_initial(sol, initialize_duals=True)` as "
                    "the first line after `opti = asb.Opti()`. `print(sol.requirements())` names the choices."
                )
            else:  # Where its function fails at `at`
                text = (
                    f"{reason}. There, the solve may have found another solution of the equations than the "
                    "numbers do, such as a trim beyond the stall (limit `trim.op_point.alpha_deg` there): look at that "
                    "point. `print(sol.requirements())` shows each requirement."
                )
            warnings.warn(
                f"The requirement {name!r} can't be judged at the solution{where}: {text}", stacklevel=_user_stacklevel()
            )
        if not missed:
            return

        def worst(found: list) -> str:
            label, row = min(found, key=lambda item: item[1]["margin"] if _onp.isfinite(item[1]["margin"]) else -_onp.inf)
            where = ", ".join(f"{k}={v:.4g}" for k, v in (row["worst_point"] or {}).items())
            where = where or ("point" if row["worst_index"] is None else f"point {row['worst_index']}")
            amount = f"by {-row['margin']:.3g}" if _onp.isfinite(row["margin"]) else "with no value there"
            text = f"worst {f'in {label}, ' if label else ''}at {where}, {amount}"
            text += f"; missed in {len(found)} of {len(runs)} {what or 'runs'}" if len(runs) > 1 else ""
            return f"{reason}; {text}" if (reason := _reason(row["source"], row["why"])) else text

        held = {name for name, found in missed.items() if any(_HELD_NOTE in (row["reason"] or "") for _, row in found)}
        if held:  # Missed where the solve took it for held, with choices that differ at the solution
            names = [f"{name!r} ({worst(missed.pop(name))})" for name in list(missed) if name in held]
            one = len(names) == 1
            warnings.warn(
                f"The requirement{'' if one else 's'} {' and '.join(names)} {'is' if one else 'are'} missed with the "
                "choices that the model makes at the solution: the solve held "
                f"{'it' if one else 'them'} with choices made at the initial guess, which differ there. Solve again from "
                "the solution: build the problem again, with `opti.set_initial(sol, initialize_duals=True)` as the first "
                "line after `opti = asb.Opti()`. `print(sol.requirements())` names the choices.",
                stacklevel=_user_stacklevel(),
            )
        if not missed:
            return
        names = [f"{name!r} ({worst(found)})" for name, found in missed.items()]
        one = len(names) == 1
        elsewhere = [  # Where its function fails with the numbers at `at`: not known there
            f" Elsewhere, {name!r} is {reason}."
            for name, found in missed.items()
            if (reason := found[0][1]["reason"] or "").startswith(_NOT_KNOWN)
        ]
        warnings.warn(
            f"The requirement{'' if one else 's'} {' and '.join(names)} {'is' if one else 'are'} missed at points of "
            f"`check_over`, between those where the solve holds {'it' if one else 'them'}. Hold "
            f"{'it' if one else 'each'} there too: add such points to `at`, or hold {'it' if one else 'each'} at every "
            "point checked (`at=check_over`)." + "".join(elsewhere) + " `print(sol.requirements())` shows each requirement.",
            stacklevel=_user_stacklevel(),
        )

    def analyze(
        self,
        at: "OptiSol | str | Path | dict[str, Any] | pd.Series | None" = None,
        **solve_options: Unpack[_SolveOptions],
    ) -> "OptiSol":
        """
        Analyze the design as it stands: hold every variable of the design where it is, solve for the unknowns that
        analyses added, and report the rest, not enforce it.

        The unknowns are those that analyses declare, such as the angles and deflections of each `asb.Trim` and the
        unknowns of an `asb.ImplicitAnalysis` of your own, and variables declared with `equal_to=`. They are solved
        for from their own equations, within their bounds, with the objective as it is; every other variable, the
        design, is held at its initial guess, or at `at`, also one that an analysis takes as an input, such as the
        diameter of a `TubeSparBendingStructure`. The constraints of the design, and the requirements, are not
        enforced: `sol.requirements()` and `sol.violation` say which of them the design misses, and by how much.

        This serves three needs: checking a saved design against today's requirements, `opti.analyze("design.npz")`;
        a consistent start, `opti.set_initial(opti.analyze())`, whose trims hold, before a solve, or after a point or
        a model was added to the problem; and finding which analysis has no solution at the start: then this raises
        an `Opti.SolveError` that names the scopes and lines of the equations that are missed most.

        Afterwards, every equation of the analyses holds, or this raises an `Opti.SolveError` that names those that
        don't. The problem is as before: its initial guesses, `opti.value()`, `opti.stats()` and its cache file.

        Experimental: its names, arguments and results may change in any 5.x release.

        An equation of your own that determines an unknown, such as a motor's speed from a balance of torques, is
        solved here if it is in an `asb.ImplicitAnalysis`, whose unknowns are states; written in the design with
        `subject_to()`, it is a constraint of the design, held and reported:

        >>> class Motor(asb.ImplicitAnalysis):
        >>>     @asb.ImplicitAnalysis.initialize
        >>>     def __init__(self, voltage, *, opti: asb.Opti | None = None):
        >>>         self.rpm = self.opti.variable(init_guess=3000, lower=0, name="rpm")
        >>>         torque = 0.01 * (voltage - self.rpm / 1000)  # N m, of the motor
        >>>         self.opti.subject_to(torque == 2e-9 * self.rpm**2, name="torque")  # N m, of the propeller
        >>>
        >>> opti = asb.Opti()
        >>> voltage = opti.variable(init_guess=8, lower=0)  # V, of the design
        >>> motor = Motor(voltage)
        >>> opti.minimize(voltage)
        >>> opti.analyze()(motor.rpm)  # At 8 V, as `Motor(8.0).rpm`

        Parameters
        ----------
        at : OptiSol | str | Path | dict[str, Any] | pandas.Series | None
            [Optional] Where the design is held: a solution, a checkpoint or record file, a dictionary of values by
            label, or a row of `asb.load_records()`, as `set_initial()` takes them. By default, the initial guesses.
            The unknowns of the analyses start there, too.
        **solve_options
            As for `solve()`, such as `max_iter` or `on_failure`.

        Returns
        -------
        OptiSol
            The design with its analyses solved, a point of the whole problem: its multipliers of the constraints that
            are not solved here are zero.
        """
        self._finish_start()
        problem = self._problem
        inputs = {i.symbol.node: i for i in self._variables}
        states = {x.node for x in problem.variables if inputs[x.node].is_state}
        # A variable that AeroSandbox's code declares is either a state or part of the design: held, one that isn't
        # would leave its analysis unsolved, without a word
        unknown = [
            i
            for x in problem.variables
            if not ((i := inputs[x.node]).is_state or i.is_design)
            and i.declaration
            and _is_own_file(str(i.declaration[0]))
        ]
        if unknown:
            names = ", ".join("{} ({})".format(*_describe_variable(i)) for i in unknown)
            raise RuntimeError(
                "`analyze()` would hold variables that AeroSandbox declares, as neither an unknown of an analysis nor "
                f"a part of the design, and so leave their analyses unsolved: {names}. Where you write their equations "
                "yourself, as for `NonlinearLiftingLine.run(solve=False)`, solve the whole problem instead; otherwise, "
                "this is a fault of AeroSandbox: please report it."
            )

        def is_solved(c: _Constraint) -> bool:  # The equations of analyses, and the bounds of their unknowns
            return bool({x.node for x in _unsolved.get_inputs(c.g)} & states) if c.role is not None else c.of_states

        equations = [c for c in problem.constraints if is_solved(c)]
        # Each element of an unknown needs an equation, as `explain()` counts them: else the objective would set it
        n_unknowns = sum(x.size for x in problem.variables if x.node in states)
        if n_unknowns > sum(c.g.size for c in equations if c.role is None):
            in_equations = set().union(
                *({x.node for x in _unsolved.get_inputs(c.g)} for c in equations if c.role is None)
            )
            yours = [
                i
                for x in problem.variables
                if x.node in states and not ((i := inputs[x.node]).declaration and _is_own_file(str(i.declaration[0])))
            ]
            free = [i for i in yours if i.symbol.node not in in_equations] or yours
            if free:  # (AeroSandbox's own analyses have as many equations as unknowns)
                raise ValueError(
                    f"`analyze()` can't solve the unknowns of the analyses: they have {_count(n_unknowns, 'element')}, "
                    f"but their equations {_count(sum(c.g.size for c in equations if c.role is None), 'element')}, so the "
                    "objective would set the rest. "
                    + ("In no equation: " if free is not yours else "Of your analyses: ")
                    + ", ".join("{} ({})".format(*_describe_variable(i)) for i in free)
                    + ". An analysis declares only what its own equations determine, one equation for each element; "
                    "a variable of the design comes in through its arguments."
                )
        # What analyses made, which must hold afterwards: their equations, and any other equality of AeroSandbox's
        # own code that is no part of the design
        of_analyses = [
            c
            for c in problem.constraints
            if c.lower is c.upper
            and (c.of_states or not (c.of_derivative or c.of_design) and c.is_own)
        ]
        own = Problem(
            variables=[x for x in problem.variables if x.node in states],
            parameters=[*problem.parameters, *(x for x in problem.variables if x.node not in states)],
            f=problem.f,
            constraints=equations,
        )
        kept = (
            self._problem_so_far, self._engine, self._engine_settings, self._wholes, self._evaluators,
            self._is_solved, self._newest_values, self._newest_stats, self._checks_later, self.save_to_cache_on_solve,
        )  # fmt: skip
        tolerance = self._tolerances(dict(solve_options))[2]
        with self._keeping_initial():
            if at is not None:
                self.set_initial(at)
            if not own.variables:  # Nothing to solve: the design is the point, as a solve that converged at once
                sol = self.initial()
                sol._stats = {"success": True, "return_status": "Solve_Succeeded", "iter_count": 0}
                return sol
            self._problem_so_far, self._engine, self._wholes, self._evaluators = own, None, {}, {}
            self._checks_later = True  # Its report says what is missed, not a warning
            self.save_to_cache_on_solve = False
            options: dict[str, Any] = {"verbose": False, **solve_options}
            try:
                sol = self.solve(**options)
            except Opti.SolveError as error:
                point = OptiSol(self, _values=self._newest_values)
                missed = self._missed_equations(point, equations, tolerance)
                if missed:
                    bounds = self._bounds_hit(point, equations, tolerance)
                    error.add_note(
                        "With the design held, these equations of analyses have no solution, the largest misses first "
                        f"(their scope, and where they are written): {missed}. "
                        + (f"Their unknowns end at these bounds, which may keep them from holding: {bounds}. " if bounds else "")
                        + "Look at that part of the design, such as a trim that needs more elevator or thrust than it "
                        "has, or give its unknowns better guesses."
                    )
                raise
            finally:
                (
                    self._problem_so_far, self._engine, self._engine_settings, self._wholes, self._evaluators,
                    self._is_solved, self._newest_values, self._newest_stats, self._checks_later,
                    self.save_to_cache_on_solve,
                ) = kept  # fmt: skip
        solved = {c.dual.node for c in equations}
        sol._problem_then = problem
        sol._values = {
            **sol._values,
            **{c.dual.node: _onp.zeros(c.g.shape) for c in problem.constraints if c.dual.node not in solved},
        }
        missed = self._missed_equations(sol, of_analyses, tolerance)
        if missed:
            raise Opti.SolveError(
                "`analyze()` ended where equations of analyses don't hold, so these analyses are not solved, the "
                f"largest misses first (their scope, and where they are written): {missed}."
            )
        return sol

    @staticmethod
    def _bounds_hit(point: "OptiSol", constraints: list[_Constraint], tolerance: float) -> str:
        """The bounds of variables among some constraints that a point is at, within the tolerance, by name and line."""
        hit = []
        for c in constraints:
            if c.role is None:
                continue
            g, lower, upper = point._get_numbers([c.g, c.lower, c.upper])
            with _onp.errstate(invalid="ignore"):
                at_lower = lower is not None and _onp.any(_onp.asarray(g) - lower <= tolerance)
                at_upper = upper is not None and _onp.any(upper - _onp.asarray(g) <= tolerance)
            if at_lower or at_upper:
                hit.append("{} at {}".format(*Opti._describe_constraint(c)))
        return "; ".join(hit)

    @staticmethod
    def _missed_equations(point: "OptiSol", equations: list[_Constraint], tolerance: float) -> str:
        """The equations missed most at a point, beyond the feasibility tolerance, by scope and line; "" if none is."""
        missed: dict[tuple[str, str], float] = {}
        for c in equations:
            if c.lower is not c.upper:
                continue
            g, limit = point._get_numbers([c.g, c.lower])
            with _onp.errstate(invalid="ignore"):
                error = float(_onp.nanmax(_onp.abs(_onp.asarray(g) - limit), initial=0.0))
            if not _onp.all(_onp.isfinite(g)):
                error = _onp.inf
            where = (c.scope or "(no scope)", _describe_declaration(c.declaration)[1])
            missed[where] = max(missed.get(where, 0.0), error)
        worst = sorted(missed.items(), key=lambda item: -item[1])[:3]
        return "; ".join(f"{scope} at {location}: missed by {error:.3g}" for (scope, location), error in worst if error > tolerance)

    @staticmethod
    def _tolerances(solve_kwargs: dict) -> tuple[float, float, float]:
        """The tolerances of a solve with these arguments: IPOPT's `tol`, `acceptable_tol` and `constr_viol_tol`."""
        options = solve_kwargs.get("options") or {}
        tolerance = solve_kwargs.get("tolerance", _TOLERANCE)
        acceptable = (solve_kwargs.get("acceptable") or {}).get("tolerance", 1e-6)  # IPOPT's defaults
        return (
            options.get("ipopt.tol", tolerance),
            options.get("ipopt.acceptable_tol", acceptable),
            options.get("ipopt.constr_viol_tol", 1e-4),
        )

    def _score(self, values: Values) -> tuple[float, float]:
        """
        At a point: the objective that the solver minimizes, and the largest violation of a constraint in the units of
        `opti.g`, as `sol.violation["scaled"]` (a NaN of a constraint counts as infinite).
        """
        point = OptiSol(self, _values=values)
        point._evaluators = self._evaluators  # One function of the model for all points
        f, g, lower, upper = (_onp.asarray(v, dtype=float) for v in point([self.f, self.g, self.lbg, self.ubg]))
        with _onp.errstate(invalid="ignore"):
            violation = _onp.fmax(lower - g, g - upper)
        violation[_onp.isnan(g)] = _onp.inf
        return float(f), float(_onp.max(violation, initial=0.0))

    def _score_of_sol(self, sol: "OptiSol") -> tuple[float, float]:
        """`_score()` of a solution: as the solver gave it, if it did, so that this evaluates nothing."""
        stats = sol.stats()
        if "f" in stats and "violation" in stats:
            return float(stats["f"]), float(stats["violation"])
        return self._score(sol._values)

    def _score_of(self, sol: "OptiSol | None") -> float:
        """The objective that the solver minimizes at a solution, or infinity if the solve failed."""
        return self._score_of_sol(sol)[0] if sol is not None and sol.success else _onp.inf

    def _free_variables(self) -> tuple[bool, ...]:
        """Of each variable of the problem, whether it is free (see `_Input.is_free`)."""
        is_free = {i.symbol.node: i.is_free for i in self._variables}
        return tuple(is_free[v.node] for v in self._problem.variables)

    def _run(
        self,
        engine: Engine,
        on_failure: _OnFailure,
        start: Values,
        has_derivatives: bool = True,
        callback: Callable[[int, Values, dict], Any] | None = None,
        on_end: Callable[[], None] | None = None,
    ) -> "OptiSol":
        """Solve the problem from a point. `on_end()` runs when the engine stops, also with an error."""
        import time

        from aerosandbox.modeling.black_box import _FAILED_CHECKS

        self._is_solved, self._solve_is_traced = False, False
        failures = _unsolved.failures.count  # Of solves inside, see `_unsolved.call_later()`
        failed_checks = _FAILED_CHECKS.count  # Of the complex steps of black boxes
        wall_time, cpu_time = time.perf_counter(), time.process_time()
        _solves.count += 1
        _solves.running.append(_solves.count)
        try:
            values, stats = engine.solve(start, callback)
        except BaseException:
            times = {"wall_time": time.perf_counter() - wall_time, "cpu_time": time.process_time() - cpu_time}
            if self._newest_stats is not None and self._newest_stats["return_status"] == "Running":
                # The callback raised an error, or Ctrl-C: the newest iterate stays the point
                self._newest_stats = {**self._newest_stats, "return_status": "Interrupted", **times}
            else:  # No callback reported an iterate of this solve: the point is its start, never an older solve
                self._newest_values = start
                self._newest_stats = {"success": False, "return_status": "Interrupted", "iter_count": 0, **times}
            raise
        finally:
            _solves.running.pop()
            if on_end is not None:
                on_end()
        stats = {**stats, "wall_time": time.perf_counter() - wall_time, "cpu_time": time.process_time() - cpu_time}
        values = {**start, **values}
        self._newest_values, self._newest_stats, self._is_solved = values, stats, True
        sol = OptiSol(self, _values=values, _stats=stats, _has_derivatives=has_derivatives)
        failed_check = _FAILED_CHECKS.error
        if _FAILED_CHECKS.count > failed_checks and failed_check is not None:  # Of the model: the engine saw a failed call
            raise failed_check from None

        if not stats["success"]:
            advice = (
                "To look for mistakes in the model, run `print(opti.check())`. To find out which constraints "
                "conflict, run `print(opti.explain_infeasibility())`. " + _MAPPING_HINT
            )
            if (self._engine_settings or {}).get("exact_hessian") and self._has_differenced_black_box():
                advice = (
                    "A black box of this problem gets its second derivatives from finite differences, which are wrong "
                    "where its function has a kink, such as in a table: try `opti.solve(exact_hessian=False)`. " + advice
                )
            if _unsolved.failures.count > failures:  # The reason of the last
                advice = (
                    f"A solve inside the model failed at {_unsolved.failures.count - failures} of the points where the "
                    f"solver evaluated it, which so had no values there (NaN). The last: {_unsolved.failures.errors[-1]}. "
                    + advice
                )
            if on_failure == "raise":
                error = Opti.SolveError(
                    f"Solver failed: its status is '{stats['return_status']}' (`opti.status`: \"{sol.status}\"). "
                    "`opti.value(x)` gives the values where it stopped."
                )
                error.add_note(advice)
                raise error

            import warnings

            from aerosandbox.common import _user_stacklevel

            returned = "Returning last solution"  # The words of before `on_failure="best"`, which filters may match
            if on_failure == "best":
                returned = (
                    f"Returning the best iterate, of iteration {stats['best_iteration']}"
                    if "best_iteration" in stats
                    else "Returning last solution, as no other iterate was feasible and better"
                )
            if not self._failures_quiet:
                warnings.warn(
                    f"Optimization failed. {returned} ({stats['return_status']}; `opti.status`: \"{sol.status}\"). {advice}",
                    stacklevel=_user_stacklevel(),
                )

        else:
            self._check_held(sol)
            if self.save_to_cache_on_solve:
                self._save_solution()

        return sol

    def _has_differenced_black_box(self) -> bool:
        """Whether the constraints or the objective use a black box whose second derivatives are finite differences."""
        from aerosandbox.modeling.black_box import _DIFFERENCED

        nodes = _unsolved.in_order([c.g for c in self._constraints] + [self._objective])
        return any(isinstance(node.fn, _unsolved.Operation) and node.fn in _DIFFERENCED for node in nodes)

    def _changed_held(self, held: list, sol: "OptiSol") -> tuple[list[str], dict[tuple, str], list[list]]:
        """
        Say which of these choices that the model holds are other ones at this point, and what its checks
        (`np._dispatch.check_at_solution()`) find wrong here, by the key of each check; and of those that are other ones,
        those that the problem does not use (`built_on_args`), for `_keep_unread()`.
        """
        point = OptiSol(self, _values=sol._values)
        point._evaluators = self._evaluators  # A function for them, which each solve needs again, until the problem changes
        unused: set[tuple] = set()  # Choices built on their arrays, which the problem does not depend on: see below
        if any(item[1][5] for item in held):
            if self._steps_of_problem is None:  # (Kept until the problem changes)
                self._steps_of_problem = set(
                    _unsolved.in_order([self._objective, [[c.g, c.lower, c.upper] for c in self._constraints]], origins=True)
                )
            steps = self._steps_of_problem
            unused = {
                item[0]
                for item in held
                if item[1][5] and not any(n in steps for n in _unsolved.nodes_of(list(item[1][1])))
            }
        changed: list[str] = []
        read_later: list[list] = []  # Of those that are other ones here: the choice, the nodes of its arrays, whether warned
        wrong: dict[tuple, str] = {}
        for is_check in (False, True):
            of_kind = [item for item in held if (item[1][2] is _CHECK) is is_check]
            if not of_kind:
                continue
            try:
                values = point([args for _, (_, args, *_) in of_kind])
            except (_unsolved.NoValueYet, RuntimeError, NotImplementedError):
                continue  # Some are of an analysis that the problem does not contain
            for (key, (decide, args, choice, same, *_)), v in zip(of_kind, values):
                message = key[0]
                if is_check:  # (Which says what NaN means)
                    found = decide(*v)
                    for kind, text in found.items() if isinstance(found, dict) else [(None, found)]:
                        if text:  # Each finding of a check apart, by its kind
                            wrong[(*key, kind)] = text
                elif any(_onp.any(_onp.isnan(x)) for x in v):  # Traced by JAX: no values, as in `hold()`
                    continue
                elif not (same or _are_equal)(choice, decide(*v), *v):
                    if key in unused:
                        read_later.append([message, set(_unsolved.nodes_of(list(args))), False])
                    else:
                        changed.append(message)
        return changed, wrong, read_later

    def _keep_unread(self, sol: "OptiSol", read_later: list[list]) -> None:
        """
        Keep on a solution the choices that its problem does not use and that would be made otherwise there: they change
        nothing that the solver solves, but reading what is built on them, as `sol(x)`, warns (`_warn_if_held()`).
        """
        sol._held_unused = _UnreadChoices(read_later) if read_later else None
        if sol._values is self._newest_values:  # For `opti.value()`
            self._newest_held_unused = (sol._values, sol._held_unused)

    def _check_held_at_start(self, start: Values, why: Literal["guess", "parameters"]) -> None:
        """
        Warn if the initial guess or a parameter changed since the model made choices, so that they are other ones where
        the solver starts. `why` says what changed it, for the advice.
        """
        held = [
            item
            for item in self._held.items()
            if item[1][4] != self._changes_of_start and item[1][2] is not _CHECK  # (Checks are of solutions)
        ]
        if not held or self._held_quiet:
            return
        for _, entry in held:
            entry[4] = self._changes_of_start
        changed, _, _ = self._changed_held(held, OptiSol(self, _values=start))
        if changed:
            import warnings

            from aerosandbox.common import _user_stacklevel

            advice = {
                "guess": "Set the initial guess and the parameters before you build the model (give `init_guess` when you "
                "make a variable, or a whole start with `opti.set_initial(sol)` as the first line after `opti = asb.Opti()`), "
                "or build the problem again, in a new `Opti`.",
                "parameters": "For these values of the parameters (from `parameter_mapping`), build the "
                "problem again, in a new `Opti` with these values, for each case whose choices differ.",
            }[why]
            warnings.warn(
                "The initial guess or a parameter changed after the model made these choices, and where the solver "
                "starts, they are other ones: " + "; ".join(changed) + ". The model was built with the choices of "
                "then, so what depends on them may be NaN or wrong, such as the modes of `get_modes()`. " + advice,
                stacklevel=_user_stacklevel(),
            )

    def _check_held(self, sol: "OptiSol") -> None:
        """
        Warn once if choices that the model holds from the initial guess are other ones at the solution, and of what its
        checks find wrong there.
        """
        if not self._held or self._held_quiet:
            return
        changed, wrong, read_later = self._changed_held(list(self._held.items()), sol)
        self._keep_unread(sol, read_later)
        sol._changed_choices = changed
        if changed:
            self._warn_held(changed, "the solution")
        self._warn_wrong({key: ([], [message]) for key, message in wrong.items()}, lambda labels: "the solution")

    def _check_held_of_runs(
        self, sols: dict[str, "OptiSol | None"]
    ) -> tuple[list[str], list[str], dict[tuple, tuple[list[str], list[str]]]]:
        """
        For `solve_sweep()` and `solve_multistart()`: of these solutions by label, those that converged and where choices
        that the model holds are other ones, and those choices; and by check, the labels of the runs where it finds
        something wrong, and what.
        """
        flagged, changed, wrong = [], {}, {}
        for label, sol in sols.items():
            if not (self._held and sol is not None and sol.success):
                continue
            found, failed, read_later = self._changed_held(list(self._held.items()), sol)
            self._keep_unread(sol, read_later)
            sol._changed_choices = found
            if found:
                flagged.append(label)
                changed.update(dict.fromkeys(found))
            for key, message in failed.items():
                labels, messages = wrong.setdefault(key, ([], []))
                labels.append(label)
                messages.append(message)
        return flagged, list(changed), wrong

    @staticmethod
    def _warn_wrong(wrong: dict[tuple, tuple[list[str], list[str]]], where: Callable[[list[str]], str]) -> None:
        """
        Warn of what each check of the model (`np._dispatch.check_at_solution()`) found wrong, once, at `where(labels)` of
        the runs where it did: what it found in the last of them. Not of checks that warned when they were made.
        """
        import warnings

        from aerosandbox.common import _user_stacklevel

        texts = [
            f"At {where(labels)}{', with the numbers of the last' if len(set(messages)) > 1 else ''}: {messages[-1]}"
            for key, (labels, messages) in wrong.items()
            if key[0] is not _WARNED
        ]
        for text in dict.fromkeys(texts):
            warnings.warn(text, stacklevel=_user_stacklevel())

    @staticmethod
    def _warn_held(changed: list[str], where: str) -> None:
        """Warn that choices that the model holds from the initial guess are other ones at `where`: what to do, and them."""
        import warnings

        from aerosandbox.common import _user_stacklevel

        warnings.warn(
            "Some choices of the model were made at the initial guess and held while the optimizer moved the design, and "
            f"at {where} they would be made otherwise. Such a solution may be right, or off where they matter. To check one, "
            "build the problem again, with `opti.set_initial(sol, initialize_duals=True)` as the first line after "
            "`opti = asb.Opti()`: each variable then starts at the solution as it is made, the unknowns that `Trim` and "
            "other analyses add too, so the model makes its choices there. Solve it: if it ends at the same optimum without "
            "this warning, the first one was right; if it warns again, do the same from its solution. (`set_initial()` "
            "after the build makes no choice again.) The optimum is right in any case where the "
            f"problem does not use what was chosen. See {_HELD_GUIDE}. The choices: "
            + "; ".join(changed) + ".",
            stacklevel=_user_stacklevel(),
        )

    @_options_by_name(
        "update_initial_guesses_between_solves", "verbose", "solve_kwargs", "return_callable", "garbage_collect_between_runs"
    )
    @_restores_parameters
    def solve_sweep(
        self,
        parameter_mapping: dict[Unsolved, ArrayLike],
        *,
        warm_start: "bool | OptiSol" = False,
        verbose: bool = True,
        solve_kwargs: dict | None = None,
        return_callable: bool = False,
        garbage_collect_between_runs: bool = False,
        check_neighbors: bool = False,
        update_initial_guesses_between_solves: bool | None = None,
        **solve_options: Unpack[_SolveOptions],
    ) -> "SweepResult":
        """
        Solve the optimization problem repeatedly over a sweep of parameter values.

        The problem is solved once for each combination of parameter values given, and the
        resulting solutions are returned. Useful for parameter sweeps (e.g., a drag polar
        over a range of lift coefficients).

        With `check_neighbors=True`, each run is then checked against the designs of its neighbors
        (the runs next to it along each axis of the parameters' values): the variables of a neighbor's solution, with this
        run's parameters. If that design is feasible (to IPOPT's `constr_viol_tol`, 1e-4 by default,
        or `feasibility_tolerance` if given, each violation divided by its constraint's `scale`) and its objective is better
        than this run's by more than the solver's relative `tolerance`, then this run's solution is
        surely not the best one, but a worse local optimum, or not converged. So it is solved again
        from that design, and the new solution replaces it if it converged and is better. A failed
        run is solved again from any neighbor's design that is feasible there. This repeats until
        no run changes. This costs one evaluation of the model for each run and for each of its
        neighbors, besides the solves again. Such a re-solved solution has
        the statistic `sol.stats()["resolved_from"]`: the index of the neighbor whose design it
        started from, in the array of results.

        This catches, for example, a run of a relaxed requirement that ends in a worse optimum than
        the stricter run beside it (whose design is feasible for it), or a run of a weighted sum
        that scores worse than the design of a neighbor's weight would.

        Parameters
        ----------
        parameter_mapping : dict[Unsolved, ArrayLike]
            A dictionary where each key is a parameter (created via `Opti.parameter()`) and
            each value is an array of values to sweep that parameter over. If multiple
            parameters are given, the value arrays are broadcast against each other (using
            NumPy broadcasting rules), and one solve is performed for each element of the
            broadcasted result. Afterwards, the parameters have the values from before.
        warm_start : bool | OptiSol
            If True, each successful solve warm-starts the next one, from its variables and its
            dual variables, as `opti.solve(warm_start=sol)` does. Useful for continuation of a
            sweep along a parameter: on a fine sweep, a point then often takes about half the
            iterations of a start from the variables alone. If such a solve fails, as it can after
            a large step of the parameters, it is solved again from the variables alone. A run
            that still fails, or that failed from the initial guess before any run converged, is
            solved again in the same way after the sweep, from each neighbor that converged (the runs
            next to it along each axis), until no run changes; `sol.stats()["resolved_from"]` then
            says from which. So a run that fails here failed from each neighbor that converged (and from
            the initial guess, if no run had converged before it), unless its parameters violate a
            constraint that no variable can change, which is not solved. This costs solves only where
            runs fail.
            If a solution, each run starts from it, as `opti.solve(warm_start=sol)` does. Either
            way, the start holds for this sweep only: afterwards, also after an error or Ctrl-C,
            the initial guess is as before, so a loop of sweeps starts each one from it.
        verbose : bool
            If True, prints a progress line for each run, along with its parameter values
            and whether it succeeded or failed.
        solve_kwargs : dict | None
            The old way to give the keywords of each solve, as a dictionary. It still works, with a
            `DeprecationWarning`.
        return_callable : bool
            The old way to get a function of the solutions: the result can be called anyway. It still
            works, with a `DeprecationWarning`, and as in 4.6, the call of a list, tuple or dictionary
            then gives an array of them, one for each run.
        garbage_collect_between_runs : bool
            If True, runs a garbage-collection pass (`gc.collect()`) before each solve,
            which can mitigate memory buildup during large sweeps.
        check_neighbors : bool
            If True, checks each run against its neighbors' designs, and solves it again from a
            better one, as described above. Turn it on if the problem may have several local
            optima, or if some runs fail amid others that converge: for example, a sweep of a
            requirement or of the weight of a weighted sum, where one run can end in a worse optimum
            than its neighbors. Off by default, as it costs evaluations of the model; leave it off
            to follow one branch of solutions on purpose, such as for hysteresis.
        update_initial_guesses_between_solves : bool | None
            The old name of `warm_start=True`. It still works, with a `DeprecationWarning`, and as
            in 4.6, leaves the last solution as the initial guess.
        **solve_options
            The keywords of `Opti.solve()` for each solve, such as `max_iter=500` or
            `on_failure="last"`, but `verbose`, which is this method's own, and `warm_start`. By
            default, each solve is quiet, and stops after 200 iterations.

        Returns
        -------
        SweepResult
            A NumPy object-array of `OptiSol` objects, with the same shape as the broadcasted
            parameter value arrays. A run where the solver failed holds None instead of an `OptiSol`, or, with
            `on_failure="last"` or `"best"`, the point that its solve returned; `sweep.status` says why: an array of
            the same shape, with the word of `sol.status` of each run, such as "converged", "iteration_limit" or
            "infeasible" (also for parameters that violate a constraint that no variable can change). "infeasible"
            means that the solver found no solution from where it started, which is no proof that none exists.
            Called with any expression `x` (e.g., a variable or a function of variables), as in `sweep(x)`, it
            returns an array of that expression's value in each solution (i.e., elementwise `sol.value(x)`), with
            NaN entries for runs where the solver failed, whatever `on_failure` is. If `x` is a vector, its elements
            are along the last axis of this array.
            A list, tuple or dictionary of expressions, as in `sweep({"E": E, "span": span})`, gives one of
            the same kind, of such arrays (`sweep(d)["E"]`), as `sol(d)` gives one of values. If `x` is
            another object, such as an `Airplane`, this is an array of solved objects.
        """
        self._finish_start()
        solve_kwargs = _solve_kwargs(solve_kwargs, dict(solve_options))
        is_chained = warm_start is True  # Each run from the last solution
        if update_initial_guesses_between_solves is not None:
            is_chained = _renamed(
                f"`update_initial_guesses_between_solves={update_initial_guesses_between_solves}`",
                f"`warm_start={update_initial_guesses_between_solves}`",
                update_initial_guesses_between_solves,
                None if warm_start is False else warm_start,
            )
        if "warm_start" in solve_kwargs and warm_start is not False:
            raise TypeError("`warm_start` was given both directly and in `solve_kwargs`: give it once, directly.")
        # For each run that doesn't continue from the last one
        given_start = warm_start if isinstance(warm_start, OptiSol) else solve_kwargs.pop("warm_start", None)
        if isinstance(given_start, OptiSol) and given_start.opti is not self:  # Matched to this problem once, not each run
            with self._keeping_initial():
                self.set_initial(given_start, initialize_duals=True)
                given_start = self.initial()
        if return_callable:
            _renamed(
                "`solve_sweep(..., return_callable=True)`",
                "the result itself, which can be called: `sweep(x)` (for a list, tuple or dictionary `x`, it gives one of "
                "arrays, one for each element, where the old spelling gives an entry for each run)",
            )

        keys: tuple[Unsolved, ...] = tuple(parameter_mapping.keys())
        values: tuple[np.ndarray, ...] = np.broadcast_arrays(
            *parameter_mapping.values()
        )

        # Display an output
        if verbose:
            print("Running optimization sweep in serial...")

        n_runs = values[0].size
        indices = list(np.ndindex(values[0].shape))
        numbers = {index: i + 1 for i, index in enumerate(indices)}  # Of each run, as printed
        infeasible = set()  # The runs whose parameters violate a constraint that the solver can't change
        parameters = {}  # The values of all parameters in each run
        statuses = np.empty(values[0].shape, dtype=object)  # The word of `sol.status` of each run, also of a failed one

        def run(index: tuple, label: str, warm_start: "OptiSol | None" = None) -> "OptiSol | None":
            # Collect garbage before each run, to avoid memory issues.
            if garbage_collect_between_runs:
                import gc

                gc.collect()

            args = [v[index] for v in values]
            for k, v in zip(keys, args):
                self.set_value(k, v)
            if check_neighbors:
                parameters[index] = self._get_values(self._parameters)

            # Display as needed
            if verbose:
                print(
                    "|".join([label.ljust(12)] + [f"{v:10.5g}" for v in args] + [""]),
                    end="",  # Leave the newline off, since we'll complete the line later with a success or fail print.
                )

            import time

            start_time = time.time()

            def solve(start: "OptiSol | None") -> "OptiSol | None":
                self._held_quiet = True  # One warning after the runs
                self._checks_later = True
                try:
                    return self.solve(**solve_kwargs, warm_start=start)
                except Opti.SolveError:
                    return None
                finally:
                    self._held_quiet = False
                    self._checks_later = False

            try:
                sol = solve(given_start if warm_start is None else warm_start)
                if warm_start is not None and (sol is None or not sol.success):
                    # After a large change of the parameters, the duals of the solution before can mislead: again from its
                    # variables alone
                    warm_start_duals = self._warm_start_duals
                    self.set_initial(warm_start)
                    self._warm_start_duals = warm_start_duals
                    sol = solve(None)
            except _ViolatedParametricConstraint:
                if verbose:
                    print(" Infeasible for these parameter values.")
                infeasible.add(index)
                statuses[index] = "infeasible"

                return None

            statuses[index] = (self if sol is None else sol).status
            if verbose:
                iterations = (self if sol is None else sol).iterations
                outcome = "Solved" if sol is not None and sol.success else f"Failed ({statuses[index]})"
                print(
                    f" {outcome} in {iterations} iterations, "
                    f"{time.time() - start_time:.2f} sec."
                )
            return sol

        # The initial guess stays as it was, but by 4.6's name `update_initial_guesses_between_solves=True`: then, it is the
        # last solution, as in 4.6
        keeps_initial = not update_initial_guesses_between_solves
        with self._keeping_initial() if keeps_initial else contextlib.nullcontext():
            # (Not with `np.vectorize()`, which shows a warning if the engine divides by zero during a solve.)
            sols = np.empty(values[0].shape, dtype=object)
            checked = set()  # (run, neighbor, and their versions)
            last, last_index = None, None
            for index in indices:
                sols[index] = run(index, f"Run {numbers[index]}/{n_runs}", last)
                if last_index is not None and not self._score_of(sols[index]) < _onp.inf:
                    checked.add((index, last_index, 0, 0))  # Failed from there already
                if is_chained and sols[index] is not None:  # Also a failed run's point, as on_failure asked, as in 4.6
                    last, last_index = sols[index], index

            ### Check each run against its neighbors' designs, until no run changes. With continuation, a failed run also
            ### starts again from each neighbor that converged, as the runs after a converged one start from it.
            is_changed = (check_neighbors or is_chained) and n_runs > 1
            resolved, continued = {}, set()  # Run: the neighbor it started from; the failed runs among them
            tolerance, feasible, scores, variables = 0.0, 0.0, {}, []
            if is_changed:
                scores = {i: self._score_of(sols[i]) for i in indices}
            if is_changed and check_neighbors:
                tolerance, _, feasible = self._tolerances(solve_kwargs)
                if "feasibility_tolerance" in solve_kwargs:
                    feasible = solve_kwargs["feasibility_tolerance"]
                variables = self._problem.variables
            versions = dict.fromkeys(indices, 0)  # How often each run changed
            while is_changed:
                is_changed = False
                for index in indices:
                    for axis in range(len(sols.shape)):
                        for step in (-1, 1):
                            other = index[:axis] + (index[axis] + step,) + index[axis + 1 :]
                            if index in infeasible or not 0 <= other[axis] < sols.shape[axis]:
                                continue
                            design, key = sols[other], (index, other, versions[index], versions[other])
                            if design is None or key in checked:
                                continue
                            checked.add(key)
                            here = scores[index]
                            better = here - tolerance * abs(here) if _onp.isfinite(here) else _onp.inf
                            is_continued = is_chained and here == _onp.inf and scores[other] < _onp.inf
                            if not (is_continued or check_neighbors):
                                continue
                            if not is_continued:
                                f, violation = self._score(
                                    {**parameters[index], **{v.node: design._values[v.node] for v in variables}}
                                )
                                if not (violation <= feasible and f < better):
                                    continue
                            label = f"Run {numbers[index]}/{n_runs} again, from run {numbers[other]}"
                            status = statuses[index]  # Stays, unless the new solution replaces this one
                            if is_chained:
                                sol = run(index, label, design)
                            else:
                                warm_start_duals = self._warm_start_duals
                                self.set_initial(design)
                                self._warm_start_duals = warm_start_duals
                                sol = run(index, label)
                            score = self._score_of(sol)
                            if not score < better:
                                statuses[index] = status
                                if verbose:
                                    print("  Not better: the solution before stays." if here < _onp.inf else "  Failed again.")
                                continue
                            assert sol is not None
                            sol.stats()["resolved_from"] = other
                            sols[index], scores[index], resolved[index] = sol, score, other
                            if is_continued:
                                continued.add(index)
                            versions[index] += 1
                            is_changed = True
        if not keeps_initial and last_index is not None:
            warm_start_duals = self._warm_start_duals
            self.set_initial(sols[last_index])
            self._warm_start_duals = warm_start_duals
        for is_failed, noun, how in [
            (False, "run", "again from a neighbor's design that was feasible there and better"),
            (True, "failed run", "again from a neighbor that converged"),
        ]:
            these = [i for i in resolved if (i in continued) == is_failed]
            if verbose and these:
                print(
                    f"Solved {_count(len(these), noun)} {how}: "
                    + ", ".join(f"run {numbers[i]} from run {numbers[resolved[i]]}" for i in these)
                    + "."
                )
        self._warn_missed([(f"run {numbers[i]}", sols[i]) for i in indices], "runs")
        flagged, changed, wrong = self._check_held_of_runs({str(numbers[i]): sols[i] for i in indices})
        of_runs = lambda labels: f"the solution{'s of runs' if len(labels) > 1 else ' of run'} {_ranges(list(map(int, labels)))} of {n_runs}"
        if flagged:
            self._warn_held(changed, of_runs(flagged))
        self._warn_wrong(wrong, of_runs)

        failed = [str(numbers[i]) for i in indices if _failed(sols[i])]
        if verbose and failed:
            words = sorted({statuses[i] for i in indices if _failed(sols[i])})
            is_local = any(statuses[i] == "infeasible" and i not in infeasible for i in indices if _failed(sols[i]))
            # The failed runs that were solved again from their neighbors: those with one that converged, whose
            # parameters break no constraint that no variable can change
            retried = [
                str(numbers[i])
                for i in indices
                if is_chained and _failed(sols[i]) and i not in infeasible
                and any(
                    0 <= i[axis] + step < sols.shape[axis]
                    and self._score_of(sols[i[:axis] + (i[axis] + step,) + i[axis + 1 :]]) < _onp.inf
                    for axis in range(sols.ndim)
                    for step in (-1, 1)
                )
            ]
            runs = f"{'runs' if len(retried) > 1 else 'run'} {', '.join(retried)}"
            print(
                f"{len(failed)} of {_count(n_runs, 'run')} failed ({', '.join(words)}): {', '.join(failed)}"
                + (f"; {runs} also from each neighbor that converged" if retried else "")
                + ". `sweep.status` says why for each"
                + (
                    '; "infeasible" means that the solver found no solution from where it started, which is no proof '
                    "that none exists"
                    if is_local
                    else ""
                )
                + "."
            )

        result = sols.view(_SweepResultByRun if return_callable else SweepResult)
        result.opti, result.status = self, statuses
        return result

    @_options_by_name()
    def solve_multistart(
        self,
        n_starts: int = 20,
        *,
        spread: float = 0.5,
        seed: int = 0,
        verbose: bool = True,
        solve_kwargs: dict | None = None,
        starts: Sequence["OptiSol | str | Path | dict[Unsolved | str, Vectorizable] | pd.Series"] = (),
        processes: int = 1,
        within_bounds: bool = False,
        build: Callable[[], "Opti"] | None = None,
        **solve_options: Unpack[_MultistartSolveOptions],
    ) -> "MultistartResult":
        """
        Solve the optimization problem from several initial guesses, and return the distinct local optima.

        IPOPT is a local optimizer: if a problem has several local optima, which one it finds
        depends on the initial guess. If this method finds only one optimum, that is a good
        sign, but not a proof that there is no better one. How many starts reach each optimum,
        and how far apart their objectives are, say how much that matters.

        Parameters
        ----------
        n_starts : int
            The number of generated starts. The first one is your initial guess; the others are
            shifted from it by Sobol' points (a quasi-random sequence, which covers the space more
            evenly than random points), by up to `spread`. Each variable is one dimension of the
            sequence: all elements of a vector variable move together, so that the initial guess
            of a trajectory stays smooth.
        spread : float
            How far to move the initial guesses: by up to this many times each variable's `scale`
            in either direction, which by default is the size of its initial guess. For example,
            0.5 makes a guess of 10 vary from 5 to 15. Log-transformed variables are multiplied by
            a factor of up to exp(spread) instead.
        within_bounds : bool
            If True, each element with a `lower` and an `upper` (as declared in
            `opti.variable()`) takes its starts from all the way between them instead, uniformly in
            the solver's units (so for a log-transformed variable, in its logarithm), and the other
            elements are kept within a bound that they have. This searches the whole box, so the
            solves often take more iterations, and starts far from the feasible designs, as with
            loose bounds for safety, can fail.
        seed : int
            The seed of the scrambling of the Sobol' points. With the same seed, you get the same
            initial guesses.
        verbose : bool
            If True, prints the result (see below).
        solve_kwargs : dict | None
            The old way to give the keywords of each solve, as a dictionary. It still works, with a
            `DeprecationWarning`.
        starts : Sequence[OptiSol | str | Path | dict[Unsolved | str, Vectorizable] | pandas.Series]
            Starts of your own, solved after your initial guess and before the generated ones,
            such as the optima of other studies of the same problem. Each is a solution of this
            problem (perhaps with other parameter values; its variables are the start, as
            `opti.set_initial(sol)` takes them); a checkpoint file of `solve(checkpoint=...)`
            or a record of `sol.save()`, or a row of `asb.load_records()`, such as `table.loc[i]`
            (as `opti.set_initial(path)` reads them); or a dictionary of initial guesses
            by variable, such as `{span: 3, chords: [0.3, 0.2]}`, or by the label of a variable in a
            checkpoint or record, such as `{"span (design.py:12)": 3}`, with your initial guess for
            the other variables. Only the variables are taken, not the dual variables.
        processes : int
            How many solves run at once, each in a process of its own, which builds the solver once
            and solves its starts with it. Without `build`, on Linux only, each process starts as a
            copy of this one (`fork`), with this `Opti`. (A process with threads, such as after JAX
            or PyTorch ran in it, may hang after `fork`, and Python warns of that.) On macOS and
            Windows, processes start anew (`spawn`; on macOS, `fork` can crash, as its system
            libraries run threads), and an `Opti` can't be pickled to them, so `processes` needs
            `build` there.
        build : Callable[[], Opti] | None
            For `processes`: a function that builds this problem and returns its `Opti`, which each
            process calls once. Then the processes start anew (`spawn`), on any system. It, and
            the keywords of the solves, must be picklable: a function of a module, not a lambda or a function
            in a function. It must build the same problem, with the same variables, constraints and
            parameters in the same order; the values of the parameters come from its `Opti`.
        **solve_options
            The keywords of `Opti.solve()` for each solve, such as `max_iter=500`, but `verbose`,
            which is this method's own, and `warm_start`. By default, each solve is quiet, and stops
            after 200 iterations.

        Returns
        -------
        MultistartResult
            The distinct local optima, as a list of their solutions, with the best one first.
            Solves that fail are left out. If all of them fail, this raises a RuntimeError; but with
            `on_failure="best"` or "last", it returns the feasible points where they ended, as
            `solve()` gives them (within `feasibility_tolerance`, or IPOPT's `constr_viol_tol`), with
            one warning: none is an optimum (`sol.success` is False), and the best one is first. Then
            it raises only if none of them is feasible. A failed start warns of nothing on its own:
            the result says how each ended.
            Called with an expression `x`, as in `optima(x)`, it gives the value of `x` at each
            optimum, along the first axis; with a list, tuple or dictionary of them, one of the same kind,
            of such arrays.
            Its attribute `runs` has, for each start in order, a dictionary of its "start" ("initial
            guess", "given 1", ... or "Sobol' 1", ...), its "status" (as `sol.status`; "failed" if
            the solve raised an error, whose type and message are then its "error", else None), the
            solver's own "return_status", "success", the "objective" (as you gave it to `minimize()` or
            `maximize()`), the largest "violation" of a constraint (divided by the constraint's `scale`,
            as `sol.violation["scaled"]`), the "iterations", and the "optimum" that it reached (its
            index in the list), or None.
            `counts` has how many starts reached each optimum. Printed, it shows these, and the
            best, median and worst objective of the starts that converged. Afterwards,
            `opti.value(x)` and `opti.stats()` are those of the best one.

            Two solutions count as the same optimum if each element of the variables agrees within
            √ε times its own size: the larger of its two values and of the variable's `scale` (by
            default, its initial guess), in absolute value. ε is the tolerance that the solves met:
            `tolerance`, or for a solve that stopped at an acceptable point, the acceptable one; so
            √ε is 1e-4 for the default tolerance, 1e-8. (The solver stops once each constraint's
            dual times its distance to its limit is below about ε. At a constraint that is only just
            active, both are small, so the solutions from several starts can differ by up to √ε
            there.) This also counts as one an optimum at zero of a log-transformed variable, whose
            logarithm can stop anywhere on its way to minus infinity. Where an optimum is very flat
            in the solver's units (a `scale` far from the value), a start can stop further away and
            count as another optimum of the same objective: give the variable a `scale` near its value.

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
        >>> sols(x)  # x at each optimum: -2.03 and 1.97
        >>> print(sols)  # Each start, and how many reached each optimum
        >>> sols = opti.solve_multistart(starts=[{x: -3}, sols[1]])  # Starts of your own, too

        On Linux, `processes=8` runs them in 8 processes. Where new processes start anew (macOS, Windows), it also needs
        `build=`, a function of a module that builds the problem.
        """
        self._finish_start()
        from scipy.stats import qmc

        solve_kwargs = _solve_kwargs(solve_kwargs, dict(solve_options))
        if n_starts < 0 or n_starts + len(starts) == 0:
            raise ValueError("`n_starts` is the number of generated starts, at least 0, and there must be some start.")
        if processes < 1:
            raise ValueError("`processes` is a number of processes, at least 1.")

        ### Find the size of each element: its value for one `scale`, or for one unit of the logarithm.
        variables = self._problem.variables
        inputs = {v.symbol.node: v for v in self._variables}
        inputs = [inputs[symbol.node] for symbol in variables]
        sizes = _flatten(
            [
                np.ones(v.value.shape) / (self._value_now(v.scale) if v.is_log else 1)
                for v in inputs
            ]
        )
        variable_of_element = np.repeat(
            np.arange(len(inputs)), [v.value.size for v in inputs]
        )
        x = self.x
        assert isinstance(x, Unsolved)  # There are variables, as the Sobol' points need some
        initial_x = self.initial()(x)

        ### The starts, as the solver sees them
        points, labels = ([initial_x], ["initial guess"]) if n_starts else ([], [])
        save_to_cache_on_solve = self.save_to_cache_on_solve
        warm_start_duals = self._warm_start_duals
        self.save_to_cache_on_solve = False
        self._held_quiet = True
        self._checks_later = True  # Only the optima kept are checked, after the runs
        try:
            for k, start in enumerate(starts, 1):
                self.set_initial(x, initial_x)
                if isinstance(start, OptiSol):
                    self.set_initial(start)
                elif isinstance(start, (str, Path)) or _is_row(start):
                    self.set_initial(cast("str | Path | pd.Series", start))
                elif isinstance(start, dict):
                    by_label = dict(self._checkpoint_keys())
                    for variable, value in start.items():
                        if isinstance(variable, str):
                            if variable not in by_label:
                                raise ValueError(
                                    f"Start {k} has the label {variable!r}, which is not a variable here. The labels of the "
                                    f"variables: {', '.join(map(repr, by_label))}."
                                )
                            variable = cast(Unsolved, by_label[variable].array)
                        self.set_initial(variable, value)
                else:
                    raise TypeError(
                        f"Start {k} is of the type {type(start).__name__}. A start is a solution of this problem (an "
                        "`OptiSol`), a checkpoint or record file (a path), a row of `asb.load_records()` (a pandas "
                        "Series), or a dictionary of initial guesses by variable or by label. For an array of all "
                        "variables as the solver sees them, use `{opti.x: array}`."
                    )
                points.append(self.initial()(x))
                labels.append(f"given {k}")
            self._warm_start_duals = False
            if n_starts > 1:
                sobol = qmc.Sobol(d=len(inputs), rng=seed)
                # (A power of 2 of them is balanced, of which these are the first ones)
                samples = sobol.random_base2(int(_onp.ceil(_onp.log2(n_starts - 1))))[: n_starts - 1]
                samples = samples[:, variable_of_element]
                shifted = initial_x + spread * (2 * samples - 1) * sizes
                if within_bounds:
                    lower, upper = self._bounds_of_elements()
                    is_bounded = _onp.isfinite(lower) & _onp.isfinite(upper)
                    with _onp.errstate(invalid="ignore"):  # (Infinite where there are no bounds, and not taken)
                        within = lower + samples * (upper - lower)
                    shifted = _onp.where(is_bounded, within, _onp.clip(shifted, lower, upper))
                points.extend(shifted)
                labels.extend(f"Sobol' {k}" for k in range(1, n_starts))
            solved = self._solve_from_each(points, solve_kwargs, processes, build)
        finally:
            self.set_initial(x, initial_x)
            self.save_to_cache_on_solve = save_to_cache_on_solve
            self._warm_start_duals = warm_start_duals
            self._held_quiet = False
            self._checks_later = False

        ### Each start's result
        tolerance, acceptable, _ = self._tolerances(solve_kwargs)
        runs, scores = [], []
        for label, (sol, error) in zip(labels, solved):
            run = {"start": label, "status": "failed", "success": False, "objective": _onp.nan, "violation": _onp.nan}
            run |= {"return_status": None, "iterations": None, "optimum": None, "error": None}
            f = _onp.nan
            if sol is None:
                run["error"] = f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"
            else:
                f, violation = self._score_of_sol(sol)
                run |= {"status": sol.status, "return_status": sol.stats()["return_status"], "success": sol.success}
                run |= {"objective": -f if self._maximize else f, "violation": violation}
                run["iterations"] = sol.iterations
            runs.append(run)
            scores.append(f)
        kept = sorted((i for i, run in enumerate(runs) if run["success"]), key=lambda i: scores[i])
        on_failure = solve_kwargs.get("on_failure", _OLD_ON_FAILURE.get(solve_kwargs.get("behavior_on_failure"), "raise"))
        if not kept and on_failure != "raise":
            # None converged: the feasible points where the solves ended, as `solve()` gives them, the best one first
            feasible = solve_kwargs.get("feasibility_tolerance") or self._tolerances(solve_kwargs)[2]
            ended = [i for i, (sol, error) in enumerate(solved) if sol is not None and error is None]
            kept = sorted((i for i in ended if runs[i]["violation"] <= feasible), key=lambda i: scores[i])  # (Not NaN)
            if kept:
                import warnings

                from aerosandbox.common import _user_stacklevel

                warnings.warn(
                    f"The solve failed from each of the {len(points)} initial guesses. Returning the feasible points "
                    f'where {_count(len(kept), "solve")} ended, as `on_failure="{on_failure}"` gives them: none is an '
                    "optimum (`sol.success` is False); the best one is first. `print(result)` shows how each ended.",
                    stacklevel=_user_stacklevel(),
                )
        if not kept:
            errors = [error for _, error in solved if error is not None]
            raise RuntimeError(
                f"The solve failed from each of the {len(points)} initial guesses."
            ) from (errors[-1] if errors else None)
        best = cast(OptiSol, solved[kept[0]][0])
        self._newest_values, self._newest_stats = best._values, best._stats  # The point of `opti.value()`

        ### Merge the solutions that agree, starting with the best one
        optima: list[tuple] = []  # (run, values of the variables, radius)
        counts: list[int] = []
        own_sizes = _onp.abs(_flatten([_spread(self._value_now(v.size), v.value.shape) for v in inputs]))
        for i in kept:
            sol = cast(OptiSol, solved[i][0])
            x_value = _onp.asarray(_flatten(sol._get_numbers([v.array for v in inputs])), dtype=float)
            radius = _onp.sqrt(acceptable if runs[i]["status"] == "acceptable" else tolerance)
            for k, (_, x_there, radius_there) in enumerate(optima):
                size = _onp.maximum(own_sizes, _onp.maximum(_onp.abs(x_value), _onp.abs(x_there)))
                if _onp.all(_onp.abs(x_value - x_there) <= max(radius, radius_there) * size):
                    runs[i]["optimum"] = k
                    counts[k] += 1
                    break
            else:
                runs[i]["optimum"] = len(optima)
                optima.append((i, x_value, radius))
                counts.append(1)

        result = MultistartResult([solved[i][0] for i, *_ in optima], runs, counts)
        self._warn_missed([(f"optimum {k}", solved[i][0]) for k, (i, *_) in enumerate(optima)], "optima")
        if verbose:
            print(result)
        flagged, changed, wrong = self._check_held_of_runs({str(i): sol for i, (sol, _) in enumerate(solved)})
        self._warn_wrong(wrong, lambda labels: f"the solutions from {len(labels)} of the {len(points)} starts (" + ", ".join(runs[int(i)]["start"] for i in labels) + ")")
        if flagged:
            reached = sorted({runs[int(i)]["optimum"] for i in flagged})
            self._warn_held(
                changed,
                f"the solutions from {len(flagged)} of the {len(points)} starts ("
                + ", ".join(runs[int(i)]["start"] for i in flagged)
                + f"; {'optimum' if len(reached) == 1 else 'optima'} " + ", ".join(map(str, reached)) + " of the result)",
            )
        return result

    def _bounds_of_elements(self) -> tuple[_onp.ndarray, _onp.ndarray]:
        """
        The lower and upper bound of each element of `opti.x` from the `lower` and `upper` of its variable, as
        the solver sees them (infinite where there is none), with the present values of the parameters.
        """
        n = self.nx
        lower, upper = _onp.full(n, -_onp.inf), _onp.full(n, _onp.inf)
        bounds = [c for c in self._constraints if c.role is not None and _depends_on_variables(c.g)]
        if bounds:
            rows, columns, slopes = _get_engine().jacobian(_flatten([c.g for c in bounds]), self._problem.variables)
            at = OptiSol(self, _values={**self.initial()._values, **self._get_values(self._parameters)})
            slopes, below, above = (
                _onp.asarray(v, dtype=float)
                for v in at([slopes, _flatten([c.lower for c in bounds]), _flatten([c.upper for c in bounds])])
            )
            # Each row is the element times a positive number (1, but for rounding), but for a limit that has variables
            alone = _onp.bincount(rows)[rows] == 1
            _onp.fmax.at(lower, columns[alone], below[rows[alone]] / slopes[alone])
            _onp.fmin.at(upper, columns[alone], above[rows[alone]] / slopes[alone])
        return lower, upper

    def _beyond_bounds(
        self, start: "OptiSol", start_values: _onp.ndarray, lbg: _onp.ndarray, ubg: _onp.ndarray
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        """
        For `check(bounds=True)`: move each element of `opti.x` that has a bound of its own just across it, and, where the
        model is not finite there, just inside it, the other elements at `start`, and evaluate the objective and the
        constraints (their values only, by one function kept until the problem changes). `start_values`, `lbg` and `ubg`
        are theirs at `start`, the objective in row 0.

        Take the tightest declared bound or affine inequality on a whole variable in solver coordinates. A tangent of
        a nonlinear constraint is no bound. Step by IPOPT's default relaxation factor times max(1, abs(bound)).

        Returns one dictionary for each element, side and kind where an output that is finite at `start` is not (or the
        model raises an error): just beyond the bound only, or already just inside it; those whose start is nearest to the
        bound first; and the items of the two problems of `check()` that list them by variable and side, of each kind.
        """
        problem = self._problem
        symbols = problem.variables
        ends = _onp.cumsum([v.size for v in symbols], dtype=int)
        starts_of = {v.node: (i, int(end) - v.size) for i, (v, end) in enumerate(zip(symbols, ends))}
        bounds = dict(zip(("lower", "upper"), self._bounds_of_elements()))
        row = 1
        for c in problem.constraints:
            rows, row = slice(row, row + c.g.size), row + c.g.size
            if type(c.g) is not Unsolved or c.lower is c.upper or c.role is not None:
                continue
            base, factor, offset = _graph_check._affine(c.g.node)
            found = starts_of.get(base) if type(base) is _unsolved.Node else None
            if found is None or symbols[found[0]].shape != c.g.shape:
                continue
            factor, offset = (_onp.broadcast_to(_onp.asarray(k, dtype=float), c.g.shape).ravel() for k in (factor, offset))
            with _onp.errstate(divide="ignore", invalid="ignore"):
                low, high = (lbg[rows] - offset) / factor, (ubg[rows] - offset) / factor
            low, high = _onp.where(factor > 0, low, high), _onp.where(factor > 0, high, low)
            columns = found[1] + _onp.flatnonzero(factor != 0)
            _onp.fmax.at(bounds["lower"], columns, low[factor != 0])
            _onp.fmin.at(bounds["upper"], columns, high[factor != 0])

        outputs = self._whole("outputs", lambda: [problem.f, *(c.g for c in problem.constraints)])
        if not is_unsolved(outputs):
            return [], [], []
        x = _onp.asarray(start(self.x), dtype=float).ravel()
        is_finite = _onp.isfinite(start_values)
        declarations = {v.symbol.node: v for v in self._variables}

        def at(column: int, value: float) -> Values:
            """The starting point with this one element moved."""
            i = int(_onp.searchsorted(ends, column, side="right"))
            symbol = symbols[i]
            moved = _onp.array(start._values[symbol.node], dtype=float)
            moved.flat[column - (ends[i] - symbol.size)] = value
            return {**start._values, symbol.node: moved}

        previous: dict = {}  # Only for this check: consecutive probes differ at most in two elements.

        def bad_at(column: int, value: float) -> tuple[_onp.ndarray, str | None]:
            """The rows, finite at the start, that are not finite at this point, or the error that the model raises there."""
            try:
                [got] = _get_engine().evaluate([outputs], at(column, value), self._evaluators, previous=previous)
            except Exception as error:  # An error of the model there is what this looks for, but Ctrl-C stops it
                engine = load_casadi_engine()
                engine._raise_if_interrupted(error)
                return _onp.array([], dtype=int), engine._error_text(error)
            return _onp.flatnonzero(~_onp.isfinite(_onp.ravel(got)) & is_finite), None

        def describe_rows(rows: _onp.ndarray) -> list[str]:
            return ["the objective"] * bool(_onp.any(rows == 0)) + self._describe_constraints(rows[rows > 0] - 1)

        entries, groups = [], {}
        for side, sign in (("lower", -1), ("upper", 1)):
            for column in _onp.flatnonzero(_onp.isfinite(bounds[side])):
                bound = float(bounds[side][column])
                step = 1e-8 * max(1.0, abs(bound))
                rows, error = bad_at(column, bound + sign * step)
                if not rows.size and error is None:
                    continue
                inside = float(_onp.clip(bound - sign * step, bounds["lower"][column], bounds["upper"][column]))
                inside_rows, inside_error = bad_at(column, inside)
                # An exception inside the bound leaves no way to tell which outputs fail only beyond it.
                kinds = []
                if inside_rows.size or inside_error is not None:
                    kinds.append((True, inside_rows, inside_error))
                if inside_error is None:
                    only_beyond = _onp.setdiff1d(rows, inside_rows)
                    if only_beyond.size or error is not None:
                        kinds.append((False, only_beyond, error))
                i = int(_onp.searchsorted(ends, column, side="right"))
                element = int(column - (ends[i] - symbols[i].size))
                declaration = declarations[symbols[i].node]

                def in_user_units(point: Values) -> float:
                    return float(_onp.ravel(OptiSol(self, _values=point)(declaration.array))[element])

                user_bound = in_user_units(at(column, bound))
                user_start = in_user_units(start._values)
                for is_inside, kind_rows, kind_error in kinds:
                    probe = inside if is_inside else bound + sign * step
                    entry = {
                        "variable": _describe_elements(*_describe_variable(declaration), [element], symbols[i].shape),
                        "side": side, "bound": user_bound, "at": in_user_units(at(column, probe)),
                        "start": user_start, "inside": is_inside,
                        "distance": float(abs(x[column] - bound)), "outputs": describe_rows(kind_rows), "error": kind_error,
                    }  # fmt: skip
                    entries.append(entry)
                    groups.setdefault((is_inside, i, side), []).append((entry, element))
        entries.sort(key=lambda e: e["distance"])

        items: dict[bool, list[tuple[float, str]]] = {False: [], True: []}
        for (is_inside, i, side), members in groups.items():
            members.sort(key=lambda member: member[0]["distance"])
            entry, element = members[0]
            name = _describe_elements(
                *_describe_variable(declarations[symbols[i].node]), sorted(e for _, e in members), symbols[i].shape
            )
            if len(members) > 1:
                name += f"; element {_get_index(element, symbols[i].shape)}"
            which = "inside" if is_inside else ("below" if side == "lower" else "above")
            where = f"at {entry['at']:.10g}, just {which} it"
            what = entry["error"] or ", ".join(entry["outputs"][:3]) + (
                f" and {len(entry['outputs']) - 3} more" if len(entry["outputs"]) > 3 else ""
            )
            items[is_inside].append((entry["distance"], (
                f"{name} starts at {entry['start']:.3g} ({entry['distance']:.1e} in the solver's units from its {side} "
                f"bound, {entry['bound']:.3g}); {where}: {what}"
            )))  # fmt: skip
        beyond, inside = ([text for _, text in sorted(items[k], key=lambda item: item[0])] for k in (False, True))
        return entries, beyond, inside

    def _solve_from_each(
        self, points: list[_onp.ndarray], solve_kwargs: dict, processes: int, build: Callable[[], "Opti"] | None
    ) -> list[tuple["OptiSol | None", BaseException | None]]:
        """
        Solve from each of these values of `opti.x`: the solution, also of a failed solve, and the error, if any. In
        `processes` processes at once, if more than 1: forked on Linux, or else started anew with `build()`.
        """
        if processes == 1 or len(points) == 1:
            return [_solve_from(self, point, solve_kwargs) for point in points]

        import concurrent.futures
        import multiprocessing
        import sys

        if build is not None:
            context = multiprocessing.get_context("spawn")
        elif sys.platform.startswith("linux"):
            context = multiprocessing.get_context("fork")
            _in_process[:] = [self, solve_kwargs]
        else:
            raise ValueError(
                f"On this system ({sys.platform}), new processes start anew (`spawn`), and an `Opti` can't be pickled to "
                "them. Give `build=`: a function of a module that builds this problem and returns its `Opti`, which each "
                "process calls once. Or solve with `processes=1`."
            )
        try:
            with concurrent.futures.ProcessPoolExecutor(
                min(processes, len(points)), mp_context=context, initializer=_start_process, initargs=(build, solve_kwargs)
            ) as pool:
                results = list(pool.map(_solve_in_process, points))
        finally:
            _in_process.clear()
        problem, base = self._problem, self.initial()._values
        nodes = [*(x.node for x in problem.variables), *(c.dual.node for c in problem.constraints)]
        nodes += [p.symbol.node for p in self._parameters]
        solved = []
        for arrays, stats, error in results:
            sol = None
            if arrays is not None:
                values = {**base, **{node: value for node, value in zip(nodes, arrays, strict=True) if value is not None}}
                sol = OptiSol(self, _values=values, _stats=stats, _has_derivatives=error is None)
            solved.append((sol, None if error is None else RuntimeError(error)))
        return solved

    ### Debugging Methods
    @staticmethod
    def _describe_all(
        arrays: list, descriptions: Callable, indices: ArrayLike
    ) -> list[str]:
        """Describe the arrays that some elements belong to, if the elements of all arrays count one after the other."""
        ends = np.cumsum(np.array([np.size(x) for x in arrays]))
        elements = {}  # index of the array : its elements
        for index in np.unique(indices):
            i = int(np.searchsorted(ends, index, side="right"))
            start = ends[i] - np.size(arrays[i])
            elements.setdefault(i, []).append(int(index - start))
        return [
            _describe_elements(*descriptions(i), elements[i], np.shape(arrays[i]))
            for i in elements
        ]

    def _describe_variables(self, indices: ArrayLike) -> list[str]:
        """
        Describe the variables that some elements of `opti.x` belong to, in a few words each.
        """
        symbols = self._problem.variables
        declarations = {v.symbol.node: v for v in self._variables}
        return self._describe_all(
            symbols,
            lambda i: _describe_variable(declarations[symbols[i].node]),
            indices,
        )

    def _describe_constraints(self, indices: ArrayLike) -> list[str]:
        """
        Describe the constraints that some elements of `opti.g` belong to, in a few words each.
        """
        return self._describe_all(
            [c.g for c in self._constraints],
            lambda i: self._describe_constraint(self._constraints[i]),
            indices,
        )

    @staticmethod
    def _describe_constraint(constraint: _Constraint) -> tuple[str, str]:
        """
        Describe a constraint in a few words, and give its location; see `_describe_declaration()`.
        """
        description, location = _describe_declaration(
            constraint.declaration, constraint.list_index
        )
        description = constraint.scope + (constraint.of_variable or description)  # (A `name` begins with the scopes)
        if constraint.name is not None:
            description = _name_in_list(constraint.name, constraint.list_index)
        if constraint.role is not None:  # Then, this describes a variable.
            description += f" ({constraint.role})"
        return description, location

    @staticmethod
    def _get_constraint_limits(
        problem: Problem[_Constraint], point: "OptiSol"
    ) -> np.ndarray:
        """
        Get the size of the limit of each element of `opti.g`, so that changes of it can be given in percent.

        For `x <= 10`, this is 10. For constraints with expressions on both sides, this is the
        size of the larger one. If the limit is zero (or if there is none, i.e., it is
        infinite), then no change of it can be given in percent, so this is NaN.
        """
        limits = []
        for c in problem.constraints:
            if c.log_bound is not None:
                # Then, a change of 1% is a shift of the logarithm by 0.01.
                sizes = [1 / np.asarray(c.unit) if np.is_number(c.unit) else 1 / c.unit]
            else:
                sizes = [np.abs(side) for side in c.sides]
            limits.append([_spread(size, c.g.shape) for size in sizes])
        limits = [
            functools.reduce(np.maximum, sizes) for sizes in point._get_numbers(limits)
        ]
        limits = cast(np.ndarray, _flatten(limits))  # Of numbers: those of a point
        return np.where((limits == 0) | np.isinf(limits), np.nan, limits)

    @contextlib.contextmanager
    def _adding_states(self) -> Generator[None, None, None]:
        """
        Within this, an analysis of AeroSandbox adds its states, the variables that its own equations determine (such as
        a `Trim`'s angles), or these equations: `OptiSol.explain()` lets the states follow along these equations.
        """
        n_variables, n_constraints = len(self._variables), len(self._constraints)
        yield
        for v in self._variables[n_variables:]:
            v.is_state = not v.is_design
        for c in self._constraints[n_constraints:]:
            c.of_states = c.lower is c.upper and not c.of_design

    @contextlib.contextmanager
    def _adding_design(self) -> Generator[None, None, None]:
        """
        Within this, an analysis of AeroSandbox adds variables of the design, which no equation of its own determines,
        such as a beam's diameter where it is given none, and constraints of the design: no states, nor equations of
        them, also within `_adding_states()`. `analyze()` holds them, and refuses to hold any other variable that
        AeroSandbox's own code declares.
        """
        n_variables, n_constraints = len(self._variables), len(self._constraints)
        yield
        for v in self._variables[n_variables:]:
            v.is_design = True
        for c in self._constraints[n_constraints:]:
            c.of_design = True

    def _jacobian_at(self) -> tuple:
        """
        `Engine.jacobian_at()` of the objective and the constraints, one below the other (row 0 is the objective), by the
        variables: the solver's own, or one kept until the problem changes.
        """
        found = None if self._engine is None else self._engine.own_jacobian_at()
        if found is None:
            if "check" not in self._evaluators:
                problem = self._problem
                rows = _flatten([problem.f, *(c.g for c in problem.constraints)])
                self._evaluators["check"] = _get_engine().jacobian_at(rows, problem.variables)
            found = self._evaluators["check"]
        return found

    @_restores_parameters
    def explain_infeasibility(
        self, parameter_mapping: dict[Unsolved, Vectorizable] | None = None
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
        parameter_mapping : dict[Unsolved, Vectorizable] | None
            [Optional] Values of parameters that hold only for this, as in `Opti.solve()`.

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
              units of the constraint or, for a `lower` or `upper`, of the variable).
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
        self._set_parameters(parameter_mapping)
        self._check_parametric_constraints()  # No change of the variables can satisfy these.

        problem, initial = self._problem, self.initial()

        ### Express all constraints relative to the sizes of their limits.
        limits = self._get_constraint_limits(problem, initial)
        sizes = np.where(np.isfinite(limits), limits, 1)
        g = self.g / sizes
        _, lbg, ubg = initial._get_constraints()
        lbg, ubg = lbg / sizes, ubg / sizes
        is_equality = lbg == ubg

        n = len(problem.constraints)
        constraint_of_element = np.repeat(
            np.arange(n), [c.g.size for c in problem.constraints]
        )

        for relax_equalities in (False, True):
            ### Solve the problem where each constraint has a change of its limit, which is an additional variable.
            can_change = relax_equalities | ~is_equality
            fixed = np.flatnonzero(~can_change)
            below = np.flatnonzero(can_change & np.isfinite(lbg))
            above = np.flatnonzero(can_change & np.isfinite(ubg))
            elements = np.concatenate((fixed, below, above)).astype(int)

            changes = _unsolved.make_input(np.ones(n), "changes")
            changes_of_elements = changes[constraint_of_element]
            relaxed = [
                (g[fixed], lbg[fixed], ubg[fixed]),
                (
                    (g + changes_of_elements)[below],
                    lbg[below],
                    np.full(len(below), np.inf),
                ),
                (
                    (g - changes_of_elements)[above],
                    np.full(len(above), -np.inf),
                    ubg[above],
                ),
                (changes, np.zeros(n), np.full(n, np.inf)),
            ]
            relaxed = [
                Constraint(
                    *parts, _unsolved.make_input(np.zeros(len(parts[1])), "dual")
                )
                for parts in relaxed
            ]
            engine = _get_engine()(
                Problem(
                    [*problem.variables, changes],
                    problem.parameters,
                    np.sum(changes),
                    relaxed,
                ),
                detect_simple_bounds=True,  # For `changes >= 0`
            )
            start = {c.dual.node: np.zeros(c.dual.shape) for c in relaxed}
            values, stats = engine.solve(
                {**initial._values, changes.node: np.ones(n), **start}
            )
            if stats["success"]:
                break
        else:
            raise RuntimeError(
                "Could not explain this: even the problem where all constraints can change could not be solved from "
                f"this initial guess (status: '{stats['return_status']}').\n"
                "To look for other mistakes in the model, run `print(opti.check())`."
            )

        ### Find out which constraints change, and which ones make them change.
        # Both the changes and the multipliers are in units of the size of the limit, so that 1 is large for both.
        tolerance = 1e-5
        change_of_constraint = values[changes.node]
        multipliers = np.abs(_flatten([values[c.dual.node] for c in relaxed[:3]]))
        in_conflict = np.isin(np.arange(self.ng), elements[multipliers > tolerance]) | (
            change_of_constraint[constraint_of_element] > tolerance
        )

        # If the limit is an expression, its size has changed since the initial guess.
        point = OptiSol(self, _values={**initial._values, **values})
        limits = self._get_constraint_limits(problem, point)
        changes: list[dict[str, Any]] = []
        for i, (constraint, change) in enumerate(
            zip(problem.constraints, change_of_constraint)
        ):
            if change > tolerance:
                elements = np.flatnonzero(constraint_of_element == i)
                bound = 1 if constraint.log_bound is None else constraint.log_bound
                unit, log_bound = (
                    np.ravel(_spread(point(value), constraint.g.shape))
                    for value in (constraint.unit, bound)
                )
                absolute = change * sizes[elements] * unit
                if constraint.log_bound is not None:
                    # Convert it from a shift of the logarithm.
                    if constraint.role == "lower bound":
                        relative = 1 - np.exp(-absolute)
                    else:
                        relative = np.exp(absolute) - 1
                    absolute = relative * log_bound
                else:
                    relative = absolute / (limits[elements] * unit)

                has_limit = np.isfinite(lbg[elements]) | np.isfinite(ubg[elements])
                relative, absolute = relative[has_limit], absolute[has_limit]
                description, location = self._describe_constraint(constraint)
                changes.append(
                    {
                        "constraint": f"`{description}` ({location})",
                        "source": constraint.source,
                        "why": constraint.why,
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
                reason = _reason(change["source"], change["why"])
                lines.append(f"    {change['constraint']} by {amount}" + (f" ({reason})" if reason else ""))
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

    @_restores_parameters
    def check(
        self,
        parameter_mapping: dict[Unsolved, Vectorizable] | None = None,
        *,
        second_derivatives: bool = False,
        at: "OptiSol | None" = None,
        kinks: bool = False,
        bounds: bool = False,
    ) -> _Report:
        """
        Look for mistakes in the model that keep it from being solved, without solving it.

        Use this when a solve fails, or before the first one. It finds:

        * Values and derivatives that are NaN or infinite at the initial guess, with the
          constraint and the variables that they come from, and the step where they start,
          such as "`np.sqrt`, of a negative number". It also looks for NaN and
          infinite values where the solver has to go: where all equality constraints on a
          single variable hold, such as `opti.subject_to(speed[0] == 0)`.

        * With `bounds=True`, values that are NaN or infinite just beyond a variable's bound,
          where the solver can step, such as `np.sqrt(chord)` for `lower=0`. The report lists
          failures just inside the bound separately.

        * Variables that affect neither the objective nor any other variable, so that their
          optimal value is arbitrary.

        * Equality constraints that have more equations than variables.

        * Constraints that repeat others, or that others imply: those with the same
          expression, up to a factor and an offset that are numbers, and limits that are
          numbers. Bounds of variables count, too, as in `x >= 0` for a variable with
          `lower=1`. It removes none of them.

        * Equality constraints whose derivatives at the initial guess are combinations of
          those of the others, to machine precision. (Elsewhere, they may not be.)

        * Steps that kink or jump where the variables move them: `np.abs()`, `np.maximum()`,
          `np.where()` on a comparison of variables, `np.floor()`, `np.interp()`, and the
          functions written with them, such as `np.clip()` and `np.sort()`. Each is named by
          the constraint (or the objective) that it is in, with that one's line: building a
          problem records no lines of its steps, so that it costs nothing more. A `np.where()`
          whose two branches meet with the same value and slope, such as
          `np.where(x < 0, (x + 1) ** 2, 2 * x + 1)`, passes, and so does a smooth function
          such as `np.softmax()`: they are tested where the switch is, near the initial guess.
          Only those shown smooth pass: one that cannot be tested is listed as such. The
          library's own known kinks are listed apart, once, and are not problems.
          It tests them only with `kinks=True`; by default, it lists them, untested.

        It also prints the five constraints that the initial guess violates most, as `sol.show_infeasibilities()` does: a
        start far from feasible can make the solver go far astray in its first iterations.

        All of these are certain, but for the derivatives at the initial guess. If it finds none, the model can still be infeasible,
        unbounded, or badly scaled. For the scaling, it lists the variables and constraints
        furthest from unit scale, the worst first, by their largest derivative at the initial
        guess, as IPOPT sees it after its own scaling: the derivative of the objective or of a
        constraint by a variable (in units of its `scale`, and without its bounds), and of a
        constraint or the objective by any variable. Near 1 is best. IPOPT shrinks
        derivatives over 100 by itself, but enlarges none: there, set the `scale` of the
        variable (`Opti.variable()`) or of the constraint (`Opti.subject_to()`), or try
        `solve(auto_scale=True)`, whose sizes and units the report ends with.

        Parameters
        ----------
        parameter_mapping : dict[Unsolved, Vectorizable] | None
            [Optional] Values of parameters that hold only for this, as in `Opti.solve()`.
        second_derivatives : bool
            [Optional] If True, it also looks for second derivatives that are NaN or infinite at
            the initial guess (of each entry of the Jacobian, by a shift of all variables), which
            break IPOPT's exact Hessian, such as that of `x ** 1.5` at 0, where the first
            derivative is still finite. This differentiates the whole Jacobian once more: cheap
            for small problems, but minutes for large ones with NeuralFoil (a glider of 306
            variables and 672 constraints). Use it when a solve with the exact Hessian fails with
            invalid numbers and the check without it finds nothing. Everything else comes from one
            evaluation of the Jacobian at the initial guess, as numbers (and one more where the
            equality constraints on single variables hold).
        at : OptiSol | None
            [Optional] A point, such as a solution, at which it also says how far it is from the
            switch of each step that kinks or jumps, the nearest first, and which it sits on:
            those within the solver's tolerance (that of the last solve, else 1e-8), in the
            units of the solver's variables. This needs `kinks=True`: without it, `at` changes
            nothing. Everything else is at the initial guess.
        kinks : bool
            [Optional] If True, it tests each step that can kink or jump where its switch is
            (see above), and lists those that do as problems. This builds a function for each
            formula, and evaluates it a few times: about 3 minutes for a glider of 306 variables
            and 672 constraints with NeuralFoil, where the rest takes half a minute, and about 3
            s again for the same initial guess. By default, it lists these steps untested, under
            the key "untested", by function and by the constraint that they are in.
        bounds : bool
            [Optional] If True, move one element at a time just beyond each bound, with all other
            elements at their initial guesses. If the model raises an error or a finite output
            becomes NaN or infinite, check just inside too. The step in solver coordinates is
            `1e-8 * max(1, abs(bound))`. This uses IPOPT's default `bound_relax_factor` on the
            scaled variable, logarithmic for a log-transformed variable. IPOPT can relax an
            inequality by a different amount: it uses the units of the constraint.

            Use `lower` and `upper` to specify bounds. For variables with a numerical scale and no
            log transform, this also recognizes simple linear inequalities on a whole variable,
            such as `opti.subject_to(x >= 0)`. It skips limits that depend on other variables,
            constraints on individual elements such as `x[0] >= 0`, and nonlinear constraints.
            The tightest bound on each side counts.

            This can take minutes on large models. It evaluates the whole model's values once
            per finite bound of each element, and again where it fails. It reuses NeuralFoil
            results when the inputs are identical to the last evaluation's. It can miss failures
            that require two elements to move together.

        Returns
        -------
        dict
            A dictionary that prints as readable text, i.e., `print(opti.check())`. For use in
            scripts, its key "problems" contains a list with one dictionary per problem, each
            with the keys "kind" ("not finite", "no effect", or "overdetermined") and
            "message". Its key "scales" contains the ranking that it prints, with the keys
            "variables" and "constraints" (the objective among them): each a list of up to 5
            dictionaries with the keys "name" (its description, with the element furthest from 1)
            and "size" (that element's largest derivative), then up to 5 whose derivatives are all
            zero at the initial guess, with a "size" of 0. Its key "auto_scale" says what
            `solve(auto_scale=True)` would do, in the same form: "constraints", the 5 whose sizes
            (by which it divides them) are furthest from 1, and "variables", up to 5 of those
            that it gives a unit (the "size"), the furthest from 1 first. Its key "known_kinks" lists
            the library's own known kinks that the model reaches. With `at`, its key "switches" lists up
            to 5 steps that kink or jump, the nearest first, each with the keys "name", "distance",
            "kind" ("kink" or "jump") and "is_on". Its key "violated" lists up to 5 constraints that the initial
            guess violates, the worst first, each with the keys "constraint", "location", "violation" (as written),
            "scaled" (in the solver's units) and "text". The kinds of problems that this adds are
            "repeated", "implied", "dependent" and "kink". With `bounds=True`, the report adds
            the kinds "beyond bound" and "inside bound". The key "bounds" lists one dictionary
            per element, side and kind, nearest to the start first. Its keys are "variable" (with
            the element), "side" ("lower" or "upper"), "bound", "at" (the failing value) and
            "start" in your units, "distance" (from the start to the bound in solver coordinates),
            "inside" (True if the failure occurs just inside, False if only beyond), "outputs"
            (those that fail) and "error" (the model's error message, or None).

        Examples
        --------
        >>> opti = asb.Opti()
        >>> x = opti.variable(init_guess=-1)
        >>> opti.minimize(np.sqrt(x))
        >>> print(opti.check())  # Names x, and the line where it is declared.

        A kink at the optimum:

        >>> opti = asb.Opti()
        >>> x = opti.variable(init_guess=3)
        >>> opti.minimize(np.maximum(x - 1, 1 - x) + x / 2)
        >>> sol = opti.solve(verbose=False, on_failure="last")
        >>> print(opti.check(at=sol, kinks=True))  # Names np.maximum, and how close the point is to its switch.

        A model that is NaN just below a bound, where the solver can step:

        >>> opti = asb.Opti()
        >>> chord = opti.variable(init_guess=0.01, lower=0)
        >>> opti.minimize(chord**0.5 + 1 / chord)
        >>> print(opti.check(bounds=True))  # Names chord, just below its lower bound 0.

        In a script, `assert not opti.check()["problems"]` stops if there are any.
        """
        self._set_parameters(parameter_mapping)
        problems = []

        def add_problem(kind: str, message: str, items: Sequence[str] = ()) -> None:
            max_items = 10
            items = list(dict.fromkeys(items))  # Removes duplicates
            lines = [message, *items[:max_items]]
            if len(items) > max_items:
                lines.append(f"... and {len(items) - max_items} more")
            problems.append({"kind": kind, "message": "\n    ".join(lines)})

        ### Evaluate the model. Below, row 0 is the objective, and the other rows are the constraints.
        problem = self._problem
        x = self.x
        outputs = [problem.f, *(c.g for c in problem.constraints)]
        rows = _flatten(outputs)
        entry_rows, entry_columns, rows_at = self._jacobian_at()

        def evaluate_model(point: OptiSol) -> list:
            lower = _flatten([0, *(c.lower for c in problem.constraints)])
            upper = _flatten([0, *(c.upper for c in problem.constraints)])
            values, derivatives = rows_at(point._values)
            return [values, *(np.ravel(np.asarray(i, dtype=float)) for i in point([lower, upper])), derivatives]

        def add_not_finite(bad_rows, bad_entries, what: str, values: Values | None = None) -> None:
            """
            Adds a problem for the objective and for each constraint in these rows, with the variables of these entries,
            and, at these values, the step where the NaN or infinite numbers start.
            """
            sizes = [c.g.size for c in self._constraints]
            starts = np.cumsum(np.array([0, 1, *sizes]))[:-1]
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
                if values is not None:
                    array = problem.f if group_rows[0] == 0 else self._constraints[group - 2].g
                    origin = _graph_check.describe_origins([array], values)
                    message += f". {origin}" if origin else ""
                variables = self._describe_variables(columns)
                if variables:
                    message += f". It comes from{' one of' * (len(variables) > 1)}:"
                add_problem("not finite", message, variables)

        ### Look for NaN and infinite numbers at the initial guess.
        initial = self.initial()
        initial_x = initial(x)
        values, lbg, ubg, derivatives = evaluate_model(initial)
        initial_values, initial_derivatives = values, derivatives
        # The derivatives as IPOPT sees them. By default (its `nlp_scaling_method` "gradient-based"), it divides each row
        # whose largest derivative at the initial guess is over 100 by that, over 100, so that it becomes 100.
        sizes = np.where(np.isfinite(derivatives), np.abs(derivatives), np.nan)
        row_sizes = np.full(len(values), np.nan)
        _onp.fmax.at(row_sizes, entry_rows, sizes)
        sizes = sizes * np.maximum(100 / np.fmax(row_sizes, 100), 1e-8)[entry_rows]
        # Second derivatives, if asked for: the derivative of each entry of the Jacobian, summed over all elements of x. (This
        # is its derivative by a shift that all elements have in common.)
        checked = [(derivatives, "derivative")]
        if second_derivatives:
            _, _, jacobian = _get_engine().jacobian(rows, problem.variables)
            shift = _unsolved.make_input(0.0, "shift")
            moved = {v.node: v + shift for v in problem.variables}
            moved |= {p.node: p for p in problem.parameters}
            entry, _, second = _get_engine().jacobian(_unsolved.evaluate(jacobian, moved), [shift])
            seconds = np.zeros(len(derivatives))
            seconds[entry] = OptiSol(self, _values={**initial._values, shift.node: np.zeros(())})(second)
            checked.append((seconds, "second derivative"))

        is_reported = ~np.isfinite(values) | np.isnan(lbg) | np.isnan(ubg)
        add_not_finite(
            np.flatnonzero(is_reported),
            ~np.isfinite(derivatives),
            "is NaN or infinite at the initial guess",
            initial._values,
        )
        for entries, name in checked:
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
            ends = np.cumsum(np.array([v.size for v in problem.variables]))
            parts = zip(problem.variables, np.split(set_x, ends[:-1]))
            set_values = {v.node: part.reshape(v.shape) for v, part in parts}
            set_point = OptiSol(self, _values={**initial._values, **set_values})
            values, _, _, derivatives = evaluate_model(set_point)
            # This Newton step is exact only for linear constraints.
            tolerance = 1e-9 * (1 + np.abs(lbg[setting_rows]))
            if np.all(np.abs(values - lbg)[setting_rows] <= tolerance):
                bad_rows = np.flatnonzero(~np.isfinite(values) & ~is_reported)
                add_not_finite(
                    bad_rows,
                    ~np.isfinite(derivatives)
                    & np.isin(entry_columns, np.flatnonzero(set_x != initial_x)),
                    "is NaN or infinite once the equality constraints on single variables hold",
                    set_point._values,
                )

        ### Move each element just across each of its bounds, where the solver can go, and look for NaN and infinity there.
        beyond_bounds, beyond, inside = self._beyond_bounds(initial, initial_values, lbg, ubg) if bounds else ([], [], [])
        if beyond:
            add_problem(
                "beyond bound",
                "These outputs become NaN or infinite (or the model raises an error) just beyond these bounds. "
                "IPOPT's line search can step across a bound. The check steps 1e-8 * max(1, abs(bound)) beyond it "
                "in the solver's units (logarithmic for a log-transformed variable). Start farther inside, move "
                "the bound inward by a margin you would build, or make the model finite there:",
                beyond,
            )
        if inside:
            add_problem(
                "inside bound",
                "Already just inside these bounds, the model is NaN or infinite (or raises an error), though it is "
                "finite at the initial guess, and the solver can go there:",
                inside,
            )

        ### Look for variables without any effect.
        # If there is an objective, an inequality with only one variable (i.e., a bound) is not an effect.
        is_bound = is_lone & ~is_equality & (0 in entry_rows)
        is_bound[0] = False
        has_effect = np.isin(np.arange(x.size), entry_columns[~is_bound[entry_rows]])

        ### Rank the variables and constraints by how far their largest derivative is from 1. For variables, bounds don't count.
        column_sizes, row_sizes = np.full(x.size, np.nan), np.full(len(values), np.nan)
        is_effect = ~is_bound[entry_rows]
        _onp.fmax.at(column_sizes, entry_columns[is_effect], sizes[is_effect])
        _onp.fmax.at(row_sizes, entry_rows, sizes)

        def rank(
            of_elements: np.ndarray, lengths: list[int], describe: Callable
        ) -> list[dict]:
            """
            Return the 5 arrays whose largest size is furthest from 1 in orders of magnitude, the furthest first, and then
            up to 5 whose sizes are all 0, each with the elements that make it so. The arrays have these lengths.
            """
            with np.errstate(divide="ignore"):
                distances = _onp.abs(
                    _onp.log10(of_elements)
                )  # Infinite for 0, NaN without derivatives
            ranked, zero, ends = [], [], _onp.cumsum(lengths)
            for i, (start, end) in enumerate(zip(ends - lengths, ends)):
                part = distances[start:end]
                if _onp.isfinite(part).any():
                    worst = int(_onp.argmax(_onp.where(_onp.isfinite(part), part, -1)))
                    ranked.append(
                        (-part[worst], i, [worst], float(of_elements[start + worst]))
                    )
                elif _onp.isinf(part).any():
                    zero.append((0, i, list(_onp.flatnonzero(_onp.isinf(part))), 0.0))
            return [
                {"name": describe(i, elements), "size": size}
                for _, i, elements, size in sorted(ranked)[:5] + zero[:5]
            ]

        declarations = {v.symbol.node: v for v in self._variables}
        variables, constraints = problem.variables, problem.constraints
        scales = {
            "variables": rank(
                column_sizes,
                [v.size for v in variables],
                lambda i, elements: _describe_elements(
                    *_describe_variable(declarations[variables[i].node]),
                    elements,
                    variables[i].shape,
                ),
            ),
            "constraints": rank(
                row_sizes,
                [1, *(c.g.size for c in constraints)],
                lambda i, elements: (
                    _describe_elements(
                        *self._describe_constraint(constraints[i - 1]),
                        elements,
                        constraints[i - 1].g.shape,
                    )
                    if i
                    else "the objective"
                ),
            ),
        }

        ### What `solve(auto_scale=True)` would do here (see `plan_scaling()`)
        is_row = entry_rows > 0
        with np.errstate(invalid="ignore"):
            limits = _onp.fmax(
                *(_onp.where(_onp.isfinite(side), _onp.abs(side), 0) for side in (lbg[1:], ubg[1:]))
            )
        lengths = [v.size for v in variables]
        variable_of = _onp.repeat(_onp.arange(len(lengths), dtype=int), lengths)
        is_free = _onp.array(self._free_variables(), bool)[variable_of]
        units, row_sizes = plan_scaling(
            entry_rows[is_row] - 1, entry_columns[is_row], initial_derivatives[is_row], limits, is_free, variable_of,
            values=_onp.where(lbg[1:] == ubg[1:], _onp.abs(initial_values[1:]), 0),
        )
        auto_scale = {
            "constraints": rank(
                row_sizes,
                [c.g.size for c in constraints],
                lambda i, elements: _describe_elements(
                    *self._describe_constraint(constraints[i]), elements, constraints[i].g.shape
                ),
            ),
            "variables": rank(
                _onp.where(is_free, units, _onp.nan),
                lengths,
                lambda i, elements: _describe_elements(
                    *_describe_variable(declarations[variables[i].node]), elements, variables[i].shape
                ),
            ),
        }

        with_effect, end = set(), 0
        for symbol in problem.variables:
            start, end = end, end + symbol.size
            if np.any(has_effect[start:end]):
                with_effect.add(symbol.node)

        without_effect = [
            _describe_elements(
                *_describe_variable(v),
                range(v.value.size),
                v.value.shape,
            )
            for v in self._variables
            if v.symbol.node not in with_effect
        ]
        if without_effect:
            add_problem(
                "no effect",
                "These variables affect neither the objective nor any other variable, so their value is arbitrary:",
                without_effect,
            )

        ### Look for more equations than variables, in any subset of the equations.
        equality_rows = np.flatnonzero(is_equality)
        equations, n_variables = _find_overdetermined_part(
            np.searchsorted(equality_rows, entry_rows[is_equality[entry_rows]]),
            entry_columns[is_equality[entry_rows]],
            (len(equality_rows), x.size),
        )
        n_equations = len(equations)
        if n_equations > n_variables:
            add_problem(
                "overdetermined",
                f"There are more equations than variables: {_count(n_equations, 'equation')} for "
                f"{_count(n_variables, 'variable')}. Unless some repeat others, they conflict:",
                self._describe_constraints(equality_rows[equations] - 1),
            )

        ### Look for constraints that repeat others, or that others imply, everywhere.
        def describe(i: int) -> str:
            c = self._constraints[i]
            return _describe_elements(*self._describe_constraint(c), range(c.g.size), c.g.shape)

        repeated = _graph_check.find_repeated(self._constraints, lbg[1:], ubg[1:])
        for kind, message in (
            ("repeats", (
                "These equality constraints repeat others (up to a factor), which leaves the solver's linear systems "
                "singular, and their duals not unique:"
            )),
            ("conflicts", (
                "These equality constraints have the expression of others (up to a factor), but other values, so both "
                "cannot hold:"
            )),
            ("implied", "These inequality constraints hold wherever others on the same expression hold, so they add nothing:"),
        ):  # fmt: skip
            items = [f"{describe(j)}, by {describe(i)}" for j, i, relation in repeated if relation == kind]
            if items:
                add_problem("repeated" if kind != "implied" else "implied", message, items)

        ### Look for equality constraints whose derivatives are combinations of those of others at the initial guess.
        starts = np.cumsum(np.array([1, *(c.g.size for c in self._constraints)]))
        is_ranked = is_equality & np.isfinite(initial_values)
        is_ranked &= ~np.isin(np.arange(len(lbg)), entry_rows[~np.isfinite(initial_derivatives)])
        is_ranked[equality_rows[equations] if n_equations > n_variables else []] = False
        for j, _, relation in repeated:
            if relation != "implied":
                is_ranked[starts[j] : starts[j + 1]] = False
        ranked_rows = np.flatnonzero(is_ranked)
        is_entry = is_ranked[entry_rows]
        dependent = _graph_check.find_dependent(
            np.searchsorted(ranked_rows, entry_rows[is_entry]), entry_columns[is_entry],
            initial_derivatives[is_entry], (len(ranked_rows), x.size),
        )  # fmt: skip
        if dependent:
            items = []
            for row, others in dependent:
                [this] = self._describe_constraints([ranked_rows[row] - 1])
                those = self._describe_constraints(ranked_rows[others] - 1) if others else ["none: its derivatives are zero"]
                items.append(f"{this}, from {', '.join(those)}")
            add_problem(
                "dependent",
                "At the initial guess, the derivatives of these equality constraints are combinations of those of others, "
                "which leaves the solver's linear systems singular there, and their duals not unique:",
                items,
            )

        ### Look for steps that kink or jump: the user's, and the library's known ones apart
        tolerance = cast(float, (self._engine_settings or {}).get("tolerance", _TOLERANCE))
        def describe_output(k: int) -> str:
            if k == 0:
                return "the objective"
            description, location = self._describe_constraint(problem.constraints[k - 1])
            return f"`{description}` ({location})"

        found_kinks, known_kinks, nearest, untested = _graph_check.report_switches(
            self._evaluators, outputs, describe_output, problem.variables, _get_engine(), initial._values,
            None if at is None else at._values, tolerance, kinks,
        )  # fmt: skip
        if found_kinks:
            add_problem(
                "kink",
                "These steps kink or jump where the variables move them, but the solver needs smooth functions, whose "
                "slopes are continuous (see the guide on kinks and smoothing):",
                found_kinks,
            )

        ### Write the text.
        size = f"{_count(x.size, 'variable')} and {_count(self.ng, 'constraint')}"
        if problems:
            lines = [f"Problems found: {len(problems)} (in a model of {size})"]
            for i, problem in enumerate(problems):
                lines += ["", f"{i + 1}. {problem['message']}"]
        else:
            lines = [
                f"No problems found (in a model of {size}).",
                "The model can still be infeasible (see `opti.explain_infeasibility()`), unbounded, or badly scaled.",
            ]
        violated = self.initial()._infeasibilities(tol=1e-3)
        if violated:
            lines += ["", (
                f"The initial guess violates {_count(len(violated), 'constraint')}; the worst, as the solver scales them "
                "(all of them: `opti.initial().show_infeasibilities()`):"
            )]  # fmt: skip
            lines += [f"    {entry['text']}" for entry in violated[:5]]
            if n_analyses := sum(entry["of_states"] for entry in violated):
                lines += [_wrap(
                    f"Among them, {_count(n_analyses, 'equation')} of analyses, such as those of a `Trim`: the start is not "
                    "a design whose analyses hold. `opti.set_initial(opti.analyze())` solves them with the design held, "
                    "and starts there; an analysis without a solution there raises an error that names it."
                )]  # fmt: skip
        if known_kinks:
            lines += ["", "The library's own known kinks, which this model reaches (see the guide on kinks and smoothing):"]
            lines += [f"    {item}" for item in known_kinks[:10]]
            lines += [f"    ... and {len(known_kinks) - 10} more"] if len(known_kinks) > 10 else []
        if untested:
            lines += ["", (
                "Steps that can kink or jump where the variables move them, not tested. `opti.check(kinks=True)` tests "
                "them exactly, once for each formula, which can take minutes on a large model:"
            )]  # fmt: skip
            lines += [f"    {item}" for item in untested[:5]]
            lines += [f"    ... and {len(untested) - 5} more groups"] if len(untested) > 5 else []
        if nearest is not None:
            lines += ["", (
                "At the given point, the steps that kink or jump, by how far it is from their switch, the nearest first "
                f"(to first order, in the units of the solver's variables; it sits on it within its tolerance, {tolerance:.0e}):"
            )]  # fmt: skip
            table = [("on it" if e["is_on"] else "", f"{e['distance']:.0e}", str(e["kind"]), str(e["name"])) for e in nearest]
            lines += ["    " + row for row in _format_table(table, "<><<")] if table else ["    none"]
        lines += [
            "",
            (
                "Furthest from unit scale, the worst first. Each has its largest derivative at the initial guess, "
                "after IPOPT's own scaling: of the objective or a constraint (not a bound) by the variable, or of the "
                "constraint by any variable. Near 1 is best. Derivatives of zero come last."
            ),
        ]
        rows = [
            (
                "" if i else kind,
                f"{entry['size']:.0e}" if entry["size"] else "0",
                entry["name"],
            )
            for kind in scales
            for i, entry in enumerate(scales[kind])
        ]
        lines += ["    " + row for row in _format_table(rows, "<><")]
        if len(row_sizes):
            smallest, largest = _onp.min(row_sizes), _onp.max(row_sizes)
            span = f"span {smallest:.0e} to {largest:.0e}" if f"{smallest:.0e}" != f"{largest:.0e}" else f"are {largest:.0e}"
            lines += [
                "",
                (
                    "With `opti.solve(auto_scale=True)`, each constraint is divided by its size: the larger of its "
                    f"steepest slope at the initial guess (per unit of the variables) and its limit. Here the sizes {span}; "
                    "furthest from 1:"
                ),
            ]
            rows = [(f"{entry['size']:.0e}", entry["name"]) for entry in auto_scale["constraints"]]
            lines += ["    " + row for row in _format_table(rows, "><")]
        if auto_scale["variables"]:
            lines += [
                "",
                "It gives these variables, declared with no `scale`, a guess of 0 and no log transform, the unit "
                '("no scale": nothing gives it one; give it a `scale` or a guess):',
            ]
            rows = [
                (f"{entry['size']:.0e}" if entry["size"] != 1 else "no scale", entry["name"])
                for entry in auto_scale["variables"]
            ]
            lines += ["    " + row for row in _format_table(rows, "><")]

        results = {"known_kinks": known_kinks, "untested": untested, "violated": violated[:5]}
        results |= {} if nearest is None else {"switches": nearest}
        results |= {"bounds": beyond_bounds} if bounds else {}
        return _Report(_wrap("\n".join(lines)), problems=problems, scales=scales, auto_scale=auto_scale, **results)

    @overload
    def _find_variable_declaration(
        self, index: int, use_full_filename: bool = ..., *, return_string: Literal[True]
    ) -> str: ...

    @overload
    def _find_variable_declaration(
        self, index: int, use_full_filename: bool, return_string: Literal[True]
    ) -> str: ...

    @overload
    def _find_variable_declaration(
        self,
        index: int,
        use_full_filename: bool = ...,
        return_string: Literal[False] = ...,
    ) -> None: ...

    def _find_variable_declaration(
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
        used = {x.node for x in self._problem.variables}
        variables = sorted(self._variables, key=lambda v: v.symbol.node not in used)
        arrays = [(v.value.shape, v.declaration) for v in variables]
        return self._show_declaration(
            "variable", arrays, index, use_full_filename, return_string
        )

    @overload
    def _find_constraint_declaration(
        self, index: int, use_full_filename: bool = ..., *, return_string: Literal[True]
    ) -> str: ...

    @overload
    def _find_constraint_declaration(
        self, index: int, use_full_filename: bool, return_string: Literal[True]
    ) -> str: ...

    @overload
    def _find_constraint_declaration(
        self,
        index: int,
        use_full_filename: bool = ...,
        return_string: Literal[False] = ...,
    ) -> None: ...

    def _find_constraint_declaration(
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
        arrays = [(c.g.shape, c.declaration) for c in self._constraints]
        names = [c.name and _name_in_list(c.name, c.list_index) for c in self._constraints]
        return self._show_declaration(
            "constraint", arrays, index, use_full_filename, return_string, names
        )

    @staticmethod
    def _show_declaration(
        kind: str,
        arrays: list,
        index: int,
        use_full_filename: bool,
        return_string: bool,
        names: list | None = None,
    ) -> str | None:
        total = sum(np.prod(shape, dtype=int) for shape, _ in arrays)
        if index >= total:
            raise ValueError(
                f"The {kind} index exceeds the number of declared {kind}s ({total})!"
            )
        for i, (shape, (filename, lineno, code_context)) in enumerate(arrays):
            size = np.prod(shape, dtype=int)
            if index < size:
                break
            index -= size
        name = names[i] if names else None
        source = inspect_tools.get_source_code_from_location(
            filename=filename,
            lineno=lineno,
            code_context=code_context,
        ).strip("\n")
        title = f"{'Scalar' if size == 1 else 'Vector'} {kind}"
        if name:
            title += f" `{name}`"
        if size != 1:
            title += f" (index {_get_index(index, shape)} of {size})"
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
        print(string)

    ### Advanced Methods

    def set_initial_from_sol(self, sol: "OptiSol", initialize_primals: bool = True, initialize_duals: bool = False) -> None:
        """The old name of `opti.set_initial(sol)`, which still works, with a `DeprecationWarning`."""
        _renamed("`opti.set_initial_from_sol(sol)`", "`opti.set_initial(sol)`")
        self._set_initial_from_sol(sol, initialize_primals, initialize_duals)

    def _set_initial_from_sol(self, sol: "OptiSol", initialize_primals: bool, initialize_duals: bool) -> None:
        """
        Start from a solution: see `set_initial()`. Its variables and constraints go to the same ones here: in its own
        `Opti`, those that it has; in another, by position where all have the same labels and shapes. Otherwise, it is
        fitted to this problem by label, as a record.
        """
        then = sol._problem
        solved = {x.node for x in then.variables} & sol._values.keys()  # (A point made before the build has fewer)
        if sol.opti is self:
            variables = [(i, i) for i in self._variables if i.symbol.node in solved]
            constraints = [(c, c) for c in then.constraints]
        else:
            other = sol.opti
            is_same = [(k, v.value.shape) for k, v in self._checkpoint_keys()] == [
                (k, v.value.shape) for k, v in other._checkpoint_keys()
            ] and (
                not initialize_duals
                or [(label, c.g.shape) for label, c in zip(self._constraint_labels(), self._constraints)]
                == [(label, c.g.shape) for label, c in zip(other._constraint_labels(), other._constraints)]
            )
            if not is_same:  # Of variables still to come, or of another problem
                saved = other._checkpoint_arrays(sol._values, 0)
                self._start_from(saved, "the solution", initialize_primals, initialize_duals, False)
                return
            variables = [(new, old) for new, old in zip(self._variables, other._variables) if old.symbol.node in solved]
            constraints = list(zip(self._constraints, other._constraints))
        constraints = [(new, old) for new, old in constraints if old.dual.node in sol._values]
        # The scales can differ, as they come from the initial guesses by default. So this uses the user's units.
        if initialize_primals:
            for new, old in variables:
                self.set_initial(cast(Unsolved, new.array), sol._get_numbers(old.array))
        if initialize_duals:
            for new, old in constraints:
                units = self._value_now(new.unit) / sol._get_numbers(old.unit)
                self.set_initial(new.dual, sol._values[old.dual.node] * units)
        self._warm_start_duals = initialize_duals

    @staticmethod
    def _labels(descriptions: list[tuple[str, str | None]]) -> list[str]:
        """
        Labels in a checkpoint: "span (design.py:12)", or a name alone (without a location), and "... #2" for the second
        one of the same.
        """
        labels, counts = [], {}
        for description, location in descriptions:
            label = description if location is None else f"{description} ({location})"
            counts[label] = counts.get(label, 0) + 1
            labels.append(label if counts[label] == 1 else f"{label} #{counts[label]}")
        return labels

    def _checkpoint_keys(self) -> list[tuple[str, _Input]]:
        """The label of each variable in a checkpoint: its scopes, and its name, or its code and its call site."""
        labels = [self._variable_label(v.name, v.scope, v.declaration) for v in self._variables]
        return list(zip(self._labels(labels), self._variables))

    @staticmethod
    def _variable_label(name: str | None, scope: str, declaration: tuple) -> tuple[str, str | None]:
        """The label of a variable in a checkpoint, before a count (see `_labels()`): (its scopes and name or code, where)."""
        description, location = (name, None) if name is not None else _describe_declaration(declaration)
        return scope + description, location

    def _constraint_labels(self) -> list[str]:
        """The label of each constraint in a checkpoint: its name (with its scopes), or its scopes, code and call site."""
        labels = []
        for c in self._constraints:
            description, location = self._describe_constraint(c)
            labels.append((description, None if c.name is not None else location))
        return self._labels(labels)

    def _save_checkpoint(self, path: Path, values: Values, iteration: int) -> None:
        """Save the variables and the duals at a point, see `solve(checkpoint=...)`."""
        error = _write_npz(path, self._checkpoint_arrays(values, iteration))
        if error is not None:  # Such as on Windows, while another program has the old file open
            import warnings

            warnings.warn(f"The checkpoint is not saved to `{path}` ({error}); the solve goes on.", stacklevel=_user_stacklevel())

    def _checkpoint_arrays(self, values: Values, iteration: int) -> dict[str, Any]:
        """The arrays of a checkpoint at a point, see `solve(checkpoint=...)`."""
        keys = self._checkpoint_keys()
        yours = OptiSol(self, _values=values)._get_numbers([variable.array for _, variable in keys])
        arrays: dict[str, Any] = {
            "iteration": _onp.array(iteration),
            "variables": _onp.array([key for key, _ in keys], dtype=str),
            "constraints": _onp.array(self._constraint_labels(), dtype=str),
            "duals [solver]": _onp.concatenate(
                [_onp.zeros(0), *(_onp.ravel(values[c.dual.node]) for c in self._constraints)]
            ),
            "dual sizes": _onp.array([c.g.size for c in self._constraints], dtype=int),
        }
        for (key, variable), value in zip(keys, yours):
            arrays[key] = _onp.asarray(value, dtype=float)
            arrays[f"{key} [solver]"] = _onp.asarray(values[variable.symbol.node], dtype=float)
        axes = {key: variable.axes for key, variable in keys if variable.axes}
        if axes:  # The coordinates of `variable(..., axes=...)`, by label
            arrays["axes"] = _onp.array(json.dumps(axes))
        return arrays

    def set_initial_from_checkpoint(
        self,
        path: "str | Path | dict[str, Any] | pd.Series",
        *,
        initialize_primals: bool = True,
        initialize_duals: bool = False,
        verbose: bool = False,
    ) -> None:
        """The old name of `opti.set_initial(path)`, which still works, with a `DeprecationWarning`."""
        _renamed("`opti.set_initial_from_checkpoint(path)`", "`opti.set_initial(path)`")
        self._set_initial_from_checkpoint(path, initialize_primals, initialize_duals, verbose)

    def _set_initial_from_checkpoint(
        self,
        path: "str | Path | dict[str, Any] | pd.Series",
        initialize_primals: bool,
        initialize_duals: bool,
        verbose: bool,
    ) -> None:
        """Start from a checkpoint, a record, a dictionary of initial guesses by label, or a row: see `set_initial()`."""
        saved, where = self._read_start(path, initialize_duals)
        self._apply_start(saved, where, initialize_primals, initialize_duals, verbose)

    @staticmethod
    def _read_start(path: "str | Path | dict[str, Any] | pd.Series", initialize_duals: bool) -> tuple[dict[str, Any], str]:
        """The arrays of a checkpoint, a record, a dictionary of initial guesses by label, or a row, and what it is."""
        if not isinstance(path, (str, Path)):
            if initialize_duals:
                raise ValueError("A dictionary of initial guesses has no duals; for them, pass the file of the record.")
            saved = {  # Of a row of `asb.load_records()`: its variables that its record has (others are NaN or None)
                key[1] if isinstance(key, tuple) else key: _onp.asarray(value, dtype=float)
                for key, value in path.items()
                if (not isinstance(key, tuple) or key[0] == "variables")
                and not (_onp.ndim(value) == 0 and _onp.isnan(_onp.asarray(value, dtype=float)))
            }
            saved["variables"] = _onp.array(list(saved), dtype=str)
            return cast("dict[str, Any]", saved), "this dictionary"
        with _onp.load(_npz_to_read(_path(path))) as file:
            return {key: file[key] for key in file.files}, str(path)

    def _apply_start(
        self, saved: dict[str, Any], path: str, initialize_primals: bool, initialize_duals: bool, verbose: bool
    ) -> list[str]:
        """Start from the arrays of a checkpoint: see `set_initial()`. Returns its variables that fit none here."""
        ### First, find where everything goes, so that an error changes nothing
        pairs, duals, report, left_out = [], [], [], []  # pairs: (variable, its values, where known, interpolated?, label)
        if initialize_primals:
            keys = self._checkpoint_keys()
            names = [str(name) for name in saved["variables"]]
            saved_shapes = [(name, saved[name].shape) for name in names]
            own = [(key, variable.value.shape) for key, variable in keys]
            order = self._match(path, "variables", saved_shapes, own)
            if order is not None:
                pairs = [(variable, saved[names[i]], True, None, names[i]) for i, (_, variable) in zip(order, keys)]
            else:
                axes = json.loads(str(saved["axes"])) if "axes" in saved else {}
                fitted, used = remap(
                    [(key, v.value.shape, v.axes, v.is_log, v.name is not None or bool(v.scope)) for key, v in keys], {n: saved[n] for n in names}, axes
                )
                pairs = [(v, *fit) for (_, v), fit in zip(keys, fitted) if fit is not None]
                if not pairs:
                    raise self._does_not_fit(path, "variables", saved_shapes, own)
                interpolated = [f"{key} {fit[2]}" for (key, _), fit in zip(keys, fitted) if fit and fit[2]]
                kept = [key for (key, _), fit in zip(keys, fitted) if fit is None]
                left_out = [name for name in names if name not in used]
                report = [f"copied {len(pairs) - len(interpolated)}"]
                report += [f"interpolated {len(interpolated)}: {', '.join(interpolated)}"] if interpolated else []
                report += [f"kept your guess: {len(kept)} ({', '.join(kept)})"] if kept else []
                report += [f"not in this problem: {len(left_out)} ({', '.join(left_out)})"] if left_out else []
        if initialize_duals:
            sizes = saved["dual sizes"].tolist()
            saved_sizes = [(str(label), (size,)) for label, size in zip(saved["constraints"], sizes)]
            own = [(label, (c.g.size,)) for label, c in zip(self._constraint_labels(), self._constraints)]
            order = self._match(path, "constraints", saved_sizes, own)
            parts = _onp.split(saved["duals [solver]"], _onp.cumsum(sizes)[:-1].astype(int))
            if order is not None:
                duals = [(c, parts[i]) for i, c in zip(order, self._constraints)]
            else:  # Only where a constraint with a name (or a scope) fits exactly, never by a count
                index = {entry: i for i, entry in enumerate(saved_sizes)}
                unique = unique_names([label for label, _ in saved_sizes]) & unique_names([label for label, _ in own])
                if not any(c.name is not None or c.scope for c in self._constraints):
                    raise self._does_not_fit(path, "constraints", saved_sizes, own)  # As before names
                duals = [
                    (c, parts[index[entry]])
                    for entry, c in zip(own, self._constraints)
                    if entry in index and entry[0] in unique and (c.name is not None or c.scope)
                ]
                report.append(f"duals of {len(duals)} of {_count(len(own), 'constraint')}, those with a name and the same label and size")

        for variable, values, known, interpolated, name in pairs:
            here = cast(Unsolved, variable.array)
            self.set_initial(here, values if _onp.all(known) else _onp.where(known, values, self.initial()(here)))
            solver = saved.get(f"{name} [solver]")
            # The very numbers of the solver, if copied and the scale of the variable is the same as then
            if not interpolated and solver is not None and _onp.allclose(variable.value, solver, rtol=1e-12, atol=0):
                variable.value[...] = solver
        for constraint, value in duals:
            self.set_initial(constraint.dual, value.reshape(constraint.g.shape))
        self._warm_start_duals = initialize_duals
        if verbose and report:
            print(_wrap(f"The start from {path}, fitted to this problem: {'; '.join(report)}."))
        return left_out

    def _start_from(
        self, saved: dict[str, Any], where: str, initialize_primals: bool, initialize_duals: bool, verbose: bool
    ) -> None:
        """
        A whole start by label (see `set_initial()`): the variables that exist take theirs as `set_initial(path)` fits
        them. What fits none of them is kept for the variables made later, and for the duals of the constraints then.
        """
        left_out = self._apply_start(saved, where, initialize_primals, initialize_duals, verbose) if self._variables else None
        if left_out == []:
            return
        start = _PendingStart(where, saved, initialize_primals, initialize_duals, len(self._constraints), int(left_out is not None))
        for v in self._variables:  # For the counts of their labels
            label, location = self._variable_label(v.name, v.scope, v.declaration)
            label = label if location is None else f"{label} ({location})"
            start.counts[label] += 1
            start.loose_counts[loose_label(label, is_cell(v.declaration[0]))] += 1
        self._start = start
        self._warm_start_duals = initialize_duals

    def _start_of_new(
        self,
        start: _PendingStart,
        name: str | None,
        scope: str,
        declaration: tuple,
        shape: tuple,
        axes: dict[str, Any] | None,
        is_log: bool,
    ) -> "tuple[_onp.ndarray, _onp.ndarray, _onp.ndarray | None] | None":
        """
        The guess of a variable made after a whole start was given (see `set_initial()`): its values in your units, where
        they are known, and the solver's numbers if copied; or None. By its label; else, without a name, by its code and
        file (see `loose_label()`) and its count among those of the same, as after a line moved, where the start has
        that many; else, with a name or a scope, as `set_initial(path)` fits it.
        """
        label, location = self._variable_label(name, scope, declaration)
        label = label if location is None else f"{label} ({location})"
        start.counts[label] += 1
        label = label if start.counts[label] == 1 else f"{label} #{start.counts[label]}"
        loose = loose_label(label, is_cell(declaration[0]))
        start.loose_counts[loose] += 1
        if not start.primals:
            return None
        found = label if label in start.names else None
        same_code = start.loose.get(loose, []) if loose is not None else []
        if found is None and start.loose_counts[loose] <= len(same_code):  # By its count, as far as can be told
            found = same_code[start.loose_counts[loose] - 1]
        if found is not None and start.variables[found].shape == shape:
            values = start.variables[found]
            known = values > 0 if is_log else _onp.ones(shape, dtype=bool)  # (Of a logarithm: not known)
            start.fitted += 1  # (As after the build, also where none is known)
            return (values, known, start.saved.get(f"{found} [solver]")) if _onp.any(known) else None
        if name is None and not scope:
            return None
        axes_lists = None if axes is None else {key: _onp.asarray(value).tolist() for key, value in axes.items()}
        [fit], _ = remap([(label, shape, axes_lists, is_log, True)], start.variables, start.axes, start.by_name)
        if fit is None:
            return None
        start.fitted += 1
        return fit[0], fit[1], None

    def _finish_start(self) -> None:
        """
        When a solve begins: the duals of the constraints made since a whole start was given before them, found as
        `_start_of_new()` finds variables, but for the fitting by name; and the error of `set_initial()` if it fitted no
        variable, after which the start stays. Then it ends.
        """
        start = self._start
        if start is None:
            return
        saved = start.saved
        if start.primals and self._variables and not start.fitted:
            own = [(key, v.value.shape) for key, v in self._checkpoint_keys()]
            raise self._does_not_fit(start.where, "variables", [(n, saved[n].shape) for n in start.names], own)
        if start.duals:
            sizes = saved["dual sizes"].tolist()
            parts = _onp.split(saved["duals [solver]"], _onp.cumsum(sizes)[:-1].astype(int))
            duals = dict(zip(map(str, saved["constraints"]), parts))
            loose = loose_index(duals)
            labels = self._constraint_labels()
            keys = [loose_label(label, is_cell(c.declaration[0])) for label, c in zip(labels, self._constraints)]
            here, seen = collections.Counter(keys), collections.Counter()
            for i, (label, key, constraint) in enumerate(zip(labels, keys, self._constraints)):
                seen[key] += 1
                if i < start.n_constraints:
                    continue
                same_code = loose.get(key, []) if key is not None else []
                if label not in duals and here[key] == len(same_code):  # By its count, where the numbers agree
                    label = same_code[seen[key] - 1]
                if label in duals and duals[label].size == constraint.g.size:
                    self.set_initial(constraint.dual, duals[label].reshape(constraint.g.shape))
        self._start = None

    @staticmethod
    def _match(
        path: str | Path, what: str, saved: list[tuple[str, tuple]], own: list[tuple[str, tuple]]
    ) -> list[int] | None:
        """
        For each of `own` (label, shape), the index of its entry in `saved`: by label if all labels are the same, else by
        order if the shapes are and no two names differ, with a warning, else None.
        """
        import warnings

        if dict(saved) == dict(own):
            index = {label: i for i, (label, _) in enumerate(saved)}
            return [index[label] for label, _ in own]
        renamed = [(old, new) for (old, _), (new, _) in zip(saved, own) if old != new]
        if [shape for _, shape in saved] == [shape for _, shape in own] and all(
            has_location(old) or has_location(new) for old, new in renamed
        ):
            renamed = [f"`{old}` as `{new}`" for old, new in renamed]
            warnings.warn(
                f"Some {what} of {path} have other labels here, so they are taken in the order in which they were made, "
                f"which has the same shapes: {'; '.join(renamed)}.",
                stacklevel=_user_stacklevel(),
            )
            return list(range(len(own)))
        return None

    @staticmethod
    def _does_not_fit(
        path: str | Path, what: str, saved: list[tuple[str, tuple]], own: list[tuple[str, tuple]]
    ) -> ValueError:
        """The error for a start that fits none of the variables or constraints (`what`) here."""
        saved_shapes, own_shapes = dict(saved), dict(own)
        differ = [f"{label} {shape}" for label, shape in own if saved_shapes.get(label) != shape]
        unknown = [f"{label} {shape}" for label, shape in saved if label not in own_shapes]
        return ValueError(
            f"{path} does not fit this problem, neither by the labels of its {what} nor by their order and shapes "
            f"({len(saved)} there, {len(own)} here), so nothing was changed. {what.capitalize()} here that it has not, or of "
            f"another shape: {', '.join(differ) or 'none'}. Its {what} that are not here: {', '.join(unknown) or 'none'}."
        )

    def jacobian(self, y: Vectorizable, x: Unsolved) -> Unsolved | np.ndarray:
        """
        Return the derivatives of an expression `y` by `x`, in the shape of `y` and then that of `x`. This is an expression
        too, which `sol()` evaluates, and which constraints and objectives can use. Its derivatives are exact, of each
        order, also where `y` contains the solution of equations, such as of `np.differentiate_root()`: these take one more
        Newton step for it.

        Parameters
        ----------
        y : Vectorizable
            An expression of the variables and parameters of this problem, such as `opti.g`.
        x : Unsolved
            A variable, as `opti.variable()` returned it (the derivatives are then by it in your units), a parameter,
            `opti.p`, or `opti.x`: all variables that the objective and the constraints use, as the solver sees them. If
            `y` depends on a variable that is not in `opti.x` (or a parameter not in `opti.p`), this raises an error.

        Examples
        --------
        >>> opti = asb.Opti()
        >>> x = opti.variable(init_guess=[1, 2])
        >>> opti.subject_to(x[0] * x[1] >= 1)
        >>> sol = opti.initial()
        >>> sol(opti.jacobian(np.sum(x ** 2), x))  # 2 x: [2, 4]
        >>> jacobian_of_constraints = sol(opti.jacobian(opti.g, opti.x))

        For the derivative of a function, see `np.gradient_of()` and `np.jacobian_of()`.
        """
        x = as_array(x)
        if type(x) is not Unsolved and np.size(x) == 0:
            raise ValueError(
                "`x` has no elements: `opti.x` and `opti.p` hold only the variables and parameters that the objective and "
                "the constraints use, and so far, they use none. Pass a variable, or add the objective and the constraints "
                "first."
            )
        inputs = {i.symbol.node: i for i in [*self._variables, *self._parameters]}
        arrays = {i.array.node: i for i in self._variables if i.array is not None}
        wholes = {  # The arrays of all used variables or parameters: the parts, those declared, and what they are
            whole.node: (parts, declared, kind)
            for whole, parts, declared, kind in (
                (self.x, self._problem.variables, self._variables, ("opti.x", "variable")),
                (self.p, self._problem.parameters, self._parameters, ("opti.p", "parameter")),
            )
            if type(whole) is Unsolved
        }
        node = x.node if type(x) is Unsolved else None
        slope = 1  # Of `x` by the inputs, by element
        if node in inputs:
            parts = [x]
        elif node in arrays:
            variable = arrays[node]
            parts = [variable.symbol]
            slope = np.ravel(_spread(variable.scale * x if variable.is_log else variable.scale, x.shape))
        elif node in wholes:
            parts, declared, (name, kind) = wholes[node]
            used = {part.node for part in parts}
            y = as_array(y)
            of_y = {i.node for i in _unsolved.get_inputs([y])} if type(y) is Unsolved else set()
            left_out = [i for i in declared if i.symbol.node in of_y and i.symbol.node not in used]
            if left_out:
                description, location = _describe_variable(left_out[0])
                label = description if location is None else f"{description} ({location})"
                raise ValueError(
                    f"`y` depends on the {kind} {label}, which is not in `{name}`: `{name}` holds only the {kind}s that "
                    f"the objective and the constraints use. Write `opti.jacobian(y, {kind})` with that {kind} instead."
                )
        else:
            raise TypeError(
                "`x` is a variable or a parameter as `opti.variable()` or `opti.parameter()` returned it, `opti.x` or "
                f"`opti.p`, but not {x!r}. For some of its elements, take them from the result."
            )
        y = as_array(y)
        shape = np.shape(y) + np.shape(x)
        if type(y) is not Unsolved:
            return np.zeros(shape)
        return _jacobian_by_parts(y, parts, slope, shape)

    def _save_solution(self):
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

        # Lists of numbers, by category
        solution_dict = {
            category: [np.asarray(value).tolist() for value in self.value(variables)]
            for category, variables in self.variables_categorized.items()
        }
        # Write the dictionary to file
        with open(_to_write(self.cache_filename), "w+") as f:
            json.dump(solution_dict, fp=f, indent=4)

        return solution_dict

    def _get_solution_dict_from_cache(self):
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

        with open(_path(self.cache_filename), "r") as f:
            solution_dict = json.load(fp=f)

        # Turn all vectorized variables back into NumPy arrays
        for category in solution_dict:
            for i, var in enumerate(solution_dict[category]):
                solution_dict[category][i] = np.array(var)

        return solution_dict

    ### Methods for Dynamics and Control Problems

    @_options_by_name()
    def derivative_of(
        self,
        variable: Unsolved,
        with_respect_to: ArrayLike,
        derivative_init_guess: Vectorizable,  # TODO add default
        *,
        derivative_scale: Vectorizable | None = None,
        method: IntegrationMethod = "trapezoidal",
        explicit: bool = False,  # TODO implement explicit
        axis: int | None = None,
        _stacklevel: int = 1,
    ) -> Unsolved:
        """
        Return a quantity that is either defined or constrained to be a derivative of a variable.

        Parameters
        ----------
        variable : Unsolved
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
            which case the initial guess will be this value at all points) or an array
            of initial guesses with the same shape as `variable`. For more info, look at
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
        axis : int | None
            The axis of `variable` that belongs to `with_respect_to`. Needed if `variable` has
            two or more axes: for a trajectory of n vectors, of shape (n, 3), this is 0.
        _stacklevel : int
            Optional and advanced, purely used for debugging. Allows users to correctly track
            where constraints are declared in the event that they are subclassing
            `aerosandbox.Opti`. Modifies the stacklevel of the declaration tracked, which is
            then presented using `aerosandbox.Opti.variable_declaration()` and
            `aerosandbox.Opti.constraint_declaration()`.

        Returns
        -------
        Unsolved
            The derivative of the parameter `variable` with respect to `with_respect_to`, in the
            shape of `variable`.

        Examples
        --------
        >>> opti = Opti()
        >>> position = opti.variable(init_guess=0, shape=100)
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
        shape = np.shape(np.atleast_1d(variable))
        axis = _get_axis(axis, variable)
        if np.length(with_respect_to) != shape[axis]:
            raise ValueError(
                f"The inputs `variable` and `with_respect_to` must have the same length, but `variable` has the shape {shape}, "
                f"with {shape[axis]} points along the axis {axis}, and `with_respect_to` has {np.length(with_respect_to)}."
            )

        ### Clean inputs
        method = cast(IntegrationMethod, method.lower())  # Any case, checked by `integrate_discrete_intervals()`

        ### Implement the derivative
        if not explicit:
            derivative = self.variable(
                init_guess=_spread(derivative_init_guess, shape),
                scale=derivative_scale,
                _stacklevel=_stacklevel + 1,
            )

            if derivative_scale is None:
                constraint_scale = 1
            elif np.size(derivative_scale) == 1:
                constraint_scale = derivative_scale
            else:  # There is one constraint per interval between two points.
                scales = np.moveaxis(_spread(derivative_scale, shape), axis, 0)
                constraint_scale = np.moveaxis((scales[1:] + scales[:-1]) / 2, 0, axis)

            n = len(self._constraints)
            self.constrain_derivative(
                derivative=derivative,
                variable=variable,
                with_respect_to=with_respect_to,
                method=method,
                axis=axis,
                _scale=constraint_scale,
                _stacklevel=_stacklevel + 1,
            )
            for constraint in self._constraints[n:]:
                constraint.role = "definition as a derivative"
                constraint.unit = constraint_scale

        else:
            raise NotImplementedError(
                "Haven't yet implemented explicit derivatives! Use implicit ones for now..."
            )

        return derivative

    @_options_by_name()
    def constrain_derivative(
        self,
        derivative: ArrayLike,
        variable: ArrayLike,
        with_respect_to: ArrayLike,
        *,
        method: IntegrationMethod = "trapezoidal",
        axis: int | None = None,
        _scale: Vectorizable = 1,
        _stacklevel: int = 1,
    ) -> Unsolved | list | None:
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
        axis : int | None
            The axis of `variable` and `derivative` that belongs to `with_respect_to`. Needed if
            one of them has two or more axes: for a trajectory of n vectors, of shape (n, 3),
            this is 0.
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
        Unsolved | list | None
            The dual variable(s) associated with the newly added constraint(s). (The
            constraint itself is added to the optimization problem in-place.)
        """
        if (
            np.size(variable) == 1
            and not _is_unknown(variable)
            and _is_unknown(derivative)
        ):
            raise ValueError(
                f"`variable` is the number {variable} at all points, but its derivative depends on the optimization. "
                "If you forgot to pass a state to a `Dynamics` object, pass it. If it is constant on purpose, leave it "
                "out with the argument `which` of `dyn.constrain_derivatives()`."
            )

        n_constraints = len(self._constraints)

        def own(duals: Any) -> Any:  # Marks its equations, which no user eases (see `_Constraint.is_own`)
            for c in self._constraints[n_constraints:]:
                c.of_derivative = True
            return duals

        axis = _get_axis(axis, variable, derivative)
        if np.size(derivative) == 1 and np.size(variable) == 1:
            # Both are the same at all points, so one constraint says it all.
            return own(self.subject_to(derivative / _scale == 0, _stacklevel=_stacklevel + 1))

        ### Put the axis first, where `_integrate_intervals()` takes it
        n = np.length(with_respect_to)
        shapes = [np.shape(x) for x in (variable, derivative) if np.size(x) > 1]
        shape = shapes[0] if shapes else (n,)
        derivative = np.moveaxis(_spread(derivative, shape), axis, 0)
        x = np.reshape(with_respect_to, (n, *[1] * (len(shape) - 1)))

        # TODO scale constraints by variable scale?
        # TODO make
        from aerosandbox.numpy.integrate_discrete import _integrate_intervals

        integrals = _integrate_intervals(
            f=derivative, x=x, multiply_by_dx=True, method=method, method_endpoints="lower_order"
        )
        integrals = np.moveaxis(integrals, 0, axis)
        change = np.diff(variable, axis=axis) if np.size(variable) > 1 else 0
        return own(self.subject_to(change / _scale == integrals / _scale, _stacklevel=_stacklevel + 1))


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
    Opti,
)


def _get_unknowns(problem: Problem) -> tuple[list, bool, list[Unsolved]]:
    """
    Return the constraints whose equations hold at a solution (see `OptiSol._differentiate()`), whether it is an optimum,
    and the unknowns that these equations determine: the variables, and the duals of these constraints if it is.
    """
    equalities = [c for c in problem.constraints if c.lower is c.upper]
    n = sum(x.size for x in problem.variables)
    # Without an objective, the equations alone determine the solution, if there are as many as variables
    is_optimum = (
        _depends_on_variables(problem.f) or sum(c.g.size for c in equalities) != n
    )
    if not is_optimum:
        return equalities, False, problem.variables
    constraints = problem.constraints
    return constraints, True, [*problem.variables, *(c.dual for c in constraints)]


def _get_equations(problem: Problem, constraints: list, is_optimum: bool) -> tuple:
    """
    Return the equations that hold at a solution (see `OptiSol._differentiate()`) as formulas: the Lagrangian (None if
    this is not an optimum); the conditions on the constraints; the left sides of all equations that are not always zero,
    with their rows (the entries of the gradient of the Lagrangian that may not be, then the conditions); and the rows,
    columns and entries of their Jacobian by the unknowns of `_get_unknowns()`.
    """
    variables = problem.variables
    n = sum(x.size for x in variables)
    g, lower, upper, dual = (
        _flatten([getattr(c, name) for c in constraints])
        for name in ("g", "lower", "upper", "dual")
    )
    m = np.size(g)
    g_rows, g_columns, slopes = _get_engine().jacobian(g, variables)
    if not is_optimum:
        conditions = g - lower
        return None, conditions, conditions, _onp.arange(m), g_rows, g_columns, slopes
    lagrangian = problem.f + np.sum(dual * g)
    is_equality = np.array(
        [c.lower is c.upper for c in constraints for _ in range(c.g.size)], bool
    )
    limit = np.where((dual > 0) | (lower == -np.inf), upper, lower)
    has_limit = np.abs(limit) < np.inf
    limit = np.where(has_limit, limit, 0)
    # IPOPT moves each limit outwards by this much
    limit = limit + 1e-8 * np.maximum(1, np.abs(limit)) * np.sign(dual)
    distance = np.where(has_limit, g - limit, 1)
    pull = np.where(is_equality, 1, np.where(has_limit, dual, 0))
    # `dual * distance`, or `distance` for an equation, or `dual` if there is no limit
    conditions = np.where(is_equality | has_limit, pull, dual) * distance
    _, x_rows, gradient = _get_engine().jacobian(np.reshape(lagrangian, 1), variables)
    i, x_columns, curvatures = _get_engine().jacobian(gradient, variables)
    diagonal = n + np.arange(m)
    rows = np.concatenate([x_rows[i], g_columns, n + g_rows, diagonal])
    columns = np.concatenate([x_columns, n + g_rows, g_columns, diagonal])
    diagonal_entries = np.where(is_equality, 0, distance)
    entries = np.concatenate(
        [curvatures, slopes, pull[g_rows] * slopes, diagonal_entries]
    )
    residuals = np.concatenate([gradient, conditions])
    residual_rows = _onp.concatenate([x_rows, n + _onp.arange(m)])
    return lagrangian, conditions, residuals, residual_rows, rows, columns, entries


def _dict_like(x: dict, items: dict) -> dict:
    """
    A dictionary of these items, of the type of `x` and with its attributes: the results of an analysis stay results,
    whose keys of version 4 raise the error that names the new ones.
    """
    if type(x) is dict:
        return items
    new = copy.copy(x)
    dict.clear(new)
    dict.update(new, items)
    return new


def _failed(sol: "OptiSol | None") -> bool:
    """Whether a run of a sweep failed: it has no solution, or one kept by `on_failure="last"` or "best"."""
    return sol is None or not sol.success


def _values_across(sols: _onp.ndarray, x: Any, opti: "Opti | None", by_run: bool = False) -> Any:
    """
    The value of `x` in each of an array of solutions, with NaN where there is None, of a run that failed. A list, tuple
    or dictionary gives one of the same kind, of such arrays, as `sol(x)` gives one of values; with `by_run`, as in 4.6,
    an array of them instead, one for each run.
    """
    t = type(x)
    if issubclass(t, list) and not by_run:
        return [_values_across(sols, item, opti) for item in x]
    if issubclass(t, tuple) and not by_run:
        items = [_values_across(sols, item, opti) for item in x]
        return t(*items) if hasattr(t, "_fields") else tuple(items)
    if issubclass(t, dict) and not by_run:
        return _dict_like(x, {key: _values_across(sols, value, opti) for key, value in x.items()})
    reads: list = []  # One warning of the held choices that the reads meet, for all solutions
    token = _held_reads.set(reads)
    try:
        values = [None if sol is None else sol.value(x) for sol in sols.flat]
    finally:
        _held_reads.reset(token)
    if reads:
        _warn_held_read([m for messages in reads for m in messages], f"{len(reads)} of the {sols.size} solutions")

    if not (_is_unknown(x) or isinstance(x, (int, float, np.ndarray))):
        # Another type of object, such as an airplane
        result = np.full(sols.shape, np.nan, dtype=object)
        for index, value in zip(np.ndindex(sols.shape), values):
            if value is not None:
                result[index] = value
        return result

    solved = [value for value in values if value is not None]
    shape = np.shape(solved[0]) if solved else np.shape(opti.initial()(x)) if opti is not None else ()
    return np.array(
        [np.full(shape, np.nan) if v is None else v for v in values],
        dtype=float,
    ).reshape(sols.shape + shape)


class SweepResult(_onp.ndarray):
    """
    What `Opti.solve_sweep()` returns: a NumPy object-array of the solutions of its runs, of the shape of the parameters'
    values, with None where a run failed (or, with `on_failure="last"` or `"best"`, the point that its solve returned).
    `sweep[i]` is the solution of run `i`, and `sweep(x)` is the value of `x` in each run, with NaN where a run failed,
    whatever `on_failure` is: look at `sweep.status`, or at `sweep[i]` itself.

    `sweep.status` is an array of the same shape, with the word of `sol.status` of each run, also of a failed one, such
    as "converged", "iteration_limit" or "infeasible". A part, such as `sweep[1:]`, has the part of it. "infeasible"
    means that the solver found no solution from where it started (or that the parameters violate a constraint that no
    variable can change): it is no proof that none exists. With `warm_start=True`, a failed run failed from the last
    solution before it (or the initial guess, before any run converged), and from each neighbor that converged, unless
    its parameters violate a constraint that no variable can change: then it is not solved.
    """

    opti: "Opti | None" = None
    status: Any = None  # An array of the words of each run, or None in an array made otherwise, such as `sweep.T`

    def __array_finalize__(self, obj: Any) -> None:
        self.opti = getattr(obj, "opti", None)  # Also in a part, such as `sweep[1:]`

    def __getitem__(self, index: Any) -> Any:
        item = super().__getitem__(index)
        if isinstance(item, SweepResult) and self.status is not None:
            item.status = self.status[index]
        return item

    @overload
    def __call__(self, x: Unsolved | np.ndarray | float) -> np.ndarray: ...

    @overload
    def __call__(self, x: list) -> list[Any]: ...

    @overload
    def __call__(self, x: tuple) -> tuple[Any, ...]: ...

    @overload
    def __call__(self, x: dict[_K, object]) -> dict[_K, Any]: ...  # (Not `dict[_K, Any]`, which pyright gives as Any)

    @overload
    def __call__(self, x: object) -> Any: ...

    def __call__(self, x: Any) -> Any:
        """
        The value of `x` in each run, with NaN where a run failed. If `x` is a vector, its elements are along the last
        axis. A list, tuple or dictionary of expressions gives one of the same kind, of such arrays, as `sol(x)` gives
        one of values: `sweep({"E": E, "span": span})["E"]`. If `x` is another object, such as an `Airplane`, this is an
        array of solved objects, with NaN where a run failed.
        """
        return _values_across(self._converged(), x, self.opti)

    def _converged(self) -> _onp.ndarray:
        """The solutions, as a plain array, with None where a run failed, also where `on_failure` kept its point."""
        sols = self.view(_onp.ndarray).copy()
        for index, sol in _onp.ndenumerate(sols):
            if _failed(sol):
                sols[index] = None
        return sols


class _SweepResultByRun(SweepResult):
    """
    What `solve_sweep(..., return_callable=True)` returns: a `SweepResult`, whose call gives for a list, tuple or
    dictionary an array of them, one for each run, as 4.6's function did, so that a script of 4.6 means the same.
    """

    def __call__(self, x: Any) -> Any:
        return _values_across(self._converged(), x, self.opti, by_run=True)


class MultistartResult(list):
    """
    What `Opti.solve_multistart()` found: the distinct local optima, as a list of their solutions, the best one first (if
    none converged, with `on_failure="best"` or "last", the feasible points where the solves ended, the best one first); and
    how it got there, in `runs` (one dictionary for each start) and `counts` (how many starts reached each optimum).
    Printed, it shows them, and the scatter of the objectives.
    """

    def __init__(self, optima: list["OptiSol"], runs: list[dict[str, Any]], counts: list[int]):
        super().__init__(optima)
        self.runs = runs
        self.counts = counts

    @overload
    def __call__(self, x: Unsolved | np.ndarray | float) -> np.ndarray: ...

    @overload
    def __call__(self, x: list) -> list[Any]: ...

    @overload
    def __call__(self, x: tuple) -> tuple[Any, ...]: ...

    @overload
    def __call__(self, x: dict[_K, object]) -> dict[_K, Any]: ...  # (Not `dict[_K, Any]`, which pyright gives as Any)

    @overload
    def __call__(self, x: object) -> Any: ...

    def __call__(self, x: Any) -> Any:
        """
        The value of `x` at each optimum, the best one first. If `x` is a vector, its elements are along the last axis. A
        list, tuple or dictionary of expressions gives one of the same kind, of such arrays.
        """
        sols = _onp.empty(len(self), dtype=object)
        for i, sol in enumerate(self):
            sols[i] = sol
        return _values_across(sols, x, self[0].opti)

    def __str__(self) -> str:
        converged = [run for run in self.runs if run["success"]]
        lines = [
            f"{len(converged)} of {len(self.runs)} solves converged, to "
            f"{_count(len(self), 'local optimum', 'local optima')}:"
            if converged
            else f"None of {len(self.runs)} solves converged. Where {_count(len(self), 'point')} of them ended:"
        ]
        for i, n in enumerate(self.counts):
            objective = next(run["objective"] for run in self.runs if run["optimum"] == i)
            lines.append(f"  Objective: {objective:.6g} ({_count(n, 'start')})")
        objectives = [run["objective"] for run in converged]
        if objectives:
            # As given: the best is the largest if it is maximized
            best, worst = (max, min) if self[0]._maximize else (min, max)
            best, worst = best(objectives), worst(objectives)
            lines.append(
                f"Objectives of the converged solves: best {best:.6g}, median {float(_onp.median(objectives)):.6g}, "
                f"worst {worst:.6g}."
            )
        rows = [["Start", "Status", "Objective", "Violation", "Iterations", "Optimum"]]
        for run in self.runs:
            rows.append(
                [
                    run["start"],
                    run["status"] if run["error"] is None else run["error"],
                    f"{run['objective']:.6g}",
                    f"{run['violation']:.2g}",
                    "" if run["iterations"] is None else str(run["iterations"]),
                    "" if run["optimum"] is None else str(run["optimum"]),
                ]
            )
        return "\n".join(lines + ["Each start:"] + ["  " + line for line in _format_table(rows, "<<>>>>")])


class OptiSol:
    """
    A solution to an optimization problem, as produced by `Opti.solve()`.
    """

    _evaluators: dict | None = None  # Where the engine keeps its functions of the arrays evaluated, if anywhere
    # Choices that the problem does not use and that would be made otherwise here, for `_warn_if_held()`: of a solution
    _held_unused: "_UnreadChoices | None" = None
    # Those that the problem uses and that would be made otherwise here, by their messages: see `_other_choices()`
    _changed_choices: list[str] | None = None

    def __init__(
        self,
        opti: Opti,
        *,
        _values: Values,
        _stats: dict | None = None,
        _has_derivatives: bool = False,
        _run_later: Callable[[Values], "OptiSol"] | None = None,
    ):
        """
        Initialize a point: the values of all variables, parameters and dual variables of a problem.

        `Opti.solve()` and the other methods of `Opti` make these for you: the arguments after `opti` are AeroSandbox's
        own, and may change in any 5.x release. For the best iterate of a failed solve, use `solve(on_failure="best")`.

        Parameters
        ----------
        opti : Opti
            The `Opti` object that this point belongs to.
        _values : Values
            The value of each input of the problem, by the node of its array.
        _stats : dict | None
            The statistics of the solver, if this is where it stopped.
        _has_derivatives : bool
            Whether this comes from a solver, so that values have derivatives by the tensors of PyTorch
            and the arrays of JAX in the problem. Otherwise, all values are numbers.
        _run_later : Callable | None
            Solves the problem from a point, if this is still to do: while JAX traces a function, its
            arrays have no values.
        """
        self.opti = opti
        self._values = _values
        self._stats = _stats
        self._problem_then = opti._problem_so_far
        self._requirements = list(opti._requirements)
        self._checked: dict[int, tuple] = {}  # By requirement: quantity at `check_over`, why it is missing, "known"
        self._kept_reports: dict[str, tuple] = {}  # The last report of each method, with its arguments: see `_kept()`
        # The solver's own tolerance of violations, of the solve that made this point (for `requirements()`)
        options = cast(dict, (opti._engine_settings or {}).get("options") or {})
        self._feasibility_tolerance = float(options.get("ipopt.constr_viol_tol", 1e-4))
        self._maximize = opti._maximize
        self._objective_terms = opti._objective_terms
        self._has_derivatives = _has_derivatives
        self._run_later = _run_later
        # (`torch.compile()` runs it as it is: PyTorch 2.16 recurses without end where it traces it)
        self._values_with_derivatives = untraced(self._differentiate) if _has_derivatives else {}

    def __deepcopy__(self, memo: dict) -> "OptiSol":
        return copy.copy(self)  # The keys of the values are the user's arrays

    if not TYPE_CHECKING:  # Type checkers should still find a wrong name

        def __getattr__(self, name: str) -> NoReturn:
            """Python calls this only for names that it did not find, such as `sol.value_variables()` of CasADi."""
            _property_error(self, name)
            error = AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}", name=name, obj=self)
            raise error if name.startswith("_") else with_guide(error)

    # An unknown, or a list, tuple, set or dictionary that may contain some: its values. (None, as for the dual of a
    # constraint without variables, stays.)
    @overload
    def __call__(
        self, x: Unsolved | list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any] | dict[Any, Any] | None
    ) -> Any: ...

    # Anything else is a copy of the same type (an airplane, a dataclass, a number, a NumPy array)
    @overload
    def __call__(self, x: _T) -> _T: ...

    def __call__(self, x: Any) -> Any:
        """
        Return the value of `x` at the solution point; a shorthand alias for `sol.value(x)`.

        See `OptiSol.value()` documentation for details.

        Parameters
        ----------
        x : Unsolved | np.ndarray | float | int | list | tuple | set | dict | Any
            A Python data structure to substitute values into, using the solution in this
            OptiSol object.

        Returns
        -------
        Any
            A copy of `x`, where all symbolic optimization variables (recursively
            substituted at unlimited depth) have been converted to float or array values.
        """
        return self.value(x)

    def _value_scalar(self, x: Any) -> float | np.ndarray:
        """
        Get the value of a variable at the solution point. For developer use.

        This method is basically a less-powerful version of calling `sol(x)` - if you're a
        user and not a developer, you almost-certainly want to use that method instead, as
        those are less fragile with respect to various input data types. This method exists
        only as an abstraction to make it easier for other developers to subclass OptiSol,
        if they wish to intercept the variable substitution process.

        Parameters
        ----------
        x : Any
            The variable or expression to evaluate at the solution point. Anything else stays as it is.

        Returns
        -------
        float | np.ndarray
            The value of `x` at the solution point.
        """
        if not _is_unknown(x):
            return x
        [value] = self._evaluate([as_array(x)])
        return value

    def _evaluate(self, arrays: list) -> list:
        """Return the values of some arrays. If they depend on tensors, so do their values, unless this is only a point."""
        if self._held_unused is not None:
            _warn_if_held(self._held_unused, arrays)
        if self._values_with_derivatives or (
            self._has_derivatives and _get_tensors(arrays)
        ):
            values = _unsolved.evaluate(
                arrays, {**self._values, **self._values_with_derivatives}
            )
        else:
            values = _get_engine().evaluate(arrays, self._values, self._evaluators)
        return [float(x) if np.is_number(x) and np.ndim(x) == 0 else x for x in values]

    def _get_numbers(self, x: Any) -> Any:
        """Return the value of `x` without derivatives."""
        point = OptiSol(self.opti, _values=self._values)
        point._held_unused = self._held_unused
        return point(x)

    def _values_together(self, x: Any) -> dict[int, float | np.ndarray]:
        """
        Get the values of all unsolved arrays in a data structure, with one pass through the model instead of one for each.

        The keys are the ids of the arrays. If this is not possible, the result is empty.
        """
        arrays = {}
        seen = set()
        stack = [x]
        while stack:
            i = stack.pop()
            if isinstance(i, _TYPES_WITHOUT_VARIABLES) or id(i) in seen:
                continue
            seen.add(id(i))
            if _is_unknown(i):
                arrays[id(i)] = i
            elif isinstance(i, dict):
                stack.extend(i.keys())
                stack.extend(i.values())
            elif isinstance(i, (list, tuple, set, frozenset)):
                stack.extend(i)
            elif isinstance(i, np.ndarray):
                if i.dtype == object:
                    stack.extend(i.flat)
            elif type(i) is functools.partial:
                stack.extend([*i.args, *i.keywords.values()])
            else:
                stack.extend(getattr(i, "__dict__", {}).values())

        if len(arrays) < 2 or type(self)._value_scalar is not OptiSol._value_scalar:
            return {}
        try:
            values = self._evaluate([as_array(i) for i in arrays.values()])
        except (RuntimeError, NotImplementedError, ValueError, TypeError):
            return {}  # One by one, the error says which array it is about
        return dict(zip(arrays, values))

    @_options_by_name()
    def value(
        self,
        x: Unsolved | np.ndarray | float | int | list[Any] | tuple[Any, ...] | set[Any] | dict[Any, Any] | Any,
        *,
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
        x : Unsolved | np.ndarray | float | int | list | tuple | set | dict | Any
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
            _unsolved.check_fresh(x)
            return self._value_scalar(x)

        # For objects that refer to each other, id of an object : (the object, its copy). This keeps the object alive,
        # so that no other object can get the same id.
        converted = {}

        def convert(x):
            # If it's an unsolved array, take its value, and call it a day.
            if _is_unknown(x):
                _unsolved.check_fresh(x)  # A part taken before a write changed it raises
                if id(x) in values:  # Evaluated with the others (a formula, for unknowns of an outer problem)
                    return values[id(x)]
                return self._value_scalar(x)

            t = type(x)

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
                return _dict_like(x, {convert(k): convert(v) for k, v in x.items()})
            # Such as `analysis=functools.partial(asb.AeroBuildup, xtr_lower=x)`. (Its function is never a partial.)
            if t is functools.partial:
                return functools.partial(x.func, *convert(x.args), **convert(x.keywords))

            # Only NumPy arrays of objects can contain optimization variables.
            if issubclass(t, np.ndarray):
                new_x = x.copy()
                if x.dtype == object:
                    for index, item in np.ndenumerate(x):
                        new_x[index] = convert(item)
                return new_x

            if issubclass(t, _TYPES_WITHOUT_VARIABLES):
                return x
            if _is_tensor(x):
                return x if self._has_derivatives else np.get_value(x)[()]

            # If it's any other type, try converting its attribute dictionary, if it has one:
            if id(x) in converted:
                return converted[id(x)][1]
            try:
                new_x = copy.copy(x)
                converted[id(x)] = (x, new_x)
                # This does not use `setattr()`, since that fails for frozen dataclasses.
                new_x.__dict__.update({k: convert(v) for k, v in x.__dict__.items()})
                return new_x

            except _unsolved.NoValueYet:  # (This is a `TypeError`, too.)
                raise
            except (AttributeError, TypeError):
                converted.pop(id(x), None)

            # To convert an iterator would use it up, for example an open file.
            if issubclass(t, Iterator):
                return x

            # At this point, we're not really sure what type the object is. Raise a warning if directed and return the
            # item, then hope for the best.
            if warn_on_unknown_types:
                import warnings

                warnings.warn(
                    f"In solution substitution, could not convert an object of type {t}.\n"
                    f"Returning it and hoping for the best.",
                    UserWarning,
                    stacklevel=_user_stacklevel(),
                )

            return x

        values = self._values_together(x)
        result = convert(x)
        # It refers to itself, which would keep this solution in memory. (`cast`: ty takes the closure's type from here.)
        convert = cast(Any, None)
        return result

    def stats(self) -> dict[str, Any]:
        """
        Return the statistics of the solver run that produced this solution, in the solver's own terms.

        Returns
        -------
        dict[str, Any]
            The solver's statistics, such as IPOPT's "return_status" (in its own words, such as "Solve_Succeeded") and
            "iter_count", and the time that the solve took, "wall_time" and "cpu_time" (of this process) [s]. Its keys
            and their meanings are the solver's, and can change with the solver in any 5.x release. What stays are
            the attributes of the solution: `sol.success`, `sol.status`, `sol.iterations`, `sol.objective` and
            `sol.violation`.
        """
        if self._stats is None:
            raise _NoStatistics(
                "There are no statistics, since the solver did not run yet."
            )
        return self._stats

    @property
    def success(self) -> bool:
        """Whether the solve converged: `True` for the status "converged", and also for "acceptable"."""
        return bool(self.stats()["success"])

    @property
    def status(
        self,
    ) -> Literal["converged", "acceptable", "iteration_limit", "time_limit", "infeasible", "failed", "running", "interrupted"]:
        """
        How the solve ended, in words that don't depend on the solver. (Its own are `stats()["return_status"]`.)

        * "converged": it found an optimum, to `tolerance` (IPOPT: "Solve_Succeeded", or "Feasible_Point_Found").
        * "acceptable": it found an optimum to the looser tolerances of `acceptable` ("Solved_To_Acceptable_Level").
          This counts as a success too, as `success` says.
        * "iteration_limit": it stopped at `max_iter` ("Maximum_Iterations_Exceeded").
        * "time_limit": it stopped at `max_runtime` ("Maximum_WallTime_Exceeded", "Maximum_CpuTime_Exceeded").
        * "infeasible": it found the constraints to have no solution, from where it got ("Infeasible_Problem_Detected"):
          no proof that none exists, as another start may find one.
        * "failed": it stopped for another reason, such as "Restoration_Failed" or "Invalid_Number_Detected".
        * "running": the solve goes on: this is an iterate, as in a callback.
        * "interrupted": a callback's error, an error of the model, or Ctrl-C stopped it ("User_Requested_Stop").

        A later 5.x release can add a word, for an outcome that none of these describes, such as of another solver. To
        handle a word that your code does not know, use `success`: it says whether the result is an optimum.
        """
        stats = self.stats()
        return _STATUS.get(stats["return_status"], "converged" if stats["success"] else "failed")

    @property
    def iterations(self) -> int:
        """How many iterations the solve took."""
        return int(self.stats()["iter_count"])

    @property
    def best_iteration(self) -> int | None:
        """
        The number of the iterate that this point is, where `solve(on_failure="best")` returned an earlier one than the
        last; None if it is the solver's last iterate.
        """
        iteration = self.stats().get("best_iteration")
        return None if iteration is None else int(iteration)

    @property
    def objective(self) -> Any:
        """The value of the objective here, as you gave it to `Opti.minimize()` or `Opti.maximize()`: `sol(f)`."""
        f = self.value(self._problem.f)
        return -f if self._maximize else f

    def save(
        self,
        path: str | Path,
        *,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        reports: bool = False,
    ) -> None:
        """
        Save a record of this run: what went in, what came out, and how the solve went. `asb.load_records()` reads many
        records into one table, and a record is a start: `opti.set_initial(path)` takes it.

        A record is a checkpoint (see `Opti.solve(checkpoint=...)`) at this point, with these arrays as well:

        * The value of each output, under `"<name> [output]"`.
        * `"record"`: a JSON text, with the keys "format" (1); "inputs"; "outputs", their names; "categories", the
          category of each variable that has one other than "Uncategorized", by its label; "stats": "status" (as
          `sol.status`), "return_status" (the solver's own), "success", "iterations", "best_iteration" (or None),
          "wall_time" and "cpu_time" (in seconds) if the solver ran, and "objective", "violation" and
          "violated_constraint", as `sol.violation` gives them; and "run": "time" (UTC, in ISO 8601), "aerosandbox"
          (its version), "aerosandbox_commit", and "commit" and
          "uncommitted_changes" of the repository of the script that runs (of the working directory, in a
          notebook), each None if it isn't in a git repository.
          "limits": one dictionary for each constraint as in `sensitivity_report()`, with the keys "name" (its
          name, else its code and location, as "x <= 2 (design.py:12)"), "location", "kind", "source", "why", "binding"
          (its "tight"), "sensitivity_per_step", "sensitivity_percent", "step", "lower" and "upper" (its bounds as
          written, as numbers, such as 0.05 of `lower=0.05`: None where it has none, or where both of its sides have
          variables, as `x <= y`) and "scale" (as given, else None), each one number where all of its elements have it,
          else a list. "terms": the value of each term of
          the objective, if `minimize()` was given them. With `reports`, "reports": "requirements", "sensitivity",
          "validity", each the report's text ("text") and data, and "explain", those of `explain()` of each variable with a `name`, by its label (or
          "error", the error that the report raised).

        It is written as checkpoints are: at once, so that a crash leaves the old file. A folder of its path that is
        missing is made, as "runs" of `sol.save("runs/v3.npz")` on a first run. If the file can't be replaced, as
        on Windows while another program has it open, this raises the error, and the old file stays. Save a solution
        before you add variables or constraints to its problem: afterwards, this raises an error.

        Experimental: its names, arguments and results may change in any 5.x release.

        Parameters
        ----------
        path : str | Path
            The file, such as `"runs/hours_0.005.npz"`: ".npz" is added to a name without it, as `numpy.savez()` does,
            and `asb.load_records()` and `opti.set_initial()` find it by either name. `numpy.load()` reads it.
        inputs : dict[str, Any] | None
            What went into this run, such as its settings and the reference of its start: anything that JSON can write
            (also NumPy's numbers and arrays, as lists, and paths, as text).
        outputs : dict[str, Any] | None
            What to record of the result, by name: anything that `sol()` gives a number or an array of floats for,
            such as `{"span": span, "sink_rate": op.sink_rate}`. Unlike a variable's label, which says where it was
            declared, these names stay when the script changes, so they are the columns to compare runs by.
        reports : bool
            [Optional] Whether to store the reports too, as data and text: `requirements()`, `sensitivity_report()`,
            `validity_report()`, and `explain()` of each variable with a `name`, so that `asb.load_records()` gives
            them back on another machine, without the model. They take as long as these calls do, but for the last one of
            each method, if asked for before with the same arguments: it is kept with its solution.

        Examples
        --------
        >>> import tempfile
        >>> folder = tempfile.mkdtemp()  # Or a folder of your own, such as "runs"
        >>> opti = asb.Opti()
        >>> span = opti.variable(init_guess=10, lower=1)
        >>> drag = span + 400 / span  # Profile drag grows with the span, induced drag shrinks
        >>> opti.minimize(drag)
        >>> sol = opti.solve()
        >>> sol.save(f"{folder}/base.npz", inputs={"weight": 20, "start": "guess"},
        ...          outputs={"span": span, "drag": drag})
        >>> table = asb.load_records(f"{folder}/*.npz")  # One row per run
        """
        import datetime

        import aerosandbox as asb

        opti = self.opti
        if any(i.symbol.node not in self._values for i in opti._variables) or any(
            c.dual.node not in self._values for c in opti._constraints
        ):
            raise ValueError(
                "The problem has new variables or constraints since this solution, so its record would not fit either "
                "problem: save each solution before you change its problem."
            )
        path = _npz(_path(path))
        outputs = outputs or {}
        stats = self._stats
        iteration = 0 if stats is None else stats.get("best_iteration", stats["iter_count"])
        arrays = opti._checkpoint_arrays(self._values, iteration)
        for name, value in zip(outputs, self._get_numbers(list(outputs.values()))):
            arrays[f"{name} [output]"] = _onp.asarray(value, dtype=float)
        category = {variable.node: name for name, variables in opti.variables_categorized.items()
                    for variable in variables if type(variable) is Unsolved and name != "Uncategorized"}  # fmt: skip
        violation = self.violation
        f = float(self._get_numbers(self._problem.f))
        # Each element's bounds as written, and its `scale`
        constraints = self._problem.constraints

        def by_element(values: list) -> _onp.ndarray:
            return _onp.concatenate([_onp.zeros(0), *(_onp.ravel(_spread(x, c.g.shape)) for x, c in zip(self._get_numbers(values), constraints))])  # fmt: skip

        lower, upper = (by_element([c.written[side] for c in constraints]) for side in (0, 1))
        scales = by_element([c.unit if c.has_scale else _onp.nan for c in constraints])

        def written(values: _onp.ndarray, rows: _onp.ndarray) -> Any:
            """One number where all elements have it, else a list; None for none (NaN, infinite, or not a number)."""
            numbers = [float(x) if _onp.isfinite(x) else None for x in values[rows]]
            return numbers[0] if len(set(numbers)) == 1 else numbers

        record = {
            "format": 1,  # Of the record, for readers of later versions
            "inputs": inputs or {},
            "outputs": list(outputs),
            "categories": {
                key: category[variable.array.node]
                for key, variable in opti._checkpoint_keys()
                if variable.array is not None and variable.array.node in category
            },
            "stats": {
                **(
                    {}
                    if stats is None
                    else {
                        "status": self.status,
                        "return_status": stats["return_status"],
                        "success": self.success,
                        "iterations": self.iterations,
                        "best_iteration": stats.get("best_iteration"),
                        "wall_time": stats.get("wall_time"),
                        "cpu_time": stats.get("cpu_time"),
                    }
                ),
                "objective": -f if self._maximize else f,
                "violation": violation["value"],
                "violated_constraint": violation["constraint"],
            },
            "limits": [
                {"name": entry["constraint"] if entry["_named"] else f"{entry['constraint']} ({entry['location']})",
                 "binding": entry["tight"],
                 **{key: entry[key] for key in ("location", "kind", "source", "why", "sensitivity_per_step", "sensitivity_percent", "step")},
                 **{key: written(values, entry["_rows"]) for key, values in (("lower", lower), ("upper", upper), ("scale", scales))}}
                for entry in self._limits(self._problem)
            ],  # fmt: skip
            "terms": self._terms(),
            **({"reports": self._reports()} if reports else {}),
            "run": {
                "time": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "aerosandbox": asb.__version__,
                "aerosandbox_commit": _aerosandbox_commit(),
                **dict(zip(("commit", "uncommitted_changes"), _git_state(_script_folder()))),
            },
        }
        arrays["record"] = _onp.array(json.dumps(record, default=_to_json if not reports else _to_json_or_text))
        error = _write_npz(path, arrays)
        if error is not None:
            raise error

    def _reports(self) -> dict[str, Any]:
        """For `save(reports=True)`: the reports of this point as data, each with its text, or the error that it raised."""

        def data(report: Callable[[], Any]) -> dict[str, Any]:
            try:
                result = report()
            except Exception as error:
                return {"error": f"{type(error).__name__}: {error}"}
            if isinstance(result, RequirementsReport):
                return {"text": repr(result), "rows": result.rows, "tolerance": result.tolerance, "objective": result.objective}
            return {"text": repr(result), **result}

        named = [v for v in self.opti._variables if v.name is not None and v.array is not None and v.symbol.node in self._values]
        return {
            "requirements": data(self.requirements),
            "sensitivity": data(self.sensitivity_report),
            "validity": data(self.validity_report),
            "explain": {_describe_variable(v)[0]: data(functools.partial(self.explain, v.array)) for v in named},
        }  # fmt: skip

    @property
    def _problem(self) -> Problem[_Constraint]:
        """The problem as it was at this point, even if it has been modified since then."""
        return self._problem_then or self.opti._problem

    def _differentiate(self) -> Values:
        """
        Return the values of the tensors in the problem, and those of the variables and dual variables, with derivatives by
        these tensors, all as arrays of their library. This is empty if there are no tensors.

        The solver only sees numbers. By the implicit function theorem, the derivatives of its solution follow from the
        equations that hold there. If there is an objective, these are that the gradient of the Lagrangian is zero, and that
        the multiplier of each inequality times the distance to its limit is the tiny number at which the solver stopped. So
        nothing has to decide which limits are active, which would depend on the units. Two Newton steps with these
        equations, in the arrays of the library, and with the Jacobian in numbers, give the first and the second derivatives.
        The values stay those of the solver.
        """
        problem = self._problem
        # The solution stores the results, so the functions below, which its derivatives and steps call again later, refer
        # to its values only: else a result would keep the solution alive through PyTorch's graph or a `casadi.Callback`,
        # which Python's collector does not see (see `np.differentiate_root()`)
        own_values = self._values
        # The user can change the tensors in place later
        tensors = {
            p.node: np.array(p.node.args[0])
            for p in problem.parameters
            if p.node.library
        }
        traced = {
            k: x for k, x in {**self._values, **tensors}.items() if np.is_symbolic(x)
        }
        # Unknowns of an outer problem, such as of `np.gradient_of()`: they stay symbols, as arrays that JAX traces
        outer: dict[Any, Any] = {p.node: p for p in self.opti._outer_inputs(problem)} if self._run_later else {}
        traced |= outer
        like = [*tensors.values(), *traced.values()]
        if not like:
            return {}

        ### Write the equations as formulas, and find out where their Jacobian has entries
        variables = problem.variables
        n = sum(x.size for x in variables)
        constraints, is_optimum, unknowns = _get_unknowns(problem)
        if not traced and not any(map(np.needs_derivatives, like)):
            return tensors | {
                x.node: convert_like(self._values[x.node], like) for x in unknowns
            }
        lagrangian, conditions, _, _, rows, columns, entries = _get_equations(
            problem, constraints, is_optimum
        )

        ### Solve, if this is still to do, and evaluate the Jacobian
        def linearize(sol: OptiSol) -> tuple[np.ndarray, np.ndarray]:
            """Return the solution, and the entries of the Jacobian."""
            solution, entries_there = _get_engine().evaluate(
                [_flatten(unknowns), entries], sol._values
            )
            if not sol.success:  # There are no derivatives
                entries_there = entries_there * np.nan
            return solution, entries_there

        run_later = self._run_later
        if run_later is None:
            solution, entries_there = linearize(self)
        else:

            # For unknowns of an outer problem, each solve starts from the one before within an outer solve, and from where
            # this problem started at the first of each outer solve, so that the same outer problem gives the same results
            warm: dict[str, Any] = {"solve": None, "values": own_values}

            def solve(*values):
                outermost = _solves.running[0] if _solves.running else None
                if outer and (warm["solve"] != outermost or outermost is None):
                    warm["solve"], warm["values"] = outermost, {**own_values, **getattr(run_later, "start")}
                sol = run_later({**warm["values"], **dict(zip(traced, values))})
                if outer:
                    warm["values"] = {**warm["values"], **sol._values}
                return linearize(sol)

            shapes = (sum(x.size for x in unknowns),), (len(rows),)
            solution, entries_there = call_later(solve, shapes, list(traced.values()))

        ### Take the Newton steps
        def split(arrays: list[Unsolved], vector) -> Values:
            """Return the parts of a vector that has all elements of some arrays."""
            ends = np.cumsum([x.size for x in arrays])
            return {
                x.node: np.reshape(vector[end - x.size : end], x.shape)
                for x, end in zip(arrays, ends)
            }

        def get_residuals(solution):
            values = {**own_values, **tensors, **traced, **split(unknowns, solution)}
            residuals = _unsolved.evaluate(conditions, values)
            if not is_optimum:
                return residuals

            def get_lagrangian(x):
                return _unsolved.evaluate(lagrangian, {**values, **split(variables, x)})

            return np.concatenate(
                [gradient_of(get_lagrangian, solution[:n], like=like), residuals]
            )

        solution = convert_like(solution, like)
        library = np.library_of(like)
        if library in ("torch", "jax"):  # Exact at each order, see `np.differentiate_root()`
            if not any(map(np.needs_derivatives, like)):  # As in a batch of `torch.vmap()` alone: the solutions of its cases
                return {**tensors, **outer, **split(unknowns, solution)}
            solve = solver_of_sparse(rows, columns, entries_there, like)
            # (Entries from `call_later()` go with the root, which keeps them for its derivatives: see `solver_of_sparse()`)
            solution = root(get_residuals, solution, entries_there if np.library_of(entries_there) else None, solve)
        else:  # Unknowns of an outer problem: one Newton step for each order that an optimizer needs (see `n_newton_steps()`)
            start = solution

            def take_steps(n: int):
                solution = start
                for _ in range(n):
                    residuals = get_residuals(solution)
                    changes = residuals - np.stop_derivatives(residuals)
                    solution = solution - solve_sparse(rows, columns, entries_there, changes)
                return _unsolved.redo_later(solution, lambda k, _: take_steps(n + k), start)  # See `np.differentiate_root()`

            solution = take_steps(_unsolved.n_newton_steps())
        return {**tensors, **outer, **split(unknowns, solution)}

    def _total_derivatives(
        self, problem: Problem, of: Unsolved | np.ndarray, by: list[Unsolved]
    ) -> np.ndarray:
        """
        Return the derivatives of the vector `of` at this solution by the inputs `by` of `problem`, with the solution moving
        along, as a matrix: one row for each element of `of`, one column for each element of `by`, one after the other.

        By the implicit function theorem, they follow from one sparse solve with the Jacobian of the equations that hold at
        the solution (see `_differentiate()`), which has numbers here. These equations decide no active set. For fewer rows
        than columns, the solve is with the transposed Jacobian.
        """
        return self._derivatives_at_optimum(problem, of, by)[0]

    def _derivatives_at_optimum(
        self, problem: Problem, of: Unsolved | np.ndarray, by: list[Unsolved], moves: _onp.ndarray | None = None
    ) -> tuple[_onp.ndarray, _onp.ndarray, Any]:
        """
        Return `_total_derivatives()`, and from the same factorization the derivatives of `of` along each column of
        `moves`: one row for each element of the constraints, how far the limit that the equations hold it at moves (see
        `_get_equations()`), in the solver's units. Also the Jacobian of the constraints by the variables, as a sparse
        matrix, at an optimum (else None).
        """
        from scipy import sparse

        n_by = sum(x.size for x in by)
        k = 0 if moves is None else moves.shape[1]
        result = _onp.zeros((np.size(of), n_by + k))
        if type(of) is not Unsolved:
            return result[:, :n_by], result[:, n_by:], None
        if self._held_unused is not None:  # A read, as `sensitivity(of=...)`: of the values where the solution is
            _warn_if_held(self._held_unused, [of])
        constraints, is_optimum, unknowns = _get_unknowns(problem)
        _, _, residuals, residual_rows, rows, columns, entries = _get_equations(
            problem, constraints, is_optimum
        )
        engine = _get_engine()
        none = (_onp.zeros(0, int), _onp.zeros(0, int), _onp.zeros(0))  # By no inputs
        residuals_by, of_by_unknowns, of_by = (
            engine.jacobian(y, x) if x else none for y, x in ((residuals, by), (of, unknowns), (of, by))
        )
        parts = [entries, *(part[2] for part in (residuals_by, of_by_unknowns, of_by) if part is not none)]
        found = iter(engine.evaluate(parts, self._values))
        numbers = [next(found), *(none[2] if part is none else next(found) for part in (residuals_by, of_by_unknowns, of_by))]
        size = sum(x.size for x in unknowns)
        factors = factorize(rows, columns, numbers[0])
        if factors.shape != (size, size):
            raise ValueError(
                "The solution has no unique derivatives: the equations that hold there do not determine it."
            )

        def matrix(rows, columns, entries, shape):
            dense = _onp.zeros(shape)
            _onp.add.at(dense, (rows, columns), entries)
            return dense

        changes = matrix(
            residual_rows[residuals_by[0]], residuals_by[1], numbers[1], (size, result.shape[1])
        )  # fmt: skip
        n, jacobian = sum(x.size for x in problem.variables), None
        if is_optimum:  # The conditions of the constraints, `pull * (g - limit)`, move by `-pull * move`
            r, c, numbers_0 = _onp.asarray(rows), _onp.asarray(columns), _onp.ravel(_onp.asarray(numbers[0], dtype=float))
            on_g = (r < n) & (c >= n)  # The block of the gradient of the Lagrangian by the multipliers: the Jacobian of `g`
            jacobian = sparse.csr_matrix((numbers_0[on_g], (c[on_g] - n, r[on_g])), shape=(size - n, n))
            if k:
                dual = _onp.concatenate([_onp.ravel(self._values[x.dual.node]) for x in constraints])
                pull = _onp.where([x.lower is x.upper for x in constraints for _ in range(x.g.size)], 1.0, dual)
                changes[n:, n_by:] = -pull[:, None] * moves
        slopes = matrix(*of_by_unknowns[:2], numbers[2], (result.shape[0], size))
        result[:, :n_by] += matrix(*of_by[:2], numbers[3], (result.shape[0], n_by))
        if result.shape[0] <= result.shape[1]:
            result -= factors.solve(slopes.T, trans="T").T @ changes
        else:
            result -= slopes @ factors.solve(changes)
        return result[:, :n_by], result[:, n_by:], jacobian

    @functools.cached_property
    def _solved_problem(self) -> Problem[_Constraint]:
        if self._stats is None:  # (Else `success` raises an AttributeError, which hides as one of this property)
            raise RuntimeError(
                "Sensitivities exist only at an optimum, but the solver did not run for this point, as for `opti.initial()`: "
                "solve first, and ask the solution, as in `sol = opti.solve()`, then `sol.sensitivity_report()`."
            )
        if not self.success:
            raise RuntimeError(
                "Sensitivities exist only at an optimum, but this solve did not converge "
                f"(its status is '{self.stats()['return_status']}', `sol.status`: \"{self.status}\")."
            )
        return self._problem

    @functools.cached_property
    def _parameter_sensitivities(self) -> dict[_unsolved.Node, np.ndarray]:
        """
        The derivatives of the optimal objective with respect to the parameters that the problem depends on.
        """
        parameters = self._solved_problem.parameters
        gradient = self._objective_derivatives(self._solved_problem, parameters)
        ends = np.cumsum(np.array([p.size for p in parameters], dtype=int))
        return {
            p.node: part.reshape(p.shape)
            for p, part in zip(parameters, np.split(gradient, ends[:-1]))
        }

    def _objective_derivatives(self, problem: Problem, by: list[Unsolved]) -> np.ndarray:
        """
        Return the derivatives of the optimal objective (as the user wrote it) by the inputs `by` of `problem`, at this
        solution, with the solution moving along, as one vector.
        """
        # This is the gradient of the Lagrangian, f + lam * (g - bound), where the bound is the one that is active: the
        # upper one if lam > 0, and the lower one if lam < 0. Bounds that are numbers don't matter, and can be infinite.
        lagrangian = np.reshape(problem.f, 1)
        for c in problem.constraints:
            lagrangian = lagrangian + np.sum(c.dual * c.g)
            if type(c.upper) is Unsolved:
                lagrangian = lagrangian - np.sum(np.maximum(c.dual, 0) * c.upper)
            if type(c.lower) is Unsolved:
                lagrangian = lagrangian - np.sum(np.minimum(c.dual, 0) * c.lower)

        gradient = np.zeros(sum(x.size for x in by))
        if type(lagrangian) is Unsolved and by:
            _, columns, entries = _get_engine().jacobian(lagrangian, by)
            gradient[columns] = self._get_numbers(entries)
        return -gradient if self._maximize else gradient

    @functools.cached_property
    def _objective(self) -> float:
        """
        The value of the objective, as the user gave it to `Opti.minimize()` or `Opti.maximize()`.
        """
        f = self._get_numbers(self._solved_problem.f)
        return -f if self._maximize else f

    def _terms(self) -> dict[str, float]:
        """The value of each term of the objective, by its name, if `minimize()` or `maximize()` was given them."""
        terms = self._objective_terms or {}
        return {name: float(value) for name, value in zip(terms, self._get_numbers(list(terms.values())))}

    def _get_constraints(self, constraints: "list[_Constraint] | None" = None) -> list[np.ndarray]:
        """
        Return the values of all constraints, and of their lower and upper limits: copies, computed once. Or those of these
        constraints.
        """

        def get(constraints: "list[_Constraint]") -> list[np.ndarray]:
            parts = [
                [c.g for c in constraints],
                [c.lower for c in constraints],
                [c.upper for c in constraints],
            ]
            return [_onp.asarray(_flatten(part)) for part in self._get_numbers(parts)]  # Numbers

        if constraints is not None:
            return get(constraints)
        return [x.copy() for x in self._at_this_point("constraints", lambda: get(self._problem.constraints))]

    def _at_this_point(self, name: str, compute: Callable[[], _R]) -> _R:
        """
        What `compute()` gives at this point, of its problem, computed once: such as the values of the constraints and
        their Jacobian, which each report needs, as `explain()` of each variable for `save(reports=True)`.
        """
        problem, values = self._problem, self._values
        kept = vars(self).setdefault("_of_this_point", {})
        if name not in kept or kept[name][0] is not problem or kept[name][1] is not values:
            kept[name] = (problem, values, compute())
        return kept[name][2]

    def _limit_sensitivities(self, problem: Problem[_Constraint]) -> list[dict[str, Any]]:
        """
        For each constraint of a problem: what easing its limit by one step gains the objective at this point: its sensitivity.

        The step is the constraint's `scale`, the size of a change that matters; without one, 1% of its limit (its
        larger side, as `_get_constraint_limits()` has it); for a bound of zero, 1% of the variable's `scale`; else none
        (NaN). The sensitivity is the multiplier times the step, summed over the elements, in units of the objective (as
        minimized: so positive where easing gains). Each entry has "sensitivity_per_step", "step" (in the units of the constraint as
        written, by element; for a bound of a log-transformed variable, 1% of the bound), "binding" (by element, as
        in `requirements()`, all for an equality), "equality", and "worth" (the sensitivity to 1% of the limit, as
        `sensitivity_report()` sums it into "normalized", in units of the objective).
        """
        constraints = problem.constraints
        objective = float(self._get_numbers(problem.f))
        g, lbg, ubg = self._get_constraints()
        limits = self.opti._get_constraint_limits(problem, self)
        units, bounds = self._get_numbers([[c.unit for c in constraints], [c.log_bound for c in constraints]])
        entries, end = [], 0
        for c, unit, bound in zip(constraints, units, bounds):
            start, end = end, end + c.g.size
            dual = _onp.abs(_onp.ravel(self._values[c.dual.node]))
            limit = limits[start:end]
            with _onp.errstate(invalid="ignore"):
                slack = _onp.fmin(g[start:end] - lbg[start:end], ubg[start:end] - g[start:end])
            is_equality = bool(_onp.all(lbg[start:end] == ubg[start:end]))
            # In the solver's units, in which a constraint with a `scale` is divided by it
            step = _onp.ones(c.g.size) if c.has_scale else 0.01 * limit
            if c.role is not None:
                step = _onp.where(_onp.isnan(step), 0.01, step)
            with _onp.errstate(invalid="ignore"):
                worth = _onp.where(_onp.isfinite(limit), dual * limit, _onp.nan)
                binding = is_equality | _is_tight(dual, slack, limit, objective)
                gain = _onp.where(binding, dual * step, 0.0)  # (A loose one's multiplier is only the solver's rounding)
            if c.log_bound is not None:
                step_as_written = 0.01 * _onp.ravel(_spread(bound, c.g.shape))
            else:
                step_as_written = step * _onp.ravel(_spread(unit, c.g.shape))
            entries.append(
                {
                    "sensitivity_per_step": float(_onp.nansum(gain)) if _onp.any(~_onp.isnan(gain)) else _onp.nan,
                    "step": step_as_written,
                    "binding": _onp.asarray(binding, dtype=bool),
                    "equality": is_equality,
                    "worth": float(_onp.nansum(worth)) if _onp.any(~_onp.isnan(worth)) else _onp.nan,
                    "_step": step,  # In the solver's units
                }
            )
        return entries

    def _limits(self, problem: Problem[_Constraint]) -> list[dict[str, Any]]:
        """
        The constraints of a problem as written in the code, merged over those of one line (as in a loop), each with its
        sensitivity: the "constraints" of `sensitivity_report()`. Where a loop gives them different reasons or sources,
        the entry has each once, joined by "; ".
        """
        objective = float(self._get_numbers(problem.f))
        required = {r.name for r in self._requirements}
        limits: dict[tuple[str, str], dict[str, Any]] = {}
        end = 0
        for c, p in zip(problem.constraints, self._limit_sensitivities(problem)):
            start, end = end, end + c.g.size
            description, location = self.opti._describe_constraint(c)
            kind = "requirement" if c.name in required else "model" if c.is_own else "bound" if c.role is not None else "constraint"
            entry = limits.setdefault(
                (description, location),
                {"constraint": description, "location": location, "kind": kind, "source": None, "why": None,
                 "tight": False, "normalized": _onp.nan, "sensitivity_per_step": _onp.nan, "sensitivity_percent": _onp.nan,
                 "step": [], "_named": c.name is not None, "_rows": [], "_steps": []},  # Of its elements of `g`
            )  # fmt: skip
            _add_reasons(entry, c)
            entry["tight"] = bool(entry["tight"] or _onp.any(p["binding"]))
            if objective != 0 and not _onp.isnan(p["worth"]):
                entry["normalized"] = float(_onp.nansum([entry["normalized"], p["worth"] / abs(objective)]))
            if not _onp.isnan(p["sensitivity_per_step"]):
                gain = float(_onp.nansum([entry["sensitivity_per_step"], p["sensitivity_per_step"]]))
                entry["sensitivity_per_step"] = gain
                entry["sensitivity_percent"] = 100 * gain / abs(objective) if objective != 0 else _onp.nan
            entry["step"].append(p["step"])
            entry["_rows"].append(_onp.arange(start, end))
            entry["_steps"].append(p["_step"])
        for entry in limits.values():
            entry["step"] = _sensitivity_columns(entry["sensitivity_per_step"], entry["step"])["step"]
            for key in ("_rows", "_steps"):
                entry[key] = _onp.concatenate(entry[key])
        return list(limits.values())

    def _limit_changes(
        self,
        problem: Problem[_Constraint],
        limits: list[dict[str, Any]],
        results: dict[str, Any],
        by: list[Unsolved],
        strict: bool,
    ) -> _onp.ndarray:
        """
        Add to each tight limit of `_limits()` that has a step, as "changes", what easing it by that step changes in each
        of `results` (by name), to first order, with the problem solved again. Return the derivatives of the results by
        the inputs `by`, as `_total_derivatives()` does: both come from one factorization. Where the equations that hold at
        the optimum don't determine the solution, this raises a ValueError if `strict`, as that does, and else gives NaN.

        Easing moves the limit of each element that binds outwards by its step, the way that gains. The equations that
        hold at the optimum (see `_get_equations()`) give the change of the solution. They don't determine it where
        binding limits repeat each other, or where a limit binds with no multiplier (neither its multiplier nor its
        distance to the limit is the solver's feasibility tolerance times the other or less): its changes are then NaN,
        and "_no_changes" says why.
        """
        from scipy import sparse

        outputs = _flatten(list(results.values()))
        constraints, is_optimum, _ = _get_unknowns(problem)
        tight = [e for e in limits if e["tight"] and not _onp.isnan(e["sensitivity_per_step"])] if is_optimum else []
        m = sum(c.g.size for c in problem.constraints)
        dual = _onp.concatenate([_onp.ravel(self._values[c.dual.node]) for c in problem.constraints]) if m else _onp.zeros(0)
        g, lower, upper = self._get_constraints()
        objective = float(self._get_numbers(problem.f))
        size = self.opti._get_constraint_limits(problem, self)
        size = _onp.where(_onp.isnan(size), 1.0, size)
        with _onp.errstate(invalid="ignore"):
            slack = _onp.fmin(g - lower, upper - g)
            relative = _onp.abs(dual) * size / (abs(objective) or 1), _onp.abs(slack) / size
            is_equality = lower == upper
            weak = ~is_equality & (_onp.fmin(*relative) > self._feasibility_tolerance * _onp.fmax(*relative))
            binding = (is_equality | _is_tight(_onp.abs(dual), slack, size, objective)) & ~weak
        # The limit that the equations hold each element at moves: the upper one up where the multiplier is positive, else
        # the lower one down
        moves = _onp.zeros((m, len(tight)))
        for k, entry in enumerate(tight):
            rows = entry["_rows"]
            moves[rows, k] = _onp.where(binding[rows], _onp.where(dual[rows] < 0, -1.0, 1.0) * _onp.nan_to_num(entry["_steps"]), 0)
        try:
            by_inputs, along, jacobian = self._derivatives_at_optimum(problem, outputs, by, moves)
        except ValueError:
            if strict:
                raise
            for entry in tight:
                entry["changes"] = {name: _onp.full(np.shape(y), _onp.nan)[()] for name, y in results.items()}
                entry["_no_changes"] = "the equations that hold at this optimum don't determine the solution"
            return _onp.zeros((np.size(outputs), 0))

        ### Binding limits that repeat each other, whose multipliers and changes are not unique
        active = _onp.flatnonzero(binding)
        dependent = _onp.zeros(m, dtype=bool)
        if jacobian is not None and active.size:
            dependent[active[_dependent_rows(jacobian[active])]] = True
        owner = _onp.zeros(m, dtype=int)  # Which limit each element belongs to
        for i, entry in enumerate(limits):
            owner[entry["_rows"]] = i
        ends = _onp.cumsum([0, *(int(np.size(y)) for y in results.values())])
        for k, entry in enumerate(tight):
            rows, why = entry["_rows"], None
            if not _onp.any(binding[rows]):
                why = "it is at its limit with no multiplier"
            elif _onp.any(dependent[rows]):
                others = []
                for i in dict.fromkeys(owner[_onp.flatnonzero(dependent)]):
                    other = limits[i]
                    if other is entry:
                        continue
                    same_code = other["constraint"] == entry["constraint"]
                    others.append(f"`{other['constraint']}`" + (f" ({other['location']})" if same_code else ""))
                if not others:
                    others.append("another element of it")
                why = f"it repeats {' and '.join(others[:2])} here, so that its multiplier is not unique"
            entry["_no_changes"] = why
            entry["changes"] = {
                name: (_onp.reshape(along[start:end, k], np.shape(y)) if why is None else _onp.full(np.shape(y), _onp.nan))[()]
                for (name, y), start, end in zip(results.items(), ends[:-1], ends[1:])
            }
        return by_inputs

    def _get_constraints_as_written(self, constraints: "list[_Constraint] | None" = None) -> list[np.ndarray]:
        """
        Return `_get_constraints()` in the units of the constraints as written (for a `lower` or `upper`, of
        the variable), without their `scale`.
        """
        constraints = self._problem.constraints if constraints is None else constraints
        g, lbg, ubg = self._get_constraints(constraints)
        # The solver sees them divided by their unit (a `scale`), and bounds of log-transformed variables as logarithms.
        units = self._get_numbers([c.unit for c in constraints])
        units = _flatten([_spread(u, c.g.shape) for u, c in zip(units, constraints)])
        is_log = np.asarray(
            _flatten(
                [_spread(c.log_bound is not None, c.g.shape) for c in constraints]
            ),
            dtype=bool,
        )
        for x in (g, lbg, ubg):
            x *= units
            x[is_log] = np.exp(x[is_log])
        return [g, lbg, ubg]

    @property
    def violation(self) -> _Report:
        """
        The largest violation of a constraint at this point, and which constraint it is.

        A dictionary that prints as one line, with the keys "value" (in the units of the constraint as written: for a
        `lower` or `upper`, of the variable), "scaled" (the violation divided by the constraint's `scale`), and, as in
        `sensitivity_report()`, "constraint" (its `name`, or its code) and "location" (where it was declared), and
        "element" (its index in the constraint, if that is an array). "Largest" is by "scaled", as for
        `solve(feasibility_tolerance=...)`. A NaN of a constraint counts as the largest violation. If all
        constraints hold, "value" and "scaled" are 0 and the others are None.
        """
        constraints = self._problem.constraints
        g, lbg, ubg = self._get_constraints()
        with _onp.errstate(invalid="ignore"):
            scaled = _onp.fmax(lbg - g, g - ubg)  # (Without a limit: -inf)
        is_nan = _onp.isnan(g)
        scaled[is_nan] = _onp.inf
        if not _onp.any(scaled > 0):
            return _Report("All constraints hold.", value=0.0, scaled=0.0, constraint=None, location=None, element=None)  # fmt: skip
        i = int(_onp.argmax(scaled))
        scaled[is_nan] = _onp.nan
        g, lbg, ubg = (x[i] for x in self._get_constraints_as_written())
        with _onp.errstate(invalid="ignore"):
            violation = float(_onp.fmax(lbg - g, g - ubg))
        ends = _onp.cumsum([c.g.size for c in constraints])
        k = int(_onp.searchsorted(ends, i, side="right"))
        description, location = self.opti._describe_constraint(constraints[k])
        element = int(i - (ends[k] - constraints[k].g.size))
        shape = constraints[k].g.shape
        text = f"Largest violation: {violation:.4g}, of " + _describe_elements(description, location, [element], shape)
        if not is_nan[i] and violation != scaled[i]:
            text += f"; {float(scaled[i]):.4g} in units of its scale"
        return _Report(
            text,
            value=violation,
            scaled=float(scaled[i]),
            constraint=description,
            location=location,
            element=_get_index(element, shape) if len(shape) else None,
        )

    @_kept
    def validity_report(self) -> _Report:
        """
        Say where this point uses a model outside of the domain that it was made for.

        Models declare their domains with `asb.declare_domain()`: the range of each input, as their source gives it. So
        do interpolators and fitted models, by their data, and some correlations of `aerosandbox.library`. NeuralFoil gives
        its `analysis_confidence`. This report evaluates these at this point, and ranks them, with the line of your code
        that called each model. It takes no additional solves, and changes nothing. It lists the models whose results the
        constraints or the objective use; those that declare their domains by `asb.declare_domain()`, and the correlations
        of the library, wherever these use their inputs. One that AeroSandbox calls inside its own models, such as
        NeuralFoil inside `AeroBuildup`, has "via": the first constraint (or the objective) that its input feeds, and that
        line.

        Returns
        -------
        dict
            A dictionary that prints as a readable table, i.e., `print(sol.validity_report())`. For use in scripts, it
            contains:

            * "wrong": A list of what models know to be wrong with their results here, one sentence each, first in the
              text: such as `AeroBuildup`'s wake, where its induced drag is below zero. After a solve that converged, the
              `Opti` warns of these too.

            * "domains": A list with one dictionary for each input of a model and line of code, the worst first, with
              the keys "model", "input", "value" (that of its worst element), "element" (its index, if the input is
              an array), "lower" and "upper" (the range), "distance", "source", "location" and "via". "distance" is how far
              the value lies outside of the range, in units of the range's width: positive outside, and inside, minus
              the distance to the nearer end. So all are ranked, with no cut-off: those inside but near an end come
              right after those outside.

            * "neuralfoil": A list with one dictionary for each line of code that ran NeuralFoil, the lowest confidence
              first, with the keys "confidence" (the lowest of its analyses), "airfoil", "alpha_deg", "Re" and "mach"
              (those of that analysis, as you gave them), "location", "via" and "asked_for". Those of the states as
              flown come first; "asked_for" says what else an analysis asks NeuralFoil for, where it is not None, such
              as the lift slope that `AeroBuildup` takes from +-5 deg, or the maximum lift of `Cl_max_airfoil()`: the
              text shows these apart, and only where they are less sure than every state flown. The report finds NeuralFoil's steps in
              the graph of the problem.

        Examples
        --------
        >>> from aerosandbox.library.mass_structural import mass_wing_spar
        >>> opti = asb.Opti()
        >>> span = opti.variable(init_guess=30, lower=1)
        >>> mass = mass_wing_spar(span=span, mass_supported=100)
        >>> opti.minimize(mass - 10 * span)  # A longer span is worth more here than the spar's mass
        >>> opti.subject_to(span <= 150)
        >>> sol = opti.solve(verbose=False)
        >>> print(sol.validity_report())  # The span is 150 m: 26% of the range's width above its 3 to 120 m
        """
        from aerosandbox.modeling.validity import _validity_report

        return _validity_report(self)

    @_kept
    def requirements(self, *, feasibility_tolerance: float | None = None) -> RequirementsReport:
        """
        Report each requirement of `Opti.require()`, met or missed, where it holds least, and its multiplier, and then
        every binding inequality and every bound of a variable that is hit, with its multiplier.

        This runs the function of each requirement at its points `check_over` with the numbers of this point, the
        values of its variables and parameters in the function's closure, defaults and globals (`sol()` of each, as
        `OptiSol.value()` gives them), so nothing joins the problem, and a `Trim` there trims with numbers. If the
        function fails, it runs at each point alone, and the points where it fails are missed, with the reason. It
        works at any point, such as a failed solve's or `opti.initial()`. Where the point satisfies the problem's equations, it also
        checks that each function, run with numbers at `at`, gives the solve's values there. If not, and the solve's
        values are built on choices that the model held from the initial guess and that differ here, it runs the
        function at `at` again with the solve's choices: if that gives the solve's values, the report checks with the
        choices made here, and its "reason" names those choices and says to solve again from this point; if it can't
        run with them for sure (a choice it can't match), "known" and "met" are False ("NOT KNOWN"), with the reason.
        So are they where the function fails with these numbers at points of `at`, where the solve holds it: the check
        can't compare there, and the reason says where and why.
        Else it raises an error, since the function reads something that changed. Elsewhere, the problem's
        own analyses there (such as its `Trim`s) haven't converged, so the report only notes it. After a solve that
        converges, this check has run already (see `Opti.require()`): the report shows that check, and runs nothing
        again. A requirement without `check_over` is checked at `at` from the solution itself, or with numbers where
        such a choice differs here. The last report is kept with this point: asking again with the same arguments gives it at no cost.
        Experimental: its names, arguments and results may change in any 5.x release.

        Parameters
        ----------
        feasibility_tolerance : float | None
            [Optional] How far a point may be outside a limit and still count as met: the violation divided by the
            constraint's `scale`, as for `solve(feasibility_tolerance=...)`. By default, the
            solver's own (IPOPT's `constr_viol_tol`, 1e-4 unless the solve's `options` changed it).

        Returns
        -------
        RequirementsReport
            A table that prints readably, with a row for each requirement and each binding constraint or bound; equalities other than requirements are not listed, since all of them
            bind. A constraint is binding where its multiplier, relative to the objective, is larger than its distance
            to the limit, both relative to the size of the limit, as in `sensitivity_report()`. Its columns, as
            `report.rows`, `report["margin"]` or `report.to_pandas()`: see `RequirementsReport`.
        """
        tolerance = float(self._feasibility_tolerance if feasibility_tolerance is None else feasibility_tolerance)
        problem = self._problem
        limit_sensitivities = self._limit_sensitivities(problem)
        sensitivity_of: dict[str, tuple[float, list]] = {}  # Of each requirement: (sensitivity, steps)
        for c, p in zip(problem.constraints, limit_sensitivities):
            if c.name is not None and not _onp.isnan(p["sensitivity_per_step"]):
                gain, steps = sensitivity_of.get(c.name, (0.0, []))
                sensitivity_of[c.name] = gain + p["sensitivity_per_step"], [*steps, p["step"]]

        rows = self._requirement_rows(tolerance, sensitivity_of)

        ### The binding inequalities and bounds, other than the requirements
        required = {r.name for r in self._requirements}
        objective = float(self._get_numbers(problem.f))
        g, lbg, ubg = self._get_constraints()
        g_written, lbg_written, ubg_written = self._get_constraints_as_written()
        with _onp.errstate(invalid="ignore"):
            written = _onp.fmin(g_written - lbg_written, ubg_written - g_written)
        limits = self.opti._get_constraint_limits(problem, self)
        end = 0
        for c, p in zip(problem.constraints, limit_sensitivities):
            start, end = end, end + c.g.size
            elements = slice(start, end)
            with _onp.errstate(invalid="ignore"):
                slack = _onp.fmin(g[elements] - lbg[elements], ubg[elements] - g[elements])
                is_binding = (lbg[elements] < ubg[elements]) & _is_tight(
                    _onp.abs(_onp.ravel(self._values[c.dual.node])), slack, limits[elements], objective
                )
            if c.name in required or not _onp.any(is_binding):
                continue
            margin = written[elements]
            worst = int(_onp.argmin(_onp.where(_onp.isnan(margin), -_onp.inf, margin)))
            multiplier = self._get_numbers(c.user_dual)
            if c.log_bound is not None:  # Per unit of the variable, not of its logarithm
                multiplier = multiplier / self._get_numbers(c.log_bound)
            description, location = self.opti._describe_constraint(c)
            rows.append(
                {
                    "name": description,
                    "kind": "bound" if c.role in ("lower bound", "upper bound") else "constraint",
                    "met": bool(_onp.all(slack >= -tolerance)),
                    "known": True,
                    "margin": float(margin[worst]),
                    "worst_point": None,
                    "worst_index": _get_index(worst, c.g.shape) if c.g.shape else None,
                    "multiplier": float(multiplier) if np.ndim(multiplier) == 0 else multiplier,
                    "reason": None,
                    "location": location,
                    **_sensitivity_columns(p["sensitivity_per_step"], [p["step"]]),
                    "source": c.source,
                    "why": c.why,
                }
            )
        return RequirementsReport(rows, tolerance, abs(objective))

    def _requirement_rows(
        self, tolerance: float, sensitivity_of: dict[str, tuple[float, list]] | None = None
    ) -> list[dict[str, Any]]:
        """
        The rows of `requirements()` for the requirements, with the sensitivity of each (by its name) from
        `sensitivity_of`. Their quantities at `check_over`, which take analyses with numbers, are kept, so that the
        check after a solve costs nothing more when the report is asked for.
        """
        rows: list[dict[str, Any]] = []
        for i, r in enumerate(self._requirements):
            lower, upper, equal, scale, dual = self._get_numbers([*r.bounds, r.scale, r.dual])
            reason = None
            known = True
            if r.check_over is None and (r.at is None or not self._other_choices()):  # Where the solve enforces it
                points, quantity = self._get_numbers([r.at, r.quantity])
            else:  # At `check_over`, or at `at` with the choices made here
                points = self._get_numbers(r.at if r.check_over is None else r.check_over)
                if i not in self._checked:
                    try:
                        self._checked[i] = self._run_with_numbers(r, points)
                    except Exception as error:
                        setattr(error, "_requirement", r)  # For the warning after a solve
                        raise
                quantity, reason, known = self._checked[i]
            with _onp.errstate(invalid="ignore"):
                margin = _onp.asarray(_get_margin(_onp.asarray(quantity, dtype=float), lower, upper, equal))
                shape = margin.shape
                try:
                    scaled = _onp.ravel(margin / _onp.broadcast_to(1.0 if scale is None else scale, shape))
                except ValueError:
                    raise ValueError(
                        f"Requirement {r.name!r}: its `scale`, of the shape {_onp.shape(scale)}, doesn't broadcast to "
                        f"its quantity at the points checked, of the shape {shape}."
                    ) from None
            scaled[_onp.isnan(scaled)] = -_onp.inf  # A NaN is the worst
            judged = _onp.broadcast_to(known, shape).ravel()  # Where the check can tell
            if _onp.any(judged) and not _onp.all(judged):  # Missed where it can tell, or else not known
                scaled[~judged] = _onp.inf
                known = bool(scaled[_onp.argmin(scaled)] < -tolerance)
            known = bool(_onp.all(known))
            worst = int(_onp.argmin(scaled))
            index = _onp.unravel_index(worst, shape)
            # The inputs that have one value per point, by the shape of the margin. Others, such as the coordinates of
            # an airplane among the points, are not inputs of a point.
            point = {}
            for name, value in point_inputs(points, r.argument).items():
                try:
                    if _onp.size(value) > 1 and _onp.broadcast_shapes(_onp.shape(value), shape) == shape:
                        point[name] = float(_onp.broadcast_to(value, shape)[index])
                except (ValueError, TypeError):
                    pass
            rows.append(
                {
                    "name": r.name,
                    "kind": "requirement",
                    "met": known and bool(scaled[worst] >= -tolerance),  # Never met where it can't be told
                    "known": known,
                    "margin": float(margin.flat[worst]),
                    "worst_point": point or None,
                    "worst_index": _get_index(worst, shape) if shape else None,
                    "multiplier": (_onp.abs(dual) if all(x is not None for x in (dual, lower, upper)) else dual),
                    "reason": reason,
                    "location": _describe_declaration(r.declaration)[1],
                    **_sensitivity_columns(*(sensitivity_of or {}).get(r.name, (_onp.nan, []))),
                    "source": r.source,
                    "why": r.why,
                }
            )

        return rows

    def _other_choices(self, requirement: _Requirement | None = None) -> list[str]:
        """
        The choices that the model holds from the initial guess, and that would be made otherwise at this point, by what
        they choose; with `requirement`, those that its quantity at `at` is built on (that depends on their arrays).
        """
        opti = self.opti
        if self._changed_choices is None:  # (A solve's are kept by `_check_held()`)
            held = [item for item in opti._held.items() if item[1][2] is not _CHECK]
            self._changed_choices = opti._changed_held(held, self)[0] if held else []
        if requirement is None or not self._changed_choices:
            return self._changed_choices
        steps = set(_unsolved.in_order([requirement.quantity], origins=True))
        held = [
            item
            for item in opti._held.items()
            if item[1][2] is not _CHECK
            and item[0][0] in self._changed_choices
            and any(n in steps for n in _unsolved.nodes_of(list(item[1][1])))
        ]
        return opti._changed_held(held, self)[0] if held else []

    def _run_with_held_choices(
        self, f: Callable, point: "OptiSol", requirement: _Requirement
    ) -> tuple[_onp.ndarray | None, bool]:
        """
        A requirement's function `f` (rebound to `point`'s numbers) at its `at`, with the choices that the solve held in
        place of those that the numbers make (`np._dispatch.replaying()`): each `hold()` takes the held choice of the
        same kind whose arrays, at this point, have the same shapes and the nearest values, as the trim's iterations do
        near the solution. Among them are the choices that `hold()` made by numbers in `require()`'s own run, with their
        values there, so that a constant keeps its own. Also whether each choice was found for sure: else (none of its
        shapes, or two nearest that choose otherwise, or a run that fails) its values, or None, prove nothing.
        """
        held = []  # (what it chooses, the values of its arrays here, the choice)
        for (message, *_), (_, args, choice, *_) in self.opti._held.items():
            if choice is _CHECK:
                continue
            try:
                held.append((message, [_onp.asarray(v, dtype=float) for v in point(list(args))], choice))
            except (_unsolved.NoValueYet, RuntimeError, NotImplementedError, TypeError, ValueError):
                continue  # Of an analysis that the problem does not contain
        kinds = {message for message, _, _ in held}
        for message, values, choice in requirement.chosen:  # Decided by numbers in `require()`, not held
            try:
                held.append((message, [_onp.asarray(v, dtype=float) for v in values], choice))
            except (TypeError, ValueError):
                continue
        sure = True

        def replay(message: str, values: list) -> Any:
            nonlocal sure
            if message not in kinds:  # Not held in the solve: made by the numbers there, too
                return _dispatch.NOT_HELD
            try:
                values = [_onp.asarray(v, dtype=float) for v in values]
            except (TypeError, ValueError):
                sure = False
                return _dispatch.NOT_HELD
            found: list = []  # (distance, choice)
            for kind, arrays, choice in held:
                if kind == message and [a.shape for a in arrays] == [v.shape for v in values]:
                    with _onp.errstate(invalid="ignore"):
                        distance = max((float(_onp.nanmax(_onp.abs(v - a) / (1 + _onp.abs(a)), initial=0)) for a, v in
                                        zip(arrays, values)), default=0.0)  # fmt: skip
                    found.append((distance, choice))
            if not found:
                sure = False
                return _dispatch.NOT_HELD
            nearest = min(d for d, _ in found)
            choices = [c for d, c in found if d <= nearest]
            if any(not _are_equal(choices[0], c) for c in choices[1:]):
                sure = False  # Two as near, which choose otherwise
            return choices[0]

        try:
            with _dispatch.replaying(replay):
                return _onp.asarray(point(f(point(requirement.at))), dtype=float), sure
        except (_AddsToProblem, _unsolved.NoValueYet):
            raise
        except Exception:
            return None, False

    def _run_with_numbers(self, requirement: _Requirement, points: Any) -> tuple[Any, str | None, bool | _onp.ndarray]:
        """
        Return a requirement's quantity at some points, and why it is missing where it is (NaN there): its function run
        with the numbers of this point. If it fails, it runs at each point alone, so that the points where it fails,
        such as those without a trim, are missed, with the first reason, and the others are checked. Also
        where the check can tell whether it is met: everywhere, nowhere, or, where `f` fails at `at` with the numbers, at
        the points where it gives values.
        """
        if requirement.check_over is None and not self._other_choices(requirement):
            return self._get_numbers(requirement.quantity), None, True  # Its values are not built on them
        point = OptiSol(self.opti, _values=self._values)  # Numbers, also if this point has derivatives
        f = _rebind(requirement.f, point)
        opti = self.opti
        opti._adding_refused_by = requirement.name
        try:
            # It must give the solve's own values where the solve enforces it: otherwise it reads something that
            # changed since `require()`, in place or through a module, and its margins would be wrong. That holds only
            # where the problem's equations do, such as those of its own `Trim`s, also where inequalities don't, as at a
            # design that `analyze()` holds: not at a failed solve's point.
            note, known = None, True  # Known: whether the check can tell if it is met
            failed_points: list[dict[str, _onp.ndarray]] = []  # The inputs of the points of `at` where `f` fails

            def known_where(values: Any) -> bool | _onp.ndarray:
                """
                Where the check can tell: where `f` fails at points of `at`, all but these points (where a point of
                `check_over` fails that is none of them, it is missed, as where `at` fails nowhere), and none where `f`
                gives no value at all.
                """
                if failed is None or not known:
                    return known
                values = _onp.asarray(values, dtype=float)
                if _onp.all(_onp.isnan(values)):
                    return False
                each = inputs_of_each(points, requirement.argument)
                if values.ndim == 0 or len(each) < 2 or values.shape[-1] != len(each):
                    return ~_onp.isnan(values)
                there = _onp.array([is_among_points(inputs, failed_points) for inputs in each])
                return ~(_onp.isnan(values) & there)

            def join_notes(*notes: str | None) -> str | None:
                if failed is not None:  # First: it is why "known" is False
                    notes = (
                        f"{_NOT_KNOWN}: at `at`, where the solve holds it, its function fails with the solution's numbers "
                        f"({failed}), so the check can't compare it with the solve there",
                        *notes,
                    )
                return "; ".join(filter(None, notes)) or None

            g, lower, upper = self._get_constraints()
            equal = lower == upper
            with _onp.errstate(invalid="ignore"):
                is_feasible = bool(_onp.all(_onp.abs(g[equal] - lower[equal]) <= self._feasibility_tolerance))  # Not NaN
            if requirement.at is not None and not is_feasible:
                note = "not cross-checked: the solve's values at `at` don't satisfy its equations, so the numbers can't be"
                note += " compared with them"

            def run_at(points: Any, whole: bool = True) -> tuple[Any, str | None]:
                """
                `f` at some points, and why it fails where it does: if it fails (or not `whole`), at each point alone (NaN
                where it fails).
                """
                n = points_count(points)
                if whole or n is None or n < 2:
                    try:
                        return point(f(points)), None
                    except (_AddsToProblem, _unsolved.NoValueYet):
                        raise
                    except Exception as error:
                        if n is None or n < 2:
                            return _onp.nan, f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"
                values: list = []
                reason = None
                for i in range(n):  # Each as a batch of one
                    try:
                        value = _onp.asarray(point(f(point_at(points, i, n))), dtype=float)
                        values.append(value.reshape(1) if value.ndim == 0 else value)
                    except (_AddsToProblem, _unsolved.NoValueYet):
                        raise
                    except Exception as error:
                        values.append(None)
                        if reason is None:
                            message = str(error).splitlines()[0] if str(error) else ""
                            reason = f"at point {i}: {type(error).__name__}: {message}"
                shape = next((_onp.shape(v) for v in values if v is not None), (1,))
                values = [_onp.full(shape, _onp.nan) if v is None else v for v in values]
                return _onp.concatenate(values, axis=-1), reason  # The points' axis is the last, as they broadcast

            at, over = requirement.at, requirement.check_over
            is_all = over is None or at is over or (
                isinstance(at, _onp.ndarray) and isinstance(over, _onp.ndarray) and _onp.array_equal(at, over)
            )  # Held at every point checked (`at=check_over`): nothing to run again
            together = None  # Its values at `at` and at `check_over`, from one run at both, where they join
            whole = True  # Whether `check_over` runs at once first: not where the run at both failed

            failed = None  # Why it fails at points of `at`, where the solve holds it
            if at is not None and is_feasible:
                solved = _onp.asarray(point(requirement.quantity), dtype=float)
                joined = None if is_all else join_points(point(at), points)
                if joined is not None and solved.ndim:
                    try:
                        both = _onp.asarray(point(f(joined)), dtype=float)
                    except (_AddsToProblem, _unsolved.NoValueYet):
                        raise
                    except Exception:  # Then at each apart, whose errors say where
                        both, whole = None, False
                    n, m = points_count(point(at)), points_count(points)
                    if both is not None and n and m and solved.shape[-1] == n:
                        if both.shape == solved.shape[:-1] + (n + m,):
                            together = both[..., :n], both[..., n:]  # Its points' axis is the last, as they broadcast
                found, failed = (together[0], None) if together is not None else run_at(point(at))
                again = _onp.asarray(found, dtype=float)
                if failed is not None and again.shape != solved.shape:  # It failed at all of them
                    again = _onp.full(solved.shape, _onp.nan)
                if failed is not None:  # The points of `at` where it fails
                    failed_points = inputs_of_each(point(at), requirement.argument)
                    if again.ndim and again.shape[-1] == len(failed_points) > 1:
                        fails = _onp.any(_onp.reshape(_onp.isnan(again), (-1, len(failed_points))), axis=0)
                        failed_points = [inputs for inputs, fails_there in zip(failed_points, fails) if fails_there]
                size = _onp.fmax(1.0 if requirement.scale is None else _onp.abs(point(requirement.scale)), _onp.abs(solved))

                def agrees(values: _onp.ndarray) -> bool:  # With the solve's values at `at`
                    with _onp.errstate(invalid="ignore"):
                        differs = _onp.abs(values - solved) > self._feasibility_tolerance * size
                    return _onp.shape(values) == _onp.shape(solved) and not _onp.any(
                        differs | (_onp.isnan(values) != _onp.isnan(solved))
                    )

                compared = again
                if failed is not None:  # There, the check can't compare: it is not known, and the others are compared
                    compared = _onp.where(_onp.isnan(again) & ~_onp.isnan(solved), solved, again)
                if not agrees(compared):
                    # Built on choices made at the initial guess that differ here, or it reads something that changed: with
                    # the choices that the solve held, it gives the solve's values only in the first case
                    changed = self._other_choices(requirement)
                    held, sure = self._run_with_held_choices(f, point, requirement) if changed else (None, True)
                    if changed and not sure and (held is None or not agrees(held)):  # Nothing proven either way
                        known = False
                        note = (
                            f"{_NOT_KNOWN}: the solve held it with choices made at the initial guess, which differ here "
                            f"({'; '.join(changed)}), and at `at` it is {_numbers_text(solved)} in the solve and "
                            f"{_numbers_text(again)} here, but the check could not run it with the solve's choices, so it "
                            "can't tell these from something that its function reads and that changed since `require()`. "
                            "Solve again from this solution: build the problem again, with "
                            "`opti.set_initial(sol, initialize_duals=True)` as the first line after `opti = asb.Opti()`; "
                            "there, the check holds."
                        )
                    elif held is None or not agrees(held):
                        message = (
                            f"Requirement {requirement.name!r}: run with the solution's numbers, its function gives other "
                            f"values at `at` than the solve has there ({again} instead of {solved}), so it would check "
                            "another quantity. Either something that it reads changed since `require()`, such as an "
                            "object changed in place, or it reads state that the copy made there can't see, such as an "
                            "attribute of a module or a global of a method of another object. Give it what it needs "
                            "through its closure, its defaults (`lambda op, k=k: ...`) or its globals, and don't change "
                            "these afterwards."
                        )
                        if changed:
                            message += (
                                " Choices that the model held from the initial guess differ here, too ("
                                + "; ".join(changed)
                                + "), but with the choices of the solve it still gives "
                                + ("no values" if held is None else _numbers_text(held))
                                + ", so it reads something else."
                            )
                        raise ValueError(message)
                    else:
                        note = (
                            f"{_HELD_NOTE}: the solve held it with choices made at the initial guess, which differ here "
                            f"({'; '.join(changed)}), so at `at` it is {_numbers_text(solved)} in the solve and "
                            f"{_numbers_text(again)} here (with the solve's choices, it gives the solve's values). To hold "
                            "it with these choices, solve again from this solution: build the problem with the initial "
                            "guesses taken from it, and `opti.set_initial(sol, initialize_duals=True)`."
                        )
                if is_all:
                    return again, join_notes(note), known_where(again)
            values, reason = (together[1], None) if together is not None else run_at(points, whole)
            return values, join_notes(reason, note), known_where(values)
        finally:
            opti._adding_refused_by = None

    @_options_by_name()
    def sensitivity(
        self,
        parameter: Unsolved | Sequence[Unsolved],
        *,
        normalized: bool = False,
        of: Vectorizable | None = None,
    ) -> float | np.ndarray:
        """
        Return how much the optimum changes with a parameter: d(of) / d(parameter), by default of the objective.

        This is the total derivative: it accounts for the optimizer re-optimizing the design
        for the new parameter value. For the objective, it takes no additional solves, since it
        follows from the solution's dual variables (it is the gradient of the Lagrangian). For
        anything else (`of`), it takes one linear solve with the Jacobian of the equations that
        hold at the optimum (the KKT conditions), and still no solve of the problem.

        It is a local derivative. In particular, it cannot tell that a constraint that is
        loose now would become active a little further on. If you double a parameter, solve
        again. If constraints that are tight repeat each other, their dual variables, and so
        the split of the multiplier between them, are not unique; d(of) / d(parameter) is, as long
        as the equations at the optimum determine the design. If they don't, `of` raises a
        ValueError.

        Parameters
        ----------
        parameter : Unsolved | Sequence[Unsolved]
            A parameter, as returned by `Opti.parameter()`, or a frozen variable (see
            `Opti.variable()`). For a frozen variable, this says what it would be worth to
            un-freeze it. Or a list of parameters of the same shape, which count as one array
            with a first axis for the list.
        normalized : bool
            If True, returns the percent change of `of` per percent change of the
            parameter, d(of) / |of| / (d(parameter) / parameter). For a positive `of`, this is
            d(ln(of)) / d(ln(parameter)).
        of : Vectorizable | None
            What changes: any expression of the variables and parameters, such as a variable or
            an output of the model, or a list of them (as one array, as `np.stack()` makes it).
            By default, the objective, as you gave it to `Opti.minimize()` or `Opti.maximize()`.

        Returns
        -------
        float | np.ndarray
            The sensitivity, in units of `of` per unit of the parameter (or dimensionless, if
            `normalized`). Has the shape of `of` (none for the objective), and then that of the
            parameter. Positive if an increase of the parameter increases `of`; for the
            objective, both for `Opti.minimize()` and `Opti.maximize()`.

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
        >>> sol.sensitivity(x_min, of=x)  # 1, since the optimal x is x_min.
        """
        is_list = isinstance(parameter, (list, tuple))
        parameters: list[Unsolved] = list(cast(Sequence[Unsolved], parameter)) if is_list else [cast(Unsolved, parameter)]
        known = {p.symbol.node for p in self.opti._parameters}
        if not all(type(p) is Unsolved and p.node in known for p in parameters):
            raise ValueError(
                "`parameter` must be exactly what `Opti.parameter()` returned (or a variable that this problem "
                "froze, with the default `freeze_style`), and not a variable, a number, or an expression of it.\n"
                "For one element of a vector parameter `p`, use `sol.sensitivity(p)[i]`. For an expression, see "
                "`sol.sensitivity_to()`."
            )
        if len({p.shape for p in parameters}) > 1:
            raise ValueError("The parameters of a list must have the same shape.")
        shape = (len(parameters),) * is_list + parameters[0].shape
        values = _onp.reshape([self._values[p.node] for p in parameters], shape) if normalized else None
        if of is None:
            gradients = self._parameter_sensitivities
            sensitivity = _onp.reshape(
                [gradients.get(p.node, _onp.zeros(p.shape)) for p in parameters], shape
            )
            return self._as_sensitivity(sensitivity, None, values, normalized)
        of = as_array(of)
        sensitivity = self._total_derivatives(self._solved_problem, np.ravel(of), parameters)
        sensitivity = sensitivity.reshape(np.shape(of) + shape)
        size = self._get_numbers(of) if normalized else None
        return self._as_sensitivity(sensitivity, size, values, normalized)

    @overload
    def sensitivity_to(
        self, expression: Vectorizable, *, of: list[Any] | tuple[Any, ...], normalized: bool = False
    ) -> np.ndarray: ...
    @overload
    def sensitivity_to(
        self, expression: Vectorizable, *, of: ArrayLike | None = None, normalized: bool = False
    ) -> float | np.ndarray: ...
    def sensitivity_to(
        self,
        expression: Vectorizable,
        *,
        of: ArrayLike | None = None,
        normalized: bool = False,
    ) -> float | np.ndarray:
        """
        Return how much the optimum changes with an amount added to an expression of the model, such as any added drag:
        d(of) / d(added), by default of the objective. The model stays as it is.

        The amount is added where the expression was made, to the array that `expression` is, so that every step that
        uses this array, directly or through other steps, sees `expression + added`: all its uses in the objective, in the
        constraints and their limits, and in `of`. Arrays computed apart from it don't see it, even if they have the same
        value. So it matters which one you pick: for any added drag, pick the total drag that goes into the balance of
        forces, rather than one term of it, or a copy for a plot. Steps that use the array only through derivatives that
        were taken in CasADi before (`np.jacobian_columns()`, as for stability derivatives) don't see it either.

        Otherwise, this is as `OptiSol.sensitivity()`: a total derivative, with the design optimized again, and local.
        It takes no solve of the problem, and for the objective, it follows from the dual variables alone.

        Parameters
        ----------
        expression : Vectorizable
            An array of the model that the problem (or `of`) uses, such as a force, a mass or a power.
        of : ArrayLike | None
            What changes, as in `OptiSol.sensitivity()`; by default, the objective.
        normalized : bool
            If True, returns the percent change of `of` per percent added to the expression,
            d(of) / |of| / (d(added) / expression).

        Returns
        -------
        float | np.ndarray
            The sensitivity, in units of `of` per unit of the expression (or dimensionless, if
            `normalized`). Has the shape of `of` (none for the objective), and then that of
            the expression.

        Examples
        --------
        >>> opti = asb.Opti()
        >>> x = opti.variable(init_guess=1)
        >>> drag = 1 / x
        >>> opti.minimize(x + 4 * drag ** 2)  # At the optimum, x = 2 and drag = 0.5.
        >>> sol = opti.solve()
        >>> sol.sensitivity_to(drag)  # 8 * drag = 4: what any added drag costs.
        >>> sol.sensitivity_to(drag, of=x)  # 4 / 3: the optimal x grows with the added drag.
        """
        problem = self._solved_problem
        expression = as_array(expression)
        if not isinstance(expression, Unsolved):
            raise ValueError(
                "`expression` must be an array that the model computed from the variables or parameters, not a number."
            )
        added = _unsolved.make_fixed(_onp.zeros(expression.shape), "added")
        arrays = [problem.f, *[a for c in problem.constraints for a in (c.g, c.lower, c.upper)]]
        outputs = [] if of is None else [as_array(of)]
        new = _unsolved.with_added([*arrays, *outputs], expression.node, added)
        if all(
            type(a) is not Unsolved or a.node is b.node
            for a, b in zip([*arrays, *outputs], new)
        ):
            raise ValueError(
                "Neither the problem nor `of` uses `expression`, so adding to it changes nothing. Pick the array that "
                "the model computed and used, not one computed apart, or after the solve."
            )
        f, *sides = new[: len(arrays)]
        constraints = []
        for i, c in enumerate(problem.constraints):
            g, lower, upper = sides[3 * i : 3 * i + 3]
            upper = lower if c.upper is c.lower else upper  # (An equality)
            constraints.append(replace(c, g=g, lower=lower, upper=upper))
        changed = replace(problem, f=f, constraints=constraints)
        value = self._get_numbers(expression) if normalized else None
        if of is None:
            sensitivity = self._objective_derivatives(changed, [added])
            sensitivity = _onp.reshape(sensitivity, expression.shape)
            return self._as_sensitivity(sensitivity, None, value, normalized)
        [of] = new[len(arrays) :]
        sensitivity = self._total_derivatives(changed, np.ravel(of), [added])
        sensitivity = sensitivity.reshape(np.shape(of) + expression.shape)
        size = self._get_numbers(outputs[0]) if normalized else None
        return self._as_sensitivity(sensitivity, size, value, normalized)

    def _as_sensitivity(
        self, sensitivity: np.ndarray, of: Any, inputs: Any, normalized: bool
    ) -> float | np.ndarray:
        """
        Return a sensitivity of the value `of` (None for the objective) by inputs of these values, normalized if asked, as
        a number if it is one.
        """
        if normalized:
            if of is None and self._objective == 0:
                raise ValueError(
                    "The objective is zero at the optimum, so its relative change is undefined. Use "
                    "`normalized=False`."
                )
            if of is not None and _onp.any(_onp.asarray(of) == 0):
                raise ValueError(
                    "`of` is zero at the optimum, so its relative change is undefined. Use `normalized=False`."
                )
            size = abs(self._objective) if of is None else _onp.abs(of)
            size = _onp.reshape(size, _onp.shape(size) + (1,) * _onp.ndim(inputs))
            sensitivity = sensitivity * inputs / size
        return float(sensitivity) if _onp.ndim(sensitivity) == 0 else sensitivity

    @_kept
    def sensitivity_report(
        self, of: Sequence[Vectorizable] | dict[str, Vectorizable] | None = None
    ) -> _Report:
        """
        Summarize what drives the optimum: its sensitivity to every parameter, and its tight constraints.

        This takes no additional solves of the problem. See `OptiSol.sensitivity()` for how to read
        the sensitivities, and for their limits. With `of`, or with an objective of named terms, it
        takes one linear solve with the equations that hold at the optimum, as `sensitivity(of=...)`
        does.
        The last report is kept with the solution: asking again with the same `of` gives it at no cost.

        Parameters
        ----------
        of : Sequence[Vectorizable] | dict[str, Vectorizable] | None
            The results whose sensitivities to the parameters the report gives, one column for
            each, such as the objective and the takeoff weight: a list, or a dictionary of
            them by name. In a list, a variable or a parameter has its own name, and others
            their place, "of[1]". By default, only the objective. The tight constraints are
            always those of the objective. A name can't be that of a term of the objective.

        Returns
        -------
        dict
            A dictionary that prints as a readable table, i.e., `print(sol.sensitivity_report())`.
            For use in scripts, it contains:

            * "objective": The value of the objective.

            * "parameters": A list with one dictionary per parameter, the most important ones
              first, with the keys "parameter" (its name), "location" (where it was declared),
              "frozen" (whether it is a frozen variable), "value", "sensitivity", and
              "normalized" (see `OptiSol.sensitivity()`), of the objective. With `of`, also "of":
              a dictionary with one item for each result, by its name, each a dictionary with the
              keys "sensitivity" and "normalized" (NaN where the result is zero); the most
              important parameters are then those of the first result.

            * "of": The names of the results, with `of`.

            * "terms": The value of each term of the objective, by its name, if `minimize()` was
              given them (experimental).

            * "constraints": A list with one dictionary per constraint, as written in the
              code, the largest "sensitivity_per_step" first, with the keys "constraint",
              "location", "tight", "normalized", "sensitivity_per_step", "sensitivity_percent",
              "step", "kind", "source" and "why". "normalized" is how many percent of the
              objective it is worth to move the constraint's limit by 1% (as a magnitude, summed
              over the elements of a vector constraint, and over constraints from the same line
              of code). It is NaN if all these limits are zero, since 1% of them is then
              meaningless. "sensitivity_per_step" is what the objective improves by, in its
              units, if the limit is eased by "step" and the problem solved again (summed in the
              same way; never negative), and "sensitivity_percent" the same in percent of the
              objective. "step" is the constraint's `scale`, the size of a change that matters;
              without one, 1% of its limit; for a bound of zero, 1% of the variable's `scale`;
              else none, and "sensitivity_per_step" is NaN. It is in the units of the constraint
              as written (an array where it differs between elements). "kind" is
              "requirement", "constraint", "bound", or "model" for an equation that AeroSandbox
              adds itself, of `derivative_of()` or of a model such as a `Trim`, which the printed
              table leaves out. "source" and "why" are those of `subject_to()` (or None; where a
              loop gives several, each once, joined by "; ").

              With `of`, or an objective of named terms, a tight constraint with a step also has
              "changes": for each term of the objective and each result of `of`, by its name,
              its change if the limit is eased by "step" and the problem solved again, to first
              order. A term is as written, with its weight: for the quantity itself, give it in
              `of`. It is NaN where the equations that hold at the optimum don't determine it: a
              limit that repeats another one, or one at its limit with no multiplier. To see how
              far a sensitivity holds, solve again at a few values of the limit, such as with
              `opti.solve_sweep()` over a parameter.

              Experimental: "sensitivity_per_step", "sensitivity_percent", "step", "kind",
              "source", "why" and "changes" of a constraint may change in any 5.x release.
        """
        problem = self._solved_problem
        objective = self._objective

        ### Parameters
        frozen_variables = {
            variable.node
            for variables in self.opti.variables_categorized.values()
            for variable in variables
            if type(variable) is Unsolved
        }
        parameters: list[dict[str, Any]] = []
        for parameter in self.opti._parameters:
            symbol = parameter.symbol
            if symbol.node not in self._values:  # It was added after the solve.
                break
            description, location = _describe_declaration(parameter.declaration)
            parameters.append(
                {
                    "parameter": parameter.name or description,
                    "location": location,
                    "frozen": symbol.node in frozen_variables,
                    "value": self._get_numbers(symbol),
                    "sensitivity": self.sensitivity(symbol),
                    "normalized": (
                        self.sensitivity(symbol, normalized=True)
                        if objective != 0
                        else np.nan * self.sensitivity(symbol)
                    ),
                }
            )

        ### The constraints, what easing each changes in the terms of the objective and in other results, and the
        # sensitivities of these results to the parameters, one column for each: all from one solve
        constraints = self._limits(problem)
        term_arrays = dict(self._objective_terms or {})
        names: list[str] = []
        arrays: list[Any] = []
        if of is not None:

            def name(y, i: int) -> str:
                node = getattr(as_array(y), "node", None)
                for x in [*self.opti._variables, *self.opti._parameters]:
                    if node is not None and node in (x.symbol.node, getattr(x.array, "node", None)):
                        return x.name or _describe_declaration(x.declaration)[0]
                return f"of[{i}]"

            if isinstance(of, dict):
                outputs = of
            else:
                outputs = {name(y, i): y for i, y in enumerate(of)}
                if len(outputs) < len(of):
                    raise ValueError(
                        "Two results in `of` have the same name, so they would share a column. Give them names: "
                        '`of={"span": span, "span squared": span ** 2}`.'
                    )
            for result in outputs:
                if result in term_arrays:
                    raise ValueError(
                        f"A result in `of` has the name {result!r}, as a term of the objective does, so they would share a "
                        f'column. Give the result another name, such as `of={{"{result} itself": ...}}`.'
                    )
            names, arrays = list(outputs), [as_array(y) for y in outputs.values()]
        symbols = [p.symbol for p in self.opti._parameters[: len(parameters)]] if of is not None else []
        has_changes = any(e["tight"] and not np.isnan(e["sensitivity_per_step"]) for e in constraints)
        if of is not None or (term_arrays and has_changes):
            matrix = self._limit_changes(problem, constraints, {**term_arrays, **dict(zip(names, arrays))}, symbols, of is not None)
            matrix = matrix[len(term_arrays) :]  # Of the results of `of`
            values = self._get_numbers(arrays)
            row_ends = _onp.cumsum([np.size(y) for y in arrays])
            column_ends = _onp.cumsum([p.size for p in symbols])
            for entry, p, end in zip(parameters, symbols, column_ends):
                entry["of"] = {}
                for result, y, value, row_end in zip(names, arrays, values, row_ends):
                    part = matrix[row_end - np.size(y) : row_end, end - p.size : end]
                    part = part.reshape(np.shape(y) + p.shape)
                    size = _onp.reshape(_onp.abs(value), np.shape(y) + (1,) * p.ndim)
                    with _onp.errstate(divide="ignore", invalid="ignore"):
                        normalized = _onp.where(size == 0, _onp.nan, part * entry["value"] / size)
                    entry["of"][result] = {
                        key: float(x) if x.ndim == 0 else x
                        for key, x in (("sensitivity", part), ("normalized", normalized))
                    }
        no_changes = {id(e): e.pop("_no_changes", None) for e in constraints}  # Why, for the text
        for entry in constraints:
            for key in ("_rows", "_steps", "_named"):
                del entry[key]

        ### Put the most important ones first, and those whose importance is unknown (NaN) last.
        def importance(entry: dict) -> float:
            normalized = entry["of"][names[0]]["normalized"] if names and "of" in entry else entry["normalized"]
            total = abs(np.sum(normalized))
            return -1 if np.isnan(total) else total

        parameters.sort(key=importance, reverse=True)
        # Constraints by their sensitivities per step, all in units of the objective; those without one (NaN) last
        constraints.sort(key=lambda entry: -1 if np.isnan(entry["sensitivity_per_step"]) else entry["sensitivity_per_step"], reverse=True)

        ### Write the text.
        max_rows = 20

        def percentage(entry: dict) -> str:
            total = np.sum(entry["normalized"])
            return "-" if np.isnan(total) else f"{total:+.3f}"

        lines = [
            f"Objective: {objective:.6g} ({'maximized' if self._maximize else 'minimized'})"
        ]
        terms = self._terms()
        if terms:
            lines[0] += ", the sum of:"
            lines += _format_table(
                [(f"  {name}", f"{value:.4g}", f"{100 * value / objective:.3g}%" if objective else "") for name, value in terms.items()],
                "<>>",
            )  # fmt: skip

        if parameters and names:
            rows = [("Parameters:", *names, "value", "")]
            for entry in parameters[:max_rows]:
                is_scalar = np.size(entry["value"]) == 1
                rows.append(
                    (
                        f"  {entry['parameter']}" + (" (frozen)" if entry["frozen"] else ""),
                        *[f"{float(np.ravel(s)[0]):+.3g}" if np.size(s) == 1 else "" for s in (r["sensitivity"] for r in entry["of"].values())],
                        f"{np.ravel(entry['value'])[0]:.4g}" if is_scalar else f"[{np.size(entry['value'])} values]",
                        entry["location"],
                    )
                )  # fmt: skip
            lines += ["", *_format_table(rows, "<" + ">" * (len(names) + 1) + "<")]
            if len(parameters) > max_rows:
                lines.append(f"  ... and {len(parameters) - max_rows} more")
        elif parameters:
            rows = [("Parameters:", "% per %", "per unit", "value", "")]
            for entry in parameters[:max_rows]:
                is_scalar = np.size(entry["value"]) == 1
                value, sensitivity = (
                    np.ravel(entry[key])[0] for key in ("value", "sensitivity")
                )
                rows.append(
                    (
                        f"  {entry['parameter']}"
                        + (" (frozen)" if entry["frozen"] else ""),
                        percentage(entry),
                        f"{sensitivity:+.3g}" if is_scalar else "",
                        f"{value:.4g}"
                        if is_scalar
                        else f"[{np.size(entry['value'])} values]",
                        entry["location"],
                    )
                )
            lines += ["", *_format_table(rows, "<>>><")]
            if len(parameters) > max_rows:
                lines.append(f"  ... and {len(parameters) - max_rows} more")

        # The tight ones, but for the equations that AeroSandbox adds itself, which no user eases
        tight = [entry for entry in constraints if entry["tight"] and entry["kind"] != "model"]
        if tight:
            shown = tight[:max_rows]
            has_source = any(entry["source"] for entry in shown)
            rows = [("Tight constraints:", "sensitivity", "% of obj.", "step", *["source"] * has_source, "")]
            for entry in shown:
                step = entry["step"]
                rows.append(
                    (
                        f"  {entry['constraint']}",
                        *(("-", "-") if np.isnan(entry["sensitivity_per_step"]) else (f"{entry['sensitivity_per_step']:.3g}", f"{entry['sensitivity_percent']:.2g}%")),
                        ("-" if np.isnan(step) else f"{step:.3g}") if np.size(step) == 1 else f"[{np.size(step)} values]",
                        *[entry["source"] or ""] * has_source,
                        entry["location"],
                    )
                )  # fmt: skip
            lines += ["", *_format_table(rows, "<>>>" + "<" * has_source + "<")]
            if len(tight) > max_rows:
                lines.append(f"  ... and {len(tight) - max_rows} more")

            ### What easing each changes in the terms of the objective and the results of `of`, as many as fit
            with_changes = [e for e in shown if "changes" in e]
            columns = [c for c in with_changes[0]["changes"] if np.size(with_changes[0]["changes"][c]) == 1] if with_changes else []
            for fit in range(len(columns), 0, -1):
                rows = [("Easing each by a step changes:", *columns[:fit])]
                for e in with_changes:
                    numbers = [float(_onp.ravel(e["changes"][c])[0]) for c in columns[:fit]]
                    rows.append((f"  {e['constraint']}", *["-" if _onp.isnan(x) else f"{x:+.3g}" for x in numbers]))
                table = _format_table(rows, "<" + ">" * fit)
                if max(map(len, table)) < 100 or fit == 1:
                    lines += ["", *table]
                    if fit < len(columns):
                        lines.append(f"  ({len(columns) - fit} more results: see the report's \"changes\")")
                    break
            lines += [f'  {e["constraint"]}: "-", since {no_changes[id(e)]}.' for e in with_changes if no_changes[id(e)] and columns]
            reasons = [entry for entry in shown if entry["why"]]
            if reasons:
                lines += ["", "Why they are there:", *[f"  {entry['constraint']}: {entry['why']}" for entry in reasons]]

        users = [entry for entry in constraints if entry["kind"] != "model"]
        if users:
            lines += [
                "",
                f"Loose constraints: {len(users) - len(tight)} of {len(users)}",
            ]

        if parameters and names:
            lines += [
                "",
                "Each column: how much this result changes per unit of the parameter, if you change the",
                "parameter and optimize again. Valid for small changes only.",
            ]
        if parameters and not names:
            lines += [
                "",
                *textwrap.wrap(
                    '"% per %": how many percent the objective changes if you change the parameter by 1% and optimize '
                    "again. Valid for small changes only.",
                    91,
                ),
            ]
        if tight:
            lines += [
                "",
                *textwrap.wrap(
                    '"sensitivity": what the objective improves by, in its units and in % of it, if you ease the limit '
                    'by one "step" and optimize again. The step is in the constraint\'s units: its `scale`, else 1% of '
                    "the limit. Valid for small changes only: to see how far it holds, solve at a few values of the "
                    "limit.",
                    91,
                ),
            ]
            if any(np.isnan(entry["sensitivity_per_step"]) for entry in tight):
                lines.append('"-": no step, since the limit is zero: give the constraint a `scale`.')

        return _Report(
            "\n".join(lines),
            objective=objective,
            parameters=parameters,
            constraints=constraints,
            **({"of": names} if of is not None else {}),
            **({"terms": terms} if terms else {}),
        )

    @_kept
    def explain(
        self, variable: Vectorizable, states: Sequence[Vectorizable] | None = None
    ) -> _Explanation:
        """
        Say what sets a variable at this optimum: how hard the objective and each constraint push it up or down.

        At an optimum, the derivative of the objective by each variable, plus those of the constraints, each times its
        multiplier, is zero (the KKT conditions). This splits that sum into its terms, one for the objective and one for
        each constraint (or requirement, or bound) as written in the code, ranked by size. Each is a push: what this term
        alone would gain the objective per unit that the variable grows, in units of the objective per unit of the
        variable. A positive one pushes it up, a negative one down, and the variable is where they cancel. It takes no
        solve, and only exact derivatives.
        The last report is kept with the solution: asking again of the same variable gives it at no cost.

        At a point that is not a converged optimum (a failed solve's, which `opti.explain()` gives, or `opti.initial()`),
        the multipliers are fitted to this condition by bounded least squares instead of the solver's: equality
        constraints free, and inequalities within IPOPT's `acceptable_constr_viol_tol` (that of the solve's options, 1e-2
        by default, in units of their `scale`) of a limit with the sign that pushes away from it, the others zero. How
        well the condition then holds is "stationarity", and the sum of the pushes on each element shows what is left of
        it there.

        All other variables stay as they are, except the states: variables that equations of the problem determine, such
        as the angles of a `Trim`. These follow along their equations, so each push is a total derivative, as in
        `sensitivity()`, and the equations that determine states push nothing. The split depends on which variables
        follow: it answers "what sets this variable, with the others held". The states are the unknowns of analyses,
        which follow their own equations: those of AeroSandbox's analyses that solve equations of their own (each `Trim`,
        beam, blade-element and aeroelastic analysis, the motor's speed of `motor_propeller_battery_performance()`, and
        each `NonlinearLiftingLine` that adds its equations: not with `run(solve=False)`), those that an
        `asb.ImplicitAnalysis` of your own declares, and variables declared with `equal_to=`; the design variables that
        an analysis declares for you, such as a beam's diameter, are none. Besides, those that you add (`states`)
        follow all other equality constraints that involve them. So `explain()` of a variable declared with
        `equal_to=` raises an error, as of any state, and it follows its equation in `explain()` of the others.

        Experimental: its names, arguments and results may change in any 5.x release.

        Parameters
        ----------
        variable : Vectorizable
            A variable, as `opti.variable()` returned it, or elements of one, such as `chord[-1]`.
        states : Sequence[Vectorizable] | None
            Your own states: variables (or elements of them) that follow along, such as a beam's displacements, besides
            those of AeroSandbox's analyses. The equality constraints that involve them (other than those of the
            analyses) are the equations that they follow, so there must be as many elements of these as of the states,
            and they must determine them.

        Returns
        -------
        dict
            A dictionary that prints as a readable table, i.e., `print(sol.explain(x))`, and has `to_pandas()`. For use in
            scripts, it contains:

            * "variable": its name. "elements": the label of each element. "values": their values at the optimum.

            * "terms": a list with one dictionary per term, the largest first, with the keys "term" ("objective", or the
              constraint as in `sensitivity_report()`: its name or its code, merged over the constraints of one line),
              "kind" ("objective", "requirement", "constraint" or "bound"), "push" (an array, one for each element),
              "unique" and "location". "unique" is False where tight constraints repeat each other (their derivatives,
              with the states following, are linearly dependent): then their multipliers, and so the split between
              them, are not unique. Only their sum is. The equations that determine the states are not listed.
              Telling this is cheap where the tight constraints fall into small independent groups, as usual, but it
              takes a dense decomposition of a group that repeats itself: about 40 s for one of 4,000 rows.

            * "residual": the sum of all pushes, for each element: zero at an exact optimum. "states": how many elements
              follow along, by as many equations. "multipliers": "solver", or "fitted" at a point that is not a
              converged optimum; then "stationarity" is the size of the fit's residual relative to the objective's
              gradient (by the held variables, with the states following), else None.

        Examples
        --------
        >>> opti = asb.Opti()
        >>> width = opti.variable(init_guess=1)
        >>> height = opti.variable(init_guess=1)
        >>> opti.minimize(width + height)  # The perimeter
        >>> opti.subject_to(width * height >= 4, name="area")
        >>> sol = opti.solve(verbose=False)
        >>> report = sol.explain(width)  # The area pushes `width` up by 1 per unit, the objective down by 1
        >>> table = report.to_pandas()
        """
        from scipy import sparse
        from scipy.sparse import linalg

        problem = self._problem
        opti = self.opti
        symbols, constraints = problem.variables, problem.constraints
        engine = _get_engine()
        ends = _onp.cumsum([x.size for x in symbols], dtype=int)
        inputs = {v.symbol.node: v for v in opti._variables}

        def columns_of(y: Vectorizable, what: str) -> tuple[_onp.ndarray, _onp.ndarray]:
            """Return the column of the variables of each element of `y`, a selection of them, and its derivative by it."""
            y = as_array(y)
            if type(y) is Unsolved and _depends_on_variables(y):
                rows, columns, entries = engine.jacobian(np.ravel(y), symbols)
                entries = _onp.ravel(_onp.asarray(self._get_numbers(entries), dtype=float))
                rows, columns, entries = (i[entries != 0] for i in (rows, columns, entries))
                if _onp.array_equal(_onp.sort(rows), _onp.arange(y.size)) and _onp.unique(columns).size == y.size:
                    order = _onp.argsort(rows)
                    return columns[order], entries[order]
            raise ValueError(
                f"`{what}` must be variables of this problem, as `opti.variable()` returned them, or elements of them, "
                "such as `chord[-1]`: not numbers, parameters, frozen variables, or expressions of several elements."
            )

        def owner(column: int) -> tuple[_Input, int]:
            """Return the variable of a column, and the index of its element there."""
            i = int(_onp.searchsorted(ends, column, side="right"))
            return inputs[symbols[i].node], int(column - (ends[i] - symbols[i].size))

        ### The columns of the variable, and those of the states
        D, per_unit = columns_of(variable, "variable")
        analyses = [_onp.arange(end - x.size, end) for x, end in zip(symbols, ends) if inputs[x.node].is_state]
        own = [columns_of(s, "states")[0] for s in states or []]
        analyses, own = (_onp.unique(_onp.concatenate([_onp.zeros(0, dtype=int), *x])) for x in (analyses, own))
        own = _onp.setdiff1d(own, analyses)
        S = _onp.union1d(analyses, own)
        if _onp.isin(D, S).any():
            raise ValueError("`variable` is among the `states`: these follow along, so nothing can push them.")

        ### The derivatives, and the equations that the states follow
        def get_jacobian() -> tuple:  # Of the objective and the constraints, as entries: the same for each variable
            if problem is opti._problem_so_far:
                entry_rows, entry_columns, rows_at = opti._jacobian_at()
            else:
                rows = _flatten([problem.f, *(c.g for c in constraints)])
                entry_rows, entry_columns, rows_at = engine.jacobian_at(rows, symbols)
            return entry_rows, entry_columns, rows_at(self._values)[1]

        entry_rows, entry_columns, entries = self._at_this_point("jacobian", get_jacobian)
        m = sum(c.g.size for c in constraints)
        jacobian = sparse.csr_matrix((entries, (entry_rows, entry_columns)), shape=(m + 1, int(ends[-1])))
        objective, g = jacobian[:1], jacobian[1:]
        dual = _onp.concatenate([_onp.zeros(0), *(_onp.ravel(self._values[c.dual.node]) for c in constraints)])
        is_equality, of_states = (
            _onp.concatenate([_onp.zeros(0, dtype=bool), *(_onp.full(c.g.size, f(c)) for c in constraints)])
            for f in (lambda c: c.lower is c.upper, lambda c: c.of_states)
        )
        # The analyses' states follow their own equations, and the others all other equations that involve them
        E = _onp.flatnonzero(of_states | is_equality & (_onp.asarray(abs(g[:, own]).sum(axis=1)).ravel() > 0))
        if E.size != S.size:
            raise ValueError(
                f"The states have {_count(S.size, 'element')}, but {_count(E.size, 'equation')} (elements of equality "
                "constraints) involve them, so these can't be the equations that they follow. Pass `states` that as "
                f"many equations determine. Your states: {', '.join(self.opti._describe_variables(own)) or 'none'}."
            )
        factors = None
        if S.size:
            try:
                factors = linalg.splu(sparse.csc_matrix(g[E][:, S]))
            except RuntimeError:  # Singular
                raise ValueError(
                    "The equality constraints that involve the states don't determine them: their Jacobian by the states "
                    "is singular here. Pass other `states`."
                ) from None

        def total(rows: Any, columns: _onp.ndarray) -> _onp.ndarray:
            """Return the derivatives of rows of the Jacobian by some columns that are held, with the states following."""
            result = rows[:, columns].toarray()
            if factors is None or not rows.shape[0]:
                return result
            if rows.shape[0] <= columns.size:  # (The rows) @ (the equations' Jacobian by the states)^-1, first
                weights = factors.solve(rows[:, S].toarray().T, trans="T")
                return result - weights.T @ g[E][:, columns].toarray()
            return result - rows[:, S] @ factors.solve(g[E][:, columns].toarray())

        ### The multipliers: the solver's at an optimum. Elsewhere, such as after a failed solve, or at `opti.initial()`, they
        # are fitted to stationarity (with the states following) by least squares: equalities free, and inequalities
        # within the solver's own acceptable violation of a limit (IPOPT's `acceptable_constr_viol_tol`, as the solve
        # had it) of the sign that pushes away from it, the others zero.
        g_values, lower, upper = self._get_constraints()
        f_value = float(self._get_numbers(problem.f))  # As minimized
        stats = self._stats
        is_optimum = stats is not None and bool(stats["success"])
        stationarity = None
        if not is_optimum:
            from scipy import optimize

            options = cast(dict, (opti._engine_settings or {}).get("options") or {})
            near = float(options.get("ipopt.acceptable_constr_viol_tol", 1e-2))
            with _onp.errstate(invalid="ignore"):
                at_lower, at_upper = (g_values - lower <= near) & ~is_equality, (upper - g_values <= near) & ~is_equality
            fitted = _onp.setdiff1d(_onp.flatnonzero(is_equality | at_lower | at_upper), E)
            held = _onp.setdiff1d(_onp.arange(int(ends[-1])), S)
            gradients = total(g[fitted], held).T
            target = -total(objective, held).ravel()
            free = is_equality[fitted] | (at_lower & at_upper)[fitted]
            bounds = (
                _onp.where(free | ~at_upper[fitted], -_onp.inf, 0),
                _onp.where(free | ~at_lower[fitted], _onp.inf, 0),
            )
            dual = _onp.zeros(m)
            if fitted.size:
                dual[fitted] = optimize.lsq_linear(gradients, target, bounds=bounds, method="bvls").x
            norm = float(_onp.linalg.norm(target))
            stationarity = float(_onp.linalg.norm(gradients @ dual[fitted] - target)) / (norm or 1.0)

        ### The pushes, per unit of each element of the variable
        pushes = -total(sparse.vstack([objective, g]).tocsr(), D) / per_unit
        pushes[1:] *= dual[:, None]
        residual = pushes.sum(axis=0)
        pushes[1 + E] = 0  # (They are, but for the rounding.)

        ### Where the multipliers are not unique: tight constraints whose derivatives, with the states following, are
        # linearly dependent. A multiplier is unique iff no null vector of the transposed Jacobian of the tight rows (by
        # the held variables, with the states following) involves it. These rows are dependent exactly where they are
        # together with the states' equations, by all variables, since the states' own rows are independent; so this
        # finds the rows involved in a null vector of those rows, by `_dependent_rows()`.
        with _onp.errstate(invalid="ignore"):
            slack = _onp.fmin(g_values - lower, upper - g_values)
            tight = is_equality | _is_tight(_onp.abs(dual), slack, opti._get_constraint_limits(problem, self), f_value)
        tight[E] = False
        tight = _onp.flatnonzero(tight)
        dependent = _onp.zeros(m, dtype=bool)
        if tight.size:
            rows_of_g = _onp.concatenate([E, tight])
            dependent[rows_of_g[_dependent_rows(g[rows_of_g], E.size)]] = True

        ### Merge the constraints of one line of code, as `sensitivity_report()` does
        required = {r.name for r in self._requirements}
        parts = [("objective", pushes[0])]
        if self._objective_terms:  # Its own terms, whose pushes add up to its push
            rows, columns, entries = engine.jacobian(_flatten(list(self._objective_terms.values())), symbols)
            entries = _onp.ravel(_onp.asarray(self._get_numbers(entries), dtype=float))
            by_term = sparse.csr_matrix((entries, (rows, columns)), shape=(len(self._objective_terms), int(ends[-1])))
            by_term = (1 if self._maximize else -1) * total(by_term, D) / per_unit
            parts = [(f"objective: {name}", push) for name, push in zip(self._objective_terms, by_term)]
        terms: dict[tuple[str, str], dict[str, Any]] = {
            (name, ""): {"term": name, "kind": "objective", "push": push, "unique": True, "location": "", "source": None, "why": None}
            for name, push in parts
        }  # fmt: skip
        end = 0
        for c in constraints:
            start, end = end, end + c.g.size
            if _onp.isin(_onp.arange(start, end), E).all():
                continue
            description, location = opti._describe_constraint(c)
            kind = "requirement" if c.name in required else "bound" if c.role is not None else "constraint"
            entry = terms.setdefault(
                (description, location),
                {"term": description, "kind": kind, "push": 0.0, "unique": True, "location": location,
                 "source": None, "why": None},
            )  # fmt: skip
            _add_reasons(entry, c)
            entry["push"] = entry["push"] + pushes[1 + start : 1 + end].sum(axis=0)
            entry["unique"] = entry["unique"] and not dependent[start:end].any()
        ranked = sorted(terms.values(), key=lambda t: -_onp.max(_onp.abs(t["push"])))

        ### Write the text
        shape = np.shape(as_array(variable))
        values = _onp.reshape(self._get_numbers(as_array(variable)), shape)
        first = owner(int(D[0]))[0]
        name = _describe_variable(first)[0]
        if all(owner(int(column))[0] is first for column in D):
            labels = [f"{name}[{_get_index(owner(int(column))[1], first.symbol.shape)}]" for column in D]
            if first.symbol.size == 1:
                labels = [name]
        else:
            labels = [f"[{_get_index(i, shape)}]" for i in range(len(D))]
        for t in ranked:
            t["push"] = t["push"].reshape(shape)[()]
        largest = max((_onp.max(_onp.abs(t["push"])) for t in ranked), default=0.0) or 1.0
        shown = [t for t in ranked if _onp.max(_onp.abs(t["push"])) > 1e-6 * largest]
        max_rows, max_columns = 20, 8

        def numbers(x) -> list[str]:
            return [f"{v:+.3g}" if abs(v) > 1e-6 * largest else "0" for v in _onp.ravel(x)[:max_columns]]

        rows: list[tuple[str, ...]] = [("", *labels[:max_columns], ""), ("  value", *[f"{v:.4g}" for v in values.ravel()[:max_columns]], "")]
        for t in shown[:max_rows]:
            rows.append((f"  {t['term']}" + ("" if t["unique"] else " *"), *numbers(t["push"]), t["location"]))
        rows.append(("  sum (0 at an optimum)", *[f"{v:+.2g}" for v in residual[:max_columns]], ""))
        lines = [
            *textwrap.wrap(
                f"What sets {name} at this {'optimum' if is_optimum else 'point'}: the push of each term, in units of "
                "the objective per unit of the "
                f"variable (+: up, -: down). Objective: {-f_value if self._maximize else f_value:.6g} "
                f"({'maximized' if self._maximize else 'minimized'}). "
                + (f"Following along: {_count(S.size, 'element')} of states, by as many equations." if S.size else "No states."),
                91,
            ),
            *(
                []
                if stationarity is None
                else textwrap.wrap(
                    f"Not a converged optimum ({'no solve' if stats is None else stats['return_status']}): the "
                    f"multipliers' best fit leaves {stationarity:.2g} of the objective's gradient unexplained (0: "
                    "none, 1: all of it), so the pushes below are only as credible as that. The multipliers are fitted "
                    "to the optimality condition by least squares (by the held variables, the states following), "
                    f"and the point violates a constraint by up to {self.violation['scaled']:.2g} (in units of its "
                    "scale). The sum below is what is left of the condition for this variable; the pushes also move "
                    "with the point's distance from an optimum.",
                    91,
                )
            ),
            "",
            *_format_table(rows, "<" + ">" * min(len(labels), max_columns) + "<"),
        ]
        if len(shown) > max_rows:
            lines.append(f"  ... and {len(shown) - max_rows} more")
        if len(ranked) > len(shown):
            lines.append(f"  ({_count(len(ranked) - len(shown), 'term')} under 1e-6 of the largest not shown)")
        if len(labels) > max_columns:
            lines.append(f"  ({len(labels) - max_columns} more elements: see `to_pandas()`)")
        if not all(t["unique"] for t in shown):
            lines.append(
                "* These tight constraints repeat each other here, so the split between them is not unique: only their "
                "sum is."
            )
        reasons = [t for t in shown[:max_rows] if t["why"] or t["source"]]
        if reasons:  # Such as "span (rule): FAI class F3K"
            lines += ["", "Why they are there:"]
            for t in reasons:
                source = f" ({t['source']})" if t["source"] and t["why"] else ""
                lines.append(f"  {t['term']}{source}: {t['why'] or t['source']}")
        lines += [
            "",
            *textwrap.wrap(
                "A push is what the term alone would gain the objective per unit that the variable grows, with the "
                "other variables held and the states following: for a constraint, its multiplier times its derivative. "
                "At an optimum, they cancel.",
                91,
            ),
        ]
        return _Explanation(
            "\n".join(lines),
            variable=name,
            elements=labels,
            values=values[()],
            terms=ranked,
            residual=residual.reshape(shape)[()],
            states=int(S.size),
            multipliers="solver" if is_optimum else "fitted",
            stationarity=stationarity,
        )

    @_options_by_name()
    def infeasibilities(self, of: Any = None, *, tol: float = 1e-3) -> _Report:
        """
        How far each element of each constraint is inside its limits at this point, and which constraints it violates.

        Printed, this lists the constraints that the point violates by more than `tol`, one line each, the worst first:
        its name (or its code) and where it is, its worst element, and by how much, as `show_infeasibilities()` prints
        them. At a start, `opti.check()` prints the first five of these.

        Parameters
        ----------
        of : Any
            The constraints: by default, all of this problem's. Else a comparison, as `subject_to()` takes one, such as
            `lift >= weight`, or a list or a dictionary of them, whose keys name them; all are evaluated at once. A
            comparison that is a constraint of the problem is described as the problem has it, with its `scale`; one
            that is not needs none: so this also gives the margins of limits that the problem leaves out. Such a
            comparison is named by its key, or in a list or tuple by its place, as "of[1]".
        tol : float
            What the printout shows: the constraints violated by more than this, in their units as written.

        Returns
        -------
        _Report
            A dictionary that prints as described above, with "constraints", one dictionary for each constraint, in
            their order, and "tolerance" (`tol`). Each has "constraint" (its `name`, or its code, as in
            `sensitivity_report()`; `requirements()` calls it "name"), "location" (where it was declared), "element"
            (the index of its element that is least inside, in the units of its `scale`, or None for one number), and,
            each of the constraint's shape, in the units of the constraint as written (for a `lower` or `upper`, of
            the variable): "margin" (how far inside the limits: negative where violated; minus the distance for an
            equality), "violation" (how far outside: 0 where it holds), and "scaled" (the violation in units of the
            constraint's `scale`, as the solver sees it). NaN where the constraint is NaN. These words mean what they
            mean in `violation`, whose "value", "scaled" and "element" are the "violation", "scaled" and "element" of
            the constraint where "scaled" is largest, and in `requirements()`, whose "margin" of a constraint is the
            least one here, at its "worst_index".
        """
        rows, entries = self._infeasibility_rows(self._constraints_of(of), tol)
        text = "\n".join(entry["text"] for entry in entries) or f"No constraint is violated by more than {tol:g}."
        return _Report(text, constraints=rows, tolerance=tol)

    @_options_by_name()
    def show_infeasibilities(self, *, tol: float = 1e-3) -> None:
        """
        Print the constraints that this point violates, one line each, the worst first: its name (or its code) and
        where it is, its worst element, and by how much. At a start, `opti.check()` prints the first five of these.
        `infeasibilities()` gives these, and the margin of each element, as data.

        Parameters
        ----------
        tol : float
            The tolerance for violation. If the constraint is violated by less than this
            amount, it will not be printed.

        Returns
        -------
        None
            Prints to the console, in the units of the constraint as written (for a `lower`
            or `upper`, of the variable), without its `scale`; "worst" is in the solver's units, with it, as
            `sol.violation` has it.
        """
        for entry in self._infeasibilities(tol):
            print(entry["text"])

    def _constraints_of(self, of: Any) -> list[_Constraint]:
        """The constraints of `infeasibilities(of)`: the problem's own, where a comparison is one of them."""
        if of is None:
            return list(self._problem.constraints)
        items = list(of.items()) if isinstance(of, dict) else [(None, c) for c in (of if isinstance(of, (list, tuple)) else [of])]
        own = {c.comparison: c for c in self._problem.constraints if c.comparison is not None}
        declaration = None
        constraints = []
        for i, (name, comparison) in enumerate(items):
            if type(comparison) is not Unsolved or comparison.dtype != bool:
                raise TypeError(
                    "`infeasibilities()` takes comparisons, as `subject_to()` does, such as `lift >= weight`, or a list or "
                    f"a dictionary of them, not {comparison!r}."
                )
            constraint = own.get(comparison.node)
            if constraint is None:
                declaration = declaration or self.opti._get_declaration(_user_stacklevel())  # The line of the call
                constraint = _make_constraint(comparison, declaration)
                if isinstance(of, (list, tuple)):  # Named by its place, as the line alone can't tell them apart
                    constraint.name, constraint.list_index = "of", i
            if name is not None:
                constraint = replace(constraint, name=str(name), scope="", list_index=None)
            constraints.append(constraint)
        return constraints

    def _infeasibility_rows(self, constraints: list[_Constraint], tol: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """
        For `infeasibilities()`: a row for each constraint, and for each one violated by more than `tol` as written, the
        entry of its line, the worst first.
        """
        g, lbg, ubg = self._get_constraints_as_written(constraints)
        scaled_g, scaled_lbg, scaled_ubg = self._get_constraints(constraints)
        with _onp.errstate(invalid="ignore"):
            violation, scaled = _onp.fmax(lbg - g, g - ubg), _onp.fmax(scaled_lbg - scaled_g, scaled_g - scaled_ubg)
            margin = _onp.fmin(g - lbg, ubg - g)
        margin[_onp.isnan(g)] = _onp.nan
        rows, entries, end = [], [], 0
        for c in constraints:
            start, end = end, end + c.g.size
            description, location = self.opti._describe_constraint(c)
            least = start + int(_onp.argmax(_onp.where(_onp.isnan(scaled[start:end]), _onp.inf, scaled[start:end]))) if end > start else start
            rows.append(
                {
                    "constraint": description,
                    "location": location,
                    "element": _get_index(least - start, c.g.shape) if len(c.g.shape) and end > start else None,
                    "margin": _onp.reshape(margin[start:end], c.g.shape)[()],
                    "violation": _onp.reshape(_onp.maximum(violation[start:end], 0), c.g.shape)[()],
                    "scaled": _onp.reshape(_onp.maximum(scaled[start:end], 0), c.g.shape)[()],
                }
            )  # fmt: skip
            if not _onp.any(violation[start:end] > tol):
                continue
            worst = start + int(_onp.argmax(_onp.where(violation[start:end] > tol, scaled[start:end], -_onp.inf)))
            low, value, high = lbg[worst], g[worst], ubg[worst]
            if low == high:
                relation = f"{low:.6g} == {value:.6g}"
            else:
                relation = " < ".join([f"{low:.6g}"] * bool(_onp.isfinite(low)) + [f"{value:.6g}"] + [f"{high:.6g}"] * bool(_onp.isfinite(high)))  # fmt: skip
            text = f"{_describe_elements(description, location, [worst - start], c.g.shape)}: {relation} (violation: {violation[worst]:.4g}"
            if scaled[worst] != violation[worst]:
                text += f"; {scaled[worst]:.4g} in units of its scale"
            if reason := _reason(c.source, c.why):
                text += f"; {reason}"
            entries.append(
                {"constraint": description, "location": location, "violation": float(violation[worst]), "scaled": float(scaled[worst]), "text": text + ")", "of_states": c.of_states}
            )  # fmt: skip
        return rows, sorted(entries, key=lambda entry: -entry["scaled"])

    def _infeasibilities(self, tol: float) -> list[dict[str, Any]]:
        """For `show_infeasibilities()`: each constraint violated by more than `tol` as written, the worst first."""
        return self._infeasibility_rows(list(self._problem.constraints), tol)[1]


class _Debug(OptiSol):
    """What `Opti.debug` returns."""

    # As in CasADi, the second argument is a point, as in `opti.debug.value(x, opti.initial())`
    def value(self, x: Any, at: OptiSol | None = None, **kwargs) -> Any:
        """Return the value of `x` here, or at another point, such as `opti.initial()`."""
        return super().value(x, **kwargs) if at is None else at.value(x, **kwargs)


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
