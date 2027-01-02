"""
NumPy's functions, for the arrays of several libraries.

`numpy` is NumPy's own namespace, except that a call with arrays of PyTorch or JAX goes to that library, see `_torch.py` and
`_jax.py`. The unknowns of an optimization need no such step: NumPy itself hands its functions over to them, through its own
protocols, see `_unsolved.py`, and so it does for numbers that carry their derivatives, see `_dual.py`. NumPy only does not
look into lists, so the call passes by there, too.

So AeroSandbox writes each formula once, with the functions from here, and it does not know which library it works with.
"""

import contextlib
from aerosandbox._callers import _user_stacklevel
import contextvars
import functools
import importlib
import sys
import types
from collections.abc import Generator
from typing import Any, Callable, Literal

import numpy as _numpy

# What `library_of()` gives for the arrays of a library, inside AeroSandbox. The public promise is narrower and open: see
# there.
_Library = Literal["torch", "jax", "unsolved", "dual"]


class _Libraries(dict):
    """The library that each type of array is from. It looks at a type once, so this costs NumPy almost no time."""

    def __missing__(self, cls: type) -> _Library | None:
        packages = {base.__module__.partition(".")[0] for base in cls.__mro__}
        self[cls] = None
        if hasattr(cls, "shape"):
            if "torch" in packages:
                self[cls] = "torch"
            elif packages & {"jax", "jaxlib"}:
                self[cls] = "jax"
            elif "casadi" in packages:  # `Opti` turns these into its own arrays
                self[cls] = "unsolved"
        if self[cls] is None and not issubclass(cls, (list, tuple, dict)):  # Subclasses too, such as namedtuples
            _plain.add(cls)
        return self[cls]


_libraries = _Libraries()
# The types that hold no array of another library and are no container, such as NumPy's arrays and plain numbers: those
# that `_libraries` found to be of no library. (A library's own type is registered when it is defined, before any of its
# arrays exists, so it never gets here.)
_plain: set[type] = set()


def library_of(x) -> str | None:
    """
    Return "torch" or "jax" if `x` is, or contains, an array of that library, and "unsolved" for unknowns of an `Opti`.

    If there are both, this is "unsolved": the problem then also records what is done to the other arrays.

    For anything else, such as NumPy's arrays and plain numbers, this returns None.

    Other values may appear: today inside AeroSandbox's own derivatives by forward mode, as in
    `run_with_stability_derivatives()`, and for more libraries in a later 5.x release. Code that branches on this must take
    an unknown value for an array that the functions of `aerosandbox.numpy` handle, never for a plain number.
    """
    if type(x) in _plain:
        return None
    if type(x) is dict:
        x = x.values()
    elif not isinstance(x, (list, tuple)):
        return _libraries[type(x)]
    found = None
    for i in x:
        if type(i) in (list, tuple, dict):
            library = library_of(i)
        else:
            library = _libraries[type(i)]
        if library == "unsolved":
            return library
        found = found or library
    return found


_modules: dict[str | None, types.ModuleType] = {}


def _module(library: str | None) -> types.ModuleType:
    """Return what AeroSandbox knows about a library. The modules have the same functions, but `_unsolved` lacks a few."""
    # A plain dict, not `functools.cache`: `torch.compile` reads a dict, but it cannot trace `import_module()`. (Typed as
    # `library_of()` returns: callers pass what it gives for an array of a library, which is never None.)
    module = _modules.get(library)
    if module is None:
        module = _modules[library] = importlib.import_module(f"aerosandbox.numpy._{library}")
    return module


def untraced(function: Callable, *args, **kwargs):
    """
    `function(*args, **kwargs)`, which `torch.compile()` runs as it is, without tracing it or what it calls (see
    `_torch.eagerly()`): for a part that works on numbers alone, or that PyTorch can't trace.
    """
    torch_module = _modules.get("torch")  # Loaded where tensors are: before, nothing is compiled that holds them
    if torch_module is None:
        return function(*args, **kwargs)
    return torch_module.eagerly(function, *args, **kwargs)


# These take a list of arrays as their first argument
JOINS = {"stack", "concatenate", "concat", "vstack", "hstack", "dstack", "column_stack"}
# These only move elements (and add zeros, as `np.diag`)
MOVES = set(
    "getitem put reshape ravel transpose matrix_transpose moveaxis rollaxis swapaxes squeeze expand_dims unstack split "
    "array_split hsplit vsplit dsplit tile repeat resize roll flip flipud fliplr rot90 diag diagflat diagonal tril "
    "triu atleast_1d atleast_2d atleast_3d copy take take_along_axis delete insert sliding_window_view".split()
)


def with_list_first(name: str, args: tuple, kwargs: dict) -> tuple:
    """Return the positional arguments of a call, also with the list that NumPy lets users pass by its name."""
    if name in JOINS and not args:
        return (kwargs.pop("arrays" if "arrays" in kwargs else "tup"),)
    return args


def _dispatch(function, path: str):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        # NumPy's own arrays and numbers, also in a list (the first argument of `concatenate`), go to NumPy at once: the
        # same as `library_of()` gives for them, in the time of a few set lookups, since most calls are on small arrays.
        # Without keywords, the call is the one to NumPy's function itself, as fast as Python can pass it on.
        for x in args:
            if type(x) not in _plain:
                if type(x) is list or type(x) is tuple:
                    for item in x:
                        if type(item) not in _plain:
                            break
                    else:
                        continue
                break
        else:
            if not kwargs:
                return function(*args)
            for x in kwargs.values():
                if type(x) not in _plain:
                    break
            else:
                return function(*args, **kwargs)
        library = library_of(args) or (library_of(kwargs) if kwargs else None)
        if library is None:
            return function(*args, **kwargs)
        args = with_list_first(path, args, kwargs)
        return _module(library).call(path, *args, **kwargs)

    # Where `pickle` looks for it
    wrapper.__module__ = "aerosandbox.numpy" + (".linalg" if "." in path else "")
    if isinstance(function, _numpy.ufunc):  # Such as `np.maximum.accumulate()`
        for method in ("accumulate", "at", "outer", "reduce", "reduceat"):
            setattr(wrapper, method, getattr(function, method))
    return wrapper


# NumPy loads these submodules only when they are used, as they are slow to load (such as `numpy.ma` and `numpy.random`)
LAZY_NAMES = {name for name in _numpy.__all__ if name not in vars(_numpy)}


def _namespace(module: types.ModuleType, path: str = "") -> Any:
    result: Any = types.ModuleType(module.__name__, module.__doc__)
    result.__all__ = [name for name in module.__all__ if name not in LAZY_NAMES]
    for name in result.__all__:
        value = getattr(module, name)
        if callable(value) and not isinstance(value, type):
            value = _dispatch(value, path + name)
        setattr(result, name, value)

    def __getattr__(name: str):  # The submodules that NumPy loads when they are used
        if name in LAZY_NAMES:
            return getattr(module, name)
        raise AttributeError(f"module {module.__name__!r} has no attribute {name!r}")

    result.__getattr__ = __getattr__
    return result


def _put_item(x, new, i):
    x = _numpy.array(x, dtype=float)
    x[i] = new
    return x


put_item = _dispatch(_put_item, "put_item")  # `x[i] = new`, but in a copy
numpy = _namespace(_numpy)
numpy.linalg = _namespace(_numpy.linalg, "linalg.")


def invalidate(out, inputs: tuple) -> None:
    """
    Make sure that nobody uses `out`, where NumPy would store a result that has no place in one of its arrays.

    For `a += x`, with a NumPy array `a`, NumPy calls `np.add(a, x, out=a)`. Python then binds `a` to the result, but not
    other names of the same array. They would keep the old values without an error, so this makes them NaN.
    """
    if out is not inputs[0] or not isinstance(out, _numpy.ndarray):
        raise TypeError("`out` does not work with these arrays. Use the result.")
    if out.dtype.kind == "f":
        out.fill(_numpy.nan)


##### What NumPy has no function for


def is_number(x) -> bool:
    """
    Return whether `x` is a plain number or array of NumPy, or contains no others.

    Only then may a formula use the value of `x` to leave something out, as in "if this is zero, skip it". A tensor of
    PyTorch or an array of JAX has a value, too, but the result would lose its derivatives. An unknown of an `Opti` has
    none yet.
    """
    return library_of(x) is None


def _precision(*arrays):
    """The machine epsilon of the least precise floating-point array of these (of float64 for numbers)."""
    eps = float(_numpy.finfo(float).eps)
    for x in arrays:
        dtype = getattr(x, "dtype", None)
        if dtype is None:
            continue  # A number, or a variable of an `Opti`, which is float64
        if type(dtype).__module__ == "torch":  # (Not by the error of NumPy below, which `torch.compile()` can't trace)
            import torch

            if dtype.is_floating_point:
                eps = max(eps, float(torch.finfo(dtype).eps))
            continue
        try:
            eps = max(eps, float(_numpy.finfo(_numpy.dtype(dtype)).eps))
        except (TypeError, ValueError):  # Integers, which count as float64
            pass
    return eps


def is_symbolic(x) -> bool:
    """
    Return whether `x` is, or contains, an array without values yet, so that Python can't branch on it.

    This is so for the unknowns of an `Opti`, while JAX (`jit`, `grad`, `vmap`) or PyTorch (`vmap`) trace a function, and for
    tensors on a GPU while a CUDA graph is captured (`torch.cuda.graph()`).
    To leave something out because of its value, such as zero, ask for `is_number()` instead.
    """
    library = library_of(x)
    if library is None:
        return False
    if isinstance(x, (list, tuple)):
        return any(map(is_symbolic, x))
    if isinstance(x, dict):
        return any(map(is_symbolic, x.values()))
    return _module(library).is_symbolic(x)


def is_casadi_type(x, recursive: bool = True) -> bool:
    """Return whether `x` is, or contains, an unknown of an `Opti`. In new code, use `is_symbolic()`."""
    import warnings

    from aerosandbox._renamed import guide_once

    warnings.warn(
        "`np.is_casadi_type()` is now `np.is_symbolic()`. The old name works until version 6." + guide_once(),
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )
    return library_of(x) == "unsolved" and (
        recursive or _libraries[type(x)] is not None
    )


def get_value(x):
    """
    Return the value of an array as a NumPy array, without derivatives, for solvers and for decisions.

    For unknowns of an `Opti`, this is their value at the initial guess that they were made with, so it must not decide what
    a model contains (see `known_value()`). For arrays that JAX or PyTorch trace, it is NaN.
    """
    library = library_of(x)
    return x if library is None else _module(library).get_value(x)


def known_value(x):
    """
    Return the value of `x` as a NumPy array if it is certain, and None otherwise.

    For unknowns of an `Opti`, it is certain if the formula is the same for all their values, such as `x - x`. This is for
    decisions that cannot wait for the solution, such as whether two cross-sections of a wing are at the same place. So
    None means: use the formula that is right in any case, or raise an error.

    In a batch of `torch.vmap()` or `jax.vmap()`, it is certain if all cases have the same.
    """
    library = library_of(x)
    if library == "unsolved":
        return _module(library).known_value(x)
    if library is None or not is_symbolic(x):
        return get_value(x)
    cases = _get_cases(x)
    return None if cases is None or differ(cases) else cases[0]


def read_batch(x) -> _numpy.ndarray | None:
    """
    Return the values of `x` in all cases of a batch of `torch.vmap()` or `jax.vmap()`, along the first axis, also at the
    reference of `hold_at()`. None outside of a batch, and where no values are known.
    """
    library = library_of(x)
    if library not in ("torch", "jax") or not is_symbolic(x):
        return None
    return _module(library).read_cases(x)


def varies_in_batch(x) -> bool:
    """Return whether the cases of a batch of `torch.vmap()` or `jax.vmap()` have different values of `x`."""
    cases = read_batch(x)
    return cases is not None and differ(cases)


def hold(decide, *args, message: str, same=None, built_on_args: bool = False):
    """
    Return `decide(*values)`, with the values of the arrays `args`: a discrete choice that depends on them, such
    as which way a wing runs, made once and held while an optimizer moves them, so that what it chooses has no jump (Peter
    Sharpe's rule, 2026-12-27). For unknowns of an `Opti`, these are the values at its initial guess as it is now (where the
    solver would start), and the `Opti` warns before a solve if the initial guess or a parameter changed since, so that the
    choice where the solver starts is another one, and after a solve if the choice at the solution is another one. The same
    choice of the same arrays, made again (a model built again), replaces the one before. `message` says what
    is chosen, and `same(held, new, *values)` whether two choices agree (by default, if they are equal). Arrays that JAX
    traces, or that a CUDA graph is captured with, have no values: `decide()` then gets the arrays, and gives a formula,
    unless `hold_at()` gives a reference; within `decides_by_values()`, as in `AeroBuildup`, `hold()` raises a `ValueError`
    instead. In a batch of `vmap()` whose cases differ, `decide()` gets the arrays, too, but nothing raises. Where all cases
    have the same values, it gets those.

    With `built_on_args=True`, all that is built with the choice is computed from `args` too, as the factors of
    `get_modes()` from the coefficients that decide them. Then the solve warns of the choice only if its objective or a
    constraint depends on `args`: else the choice changes nothing that it solves. Where such a choice would be made
    otherwise at a solution, reading from that solution what depends on `args`, as by `sol(x)`, warns instead, once.
    A derivative, as of `np.gradient_of()`, depends on what it was taken of (`_unsolved.taken_of`); a choice made while one
    is taken is checked at the solve in any case.
    """
    library = library_of(args)
    is_unsolved = library == "unsolved"
    values = _module("unsolved").start_values(args) if is_unsolved else None
    if values is not None:  # Tensors in a problem stand for themselves: their values, as below
        values = [_module(i).value_to_hold(v) if (i := library_of(v)) in ("jax", "torch") else v for v in values]
    if values is None:
        libraries = map(library_of, args)
        values = [_module(i).value_to_hold(x) if i in ("jax", "torch") else get_value(x) for i, x in zip(libraries, args)]
    replay = _replay.get()
    if replay is not None and library not in ("jax", "torch"):  # The choice that a solve held, in a check with numbers
        decision = replay(message, values)
        if decision is not NOT_HELD:
            return decision
    choices = _reference.get()
    if choices is not None and library in ("jax", "torch"):  # (Of numbers, by their values, also where a cache skips them)
        return choices.make(decide, args, values, message)
    if any(_numpy.any(_numpy.isnan(v)) for v in values):
        name = _decides_by_values.get()
        if name is not None and library in ("jax", "torch") and _has_no_values(library, args):
            # Traced by `jax.jit()` without a reference, or the capture of a CUDA graph (a batch of `vmap()` has values)
            raise ValueError(
                f"{name} can't decide {message} here: the arrays have no values, as in `jax.jit()` or while a CUDA graph is "
                "captured. Decide it at one design and hold it, as an `Opti` does at its initial guess: "
                "`jax.jit(np.hold_at(f, *reference))`, or "
                "`torch.cuda.make_graphed_callables(np.hold_at(f, *reference), reference)`, with `reference` the arguments of "
                "`f` for that design."
            )
        return decide(*args)  # No values, or a bare symbol of CasADi: the formula
    decision = decide(*values)
    if is_unsolved:
        _module("unsolved").hold(decide, args, decision, message, same, built_on_args)
    elif (record := _record.get()) is not None and library not in ("jax", "torch"):
        record.append((message, values, decision))  # Decided by numbers, for a later `replaying()` of this run
    return decision


def check_at_solution(problem: Callable[..., str | dict | None], *args, along: Any = None) -> None:
    """
    Check a result where it has values: `problem(*values)`, with the values of the arrays `args`, says what is wrong with it
    (a warning's text), or None; or a dict of such texts by the kind of each finding. With numbers, tensors and arrays of
    JAX that have values, it warns at once, in one warning. For unknowns of an `Opti`, the `Opti` keeps it with its held
    choices (`hold()`), and checks it at each solution that converged, once for a sweep or multistart (one warning for
    each finding of each check, with the runs where it was found), and in `validity_report()`. So does the `Opti` of
    `along`, the other inputs of the result, if `args` are numbers and `along` holds its unknowns: then the check warned
    at once, and `validity_report()` lists what it found. Where JAX or PyTorch trace the arrays, and for tensors on a
    GPU, it does nothing. Nothing of it enters what a solver or a trace computes.
    """
    library = library_of(args)
    if library == "unsolved":
        _module(library).check(problem, args)
        return
    if is_symbolic(args) or (library == "torch" and _module(library)._compiling()):
        return
    if any(getattr(getattr(x, "device", None), "type", "cpu") != "cpu" for x in args):
        return  # (Tensors on a GPU: their values would make each run wait for it)
    found = problem(*[get_value(x) for x in args])
    message = " ".join(text for text in found.values() if text) if isinstance(found, dict) else found
    if message:
        import warnings

        from aerosandbox._callers import _user_stacklevel

        warnings.warn(message, stacklevel=_user_stacklevel())
        if library is None and library_of(along) == "unsolved":  # Of a problem: its `validity_report()` lists it
            _module("unsolved").check(problem, args, along)


_FORMULA = object()  # A choice that `hold()` made without values, as a formula


class _Choices:
    """The choices of `hold()` in a run of `hold_at()`: made at the reference, then the same ones in the trace."""

    def __init__(self, made: list[tuple[str, Any]] | None = None, *, by_message: bool = False) -> None:
        self.made = [] if made is None else made
        # For the later runs of a residual (see `_same_choices()`): the n-th choice of a message is the n-th of its first run
        # with that message, whatever came between. A message comes as often as in the first run, or not at all, where a
        # cache skips what made it, such as the direction of a wing: one left out between others is an error
        self.by_message = by_message
        self.places: dict[str, list[int]] = {}
        for i, (kind, _) in enumerate(self.made if by_message else ()):
            self.places.setdefault(kind, []).append(i)
        self.counts: dict[str, int] = {}
        self.recording = made is None  # At the reference, where arrays of JAX and PyTorch have values only for `hold()`
        self.next = 0
        # Each choice of this run, made or replayed, in its order: a root inside takes its part, for its own later runs
        self.taken: list[tuple[str, Any]] = []

    def make(self, decide: Callable, args: tuple, values: list, message: str) -> Any:
        if self.recording:
            has_values = not any(_numpy.any(_numpy.isnan(v)) for v in values)  # Not traced within, as by `scan()`
            token = _reference.set(None)  # Within `decide()`, all arrays have their values
            try:
                decision = decide(*(values if has_values else args))
            finally:
                _reference.reset(token)
            # In a batch whose cases differ, a decision without arrays is one for all cases, which `decide()` can have made
            # from their values (`_get_cases()`)
            is_formula = not has_values and library_of(decision) is not None
            self.made.append((message, _FORMULA if is_formula else decision))
            self.taken.append(self.made[-1])
            return decide(*args) if is_formula else decision
        if self.by_message:
            n = self.counts.get(message, 0)
            places = self.places.get(message, [])
            if n == len(places):
                raise RuntimeError(f"A residual chose {message!r} more often than in its first run, so it is another function.")
            self.counts[message] = n + 1
            decision = self.made[places[n]][1]
            self.taken.append((message, decision))
            return decide(*args) if decision is _FORMULA else decision
        if self.next == len(self.made) or self.made[self.next][0] != message:
            raise RuntimeError(f"`hold_at()`: the function chose {message!r}, which it did not choose at the reference.")
        decision = self.made[self.next][1]
        self.next += 1
        self.taken.append((message, decision))
        return decide(*args) if decision is _FORMULA else decision

    def check_all_made(self) -> None:
        """For `by_message`: raise an error if a later run of a residual left out some choices of a message, but not all."""
        for message, places in self.places.items():
            if 0 < self.counts.get(message, 0) < len(places):
                raise RuntimeError(
                    f"A residual chose {message!r} {self.counts.get(message, 0)} times, and {len(places)} times in its first "
                    "run: it must make the same choices whenever it runs (see `np.differentiate_root()`)."
                )


_reference: contextvars.ContextVar[_Choices | None] = contextvars.ContextVar("reference", default=None)
# Within `replaying()`: the choices of `hold()` of numbers, by what is chosen and the values it is chosen from
_replay: contextvars.ContextVar[Callable[[str, list], Any] | None] = contextvars.ContextVar("replay", default=None)
NOT_HELD = object()  # What `replay()` gives for a choice that it has not: `hold()` then decides by the values
# Within `recording()`: the choices that `hold()` makes by the values of numbers, as (message, values, choice)
_record: contextvars.ContextVar[list | None] = contextvars.ContextVar("record", default=None)


@contextlib.contextmanager
def replaying(replay: Callable[[str, list], Any]) -> Generator[None, None, None]:
    """
    Within it, `hold()` of numbers (and of arrays of no `Opti`) gives `replay(message, values)`, the choice that another
    run made, unless that is `NOT_HELD`: so that a run with numbers takes the choices that a solve held, as
    `OptiSol.requirements()` checks its function with them. Shortcuts for numbers that skip `hold()` ask
    `is_replaying()`.
    """
    token = _replay.set(replay)
    try:
        yield
    finally:
        _replay.reset(token)


@contextlib.contextmanager
def recording(into: list) -> Generator[None, None, None]:
    """
    Within it, each choice that `hold()` makes by the values of numbers, which no `Opti` holds, is appended to `into` as
    (message, values, choice): so that `replaying()` can give those numbers the choices of this run, as `Opti.require()`
    records its function's, for the check after the solve.
    """
    token = _record.set(into)
    try:
        yield
    finally:
        _record.reset(token)


def is_replaying() -> bool:
    """
    Whether `hold()` gives the choices of another run now (`replaying()`), or records them (`recording()`): a shortcut
    for numbers must call it, so that its choice is one of those.
    """
    return _replay.get() is not None or _record.get() is not None
_decides_by_values: contextvars.ContextVar[str | None] = contextvars.ContextVar("decides_by_values", default=None)


@contextlib.contextmanager
def decides_by_values(name: str) -> Generator[None, None, None]:
    """
    Within it (or a function that it decorates), `hold()` raises a `ValueError` that names `hold_at()` where its arrays
    have no values (JAX traces them, or a CUDA graph is captured) and there is no reference, in place of the formula: for an
    analysis, `name`, whose structure comes from values only, so that it stops at its first such choice.
    """
    token = _decides_by_values.set(name)
    try:
        yield
    finally:
        _decides_by_values.reset(token)


def is_at_reference() -> bool:
    """Whether `hold_at()` runs its function at the reference: arrays then count as without values, but for `hold()`."""
    choices = _reference.get()
    return choices is not None and choices.recording


def hold_at(f: Callable, *reference: Any) -> Callable:
    """
    Return `f`, whose discrete choices, such as which way a wing runs, are made at the arguments `reference` where its
    arrays have no values, and held, as an `Opti` makes them at its initial guess: while JAX traces it, as by
    `jax.jit(hold_at(f, *reference))`, or while PyTorch captures it in a CUDA graph, as
    `torch.cuda.make_graphed_callables(hold_at(f, *reference), reference)` does. There, without a reference these choices
    are formulas, or every case of a structure, as of a wing's halves: exact, but slower. `AeroBuildup` raises an error
    then. Called with values, `f` decides by them, as without `hold_at()`.
    Experimental: its names, arguments and results may change in any 5.x release.

    `reference` are arguments like those of the calls (the same trees of arrays, which take their types). `f` runs once
    at them as JAX traces it, or in the first call with tensors on a GPU, so that the run takes the same path; so `f` must
    have no side effects. With PyTorch, the choices are made once and kept: for another reference, call `hold_at()` again.

    Call the returned function once with tensors on the GPU before you capture a graph with `torch.cuda.graph()`;
    `make_graphed_callables()` does so itself. Otherwise, the run at `reference` happens during the capture, on the CPU, and
    fails if `f` uses other tensors on the GPU.
    """

    if _has_tensors(reference):  # Now, since a graph can't copy it from the card
        reference = _module("torch").on_host(reference)

    def choose(library: _Library, args: tuple) -> list[tuple[str, Any]]:
        choices = _Choices()
        token = _reference.set(choices)
        try:
            _module(library).run_at_reference(f, reference, args)
        finally:
            _reference.reset(token)
        return choices.made

    of_torch: list[tuple[str, Any]] | None = None  # Its choices, made once: a graph can't read a reference on the card

    @functools.wraps(f)
    def held(*args: Any) -> Any:
        nonlocal of_torch
        if _reference.get() is not None:
            return f(*args)
        if of_torch is None and _has_tensors(args) and _module("torch").is_on_gpu(args):
            of_torch = choose("torch", args)
        libraries: tuple[_Library, ...] = ("jax", "torch")
        library = next((i for i in libraries if _has_no_values(i, args)), None)
        if library is None:  # (A `vmap` of numbers has values)
            return f(*args)
        choices = _Choices(choose("jax", args) if library == "jax" else of_torch)
        token = _reference.set(choices)
        try:
            result = f(*args)
        finally:
            _reference.reset(token)
        if choices.next != len(choices.made):
            raise RuntimeError("`hold_at()`: the function made fewer choices than at the reference.")
        return result

    return held


def scan(f: Callable, init: Any, xs: Any = None, length: int | None = None) -> tuple[Any, Any]:
    """
    Return `(carry, ys)` of the loop `for x in xs: carry, y = f(carry, x)`, with the `y` of each step in `ys`, as
    `jax.lax.scan()`: so that JAX compiles one step, and not each one of a long recurrence.

    `xs` is a sequence, along its first axis (a list or an array), or a tuple of such sequences, of the same length, whose
    items `f` gets together, as a tuple. Without `xs`, `f` gets None, `length` times. The carry is an array, or a list or
    tuple of them, of the same kinds after each step; `y` too, or None.

    - Where `init` or the first items of `xs` contain arrays of JAX, this is `jax.lax.scan()`: `xs` and `ys` are then
      arrays, stacked along their first axis. The carry takes the shapes and types that it has after its first steps, so
      it can start at plain numbers; the numbers of `xs` take the precision of the arrays of JAX.
    - With anything else, it is the same loop in Python, with exactly its operations, and `ys` is a list. So it is for
      the unknowns of an `Opti`, too: CasADi's `mapaccum()` gives a smaller graph, but it evaluates it and its
      derivatives 3 to 10 times more slowly.

    Either way, `ys[i]` is the `y` of step `i`, and `[*ys]` all of them.
    """
    if xs is None:
        if length is None:
            raise TypeError("`scan()` needs `xs` or `length`.")
        steps = [None] * length
    elif isinstance(xs, tuple):
        steps = list(zip(*xs))
    else:
        steps = xs
    # By the first step only: looking at each would cost NumPy's small arrays as much as the loop
    if len(steps) and library_of((init, steps[0])) == "jax":
        return _module("jax").scan(f, init, xs, length)
    carry, ys = init, []
    append = ys.append
    for x in steps:
        carry, y = f(carry, x)
        append(y)
    return carry, ys


def _has_tensors(x) -> bool:
    """Whether a tree has tensors of PyTorch. If not, `_torch.py` is not needed, which an older PyTorch can't run."""
    if "torch" not in sys.modules:
        return False
    from torch.utils import _pytree  # PyTorch has no public module for this yet

    return any([library_of(i) == "torch" for i in _pytree.tree_leaves(x)])


def _has_no_values(library: _Library, args) -> bool:
    """Whether a tree has arrays of JAX or PyTorch whose values nobody knows, unlike those in a batch of `vmap()`."""
    if library not in sys.modules or library == "torch" and not _has_tensors(args):
        return False
    module = _module(library)
    return any([library_of(x) == library and is_symbolic(x) and module.get_cases(x) is None for x in module.leaves(args)])


def _get_cases(x):
    """Return the values of all cases of a batch along the first axis, or None if they are unknown, as in `jax.jit()`."""
    if isinstance(x, (list, tuple, dict)):  # As unknown as in any tracing
        return None
    return _module(library_of(x)).get_cases(x)


def differ(cases) -> bool:
    """Return whether some cases of a batch, along the first axis, differ from the others."""
    return not _numpy.array_equal(cases, cases[:1].repeat(len(cases), 0), equal_nan=True)


def stop_derivatives(x):
    """
    Return the same values, but with zero derivatives.
    Experimental: its names, arguments and results may change in any 5.x release.
    """
    library = library_of(x)
    return x if library is None else _module(library).stop_derivatives(x)


def needs_derivatives(x) -> bool:
    """
    Return whether somebody can ask for the derivatives of what is computed from this array of PyTorch or JAX: False for
    numbers and NumPy's arrays, and True for the unknowns of an `Opti`.
    Experimental: its names, arguments and results may change in any 5.x release.
    """
    library = library_of(x)
    return library == "unsolved" or (library is not None and _module(library).needs_derivatives(x))


def root(get_residual, value, matrix, solve, *, first: "_FirstRun | None" = None):
    """
    Return `value`, a root of `get_residual()` that a solver found with numbers, as an array of the library of the arrays
    that the residual depends on (PyTorch or JAX), with the derivatives by them that follow from the implicit function
    theorem, exact at each order. `solve(b, matrix, transposed)` solves linear equations with the Jacobian of the residual
    by the root there, or its transpose, whose numbers `matrix` holds (or `None`). The residual may run again when
    derivatives are taken, so it must change nothing; it then makes the choices of `hold()` of its first run. `first`, a
    `_FirstRun` at `value`, is that run, if it has run.
    """
    if first is None:
        first = _FirstRun(get_residual, value)
    return _module(library_of(first.residual)).root(first, value, matrix, solve)


class _FirstRun:
    """
    The first run of a residual at a root, for `root()`: its result, the residual whose later runs make the choices of
    `hold()` that this one made (see `_same_choices()`), and, with PyTorch, the tensors that it takes from elsewhere.
    """

    def __init__(self, get_residual: Callable, x) -> None:
        self.get_residual = _same_choices(get_residual)
        self.found = None
        if "torch" in sys.modules:  # Then it may depend on tensors, also through a closure
            self.residual, self.found = _module("torch").run_finding_inputs(self.get_residual, x)
        else:
            self.residual = self.get_residual(x)


def _same_choices(get_residual: Callable) -> Callable:
    """
    `get_residual`, whose later runs make the choices of `hold()` that its first made, where `hold_at()` holds them: as in a
    backward pass, which comes after the function that `hold_at()` wraps (and in PyTorch's own thread for a GPU), or where
    JAX traces it again.
    """
    first: list[Any] = []  # Whether there was a reference, and the choices of the first run

    def run(x):
        if first:
            choices = _Choices(list(first[1]), by_message=True) if first[0] else None
            token = _reference.set(choices)
            try:
                residual = get_residual(x)
            finally:
                _reference.reset(token)
            if choices is not None:
                choices.check_all_made()
            return residual
        choices = _reference.get()
        start = 0 if choices is None else len(choices.taken)
        residual = get_residual(x)
        first[:] = [choices is not None, [] if choices is None else choices.taken[start:]]
        return residual

    return run


def solver_of_sparse(rows, columns, entries, like):
    """`solve(b, matrix, transposed)` for `root()`, with a sparse matrix of numbers, for arrays like `like`."""
    return _module(library_of(like)).solver_of_sparse(rows, columns, entries, like)


def gradient_of(f, x, *, like=None):
    """
    Return the derivatives of the number `f(x)` by `x`, in the shape of `x`. They have derivatives, too.

    `x` can be a number, a variable of an `Opti`, or an array of PyTorch or JAX. If it is a number, but `f` contains such an
    array, that gives the library and precision, as it would as `like` (of several, the one of the widest floats).

    If `f` works on each element of a vector, `np.gradient_of(lambda x: np.sum(f(x)), x)` gives the slope at each one.

    Through an analysis that solves equations, such as `asb.NonlinearLiftingLine`, `asb.Trim`, or a function that solves
    an `Opti` of its own, this is the total derivative: the solution moves along, by the implicit function theorem. The
    analysis then solves its own problem, also with `opti=`, instead of adding its equations to yours: at each point
    where the derivative is evaluated, as at each iteration of your solve, where it starts from its solution before
    (and from its own initial guess at the first of each of your solves). So each evaluation costs about one solve of
    that analysis: for values alone, let its equations join your problem with `opti=`. The derivatives are exact up to
    the second order, as a solver needs, and one order more for each `np.gradient_of()` that runs (for tensors of
    PyTorch and arrays of JAX, each order). A derivative checker (`derivative_test`) that steps by 1e-8 sees the
    tolerance of the solve inside, not wrong derivatives.
    """
    like = x if like is None else like
    library = library_of(like)
    if library in (None, "unsolved"):
        result = _module("unsolved").gradient(f, x)
        array = _array_alone_in(result) if library is None else None
        if array is None:
            return result
        like, library = array, library_of(array)  # It decides, as `like` would

    def one_number(x):  # As for unknowns: an error for more than one number, and one number of any shape
        y = f(x)
        if numpy.size(y) != 1:
            raise ValueError(
                f"`f(x)` must be one number, but has the shape {numpy.shape(y)}. If each element depends only on the same "
                "element of `x`, take the sum: `np.gradient_of(lambda x: np.sum(f(x)), x)`."
            )
        return numpy.reshape(y, ())

    return _module(library).gradient(one_number, convert_like(x, like))


def _array_alone_in(result):
    """
    For the derivatives of `f` by numbers: the array of PyTorch or JAX of the widest floats that they depend on (the first of
    them), if they depend on such arrays alone, as where `f` holds one, in a closure or an object (and no unknowns of an
    `Opti`); else None.
    """
    if library_of(result) != "unsolved":
        return None
    inputs = _module("unsolved").get_inputs([result])
    if inputs and all(getattr(i.node, "library", None) in ("torch", "jax") for i in inputs):
        return max([i.node.args[0] for i in inputs], key=_width)
    return None


def _width(array) -> tuple[bool, int]:
    """Whether an array of PyTorch or JAX holds floats, and the bytes of each element: the widest decides the precision."""
    dtype = array.dtype
    is_float = dtype.is_floating_point if hasattr(dtype, "is_floating_point") else _numpy.dtype(dtype).kind == "f"
    return is_float, dtype.itemsize


def jacobian_of(f, x, like=None, has_aux: bool = False):
    """
    Return the derivatives of `f(x)` by `x`, in the shape of `f(x)` and then that of `x`, by forward mode: for few inputs.

    The arguments are those of `gradient_of()`. For numbers, `f` gets them with their derivatives (see `_dual.py`).

    With `has_aux=True`, `f` returns a pair, of which only the first is differentiated, and this returns the derivatives and
    the second one, from the same run of `f`: its values, without derivatives.
    """
    like = x if like is None else like
    library = library_of(like)
    if library in (None, "dual"):
        try:
            return _module("dual").jacobian(f, x, has_aux)
        except Exception:  # Also of NumPy, which can't hold the derivatives of a tensor in `f`: then that decides, as `like`
            tensor = None
            if library is None and "torch" in sys.modules:
                tensor = _module("torch").widest_tensor_in(_module("dual").jacobian, f, x, has_aux)
            if tensor is None:
                raise
            like, library = tensor, "torch"
    if library == "unsolved":
        return _module(library).jacobian(f, x, has_aux)
    return _module(library).jacobian(f, convert_like(x, like), has_aux)


def split_aux(f, flatten, unflatten) -> tuple:
    """
    For `jacfwd(has_aux=True)` of PyTorch or JAX, which take only arrays in `aux`: return `f` with only those in its `aux`,
    and a function that makes the whole `aux` of the results again. The rest, such as strings, stays as it is.
    """
    kept = []

    def split(x):
        y, aux = f(x)
        leaves, layout = flatten(aux)
        is_array = [bool(library_of(i)) for i in leaves]
        kept[:] = layout, is_array, [i for i, a in zip(leaves, is_array) if not a]
        return y, [i for i, a in zip(leaves, is_array) if a]

    def join(arrays):
        layout, is_array, others = kept
        parts = (iter(others), iter(arrays))
        return unflatten(layout, [next(parts[a]) for a in is_array])

    return split, join


def vectorize(f, like):
    """Return a function that does `f` for each row of its arguments, with the `vmap()` of the library of `like`."""
    return _module(library_of(like)).vectorize(f)


def change_precision(x, dtype=None):
    """
    Return an array of PyTorch or JAX with floats of this type, by default of double precision, if JAX allows them.
    Numbers and NumPy's arrays become a NumPy array in the same way; the unknowns of an `Opti` stay as they are.
    Experimental: its names, arguments and results may change in any 5.x release.
    """
    if library_of(x) is None:
        x = _numpy.asarray(x)
        return x.astype(dtype or float) if _numpy.issubdtype(x.dtype, _numpy.floating) else x
    if library_of(x) == "unsolved":  # Always in double precision
        return x
    return _module(library_of(x)).change_precision(x, dtype)


def convert_like(x, like):
    """Return a NumPy array in the library of the arrays in `like`, and with their precision. Its own arrays stay."""
    return x if library_of(x) else _module(library_of(like)).convert_like(x, like)


def call_later(f, shapes: tuple, inputs: list) -> tuple:
    """
    Return arrays with these shapes: the results of `f` for the values of the inputs, without derivatives, such as the
    solution of a solver of numbers. Where `jax.jit()` or `jax.vmap()` traces the inputs now, JAX calls `f` with NumPy
    arrays when the traced function runs; for unknowns of an `Opti`, the engine calls it wherever it evaluates them, as at
    each iterate of a solve.
    """
    library = library_of(inputs)
    if library is None:
        return tuple(f(*inputs))
    return _module(library).call_later(f, shapes, inputs)


def solve_sparse(rows, columns, entries, b):
    """Return `x` for `A @ x = b`, with a sparse matrix `A` of numbers, and `b` an array of PyTorch or JAX."""
    return _module(library_of(b)).solve_sparse(rows, columns, entries, b)


def factorize(rows, columns, entries):
    """Return the factors of a sparse matrix of numbers from SciPy."""
    from scipy import sparse

    if not _numpy.all(_numpy.isfinite(entries)):
        raise ValueError(
            "The solution has no derivatives: the solver failed, or the formulas have none there."
        )
    matrix = sparse.csc_matrix((_numpy.asarray(entries, float), (rows, columns)))
    try:
        return sparse.linalg.splu(matrix)
    except RuntimeError as error:  # SciPy also uses this if the matrix is singular
        raise ValueError(
            "The solution has no unique derivatives: the equations that hold there do not determine it."
        ) from error


def adopt(x):
    """
    Return an array of a library as one that works together with NumPy's arrays in formulas. Anything else stays.
    Experimental: its names, arguments and results may change in any 5.x release.

    A tensor becomes one whose indexing follows NumPy's rules, as the results of `aerosandbox.numpy` are (see the guide
    "Gradients with PyTorch and JAX"). `AeroSandboxObject` does this with its attributes. PyTorch refuses `ndarray * tensor`, and CasADi has its own shapes.
    """
    library = _libraries[type(x)]
    return x if library is None else _module(library).adopt(x)
