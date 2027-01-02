"""
Old names of AeroSandbox's arguments, attributes and functions, and the errors and warnings that name the new ones.

AeroSandbox 5.0 names each angle in degrees with `_deg`: `alpha_deg`, `twist_deg`, `mean_sweep_angle_deg()`. A name
without a suffix is SI, so radians for an angle. An argument, attribute, result, method, or function by an old name
raises an error that names the new one, also in a method that overrides one of AeroSandbox's. Arguments in degrees are
given by name only, never by position, so that each call names the unit, and a later version could take angles in
radians without changing what an old call means. The exceptions: a method of an external program named for its one
angle, such as `XFoil.alpha(5)`, since the program defines that angle in degrees, so its unit can't change; and the
`approach_angle_deg` of `library.field_lengths`, which version 4 already took by position, under this name.

One table, `RENAMED`, holds the old names of angles. An entry applies to a class, function, results, or module only
where that has the new name, so `alpha` stays valid where it is a transparency, and `deflection` where it is in metres.
Other old names of a class's arguments and attributes are in its own table, `_old_names` (old name -> entry), which its
bases' tables add to:
- an entry `"new"` is a name that changed alone: the old one works until version 6, with a `DeprecationWarning`;
- an entry `("_stored", "what to write")` is a value that changed, too: files and pickles of earlier versions keep it as
  `_stored`, and an argument or attribute by the old name raises an error that says what to write.

The hooks that use the tables: `AeroSandboxObject` (arguments, attributes, pickles), `_Results` (keys),
`_data_format.loads()` (files of earlier versions), `renamed_arguments` (functions and methods), and `module_getattr`
(names of a module, also those that moved or are gone). A function's other old names of arguments are in its decorator
`old_argument_names`. `by_position_error()` is the error for options given by position.
A member of version 4 that is private since 5.0 keeps its old name as an `OldMember` in its class.

An error that a script written for AeroSandbox 4 is likely to meet ends with a note that says where the guide to version 5
is, `with_guide()`, so that its message stays short; the first warning about an old name has its address, `guide_once()`.
Errors that a script for version 5 meets in daily work, such as a failed solve, have no such note.
"""

import functools
import importlib
import inspect
import types
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, ParamSpec, Sequence, TypeVar, cast

from aerosandbox._callers import _user_stacklevel

_P = ParamSpec("_P")
_R = TypeVar("_R")
_E = TypeVar("_E", bound=BaseException)

# The guide to version 5, in the installed package (made from docs/guides/move-to-version-5.qmd), and on the site
GUIDE = Path(__file__).with_name("MIGRATING_TO_V5.md")
GUIDE_ADDRESS = "https://peterdsharpe.github.io/AeroSandbox/guides/move-to-version-5.html"
_GUIDE_NOTE = (
    f"Written for AeroSandbox 4? The guide to version 5, which you can also give to a coding agent: {GUIDE} "
    f"({GUIDE_ADDRESS})"
)
_guide_named = False  # Whether a warning has named the guide in this process


def with_guide(error: _E) -> _E:
    """Add to an error that a script for AeroSandbox 4 is likely to meet a note that names the guide to version 5."""
    if _GUIDE_NOTE not in getattr(error, "__notes__", ()):
        error.add_note(_GUIDE_NOTE)
    return error


def guide_once() -> str:
    """Return a sentence with the address of the guide to version 5 the first time in a process, then nothing."""
    global _guide_named
    if _guide_named:
        return ""
    _guide_named = True
    return f" The guide to version 5: {GUIDE} ({GUIDE_ADDRESS})."


# Old name -> new name
RENAMED = {
    "alpha": "alpha_deg",
    "alphas": "alphas_deg",
    "beta": "beta_deg",
    "twist": "twist_deg",
    "twist_angle": "twist_deg",
    "deflection": "deflection_deg",
    "control_surface_mappings": "deflections_deg",
    "control_surface_deflection_mappings": "deflections_deg",
    "deflections": "deflections_deg",
    "flap_deflection_angle": "flap_deflection_angle_deg",
    "sweep": "sweep_deg",
    "phi": "phi_deg",
    "angle_of_attack": "alpha_deg",
    "bank_angle": "bank_angle_deg",
    "flight_path_angle": "flight_path_angle_deg",
    "mset_alpha": "mset_alpha_deg",
    "alfa": "alpha_deg",  # A result of MSES
    "sectional_alphas_zero_lift": "sectional_alphas_zero_lift_deg",
    "rotation_angle": "rotation_angle_deg",
    "latitude": "latitude_deg",
    "panel_azimuth_angle": "panel_azimuth_angle_deg",
    "panel_tilt_angle": "panel_tilt_angle_deg",
    "TE_angle": "TE_angle_deg",
    "mean_twist_angle": "mean_twist_angle_deg",
    "mean_sweep_angle": "mean_sweep_angle_deg",
    "mean_dihedral_angle": "mean_dihedral_angle_deg",
    "solar_elevation_angle": "solar_elevation_angle_deg",
    "solar_azimuth_angle": "solar_azimuth_angle_deg",
    "declination_angle": "declination_angle_deg",
    "gaussian_pitch": "gaussian_pitch_deg",
    "linear_ramp_pitch": "linear_ramp_pitch_deg",
}

# All old names, those of `RENAMED` and of the classes' tables, which `AeroSandboxObject` looks up when it sets an
# attribute or does not find one
OLD_NAMES = set(RENAMED)


def renamed_in(names: Iterable[str]) -> dict[str, str]:
    """Return the entries of `RENAMED` whose new name is among `names`, and whose old name is not."""
    names = set(names)
    return {
        old: new for old, new in RENAMED.items() if new in names and old not in names
    }


def message(owner: str, old: str, new: str, what: str = "argument") -> str:
    """Say what an old name is now."""
    return (
        f"{owner}: the {what} `{old}` is now `{new}`. AeroSandbox 5.0 names each angle in degrees with `_deg`; a "
        "name without a suffix is SI."
    )


@functools.cache
def old_names(cls: type) -> dict[str, str | tuple[str, str]]:
    """Return the table `_old_names` of a class, with those of its bases; see above."""
    return {
        k: v for c in reversed(cls.__mro__) for k, v in vars(c).get("_old_names", {}).items()
    }


def new_name(cls: type, old: str, what: str = "attribute") -> str | None:
    """
    Return the new name of an old name of an attribute or argument (`what`) in the table of `cls`, with a
    `DeprecationWarning`, or raise an error that says what to write, for a value that changed; see above. None if it is
    not in the table.
    """
    entry = old_names(cls).get(old)
    if entry is None:
        return None
    owner = f"{cls.__name__}{'()' if what == 'argument' else ''}"
    if isinstance(entry, tuple):
        error = TypeError if what == "argument" else AttributeError
        raise with_guide(error(f"{owner}: the {what} `{old}` is now {entry[1]}."))
    warnings.warn(
        f"{owner}: the {what} `{old}` is now `{entry}`. The old name works until version 6." + guide_once(),
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )
    return entry


def old_argument_names(**new_names: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """
    Make a function or method take old names of its arguments (`old="new"`) until version 6, with a `DeprecationWarning`
    that names the new one. They are not in its signature, which stays that of the function.
    """

    def decorator(f: Callable[_P, _R]) -> Callable[_P, _R]:
        owner = f"{getattr(f, '__qualname__', f)}()"

        @functools.wraps(f)
        def wrapper(*args: Any, **kwargs: Any) -> _R:
            if kwargs:
                for old, new in new_names.items():
                    if old in kwargs:
                        if new in kwargs:
                            raise with_guide(TypeError(f"{owner}: give `{new}` alone: `{old}` is its old name."))
                        warnings.warn(
                            f"{owner}: the argument `{old}` is now `{new}`. The old name works until version 6."
                            + guide_once(),
                            DeprecationWarning,
                            stacklevel=_user_stacklevel(),
                        )
                        kwargs[new] = kwargs.pop(old)
            return f(*args, **kwargs)

        return cast(Callable[_P, _R], wrapper)

    return decorator


def old_arguments(init: Callable[..., None]) -> Callable[..., None]:
    """
    Make an `__init__` take the old names of its arguments in the table of its class; see `new_name()`. They are not in
    its signature, which stays that of `init`.
    """

    @functools.wraps(init)
    def wrapper(self, *args, **kwargs) -> None:
        cls = type(self)
        for old in [k for k in kwargs if k in OLD_NAMES]:
            new = new_name(cls, old, "argument")
            if new is not None:
                if new in kwargs:
                    raise with_guide(TypeError(f"{cls.__name__}(): give `{new}` alone: `{old}` is its old name."))
                kwargs[new] = kwargs.pop(old)
        init(self, *args, **kwargs)

    setattr(wrapper, "_takes_old_names", True)  # For `common._get_argument_names()`, which looks through it
    return wrapper


class OldMember:
    """
    The old name of a member of version 4 that is private since 5.0, in its class: `wing_aerodynamics =
    OldMember("_wing_aerodynamics")`. It gives the member, from the class or an object, with a `DeprecationWarning`,
    until version 6. A subclass that defines the old name raises an error, `check_old_members()`.
    """

    def __init__(self, new: str) -> None:
        self.new = new

    def __set_name__(self, owner: type, name: str) -> None:
        self.old = name

    def __get__(self, obj: Any, cls: type) -> Any:
        warnings.warn(
            f"`{cls.__name__}.{self.old}` is now `{cls.__name__}.{self.new}`, which is not part of the API of AeroSandbox: "
            "it may change or go in any version. The old name works until version 6." + guide_once(),
            DeprecationWarning,
            stacklevel=_user_stacklevel(),
        )
        return getattr(cls if obj is None else obj, self.new)


def without_old_members(obj: Any, names: Iterable[str]) -> list[str]:
    """
    For `__dir__()`: these names of an object, without the old names of its class (`OldMember`), so that tools that look
    at all attributes, such as completions and `inspect.getmembers()`, don't warn of names that the user never wrote.
    """
    return [name for name in names if not isinstance(inspect.getattr_static(type(obj), name, None), OldMember)]


def check_old_members(cls: type) -> None:
    """
    Raise a `TypeError` for a class that defines a member by an old name of a base's, an `OldMember`: the base calls the
    new name, so the member would never be called.
    """
    for name, member in vars(cls).items():
        old = next((vars(b)[name] for b in cls.__mro__[1:] if name in vars(b)), None)
        if isinstance(old, OldMember) and not isinstance(member, OldMember):
            raise with_guide(
                TypeError(
                    f"{cls.__name__}.{name}: AeroSandbox no longer calls `{name}`, which is `{old.new}` since version "
                    f"5.0. Define `{old.new}` instead, which is not part of the API of AeroSandbox: it may change or "
                    "go in any version."
                )
            )


def by_position_error(owner: str, given: Sequence[str], taken: Sequence[str]) -> TypeError:
    """
    Return the error for a call that gives arguments by position that `owner` takes by name only: it names them,
    `given`, where Python's own error only counts them, and those that it takes by position, `taken`.
    """
    angles = any(name.endswith("_deg") for name in given)
    error = TypeError(
        f"{owner}: give {', '.join(f'`{name}`' for name in given)} by name, such as `{given[0]}=...`, not by "
        f"position. Since AeroSandbox 5.0, it takes {', '.join(f'`{name}`' for name in taken) or 'nothing'} by "
        f"position, and "
        + (
            "angles in degrees and the arguments after them by name only, so that each call names the unit."
            if angles
            else "its options by name only."
        )
    )
    return with_guide(error)


def check_arguments(
    owner: str, rules: tuple[tuple[str, ...] | None, tuple[str, ...], dict], args: tuple, kwargs
) -> None:
    """Raise a `TypeError` for arguments by an old name, or for arguments given by position that are given by name only."""
    by_position, by_name_only, renamed = rules
    if by_position is not None and len(args) > len(by_position) and by_name_only:
        raise by_position_error(owner, by_name_only, [n for n in by_position if n not in ("self", "cls")])
    old = [k for k in kwargs if k in renamed]
    if old:
        raise with_guide(TypeError(" ".join(message(owner, k, renamed[k]) for k in old)))


@functools.cache
def get_rules(f: Callable) -> tuple[tuple[str, ...] | None, tuple[str, ...], dict]:
    """
    Return the names of the arguments that a function takes by position (None for any number), the names of those that
    it takes by name only, and the old names of its arguments.
    """
    parameters = inspect.signature(f).parameters.values()
    by_position = tuple(
        p.name for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    )
    if any(p.kind == p.VAR_POSITIONAL for p in parameters):
        by_position = None
    by_name_only = tuple(p.name for p in parameters if p.kind == p.KEYWORD_ONLY)
    return by_position, by_name_only, renamed_in(p.name for p in parameters)


def check_override(owner: str, method, base) -> None:
    """Raise a `TypeError` if a method uses an old name of an argument that the method it overrides has by its new name."""
    method, base = (
        getattr(f, "__func__", f) for f in (method, base)
    )  # staticmethod, classmethod
    if not (callable(method) and callable(base)):
        return
    # Most methods have no old name among their variables; these need no `inspect.signature()`, slow for each class
    if (
        isinstance(method, types.FunctionType)
        and not hasattr(method, "__wrapped__")
        and not hasattr(method, "__signature__")
        and RENAMED.keys().isdisjoint(method.__code__.co_varnames)
    ):
        return
    try:
        names, base_names = (inspect.signature(f).parameters for f in (method, base))
    except (TypeError, ValueError):  # Such as some built-in functions
        return
    old = [k for k in names if RENAMED.get(k) in base_names and RENAMED[k] not in names]
    if old:
        raise with_guide(TypeError(" ".join(message(owner, k, RENAMED[k]) for k in old)))


def renamed_arguments(f: Callable[_P, _R]) -> Callable[_P, _R]:
    """Make a function or method raise errors that name the new names of its arguments in degrees; see above."""
    rules = get_rules.__wrapped__(f)  # Once, and not in the cache, which would keep a function made in a function
    owner = f"{getattr(f, '__qualname__', f)}()"

    @functools.wraps(f)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if kwargs or (rules[0] is not None and len(args) > len(rules[0])):
            check_arguments(owner, rules, args, kwargs)
        return f(*args, **kwargs)

    return wrapper


def module_getattr(
    module_globals: dict,
    hidden: dict[str, str] | None = None,
    gone: dict[str, str] | None = None,
    moved_to: str | None = None,
) -> Callable[[str], Any]:
    """
    Return a `__getattr__` for a module, for its old names:
    - a name in `hidden` (old name -> full new name, such as "aerosandbox.tools._inspect_tools.codegen"), or any name of
      the module `moved_to`, gives the object at its new address, with a `DeprecationWarning`, until version 6;
    - a name in `gone` (name -> what to write instead), and the old name of a renamed function, raise an `ImportError`.
      Not an `AttributeError`, since `from module import name` would replace the message of an `AttributeError` with its own.
      So `hasattr()` of such a name raises this error, with its cure, and does not give False: old scripts meet these names
      in `from ... import`, where only an `ImportError` shows the cure, and `dir()` does not list them.
    """
    module = module_globals["__name__"]
    hidden, gone = hidden or {}, gone or {}

    def __getattr__(name: str) -> Any:
        if name in gone:
            raise with_guide(ImportError(f"`{module}.{name}` is gone. {gone[name]}"))
        new = hidden.get(name)
        if new is None and moved_to is not None and not name.startswith("__"):
            if hasattr(importlib.import_module(moved_to), name):
                new = f"{moved_to}.{name}"
        if new is not None:
            warnings.warn(
                f"`{module}.{name}` is now `{new}`, which is not part of the API of AeroSandbox: it may change or go "
                f"in any version. The old name works until version 6." + guide_once(),
                DeprecationWarning,
                stacklevel=_user_stacklevel(),
            )
            new_module, new_name = new.rsplit(".", 1)
            return getattr(importlib.import_module(new_module), new_name)
        new = RENAMED.get(name)
        if new is not None and new in module_globals:
            raise with_guide(ImportError(message(module, name, new, "function")))
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__
