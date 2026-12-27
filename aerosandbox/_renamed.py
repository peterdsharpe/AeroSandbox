"""
The names of angles in degrees before AeroSandbox 5.0, and the errors that name the new ones.

AeroSandbox 5.0 names each angle in degrees with `_deg`: `alpha_deg`, `twist_deg`, `mean_sweep_angle_deg()`. A name
without a suffix is SI, so radians for an angle. An argument, attribute, result, method, or function by an old name
raises an error that names the new one, also in a method that overrides one of AeroSandbox's. Arguments in degrees are
given by name only, never by position, so that each call names the unit, and a later version could take angles in
radians without changing what an old call means. The exception is a method of an external program named for its one
angle, such as `XFoil.alpha(5)`: the program defines that angle in degrees, so its unit can't change.

One table, `RENAMED`, holds all old names. An entry applies to a class, function, results, or module only where that has
the new name, so `alpha` stays valid where it is a transparency, and `deflection` where it is in metres. The hooks that use
it: `AeroSandboxObject` (arguments, attributes, pickles), `_Results` (keys), `_data_format.loads()` (files of 4.x),
`renamed_arguments` (functions and methods), and `module_getattr` (functions of a module). An old name of a function of
a module raises an `ImportError`, not an `AttributeError`, so that `from module import old_name` shows the message.
"""

import functools
import inspect
from typing import Callable, Iterable, ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")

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
    "angle_of_attack": "angle_of_attack_deg",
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
        f"name without a suffix is SI. See the guide 'Move to version 5'."
    )


def check_arguments(
    owner: str, rules: tuple[int | None, tuple[str, ...], dict], args: tuple, kwargs
) -> None:
    """Raise a `TypeError` for arguments by an old name, or for arguments given by position that are given by name only."""
    n_positional, by_name_only, renamed = rules
    if n_positional is not None and len(args) > n_positional and by_name_only:
        raise TypeError(
            f"{owner}: give {', '.join(by_name_only)} by name, such as `{by_name_only[0]}=...`, not by position. "
            f"In AeroSandbox 5.0, angles in degrees, and the arguments after them, are given by name only."
        )
    old = [k for k in kwargs if k in renamed]
    if old:
        raise TypeError(" ".join(message(owner, k, renamed[k]) for k in old))


@functools.cache
def get_rules(f: Callable) -> tuple[int | None, tuple[str, ...], dict]:
    """
    Return how many arguments a function takes by position (None for any number), the names of those that it takes by
    name only, and the old names of its arguments.
    """
    parameters = inspect.signature(f).parameters.values()
    n_positional = sum(
        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in parameters
    )
    if any(p.kind == p.VAR_POSITIONAL for p in parameters):
        n_positional = None
    by_name_only = tuple(p.name for p in parameters if p.kind == p.KEYWORD_ONLY)
    return n_positional, by_name_only, renamed_in(p.name for p in parameters)


def check_override(owner: str, method, base) -> None:
    """Raise a `TypeError` if a method uses an old name of an argument that the method it overrides has by its new name."""
    method, base = (
        getattr(f, "__func__", f) for f in (method, base)
    )  # staticmethod, classmethod
    if not (callable(method) and callable(base)):
        return
    try:
        names, base_names = (inspect.signature(f).parameters for f in (method, base))
    except (TypeError, ValueError):  # Such as some built-in functions
        return
    old = [k for k in names if RENAMED.get(k) in base_names and RENAMED[k] not in names]
    if old:
        raise TypeError(" ".join(message(owner, k, RENAMED[k]) for k in old))


def renamed_arguments(f: Callable[_P, _R]) -> Callable[_P, _R]:
    """Make a function or method raise errors that name the new names of its arguments in degrees; see above."""
    rules = get_rules(f)
    owner = f"{f.__qualname__}()"

    @functools.wraps(f)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if kwargs or (rules[0] is not None and len(args) > rules[0]):
            check_arguments(owner, rules, args, kwargs)
        return f(*args, **kwargs)

    return wrapper


def module_getattr(module_globals: dict) -> Callable:
    """
    Return a `__getattr__` for a module, which names the new name of a renamed function. It raises an `ImportError`, not an
    `AttributeError`, since `from module import name` would replace the message of an `AttributeError` with its own.
    """
    module = module_globals["__name__"]

    def __getattr__(name: str):
        new = RENAMED.get(name)
        if new is not None and new in module_globals:
            raise ImportError(message(module, name, new, "function"))
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__
