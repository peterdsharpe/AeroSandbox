"""
The names of angles in degrees before AeroSandbox 4.6, which still work, with a warning that names the new ones.

AeroSandbox 5.0 names each angle in degrees with `_deg`: `alpha_deg`, `twist_deg`, `mean_sweep_angle_deg()`. A name
without a suffix is SI, so radians for an angle. Since 4.6, these new names are the real ones. An argument, attribute,
result, method, or function by an old name still works, and gives an `AeroSandboxFutureWarning` that names the new one (5.0 raises
an error), also in a method that overrides one of AeroSandbox's. In 5.0, arguments in degrees, and those after them, are
given by name only, never by position, so that each call names the unit; given by position, they warn. The exception is a
method of an external program named for its one angle, such as `XFoil.alpha(5)`: the program defines that angle in
degrees, so its unit can't change.

One table, `RENAMED`, holds all old names. An entry applies to a class, function, results, or module only where that has
the new name, so `alpha` stays valid where it is a transparency, and `deflection` where it is in metres. The hooks that use
it: `AeroSandboxObject` (arguments, attributes, methods, pickles, and methods that override its own), `_Results` (keys),
`_data_format.loads()` (files), `renamed_arguments` (functions and methods), and `module_getattr` (functions of a module).
"""

import functools
import inspect
from typing import Callable, Iterable

from aerosandbox._version5 import warn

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
        f"{owner}: the {what} `{old}` is now `{new}`. AeroSandbox 5.0 names each angle in degrees with `_deg`, and "
        f"raises an error for the old name; a name without a suffix is SI."
    )


def translate_arguments(
    owner: str, rules: tuple[int | None, tuple[str, ...], dict], args: tuple, kwargs
) -> tuple[tuple, dict]:
    """
    Return the arguments with their new names, and those given by position that 5.0 takes by name only given by name;
    warn about each.
    """
    n_positional, by_name_only, renamed = rules
    if n_positional is not None and len(args) > n_positional and by_name_only:
        extra = args[n_positional : n_positional + len(by_name_only)]
        names = by_name_only[: len(extra)]
        warn(
            f"{owner}: give {', '.join(names)} by name, such as `{names[0]}=...`, not by position. In AeroSandbox "
            f"5.0, angles in degrees, and the arguments after them, are given by name only."
        )
        for name in names:
            if name in kwargs:
                raise TypeError(f"{owner} got multiple values for argument {name!r}")
        kwargs = dict(zip(names, extra)) | kwargs
        args = args[:n_positional] + args[n_positional + len(names) :]
    old = [k for k in kwargs if k in renamed]
    if old:
        warn(" ".join(message(owner, k, renamed[k]) for k in old))
        kwargs = dict(kwargs)
        for k in old:
            if renamed[k] in kwargs:
                raise TypeError(
                    f"{owner} got both `{k}` and `{renamed[k]}`; give only `{renamed[k]}`."
                )
            kwargs[renamed[k]] = kwargs.pop(k)
    return args, kwargs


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


def renamed_arguments(f: Callable) -> Callable:
    """
    Make a function or method take the old names of its arguments in degrees, and those that it takes by name only by
    position, as before AeroSandbox 4.6, with a warning; see above.
    """
    rules = get_rules(f)
    owner = f"{f.__qualname__}()"

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        if kwargs or (rules[0] is not None and len(args) > rules[0]):
            args, kwargs = translate_arguments(owner, rules, args, kwargs)
        return f(*args, **kwargs)

    return wrapper


def old_names_of_override(method, base) -> dict[str, str]:
    """Return the old names of arguments that a method uses, where the method it overrides has the new name."""
    method, base = (
        getattr(f, "__func__", f) for f in (method, base)
    )  # staticmethod, classmethod
    if not (callable(method) and callable(base)):
        return {}
    try:
        names, base_names = (inspect.signature(f).parameters for f in (method, base))
    except (TypeError, ValueError):  # Such as some built-in functions
        return {}
    return {
        k: RENAMED[k]
        for k in names
        if RENAMED.get(k) in base_names and RENAMED[k] not in names
    }


def with_old_names(method: Callable, old_names: dict[str, str]) -> Callable:
    """Make a method that takes arguments by old names also take them by the new names, which AeroSandbox gives it."""
    new_names = {new: old for old, new in old_names.items()}

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        return method(*args, **{new_names.get(k, k): v for k, v in kwargs.items()})

    return wrapper


_DISPATCHING = set()  # The objects and old names of methods that `old_method()` is passing on to an override


def old_method(old: str, method: Callable) -> Callable:
    """
    Return a method by its old name, which warns and calls the method by its new name, so that an override of that
    applies. From an override of the old name, which `super()` calls, it calls `method`, the one that it overrides.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        warn(message(type(self).__name__, old, method.__name__, "method"))
        key = (id(self), old)
        # Not from an override of the old name, nor from `super()` by the old name in an override of the new one
        overridden = not getattr(getattr(type(self), old), "_is_old_name", False)
        if overridden or key in _DISPATCHING:
            return method(self, *args, **kwargs)
        _DISPATCHING.add(key)
        try:
            return getattr(self, method.__name__)(*args, **kwargs)
        finally:
            _DISPATCHING.discard(key)

    wrapper.__name__, wrapper._is_old_name = old, True
    wrapper.__qualname__ = wrapper.__qualname__.rpartition(".")[0] + "." + old
    return wrapper


def module_getattr(module_globals: dict) -> Callable:
    """Return a `__getattr__` for a module, which gives a renamed function by its old name, with a warning."""
    module = module_globals["__name__"]

    def __getattr__(name: str):
        new = RENAMED.get(name)
        if new is not None and new in module_globals:
            warn(message(module, name, new, "function"))
            return module_globals[new]
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__
