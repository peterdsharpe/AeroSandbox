"""
Names that were public in earlier versions of AeroSandbox, and that 5.0 gives an underscore, since they are not part of
its API, or that are gone.

An old name works until version 6, with a `DeprecationWarning` that names the new one. A name that is gone raises an
`ImportError` that says what to write instead: an `ImportError`, not an `AttributeError`, since `from module import name`
would replace the message of an `AttributeError` with its own. A module uses `module_getattr()` as its `__getattr__`.
"""

import importlib
import warnings
from typing import Any, Callable


def module_getattr(
    module: str,
    hidden: dict[str, str],
    gone: dict[str, str] | None = None,
    fallback: Callable[[str], Any] | None = None,
) -> Callable[[str], Any]:
    """
    Return a `__getattr__` for the module named `module`, which gives the object of each old name in `hidden` (old name ->
    full new name, such as "aerosandbox.tools._inspect_tools.codegen"), with a `DeprecationWarning`, and raises an
    `ImportError` with the message in `gone` (name -> what to write instead) for each name there. Other names go to
    `fallback`, such as the `__getattr__` of `aerosandbox._renamed`.
    """
    gone = gone or {}

    def __getattr__(name: str) -> Any:
        if name in gone:
            raise ImportError(f"`{module}.{name}` is gone. {gone[name]}")
        new = hidden.get(name)
        if new is None:
            if fallback is not None:
                return fallback(name)
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        warnings.warn(
            f"`{module}.{name}` is now `{new}`, which is not part of the API of AeroSandbox: it may change or go in any "
            f"version. The old name works until version 6.",
            DeprecationWarning,
            stacklevel=2,
        )
        new_module, new_name = new.rsplit(".", 1)
        return getattr(importlib.import_module(new_module), new_name)

    return __getattr__


def renamed_argument(owner: str, old: str, new: str, old_value: Any, new_value: Any, default: Any) -> Any:
    """
    Return the value of an argument given by its new name `new`, or, with a `DeprecationWarning` that names the new one, by
    its old name `old` (if `old_value` is not None). Giving both is a `TypeError`.
    """
    if old_value is None:
        return new_value
    if not (new_value is default or type(new_value) in (int, float) and new_value == default):
        raise TypeError(f"{owner}: give `{new}` alone: `{old}` is its old name.")
    from aerosandbox.common import _user_stacklevel

    warnings.warn(
        f"{owner}: `{old}` is now `{new}`. The old name works until version 6.",
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )
    return old_value
