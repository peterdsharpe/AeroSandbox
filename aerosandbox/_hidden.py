"""
Names that were public in AeroSandbox 4.6, and that 5.0 gives an underscore, since they are not part of its API.

An old name still works until 6.0, with a `DeprecationWarning` that names the new one. A module uses `module_getattr()`
as its `__getattr__`.
"""

import importlib
import warnings
from typing import Any, Callable


def module_getattr(module: str, hidden: dict[str, str]) -> Callable[[str], Any]:
    """
    Return a `__getattr__` for the module named `module`, which gives the object of each old name in `hidden` (old name ->
    full new name, such as "aerosandbox.tools._inspect_tools.codegen"), with a `DeprecationWarning`.
    """

    def __getattr__(name: str) -> Any:
        new = hidden.get(name)
        if new is None:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        warnings.warn(
            f"`{module}.{name}` is now `{new}`, which is not part of the API of AeroSandbox: it may change or go in any "
            f"version, and the old name goes in 6.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        new_module, new_name = new.rsplit(".", 1)
        return getattr(importlib.import_module(new_module), new_name)

    return __getattr__
