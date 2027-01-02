"""Finds the user's line of code for a warning, from any layer of AeroSandbox."""

import functools
import sys


@functools.cache
def _is_own_module(name: str) -> bool:
    """Whether a module is one of AeroSandbox's own: in its package, and none of its tests."""
    parts = name.split(".")
    return parts[0] == "aerosandbox" and not any(p.startswith("test_") for p in parts)


# The libraries whose functions call AeroSandbox's, as `torch.compiler.disable()` and `torch.vmap()`, solvers, and black boxes
_LIBRARIES = frozenset(["casadi", "jax", "neuralfoil", "numpy", "scipy", "torch"])


def _between_user_and_aerosandbox(name: str) -> bool:
    """
    Whether a frame of the module `name` lies between the user's code and AeroSandbox's: one of AeroSandbox's own, of
    Python's standard library, such as `contextlib`'s where a context manager decorates one of AeroSandbox's functions, or of
    the libraries that AeroSandbox works with.
    """
    package = name.split(".")[0]
    return _is_own_module(name) or package in _LIBRARIES or package in sys.stdlib_module_names


def _user_stacklevel() -> int:
    """
    Return the `stacklevel` for `warnings.warn()` in the function that calls this, which names the first frame outside
    AeroSandbox's own modules, the libraries that it works with and the standard library, however many of their frames
    lie between: the user's code, a script, or a test.
    """
    frame, level = sys._getframe(1), 1
    while frame.f_back is not None and _between_user_and_aerosandbox(
        frame.f_globals.get("__name__", "")
    ):
        frame, level = frame.f_back, level + 1
    return level
