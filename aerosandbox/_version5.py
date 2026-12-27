"""
The warning for what AeroSandbox 5.0 changes: a script that runs without one runs on 5.0 with the same results, wherever
AeroSandbox 4 can tell.

To find each place in a script that 5.0 would refuse, turn these warnings into errors, with
`warnings.simplefilter("error", asb.AeroSandboxFutureWarning)` at the top of the script, or `pytest -W
error::aerosandbox.AeroSandboxFutureWarning`. (Python's own `-W` can't name it, since it reads its options before any import:
`python -W error::FutureWarning` works, but also stops at the FutureWarnings of other libraries.)
"""

import functools
import sys
import warnings
from pathlib import Path
from typing import Iterable, Iterator


class AeroSandboxFutureWarning(FutureWarning):
    """Something that works in this version, but gives an error or another result in the next major version (here: 5.0)."""


_PACKAGE = str(Path(__file__).parent)


def is_inside(frame) -> bool:
    """Whether a frame is of AeroSandbox or of Python's frozen modules. (The tests of AeroSandbox count as outside.)"""
    return _is_inside_file(frame.f_code.co_filename)


@functools.cache  # For speed: this runs for each frame that a warning passes, and for each index of a vector of results
def _is_inside_file(filename: str) -> bool:
    return filename.startswith("<frozen ") or (  # Such as `abc`, which makes classes
        filename.startswith(_PACKAGE) and not Path(filename).name.startswith("test_")
    )


# Libraries that can call AeroSandbox's objects, such as vectors of results, and `importlib`, which imports its modules
_LIBRARIES = ("numpy", "pandas", "casadi", "importlib")


def _is_skipped_by_warnings(frame) -> bool:
    """Whether `warnings.warn()` skips this frame by itself when it counts `stacklevel`: those of importlib's bootstrap."""
    filename = frame.f_code.co_filename
    return "importlib" in filename and "_bootstrap" in filename


def warn(message: str) -> None:
    """
    Warn with an `AeroSandboxFutureWarning` at the first line outside of AeroSandbox, of NumPy, pandas, and CasADi, and of Python's
    frozen modules, which is the line of the script to change. (The tests of AeroSandbox count as outside.)
    """
    frame, stacklevel = sys._getframe(1), 2
    while frame is not None and (
        is_inside(frame)
        or frame.f_globals.get("__name__", "").partition(".")[0] in _LIBRARIES
    ):
        frame = frame.f_back
        if frame is not None and not _is_skipped_by_warnings(frame):
            stacklevel += 1
    warnings.warn(message, AeroSandboxFutureWarning, stacklevel=stacklevel)


def items(x: Iterable) -> Iterator:
    """Iterate over `x`, also a vector of results of a batch, without the warning of `aerosandbox.common._Vector`."""
    if isinstance(x, list):
        return list.__iter__(x)
    if isinstance(x, tuple):
        return tuple.__iter__(x)
    return iter(x)
