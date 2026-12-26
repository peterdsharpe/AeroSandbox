"""
The warning for what AeroSandbox 5.0 changes: a script that runs without one runs on 5.0 with the same results, wherever
AeroSandbox 4 can tell.

To find each place in a script that 5.0 would refuse, turn these warnings into errors, with
`warnings.simplefilter("error", Version5Warning)`, or `pytest -W "error::aerosandbox._version5.Version5Warning"`.
"""

import sys
import warnings
from pathlib import Path


class Version5Warning(FutureWarning):
    """Something that works in AeroSandbox 4.6, but gives an error or another result in AeroSandbox 5.0."""


_PACKAGE = str(Path(__file__).parent)


def is_inside(frame) -> bool:
    """Whether a frame is of AeroSandbox or of Python's frozen modules. (The tests of AeroSandbox count as outside.)"""
    return frame.f_code.co_filename.startswith(
        "<frozen "  # Such as `abc`, which makes classes
    ) or (
        frame.f_code.co_filename.startswith(_PACKAGE)
        and not Path(frame.f_code.co_filename).name.startswith("test_")
    )


def warn(message: str) -> None:
    """
    Warn with a `Version5Warning` at the first line outside of AeroSandbox and of Python's frozen modules, which is the
    line of the script to change. (The tests of AeroSandbox count as outside.)
    """
    frame, stacklevel = sys._getframe(1), 2
    while frame is not None and is_inside(frame):
        frame, stacklevel = frame.f_back, stacklevel + 1
    warnings.warn(message, Version5Warning, stacklevel=stacklevel)
