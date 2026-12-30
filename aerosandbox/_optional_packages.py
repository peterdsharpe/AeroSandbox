import contextlib
from collections.abc import Generator
from typing import Literal


@contextlib.contextmanager
def optional_package(extra: Literal["full", "cad"] = "full") -> Generator[None]:
    """
    Say how to install AeroSandbox's optional packages if an import in this context fails.

    Parameters
    ----------
    extra : str
        The extra of AeroSandbox that installs the package, which the message names: "full" (the default, which
        includes "cad") or "cad", for CAD and manufacturing.

    Examples
    --------
    >>> with optional_package():
    ...     import plotly
    >>> with optional_package("cad"):
    ...     import cadquery
    """
    try:
        yield
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"{error}. This function needs this package, which a basic installation of AeroSandbox "
            f'does not include. To install it, run: pip install "aerosandbox[{extra}]"',
            name=error.name,
        ) from error
