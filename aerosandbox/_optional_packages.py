import contextlib


@contextlib.contextmanager
def optional_package():
    """
    Say how to install AeroSandbox's optional packages if an import in this context fails.

    Examples
    --------
    >>> with optional_package():
    ...     import plotly
    """
    try:
        yield
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"{error}. This function needs this package, which a basic installation of AeroSandbox "
            'does not include. To install it, run: pip install "aerosandbox[full]"',
            name=error.name,
        ) from error
