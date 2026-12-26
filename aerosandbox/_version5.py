"""Warnings about what works differently, or not at all, in AeroSandbox 5.0."""

import warnings


class Version5Warning(FutureWarning):
    """Something that works differently, or not at all, in AeroSandbox 5.0. The message says what to write instead."""


def warn(message: str, stacklevel: int = 2) -> None:
    """Warn with a `Version5Warning`. As in `warnings.warn()`, `stacklevel=2` names the line that called the caller."""
    warnings.warn(message, Version5Warning, stacklevel=stacklevel + 1)
