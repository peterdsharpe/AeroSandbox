"""
The one type of AeroSandbox's reports: a dictionary of results that prints as readable text, such as
`sol.sensitivity_report()` and `asb.review()`. Both import it from here.
"""

from __future__ import annotations


class _Report(dict):
    """
    A dictionary of results that is shown as readable text, both by `print()` and at an interactive prompt.
    """

    def __init__(self, text: str, /, **results):  # Positional: a result may be named "text"
        super().__init__(**results)
        self._text = text

    def __repr__(self) -> str:
        return self._text
