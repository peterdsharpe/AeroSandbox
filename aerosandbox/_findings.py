"""
The one type of a finding, for the reports that look at a design: `mfg.check()` (whose checks say where the parts don't
fit the design's own model) and `asb.review()` (what a colleague would point at). Both import it from here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# The checks of `mfg.check()` (its `CHECKS`)
_MfgCheck = Literal["valid geometry", "tolerance", "inside the skin", "interference", "sizing model", "can't be cut",
                    "too thin", "structure's wing", "film bridges"]  # fmt: skip
# What `asb.review()` finds (see there)
_ReviewCheck = Literal["sides cross", "almost no chord", "chord beyond the span", "chord grows outboard", "hinge bends",
                       "sharp nose", "wavy side", "outside the skin", "references", "unstable", "analyses disagree",
                       "needs more throw than it has"]  # fmt: skip


@dataclass(frozen=True)
class Finding:
    """
    Where a part does not fit the design's own model, or is worth a look, and by how much.

    Experimental: its names, arguments and results may change in any 5.x release.

    Attributes
    ----------
    part : str
        The part: a volume's name (" (mirror)" for a mirror twin), a wing's, or a structure's; or the airplane's.
    check : str
        The check that found it, one of `mfg.CHECKS`, or what `asb.review()` found, such as "chord grows outboard".
    what : str
        What failed, or what is worth a look, with its numbers in mm and degrees.
    amount : float
        By how much, in `unit`.
    unit : str
        "mm", "mm^2" or "mm^3", or for `asb.review()` also "deg", or "" for a number without a unit.
    size : float
        The amount relative to the part's own size, by which `asb.review()` ranks what is not surely wrong; 0 if none.
    data : dict[str, Any]
        What a program needs to act on it without reading `what`, in SI units, for `asb.review()`: where (the index of
        the wing in `airplane.wings`, "wing"; the "path" of the part in `airplane.parts`, such as (2,) for
        `airplane.parts[2]`, which a program can change; a list of its cross-sections, "xsecs"; a list of states of the
        batch, "states", as tuples), and the numbers it compares, such as "chords" [m] (see `asb.review()`). Empty for
        `mfg.check()`.
    """

    part: str
    check: _MfgCheck | _ReviewCheck
    what: str
    amount: float
    unit: Literal["mm", "mm^2", "mm^3", "deg", ""]
    size: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.part}: {self.what} ({self.check})"
