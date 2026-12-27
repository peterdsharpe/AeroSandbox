"""
The curve of a smooth loft (`Wing(loft="smooth")`, `Fuselage(loft="smooth")`) through the cross-sections.

Each number of a cross-section's placement follows a cubic Hermite curve through the sections, on knots spaced by the
distances between their origins. The tangent at a section is that of the parabola through it and its two neighbours
(Bessel's tangent), so the curve is C1 and local: a point between sections i and i + 1 is a blend of sections i - 1 to
i + 2. The blend is linear in the sections' values, with weights that sum to 1 and are 1 and 0 at the sections, so the
curve passes through each section, and the weights are formulas of the distances, smooth in them: exact derivatives in
every array library, without a branch on a value.

An interval curves only if it has a length and neither of its sections is a crease. Where a curved interval meets a
straight one, it takes its direction (G1). At an end of the part (a tip, the root of a symmetric wing, or next to an
interval without length), the curved interval is the parabola through the end and its neighbour with the tangent there,
which is the parabola through the end and its two neighbours. A curved interval with two such ends is straight.
"""

import functools
from typing import Any, Callable, ParamSpec, Sequence, TypeVar

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Scalar

P = ParamSpec("P")
R = TypeVar("R")

PIECES = 4
"""
The straight pieces per interval of a smooth loft that the analyses see: a wing's CD in `AeroBuildup` changes by 1.2%
from 1 to 8 pieces, and 4 are within 0.1% of 8.
"""

# Gauss-Legendre quadrature on [0, 1] with 5 points, exact for polynomials up to degree 9
GAUSS_NODES, GAUSS_WEIGHTS = onp.polynomial.legendre.leggauss(5)
GAUSS_NODES, GAUSS_WEIGHTS = (GAUSS_NODES + 1) / 2, GAUSS_WEIGHTS / 2


def curved_intervals(
    creases: Sequence[bool], has_length: Sequence[bool]
) -> list[bool]:
    """Which intervals curve: those with a length, whose sections are not creases."""
    return [
        bool(length) and not (a or b)
        for a, b, length in zip(creases[:-1], creases[1:], has_length)
    ]


def _tangent(i, j, h, curved, has_length) -> dict | None:
    """
    The tangent at section j, an end of the curved interval i, as coefficients of the slopes of intervals (the change
    of a value over the interval, divided by its knot length); None at an end of the curve.
    """
    k = i - 1 if j == i else i + 1  # The interval on the other side of section j
    if not 0 <= k < len(curved):
        return None
    if curved[k]:  # Bessel's tangent
        return {i: h[k] / (h[i] + h[k]), k: h[i] / (h[i] + h[k])}
    if has_length[k]:  # The direction of the straight interval
        return {k: 1.0}
    return None


def weights(
    h: Sequence[Scalar],
    curved: Sequence[bool],
    has_length: Sequence[bool],
    i: int,
    u: "float | onp.ndarray",
    derivative: bool = False,
) -> dict[int, Scalar]:
    """
    The weights of the sections in the point of the curve at the fraction `u` of interval i (from section i to i + 1),
    as {section: weight}, or with `derivative`, those of its derivative by `u`. For an array of fractions, each weight
    is an array of them.

    Parameters
    ----------
    h : Sequence[Scalar]
        The knot length of each interval: the distance between the origins of its sections.
    curved : Sequence[bool]
        Which intervals curve; see `curved_intervals()`.
    has_length : Sequence[bool]
        Which intervals have a length.
    """
    if derivative:
        h00, h10, h01, h11 = 6 * u * u - 6 * u, 3 * u * u - 4 * u + 1, 6 * u - 6 * u * u, 3 * u * u - 2 * u
    else:
        h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
        h01, h11 = 3 * u**2 - 2 * u**3, u**3 - u**2
    if not curved[i]:
        return {i: -1.0, i + 1: 1.0} if derivative else {i: 1 - u, i + 1: u}
    start, end = (_tangent(i, j, h, curved, has_length) for j in (i, i + 1))
    if start is None:
        start = {i: 1.0} if end is None else _other_end_of_parabola(end, i)
    if end is None:
        end = start if start == {i: 1.0} else _other_end_of_parabola(start, i)
    w = {i: h00, i + 1: h01}
    for basis, tangent in ((h10, start), (h11, end)):
        for k, c in tangent.items():
            f = basis * c if k == i else basis * c * h[i] / h[k]
            w[k + 1] = w.get(k + 1, 0.0) + f
            w[k] = w.get(k, 0.0) - f
    return w


def _other_end_of_parabola(tangent: dict, i: int) -> dict:
    """The tangent at one end of interval i, if it is a parabola with `tangent` at the other: the mean is the slope."""
    other = {k: -c for k, c in tangent.items()}
    other[i] = other.get(i, 0.0) + 2.0
    return other


def blend(w: dict, values: Any):
    """The sum of the weights times the values of the sections; for arrays of weights, their axes lead."""
    total = 0.0
    for j, c in w.items():
        value = values[j]
        if np.ndim(c) and np.ndim(value):
            c = np.reshape(c, np.shape(c) + (1,) * np.ndim(value))
        total = total + c * value
    return total


def on_pieces(method: Callable[P, R]) -> Callable[P, R]:
    """For a smooth loft, the method of its straight pieces (`subdivide_sections(PIECES)`), which the analyses see."""

    name = getattr(method, "__name__")

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        part = args[0]
        if getattr(part, "loft", "straight") == "smooth":
            pieces = part.subdivide_sections(PIECES)  # ty: ignore[missing-attribute]
            return getattr(pieces, name)(*args[1:], **kwargs)
        return method(*args, **kwargs)

    return wrapper


def on_curve(method: Callable[P, R]) -> Callable[P, R]:
    """
    For the straight pieces of a placed smooth loft, the method of the smooth loft itself, which uses its curve; but
    the values by section (`_sectional=True`) are those of the pieces.
    """

    name = getattr(method, "__name__")

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        curve = getattr(args[0], "_curve", None)
        if curve is not None and not kwargs.get("_sectional", False):
            return getattr(curve, name)(*args[1:], **kwargs)
        return method(*args, **kwargs)

    return wrapper
