"""
The curve of a smooth loft (`Wing(loft="smooth")`, `Fuselage(loft="smooth")`) through the cross-sections.

Each number of a cross-section's placement follows a cubic Hermite curve through the sections, on knots spaced by the
distances between their origins. The tangent at a section is the mean of the slopes of the intervals on both sides,
each weighted by its squared length: m = (h_a^2 d_a + h_b^2 d_b) / (h_a^2 + h_b^2), with h the knot lengths and d the
slopes. On even knots, this is the central difference; next to an interval that shrinks to nothing (a step), it tends to
the other interval's own slope, so a step becomes a flat face, where each side ends in its own direction, by the same
formula in every library. The curve is C1 and local: a point between sections i and i + 1 is a blend of sections i - 1
to i + 2. The blend is linear in the sections' values, with weights that sum to 1 and are 1 and 0 at the sections, so
the curve passes through each section, and the weights are formulas of the squared distances, smooth in them: exact
derivatives in every array library, without a branch on a value.

An interval curves unless one of its sections is a crease. Where a curved interval meets a straight one, it takes its
direction (G1). At an end of the part (a tip, the root of a symmetric wing), the curved interval is the parabola through
the end and its neighbour with the tangent there. A curved interval with two such ends is straight.

The tangents enter as h * m, the knot length of the interval times the tangent, a blend of changes of the values whose
weights are at most 1. So for any spacing of the sections, also a step, the curve leaves the straight line between two
sections by at most (3 + sqrt(2)) / 8 < 0.552 of the range R of the values of the 4 sections around it. Proof: the
curve minus that line is h10(u) a + h11(u) b, where a and b are h * m at both ends minus the interval's own change, and
h10 = u (1 - u)^2, h11 = -u^2 (1 - u) are the Hermite basis functions of the tangents, so |h10| + |h11| = u (1 - u)
<= 1/4. And |a|, |b| <= (3 + sqrt(2)) / 2 R: inside, h * m minus the change is (h_i h_k dy_k - h_k^2 dy_i) / (h_i^2 +
h_k^2), at most (r + r^2) / (1 + r^2) <= (1 + sqrt(2)) / 2 times R with r = h_k / h_i; next to a straight interval, the
factor of its change is (h_i^2 + h_i h_k) / (h_i^2 + h_k^2) <= (1 + sqrt(2)) / 2, plus 1 for the interval's own change;
and at an end, a is minus the b of the other end.

The weights are smooth in the squared knot lengths, but the products h_i h_k are not, where a gap between sections
passes through zero (as |x| is not at 0): second derivatives jump there, and at a gap of exactly 0, the Hessians of JAX
and PyTorch are NaN, as they are for a straight loft. (Bessel's tangent, that
of the parabola through a section and its neighbours, is more accurate on uneven spacing, but unbounded next to a
step: a chord of 100 m from one of 1 m and 0.6 m, 1 mm apart.)
"""

import functools
from aerosandbox._callers import _user_stacklevel
import warnings
from typing import Any, Callable, ParamSpec, Sequence, TypeVar, cast

import numpy as onp

from aerosandbox import _renamed
import aerosandbox.numpy as np
from aerosandbox.geometry._common import nonzero, square_root
from aerosandbox.numpy.typing import Scalar

P = ParamSpec("P")
R = TypeVar("R")

PIECES = 4
"""
The straight pieces per interval of a smooth loft that the analyses see: a wing's CD in `AeroBuildup` changes by 1.2%
from 1 to 8 pieces, and 4 are within 0.1% of 8 (within 1e-6 of 16 for a blended winglet). An analysis's own
`spanwise_resolution` counts per interval of the curve, but at least this (see `Wing.subdivide_sections()`).
"""

# Gauss-Legendre quadrature on [0, 1] for the integrals along a curved section (span, areas, volume, mass, ...): with 16
# points, converged to rounding on winglets and fuselages (from 12 to 48 points, the volume and mass change by less
# than 1e-15; from 16 to 48, a fuselage's wetted area too, where 5 points were off by up to 2e-8)
GAUSS_NODES, GAUSS_WEIGHTS = onp.polynomial.legendre.leggauss(16)
GAUSS_NODES, GAUSS_WEIGHTS = (GAUSS_NODES + 1) / 2, GAUSS_WEIGHTS / 2


def curved_intervals(creases: Sequence[bool]) -> list[bool]:
    """Which intervals curve: those whose sections are not creases."""
    return [not (a or b) for a, b in zip(creases[:-1], creases[1:])]


def _tangent(i, j, h2, curved) -> dict | None:
    """
    The tangent at section j, an end of the curved interval i, times the knot length of interval i, as weights of the
    sections (on the change of a value, so that a step is bounded); None at an end of the part. `h2`: the squared knot
    length of each interval.
    """
    k = i - 1 if j == i else i + 1  # The interval on the other side of section j
    if not 0 <= k < len(curved):
        return None
    both = square_root(h2[i] * h2[k])  # The product of the two knot lengths
    total = nonzero(h2[i] + h2[k])
    if curved[k]:  # The slopes of both intervals, each weighted by its squared length
        tangent = {i + 1: h2[i] / total, i: -h2[i] / total}
        tangent[k + 1] = tangent.get(k + 1, 0.0) + both / total
        tangent[k] = tangent.get(k, 0.0) - both / total
        return tangent
    # The direction of the straight interval (G1), as fast as it is (C1) where it is as long or much longer
    f = (h2[i] + both) / total
    return {k + 1: f, k: -f}


def _other_end_of_parabola(tangent: dict, i: int) -> dict:
    """The tangent at one end of interval i, if it is a parabola with `tangent` at the other: the mean is the slope."""
    other = {k: -c for k, c in tangent.items()}
    other[i + 1] = other.get(i + 1, 0.0) + 2.0
    other[i] = other.get(i, 0.0) - 2.0
    return other


def weights(
    h2: Sequence[Scalar],
    curved: Sequence[bool],
    i: int,
    u: "float | onp.ndarray",
    derivative: int = 0,
) -> dict[int, Scalar]:
    """
    The weights of the sections in the point of the curve at the fraction `u` of interval i (from section i to i + 1),
    as {section: weight}, or with `derivative` (1, 2 or 3; True is 1), those of its derivative of that order by `u`.
    For an array of fractions, each weight is an array of them.

    Parameters
    ----------
    h2 : Sequence[Scalar]
        The squared knot length of each interval: the squared distance between the origins of its sections.
    curved : Sequence[bool]
        Which intervals curve; see `curved_intervals()`.
    """
    if not curved[i]:
        if derivative:
            return {i: -1.0, i + 1: 1.0} if derivative == 1 else {i: 0.0, i + 1: 0.0}
        return {i: 1 - u, i + 1: u}
    bases = hermite_bases(u, int(derivative))
    w: dict[int, Scalar] = {}
    for k, c in coefficients(h2, curved, i).items():
        for b in (0, 2, 1, 3):  # Those of the values first
            if not (isinstance(c[b], float) and c[b] == 0):
                w[k] = w.get(k, 0.0) + bases[b] * c[b]
    return w


def limited_curve(h2: Sequence[Scalar], curved: Sequence[bool], i: int, u: "float | onp.ndarray", values: Any,
                  derivative: int = 0):
    """
    A fuselage's exponent `shape` (`values`, one for each section) at the fractions `u` of the curved interval i, or
    its derivative of that order by `u` (up to 3): the cubic Hermite curve with the limited tangents of
    `limited_tangents()`, as a smooth wing's airfoils have. So it is C1 along the loft and in the values, a steady
    change stays steady, and it never leaves the range between the two values: the Hermite curve of the other numbers
    can leave it (by up to 0.55 of the range of 4 values), and where a shape jumps, it can pass through 1 or 0, which
    are no shape at all. (The smooth step, 3 u^2 - 2 u^3, is flat at each section: it made a staircase of a steady
    change.)
    """
    (m0, _), (m1, _) = limited_tangents(h2, curved, i, lambda j: values[j])
    h00, h10, h01, h11 = hermite_bases(u, derivative)
    return h00 * values[i] + h10 * m0 + h01 * values[i + 1] + h11 * m1


def limited_tangents(h2: Sequence[Scalar], curved: Sequence[bool], i: int, values: Callable, slopes: Callable | None = None):
    """
    The limited tangents at both ends of the curved interval i of a smooth wing's airfoils (each number of them times
    the chord: the chord itself, and the camber and half thickness at each x/c), times the knot length of the interval
    (as the Hermite basis functions h10 and h11 take them), as [(start, its slope), (end, its slope)]. `values(j)`: the
    numbers of cross-section j (arrays of any library); `slopes(j)`: their derivatives by another parameter (the angle
    of the airfoils' charts), whose derivatives the slopes are, or None (then the slopes are None).

    At a section between two intervals with changes d_i and d_k (knot lengths h_i, h_k; slopes a = d_i / h_i and
    b = d_k / h_k), the tangent is the loft's own (see the module: (h_i^2 a + h_k^2 b) / (h_i^2 + h_k^2), or next to a
    straight interval, its direction) times (4 a b / (a + b)^2)^3 where a b > 0, else zero. So it is the loft's own to
    the second order where a and b are near one another (exactly, where they are equal: a steady change stays steady,
    and a straight part straight), zero where the numbers turn (the curve never leaves the two values: it is within
    1.41 times the smaller slope times h, where monotonicity needs 3, Fritsch and Carlson's bound, for any spacing; 1.70
    next to a straight interval), and C2 in the values, as the cube makes it: the curve's derivative by the angle, and
    so the curve between the knots of a chart, is C1 in them too. Homogeneous of degree 1 and odd, so the tangent of
    a number times a fixed factor is the factor times its tangent (equal airfoils stay equal); and, as any such limit
    is, not differentiable where both changes are zero (there, its value is zero, and its derivative along each
    direction is the limit of that direction: so each partial derivative is there and finite, and PyTorch, JAX and
    CasADi give it). The mean that the brief of 2027-01-02 proposed for even spacing,
    8 a^2 b^2 / (a + b)^3, is this with the square: C1, but not C2. At an end, the parabola's, as the loft's own.
    """
    d_i = values(i + 1) - values(i)
    dd_i = None if slopes is None else slopes(i + 1) - slopes(i)

    def limited(d_k, dd_k, linear, d_linear, h_i, h_k):
        positive = d_i * d_k > 0
        D = d_i * h_k + d_k * h_i
        N = 4 * d_i * d_k * h_i * h_k
        r = np.where(positive, N / nonzero(D**2), 0.0)
        value = linear * r**3
        if slopes is None:
            return value, None
        assert dd_i is not None and dd_k is not None and d_linear is not None
        dD = dd_i * h_k + dd_k * h_i
        dN = 4 * h_i * h_k * (dd_i * d_k + d_i * dd_k)
        dr = np.where(positive, dN / nonzero(D**2) - 2 * N * dD / nonzero(D**3), 0.0)
        slope = d_linear * r**3 + linear * 3 * r**2 * dr
        ### Where both changes are zero (as the half thickness at a nose of one point): the limit of the direction
        N2, D2 = 4 * dd_i * dd_k * h_i * h_k, dd_i * h_k + dd_k * h_i
        r2 = np.where(dd_i * dd_k > 0, N2 / nonzero(D2**2), 0.0)
        return value, np.where((d_i == 0) & (d_k == 0), d_linear * r2**3, slope)

    def at(j: int):
        k = i - 1 if j == i else i + 1  # The interval on the other side of section j
        if not 0 <= k < len(curved):
            return None
        d_k = values(k + 1) - values(k)
        dd_k = None if slopes is None else slopes(k + 1) - slopes(k)
        h_i, h_k = square_root(h2[i]), square_root(h2[k])
        both = square_root(h2[i] * h2[k])
        total = nonzero(h2[i] + h2[k])
        if curved[k]:  # The loft's own: the slopes of both intervals, each weighted by its squared length
            linear = (h2[i] * d_i + both * d_k) / total
            d_linear = None if slopes is None else (h2[i] * dd_i + both * dd_k) / total
        else:  # The direction of the straight interval (G1)
            f = (h2[i] + both) / total
            linear, d_linear = f * d_k, None if slopes is None else f * dd_k
        return limited(d_k, dd_k, linear, d_linear, h_i, h_k)

    start, end = at(i), at(i + 1)
    if start is None and end is None:  # Both ends of the part: the line
        start = end = (d_i, dd_i)
    elif start is None:  # The parabola, with the other end's tangent
        start = (2 * d_i - end[0], None if dd_i is None else 2 * dd_i - end[1])
    elif end is None:
        end = (2 * d_i - start[0], None if dd_i is None else 2 * dd_i - start[1])
    return [start, end]


def hermite_bases(u, derivative: int = 0) -> tuple:
    """The cubic Hermite basis functions h00, h10, h01, h11 at `u`, or their derivatives of that order (up to 3)."""
    if derivative == 0:
        return 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, 3 * u**2 - 2 * u**3, u**3 - u**2
    if derivative == 1:
        return 6 * u * u - 6 * u, 3 * u * u - 4 * u + 1, 6 * u - 6 * u * u, 3 * u * u - 2 * u
    if derivative == 2:
        return 12 * u - 6, 6 * u - 4, 6 - 12 * u, 6 * u - 2
    one = 0 * u + 1
    return 12 * one, 6 * one, -12 * one, 6 * one


def coefficients(h2: Sequence[Scalar], curved: Sequence[bool], i: int) -> dict[int, list]:
    """
    The weights of the sections in the curve of interval i, as {section: [factors of h00, h10, h01, h11]}, the
    Hermite basis functions (see `hermite_bases()`). A straight interval is the line, in the same form.
    """
    line = {i + 1: 1.0, i: -1.0}
    if curved[i]:
        start, end = (_tangent(i, j, h2, curved) for j in (i, i + 1))
    else:
        start = end = line
    if start is None:
        start = line if end is None else _other_end_of_parabola(end, i)
    if end is None:
        end = line if start is line else _other_end_of_parabola(start, i)
    c: dict[int, list] = {i: [1.0, 0.0, 0.0, 0.0], i + 1: [0.0, 0.0, 1.0, 0.0]}
    for b, tangent in ((1, start), (3, end)):
        for k, factor in tangent.items():
            c.setdefault(k, [0.0, 0.0, 0.0, 0.0])
            c[k][b] = c[k][b] + factor
    return c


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
    the values by section (`per_section=True`) are those of the pieces. It takes `per_section`'s name of before 5.0,
    `_sectional`, with a `DeprecationWarning`, and names the options given by position.
    """

    name = getattr(method, "__name__")
    owner, rules = f"{getattr(method, '__qualname__')}()", _renamed.get_rules(method)

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        # Else, 4.6's `wing.volume(True)`, for `_sectional`, would get Python's error, which doesn't name `per_section`
        _renamed.check_arguments(owner, rules, args, {})
        if "_sectional" in kwargs:
            warnings.warn(
                f"{name}(): `_sectional` is now `per_section`. The old name works until version 6.",
                DeprecationWarning,
                stacklevel=_user_stacklevel(),
            )
            named = cast(dict[str, Any], kwargs)
            named["per_section"] = named.pop("_sectional")
        curve = getattr(args[0], "_curve", None)
        if curve is not None and not kwargs.get("per_section", False):
            return getattr(curve, name)(*args[1:], **kwargs)
        return method(*args, **kwargs)

    return wrapper


### The volume and mass of a curved body

# The moments of a cross-section that `section_integrals()` needs: the integrals of x^p z^q over its area
POWERS = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
# Gauss-Legendre quadrature on [0, 1] with 3 points, exact for polynomials up to degree 5
EDGE_NODES = onp.array([0.5 - 0.15**0.5, 0.5, 0.5 + 0.15**0.5])
EDGE_WEIGHTS = onp.array([5.0, 8.0, 5.0]) / 18


def cross(a: Any, b: Any) -> list:
    """The cross product of vectors given as lists of their 3 components (numbers, or arrays of any library)."""
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def dot(a: Any, b: Any):
    """The dot product of vectors given as lists of their 3 components."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def unit(a: Any, a1: Any) -> tuple[list, list]:
    """a / |a| and its derivative, from a and its derivative a1 (lists of 3 components)."""
    r = square_root(dot(a, a))
    n = [x / r for x in a]
    along = dot(n, a1)
    return n, [(x1 - x * along) / r for x, x1 in zip(n, a1)]


def outline_moments(samples, weights) -> list:
    """
    The integrals of x^p z^q (`POWERS`) over the area inside a curve, counterclockwise positive, from `samples` (4,
    node) of x, z and their derivatives along it at the nodes of a quadrature with these weights (see
    `_chart.samples()`): by Green's theorem, those of x^(p + 1) z^q / (p + 1) dz along it, exactly to rounding.
    """
    x, z, dz = samples[0], samples[1], samples[3]
    return [np.sum(weights * x ** (p + 1) * z**q * dz) / (p + 1) for p, q in POWERS]


def section_integrals(origin: Any, u_axis: Any, v_axis: Any, moments: Sequence, weights: Any) -> list:
    """
    The integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over the volume that a cross-section sweeps along t, at
    the nodes of a quadrature in t with these weights. Its points are P = O + x U + z V, with (x, z) in its outline,
    whose moments (`POWERS`) are `moments`; `origin`, `u_axis` and `v_axis` are each O, U or V and its derivative by
    t (lists of 3 components). By Reynolds' transport theorem, the integral of f over the volume grows along t by
    the integral of f(P) (dP/dt . N) over the cross-section, N = U x V, so by the moments up to the third order.
    """
    (p, p1), (u, u1), (v, v1) = origin, u_axis, v_axis
    m00, m10, m01, m20, m11, m02, m30, m21, m12, m03 = moments
    normal = cross(u, v)
    a, b, c = dot(p1, normal), dot(u1, normal), dot(v1, normal)
    g0 = a * m00 + b * m10 + c * m01
    gx, gz = a * m10 + b * m20 + c * m11, a * m01 + b * m11 + c * m02
    gxx, gxz, gzz = a * m20 + b * m30 + c * m21, a * m11 + b * m21 + c * m12, a * m02 + b * m12 + c * m03
    first = [p[k] * g0 + u[k] * gx + v[k] * gz for k in range(3)]
    second = [
        p[k] * p[l] * g0 + (p[k] * u[l] + u[k] * p[l]) * gx + (p[k] * v[l] + v[k] * p[l]) * gz
        + u[k] * u[l] * gxx + (u[k] * v[l] + v[k] * u[l]) * gxz + v[k] * v[l] * gzz
        for k, l in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))
    ]
    return [np.sum(weights * value) for value in (g0, *first, *second)]
