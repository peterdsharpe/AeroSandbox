"""
The one surface between two airfoils (Peter, 2027-01-01): a point at x/c on one airfoil runs straight (or along the curve
of a smooth loft) to the same x/c on the next, on each side (upper and lower), between that side's own leading edge (the
airfoil's point of the least x) and its own trailing edge (its end point). That is how AVL and XFLR5 interpolate, how
spars, hinge lines and ribs are drawn, and how Kulfan airfoils and the analyses blend. Volumes, mass properties,
sections, manufacturing, distances, meshes, closed surfaces and CAD all take the airfoils from here.

So each side of an airfoil is a curve of an angle a, from 0 at the leading edge to pi at the trailing edge, at
x/c = sin^2(a / 2) of the side, as in Kulfan's formula: x = x_le + (x_te - x_le) sin^2(a / 2), smooth also at the nose,
where its slope by x is infinite. Points of two airfoils at the same a lie at the same x/c of each.

- An airfoil of coordinates (`_PointsChart`): z is a cubic spline in a through its points, one through both sides and
  the leading edge (from a = -pi at the upper trailing edge to pi at the lower one, as its points run), with dz/da = 0
  at both trailing edges, where dx/da is 0 too (so a side that ends in a straight line ends so). The spline is C2, but
  where three points run monotonically in z, its tangent there is limited to 3 times the smaller slope of the two lines
  (Hyman's filter of the Fritsch-Carlson bound), and where a line is flat, its ends have no slope: so the curve never
  leaves the range of two points where the polygon runs monotonically through them, as at the hinge of a deflected
  flap; where the points are smooth, the limit is not reached, and the curve is the spline. A side that
  `Airfoil.repanel()`'s rule finds a polygon (a flat plate, a diamond) has z linear in x between its points. Points that
  repeat count once.
- Where two points (or more, in a row) have the least x (as in e297 and 43 more of the database, whose noses have no
  point), each side starts at its own, and a straight line joins them, as the trailing edge's corners; each side is
  then a spline of its own, with no curvature at the nose.
- A side that turns back in x (a hooked nose) has no x/c: its points are joined by straight lines, at the fraction
  sin^2(a / 2) of its length. Such an airfoil can be lofted with itself only; `Wing` says so where two different ones
  join (`_Chart.turns_back`).
- A Kulfan airfoil (`_KulfanChart`) is its own formula, in powers of sin(a / 2) and cos(a / 2).
- A blend of two airfoils (`_BlendChart`, of `Wing.subdivide_sections()`) is the same blend of their charts, at each a.
- An airfoil with a deflected control surface (`_DeflectedChart`, of drawings and exports) is its undeflected chart, with
  the points behind the hinge turned as `Airfoil.add_control_surface()` turns them.

Integrals over an outline (its area and moments, and the volumes and moments of lofts) are exact to rounding by
Gauss-Legendre quadrature on each interval between the points of all airfoils that are joined (`samples()`): z is a
cubic polynomial there, x a trigonometric one.
"""

import functools
from typing import Any, Sequence

import numpy as onp

import aerosandbox.numpy as np

# Gauss-Legendre quadrature on [0, 1] on each interval: 8 points are exact for polynomials up to degree 15, and for
# sin^2 to rounding on an interval of a of up to 0.4 (from 8 to 16 points, a wing's volume changes by less than 1e-15)
NODES, WEIGHTS = onp.polynomial.legendre.leggauss(8)
NODES, WEIGHTS = (NODES + 1) / 2, WEIGHTS / 2
# The trailing edge is a straight line: 3 points, exact up to degree 5
TE_NODES = onp.array([0.5 - 0.15**0.5, 0.5, 0.5 + 0.15**0.5])
TE_WEIGHTS = onp.array([5.0, 8.0, 5.0]) / 18
# The widest interval of a for quadrature: wider ones (of a Kulfan airfoil, or between few points) are split evenly. With
# 8 points on pi / 16, x = sin^2(a / 2) and its powers are exact to rounding (from pi / 16 to pi / 64, a wing's volume
# changes by less than 1e-15; 8 points on all of [0, pi] were 1e-8 off for a rectangular airfoil of 4 points)
WIDEST = onp.pi / 16
KULFAN_POINTS = 200  # The points of each side of a Kulfan airfoil, as `KulfanAirfoil.coordinates` has them


class _Chart:
    """The curve of an airfoil's sides, as functions of the angle a (see the module)."""

    name: str = ""
    turns_back: str | None = None  # "upper" or "lower", if that side turns back in x
    nose: bool = False  # Whether its sides start at two points (see `_PointsChart`)
    linear: Any = (False, False)  # Whether each side is a polygon, straight between its points

    def knots(self, side: int) -> onp.ndarray:
        """The angles of the airfoil's own points on a side (0 upper, 1 lower), from 0 to pi, as numbers."""
        raise NotImplementedError

    def intervals(self, side: int) -> onp.ndarray:
        """The angles between which the curve is smooth, from 0 to pi, as numbers: for quadrature."""
        return self.knots(side)

    def corners(self, side: int) -> onp.ndarray:
        """The angles where the curve's direction may jump (of a polygon, its points), as numbers."""
        return self.knots(side) if self.linear[side] else onp.array([0.0, onp.pi])

    def evaluate(self, side: int, a: onp.ndarray) -> tuple:
        """x, z and their derivatives by a at the angles `a` (numbers from 0 to pi), in the library of the airfoil."""
        raise NotImplementedError

    def key(self) -> tuple | None:
        """What the chart depends on, if that is numbers; None otherwise."""
        return None


def _bisect(knots: onp.ndarray, a: onp.ndarray) -> onp.ndarray:
    """The interval of the knots that each angle is in: at a knot, the one that starts there (the last: that ends)."""
    return onp.clip(onp.searchsorted(knots, a, side="right") - 1, 0, len(knots) - 2)


def _take(values, index: onp.ndarray):
    """values[index], for a vector of any library and indices of numbers."""
    return values[index] if np.library_of(values) is not None else onp.asarray(values)[index]


class _PointsChart(_Chart):
    """The chart of an airfoil of coordinates (see the module)."""

    def __init__(self, airfoil, coordinates):
        self.name = airfoil.name
        values = onp.asarray(coordinates if np.is_number(coordinates) else np.get_value(coordinates), dtype=float)
        if values.shape != tuple(np.shape(coordinates)) or not onp.all(onp.isfinite(values)):  # Traced, with no values
            raise NotImplementedError(
                f"The points of the airfoil '{self.name}' are traced (as by `jax.jit()`) or not finite, but its curve, which joins it to "
                "the next airfoil at the same x/c and gives volumes, distances and meshes, needs their values: where its "
                "leading edge is, and the x/c of its points. Give the points as numbers (and trace the wing's other "
                "numbers), or use a `KulfanAirfoil`, whose parameters can be traced, or leave out `jax.jit()` "
                "(`jax.grad()` alone works)."
            )
        kept = onp.concatenate([[True], onp.any(onp.diff(values, axis=0) != 0, axis=1)])  # Points that repeat, once
        if not kept.all():
            values = values[kept]
            coordinates = coordinates[onp.flatnonzero(kept)]
        if values[0, 0] == values[:, 0].min() or values[-1, 0] == values[:, 0].min():
            ### Points that start (or end) at the nose, round the loop: from the trailing edge (the most x) on, as 4.6 read
            ### them (its points once: a loop that is closed has its first point again at the end)
            n = len(values) - int(len(values) > 1 and bool(onp.all(values[0] == values[-1])))
            k = int(onp.argmax(values[:n, 0]))
            order = onp.concatenate([onp.arange(k, n), onp.arange(0, k + 1)])
            values, coordinates = values[order], coordinates[order]
        least = onp.flatnonzero(values[:, 0] == values[:, 0].min())
        first, last = int(least[0]), int(least[-1])  # Where points next to each other have the least x (as e297)
        if first == 0 or last == len(values) - 1 or last - first != len(least) - 1:
            raise ValueError(
                f"The airfoil '{self.name}' has no upper or no lower side: its points of the least x are "
                f"{least.tolist()} of {len(values)}. Give its points from the upper trailing edge over the leading edge "
                "to the lower trailing edge (or round the loop from the leading edge), each side once."
            )
        numbers = np.is_number(coordinates)
        x, z = coordinates[:, 0], coordinates[:, 1]
        sides = [onp.arange(first, -1, -1), onp.arange(last, len(values))]  # Each from its own leading edge
        self.nose = last > first  # Whether its sides start at two points, joined by a straight line
        self.x_le = x[first]
        self.x_te = [x[s[-1]] for s in sides]
        self.turns_back = next(
            (name for name, s in zip(("upper", "lower"), sides) if onp.any(onp.diff(values[s, 0]) <= 0)), None
        )
        self.linear = [False, False]
        ### The parameter of each side: x/c, or the fraction of its length where it turns back
        if self.turns_back is None:
            fractions = [(x[s] - self.x_le) / (x[s[-1]] - self.x_le) for s in sides]
            fraction_values = [(values[s, 0] - values[first, 0]) / (values[s[-1], 0] - values[first, 0]) for s in sides]
        else:
            fractions, fraction_values = [], []
            for s in sides:
                steps = [np.linalg.norm(coordinates[s[k + 1]] - coordinates[s[k]]) for k in range(len(s) - 1)]
                lengths = np.concatenate([np.zeros(1), np.cumsum(np.stack(steps))])
                fractions.append(lengths / lengths[-1])
                v = onp.concatenate([[0.0], onp.cumsum(onp.linalg.norm(onp.diff(values[s], axis=0), axis=1))])
                fraction_values.append(v / v[-1])
        self.fractions = fractions  # (Their first is 0, their last 1)
        self._knots = [2 * onp.arcsin(onp.sqrt(onp.clip(f, 0, 1))) for f in fraction_values]
        self.x, self.z = [x[s] for s in sides], [z[s] for s in sides]
        if numbers:
            self.angles = self._knots
        else:  # In the library of the points: formulas of them (numbers where the x are)
            self.angles = [
                np.concatenate([np.zeros(1), 2 * np.arcsin(f[1:-1] ** 0.5), onp.pi * np.ones(1)]) if not np.is_number(f) else k
                for f, k in zip(fractions, self._knots)
            ]
        ### The tangents dz/da: of one spline through both sides, in a from -pi (upper) to pi (lower); at a nose of
        ### two points, of a spline of each side, with no curvature at the nose
        n = len(sides[0])
        if not self.nose:
            angles = np.concatenate([-np.flip(self.angles[0], axis=0), self.angles[1][1:]])
            slopes = _spline_slopes(angles, np.concatenate([np.flip(self.z[0], axis=0), self.z[1][1:]]))
            self.slopes = [-np.flip(slopes[:n], axis=0), slopes[n - 1 :]]
        else:
            self.slopes = [_spline_slopes(a, zs, natural_start=True) for a, zs in zip(self.angles, self.z)]
        if self.turns_back is None:  # Sides that are polygons
            self.linear = self._polygons(values, sides)
        self._key = ("points", values.shape, values.tobytes()) if numbers else None

    def _polygons(self, values: onp.ndarray, sides: list) -> list[bool]:
        """
        Whether each side is a polygon, by the rule of `Airfoil.repanel()`: where the cubic spline through its points by
        their length along the side (with a vertical tangent at the leading edge, and no curvature at the trailing
        edge) leaves the straight lines between them by more than 1% of the side's length, at 100 points spaced as
        np.cosspace along it. The airfoils of the database stay below 0.6%; a plate or a diamond is above 6%. In NumPy.
        """
        result = []
        for s in sides:
            points = values[s]  # From the leading edge
            lengths = onp.concatenate([[0.0], onp.cumsum(onp.hypot(*onp.diff(points, axis=0).T))])
            total = lengths[-1]
            if not total > 0:
                result.append(True)
                continue
            at = total * (1 - onp.cos(onp.linspace(0, onp.pi, 100))) / 2
            k = _bisect(lengths, at)
            h = onp.diff(lengths)
            u = ((at - lengths[k]) / h[k])[:, None]
            slopes = onp.stack(
                [onp.asarray(_spline_slopes_of_library(list(lengths), list(points[:, c]), "clamped", v, "natural"), dtype=float)
                 for c, v in ((0, 0.0), (1, -1.0 if s[-1] > s[0] else 1.0))],
                axis=1,
            )  # At the nose, the tangent (0, 1) of the upper side, (0, -1) of the lower one
            h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, 3 * u**2 - 2 * u**3, u**3 - u**2
            spline = h00 * points[k] + h10 * h[k, None] * slopes[k] + h01 * points[k + 1] + h11 * h[k, None] * slopes[k + 1]
            lines = points[k] + u * (points[k + 1] - points[k])
            result.append(bool(onp.max(onp.hypot(*(spline - lines).T)) > 0.01 * total))
        return result

    def knots(self, side: int) -> onp.ndarray:
        return self._knots[side]

    def key(self) -> tuple | None:
        return self._key

    def evaluate(self, side: int, a: onp.ndarray) -> tuple:
        knots = self._knots[side]
        k = _bisect(knots, a)
        s2, s1 = onp.sin(a / 2) ** 2, onp.sin(a) / 2  # x/c (or the fraction of the length), and its slope by a
        f0, f1 = (_take(self.fractions[side], k + i) for i in (0, 1))
        z0, z1 = (_take(self.z[side], k + i) for i in (0, 1))
        if self.turns_back is not None:  # Straight lines, by the fraction of the length
            x0, x1 = (_take(self.x[side], k + i) for i in (0, 1))
            u = (s2 - f0) / (f1 - f0)
            u1 = s1 / (f1 - f0)
            return x0 + u * (x1 - x0), z0 + u * (z1 - z0), u1 * (x1 - x0), u1 * (z1 - z0)
        span = self.x_te[side] - self.x_le
        x, dx = self.x_le + span * s2, span * s1
        if self.linear[side]:  # Linear in x
            u = (s2 - f0) / (f1 - f0)
            return x, z0 + u * (z1 - z0), dx, s1 / (f1 - f0) * (z1 - z0)
        a0, a1 = (_take(self.angles[side], k + i) for i in (0, 1))
        m0, m1 = (_take(self.slopes[side], k + i) for i in (0, 1))
        h = a1 - a0
        u = (a - a0) / h
        h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, 3 * u**2 - 2 * u**3, u**3 - u**2
        d00, d10, d01, d11 = 6 * u**2 - 6 * u, 3 * u**2 - 4 * u + 1, 6 * u - 6 * u**2, 3 * u**2 - 2 * u
        z = h00 * z0 + h10 * h * m0 + h01 * z1 + h11 * h * m1
        dz = (d00 * z0 + d01 * z1) / h + d10 * m0 + d11 * m1
        return x, z, dx, dz


def _spline_slopes(angles, z, natural_start: bool = False):
    """
    The slopes dz/da at the knots of the cubic spline through (angles, z) with slope 0 at the end (and the start, unless
    `natural_start`: there, no curvature), limited where the points run monotonically (see the module).
    """
    numbers = np.is_number(angles) and np.is_number(z)
    if numbers:  # (Without SciPy, whose import takes a second)
        angles, z = onp.asarray(angles, float), onp.asarray(z, float)
        slopes = onp.array(_spline_slopes_of_library(list(angles), list(z), "natural" if natural_start else "clamped"), dtype=float)
    else:
        slopes = _spline_slopes_of_library(angles, z, "natural" if natural_start else "clamped")
    h = angles[1:] - angles[:-1]
    d = (z[1:] - z[:-1]) / h
    before, after = d[:-1], d[1:]
    inner = slopes[1:-1]
    sign = np.where(after > 0, 1.0, -1.0)
    limit = 3 * np.minimum(np.abs(before), np.abs(after))
    limited = sign * np.minimum(np.maximum(sign * inner, 0.0), limit)
    inner = np.where(before * after > 0, limited, np.where(before * after == 0, 0.0, inner))
    start = slopes[:1]
    if natural_start:  # Also limited, as if the line before were the first one
        sign = np.where(d[:1] > 0, 1.0, -1.0)
        start = sign * np.minimum(np.maximum(sign * start, 0.0), 3 * np.abs(d[:1]))
    if numbers:
        return onp.concatenate([start if natural_start else [0.0], inner, [0.0]])
    return np.concatenate([start if natural_start else np.zeros(1), inner, np.zeros(1)])


def _spline_slopes_of_library(t, y, start: str = "clamped", start_slope=0.0, end: str = "clamped", end_slope=0.0):
    """
    The slopes at the knots t of the cubic spline through y, in the library of the inputs (by Thomas' algorithm), with
    at each end a given slope ("clamped") or no curvature ("natural").
    """
    n = np.length(y)
    h = [t[i + 1] - t[i] for i in range(n - 1)]
    d = [(y[i + 1] - y[i]) / h[i] for i in range(n - 1)]
    # Rows: m_0 = start_slope, or 2 m_0 + m_1 = 3 d_0; for i = 1 .. n - 2,
    # h_i m_(i-1) + 2 (h_(i-1) + h_i) m_i + h_(i-1) m_(i+1) = 3 (h_i d_(i-1) + h_(i-1) d_i); and m_(n-1) = end_slope, or
    # m_(n-2) + 2 m_(n-1) = 3 d_(n-2)
    if start == "natural":
        c_prime, r_prime = [0.5 + 0 * h[0]], [1.5 * d[0]]
    else:
        c_prime, r_prime = [0 * h[0]], [start_slope + 0 * d[0]]
    for i in range(1, n - 1):
        lower, diagonal, upper = h[i], 2 * (h[i - 1] + h[i]), h[i - 1]
        rhs = 3 * (h[i] * d[i - 1] + h[i - 1] * d[i])
        diagonal = diagonal - lower * c_prime[-1]
        c_prime.append(upper / diagonal)
        r_prime.append((rhs - lower * r_prime[-1]) / diagonal)
    m = [0 * y[0]] * n
    if end == "natural":
        m[n - 1] = (3 * d[n - 2] - r_prime[n - 2]) / (2 - c_prime[n - 2])
    else:
        m[n - 1] = end_slope + 0 * y[0]
    for i in range(n - 2, -1, -1):
        m[i] = r_prime[i] - c_prime[i] * m[i + 1]
    return np.stack(m)


class _KulfanChart(_Chart):
    """The chart of a Kulfan airfoil: its formula, at x/c = sin^2(a / 2)."""

    def __init__(self, airfoil):
        from scipy.special import comb

        self.name = airfoil.name
        self.weights = (airfoil.upper_weights, airfoil.lower_weights)
        self.leading_edge_weight, self.te_thickness = airfoil.leading_edge_weight, airfoil.TE_thickness
        self.n1, self.n2 = airfoil.N1, airfoil.N2
        self.terms = []
        for weights, sign in ((airfoil.upper_weights, 1), (airfoil.lower_weights, -1)):
            n = np.length(weights)
            exponents = [(2 * (j + airfoil.N1), 2 * (n - 1 - j + airfoil.N2)) for j in range(n)]
            factors = [weights[j] * comb(n - 1, j) for j in range(n)]
            exponents += [(2.0, 0.0), (2.0, 2 * n + 1.0)]  # x TE / 2; x (1 - x)^(n + 1/2), the leading edge's
            factors += [sign * airfoil.TE_thickness / 2, airfoil.leading_edge_weight]
            self.terms.append((onp.array(exponents, dtype=float).T, factors))
        from aerosandbox.geometry.wing import _airfoil_key

        self._key = _airfoil_key(airfoil)

    def knots(self, side: int) -> onp.ndarray:
        return onp.linspace(0, onp.pi, KULFAN_POINTS)

    def intervals(self, side: int) -> onp.ndarray:
        return onp.array([0.0, onp.pi])

    def key(self) -> tuple | None:
        return self._key

    def evaluate(self, side: int, a: onp.ndarray) -> tuple:
        (p, q), factors = self.terms[side]
        s, c = onp.sin(a / 2)[:, None], onp.cos(a / 2)[:, None]
        with onp.errstate(all="ignore"):
            power = onp.where(s > 0, s, 1) ** p * onp.where(c > 0, c, 1) ** q
            power = onp.where((s > 0) | (p == 0), power, 0) * onp.where((c > 0) | (q == 0), 1, 0)
            slope = power * (p / 2 * c / onp.where(s > 0, s, 1) - q / 2 * s / onp.where(c > 0, c, 1))
        slope = onp.where(onp.isfinite(slope), slope, 0.0)  # At the ends, which quadrature never reaches
        z = sum(f * power[:, j] for j, f in enumerate(factors))
        dz = sum(f * slope[:, j] for j, f in enumerate(factors))
        return onp.sin(a / 2) ** 2, z, onp.sin(a) / 2, dz


class _BlendChart(_Chart):
    """The chart of a blend of two airfoils, with `fraction` of the second: the same blend of theirs at each a."""

    def __init__(self, first: _Chart, second: _Chart, fraction, name: str):
        self.charts, self.fraction, self.name = (first, second), fraction, name
        self.turns_back = first.turns_back or second.turns_back
        self.nose = first.nose or second.nose
        self.linear = tuple(a or b for a, b in zip(first.linear, second.linear))

    def knots(self, side: int) -> onp.ndarray:
        return onp.union1d(*(c.knots(side) for c in self.charts))

    def intervals(self, side: int) -> onp.ndarray:
        return onp.union1d(*(c.intervals(side) for c in self.charts))

    def corners(self, side: int) -> onp.ndarray:
        return onp.union1d(*(c.corners(side) for c in self.charts))

    def key(self) -> tuple | None:
        keys = [c.key() for c in self.charts]
        if None in keys or not np.is_number(self.fraction):
            return None
        return ("blend", *keys, onp.asarray(self.fraction, float).tobytes())

    def evaluate(self, side: int, a: onp.ndarray) -> tuple:
        first, second = (c.evaluate(side, a) for c in self.charts)
        return tuple(p + self.fraction * (q - p) for p, q in zip(first, second))


class _SumChart(_Chart):
    """
    The chart of a cross-section of a smooth wing's curve between two airfoils (`Wing.subdivide_sections()`): the sum of
    its 4 shapes' charts (the two airfoils and the two tangents, `tangent_charts()`), each times its share, at each a.
    """

    def __init__(self, charts: Sequence[_Chart], shares: Sequence, name: str):
        self.charts, self.shares, self.name = list(charts), list(shares), name
        self.turns_back = None
        self.nose = any(c.nose for c in charts)
        self.linear = tuple(any(c.linear[side] for c in charts) for side in (0, 1))

    def knots(self, side: int) -> onp.ndarray:
        return union_knots(self.charts, side)

    def intervals(self, side: int) -> onp.ndarray:
        return union_knots(self.charts, side, intervals=True)

    def corners(self, side: int) -> onp.ndarray:
        return functools.reduce(onp.union1d, [c.corners(side) for c in self.charts])

    def key(self) -> tuple | None:
        keys = [c.key() for c in self.charts]
        if None in keys or not np.is_number(self.shares):
            return None
        return ("sum", *keys, onp.asarray(self.shares, float).tobytes())

    def evaluate(self, side: int, a: onp.ndarray) -> tuple:
        parts = [c.evaluate(side, a) for c in self.charts]
        return tuple(sum(f * p[k] for f, p in zip(self.shares, parts)) for k in range(4))


class _TangentChart(_PointsChart):
    """
    The tangent of a smooth wing's airfoils at a cross-section, along the curve (`tangent_charts()`): at each x/c of a
    side, the limited tangent (`_loft.limited_tangents()`) of the camber and the half thickness of the airfoils around,
    times their chords, [m] times the knot length. Its value and its derivative by a are those of the airfoils' at their
    points (the union of their knots), and between them, the cubic Hermite curve in a through those (linear in sin^2
    where a side of one is a polygon), as a `_PointsChart` is; x is the same tangent of x_le and x_te.
    """

    def __init__(self, name, knots, z, slopes, x_le, x_te, linear, nose):
        self.name, self.turns_back, self.nose, self.linear = name, None, nose, list(linear)
        self.x_le, self.x_te = x_le, list(x_te)
        self._knots = self.angles = list(knots)
        self.fractions = [onp.sin(k / 2) ** 2 for k in knots]
        self.x = [x_le + (t - x_le) * f for t, f in zip(x_te, self.fractions)]
        self.z, self.slopes = list(z), list(slopes)
        values = [x_le, *x_te, *z, *slopes]
        self._key = None
        if np.is_number(values):
            self._key = ("tangent", tuple(linear), nose, *(onp.asarray(k, float).tobytes() for k in knots),
                         *(onp.asarray(v, float).tobytes() for v in values))


def tangent_charts(charts: Sequence[_Chart], chords: Sequence, h2: Sequence, curved: Sequence[bool], i: int, name: str):
    """
    The charts of the tangents (`_TangentChart`) at both ends of the curved interval i of a smooth wing of these charts
    and chords (one of each cross-section), as `_loft.limited_tangents()` takes them: each [m] times the knot length.
    At the union of the knots of both sides of the airfoils around (sections i - 1 to i + 2), where each airfoil's
    curve is evaluated on both sides, for the camber and the half thickness at that x/c: so both sides are exact there.
    """
    from aerosandbox.geometry._loft import limited_tangents

    around = range(max(i - 1, 0), min(i + 3, len(charts)))
    if any(charts[j].turns_back for j in around):
        side = next(charts[j] for j in around if charts[j].turns_back)
        raise ValueError(
            f"The {side.turns_back} side of the airfoil '{side.name}' turns back in x, so it has no x/c: a smooth wing "
            "can't join it to a different airfoil. Fit it as a Kulfan airfoil (`airfoil.to_kulfan_airfoil()`)."
        )
    ends = {j: [charts[j].evaluate(s, onp.array([0.0, onp.pi])) for s in (0, 1)] for j in around}
    x_le = limited_tangents(h2, curved, i, lambda j: chords[j] * ends[j][0][0][0])
    x_te = [
        limited_tangents(h2, curved, i, lambda j: chords[j] * (ends[j][0][0][1] + sign * ends[j][1][0][1]) / 2)
        for sign in (1, -1)
    ]
    z, slopes = [[], []], [[], []]
    near = [charts[j] for j in around]
    at = onp.union1d(union_knots(near, 0), union_knots(near, 1))  # Of both sides, so that both are exact at each
    knots = [at, at]
    values = {j: [charts[j].evaluate(s, at) for s in (0, 1)] for j in around}
    parts = []
    for sign in (1, -1):  # The camber, and the half thickness
        parts.append(limited_tangents(
            h2, curved, i,
            lambda j: chords[j] * (values[j][0][1] + sign * values[j][1][1]) / 2,
            lambda j: chords[j] * (values[j][0][3] + sign * values[j][1][3]) / 2,
        ))
    for side, sign in ((0, 1), (1, -1)):
        for end in (0, 1):
            z[side].append(parts[0][end][0] + sign * parts[1][end][0])
            slopes[side].append(parts[0][end][1] + sign * parts[1][end][1])
    linear = [any(charts[j].linear[side] for j in around) for side in (0, 1)]
    nose = any(charts[j].nose for j in around)
    return [
        _TangentChart(
            f"{name}, tangent at {i + end}", knots, [z[0][end], z[1][end]], [slopes[0][end], slopes[1][end]],
            x_le[end][0], [x_te[0][end][0] + x_te[1][end][0], x_te[0][end][0] - x_te[1][end][0]], linear, nose,
        )
        for end in (0, 1)
    ]


class _DeflectedChart(_Chart):
    """
    The chart of an airfoil with deflected control surfaces, for drawings and exports: that of the undeflected one, with
    the points turned as `Airfoil.add_control_surface()` turns them (`deflections`: (hinge x, hinge z, degrees), from
    back to front), then scaled by `scale` about the leading edge's origin.
    """

    def __init__(self, chart: _Chart, deflections: list, scale, name: str):
        self.chart, self.deflections, self.scale, self.name = chart, deflections, scale, name
        self._hinge_angles: dict = {}
        self.turns_back = chart.turns_back
        self.nose = chart.nose
        self.linear = chart.linear

    def _hinges(self, side: int) -> onp.ndarray:
        """The angles where the side passes into a turned part, a corner (by bisection of where it is turned)."""
        if side in self._hinge_angles:
            return self._hinge_angles[side]
        found = []
        for hinge_x, hinge_z, degrees in self.deflections:
            if not (np.is_number(hinge_x) and np.is_number(hinge_z) and np.is_number(degrees)):
                continue
            half = onp.radians(float(degrees)) / 2

            def behind(a):
                x, z, _, _ = self.chart.evaluate(side, onp.atleast_1d(a))
                return float(onp.asarray(x - hinge_x)[0]) * onp.cos(half) + float(onp.asarray(z - hinge_z)[0]) * onp.sin(half) > 0

            low, high = 0.0, onp.pi
            if behind(low) or not behind(high):
                continue
            for _ in range(60):
                middle = (low + high) / 2
                low, high = (low, middle) if behind(middle) else (middle, high)
            found.append(high)
        self._hinge_angles[side] = onp.array(found)
        return self._hinge_angles[side]

    def knots(self, side: int) -> onp.ndarray:
        return onp.union1d(self.chart.knots(side), self._hinges(side))

    def intervals(self, side: int) -> onp.ndarray:
        return onp.union1d(self.chart.intervals(side), self._hinges(side))

    def corners(self, side: int) -> onp.ndarray:
        return onp.union1d(self.chart.corners(side), self._hinges(side))

    def evaluate(self, side: int, a: onp.ndarray) -> tuple:
        x, z, dx, dz = self.chart.evaluate(side, a)
        for hinge_x, hinge_z, degrees in self.deflections:
            cos, sin = np.cosd(degrees), np.sind(degrees)
            turned = (hinge_x + (x - hinge_x) * cos + (z - hinge_z) * sin, hinge_z - (x - hinge_x) * sin + (z - hinge_z) * cos)
            behind = (turned[0] - hinge_x) * np.cosd(degrees / 2) - (turned[1] - hinge_z) * np.sind(degrees / 2) > 0
            x, z, dx, dz = (
                np.where(behind, turned[0], x), np.where(behind, turned[1], z),
                np.where(behind, dx * cos + dz * sin, dx), np.where(behind, -dx * sin + dz * cos, dz),
            )
        return tuple(v * self.scale for v in (x, z, dx, dz))


_CHARTS: dict = {}  # Charts of numbers, by their keys (the most recently used last)


def chart_of(airfoil) -> _Chart:
    """The chart of an airfoil (see the module), kept while it is of numbers."""
    from aerosandbox.geometry.airfoil import KulfanAirfoil
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _VariableBlend
    from aerosandbox.geometry.wing import _AirfoilOfLoft, _DeflectedAirfoil, _airfoil_key

    if getattr(airfoil, "_sum_chart", None) is not None:  # Of a smooth wing's curve (`Wing.subdivide_sections()`)
        return airfoil._sum_chart
    if isinstance(airfoil, (_AirfoilOfLoft, _VariableBlend)):
        first, second = (chart_of(a) for a in airfoil._airfoils)
        return _BlendChart(first, second, airfoil._blend_fraction, airfoil.name)
    if isinstance(airfoil, _DeflectedAirfoil):
        return _DeflectedChart(chart_of(airfoil._undeflected), airfoil._deflections, airfoil._scale, airfoil.name)
    key = _airfoil_key(airfoil)
    if key is not None and key in _CHARTS:
        _CHARTS[key] = _CHARTS.pop(key)
        return _CHARTS[key]
    if isinstance(airfoil, KulfanAirfoil):
        chart: _Chart = _KulfanChart(airfoil)
    else:
        coordinates = airfoil.coordinates
        if coordinates is None:
            raise ValueError(f"The airfoil '{airfoil.name}' has no coordinates.")
        chart = _PointsChart(airfoil, coordinates)
    if key is not None:
        _CHARTS[key] = chart
        while len(_CHARTS) > 256:
            _CHARTS.pop(next(iter(_CHARTS)))
    return chart


def union_knots(charts: Sequence[_Chart], side: int, intervals: bool = False) -> onp.ndarray:
    """The union of the charts' knots (or `intervals`) on a side, from 0 to pi."""
    parts = [c.intervals(side) if intervals else c.knots(side) for c in charts]
    return functools.reduce(onp.union1d, parts[1:], parts[0])


def outline(chart: _Chart, upper: onp.ndarray, lower: onp.ndarray, nose: bool = False):
    """
    The points (point, 2) of a chart at these angles of each side (from 0 to pi), as an airfoil's points run: from the
    upper trailing edge over the leading edge to the lower trailing edge. The leading edge once, or with `nose`, that of
    each side (which differ at a nose of two points, see `_PointsChart`).
    """
    (xu, zu, _, _), (xl, zl, _, _) = chart.evaluate(0, upper[::-1]), chart.evaluate(1, lower if nose else lower[1:])
    return np.stack([np.concatenate([xu, xl]), np.concatenate([zu, zl])], axis=1)


def has_nose(charts: Sequence[_Chart]) -> bool:
    """Whether a chart has a nose of two points, so that the outlines of all have the leading edge of each side."""
    return any(c.nose for c in charts)


def outlines(charts: Sequence[_Chart]) -> list:
    """The points of the charts at the union of their knots: points at the same x/c, which correspond."""
    upper, lower = (union_knots(charts, side) for side in (0, 1))
    nose = has_nose(charts)
    return [outline(c, upper, lower, nose) for c in charts]


def spaced_angles(n_points_per_side: int, spacing_function_per_side=np.cosspace) -> onp.ndarray:
    """
    The angles (numbers) of `n_points_per_side` points on each side at the x/c `spacing_function_per_side(0, 1, n)`, as
    `KulfanAirfoil.to_airfoil()` has them (np.cosspace: evenly in a, so dense at the nose), the same on every airfoil
    whatever its shape, so also in a batch.
    """
    fractions = onp.clip(onp.asarray(spacing_function_per_side(0, 1, n_points_per_side), dtype=float), 0, 1)
    angles = 2 * onp.arcsin(onp.sqrt(fractions))
    angles[0], angles[-1] = 0.0, onp.pi
    return angles


def spaced(charts: Sequence[_Chart], n_points_per_side: int, spacing_function_per_side=np.cosspace) -> list:
    """The points of the charts at the angles of `spaced_angles()`: the same x/c on every airfoil, for meshes."""
    angles = spaced_angles(n_points_per_side, spacing_function_per_side)
    nose = has_nose(charts)
    return [outline(chart, angles, angles, nose) for chart in charts]


def samples(charts: Sequence[_Chart]) -> tuple[list, onp.ndarray]:
    """
    For quadrature over the outlines of charts that are joined: for each chart, x, z and their derivatives by the
    parameter along the outline, counterclockwise (from the upper trailing edge to the leading edge, along the line of
    a nose of two points, to the lower trailing edge, and along the trailing edge back), at the same nodes for all
    (Gauss-Legendre on each interval between all their knots, and on both lines), as a list of 4 arrays (node,); and
    the weights (node,). So the integral of f(x, z) dz (as in Green's theorem) is sum(weights * f(x, z) * dz).
    """
    parts: list[list] = [[] for _ in charts]
    weights = []
    ends = [[chart.evaluate(side, onp.array([0.0, onp.pi])) for side in (0, 1)] for chart in charts]

    def line(part, start, end):
        (x0, z0), (x1, z1) = start, end
        s = TE_NODES
        part.append((x0 + s * (x1 - x0), z0 + s * (z1 - z0), 0 * s + (x1 - x0), 0 * s + (z1 - z0)))

    for side in (0, 1):
        breaks = union_knots(charts, side, intervals=True)
        pieces = onp.maximum(onp.ceil(onp.diff(breaks) / WIDEST - 1e-9), 1).astype(int)  # Each split evenly
        breaks = onp.concatenate(
            [b + (e - b) * onp.arange(k) / k for b, e, k in zip(breaks[:-1], breaks[1:], pieces)] + [breaks[-1:]]
        )
        a = (breaks[:-1, None] + NODES[None, :] * onp.diff(breaks)[:, None]).ravel()
        w = (onp.diff(breaks)[:, None] * WEIGHTS[None, :]).ravel()
        if side == 0:  # Counterclockwise: from the trailing edge to the leading edge, against a
            a, w = a[::-1], w[::-1]
        weights.append(w)
        for part, chart, end in zip(parts, charts, ends):
            x, z, dx, dz = chart.evaluate(side, a)
            part.append((x, z, -dx, -dz) if side == 0 else (x, z, dx, dz))
            if side == 0:  # The nose's line, of zero length where it is one point
                (xu, zu, _, _), (xl, zl, _, _) = end
                line(part, (xu[0], zu[0]), (xl[0], zl[0]))
        if side == 0:
            weights.append(TE_WEIGHTS)
    weights.append(TE_WEIGHTS)
    for part, end in zip(parts, ends):
        (xu, zu, _, _), (xl, zl, _, _) = end
        line(part, (xl[1], zl[1]), (xu[1], zu[1]))
    joined = [[np.concatenate([p[k] for p in part]) for k in range(4)] for part in parts]
    return joined, onp.concatenate(weights)
