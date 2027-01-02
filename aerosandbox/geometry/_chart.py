"""
The one surface between two airfoils (Peter, 2027-01-01): a point at x/c on one airfoil runs straight (or along the curve
of a smooth loft) to the same x/c on the next, on each side (upper and lower), between that side's own leading edge (the
airfoil's nose, where x is least) and its own trailing edge (its end point). That is how AVL and XFLR5 interpolate, how
spars, hinge lines and ribs are drawn, and how Kulfan airfoils and the analyses blend. Volumes, mass properties,
sections, manufacturing, distances, meshes, closed surfaces and CAD all take the airfoils from here.

So each side of an airfoil is a curve of an angle a, from 0 at the leading edge to pi at the trailing edge, at
x/c = sin^2(a / 2) of the side, as in Kulfan's formula: x = x_le + (x_te - x_le) sin^2(a / 2), smooth also at the nose,
where its slope by x is infinite. Points of two airfoils at the same a lie at the same x/c of each.

- An airfoil of coordinates (`_PointsChart`): z is a cubic spline in a through its points, one through both sides and
  the leading edge (from a = -pi at the upper trailing edge to pi at the lower one, as its points run), with dz/da = 0
  at both trailing edges, where dx/da is 0 too (so a side that ends in a straight line ends so). Its leading edge is
  the least x of the parabola through the point of the least x and its two neighbors (`_PointsChart._through_the_nose()`):
  the nose of a cambered airfoil is between two points, where the spline passes a = 0 smoothly. The spline is C2 and,
  for the points' x, linear in their z (Peter, 2027-01-02: no limiter of its slopes, which had kinks in the points),
  but at corners that it would round off beyond the points, as a flap's hinge drawn into them (`_corners_of()`), where it is broken, with no curvature on either side. These choices, with the nose and
  the polygons, are made by the points' values: for unknowns of an `Opti`, at its initial guess, held, with a warning
  where the solution would choose otherwise (a flap drawn across the rule's threshold steps its area, 4.8e-4 c^2
  for e423 at 36.75 degrees). Over the
  2,174 airfoils of the database, it goes at most 5.0e-4 of the chord beyond two points where the 4 around run
  monotonically (4.6.2's spline by length: 5.6e-4), and 15 of them have a corner. A side that `Airfoil.repanel()`'s
  rule finds a polygon (a flat plate, a diamond) has z linear in x between its points, from the point of the least x.
  Points that repeat count once.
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
            k = n - 1 - int(onp.argmax(values[:n, 0][::-1]))  # The last of the most x: an open trailing edge's upper point
            step = onp.abs(values[k] - values[k - 1])  # From the point before: a side, or the face of an open edge
            order = onp.concatenate([onp.arange(k, n), onp.arange(0, k + int(step[0] >= step[1]))])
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
        self._order = (first, last)  # With the sides that are polygons and the corners: its choices (`_choices()`)
        self._corner_points: list = []
        self.x_le = x[first]
        self.x_te = [x[s[-1]] for s in sides]
        self.turns_back = next(
            (name for name, s in zip(("upper", "lower"), sides) if onp.any(onp.diff(values[s, 0]) <= 0)), None
        )
        self.linear = [False, False]
        if self.turns_back is None:  # Sides that are polygons
            self.linear = [is_polygon(values[s], upper=k == 0) for k, s in enumerate(sides)]
        if (not self.nose and self.turns_back is None and not any(self.linear)
                and values[first - 1, 1] > values[first, 1] > values[first + 1, 1]):
            self._through_the_nose(values, x, z, first, numbers)
            self._key = ("points", values.shape, values.tobytes()) if numbers else None
            return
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
        ### two points, of a spline of each side, with no curvature at the nose; broken at corners (`_corners_of()`)
        n = len(sides[0])
        if not self.nose:
            angles = np.concatenate([-np.flip(self.angles[0], axis=0), self.angles[1][1:]])
            knots = onp.concatenate([-self._knots[0][::-1], self._knots[1][1:]])
            corners = _corners_of(values, knots, [first - 1, first, first + 1])
            self._corner_points.append(tuple(corners))
            zs = np.concatenate([np.flip(self.z[0], axis=0), self.z[1][1:]])
            after, before = _spline_slopes(angles, zs, False, corners)
            self.slopes = [-np.flip(before[:n], axis=0), after[n - 1 :]]
            self.slopes_before = [-np.flip(after[:n], axis=0), before[n - 1 :]]
            self._corners = _corner_knots(corners, self._knots, first)
        else:
            self.slopes, self.slopes_before, self._corners = [], [], []
            for s, a, zs, k in zip(sides, self.angles, self.z, self._knots):
                corners = _corners_of(values[s], k, [0, 1], natural_start=True)
                self._corner_points.append(tuple(corners))
                after, before = _spline_slopes(a, zs, True, corners)
                self.slopes.append(after)
                self.slopes_before.append(before)
                self._corners.append(_corner_knots(corners, [k, k], 0)[1])
        self._key = ("points", values.shape, values.tobytes()) if numbers else None

    def _choices(self) -> tuple:
        """What its points' values decide: the points of the least x, the sides that are polygons, and the corners."""
        return self._order, tuple(self.linear), tuple(self._corner_points)

    def _through_the_nose(self, values: onp.ndarray, x, z, first: int, numbers: bool) -> None:
        """
        The chart of a smooth airfoil whose nose is one point of the least x: its leading edge x0 is the least x of the
        parabola through that point and its two neighbors (by their distances: x and z quadratic in the length s
        along their lines), in closed form, smooth in them; each point is at the angle a of
        x - x0 = (x_te - x0) sin^2(a / 2) of its side, and z is one cubic spline in a through all (from -pi at the
        upper trailing edge to pi at the lower one), which passes the nose at a = 0 smoothly, between two points,
        where each side starts at the spline's point there. The point of the least x is on the side of the parabola's
        vertex s0 that it is on, at the signed angle -2 arcsin(sqrt(alpha / (x_te - x0)) s0) of the parabola
        x - x0 = alpha (s - s0)^2: smooth through the vertex too. (The least sampled x as the nose put a corner into
        z(a) where the nose of a cambered airfoil is between two points, which the spline bulged round: NACA 23012 of 33
        points a side was 2.5e-3 of the chord off.)
        """
        n_points = len(values)
        near = [first - 1, first, first + 1]

        def vertex(xs, zs):  # Of x = x_m + b s + alpha s^2 through the three points, s from the middle one
            s = [-((xs[1] - xs[0]) ** 2 + (zs[1] - zs[0]) ** 2) ** 0.5, 0.0 * zs[1],
                 ((xs[2] - xs[1]) ** 2 + (zs[2] - zs[1]) ** 2) ** 0.5]
            d_before = (xs[1] - xs[0]) / (s[1] - s[0])
            d_after = (xs[2] - xs[1]) / (s[2] - s[1])
            alpha = (d_after - d_before) / (s[2] - s[0])
            b = d_before + alpha * (s[1] - s[0])
            return xs[1] - b**2 / (4 * alpha), -b / (2 * alpha), alpha  # x0, s0, alpha

        x0_value, s0_value, alpha_value = vertex(values[near, 0], values[near, 1])
        x0, s0, alpha = (x0_value, s0_value, alpha_value) if numbers else vertex([x[i] for i in near], [z[i] for i in near])
        on_upper = bool(s0_value >= 0)  # The side of the point of the least x (at the vertex: it starts both)
        at_vertex = bool(s0_value == 0)
        side_of = (onp.arange(n_points) > (first if on_upper else first - 1)).astype(int)  # 0 upper, 1 lower
        spans_value = onp.array([values[0, 0] - x0_value, values[-1, 0] - x0_value])[side_of]
        theta_values = onp.where(side_of == 0, -1.0, 1.0) * 2 * onp.arcsin(
            onp.sqrt(onp.clip((values[:, 0] - x0_value) / spans_value, 0, 1)))
        theta_values[first] = -2 * onp.arcsin(onp.clip((alpha_value / spans_value[first]) ** 0.5 * s0_value, -1, 1))
        theta_values[0], theta_values[-1] = -onp.pi, onp.pi
        self.x_le = x0
        self.x_te = [x[0], x[n_points - 1]]
        if numbers:
            theta = theta_values
        else:  # In the library of the points (the trailing edges at -pi and pi, numbers)
            spans = [self.x_te[0] - x0, self.x_te[1] - x0]
            parts = []
            for i in range(n_points):
                if i in (0, n_points - 1):
                    parts.append(theta_values[i] + 0 * x0)
                elif i == first:
                    parts.append(-2 * np.arcsin((alpha / spans[side_of[i]]) ** 0.5 * s0))
                else:
                    parts.append((2.0 * side_of[i] - 1) * 2 * np.arcsin(((x[i] - x0) / spans[side_of[i]]) ** 0.5))
            theta = np.stack(parts)
        corners = _corners_of(values, theta_values, near)
        self._corner_points.append(tuple(corners))
        after, before = _spline_slopes(theta, z, False, corners)
        ### Each side from its nose (at the vertex, the point of the least x; else the spline at a = 0, inserted), with
        ### the knots, x, z and dz/da after and before each (of the upper side, by a = -theta)
        upper = onp.arange(first if on_upper else first - 1, -1, -1)
        lower = onp.arange(first if at_vertex or not on_upper else first + 1, n_points)
        if at_vertex:
            heads = [None, None]
        else:
            j = int(upper[0])  # The interval of a = 0: from the upper side's first point to the lower one's
            h = theta[j + 1] - theta[j]
            u = -theta[j] / h
            h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, 3 * u**2 - 2 * u**3, u**3 - u**2
            d00, d10, d01, d11 = 6 * u**2 - 6 * u, 3 * u**2 - 4 * u + 1, 6 * u - 6 * u**2, 3 * u**2 - 2 * u
            z_le = h00 * z[j] + h10 * h * after[j] + h01 * z[j + 1] + h11 * h * before[j + 1]
            m_le = (d00 * z[j] + d01 * z[j + 1]) / h + d10 * after[j] + d11 * before[j + 1]
            zero = 0 * theta[0]
            heads = [(x0, z_le, -m_le, -m_le, zero), (x0, z_le, m_le, m_le, zero)]
        self._knots, self.angles, self.x, self.z, self.slopes, self.slopes_before = [], [], [], [], [], []
        for order, sign, head in ((upper, -1.0, heads[0]), (lower, 1.0, heads[1])):
            ### Along the upper side, a runs against theta: the slope after a knot is that before it in theta
            ahead, behind = (before, after) if sign < 0 else (after, before)
            columns = [x[order], z[order], sign * ahead[order], sign * behind[order], sign * theta[order]]
            knots = sign * theta_values[order]
            if head is not None:
                columns = [np.concatenate([np.stack([h]), c]) for h, c in zip(head, columns)]
                knots = onp.concatenate([[0.0], knots])
            self._knots.append(knots)
            self.x.append(columns[0])
            self.z.append(columns[1])
            self.slopes.append(columns[2])
            self.slopes_before.append(columns[3])
            self.angles.append(knots if numbers else columns[4])
        self.fractions = [onp.sin(k / 2) ** 2 for k in self._knots]  # (Used for polygons, which these are not)
        self._corners = [onp.union1d(onp.abs(theta_values[[k for k in corners if side_of[k] == s]]), [0.0, onp.pi])
                         for s in (0, 1)]

    def knots(self, side: int) -> onp.ndarray:
        return self._knots[side]

    def corners(self, side: int) -> onp.ndarray:
        return self._knots[side] if self.linear[side] else self._corners[side]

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
        m0, m1 = _take(self.slopes[side], k), _take(self.slopes_before[side], k + 1)
        h = a1 - a0
        u = (a - a0) / h
        h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, 3 * u**2 - 2 * u**3, u**3 - u**2
        d00, d10, d01, d11 = 6 * u**2 - 6 * u, 3 * u**2 - 4 * u + 1, 6 * u - 6 * u**2, 3 * u**2 - 2 * u
        z = h00 * z0 + h10 * h * m0 + h01 * z1 + h11 * h * m1
        dz = (d00 * z0 + d01 * z1) / h + d10 * m0 + d11 * m1
        return x, z, dx, dz


def is_polygon(points: onp.ndarray, upper: bool) -> bool:
    """
    Whether a side of an airfoil (points (point, 2) from its leading edge, numbers) is a polygon, such as a flat plate's
    or a diamond's: the rule of `Airfoil.repanel()` and of the charts. Where the cubic spline through its points by
    their length along the side (with the vertical tangent (0, 1) at the leading edge of the upper side, (0, -1) of the
    lower one, and no curvature at the trailing edge) leaves the straight lines between them by more than 1% of the
    side's length, at 100 points spaced as np.cosspace along it. The airfoils of the database stay below 0.6%; a plate
    or a diamond is above 6%.
    """
    lengths = onp.concatenate([[0.0], onp.cumsum(onp.hypot(*onp.diff(points, axis=0).T))])
    total = lengths[-1]
    if not total > 0:
        return True
    at = total * (1 - onp.cos(onp.linspace(0, onp.pi, 100))) / 2
    k = _bisect(lengths, at)
    h = onp.diff(lengths)
    u = ((at - lengths[k]) / h[k])[:, None]
    slopes = onp.stack(
        [onp.asarray(_spline_slopes_of_library(list(lengths), list(points[:, c]), "clamped", v, "natural"), dtype=float)
         for c, v in ((0, 0.0), (1, 1.0 if upper else -1.0))],
        axis=1,
    )
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, 3 * u**2 - 2 * u**3, u**3 - u**2
    spline = h00 * points[k] + h10 * h[k, None] * slopes[k] + h01 * points[k + 1] + h11 * h[k, None] * slopes[k + 1]
    lines = points[k] + u * (points[k + 1] - points[k])
    return bool(onp.max(onp.hypot(*(spline - lines).T)) > 0.01 * total)


def _corners_of(points: onp.ndarray, angles: onp.ndarray, smooth: Sequence[int] = (),
                natural_start: bool = False) -> list[int]:
    """
    Where the polygon of points (point, 2), as they run, has a corner that the spline in a through them (at these
    `angles`, numbers) rounds off beyond the points (held choices, by the values): a point, as a flap's hinge drawn
    into the points, whose turn departs from the smooth curve's (the mean of the turns two points on either side) by
    more than those of its neighbors together, and whose neighbors leave more than half of that departure (a bump of
    one point turns the curve back at its neighbors: naca2412 with a point moved by 1e-4 of the chord had corners
    otherwise); and next to which the spline leaves the range of two points where the 4 around run monotonically (so
    a corner that the spline rounds within its points stays round). Of the 2,174 airfoils of the database, 15 have one
    (17 in all). `smooth`: points that are none (those at the nose). `natural_start`: of the spline, as
    `_spline_slopes()` has it.
    """
    steps = onp.diff(points, axis=0)
    lengths = onp.hypot(*steps.T)
    if len(points) < 7 or not onp.all(lengths > 0):
        return []
    direction = onp.arctan2(steps[:, 1], steps[:, 0])
    turns = (onp.diff(direction) + onp.pi) % (2 * onp.pi) - onp.pi  # At points 1 .. n - 2, counterclockwise positive
    turn = onp.concatenate([[onp.nan], turns, [onp.nan]])
    skip = set(int(k) for k in smooth)
    n = len(points)
    at_points = []
    for k in range(3, n - 3):
        if k in skip:
            continue
        base = (turn[k - 2] + turn[k + 2]) / 2  # The smooth curve's turn at a point, from those beyond
        spike = turn[k] - base
        kept = onp.sign(spike) * (turn[k - 1] + turn[k] + turn[k + 1] - 3 * base)  # Of it, the turn that stays
        if abs(spike) > abs(turn[k - 1] - base) + abs(turn[k + 1] - base) and kept > abs(spike) / 2:
            at_points.append(k)
    if not at_points:
        return []
    ### Where the spline without breaks leaves the range of an interval's points, with the 4 around monotonic: where
    ### the Hermite cubic of slopes alpha, beta (in units of the interval's own) is not monotonic
    z = points[:, 1]
    slopes = _spline_slopes(angles, z, natural_start)[0]
    d = onp.diff(z) / onp.diff(angles)
    with onp.errstate(all="ignore"):
        alpha, beta = slopes[:-1] / d, slopes[1:] / d
        a2, a1 = 3 * alpha + 3 * beta - 6, 6 - 4 * alpha - 2 * beta  # y'(u) = a2 u^2 + a1 u + alpha
        vertex = -a1 / (2 * a2)
        dips = (a2 > 0) & (vertex > 0) & (vertex < 1) & (alpha - a1**2 / (4 * a2) < 0)
        leaves = (alpha < 0) | (beta < 0) | dips
    monotonic = onp.zeros(n - 1, bool)
    monotonic[1:-1] = (d[:-2] * d[1:-1] > 0) & (d[1:-1] * d[2:] > 0)
    bad = set(onp.flatnonzero(leaves & monotonic).tolist())
    return [k for k in at_points if {k - 1, k} & bad]


def _corner_knots(corners: list[int], knots: list, first: int) -> list[onp.ndarray]:
    """
    The angles of each side where the curve's direction may jump: its ends, and the knots of `_corners_of()`'s corners
    (points as they run, of which `first` is at the nose, the first knot of both sides).
    """
    breaks = sorted(set(corners))
    upper = [knots[0][first - k] for k in breaks if k <= first]
    lower = [knots[1][k - first] for k in breaks if k >= first]
    return [onp.union1d(onp.asarray(side, float), [0.0, onp.pi]) for side in (upper, lower)]


def _spline_slopes(angles, z, natural_start: bool = False, corners: Sequence[int] = ()):
    """
    The slopes dz/da at the knots of the cubic spline through (angles, z) with slope 0 at the end (and the start, unless
    `natural_start`: there, no curvature), as (after, before) each knot: of the interval that starts there, and of the
    one that ends there. They differ only at `corners` (knots where the spline is broken, with no curvature at either
    side). Without these, the curve is linear in z, C2 and the spline's own.
    """
    numbers = np.is_number(angles) and np.is_number(z)
    n = np.length(z)
    breaks = sorted({0, n - 1} | set(corners))
    after: list = [None] * n
    before: list = [None] * n
    for b0, b1 in zip(breaks[:-1], breaks[1:]):
        start = "natural" if (b0 > 0 or natural_start) else "clamped"
        end = "natural" if b1 < n - 1 else "clamped"
        t, y = angles[b0 : b1 + 1], z[b0 : b1 + 1]
        if numbers:  # (Without SciPy, whose import takes a second)
            slopes = onp.array(_spline_slopes_of_library(list(onp.asarray(t, float)), list(onp.asarray(y, float)), start,
                                                         end=end), dtype=float)
        else:
            slopes = _spline_slopes_of_library(t, y, start, end=end)
        for k in range(b0, b1 + 1):
            if k < b1:
                after[k] = slopes[k - b0]
            if k > b0:
                before[k] = slopes[k - b0]
    after[n - 1], before[0] = before[n - 1], after[0]
    if numbers:
        return onp.array(after, dtype=float), onp.array(before, dtype=float)
    return np.stack(after), np.stack(before)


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
    """
    The chart of a Kulfan airfoil: its formula, at x/c = sin^2(a / 2). With a `chord` (of the tangents of a smooth wing
    of Kulfan airfoils, `Wing._curve_shapes()`), x = chord sin^2(a / 2), and the parameters are [m] too.
    """

    def __init__(self, airfoil, chord=None):
        from scipy.special import comb

        self.name = airfoil.name
        self.chord = 1.0 if chord is None else chord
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
        if chord is not None:
            self._key = None if self._key is None or not np.is_number(chord) else (
                "chord", self._key, onp.asarray(chord, float).tobytes())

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
        return self.chord * onp.sin(a / 2) ** 2, z, self.chord * onp.sin(a) / 2, dz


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

    def __init__(self, name, knots, z, slopes, x_le, x_te, linear, nose, slopes_before=None, corners=None):
        self.name, self.turns_back, self.nose, self.linear = name, None, nose, list(linear)
        self.x_le, self.x_te = x_le, list(x_te)
        self._knots = self.angles = list(knots)
        self.fractions = [onp.sin(k / 2) ** 2 for k in knots]
        self.x = [x_le + (t - x_le) * f for t, f in zip(x_te, self.fractions)]
        self.z, self.slopes = list(z), list(slopes)
        self.slopes_before = self.slopes if slopes_before is None else list(slopes_before)
        self._corners = [onp.array([0.0, onp.pi])] * 2 if corners is None else list(corners)
        values = [x_le, *x_te, *z, *slopes, *self.slopes_before]
        self._key = None
        if np.is_number(values):
            self._key = ("tangent", tuple(linear), nose, *(onp.asarray(k, float).tobytes() for k in knots),
                         *(onp.asarray(v, float).tobytes() for v in values))


def tangent_charts(charts: Sequence[_Chart], chords: Sequence, h2: Sequence, curved: Sequence[bool], i: int, name: str):
    """
    The charts of the tangents (`_TangentChart`) at both ends of the curved interval i of a smooth wing of these charts
    and chords (one of each cross-section), as `_loft.limited_tangents()` takes them: each [m] times the knot length.
    At the union of the knots of both sides of the section's two airfoils (i and i + 1), where each airfoil around
    (sections i - 1 to i + 2) is evaluated on both sides, for the camber and the half thickness at that x/c: so both
    sides are exact there (and on each side of its corners). Of Kulfan airfoils, `Wing._curve_shapes()` has the
    tangents of their parameters instead.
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
    ### At the union of the points of both sides of the section's two airfoils (where each airfoil around is evaluated
    ### on both sides, for the camber and the half thickness at that x/c), so that both sides are exact there; and where
    ### the curves of those have corners there, with their slopes on both sides of them
    linear = [any(charts[j].linear[side] for j in around) for side in (0, 1)]
    nose = any(charts[j].nose for j in around)
    own = [charts[i], charts[i + 1]]
    at = onp.union1d(union_knots(own, 0), union_knots(own, 1))
    corners = []
    for side in (0, 1):
        breaks = functools.reduce(onp.union1d, [charts[j].corners(side) for j in around])
        corners.append(onp.union1d(at[onp.isin(at, breaks)], [0.0, onp.pi]) if not linear[side] else at)
    grids = [at, onp.nextafter(at, 0.0)] if any(len(c) > 2 for c, l in zip(corners, linear) if not l) else [at]
    found = []  # Of each grid: (camber, half thickness) at both ends, each (value, slope)
    for grid in grids:
        values = {j: [charts[j].evaluate(s, grid) for s in (0, 1)] for j in around}
        found.append([
            limited_tangents(
                h2, curved, i,
                lambda j: chords[j] * (values[j][0][1] + sign * values[j][1][1]) / 2,
                lambda j: chords[j] * (values[j][0][3] + sign * values[j][1][3]) / 2,
            )
            for sign in (1, -1)
        ])
    z, slopes, before = [[], []], [[], []], [[], []]
    for side, sign in ((0, 1), (1, -1)):
        for end in (0, 1):
            (camber, half), (camber_before, half_before) = found[0], found[-1]
            z[side].append(camber[end][0] + sign * half[end][0])
            slopes[side].append(camber[end][1] + sign * half[end][1])
            before[side].append(camber_before[end][1] + sign * half_before[end][1])
    return [
        _TangentChart(
            f"{name}, tangent at {i + end}", [at, at], [z[0][end], z[1][end]], [slopes[0][end], slopes[1][end]],
            x_le[end][0], [x_te[0][end][0] + x_te[1][end][0], x_te[0][end][0] - x_te[1][end][0]], linear, nose,
            [before[0][end], before[1][end]], corners,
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
        coordinates = airfoil._known_coordinates()  # (Its error, which says why, if it has none)
        from aerosandbox.numpy._dispatch import hold

        chart = _PointsChart(airfoil, coordinates)
        if np.library_of(coordinates) == "unsolved":  # Its choices held while an optimizer moves the points: it warns
            hold(  # if they change (as a corner that the curve breaks at, a step of 4.8e-4 c^2 in a flap's area)
                lambda values: _PointsChart(airfoil, onp.asarray(values, dtype=float))._choices(),
                coordinates,
                message=f"where the curve of the airfoil '{airfoil.name}' has its nose, corners and straight sides",
            )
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
