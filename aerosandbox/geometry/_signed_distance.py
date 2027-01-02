"""
Signed distances from points to the surfaces of wings and fuselages: negative inside, in meters.

A part is a loft: closed curves in the planes of its cross-sections, joined by straight lines between the points with
the same parameter on two neighbors (as in `mesh_body()`), with flat faces at its ends and at steps. The distance is
that to the closest point of this surface, exactly. It is found in two stages:

1. With the values of the inputs only, in NumPy: each point is compared with samples of each patch of the surface,
   Newton's method finds the closest point on each patch, and the closest one of all counts. The sign: whether the
   point is inside the outline of the surface in its plane (`_inside()`: of a fuselage, `_StraightOutlines` and
   `_CurvedOutlines`; of a wing, `_AirfoilOutlines`), by itself, not by the normals at its closest point.
2. With the inputs themselves, in their library: one more step of Newton's method from that point. It does not change
   the value, but gives it the first and second derivatives of the true distance, by the implicit function theorem.
   So the search in 1. needs no derivatives.

A patch lies between two neighboring cross-sections, and between the ends of a piece of their curves: a function of a
parameter, with derivatives in closed form (`_Airfoils`, `_Superellipses`).

In a smooth loft (`loft="smooth"`), a patch between two cross-sections where the loft curves is not ruled: it is the
surface that the loft's straight pieces approach, with the cross-sections placed, turned and sized along the curve
(`_Curve`). Its points are a function P(p, t) of the parameter and of the fraction t between the cross-sections, with
derivatives in closed form, too. The search in 1. runs on straight pieces of it, with a rigorous bound of how far the
two are apart, and Newton's method then runs in (p, t) on the curved surface from each piece that can hold the
closest point (`_curved_candidates()`); the last step in `_closest()` adds the curvature in t.
"""

import threading
from typing import Callable

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.geometry._common import nonzero, square_root
from aerosandbox.numpy._dispatch import _precision, convert_like

# Samples of each patch for the first guess: so many that each piece has one closest point between two samples
_SAMPLES = 24
# Where a step, or the bracket, is this small relative to the bracket of the samples, Newton's method has converged:
# some hundred times the precision of float64, which rounding errors of the distance's derivatives reach
_CONVERGED = 1e-13
# Its steps, at most: each one bisects the bracket or is at most half the step before it (see `_search()`). So after
# `_HALVINGS` bisections, the bracket is smaller than `_CONVERGED`; and after each, at most that many steps follow
# before one is smaller than it
_HALVINGS = int(onp.ceil(-onp.log2(_CONVERGED)))
_STEPS = (_HALVINGS + 1) ** 2
# Numbers of the search's largest arrays per block of points, about: points times patches times (data + samples)
_BLOCK = 2**22


def _dot(a, b):
    return np.sum(a * b, axis=-1)


### Curves. Each gives, for an array `data` (..., numbers) of each end of a patch, and a parameter (...), the
### coordinates u and v in the plane of the cross-section, with their first and second derivatives by the parameter.


def _monomials(coefficients, exponents, angle):
    """
    Return sum(coefficients * sin(angle / 2) ** a * cos(angle / 2) ** b) and its first and second derivatives by angle.

    `exponents` is an array (2, term) of integers a and b; `coefficients` (..., term); `angle` (...), from 0 to pi.
    """
    a, b = exponents
    s, c = np.sin(angle / 2)[..., None], np.cos(angle / 2)[..., None]

    def term(
        da, db
    ):  # s ** (a + da) * c ** (b + db). A negative exponent comes only with a factor of zero.
        return s ** onp.maximum(a + da, 0) * c ** onp.maximum(b + db, 0)

    first = a / 2 * term(-1, 1) - b / 2 * term(1, -1)
    second = (
        a * (a - 1) / 4 * term(-2, 2)
        - (a * (b + 1) + b * (a + 1)) / 4 * term(0, 0)
        + b * (b - 1) / 4 * term(2, -2)
    )
    return tuple(np.sum(coefficients * t, axis=-1) for t in (term(0, 0), first, second))


def _raise_order(weights, n: int) -> list:
    """Weights of the same polynomial (in Bernstein form), with the Bernstein polynomials of order n - 1."""
    from scipy.special import comb

    m = np.length(weights) - 1
    return [
        sum(
            weights[i] * comb(m, i) * comb(n - 1 - m, j - i) / comb(n - 1, j)
            for i in range(max(0, j - (n - 1 - m)), min(m, j) + 1)
        )
        for j in range(n)
    ]


class _Airfoils:
    """
    The airfoils of a wing, in three pieces: the upper side, the lower side, and the trailing edge.

    On each side, the parameter is the angle a of the airfoils' charts (`aerosandbox.geometry._chart`), from 0 at the
    leading edge to pi at the trailing edge, at x/c = sin(a / 2) ** 2 of that side: so the points of two airfoils with
    the same parameter are at the same x/c, as everywhere else. On the trailing edge, it goes from its upper to its
    lower corner.

    The data of a curve is linear in it: x and z are sums of powers of sin(a / 2) and cos(a / 2) (Kulfan's formula, with
    N1 = 0.5 and N2 = 1, with exact derivatives also at the leading edge; and x = x_le cos^2 + x_te sin^2), plus
    polynomials on the intervals between the points of all the wing's airfoils (the same for all): cubic in a, or
    linear in sin(a / 2) ** 2 (sides that are polygons). So a blend of airfoils has the blend of their data.
    """

    orientations = onp.array(
        [-1, 1, -1]
    )  # Of each piece: counterclockwise (1), seen along the normal of the plane
    smooth = False  # Whether the pieces meet without an edge: the trailing edge has two

    def __init__(self, airfoils, charts=None):
        from scipy.special import comb

        from aerosandbox.geometry import _chart

        charts = [_chart.chart_of(a) for a in airfoils] if charts is None else charts

        def leaves(chart):  # The charts of airfoils (not blends) that a chart is made of
            if isinstance(chart, (_chart._BlendChart, _chart._SumChart)):
                return [leaf for c in chart.charts for leaf in leaves(c)]
            if not isinstance(chart, (_chart._PointsChart, _chart._KulfanChart)):
                raise NotImplementedError("`signed_distance()` is of the shape without control deflections.")
            return [chart]

        kulfans = [c for chart in charts for c in leaves(chart) if isinstance(c, _chart._KulfanChart)]
        for c in kulfans:
            if not (onp.all(c.n1 == 0.5) and onp.all(c.n2 == 1)):
                raise NotImplementedError(
                    "`signed_distance()` needs Kulfan airfoils with N1 = 0.5 and N2 = 1."
                )
        if not all(np.is_number(c.z[0]) and np.is_number(c.z[1]) and np.is_number(c.x_le)
                   for chart in charts for c in leaves(chart)
                   if isinstance(c, _chart._PointsChart) and not isinstance(c, _chart._TangentChart)):
            raise NotImplementedError(
                "`signed_distance()` needs numbers for the coordinates of airfoils other than Kulfan airfoils."
            )
        sizes = sorted({len(c.weights[0]) for c in kulfans} | {len(c.weights[1]) for c in kulfans})
        n = sizes[-1] if sizes else 0
        self.sizes = sizes
        ### Terms: the Bernstein polynomials of order n - 1 times the class function, x, 1 - x (for the trailing
        ### edge), and the modification of the leading edge, for each number of weights
        exponents = [(2 * i + 1, 2 * (n - 1 - i) + 2) for i in range(n)]
        exponents += [(2, 0), (0, 2)] + [(2, 2 * k + 1) for k in sizes]
        self.exponents = onp.array(exponents).T
        self.binomials = onp.array([comb(n - 1, i) for i in range(n)])  # Of the Bernstein polynomials' terms
        self.n = n
        has_points = any(isinstance(c, _chart._PointsChart) for chart in charts for c in leaves(chart))
        ### The intervals of each airfoil: between its points (of a blend, those of both), as many for all, the last ones
        ### empty (none for Kulfan airfoils alone)

        def grids(chart):
            own = [c for c in leaves(chart) if isinstance(c, _chart._PointsChart)]
            return [_chart.union_knots(own, side) if own else onp.array([0.0, onp.pi]) for side in (0, 1)]

        self.grids = [grids(chart) for chart in charts]
        self.intervals = max(len(g) - 1 for gs in self.grids for g in gs) if has_points else 0
        ### The rows of each interval: where it is picked (from, to, in sin^2), where it starts in a and in sin^2, and the
        ### polynomials (powers 3 to 0) of (coordinate, variable) with 1: z, 0: x, and 0: in a, 1: in sin^2, where any has them
        points = [c for chart in charts for c in leaves(chart) if isinstance(c, _chart._PointsChart)]
        sets = [(1, 0)]
        if any(c.turns_back or any(c.linear) for c in points):
            sets.append((1, 1))
        if any(c.turns_back for c in points):
            sets.append((0, 1))
        self.rows = {s: 4 + 4 * i for i, s in enumerate(sets)}
        self.n_rows = 4 + 4 * len(sets)
        self.nose = _chart.has_nose(charts)
        if self.nose:  # A fourth piece: the line of a nose of two points (counterclockwise, from the upper side)
            self.orientations = onp.array([-1, 1, -1, 1])
        rows = [self._rows(chart, grid) for chart, grid in zip(charts, self.grids)]
        self.data = np.stack([np.stack([np.concatenate(piece) for piece in row]) for row in rows])  # (xsec, piece, .)

    def _rows(self, chart, grids) -> list:
        """The data of a chart's pieces, each as a list of arrays to concatenate, on the intervals of `grids` (by side)."""
        from aerosandbox.geometry import _chart
        from scipy.special import comb

        if isinstance(chart, _chart._BlendChart):
            a, b = (self._rows(c, grids) for c in chart.charts)
            f = chart.fraction
            return [[p + f * (q - p) for p, q in zip(pa, pb)] for pa, pb in zip(a, b)]
        if isinstance(chart, _chart._SumChart):  # Linear in the data, but for the intervals' own rows, as they are
            parts = [self._rows(c, grids) for c in chart.charts]
            fixed = 4 * self.intervals
            return [
                [sum(f * p[0] for f, p in zip(chart.shares, piece)), sum(f * p[1] for f, p in zip(chart.shares, piece)),
                 np.concatenate([piece[0][2][:fixed], sum(f * p[2][fixed:] for f, p in zip(chart.shares, piece))])]
                for piece in zip(*parts)
            ]
        if isinstance(chart, _chart._TangentChart):
            return self._tangent_rows(chart, grids)
        k, m, n = len(self.exponents[0]), self.intervals, self.n
        no_terms = onp.zeros(k)
        sides = []
        for side in (0, 1):
            x_terms, z_terms = no_terms.copy(), no_terms
            columns = onp.zeros((self.n_rows, m))
            grid = grids[side]
            picked = onp.full((2, m), 2.0)
            if m:
                j = len(grid) - 1
                f_grid = onp.sin(grid / 2) ** 2
                picked[0, :j], picked[1, :j] = f_grid[:-1], f_grid[1:]
                picked[0, 0], picked[1, j - 1] = -1, 2  # So that the ends are in, too
                columns[0:2] = picked
                columns[2, :j], columns[3, :j] = grid[:-1], f_grid[:-1]
            if isinstance(chart, _chart._KulfanChart):
                weights = chart.weights[side]
                size = len(weights)
                sign = 1 if side == 0 else -1
                bernstein = [w * comb(n - 1, i) for i, w in enumerate(_raise_order(weights, n))]
                modification = [chart.leading_edge_weight * (s == size) for s in self.sizes]
                z_terms = np.stack([*(np.array(b, float) * 1.0 if onp.isscalar(b) else b for b in bernstein),
                                    sign * chart.te_thickness / 2 + 0.0, 0.0 * chart.te_thickness,
                                    *(np.array(x, float) * 1.0 if onp.isscalar(x) else x for x in modification)])
                x_terms = np.concatenate([onp.zeros(n), np.stack([chart.chord + 0.0 * chart.te_thickness,
                                                                  0.0 * chart.te_thickness]),
                                          onp.zeros(k - n - 2)])  # x = chord sin^2 (the chord of a tangent, else 1)
                sides.append([x_terms, z_terms, columns.ravel()])
                continue
            x_terms[n], x_terms[n + 1] = float(chart.x_te[side]), float(chart.x_le)  # x = x_te sin^2 + x_le cos^2
            knots = chart.knots(side)
            own = _chart._bisect(knots, (grid[:-1] + grid[1:]) / 2)  # The airfoil's interval of each of the grid's
            z, x_points = onp.asarray(chart.z[side], float), onp.asarray(chart.x[side], float)
            f_own = onp.asarray(chart.fractions[side], float)
            j = len(grid) - 1
            if chart.turns_back is not None or chart.linear[side]:  # Linear in sin^2, from the grid's start
                f0, f1 = f_own[own], f_own[own + 1]
                start = onp.sin(grid[:-1] / 2) ** 2 - f0
                for c, values in ((1, z), (0, x_points)) if chart.turns_back is not None else ((1, z),):
                    slope = (values[own + 1] - values[own]) / (f1 - f0)
                    columns[self.rows[c, 1] + 2, :j] = slope  # Power 1 in sin^2
                    columns[self.rows[c, 1] + 3, :j] = values[own] + slope * start  # Power 0
                if chart.turns_back is not None:
                    x_terms = no_terms.copy()
            else:  # Cubic in a, from the grid's start: the Hermite polynomial of the airfoil's interval, shifted
                a0, a1 = knots[own], knots[own + 1]
                m0 = onp.asarray(chart.slopes[side], float)[own]
                m1 = onp.asarray(chart.slopes_before[side], float)[own + 1]
                h = a1 - a0
                d = (z[own + 1] - z[own]) / h
                c0, c1, c2, c3 = z[own], m0, (3 * d - 2 * m0 - m1) / h, (m0 + m1 - 2 * d) / h**2
                s = grid[:-1] - a0
                row = self.rows[1, 0]  # z, cubic in a
                columns[row + 0, :j] = c3
                columns[row + 1, :j] = 3 * c3 * s + c2
                columns[row + 2, :j] = (3 * c3 * s + 2 * c2) * s + c1
                columns[row + 3, :j] = ((c3 * s + c2) * s + c1) * s + c0
            sides.append([x_terms, no_terms, columns.ravel()])
        ### The trailing edge, from its upper corner: cos^2 of that one, sin^2 of the lower one
        corners = [chart.evaluate(side, onp.array([onp.pi])) for side in (0, 1)]
        if isinstance(chart, _chart._KulfanChart):
            edge = [onp.zeros(n), np.stack([0.0 * chart.te_thickness + chart.chord, 0.0 * chart.te_thickness + chart.chord]),
                    onp.zeros(len(self.sizes))]
            edge_z = [onp.zeros(n), np.stack([-chart.te_thickness / 2, chart.te_thickness / 2]), onp.zeros(len(self.sizes))]
            te = [np.concatenate(edge), np.concatenate(edge_z)]
        else:
            (xu, zu, _, _), (xl, zl, _, _) = corners
            te = [
                onp.concatenate([onp.zeros(n), [float(xl[0]), float(xu[0])], onp.zeros(len(self.sizes))]),
                onp.concatenate([onp.zeros(n), [float(zl[0]), float(zu[0])], onp.zeros(len(self.sizes))]),
            ]
        empty = onp.zeros((self.n_rows, m))
        if m:
            empty[0:2] = onp.full((2, m), 2.0)
        pieces = [*sides, [*te, empty.ravel()]]
        if self.nose:  # The line of a nose of two points, from the upper side's start to the lower one's
            ends = [onp.zeros(1), onp.zeros(1)] if isinstance(chart, _chart._KulfanChart) else [
                onp.asarray(chart.evaluate(side, onp.array([0.0]))[1], float) for side in (0, 1)
            ]
            x_le = 0.0 if isinstance(chart, _chart._KulfanChart) else float(chart.x_le)
            pieces.append([
                onp.concatenate([onp.zeros(n), [x_le, x_le], onp.zeros(len(self.sizes))]),
                onp.concatenate([onp.zeros(n), [float(ends[1][0]), float(ends[0][0])], onp.zeros(len(self.sizes))]),
                empty.ravel(),
            ])
        return pieces

    def _tangent_rows(self, chart, grids) -> list:
        """
        `_rows()` of a `_chart._TangentChart`, in the library of its numbers (as the tangents depend on the chords and the
        places of the cross-sections): its z, cubic in a (or linear in sin^2) between its knots, and x = x_te sin^2 +
        x_le cos^2.
        """
        from aerosandbox.geometry import _chart

        k, m, n = len(self.exponents[0]), self.intervals, self.n
        no_terms = onp.zeros(k)
        zeros = onp.zeros(len(self.sizes))

        def terms(*values):  # At the places of x_te and x_le (or of the trailing edge's corners)
            return np.concatenate([onp.zeros(n), np.stack([0.0 * values[1] + values[0], 0.0 * values[0] + values[1]]), zeros])

        def padded(row, j):
            return np.concatenate([row, onp.zeros(m - j)])

        sides = []
        for side in (0, 1):
            grid = grids[side]
            j = len(grid) - 1
            fixed = onp.zeros((4, m))
            picked = onp.full((2, m), 2.0)
            f_grid = onp.sin(grid / 2) ** 2
            picked[0, :j], picked[1, :j] = f_grid[:-1], f_grid[1:]
            picked[0, 0], picked[1, j - 1] = -1, 2
            fixed[0:2] = picked
            fixed[2, :j], fixed[3, :j] = grid[:-1], f_grid[:-1]
            rows: list = [fixed[r] for r in range(4)] + [onp.zeros(m)] * (self.n_rows - 4)
            knots = chart.knots(side)
            own = _chart._bisect(knots, (grid[:-1] + grid[1:]) / 2)
            z, slopes = chart.z[side], chart.slopes[side]
            z0, z1 = _chart._take(z, own), _chart._take(z, own + 1)
            if chart.linear[side]:  # Linear in sin^2, from the grid's start
                f_own = onp.asarray(chart.fractions[side], float)
                f0, f1 = f_own[own], f_own[own + 1]
                slope = (z1 - z0) / (f1 - f0)
                row = self.rows[1, 1]
                rows[row + 2], rows[row + 3] = padded(slope, j), padded(z0 + slope * (f_grid[:-1] - f0), j)
            else:  # Cubic in a, from the grid's start: the Hermite polynomial of the chart's interval, shifted
                a0, a1 = knots[own], knots[own + 1]
                m0, m1 = _chart._take(slopes, own), _chart._take(chart.slopes_before[side], own + 1)
                h = a1 - a0
                d = (z1 - z0) / h
                c0, c1, c2, c3 = z0, m0, (3 * d - 2 * m0 - m1) / h, (m0 + m1 - 2 * d) / h**2
                s = grid[:-1] - a0
                row = self.rows[1, 0]
                rows[row + 0] = padded(c3, j)
                rows[row + 1] = padded(3 * c3 * s + c2, j)
                rows[row + 2] = padded((3 * c3 * s + 2 * c2) * s + c1, j)
                rows[row + 3] = padded(((c3 * s + c2) * s + c1) * s + c0, j)
            sides.append([terms(chart.x_te[side], chart.x_le), no_terms, np.concatenate(rows)])
        ### The trailing edge, from its upper corner: cos^2 of that one, sin^2 of the lower one
        (xu, zu, _, _), (xl, zl, _, _) = (chart.evaluate(side, onp.array([onp.pi])) for side in (0, 1))
        empty = onp.zeros((self.n_rows, m))
        if m:
            empty[0:2] = onp.full((2, m), 2.0)
        pieces = [*sides, [terms(xl[0], xu[0]), terms(zl[0], zu[0]), empty.ravel()]]
        if self.nose:  # The line of a nose of two points, from the upper side's start to the lower one's
            (_, z_upper, _, _), (_, z_lower, _, _) = (chart.evaluate(side, onp.array([0.0])) for side in (0, 1))
            pieces.append([terms(chart.x_le, chart.x_le), terms(z_lower[0], z_upper[0]), empty.ravel()])
        return pieces

    def xsec_data(self):
        return self.data

    def ends(self):
        """The data of both ends of each patch, (section, piece, numbers)."""
        return self.data[:-1], self.data[1:]

    def ranges(self, first):
        """The range of the parameter on each patch, from the values of the data of its first end."""
        return onp.zeros(first.shape[:2]), onp.full(first.shape[:2], onp.pi)

    def evaluate(self, data, other, end, angle):
        values = self._evaluate(data, angle)
        if isinstance(data, onp.ndarray) and not np.is_symbolic(angle):
            ### In the search: at the trailing edge, the speed in the angle is zero (to rounding, whose direction would be
            ### noise), so the tangent there is the second derivative's (see `_straight_candidates()`)
            still = onp.asarray(angle) >= onp.pi
            values = tuple(onp.where(still, 0.0, v) if i in (1, 4) else v for i, v in enumerate(values))
        return values

    def _evaluate(self, data, angle):
        k, m = np.shape(self.exponents)[1], self.intervals
        searching = isinstance(data, onp.ndarray) and not np.is_symbolic(angle)
        if searching:  # (In the search, only the terms that any has: of a tangent's chart, x's two)
            axes = tuple(range(data.ndim - 1))
            terms = onp.flatnonzero(onp.any(data[..., :k] != 0, axis=axes) | onp.any(data[..., k : 2 * k] != 0, axis=axes))
            x, dx, ddx = _monomials(data[..., terms], self.exponents[:, terms], angle)
            y, dy, ddy = _monomials(data[..., k + terms], self.exponents[:, terms], angle)
        else:
            x, dx, ddx = _monomials(data[..., :k], self.exponents, angle)
            y, dy, ddy = _monomials(data[..., k : 2 * k], self.exponents, angle)
        if m == 0 or (searching and not onp.any(data[..., 2 * k + 4 * m :] != 0)):  # (No polynomials on intervals)
            return x, dx, ddx, y, dy, ddy
        ### The polynomials on the intervals, in a or in f = sin(angle / 2) ** 2, with f' = sin(angle) / 2 and f'' = cos(angle) / 2
        column = lambda i: data[..., 2 * k + i * m : 2 * k + (i + 1) * m]  # noqa: E731
        f = np.sin(angle / 2) ** 2
        if isinstance(data, onp.ndarray) and not np.is_symbolic(angle):
            ### In NumPy (in the search), by the index of the interval
            index = onp.sum(f[..., None] >= column(0), axis=-1) - 1

            def pick(values):
                values = onp.broadcast_to(values, index.shape + (m,))
                return onp.take_along_axis(values, index[..., None], -1)[..., 0]

        else:
            in_interval = np.where(
                (f[..., None] >= column(0)) & (f[..., None] < column(1)), 1.0, 0.0
            )

            def pick(values):
                return np.sum(in_interval * values, axis=-1)

        s_a, s_f = angle - pick(column(2)), f - pick(column(3))
        out = []
        variables = ((s_a, 1.0, 0.0), (s_f, np.sin(angle) / 2, np.cos(angle) / 2))
        for c in range(2):
            total = [0.0, 0.0, 0.0]
            for (coordinate, v), row in self.rows.items():
                if coordinate != c:
                    continue
                s, ds, dds = variables[v]
                c3, c2, c1, c0 = (pick(column(row + i)) for i in range(4))
                value = ((c3 * s + c2) * s + c1) * s + c0
                slope = (3 * c3 * s + 2 * c2) * s + c1
                bend = 6 * c3 * s + 2 * c2
                total = [total[0] + value, total[1] + slope * ds, total[2] + bend * ds**2 + slope * dds]
            out.append(total)
        (sx, sdx, sddx), (sy, sdy, sddy) = out
        return x + sx, dx + sdx, ddx + sddx, y + sy, dy + sdy, ddy + sddy

    def is_inside(self, data, u, v):
        """Whether points (u, v) in the plane are inside, for `data` (piece, numbers) of their cross-section."""
        k, m = np.shape(self.exponents)[1], self.intervals
        if m and onp.any(
            data[0, 2 * k : 2 * k + m] < 2
        ):  # A spline: inside a fine polygon of it
            angle = onp.linspace(0, onp.pi, 16 * m + 1)
            upper = self.evaluate(data[0], None, 0, angle)
            lower = self.evaluate(data[1], None, 0, angle)
            ring = onp.concatenate(
                [
                    onp.stack([upper[0], upper[3]], -1),
                    onp.stack([lower[0], lower[3]], -1)[::-1],
                ]
            )
            a, b = ring, onp.roll(ring, -1, axis=0)
            crosses = (a[:, 1] > v[:, None]) != (b[:, 1] > v[:, None])
            at = a[:, 0] + (v[:, None] - a[:, 1]) * (b[:, 0] - a[:, 0]) / onp.where(
                b[:, 1] == a[:, 1], 1, b[:, 1] - a[:, 1]
            )
            return onp.sum(crosses & (u[:, None] < at), axis=1) % 2 == 1
        angle = 2 * onp.arcsin(onp.sqrt(onp.clip(u, 0, 1)))
        upper = _monomials(data[..., 0, k : 2 * k], self.exponents, angle)[0]
        lower = _monomials(data[..., 1, k : 2 * k], self.exponents, angle)[0]
        return (u > 0) & (u < 1) & (v < upper) & (v > lower)

    def has_area(self, data):
        """Whether a cross-section, `data` (piece, numbers), encloses anything: not if it is as thin as a plate."""
        angle = onp.linspace(0, onp.pi, 16 * max(self.intervals, 1) + 1)
        upper = self.evaluate(data[0], None, 0, angle)
        lower = self.evaluate(data[1], None, 0, angle)
        return bool(
            onp.any(onp.abs(upper[3] - lower[3]) + onp.abs(upper[0] - lower[0]) > 0)
        )


class _Superellipses:
    """
    The cross-sections of a fuselage, in four pieces: the top, the bottom, the right, and the left.

    On the top and the bottom, the parameter is u (from -1 to 1 along the width), and v follows from it; on the sides,
    the other way round. So both have finite derivatives, also where those of the angle in `get_3D_coordinates()` are
    infinite. The pieces meet where |u| = |v|. On the second cross-section of a section, the point is the one with the
    same angle there, as in `mesh_body()`: its u is the first one's to the power (first shape / second shape).
    """

    orientations = onp.array([-1, 1, 1, -1])
    smooth = True
    _charts = onp.array([0, 0, 1, 1])  # Whether the parameter is v
    _signs = onp.array([1, -1, 1, -1])

    def __init__(self, shapes):
        self.shapes = shapes  # (cross-section,)

    def xsec_data(self):
        return self.shapes[:, None, None] * onp.ones((1, 4, 1))

    def ends(self):
        n = self.shapes * onp.ones(4)[:, None]  # (piece, cross-section)
        charts, signs = (
            onp.broadcast_to(x[:, None], np.shape(n))
            for x in (self._charts, self._signs)
        )
        data = np.transpose(np.stack([n, charts + 0 * n, signs + 0 * n]), (2, 1, 0))
        ### The parameter is u (or v) on the end with the larger shape: on the other one, its power is then smooth
        ### (At least 1: for shapes below 1 on both ends, as for a star, the chart of the larger one has an infinite
        ### derivative at its tip, where the parameter moves the point at infinite speed, and Newton's method missed it)
        reference = np.maximum(np.maximum(data[:-1, :, :1], data[1:, :, :1]), 1.0)
        return (
            np.concatenate([data[:-1], reference], axis=-1),
            np.concatenate([data[1:], reference], axis=-1),
        )

    def ranges(self, first):
        limit = 2 ** (-1 / first[..., 3])  # Where |u| = |v|
        return -limit, limit

    def _coordinate(self, data, x):
        """The coordinate of the chart (u, or v on the sides) at the parameter x, and its derivatives by x."""
        r = data[..., 3] / data[..., 0]  # At least 1
        ax = np.abs(x)
        return (
            np.sign(x) * _power(ax, r),
            r * _power(ax, r - 1),
            r * (r - 1) * np.sign(x) * _power(ax, r - 2),
        )

    def evaluate(self, data, other, end, x):
        n, chart, sign = data[..., 0], data[..., 1], data[..., 2]
        x, dx, ddx = self._coordinate(data, x)
        ### The other coordinate: y = (1 - |x|^n)^(1/n), and its derivatives by x
        ax = np.abs(x)
        g = 1 - _power(ax, n)
        y = _power(g, 1 / n)
        dy = -np.sign(x) * _power(ax, n - 1) * _power(g, 1 / n - 1)
        ### (Its second derivative has |x|^(n - 2) dx^2 as the square of |x|^(n/2 - 1) dx: where the chart's power of the
        ### parameter is large, as for the smaller shape of two very different ones, |x|^(n - 2) alone overflows)
        ddy_dx2 = -(n - 1) * (_power(ax, n / 2 - 1) * dx) ** 2 * _power(g, 1 / n - 2)
        y, dy, ddy = sign * y, sign * (dy * dx), sign * (ddy_dx2 + dy * ddx)
        first = (x, dx, ddx)
        second = (y, dy, ddy)
        return tuple(
            np.where(chart > 0, b, a)
            for a, b in zip((*first, *second), (*second, *first))
        )

    def is_inside(self, data, u, v):
        n = data[..., 0, 0]
        return onp.abs(u) ** n + onp.abs(v) ** n < 1

    def has_area(self, data):
        return True  # If its width and height are not zero

    def corners(self, data_a, data_b):
        """For patches of the data of both ends, the parameter of their tip (0), where it is a cusp or a corner at
        either end (of a shape of 1 or below), else NaN (no tip to split at)."""
        sharpest = onp.minimum(self._smallest(data_a), self._smallest(data_b))
        return onp.where(sharpest <= 1, 0.0, onp.nan)

    def _smallest(self, data):
        return data[..., 0]


class _BlendedSuperellipses(_Superellipses):
    """
    The cross-sections of a fuselage where some blend two superellipses (see `FuselageXSec._blend`), in the pieces of
    `_Superellipses`: u = y_a u_a + y_b u_b and v = z_a v_a + z_b v_b, each superellipse's point at the same parameter,
    that of the same angle. Data (..., [shape a, chart, sign, R, shape b, y_a, y_b, z_a, z_b]), the first four as in
    `_Superellipses` (R the largest of the shapes of both ends), and of `xsec_data()`, the `blend`. `blend` (shapes a,
    shapes b, y_a, y_b, z_a, z_b), each (cross-section,): half the width and the height of each
    superellipse, with axes of unit length (linear in the inputs, as shares of the sizes are not where a size is zero).
    `shapes`: one for each cross-section, for the curve of a smooth loft, which
    has no blends beside it.
    """

    def __init__(self, shapes, blend):
        super().__init__(shapes)
        self.blend = blend

    def xsec_data(self):
        return np.stack(self.blend, axis=-1)[:, None, :] * onp.ones((1, 4, 1))

    def ends(self):
        data = self.xsec_data()  # (cross-section, piece, 6)
        extra = onp.stack([onp.broadcast_to(x, (4,)) for x in (self._charts, self._signs)], axis=-1)
        largest = np.maximum(data[..., :1], data[..., 1:2])
        reference = np.maximum(np.maximum(largest[:-1], largest[1:]), 1.0)  # (As in `_Superellipses.ends()`)

        def layout(d):
            return np.concatenate([d[..., :1], extra + 0 * d[..., :2], reference, d[..., 1:]], axis=-1)

        return layout(data[:-1]), layout(data[1:])

    def evaluate(self, data, other, end, x):
        a, b = (
            super(_BlendedSuperellipses, self).evaluate(
                np.concatenate([data[..., k : k + 1], data[..., 1:4]], axis=-1), other, end, x
            )
            for k in (0, 4)
        )
        y_a, y_b, z_a, z_b = (data[..., k] for k in range(5, 9))
        return tuple(f * p + g * q for p, q, f, g in zip(a, b, (y_a,) * 3 + (z_a,) * 3, (y_b,) * 3 + (z_b,) * 3))

    def _smallest(self, data):
        return onp.minimum(data[..., 0], data[..., 4])

    def is_inside(self, data, u, v):
        shape_a, shape_b, y_a, y_b, z_a, z_b = (float(x) for x in data[0, :6])
        u, v = onp.abs(u), onp.abs(v)
        low, high = onp.zeros_like(u), onp.full_like(u, onp.pi / 2)  # The angle where the outline has this u
        for _ in range(60):
            middle = (low + high) / 2
            c = onp.cos(middle)
            beyond = y_a * c ** (2 / shape_a) + y_b * c ** (2 / shape_b) > u
            low, high = onp.where(beyond, middle, low), onp.where(beyond, high, middle)
        s = onp.sin((low + high) / 2)
        return (u < y_a + y_b) & (v < z_a * s ** (2 / shape_a) + z_b * s ** (2 / shape_b))


class _SuperellipsesOnCurve(_Superellipses):
    """
    The cross-sections of the straight pieces that `_curved_candidates()` searches, for a smooth fuselage whose shape
    changes along the curve. Data (..., [n, chart, sign, R, ..., on curve]): where the last is 1, in the chart of the curved
    patches (`_superellipse_on_curve()`), u = x 2^(1/R - 1/n), so that each piece interpolates the curved surface
    linearly in t at each parameter; else as `_Superellipses`. In NumPy only.
    """

    def _coordinate(self, data, x):
        scale = 2 ** (1 / data[..., 3] - 1 / data[..., 0])
        on_curve = (scale * x, scale + 0 * x, 0 * x)
        return tuple(
            onp.where(data[..., -1] > 0, a, b) for a, b in zip(on_curve, super()._coordinate(data, x))
        )


class _Blend:
    """
    The curves of the straight pieces that `_curved_candidates()` searches, for a smooth wing of different airfoils
    whose curves are not linear in their data (splines of coordinates): at each cross-section of the pieces, the blend
    of the curves of the 4 cross-sections around, each with its share (`_curve_frames()`). Data (..., [4 shares, and
    the data of each of the 4 curves]). In NumPy only.
    """

    def __init__(self, curves, size):
        self.curves, self.size = curves, size  # The curves, and the size of the data of one
        self.orientations, self.smooth = curves.orientations, curves.smooth

    def _data(self, data, k):
        return data[..., 4 + k * self.size : 4 + (k + 1) * self.size]

    def ranges(self, first):
        return self.curves.ranges(self._data(first, 0))

    def evaluate(self, data, other, end, param):
        out = [0.0] * 6
        for k in range(4):
            terms = self.curves.evaluate(self._data(data, k), None, end, param)
            out = [total + data[..., k] * term for total, term in zip(out, terms)]
        return tuple(out)


def _power(x, exponent):
    """x ** exponent for x >= 0, also at zero, where a negative power comes only with a factor of zero."""
    return np.where(x > 0, nonzero(x) ** exponent, np.where(exponent == 0, 1, 0))


### The search, in NumPy


def _frames(origins, u_axes, v_axes, rows, shape):
    return tuple(
        onp.broadcast_to(x[rows][:, None, :], shape) for x in (origins, u_axes, v_axes)
    )


_COLUMNS = 6  # Of `_search()`'s answer before the one-hot ones
# Geometry's numbers: the samples of its patches, the most recently used last
_sample_cache = {}
_sample_lock = threading.Lock()


def _stationary(slope, curvature, scale):
    """
    Whether the distance is stationary in a parameter where Newton's method stopped, with this slope and curvature: whether
    one more step, as `_closest()` takes, is within 4 times `scale`, where the method converged. Else the closest point
    is at the end of its bracket (as at the tip of a cusp or a corner, where the method runs on each side), where the
    parameter does not move: the step would leave the bracket, along the Taylor series of the other side.
    """
    return onp.abs(slope) <= 4 * scale * curvature


def _orientations(origins, u_axes, v_axes):
    """For each section: 1 if it goes along the normal of the planes of its cross-sections (u x v), else -1."""
    normals = onp.cross(u_axes[:-1] + u_axes[1:], v_axes[:-1] + v_axes[1:])
    return onp.where(
        onp.sum(normals * (origins[1:] - origins[:-1]), axis=-1) < 0, -1, 1
    )


def _straight_candidates(
    curves, points, origins, u_axes, v_axes, first, second, is_open, eps, has_length, slack=None
):
    """
    The closest points of the straight patches that can be the closest of all, by Newton's method from samples: for
    each, the point, its patch (section, piece), parameter and t, the point of the patch, its normal, and whether the parameter moves. With `slack` (section,), those of
    each patch that can be within its slack of the closest point at the ends of the patches (on their cross-sections).
    """
    n_xsecs, n_pieces = len(origins), np.shape(first)[1]
    is_open = bool(is_open)
    lo, hi = curves.ranges(first)
    n_sections = n_xsecs - 1
    shape = (n_sections, n_pieces, 3)
    fa, fb = (
        _frames(origins, u_axes, v_axes, slice(None, -1), shape),
        _frames(origins, u_axes, v_axes, slice(1, None), shape),
    )
    p = points[:, None, None, :]  # (point, section, piece, 3)
    orientation = (
        _orientations(origins, u_axes, v_axes)[:, None] * curves.orientations[None, :]
    )

    ### First guess: the closest of some samples of the parameter, each on its straight line. The samples depend only
    ### on the geometry: while its numbers stay the same (as when only the points are variables), they are reused.
    arrays = [
        onp.ascontiguousarray(x)
        for x in (origins, u_axes, v_axes, first, second)
    ]
    key = tuple((x.shape, x.dtype.str, x.tobytes()) for x in arrays)
    with _sample_lock:
        entry = _sample_cache.pop(key, None)
    if entry is None:
        fractions = onp.linspace(0, 1, _SAMPLES)
        samples = (
            lo[:, :, None] + fractions * (hi - lo)[:, :, None]
        )  # (section, piece, sample)
        (a, *_), (b, *_) = _patch_points(
            curves,
            tuple(x[:, :, None] for x in fa),
            tuple(x[:, :, None] for x in fb),
            first[:, :, None],
            second[:, :, None],
            samples,
        )
        ### No point of a patch is farther than this from the straight line of a sample
        spacing = onp.max(
            onp.maximum(
                *(onp.linalg.norm(onp.diff(x, axis=2), axis=-1) for x in (a, b))
            ),
            axis=-1,
        )
        entry = samples, a, b, spacing
    with _sample_lock:
        _sample_cache[key] = entry
        while len(_sample_cache) > 16:  # Of the last few geometries only
            del _sample_cache[next(iter(_sample_cache))]
    samples, a, b, spacing = entry
    ### (As products of matrices, (point, 3) by (3, section * piece * sample): this is most of the work)
    along = b - a
    a_flat, along_flat = a.reshape(-1, 3), along.reshape(-1, 3)
    to_a = (
        onp.sum(points**2, -1)[:, None] - 2 * points @ a_flat.T + onp.sum(a_flat**2, -1)
    )  # |q - a|^2
    lengths = onp.sum(along_flat**2, -1)
    over = points @ along_flat.T - onp.sum(a_flat * along_flat, -1)  # (q - a) . along
    t = onp.clip(over / nonzero(lengths), 0, 1)
    d2 = onp.maximum(to_a - 2 * t * over + t**2 * lengths, 0)
    d2 = d2.reshape(len(points), *a.shape[:-1])
    nearest = onp.argmin(d2, axis=-1)
    sampled = onp.sqrt(onp.take_along_axis(d2, nearest[..., None], -1)[..., 0])
    sampled = onp.where(
        has_length[None, :, None], sampled, onp.inf
    )  # A step is a face; see below
    ### Only patches that can be closer than the closest sample need Newton's method (see `spacing`)
    reach = onp.min(sampled, axis=(1, 2))
    ### Newton's method starts at each sample that is closer than its neighbors (a piece can have several closest
    ### points, such as an airfoil's side near its leading edge), if it can be closer than the closest sample
    ### (Not across a tip of the curve that is a cusp or a corner, `corners()`: there, the distance along the patch has a
    ### kink, and the closest point on its far side can be beyond the sample next to it)
    local = onp.ones(d2.shape, bool)
    local[..., 1:] &= d2[..., 1:] <= d2[..., :-1]
    local[..., :-1] &= d2[..., :-1] <= d2[..., 1:]
    if hasattr(curves, "corners"):
        tip = curves.corners(first, second)[..., None]
        across = (samples[..., :-1] < tip) & (samples[..., 1:] > tip)
        if onp.any(across):  # Of the samples next to a tip, only the comparison on their own side counts
            far = onp.full_like(d2[..., :1], onp.inf)
            local[..., 1:] |= across & (d2[..., 1:] <= onp.concatenate([d2[..., 2:], far], -1))
            local[..., :-1] |= across & (d2[..., :-1] <= onp.concatenate([far, d2[..., :-2]], -1))
    if slack is None:
        candidates = (
            local
            & has_length[None, :, None, None]
            & (onp.sqrt(d2) - spacing[..., None] <= reach[:, None, None, None])
        )
    else:  # Those that can be within their `slack` of a point at the ends of the patches (see `_curved_candidates()`)
        b_flat = b.reshape(-1, 3)
        to_b = onp.sum(points**2, -1)[:, None] - 2 * points @ b_flat.T + onp.sum(b_flat**2, -1)
        ends = onp.sqrt(onp.maximum(onp.minimum(to_a, to_b), 0).min(axis=1, initial=onp.inf))
        candidates = (
            local
            & has_length[None, :, None, None]
            & (onp.sqrt(d2) - spacing[..., None] - slack[None, :, None, None] <= ends[:, None, None, None])
        )
    i_point, i_section, i_piece, k = onp.nonzero(candidates)
    p = points[i_point]
    frames_a = tuple(x[i_section, i_piece] for x in fa)
    frames_b = tuple(x[i_section, i_piece] for x in fb)
    data_a, data_b = first[i_section, i_piece], second[i_section, i_piece]
    param = samples[i_section, i_piece, k]
    ### Its closest point is between the samples next to it: Newton's method stays there
    lo_c = samples[i_section, i_piece, onp.maximum(k - 1, 0)]
    hi_c = samples[i_section, i_piece, onp.minimum(k + 1, _SAMPLES - 1)]
    ### A start at the end of a piece starts halfway to its neighbor instead: there, the parameter's speed can be zero
    ### (at the leading edge of a plate), where its slope is zero, too, and Newton's method would stay
    param = onp.where(
        k == 0,
        (param + hi_c) / 2,
        onp.where(k == _SAMPLES - 1, (param + lo_c) / 2, param),
    )
    ### Where the bracket holds a tip of the curve that is a cusp or a corner (`corners()`: of a superellipse of shape 1
    ### or below, whose point runs back the way it came), the distance along the patch can have a maximum there, and
    ### Newton's method, whose bracket follows the slope, the wrong side of it: so it runs on each side
    tips = curves.corners(data_a, data_b) if hasattr(curves, "corners") else None
    if tips is not None:
        split = onp.flatnonzero((lo_c < tips) & (hi_c > tips))
        ### (Each stops as far short of the tip as Newton's method converges, where the one-sided derivatives hold: at it,
        ### the sign of zero gives none, and the step would stay)
        margin = _CONVERGED * (hi_c[split] - lo_c[split])
        tip = tips[split]
        i_point, i_section, i_piece, k = (onp.concatenate([x, x[split]]) for x in (i_point, i_section, i_piece, k))
        p, data_a, data_b = (onp.concatenate([x, x[split]]) for x in (p, data_a, data_b))
        frames_a, frames_b = (tuple(onp.concatenate([x, x[split]]) for x in f) for f in (frames_a, frames_b))
        low_side, high_side = (lo_c[split], tip - margin), (tip + margin, hi_c[split])
        lo_c, hi_c = lo_c.copy(), hi_c.copy()
        hi_c[split] = low_side[1]
        lo_c, hi_c = onp.concatenate([lo_c, high_side[0]]), onp.concatenate([hi_c, high_side[1]])
        start = param[split]
        param[split] = onp.where(start < low_side[1], start, (low_side[0] + low_side[1]) / 2)
        param = onp.concatenate([param, onp.where(start > high_side[0], start, (high_side[0] + high_side[1]) / 2)])

    def at(param):
        (a, da, dda), (b, db, ddb) = _patch_points(
            curves, frames_a, frames_b, data_a, data_b, param
        )
        return a, da, dda, b, db, ddb

    ### Newton's method on each of them: for each parameter, t is the closest point of the straight line. Each stops
    ### once its step is as small as the precision of the numbers.
    low, high = lo_c.copy(), hi_c.copy()
    previous = onp.full(len(param), onp.inf)  # The step before
    active = onp.arange(len(param))
    for _ in range(_STEPS):
        if len(active) == 0:
            break
        x, q = param[active], p[active]
        (a, da, dda), (b, db, ddb) = _patch_points(
            curves,
            tuple(f[active] for f in frames_a),
            tuple(f[active] for f in frames_b),
            data_a[active],
            data_b[active],
            x,
        )
        along, d_along = b - a, db - da
        t = onp.clip(
            onp.sum((q - a) * along, -1) / nonzero(onp.sum(along**2, -1)), 0, 1
        )
        w = t[..., None]
        offset = a + w * along - q
        tangent = da + w * d_along
        slope = onp.sum(offset * tangent, -1)
        curvature = onp.sum(tangent**2, -1) + onp.sum(
            offset * (dda + w * (ddb - dda)), -1
        )
        free_t = (t > 0) & (t < 1)
        coupling = onp.sum(tangent * along, -1) + onp.sum(offset * d_along, -1)
        curvature = curvature - onp.where(
            free_t, coupling**2 / nonzero(onp.sum(along**2, -1)), 0
        )
        step = -slope / onp.where(
            curvature > 0, curvature, nonzero(onp.sum(tangent**2, -1))
        )
        ### The slope says on which side of x the closest point is: the bracket shrinks to that side. A step that
        ### leaves the bracket bisects it instead, and so does one that is not at most half the step before (as near
        ### curvature without bound, at the tips of a superellipse of exponent below 2, where Newton's method alone
        ### can take hundreds of steps)
        low[active] = onp.where(slope < 0, onp.maximum(low[active], x), low[active])
        high[active] = onp.where(slope > 0, onp.minimum(high[active], x), high[active])
        width = high[active] - low[active]
        new = onp.clip(x + step, lo_c[active], hi_c[active])
        bisect = (
            (new < low[active])
            | (new > high[active])
            | (onp.abs(new - x) > previous[active] / 2)
        )
        new = onp.where(bisect, (low[active] + high[active]) / 2, new)
        previous[active] = onp.abs(new - x)
        param[active] = new
        scale = _CONVERGED * (hi_c[active] - lo_c[active])
        active = active[(onp.abs(new - x) > scale) & (width > scale)]

    a, da, dda, b, db, ddb = at(param)
    along = b - a
    t = onp.clip(onp.sum((p - a) * along, -1) / nonzero(onp.sum(along**2, -1)), 0, 1)
    w = t[..., None]
    tangent = da + w * (db - da)
    moves = (
        onp.sum(tangent**2, -1) > 0
    )  # Else the parameter is not free: it moves nothing (as on a sharp edge)
    ### Nor where the distance has no curvature along the surface (at the center of a circle, all its points are as
    ### close): there, the step of `_closest()` would divide rounding errors by rounding errors. Below sqrt(eps) of
    ### the tangent's square, with eps the precision of the inputs, rounding errors make up more than sqrt(eps) of
    ### that curvature.
    offset = a + w * along - p
    d_along = db - da
    h_pp = onp.sum(tangent**2, -1) + onp.sum(offset * (dda + w * (ddb - dda)), -1)
    h_pt = onp.sum(tangent * along, -1) + onp.sum(offset * d_along, -1)
    h_tt = onp.sum(along**2, -1)
    curvature = h_pp - onp.where((t > 0) & (t < 1), h_pt**2 / nonzero(h_tt), 0)
    moves &= curvature > onp.sqrt(eps[0]) * onp.sum(tangent**2, -1)
    moves &= _stationary(onp.sum(offset * tangent, -1), curvature, _CONVERGED * (hi_c - lo_c))
    ### Where the parameter's speed is zero (as at the leading edge of a plate, or at the trailing edge in the angle of
    ### the airfoils' charts), the tangent goes as the second derivative, backward at the end of the parameter's range;
    ### at a cross-section of zero size, as at its side
    at_end = param >= samples[i_section, i_piece, _SAMPLES - 1]
    tangent = onp.where(
        onp.sum(tangent**2, -1, keepdims=True) > 0,
        tangent,
        onp.where(at_end[:, None], -1.0, 1.0) * (dda + w * (ddb - dda)),
    )
    tangent = onp.where(onp.sum(tangent**2, -1, keepdims=True) > 0, tangent, da + db)
    ### The normal's orientation, from which way the patch runs here through the planes of its cross-sections, not from
    ### the section's one sign (from its leading edges): beside a kink in dihedral, each plane bisects the kink, and
    ### where a section is shorter than that turn, its far side runs backward (the inside of a mitre: the loft folds).
    ### There, cross(tangent, along) turns over; with the section's sign, the normals of an edge at the fold would
    ### cancel or point in, and points far outside would count as inside. Where it runs within the planes, as the
    ### section does.
    forward = onp.sum(
        onp.cross(frames_a[1] + frames_b[1], frames_a[2] + frames_b[2]) * along, -1
    )
    local = onp.where(
        forward != 0,
        onp.sign(forward) * curves.orientations[i_piece],
        orientation[i_section, i_piece],
    )
    normal = local[:, None] * onp.cross(tangent, along)
    normal = normal / nonzero(onp.linalg.norm(normal, axis=-1, keepdims=True))

    found = i_point, i_section, i_piece, param, t, a + w * along, normal, moves
    return found if slack is None else (*found, onp.sqrt(d2), samples, spacing)


def _inside(points, outlines: list) -> onp.ndarray:
    """
    Whether points (point, 3) are inside a part, each by itself: not by the normal at its closest point, which says
    nothing at tips, edges, rims and sheets. Inside a section, a point is in the plane of the section's cross-section at
    some fraction t along it, and it is inside if it is inside the outline of the surface in that plane; beyond the
    ends, in no such plane, it is outside. (So the sign is exact where the planes of a section do not cross inside it,
    as they would in a fold.)

    `outlines`: groups of sections, each an object (as `_StraightOutlines`, `_CurvedOutlines`) with
    - `boxes`: (section, 2, 3) the least and the largest coordinates of each section, or None;
    - `normals`: (section, 3) the normal of all planes of each section, where they are parallel (t is then linear
      along the line from `origins[:, 0]` to `origins[:, 1]`, (section, 2, 3)), or None: then t is a root of the
      height of the point over the plane at t, from 16 intervals, by bisection;
    - `plane(index, t)`: the origin and the two axes of the plane at t of the sections `index`, (..., 3) each, for
      `index` and `t` of one shape (...);
    - `contains(index, t, x, y)`: whether the points of coordinates x and y in those axes are inside the outline there.
    """
    inside = onp.zeros(len(points), bool)
    samples = onp.linspace(0, 1, 17)
    for group in outlines:
        if group.boxes is None:
            near = onp.ones((len(points), len(group.origins)), bool)
        else:
            size = 1e-9 * (1 + onp.max(onp.abs(group.boxes)))
            near = onp.all((points[:, None] >= group.boxes[:, 0] - size) & (points[:, None] <= group.boxes[:, 1] + size), -1)
        if group.normals is not None:  # t is linear
            span = onp.sum(group.normals * (group.origins[:, 1] - group.origins[:, 0]), -1)
            i_point, index = onp.nonzero(near & (span != 0))
            t = onp.sum((points[i_point] - group.origins[index, 0]) * group.normals[index], -1) / span[index]
            kept = (t >= -1e-12) & (t <= 1 + 1e-12)  # (On an end's plane to rounding, as at the root of a symmetric wing)
            i_point, index, t = i_point[kept], index[kept], onp.clip(t[kept], 0, 1)
        else:  # t where the height over the plane at t changes its sign
            i_point, index = onp.nonzero(near)
            q = points[i_point]

            def height(index, q, t):
                """(The normal from just inside the ends where an end is a point or a sheet, whose own is zero.)"""
                origin, u, v = group.plane(index, t)
                normal = onp.cross(u, v)
                _, u, v = group.plane(index, onp.clip(t, 1e-9, 1 - 1e-9))
                normal = onp.where(onp.any(normal != 0, axis=-1, keepdims=True), normal, onp.cross(u, v))
                return onp.sum((q - origin) * normal / nonzero(onp.linalg.norm(normal, axis=-1, keepdims=True)), -1)

            f = height(onp.repeat(index[:, None], len(samples), 1), q[:, None], samples + 0 * index[:, None])
            ### (On an end's plane to rounding, as at the root of a symmetric wing: there)
            scale = 1e-12 * (1 + onp.max(onp.abs(q), axis=-1, initial=0.0))
            for end in (0, -1):
                f[:, end] = onp.where(onp.abs(f[:, end]) <= scale, 0.0, f[:, end])
            pair, k = onp.nonzero(f[:, :-1] * f[:, 1:] < 0)
            low, high, f_low, f_high = samples[k], samples[k + 1], f[pair, k], f[pair, k + 1]
            side = onp.zeros(len(pair))
            for _ in range(60):  # To the precision of t, by false position of the Illinois kind
                if onp.all(high - low <= 4e-16):
                    break
                middle = onp.clip((low * f_high - high * f_low) / nonzero(f_high - f_low), low, high)
                middle = onp.where((middle <= low) | (middle >= high), (low + high) / 2, middle)
                f_middle = height(index[pair], q[pair], middle)
                left = f_middle * f_low > 0  # The root is beyond the middle
                f_high = onp.where(left, onp.where(side > 0, f_high / 2, f_high), f_middle)
                f_low = onp.where(left, f_middle, onp.where(side < 0, f_low / 2, f_low))
                low, high = onp.where(left, middle, low), onp.where(left, high, middle)
                side = onp.where(left, 1, -1)
                done = f_middle == 0
                low, high = onp.where(done, middle, low), onp.where(done, middle, high)
            at_sample, j = onp.nonzero(f == 0)  # (And where a sample is a root)
            pair = onp.concatenate([pair, at_sample])
            i_point, index, t = i_point[pair], index[pair], onp.concatenate([(low + high) / 2, samples[j]])
        if len(i_point) == 0:
            continue
        ### The point's coordinates in the axes of the plane
        origin, u, v = group.plane(index, t)
        r = points[i_point] - origin
        g11, g12, g22 = onp.sum(u * u, -1), onp.sum(u * v, -1), onp.sum(v * v, -1)
        r1, r2 = onp.sum(u * r, -1), onp.sum(v * r, -1)
        det = g11 * g22 - g12**2
        has_area = det > 0
        det = onp.where(has_area, det, 1.0)
        x, y = (g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det
        inside[i_point[has_area & group.contains(index, t, x, y)]] = True
    return inside


def _signed_power(cosine, shape):
    """sign(cosine) |cosine|^(2 / shape): a superellipse's coordinate at an angle (`FuselageXSec.get_3D_coordinates()`)."""
    return onp.sign(cosine) * onp.abs(cosine) ** (2 / shape)


class _StraightOutlines:
    """
    Straight sections of a fuselage, for `_inside()`: between cross-sections of `data` (cross-section, piece, numbers;
    `xsec_data()` of `_Superellipses` or `_BlendedSuperellipses`) and axes `u_axes`, `v_axes` (cross-section, 3), the
    sections `sections`, all with `parallel` axes (each axis keeps its direction along the section, so the planes
    of each are parallel), or none. Each end's outline is a sum of superellipses' points at the same angle a (its
    terms, of the axes times factors that are the terms' shares or half sizes): the ruling at a runs from one end's
    point to the other's. In the plane at t, of the axes (1 - t) U0 + t U1 and (1 - t) V0 + t V1 (the sums of the
    terms'), the outline is where the rulings cross it: of terms of one shape, the superellipse of that shape in those
    axes (as the rulings cross all planes at the same t); else, by bisection in the angle: of parallel axes, where its
    coordinate along the width is the point's (`_blend()`), else where the ruling crosses the plane in the point's
    direction (`_ruled()`).
    """

    def __init__(self, data, origins, u_axes, v_axes, sections, parallel: bool):
        if data.shape[-1] > 1:  # Blends of two superellipses: shapes, and half sizes of unit axes
            shapes, y, z = data[:, 0, 0:2], data[:, 0, 2:4], data[:, 0, 4:6]
        else:
            shapes, y, z = data[:, 0, :1], onp.ones((len(data), 1)), onp.ones((len(data), 1))
        ends = onp.stack([sections, sections + 1], -1)  # (section, end)
        self.origins = origins[ends]
        self.shapes = shapes[ends]  # (section, end, term)
        self.u_terms, self.v_terms = y[ends][..., None] * u_axes[ends][:, :, None], z[ends][..., None] * v_axes[ends][:, :, None]
        self.u_ends, self.v_ends = self.u_terms.sum(2), self.v_terms.sum(2)  # (section, end, 3)
        extent = onp.abs(self.u_terms).sum(2) + onp.abs(self.v_terms).sum(2)
        self.boxes = onp.stack([onp.min(self.origins - extent, 1), onp.max(self.origins + extent, 1)], 1)
        self.normals = None
        if parallel:
            normals = onp.cross(self.u_ends.sum(1), self.v_ends.sum(1))
            self.normals = normals / nonzero(onp.linalg.norm(normals, axis=-1, keepdims=True))
        ### Whether the terms that have a size are of one shape
        sized = onp.any(self.u_terms != 0, -1) | onp.any(self.v_terms != 0, -1)
        first = onp.take_along_axis(self.shapes.reshape(len(sections), -1), onp.argmax(sized.reshape(len(sections), -1),
                                    -1)[:, None], -1)
        self.shape = first[:, 0]
        self.one_shape = onp.all((self.shapes == first[:, :, None]) | ~sized, axis=(1, 2))

    def plane(self, index, t):
        w = t[..., None]
        return tuple((1 - w) * x[index, 0] + w * x[index, 1] for x in (self.origins, self.u_ends, self.v_ends))

    def contains(self, index, t, x, y):
        n = self.shape[index]
        within = onp.abs(x) ** n + onp.abs(y) ** n < 1
        blends = onp.flatnonzero(~self.one_shape[index])
        if len(blends):
            test = self._blend if self.normals is not None else self._ruled
            within[blends] = test(index[blends], t[blends], x[blends], y[blends])
        return within

    def _blend(self, index, t, x, y):
        """
        Of parallel axes: whether points of coordinates x, y at t are inside the outline, the sum of the terms'
        superellipses, each of its share of the axes there. Along it, x falls and y rises with the angle from 0 to
        pi / 2: the angle where its x is the point's, by bisection, and there, whether the point's y is below it. (As each
        coordinate at an angle grows with the shape, the outline lies between the superellipses of the least and the
        largest shape: inside the first, or outside the second, a point needs no bisection.)
        """
        w = t[:, None, None]
        weights = onp.concatenate([1 - w, w], 1)  # (point, end, 1)
        shapes = self.shapes[index].reshape(len(index), -1)
        y_shares, z_shares = (
            (weights * onp.linalg.norm(terms[index], axis=-1)).reshape(len(index), -1) for terms in (self.u_terms, self.v_terms)
        )
        y_shares, z_shares = (s / nonzero(s.sum(-1, keepdims=True)) for s in (y_shares, z_shares))
        x, y = onp.abs(x), onp.abs(y)
        sized = (y_shares > 0) | (z_shares > 0)
        least, largest = onp.min(onp.where(sized, shapes, onp.inf), -1), onp.max(onp.where(sized, shapes, 0), -1)
        within = x**least + y**least < 1
        open_ = onp.flatnonzero(~within & (x**largest + y**largest < 1))
        x, y, shapes, y_shares, z_shares = (a[open_] for a in (x, y, shapes, y_shares, z_shares))
        least, largest = least[open_], largest[open_]

        def g(angle):  # The outline's x there, less the point's
            return onp.sum(y_shares * onp.cos(angle)[:, None] ** (2 / shapes), -1) - x

        ### (Between the angles where the least and the largest shape's superellipses have the point's x, by false
        ### position, of the Illinois kind)
        low, high = (onp.arccos(onp.clip(x, 0, 1) ** (n / 2)) for n in (least, largest))
        g_low, g_high, side = g(low), g(high), onp.zeros(len(x))
        angle = low
        for _ in range(24):
            angle = onp.where(g_low != g_high, (low * g_high - high * g_low) / nonzero(g_high - g_low), low)
            angle = onp.clip(angle, low, high)
            g_angle = g(angle)
            up = g_angle > 0  # The angle is short of the root
            g_low = onp.where(up, g_angle, onp.where(side < 0, g_low / 2, g_low))
            g_high = onp.where(up, onp.where(side > 0, g_high / 2, g_high), g_angle)
            low, high, side = onp.where(up, angle, low), onp.where(up, high, angle), onp.where(up, 1, -1)
            if onp.all(onp.abs(g_angle) <= 1e-15):  # Converged, to rounding
                break
        s = onp.sin(angle)[:, None]
        within[open_] = (x < 1) & (y < onp.sum(z_shares * s ** (2 / shapes), -1))
        return within

    def _ruled(self, index, t, x, y):
        """Whether points of coordinates x, y in the plane at t are inside the outline where the rulings cross it."""
        origin, u, v = self.plane(index, t)
        normal = onp.cross(u, v)
        g11, g12, g22 = onp.sum(u * u, -1), onp.sum(u * v, -1), onp.sum(v * v, -1)
        det = nonzero(g11 * g22 - g12**2)
        shapes, u_terms, v_terms, origins = (a[index] for a in (self.shapes, self.u_terms, self.v_terms, self.origins))

        def crossing(angle):  # The coordinates of the point where the ruling at the angle crosses the plane
            c, s = (_signed_power(f(angle)[:, None, None], shapes) for f in (onp.cos, onp.sin))
            a, b = (origins + onp.sum(c[..., None] * u_terms + s[..., None] * v_terms, 2)).transpose(1, 0, 2)
            fraction = onp.sum(normal * (origin - a), -1) / nonzero(onp.sum(normal * (b - a), -1))
            r = a + fraction[:, None] * (b - a) - origin
            r1, r2 = onp.sum(u * r, -1), onp.sum(v * r, -1)
            return (g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det

        ### The angle whose crossing is in the point's direction: superellipses keep the quadrant of the angle, so it is
        ### within a quarter turn of the point's angle, and their direction turns with the angle
        direction = onp.arctan2(y, x)
        low, high = direction - onp.pi / 2, direction + onp.pi / 2
        for _ in range(52):
            middle = (low + high) / 2
            p, q = crossing(middle)
            ahead = (onp.arctan2(q, p) - direction + onp.pi) % (2 * onp.pi) - onp.pi > 0
            low, high = onp.where(ahead, low, middle), onp.where(ahead, middle, high)
        ### Inside if on the inner side of the chord between the crossings on both sides of that direction, which the
        ### outline runs along counterclockwise. (Not by the distances from the origin: where the angle can't resolve the
        ### outline, as along the side of a box, whose direction changes in less than the rounding of the angle, the
        ### crossing is not in the point's direction.)
        (p0, q0), (p1, q1) = crossing(low), crossing(high)
        return (p1 - p0) * (y - q0) - (q1 - q0) * (x - p0) > 0


def _frames_on_curve(curve, gathered, index, t) -> tuple:
    """
    Of curved sections (`gathered`: of `_gather_curve()`), the planes at t of those `index`, each (..., 3) of the shape
    of t (origin, u, v), and their shapes' shares as `_curve_frames()` gives them (or None).
    """
    c, v, _ = gathered
    flat = index.ravel()
    origin, u, w, share = _curve_frames(curve, c[flat], [x[flat] for x in v], t.ravel())
    return tuple(x[0].reshape(*t.shape, 3) for x in (origin, u, w)), share


class _CurvedOutlines:
    """
    The sections of a smooth fuselage where it curves, for `_inside()`: in the plane of its cross-section at t
    (`_curve_frames()`), the superellipse of its shape there.
    """

    boxes = normals = None

    def __init__(self, curve, curve_values, data, sections):
        self.curve, self.curve_values, self.data, self.sections = curve, curve_values, data, sections
        self.origins = onp.zeros((len(sections), 2, 3))  # (Only their number counts)
        coefficients, values, curve_data = curve_values  # The numbers of its sections' curves, once
        self.gathered = _gather_curve(curve, coefficients, values, curve_data, sections, onp.zeros(len(sections), int))

    def _frames(self, index, t):
        frames, share = _frames_on_curve(self.curve, self.gathered, index, t)
        shape = self.data[self.sections[index.ravel()], 0, 0] if share is None else share[0]
        return frames, shape.reshape(t.shape)

    def plane(self, index, t):
        return self._frames(index, t)[0]

    def contains(self, index, t, x, y):
        n = self._frames(index, t)[1]
        return onp.abs(x) ** n + onp.abs(y) ** n < 1


def _groups_of_outlines(straight_group: Callable, curved_group: Callable, u_axes, v_axes, has_length, curve) -> list:
    """
    The sections with a length, as groups of outlines for `_inside()`: the straight ones in a group of those whose
    ends' axes are parallel and one of the rest (`straight_group(sections, parallel)`), the curved ones in one
    (`curved_group(sections)`).
    """
    curved = onp.zeros(len(u_axes) - 1, bool) if curve is None else onp.asarray(curve.curved, bool)
    spans = onp.asarray(has_length, bool)
    straight = onp.flatnonzero(spans & ~curved)

    def same_direction(a, b):
        return (onp.linalg.norm(onp.cross(a, b), axis=-1) <= 1e-12 * onp.linalg.norm(a, axis=-1) * onp.linalg.norm(
            b, axis=-1)) & (onp.sum(a * b, -1) >= 0)

    parallel = same_direction(u_axes[straight], u_axes[straight + 1]) & same_direction(v_axes[straight], v_axes[straight + 1])
    groups = [straight_group(straight[p], is_parallel) for p, is_parallel in ((parallel, True), (~parallel, False)) if onp.any(p)]
    if onp.any(curved & spans):
        groups.append(curved_group(onp.flatnonzero(curved & spans)))
    return groups


def _outlines_of_superellipses(data, origins, u_axes, v_axes, has_length, curve=None, curve_values: tuple = ()) -> list:
    """The sections of a fuselage with a length, as groups of outlines for `_inside()`."""
    return _groups_of_outlines(
        lambda sections, parallel: _StraightOutlines(data, origins, u_axes, v_axes, sections, parallel),
        lambda sections: _CurvedOutlines(curve, curve_values, data, sections), u_axes, v_axes, has_length, curve,
    )


class _AirfoilOutlines:
    """
    The sections of a wing with a span, for `_inside()`. In the plane at t of a section, the outline is where the
    surface crosses it: on each side, the points at the same angle a of the airfoils' charts (`_Airfoils`), where the
    rulings from one cross-section's point to the next one's cross the plane (straight sections, whose planes blend
    the cross-sections' axes), or the section's own cross-section (where a smooth wing curves: its 4 shapes with their
    shares, `_curve_frames()`); closed by the trailing edge's line, and the nose's of a nose of two points. A point of
    coordinates (x, y) in that plane is inside where the line through it along the plane's y axis crosses that outline
    an odd number of times above it: each side at most once, where its x (which grows from the leading to the trailing
    edge) is the point's, by false position in a. So points far behind a sharp trailing edge, beside an end or an edge, get
    their sign from the shape itself, not from the normals where they meet.
    """

    def __init__(self, curves, data, origins, u_axes, v_axes, sections, parallel: bool, curve=None,
                 curve_values: tuple = (None, None, None)):
        self.curves, self.data, self.sections = curves, data, sections
        self.curve, self.curve_values = curve, curve_values
        ends = onp.stack([sections, sections + 1], -1)  # (section, end)
        self.origins, self.u_ends, self.v_ends = origins[ends], u_axes[ends], v_axes[ends]
        self.boxes = self.normals = None
        if curve is not None:  # Curved: no planes that are known before; the numbers of its sections' curves, once
            coefficients, values, curve_data = curve_values
            self.gathered = [_gather_curve(curve, coefficients, values, curve_data, sections, onp.full(len(sections), piece))
                             for piece in (0, 1)]
            return
        if parallel:
            normals = onp.cross(self.u_ends.sum(1), self.v_ends.sum(1))
            self.normals = normals / nonzero(onp.linalg.norm(normals, axis=-1, keepdims=True))
        ### The boxes of both ends' outlines, from points at 8 angles per interval of the airfoils, widened by twice the
        ### largest gap between those points' polygon and the curves (at the middles)
        angles = onp.linspace(0, onp.pi, 8 * max(getattr(curves, "intervals", 0), 1) + 1)
        points = []
        for end in (0, 1):
            for piece in (0, 1):
                rows = data[ends[:, end], piece]  # (section, numbers)
                u, _, _, v, _, _ = curves.evaluate(rows[:, None], None, 0, onp.broadcast_to(angles, (len(sections), len(angles))))
                points.append(self.origins[:, end, None] + u[..., None] * self.u_ends[:, end, None]
                              + v[..., None] * self.v_ends[:, end, None])
        gap = onp.max([onp.max(onp.linalg.norm(p[:, 1:-1:2] - (p[:, :-2:2] + p[:, 2::2]) / 2, axis=-1), axis=1) for p in points], axis=0)
        points = onp.concatenate(points, axis=1)  # (section, point, 3)
        self.boxes = onp.stack([points.min(1) - 2 * gap[:, None], points.max(1) + 2 * gap[:, None]], 1)

    def plane(self, index, t):
        if self.curve is not None:
            origin, u, v, _ = self._frames(index, t)
            return origin, u, v
        w = t[..., None]
        return tuple((1 - w) * x[index, 0] + w * x[index, 1] for x in (self.origins, self.u_ends, self.v_ends))

    def _frames(self, index, t):
        """Of a curved section: the plane at t of the sections `index` (one shape), and its shapes' shares (or None)."""
        frames, share = _frames_on_curve(self.curve, self.gathered[0], index, t)
        return (*frames, None if share is None else [f[0].reshape(t.shape) for f in share])

    def contains(self, index, t, x, y):
        # What this assumes: in the cross-section's plane, each side of the outline is a graph over x (its x runs
        # monotonically in the charts' angle a, from the nose at a = 0 to the trailing edge at pi, as no side that
        # turns back joins another airfoil, `Wing._charts()`), so a point's x meets each side once, and the false
        # position (Illinois) on x(a) - x finds that a; the point is inside where its y lies between the two sides' y
        # there, and x between the nose and the trailing edge.
        curves, n = self.curves, len(index)
        if self.curve is not None:  # The section's own cross-section there, in its axes
            share = self._frames(index, t)[3]
            rows = [g[2] for g in self.gathered]
            shapes = [[s[index] for s in r] if isinstance(r, list) else [r[index]] for r in rows]

            def at(piece, angle, some):  # The coordinates of the outline's point of a side at the angles
                parts = [curves.evaluate(s[some], None, 0, angle) for s in (shapes[piece][:1] if share is None else shapes[piece])]
                w = [1.0] if share is None else [f[some] for f in share]
                return sum(a * p[0] for a, p in zip(w, parts)), sum(a * p[3] for a, p in zip(w, parts))
        else:
            origin, u, v = self.plane(index, t)
            normal = onp.cross(u, v)
            g11, g12, g22 = onp.sum(u * u, -1), onp.sum(u * v, -1), onp.sum(v * v, -1)
            det = nonzero(g11 * g22 - g12**2)
            ends = [(self.sections[index] + end, self.origins[index, end], self.u_ends[index, end], self.v_ends[index, end])
                    for end in (0, 1)]

            def at(piece, angle, some):  # Where the rulings at the angles cross the plane, in its coordinates
                a, b = (o[some] + c[0][:, None] * du[some] + c[3][:, None] * dv[some]
                        for (j, o, du, dv), c in ((e, curves.evaluate(self.data[e[0][some], piece], None, 0, angle)) for e in ends))
                fraction = onp.sum(normal[some] * (origin[some] - a), -1) / nonzero(onp.sum(normal[some] * (b - a), -1))
                r = a + fraction[:, None] * (b - a) - origin[some]
                r1, r2 = onp.sum(u[some] * r, -1), onp.sum(v[some] * r, -1)
                return (g22[some] * r1 - g12[some] * r2) / det[some], (g11[some] * r2 - g12[some] * r1) / det[some]

        everything = onp.arange(n)
        zero, pi = onp.zeros(n), onp.full(n, onp.pi)
        crossings = onp.zeros(n, int)
        for piece in (0, 1):  # Each side, where its x is the point's
            (x0, _), (x1, _) = at(piece, zero, everything), at(piece, pi, everything)
            some = onp.flatnonzero((x >= x0) & (x < x1))
            if not len(some):
                continue
            ### From x = x0 + (x1 - x0) sin^2(a / 2), which it is where the planes are parallel or the section curves (then
            ### exactly, as the charts' x are), by false position of the Illinois kind between 0 and pi
            target, x0, x1 = x[some], x0[some], x1[some]
            angle = 2 * onp.arcsin(onp.sqrt(onp.clip((target - x0) / nonzero(x1 - x0), 0, 1)))
            low, high, g_low, g_high = zero[some], pi[some], x0 - target, x1 - target
            side = onp.zeros(len(some))
            for _ in range(60):
                g = at(piece, angle, some)[0] - target
                if onp.all(onp.abs(g) <= 2e-15 * (1 + onp.abs(target))):  # Converged, to rounding
                    break
                up = g < 0  # The angle is short of the root
                g_low = onp.where(up, g, onp.where(side < 0, g_low / 2, g_low))
                g_high = onp.where(up, onp.where(side > 0, g_high / 2, g_high), g)
                low, high, side = onp.where(up, angle, low), onp.where(up, high, angle), onp.where(up, 1, -1)
                angle = onp.clip((low * g_high - high * g_low) / nonzero(g_high - g_low), low, high)
            crossings[some] += at(piece, angle, some)[1] > y[some]
        for angle in (pi, zero):  # The trailing edge's line, and the nose's (of no length where it is one point)
            (xu, yu), (xl, yl) = at(0, angle, everything), at(1, angle, everything)
            crosses = (x >= onp.minimum(xu, xl)) & (x < onp.maximum(xu, xl))
            yc = yu + (x - xu) * (yl - yu) / nonzero(xl - xu)
            crossings += crosses & (yc > y)
        return crossings % 2 == 1


def _outlines_of_airfoils(curves, data, origins, u_axes, v_axes, has_length, curve=None, curve_values: tuple = ()) -> list:
    """The sections of a wing with a span, as groups of outlines for `_inside()` (`_AirfoilOutlines`)."""
    return _groups_of_outlines(
        lambda sections, parallel: _AirfoilOutlines(curves, data, origins, u_axes, v_axes, sections, parallel),
        lambda sections: _AirfoilOutlines(curves, data, origins, u_axes, v_axes, sections, False, curve, curve_values),
        u_axes, v_axes, has_length, curve,
    )


def _search(
    curves,
    points,
    origins,
    u_axes,
    v_axes,
    normals,
    first,
    second,
    data,
    is_open,
    eps,
    has_length,
    with_ends=True,
    curve=None,
    curve_values=(),
    areas=None,
):
    """
    Find the closest point of the surface to each point, with the values of the inputs only.

    Returns an array (point, 6 + section * piece + cross-section): which patch (as one-hot columns), its parameter and t
    (0 to 1 from the first to the second cross-section), whether each of them is free (not at its end), the sign of the
    distance, and a one-hot column of the cross-section of a flat face, if that is closest.
    With `curve` (a `_Curve`) and its numbers `curve_values` (coefficients, values, data of the curves), its curved
    intervals are curved patches. `areas`: whether each cross-section's curve encloses anything (`curves.has_area()`),
    if known: it depends on the data only, not on the points, and is costly for the many intervals of airfoils of
    coordinates.
    """
    n_xsecs, n_pieces = len(origins), np.shape(first)[1]
    if areas is None:
        areas = [curves.has_area(data[i]) for i in range(n_xsecs)]
    is_open = bool(is_open)
    lo, hi = curves.ranges(first)
    n_sections = n_xsecs - 1
    if curve is None:
        found = _straight_candidates(
            curves, points, origins, u_axes, v_axes, first, second, is_open, eps, has_length
        )
        t_moves = onp.ones(len(found[0]), bool)  # Whether t is free where it is not at an end
        i_point, i_section, i_piece, param, t, on_surface, normal, moves = found
    else:
        i_point, i_section, i_piece, param, t, on_surface, normal, moves, t_moves = _curved_candidates(
            curve, curves, points, origins, u_axes, v_axes, normals, first, second, is_open, eps, has_length,
            *curve_values,
        )
    p = points[i_point]

    ### For each patch, the closest of its candidates: written in the order of decreasing distance, the last wins
    order = onp.argsort(-onp.linalg.norm(p - on_surface, axis=-1), kind="stable")

    def full(values, fill):  # From the candidates to (point, section, piece, ...)
        out = onp.full(
            (len(points), n_sections, n_pieces, *values.shape[1:]), fill, float
        )
        out[i_point[order], i_section[order], i_piece[order]] = values[order]
        return out

    closest = full(on_surface, 0.0)
    distance = full(onp.linalg.norm(p - on_surface, axis=-1), onp.inf)
    moves = full(moves, 0.0) > 0
    t_moves = full(t_moves, 1.0) > 0
    param, t, normal = full(param, 0.0), full(t, 0.0), full(normal, 0.0)
    w = t[..., None]

    ### Flat faces at the ends and at steps: where the point's projection is inside the face, its distance to the plane
    def inside(i):
        q = points - origins[i]
        g11, g12, g22 = (
            onp.dot(x, y)
            for x, y in (
                (u_axes[i], u_axes[i]),
                (u_axes[i], v_axes[i]),
                (v_axes[i], v_axes[i]),
            )
        )
        det = g11 * g22 - g12**2
        if det <= 0 or not areas[i]:
            return None
        r1, r2 = q @ u_axes[i], q @ v_axes[i]
        u, v = (g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det
        return curves.is_inside(data[i], u, v)

    sections = onp.flatnonzero(has_length)
    faces = []  # (cross-section, outward normal, whether the point is over the face)

    def along_loft(i, j):
        n = normals[i] / onp.linalg.norm(normals[i])
        return n if onp.dot(n, origins[j] - origins[i]) >= 0 else -n

    ### (Not of a cross-section without area: a face that is a line or a point has no inside.)
    ### (Without them, with `with_ends` False: the side wall alone, for `signed_distance_to_loft(split_ends=True)`)
    if with_ends and not is_open and inside(sections[0]) is not None:
        i = sections[0]
        faces.append((i, -along_loft(i, i + 1), inside(i)))
    if with_ends and inside(sections[-1] + 1) is not None:
        i = sections[-1] + 1
        faces.append((i, -along_loft(i, i - 1), inside(i)))
    for k in onp.flatnonzero(~has_length):
        before, after = max(k - 1, 0), min(k + 2, n_xsecs - 1)
        forward = normals[k] / onp.linalg.norm(normals[k])
        forward = (
            forward
            if onp.dot(forward, origins[after] - origins[before]) >= 0
            else -forward
        )
        nothing = onp.zeros(len(points), bool)
        in_first, in_second = (
            nothing if x is None else x for x in (inside(k), inside(k + 1))
        )
        if inside(k) is None and inside(k + 1) is None:
            continue
        faces.append(
            (
                k,
                onp.where((in_first & ~in_second)[:, None], forward, -forward),
                in_first != in_second,
            )
        )
    face_distances = (
        onp.stack(
            [
                onp.where(
                    over,
                    onp.abs(
                        onp.sum(
                            (points - origins[i]) * onp.broadcast_to(n, points.shape),
                            -1,
                        )
                    ),
                    onp.inf,
                )
                for i, n, over in faces
            ],
            axis=-1,
        )
        if faces
        else onp.full((len(points), 0), onp.inf)
    )

    ### The closest of all
    flat = distance.reshape(len(points), -1)
    smallest = onp.minimum(flat.min(-1), face_distances.min(-1, initial=onp.inf))
    tie = 1e-9 * (
        smallest
        + onp.max(onp.ptp(origins, axis=0))
        + onp.max(onp.linalg.norm(u_axes, axis=-1))
    )
    rows = onp.arange(len(points))
    ### Of patches as close, one whose normal faces the point: at a sheet of no volume (as between two cross-sections
    ### of no width), its two sides are as close, and the side that faces the point is the one that moves toward it as
    ### the sheet opens (so the derivatives are those of an opening sheet)
    facing = (flat <= (flat.min(-1) + tie)[:, None]) & (
        onp.sum((points[:, None] - closest.reshape(len(points), -1, 3)) * normal.reshape(len(points), -1, 3), -1) > 0
    )
    best = onp.where(
        facing.any(-1), onp.argmin(onp.where(facing, flat, onp.inf), axis=-1), onp.argmin(flat, axis=-1)
    )
    is_face = face_distances.min(-1, initial=onp.inf) < flat.min(-1)
    face = face_distances.argmin(-1) if faces else onp.zeros(len(points), int)

    ### The sign: whether the point is inside, by itself (`_inside()`): in the plane of the cross-section through it,
    ### inside the outline of the surface there
    if isinstance(curves, _Superellipses):
        outlines = _outlines_of_superellipses(data, origins, u_axes, v_axes, has_length, curve, curve_values)
    else:
        outlines = _outlines_of_airfoils(curves, data, origins, u_axes, v_axes, has_length, curve, curve_values)
    sign = onp.where(_inside(points, outlines), -1.0, 1.0)

    ### The answer, as numbers
    lo_flat = onp.broadcast_to(lo, (n_sections, n_pieces)).reshape(-1)
    hi_flat = onp.broadcast_to(hi, (n_sections, n_pieces)).reshape(-1)
    n_patches = n_sections * n_pieces
    face_xsecs = onp.array([i for i, _, _ in faces], int)
    result = onp.zeros((len(points), _COLUMNS + n_patches + n_xsecs))
    result[rows, _COLUMNS + best] = (
        1  # Also for a face, so that its numbers are those of a patch
    )
    result[:, 0] = param.reshape(len(points), -1)[rows, best]
    result[:, 1] = t.reshape(len(points), -1)[rows, best]
    result[:, 2] = (
        (result[:, 0] > lo_flat[best])
        & (result[:, 0] < hi_flat[best])
        & moves.reshape(len(points), -1)[rows, best]
    )
    result[:, 3] = (
        (result[:, 1] > 0) & (result[:, 1] < 1) & t_moves.reshape(len(points), -1)[rows, best]
    )
    result[:, 4] = sign
    if faces:
        result[rows, _COLUMNS + n_patches + face_xsecs[face]] = is_face
        height = onp.sum(
            (points - origins[face_xsecs[face]]) * normals[face_xsecs[face]], -1
        )
        ### (On its plane, from the side of the face that is outside)
        orientation_of_face = onp.stack(
            [
                onp.sign(onp.sum(onp.broadcast_to(n, points.shape) * normals[i], -1))
                for i, n, _ in faces
            ],
            -1,
        )[rows, face]
        result[:, 5] = onp.where(
            is_face,
            onp.where(height != 0, sign * onp.sign(height), orientation_of_face),
            0,
        )
    return result


### The distance, in the library of the inputs


def _closest(
    curves, points, info, origins, u_axes, v_axes, normals, first, second, curve=None, curve_arrays=()
):
    """
    The signed distance from the closest point that `_search()` found, after one more step of Newton's method there,
    in the library of the inputs. (The step is zero, but its derivatives are not.) With `curve` (a `_Curve`) and its
    arrays (coefficients, values, data of the curves), its curved intervals are curved patches.
    """
    n_sections, n_pieces = np.shape(first)[:2]
    n_patches = n_sections * n_pieces
    param, t, free_param, free_t, sign, face_sign = (
        info[..., i] for i in range(_COLUMNS)
    )
    patch, face = (
        info[..., _COLUMNS : _COLUMNS + n_patches],
        info[..., _COLUMNS + n_patches :],
    )

    def gather(
        table,
    ):  # From (section, piece, ...) to (point, ...), for the closest patch of each point
        return patch @ np.reshape(table * onp.ones((1, n_pieces, 1)), (n_patches, -1))

    frames_a = tuple(gather(x[:-1, None, :]) for x in (origins, u_axes, v_axes))
    frames_b = tuple(gather(x[1:, None, :]) for x in (origins, u_axes, v_axes))
    (a, da, dda), (b, db, ddb) = _patch_points(
        curves, frames_a, frames_b, gather(first), gather(second), param
    )
    w = t[..., None]
    along, d_along = b - a, db - da
    offset = a + w * along - points
    tangent = da + w * d_along
    bend = dda + w * (ddb - dda)
    g_param, g_t = _dot(offset, tangent), _dot(offset, along)
    h_pp = _dot(tangent, tangent) + _dot(offset, bend)
    h_pt = _dot(tangent, along) + _dot(offset, d_along)
    h_tt = _dot(along, along)
    both = free_param * free_t
    det = nonzero(h_pp * h_tt - h_pt**2)
    step_param = np.where(
        both > 0,
        (h_pt * g_t - h_tt * g_param) / det,
        free_param * -g_param / nonzero(h_pp),
    )
    step_t = np.where(
        both > 0, (h_pt * g_param - h_pp * g_t) / det, free_t * -g_t / nonzero(h_tt)
    )
    sp, st = step_param[..., None], step_t[..., None]
    ### (Where the curvature of the distance along the surface is zero, the search leaves the parameter fixed)
    closest = (
        offset
        + points
        + tangent * sp
        + along * st
        + bend * sp**2 / 2
        + d_along * sp * st
    )
    to_side = sign * square_root(_dot(closest - points, closest - points))
    if curve is not None:
        to_side = np.where(
            patch @ onp.repeat(curve.curved, n_pieces).astype(float) > 0,
            sign * _to_curved_patch(curve, curves, points, patch, param, t, free_param, free_t, *curve_arrays),
            to_side,
        )
    face_normal = face @ normals
    height = _dot(points - face @ origins, face_normal)
    on_face = np.sum(face, axis=-1) > 0
    distance = np.where(on_face, face_sign * height, to_side)
    return distance


def _to_curved_patch(curve, curves, points, patch, param, t, free_param, free_t, coefficients, values, data):
    """The distance to the closest point of a curved patch, after one more step of Newton's method; see `_closest()`."""
    n_sections, n_xsecs = len(curve.curved), len(curve.curved) + 1
    n_pieces = np.shape(patch)[-1] // n_sections
    sections = onp.repeat(onp.arange(n_sections), n_pieces)  # Of each patch
    pieces = onp.tile(onp.arange(n_pieces), n_sections)

    gathered_values = [
        (patch @ onp.eye(n_xsecs)[curve.slots[sections, k]]) @ values for k in range(4)
    ]
    coefficient = (patch @ onp.eye(n_sections)[sections]) @ coefficients
    if curve.per_section:
        curve_data = patch @ np.reshape(data, (n_sections * n_pieces, -1))
    else:
        n_rows = np.shape(data)[0]  # Of the cross-sections, then of the tangents (`Wing._curve_shapes()`)
        flat = np.reshape(data, (n_rows * n_pieces, -1))
        curve_data = [
            (patch @ onp.eye(n_rows * n_pieces)[curve.shape_slots[sections, k] * n_pieces + pieces]) @ flat
            for k in range(4)
        ]
    P, Pp, Pt, Ppp, Ppt, Ptt = _curved_patch(curve, curves, coefficient, gathered_values, curve_data, param, t)
    offset = P - points
    g_param, g_t = _dot(offset, Pp), _dot(offset, Pt)
    h_pp = _dot(Pp, Pp) + _dot(offset, Ppp)
    h_pt = _dot(Pp, Pt) + _dot(offset, Ppt)
    h_tt = _dot(Pt, Pt) + _dot(offset, Ptt)
    both = free_param * free_t
    det = nonzero(h_pp * h_tt - h_pt**2)
    step_param = np.where(both > 0, (h_pt * g_t - h_tt * g_param) / det, free_param * -g_param / nonzero(h_pp))
    step_t = np.where(both > 0, (h_pt * g_param - h_pp * g_t) / det, free_t * -g_t / nonzero(h_tt))
    sp, st = step_param[..., None], step_t[..., None]
    closest = P + Pp * sp + Pt * st + Ppp * sp**2 / 2 + Ppt * sp * st + Ptt * st**2 / 2
    return square_root(_dot(closest - points, closest - points))


def signed_distance_to_loft(points, loft, split_ends=False):
    """
    Return the signed distance from points (..., 3) to a loft, exactly; see the top of this module.

    With `split_ends`, an array (..., 3) instead: the signed distance to its side wall (the loft without its two end
    faces; steps stay in it), and to the planes of the first and the last cross-section that has a length beside it,
    positive away from the body. Inside, their maximum is the signed distance, as an end face meets the side wall at a
    convex rim; outside, it has the right sign. Where the loft is open at its start (the root of a symmetric wing at
    y = 0), there is no first face: that column repeats the side wall's distance.
    It needs the whole loft on one side of each end's plane; see `_check_end_planes()`.
    """
    first, second = loft.curves.ends()
    arrays = [loft.origins, loft.u_axes, loft.v_axes, loft.normals, first, second]
    shape = np.shape(points)[:-1]
    flat = np.reshape(points, (-1, 3))
    if 0 in shape:  # No points: no distances
        return 0 * points if split_ends else 0 * points[..., 0]  # (In the library of the points)

    curve = loft.curve
    curve_arrays: tuple = ()
    if curve is not None:  # Its coefficients, values, and the data of the tangents of a wing (`_Curve.shape_slots`)
        tangents = curve.tangent_data if curve.tangent_data is not None else loft.curves.xsec_data()[:0]
        curve_arrays = (curve.coefficients, curve.values, tangents)

    def search(*values):
        curve_values = ()
        if curve is not None:  # Its coefficients and values, and the data of its curves
            *values, coefficients, curve_numbers, tangent_numbers = values
            curve_data = values[5] if curve.per_section else onp.concatenate([values[7], tangent_numbers])
            curve_values = (coefficients, curve_numbers, curve_data)
        ### Each point's row depends on that point only: in blocks, as the candidates hold copies of their patches'
        ### data (thousands of numbers each, for an airfoil of coordinates), so at most _BLOCK numbers of those
        flat_points, rest = values[0], values[1:]
        numbers = np.shape(first)[2]
        if curve is not None and not curve.per_section and getattr(loft.curves, "intervals", 0):
            numbers = 4 * numbers  # The pieces of `_curved_candidates()` hold 4 airfoils each (`_Blend`)
        per_point = np.shape(first)[0] * np.shape(first)[1] * (numbers + _SAMPLES)
        block = max(1, _BLOCK // per_point)
        with onp.errstate(
            all="ignore"
        ):  # Of branches of `np.where()` that do not count
            areas = [loft.curves.has_area(d) for d in values[7]]  # Once, for all blocks
            return onp.concatenate(
                [
                    _search(
                        loft.curves,
                        flat_points[i : i + block],
                        *rest,
                        loft.has_length,
                        with_ends=not split_ends,
                        curve=curve,
                        curve_values=curve_values,
                        areas=areas,
                    )
                    for i in range(0, max(len(flat_points), 1), block)
                ]
            )

    inputs = [
        flat,
        *arrays,
        loft.curves.xsec_data(),
        loft.is_open * onp.ones(1),
        _precision(flat, *arrays, *curve_arrays) * onp.ones(1),
        *curve_arrays,
    ]
    n_patches = np.shape(first)[0] * np.shape(first)[1]
    width = _COLUMNS + n_patches + len(loft.origins)
    info = _with_values(search, (np.shape(flat)[0], width), inputs)
    data = first if curve is None or curve.per_section else loft.curves.xsec_data()  # (Of the search, for the curve)
    if curve is None:
        distance = _closest(loft.curves, flat, info, *arrays)
    else:
        data = first if curve.per_section else np.concatenate([loft.curves.xsec_data(), curve_arrays[2]])
        distance = _closest(loft.curves, flat, info, *arrays, curve=curve, curve_arrays=(*curve_arrays[:2], data))
    if not split_ends:
        return np.reshape(distance, shape)

    sections = onp.flatnonzero(onp.asarray(loft.has_length, bool))
    _check_end_planes(loft, sections)

    def end_plane(i, j):
        """Signed distance to the plane of cross-section i, positive on the side away from its neighbor j."""
        normal = loft.normals[i] / np.linalg.norm(loft.normals[i])
        toward = _dot(loft.origins[j] - loft.origins[i], normal)
        return np.where(toward >= 0, -1, 1) * _dot(flat - loft.origins[i], normal)

    start = sections[0]
    planes = [
        np.where(loft.is_open, distance, end_plane(start, start + 1)),
        end_plane(sections[-1] + 1, sections[-1]),
    ]
    return np.reshape(np.stack([distance, *planes], axis=-1), (*shape, 3))


def _check_end_planes(loft, sections):
    """
    Raise a `ValueError` where a point of a cross-section lies beyond the plane of an end (as where a wing turns back
    by more than 90 degrees): then the split of `signed_distance_to_loft(split_ends=True)` is wrong inside. Checked on
    the values of the geometry (for unknowns of an `Opti`, their initial guess); without values (as when JAX traces),
    not at all.
    """
    from aerosandbox.numpy._dispatch import get_value

    first, second = loft.curves.ends()
    values = [
        onp.asarray(get_value(x), float)
        for x in (loft.origins, loft.u_axes, loft.v_axes, loft.normals, first, second)
    ]
    if not all(onp.all(onp.isfinite(x)) for x in values):
        return
    origins, u_axes, v_axes, normals, first, second = values
    n_sections, n_pieces = first.shape[:2]
    lo, hi = loft.curves.ranges(first)
    samples = lo[:, :, None] + onp.linspace(0, 1, 4 * _SAMPLES) * (hi - lo)[:, :, None]
    shape = (n_sections, n_pieces, 3)
    (a, *_), (b, *_) = _patch_points(
        loft.curves,
        tuple(
            x[:, :, None]
            for x in _frames(origins, u_axes, v_axes, slice(None, -1), shape)
        ),
        tuple(
            x[:, :, None]
            for x in _frames(origins, u_axes, v_axes, slice(1, None), shape)
        ),
        first[:, :, None],
        second[:, :, None],
        samples,
    )
    points = onp.concatenate([a.reshape(-1, 3), b.reshape(-1, 3)])
    if loft.curve is not None:  # And of the curve between them, which can bulge beyond an end's plane
        curve = loft.curve
        data = first if curve.per_section else loft.curves.xsec_data()
        if not curve.per_section and curve.tangent_data is not None:
            data = np.concatenate([data, curve.tangent_data])
        numbers = [onp.asarray(get_value(x), float) for x in (curve.coefficients, curve.values, data)]
        points = onp.concatenate([points, _curve_points(curve, loft.curves, *numbers, lo, hi, 4 * _SAMPLES, 17)])
    tolerance = 1e-9 * (1 + onp.max(onp.ptp(points, axis=0)))  # Of rounding errors
    is_open = bool(onp.asarray(get_value(loft.is_open)))
    for i, j, which in (
        (sections[0], sections[0] + 1, "first"),
        (sections[-1] + 1, sections[-1], "last"),
    ):
        if which == "first" and is_open:
            continue
        normal = normals[i] / onp.linalg.norm(normals[i])
        away = -normal if onp.dot(origins[j] - origins[i], normal) >= 0 else normal
        beyond = onp.max((points - origins[i]) @ away)
        if beyond > tolerance:
            raise ValueError(
                f"`split_ends=True` needs the whole part on one side of the plane of its {which} cross-section, but "
                f"some of it is {beyond:.3g} m beyond it (as where a wing turns back by more than 90 degrees). Then the "
                f"three distances do not give the distance inside: use `signed_distance(points)` instead."
            )


def _with_values(f, shape, inputs):
    """
    Return f(*inputs) for the values of the inputs, as an array of their library without derivatives. `f` takes and
    returns arrays of NumPy, of shape `shape`. In an optimization, it is one step of the graph; when JAX traces, it
    runs later, with the values.
    """
    library = np.library_of(inputs)
    if library is None:
        return f(*inputs)
    if library == "unsolved":
        from aerosandbox.numpy._unsolved import Operation

        shapes = [np.shape(x) for x in inputs]

        def compute(*flat):
            return f(
                *[onp.reshape(onp.asarray(x, float), s) for x, s in zip(flat, shapes)]
            )

        def to_casadi(*matrices):
            return _NumbersOnly(compute, [int(onp.prod(s)) for s in shapes], shape)(
                *matrices
            )

        return Operation("signed_distance_search", compute, to_casadi)(
            *[np.reshape(x, (-1,)) for x in inputs]
        )
    if np.is_symbolic(inputs):
        if library == "jax":
            from aerosandbox.numpy._dispatch import call_later

            return call_later(lambda *values: (f(*values),), (shape,), list(inputs))[0]
        return _for_each_case(f, inputs)
    values = [onp.asarray(np.get_value(x), float) for x in inputs]
    return convert_like(f(*values), inputs)


def _for_each_case(f, inputs):
    """Under `torch.vmap()`: run `f` for each case of the batch, and return the results as a batch, too."""
    import torch
    from torch._C import _functorch

    from aerosandbox.numpy._torch import get_cases

    all_cases = [get_cases(x) if isinstance(x, torch.Tensor) else [x] for x in inputs]
    cases = [c for c in all_cases if c is not None]
    if len(cases) < len(all_cases):
        raise NotImplementedError(
            "`signed_distance()` searches for the nearest point by the values of its inputs, which nobody can read while a "
            "CUDA graph is captured. Call it outside of the graph."
        )
    batched = [x for x in inputs if np.is_symbolic(x)]
    level = _functorch.maybe_get_level(batched[0])
    if any(np.is_symbolic(_functorch.get_unwrapped(x)) for x in batched):
        raise NotImplementedError(
            "`signed_distance()` works under one `torch.vmap()`, not under several."
        )
    n = max(len(c) for c in cases)
    results = onp.stack(
        [f(*[c[i if len(c) > 1 else 0] for c in cases]) for i in range(n)]
    )
    floating = [x.dtype for x in batched if x.is_floating_point()]
    tensor = torch.as_tensor(
        results, dtype=floating[0] if floating else torch.get_default_dtype()
    )
    return np.adopt(_functorch._add_batch_dim(tensor, 0, level))


_kept_callbacks = []  # CasADi takes no reference to the Python objects of its callbacks


def _NumbersOnly(compute, sizes, shape):
    """A function of CasADi that computes numbers from the values of its inputs, with derivatives of zero."""
    import casadi as cas

    class _ValuesCallback(cas.Callback):
        def __init__(self):
            cas.Callback.__init__(self)
            self.construct("signed_distance_search", {})

        def get_n_in(self):
            return len(sizes)

        def get_n_out(self):
            return 1

        def get_sparsity_in(self, i):
            return cas.Sparsity.dense(sizes[i], 1)

        def get_sparsity_out(self, i):
            return cas.Sparsity.dense(*shape)

        def has_jacobian(self):
            return True

        def get_jacobian(self, name, inames, onames, opts):
            symbols = [cas.MX.sym(f"x{i}", k) for i, k in enumerate(sizes)]
            output = cas.MX.sym("y", *shape)
            zeros = [cas.MX(cas.Sparsity(int(onp.prod(shape)), k)) for k in sizes]
            return cas.Function(name, [*symbols, output], zeros, inames, onames, opts)

        def eval(self, arguments):
            ### The optimizer asks for values, Jacobians, and Hessians at the same point, one after the other
            values = [onp.asarray(a).ravel() for a in arguments]
            key = b"".join(v.tobytes() for v in values)
            if key not in results:
                results.clear()
                results[key] = cas.DM(compute(*values))
            return [results[key]]

    results = {}
    callback = _ValuesCallback()
    _kept_callbacks.append(callback)

    def apply(*matrices):
        return callback(
            *[m if isinstance(m, cas.MX) else cas.DM(onp.ravel(m)) for m in matrices]
        )

    return apply


### The parts of a loft, as arrays


class _Loft:
    """
    Cross-sections in planes, joined by straight lines.

    Parameters: `origins`, `u_axes`, `v_axes` (cross-section, 3): a point (u, v) of a curve is at
    `origin + u * u_axis + v * v_axis`. `normals` (cross-section, 3): of the planes, along the loft. `curves`: an
    `_Airfoils` or `_Superellipses`. `has_length` (section,): False for a step. `is_open`: whether the loft goes on
    before its first cross-section, as a wing does in its mirror image. `curve`: for a smooth loft, a `_Curve`.
    """

    def __init__(
        self, origins, u_axes, v_axes, normals, curves, has_length, is_open=False, curve=None
    ):
        self.origins, self.u_axes, self.v_axes, self.normals = (
            origins,
            u_axes,
            v_axes,
            normals,
        )
        self.curves, self.has_length, self.is_open = (
            curves,
            onp.asarray(has_length, bool),
            is_open,
        )
        self.curve = curve


def _patch_points(curves, frames_a, frames_b, data_a, data_b, param):
    """
    Points A and B of both ends of patches, and their first and second derivatives by the parameter, (..., 3) each.
    """
    out = []
    for end, (origin, u_axis, v_axis), data, other in (
        (0, frames_a, data_a, data_b),
        (1, frames_b, data_b, data_a),
    ):
        u, du, ddu, v, dv, ddv = curves.evaluate(data, other, end, param)
        out.append(
            (
                origin + u[..., None] * u_axis + v[..., None] * v_axis,
                du[..., None] * u_axis + dv[..., None] * v_axis,
                ddu[..., None] * u_axis + ddv[..., None] * v_axis,
            )
        )
    return out


### Curved patches, of smooth lofts


class _Curve:
    """
    The curved intervals of a smooth loft (`loft="smooth"`; see `aerosandbox.geometry._loft`). There, the surface is
    the limit of its straight pieces, which the analyses see: at the fraction t of an interval, the cross-section is
    placed and sized as the cross-sections of the pieces are, by the curve's blend of the numbers of the sections
    around it, and its axes made unit vectors again (the frame-based surface). A point of it is

        P(p, t) = O(t) + A(p, t) U(t) + B(p, t) V(t),

    with O the origin and U, V the axes of the cross-section, and (A, B) its curve at the parameter p: of a wing, the
    sum of its 4 shapes (the section's two airfoils and their tangents along the curve, `Wing._curve_shapes()`), each
    times its share, as `subdivide_sections()` blends them (at the same parameter, the same x/c of each side, see
    `aerosandbox.geometry._chart`); of a fuselage, the superellipse of the shape along the loft (`_loft.limited_curve()`),
    as `Fuselage.subdivide_sections()` and `volume()` do (`_superellipse_on_curve()`). (Blending the sections' curves point by point would be a different surface wherever the frames turn,
    thinner by about 8% in the bend of a winglet.) Their derivatives by t are in closed form, from those of the
    curve's weights, and of unit vectors: for a = sum of w_j a_j, d(a / |a|) = (a' - â (â . a')) / |a|.

    Parameters
    ----------
    kind : "wing" or "fuselage".
    curved : (section,) which intervals curve, numbers.
    coefficients : (section, 18 of a fuselage, 24 or 33 of a wing): of interval i, the factors of the Hermite basis functions
        (`_loft.hermite_bases()`) in the weights of the cross-sections i - 1 to i + 2, 4 each (zero where there is none);
        of a fuselage, then the limited tangents of its shape at both ends (`_loft.limited_curve()`); of a wing, then
        the omegas and sigmas of its 4 shapes (`Wing._curve_shapes()`, whose data are in the rows
        `shape_slots` of its cross-sections' and `tangent_data`), and of a wing whose root is cut by the plane of symmetry (`Wing._skin_frames()`), then how far that moves its origin and axes at the
        start of the interval (zero but at the root), which the cross-section at t moves by max(0, 1 - PIECES t) times
        that, as `mesh_body()` cuts the first of the straight pieces.
    values : (cross-section, m): of a wing, the leading edge, the chord vector (c cos(twist), c sin(twist)) in its
        frames' terms, the chord, the direction of the untwisted chord, and `Wing._span_sign()`; of a fuselage, the center, unit normal, up direction (zero if
        `has_up` is False), half width, half height, and shape.
    shared : whether the cross-sections have one curve (the same airfoil or shape): then (A, B) depends on p only.
    """

    def __init__(self, kind, curved, coefficients, values, shared, has_up=False):
        self.kind, self.curved = kind, onp.asarray(curved, bool)
        self.coefficients, self.values = coefficients, values
        self.shared, self.has_up = bool(shared), bool(has_up)
        ### Whether the data of its curves are those of the sections (`ends()`), else those of the cross-sections: a
        ### fuselage's shape along the curve is in `values`, and the sections' data give the charts
        self.per_section = self.shared or kind == "fuselage"
        n_sections = len(self.curved)
        self.slots = onp.clip(
            onp.arange(n_sections)[:, None] - 1 + onp.arange(4), 0, n_sections
        )  # The cross-sections of each interval's weights
        ### Of a wing: the rows of the data of its 4 shapes (`Wing._curve_shapes()`), those of the cross-sections and
        ### then of the tangents (`tangent_data`, (tangent, piece, numbers))
        self.shape_slots = onp.arange(n_sections)[:, None] + onp.array([0, 0, 1, 1])
        self.tangent_data = None
        self.tangent_charts: list = []  # (Their charts)


def _cross(a, b):
    a0, a1, a2 = (a[..., i] for i in range(3))
    b0, b1, b2 = (b[..., i] for i in range(3))
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


def _unit(a, a1, a2):
    """a / |a| and its first and second derivatives, from those of a."""
    r = nonzero(square_root(_dot(a, a)))[..., None]
    n = a / r
    r1 = _dot(n, a1)[..., None]
    n1 = (a1 - n * r1) / r
    n2 = (a2 - 2 * n1 * r1 - n * (_dot(n1, a1) + _dot(n, a2))[..., None]) / r
    return n, n1, n2


def _product(f, g):
    """The derivatives of f * g (f scalars (...), g vectors (..., 3), or both vectors, crossed), orders 0 to 2."""
    times = _cross if np.ndim(f[0]) == np.ndim(g[0]) else (lambda x, y: x[..., None] * y)
    return [
        times(f[0], g[0]),
        times(f[1], g[0]) + times(f[0], g[1]),
        times(f[2], g[0]) + 2 * times(f[1], g[1]) + times(f[0], g[2]),
    ]


def _curve_frames(curve, coefficients, values, t):
    """
    The cross-section at t of curved intervals: its origin and axes, and if not `shared`, the share of each of the 4
    cross-sections' curves (of a fuselage, its shape instead), each with its first and second derivatives by t; see
    `_curved_patch()`.
    """
    from aerosandbox.geometry._loft import hermite_bases

    bases = [hermite_bases(t, d) for d in range(4)]
    w = [  # Of each order of derivative by t, of each cross-section
        [sum(coefficients[..., 4 * k + b] * basis[b] for b in range(4)) for k in range(4)]
        for basis in bases
    ]

    def mix(d, columns):
        return sum(w[d][k][..., None] * values[k][..., columns] for k in range(4))

    def mix1(d, column):
        return sum(w[d][k] * values[k][..., column] for k in range(4))

    origin = [mix(d, slice(0, 3)) for d in range(3)]
    if curve.kind == "wing":
        x = values[0][..., 6:9]  # The direction of the untwisted chord
        # The span direction follows the leading edge, in the plane normal to x, toward +y as the wing's frames
        span = [mix(d, slice(0, 3)) for d in range(1, 4)]
        span = [values[0][..., 9:10] * s for s in _unit(*(s - _dot(s, x)[..., None] * x for s in span))]
        normal = [_cross(x, s) for s in span]
        cx, cz = ([mix1(d, column) for d in range(3)] for column in (3, 4))
        zero = 0 * x
        xs = [x, zero, zero]
        u_axis = [a - b for a, b in zip(_product(cx, xs), _product(cz, normal))]
        v_axis = [a + b for a, b in zip(_product(cx, normal), _product(cz, xs))]
        if np.shape(coefficients)[-1] > 24:  # The root of a symmetric wing, cut by its plane, as the first piece is
            from aerosandbox.geometry._loft import PIECES

            first = (t < 1 / PIECES + 0 * coefficients[..., 0])[..., None]  # (Its pieces' first cross-section)
            fraction = np.where(first, 1 - PIECES * t[..., None], 0.0)
            for k, axis in enumerate((origin, u_axis, v_axis)):
                cut = coefficients[..., 24 + 3 * k : 27 + 3 * k]
                axis[0], axis[1] = axis[0] - fraction * cut, axis[1] + np.where(first, PIECES * cut, 0.0)
    else:
        x_axis = _unit(*(mix(d, slice(3, 6)) for d in range(3)))
        if curve.has_up:
            up = [mix(d, slice(6, 9)) for d in range(3)]
            along = _product([_dot(up[0], x_axis[0]),
                              _dot(up[1], x_axis[0]) + _dot(up[0], x_axis[1]),
                              _dot(up[2], x_axis[0]) + 2 * _dot(up[1], x_axis[1]) + _dot(up[0], x_axis[2])],
                             x_axis)
            z_axis = _unit(*(a - b for a, b in zip(up, along)))
            y_axis = _product(z_axis, x_axis)
        else:  # Horizontal, as in `_compute_frame_from_normal()`
            horizontal = [np.stack([-a[..., 1], a[..., 0], 0 * a[..., 0]], axis=-1) for a in x_axis]
            y_axis = _unit(*horizontal)
            vertical = (_dot(horizontal[0], horizontal[0]) < 1e-20)[..., None]
            y_axis = [np.where(vertical, onp.array([0.0, d == 0, 0.0]), y) for d, y in enumerate(y_axis)]
            z_axis = _product(x_axis, y_axis)
        u_axis = _product([mix1(d, 9) for d in range(3)], y_axis)
        v_axis = _product([mix1(d, 10) for d in range(3)], z_axis)

    share = None
    if curve.kind == "fuselage":
        if not curve.shared:  # The exponent of the superellipse, with its limited tangents (`_loft.limited_curve()`)
            share = [bases[d][0] * values[1][..., 11] + bases[d][1] * coefficients[..., 16] + bases[d][2] * values[2][..., 11]
                     + bases[d][3] * coefficients[..., 17] for d in range(3)]
    elif not curve.shared:  # The 4 shapes of `Wing._curve_shapes()`: shares f_k = g_k / s, g_k = h_k(t) omega_k
        ### and s = sum(g_k sigma_k), with h the Hermite basis functions; omega and sigma in the coefficients
        omega, sigma = ([coefficients[..., 16 + 4 * c + k] for k in range(4)] for c in (0, 1))
        g = [[bases[d][k] * omega[k] for k in range(4)] for d in range(3)]
        s = [sum(g[d][k] * sigma[k] for k in range(4)) for d in range(3)]
        s0 = nonzero(s[0])
        share = []
        for k in range(4):
            f0 = g[0][k] / s0
            f1 = (g[1][k] - f0 * s[1]) / s0
            f2 = (g[2][k] - 2 * f1 * s[1] - f0 * s[2]) / s0
            share.append((f0, f1, f2))
    return origin, u_axis, v_axis, share


def _curved_patch(curve, curves, coefficients, values, data, param, t):
    """
    P(p, t) and its derivatives P_p, P_t, P_pp, P_pt, P_tt, (..., 3) each, at points of curved patches; see `_Curve`.
    `coefficients` (..., 16) are those of the interval of each, `values` a list of 4 arrays (..., m), of its
    cross-sections i - 1 to i + 2, and `data` the numbers of its curve: (..., numbers), or if not `per_section`, a list
    of 4 of them.
    """
    origin, u_axis, v_axis, share = _curve_frames(curve, coefficients, values, t)

    ### The curve, (A, B), and its derivatives by p and t
    if share is not None and curve.kind == "fuselage":
        a, b = _superellipse_on_curve(data, share, param)
    elif share is None:
        u, du, ddu, v, dv, ddv = curves.evaluate(data, None, 0, param)
        zero = 0 * u
        a = {(0, 0): u, (0, 1): du, (0, 2): ddu, (1, 0): zero, (1, 1): zero, (2, 0): zero}
        b = {(0, 0): v, (0, 1): dv, (0, 2): ddv, (1, 0): zero, (1, 1): zero, (2, 0): zero}
    else:
        curves_k = [curves.evaluate(data[k], None, 0, param) for k in range(4)]
        a, b = {}, {}
        for out, offset in ((a, 0), (b, 3)):
            for dt, dp in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)):
                out[dt, dp] = sum(share[k][dt] * curves_k[k][offset + dp] for k in range(4))

    def term(c, axis, dt, dp):  # The derivative of c * axis, dt times by t and dp times by p
        if dt == 0:
            return c[0, dp][..., None] * axis[0]
        if dt == 1:
            return c[1, dp][..., None] * axis[0] + c[0, dp][..., None] * axis[1]
        return c[2, 0][..., None] * axis[0] + 2 * c[1, 0][..., None] * axis[1] + c[0, 0][..., None] * axis[2]

    def point(dt, dp):
        out = term(a, u_axis, dt, dp) + term(b, v_axis, dt, dp)
        return out + origin[dt] if dp == 0 else out

    return point(0, 0), point(0, 1), point(1, 0), point(0, 2), point(1, 1), point(2, 0)


def _superellipse_on_curve(data, shape, x):
    """
    The curve (A, B) of the cross-section of a smooth fuselage whose shape changes along the curve, and its derivatives,
    as {(times by t, times by p): ...}: the superellipse |u|^n + |v|^n = 1 of the curve's exponent n(t) (`shape`: it
    and its first two derivatives by t). `data` (..., [n, chart, sign, R]) are those of its section (see
    `_Superellipses`): the parameter x runs over its range, +-2^(-1/R), in proportion to the coordinate of the chart,
    u = X 2^(-1/n) with X = x 2^(1/R) from -1 to 1. So at every t, the pieces meet where |u| = |v|, the other coordinate
    is (1 - |X|^n / 2)^(1/n), and the parameter moves the point at a speed that is nowhere zero. (Where n = R, this is
    the chart of `_Superellipses`.)
    """
    chart, sign, R = data[..., 1], data[..., 2], data[..., 3]
    n, n1, n2 = shape
    scale = 2 ** (1 / R)
    X = x * scale
    ln2 = onp.log(2)
    ### The chart's coordinate: u = X c, with c = 2^(-phi) and phi = 1 / n
    phi, phi1, phi2 = 1 / n, -n1 / n**2, -n2 / n**2 + 2 * n1**2 / n**3
    c = 2 ** (-phi)
    c1, c2 = -ln2 * phi1 * c, c * (ln2**2 * phi1**2 - ln2 * phi2)
    u = {(0, 0): X * c, (0, 1): scale * c, (0, 2): 0 * X, (1, 0): X * c1, (1, 1): scale * c1, (2, 0): X * c2}
    ### The other: v = g^phi, with g = 1 - E / 2 and E = |X|^n, from 1/2 to 1. (Each power of |X| times log |X| is
    ### zero at X = 0, where its limit is.)
    ax, s = np.abs(X), np.sign(X)
    log = np.log(nonzero(ax))
    E, E1 = _power(ax, n), _power(ax, n - 1)
    E_t, E_tt = E * log * n1, E * (log**2 * n1**2 + log * n2)
    E_x, E_xx, E_xt = n * s * E1, n * (n - 1) * _power(ax, n - 2), s * E1 * n1 * (1 + n * log)
    g = 1 - E / 2
    G = np.log(g)
    g_t, g_tt, g_x, g_xx, g_xt = (-e / 2 / g for e in (E_t, E_tt, E_x, E_xx, E_xt))  # Each over g
    F_t = phi1 * G + phi * g_t  # Of F = phi log g, so that v = exp(F)
    F_tt = phi2 * G + 2 * phi1 * g_t + phi * (g_tt - g_t**2)
    F_x = phi * g_x
    F_xx = phi * (g_xx - g_x**2)
    F_xt = phi1 * g_x + phi * (g_xt - g_x * g_t)
    v0 = sign * g**phi
    v = {
        (0, 0): v0,
        (0, 1): scale * v0 * F_x,
        (0, 2): scale**2 * v0 * (F_x**2 + F_xx),
        (1, 0): v0 * F_t,
        (1, 1): scale * v0 * (F_x * F_t + F_xt),
        (2, 0): v0 * (F_t**2 + F_tt),
    }
    on_side = chart > 0  # There, the parameter goes along v
    a = {key: np.where(on_side, v[key], u[key]) for key in u}
    b = {key: np.where(on_side, u[key], v[key]) for key in u}
    return a, b


def _gather_curve(curve, coefficients, values, data, sections, pieces):
    """The numbers of `_curved_patch()` for patches (section, piece), in NumPy; `data` (cross-section or section,
    piece, numbers): of the sections if `per_section`, else of the cross-sections."""
    slots = curve.slots[sections]
    if curve.per_section:
        curve_data = data[sections, pieces]
    else:
        curve_data = [data[curve.shape_slots[sections, k], pieces] for k in range(4)]
    return coefficients[sections], [values[slots[:, k]] for k in range(4)], curve_data


def _interval_lengths(data, k: int, m: int) -> tuple:
    """The lengths of the intervals of `_Airfoils`' polynomials (where they are picked, from, to), in a and in sin^2."""
    picked_from, picked_to = (onp.clip(data[..., 2 * k + i * m : 2 * k + (i + 1) * m], 0, 1) for i in (0, 1))
    f_lengths = onp.maximum(picked_to - picked_from, 0)
    a_lengths = onp.maximum(2 * onp.arcsin(onp.sqrt(picked_to)) - 2 * onp.arcsin(onp.sqrt(picked_from)), 0)
    return a_lengths, f_lengths


def _extent(curves, data):
    """Bounds of |u| and |v| of the curves of `data` (..., numbers), for any parameter."""
    if isinstance(curves, _Superellipses):
        one = onp.ones(data.shape[:-1])
        return one, one
    k, m = curves.exponents.shape[1], curves.intervals
    bounds = []
    if m:
        lengths = _interval_lengths(data, k, m)
    n = len(curves.binomials)
    for c in range(2):  # Each power of sin and cos is at most 1; a spline's power s^n at most its interval's length^n
        ### Except Kulfan's terms: weights times Bernstein polynomials, which sum to 1, times sin cos^2 <= 2 / 3^1.5
        terms = data[..., c * k : (c + 1) * k]
        bound = onp.sum(onp.abs(terms[..., n:]), axis=-1)
        if n:
            bound = bound + onp.max(onp.abs(terms[..., :n]) / curves.binomials, axis=-1) * 2 / 3**1.5
        if m:  # In a and in sin^2, on the lengths of each interval in them
            per_interval = 0.0
            for (coordinate, v), row in curves.rows.items():
                if coordinate != c:
                    continue
                length = lengths[v]
                columns = [data[..., 2 * k + i * m : 2 * k + (i + 1) * m] for i in range(row, row + 4)]
                per_interval = per_interval + sum(onp.abs(x) * length ** (3 - n) for n, x in enumerate(columns))
            bound = bound + onp.max(per_interval, axis=-1)
        bounds.append(bound)
    return bounds[0], bounds[1]


def _difference_extent(curves, data, other, scale=1.0):
    """
    Bounds of |u - s u_other| and |v - s v_other| of the curves of `data` and `other` (..., numbers), for any parameter,
    with s the `scale` of each (...): of the difference of their data where the curves are linear in it (Kulfan
    airfoils). Else, as airfoils of coordinates are not, from samples: their largest difference, plus the largest slope
    of each times half the samples' spacing.
    """
    scale = onp.reshape(onp.asarray(scale, float), onp.shape(scale) + (1,) * (onp.ndim(data) - onp.ndim(scale)))
    if isinstance(curves, _Superellipses) or curves.intervals == 0:
        return _extent(curves, data - scale * other)
    angle = onp.linspace(0, onp.pi, 16 * _SAMPLES)
    u, _, _, v, _, _ = (
        a - scale * b
        for a, b in zip(*(curves.evaluate(x[..., None, :], None, 0, angle) for x in (data, other)))
    )
    slopes = [a + onp.abs(scale[..., 0]) * b for a, b in zip(_slope_bound(curves, data), _slope_bound(curves, other))]
    sampled = [onp.max(onp.abs(x), -1) + s * (angle[1] - angle[0]) / 2 for x, s in zip((u, v), slopes)]
    ### Where neither has polynomials on intervals (Kulfan airfoils among others), that of the difference of their data
    k, m = curves.exponents.shape[1], curves.intervals
    none = ~onp.any(data[..., 2 * k + 4 * m :] != 0, -1) & ~onp.any(other[..., 2 * k + 4 * m :] != 0, -1)
    difference = data - scale * other
    difference[..., 2 * k :] = 0.0
    difference[..., 2 * k : 2 * k + 2 * m] = 2.0  # Intervals of no length
    linear = _extent(curves, difference)
    return tuple(onp.where(none, onp.minimum(a, b), a) for a, b in zip(sampled, linear))


def _slope_bound(curves, data):
    """Bounds of |du / dp| and |dv / dp| of airfoils (`_Airfoils`) of `data` (..., numbers), for any parameter p."""
    k, m = curves.exponents.shape[1], curves.intervals
    a, b = curves.exponents
    if m:
        lengths = _interval_lengths(data, k, m)
    bounds = []
    for c in range(2):  # Each term s^a c^b has a slope of at most (a + b) / 2; a polynomial in sin^2, times 1/2
        bound = onp.sum(onp.abs(data[..., c * k : (c + 1) * k]) * (a + b) / 2, axis=-1)
        if m:
            per_interval = 0.0
            for (coordinate, v), row in curves.rows.items():
                if coordinate != c:
                    continue
                length, factor = lengths[v], (1.0, 0.5)[v]
                c3, c2, c1 = (data[..., 2 * k + i * m : 2 * k + (i + 1) * m] for i in range(row, row + 3))
                slope = 3 * onp.abs(c3) * length**2 + 2 * onp.abs(c2) * length + onp.abs(c1)
                per_interval = per_interval + factor * onp.where(lengths[1] > 0, slope, 0)
            bound = bound + onp.max(per_interval, axis=-1)
        bounds.append(bound)
    return bounds[0], bounds[1]


def _sag_bounds(curve, curves, coefficients, values, data, cells):
    """
    For each section and each of its `cells` pieces in t: a bound of how far the curved surface between the pieces'
    cross-sections is from the straight piece between them, which interpolates it linearly in t at each parameter:
    (1 / cells)^2 / 8 times a bound of |d^2 P / dt^2| on the piece (zero for straight sections). It holds rigorously:
    each quantity is bounded on the piece, the blends of the cross-sections' numbers by their Taylor series from the
    middle of the piece (exact, as they are cubic),
    and unit vectors a / |a| from a lower bound m of |a| there: |(a/|a|)'| <= |a'| / m and |(a/|a|)''| <= (2 |a''| +
    3 |a'|^2 / m) / m. Where m is not positive (an axis passes through zero), the bound is infinite.
    """
    from math import factorial

    from aerosandbox.geometry._loft import hermite_bases

    n_sections = len(curve.curved)
    out = onp.zeros((n_sections, cells))
    sections = onp.flatnonzero(curve.curved)
    if len(sections) == 0:
        return out
    I, J = (x.ravel() for x in onp.meshgrid(sections, onp.arange(cells), indexing="ij"))
    h = 0.5 / cells  # Half the width of a piece in t
    tm = (J + 0.5) / cells
    coef = coefficients[I]
    vals = [values[curve.slots[I, k]] for k in range(4)]
    w = [[sum(coef[:, 4 * k + b] * hermite_bases(tm, d)[b] for b in range(4)) for k in range(4)] for d in range(4)]

    def norm(x):
        return onp.linalg.norm(x, axis=-1) if x.ndim > 1 else onp.abs(x)

    def at_middle(d, columns):
        return sum((w[d][k][:, None] if vals[k][:, columns].ndim > 1 else w[d][k]) * vals[k][:, columns]
                   for k in range(4))

    def bound(d, columns):  # Of the d-th derivative of a blend (cubic in t) on the piece, by its Taylor series
        return sum(norm(at_middle(d + e, columns)) * h**e / factorial(e) for e in range(4 - d))

    def lowest(derivatives):  # A lower bound of |a| on the piece, for a polynomial a, from its derivatives at the middle
        return norm(derivatives[0]) - sum(norm(x) * h**e / factorial(e) for e, x in enumerate(derivatives) if e)

    def product(f, g):
        return f[0] * g[0], f[1] * g[0] + f[0] * g[1], f[2] * g[0] + 2 * f[1] * g[1] + f[0] * g[2]

    def unit(a, m):
        m = onp.where(m > 0, m, 0)
        with onp.errstate(divide="ignore", invalid="ignore"):
            return 1.0 + 0 * m, a[1] / m, (2 * a[2] + 3 * a[1] ** 2 / m) / m

    xyz = slice(0, 3)
    if curve.kind == "wing":
        x = vals[0][:, 6:9]

        def project(v):
            return v - onp.sum(v * x, -1, keepdims=True) * x

        m = lowest([project(at_middle(d, xyz)) for d in (1, 2, 3)])
        span = unit((None, bound(2, xyz), bound(3, xyz)), m)
        cx, cz = ([bound(d, c) for d in range(3)] for c in (3, 4))
        one = (1.0 + 0 * m, 0 * m, 0 * m)
        u_axis = v_axis = tuple(a + b for a, b in zip(product(cx, one), product(cz, span)))
        v_axis = tuple(a + b for a, b in zip(product(cx, span), product(cz, one)))
        if coef.shape[1] > 24:  # The root's cut, on the first piece: (1 - cells t) times a vector (`_curve_frames()`)
            cu, cv = (onp.where(J == 0, onp.linalg.norm(coef[:, 24 + 3 * k : 27 + 3 * k], axis=-1), 0) for k in (1, 2))
            u_axis, v_axis = ((a[0] + c, a[1] + cells * c, a[2]) for a, c in ((u_axis, cu), (v_axis, cv)))
    else:
        normal = slice(3, 6)
        m = lowest([at_middle(d, normal) for d in range(4)])
        x_axis = unit((None, bound(1, normal), bound(2, normal)), m)
        if curve.has_up:
            ups = slice(6, 9)
            up = tuple(bound(d, ups) for d in range(3))
            b_bound = tuple(a + c for a, c in zip(up, product(product(up, x_axis), x_axis)))
            a0 = at_middle(0, normal)
            x0 = a0 / nonzero(onp.linalg.norm(a0, axis=-1, keepdims=True))
            u0 = at_middle(0, ups)
            m_b = onp.linalg.norm(u0 - onp.sum(u0 * x0, -1, keepdims=True) * x0, axis=-1) - h * b_bound[1]
            z_axis = unit(b_bound, onp.where(m > 0, m_b, 0))
            y_axis = product(z_axis, x_axis)
        else:
            horizontal = [at_middle(d, normal)[:, [1, 0]] for d in range(4)]
            y_axis = unit((None, bound(1, normal), bound(2, normal)), onp.minimum(lowest(horizontal), m))
            z_axis = product(x_axis, y_axis)
        u_axis = product(tuple(bound(d, 9) for d in range(3)), y_axis)
        v_axis = product(tuple(bound(d, 10) for d in range(3)), z_axis)

    ### The curve's coordinates and their derivatives by t
    if curve.shared:
        extents = _extent(curves, data[I])
        a = tuple(x for x in (onp.max(extents[0], -1), 0 * m, 0 * m))
        b = tuple(x for x in (onp.max(extents[1], -1), 0 * m, 0 * m))
    elif curve.kind == "fuselage":
        ### The superellipse of the exponent n(t) (`_superellipse_on_curve()`): |u|, |v| <= 1, and their derivatives
        ### by t from those of phi = 1 / n, of c = 2^(-phi) <= 1, and of v = g^phi with g = 1 - |X|^n / 2 in [1/2, 1]
        ### and |X|^n |log |X||^k <= (k / (e n))^k
        ### (It is the Hermite curve of the section's two exponents and their limited tangents, `_loft.limited_curve()`)
        steps = [sum(b * x for b, x in zip(hermite_bases(tm, d), (vals[1][:, 11], coef[:, 16], vals[2][:, 11], coef[:, 17])))
                 for d in range(4)]
        m_n = lowest(steps)
        m_n = onp.where(m_n > 0, m_n, 0)
        n1, n2 = (sum(onp.abs(steps[d + e]) * h**e / factorial(e) for e in range(4 - d)) for d in (1, 2))
        ln2 = onp.log(2)
        with onp.errstate(divide="ignore", invalid="ignore"):
            phi1, phi2 = n1 / m_n**2, n2 / m_n**2 + 2 * n1**2 / m_n**3
            g1 = n1 / (onp.e * m_n)  # Bounds of |g_t / g| and |g_tt / g|
            g2 = 4 * n1**2 / (onp.e * m_n) ** 2 + n2 / (onp.e * m_n)
            F1 = ln2 * phi1 + g1 / m_n  # Of |F_t| and |F_tt|, F = phi log g
            F2 = ln2 * phi2 + 2 * phi1 * g1 + (g2 + g1**2) / m_n
            a = b = (1.0 + 0 * m, onp.maximum(ln2 * phi1, F1), onp.maximum(ln2**2 * phi1**2 + ln2 * phi2, F1**2 + F2))
    else:
        ### The shares f_k = g_k / s of the 4 shapes, g_k = h_k(t) omega_k and s = sum(g_k sigma_k) (`_curve_frames()`):
        ### g_k and s are cubic in t, bounded on the piece by their Taylor series at its middle
        omega, sigma = ([coef[:, 16 + 4 * c + k] for k in range(4)] for c in (0, 1))
        g = [[hermite_bases(tm, d)[k] * omega[k] for k in range(4)] for d in range(4)]
        g_bound = [[sum(onp.abs(g[d + e][k]) * h**e / factorial(e) for e in range(4 - d)) for k in range(4)]
                   for d in range(3)]
        s = [sum(g[d][k] * sigma[k] for k in range(4)) for d in range(4)]
        m_s = lowest(s)
        m_s = onp.where(m_s > 0, m_s, 0)
        s1, s2 = (sum(onp.abs(s[d + e]) * h**e / factorial(e) for e in range(4 - d)) for d in (1, 2))
        ### sum(f_k sigma_k) = 1, so the curve is the section's own plus sum(f_k (shape_k - sigma_k its own))
        reference = data[curve.shape_slots[I, 0]]
        a, b = (list(onp.max(e, -1) for e in _extent(curves, reference)), [0 * m] * 2)
        a, b = [a[0], 0 * m, 0 * m], [a[1], 0 * m, 0 * m]
        with onp.errstate(divide="ignore", invalid="ignore"):
            for k in range(4):
                f0 = g_bound[0][k] / m_s
                f1 = (g_bound[1][k] + f0 * s1) / m_s
                f2 = (g_bound[2][k] + 2 * f1 * s1 + f0 * s2) / m_s
                eu, ev = (onp.max(e, -1) for e in _difference_extent(curves, data[curve.shape_slots[I, k]], reference, sigma[k]))
                a = [x + f * eu for x, f in zip(a, (f0, f1, f2))]
                b = [x + f * ev for x, f in zip(b, (f0, f1, f2))]
    with onp.errstate(invalid="ignore"):
        second = (bound(2, xyz) + a[2] * u_axis[0] + 2 * a[1] * u_axis[1] + a[0] * u_axis[2]
                  + b[2] * v_axis[0] + 2 * b[1] * v_axis[1] + b[0] * v_axis[2])
    second = onp.where(onp.isfinite(second), second, onp.inf)
    out[I, J] = (2 * h) ** 2 / 8 * second
    return out


def _curved_candidates(
    curve, curves, points, origins, u_axes, v_axes, normals, first, second, is_open, eps, has_length,
    coefficients, values, data,
):
    """
    The closest points of the surface's patches that can be the closest of all, for a smooth loft: as
    `_straight_candidates()`, on its curved sections too.

    1. Each curved section is divided into `PIECES` straight pieces in t, between its cross-sections at t = j / PIECES.
       Each piece interpolates the curved surface linearly in t at each parameter, so the two are within its bound
       e (`_sag_bounds()`) of each other, point for point. The exact search of straight lofts,
       `_straight_candidates()`, finds the closest point of the pieces, at distance d, and every piece that can be
       within d + e_closest + e_piece: the smooth surface's closest point is within d + e_closest of the point, so
       the piece over it is within that plus its own e.
    2. From the closest point of each such piece, Newton's method on the curved surface (as in `_search()`, with t
       at its closest for each p), in its box: t between the piece's cross-sections, and p between the samples of
       the piece, and their neighbours, that can be within its distance plus twice its bound (where the curved
       surface's closest point can be, as the piece is within the bound of it).
    So the closest point is found whenever Newton's method, from the closest point of the piece over it, converges
    to it within that box; its sign is that of the normal there, oriented once for each patch. (Where the surface
    crosses itself, as in a bend tighter than the airfoil's half thickness, inside and outside are not defined: the
    sign there is that of the sheet found.) (Where the curved surface is within e of the piece, its closest point is near the
    piece's; Newton's method then converges there, as on a straight patch.) Straight sections are those of `_straight_candidates()`.
    """
    from aerosandbox.geometry._loft import PIECES

    cells = PIECES
    n_sections, n_pieces = len(has_length), first.shape[1]
    curved = curve.curved
    lo, hi = curves.ranges(first)
    ### The pieces' cross-sections: the loft's own at the ends of its sections, the curve's in between
    source, cell = [], []  # Of each piece: its section, and which piece of it (-1 for a straight section)
    for i in range(n_sections):
        source += [i] * (cells if curved[i] else 1)
        cell += list(range(cells)) if curved[i] else [-1]
    source, cell = onp.array(source), onp.array(cell)
    inner = onp.flatnonzero(cell > 0)  # Pieces that start inside a curved section
    ends = onp.append(source, n_sections)  # The loft's cross-section at the start of each piece, and the last
    origins_p, u_p, v_p = (onp.array(x, float)[ends] for x in (origins, u_axes, v_axes))
    if len(inner):
        c, v, _ = _gather_curve(curve, coefficients, values, data, source[inner], onp.zeros(len(inner), int))
        o, u, w, share = _curve_frames(curve, c, v, cell[inner] / cells)
        origins_p[inner], u_p[inner], v_p[inner] = o[0], u[0], w[0]
    ### The curves' data at each end of each piece
    first_p = first[source].copy()
    second_p = second[source].copy()
    search_curves = curves
    on_curve = onp.flatnonzero(cell >= 0)  # Pieces of curved sections
    if not curve.shared and len(on_curve):
        c, v, _ = _gather_curve(curve, coefficients, values, data, source[on_curve], onp.zeros(len(on_curve), int))
        blends = [_curve_frames(curve, c, v, (cell[on_curve] + end) / cells)[3] for end in (0, 1)]  # At their ends
    if curve.kind == "fuselage" and not curve.shared:  # In the chart of the curved patches, of the curve's shape
        flag = onp.zeros((*first_p.shape[:2], 1))
        flag[on_curve] = 1
        first_p, second_p = (onp.concatenate([x, flag], axis=-1) for x in (first_p, second_p))
        for x, blend in zip((first_p, second_p), blends):
            x[on_curve, :, 0] = blend[0][:, None]
        search_curves = _SuperellipsesOnCurve(curves.shapes)
    elif not curve.shared and curves.intervals == 0 and len(inner):  # Kulfan airfoils: the blend of their data
        blended = sum(share[k][0][:, None, None] * data[curve.shape_slots[source[inner], k]] for k in range(4))
        first_p[inner] = blended
        second_p[inner - 1] = blended
    elif not curve.shared:  # Airfoils of coordinates: the blend of the 4 cross-sections' curves, with their shares
        size = data.shape[-1]
        shares = onp.zeros((len(source), 2, 4))
        shares[:, 0, 0] = shares[:, 1, 2] = 1  # Of a straight section: its own cross-sections
        for end, blend in enumerate(blends if len(on_curve) else []):
            shares[on_curve, end] = onp.stack([f[0] for f in blend], axis=-1)
        around = onp.moveaxis(data[curve.shape_slots[source]], 1, 2).reshape(len(source), n_pieces, 4 * size)
        first_p, second_p = (
            onp.concatenate([onp.broadcast_to(shares[:, end, None, :], (len(source), n_pieces, 4)), around], axis=-1)
            for end in (0, 1)
        )
        search_curves = _Blend(curves, size)
    has_length_p = has_length[source]
    sags = _sag_bounds(curve, curves, coefficients, values, data, cells)
    slack = onp.where(cell >= 0, sags[source, onp.maximum(cell, 0)], 0.0)
    found = _straight_candidates(
        search_curves, points, origins_p, u_p, v_p, first_p, second_p, is_open, eps, has_length_p, slack
    )
    i_point, i_row, i_piece, param, t, on_surface, normal, moves, lines, samples, spacing = found
    distance = onp.linalg.norm(points[i_point] - on_surface, axis=-1)
    ### The closest of the pieces, and which pieces can be over the smooth surface's closest point
    best = onp.full(len(points), onp.inf)
    onp.minimum.at(best, i_point, distance)
    margin = onp.zeros(len(points))
    is_best = distance == best[i_point]
    onp.maximum.at(margin, i_point[is_best], slack[i_row[is_best]])
    straight = cell[i_row] < 0
    polish = ~straight & (distance - slack[i_row] <= best[i_point] + margin[i_point])
    results = [
        x[straight]
        for x in (i_point, source[i_row], i_piece, param, t, on_surface, normal, moves)
    ]
    results.append(onp.ones(onp.sum(straight), bool))

    ### 2. Newton's method on the curved surface, from the closest point of each such piece, in its box
    i_point, i_section, i_piece = i_point[polish], source[i_row[polish]], i_piece[polish]
    j = cell[i_row[polish]]
    lo_t, hi_t = j / cells, (j + 1) / cells
    t = lo_t + t[polish] / cells
    param = param[polish]
    ### In p: the samples whose lines can be within the piece's distance plus twice its bound, and their neighbours
    rows = i_row[polish]
    near = (lines[i_point, rows, i_piece] - spacing[rows, i_piece][:, None]
            <= (distance[polish] + 2 * slack[rows])[:, None])
    k = onp.arange(_SAMPLES)
    first_k = onp.maximum(onp.min(onp.where(near, k, _SAMPLES), axis=1) - 1, 0)
    last_k = onp.minimum(onp.max(onp.where(near, k, -1), axis=1) + 1, _SAMPLES - 1)
    first_k, last_k = onp.minimum(first_k, last_k), onp.maximum(first_k, last_k)
    lo_c = onp.minimum(samples[rows, i_piece, first_k], param)
    hi_c = onp.maximum(samples[rows, i_piece, last_k], param)
    q = points[i_point]
    c, v, d = _gather_curve(curve, coefficients, values, data, i_section, i_piece)

    def at(index, param, t):
        return _curved_patch(
            curve, curves, c[index], [x[index] for x in v], d[index] if curve.per_section else [x[index] for x in d],
            param, t,
        )

    def safeguarded(x, slope, curvature, low, high, lo_x, hi_x, previous):
        """
        One step of the safeguarded Newton's method of `_search()`: the bracket, and the new x. Where the curvature is
        not positive, the step bisects: so at a corner where the surface does not move with x (as at a corner of a
        trailing-edge face, where the slope is a rounding error and the curvature negative), no step jumps away to a
        false stationary point.
        """
        low = onp.where(slope < 0, onp.maximum(low, x), low)
        high = onp.where(slope > 0, onp.minimum(high, x), high)
        new = onp.clip(x - slope / onp.where(curvature > 0, curvature, 1), lo_x, hi_x)
        bisect = (curvature <= 0) | (new < low) | (new > high) | (onp.abs(new - x) > previous / 2)
        return onp.where(bisect, (low + high) / 2, new), low, high

    def solve_t(index, param, t):
        """t of the closest point in t at each parameter, in its piece, for the candidates `index`."""
        t, low, high = t.copy(), lo_t[index], hi_t[index]
        previous = onp.full(len(index), onp.inf)
        active = onp.arange(len(index))
        for _ in range(_STEPS):
            if len(active) == 0:
                break
            x = t[active]
            P, _, Pt, _, _, Ptt = at(index[active], param[active], x)
            offset = P - q[index[active]]
            slope = onp.sum(offset * Pt, -1)
            curvature = onp.sum(Pt**2, -1) + onp.sum(offset * Ptt, -1)
            new, low[active], high[active] = safeguarded(
                x, slope, curvature, low[active], high[active], lo_t[index[active]], hi_t[index[active]], previous[active]
            )
            width = high[active] - low[active]
            previous[active] = onp.abs(new - x)
            t[active] = new
            scale = _CONVERGED * (hi_t[index[active]] - lo_t[index[active]])
            active = active[(onp.abs(new - x) > scale) & (width > scale)]
        return t

    def reduced(index, param, t):
        """The slope and curvature of the distance in p, along the closest points in t."""
        P, Pp, Pt, Ppp, Ppt, Ptt = at(index, param, t)
        offset = P - q[index]
        h_pp = onp.sum(Pp**2, -1) + onp.sum(offset * Ppp, -1)
        h_pt = onp.sum(Pp * Pt, -1) + onp.sum(offset * Ppt, -1)
        h_tt = onp.sum(Pt**2, -1) + onp.sum(offset * Ptt, -1)
        free_t = (t > lo_t[index]) & (t < hi_t[index]) & (h_tt > 0)
        curvature = h_pp - onp.where(free_t, h_pt**2 / nonzero(h_tt), 0)
        return onp.sum(offset * Pp, -1), curvature, Pp

    everything = onp.arange(len(param))
    t = solve_t(everything, param, t)
    low, high = lo_c.copy(), hi_c.copy()
    previous = onp.full(len(param), onp.inf)
    active = everything
    for _ in range(_STEPS):
        if len(active) == 0:
            break
        x = param[active]
        slope, curvature, tangent = reduced(active, x, t[active])
        new, low[active], high[active] = safeguarded(
            x, slope, curvature, low[active], high[active], lo_c[active], hi_c[active], previous[active]
        )
        width = high[active] - low[active]
        previous[active] = onp.abs(new - x)
        param[active] = new
        t[active] = solve_t(active, new, t[active])
        scale = _CONVERGED * (hi_c[active] - lo_c[active])
        active = active[(onp.abs(new - x) > scale) & (width > scale)]

    ### At the closest point: whether p and t move (see `_search()`), and the normal
    P, Pp, Pt, Ppp, Ppt, Ptt = at(everything, param, t)
    offset = P - q
    h_pp = onp.sum(Pp**2, -1) + onp.sum(offset * Ppp, -1)
    h_pt = onp.sum(Pp * Pt, -1) + onp.sum(offset * Ppt, -1)
    h_tt = onp.sum(Pt**2, -1) + onp.sum(offset * Ptt, -1)
    t_moves = h_tt > onp.sqrt(eps[0]) * onp.sum(Pt**2, -1)
    t_moves &= _stationary(onp.sum(offset * Pt, -1), h_tt, _CONVERGED * (hi_t - lo_t))
    free_t = (t > 0) & (t < 1) & t_moves
    curvature = h_pp - onp.where(free_t, h_pt**2 / nonzero(h_tt), 0)
    moves = (onp.sum(Pp**2, -1) > 0) & (curvature > onp.sqrt(eps[0]) * onp.sum(Pp**2, -1))
    moves &= _stationary(onp.sum(offset * Pp, -1), curvature, _CONVERGED * (hi_c - lo_c))
    tangent = Pp
    at_end = (param >= samples[rows, i_piece, _SAMPLES - 1])[:, None]  # (Backward there, as in `_straight_candidates()`)
    ### Where the parameter's speed is zero; where the curve is a point at a cross-section (of zero size, or the trailing
    ### edge of a sharp airfoil), the way P_p grows from there, backward at the end of the section (as at t = 1 it
    ### shrinks to zero)
    for other in (onp.where(at_end, -Ppp, Ppp), onp.where((t >= 1)[:, None], -Ppt, Ppt)):
        tangent = onp.where(onp.sum(tangent**2, -1, keepdims=True) > 0, tangent, other)
    ### Oriented once for each patch, by which way its section runs through the planes of its cross-sections
    ### (`_orientations()`): the normal of a smooth surface turns continuously, so where its inner skin runs backward
    ### through those planes, as inside a tight bend, it still points out
    sense = (_orientations(origins, u_axes, v_axes)[:, None] * curves.orientations[None, :])[i_section, i_piece]
    normal = sense[:, None] * onp.cross(tangent, Pt)
    normal = normal / nonzero(onp.linalg.norm(normal, axis=-1, keepdims=True))
    mine = (i_point, i_section, i_piece, param, t, P, normal, moves, t_moves)
    return tuple(onp.concatenate([x, y]) for x, y in zip(results, mine))


def _curve_points(curve, curves, coefficients, values, data, lo, hi, n_p, n_t):
    """Points of the curved patches, at `n_p` parameters and `n_t` values of t of each, (..., 3)."""
    sections = onp.flatnonzero(curve.curved)
    shape = (len(sections), lo.shape[1], n_p, n_t)
    i_sec, i_piece, k, m = (x.ravel() for x in onp.indices(shape))
    samples = lo[sections[i_sec], i_piece] + k / (n_p - 1) * (hi - lo)[sections[i_sec], i_piece]
    gathered = _gather_curve(curve, coefficients, values, data, sections[i_sec], i_piece)
    return _curved_patch(curve, curves, *gathered, samples, m / (n_t - 1))[0]


def _curve_coefficients(h2, curved, n_sections):
    """The coefficients of `_Curve`, (section, 16), from the arguments of `_loft.weights()`."""
    from aerosandbox.geometry._loft import coefficients

    rows = []
    for i in range(n_sections):
        c = coefficients(h2, curved, i)
        row = [c.get(i - 1 + k, [0.0] * 4)[b] for k in range(4) for b in range(4)]
        rows.append(np.stack([np.array(x, float) if onp.isscalar(x) else x for x in row]))
    return np.stack(rows)
