"""
Signed distances from points to the surfaces of wings and fuselages: negative inside, in meters.

A part is a loft: closed curves in the planes of its cross-sections, joined by straight lines between the points with
the same parameter on two neighbors (as in `mesh_body()`), with flat faces at its ends and at steps. The distance is
that to the closest point of this surface, exactly. It is found in two stages:

1. With the values of the inputs only, in NumPy: each point is compared with samples of each patch of the surface,
   Newton's method finds the closest point on each patch, and the closest one of all counts. The sign comes from the
   normal of the surface there, or at an edge, from the sum of the normals of the patches that meet there.
2. With the inputs themselves, in their library: one more step of Newton's method from that point. It does not change
   the value, but gives it the first and second derivatives of the true distance, by the implicit function theorem.
   So the search in 1. needs no derivatives.

A patch lies between two neighboring cross-sections, and between the ends of a piece of their curves: a function of a
parameter, with derivatives in closed form (`_Airfoils`, `_Superellipses`).
"""

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.geometry.common import nonzero, square_root
from aerosandbox.numpy._dispatch import convert_like

# Samples of each patch for the first guess: so many that each piece has one closest point between two samples
_SAMPLES = 24
# Steps of Newton's method in NumPy: it reaches the precision of the numbers in fewer, and then stops changing
_STEPS = 25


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


class _Airfoils:
    """
    The airfoils of a wing, in three pieces: the upper side, the lower side, and the trailing edge.

    On each, a parameter runs from 0 to pi. On the sides, from the leading edge to the trailing edge, it goes as in
    `mesh_body()`, whose points are at its even steps: for a Kulfan airfoil, x/c = sin(angle / 2) ** 2; for one of
    coordinates, the length along the side, as a fraction of all of it, is sin(angle / 2) ** 2, on the cubic spline
    through the coordinates (or the lines between them) of `Airfoil.repanel()`. On the trailing edge, it goes from
    its upper to its lower corner.

    Kulfan's formula (with N1 = 0.5 and N2 = 1) is a sum of powers of sin(angle / 2) and cos(angle / 2), with exact
    derivatives also at the leading edge. A spline is a polynomial of that fraction on each of its intervals.
    """

    orientations = onp.array(
        [-1, 1, -1]
    )  # Of each piece: counterclockwise (1), seen along the normal of the plane
    smooth = False  # Whether the pieces meet without an edge: the trailing edge has two

    def __init__(self, airfoils):
        from scipy.special import comb

        from aerosandbox.geometry.airfoil import KulfanAirfoil

        for a in airfoils:
            if isinstance(a, KulfanAirfoil) and not (
                onp.all(a.N1 == 0.5) and onp.all(a.N2 == 1)
            ):
                raise NotImplementedError(
                    "`signed_distance()` needs Kulfan airfoils with N1 = 0.5 and N2 = 1."
                )
        kulfans = [a for a in airfoils if isinstance(a, KulfanAirfoil)]
        sizes = sorted(
            {np.length(a.upper_weights) for a in kulfans}
            | {np.length(a.lower_weights) for a in kulfans}
        )
        n = sizes[-1] if sizes else 0
        ### Terms: the Bernstein polynomials of order n - 1 times the class function, x, 1 - x (for the trailing
        ### edge), and the modification of the leading edge, for each number of weights
        exponents = [(2 * i + 1, 2 * (n - 1 - i) + 2) for i in range(n)]
        exponents += [(2, 0), (0, 2)] + [(2, 2 * k + 1) for k in sizes]
        self.exponents = onp.array(exponents).T

        def raise_order(weights):
            """Weights of the same polynomial, with the Bernstein polynomials of order n - 1."""
            m = np.length(weights) - 1
            return [
                sum(
                    weights[i] * comb(m, i) * comb(n - 1 - m, j - i) / comb(n - 1, j)
                    for i in range(max(0, j - (n - 1 - m)), min(m, j) + 1)
                )
                for j in range(n)
            ]

        def side(a, weights, sign):
            bernstein = [w * comb(n - 1, j) for j, w in enumerate(raise_order(weights))]
            modification = [
                a.leading_edge_weight * (k == np.length(weights)) for k in sizes
            ]
            return [*bernstein, sign * a.TE_thickness / 2, 0, *modification]

        ### The splines of the airfoils of coordinates, from the leading edge to the trailing edge
        splines = {
            i: self._splines(a)
            for i, a in enumerate(airfoils)
            if not isinstance(a, KulfanAirfoil)
        }
        self.intervals = max(
            [len(f) - 1 for sides in splines.values() for f, _, _ in sides], default=0
        )

        def spline_columns(i, piece):
            """Where each interval is picked (from, to), where it starts, and its coefficients by power, 3 to 0."""
            k = self.intervals
            picked, start, coefficients = (
                onp.full((2, k), 2.0),
                onp.zeros(k),
                onp.zeros((2, 4, k)),
            )
            if i in splines and piece < 2:
                f, c, _ = splines[i][piece]
                m = len(f) - 1
                picked[0, :m], picked[1, :m] = f[:-1], f[1:]
                picked[0, 0], picked[1, m - 1] = -1, 2  # So that the ends are in, too
                start[:m] = f[:-1]
                coefficients[:, :, :m] = c.transpose(2, 1, 0)
            return [*picked.ravel(), *start, *coefficients.ravel()]

        no_terms = [0] * len(exponents)
        x_side = [0] * n + [1, 0] + [0] * len(sizes)  # x = sin^2
        rows = []
        for i, a in enumerate(airfoils):
            if i in splines:
                ### The trailing edge, from its upper corner: cos^2 of that one, sin^2 of the lower one
                corners = splines[i][0][2], splines[i][1][2]
                pieces = [
                    no_terms + no_terms,
                    no_terms + no_terms,
                    [0] * n
                    + [corners[1][0], corners[0][0]]
                    + [0] * len(sizes)
                    + [0] * n
                    + [corners[1][1], corners[0][1]]
                    + [0] * len(sizes),
                ]
            else:
                edge = (
                    [0] * n
                    + [-a.TE_thickness / 2, a.TE_thickness / 2]
                    + [0] * len(sizes)
                )
                pieces = [
                    [*x_side, *side(a, a.upper_weights, 1)],
                    [*x_side, *side(a, a.lower_weights, -1)],
                    [0] * n + [1, 1] + [0] * len(sizes) + edge,  # x = sin^2 + cos^2 = 1
                ]
            rows.append(
                np.stack(
                    [
                        np.stack(
                            np.concatenate(
                                [
                                    np.stack(
                                        [
                                            np.array(x, float) * 1.0
                                            if onp.isscalar(x)
                                            else x
                                            for x in terms
                                        ]
                                    ),
                                    np.array(spline_columns(i, piece), float),
                                ]
                            )
                        )
                        for piece, terms in enumerate(pieces)
                    ]
                )
            )
        self.data = np.stack(rows)  # (cross-section, piece, numbers)

    @staticmethod
    def _splines(airfoil):
        """
        For each side of an airfoil of coordinates, from the leading edge: the fractions of its length at the points,
        and the coefficients (interval, power 3 to 0, coordinate) of the polynomials in the fraction from the start of
        each interval, as `Airfoil.repanel()` makes them, and the point at the trailing edge.
        """
        from scipy.interpolate import CubicSpline

        try:
            upper, lower = (
                onp.asarray(x, float)
                for x in (airfoil.upper_coordinates(), airfoil.lower_coordinates())
            )
        except (TypeError, ValueError, RuntimeError) as error:
            raise NotImplementedError(
                "`signed_distance()` needs numbers for the coordinates of airfoils other than Kulfan airfoils."
            ) from error
        (_, upper_is_polygon), (_, lower_is_polygon) = airfoil._resample_sides()
        ### A plate (no area between its sides) is its lines: its splines would cross each other at the leading edge
        ring = onp.concatenate([upper, lower[1:]])
        following = onp.roll(ring, -1, axis=0)
        if onp.sum(ring[:, 0] * following[:, 1] - ring[:, 1] * following[:, 0]) == 0:
            upper_is_polygon = lower_is_polygon = True
        out = []
        ### The upper side runs from the trailing edge in `repanel()`; backwards, its spline is the same
        for points, is_polygon, ends in (
            (upper[::-1], upper_is_polygon, ((1, (0, 1)), (2, (0, 0)))),
            (lower, lower_is_polygon, ((1, (0, -1)), (2, (0, 0)))),
        ):
            distances = onp.concatenate(
                [[0], onp.cumsum(onp.linalg.norm(onp.diff(points, axis=0), axis=1))]
            )
            length = distances[-1]
            if is_polygon:
                coefficients = onp.zeros((len(points) - 1, 4, 2))
                coefficients[:, 2] = (
                    onp.diff(points, axis=0) / onp.diff(distances)[:, None]
                )
                coefficients[:, 3] = points[:-1]
            else:
                coefficients = CubicSpline(distances, points, bc_type=ends).c.transpose(
                    1, 0, 2
                )
            ### In the fraction of the length instead of the length
            coefficients = (
                coefficients * (length ** onp.array([3, 2, 1, 0]))[None, :, None]
            )
            out.append((distances / length, coefficients, points[-1]))
        return out

    def xsec_data(self):
        return self.data

    def ends(self):
        """The data of both ends of each patch, (section, piece, numbers)."""
        return self.data[:-1], self.data[1:]

    def ranges(self, first):
        """The range of the parameter on each patch, from the values of the data of its first end."""
        return onp.zeros(first.shape[:2]), onp.full(first.shape[:2], onp.pi)

    def evaluate(self, data, other, end, angle):
        k, m = np.shape(self.exponents)[1], self.intervals
        x, dx, ddx = _monomials(data[..., :k], self.exponents, angle)
        y, dy, ddy = _monomials(data[..., k : 2 * k], self.exponents, angle)
        if m == 0:
            return x, dx, ddx, y, dy, ddy
        ### The splines: the fraction f = sin(angle / 2) ** 2, so f' = sin(angle) / 2 and f'' = cos(angle) / 2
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

        s = f - pick(column(2))
        out = []
        for c in range(2):
            c3, c2, c1, c0 = (pick(column(3 + 4 * c + i)) for i in range(4))
            value = ((c3 * s + c2) * s + c1) * s + c0
            slope = (3 * c3 * s + 2 * c2) * s + c1
            bend = 6 * c3 * s + 2 * c2
            out.append(
                (
                    value,
                    slope * np.sin(angle) / 2,
                    bend * np.sin(angle) ** 2 / 4 + slope * np.cos(angle) / 2,
                )
            )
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
        reference = np.maximum(data[:-1, :, :1], data[1:, :, :1])
        return (
            np.concatenate([data[:-1], reference], axis=-1),
            np.concatenate([data[1:], reference], axis=-1),
        )

    def ranges(self, first):
        limit = 2 ** (-1 / first[..., 3])  # Where |u| = |v|
        return -limit, limit

    def evaluate(self, data, other, end, x):
        n, chart, sign = data[..., 0], data[..., 1], data[..., 2]
        r = data[..., 3] / n  # At least 1
        ax = np.abs(x)
        x, dx, ddx = (
            np.sign(x) * _power(ax, r),
            r * _power(ax, r - 1),
            r * (r - 1) * np.sign(x) * _power(ax, r - 2),
        )
        ### The other coordinate: y = (1 - |x|^n)^(1/n), and its derivatives by x
        ax = np.abs(x)
        g = 1 - _power(ax, n)
        y = _power(g, 1 / n)
        dy = -np.sign(x) * _power(ax, n - 1) * _power(g, 1 / n - 1)
        ddy = -(n - 1) * _power(ax, n - 2) * _power(g, 1 / n - 2)
        y, dy, ddy = sign * y, sign * (dy * dx), sign * (ddy * dx**2 + dy * ddx)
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


def _power(x, exponent):
    """x ** exponent for x >= 0, also at zero, where a negative power comes only with a factor of zero."""
    return np.where(x > 0, nonzero(x) ** exponent, np.where(exponent == 0, 1, 0))


### The search, in NumPy


def _frames(origins, u_axes, v_axes, rows, shape):
    return tuple(
        onp.broadcast_to(x[rows][:, None, :], shape) for x in (origins, u_axes, v_axes)
    )


_COLUMNS = 7  # Of `_search()`'s answer before the one-hot ones


def _orientations(origins, u_axes, v_axes):
    """For each section: 1 if it goes along the normal of the planes of its cross-sections (u x v), else -1."""
    normals = onp.cross(u_axes[:-1] + u_axes[1:], v_axes[:-1] + v_axes[1:])
    return onp.where(
        onp.sum(normals * (origins[1:] - origins[:-1]), axis=-1) < 0, -1, 1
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
    rounding,
    has_length,
):
    """
    Find the closest point of the surface to each point, with the values of the inputs only.

    Returns an array (point, 6 + section * piece + cross-section): which patch (as one-hot columns), its parameter and t
    (0 to 1 from the first to the second cross-section), whether each of them is free (not at its end), the sign of the
    distance, and a one-hot column of the cross-section of a flat face, if that is closest.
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

    ### First guess: the closest of some samples of the parameter, each on its straight line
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
    ### Only patches that can be closer than the closest sample need Newton's method: no point of a patch is farther
    ### than this from the straight line of a sample
    spacing = onp.max(
        onp.maximum(*(onp.linalg.norm(onp.diff(x, axis=2), axis=-1) for x in (a, b))),
        axis=-1,
    )
    ### (With `rounding`, also those within 2 `rounding`: inside, the ball that rounds an edge touches both of its
    ### surfaces within 2 `rounding` of the point; outside, both at the same point of the edge.)
    reach = onp.min(sampled, axis=(1, 2)) + 2 * float(rounding[0])
    candidates = sampled - spacing <= reach[:, None, None]
    i_point, i_section, i_piece = onp.nonzero(candidates)
    p = points[i_point]
    frames_a = tuple(x[i_section, i_piece] for x in fa)
    frames_b = tuple(x[i_section, i_piece] for x in fb)
    data_a, data_b = first[i_section, i_piece], second[i_section, i_piece]
    k = nearest[i_point, i_section, i_piece]
    param = samples[i_section, i_piece, k]
    ### The closest point is between the samples next to the closest one: Newton's method stays there
    lo_c = samples[i_section, i_piece, onp.maximum(k - 1, 0)]
    hi_c = samples[i_section, i_piece, onp.minimum(k + 1, _SAMPLES - 1)]

    def at(param):
        (a, da, dda), (b, db, ddb) = _patch_points(
            curves, frames_a, frames_b, data_a, data_b, param
        )
        return a, da, dda, b, db, ddb

    ### Newton's method on each of them: for each parameter, t is the closest point of the straight line. Each stops
    ### once its step is as small as the precision of the numbers.
    low, high = lo_c.copy(), hi_c.copy()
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
        ### A step that leaves the range ends at its end; one that the slope says goes the wrong way is halved
        low[active] = onp.where(slope < 0, onp.maximum(low[active], x), low[active])
        high[active] = onp.where(slope > 0, onp.minimum(high[active], x), high[active])
        new = onp.clip(x + step, lo_c[active], hi_c[active])
        new = onp.where(
            (new < low[active]) | (new > high[active]),
            (low[active] + high[active]) / 2,
            new,
        )
        param[active] = new
        active = active[onp.abs(new - x) > 1e-13 * (hi_c[active] - lo_c[active])]

    a, da, dda, b, db, ddb = at(param)
    along = b - a
    t = onp.clip(onp.sum((p - a) * along, -1) / nonzero(onp.sum(along**2, -1)), 0, 1)
    w = t[..., None]
    tangent = da + w * (db - da)
    moves = (
        onp.sum(tangent**2, -1) > 0
    )  # Else the parameter is not free: it moves nothing (as on a sharp edge)
    ### Where the parameter's speed is zero (as at the leading edge of a plate), the tangent goes as the second
    ### derivative; at a cross-section of zero size, as at its side
    tangent = onp.where(
        onp.sum(tangent**2, -1, keepdims=True) > 0, tangent, dda + w * (ddb - dda)
    )
    tangent = onp.where(onp.sum(tangent**2, -1, keepdims=True) > 0, tangent, da + db)
    normal = orientation[i_section, i_piece][:, None] * onp.cross(tangent, along)
    normal = normal / nonzero(onp.linalg.norm(normal, axis=-1, keepdims=True))
    mirrored = onp.where(  # Where the first section begins, the mirror image goes on: its normal counts there, too
        ((i_section == 0) & (t == 0) & is_open)[:, None],
        normal * onp.array([1, -1, 1]),
        onp.nan,
    )

    def full(values, fill):  # From the candidates to (point, section, piece, ...)
        out = onp.full(
            (len(points), n_sections, n_pieces, *values.shape[1:]), fill, float
        )
        out[i_point, i_section, i_piece] = values
        return out

    closest = full(a + w * along, 0.0)
    distance = full(onp.linalg.norm(p - (a + w * along), axis=-1), onp.inf)
    moves = full(moves, 0.0) > 0
    param, t, normal, mirrored = (
        full(param, 0.0),
        full(t, 0.0),
        full(normal, 0.0),
        full(mirrored, onp.nan),
    )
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
        if det <= 0 or not curves.has_area(data[i]):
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
    if not is_open and inside(sections[0]) is not None:
        i = sections[0]
        faces.append((i, -along_loft(i, i + 1), inside(i)))
    if inside(sections[-1] + 1) is not None:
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

    ### The closest of all, and the sign: from the normals of all that are as close (where patches meet at an edge)
    flat = distance.reshape(len(points), -1)
    smallest = onp.minimum(flat.min(-1), face_distances.min(-1, initial=onp.inf))
    tie = 1e-9 * (
        smallest
        + onp.max(onp.ptp(origins, axis=0))
        + onp.max(onp.linalg.norm(u_axes, axis=-1))
    )
    best = onp.argmin(flat, axis=-1)
    rows = onp.arange(len(points))
    best_closest = closest.reshape(len(points), -1, 3)[rows, best]
    is_face = face_distances.min(-1, initial=onp.inf) < flat.min(-1)
    face = face_distances.argmin(-1) if faces else onp.zeros(len(points), int)
    if faces:
        face_point = onp.stack([origins[i] for i, _, _ in faces])[face]
        face_normal = onp.stack(
            [onp.broadcast_to(n, points.shape) for _, n, _ in faces], 1
        )[rows, face]
        on_face = (
            points
            - onp.sum((points - face_point) * face_normal, -1, keepdims=True)
            * face_normal
        )
        best_closest = onp.where(is_face[:, None], on_face, best_closest)
    to_point = points - best_closest

    ### The sign, from the normal of whatever is closest. Where several are as close (at an edge), from the sum of
    ### their normals: outside a convex edge, the way to the point is a sum of them with positive factors; inside a
    ### concave one, with negative ones. (Two opposite normals, as of a flat plate, have nothing inside.)
    ### (Only those that are as close at the same point: as close at other points, as at the middle of a tube, have
    ### the same sign as the closest.)
    same_point = (
        onp.linalg.norm(
            closest.reshape(len(points), -1, 3) - best_closest[:, None], axis=-1
        )
        <= tie[:, None]
    )
    tied = ((flat <= (smallest + tie)[:, None]) & same_point)[..., None]
    tied_normals = onp.where(tied, normal.reshape(len(points), -1, 3), 0)
    if curves.smooth:  # The pieces of a curve are one surface: where they meet, their normals count once
        tied_normals = tied_normals.reshape(len(points), n_sections, n_pieces, 3)
        counts = onp.maximum(
            onp.sum(tied.reshape(len(points), n_sections, n_pieces), -1), 1
        )
        tied_normals = onp.sum(tied_normals, 2) / counts[..., None]
    pseudo = onp.sum(tied_normals, axis=1)
    pseudo = pseudo + onp.nansum(
        onp.where(tied, mirrored.reshape(len(points), -1, 3), 0), axis=1
    )
    t_best = t.reshape(len(points), -1)[rows, best]
    section = best // n_pieces
    xsec_of_edge = onp.where(
        t_best == 0, section, onp.where(t_best == 1, section + 1, -1)
    )
    for j, (i, n, over) in enumerate(faces):
        on_plane = onp.abs(onp.sum((best_closest - origins[i]) * n, -1)) <= tie
        meets = ((face_distances[:, j] <= smallest + tie) & on_plane) | (
            xsec_of_edge == i
        )  # Also where it meets the side
        pseudo = pseudo + onp.where(meets[:, None], n, 0)
    ### (Where normals cancel, as of a plate, less than their rounding errors counts as zero: outside)
    noise = (
        1e-9
        * onp.linalg.norm(to_point, axis=-1)
        * (onp.sum(tied[..., 0], -1) + len(faces))
    )
    sign = onp.where(onp.sum(to_point * pseudo, -1) < -noise, -1.0, 1.0)
    ### The tip of a cone, at a cross-section of zero size, is closest only from outside
    sizes = onp.linalg.norm(u_axes, axis=-1) + onp.linalg.norm(v_axes, axis=-1)
    at_point = ((t_best == 0) & (sizes[section] == 0)) | (
        (t_best == 1) & (sizes[section + 1] == 0)
    )
    sign = onp.where(at_point & ~is_face, 1.0, sign)

    ### The answer, as numbers: for the closest, and for the next closest of what is on the other side of an edge
    ### (for `rounding`: as close as it, plus `rounding`, and on the same side)
    lo_flat = onp.broadcast_to(lo, (n_sections, n_pieces)).reshape(-1)
    hi_flat = onp.broadcast_to(hi, (n_sections, n_pieces)).reshape(-1)
    n_patches = n_sections * n_pieces
    face_xsecs = onp.array([i for i, _, _ in faces], int)

    face_xsecs = onp.array([i for i, _, _ in faces], int)
    face_normals = (
        onp.stack([onp.broadcast_to(n, points.shape) for _, n, _ in faces], 1)
        if faces
        else onp.zeros((len(points), 0, 3))
    )  # Outward
    patch_orientations = onp.broadcast_to(orientation, (n_sections, n_pieces)).reshape(
        -1
    )

    def encode(patch, face, is_face, sign):
        result = onp.zeros((len(points), _COLUMNS + n_patches + n_xsecs))
        result[rows, _COLUMNS + patch] = (
            1  # Also for a face, so that its numbers are those of a patch
        )
        ### The outward normal is this times the patch's (or the cross-section's)
        result[:, 6] = patch_orientations[patch]
        result[:, 0] = param.reshape(len(points), -1)[rows, patch]
        result[:, 1] = t.reshape(len(points), -1)[rows, patch]
        result[:, 2] = (
            (result[:, 0] > lo_flat[patch])
            & (result[:, 0] < hi_flat[patch])
            & moves.reshape(len(points), -1)[rows, patch]
        )
        result[:, 3] = (result[:, 1] > 0) & (result[:, 1] < 1)
        result[:, 4] = sign
        if faces:
            result[rows, _COLUMNS + n_patches + face_xsecs[face]] = is_face
            height = onp.sum(
                (points - origins[face_xsecs[face]]) * normals[face_xsecs[face]], -1
            )
            result[:, 5] = onp.where(is_face, sign * onp.sign(height), 0)
            outward = onp.sign(
                onp.sum(face_normals[rows, face] * normals[face_xsecs[face]], -1)
            )
            result[:, 6] = onp.where(is_face, outward, result[:, 6])
        return result

    first_row = encode(best, face, is_face, sign)

    ### For `rounding`: of the other surfaces that make an edge with the closest one, the one whose rolling ball moves
    ### the distance most
    r = float(rounding[0])
    other, change, kind = (
        onp.zeros(len(points), int),
        onp.zeros(len(points)),
        onp.zeros(len(points)),
    )
    if r > 0:
        best_normal = normal.reshape(len(points), -1, 3)[rows, best]
        if faces:
            best_normal = onp.where(
                is_face[:, None], face_normals[rows, face], best_normal
            )
        ### Each other surface: its closest point (on a face's plane, the point's projection) and outward normal
        other_points = closest.reshape(len(points), -1, 3)
        other_normals = normal.reshape(len(points), -1, 3)
        usable = onp.isfinite(flat) & (
            onp.arange(n_patches) != onp.where(is_face, -1, best)[:, None]
        )
        if faces:
            heights = onp.sum(
                (points[:, None] - origins[face_xsecs]) * face_normals, -1
            )
            ### On a face, the point's projection if it is over the face, else the point of its rim across the
            ### closest patch (which goes on to the rim, so that a face stays the partner of the patches next to it)
            best_section, best_piece = best // n_pieces, best % n_pieces
            (start, *_), (end, *_) = _patch_points(
                curves,
                tuple(x[best_section, best_piece] for x in fa),
                tuple(x[best_section, best_piece] for x in fb),
                first[best_section, best_piece],
                second[best_section, best_piece],
                param.reshape(len(points), -1)[rows, best],
            )
            at_start = face_xsecs == best_section[:, None]
            at_end = face_xsecs == best_section[:, None] + 1
            rim = onp.where(at_start[..., None], start[:, None], end[:, None])
            over = onp.isfinite(face_distances)
            on_face = onp.where(
                over[..., None],
                points[:, None] - heights[..., None] * face_normals,
                rim,
            )
            other_points = onp.concatenate([other_points, on_face], 1)
            other_normals = onp.concatenate([other_normals, face_normals], 1)
            meets = over | ((at_start | at_end) & ~is_face[:, None])
            usable = onp.concatenate(
                [
                    usable,
                    meets
                    & ~(is_face[:, None] & (onp.arange(len(faces)) == face[:, None])),
                ],
                1,
            )
        s1 = onp.sum(to_point * best_normal, -1)[:, None]
        s2 = onp.sum((points[:, None] - other_points) * other_normals, -1)
        cosine = onp.sum(best_normal[:, None] * other_normals, -1)
        ### A convex edge is rounded from inside; a concave one, from outside
        apart = other_points - best_closest[:, None]
        tolerance = tie[:, None]
        ### (Where both are closest at the same point of their edge: convex from outside, concave from inside)
        same = onp.linalg.norm(apart, axis=-1) <= tolerance
        ### (Up to rounding errors: along an edge, as from a patch to its rim, the way is in the tangent plane)
        slack = 1e-9 * onp.linalg.norm(apart, axis=-1)
        toward_best = onp.sum(best_normal[:, None] * apart, -1)
        toward_other = onp.sum(other_normals * apart, -1)
        convex = onp.where(
            same, (sign > 0)[:, None], (toward_best <= slack) & (toward_other >= -slack)
        )
        concave = onp.where(
            same, (sign < 0)[:, None], (toward_best >= -slack) & (toward_other <= slack)
        )
        value_in, touches_in = _rolling_ball(s1, s2, cosine, r)
        value_out, touches_out = _rolling_ball(-s1, -s2, cosine, r)
        moved = onp.where(usable & convex & touches_in, value_in - s1, 0)
        moved = onp.where(
            usable & concave & touches_out & ~(convex & touches_in),
            -value_out - s1,
            moved,
        )
        other = onp.argmax(onp.abs(moved), -1)
        change = moved[rows, other]
        kind = onp.where(change > 0, 1.0, onp.where(change < 0, -1.0, 0.0))
        ### Deeper inside, where another surface is almost as close (at the middle between two walls), the depth is a
        ### smooth minimum of both (see `_distance()`): of a local minimum of the distance to it, not at its border
        depth, depths = -s1[:, 0], -s2
        interior = (param.reshape(len(points), -1) > lo_flat) & (
            param.reshape(len(points), -1) < hi_flat
        )
        interior = (
            interior
            & (t.reshape(len(points), -1) > 0)
            & (t.reshape(len(points), -1) < 1)
        )
        if faces:
            interior = onp.concatenate([interior, onp.isfinite(face_distances)], 1)
        width = r * _fade(depth / r - 1)
        apart = (
            usable
            & interior
            & (depths > 0)
            & (depths - depth[:, None] < width[:, None])
        )
        deeper = onp.argmin(onp.where(apart, depths, onp.inf), -1)
        middle = (kind == 0) & (sign < 0) & onp.any(apart, -1)
        other = onp.where(middle, deeper, other)
        kind = onp.where(middle, 2.0, kind)
    other_is_face = other >= n_patches
    second_row = encode(
        onp.where(other_is_face, 0, other),
        onp.where(other_is_face, other - n_patches, 0),
        other_is_face,
        onp.where(kind == 2, -1.0, 1.0),
    )
    return onp.concatenate([first_row, second_row, kind[:, None]], axis=1)


def _rolling_ball(s1, s2, cosine, rounding):
    """
    The signed distance to the intersection of two half-spaces, from the signed distances to their planes and the
    cosine of the angle between their outward normals, with their edge rounded by a ball of radius `rounding` that
    rolls inside; and whether that ball touches both planes where it is closest to the point (else the distance is
    that to one plane, as without rounding).

    The center of the ball is where both signed distances are -`rounding`; from it, the point is x = `rounding` + s1
    along the first normal and y = `rounding` + s2 along the second. So it is alpha * n1 + beta * n2 away (in the
    plane of the normals), with alpha, beta = (x - c y, y - c x) / (1 - c^2), and the distance is that minus
    `rounding`. At the border of where the ball touches both (alpha = 0 or beta = 0), this is the plane's distance,
    with the same derivative.
    """
    x, y = rounding + s1, rounding + s2
    alpha, beta = x - cosine * y, y - cosine * x  # Times 1 - c^2
    touches = (alpha > 0) & (beta > 0) & (cosine**2 < 1)
    squared = np.where(touches, (x * alpha + y * beta) / nonzero(1 - cosine**2), 1)
    return square_root(squared) - rounding, touches


### The distance, in the library of the inputs


def _closest(curves, points, info, origins, u_axes, v_axes, normals, first, second):
    """
    The signed distance from the closest point that `_search()` found, after one more step of Newton's method there,
    in the library of the inputs. (The step is zero, but its derivatives are not.)
    """
    n_sections, n_pieces = np.shape(first)[:2]
    n_patches = n_sections * n_pieces
    param, t, free_param, free_t, sign, face_sign, outward = (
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
    closest = (
        offset
        + points
        + tangent * sp
        + along * st
        + bend * sp**2 / 2
        + d_along * sp * st
    )
    to_side = sign * square_root(_dot(closest - points, closest - points))
    face_normal = face @ normals
    height = _dot(points - face @ origins, face_normal)
    on_face = np.sum(face, axis=-1) > 0
    distance = np.where(on_face, face_sign * height, to_side)
    closest = np.where(
        on_face[..., None], points - height[..., None] * face_normal, closest
    )
    ### At the stepped point, to first order: so its first derivatives are exact
    normal = np.cross(tangent + bend * sp + d_along * st, along + d_along * sp)
    normal = np.where(on_face[..., None], face_normal, normal)
    normal = (
        outward[..., None]
        * normal
        / nonzero(square_root(_dot(normal, normal)))[..., None]
    )
    return distance, closest, normal


def _distance(curves, points, info, rounding, *arrays):
    """
    The signed distance, from the closest point; with `rounding`, to the surface with its edges rounded by a ball of
    that radius (see `_rolling_ball()`): from inside at convex edges, from outside at concave ones.
    """
    width = (np.shape(info)[-1] - 1) // 2
    distance, closest, normal = _closest(curves, points, info[..., :width], *arrays)
    if np.is_number(rounding) and np.all(rounding == 0):
        return distance
    other_closest, other_normal = _closest(
        curves, points, info[..., width : 2 * width], *arrays
    )[1:]
    kind = info[
        ..., -1
    ]  # 1 at a convex edge, -1 at a concave one, 2 between walls, 0 where nothing changes
    edge = np.where(kind == 2, 0, kind)
    s1 = edge * _dot(points - closest, normal)
    s2 = edge * _dot(points - other_closest, other_normal)
    rounded = edge * _rolling_ball(s1, s2, _dot(normal, other_normal), rounding)[0]
    ### Between walls: a smooth minimum of both depths, smaller by up to `width` / 6 where both are as deep, and the
    ### same wherever they differ by more than `width`. Its width grows from 0 at the depth `rounding` (where the
    ### ball's rounding of an edge ends, so they meet without a jump) to `rounding` at twice that depth.
    depth = -distance
    other_depth = square_root(_dot(points - other_closest, points - other_closest))
    width = rounding * _fade(depth / rounding - 1)
    h = np.maximum(width - (other_depth - depth), 0) / nonzero(width)
    between = -(depth - h**3 * width / 6)
    return np.where(kind == 2, between, np.where(kind != 0, rounded, distance))


def _fade(x):
    """0 below 0, 1 above 1, and smooth between: 3 x^2 - 2 x^3, so that its slope is continuous."""
    x = np.clip(x, 0, 1)
    return x**2 * (3 - 2 * x)


def signed_distance_to_loft(points, loft, rounding=0.0):
    """Return the signed distance from points (..., 3) to a loft, exactly; see the top of this module."""
    first, second = loft.curves.ends()
    arrays = [loft.origins, loft.u_axes, loft.v_axes, loft.normals, first, second]
    shape = np.shape(points)[:-1]
    flat = np.reshape(points, (-1, 3))

    def search(*values):
        with onp.errstate(
            all="ignore"
        ):  # Of branches of `np.where()` that do not count
            return _search(loft.curves, *values, loft.has_length)

    inputs = [
        flat,
        *arrays,
        loft.curves.xsec_data(),
        loft.is_open * onp.ones(1),
        rounding * onp.ones(1),
    ]
    n_patches = np.shape(first)[0] * np.shape(first)[1]
    width = _COLUMNS + n_patches + len(loft.origins)
    info = _with_values(search, (np.shape(flat)[0], 2 * width + 1), inputs)
    distance = _distance(loft.curves, flat, info, rounding, *arrays)
    return np.reshape(distance, shape)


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

    batched = [x for x in inputs if np.is_symbolic(x)]
    level = _functorch.maybe_get_level(batched[0])
    if any(np.is_symbolic(_functorch.get_unwrapped(x)) for x in batched):
        raise NotImplementedError(
            "`signed_distance()` works under one `torch.vmap()`, not under several."
        )
    from aerosandbox.numpy._torch import get_cases

    cases = [get_cases(x) if isinstance(x, torch.Tensor) else [x] for x in inputs]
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
    before its first cross-section, as a wing does in its mirror image.
    """

    def __init__(
        self, origins, u_axes, v_axes, normals, curves, has_length, is_open=False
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
