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

In a smooth loft (`loft="smooth"`), a patch between two cross-sections where the loft curves is not ruled: it is the
surface that the loft's straight pieces approach, with the cross-sections placed, turned and sized along the curve
(`_Curve`). Its points are a function P(p, t) of the parameter and of the fraction t between the cross-sections, with
derivatives in closed form, too. Newton's method then runs in both (`_curved_candidates()`), and the last step in
`_closest()` adds the curvature in t.
"""

import threading

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.geometry.common import nonzero, square_root
from aerosandbox.numpy._dispatch import convert_like

# Samples of each patch for the first guess: so many that each piece has one closest point between two samples
_SAMPLES = 24
# Where a step, or the bracket, is this small relative to the bracket of the samples, Newton's method has converged:
# some hundred times the precision of float64, which rounding errors of the distance's derivatives reach
_CONVERGED = 1e-13
# Curved patches: the most that the curve in t turns between two samples of t, and the most cells of t (see
# `_curved_samples()`). In a cell, which turns by at most twice that, less than 90 degrees, the distance from a point
# has one minimum in t for a curve of constant curvature in a plane, and so for one that is close to that
_TURN = onp.radians(22.5)
_MAX_CELLS = 64
# Its steps, at most: each one bisects the bracket or is at most half the step before it (see `_search()`). So after
# `_HALVINGS` bisections, the bracket is smaller than `_CONVERGED`; and after each, at most that many steps follow
# before one is smaller than it
_HALVINGS = int(onp.ceil(-onp.log2(_CONVERGED)))
_STEPS = (_HALVINGS + 1) ** 2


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


_COLUMNS = 6  # Of `_search()`'s answer before the one-hot ones
# Geometry's numbers: the samples of its patches, the most recently used last
_sample_cache = {}
_sample_lock = threading.Lock()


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
    eps,
    has_length,
    with_ends=True,
    curve=None,
    curve_values=(),
):
    """
    Find the closest point of the surface to each point, with the values of the inputs only.

    Returns an array (point, 6 + section * piece + cross-section): which patch (as one-hot columns), its parameter and t
    (0 to 1 from the first to the second cross-section), whether each of them is free (not at its end), the sign of the
    distance, and a one-hot column of the cross-section of a flat face, if that is closest.
    With `curve` (a `_Curve`) and its numbers `curve_values` (coefficients, values, data of the curves), its curved
    intervals are curved patches.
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
        for x in (origins, u_axes, v_axes, first, second, *curve_values)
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
        curved_entry = None if curve is None else _curved_samples(curve, curves, *curve_values, lo, hi)
        entry = samples, a, b, spacing, curved_entry
    with _sample_lock:
        _sample_cache[key] = entry
        while len(_sample_cache) > 16:  # Of the last few geometries only
            del _sample_cache[next(iter(_sample_cache))]
    samples, a, b, spacing, curved_entry = entry
    curved = onp.zeros(len(has_length), bool) if curve is None else curve.curved
    straight = has_length & ~curved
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
        straight[None, :, None], sampled, onp.inf
    )  # A step is a face; see below
    ### Only patches that can be closer than the closest sample need Newton's method (see `spacing`)
    reach = onp.min(sampled, axis=(1, 2))
    if curved_entry is not None:  # The same for curved patches, with the lines between samples at the same parameter
        nodes = curved_entry[2]
        start, end = nodes[..., :-1, :].reshape(-1, 3), nodes[..., 1:, :].reshape(-1, 3)
        along_c = end - start
        over_c = points @ along_c.T - onp.sum(start * along_c, -1)
        lengths_c = onp.sum(along_c**2, -1)
        t_c = onp.clip(over_c / nonzero(lengths_c), 0, 1)
        to_start = onp.sum(points**2, -1)[:, None] - 2 * points @ start.T + onp.sum(start**2, -1)
        d2_curved = onp.maximum(to_start - 2 * t_c * over_c + t_c**2 * lengths_c, 0)
        d2_curved = d2_curved.reshape(len(points), *nodes.shape[:3], -1)
        ### (Of points of the surface: the samples themselves, not the lines between them)
        reach = onp.minimum(reach, onp.sqrt(onp.maximum(to_start, 0).min(axis=1, initial=onp.inf)))
    ### Newton's method starts at each sample that is closer than its neighbors (a piece can have several closest
    ### points, such as an airfoil's side near its leading edge), if it can be closer than the closest sample
    local = onp.ones(d2.shape, bool)
    local[..., 1:] &= d2[..., 1:] <= d2[..., :-1]
    local[..., :-1] &= d2[..., :-1] <= d2[..., 1:]
    candidates = (
        local
        & straight[None, :, None, None]
        & (onp.sqrt(d2) - spacing[..., None] <= reach[:, None, None, None])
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

    on_surface = a + w * along
    t_moves = onp.ones(len(t), bool)  # Whether t is free where it is not at an end (see `_curved_candidates()`)
    if curved_entry is not None:
        found = _curved_candidates(
            curve, curves, points, *curve_values, curved_entry, d2_curved, reach, orientation, eps, is_open
        )
        mine = (i_point, i_section, i_piece, param, t, on_surface, normal, mirrored, moves, t_moves)
        i_point, i_section, i_piece, param, t, on_surface, normal, mirrored, moves, t_moves = (
            onp.concatenate([x, y]) for x, y in zip(mine, found)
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
    ### An edge at a cross-section without area (the tip of a cone, the line where a fuselage or a plate ends) is
    ### closest only from outside: it is a convex edge of the body
    has_area = onp.array(
        [
            onp.linalg.norm(onp.cross(u_axes[i], v_axes[i])) > 0
            and curves.has_area(data[i])
            for i in range(n_xsecs)
        ]
    )
    at_point = ((t_best == 0) & ~has_area[section]) | (
        (t_best == 1) & ~has_area[section + 1]
    )
    sign = onp.where(at_point & ~is_face, 1.0, sign)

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
    if curve.shared:
        curve_data = patch @ np.reshape(data, (n_sections * n_pieces, -1))
    else:
        flat = np.reshape(data, (n_xsecs * n_pieces, -1))
        curve_data = [
            (patch @ onp.eye(n_xsecs * n_pieces)[curve.slots[sections, k] * n_pieces + pieces]) @ flat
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

    curve = loft.curve
    curve_arrays = () if curve is None else (curve.coefficients, curve.values)

    def search(*values):
        curve_values = ()
        if curve is not None:  # Its coefficients and values, and the data of its curves
            *values, coefficients, curve_numbers = values
            curve_values = (coefficients, curve_numbers, values[5 if curve.shared else 7])
        with onp.errstate(
            all="ignore"
        ):  # Of branches of `np.where()` that do not count
            return _search(
                loft.curves,
                *values,
                loft.has_length,
                with_ends=not split_ends,
                curve=curve,
                curve_values=curve_values,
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
    if curve is None:
        distance = _closest(loft.curves, flat, info, *arrays)
    else:
        data = first if curve.shared else loft.curves.xsec_data()
        distance = _closest(loft.curves, flat, info, *arrays, curve=curve, curve_arrays=(*curve_arrays, data))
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
        data = first if curve.shared else loft.curves.xsec_data()
        numbers = [onp.asarray(get_value(x), float) for x in (curve.coefficients, curve.values, data)]
        points = onp.concatenate([points, _curved_samples(curve, loft.curves, *numbers, lo, hi)[5].reshape(-1, 3)])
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


def _precision(*arrays):
    """The machine epsilon of the least precise floating-point array of these (of float64 for numbers)."""
    eps = float(onp.finfo(float).eps)
    for x in arrays:
        dtype = getattr(x, "dtype", None)
        if dtype is None:
            continue  # A number, or a variable of an `Opti`, which is float64
        try:
            eps = max(eps, float(onp.finfo(onp.dtype(dtype)).eps))
        except TypeError:  # Of PyTorch
            import torch

            if isinstance(dtype, torch.dtype) and dtype.is_floating_point:
                eps = max(eps, float(torch.finfo(dtype).eps))
        except ValueError:  # Integers, which count as float64
            pass
    return eps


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
    blend of the sections' airfoils, each in proportion to its weight times its chord, as `subdivide_sections()`
    blends them. (Blending the sections' curves point by point would be a different surface wherever the frames turn,
    thinner by about 8% in the bend of a winglet.) Their derivatives by t are in closed form, from those of the
    curve's weights, and of unit vectors: for a = sum of w_j a_j, d(a / |a|) = (a' - â (â . a')) / |a|.

    Parameters
    ----------
    kind : "wing" or "fuselage".
    curved : (section,) which intervals curve, numbers.
    coefficients : (section, 16): of interval i, the factors of the Hermite basis functions (`_loft.hermite_bases()`)
        in the weights of the cross-sections i - 1 to i + 2, 4 each (zero where there is none).
    values : (cross-section, m): of a wing, the leading edge, the chord vector (c cos(twist), c sin(twist)) in its
        frames' terms, the chord, the direction of the untwisted chord, and `Wing._span_sign()`; of a fuselage, the center, unit normal, up direction (zero if
        `has_up` is False), half width, and half height.
    shared : whether the cross-sections have one curve (the same airfoil or shape): then (A, B) depends on p only.
    """

    def __init__(self, kind, curved, coefficients, values, shared, has_up=False):
        self.kind, self.curved = kind, onp.asarray(curved, bool)
        self.coefficients, self.values = coefficients, values
        self.shared, self.has_up = bool(shared), bool(has_up)
        n_sections = len(self.curved)
        self.slots = onp.clip(
            onp.arange(n_sections)[:, None] - 1 + onp.arange(4), 0, n_sections
        )  # The cross-sections of each interval's weights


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


def _curved_patch(curve, curves, coefficients, values, data, param, t):
    """
    P(p, t) and its derivatives P_p, P_t, P_pp, P_pt, P_tt, (..., 3) each, at points of curved patches; see `_Curve`.
    `coefficients` (..., 16) are those of the interval of each, `values` a list of 4 arrays (..., m), of its
    cross-sections i - 1 to i + 2, and `data` the numbers of its curve: (..., numbers), or if not `shared`, a list of
    4 of them.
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

    ### The curve, (A, B), and its derivatives by p and t
    if curve.shared:
        u, du, ddu, v, dv, ddv = curves.evaluate(data, None, 0, param)
        zero = 0 * u
        a = {(0, 0): u, (0, 1): du, (0, 2): ddu, (1, 0): zero, (1, 1): zero, (2, 0): zero}
        b = {(0, 0): v, (0, 1): dv, (0, 2): ddv, (1, 0): zero, (1, 1): zero, (2, 0): zero}
    else:  # Each airfoil in proportion to its weight times its chord: shares f_k = w_k c_k / s, s = sum of w_k c_k
        chords = [values[k][..., 5] for k in range(4)]
        s = [mix1(d, 5) for d in range(3)]
        s0 = nonzero(s[0])
        share = []
        for k in range(4):
            f0 = w[0][k] * chords[k] / s0
            f1 = (w[1][k] * chords[k] - f0 * s[1]) / s0
            f2 = (w[2][k] * chords[k] - 2 * f1 * s[1] - f0 * s[2]) / s0
            share.append((f0, f1, f2))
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


def _gather_curve(curve, coefficients, values, data, sections, pieces):
    """The numbers of `_curved_patch()` for patches (section, piece), in NumPy; `data` (cross-section or section,
    piece, numbers): of the sections if `shared`, else of the cross-sections."""
    slots = curve.slots[sections]
    if curve.shared:
        curve_data = data[sections, pieces]
    else:
        curve_data = [data[slots[:, k], pieces] for k in range(4)]
    return coefficients[sections], [values[slots[:, k]] for k in range(4)], curve_data


def _curved_samples(curve, curves, coefficients, values, data, lo, hi):
    """
    Samples of the curved patches: for each curved section and piece, `_SAMPLES` parameters, and t at the ends of
    the cells of t and halfway between them. The cells are those of the `PIECES` pieces, halved until the direction of
    the curve in t turns by at most `_TURN` from each sample of t to the next (at most `_MAX_CELLS` of them): so the
    curve in t turns by at most twice that in a cell, as measured at its samples.

    Returns the sections, the parameters (section, piece, sample), the points at the ends of the cells (section,
    piece, sample, end, 3); for each patch, the largest distance between neighbouring samples at the same t, and the
    largest sag of the curve in t in a cell, measured at its middle (which is its largest for a parabola, and so to
    leading order); all the points; and the number of cells.
    """
    from aerosandbox.geometry._loft import PIECES

    sections = onp.flatnonzero(curve.curved)
    n_pieces = lo.shape[1]
    fractions = onp.linspace(0, 1, _SAMPLES)
    samples = lo[sections][:, :, None] + fractions * (hi - lo)[sections][:, :, None]
    cells = PIECES
    while True:
        ts = onp.linspace(0, 1, 2 * cells + 1)
        shape = (len(sections), n_pieces, _SAMPLES, len(ts))
        i_sec, i_piece, k, m = (x.ravel() for x in onp.indices(shape))
        gathered = _gather_curve(curve, coefficients, values, data, sections[i_sec], i_piece)
        points, _, along = _curved_patch(curve, curves, *gathered, samples[i_sec, i_piece, k], ts[m])[:3]
        along = along.reshape(*shape, 3)
        along = along / nonzero(onp.linalg.norm(along, axis=-1, keepdims=True))
        cosines = onp.sum(along[..., 1:, :] * along[..., :-1, :], axis=-1)
        if cells >= _MAX_CELLS or not onp.any(cosines < onp.cos(_TURN)):
            break
        cells *= 2
    points = points.reshape(*shape, 3)
    nodes, halfway = points[..., ::2, :], points[..., 1::2, :]
    sag = onp.linalg.norm(halfway - (nodes[..., :-1, :] + nodes[..., 1:, :]) / 2, axis=-1)
    apart = onp.linalg.norm(onp.diff(points, axis=2), axis=-1)
    return sections, samples, nodes, onp.max(apart, axis=(2, 3)), onp.max(sag, axis=(2, 3)), points, cells


def _curved_candidates(curve, curves, points, coefficients, values, data, entry, d2, reach, orientation, eps,
                       is_open):
    """
    The closest points of the curved patches that can be closer than `reach` (a distance to points of the surface),
    by Newton's method in (p, t).

    The search is that of `_search()`, on the distance in each cell of t (see `_curved_samples()`) with t at its
    closest there, D_m(p) = min over t in cell m of |P(p, t) - q|:
    1. At each sample of p, in each cell that can be close enough, t of the closest point in the cell, by the
       safeguarded Newton's method of `_search()`. (A cell whose line between samples is farther than `reach` plus
       the sag and the spacing can be skipped: no point of the curve at its p, nor between it and the neighbouring
       samples, can be closer.)
    2. Newton's method in (p, t), from each sample and cell where D is no larger than at the neighbouring samples
       (unless its closest point is at the cell's end toward the next one, which covers it), in the bracket of the
       neighbouring samples in p: in p, by the slope and curvature of D along t at its closest; in t, after each
       step in p, by its own Newton's method from where it was, in [0, 1].
    Each valley of the distance in t keeps its own cells, so one valley cannot hide the minimum of another, also in
    the next cell. The guarantee is that of `_search()`: the closest point is found if, at each sample of p, each cell
    holds at most one minimum in t, which the cells' turning of less than 90 degrees gives to leading order (exactly,
    for a curve of constant curvature in a plane), and each D_m has one minimum between two samples of p. At most
    `_STEPS` steps in p, each followed by at most `_STEPS` in t (in practice, a few of each). Returns the arrays of
    the candidates that `_search()` needs.
    """
    sections, samples, nodes, spacing, sag, _, cells = entry
    n_points, n_sections, n_pieces = len(points), len(sections), samples.shape[1]

    def patches(i_point, j, i_piece):
        """The points and the numbers of the curve of candidates, and a function of their (p, t) to `_curved_patch()`."""
        c, v, d = _gather_curve(curve, coefficients, values, data, sections[j], i_piece)

        def at(index, param, t):
            return _curved_patch(
                curve, curves, c[index], [x[index] for x in v], d[index] if curve.shared else [x[index] for x in d],
                param, t,
            )

        return points[i_point], at

    def safeguarded(x, step, slope, low, high, lo_x, hi_x, previous):
        """One step of the safeguarded Newton's method of `_search()`: the bracket, and the new x."""
        low = onp.where(slope < 0, onp.maximum(low, x), low)
        high = onp.where(slope > 0, onp.minimum(high, x), high)
        new = onp.clip(x + step, lo_x, hi_x)
        bisect = (new < low) | (new > high) | (onp.abs(new - x) > previous / 2)
        return onp.where(bisect, (low + high) / 2, new), low, high

    def solve_t(at, q, index, param, t, lo_t, hi_t):
        """t of the closest point of the curve in t at each parameter, in [lo_t, hi_t], for the candidates `index`."""
        t, low, high = t.copy(), lo_t.copy(), hi_t.copy()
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
            step = -slope / onp.where(curvature > 0, curvature, nonzero(onp.sum(Pt**2, -1)))
            new, low[active], high[active] = safeguarded(
                x, step, slope, low[active], high[active], lo_t[active], hi_t[active], previous[active]
            )
            width = high[active] - low[active]
            previous[active] = onp.abs(new - x)
            t[active] = new
            scale = _CONVERGED * (hi_t[active] - lo_t[active])
            active = active[(onp.abs(new - x) > scale) & (width > scale)]
        return t

    ### 1. At each sample of p, in each section of the pieces that can be close enough: t of the closest point
    lines = onp.sqrt(d2)  # (point, section, piece, sample, section of the pieces)
    near = lines - sag[None, :, :, None, None] - spacing[None, :, :, None, None] <= reach[:, None, None, None, None]
    i_point, j, i_piece, k, m = onp.nonzero(near)
    q, at = patches(i_point, j, i_piece)
    a, b = nodes[j, i_piece, k, m], nodes[j, i_piece, k, m + 1]
    s = onp.clip(onp.sum((q - a) * (b - a), -1) / nonzero(onp.sum((b - a) ** 2, -1)), 0, 1)
    param = samples[j, i_piece, k]
    rows = onp.arange(len(param))
    t = solve_t(at, q, rows, param, (m + s) / cells, m / cells, (m + 1) / cells)
    in_cells = onp.full(d2.shape, onp.inf)  # The distance to the closest point in each section of the pieces
    t_cells = onp.zeros(d2.shape)
    in_cells[i_point, j, i_piece, k, m] = onp.linalg.norm(at(rows, param, t)[0] - q, axis=-1)
    t_cells[i_point, j, i_piece, k, m] = t

    ### 2. Newton's method in (p, t), from each sample and cell that can hold the closest point: the closest point
    ### of a cell is at most `spacing` farther at the neighbouring samples
    reach = onp.minimum(reach, in_cells.min(axis=(1, 2, 3, 4), initial=onp.inf))
    local = onp.isfinite(in_cells) & (in_cells - spacing[None, :, :, None, None] <= reach[:, None, None, None, None])
    i_point, j, i_piece, k, m = onp.nonzero(local)
    i_section = sections[j]
    q, at = patches(i_point, j, i_piece)
    t = t_cells[i_point, j, i_piece, k, m]
    lo_t, hi_t = onp.maximum(m - 1, 0) / cells, onp.minimum(m + 2, cells) / cells
    param = samples[j, i_piece, k]
    lo_c = samples[j, i_piece, onp.maximum(k - 1, 0)]
    hi_c = samples[j, i_piece, onp.minimum(k + 1, _SAMPLES - 1)]
    param = onp.where(k == 0, (param + hi_c) / 2, onp.where(k == _SAMPLES - 1, (param + lo_c) / 2, param))
    everything = onp.arange(len(param))
    t = solve_t(at, q, everything, param, t, lo_t, hi_t)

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

    low, high = lo_c.copy(), hi_c.copy()
    previous = onp.full(len(param), onp.inf)
    active = everything
    for _ in range(_STEPS):
        if len(active) == 0:
            break
        x = param[active]
        slope, curvature, tangent = reduced(active, x, t[active])
        step = -slope / onp.where(curvature > 0, curvature, nonzero(onp.sum(tangent**2, -1)))
        new, low[active], high[active] = safeguarded(
            x, step, slope, low[active], high[active], lo_c[active], hi_c[active], previous[active]
        )
        width = high[active] - low[active]
        previous[active] = onp.abs(new - x)
        param[active] = new
        t[active] = solve_t(at, q, active, new, t[active], lo_t[active], hi_t[active])
        scale = _CONVERGED * (hi_c[active] - lo_c[active])
        active = active[(onp.abs(new - x) > scale) & (width > scale)]

    ### Those whose t ends on the bracket, not at an end of the patch, are not a closest point: another start is
    kept = ~(((t == lo_t) & (lo_t > 0)) | ((t == hi_t) & (hi_t < 1)))
    everything, i_point, i_section, i_piece, param, t, q = (
        x[kept] for x in (everything, i_point, i_section, i_piece, param, t, q)
    )

    ### At the closest point: whether p and t move (see `_search()`), and the normal
    P, Pp, Pt, Ppp, Ppt, Ptt = at(everything, param, t)
    offset = P - q
    h_pp = onp.sum(Pp**2, -1) + onp.sum(offset * Ppp, -1)
    h_pt = onp.sum(Pp * Pt, -1) + onp.sum(offset * Ppt, -1)
    h_tt = onp.sum(Pt**2, -1) + onp.sum(offset * Ptt, -1)
    t_moves = h_tt > onp.sqrt(eps[0]) * onp.sum(Pt**2, -1)
    free_t = (t > 0) & (t < 1) & t_moves
    curvature = h_pp - onp.where(free_t, h_pt**2 / nonzero(h_tt), 0)
    moves = (onp.sum(Pp**2, -1) > 0) & (curvature > onp.sqrt(eps[0]) * onp.sum(Pp**2, -1))
    tangent = Pp
    for other in (Ppp, Ppt):  # Where the parameter's speed is zero; at a cross-section of zero size
        tangent = onp.where(onp.sum(tangent**2, -1, keepdims=True) > 0, tangent, other)
    normal = orientation[i_section, i_piece][:, None] * onp.cross(tangent, Pt)
    normal = normal / nonzero(onp.linalg.norm(normal, axis=-1, keepdims=True))
    mirrored = onp.where(
        ((i_section == 0) & (t == 0) & is_open)[:, None], normal * onp.array([1, -1, 1]), onp.nan
    )
    return i_point, i_section, i_piece, param, t, P, normal, mirrored, moves, t_moves


def _curve_coefficients(h2, curved, n_sections):
    """The coefficients of `_Curve`, (section, 16), from the arguments of `_loft.weights()`."""
    from aerosandbox.geometry._loft import coefficients

    rows = []
    for i in range(n_sections):
        c = coefficients(h2, curved, i)
        row = [c.get(i - 1 + k, [0.0] * 4)[b] for k in range(4) for b in range(4)]
        rows.append(np.stack([np.array(x, float) if onp.isscalar(x) else x for x in row]))
    return np.stack(rows)
