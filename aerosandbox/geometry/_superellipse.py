"""
Exact integrals over superellipses and over the straight lofts between them, for `Fuselage`.

A cross-section of a fuselage is the superellipse |y/a|^s + |z/b|^s = 1 (a, b: half the width and the height, s: the
shape), with the points a c(theta) and b e(theta), where c = sgn(cos) |cos|^(2u) and e = sgn(sin) |sin|^(2u), u = 1/s.
Its area and moments, and those of the solid between two such outlines matched by theta (the straight loft that
`Fuselage.mesh_body()` draws), are sums of integrals of products of c, e and their derivatives over a turn. Each is a
signed product of powers of |cos| and |sin|, whose integral over a turn is 0 unless both signs come in even numbers,
and else 4 times the integral over the first quadrant, a Beta function:

    integral of cos^A sin^B over [0, pi/2] = B((A + 1)/2, (B + 1)/2) / 2.

So all of them are closed forms in the gamma function, by `gamma_ratio()`, which needs no gamma function of the array
library (CasADi has none): `log_gamma()` is Lanczos's approximation, of numbers, arrays of every library, and the
unknowns of an `Opti`, smooth in the shape for every s > 0.
"""

import functools
import itertools
import math
from typing import Any, Callable

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.geometry._common import share, square_root

### The gamma function

# Lanczos's approximation with g = 7 and 9 coefficients (Lanczos, "A precision approximation of the gamma function",
# SIAM J. Numer. Anal. Ser. B 1 (1964) 86-96; these coefficients are Godfrey's, as in Numerical Recipes, 3rd ed., 6.1)
_LANCZOS_G = 7.0
_LANCZOS_COEFFICIENTS = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def log_gamma(x: Any) -> Any:
    """
    The natural logarithm of the gamma function, for x >= 1, of numbers and arrays of every library (also unknowns of
    an `Opti`). By Lanczos's approximation: from 1 to 1000, within 4e-15 of `math.lgamma()` times max(1, lgamma(x)).
    """
    z = x - 1
    series = _LANCZOS_COEFFICIENTS[0]
    for i, coefficient in enumerate(_LANCZOS_COEFFICIENTS[1:], start=1):
        series = series + coefficient / (z + i)
    t = z + (_LANCZOS_G + 0.5)
    return (0.5 * math.log(2 * math.pi)) + (z + 0.5) * np.log(t) - t + np.log(series)


def gamma_ratio(m: Any, n: Any) -> Any:
    """
    gamma(1 + m) gamma(1 + n) / gamma(1 + m + n) = (1 + m + n) B(1 + m, 1 + n), for m, n >= 0; 1 at m = 0 or n = 0. Of
    numbers and NumPy arrays, by SciPy's log-gamma, at once (and to the last bit or two); of others, by `log_gamma()`.
    """
    if np.is_number(m) and np.is_number(n):
        from scipy.special import gammaln

        return onp.exp(gammaln(1 + m) + gammaln(1 + n) - gammaln(1 + m + n))
    return np.exp(log_gamma(1 + m) + log_gamma(1 + n) - log_gamma(1 + m + n))


### Values for shapes that are numbers, kept for the next calls

_KEPT: dict = {}


def _kept(key: tuple, compute: Callable[[], Any]) -> Any:
    """`compute()`, kept under `key` (of numbers), for at most 4096 keys."""
    value = _KEPT.get(key)
    if value is None:
        if len(_KEPT) >= 4096:
            _KEPT.pop(next(iter(_KEPT)))
        value = _KEPT[key] = compute()
    return value


def _inverse(shape: float) -> float:
    """1 / shape, for a shape that is a number; of a box (inf), a tiny number, which gives its limit below."""
    return 1 / shape if shape != math.inf else 1e-300


def _of_numbers(function: Callable[..., Any], *shapes: Any) -> Any:
    """
    `function(*u)` (u = 1 / shape) for shapes that are numbers, kept, or NumPy arrays, at once (not kept: a loop over
    their elements is slower, and would fill the store); None for others.
    """
    if not all(type(s) in (float, int) for s in shapes):
        if not all(np.is_number(s) for s in shapes):
            return None
        arrays = onp.broadcast_arrays(*(onp.asarray(s, dtype=float) for s in shapes))
        if arrays[0].ndim:
            return onp.asarray(function(*(onp.where(onp.isinf(a), 1e-300, 1 / a) for a in arrays)), dtype=float)
        shapes = tuple(float(a) for a in arrays)
    values: Any = shapes if all(type(s) is float for s in shapes) else tuple(map(float, shapes))
    key = (function, *values)
    value = _KEPT.get(key)
    return _kept(key, lambda: float(function(*map(_inverse, values)))) if value is None else value


def _mixed_area(u0: Any, u1: Any) -> Any:
    """`mixed_area_factor()` of u0 = 1/s0 and u1 = 1/s1 (`area_factor()` where they are equal)."""
    return gamma_ratio(u0, u1)


def area_factor(shape: Any) -> Any:
    """
    The area of a superellipse over that of the box around it: gamma(1 + 1/s)^2 / gamma(1 + 2/s), for numbers and arrays of
    every library, smooth in the shape s > 0. 1/2 of a diamond (s = 1), pi/4 of an ellipse (s = 2), 1 of a box (s = inf).
    """
    if type(shape) is float or type(shape) is int:  # The most frequent case first, as fast as a formula
        value = _AREAS.get(shape)
        if value is None:
            if len(_AREAS) >= 4096:
                _AREAS.pop(next(iter(_AREAS)))
            value = _AREAS[shape] = float(gamma_ratio(_inverse(shape), _inverse(shape)))
        return value
    known = _of_numbers(_mixed_area, shape, shape)
    return known if known is not None else gamma_ratio(1 / shape, 1 / shape)


_AREAS: dict = {}  # Of `area_factor()`, for shapes that are numbers


def mixed_area_factor(shape_0: Any, shape_1: Any) -> Any:
    """
    gamma(1 + u0) gamma(1 + u1) / gamma(1 + u0 + u1), u = 1/s: the factor of the mixed term of the area vector of the
    outlines between two superellipses (see `straight_loft_moments()`), which is `area_factor()` of equal shapes.
    """
    known = _of_numbers(_mixed_area, shape_0, shape_1)
    return known if known is not None else gamma_ratio(1 / shape_0, 1 / shape_1)


### Blends of superellipses: the cross-sections that `Fuselage.subdivide_sections()` makes on the straight surface
### between two of different shapes, y = a sum of w_j c_j(theta) / 2, z = a sum of h_j e_j(theta) / 2 (see
### `FuselageXSec._blend`: the superellipses' widths w_j and heights h_j)


def blend_area(y_terms: list, z_terms: list) -> Any:
    """
    The area of the outline y = sum of w_j c_j / 2, z = sum of h_k e_k / 2, from `y_terms`, the pairs (shape, w_j), and
    `z_terms`, (shape, h_k): the sum of w_j h_k times `mixed_area_factor()` of their shapes (the integral of c_j over
    the change of e_k over a turn is 4 times that), which is width times height times `area_factor()` for one shape.
    Also the mixed terms of the area vector between two outlines: the y terms of one, and the z terms of the other.
    """
    return sum(w * h * mixed_area_factor(s, t) for s, w in y_terms for t, h in z_terms)


def perimeter_ratio(shapes: list, widths: list, heights: list, shape: Any, width: Any, height: Any) -> Any:
    """
    The length of the outline y = sum of w_j c_j / 2, z = sum of h_j e_j / 2 of the superellipses of `shapes`, with
    their `widths` w_j and `heights` h_j, over that of the superellipse of `shape`, `width` and `height`: both by the
    tanh-sinh rule of the skin (`_skin_nodes()`), each within 1e-8. So the fit of that superellipse's perimeter times
    this ratio is the fit's value where the outline is that superellipse, in every library (`FuselageXSec.xsec_perimeter()`).
    Of numbers or arrays (a value for each outline) of every library, smooth in all: each node's length is the root of
    its square plus (eps (width + height))^2, which keeps its derivatives finite where the square underflows (to third
    order; without, the second derivative by a shape was infinite at the nodes near the axes), and adds below 1e-12
    of the length. 1 where both lengths are zero.
    """
    eps = float(onp.finfo(float).eps)
    powers = [2 / s + eps for s in [*shapes, shape]]  # A box as the sharpest shape in doubles, as in the skin
    if any(np.is_symbolic(s) for s in [*shapes, shape]):
        smallest = eps
    else:
        smallest = min(float(onp.min(onp.asarray(np.get_value(p), float))) for p in powers)
    log_cos, log_sin, _, _, over_cos, over_sin = _skin_nodes(smallest)

    def column(x):  # For outlines of arrays, a row for each
        return x if np.ndim(x) == 0 else np.reshape(x, (-1, 1))

    floor = column(eps * (width + height)) ** 2

    def length(terms: list) -> Any:  # (power, width, height) of each superellipse
        dy = dz = 0.0  # The sizes of the derivatives of y and z by the angle, times the weights (of one sign each)
        for p, w, h in terms:
            p = column(p)
            dy = dy + column(w / 2) * p * np.exp(p * log_cos) * over_cos
            dz = dz + column(h / 2) * p * np.exp(p * log_sin) * over_sin
        return np.sum(square_root(dy**2 + dz**2 + floor), axis=-1)

    return share(length(list(zip(powers, widths, heights))), length([(powers[-1], width, height)]), 1.0)


def _second_moment(u: Any, _: Any) -> Any:
    """The integral of x^2 over the superellipse |x|^s + |z|^s <= 1 of u = 1/s (see `outline_moments()`)."""
    return 4 / 3 * gamma_ratio(3 * u, u)


def outline_moments(shape: Any) -> list:
    """
    The integrals of x^p z^q (`_loft.POWERS`) over the superellipse |x|^s + |z|^s <= 1: of 1, 4 gamma(1 + u)^2 /
    gamma(1 + 2u), of x^2 and z^2, 4/3 gamma(1 + 3u) gamma(1 + u) / gamma(1 + 4u) (u = 1/s), and of the others, 0.
    """
    area = 4 * area_factor(shape)
    known = _of_numbers(_second_moment, shape, shape)
    second = known if known is not None else _second_moment(1 / shape, None)
    zero = 0 * area
    return [area, zero, zero, second, zero, second, zero, zero, zero, zero]


### The solid between two superellipses


def _factor(plain: tuple, derivative: int, with_kind: bool = False) -> tuple | None:
    """
    The integral over a turn of the product of the functions `plain` and the derivative of the function `derivative`
    of the outlines' basis (0: c of the first outline, 1: e of the first, 2: c of the second, 3: e of the second), as
    (sign, (end of the derivative, m0, m1, n0, n1)), whose value is sign * 4 u_end / m * gamma_ratio(m, n), with
    m = m0 u0 + m1 u1 and n = n0 u0 + n1 u1; None if it is 0.

    With p = 2u, c' = -p |cos|^(p - 1) sgn(sin) |sin| and e' = p |sin|^(p - 1) sgn(cos) |cos|, so the product has
    sgn(cos) to the number of plain c's and e', and sgn(sin) to that of plain e's and c'. With both even, its integral is
    4 p B(m, 1 + n) / 2 = 4 (u / m) gamma_ratio(m, n), where m sums the u's of the derivative and of the plain
    functions of the same kind (cos for c'), and n those of the others.
    """
    kind = derivative % 2
    plain_c = sum(1 for a in plain if a % 2 == 0)
    plain_e = len(plain) - plain_c
    if (plain_c + kind) % 2 or (plain_e + 1 - kind) % 2:
        return None
    m, n = [0, 0], [0, 0]
    m[derivative // 2] += 1
    for a in plain:
        (m if a % 2 == kind else n)[a // 2] += 1
    key = (derivative // 2, *m, *n)
    return (-1.0 if kind == 0 else 1.0), ((kind, *key) if with_kind else key)


def _t_integral(ends: list) -> float:
    """The integral over [0, 1] of the product of (1 - t) for each end 0 and t for each end 1."""
    k0 = ends.count(0)
    k1 = len(ends) - k0
    return math.factorial(k0) * math.factorial(k1) / math.factorial(k0 + k1 + 1)


def _geometry_index(vectors: tuple) -> tuple[float, int] | None:
    """The sign and index in `_geometry()` of the triple product of D (-1) or basis vectors (0 to 3), or None if 0."""
    if len(set(vectors)) < 3:
        return None
    order = sorted(vectors)
    sign = 1.0
    items = list(vectors)
    for i in range(3):  # The sign of the permutation, by sorting
        j = items.index(order[i], i)
        if j != i:
            items[i], items[j] = items[j], items[i]
            sign = -sign
    return sign, _TRIPLES.index(tuple(order))


_TRIPLES = [(-1, a, b) for a in range(4) for b in range(a + 1, 4)] + [
    (a, b, c) for a in range(4) for b in range(a + 1, 4) for c in range(b + 1, 4)
]
_N_OUT = 1 + 6 + 36  # The mass, the first moments of the 6 vectors, and the second ones of their pairs


@functools.cache
def _structure(with_kind: bool = False) -> tuple[list, onp.ndarray]:
    """
    The integrals that the moments of a straight loft need, as keys of `_factor()`, and how the moments' coefficients
    follow from them: an array (integral, triple product, output), the factors of the product of the integral and the
    triple product in each output (see `straight_loft_moments()`). `with_kind`: keys that also tell whether the
    derivative is of c or of e, for blends (see `_blend_integrals()`).
    """
    keys: list = []
    table: dict = {}

    def add(output: int, triple: tuple, plain: tuple, derivative: int, weighted: list, factor: float):
        geometry = _geometry_index(triple)
        integral = _factor(plain, derivative, with_kind)
        if geometry is None or integral is None:
            return
        if integral[1] not in table:
            keys.append(integral[1])
            table[integral[1]] = onp.zeros((len(_TRIPLES), _N_OUT))
        table[integral[1]][geometry[1], output] += factor * geometry[0] * integral[0] * _t_integral(weighted)

    end = [0, 0, 1, 1]  # Of each basis vector
    sign = [-1.0, -1.0, 1.0, 1.0]  # Of each basis vector in the change of the outline along t
    for a in range(4):
        for b in range(4):
            ab = [end[a], end[b]]
            add(0, (-1, a, b), (a,), b, ab, 1 / 2)
            for alpha in range(2):
                add(1 + alpha, (-1, a, b), (a,), b, [alpha, *ab], 1 / 2)
                for beta_ in range(2):
                    add(7 + 6 * alpha + beta_, (-1, a, b), (a,), b, [alpha, beta_, *ab], 1 / 2)
            for e in range(4):
                for f in range(4):
                    add(7 + 6 * (2 + e) + 2 + f, (-1, a, b), (e, f, a), b, [end[e], end[f], *ab], 1 / 4)
                for c in range(4):
                    add(3 + e, (c, a, b), (e, c, a), b, [end[e], *ab], sign[c] / 4)
                    for alpha in range(2):
                        for i, j in ((alpha, 2 + e), (2 + e, alpha)):
                            add(7 + 6 * i + j, (c, a, b), (e, c, a), b, [alpha, end[e], *ab], sign[c] / 4)
    return keys, onp.stack([table[k] for k in keys])


def _integrals(keys: list, u0: Any, u1: Any) -> list:
    """The values of the integrals `keys` (see `_factor()`) for the u's of the two outlines."""
    values = []
    for end, m0, m1, n0, n1 in keys:
        m = m0 * u0 + m1 * u1
        n = n0 * u0 + n1 * u1
        ratio = 1.0 if (m0, m1) == ((1, 0) if end == 0 else (0, 1)) else (u0 if end == 0 else u1) / m
        values.append(4 * ratio * gamma_ratio(m, n))
    return values


@functools.cache
def _blend_structure() -> tuple:
    """
    How the integrals of `_structure(with_kind=True)` follow for outlines that blend two superellipses each (see
    `blend_area()`): each function of an end is the sum of its two superellipses' times their factors (half
    their widths or heights, with the axes of unit length), so each integral is a sum, over which of them each function
    takes, of the factors' products times integrals of `_integrals()`. As matrices: for each term, the powers of the 8
    factors (`_blend_integrals()`), and the one integral; for each
    integral, the counts of the u's of the 4 superellipses (2 per end) in m and n, and which one the derivative has;
    and the factors of the terms in each key.
    """
    keys, _ = _structure(True)
    integrals: dict = {}
    terms = []  # (key, powers of the shares, integral, factor)
    for k, (kind, end, m0, m1, n0, n1) in enumerate(keys):
        # The plain functions: (end, kind, how many), of the derivative's kind and of the other
        groups = [(0, kind, m0 - (end == 0)), (1, kind, m1 - (end == 1)), (0, 1 - kind, n0), (1, 1 - kind, n1)]
        for j in range(2):  # The superellipse of the derivative
            for picks in itertools.product(*(range(c + 1) for _, _, c in groups)):  # How many take the second
                powers, m, n = [0] * 8, [0] * 4, [0] * 4  # Shares: 4 end + 2 kind + which; u's: 2 end + which
                powers[4 * end + 2 * kind + j] += 1
                m[2 * end + j] += 1
                factor = 1.0
                for (e, kind_, c), i in zip(groups, picks):
                    factor *= math.comb(c, i)
                    powers[4 * e + 2 * kind_] += c - i
                    powers[4 * e + 2 * kind_ + 1] += i
                    counts = m if kind_ == kind else n
                    counts[2 * e] += c - i
                    counts[2 * e + 1] += i
                integral = integrals.setdefault((2 * end + j, tuple(m), tuple(n)), len(integrals))
                terms.append((k, powers, integral, factor))
    found = list(integrals)
    m_counts, n_counts = (onp.array([[x[i][s] for x in found] for s in range(4)], dtype=float) for i in (1, 2))
    slots = onp.array([[float(x[0] == s) for x in found] for s in range(4)])  # (u, integral)
    powers = onp.array([t[1] for t in terms])  # (term, share)
    choose = [onp.stack([(powers[:, b] == p).astype(float) for p in range(5)]) for b in range(8)]  # (power, term)
    of_integral = onp.zeros((len(found), len(terms)))
    of_integral[[t[2] for t in terms], onp.arange(len(terms))] = 1.0
    in_key = onp.zeros((len(terms), len(keys)))
    in_key[onp.arange(len(terms)), [t[0] for t in terms]] = [t[3] for t in terms]
    return m_counts, n_counts, slots, choose, of_integral, in_key


def _blend_integrals(ends: list) -> Any:
    """
    The values of the integrals of `_structure(with_kind=True)` for outlines that blend two superellipses each, as an
    array (section, integral): `ends` has, for each end of the sections, ((u, u') of its two superellipses, their factors
    (a, a') in c, and (b, b') in e), each with a value for each section. See `_blend_structure()`.
    """
    m_counts, n_counts, slots, choose, of_integral, in_key = _blend_structure()
    us = np.stack([u for end in ends for u in end[0]], axis=1)  # (section, 4)
    m, n, u = us @ m_counts, us @ n_counts, us @ slots
    values = 4 * (u / m) * gamma_ratio(m, n)  # (section, integral); u / m is 1 where m is u alone
    weights = 1.0
    for b, factor in enumerate(factor for end in ends for factors in end[1:] for factor in factors):
        powers = np.stack([factor**p if p else 1 + 0 * factor for p in range(5)], axis=1)  # (section, power)
        weights = weights * (powers @ choose[b])
    return (weights * (values @ of_integral)) @ in_key


def _coefficients_of_numbers(shape_0: float, shape_1: float) -> onp.ndarray:
    """The array (triple product, output) of `straight_loft_moments()` for two shapes that are numbers, kept."""

    def compute() -> onp.ndarray:
        keys, table = _structure()
        values = onp.array(_integrals(keys, _inverse(shape_0), _inverse(shape_1)), dtype=float)
        return onp.tensordot(values, table, axes=1)

    return _kept((_coefficients_of_numbers, shape_0, shape_1), compute)


def straight_loft_moments(
    centers: Any, u_axes: Any, v_axes: Any, shapes: Any, include: Any = None, blend: tuple | None = None
) -> tuple[list, Any]:
    """
    The integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over the solid between consecutive superellipses, summed over
    the sections (those where `include` is 1, if given), of either sign (positive where the cross-sections run along
    their normals), and the sum of the absolute values of the sections' volumes.

    The superellipse k is C_k + U_k c_k(theta) + V_k e_k(theta), from `centers` C (relative to the point that the
    moments are about), `u_axes` U and `v_axes` V (half the width and height times the axes; each an array (k, 3)) and
    `shapes`. The section between k and k + 1 is the ruled surface (1 - t) P_k(theta) + t P_k+1(theta), with its flat
    ends, the solid X = C(t) + rho Q(t, theta), rho in [0, 1], with Q = (1 - t) Q_k + t Q_k+1, Q_k = U_k c_k + V_k e_k,
    and D = C_k+1 - C_k. Its Jacobian is rho D . (Q x Q') + rho^2 (Q_k+1 - Q_k) . (Q x Q'), quadratic in t: so each
    moment is a sum of triple products of D, U and V times integrals over theta of products of 2 or 4 of c, e and
    their derivatives (those of 3 or 5 are 0, as the outlines are symmetric about their centers) and polynomials in t,
    integrated exactly (see `_factor()`, `_t_integral()`).

    With `blend` (shapes a, shapes b, (half widths a, half widths b), (half heights a, half heights b): arrays with a
    value for each outline, see `FuselageXSec._blend`), the outlines are sums of two superellipses each, Q_k = U_k (w_a
    c_a + w_b c_b) + V_k (h_a e_a + h_b e_b), with `u_axes` U and `v_axes` V of unit length, and `shapes` are not used
    (see `_blend_integrals()`).
    """
    keys, table = _structure(blend is not None)
    c0, c1 = centers[:-1], centers[1:]
    basis = [u_axes[:-1], v_axes[:-1], u_axes[1:], v_axes[1:]]
    d = c1 - c0
    vectors = {-1: d, **dict(enumerate(basis))}

    def triple(a: int, b: int, c: int):
        return np.sum(vectors[a] * np.cross(vectors[b], vectors[c]), axis=1)

    g = [triple(*t) for t in _TRIPLES]  # Each an array with a value for each section
    if blend is not None:
        shapes_a, shapes_b, y, z = blend  # (Half widths and heights)
        u_a, u_b = (
            onp.where(onp.isinf(s), 1e-300, 1 / onp.asarray(s, float)) if np.is_number(s) else 1 / s
            for s in (shapes_a, shapes_b)
        )
        ends = [((u_a[k], u_b[k]), (y[0][k], y[1][k]), (z[0][k], z[1][k])) for k in (slice(None, -1), slice(1, None))]
        values = _blend_integrals(ends)  # (section, integral)
        out = sum(g[i][:, None] * (values @ table[:, i, :]) for i in range(len(_TRIPLES)))
    elif np.is_number(shapes):
        coefficients = onp.stack(
            [_coefficients_of_numbers(float(a), float(b)) for a, b in zip(shapes[:-1], shapes[1:])]
        )  # (section, triple product, output)
        out = sum(g[i][:, None] * coefficients[:, i, :] for i in range(len(_TRIPLES)))
    else:
        u = 1 / shapes
        values = np.stack(_integrals(keys, u[:-1], u[1:]), axis=1)  # (section, integral)
        out = sum(g[i][:, None] * (values @ table[:, i, :]) for i in range(len(_TRIPLES)))
    if include is not None:
        out = out * np.reshape(include, (-1, 1))
    scale = 0.0 if np.is_symbolic(out) else np.sum(np.abs(out[:, 0]))  # For a check of a mass of zero
    return _moments_of_points(out, [c0, c1, *basis]), scale


def _moments_of_points(out: Any, points: list) -> list:
    """
    The integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz, summed over the sections, from the coefficients `out`
    (section, output) of the 6 vectors `points` (each an array (section, 3)) in X = sum of a_i points_i: the integral
    of 1 (output 0), of a_i (1 + i), and of a_i a_j (7 + 6 i + j).
    """
    mass = np.sum(out[:, 0])
    first = sum(np.sum(out[:, 1 + i : 2 + i] * points[i], axis=0) for i in range(6))
    second = sum(
        np.transpose(points[i]) @ sum(out[:, 7 + 6 * i + j : 8 + 6 * i + j] * points[j] for j in range(6))
        for i in range(6)
    )
    return [
        mass, first[0], first[1], first[2],
        second[0, 0], second[1, 1], second[2, 2], second[0, 1], second[1, 2], second[0, 2],
    ]


### The skin between two superellipses

# The area element of the skin, |X_t x X_theta|, has a square root, and no closed form. Its integrals are a quadrature:
# in theta, in each quadrant, the tanh-sinh rule (Takahasi and Mori, "Double exponential formulas for numerical
# integration", Publ. RIMS 9 (1974) 721-741), as the outlines have powers |cos|^p and |sin|^p (p = 2/s) at the ends of
# the quadrants, which it integrates with an error exponential in 1/h for every p. Its nodes cluster at the ends
# doubly exponentially, beyond the smallest double (an edge of a box-like shape, s = 100, is at theta < 1e-15 where it
# is half done), so they are kept as logarithms. They reach as far as the sharpest shape needs: as the terms near the
# ends are functions of tau - log(1 / p), the same h holds for every s. Its step h = 1/6 is the largest of 1/4, 1/5,
# 1/6 whose error is below 1e-8 times the area for equal shapes from 0.7 to inf; each halving of h squares the error.
# In t, along the straight lines, Gauss-Legendre with 16 nodes: where the two outlines have equal shapes, the area
# element is close to linear in t, and the error is below 1e-15; between different shapes, it decreases only as a
# power of the nodes, as at the ends of the quadrants one outline's tangent is much longer than the other's (16 nodes:
# 2e-9 from 10 to 2, 1e-8 from 1 to 3, 4e-8 from 0.7 to 100; 8 nodes: 2e-9, 4e-7, 3e-6). So the skin is within 1e-8
# of the exact values by design for equal shapes, and 5e-8 between very different ones. The largest errors measured
# (tilted and twisted sections): 5.8e-9 at s = 15, 2e-9 at s = 100, and 4.7e-8 between 0.7 and 100.
_SKIN_STEP = 1 / 6
_SKIN_T_NODES = 16


@functools.cache
def _skin_nodes(power: float) -> tuple[onp.ndarray, ...]:
    """
    The nodes of the tanh-sinh rule over a turn, for the outlines of powers p >= `power`: log|cos theta|,
    log|sin theta|, the signs of cos theta and sin theta, and the weights times |sin theta / cos theta| and times
    |cos theta / sin theta|, at the nodes of the four quadrants. The nodes run as far as the terms of p = `power`
    (each about |cos|^p or |sin|^p) are above 1e-16 of the total.
    """
    last = math.ceil(math.asinh(math.log(1e16) / (math.pi * power)) / _SKIN_STEP)
    tau = _SKIN_STEP * onp.arange(-last, last + 1)
    z = math.pi / 2 * onp.sinh(tau)
    # phi = (pi / 4) (1 + tanh z) = (pi / 2) / (1 + exp(-2z)) in [0, pi/2], and pi/2 - phi, of their logarithms; and
    # the weight h dphi/dtau over each, h pi cosh(tau) / (1 + exp(+-2z)), without the logarithms, which would cancel
    log_phi = math.log(math.pi / 2) - onp.logaddexp(0, -2 * z)
    log_rest = math.log(math.pi / 2) - onp.logaddexp(0, 2 * z)
    over_phi = _SKIN_STEP * math.pi * onp.cosh(tau) * onp.exp(-onp.logaddexp(0, 2 * z))
    over_rest = _SKIN_STEP * math.pi * onp.cosh(tau) * onp.exp(-onp.logaddexp(0, -2 * z))
    sinc_phi, sinc_rest = onp.sinc(onp.exp(log_phi) / math.pi), onp.sinc(onp.exp(log_rest) / math.pi)
    log_sin_phi, log_cos_phi = log_phi + onp.log(sinc_phi), log_rest + onp.log(sinc_rest)
    sin_over_cos = over_rest / sinc_rest * onp.exp(log_sin_phi)  # The weight times sin phi / cos phi
    cos_over_sin = over_phi / sinc_phi * onp.exp(log_cos_phi)
    ones = onp.ones_like(tau)
    return (  # theta = phi + k pi/2
        onp.concatenate([log_cos_phi, log_sin_phi] * 2),
        onp.concatenate([log_sin_phi, log_cos_phi] * 2),
        onp.concatenate([ones, -ones, -ones, ones]),
        onp.concatenate([ones, ones, -ones, -ones]),
        onp.concatenate([sin_over_cos, cos_over_sin] * 2),
        onp.concatenate([cos_over_sin, sin_over_cos] * 2),
    )


# For a shape that is an unknown, the same for all cross-sections (one formula, as one variable of an `Opti`), nodes
# that serve every shape at once, 352 in place of the 1892 of `_skin_nodes()` for s up to inf. Near each axis, out to
# theta* (sin theta* = `_EDGE_SIN`), the outline runs along a side whose length in theta shrinks as |sin theta|^p:
# there, the variable is w in [0, 1], sin theta = sin theta* w^(8/q) (q = p), so that the outline's coordinate along
# it is (sin theta*)^p w^8, smooth in w for every p, and the other (1 - (sin theta*)^2 w^(16/p))^(p/2) too; Gauss in
# w. Between them, Gauss in the tanh-sinh variable, whose integrand is smooth there for every shape. Measured against
# the converged limit, tilted and twisted, from a cross-section of zero size: within 1.1e-10 for 22 shapes from 0.7 to
# 1e6, and 7e-13 for a box. (Between different shapes, no one change of variables serves both outlines near the axis:
# 1e-4 between 2 and 1e4. So different unknown shapes take the nodes of `_skin_nodes()` for every shape, as do all under
# `jax.jit`, where no two are known to be one.) The split sin theta* = 0.001 between the two rules is chosen: a larger
# one puts more of the corner into the rule in w (there, the other coordinate changes by p (sin theta*)^2 / 2 within
# w > 1 - p/16), a smaller one brings the bulk's ends nearer to the axis, where |cos|^p and |sin|^p are singular. With
# 24 and 40 nodes, the largest errors measured over all s were 8e-9 for 0.01, 7e-10 for 0.003, 1.1e-10 for 0.001.
# The exponent 8 is derived: the other coordinate's slope goes as w^(2k/p - 1) for sin theta = sin theta* w^(k/p),
# which is singular for k = 1 (s < 1), and at k = 8 is w^4.6 at s = 0.7, which 24 Gauss nodes integrate to
# 24^-11 ~ 4e-16; and the coordinate along the side, w^k, is a polynomial that they integrate exactly.
_EDGE_SIN = 0.001
_EDGE_NODES = 24
_BULK_NODES = 40


@functools.cache
def _bulk_nodes() -> tuple[onp.ndarray, ...]:
    """Of `_any_shape_nodes()`, the numbers of the middle of the first quadrant: log cos, log sin, and the weights."""
    edge = math.asin(_EDGE_SIN)
    last = math.asinh(math.log(math.pi / (2 * edge) - 1) / math.pi)  # Where phi = theta*
    x, weights = onp.polynomial.legendre.leggauss(_BULK_NODES)
    tau, weights = last * x, last * weights
    z = math.pi / 2 * onp.sinh(tau)
    log_phi = math.log(math.pi / 2) - onp.logaddexp(0, -2 * z)
    log_rest = math.log(math.pi / 2) - onp.logaddexp(0, 2 * z)
    phi, rest = onp.exp(log_phi), onp.exp(log_rest)
    weight = weights * math.pi**2 / 2 * onp.cosh(tau) * onp.exp(-onp.logaddexp(0, 2 * z) - onp.logaddexp(0, -2 * z))
    return onp.log(onp.cos(phi)), onp.log(onp.sin(phi)), weight * onp.tan(phi), weight / onp.tan(phi)


def _any_shape_nodes(q: Any) -> tuple:
    """As `_skin_nodes()`, for every shape at once, of the power q of the outlines (one row for all sections)."""
    w, w_weights = onp.polynomial.legendre.leggauss(_EDGE_NODES)
    w, w_weights = (w + 1) / 2, w_weights / 2
    log_small = math.log(_EDGE_SIN) + (8 / q) * onp.log(w)  # log|sin theta| near the axis, (row, node)
    small_squared = np.exp(2 * log_small)
    log_large = 0.5 * np.log1p(-small_squared)  # log|cos theta|
    over_small = (8 / q) * (w_weights / w)  # The weight times |cos theta / sin theta|
    over_large = over_small * small_squared / (1 - small_squared)  # The weight times |sin theta / cos theta|
    bulk_cos, bulk_sin, bulk_sin_over_cos, bulk_cos_over_sin = (0 * q + x for x in _bulk_nodes())
    reverse = slice(None, None, -1)
    first = [  # The first quadrant: near phi = 0, the middle, near phi = pi/2 (its nodes reversed, as w runs to it)
        np.concatenate([log_large[:, reverse], bulk_cos, log_small], axis=1),
        np.concatenate([log_small[:, reverse], bulk_sin, log_large], axis=1),
        np.concatenate([over_large[:, reverse], bulk_sin_over_cos, over_small], axis=1),
        np.concatenate([over_small[:, reverse], bulk_cos_over_sin, over_large], axis=1),
    ]
    n = 2 * _EDGE_NODES + _BULK_NODES
    ones = onp.ones(n)
    log_cos = np.concatenate([first[0], first[1]] * 2, axis=1)
    log_sin = np.concatenate([first[1], first[0]] * 2, axis=1)
    sin_over_cos = np.concatenate([first[2], first[3]] * 2, axis=1)
    cos_over_sin = np.concatenate([first[3], first[2]] * 2, axis=1)
    return (
        log_cos, log_sin,
        onp.concatenate([ones, -ones, -ones, ones]), onp.concatenate([ones, ones, -ones, -ones]),
        sin_over_cos, cos_over_sin,
    )


def straight_loft_skin_moments(
    centers: Any, u_axes: Any, v_axes: Any, shapes: Any, _for_every_shape: bool = False, blend: tuple | None = None
) -> list:
    """
    The integrals of 1, x, y, z, x^2, y^2, z^2, xy, yz, xz over the skin of the straight loft between consecutive
    superellipses (as in `straight_loft_moments()`, without the flat ends), summed over the sections, by the quadrature
    above: within 1e-8 of the exact values for equal shapes from 0.7 to inf, and 5e-8 between very different ones.

    On the section between k and k + 1, X = (1 - t) P_k + t P_k+1, and the area element is |N| with N = X_t x X_theta =
    (1 - t) A + t B, A = X_t x Q_k', B = X_t x Q_k+1', so |N|^2 is quadratic in t. A and B are sums of 10 cross
    products of D, U and V times products of c, e and their derivatives, which are numbers where the shapes are.

    Where the shapes are unknowns, the nodes serve every shape: fewer for one shape for all cross-sections, such as one
    variable of an `Opti` (see `_any_shape_nodes()`), than for different ones. Under `jax.jit`, no shapes are known to
    be one, so they take the nodes for different ones: as accurate, not as fast.

    With `blend`, the outlines are sums of two superellipses each, as in `straight_loft_moments()` (with axes of unit
    length), with the nodes of the sharper one.
    """
    # A box (s = inf) as the sharpest shape that differs from it in doubles, whose nodes are finite (and smoothly so)
    eps = float(onp.finfo(float).eps)
    if blend is not None:  # The nodes of both shapes of each outline; one formula for all: of it, for any shape
        shapes = np.concatenate([blend[0], blend[1]])
    if np.is_number(shapes):
        powers = 2 / onp.asarray(shapes, dtype=float) + eps
        smallest = float(onp.min(powers))
        if bool(onp.all(powers == powers[0])):  # One row for all sections
            p0 = p1 = powers[:1, None]
        else:
            p0, p1 = powers[:-1, None], powers[1:, None]
    else:
        powers = 2 / shapes + eps
        p0, p1 = np.reshape(powers[:-1], (-1, 1)), np.reshape(powers[1:], (-1, 1))
        if np.library_of(powers) == "unsolved":  # One row for all sections, if it is one formula (one unknown)
            difference = np.known_value(powers - powers[0])
            if difference is not None and not onp.any(difference):
                p0 = p1 = np.reshape(powers[0], (1, 1))
        # The nodes that the values need (of PyTorch, or JAX outside of `jit`), or else those that every shape needs
        smallest = eps if np.is_symbolic(shapes) else float(onp.min(2 / onp.asarray(np.get_value(shapes), float))) + eps
    if (_for_every_shape or np.is_symbolic(shapes)) and p0 is p1:  # Unknown, but one shape for all
        nodes = _any_shape_nodes(p0)
    else:
        nodes = _skin_nodes(smallest)
    log_cos, log_sin, sign_cos, sign_sin, over_cos, over_sin = nodes

    def outline(p: Any) -> tuple:
        """c, e and their derivatives times the weights, at the nodes."""
        c = sign_cos * np.exp(p * log_cos)
        e = sign_sin * np.exp(p * log_sin)
        return c, e, -p * (sign_sin * sign_cos) * c * over_cos, p * (sign_cos * sign_sin) * e * over_sin

    if blend is None:
        c0, e0, dc0, de0 = outline(p0)
        c1, e1, dc1, de1 = outline(p1)
    else:

        def blended(k: slice) -> tuple:  # c = w_a c_a + w_b c_b, e = h_a e_a + h_b e_b (half sizes), and their derivatives
            a, b = (outline(np.reshape(2 / s[k] + eps, (-1, 1))) for s in blend[:2])
            (y_a, y_b), (z_a, z_b) = ((np.reshape(f[k], (-1, 1)) for f in sizes) for sizes in blend[2:])
            return tuple(f * x + g * x_b for x, x_b, f, g in zip(a, b, (y_a, z_a, y_a, z_a), (y_b, z_b, y_b, z_b)))

        (c0, e0, dc0, de0), (c1, e1, dc1, de1) = blended(slice(None, -1)), blended(slice(1, None))
    d = centers[1:] - centers[:-1]
    u0, v0, u1, v1 = u_axes[:-1], v_axes[:-1], u_axes[1:], v_axes[1:]
    terms_a = [  # X_t x Q_k' = (D + U1 c1 + V1 e1 - U0 c0 - V0 e0) x (U0 c0' + V0 e0')
        (np.cross(d, u0), dc0), (np.cross(d, v0), de0), (np.cross(u0, v0), e0 * dc0 - c0 * de0),
        (np.cross(u1, u0), c1 * dc0), (np.cross(u1, v0), c1 * de0),
        (np.cross(v1, u0), e1 * dc0), (np.cross(v1, v0), e1 * de0),
    ]
    terms_b = [  # X_t x Q_k+1' = (D + U1 c1 + V1 e1 - U0 c0 - V0 e0) x (U1 c1' + V1 e1')
        (np.cross(d, u1), dc1), (np.cross(d, v1), de1), (np.cross(u1, v1), c1 * de1 - e1 * dc1),
        (-np.cross(u0, u1), c0 * dc1), (-np.cross(u0, v1), c0 * de1),
        (-np.cross(v0, u1), e0 * dc1), (-np.cross(v0, v1), e0 * de1),
    ]

    def vector(terms: list) -> list:
        return [sum(cross[:, k : k + 1] * factor for cross, factor in terms) for k in range(3)]

    a, b = vector(terms_a), vector(terms_b)
    aa = sum(x * x for x in a)
    ab = sum(x * y for x, y in zip(a, b))
    bb = sum(y * y for y in b)
    # X = (1 - t) (C_k + U_k c_k + V_k e_k) + t (C_k+1 + U_k+1 c_k+1 + V_k+1 e_k+1): the coefficient of each point is a
    # function of t (of its end) times one of theta, so the sums over t come first: of the area times (1 - t)^2,
    # t (1 - t) and t^2, at each theta
    t_nodes, t_weights = onp.polynomial.legendre.leggauss(_SKIN_T_NODES)
    by_t: dict = {}
    for t, weight in zip((t_nodes + 1) / 2, t_weights / 2):
        # The small number keeps the derivatives finite where the skin has no area (as in `_mass_properties_of_loft()`)
        area = weight * (aa * (1 - t) ** 2 + ab * (2 * t * (1 - t)) + bb * t**2 + 1e-30) ** 0.5
        for ends, f in (((0, 0), (1 - t) ** 2), ((0, 1), t * (1 - t)), ((1, 1), t**2)):
            by_t[ends] = by_t[ends] + f * area if ends in by_t else f * area
    ends = [0, 1, 0, 0, 1, 1]  # Of the points C_k, C_k+1, U_k, V_k, U_k+1, V_k+1
    factors = [None, None, c0, e0, c1, e1]  # Their functions of theta (None: 1)
    # The sums over theta to make, of each function of t: {ends: [(output, factor), ...]}
    sums: dict = {key: [] for key in by_t}
    sums[0, 0].append((0, None))  # The mass, the integral of ((1 - t) + t)^2 times the area
    sums[0, 1].append((0, 2.0))
    sums[1, 1].append((0, None))
    for i in range(6):
        for other in (0, 1):  # Of x_i, (1 - t + t) times its coefficient
            sums[tuple(sorted((ends[i], other)))].append((1 + i, factors[i]))
        for j in range(6):
            fi, fj = factors[i], factors[j]
            sums[tuple(sorted((ends[i], ends[j])))].append(
                (7 + 6 * i + j, fj if fi is None else fi if fj is None else fi * fj)
            )
    columns: list = [[] for _ in range(_N_OUT)]
    for key, items in sums.items():
        known = [f for _, f in items if f is not None and not isinstance(f, float)]
        if all(f.shape[0] == 1 for f in known):  # One product for all of them
            ones = onp.ones((1, by_t[key].shape[1]))
            rows = [ones * (1.0 if f is None else f) if f is None or isinstance(f, float) else f for _, f in items]
            table = onp.concatenate(rows) if all(np.is_number(r) for r in rows) else np.concatenate(rows, axis=0)
            values = by_t[key] @ np.transpose(table)  # (section, item)
            for n, (output, _) in enumerate(items):
                columns[output].append(values[:, n])
        else:
            for output, f in items:
                columns[output].append(np.sum(by_t[key] if f is None or isinstance(f, float) else by_t[key] * f, axis=1)
                                       * (f if isinstance(f, float) else 1.0))
    out = np.stack([sum(c) for c in columns], axis=1)
    return _moments_of_points(out, [centers[:-1], centers[1:], u0, v0, u1, v1])
