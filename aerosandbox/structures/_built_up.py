"""
The cross-section of a built-up wing, from its members, evaluated smoothly at fixed x/c: so that the airfoil's Kulfan
weights, the chord, the members' places and thicknesses can be unknowns of an `Opti` (see
`aerosandbox.manufacturing.WingStructure.sections()`, which describes the members with the items of its parts).

Each side of the airfoil is cut where a cover ends and where a spar cap or a web lies (the order along the chord is
decided with numbers, and held; the places move smoothly within it). Each piece is mapped to theta in [0, pi] by
x = a + (b - a) (1 - cos theta) / 2, so that the nose's sqrt(x) is smooth in theta and no point falls on an end, and
integrated by Gauss-Legendre in theta. A cover's mid-line lies inside the surface, along its exact normal, by what lies
outside it and half its own thickness; its arc length is that of the offset curve, ds (1 - d kappa), where the turn of
the tangent over each piece is exact (so a nose sharper than the points' spacing, which an optimizer finds, costs no
accuracy), and so is the area that it encloses. A cap sits on the innermost cover's inside across its width, tilted to
the surface; a web lies between the caps' inner faces.

Torsion and shear come from the graph of the walls that carry shear: its nodes are the nose, the ends of the covers and
the joints of the webs; its edges are the pieces of the walls and the webs; the caps are booms at its nodes. The flows
are a particular solution of the nodes' balance, on a spanning tree, plus one flow around each independent loop, which
the loops' compatibility gives (a small symmetric positive-definite system per station). So any number of cells works,
and open walls too.

Everything is vectorized over the leading axes (stations, and batches before them), so that a whole wing is a few
hundred array operations, whatever its number of stations.
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import Any, Literal

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import hold

_Side = Literal["upper", "lower", "both"]
_TOUCH = 1e-12  # [x/c] Breaks closer than this are one (rounding)


##### The members, as plain data (numbers or unknowns; `Material`s)


@dataclass(eq=False)
class _Cover:
    """A skin or film over x/c `chord` on `side`; `material` None: mass only (as a film)."""

    name: str
    thickness: Any
    density: Any
    material: Any = None
    chord: tuple = (0.0, 1.0)
    side: _Side = "both"
    grain_deg: float = 0.0
    film: bool = False  # A covering film: a wall where its stock has a material; no margins (its tension is not modeled)


@dataclass(eq=False)
class _Cap:
    """A spar cap: a stack `height` high and `width` wide on the covers' inside at x/c `x_over_c` (of `area`, if not h w)."""

    name: str
    x_over_c: Any
    height: Any
    width: Any
    material: Any
    density: Any
    side: _Side = "both"
    area: Any = None  # Rods: their total area; None: height * width
    own_inertia: Any = None  # Rods: (about the cap's center) up-down; None: of the rectangle
    offset: Any = 0.0  # [m] Its center aft of x/c (rods side by side)
    own_torsion: Any = None  # Rods: their torsion constants, added; None: of the rectangle
    cut: Any = 1.0  # 1 / cos of the angle at which it crosses the stations' planes (its sizes given in them)
    lean: Any = 1.0  # Its mass per length along the stations over that of its area in their planes


@dataclass(eq=False)
class _Web:
    """A shear web at x/c `x_over_c`, between the caps there (else the covers' insides), `thickness` thick."""

    name: str
    x_over_c: Any
    thickness: Any
    material: Any
    density: Any
    grain_deg: float = 90.0
    cut: Any = 1.0  # As a cap's
    lean: Any = 1.0


@dataclass(eq=False)
class _EdgeStock:
    """Leading- or trailing-edge stock: `width` along the chord, `thickness` across, against the covers at the edge."""

    name: str
    width: Any
    thickness: Any
    material: Any
    density: Any
    where: Literal["leading", "trailing"] = "leading"
    cut: Any = 1.0  # As a cap's
    lean: Any = 1.0


@dataclass(eq=False)
class _Tube:
    """A rod or tube at x/c `x_over_c`, centered between the covers' insides."""

    name: str
    x_over_c: Any
    diameter: Any
    inner_diameter: Any
    material: Any
    density: Any
    cut: Any = 1.0  # 1 / cos of the angle at which it crosses the stations' planes: its area and moments there
    lean: Any = 1.0  # As a cap's


##### Quadrature


@functools.cache
def _quadrature(n: int) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """
    Gauss-Legendre on [0, pi]: nodes theta (n,), weights (n,), and the matrix S (n, n) of running integrals, so that
    the integral of f from 0 to theta_i is sum_j S_ij f(theta_j), exact for polynomials of degree n - 1.
    """
    from numpy.polynomial import legendre

    xi, omega = legendre.leggauss(n)
    vandermonde = legendre.legvander(xi, n - 1)  # P_k(xi_i)
    running = onp.stack(
        [legendre.legval(xi, legendre.legint(onp.eye(n)[k], lbnd=-1)) for k in range(n)], axis=1
    )  # Integral of P_k from -1 to xi_i
    S = running @ onp.linalg.inv(vandermonde) * (onp.pi / 2)
    return (xi + 1) * onp.pi / 2, omega * onp.pi / 2, S


@functools.cache
def _legendre_inverse(n: int) -> onp.ndarray:
    from numpy.polynomial import legendre

    return onp.linalg.inv(legendre.legvander(legendre.leggauss(n)[0], n - 1))


def _running_at(n: int, theta):
    """
    The weights (..., n) that give, of values at the points of `_quadrature(n)`, the integral of their polynomial from 0
    to `theta` (...): a row of its S at any theta, exact for polynomials of degree n - 1 (by Legendre's recurrence).
    """
    xi = 2 * theta / onp.pi - 1
    P = [1.0 + 0 * xi, xi]
    integrals = [xi + 1]  # Of P_k from -1 to xi: (P_(k+1) - P_(k-1)) / (2 k + 1)
    for k in range(1, n):
        P.append(((2 * k + 1) * xi * P[k] - k * P[k - 1]) / (k + 1))
        integrals.append((P[k + 1] - P[k - 1]) / (2 * k + 1))
    return np.stack(integrals[:n], axis=-1) @ (_legendre_inverse(n) * (onp.pi / 2))


def _interpolant_at(n: int, theta, second: bool = False) -> tuple:
    """
    The weights (..., n) that give, of values at the points of `_quadrature(n)`, their polynomial at `theta` (...) and
    its derivative in theta (and its second, if `second`), by Legendre's recurrences, as `_running_at()`.
    """
    xi = 2 * theta / onp.pi - 1
    P, dP, ddP = [1.0 + 0 * xi, xi], [0 * xi, 1.0 + 0 * xi], [0 * xi, 0 * xi]
    for k in range(1, n - 1):
        P.append(((2 * k + 1) * xi * P[k] - k * P[k - 1]) / (k + 1))
        dP.append(dP[k - 1] + (2 * k + 1) * P[k])
        ddP.append(ddP[k - 1] + (2 * k + 1) * dP[k])
    inverse = _legendre_inverse(n)
    out = np.stack(P[:n], axis=-1) @ inverse, np.stack(dP[:n], axis=-1) @ (inverse * (2 / onp.pi))
    return (*out, np.stack(ddP[:n], axis=-1) @ (inverse * (2 / onp.pi) ** 2)) if second else out


##### The section


def _sides(side: str) -> tuple[str, ...]:
    return ("upper", "lower") if side == "both" else (side,)


def _values(x) -> onp.ndarray:
    """
    The values of a number, of an unknown at its initial guess or of a tensor, for decisions (held): in a batch of
    `vmap()`, the mean of its cases, so that all make the same.
    """
    if np.is_number(x):
        return onp.asarray(x, dtype=float)
    from aerosandbox.numpy._dispatch import read_batch

    batch = read_batch(x)
    return onp.asarray(np.get_value(x) if batch is None else onp.mean(batch, axis=0), dtype=float)


def _value(x) -> float:
    """The mean value of `_values()`."""
    return float(onp.mean(_values(x)))


def _trailing(v: onp.ndarray, ndim: int) -> onp.ndarray:
    """An array of values without its leading axes of one beyond `ndim` (which a scalar unknown's value may have)."""
    while v.ndim > ndim and v.shape[0] == 1:
        v = v[0]
    return v


_SAMPLES = onp.linspace(0.0, onp.pi, 49)  # In theta along a piece: where the values find the starts of Newton's method
_HILLS = onp.linspace(0.0, onp.pi, 5)[1:-1]  # In theta along a piece: the starts up a cover's buckling index
_MOST = onp.pi / 8  # The longest step [rad] up it, half their spacing: none jumps past a hill (judged)


def _zeros(f) -> tuple[int, onp.ndarray]:
    """
    Of a function's values (..., at `_SAMPLES`), where its sign changes, by lines between the samples: the most on any
    piece, K, and theta (..., K) (where a piece has fewer: the rest at its start, where Newton's steps stay).
    """
    f = onp.asarray(f, dtype=float)
    change = (onp.sign(f[..., :-1]) * onp.sign(f[..., 1:]) < 0) & onp.isfinite(f[..., :-1] * f[..., 1:])
    K = int(change.sum(axis=-1).max(initial=0))
    out = onp.zeros((*f.shape[:-1], K))
    for index in onp.ndindex(*f.shape[:-1]):
        k = onp.flatnonzero(change[index])[:K]
        u = f[index][k] / (f[index][k] - f[index][k + 1])
        out[index][: len(k)] = _SAMPLES[k] + (_SAMPLES[1] - _SAMPLES[0]) * u
    return K, out


def _turned(material, grain_deg: float):
    """
    The material of an orthotropic sheet whose grain lies at `grain_deg` from the span, in the span's axes: its moduli
    along and across the span, shear modulus and Poisson's ratio, by the compliances turned (Jones, Mechanics of
    Composite Materials, 2nd ed., 1999, Eqs. 2.97 and 2.98; the coupling of shear and stretch left out). Its strengths
    are the material's.
    """
    if grain_deg % 180 == 0:
        return material
    from aerosandbox.structures.sections import Material

    E1, E2, G, nu = material.elastic_modulus, material.transverse_modulus, material.shear_modulus, material.poissons_ratio
    S11, S22, S12, S66 = 1 / E1, 1 / E2, -nu / E1, 1 / G
    c, s = onp.cos(onp.radians(grain_deg)), onp.sin(onp.radians(grain_deg))
    c2, s2 = c**2, s**2
    along = S11 * c2**2 + (2 * S12 + S66) * s2 * c2 + S22 * s2**2
    across = S11 * s2**2 + (2 * S12 + S66) * s2 * c2 + S22 * c2**2
    both = S12 * (s2**2 + c2**2) + (S11 + S22 - S66) * s2 * c2
    shear = 2 * (2 * S11 + 2 * S22 - 4 * S12 - S66) * s2 * c2 + S66 * (s2**2 + c2**2)
    return Material(1 / along, 1 / shear, material.density, material.axial_strength, material.shear_strength,
                    transverse_modulus=1 / across, poissons_ratio=-both / along,
                    compressive_strength=material.__dict__.get("compressive_strength"))  # fmt: skip


def _rotated(material, grain_deg: float) -> tuple[Any, Any]:
    """The modulus along the span and the shear modulus of an orthotropic sheet, its grain at `grain_deg` from the span."""
    m = _turned(material, grain_deg)
    return m.elastic_modulus, m.shear_modulus


@functools.cache
def _kulfan_polynomials(n: int) -> onp.ndarray:
    """
    For Kulfan weights of order n (n + 1 weights, N1 = 0.5, N2 = 1): a side is sqrt(x) P(x) + leading_edge_weight *
    x (1 - x)^(n + 1.5) + slope * x. Returns the matrices (5, n + 1, n + 2) that give the coefficients (ascending) of P
    and its first four derivatives from the weights.
    """
    from scipy.special import comb

    M = onp.zeros((n + 2, n + 1))
    for i in range(n + 1):
        m = n - i + 1  # (1 - x)^m
        for j in range(m + 1):
            M[i + j, i] = comb(n, i) * comb(m, j) * (-1) ** j
    D = onp.diag(onp.arange(1.0, n + 2), 1)  # Of p', from p's coefficients
    return onp.stack([(onp.linalg.matrix_power(D, k) @ M).T for k in range(5)])


class _Surface:
    """
    The two sides of airfoils of Kulfan parameters (leading axes: stations), each at x/c of points: height, slope and
    curvature of the unit-chord airfoil.
    """

    def __init__(self, upper_weights, lower_weights, leading_edge_weight, TE_thickness):
        n = int(np.shape(upper_weights)[-1]) - 1
        if int(np.shape(lower_weights)[-1]) - 1 != n:
            raise ValueError("The upper and lower sides need as many Kulfan weights each.")
        self.n = n
        M = _kulfan_polynomials(n)
        # Coefficients of P, P', P'' of each side (..., 3, n + 2), and of P''', P'''' (for `at(order=4)`)
        self.P = {side: np.stack([w @ M[k] for k in range(3)], axis=-2) for side, w in (("upper", upper_weights), ("lower", lower_weights))}
        self._P_more = {side: np.stack([w @ M[k] for k in (3, 4)], axis=-2) for side, w in (("upper", upper_weights), ("lower", lower_weights))}
        self.leading_edge_weight = leading_edge_weight
        self.TE_thickness = TE_thickness

    def at(self, x, upper: onp.ndarray, order: Literal[2, 4] = 2) -> list:
        """
        At x/c `x` (..., P, G), strictly between 0 and 1, on the upper side where `upper` (P,) is True: z, z', z''
        (..., P, G), and with `order=4` z''' and z'''' too. The leading axes of x broadcast against the stations' (those
        of the weights).
        """
        K = self.n + 2
        P = self.P if order == 2 else {s: np.concatenate([self.P[s], self._P_more[s]], axis=-2) for s in self.P}
        coefficients = np.where(upper[:, None, None], P["upper"][..., None, :, :], P["lower"][..., None, :, :])
        xx = x[..., None, :]  # (..., P, 1, G)
        p = coefficients[..., K - 1 : K] * (0 * xx + 1)  # (..., P, 3, G), by Horner's rule
        for k in range(K - 2, -1, -1):
            p = p * xx + coefficients[..., k : k + 1]
        P0, P1, P2 = p[..., 0, :], p[..., 1, :], p[..., 2, :]
        # Kulfan's leading-edge modification, x y^m, y = 1 - x, m = n + 1.5, and its derivatives
        m = self.n + 1.5
        sx, y = np.sqrt(x), 1 - x
        y2 = np.sqrt(y) ** (2 * self.n - 1)  # y^(m - 2)
        y1 = y2 * y
        le = np.asarray(self.leading_edge_weight)[..., None, None]
        slope = np.where(upper[:, None], 0.5, -0.5) * np.asarray(self.TE_thickness)[..., None, None]
        z = sx * P0 + le * x * y1 * y + slope * x
        dz = P0 / (2 * sx) + sx * P1 + le * (y1 * y - m * x * y1) + slope
        ddz = -P0 / (4 * sx**3) + P1 / sx + sx * P2 + le * (m * (m - 1) * x * y2 - 2 * m * y1)
        if order == 2:
            return [z, dz, ddz]
        P3, P4 = p[..., 3, :], p[..., 4, :]
        y3, y4 = np.sqrt(y) ** (2 * self.n - 3), np.sqrt(y) ** (2 * self.n - 5)  # y^(m - 3), y^(m - 4)
        m3 = m * (m - 1) * (m - 2)
        dddz = 3 * P0 / (8 * sx**5) - 3 * P1 / (4 * sx**3) + 3 * P2 / (2 * sx) + sx * P3 + le * (3 * m * (m - 1) * y2 - m3 * x * y3)
        ddddz = (-15 * P0 / (16 * sx**7) + 3 * P1 / (2 * sx**5) - 3 * P2 / (2 * sx**3) + 2 * P3 / sx + sx * P4
                 + le * (m3 * (m - 3) * x * y4 - 4 * m3 * y3))  # fmt: skip
        return [z, dz, ddz, dddz, ddddz]


class _BuiltUp:
    """
    The section of each station (leading axes), of airfoils `surface` and chords `chord` (...,), from `members`. Its
    results are attributes; `_flows()` gives shear flows for margins.
    """

    EA: Any
    x_na: Any
    z_na: Any
    EI: Any
    EI_chordwise: Any
    EI_product: Any
    GJ: Any
    _walls: Any

    def __init__(self, surface: _Surface, chord, members: list, *, n_points: int = 8, decisions=None, slopes=None):
        self.surface, self.chord, self.members = surface, chord, list(members)
        # Along the stations' line, per length: the leading edge's move aft and the chord's change (...,) each, the pitch
        # of the ribs [m] (None: none); None: straight, without ribs
        self.slopes = slopes
        self.pitch = None if slopes is None or len(slopes) < 3 else slopes[2]
        self.covers = [m for m in members if isinstance(m, _Cover)]  # Outermost first
        self.caps = [m for m in members if isinstance(m, _Cap)]
        self.webs = [m for m in members if isinstance(m, _Web)]
        self.edges_stock = [m for m in members if isinstance(m, _EdgeStock)]
        self.tubes = [m for m in members if isinstance(m, _Tube)]
        self.n_points = n_points
        # Each discrete choice made by the values (where the members lie along the chord, which covers a cap sits on),
        # in order; or, given, the choices to make again, in the same order (for the same members, of other values)
        self.decisions: list = []
        self._replay = None if decisions is None else iter(decisions)
        self._layout()
        self._geometry()
        self._bending()
        self._graph()
        self._torsion()
        self.x_shear_center = self._shear_center()

    def _decide(self, choose):
        """`choose()`, a discrete choice by the values, or the next of the choices given."""
        if self._replay is not None:
            return next(self._replay)
        choice = choose()
        self.decisions.append(choice)
        return choice

    ##### Where things are, decided with the values

    def _layout(self):
        """The breaks of each side (x/c, numbers or unknowns) in their order, and the pieces between them."""
        candidates = {"upper": [0.0, 1.0], "lower": [0.0, 1.0]}
        for c in self.covers:
            for side in _sides(c.side):
                candidates[side].extend(c.chord)
        for m in [*self.caps, *self.webs]:
            for side in _sides(getattr(m, "side", "both")):
                candidates[side].append(m.x_over_c)

        def decide():
            # Each side's breaks, in their order: groups of the candidates that are one, and the one taken of each (the
            # first, so 0 and 1 where they are in it); and their values
            out = []
            for side in ("upper", "lower"):
                v = [_value(x) for x in candidates[side]]
                groups: list[list[int]] = []
                for i in sorted(range(len(v)), key=lambda i: v[i]):
                    if groups and abs(v[i] - v[groups[-1][0]]) <= _TOUCH:
                        groups[-1].append(i)
                    else:
                        groups.append([i])
                out.append(tuple((min(g), v[min(g)]) for g in groups))
            return tuple(out)

        plan = self._decide(decide)
        self.breaks = {side: [candidates[side][i] for i, _ in groups] for side, groups in zip(("upper", "lower"), plan)}
        self.break_values = {side: [v for _, v in groups] for side, groups in zip(("upper", "lower"), plan)}
        # Pieces: (side, index of its first break); upper first
        self.pieces = [(side, i) for side in ("upper", "lower") for i in range(len(self.breaks[side]) - 1)]
        self.is_upper = onp.array([side == "upper" for side, _ in self.pieces])

        def covers_piece(c: _Cover, side: str, i: int) -> bool:
            if side not in _sides(c.side):
                return False
            a, b = self.break_values[side][i], self.break_values[side][i + 1]
            lo, hi = _value(c.chord[0]), _value(c.chord[1])
            return lo - _TOUCH <= a and b <= hi + _TOUCH

        mask = self._decide(lambda: tuple(tuple(covers_piece(c, s, i) for s, i in self.pieces) for c in self.covers))
        self.mask = onp.array(mask, dtype=float).reshape(len(self.covers), len(self.pieces))

    def _break_index(self, side: str, x) -> int:
        """The index of the break nearest x/c x on a side."""
        return self._decide(
            lambda: min(range(len(self.breaks[side])), key=lambda i: abs(self.break_values[side][i] - _value(x)))
        )

    ##### Geometry

    def _geometry(self):
        c = self.chord
        theta, weights, self.S = _quadrature(self.n_points)
        u = (1 - onp.cos(theta)) / 2
        a = np.stack([np.asarray(self.breaks[s][i]) + 0 * np.asarray(c) for s, i in self.pieces], axis=-1)
        b = np.stack([np.asarray(self.breaks[s][i + 1]) + 0 * np.asarray(c) for s, i in self.pieces], axis=-1)
        x = a[..., None] + (b - a)[..., None] * u  # (..., P, G)
        self._piece_ends = (a, b)
        z, dz, ddz = self.surface.at(x, self.is_upper)
        sign = onp.where(self.is_upper, 1.0, -1.0)[:, None]
        r = np.sqrt(1 + dz**2)
        self.x, self.sign = x, sign
        self.X0, self.Z0 = np.asarray(c)[..., None, None] * x, np.asarray(c)[..., None, None] * z
        self.nx, self.nz = sign * dz / r, -sign / r  # Inward unit normal
        self.tx, self.tz = 1 / r, dz / r  # Unit tangent, aft
        # A sheet's thickness in the stations' plane, of its own: 1 / cos of the angle between its normal and the plane,
        # where the surface runs aft (sweep) or in (taper) along the span (as the parts' offsets)
        self.cut = 1.0
        self.fiber_cut = 1.0  # 1 / cos of the angle of a sheet's fibers along the span to the stations' line
        if self.slopes is not None:
            d_le, d_chord = (np.asarray(v)[..., None, None] for v in self.slopes[:2])
            self.cut = np.sqrt(1 + (self.nx * (d_le + x * d_chord) + self.nz * z * d_chord) ** 2)
            self.fiber_cut = np.sqrt(1 + (d_le + x * d_chord) ** 2 + (z * d_chord) ** 2)
        # d(arc of the unit-chord side) / d(theta), times the quadrature's weights
        self.dL = (b - a)[..., None] * (onp.sin(theta) / 2 * weights) * r
        # Each cover's mid-line depth [m] (..., P), where it lies: what is outside it and half its own thickness
        self.depth = []
        outside = 0.0
        for k, cover in enumerate(self.covers):
            t = np.asarray(cover.thickness)[..., None]
            self.depth.append(outside + t / 2 * onp.ones(len(self.pieces)))
            outside = outside + self.mask[k] * t
        self.inside = outside  # The covers' inside, in depth (..., P)
        # The sides at their breaks, in one evaluation: the points (c x, c z) and the inward normals, (..., B), in the
        # order of `_at` (by (side, index)); at the nose, (0, 0) and along the chord
        at = [(s, i) for s in ("upper", "lower") for i in range(1, len(self.breaks[s]))]
        xb = np.stack([np.asarray(self.breaks[s][i]) + 0 * np.asarray(c) for s, i in at], axis=-1)
        zb, dzb, _ = self.surface.at(xb[..., None], onp.array([s == "upper" for s, _ in at]))
        zb, dzb = zb[..., 0], dzb[..., 0]
        sign = onp.array([1.0 if s == "upper" else -1.0 for s, _ in at])
        rb = np.sqrt(1 + dzb**2)
        zero = 0 * xb[..., :2]
        cc = np.asarray(c)[..., None]
        self._at = {key: j for j, key in enumerate([("upper", 0), ("lower", 0), *at])}
        self._breaks_at = dict(
            X=np.concatenate([zero, cc * xb], axis=-1), Z=np.concatenate([zero, cc * zb], axis=-1),
            nx=np.concatenate([zero + 1, sign * dzb / rb], axis=-1), nz=np.concatenate([zero, -sign / rb], axis=-1),
            slope=dzb, phi=np.concatenate([zero + onp.array([onp.pi / 2, -onp.pi / 2]), np.arctan(dzb)], axis=-1),
        )  # fmt: skip
        # The turn of the tangent over each point's arc, curvature times arc (..., P, G), so that an offset's arc is
        # c dL + sign d turn. Its sum over a piece is exactly the turn between the piece's ends (vertical at the nose):
        # what the points miss, where a nose sharper than their spacing turns, is added to its first point
        phi = self._breaks_at["phi"]
        turn = np.stack([phi[..., self._at[s, i + 1]] - phi[..., self._at[s, i]] for s, i in self.pieces], axis=-1)
        self.turn = ddz / r**2 * self.dL
        self.turn = self.turn + (turn - np.sum(self.turn, axis=-1))[..., None] * onp.eye(self.n_points)[0]
        self.piece_turn = turn

    def _at_depth(self, depth, thickness):
        """
        Points (X, Z) of a layer's mid-line `depth` (..., P) inside the surface, and its arc weights ds [m] (..., P, G):
        of a layer `thickness` (..., P) thick, the mean over its thickness of its lines' arcs, c dL + sign u turn at
        depth u, each no less than 0. So round a nose sharper than its depth, where its inset would cross itself, the
        layer is cut there, as the parts' faces are (its lines end where the normals meet), smoothly in the thickness.
        """
        d, t = depth[..., None], np.fmax(np.asarray(thickness)[..., None], 1e-12)
        arc, bend = self.dL * np.asarray(self.chord)[..., None, None], self.sign * self.turn
        most = arc / np.fmax(-bend, 1e-6)  # The depth where the normals meet (where the inset bends outward: none)

        def inset(u):  # The integral of the arc from the surface to depth u
            m = np.fmin(u, most)
            return arc * m + bend * m**2 / 2

        ds = (inset(d + t / 2) - inset(d - t / 2)) / t
        return self.X0 + d * self.nx, self.Z0 + d * self.nz, ds

    def _point(self, side: str, x, depth):
        """
        The surface at x/c x on a side, moved in by `depth` [m] along its normal: X, Z, and the slope of the unit-chord
        side (None at the nose, where the normal is along the chord).
        """
        c = np.asarray(self.chord)
        i = self._break_index(side, x)
        if self._decide(lambda: abs(self.break_values[side][i] - _value(x)) <= _TOUCH):
            b, j = self._breaks_at, self._at[side, i]
            slope = None if i == 0 else b["slope"][..., j - 2]
            return b["X"][..., j] + depth * b["nx"][..., j], b["Z"][..., j] + depth * b["nz"][..., j], slope
        z, dz, _ = self.surface.at((np.asarray(x) + 0 * c)[..., None, None], onp.array([side == "upper"]))
        z, dz = z[..., 0, 0], dz[..., 0, 0]
        s = 1.0 if side == "upper" else -1.0
        r = np.sqrt(1 + dz**2)
        return c * np.asarray(x) + depth * s * dz / r, c * z - depth * s / r, dz

    def _inside_at(self, side: str, x, half_width=0.0):
        """
        The depth of the covers' inside at x/c x on a side [m]: across a half-width (as a cap's, a fraction of the chord),
        the deepest of the stacks at its middle and edges, as a cap sits on the innermost cover's inside across its
        width (chosen with numbers).
        """
        def choose():
            v, h = _value(x), _value(half_width)
            best, found = -1.0, ()
            for u in (v - h, v, v + h):
                present = tuple(
                    k for k, c in enumerate(self.covers)
                    if side in _sides(c.side) and _value(c.chord[0]) - _TOUCH <= u <= _value(c.chord[1]) + _TOUCH
                )  # fmt: skip
                value = sum(_value(self.covers[k].thickness) for k in present)
                if value > best:
                    best, found = value, present
            return found

        return sum((np.asarray(self.covers[k].thickness) for k in self._decide(choose)), 0.0)

    ##### Bending, mass

    def _bending(self):
        sums = dict(EA=0.0, EQx=0.0, EQz=0.0, EIxx=0.0, EIzz=0.0, EIxz=0.0, m=0.0, mx=0.0, mz=0.0)
        self.masses: dict = {}  # Mass per length of each member, by name
        self.mass_x: dict = {}  # Its moment about the leading edge, along the chord
        self.mass_z: dict = {}  # And about the chord line
        stiff: list = []  # The members that carry load

        def add(E, rho, A, X, Z, Izz=0.0, Ixx=0.0, axes=None, name="", cut=1.0, lean=1.0):
            # A member that crosses the stations' planes at an angle, 1 / cos = `cut`, counts its area in them for its
            # mass (times `lean`), and cos^4 of it for its stiffness along the stations' line: its fibers' strain is
            # cos^2 of the line's, and their force along it cos^2 of theirs
            s = (lambda v: np.sum(v, axis=axes)) if axes else (lambda v: v)
            AX, AZ = A * X, A * Z
            rho = rho * lean
            mass = s(rho * A)
            sums["m"] = sums["m"] + mass
            self.masses[name] = self.masses.get(name, 0.0) + mass
            self.mass_x[name] = self.mass_x.get(name, 0.0) + s(rho * AX)
            self.mass_z[name] = self.mass_z.get(name, 0.0) + s(rho * AZ)
            sums["mx"] = sums["mx"] + s(rho * AX)
            sums["mz"] = sums["mz"] + s(rho * AZ)
            if E is None:
                return None
            stiff.append(name)
            E = E / cut**4
            terms = dict(EA=E * A, EQx=E * AX, EQz=E * AZ, EIxx=E * (AX * X + Ixx), EIzz=E * (AZ * Z + Izz), EIxz=E * AX * Z)
            for key, value in terms.items():
                sums[key] = sums[key] + s(value)
            return E

        self._layers = []  # Each cover: X, Z, ds, t (..., P, G), E, G
        self._E_stress = []  # Each cover's modulus for its stress along its fibers (..., P, G), per strain along the line
        for k, cover in enumerate(self.covers):
            X, Z, ds = self._at_depth(self.depth[k], np.asarray(cover.thickness)[..., None] + 0 * self.depth[k])
            t = np.asarray(cover.thickness)[..., None, None] * self.mask[k][:, None]
            E, G = _rotated(cover.material, cover.grain_deg) if cover.material is not None else (None, None)
            add(E, np.asarray(cover.density)[..., None, None], t * ds * self.cut, X, Z, axes=(-2, -1), name=cover.name,
                cut=self.fiber_cut)  # fmt: skip
            self._layers.append((X, Z, ds, t, E, G))
            self._E_stress.append(None if E is None else E / self.fiber_cut**2)
        self._caps: dict[Any, dict[str, Any]] = {}  # (cap, side): X, Z, area, E, inner face's height, node
        for cap in self.caps:
            for side in _sides(cap.side):
                s = 1.0 if side == "upper" else -1.0
                d = self._inside_at(side, cap.x_over_c, np.asarray(cap.width) / 2 / np.asarray(self.chord))
                h = np.asarray(cap.height)
                X, Z, slope = self._point(side, cap.x_over_c, d + h / 2)
                X = X + cap.offset
                cos2 = 1 / (1 + slope**2)
                sin2 = 1 - cos2
                w = np.asarray(cap.width)
                A = h * w if cap.area is None else np.asarray(cap.area)
                own = A * h**2 / 12 if cap.own_inertia is None else np.asarray(cap.own_inertia)
                own_chordwise = A * w**2 / 12
                E = None if cap.material is None else cap.material.elastic_modulus
                E_line = add(E, cap.density, A, X, Z, own * cos2 + own_chordwise * sin2, own_chordwise * cos2 + own * sin2,
                             name=cap.name, cut=cap.cut, lean=cap.lean)  # fmt: skip
                c = np.sqrt(cos2)
                self._caps[id(cap), side] = dict(
                    X=X, Z=Z, A=A, E=E_line, E_stress=None if E is None else E / cap.cut**2, inner=Z - s * h / 2 * c,
                    h=h, w=w, own=own, t=(c, slope * c), n=(s * slope * c, -s * c),
                )  # fmt: skip
        self._web_of_cap: dict = {}  # (cap, side): the web that ends at it, of `_webs`
        self._webs: list[dict[str, Any]] = []
        for web in self.webs:
            ends: list[Any] = []
            for side in ("upper", "lower"):
                key = next((key for key in self._caps if key[1] == side and self._same_x(key[0], web)), None)
                if key is not None:
                    ends.append(self._caps[key]["inner"])
                    if web.material is not None:
                        self._web_of_cap[key] = len(self._webs)
                else:
                    ends.append(self._point(side, web.x_over_c, self._inside_at(side, web.x_over_c))[1])
            top, bottom = ends
            E, G = (None, None) if web.material is None else _rotated(web.material, web.grain_deg)
            t = np.asarray(web.thickness)
            h = top - bottom
            Xw = np.asarray(self.chord) * np.asarray(web.x_over_c)
            A = t * h
            E_line = add(E, web.density, A, Xw, (top + bottom) / 2, t * h**3 / 12, A * t**2 / 12, name=web.name, cut=web.cut, lean=web.lean)
            if web.material is None:  # Its mass only: no path for shear
                continue
            self._webs.append(dict(web=web, X=Xw, top=top, bottom=bottom, h=h, t=t, E=E_line, E_stress=E / web.cut**2, G=G))
        self._stock: list[dict[str, Any]] = []
        for item in self.edges_stock:
            leading = item.where == "leading"
            w, t = np.asarray(item.width), np.asarray(item.thickness)
            X, Z, room, depth = self._edge_stock_center(leading, w, t)
            A = w * t
            E = None if item.material is None else item.material.elastic_modulus
            E_line = add(E, item.density, A, X, Z, A * t**2 / 12, A * w**2 / 12, name=item.name, cut=item.cut, lean=item.lean)
            self._stock.append(dict(item=item, X=X, Z=Z, A=A, w=w, t=t, E=E_line, E_stress=None if E is None else E / item.cut**2, room=room, depth=depth))
        self._tubes: list[dict[str, Any]] = []
        for tube in self.tubes:
            zu = self._point("upper", tube.x_over_c, self._inside_at("upper", tube.x_over_c))[1]
            zl = self._point("lower", tube.x_over_c, self._inside_at("lower", tube.x_over_c))[1]
            D, d = np.asarray(tube.diameter), np.asarray(tube.inner_diameter)
            A = onp.pi / 4 * (D**2 - d**2) * tube.cut
            I = onp.pi / 64 * (D**4 - d**4) * tube.cut
            X = np.asarray(self.chord) * np.asarray(tube.x_over_c)
            E = None if tube.material is None else tube.material.elastic_modulus
            add(E, tube.density, A, X, (zu + zl) / 2, I, I, name=tube.name, cut=tube.cut, lean=tube.lean)
            if tube.material is not None:
                self._tubes.append(dict(tube=tube, G=tube.material.shear_modulus, J=onp.pi / 32 * (D**4 - d**4), room=zu - zl - D,
                                        X=X, Z=(zu + zl) / 2, E_stress=E / tube.cut**2))  # fmt: skip
        self.x_cg, self.z_cg = sums["mx"] / sums["m"], sums["mz"] / sums["m"]
        if not stiff:  # No member that carries load (film only): its mass
            zero = 0 * sums["m"]
            sums.update(EA=zero + 1, EQx=self.x_cg, EQz=self.z_cg, EIxx=self.x_cg**2, EIzz=self.z_cg**2, EIxz=self.x_cg * self.z_cg)
        self.stiff = bool(stiff)
        self.EA = sums["EA"] if stiff else 0 * sums["m"]
        EA = sums["EA"]
        self.x_na, self.z_na = sums["EQx"] / EA, sums["EQz"] / EA
        self.EI = sums["EIzz"] - sums["EQz"] ** 2 / EA
        self.EI_chordwise = sums["EIxx"] - sums["EQx"] ** 2 / EA
        self.EI_product = sums["EIxz"] - sums["EQx"] * sums["EQz"] / EA
        self.mass_per_length = sums["m"]

    def _edge_stock_center(self, leading: bool, w, t, steps: int = 5):
        """
        The center (X, Z) [m] of edge stock `w` wide and `t` thick, as far forward (aft) as it fits between the covers'
        insides, centered between them at its center, as the parts: its face where the gap there, less what its center's
        middle lies off the face's (to the side held), is t. By Newton's method from the gap's own form at the edge (in
        sqrt(x/c) at the nose, where it is linear). Of leading-edge stock also its room where it comes nearest to
        fitting (the gap less what it needs there; negative where it has none) and the airfoil's depth there; else None.
        """
        c = np.asarray(self.chord)
        end = 0.0 if leading else 1.0
        du, dl = self._inside_at("upper", end), self._inside_at("lower", end)
        toward = 1.0 if leading else -1.0  # From its face to its center, along the chord

        def insides(x):  # The covers' insides at x/c x of the surface: their mean X, the gap, the middle, d(gap)/dx
            (zu, dzu, _), (zl, dzl, _) = (self.surface.at(x[..., None, None], onp.array([s])) for s in (True, False))
            zu, dzu, zl, dzl = (v[..., 0, 0] for v in (zu, dzu, zl, dzl))
            ru, rl = np.sqrt(1 + dzu**2), np.sqrt(1 + dzl**2)
            top, bottom = c * zu - du / ru, c * zl + dl / rl
            return c * x + (du * dzu / ru - dl * dzl / rl) / 2, top - bottom, (top + bottom) / 2, c * (dzu - dzl)

        held: list = []

        def misfit(x):
            X, gap, middle, slope = insides(x)
            shift = insides(x + toward * w / (2 * c))[2] - middle  # Of its center's middle from its face's
            if not held:  # Which side binds, decided at the start
                held.append(self._decide(lambda: 1 if _value(shift) >= 0 else -1))
            side = held[0]
            return gap - 2 * side * shift - t, slope, X

        room = depth = None
        if leading:  # x = s^2, the gap about c (w_upper - w_lower) s there
            P = self.surface.P
            # Where it comes nearest to fitting (its misfit largest), by Newton's method up the misfit (its slopes by
            # differences) from the largest of samples of the values (a start): the stock lies no farther aft, so that
            # where it has no room, it lies there, as where it just fits, and its misfit there says by how much (its
            # margin). (The thickest point of the airfoil is not it: at a thin tip with thick covers, far from it)
            s0 = (t + du + dl) / (c * (P["upper"][..., 0, 0] - P["lower"][..., 0, 0]))
            misfit(np.fmin(s0, 0.9) ** 2)  # (Its side held, where the search starts)
            samples = onp.linspace(0.02, 0.8, 40)
            with onp.errstate(all="ignore"):
                found = onp.stack(onp.broadcast_arrays(*[_values(misfit(v + 0 * c)[0]) for v in samples]), axis=-1)
            widest = _trailing(samples[onp.argmax(onp.where(onp.isfinite(found), found, -onp.inf), axis=-1)], onp.ndim(c)) + 0 * c
            h = 1e-4
            for _ in range(3):
                g0, g1, g2 = (misfit(widest + v)[0] for v in (-h, 0.0, h))
                slope, bend = (g2 - g0) / (2 * h), (g2 - 2 * g1 + g0) / h**2
                widest = np.fmin(np.fmax(widest + slope / np.sqrt(bend**2 + (slope / 0.1) ** 2 + 1e-24), 0.01), 0.9)
            s_most = np.sqrt(widest)
            s = np.fmin(s0, s_most)
            for _ in range(steps):
                g, slope, X = misfit(s**2)
                step = 2 * s * slope
                s = np.fmin(np.fmax(s - g * step / (step**2 + 1e-24), 1e-3 * s_most), s_most)  # (From the nose: the gap grows)
            x = s**2
            room = misfit(widest)[0]
            (zu, _, _), (zl, _, _) = (self.surface.at(widest[..., None, None], onp.array([s])) for s in (True, False))
            depth = c * (zu - zl)[..., 0, 0]  # The airfoil's there
        else:  # x = 1 - u^2 (no NaN past the edge), at most half the chord forward
            one = 1.0 + 0 * c
            g1, s1, _ = misfit(one)
            fits = onp.reshape(onp.array(self._decide(lambda: tuple((onp.ravel(_values(g1) >= 0)).tolist())), dtype=bool), onp.shape(_values(g1)))
            # The start: of the values (a number, which the converged place does not depend on), where the misfit
            # first reaches 0 from the edge, between samples u = 0 to sqrt(1/2), linearly
            samples = onp.linspace(0, onp.sqrt(0.5), 17)
            found = onp.stack(onp.broadcast_arrays(*[_values(misfit(1 - v**2 + 0 * c)[0]) for v in samples]), axis=-1)
            first = onp.argmax(found >= 0, axis=-1)
            k = onp.clip(first, 1, len(samples) - 1)
            below, above = onp.take_along_axis(found, (k - 1)[..., None], -1)[..., 0], onp.take_along_axis(found, k[..., None], -1)[..., 0]
            start = samples[k - 1] + (samples[k] - samples[k - 1]) * onp.clip(below / onp.where(below == above, -1.0, below - above), 0, 1)
            u = onp.where(fits | ~(found >= 0).any(axis=-1), onp.where(fits, 1.0, samples[-1]), start)
            for _ in range(steps):
                g, slope, X = misfit(1 - u**2)
                u = np.fmin(np.abs(u + g / (2 * u * slope)), onp.sqrt(0.5))  # x = 1 - u^2 is even in u
            x = np.where(fits, one, 1 - u**2)
        X = insides(x)[0] + toward * w / 2
        return X, insides(x + toward * w / (2 * c))[2], room, depth

    def _same_x(self, cap_id: int, web: _Web) -> bool:
        cap = next(c for c in self.caps if id(c) == cap_id)
        return self._decide(lambda: cap.x_over_c is web.x_over_c or abs(_value(cap.x_over_c) - _value(web.x_over_c)) <= _TOUCH)

    ##### The graph of the walls that carry shear

    def _graph(self):
        """Nodes, edges (wall pieces that carry shear, then webs), the particular solution's matrix and the loops."""
        self.wall_pieces = [
            p for p in range(len(self.pieces))
            if any(self.mask[k, p] and c.material is not None for k, c in enumerate(self.covers))
        ]  # fmt: skip
        nodes: dict = {}
        closed_tail = self._closed_tail()

        def node(side: str, i: int):
            last = len(self.breaks[side]) - 1
            key = ("nose",) if i == 0 else ("tail",) if i == last and closed_tail else (side, i)
            return nodes.setdefault(key, len(nodes))

        self.edge_nodes = []
        for p in self.wall_pieces:
            side, i = self.pieces[p]
            self.edge_nodes.append((node(side, i), node(side, i + 1)))
        self.web_nodes = []
        for w in self._webs:
            iu, il = (self._break_index(s, w["web"].x_over_c) for s in ("upper", "lower"))
            self.web_nodes.append((node("upper", iu), node("lower", il)))
        self.nodes = nodes
        pairs = self.edge_nodes + self.web_nodes
        n_nodes, n_edges = len(nodes), len(pairs)
        B = onp.zeros((n_nodes, n_edges))  # Incidence: +1 where an edge ends, -1 where it starts
        for e, (s, t) in enumerate(pairs):
            B[t, e] += 1
            B[s, e] -= 1
        # A spanning forest (breadth first from each component's first node)
        parent: dict[int, tuple[int, int] | None] = {}
        tree, roots = [], []
        self._order: list[tuple[int, int, int]] = []  # Each node but the roots, after its parent: (node, parent, edge)
        adjacency: dict[int, list] = {k: [] for k in range(n_nodes)}
        for e, (s, t) in enumerate(pairs):
            adjacency[s].append((e, t))
            adjacency[t].append((e, s))
        for start in range(n_nodes):
            if start in parent:
                continue
            parent[start] = None
            roots.append(start)
            queue = [start]
            for k in queue:
                for e, other in adjacency[k]:
                    if other not in parent:
                        parent[other] = (k, e)
                        self._order.append((other, k, e))
                        tree.append(e)
                        queue.append(other)
        self.roots = roots
        self._rows = [k for k in range(n_nodes) if k not in roots]
        T = onp.zeros((n_edges, n_nodes))  # Start flows of the tree's edges from the nodes' injections (roots' left out)
        if tree:
            T[onp.ix_(tree, self._rows)] = onp.linalg.inv(B[onp.ix_(self._rows, tree)])
        self.T = onp.round(T)
        loops = [e for e in range(n_edges) if e not in tree]
        C = onp.zeros((n_edges, len(loops)))
        for j, e in enumerate(loops):
            C[e, j] = 1
            C[:, j] -= self.T @ B[:, e]
        self.C = onp.round(C)

    def _closed_tail(self) -> bool:
        """Whether walls that carry shear reach the trailing edge on both sides, which they close there."""
        ends = []
        for side in ("upper", "lower"):
            p = next(k for k, (s, i) in enumerate(self.pieces) if s == side and i == len(self.breaks[side]) - 2)
            ends.append(any(self.mask[k, p] and c.material is not None for k, c in enumerate(self.covers)))
        return all(ends)

    def _node_of(self, side: str, x):
        i = self._break_index(side, x)
        last = len(self.breaks[side]) - 1
        key = ("nose",) if i == 0 else ("tail",) if i == last and ("tail",) in self.nodes else (side, i)
        return self.nodes.get(key)

    def _stock_node(self, item: _EdgeStock):
        """
        The node of the walls that edge stock lies on: the nose; at the trailing edge, where both sides' walls meet, or
        else the end of the one side's wall that reaches it (an open wall); None where no wall reaches it.
        """
        if item.where == "leading":
            return self.nodes.get(("nose",))
        if ("tail",) in self.nodes:
            return self.nodes[("tail",)]
        ends = [self.nodes.get((side, len(self.breaks[side]) - 1)) for side in ("upper", "lower")]
        return next((k for k in ends if k is not None), None)

    def _walls_and_webs(self):
        """
        Of each edge, in the order of `edge_nodes + web_nodes`: its flexibility F = int ds / (G t) (..., E); of the wall
        pieces, the mid-line of the stack that carries shear (G t weighted): X, Z, ds (..., Ew, G), G t (..., Ew), and
        its end points; of the webs, their top and bottom; and each node's place (where its first edge ends).
        """
        p = self.wall_pieces
        walls: dict[str, Any] = {}
        F_parts = []
        if p:
            Gt: Any = 0.0
            weighted: Any = 0.0
            arcs: Any = 0.0
            for k, (X, Z, ds, t, E, G) in enumerate(self._layers):
                if G is not None:
                    Gt = Gt + G * t[..., p, 0]
                    weighted = weighted + G * t[..., p, 0] * self.depth[k][..., p]
                    arcs = arcs + G * t[..., p, :] * ds[..., p, :]
            depth = weighted / Gt
            d = depth[..., None]
            walls["ds"] = arcs / Gt[..., None]  # Its layers' arcs, G t weighted (each cut where its inset crosses itself)
            walls["depth"] = depth
            walls["X"] = self.X0[..., p, :] + d * self.nx[..., p, :]
            walls["Z"] = self.Z0[..., p, :] + d * self.nz[..., p, :]
            walls["Gt"] = Gt
            # A cap bonded to a wall shares its shear over its half-width beside each of its ends: less flexibility
            # there, for the flow at that end
            shared, shared_at_end = 0.0, 0.0
            for j, q in enumerate(p):
                side, i = self.pieces[q]
                for cap in self.caps:
                    k = self._break_index(side, cap.x_over_c)
                    if (id(cap), side) in self._caps and k in (i, i + 1) and cap.material is not None:
                        Gc = cap.material.shear_modulus * self._caps[id(cap), side]["h"]
                        share = np.asarray(cap.width) / 2 * (1 / Gt[..., j] - 1 / (Gt[..., j] + Gc))
                        one = onp.eye(len(p))[j]
                        shared = shared + share[..., None] * one
                        if k == i + 1:
                            shared_at_end = shared_at_end + share[..., None] * one
            walls["shared_at_end"] = shared_at_end
            F_parts.append(np.sum(walls["ds"], axis=-1) / Gt - shared)
            # The ends of each wall's mid-line
            b = self._breaks_at
            ends = []
            for k in (0, 1):
                j = [self._at[self.pieces[q][0], self.pieces[q][1] + k] for q in p]
                ends.append((b["X"][..., j] + depth * b["nx"][..., j], b["Z"][..., j] + depth * b["nz"][..., j]))
            walls["ends"] = [((ends[0][0][..., j], ends[0][1][..., j]), (ends[1][0][..., j], ends[1][1][..., j])) for j in range(len(p))]
        if self._webs:
            F_parts.append(np.stack([w["h"] / (w["G"] * w["t"]) for w in self._webs], axis=-1))
        walls["F"] = np.concatenate(F_parts, axis=-1) if len(F_parts) > 1 else F_parts[0]
        # Each node's place: the end of its first wall; else, of a web's end, the cap's center there or the web's end
        place: dict[int, tuple] = {}
        for (a, b), (start, end) in zip(self.edge_nodes, walls.get("ends", [])):
            place.setdefault(a, start)
            place.setdefault(b, end)
        for w, (a, b) in zip(self._webs, self.web_nodes):
            for k, side, end in ((a, "upper", w["top"]), (b, "lower", w["bottom"])):
                cap = self._cap_at(side, w["web"].x_over_c)
                place.setdefault(k, (cap["X"], cap["Z"]) if cap is not None else (w["X"], end))
        walls["place"] = place
        return walls

    def _cap_at(self, side: str, x):
        """The placed cap (of `_caps`) at x/c x on a side, or None."""
        keys = list(self._caps)
        found = self._decide(
            lambda: next(
                (j for j, (i, s) in enumerate(keys) if s == side and abs(_value(self._cap_of[i].x_over_c) - _value(x)) <= _TOUCH),
                None,
            )
        )
        return None if found is None else self._caps[keys[found]]

    def _torsion(self):
        """GJ: of the closed cells by Bredt's theory, plus the walls' own G b t^3 / 3, plus tubes' G J."""
        self._cap_of = {id(c): c for c in self.caps}
        self._walls = None
        GJ = 0.0
        self._twist_flows = None  # The start flow of each edge per unit twist rate [N/m per rad/m]
        if self.wall_pieces or self._webs:
            self._walls = self._walls_and_webs()
            self._Omega, self._rise = self._paths(None)
            if self.C.shape[1]:
                OC = self._Omega @ self.C  # Twice each loop's area (..., L)
                loops = _solve_spd(self._loop_matrix(self._walls["F"]), OC)
                GJ = np.sum(OC * loops, axis=-1)
                self._twist_flows = loops @ self.C.T
        for X, Z, ds, t, E, G in self._layers:
            if G is not None:
                GJ = GJ + G * np.sum(t**3 * ds, axis=(-2, -1)) / 3
        for w in self._webs:
            GJ = GJ + w["G"] * w["h"] * w["t"] ** 3 / 3
        for (i, side), cap in self._caps.items():  # A cap's own (a stack of strips, thick against the walls)
            member = self._cap_of[i]
            if member.material is not None:
                J = _rectangle_torsion(cap["w"], cap["h"]) if member.own_torsion is None else np.asarray(member.own_torsion)
                GJ = GJ + member.material.shear_modulus * J
        for tube in self._tubes:
            GJ = GJ + tube["G"] * tube["J"]
        self.GJ = GJ
        # The closed flows per unit torque about the shear center, nose up [N/m per N m], for the margins: those per unit
        # twist rate turn as r x t does (x aft, z up: a force up aft of a point turns the nose down), so negated
        self._torque_flows = None if self._twist_flows is None else -self._twist_flows / np.asarray(GJ)[..., None]

    def _loop_matrix(self, F):
        L = self.C.shape[1]
        W = onp.einsum("el,em->elm", self.C, self.C).reshape(len(self.C), L * L)
        return np.reshape(F @ W, (*np.shape(F)[:-1], L, L))

    def _paths(self, running):
        """
        Per edge, along its whole path (from its start node's place to its end node's, through rigid connectors to the
        ends of its wall or web): the integrals of r x t ds about the neutral axis (twice its swept area) and of dz, per
        unit of its start flow (with `running` None); or those of the running flows `running` along the walls, and within
        the webs (their integrals over each web, and their totals). So the flows' vertical resultant is exactly the
        shear where all members that bend are in the graph.
        """
        walls, place = self._walls, self._walls["place"]
        xr, zr = self.x_na, self.z_na

        def cross(A, Bp):
            return 0.0 if A is Bp else (A[0] - xr) * (Bp[1] - zr) - (A[1] - zr) * (Bp[0] - xr)

        def up(A, Bp):  # The rise from A to B
            return 0.0 if A is Bp else Bp[1] - A[1]

        stack = lambda v: np.stack([x + 0 * self.EA for x in v], axis=-1) if v else None
        p = self.wall_pieces
        if running is None:
            omega, rise, self._after = [], [], []
            if p:
                ds = walls["ds"]
                tx, tz = self.tx[..., p, :], self.tz[..., p, :]
                self._along = ((walls["X"] - xr[..., None, None]) * tz - (walls["Z"] - zr[..., None, None]) * tx) * ds
                self._rising = tz * ds
                # Twice the area swept by each wall's mid-line, and its rise, exactly also round a nose sharper than the
                # points' spacing: from the surface's own (smooth) integrals, its arc, its ends and its turn (the offset's
                # r x dr = (r0 + d n) x (1 + sign d k) dr0, integrated by parts)
                b, d = self._breaks_at, walls["depth"]
                i0 = [self._at[self.pieces[q]] for q in p]
                i1 = [self._at[self.pieces[q][0], self.pieces[q][1] + 1] for q in p]
                moment = lambda j: (b["X"][..., j] - xr[..., None]) * b["nz"][..., j] - (b["Z"][..., j] - zr[..., None]) * b["nx"][..., j]
                dL = np.asarray(self.chord)[..., None, None] * self.dL[..., p, :]
                o = np.sum(((self.X0[..., p, :] - xr[..., None, None]) * tz - (self.Z0[..., p, :] - zr[..., None, None]) * tx) * dL, axis=-1)
                o = o + 2 * self.sign[p, 0] * d * np.sum(dL, axis=-1) + d * (moment(i1) - moment(i0)) + d**2 * self.piece_turn[..., p]
                r = b["Z"][..., i1] + d * b["nz"][..., i1] - b["Z"][..., i0] - d * b["nz"][..., i0]
                for j, ((a, b), (start, end)) in enumerate(zip(self.edge_nodes, walls["ends"])):
                    self._after.append((cross(end, place[b]), up(end, place[b])))
                    omega.append(o[..., j] + cross(place[a], start) + self._after[-1][0])
                    rise.append(r[..., j] + up(place[a], start) + self._after[-1][1])
            for w, (a, b) in zip(self._webs, self.web_nodes):
                top, bottom = (w["X"], w["top"]), (w["X"], w["bottom"])
                self._after.append((cross(bottom, place[b]), up(bottom, place[b])))
                omega.append(cross(place[a], top) + cross(top, bottom) + self._after[-1][0])
                rise.append(up(place[a], place[b]))
            return stack(omega), stack(rise)
        psi, phi = [], []
        if p:
            ps = np.sum(running["walls"] * self._along, axis=-1)
            ph = np.sum(running["walls"] * self._rising, axis=-1)
            for j in range(len(p)):
                total, (o, r) = running["wall_totals"][..., j], self._after[j]
                psi.append(ps[..., j] + total * o)
                phi.append(ph[..., j] + total * r)
        for k, w in enumerate(self._webs):
            integral, total = running["web_integrals"][k], running["web_totals"][k]
            o, r = self._after[len(p) + k]
            psi.append(-(w["X"] - xr) * integral + total * o)
            phi.append(-integral + total * r)
        return stack(psi), stack(phi)

    def _flows(self, shear=1.0, twist_rate=0.0):
        """
        The shear flows [N/m] of a vertical shear `shear` [N] (through the shear center if `twist_rate` is 0) and a twist
        rate [rad/m]: their start values per edge "q" (..., E), the running flows along the walls "walls" (..., Ew, G),
        at each web's mid-height, and their torque about the neutral axis and vertical resultant.
        """
        walls = self._walls
        det = self.EI * self.EI_chordwise - self.EI_product**2
        kz = self.EI_chordwise * shear / det
        kx = -self.EI_product * shear / det
        xr, zr = self.x_na, self.z_na

        def rate(E, A, X, Z):  # Of the axial load of a member, along the span
            return E * A * (kz * (Z - zr) + kx * (X - xr))

        p = self.wall_pieces
        n_nodes = len(self.nodes)
        injections: list = [0.0] * n_nodes
        running: dict[str, Any] = dict(walls=None)
        deltas, H = [], []
        if p:
            g = 0.0
            for X, Z, ds, t, E, G in self._layers:
                if E is not None:
                    g = g + E * t[..., p, :] * ds[..., p, :] * (
                        kz[..., None, None] * (Z[..., p, :] - zr[..., None, None])
                        + kx[..., None, None] * (X[..., p, :] - xr[..., None, None])
                    )
            _, weights, S = _quadrature(self.n_points)
            running["integrand"] = -(g / weights)  # Of the running flows, in theta at the Gauss points
            running["walls"] = running["integrand"] @ S.T  # (..., Ew, G)
            running["wall_totals"] = -np.sum(g, axis=-1)
            deltas.append(running["wall_totals"])
            H.append(
                np.sum(running["walls"] * walls["ds"], axis=-1) / walls["Gt"] - walls["shared_at_end"] * running["wall_totals"]
            )
        running["web_integrals"], running["web_totals"], running["mid_web"] = [], [], []
        for w in self._webs:
            h, a, bx, Et = w["h"], w["top"] - zr, w["X"] - xr, w["E"] * w["t"]
            integral = -Et * (kz * (a * h**2 / 2 - h**3 / 6) + kx * bx * h**2 / 2)
            for s, key in ((h, "web_totals"), (h / 2, "mid_web")):  # The running flow at its bottom, and mid-height
                running[key].append(-Et * (kz * (a * s - s**2 / 2) + kx * bx * s))
            running["web_integrals"].append(integral)
        if self._webs:
            deltas.append(np.stack(running["web_totals"], axis=-1))
            H.append(np.stack([i / (w["G"] * w["t"]) for i, w in zip(running["web_integrals"], self._webs)], axis=-1))
        delta = np.concatenate(deltas, axis=-1) if len(deltas) > 1 else deltas[0]
        H = np.concatenate(H, axis=-1) if len(H) > 1 else H[0]
        # Booms at the nodes, each through a rigid connector from the node's place to its own: caps, and edge stock at
        # the nose or at a closed tail
        place = walls["place"]
        torque, rise = 0.0, 0.0
        booms = [(self._node_of(side, self._cap_of[i].x_over_c), v) for (i, side), v in self._caps.items()]
        booms += [(self._stock_node(s["item"]), s) for s in self._stock]
        for k, member in booms:
            if k is None or member["E"] is None:
                continue
            beta = rate(member["E"], member["A"], member["X"], member["Z"])
            injections[k] = injections[k] + beta
            P = place[k]
            torque = torque + beta * ((P[0] - xr) * (member["Z"] - zr) - (P[1] - zr) * (member["X"] - xr))
            rise = rise + beta * (member["Z"] - P[1])
        for e, (_, t_node) in enumerate(self.edge_nodes + self.web_nodes):
            injections[t_node] = injections[t_node] - delta[..., e]
        if self._rows:
            b = np.stack([injections[k] + 0 * self.EA for k in self._rows], axis=-1)
            q = b @ self.T[:, self._rows].T
        else:
            q = 0 * delta
        if self.C.shape[1]:
            F = walls["F"]
            rhs = (self._Omega @ self.C) * twist_rate - (F * q + H) @ self.C
            q = q + _solve_spd(self._loop_matrix(F), rhs) @ self.C.T
        psi, phi = self._paths(running)
        torque = torque + np.sum(q * self._Omega + psi, axis=-1)
        rise = rise + np.sum(q * self._rise + phi, axis=-1)
        return dict(q=q, running=running, torque=torque, rise=rise)

    def _without_path(self) -> list[str]:
        """The members that carry load along the span, but have no wall or web that carries their shear (by name)."""
        names = []
        for (i, side), cap in self._caps.items():
            if cap["E"] is not None and (self._walls is None or self._node_of(side, self._cap_of[i].x_over_c) is None):
                names.append(self._cap_of[i].name + ("" if self._cap_of[i].side != "both" else f" ({side})"))
        for stock in self._stock:
            if stock["E"] is not None and (self._walls is None or self._stock_node(stock["item"]) is None):
                names.append(stock["item"].name)
        return names

    def _hung(self):
        """
        The members with stiffness that hang on an open wall: their node at no web's end and on no closed loop of the
        walls but films (which, soft, count as open here), so that the rest of the section takes up their force only
        over a length along the span (shear lag). By name, with the section's EI (free to bend fore and aft) without
        them, and their largest force per unit bending moment over the largest cap's; None without such members.
        """
        if self._walls is None:
            return None
        film = [all(c.film for k, c in enumerate(self.covers) if self.mask[k, p] and c.material is not None) for p in self.wall_pieces]
        pairs = [pair for pair, f in zip(self.edge_nodes, film) if not f] + list(self.web_nodes)

        def joined(a, b, without):  # Whether nodes a and b are joined by the edges but one
            seen, queue = {a}, [a]
            for n in queue:
                for e, (s, t) in enumerate(pairs):
                    if e != without and n in (s, t) and (other := t if n == s else s) not in seen:
                        seen.add(other)
                        queue.append(other)
            return b in seen

        held = {n for pair in self.web_nodes for n in pair}
        held |= {n for e, (s, t) in enumerate(pairs) if joined(s, t, e) for n in (s, t)}  # On a loop
        members = [(self._node_of(side, self._cap_of[i].x_over_c), self._cap_of[i].name + ("" if self._cap_of[i].side != "both" else f" ({side})"), c)
                   for (i, side), c in self._caps.items()]  # fmt: skip
        members += [(self._stock_node(s["item"]), s["item"].name, s) for s in self._stock]
        hung = [(name, m) for node, name, m in members if node is not None and m["E"] is not None and node not in held]
        if not hung:
            return None
        k = [m["E"] * m["A"] for _, m in hung]
        dx = [m["X"] - self.x_na for _, m in hung]
        dz = [m["Z"] - self.z_na for _, m in hung]
        EA = self.EA - sum(k)
        Sx, Sz = sum(a * b for a, b in zip(k, dx)), sum(a * b for a, b in zip(k, dz))
        Izz = self.EI - sum(a * b**2 for a, b in zip(k, dz)) - Sz**2 / EA
        Ixx = self.EI_chordwise - sum(a * b**2 for a, b in zip(k, dx)) - Sx**2 / EA
        Ixz = self.EI_product - sum(a * b * c for a, b, c in zip(k, dx, dz)) - Sx * Sz / EA
        det = self.EI * self.EI_chordwise - self.EI_product**2

        def force(m):  # Per unit bending moment [N per N m]
            return m["E"] * m["A"] * (self.EI_product * (m["X"] - self.x_na) - self.EI_chordwise * (m["Z"] - self.z_na)) / det

        caps = [np.abs(force(c)) for c in self._caps.values() if c["E"] is not None and all(c is not m for _, m in hung)]
        largest = functools.reduce(np.fmax, caps) if caps else None
        ratio = None if largest is None else functools.reduce(np.fmax, [np.abs(force(m)) for _, m in hung]) / largest
        return dict(names=tuple(name for name, _ in hung), EI=Izz - Ixz**2 / Ixx, force=ratio)

    def _warping(self):  # For models along the span (the root holds the warping): not read here
        """
        The warping constant E Gamma [N m^4] (..., a station's): the sum of E dA omega^2 over the walls, webs and booms,
        of Saint-Venant's warping omega per unit twist rate (omega grows by r x t ds less q ds / (G t) along each wall),
        its part in 1, x and z removed under the same weights. 0 without walls.
        """
        walls = self._walls
        if walls is None:
            return 0.0 * self.EA
        xr, zr = self.x_na, self.z_na
        place = walls["place"]
        q = 0.0 * walls["F"] if self._twist_flows is None else self._twist_flows
        pairs = self.edge_nodes + self.web_nodes
        rise = self._Omega - walls["F"] * q  # Of omega along each edge's path
        omega: dict[int, Any] = {k: 0.0 * self.EA for k in self.roots}
        for node, parent, e in self._order:
            omega[node] = omega[parent] + (rise[..., e] if pairs[e][0] == parent else -rise[..., e])

        def cross(A, B):
            return (A[0] - xr) * (B[1] - zr) - (A[1] - zr) * (B[0] - xr)

        parts: list[tuple[str, Any, Any, Any, Any]] = []  # (name, E dA, x, z, omega), each (..., n)
        _, weights, S = _quadrature(self.n_points)
        for j, p in enumerate(self.wall_pieces):
            a, _ = self.edge_nodes[j]
            start = walls["ends"][j][0]
            flexible = walls["ds"][..., j, :] / walls["Gt"][..., j][..., None]
            along = self._along[..., j, :] - q[..., j][..., None] * flexible
            w_ = (omega[a] + cross(place[a], start))[..., None] + (along / weights) @ S.T
            EdA = sum((E * t[..., p, :] * ds[..., p, :] for X, Z, ds, t, E, G in self._layers if E is not None), 0.0 * w_)
            name = next((c.name for k, c in enumerate(self.covers) if self.mask[k, p] and c.material is not None), "")
            parts.append((name, EdA, walls["X"][..., j, :], walls["Z"][..., j, :], w_))
        n_walls = len(self.wall_pieces)
        for k, w in enumerate(self._webs):
            a, _ = self.web_nodes[k]
            top, bottom = (w["X"], w["top"]), (w["X"], w["bottom"])
            w_top = omega[a] + cross(place[a], top)
            w_bottom = w_top + cross(top, bottom) - q[..., n_walls + k] * w["h"] / (w["G"] * w["t"])
            u = onp.array([0.5 - 0.5 / onp.sqrt(3), 0.5 + 0.5 / onp.sqrt(3)])  # Two Gauss points down it
            stack = lambda v: v[..., None] + 0 * u  # noqa: E731
            parts.append((w["web"].name, stack(w["E"] * w["t"] * w["h"] / 2), stack(w["X"]), stack(w["top"]) - stack(w["h"]) * u,
                          stack(w_top) + stack(w_bottom - w_top) * u))  # fmt: skip
        booms = [(self._node_of(side, self._cap_of[i].x_over_c), self._cap_of[i].name, c) for (i, side), c in self._caps.items()]
        booms += [(self._stock_node(s["item"]), s["item"].name, s) for s in self._stock]
        for node, name, m in booms:
            if node is not None and m["E"] is not None:
                parts.append((name, (m["E"] * m["A"])[..., None], m["X"][..., None], m["Z"][..., None],
                              (omega[node] + cross(place[node], (m["X"], m["Z"])))[..., None]))  # fmt: skip
        cat = lambda i: np.concatenate([np.asarray(part[i]) + 0 * part[4] for part in parts], axis=-1)  # noqa: E731
        w, x, z, om = cat(1), cat(2) - xr[..., None], cat(3) - zr[..., None], cat(4)
        basis = [1.0 + 0 * x, x, z]
        M = np.stack([np.stack([np.sum(w * f * g, axis=-1) for g in basis], axis=-1) for f in basis], axis=-2)
        fit = _solve_spd(M, np.stack([np.sum(w * om * f, axis=-1) for f in basis], axis=-1))
        rest = om - sum((fit[..., i][..., None] * basis[i] for i in range(3)), 0.0)
        return np.sum(w * rest**2, axis=-1)

    def _read_at(self, steps: int = 2):
        """
        Where the covers' rows are read on each piece, in theta (..., P, K): its two ends; the points where it runs parallel
        to the neutral axis of bending, where the strain along it has its extremes (strength); and where the walls'
        mid-line crosses that axis, where the running flow of a shear has its extremes (shear strength). So a row's largest
        value over a piece is at one of its points. These by Newton's method in theta, from where samples of the values
        find them (how many on a piece decided at the start, held; a piece with fewer has the rest at its start), with
        derivatives through the steps (by the implicit function theorem, with `np.stop_derivatives()`, IPOPT stalled where
        the spar moved). Returns theta and the numbers of the two kinds.
        """
        ratio = -self.EI_product / self.EI_chordwise  # a_x / a_z of the strain per bending moment, a_x X + a_z Z + const
        a, b = self._piece_ends
        depth = 0.0 * a  # The walls' mid-line, inside the surface (..., P)
        if self.wall_pieces:
            one = onp.eye(len(self.pieces))[self.wall_pieces]  # (Ew, P)
            depth = self._walls["depth"] @ one
        sign = self.sign[:, 0]

        def functions(theta, a, b, c, ratio, x_na, z_na, depth, surface):
            """Of the two kinds, the functions whose zeros they are, and their derivatives in theta."""
            ex = lambda v: np.asarray(v)[..., None]  # noqa: E731
            x = ex(a) + ex(b - a) * (1 - np.cos(theta)) / 2
            z, dz, ddz = surface.at(np.fmin(np.fmax(x, 1e-12), 1 - 1e-12), self.is_upper)
            dx = ex(b - a) * np.sin(theta) / 2
            r = np.sqrt(1 + dz**2)
            d, ex2 = ex(depth), lambda v: np.asarray(v)[..., None, None]  # noqa: E731
            c2, m2 = ex2(c), ex2(ratio)
            # Per c a_z: the strain along the piece's mid-line (the walls') and its slope
            strain = m2 * (x + (d * sign[:, None] * dz / r - ex2(x_na)) / c2) + z + (-d * sign[:, None] / r - ex2(z_na)) / c2
            bend = 1 + d * sign[:, None] * ddz / (r**3 * c2)  # Of the mid-line's arc per the surface's, along x
            return (dz + m2, ddz * dx), (strain, (dz + m2) * bend * dx)

        def starts():
            values = [_values(v) for v in (a, b, self.chord, ratio, self.x_na, self.z_na, depth)]
            with onp.errstate(all="ignore"):
                kinds = functions(_SAMPLES, *values, self._surface_values())
            return tuple(found for f, _ in kinds for found in _zeros(f))

        n_parallel, parallel, n_crossing, crossing = self._decide(starts)
        parallel, crossing = (_trailing(v, np.ndim(a) + 1) for v in (parallel, crossing))
        zero = 0 * (a + depth + np.asarray(ratio)[..., None])[..., None]  # Of the shape of all of them (..., P, 1)
        thetas = [zero + onp.array([0.0, onp.pi])]
        if n_parallel + n_crossing:  # Both kinds in one evaluation of the surface per step
            theta = onp.concatenate([parallel, crossing], axis=-1)  # (Of the same samples: the same leading axes)
            for _ in range(steps):
                (f1, df1), (f2, df2) = functions(theta, a, b, self.chord, ratio, self.x_na, self.z_na, depth, self.surface)
                f = np.concatenate([f1[..., :n_parallel], f2[..., n_parallel:]], axis=-1)
                df = np.concatenate([df1[..., :n_parallel], df2[..., n_parallel:]], axis=-1)
                theta = np.fmin(np.fmax(theta - f * df / (df**2 + 1e-24), 0.0), onp.pi)
            thetas.append(theta + zero)
        return np.concatenate(thetas, axis=-1), n_parallel, n_crossing

    def _surface_values(self) -> _Surface:
        """The surface of the values (as `_values()`), for decisions."""
        surface = object.__new__(_Surface)
        surface.n = self.surface.n
        surface.P, surface._P_more = ({k: _values(v) for k, v in P.items()} for P in (self.surface.P, self.surface._P_more))
        surface.leading_edge_weight, surface.TE_thickness = _values(self.surface.leading_edge_weight), _values(self.surface.TE_thickness)
        return surface

    def _points_at(self, theta, pieces=None):
        """
        At points theta (..., P, n) of the pieces (indices; None: all): x/c, z/c, z', z'', the inward normal and the
        fiber's factor (1 / cos^2 of its angle to the stations' line), for the covers' rows.
        """
        ex = lambda v: np.asarray(v)[..., None]  # noqa: E731
        a, b = self._piece_ends if pieces is None else (v[..., pieces] for v in self._piece_ends)
        upper, sign, at = (self.is_upper, self.sign, self.pieces) if pieces is None else (self.is_upper[pieces], self.sign[pieces], [self.pieces[q] for q in pieces])
        x = np.fmin(np.fmax(ex(a) + ex(b - a) * (1 - np.cos(theta)) / 2, 1e-12), 1 - 1e-12)  # (Not at 1, where sqrt(1 - x) has no derivative)
        zs, dzs, ddzs = self.surface.at(x, upper)
        rs = np.sqrt(1 + dzs**2)
        nose = onp.array([[float(i == 0 and k == 0) for k in range(np.shape(theta)[-1])] for _, i in at])  # There the normal is along the chord
        nx, nz = nose + (1 - nose) * sign * dzs / rs, -(1 - nose) * sign / rs
        fiber = 1.0
        if self.slopes is not None:
            d_le, d_chord = (np.asarray(v)[..., None, None] for v in self.slopes[:2])
            fiber = 1 + (d_le + x * d_chord) ** 2 + (zs * d_chord) ** 2  # fiber_cut squared
        return x, zs, dzs, ddzs, nx, nz, fiber

    def _buckling(self, name: str, k: int, side_pieces: list, material, width, flows, twist, plane=None) -> dict:
        """
        The row of a cover's buckling on one side (its pieces `side_pieces`, `width` wide in all), between its edges
        there and the ribs, curved where it is, in compression and in shear (the membrane's) together: compression over
        its critical stress, plus the square of shear over its. Its critical stress in compression grows with the local
        curvature k, as sigma + A B k^2 / (A |k| + B) (Timoshenko and Gere 11.4 for a slight curvature, A k^2 = E b^2 k^2
        / (4 pi^2); Bruhn C9 for more, B |k|: 0.3 of the orthotropic cylinder's stress, for imperfections; C1 where the
        curvature is 0): the local curvature, as a curved panel buckles in waves of about sqrt(R t), far shorter than
        it. So a flatter point of less compression may buckle first, and the shear peaks elsewhere again: the index is
        read where it is largest for the loads, by `_buckled()`. The row gives `at(theta)`: at points theta (..., P, n)
        of the pieces, compression, its critical stress, shear and torque per unit loads (as the rows of strength); and
        `at(theta, slopes=True)`: of compression over its critical stress, its first and second derivatives in theta
        (exact but at the nose, where the rows' normal turns along the chord), and shear, its two derivatives and torque;
        and `inflections` (..., P, K), where the pieces' curvature passes zero (None: nowhere). With `plane`, the strain
        along the span of each piece is e + kx X + kz Z (e (..., P), kx and kz (...,)) plus its departure from that, the
        polynomial of its values at the piece's points of `_quadrature()` (..., P, n_points), the walls' along the span
        (`_walls._State`), in place of a unit moment's.
        """
        here = side_pieces
        _, _, _, _, E, G = self._layers[k]
        assert E is not None and G is not None  # (Of a cover with a material, as `_margin_data()` reads)
        thickness = np.asarray(self.covers[k].thickness)
        compression_critical, shear_critical = self._panel(material, width, thickness)
        mean = np.sqrt(material.elastic_modulus * material.transverse_modulus)
        A = mean * np.asarray(width) ** 2 / (4 * onp.pi**2)  # Its increment E b^2 k^2 / (4 pi^2) at a slight curvature k
        B = 0.3 * thickness * mean / onp.sqrt(3) + 0 * A
        sigma = compression_critical + 0 * A
        c = np.asarray(self.chord)
        det = self.EI * self.EI_chordwise - self.EI_product**2
        a_x, a_z = self.EI_product / det, -self.EI_chordwise / det  # As in `_margin_data()`
        a, b = (v[..., here] for v in self._piece_ends)
        e, kx, kz = (-(a_x * self.x_na + a_z * self.z_na)[..., None] + 0 * a, a_x, a_z) if plane is None else plane[:3]
        rest = None if plane is None else plane[3]
        upper, sign = self.is_upper[here], self.sign[here]
        slopes = (0.0, 0.0) if self.slopes is None else self.slopes[:2]
        ex, ex2 = (lambda v: np.asarray(v)[..., None]), (lambda v: np.asarray(v)[..., None, None])  # noqa: E731

        def shape(theta, a, b, c, e, kx, kz, a_z, A, B, sigma, depth, d_le, d_chord, surface):
            """Of compression over its critical stress, r = u / W (times sigma, of order 1): r, r' in x, and d(r')/d(theta)."""
            x = ex(a) + ex(b - a) * (1 - np.cos(theta)) / 2
            z, p, q, q1, q2 = surface.at(np.fmin(np.fmax(x, 1e-12), 1 - 1e-12), upper, order=4)
            c, A, B, d_le, d_chord, sigma, kx, kz, a_z = (ex2(v) for v in (c, A, B, d_le, d_chord, sigma, kx, kz, a_z))
            g = 1 + p**2
            # The compression per c a_z (u) at the cover's depth (its mid-line, moved in along the normal by depth / c
            # of the chord) and its fiber's factor (F, as the rows' `fiber`), with derivatives in x
            s = sign * ex(depth) / c
            u = (ex(e) / c + kx * (x + s * p / g**0.5) + kz * (z - s / g**0.5)) / a_z
            u1 = (kx * (1 + s * q / g**1.5) + kz * (p + s * p * q / g**1.5)) / a_z
            u2 = (kx * s * (q1 / g**1.5 - 3 * p * q**2 / g**2.5) + kz * (q + s * ((q**2 + p * q1) / g**1.5 - 3 * p**2 * q**2 / g**2.5))) / a_z
            lean = d_le + x * d_chord
            F, F1, F2 = 1 + lean**2 + (z * d_chord) ** 2, 2 * d_chord * (lean + d_chord * z * p), 2 * d_chord**2 * (1 + p**2 + z * q)
            # The critical stress at the curvature k (signed) [1/m], with derivatives in x
            k0 = q / g**1.5 / c
            k1 = (q1 / g**1.5 - 3 * p * q**2 / g**2.5) / c
            k2 = (q2 / g**1.5 - (9 * p * q * q1 + 3 * q**3) / g**2.5 + 15 * p**2 * q**3 / g**3.5) / c
            D = A * np.sqrt(k0**2 + (0.01 * B / A) ** 2) + B  # (|k0|, smooth for the steps: at an inflection, where they start)
            S = sigma + A * B * k0**2 / D
            S1 = A * B * k0 * (D + B) / D**2 * k1
            S2 = 2 * A * B**3 / D**3 * k1**2 + A * B * k0 * (D + B) / D**2 * k2
            W, W1, W2 = F * S / sigma, (F1 * S + F * S1) / sigma, (F2 * S + 2 * F1 * S1 + F * S2) / sigma
            r1 = (u1 * W - u * W1) / W**2
            return u / W, r1, ((u2 * W - u * W2) / W**2 - 2 * r1 * W1 / W) * ex(b - a) * np.sin(theta) / 2, W, W1, W2

        args = (a, b, c, e, kx, kz, a_z, A, B, sigma, self.depth[k][..., here], *slopes)

        zero = 0 * (a + e + np.asarray(A)[..., None] + np.asarray(kz)[..., None])[..., None]  # (..., P, 1)
        # Where its curvature passes zero (an inflection, as on a cambered airfoil's lower side), its critical stress
        # falls to the flat panel's within a short length, so its index may peak there more sharply than samples see:
        # those points, by Newton's method from the samples' changes of sign, as `_read_at()` (how many, held: more warn)
        def bends(theta, a, b, surface):
            x = ex(a) + ex(b - a) * (1 - np.cos(theta)) / 2
            _, _, q, q1, _ = surface.at(np.fmin(np.fmax(x, 1e-12), 1 - 1e-12), upper, order=4)
            return q, q1 * ex(b - a) * np.sin(theta) / 2

        def inflections():
            with onp.errstate(all="ignore"):
                q, _ = bends(_SAMPLES, _values(a), _values(b), self._surface_values())
            K, out = _zeros(q)
            return _AtMost(K), out  # (Fewer at the solution: as safe)

        n_inflections, inflection = self._decide(inflections)
        if n_inflections:
            inflection = _trailing(inflection, np.ndim(a) + 1)
            for _ in range(2):
                q, dq = bends(inflection, a, b, self.surface)
                inflection = np.fmin(np.fmax(inflection - q * dq / (dq**2 + 1e-24), 0.0), onp.pi)
        walls = [self.wall_pieces.index(q) for q in here]
        share = G / self._walls["Gt"][..., walls]  # Of the wall's shear flow, the cover's layer's (..., P)
        q0 = 0.0 * share if flows is None else flows["q"][..., walls]
        integrand = None if flows is None else flows["running"]["integrand"][..., walls, :]  # (..., P, n_points)
        closed = 0.0 * share if twist is None else share * twist[..., walls]
        d = ex(self.depth[k][..., here])
        rho = -E * c * a_z / sigma  # Compression over its critical stress, per unit moment, per r

        def off(theta, order=0):  # The departure's strain at theta and its derivatives in theta, up to `order`
            if rest is None:
                return (0.0,) * (order + 1)
            weights = _interpolant_at(self.n_points, theta, second=True)[: order + 1]
            return tuple(np.sum(w * rest[..., None, :], axis=-1) for w in weights)

        def at(theta, slopes: bool = False):
            flow = 0.0 if integrand is None else np.sum(_running_at(self.n_points, theta) * integrand[..., None, :], axis=-1)
            shear = ex(share) * (ex(q0) + flow) + 0 * theta
            torque = ex(closed) + 0 * theta
            if not slopes:
                x, z, dz, ddz, nx, nz, fiber = self._points_at(theta, here)
                compression = -E / fiber * (ex(e) + ex2(kx) * (ex2(c) * x + d * nx) + ex2(kz) * (ex2(c) * z + d * nz) + off(theta)[0])
                curvature = ddz / (1 + dz**2) ** 1.5 / ex2(c)  # [1/m]
                critical = ex2(sigma) + ex2(A * B) * curvature**2 / (ex2(A) * np.abs(curvature) + ex2(B))
                return compression, critical, shear, torque
            _, r1, dr1, W, W1, W2 = shape(theta, *args, self.surface)
            dx, ddx = ex(b - a) * np.sin(theta) / 2, ex(b - a) * np.cos(theta) / 2
            slope_r, curvature_r = r1 * dx, dr1 * dx + r1 * ddx  # Of r = u / W in theta
            if rest is not None:  # And of the departure, D / (c a_z) / W
                D, D1, D2 = (v / ex2(c * a_z) for v in off(theta, 2))
                Wt, Wtt = W1 * dx, W2 * dx**2 + W1 * ddx
                slope_r = slope_r + (D1 - D * Wt / W) / W
                curvature_r = curvature_r + (D2 - 2 * D1 * Wt / W - D * Wtt / W + 2 * D * Wt**2 / W**2) / W
            value, slope = (0.0, 0.0) if integrand is None else _interpolant_at(self.n_points, theta)
            shear1, shear2 = ((0.0 * theta, 0.0 * theta) if integrand is None else
                              (ex(share) * np.sum(w * integrand[..., None, :], axis=-1) for w in (value, slope)))  # fmt: skip
            return ex2(rho) * slope_r, ex2(rho) * curvature_r, shear, shear1, shear2, torque

        return dict(member=name, mode="buckling", source="long plate, NASA TN D-8257 (1976); Timoshenko and Gere 11.4; Bruhn C9",
                    points=True, shear_critical=shear_critical, zero=zero, at=at, inflections=inflection + zero if n_inflections else None,
                    starts=None if rest is None else _quadrature(self.n_points)[0])  # fmt: skip

    def _margin_data(self, state=None) -> list[dict]:
        """
        What the margins need, per unit load at each station: for each mode of each member, its stresses per unit
        bending moment (positive bends the tip up), shear (up, through the shear center) and torque (nose up, about the
        shear center) [Pa per N m, N, N m], or its force, at each of its points where the largest can be, and its
        capacity; see `_Margins`. Films have none: their tension is not modeled. With a `state` of the walls along the
        span (`_walls._State`), the strains and shear flows are those of the walls under their loads, in place of plane
        sections' per unit load: the same rows, of a unit moment and shear, and of the torque that gives the walls' twist
        rate.
        """
        if not self.stiff:
            return []
        det = self.EI * self.EI_chordwise - self.EI_product**2
        # The strain along the span per unit bending moment (tension positive) is a X + b Z + c
        a_x, a_z = (self.EI_product / det, -self.EI_chordwise / det) if state is None else (state.kx, state.kz)

        def strain(X, Z, member=None):  # Of a member (its key for the walls' `state`)
            if state is not None:
                return state.strain(member, X, Z)
            ex = lambda v: np.asarray(v)[(...,) + (None,) * (np.ndim(X) - np.ndim(v))]  # noqa: E731
            return ex(a_x) * (X - ex(self.x_na)) + ex(a_z) * (Z - ex(self.z_na))

        def points(*xz):  # Stacked along a last axis
            X = np.stack([x for x, _ in xz], axis=-1)
            Z = np.stack([z for _, z in xz], axis=-1)
            return X, Z

        def at(E, e):  # A modulus (..., or at the stations) times strains at points (..., n)
            return (np.asarray(E)[..., None] if np.ndim(E) else E) * e

        def strength(name, material, stress, source="beam theory"):
            return dict(member=name, mode="strength", source=source, stress=stress, points=True,
                        tension=material.axial_strength, compression=material.compressive_strength)  # fmt: skip

        flows, twist = (getattr(self, "_unit_flows", None), self._torque_flows) if state is None else (state.flows, None)
        rows: list[dict] = []
        n_walls = len(self.wall_pieces)
        for (i, side), cap in self._caps.items():
            member = self._cap_of[i]
            if cap["E"] is None:
                continue
            name = member.name + ("" if member.side != "both" else f" ({side})")
            (tx, tz), (nx, nz) = cap["t"], cap["n"]
            corners = [(cap["X"] + u * cap["h"] / 2 * nx + v * cap["w"] / 2 * tx, cap["Z"] + u * cap["h"] / 2 * nz + v * cap["w"] / 2 * tz)
                       for u in (-1.0, 1.0) for v in (-1.0, 1.0)]  # fmt: skip
            rows.append(strength(name, member.material, at(cap["E_stress"], strain(*points(*corners), member=("cap", i, side)))))
            w = self._web_of_cap.get((i, side))
            if w is not None:  # Its buckling into the web: a beam on an elastic foundation
                web = self._webs[w]
                E_vertical = _turned(web["web"].material, web["web"].grain_deg).transverse_modulus
                # The foundation's modulus: the web's half-height [N/m^2] (no less than its thickness, where the caps touch)
                k = E_vertical * web["t"] / (np.fmax(web["h"], web["t"]) / 2)
                rows.append(dict(member=name, mode="buckling on the web", source="Hetenyi, Beams on Elastic Foundation (1946)",
                                 force=-cap["E"] * cap["A"] * strain(cap["X"], cap["Z"], member=("cap", i, side)),
                                 critical=2 * np.sqrt(k * cap["E"] * cap["own"])))  # fmt: skip
        for k, web in enumerate(self._webs):
            q_V = 0.0 if flows is None else flows["q"][..., n_walls + k] + flows["running"]["mid_web"][k]
            q_T = 0.0 if twist is None else twist[..., n_walls + k]
            material = _turned(web["web"].material, web["web"].grain_deg)
            name, t, h = web["web"].name, web["t"], web["h"]
            top, bottom = strain(web["X"], web["top"], member=("web", k, 0)), strain(web["X"], web["bottom"], member=("web", k, 1))
            rows.append(strength(name, material, at(web["E_stress"], np.stack([top, bottom], axis=-1))))
            # Its shear stress: of a shear, and of a torque, the closed flow and its own torsion, G t twist rate, on both faces
            closed, face = q_T / t, web["G"] * t / self.GJ
            rows.append(dict(member=name, mode="shear strength", source="thin-walled shear flow", shear=q_V / t,
                             torque=(closed + face, closed - face), strength=material.shear_strength))
            compression, shear_critical = self._panel(material, h, t)
            rows.append(dict(member=name, mode="buckling", source="long plate, NASA TN D-8257 (1976); Timoshenko and Gere 9.6",
                             compression=-web["E"] * (top + bottom) / 2, critical=compression,
                             bending=web["E"] * (top - bottom) / 2,
                             bending_critical=material._get_plate_buckling_stresses(width=h, thickness=t)["bending"],
                             shear=q_V / t, torque=closed, shear_critical=shear_critical))  # fmt: skip
            depth = self._point("upper", web["web"].x_over_c, 0.0)[1] - self._point("lower", web["web"].x_over_c, 0.0)[1]
            rows.append(dict(member=name, mode="fits between the caps", source="geometry", room=h, depth=depth))
        for j_tube, tube in enumerate(self._tubes):
            R = tube["tube"].diameter / 2
            # Its extremes: its center plus or minus its radius along the strain's gradient
            reach = R * np.sqrt(a_x**2 + a_z**2)
            center = strain(tube["X"], tube["Z"], member=("tube", j_tube))
            material = tube["tube"].material
            rows.append(strength(tube["tube"].name, material, at(tube["E_stress"], np.stack([center + reach, center - reach], axis=-1))))
            rows.append(dict(member=tube["tube"].name, mode="shear strength", source="Saint-Venant torsion", shear=0.0,
                             torque=(tube["G"] * R / self.GJ,), strength=material.shear_strength))  # fmt: skip
        for j_stock, stock in enumerate(self._stock):
            if stock["room"] is not None:  # As a web's: 1 less its room where it fits best, over the depth
                rows.append(dict(member=stock["item"].name, mode="fits between the covers", source="geometry", room=stock["room"], depth=stock["depth"]))
            if stock["E"] is None:
                continue
            X, Z, w, t = stock["X"], stock["Z"], stock["w"], stock["t"]
            corners = [(X + u * w / 2, Z + v * t / 2) for u in (-1.0, 1.0) for v in (-1.0, 1.0)]
            rows.append(strength(stock["item"].name, stock["item"].material, at(stock["E_stress"], strain(*points(*corners), member=("stock", j_stock)))))
        thickness_of = {}  # Of each wall piece, the stack that carries shear
        for j, p in enumerate(self.wall_pieces):
            thickness_of[j] = sum((self._layers[m][3][..., p, 0] for m, c in enumerate(self.covers) if self._layers[m][5] is not None), 0.0)
        read = [k for k, c in enumerate(self.covers) if c.material is not None and not c.film]
        if not read:
            return rows
        # Each piece's points where its rows are largest (`_read_at()`): its ends, then where it runs parallel to the
        # neutral axis (strength), then where the walls' mid-line crosses it (shear); buckling at its own (below)
        theta, n_parallel, n_crossing = self._read_at()
        K = 2 + n_parallel + n_crossing
        kinds = dict(strength=[slice(0, 2 + n_parallel)], shear=[slice(0, 2), slice(2 + n_parallel, K)])
        if state is not None:  # And the walls' own points, where their strains and flows depart from the section's
            theta = np.concatenate([theta, 0 * theta[..., :1] + _quadrature(self.n_points)[0]], axis=-1)
            for kind in kinds.values():
                kind.append(slice(K, K + self.n_points))
        c = np.asarray(self.chord)
        ex = lambda v: np.asarray(v)[..., None]  # noqa: E731
        ex2 = lambda v: np.asarray(v)[..., None, None]  # noqa: E731

        x, zs, _, _, nx, nz, fiber = self._points_at(theta)
        running = None
        if flows is not None and self.wall_pieces:  # The running flow of a unit shear at each point of each wall piece
            basis = _running_at(self.n_points, theta[..., self.wall_pieces, :])  # (..., Ew, K, G)
            running = np.sum(basis * flows["running"]["integrand"][..., :, None, :], axis=-1)

        def cat(v, kind):  # A side's pieces' values at the points of a kind, along a last axis
            return np.concatenate([v[q][..., s] for q in here for s in kinds[kind]], axis=-1)

        for k in read:
            cover = self.covers[k]
            X, Z, ds, t, E, G = self._layers[k]
            if E is None or G is None:  # (Not of a cover with a material)
                continue
            material = _turned(cover.material, cover.grain_deg)
            thickness = np.asarray(cover.thickness)
            d = ex(self.depth[k])
            stress = E / fiber * strain(ex2(c) * x + d * nx, ex2(c) * zs + d * nz, member=("covers", theta))  # (..., P, K)
            for side in _sides(cover.side):
                here = [q for q, (sd, _) in enumerate(self.pieces) if sd == side and self.mask[k, q]]
                if not here:
                    continue
                name = cover.name + ("" if cover.side != "both" else f" ({side})")
                by_piece = {q: stress[..., q, :] for q in here}
                rows.append(strength(name, material, cat(by_piece, "strength")))
                # The shear stress in its layer of the stack, by its share of G t, of a shear and of a torque: the closed
                # flow, and the stack's own torsion, G t twist rate, on both faces
                shear, closed, face = {}, {}, {}
                for q in here:
                    j = self.wall_pieces.index(q)
                    share = G / ex(self._walls["Gt"][..., j])
                    shear[q] = 0.0 * x[..., q, :] if running is None or flows is None else share * (ex(flows["q"][..., j]) + running[..., j, :])
                    closed[q] = 0.0 * x[..., q, :] + (0.0 if twist is None else share * ex(twist[..., j]))
                    face[q] = 0.0 * x[..., q, :] + G * ex(thickness_of[j]) / ex(self.GJ)
                membrane = cat(closed, "shear")
                rows.append(dict(member=name, mode="shear strength", source="thin-walled shear flow", shear=cat(shear, "shear"),
                                 torque=(membrane + cat(face, "shear"), membrane - cat(face, "shear")),
                                 strength=material.shear_strength, points=True))  # fmt: skip
                # Buckling between its edges on this side and between the ribs: read where its index is largest for the
                # loads (`_buckling()`, `_buckled()`)
                width = np.sum(np.sum(ds[..., here, :], axis=-1), axis=-1)
                rows.append(self._buckling(name, k, here, material, width, flows, twist, None if state is None else state.plane(here)))
        return rows

    def _panel(self, material, width, thickness) -> tuple:
        """
        The stresses [Pa] at which a panel of a sheet buckles, between the ribs (`pitch` apart along the span; None: far
        apart) and `width` across, simply supported, of a `material` whose elastic modulus is along the span: in
        compression along the span (Timoshenko and Gere, Theory of Elastic Stability, 2nd ed., section 9.11,
        orthotropic), in m half-waves between the ribs, m that of the least stress but at least 1, as a real number (so
        the long plate's stress where the ribs are far apart: C1, and at most 1/8 below the whole numbers' least); and
        in shear, the finite plate's k = 5.35 + 4 (short / long)^2 (Timoshenko and Gere 9.7: 9.34 square, 6.6 at 2:1),
        with the long plates along the span and across it (NASA TN D-8257 (1976)) for the grain's stiffnesses.
        """
        a = self.pitch
        long_plate = material._get_plate_buckling_stresses(width=width, thickness=thickness)
        if a is None:
            return long_plate["compression"], long_plate["shear"]
        nu2 = material._poissons_ratio_squared
        Q11, Q22 = material.elastic_modulus / (1 - nu2), material.transverse_modulus / (1 - nu2)
        Q3 = material.poissons_ratio * Q22 + 2 * material.shear_modulus
        m = np.fmax(a / width * (Q22 / Q11) ** 0.25, 1.0)
        compression = onp.pi**2 * thickness**2 / 12 * (Q11 * (m / a) ** 2 + 2 * Q3 / width**2 + Q22 * (a / m) ** 2 / width**4)

        from aerosandbox.structures.sections import Material

        across = Material(material.transverse_modulus, material.shear_modulus, material.density, material.axial_strength,
                          material.shear_strength, transverse_modulus=material.elastic_modulus,
                          poissons_ratio=material.poissons_ratio * material.transverse_modulus / material.elastic_modulus)  # fmt: skip
        # In shear, of the long plates along the span (`width` wide, 5.35 / width^2 where isotropic) and across it
        # (`pitch` wide, 5.35 / pitch^2), the panel's two forms 5.35 / b^2 + 4 / a^2 (b the shorter side): along + 4 /
        # 5.35 across, and across + 4 / 5.35 along. The right one is the larger; of the two, their power mean of order
        # 16, smooth, equal to them where they are equal (the square bay) and at least 0.958 times the larger (so on the
        # safe side, without a choice)
        ratio = across._get_plate_buckling_stresses(width=a, thickness=thickness)["shear"] / long_plate["shear"]
        along_form, across_form = 1 + 4 / 5.35 * ratio, ratio + 4 / 5.35
        return compression, long_plate["shear"] * ((along_form**16 + across_form**16) / 2) ** (1 / 16)

    def _shear_center(self):
        """Where a vertical shear twists the section not at all [m from the leading edge]."""
        if self._walls is None:
            return self.x_na
        flows = self._unit_flows = self._flows(shear=1.0)
        return self.x_na + flows["torque"] / flows["rise"]


def _rectangle_torsion(w, h, terms: int = 6):
    """
    The torsion constant of a solid rectangle w x h [m^4], by Saint-Venant's series (Timoshenko & Goodier,
    Theory of Elasticity, 3rd ed., section 109): w h^3 / 3 (1 - 192 h / (pi^5 w) sum tanh(n pi w / (2 h)) / n^5), n odd;
    0 where h is 0.
    """
    n = 2 * onp.arange(terms) + 1.0
    if not np.is_number(h):
        w_, h_ = np.asarray(w)[..., None], np.asarray(h)[..., None]
        series = np.sum(np.tanh(n * onp.pi * w_ / (2 * h_)) / n**5, axis=-1)
        return w * h**3 / 3 * (1 - 192 * h / (onp.pi**5 * w) * series)
    h = onp.asarray(h, dtype=float)
    safe = onp.where(h > 0, h, 1.0)
    w_ = np.asarray(w)[..., None]
    series = np.sum(np.tanh(n * onp.pi * w_ / (2 * safe[..., None])) / n**5, axis=-1)
    return onp.where(h > 0, 1.0, 0.0) * w_[..., 0] * safe**3 / 3 * (1 - 192 * safe / (onp.pi**5 * w_[..., 0]) * series)


def _solve_spd(K, r):
    """Solve K x = r for small symmetric positive-definite K (..., L, L), r (..., L), by Cholesky, unrolled."""
    L = onp.shape(K)[-1]
    if L == 1:
        return r / K[..., 0]
    if L == 2:
        a, b, d = K[..., 0, 0], K[..., 0, 1], K[..., 1, 1]
        det = a * d - b * b
        return np.stack([(d * r[..., 0] - b * r[..., 1]) / det, (a * r[..., 1] - b * r[..., 0]) / det], axis=-1)
    lower: list[list[Any]] = [[None] * L for _ in range(L)]
    for i in range(L):
        for j in range(i + 1):
            s = K[..., i, j] - sum((lower[i][k] * lower[j][k] for k in range(j)), 0.0)
            lower[i][j] = np.sqrt(s) if i == j else s / lower[j][j]
    y = []
    for i in range(L):
        y.append((r[..., i] - sum((lower[i][k] * y[k] for k in range(i)), 0.0)) / lower[i][i])
    x: list[Any] = [None] * L
    for i in reversed(range(L)):
        x[i] = (y[i] - sum((lower[k][i] * x[k] for k in range(i + 1, L)), 0.0)) / lower[i][i]
    return np.stack(x, axis=-1)


##### The results of a section


def _results(s: _BuiltUp) -> dict:
    """The results of a section, each (...,) by station, by name, in an order that its members and choices decide."""
    out: dict[Any, Any] = {name: getattr(s, name) for name in (
        "EA", "x_na", "z_na", "EI_product", "GJ", "x_shear_center", "mass_per_length", "x_cg", "z_cg"
    )}  # fmt: skip
    # The stiffness in bending up and down of a section free to bend fore and aft (as a wing under lift is), and the
    # other way round: EI - EI_product^2 / EI_chordwise; and about the level axes
    out["EI_level"], out["EI_chordwise_level"] = s.EI, s.EI_chordwise
    free = (s.EI * s.EI_chordwise - s.EI_product**2) if s.stiff else None
    out["EI"] = free / s.EI_chordwise if s.stiff else s.EI
    out["EI_chordwise"] = free / s.EI if s.stiff else s.EI_chordwise
    out["without a path"] = tuple(s._without_path())
    out["hung"] = s._hung()  # Members with stiffness on an open wall (None: none)
    # The graph of the walls that carry shear, for models along the span (private): the nodes of each wall piece and
    # web, their mid-lines, G t and flexibilities, the nodes' places, and the members with stiffness at the nodes
    out["section"] = s  # For models along the span: its walls, flows and warping (`_warping()`)
    out["walls"] = dict(
        wall_nodes=s.edge_nodes, web_nodes=s.web_nodes, walls=s._walls, webs=s._webs,
        booms=[dict(member=s._cap_of[i].name, side=side, node=s._node_of(side, s._cap_of[i].x_over_c) if s._walls is not None else None,
                    EA=None if c["E"] is None else c["E"] * c["A"], X=c["X"], Z=c["Z"]) for (i, side), c in s._caps.items()],
    )  # fmt: skip
    out.update({("mass", k): v for k, v in s.masses.items()})
    out.update({("mass x", k): v for k, v in s.mass_x.items()})
    out.update({("mass z", k): v for k, v in s.mass_z.items()})
    for (i, side), cap in s._caps.items():
        for q in ("X", "Z", "A", "h", "inner"):
            out["cap", s._cap_of[i].name, side, q] = cap[q]
    for w in s._webs:
        for q in ("h", "top", "bottom"):
            out["web", w["web"].name, q] = w[q]
    for stock in s._stock:
        if stock["room"] is not None:
            out["stock", stock["item"].name, "room"], out["stock", stock["item"].name, "thickness"] = stock["room"], stock["t"]
    out["margins"] = s._margin_data()
    return out


class _AtMost(int):
    """A count held as a choice, of which fewer at another design build rows as safe (the points of the rest are read still)."""


def _same(held, new, *values) -> bool:
    """Whether two choices (nested tuples, of other lengths) are the same one, by what is discrete in them."""
    return _agrees(_discrete(held), _discrete(new))


def _agrees(held, new) -> bool:
    if isinstance(held, tuple):
        return isinstance(new, tuple) and len(held) == len(new) and all(map(_agrees, held, new))
    if isinstance(held, _AtMost):
        return isinstance(new, int) and new <= held
    return held == new


def _discrete(choice):
    """
    The choices without the values they were made by and the starts taken from them (numbers that are not whole,
    arrays), which a choice made again may change without changing what it builds.
    """
    if isinstance(choice, tuple):
        return tuple(_discrete(c) for c in choice)
    return None if isinstance(choice, (float, onp.ndarray)) else choice


def _section(kulfan: tuple, chord, members: list, *, n_points: int = 8, slopes=None) -> dict:
    """
    The results of the sections of stations (leading axes), of Kulfan parameters `kulfan` (upper and lower weights
    (..., n), leading-edge weight, trailing-edge thickness), chords and members: `_results()`. Its choices (where the
    members lie along the chord) are made by the values; with unknowns of an `Opti`, at its initial guess, and held.
    """
    surface = _Surface(*kulfan)
    arrays = [*kulfan, chord, *(slopes or ()), *[getattr(m, f) for m in members for f in m.__dataclass_fields__]]
    arrays = [a for x in arrays for a in (x if isinstance(x, tuple) else (x,)) if a is not None and not isinstance(a, str)]
    unknown = [x for x in arrays if np.library_of(x) == "unsolved"]
    if not unknown:
        s = _BuiltUp(surface, chord, members, n_points=n_points, slopes=slopes)
        return _results(s)

    def decide(*values):
        # The same section of numbers, the unknowns' values in their places
        given = {id(x): onp.asarray(v, dtype=float) for x, v in zip(unknown, values)}
        def put(x):
            return tuple(map(put, x)) if isinstance(x, tuple) else given.get(id(x), x)

        twin_members = [
            dataclasses.replace(m, **{
                f: put(v)
                for f in m.__dataclass_fields__ for v in [getattr(m, f)]
            })
            for m in members
        ]  # fmt: skip
        with onp.errstate(all="ignore"):
            twin = _BuiltUp(_Surface(*map(put, kulfan)), put(chord), twin_members, n_points=n_points,
                            slopes=None if slopes is None else put(tuple(slopes)))
            _results(twin)
        return tuple(twin.decisions)

    decisions = hold(decide, *unknown, message="where the members of a wing's section lie along its chord", same=_same)
    return _results(_BuiltUp(surface, chord, members, n_points=n_points, decisions=decisions, slopes=slopes))


##### Along the span


@dataclass(eq=False)
class _Stack:
    """
    A spar cap along the span: its layers from the skin in, each (size, span fraction where it ends, density), the size
    a strip's thickness or a rod's diameter (rods lie side by side); `material` that of its first layer.
    """

    name: str
    x_over_c: Any
    layers: tuple
    width: Any
    material: Any
    side: _Side = "both"
    rods: bool = False


_PER_BAY = 4  # Intervals along each bay between consecutive breaks (cross-sections and layer ends) (judged)


def _kulfan_of(airfoil) -> tuple:
    """The Kulfan parameters of an airfoil (fitted to one of points, numbers only)."""
    from aerosandbox.geometry.airfoil import KulfanAirfoil

    if not isinstance(airfoil, KulfanAirfoil):
        airfoil = airfoil.to_kulfan_airfoil()
    if airfoil.N1 != 0.5 or airfoil.N2 != 1.0:
        raise ValueError("A wing's built-up sections need Kulfan airfoils with N1 = 0.5 and N2 = 1 (the default).")
    return (np.asarray(airfoil.upper_weights), np.asarray(airfoil.lower_weights), airfoil.leading_edge_weight,
            airfoil.TE_thickness)  # fmt: skip


def _held_order(values: list, message: str) -> tuple:
    """The groups of indices of `values` (numbers or unknowns) that are one place, in their order, decided and held."""
    unknown = [k for k, v in enumerate(values) if not np.is_number(v)]

    def order(v: list) -> tuple:
        groups: list[list[int]] = []
        for k in sorted(range(len(v)), key=lambda k: v[k]):
            if groups and abs(v[k] - v[groups[-1][0]]) <= _TOUCH:
                groups[-1].append(k)
            else:
                groups.append([k])
        return tuple(tuple(g) for g in groups)

    def decide(*held):
        from aerosandbox.numpy._dispatch import read_batch

        given = dict(zip(unknown, held))
        x = [given[k] if k in given else values[k] for k in range(len(values))]
        chosen = order([_value(v) for v in x])
        batches = [None if np.is_number(v) else read_batch(v) for v in x]
        n = max((len(b) for b in batches if b is not None), default=0)
        for case in range(n):  # In a batch of `vmap()`, each case must have the same order
            here = [float(onp.mean(b[case] if b is not None else _values(v))) for v, b in zip(x, batches)]
            if order(here) != chosen:
                raise ValueError(f"In some cases of this batch, {message} is another: run those apart.")
        return chosen

    if not unknown:
        return decide()
    return hold(decide, *[values[k] for k in unknown], message=message, same=_same)


class _Sections:
    """
    The built-up sections of a wing's structure at stations along its span (see `WingStructure.sections()`): each result
    (..., n_stations), batch axes first.
    """

    y: Any
    chord: Any
    EI: Any
    EI_chordwise: Any
    mass_per_length: Any
    mass_x_over_c: Any
    cos_sweep: Any

    def __init__(self, wing, members: list, name: str = "structure", ribs=(), cut_at_root=()):
        self.name = name
        self._wing, self._cut_at_root = wing, tuple(cut_at_root)  # For the walls along the span (`deflections()`)
        xsecs = wing.xsecs
        if len(xsecs) < 2:
            raise ValueError(f"The wing '{wing.name}' needs at least two cross-sections for its structure's sections.")
        lengths = wing.span(per_section=True)
        lengths = [lengths[k] for k in range(len(xsecs) - 1)]
        total = sum(lengths[1:], lengths[0])
        eta_x = [0.0]
        for length in lengths[:-1]:
            eta_x.append(eta_x[-1] + length / total)
        eta_x.append(1.0)
        # Breaks: the cross-sections, then the layers' ends; their order decided at the start and held
        stacks = [m for m in members if isinstance(m, _Stack)]
        ends = [(s, k) for s in stacks for k in range(len(s.layers))]
        for s, k in ends:
            if not 0 <= _value(s.layers[k][1]) <= 1 + _TOUCH:
                raise ValueError(
                    f"Layer {k + 1} of '{s.name}' of the structure '{name}' ends at {_value(s.layers[k][1]):.4g} of the "
                    "span, outside the wing: a layer ends between 0 (the root) and 1 (the tip). Bound an unknown end by 1."
                )  # fmt: skip
        breaks = eta_x + [s.layers[k][1] for s, k in ends]
        groups = _held_order(breaks, f"the order of the cross-sections and the ends of the layers of the structure '{name}' along the span")
        group_of = {k: g for g, members_ in enumerate(groups) for k in members_}
        n_x = len(xsecs)
        place = [breaks[min(g, key=lambda k: (k >= n_x, k))] for g in groups]  # A cross-section's place where one is there
        # Stations: along each bay between consecutive breaks; where a layer ends, one station with it and one without.
        # Each also has a place inside its bay's interval next to it, whose bay of the planform it takes, by the values
        eta, probe, present, places = [], [], [], []
        self._bays: list[list[int]] = []  # The stations of each bay, from its start
        for g in range(len(groups) - 1):
            a, b = place[g], place[g + 1]
            here = tuple(group_of[n_x + j] >= g + 1 for j in range(len(ends)))
            self._bays.append([])
            for i in range(_PER_BAY + 1):
                if i == 0 and present and present[-1] == here:  # The same stack as the last station of the bay before
                    self._bays[-1].append(len(eta) - 1)
                    continue
                self._bays[-1].append(len(eta))
                places.append(places[-1] + (i > 0) if places else 0)  # Where a layer ends, two stations at one place
                eta.append(a + (b - a) * (i / _PER_BAY))
                probe.append(a + (b - a) * (min(max(i, 0.5), _PER_BAY - 0.5) / _PER_BAY))
                present.append(here)
        self._present = onp.array(present, dtype=bool).reshape(len(eta), len(ends))
        self._places = onp.array(places)
        # The line of the stations (the structure's line, along which it is a beam): at the main spar cap's x/c (the
        # first `SparCap`), else the first `Spar`'s, else a web's, else the quarter chord; straight in each bay of the
        # planform, so it breaks where the sweep does
        line = next((m for kind in (_Stack, _Tube, _Web) for m in members if isinstance(m, kind)), None)
        f0 = 0.25 if line is None else line.x_over_c
        self._f0 = f0
        kulfans = [_kulfan_of(xs.airfoil) for xs in xsecs]
        if len({int(np.shape(kf[0])[-1]) for kf in kulfans} | {int(np.shape(kf[1])[-1]) for kf in kulfans}) > 1:
            raise ValueError(f"The airfoils of the wing '{wing.name}' need as many Kulfan weights each, for its sections.")
        bays = []  # Of each bay of the planform: the slopes per its span, the line's sweep, its length from the root
        along_line = 0.0
        for k in range(n_x - 1):
            d_le = (xsecs[k + 1].xyz_le[0] - xsecs[k].xyz_le[0]) / lengths[k]
            d_chord = (xsecs[k + 1].chord - xsecs[k].chord) / lengths[k]
            tan = d_le + f0 * d_chord
            cos = 1 / np.sqrt(1 + tan**2)
            bays.append(dict(d_le=d_le, d_chord=d_chord, tan=tan, cos=cos, start=along_line))
            along_line = along_line + lengths[k] / cos

        def pick(p, values: list, knots=eta_x):
            """Of the bays' values (between `knots`), the one of the bay where p lies (by the values: no choice is held)."""
            if len(values) == 1:
                return values[0]
            if all(np.is_number(v) for v in [p, *knots]):
                return values[int(onp.clip(onp.searchsorted(onp.array(knots, dtype=float), float(p), side="right") - 1, 0, len(values) - 1))]
            out = values[0]
            for k in range(1, len(values)):
                out = np.where(p > knots[k], values[k], out)
            return out

        stack = lambda values: np.stack([v + 0 * total for v in values], axis=-1)  # noqa: E731
        per_station: dict[str, list] = {key: [] for key in ("chord", "y", "cos", "tan", "d_chord", "d_le", "le")}
        weights: list[list] = [[], [], [], []]  # Of the Kulfan parameters, at each station
        for e, p in zip(eta, probe):
            v = [(e - eta_x[k]) / (eta_x[k + 1] - eta_x[k]) for k in range(n_x - 1)]
            per_station["chord"].append(pick(p, [xsecs[k].chord + (xsecs[k + 1].chord - xsecs[k].chord) * v[k] for k in range(n_x - 1)]))
            per_station["le"].append([pick(p, [xsecs[k].xyz_le[j] + (xsecs[k + 1].xyz_le[j] - xsecs[k].xyz_le[j]) * v[k]
                                              for k in range(n_x - 1)]) for j in range(3)])  # fmt: skip
            per_station["y"].append(pick(p, [bays[k]["start"] + (e - eta_x[k]) * total / bays[k]["cos"] for k in range(n_x - 1)]))
            for key in ("cos", "tan", "d_chord", "d_le"):
                per_station[key].append(pick(p, [bay[key] for bay in bays]))
            for j in range(4):
                parts = [np.asarray(kulfans[k][j]) + (np.asarray(kulfans[k + 1][j]) - np.asarray(kulfans[k][j])) * v[k] for k in range(n_x - 1)]
                weights[j].append(pick(p, parts) if j > 1 else np.stack([pick(p, [q[i] for q in parts]) for i in range(len(parts[0]))]))
        self.eta = stack(eta)
        self.y = stack(per_station["y"])
        self.chord = stack(per_station["chord"])
        self.cos_sweep = stack(per_station["cos"])
        self._le = [stack([q[j] for q in per_station["le"]]) for j in range(3)]  # The leading edge at each station, in the wing's axes
        self._span = total
        self.symmetric = bool(wing.symmetric)
        root, tip = xsecs[0].xyz_le, xsecs[1].xyz_le
        meets = self.symmetric and abs(_value(root[1])) <= _TOUCH * max(abs(_value(tip[1]) - _value(root[1])), 1.0)
        self._root_dihedral = (tip[2] - root[2]) / (tip[1] - root[1]) if meets else 0.0  # tan, where the halves meet
        # The section normal to the line, per length along it: each station's airfoil squeezed along its chord by the
        # cosine of the line's sweep (exact for a straight, prismatic wing), so its x/c are the wing's; its slopes along
        # the line, of the leading edge (relative to the line) and of the chord
        cos, tan = self.cos_sweep, stack(per_station["tan"])
        d_chord = stack(per_station["d_chord"])  # Per span
        d_chord_n = d_chord * cos**2
        d_le_n = -f0 * d_chord_n
        # A member along the span at x/c f, of its area normal to itself, has the mass per length along this line of its
        # area in the stations' planes times 1 + rate (f - f0), so that it weighs what it weighs between the root and the tip
        # (a sheet's width in the squeezed section has it already, to first order)
        rate = tan * cos**2 * d_chord
        kulfan = tuple(np.stack(weights[j], axis=-2) / cos[..., None] for j in range(2)) + tuple(stack(weights[j]) / cos for j in (2, 3))
        zero = 0 * self.chord

        def along(x):  # A member's number at each station
            return x if np.is_number(x) and np.ndim(x) == 0 else np.asarray(x)[..., None] + zero

        def cut(x_over_c):  # 1 / cos of the angle at which a member along the span at x/c crosses the stations' planes
            return np.sqrt(1 + (d_le_n + along(x_over_c) * d_chord_n) ** 2)

        def lean(x_over_c):
            return 1 + rate * (along(x_over_c) - f0)

        def prepared(cut, lean):  # The members in the stations' planes, of the angle at which each crosses them
            out = []
            for m in members:
                if isinstance(m, _Stack):
                    j0 = ends.index((m, 0))
                    have = self._present[:, j0 : j0 + len(m.layers)].astype(float)  # (stations, layers)
                    size = onp.array([float(layer[0]) for layer in m.layers])
                    rho = onp.array([float(layer[2]) for layer in m.layers])
                    f = cut(m.x_over_c)
                    if m.rods:  # Side by side, each as high as the first
                        slots = onp.array([(k + 1) // 2 * (1 if k % 2 else -1) for k in range(len(m.layers))], dtype=float)
                        count, area = have.sum(axis=1), have @ (onp.pi / 4 * size**2)
                        density = (have @ (onp.pi / 4 * size**2 * rho)) / onp.where(area > 0, area, 1.0)
                        member = _Cap(m.name, along(m.x_over_c), onp.where(count > 0, size[0], 0.0), count * size[0] * f, m.material,
                                      onp.where(area > 0, density, rho[0]), m.side, area=area * f,
                                      own_inertia=have @ (onp.pi / 64 * size**4) * f,
                                      offset=size[0] * f * (have @ slots) / onp.maximum(count, 1), own_torsion=have @ (onp.pi / 32 * size**4),
                                      cut=f, lean=lean(m.x_over_c))  # fmt: skip
                    else:
                        height = have @ size
                        density = (have @ (size * rho)) / onp.where(height > 0, height, 1.0)
                        member = _Cap(m.name, along(m.x_over_c), height, along(m.width) * f, m.material,
                                      onp.where(height > 0, density, rho[0]), m.side, cut=f, lean=lean(m.x_over_c))  # fmt: skip
                elif isinstance(m, _Web):
                    member = dataclasses.replace(m, x_over_c=along(m.x_over_c), thickness=along(m.thickness) * cut(m.x_over_c),
                                                 cut=cut(m.x_over_c), lean=lean(m.x_over_c))  # fmt: skip
                elif isinstance(m, _EdgeStock):
                    edge = 0.0 if m.where == "leading" else 1.0
                    member = dataclasses.replace(m, width=along(m.width) * cut(edge), cut=cut(edge), lean=lean(edge))
                elif isinstance(m, _Tube):
                    member = dataclasses.replace(m, x_over_c=along(m.x_over_c), cut=cut(m.x_over_c), lean=lean(m.x_over_c))
                else:
                    member = dataclasses.replace(m, thickness=along(m.thickness), chord=tuple(map(along, m.chord)))
                out.append(member)
            return out

        self._members = prepared(cut, lean)
        # The same members cut by streamwise planes at the same stations, for the walls along the span (`deflections()`):
        # the planes of the ribs, of which the plane of symmetry is one
        d_le = stack(per_station["d_le"])
        self._streamwise = (
            tuple(np.stack(weights[j], axis=-2) for j in range(2)) + tuple(stack(weights[j]) for j in (2, 3)),
            prepared(lambda x_over_c: np.sqrt(1 + (d_le + along(x_over_c) * d_chord) ** 2), lambda x_over_c: 1.0), d_le, d_chord,
        )
        self._kulfan = kulfan
        # The ribs' pitch at each station along the line [m] (streamwise ribs, so their distance along the span over
        # the cosine of the sweep), of the ribs' bay where it lies, by the values, as the planform's
        pitch = None
        stations = sorted({float(f) for f in ribs})
        if len(stations) > 1:
            bays_of_ribs = [(stations[k + 1] - stations[k]) * total for k in range(len(stations) - 1)]
            pitch = stack([pick(p, bays_of_ribs, stations) for p in probe]) / cos
        r = _section(kulfan, self.chord * cos, self._members, slopes=(d_le_n, d_chord_n, pitch))
        # Members with stiffness that no wall holds: the twist, GJ and shear center are then not the wing's, so they
        # raise an error (a number there would mislead, unsafely)
        self._unheld = None
        texts = []
        if r["without a path"]:
            names = r["without a path"]
            one = len(names) == 1
            texts.append(
                f"{', '.join(names)} {'has' if one else 'have'} stiffness along the span, but no wall or web that carries "
                f"shear reaches {'it' if one else 'them'}, so nothing holds {'it' if one else 'them'} in the section. Add a "
                f"`ShearWeb`, or a `Skin` whose stock has a `material`, where {'it lies' if one else 'they lie'}"
            )  # fmt: skip
        if texts:
            import warnings

            self._unheld = (
                f"The structure '{name}': " + "; and ".join(texts) + ". So the twist, GJ and the shear center of its "
                "sections are not those of the wing: `GJ`, `shear_center_x_over_c` and `margins()` raise this error; EI "
                "counts the member in full, and the mass stands."
            )  # fmt: skip
            warnings.warn(self._unheld, stacklevel=3)
        # Where the caps and covers are stacked thicker than the airfoil, no web fits between the caps, and the section's
        # walls cross: its GJ and shear center are then off (an optimizer that moved the shear center forward found
        # one: GJ 10% low, the shear center 2.8% of the chord ahead of a finite-element reference). Said at once, or at a
        # solution
        # A member with stiffness on an open wall (a film, a sheet on one side), such as Feather's carbon trailing-edge
        # strip: the wall hands its force on only over a length along the span, so near the root and where members end
        # the wing is softer than EI and twists less, and its caps and skins carry other forces (lane "walls": Feather's
        # tip bends 3.7 mm, not 2.5; its root's caps 20% off, one in sign). Said where the section without it has 10%
        # less EI (or more), at once or at a solution: below it (a wing of spruce caps and a web, balsa edges and film:
        # 6%), the margins near the root are off by up to that share, within the spread of the wood's own stiffness
        hung = r["hung"]
        if hung is not None:
            from aerosandbox.numpy._dispatch import check_at_solution

            names = hung["names"]

            def lagging(y, EI, without, force=None):
                share = onp.abs(1 - without / EI)
                k = int(onp.argmax(share))
                if not share.flat[k] > 0.1:
                    return None
                one = len(names) == 1
                y_, EI_, without_ = (float(onp.ravel(onp.broadcast_to(v, share.shape))[k]) for v in (y, EI, without))
                force_ = "" if force is None else (f", and {'its force' if one else 'their force'} there is "
                                                   f"{float(onp.ravel(onp.broadcast_to(force, share.shape))[k]):.0%} of the largest cap's")  # fmt: skip
                return (
                    f"The structure '{name}': its {', '.join(names)} {'hangs' if one else 'hang'} on an open wall, which "
                    f"passes {'its' if one else 'their'} force to the rest only over a length along the span. The sections "
                    f"count {'it' if one else 'them'} in full: at {y_:.3g} m along the spar, EI {EI_:.3g} N m^2, where "
                    f"without {'it' if one else 'them'} {without_:.3g}{force_}. So near the root and where members end, "
                    "the wing bends more than a beam of `EI`, the forces of its caps and skins (and their margins) are "
                    "off (the more, the larger that share; some may change sign), and it twists less than the sections say. The "
                    "walls along the span have this: `sections.deflections(loads).margins()` in place of `sections.margins()`, "
                    "and `deflections()` for the bending and twist; or close the wall there (a sheet or film on the other side "
                    "too, or a web at the member)."
                )  # fmt: skip

            check_at_solution(lagging, self.y, r["EI"], hung["EI"], *(() if hung["force"] is None else (hung["force"],)))
        webs = [(n[1], r[n]) for n in r if isinstance(n, tuple) and n[0] == "web" and n[2] == "h"]
        if webs:
            from aerosandbox.numpy._dispatch import check_at_solution

            def no_room(y, *heights):
                found = [(web, float(onp.min(h)), float(onp.ravel(onp.broadcast_to(y, onp.shape(h)))[onp.argmin(h)]))
                         for (web, _), h in zip(webs, heights) if onp.min(h) < 0]  # fmt: skip
                return None if not found else "; ".join(
                    f"The structure '{name}': its {web} has no room between the caps at {y_:.3g} m along the spar (they "
                    f"overlap by {-h * 1e3:.2g} mm): the caps and covers there are thicker than the airfoil, so the sections' "
                    "walls cross, and their GJ and shear center are off. Move the spar where the airfoil is thicker, or "
                    "hold the margins ('fits between the caps')" for web, h, y_ in found
                ) + "."  # fmt: skip

            check_at_solution(no_room, self.y, *[h for _, h in webs])
        stock = [(n[1], r[n], r["stock", n[1], "thickness"]) for n in r if isinstance(n, tuple) and n[0] == "stock" and n[2] == "room"]
        if stock:  # Edge stock thicker than the gap between the covers even where it comes nearest to fitting
            from aerosandbox.numpy._dispatch import check_at_solution

            def no_room_for_stock(y, *rooms):  # (Within a millionth of its thickness, as a solver holds its margin: fits)
                rooms, thicknesses = rooms[: len(stock)], rooms[len(stock) :]
                found = [(item, float(onp.min(g)), float(onp.ravel(onp.broadcast_to(y, onp.shape(g)))[onp.argmin(g)]))
                         for (item, _, _), g, t in zip(stock, rooms, thicknesses) if onp.any(g < -1e-6 * t)]  # fmt: skip
                return None if not found else "; ".join(
                    f"The structure '{name}': its {item} has no room between the covers at {y_:.3g} m along the spar: it "
                    f"is {-g * 1e3:.2g} mm thicker than the gap between them even where it comes nearest to "
                    "fitting, so the sections put it there, into the covers, and their stiffness and mass there are "
                    "off. Make the covers or the stock thinner there, or the airfoil thicker; in an optimization, hold "
                    "the margins ('fits between the covers')" for item, g, y_ in found
                ) + "."  # fmt: skip

            if all(np.library_of(g) is None for _, g, _ in stock):  # Numbers: an error (that section cannot be built)
                text = no_room_for_stock(self.y, *[onp.asarray(s[i], dtype=float) for i in (1, 2) for s in stock])
                if text:
                    raise ValueError(text)
            else:  # In an optimization a step may go there (a margin says by how much), and at a solution it warns
                check_at_solution(no_room_for_stock, self.y, *[s[i] for i in (1, 2) for s in stock])
        self._results = r
        self._chord_n = self.chord * cos  # The squeezed sections' chord, normal to the line
        self._line_offset = f0 * self._chord_n - r["x_shear_center"]  # [m] From the shear center aft to the line
        for key in ("EI", "EI_chordwise", "mass_per_length"):
            setattr(self, key, r[key])
        self.mass_x_over_c = r["x_cg"] / self._chord_n

    @property
    def GJ(self):
        """The torsional stiffness [N m^2], a torque over the twist per length along the line (..., n_stations)."""
        self._check_held()
        return self._results["GJ"]

    @property
    def shear_center_x_over_c(self):
        """Where a shear bends the section without twisting it, as a fraction of the chord (..., n_stations)."""
        self._check_held()
        return self._results["x_shear_center"] / self._chord_n

    def _check_held(self):
        if self._unheld is not None:
            raise ValueError(self._unheld)

    def _integral(self, f):
        """The integral of `f` (..., n_stations) along the line [per m], by Simpson's rule in each bay (f is smooth there)."""
        w = onp.ones(_PER_BAY + 1)
        w[1:-1:2], w[2:-1:2] = 4.0, 2.0
        total = 0.0
        for k in self._bays:
            total = total + (self.y[..., k[-1]] - self.y[..., k[0]]) / (3 * _PER_BAY) * (f[..., k] @ w)
        return total

    def mass(self):
        """The mass of the members along the span [kg], of both halves of a symmetric wing (the ribs are not in it)."""
        return self._mass_of(None)

    def _mass_of(self, name):
        """The mass of one member [kg] (None: of all), as `mass()`."""
        r = self._results
        m, mz = (r["mass_per_length"], r["mass_per_length"] * r["z_cg"]) if name is None else (r["mass", name], r["mass z", name])
        total = self._integral(m)
        if not self.symmetric:
            return total
        # Where the halves meet, the plane of symmetry ends each member: the wedge between it and the root station's plane,
        # -tan(dihedral) times the moment of the mass per span about the chord line there
        return 2 * (total - self._root_dihedral * mz[..., 0] / self.cos_sweep[..., 0])

    def _torque_about_shear_center(self, shear, torque):
        """
        Of a shear (up) at the line and a torque about it (nose up), the torque about the shear center (nose up), where
        the margins' rows take it, as a shear there twists the section not at all: a shear aft of it turns the nose down.
        """
        return torque - shear * self._line_offset

    def margins(self, loads: dict | None = None, *, bending_moment=0.0, shear=0.0, torque=0.0) -> "_Margins":
        """
        The margins of each member at the stations, under the loads that the structure must carry there (times a factor
        of safety, if any): `loads`, the dictionary of `get_spanwise_loads()` as it comes (either half; several load
        cases lead), as `deflections(loads)` takes it, each strip's force at its point turned to the line at each station
        (those outboard of the station's plane normal to the line); or, for loads of one's own, each at the stations
        (..., n_stations), its leading axes several load cases:
        `bending_moment` about the axis normal to the line in the wing's plane (positive bends the tip up), `shear`
        (positive up) and `torque` about the line itself (nose up), the line at the first `SparCap`'s x/c, where `y` runs
        (so a lift ahead of it, as at the quarter chord, twists the nose up). These are a beam's along the line, as
        `CantileverBeam(y=sections.y, ...)` gives them for a force per length along it: lift per span times
        `sections.cos_sweep`. A torque T_f about another line at x/c f, as `AeroelasticAnalysis` gives about its axis,
        is T_f + shear (f_line - f) c about this one, c = chord * cos_sweep the section's chord. The rows take it about the
        shear center themselves. It takes no bending fore and aft (drag, a launch's pull in the wing's plane), so
        checks none.

        `get_spanwise_loads()` gives its 'torque' and 'bending_moment' about the span and the x-axis, which are not the
        line's on a swept wing (at 30 degrees, the bending moment 14% low, the torque -7.39 N m where it is -0.12): give
        `loads` itself, which turns them. These margins are of plane sections: the quick check. Size with
        `deflections(loads).margins()`, the same rows by the walls' own strains. The two agree within 2% far from the
        root on a closed section whose skins are stiff in shear (metal, carbon); these can read wood skins about 20% low
        under loads spread along the span (the walls' shear lag); near the root and where members end, plane sections
        are off; on open walls the two differ by up to a factor of 2, and no shell model has checked either; on a swept
        wing, see `deflections(loads).margins()`. In an optimization, these cost about a tenth of those an iteration.

        Examples
        --------
        >>> from aerosandbox.structures import Material
        >>> sheet = mfg.Stock("balsa sheet 0.8 mm", "sheet", density=160, thickness=0.8e-3, material=Material(
        >>>     elastic_modulus=3.5e9, shear_modulus=0.15e9, density=160, axial_strength=12e6, shear_strength=1.5e6))
        >>> strip = mfg.Stock("carbon strip 0.3 x 3 mm", "strip", density=1550, thickness=0.3e-3, width=3e-3,
        >>>     material=Material(elastic_modulus=140e9, shear_modulus=5e9, density=1550, axial_strength=1.2e9,
        >>>                       shear_strength=50e6))
        >>> structure = mfg.WingStructure(items=[
        >>>     mfg.SparCap(0.3, [mfg.Layer(strip)]), mfg.ShearWeb(sheet), mfg.Skin(sheet, chord=(0, 0.31))])
        >>> loads = asb.VortexLatticeMethod(airplane, op_point).get_spanwise_loads(wing)
        >>> print(structure.sections(wing).margins(loads).sizing())
        """
        self._check_held()
        if loads is not None:
            if not all(isinstance(v, float) and v == 0.0 for v in (bending_moment, shear, torque)):
                raise ValueError("`margins()` takes `loads` of `get_spanwise_loads()`, or `bending_moment=`, `shear=` and "
                                 "`torque=` of one's own, not both.")  # fmt: skip
            from aerosandbox.structures._walls import line_loads

            bending_moment, shear, torque = line_loads(self, loads)
        return _Margins(self, bending_moment, shear, torque)

    def _walls_model(self):
        """The walls along the span (`_walls._Walls`), made once."""
        if getattr(self, "_walls_along", None) is None:
            from aerosandbox.structures._walls import _Walls

            self._check_held()
            kulfan, members, d_le, d_chord = self._streamwise
            section = _section(kulfan, self.chord, members, slopes=(d_le, d_chord, None))["section"]
            self._walls_along = _Walls(self, section, self._cut_at_root)
        return self._walls_along

    def deflections(self, loads: dict, *, load_factor=None):
        """
        How the wing bends and twists under loads, by a model of its walls along the span: each point of the section's
        walls warps along the span on its own, and each station's section is rigid in its plane. So the wing twists
        about where its root and its members make it, which is not the sections' shear center where a stiff member lies on
        an open wall, near a root that holds the warping, or where members end.

        Experimental: its names, arguments and results may change in any 5.x release.

        The walls' sections are the planes of the ribs, in the flight direction, rigid in their planes: the root is the
        plane of symmetry (the wing's first cross-section, where it is not symmetric), which holds every member but films
        and those named in `WingStructure(cut_at_root=)` from warping, and a kink of sweep has no approximation. Linear: small deflections, and the loads of the wing as it is drawn. Against a shell model with real ribs and
        Feather's own wall code (lane "walls", 2027-01-02): the twist within 5% on metal boxes with flat ribs (where ribs
        let the section distort, the wing twists up to 5% more than this), within 1% on Feather's film-covered wing;
        on wings whose ribs have no caps, the tails of the ribs bend with the film, which this model leaves out (check
        such a wing's flutter). The walls are linear between the sections' stations (four along each bay): on Feather's
        wing, within 0.1% of twice as many; on a wing of one bay, with its four elements, the divergence speed is 0.9%
        and the deflection 0.3% high, and a swept one's twist by bending 4% low.

        Its limits:

        - The sections are rigid in the ribs' streamwise planes at every station: swept 30 degrees, the skins' shear
          reads up to 25% high between the ribs, and beside a rib neither this nor `margins(loads)` reads it. Stations
          normal to the line, with an oblique root, are for a later release.
        - Open walls: their stresses are not checked against a shell model. Ribs without caps need a flutter check.
        - `divergence_margin()`, of the largest real part of the eigenvalues, has a kink where two of them meet, and a
          sizing may have several local optima: solve it from several starts.
        - `load_factor=` weighs the members only, not the ribs and hinge spars.
        - Flat ribs on metal boxes let the section distort: the twist and the divergence speed up to 5% off.
        - No bending fore and aft (drag, a launch's pull).

        Parameters
        ----------
        loads : dict
            What `get_spanwise_loads()` of an analysis gives for this wing (of `VortexLatticeMethod`, `LiftingLine`,
            `NonlinearLiftingLine`), as it comes, for one half of a symmetric wing (either): each strip's force
            'F_g_per_span' (..., N, 3) at its point 'x', 'y', 'z', over its 'width', and its 'torque_per_span' (..., N)
            about it. Several load cases lead, as in the analysis. The force along the line is left out. A point more
            than a chord off the wing (ahead, aft, beyond the tip) raises an error: those are loads of another wing.
        load_factor : float | array | None
            With a number n, the wing's structure weighs n times its weight too: n g times `mass_per_length`, down, at the
            sections' centers of gravity. Only the members of the sections weigh: not the ribs and hinge spars, which weigh
            what they do only as parts (`mfg.bill_of_materials()`): on the guide's glider 8.6 g beside its members' 36.4 g,
            with which an 8 g landing bends it 15% further and its lower skin's index is 13% higher; give them as strips
            of `loads`, their weight times n down at their centers. None (the default): the loads alone, which are the air's.

        Returns
        -------
        The deflections, each of shape (..., n_stations), the load cases first, at the stations `y` [m] along the line:
        `deflection` [m] up, normal to the wing; `twist` [rad], the nose-up change of the angle of the wing's chord in
        the flight direction, as `twist_deg`: the twist about the line times the cosine of its sweep, less the slope of
        `deflection` along the line times the sine; `forces`, each member's axial force [N] along its fibres, by name
        ("spar cap (upper)", "trailing edge", ...), tension positive. It prints the tip's deflection and twist, the line
        that these loads' lift twists the wing about (on a swept wing, whose bending twists it too, that may lie off the chord,
        as at -1.8 c on an aluminium D-box swept 30 degrees: then it says so instead), and each member's force at the root.
        `margins()` gives the members' margins under these loads, the rows of `margins()` here (members and modes,
        `constraints()`, `sizing()`), by the walls' own strains and shear flows: size with those, and take `margins(loads)`
        as the quick check (where the two differ, and by how much: `margins()` of the deflections). On a swept wing, the walls' sections are rigid in the ribs'
        streamwise planes, where a beam's bending distorts them: so open walls (no web closing the cell) twist under
        bending by more than the bend-twist of sweep. Under air loads, near the quarter chord, it is little (swept 30
        degrees, an open nose's tip twists within 3% of the same walls in planes normal to the line), but a load at its
        shear center, which twists a beam about its line not at all, twists it by three times the bend-twist. A cover's
        buckling is read where the walls' own strain along it makes its index largest, and strength also at the walls' own
        points.

        Where a point of the walls has no positive E A, or a wall element no positive length or G t (a cover of no
        thickness, or less), the walls have no
        stiffness that holds them: an error names the member and the station, with numbers, tensors, and at an `Opti`'s
        initial guess; a step of the solver there evaluates to NaN, which IPOPT takes back.
        """
        from aerosandbox.structures._walls import deflections

        return deflections(self, loads, load_factor)

    def divergence_margin(self, airplane, op_point):
        """
        How far the wing is from diverging at `op_point`: 1 - q / q_divergence, its dynamic pressure over the one at
        which the air loads that a twist makes outgrow the structure's stiffness against it. Hold it at least 0 with
        `opti.subject_to()`: one row. Above 1 where the air loads of every twist turn the wing back (all the
        eigenvalues below 0, see below).

        Experimental: its names, arguments and results may change in any 5.x release.

        The air loads are the vortex lattice's (`VortexLatticeMethod` of `airplane`, at the Mach number of `op_point`),
        linear in each strip's angle, as `AeroelasticAnalysis` takes them; inviscid, so on the safe side of airfoils at
        low Reynolds numbers, whose lift slope is smaller. The wing's stiffness is that of `deflections()`: the twist of its
        streamwise sections, to which a swept wing's bending adds. 1 / q_divergence is the largest real part of the
        eigenvalues of the feedback (the twist along the span per unit dynamic pressure that a twist makes), found from all of
        them by numbers wherever the margin is evaluated (at each iterate of an `Opti`), with exact derivatives by the
        implicit function theorem; so an eigenvalue larger in size, negative or complex, does not mislead it. It is as
        continuous as the eigenvalues: smooth, but where two of them trade the lead, and where two real ones meet, its
        derivative has no bound (there, the divergence speed of the wing itself jumps).

        Where a pair of complex eigenvalues leads, the wing does not diverge by them, and the margin, 1 - q times their
        real part, is on the safe side of the wing's own, that of its real eigenvalues alone: Feather's wing with its
        trailing-edge strip cut at the root reads -0.81 at 60 m/s, where its real eigenvalues give 0.20 (it diverges at 67
        m/s). A warning says so where that matters (the margin below 0, or at a solution of an `Opti` below 0.5) and the two
        differ by more than 0.02. Where the lead passes from such a pair to a real eigenvalue as the design changes, the
        margin need not grow with the stiffness, so a sizing may have several local optima: on that wing with a 1 mm
        leading-edge rod, at 47.6 m/s, the margin is 0.040 with a D-box skin of 0.30 mm, -0.047 with 0.46 mm and 0.065
        with 0.57 mm: a skin of 0.30 mm holds it, but from starts of 0.51 and 0.63 mm a sizing ends at 0.50 mm,
        heavier, and from 0.57 and 0.74 mm at 0.30 mm. Solve such a sizing from several starts
        (`opti.solve_multistart()`). Only symmetric deflections: not roll or ailerons.

        Parameters
        ----------
        airplane : Airplane
            The airplane, with this wing among its `wings`.
        op_point : OperatingPoint
            Where: its dynamic pressure and Mach number (a batch of them gives a batch of margins).

        Returns
        -------
        The margin (...,) [-], of the batch of `op_point`.
        """
        from aerosandbox.structures._walls import divergence_margin

        return divergence_margin(self, airplane, op_point)


def _buckled(row: dict, M, V, T, steps: int = 3):
    """
    The index of a cover's buckling (the row of `_BuiltUp._buckling()`) under loads M, V, T (..., n_stations), at points
    of its pieces (..., n_stations, n): their ends, and where it is largest along them, by Newton's method up the index
    (each step by its slope over the size of its curvature, at most `_MOST`: Newton's step near a maximum; with
    derivatives through the steps) from `_HILLS`, evenly along each piece (the row's `starts` in place of them, if any:
    of the walls' strain along the span, each of its points), and from the pieces' inflections. No choice
    is held but the number of inflections: each hill of the index lies within reach of a start, wherever the design moves
    it (a start held where the values had a peak missed one that the optimizer found: 2.3% over the rows).
    """
    m, v, t = (np.asarray(x)[..., None, None] for x in (M, V, T))
    critical = np.asarray(row["shear_critical"])[..., None, None]
    zero = row["zero"] + 0 * (m + v + t)

    def index(theta):
        compression, compression_critical, shear, torque = row["at"](theta)
        return m * compression / compression_critical + ((v * shear + t * torque) / critical) ** 2

    theta = zero + (_HILLS if row.get("starts") is None else row["starts"])  # (The walls' strain: from each of its points)
    if row["inflections"] is not None:  # And its inflections, where a narrow peak may be
        theta = np.concatenate([theta + 0 * zero, row["inflections"] + 0 * zero], axis=-1)
    for _ in range(steps):
        rho1, rho2, shear, shear1, shear2, torque = row["at"](theta + zero, slopes=True)
        tau = v * shear + t * torque
        slope = m * rho1 + 2 * tau * v * shear1 / critical**2
        curvature = m * rho2 + 2 * ((v * shear1) ** 2 + tau * v * shear2) / critical**2
        step = slope / np.sqrt(curvature**2 + (slope / _MOST) ** 2 + 1e-24)  # Newton's near a maximum, at most _MOST
        theta = np.fmin(np.fmax(theta + step, 0.0), onp.pi)
    found = index(np.concatenate([zero + onp.array([0.0, onp.pi]), theta + zero], axis=-1))
    return np.concatenate([found[..., i, :] for i in range(np.shape(found)[-2])], axis=-1)


class _Margins:
    """
    The margins of a structure's members along the span, under loads (see `_Sections.margins()`): for each mode of each
    member, its failure index, its demand over its capacity, at each station (..., n_stations), which must be at most 1.
    Modes whose demand has a sign (strength in tension and in compression, shear of either sign, on each face) give each
    case, stacked on a first axis; modes read at several points of a member (the corners of a cap, the points of a
    cover) have an axis of points last.
    """

    def __init__(self, sections: _Sections, M, V, T, rows=None):
        self.name = sections.name
        self.y = sections.y
        self.rows: list[dict] = []
        self._held: list = []  # What `constraints()` holds at most 1, of each row: the two-sided modes as squares
        # (The walls along the span give their own `rows`, of their own loads)
        T = sections._torque_about_shear_center(V, T) if rows is None else T
        for row in sections._results["margins"] if rows is None else rows:
            mode = row["mode"]
            m, v, t = (np.asarray(x)[..., None] if row.get("points") else x for x in (M, V, T))
            if mode == "strength":  # Between the compression strength C and the tension strength T: (s - (T - C) / 2)^2 <= ((T + C) / 2)^2
                stress = m * row["stress"]
                index, signs = np.stack(np.broadcast_arrays(stress / row["tension"], -stress / row["compression"]), axis=0), True
                held = ((2 * stress - row["tension"] + row["compression"]) / (row["tension"] + row["compression"])) ** 2
            elif mode == "shear strength":  # On each face, tau^2 <= strength^2
                taus = [(v * row["shear"] + t * torque) / row["strength"] for torque in row["torque"]]
                index, signs = np.stack(np.broadcast_arrays(*[s * tau for tau in taus for s in (1, -1)]), axis=0), True
                held = np.stack(np.broadcast_arrays(*[tau**2 for tau in taus]), axis=0) if len(taus) > 1 else taus[0] ** 2
            elif mode == "buckling on the web":
                index, signs = m * row["force"] / row["critical"], False
            elif mode in ("fits between the caps", "fits between the covers"):
                index, signs = 1 - row["room"] / row["depth"], False
            elif "at" in row:  # A cover's buckling: where it is largest for these loads
                index, signs = _buckled(row, M, V, T), False
            else:  # Buckling: compression, bending in its plane and shear together (NASA TN D-8257, Eq. 28)
                tau = v * row["shear"] + t * row["torque"]
                index = m * row["compression"] / row["critical"] + (tau / row["shear_critical"]) ** 2
                if "bending" in row:
                    index = index + (m * row["bending"] / row["bending_critical"]) ** 2
                signs = False
            self.rows.append(dict(member=row["member"], mode=mode, source=row["source"], failure_index=index, signs=signs,
                                  points=bool(row.get("points"))))  # fmt: skip
            self._held.append(held if signs else index)

    def constraints(self) -> dict:
        """
        The constraints that the margins hold, by name ("<structure>: <member> <mode>"), for `opti.subject_to()`: each
        (1 - r) / sqrt(1 + r^2) >= 0 of the failure index r, a form bounded where r is large or small; of a mode whose
        demand has a sign, one for both signs, of r the square of the demand over its capacity (counted from the middle
        of the capacities, where they differ).
        """
        return {f"{self.name}: {row['member']} {row['mode']}": (1 - r) / np.sqrt(1 + r**2) >= 0
                for row, r in zip(self.rows, self._held)}  # fmt: skip

    def sizing(self) -> "_Sizing":
        """
        What sizes each member (of numbers, such as `sol(margins)`): a list of one row for each member, of its mode with
        the largest failure index, as a dictionary: "member", "mode", "failure_index", "y" (where along the line [m]),
        "case" (the index of the load case, of the loads' leading axes) and "source". It prints as a table.
        """
        rows = _Sizing(self.name)
        by_member: dict[str, list] = {}
        for row in self.rows:
            index = onp.asarray(row["failure_index"], dtype=float)
            if row["points"]:  # The worst point
                index = index.max(axis=-1)
            if row["signs"]:  # The worse sign
                index = index.max(axis=0)
            y = onp.broadcast_to(onp.asarray(self.y, dtype=float), index.shape)
            k = int(onp.nanargmax(index))
            case = onp.unravel_index(k, index.shape)[:-1]
            by_member.setdefault(row["member"], []).append((float(index.flat[k]), round(float(y.flat[k]), 6) + 0.0, case, row))
        for member, found in by_member.items():
            r, y, case, row = max(found, key=lambda f: f[0])
            rows.append(dict(member=member, mode=row["mode"], failure_index=r, y=y,
                             case=tuple(int(i) for i in case), source=row["source"]))  # fmt: skip
        return rows

    def __repr__(self) -> str:
        return f"Margins of the structure '{self.name}' ({len(self.rows)} modes)"


class _Sizing(list):
    """The rows of `_Margins.sizing()`, which print as a table."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name

    def __str__(self) -> str:
        lines = [f"What sizes each member of the structure '{self.name}': its mode of the largest failure index, where:"]
        width = max((len(row["member"]) for row in self), default=0)
        modes = max((len(row["mode"]) for row in self), default=0)
        for row in self:
            where = f"y = {row['y']:.3f} m" + (f", load case {row['case']}" if row["case"] else "")
            lines.append(f"  {row['member']:<{width}}  {row['mode']:<{modes}}  {row['failure_index']:5.2f} of its "
                         f"capacity at {where} ({row['source']})")  # fmt: skip
        return "\n".join(lines)

    __repr__ = __str__
