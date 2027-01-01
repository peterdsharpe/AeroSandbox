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
    film: bool = False  # A covering film: a wall where its stock has a material, too soft to make a flange follow at once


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


@dataclass(eq=False)
class _Web:
    """A shear web at x/c `x_over_c`, between the caps there (else the covers' insides), `thickness` thick."""

    name: str
    x_over_c: Any
    thickness: Any
    material: Any
    density: Any
    grain_deg: float = 90.0


@dataclass(eq=False)
class _EdgeStock:
    """Leading- or trailing-edge stock: `width` along the chord, `thickness` across, against the covers at the edge."""

    name: str
    width: Any
    thickness: Any
    material: Any
    density: Any
    where: Literal["leading", "trailing"] = "leading"


@dataclass(eq=False)
class _Tube:
    """A rod or tube at x/c `x_over_c`, centered between the covers' insides."""

    name: str
    x_over_c: Any
    diameter: Any
    inner_diameter: Any
    material: Any
    density: Any
    stretch: Any = 1.0  # Its area and moments in the section, of a tube that crosses it at an angle (1 / cos)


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
    x (1 - x)^(n + 1.5) + slope * x. Returns the matrices (3, n + 1, n + 2) that give the coefficients (ascending) of P,
    P' and P'' from the weights.
    """
    from scipy.special import comb

    M = onp.zeros((n + 2, n + 1))
    for i in range(n + 1):
        m = n - i + 1  # (1 - x)^m
        for j in range(m + 1):
            M[i + j, i] = comb(n, i) * comb(m, j) * (-1) ** j
    D = onp.diag(onp.arange(1.0, n + 2), 1)  # Of p', from p's coefficients
    return onp.stack([(onp.linalg.matrix_power(D, k) @ M).T for k in range(3)])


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
        # Coefficients of P, P', P'' of each side (..., 3, n + 2)
        self.P = {side: np.stack([w @ M[k] for k in range(3)], axis=-2) for side, w in (("upper", upper_weights), ("lower", lower_weights))}
        self.leading_edge_weight = leading_edge_weight
        self.TE_thickness = TE_thickness

    def at(self, x, upper: onp.ndarray):
        """
        At x/c `x` (..., P, G), strictly between 0 and 1, on the upper side where `upper` (P,) is True: z, z', z''
        (..., P, G). The leading axes of x broadcast against the stations' (those of the weights).
        """
        K = self.n + 2
        coefficients = np.where(upper[:, None, None], self.P["upper"][..., None, :, :], self.P["lower"][..., None, :, :])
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
        return z, dz, ddz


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

    def __init__(self, surface: _Surface, chord, members: list, *, n_points: int = 8, buckled=(), decisions=None, slopes=None):
        self.surface, self.chord, self.members = surface, chord, list(members)
        # Along the span, per length: the leading edge's move aft and the chord's change, (...,) each, and the pitch of
        # the ribs [m] (None: none); None: straight, without ribs
        self.slopes = slopes
        self.pitch = None if slopes is None or len(slopes) < 3 else slopes[2]
        self.buckled = set(buckled)  # Names of members left out of the stiffness of `ultimate` (a buckled skin)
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
        if self.slopes is not None:
            d_le, d_chord = (np.asarray(v)[..., None, None] for v in self.slopes[:2])
            self.cut = np.sqrt(1 + (self.nx * (d_le + x * d_chord) + self.nz * z * d_chord) ** 2)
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

    def _at_depth(self, depth):
        """Points (X, Z) and arc weights ds [m] of a line `depth` (..., P) inside the surface."""
        d = depth[..., None]
        ds = self.dL * np.asarray(self.chord)[..., None, None] + self.sign * d * self.turn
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
        ultimate = dict(EA=0.0, EQx=0.0, EQz=0.0, EIxx=0.0, EIzz=0.0, EIxz=0.0)
        self.masses: dict = {}  # Mass per length of each member, by name
        self.mass_x: dict = {}  # Its moment about the leading edge, along the chord
        self.mass_z: dict = {}  # And about the chord line
        stiff: list = []  # The members that carry load

        def add(E, rho, A, X, Z, Izz=0.0, Ixx=0.0, axes=None, name=""):
            s = (lambda v: np.sum(v, axis=axes)) if axes else (lambda v: v)
            AX, AZ = A * X, A * Z
            mass = s(rho * A)
            sums["m"] = sums["m"] + mass
            self.masses[name] = self.masses.get(name, 0.0) + mass
            self.mass_x[name] = self.mass_x.get(name, 0.0) + s(rho * AX)
            self.mass_z[name] = self.mass_z.get(name, 0.0) + s(rho * AZ)
            sums["mx"] = sums["mx"] + s(rho * AX)
            sums["mz"] = sums["mz"] + s(rho * AZ)
            if E is None:
                return
            stiff.append(name)
            terms = dict(EA=E * s(A), EQx=E * s(AX), EQz=E * s(AZ), EIxx=E * (s(AX * X) + Ixx), EIzz=E * (s(AZ * Z) + Izz),
                         EIxz=E * s(AX * Z))
            for key, value in terms.items():
                sums[key] = sums[key] + value
                if name not in self.buckled:
                    ultimate[key] = ultimate[key] + value

        self._layers = []  # Each cover: X, Z, ds, t (..., P, G), E, G
        for k, cover in enumerate(self.covers):
            X, Z, ds = self._at_depth(self.depth[k])
            t = np.asarray(cover.thickness)[..., None, None] * self.mask[k][:, None]
            E, G = _rotated(cover.material, cover.grain_deg) if cover.material is not None else (None, None)
            add(E, np.asarray(cover.density)[..., None, None], t * ds * self.cut, X, Z, axes=(-2, -1), name=cover.name)
            self._layers.append((X, Z, ds, t, E, G))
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
                add(E, cap.density, A, X, Z, own * cos2 + own_chordwise * sin2, own_chordwise * cos2 + own * sin2, name=cap.name)
                self._caps[id(cap), side] = dict(X=X, Z=Z, A=A, E=E, inner=Z - s * h / 2 * np.sqrt(cos2), h=h, w=w, own=own)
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
            add(E, web.density, A, Xw, (top + bottom) / 2, t * h**3 / 12, A * t**2 / 12, name=web.name)
            if web.material is None:  # Its mass only: no path for shear
                continue
            self._webs.append(dict(web=web, X=Xw, top=top, bottom=bottom, h=h, t=t, E=E, G=G))
        self._stock: list[dict[str, Any]] = []
        for item in self.edges_stock:
            leading = item.where == "leading"
            c = np.asarray(self.chord)
            w, t = np.asarray(item.width), np.asarray(item.thickness)
            X, Z = self._edge_stock_center(leading, w, t)
            A = w * t
            E = None if item.material is None else item.material.elastic_modulus
            add(E, item.density, A, X, Z, A * t**2 / 12, A * w**2 / 12, name=item.name)
            self._stock.append(dict(item=item, X=X, Z=Z, A=A, E=E))
        self._tubes: list[dict[str, Any]] = []
        for tube in self.tubes:
            zu = self._point("upper", tube.x_over_c, self._inside_at("upper", tube.x_over_c))[1]
            zl = self._point("lower", tube.x_over_c, self._inside_at("lower", tube.x_over_c))[1]
            D, d = np.asarray(tube.diameter), np.asarray(tube.inner_diameter)
            A = onp.pi / 4 * (D**2 - d**2) * tube.stretch
            I = onp.pi / 64 * (D**4 - d**4) * tube.stretch
            X = np.asarray(self.chord) * np.asarray(tube.x_over_c)
            E = None if tube.material is None else tube.material.elastic_modulus
            add(E, tube.density, A, X, (zu + zl) / 2, I, I, name=tube.name)
            if tube.material is not None:
                self._tubes.append(dict(tube=tube, G=tube.material.shear_modulus, J=onp.pi / 32 * (D**4 - d**4), room=zu - zl - D))
        self.x_cg, self.z_cg = sums["mx"] / sums["m"], sums["mz"] / sums["m"]
        if not stiff:  # No member that carries load (film only): its mass
            zero = 0 * sums["m"]
            sums.update(EA=zero + 1, EQx=self.x_cg, EQz=self.z_cg, EIxx=self.x_cg**2, EIzz=self.z_cg**2, EIxz=self.x_cg * self.z_cg)
            ultimate.update({k: v for k, v in sums.items() if k in ultimate})
        self.stiff = bool(stiff)
        self.EA = sums["EA"] if stiff else 0 * sums["m"]
        EA = sums["EA"]
        self.x_na, self.z_na = sums["EQx"] / EA, sums["EQz"] / EA
        self.EI = sums["EIzz"] - sums["EQz"] ** 2 / EA
        self.EI_chordwise = sums["EIxx"] - sums["EQx"] ** 2 / EA
        self.EI_product = sums["EIxz"] - sums["EQx"] * sums["EQz"] / EA
        self.mass_per_length = sums["m"]
        u = ultimate
        self.ultimate = dict(EA=u["EA"], x_na=u["EQx"] / u["EA"], z_na=u["EQz"] / u["EA"],
                             EI=u["EIzz"] - u["EQz"] ** 2 / u["EA"], EI_chordwise=u["EIxx"] - u["EQx"] ** 2 / u["EA"],
                             EI_product=u["EIxz"] - u["EQx"] * u["EQz"] / u["EA"])  # fmt: skip

    def _edge_stock_center(self, leading: bool, w, t, steps: int = 5):
        """
        The center (X, Z) [m] of edge stock `w` wide and `t` thick, as far forward (aft) as it fits between the covers'
        insides, centered between them at its center, as the parts: its face where the gap there, less what its center's
        middle lies off the face's (to the side held), is t. By Newton's method from the gap's own form at the edge (in
        sqrt(x/c) at the nose, where it is linear).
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

        if leading:  # x = s^2, the gap about c (w_upper - w_lower) s there
            P = self.surface.P
            s = (t + du + dl) / (c * (P["upper"][..., 0, 0] - P["lower"][..., 0, 0]))
            for _ in range(steps):
                g, slope, X = misfit(s**2)
                s = s - g / (2 * s * slope)
            x = s**2
        else:
            x = 1.0 + 0 * c
            for _ in range(steps):
                g, slope, X = misfit(x)
                x = x - g / slope
        X = insides(x)[0] + toward * w / 2
        return X, insides(x + toward * w / (2 * c))[2]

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
            for k, (X, Z, ds, t, E, G) in enumerate(self._layers):
                if G is not None:
                    Gt = Gt + G * t[..., p, 0]
                    weighted = weighted + G * t[..., p, 0] * self.depth[k][..., p]
            depth = weighted / Gt
            d = depth[..., None]
            walls["ds"] = self.dL[..., p, :] * np.asarray(self.chord)[..., None, None] + self.sign[p] * d * self.turn[..., p, :]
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
            running["walls"] = -((g / weights) @ S.T)  # (..., Ew, G)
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
        booms += [(self.nodes.get(("nose",) if s["item"].where == "leading" else ("tail",)), s) for s in self._stock]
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
            end = ("nose",) if stock["item"].where == "leading" else ("tail",)
            if stock["E"] is not None and (self._walls is None or end not in self.nodes):
                names.append(stock["item"].name)
        return names

    def _held_by_films(self) -> list[str]:
        """The members with stiffness along the span whose walls that carry shear, where they are joined, are all films."""
        films = [
            all(c.film for k, c in enumerate(self.covers) if self.mask[k, p] and c.material is not None) for p in self.wall_pieces
        ]  # fmt: skip
        webs = {k for pair in self.web_nodes for k in pair}

        def on_films(node) -> bool:
            walls = [films[e] for e, pair in enumerate(self.edge_nodes) if node in pair]
            return node is not None and node not in webs and bool(walls) and all(walls)

        names = []
        for (i, side), cap in self._caps.items():
            if cap["E"] is not None and on_films(self._node_of(side, self._cap_of[i].x_over_c)):
                names.append(self._cap_of[i].name + ("" if self._cap_of[i].side != "both" else f" ({side})"))
        for stock in self._stock:
            node = self.nodes.get(("nose",) if stock["item"].where == "leading" else ("tail",))
            if stock["E"] is not None and on_films(node):
                names.append(stock["item"].name)
        return names

    def _margin_data(self, out: dict) -> list[dict]:
        """
        What the margins need, per unit load at each station: for each mode of each member, its demand per unit
        bending moment (positive bends the tip up), shear (up, through the shear center) and torque (nose up, about the
        shear center) [Pa per N m, N, N m], or its force, and its capacity; see `_Margins`. Also the crests of the
        covers, which `out` gets.
        """
        from aerosandbox.structures.sections import Material

        det = self.EI * self.EI_chordwise - self.EI_product**2

        def strain(X, Z):  # Along the span, per unit bending moment: compression above the neutral axis
            return -(self.EI_chordwise * (Z - self.z_na) - self.EI_product * (X - self.x_na)) / det

        flows, twist = getattr(self, "_unit_flows", None), self._twist_flows
        rows: list[dict] = []
        n_walls = len(self.wall_pieces)
        for (i, side), cap in self._caps.items():
            member = self._cap_of[i]
            if cap["E"] is None:
                continue
            s = 1.0 if side == "upper" else -1.0
            name = member.name + ("" if member.side != "both" else f" ({side})")
            rows.append(dict(member=name, mode="strength", source="beam theory", side=s,
                             stress=cap["E"] * strain(cap["X"], cap["Z"] + s * cap["h"] / 2), strength=member.material.axial_strength))
            w = self._web_of_cap.get((i, side))
            if w is not None:  # Its buckling into the web: a beam on an elastic foundation
                web = self._webs[w]
                E_vertical = _turned(web["web"].material, web["web"].grain_deg).transverse_modulus
                k = E_vertical * web["t"] / (web["h"] / 2)  # The foundation's modulus: the web's half-height [N/m^2]
                rows.append(dict(member=name, mode="buckling on the web", source="Hetenyi, Beams on Elastic Foundation (1946)",
                                 side=s, force=-cap["E"] * cap["A"] * strain(cap["X"], cap["Z"]),
                                 critical=2 * np.sqrt(k * cap["E"] * cap["own"])))  # fmt: skip
        for k, web in enumerate(self._webs):
            q_V = 0.0 if flows is None else flows["q"][..., n_walls + k] + flows["running"]["mid_web"][k]
            q_T = 0.0 if twist is None else twist[..., n_walls + k] / self.GJ
            material = _turned(web["web"].material, web["web"].grain_deg)
            shear_critical = self._panel(material, web["h"], web["t"], compression=False)[1]
            name = web["web"].name
            rows.append(dict(member=name, mode="shear strength", source="thin-walled shear flow", shear=q_V / web["t"],
                             torque=q_T / web["t"], strength=web["web"].material.shear_strength))
            rows.append(dict(member=name, mode="shear buckling", source="long plate, NASA TN D-8257 (1976)",
                             shear=q_V / web["t"], torque=q_T / web["t"], strength=shear_critical))
            depth = self._point("upper", web["web"].x_over_c, 0.0)[1] - self._point("lower", web["web"].x_over_c, 0.0)[1]
            rows.append(dict(member=name, mode="fits between the caps", source="geometry", room=web["h"], depth=depth))
        for k, cover in enumerate(self.covers):
            for side in _sides(cover.side):
                if cover.material is None:
                    continue
                p, g = self._crest_point(k, side)
                X, Z, ds, t, E, G = self._layers[k]
                out["crest", cover.name, side] = Z[..., p, g]
                s = 1.0 if side == "upper" else -1.0
                name = cover.name + ("" if cover.side != "both" else f" ({side})")
                thickness = np.asarray(cover.thickness)
                stress = E * strain(X[..., p, g], Z[..., p, g])
                rows.append(dict(member=name, mode="strength", source="beam theory", side=s, stress=stress,
                                 strength=cover.material.axial_strength))
                # Buckling between its edges on this side and between the ribs, curved at the crest (Bruhn C9:
                # 0.3 of the orthotropic cylinder's stress, for imperfections), in compression and shear together
                here = [q for q, (sd, _) in enumerate(self.pieces) if sd == side and self.mask[k, q]]
                width = np.sum(np.sum(ds[..., here, :], axis=-1), axis=-1)
                material = _turned(cover.material, cover.grain_deg)
                compression_critical, shear_critical = self._panel(material, width, thickness)
                _, dz, ddz = self.surface.at(self.x[..., p : p + 1, g : g + 1], self.is_upper[p : p + 1])
                radius = np.asarray(self.chord) * (1 + dz[..., 0, 0] ** 2) ** 1.5 / np.abs(ddz[..., 0, 0])
                curved = 0.3 * thickness / radius * np.sqrt(material.elastic_modulus * material.transverse_modulus / 3)
                j = self.wall_pieces.index(p) if p in self.wall_pieces else None
                q_V = 0.0 if flows is None or j is None else flows["q"][..., j] + flows["running"]["walls"][..., j, g]
                q_T = 0.0 if twist is None or j is None else twist[..., j] / self.GJ
                rows.append(dict(member=name, mode="buckling", source="long plate, NASA TN D-8257 (1976); Bruhn C9", side=s,
                                 stress=stress, critical=compression_critical + curved, shear=q_V / thickness,
                                 torque=q_T / thickness, shear_critical=shear_critical))  # fmt: skip
        return rows

    def _panel(self, material, width, thickness, compression: bool = True) -> tuple:
        """
        The stresses [Pa] at which a panel of a sheet buckles, between the ribs (`pitch` apart along the span; None: far
        apart) and `width` across, simply supported, of a `material` whose elastic modulus is along the span: in
        compression along the span, in whole half-waves m between the ribs (Timoshenko and Gere, Theory of Elastic
        Stability, 2nd ed., section 9.11, orthotropic; m the least's at the start, held), and in shear, as the long plate
        of its shorter side (NASA TN D-8257 (1976)), also held.
        """
        a = self.pitch
        long_plate = material._get_plate_buckling_stresses(width=width, thickness=thickness)
        if a is None:
            return long_plate["compression"], long_plate["shear"]
        nu2 = material._poissons_ratio_squared
        Q11, Q22 = material.elastic_modulus / (1 - nu2), material.transverse_modulus / (1 - nu2)
        Q3 = material.poissons_ratio * Q22 + 2 * material.shear_modulus

        def stress(m):
            return onp.pi**2 * thickness**2 / 12 * (Q11 * (m / a) ** 2 + 2 * Q3 / width**2 + Q22 * (a / m) ** 2 / width**4)

        values = _values

        def least():  # At each station, of the values
            a_, w_ = onp.broadcast_arrays(values(a), values(width))
            m = onp.arange(1, 65).reshape(-1, *[1] * a_.ndim)
            best = onp.argmin(Q11 * (m / a_) ** 2 + 2 * Q3 / w_**2 + Q22 * (a_ / m) ** 2 / w_**4, axis=0) + 1
            return tuple(best.ravel().tolist()), best.shape

        def shorter():  # Whether the width is the shorter side, at each station
            a_, w_ = onp.broadcast_arrays(values(a), values(width))
            return tuple((w_ <= a_).ravel().tolist()), a_.shape

        if compression:
            m, shape = self._decide(least)
            compression = stress(onp.reshape(onp.array(m, dtype=float), shape))
        narrow, shape = self._decide(shorter)
        narrow = onp.reshape(onp.array(narrow, dtype=bool), shape)
        if narrow.all():
            return compression, long_plate["shear"]
        from aerosandbox.structures.sections import Material

        across = Material(material.transverse_modulus, material.shear_modulus, material.density, material.axial_strength,
                          material.shear_strength, transverse_modulus=material.elastic_modulus,
                          poissons_ratio=material.poissons_ratio * material.transverse_modulus / material.elastic_modulus)  # fmt: skip
        return compression, np.where(narrow, long_plate["shear"], across._get_plate_buckling_stresses(width=a, thickness=thickness)["shear"])

    def _crest_point(self, k: int, side: str) -> tuple[int, int]:
        """The point (piece, Gauss point) of cover k's mid-line on a side farthest from the neutral axis (chosen with the values)."""
        Z = self._layers[k][1]
        pieces = [p for p, (s, _) in enumerate(self.pieces) if s == side and self.mask[k, p]]
        sign = 1.0 if side == "upper" else -1.0
        flat = np.reshape(Z[..., pieces, :], (*np.shape(Z)[:-2], -1))

        def choose():
            values = _values(flat)
            return int(onp.argmax(sign * onp.reshape(values, (-1, values.shape[-1])).mean(axis=0)))

        i = self._decide(choose)
        return pieces[i // self.n_points], i % self.n_points

    def _crest(self, k: int, side: str):
        """The height of cover k's mid-line [m] at its point on a side farthest from the neutral axis."""
        p, g = self._crest_point(k, side)
        return self._layers[k][1][..., p, g]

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
    out["held by films"] = tuple(s._held_by_films()) if s._walls is not None else ()
    # The graph of the walls that carry shear, for models along the span (private): the nodes of each wall piece and
    # web, their mid-lines, G t and flexibilities, the nodes' places, and the members with stiffness at the nodes
    out["walls"] = dict(
        wall_nodes=s.edge_nodes, web_nodes=s.web_nodes, walls=s._walls, webs=s._webs,
        booms=[dict(member=s._cap_of[i].name, side=side, node=s._node_of(side, s._cap_of[i].x_over_c) if s._walls is not None else None,
                    EA=None if c["E"] is None else c["E"] * c["A"], X=c["X"], Z=c["Z"]) for (i, side), c in s._caps.items()],
    )  # fmt: skip
    out.update({("ultimate", k): v for k, v in s.ultimate.items()})
    out.update({("mass", k): v for k, v in s.masses.items()})
    out.update({("mass x", k): v for k, v in s.mass_x.items()})
    out.update({("mass z", k): v for k, v in s.mass_z.items()})
    for (i, side), cap in s._caps.items():
        for q in ("X", "Z", "A", "h", "inner"):
            out["cap", s._cap_of[i].name, side, q] = cap[q]
    for w in s._webs:
        for q in ("h", "top", "bottom"):
            out["web", w["web"].name, q] = w[q]
    out["margins"] = s._margin_data(out)
    return out


def _discrete(choice):
    """The choices without the values they were made by (numbers that are not whole)."""
    if isinstance(choice, tuple):
        return tuple(_discrete(c) for c in choice)
    return None if isinstance(choice, float) else choice


def _section(kulfan: tuple, chord, members: list, *, n_points: int = 8, buckled=(), slopes=None) -> dict:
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
        s = _BuiltUp(surface, chord, members, n_points=n_points, buckled=buckled, slopes=slopes)
        return _results(s)

    def decide(*values):
        # The same section of numbers, the unknowns' values in their places
        given = {id(x): onp.asarray(v, dtype=float) for x, v in zip(unknown, values)}
        put = lambda x: given.get(id(x), x)
        twin_members = [
            dataclasses.replace(m, **{
                f: tuple(map(put, v)) if isinstance(v, tuple) else put(v)
                for f in m.__dataclass_fields__ for v in [getattr(m, f)]
            })
            for m in members
        ]  # fmt: skip
        with onp.errstate(all="ignore"):
            twin = _BuiltUp(_Surface(*map(put, kulfan)), put(chord), twin_members, n_points=n_points, buckled=buckled,
                            slopes=None if slopes is None else tuple(map(put, slopes)))
            _results(twin)
        return _discrete(tuple(twin.decisions))

    decisions = hold(decide, *unknown, message="where the members of a wing's section lie along its chord")
    return _results(_BuiltUp(surface, chord, members, n_points=n_points, buckled=buckled, decisions=decisions, slopes=slopes))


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
    return hold(decide, *[values[k] for k in unknown], message=message)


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
    x_cg: Any

    def __init__(self, wing, members: list, name: str = "structure", ribs=()):
        self.name = name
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
        breaks = eta_x + [s.layers[k][1] for s, k in ends]
        groups = _held_order(breaks, f"the order of the cross-sections and the ends of the layers of the structure '{name}' along the span")
        group_of = {k: g for g, members_ in enumerate(groups) for k in members_}
        n_x = len(xsecs)
        place = [breaks[min(g, key=lambda k: (k >= n_x, k))] for g in groups]  # A cross-section's place where one is there
        # Stations: along each bay between consecutive breaks; where a layer ends, one station with it and one without
        eta, bay_of, present = [], [], []
        self._bays: list[list[int]] = []  # The stations of each bay, from its start
        for g in range(len(groups) - 1):
            a, b = place[g], place[g + 1]
            k = max(i for i in range(n_x - 1) if group_of[i] <= g)  # Its bay of the planform
            here = tuple(group_of[n_x + j] >= g + 1 for j in range(len(ends)))
            self._bays.append([])
            for i in range(_PER_BAY + 1):
                if i == 0 and present and present[-1] == here:  # The same stack as the last station of the bay before
                    self._bays[-1].append(len(eta) - 1)
                    continue
                self._bays[-1].append(len(eta))
                eta.append(a + (b - a) * (i / _PER_BAY))
                bay_of.append(k)
                present.append(here)
        self._present = onp.array(present, dtype=bool).reshape(len(eta), len(ends))
        # The planform at each station: chord, leading edge, Kulfan parameters (linear in each bay), and the slope along
        # the span of a line at x/c f: (dx_le + f dc) / dl
        stack = lambda values: np.stack([v + 0 * total for v in values], axis=-1)  # noqa: E731
        kulfans = [_kulfan_of(xs.airfoil) for xs in xsecs]
        if len({int(np.shape(kf[0])[-1]) for kf in kulfans} | {int(np.shape(kf[1])[-1]) for kf in kulfans}) > 1:
            raise ValueError(f"The airfoils of the wing '{wing.name}' need as many Kulfan weights each, for its sections.")
        chord, d_le, d_chord, kulfan, le = [], [], [], [[], [], [], []], []
        for e, k in zip(eta, bay_of):
            v = (e - eta_x[k]) / (eta_x[k + 1] - eta_x[k])
            c0, c1 = xsecs[k].chord, xsecs[k + 1].chord
            chord.append(c0 + (c1 - c0) * v)
            le.append([xsecs[k].xyz_le[j] + (xsecs[k + 1].xyz_le[j] - xsecs[k].xyz_le[j]) * v for j in range(3)])
            d_le.append((xsecs[k + 1].xyz_le[0] - xsecs[k].xyz_le[0]) / lengths[k])
            d_chord.append((c1 - c0) / lengths[k])
            for j in range(4):
                p0, p1 = np.asarray(kulfans[k][j]), np.asarray(kulfans[k + 1][j])
                kulfan[j].append(p0 + (p1 - p0) * v)
        self.eta = stack(eta)
        self.y = self.eta * total
        self.chord = stack(chord)
        self._le = [stack([p[j] for p in le]) for j in range(3)]  # The leading edge at each station, in the wing's axes
        self.span = total
        self.symmetric = bool(wing.symmetric)
        root, tip = xsecs[0].xyz_le, xsecs[1].xyz_le
        meets = self.symmetric and abs(_value(root[1])) <= _TOUCH * max(abs(_value(tip[1]) - _value(root[1])), 1.0)
        self._root_dihedral = (tip[2] - root[2]) / (tip[1] - root[1]) if meets else 0.0  # tan, where the halves meet
        d_le, d_chord = stack(d_le), stack(d_chord)
        kulfan = tuple(np.stack(kulfan[j], axis=-2) for j in range(2)) + tuple(stack(kulfan[j]) for j in (2, 3))
        zero = 0 * self.chord

        def along(x):  # A member's number at each station
            return x if np.is_number(x) and np.ndim(x) == 0 else np.asarray(x)[..., None] + zero

        def cut(x_over_c):  # 1 / cos of the angle at which a member along the span at x/c crosses the stations' planes
            return np.sqrt(1 + (d_le + along(x_over_c) * d_chord) ** 2)

        self._members = []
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
                                  offset=size[0] * f * (have @ slots) / onp.maximum(count, 1), own_torsion=have @ (onp.pi / 32 * size**4))  # fmt: skip
                else:
                    height = have @ size
                    density = (have @ (size * rho)) / onp.where(height > 0, height, 1.0)
                    member = _Cap(m.name, along(m.x_over_c), height, along(m.width) * f, m.material,
                                  onp.where(height > 0, density, rho[0]), m.side)  # fmt: skip
            elif isinstance(m, _Web):
                member = dataclasses.replace(m, x_over_c=along(m.x_over_c), thickness=along(m.thickness) * cut(m.x_over_c))
            elif isinstance(m, _EdgeStock):
                member = dataclasses.replace(m, width=along(m.width) * cut(0.0 if m.where == "leading" else 1.0))
            elif isinstance(m, _Tube):
                member = dataclasses.replace(m, x_over_c=along(m.x_over_c), stretch=cut(m.x_over_c))
            else:
                member = dataclasses.replace(m, thickness=along(m.thickness), chord=tuple(map(along, m.chord)))
            self._members.append(member)
        self._kulfan = kulfan
        # The ribs' pitch at each station [m], of the ribs' bay that holds it (decided at the start, and held)
        pitch = None
        stations = sorted({float(f) for f in ribs})
        if len(stations) > 1:
            unknown = [k for k, e in enumerate(eta) if not np.is_number(e)]

            def bays(*held):
                given = dict(zip(unknown, held))
                v = [_value(given[k] if k in given else e) for k, e in enumerate(eta)]
                return tuple(int(onp.clip(onp.searchsorted(stations, x, side="right") - 1, 0, len(stations) - 2)) for x in v)

            held = bays() if not unknown else hold(bays, *[eta[k] for k in unknown], message=f"the rib bays of the stations of the structure '{name}'")
            pitch = stack([(stations[k + 1] - stations[k]) * total for k in held])
        r = _section(kulfan, self.chord, self._members, slopes=(d_le, d_chord, pitch))
        # Members with stiffness that the section's walls don't hold, or hold only through film: its twist, GJ and
        # shear center are then not the wing's, so they raise an error (a number there would mislead, unsafely)
        self._unheld = None
        texts = []
        for names, why in (
            (r["without a path"], "no wall or web that carries shear reaches {it}, so nothing holds {it} in the section. "
             "Add a `ShearWeb`, or a `Skin` whose stock has a `material` where {it} {lies}"),
            (r["held by films"], "{it} {is} joined to the rest only through film, too soft to make {it} follow the "
             "section's bending at once: {its} force lags along the span (shear lag), which no section can stand for"),
        ):  # fmt: skip
            if names:
                one = len(names) == 1
                words = dict(it="it" if one else "them", lies="lies" if one else "lie", **{"is": "is" if one else "are"},
                             its="its" if one else "their")  # fmt: skip
                texts.append(f"{', '.join(names)} {'has' if one else 'have'} stiffness along the span, but " + why.format(**words))
        if texts:
            import warnings

            self._unheld = (
                f"The structure '{name}': " + "; and ".join(texts) + ". So the twist, GJ and the shear center of its "
                "sections are not those of the wing, and may be far off on the unsafe side (a carbon trailing-edge strip "
                "on taut film moved Feather's elastic axis from 0.2 to 0.26-0.37 of the chord, and it diverged at 10 m/s, "
                "not 110). `GJ`, `x_shear_center` and `margins()` raise this error; EI counts the member in full, and the "
                "mass stands."
            )  # fmt: skip
            warnings.warn(self._unheld, stacklevel=3)
        self._results = r
        for key in ("EI", "EI_chordwise", "mass_per_length", "x_cg"):
            setattr(self, key, r[key])

    @property
    def GJ(self):
        """The torsional stiffness [N m^2] (..., n_stations)."""
        self._check_held()
        return self._results["GJ"]

    @property
    def x_shear_center(self):
        """Where a shear bends the section without twisting it, from the leading edge along the chord [m]."""
        self._check_held()
        return self._results["x_shear_center"]

    def _check_held(self):
        if self._unheld is not None:
            raise ValueError(self._unheld)

    def _integral(self, f):
        """The integral of `f` (..., n_stations) along the span [per m], by Simpson's rule in each bay (f is smooth there)."""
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
        # -tan(dihedral) times the moment of the mass about the chord line there
        return 2 * (total - self._root_dihedral * mz[..., 0])


    def margins(self, loads) -> "_Margins":
        """
        The margins of each member at the stations, for `loads`: a dictionary of "bending_moment" (positive bends the
        tip up), "shear" (positive up) and "torque" (nose up, about the line of shear centers), each at the stations,
        (..., n_stations), its leading axes several load cases, as `CantileverBeam` gives them at `y=sections.y`. The
        loads are those the structure must carry (times a factor of safety, if any). A load left out is 0.
        """
        self._check_held()
        return _Margins(self, loads)


def _stack_cases(cases: list):
    return cases[0] if len(cases) == 1 else np.stack(np.broadcast_arrays(*cases), axis=0)


class _Margins:
    """
    The margins of a structure's members along the span, under loads (see `_Sections.margins()`): for each mode of each
    member, its demand over its capacity at each station (..., n_stations), which must be at most 1. A load that is a
    number gives one case, by its sign; one that is an unknown, both signs, where its sign matters.
    """

    _LOADS = ("bending_moment", "shear", "torque")

    def __init__(self, sections: _Sections, loads):
        unknown = set(loads) - set(self._LOADS)
        if unknown:
            raise ValueError(f"`loads` has {sorted(unknown)}, which the margins don't know; they take {list(self._LOADS)}.")
        M, V, T = (loads.get(k, 0.0) for k in self._LOADS)
        from aerosandbox.structures.sections import _signs

        self.name = sections.name
        self.y = sections.y
        self.rows: list[dict] = []
        for row in sections._results["margins"]:
            mode = row["mode"]
            if mode == "strength":
                cases = [m * (-row["side"] * row["stress"]) / row["strength"] for m in _signs(M)]
                index, signs = _stack_cases(cases), len(cases) > 1
            elif mode == "buckling on the web":
                index, signs = M * row["force"] / row["critical"], False
            elif mode in ("shear strength", "shear buckling"):
                tau = V * row["shear"] + T * row["torque"]
                index, signs = _stack_cases([tau / row["strength"], -tau / row["strength"]]), True
            elif mode == "fits between the caps":
                index, signs = 1 - row["room"] / row["depth"], False
            else:  # Buckling of a cover: compression and shear together (NASA TN D-8257, Eq. 28)
                tau = V * row["shear"] + T * row["torque"]
                index, signs = M * (-row["stress"]) / row["critical"] + (tau / row["shear_critical"]) ** 2, False
            self.rows.append(dict(member=row["member"], mode=mode, source=row["source"], index=index, signs=signs))

    def constraints(self) -> dict:
        """
        The constraints that the margins hold, by name ("<structure>: <member> <mode>"), for `opti.subject_to()`: each
        (1 - r) / sqrt(1 + r^2) >= 0 of the demand over the capacity r, a form bounded where r is large or small.
        """
        return {f"{self.name}: {row['member']} {row['mode']}": (1 - row["index"]) / np.sqrt(1 + row["index"] ** 2) >= 0
                for row in self.rows}  # fmt: skip

    def sizing(self) -> "_Sizing":
        """
        What sizes each member (of numbers, such as `sol(margins)`): a list of one row for each member, of its mode with
        the largest demand over capacity, as a dictionary: "member", "mode", "demand_over_capacity", "y" (where along the
        span [m]), "case" (the index of the load case, of the loads' leading axes) and "source". It prints as a table.
        """
        rows = _Sizing(self.name)
        by_member: dict[str, list] = {}
        for row in self.rows:
            index = onp.asarray(row["index"], dtype=float)
            if row["signs"]:  # The worse sign
                index = index.max(axis=0)
            y = onp.broadcast_to(onp.asarray(self.y, dtype=float), index.shape)
            k = int(onp.nanargmax(index))
            case = onp.unravel_index(k, index.shape)[:-1]
            by_member.setdefault(row["member"], []).append((float(index.flat[k]), round(float(y.flat[k]), 6) + 0.0, case, row))
        for member, found in by_member.items():
            r, y, case, row = max(found, key=lambda f: f[0])
            rows.append(dict(member=member, mode=row["mode"], demand_over_capacity=r, y=y,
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
        lines = [f"What sizes each member of the structure '{self.name}': its mode of the largest demand over capacity, where:"]
        width = max((len(row["member"]) for row in self), default=0)
        modes = max((len(row["mode"]) for row in self), default=0)
        for row in self:
            where = f"y = {row['y']:.3f} m" + (f", load case {row['case']}" if row["case"] else "")
            lines.append(f"  {row['member']:<{width}}  {row['mode']:<{modes}}  {row['demand_over_capacity']:5.2f} of its "
                         f"capacity at {where} ({row['source']})")  # fmt: skip
        return "\n".join(lines)

    __repr__ = __str__
