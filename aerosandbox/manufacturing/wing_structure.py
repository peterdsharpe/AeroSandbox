"""
A wing's structure as parts: `WingStructure(items=[...])`, placed under a wing, gives its ribs, spar caps, shear webs,
skins, films, leading- and trailing-edge stock and spars as `Volume`s, grouped in `Group`s, so that `airplane.volumes`,
the bill of materials, the STEP and STL files and the drawings see them.

Every size comes from the wing (`Wing.section_at()`, exact cross-sections) and from the items' stocks; a number that
neither gives is a named constant here, marked "judged". The structure is built at zero deflection, in the wing's own
axes, and follows the wing when that changes (built anew at each placement, and kept while the wing and the items stay
the same). It takes numbers only: give it `sol(airplane)` after a solve.

How the parts fit (in each section's plane, (u, v): u along the chord from the leading edge, v up):

- covers (films outermost, then skins, in the order given) lie inside the wing's surface. Each stretch of the outline
  that a cover covers moves in by its thickness, as a mitered offset of the polyline (each offset edge exactly its
  distance from its own edge; a step where a cover ends), the thickness divided by the cosine of the angle between the
  section's plane and the skin (the plane is not normal to the skin where the wing is swept, or for ribs at an angle);
- spar caps lie on the covers' inside at their `x_over_c`, centered there and tilted to the surface: strips stacked
  (the first layer against the skin), rods side by side; the ribs are notched by the stack's height;
- a shear web lies between the caps' inner faces, and cuts each rib into a nose and a tail;
- the leading- and trailing-edge stock lie inside the covers, as far forward (aft) as they fit, centered between the
  covers; the ribs end at their faces;
- a control surface's split cuts the ribs at its hinge point, on the hinge's side, leaving the gap there and a bevel
  that opens to the other side; its parts form a `Group` of its name.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any, Sequence

import numpy as onp

from aerosandbox._optional_packages import optional_package
from aerosandbox.common import AeroSandboxObject
from aerosandbox.geometry.common import numbers_only

if TYPE_CHECKING:
    from aerosandbox.geometry.wing import Wing
    from aerosandbox.manufacturing.materials import Stock

_GROW = 1e-3  # How far a notch or a cut reaches past what it cuts [m], so that it cuts clean (judged)
_SLIVER = 1e-8  # Pieces of a cut rib smaller than this [m^2] are left out (judged: 0.01 mm^2)
_STEP = 1e-6  # The step [of the span fraction, or m] to the sections beside a rib, which give the skin's rulings there
_FIT_STEPS = 40  # Bisection steps to fit the leading- and trailing-edge stock inside the covers (to 1e-12 of the chord)
_BIG = 1e3  # [m], larger than any wing, for half-planes
_HOLE_POINTS = 32  # Points of a round hole's polygon, which contains the circle

# Groups of parts that are meant to touch (glue lines), for the checks of interference
TOUCHING = (
    ("rib", "spar_cap"), ("rib", "skin"), ("rib", "film"), ("rib", "shear_web"), ("rib", "leading_edge"),
    ("rib", "trailing_edge"), ("rib", "spar"), ("spar_cap", "shear_web"), ("spar_cap", "skin"), ("spar_cap", "film"),
    ("skin", "film"), ("skin", "leading_edge"), ("skin", "trailing_edge"), ("film", "leading_edge"),
    ("film", "trailing_edge"),
)  # fmt: skip


##### Layout items


def _size(stock: "Stock", name: str) -> float:
    """A size of a stock (its "thickness", "width" or "diameter") [m], which the part needs."""
    size = getattr(stock, name)
    if size is None:
        raise ValueError(f"The stock '{stock.name}' has no {name}, which this part needs.")
    return float(size)


class Layer(AeroSandboxObject):
    """
    One layer of a spar cap: a strip (stacked on the one before) or a rod (beside it), from the root to `ends_at`.

    Parameters
    ----------
    stock : Stock
        A strip (its `thickness` and `width`) or a rod (its `diameter`).
    ends_at : float
        The span fraction where it ends (see `Wing.section_at()`): each layer ends at or before the one before it.
    """

    def __init__(self, stock: "Stock", ends_at: float = 1.0):
        self.stock = stock
        self.ends_at = ends_at

    def __repr__(self) -> str:
        return f"Layer({self.stock.name!r}, ends_at={self.ends_at})"


class JigTabs(AeroSandboxObject):
    """
    Tabs on each rib, from its lower edge down to a flat building board, the plane z = `datum_z` of the wing's axes, so
    that a twisted wing builds on a flat board: the lower edge of each tab's lower face stands on it. Each is `width` wide along the chord, centered at each `x_over_c`, and
    reaches up into the rib to its mean line.
    """

    def __init__(self, datum_z: float, width: float = 4e-3, x_over_c: Sequence[float] = (0.15, 0.75)):
        self.datum_z = datum_z
        self.width = width  # Judged default: stiff enough to stand on
        self.x_over_c = tuple(x_over_c)


class Ribs(AeroSandboxObject):
    """
    Ribs at span fractions `stations`, cut from sheet `stock`, each centered on its plane.

    Parameters
    ----------
    stations : array-like
        The span fractions (see `Wing.section_at()`). A rib at 0 or 1 (in the section's plane) moves in by half its
        thickness, so that its face lies on the wing's end plane.
    stock : Stock
        A sheet.
    plane : str | array-like
        "section" (the default): each rib in the plane of the wing's cross-section there, interpolated along the
        rulings; "flight": parallel to the flight direction (normal to y); or a normal [x, y, z] in the wing's axes.
        The plane passes through the leading edge of the section at the station.
    tabs : JigTabs | None
        Tabs down to a building board, or none.
    lightening_holes : sequence of float
        Where to cut round holes, as fractions of the chord, centered between the covers. A hole that does not fit
        inside its piece of rib is left out.
    lightening_hole_size : float
        Each hole's diameter, as a fraction of the rib's depth inside the covers there (judged default: half).
    """

    def __init__(
        self,
        stations,
        stock: "Stock",
        plane: str | Sequence[float] = "section",
        tabs: JigTabs | None = None,
        lightening_holes: Sequence[float] = (),
        lightening_hole_size: float = 0.5,
    ):
        self.stations = [float(f) for f in onp.asarray(stations, dtype=float).ravel()]
        self.stock = stock
        self.plane = plane
        self.tabs = tabs
        self.lightening_holes = tuple(lightening_holes)
        self.lightening_hole_size = lightening_hole_size


class SparCap(AeroSandboxObject):
    """
    Spar caps at `x_over_c`, on the covers' inside, on the upper, the lower or both sides: a schedule of layers, each
    ending at its own station, which staggers the ends. Each layer is a `Sweep` along the wing (so a swept cap's length
    and mass include 1 / cos(sweep)).

    Parameters
    ----------
    x_over_c : float
        Where along the chord its center lies.
    layers : list[Layer]
        From the skin in: strips stack, rods lie side by side (first in the middle, then aft, forward, ...).
    side : str
        "upper", "lower" or "both".
    width : float | None
        The width of a strip [m]. Default: the first layer's stock's `width`.
    """

    def __init__(self, x_over_c: float, layers: Sequence[Layer], side: str = "both", width: float | None = None):
        if side not in ("upper", "lower", "both"):
            raise ValueError(f'`side` must be "upper", "lower" or "both", not {side!r}.')
        ends = [layer.ends_at for layer in layers]
        if not layers or any(b > a for a, b in zip(ends, ends[1:])):
            raise ValueError("A `SparCap` needs layers, each ending at or before the one before it (from the skin in).")
        self.x_over_c = x_over_c
        self.layers = list(layers)
        self.side = side
        self.width = width

    def _rods(self) -> bool:
        return self.layers[0].stock.diameter is not None

    def _present(self, span_fraction: float) -> list[Layer]:
        return [layer for layer in self.layers if layer.ends_at >= span_fraction - 1e-12]

    def thickness_at(self, span_fraction: float) -> float:
        """The height of the stack at a span fraction [m]: the strips' thicknesses added, or a rod's diameter."""
        present = self._present(span_fraction)
        if self._rods():
            return float(max([_size(layer.stock, "diameter") for layer in present], default=0.0))
        return float(sum(_size(layer.stock, "thickness") for layer in present))

    def _slots(self) -> list[int]:
        """Where each rod lies, in diameters from the cap's center: 0, 1, -1, 2, -2, ..."""
        return [(k + 1) // 2 * (1 if k % 2 else -1) for k in range(len(self.layers))]

    def _extent(self, span_fraction: float) -> tuple[float, float]:
        """The stack's extent across, from its center [m]."""
        present = self._present(span_fraction)
        if not present:
            return 0.0, 0.0
        if self._rods():
            d = _size(present[0].stock, "diameter")
            slots = self._slots()[: len(present)]
            return min(slots) * d - d / 2, max(slots) * d + d / 2
        w = self.width if self.width is not None else _size(self.layers[0].stock, "width")
        return -w / 2, w / 2


class Spar(AeroSandboxObject):
    """A rod or tube along the wing at `x_over_c`, centered between the outline's surfaces, through holes in the ribs."""

    def __init__(self, stock: "Stock", x_over_c: float):
        self.stock = stock
        self.x_over_c = x_over_c


class ShearWeb(AeroSandboxObject):
    """
    A shear web between the first `SparCap`'s upper and lower stacks (their inner faces), of sheet `stock`, its grain at
    `grain_deg` from the span; it cuts each rib into a nose and a tail. A `FormedSheet` between each two stations where
    the wing or the stacks change.
    """

    def __init__(self, stock: "Stock", between: str = "caps", grain_deg: float = 90.0):
        if between != "caps":
            raise ValueError('A `ShearWeb` lies between the caps: `between="caps"`.')
        self.stock = stock
        self.between = between
        self.grain_deg = grain_deg


class Skin(AeroSandboxObject):
    """
    A sheet over the stretch `chord` (fractions of the chord) of the outline, on the upper, the lower or both sides: a
    D-box (`chord=(0, 0.3)`, both sides, around the nose) or a full skin. A `FormedSheet` in each bay between the wing's
    cross-sections (and a control surface's ends), formed to its mid-surface; the ribs move in under it only there.
    """

    _group = "skin"

    def __init__(self, stock: "Stock", chord: tuple[float, float] = (0.0, 1.0), side: str = "both", grain_deg: float = 0.0):
        if side not in ("upper", "lower", "both"):
            raise ValueError(f'`side` must be "upper", "lower" or "both", not {side!r}.')
        self.stock = stock
        self.chord = tuple(chord)
        self.side = side
        self.grain_deg = grain_deg


class Film(Skin):
    """A covering film over the stretch `chord` of the outline (all of it by default), outside any skin."""

    _group = "film"


class LeadingEdge(AeroSandboxObject):
    """Leading-edge stock (a strip: `width` along the chord, `thickness` across), as far forward as it fits inside the
    covers, centered between them; the ribs start at its aft face."""

    def __init__(self, stock: "Stock"):
        self.stock = stock


class TrailingEdge(LeadingEdge):
    """Trailing-edge stock, as far aft as it fits inside the covers; the ribs end at its front face."""


class ControlSurfaceSplit(AeroSandboxObject):
    """
    Splits the ribs, skins and trailing-edge stock at the hinge line of the wing's `ControlSurface` named `name` (its
    `hinge_point` over the sections where it applies), and makes the moving part its own `Group` of that name. Ribs at
    its ends are split too; films are not (a film may be the hinge). The fixed part of a rib ends square to the chord at
    the hinge point, on the wing's surface; the moving part starts `gap` aft of it.

    Parameters
    ----------
    name : str
        The control surface's name on the wing.
    gap : float
        The gap at the hinge [m]: the moving part starts `gap` aft of the hinge point. A skin's split keeps at least
        this gap, as a fraction of the bay's least chord.
    bevel_deg : float
        The moving part's front face leans aft by this angle [degrees] from the hinge's side, so that it can turn.
    hinge : str
        "upper" or "lower": the surface that the hinge lies on.
    """

    def __init__(self, name: str, gap: float = 1e-3, bevel_deg: float = 0.0, hinge: str = "lower"):
        if hinge not in ("upper", "lower"):
            raise ValueError(f'`hinge` must be "upper" or "lower", not {hinge!r}.')
        self.name = name
        self.gap = gap
        self.bevel_deg = bevel_deg
        self.hinge = hinge


##### Plane geometry


def _left_normals(points: onp.ndarray, closed: bool) -> onp.ndarray:
    segments = (onp.roll(points, -1, axis=0) - points) if closed else onp.diff(points, axis=0)
    return onp.stack([-segments[:, 1], segments[:, 0]], axis=1) / onp.linalg.norm(segments, axis=1)[:, None]


def _offset(points, distances, closed: bool = True, steps=None) -> onp.ndarray:
    """
    A polyline (n, 2) moved to its left (inward on a counterclockwise ring) by `distances`, one per edge (edge i from
    point i to i + 1): mitered, so that each offset edge lies exactly its distance from its own edge, at a reflex corner
    too (never rounded); with a step of two points at each point i where `steps[i]` is True (where a cover ends).
    """
    p = onp.asarray(points, dtype=float)
    d = onp.asarray(distances, dtype=float)
    n = _left_normals(p, closed)
    count = len(p)
    out = []
    for i in range(count):
        before, after = (i - 1) % count if closed else i - 1, i if closed or i < count - 1 else -1
        if before < 0:
            out.append(p[i] + d[after] * n[after])
            continue
        if after < 0:
            out.append(p[i] + d[before] * n[before])
            continue
        a, b = n[before], n[after]
        determinant = a[0] * b[1] - a[1] * b[0]
        if steps is not None and steps[i]:
            out += [p[i] + d[before] * a, p[i] + d[after] * b]
        elif abs(determinant) < 1e-12:
            out.append(p[i] + (d[before] * a + d[after] * b) / 2)
        else:  # Where the two offset lines meet
            out.append(p[i] + onp.linalg.solve(onp.stack([a, b]), [d[before], d[after]]))
    return onp.array(out)


def _largest(geometry):
    """The largest polygon of a shapely geometry, or None."""
    polygons = [g for g in getattr(geometry, "geoms", [geometry]) if g.geom_type == "Polygon" and g.area > 0]
    polygons += [p for g in getattr(geometry, "geoms", []) if g.geom_type == "MultiPolygon" for p in g.geoms]
    return max(polygons, key=lambda g: g.area, default=None)


def _pieces(geometry) -> list:
    return [g for g in getattr(geometry, "geoms", [geometry]) if g.geom_type == "Polygon" and g.area > _SLIVER]


def _vertical_extent(polygon, u: float) -> tuple[float, float] | None:
    import shapely

    cut = polygon.intersection(shapely.LineString([(u, -_BIG), (u, _BIG)]))
    if cut.is_empty:
        return None
    v = onp.asarray(cut.bounds)
    return float(v[1]), float(v[3])


def _rotation_frame(origin, axes):
    """A `Frame` that puts a part's own axes at `axes` (columns), its origin at `origin`."""
    from scipy.spatial.transform import Rotation

    from aerosandbox.geometry.parts import Frame

    turn = Rotation.from_matrix(axes).as_rotvec()
    angle = float(onp.linalg.norm(turn))
    if angle < 1e-15:
        return Frame(xyz=tuple(float(x) for x in origin))
    return Frame(
        xyz=tuple(float(x) for x in origin), axis=tuple(float(x) for x in turn / angle), angle_deg=float(onp.degrees(angle))
    )


##### Stations: a section's geometry, kept while the structure is built


class _Station:
    """The wing's section at a station, in its plane (u, v), with the skin's rulings there and its covers."""

    inner: Any = None  # The outline inside the covers, once found (see `_Build.inner_polygon()`)

    def __init__(self, wing: "Wing", span_fraction: float, plane, xc: onp.ndarray):
        self.span_fraction = span_fraction
        if plane is None:
            polygon, frame = wing.section_at(span_fraction)
            beside = [wing.section_at(min(max(span_fraction + s, 0.0), 1.0)) for s in (-_STEP, _STEP)]
        else:
            origin, normal = plane
            polygon, frame = wing.section_at(plane=(origin, normal))
            beside = []
            for s in (-_STEP, _STEP):
                try:
                    beside.append(wing.section_at(plane=(origin + s * normal, normal)))
                except ValueError:
                    beside.append((polygon, frame))
        pose = frame._pose(None)
        self.origin = onp.asarray(pose.xyz, dtype=float)
        self.axes = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
        self.points = onp.asarray(polygon.coordinates, dtype=float)
        if _signed_area(self.points) < 0:
            raise ValueError("A section runs clockwise; AeroSandbox's sections run counterclockwise.")
        self.chord = float(onp.max(self.points[:, 0]) - onp.min(self.points[:, 0]))
        self.xc = xc if len(xc) == len(self.points) else self.points[:, 0] / self.chord
        # Without a point that repeats the next (a closed trailing edge's last point), the same points at every
        # station; then the edge that closes the ring is the lower side's last, else the trailing edge's base
        repeated = onp.all(self.points == onp.roll(self.points, -1, axis=0), axis=1)
        self._kept = ~repeated
        self.closed = bool(repeated[-1])
        self.points, self.xc = self.points[self._kept], self.xc[self._kept]
        self.i_le = int(onp.argmin(self.xc))
        self.normal = self.axes[:, 1]  # Of the section's plane
        # The rulings at each point, and the factor 1 / cos(angle between the plane and the skin) of each edge
        a, b = (self._3d(onp.asarray(p.coordinates, dtype=float)[self._kept], f) for p, f in beside)
        rulings = b - a
        here = self.to_3d(self.points)
        edges = onp.roll(here, -1, axis=0) - here
        skin = onp.cross(edges, (rulings + onp.roll(rulings, -1, axis=0)) / 2)
        size = onp.linalg.norm(skin, axis=1)
        cosine = onp.sqrt(onp.clip(1 - (skin @ self.normal / onp.where(size == 0, 1, size)) ** 2, 1e-12, 1))
        self.factor = onp.where(size == 0, 1.0, 1 / cosine)

    def side(self, side: str) -> tuple[onp.ndarray, onp.ndarray]:
        """The points (n, 2) of a side of the outline and their x/c, from the leading to the trailing edge."""
        index = self.chain(side, len(self.points), self.i_le, self.closed)
        order = index if side == "lower" else index[::-1]
        return self.points[order], self.xc[order]

    @staticmethod
    def chain(side: str, m: int, i_le: int, closed: bool) -> list[int]:
        """The indices of a side's points in the ring, in the ring's order (the upper side from the trailing edge)."""
        if side == "upper":
            return list(range(i_le + 1))
        return list(range(i_le, m)) + ([0] if closed else [])

    @staticmethod
    def _3d(points: onp.ndarray, frame) -> onp.ndarray:
        pose = frame._pose(None)
        axes = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
        return onp.asarray(pose.xyz, dtype=float) + points[:, :1] * axes[:, 0] + points[:, 1:] * axes[:, 2]

    def to_3d(self, uv) -> onp.ndarray:
        """Points (..., 2) of the plane, in the wing's axes (..., 3)."""
        uv = onp.asarray(uv, dtype=float)
        return self.origin + uv[..., :1] * self.axes[:, 0] + uv[..., 1:] * self.axes[:, 2]

    def direction_3d(self, uv) -> onp.ndarray:
        uv = onp.asarray(uv, dtype=float)
        return uv[..., :1] * self.axes[:, 0] + uv[..., 1:] * self.axes[:, 2]

    def to_plane(self, xyz) -> onp.ndarray:
        """Points (..., 3) of the wing's axes, projected into the plane (..., 2)."""
        local = (onp.asarray(xyz, dtype=float) - self.origin) @ self.axes
        return local[..., [0, 2]]

    def with_cuts(self, cuts: Sequence[tuple[str, float]]):
        """
        The outline with points added at each cut (side "upper" or "lower", x/c), on the same edges at every station:
        (points, x/c, side of each edge ("upper", "lower", or "" for the trailing edge's), the original edge of each).
        """
        m = len(self.points)
        added: dict[int, list[float]] = {}
        for side, x in cuts:
            if not 0 < x < 1:
                continue
            for k in self.chain(side, m, self.i_le, self.closed)[:-1]:
                lo, hi = sorted((self.xc[k], self.xc[(k + 1) % m]))
                if lo < x < hi:
                    added.setdefault(k, []).append((x - self.xc[k]) / (self.xc[(k + 1) % m] - self.xc[k]))
                    break
        points, xc, edge_of = [], [], []
        for k in range(m):
            points.append(self.points[k])
            xc.append(self.xc[k])
            edge_of.append(k)
            for s in sorted(set(added.get(k, []))):
                points.append(self.points[k] + s * (self.points[(k + 1) % m] - self.points[k]))
                xc.append(self.xc[k] + s * (self.xc[(k + 1) % m] - self.xc[k]))
                edge_of.append(k)
        xc = onp.array(xc)
        i_le = int(onp.argmin(xc))
        sides = onp.array(["upper"] * i_le + ["lower"] * (len(xc) - 1 - i_le) + ["lower" if self.closed else ""])
        return onp.array(points), xc, sides, onp.array(edge_of)


def _signed_area(points: onp.ndarray) -> float:
    u, v = points[:, 0], points[:, 1]
    return float(onp.sum(u * onp.roll(v, -1) - onp.roll(u, -1) * v) / 2)


def _covers_edge(cover: Skin, side: str, x: float) -> bool:
    return cover.side in ("both", side) and cover.chord[0] <= x <= cover.chord[1]


class _Build:
    """The structure of one wing, built once per placement (sections kept per station)."""

    def __init__(self, structure: "WingStructure", wing: "Wing"):
        from aerosandbox.geometry.parts import Group, Volume

        self.Group, self.Volume = Group, Volume
        self.wing = wing
        self.items = items = structure.items
        self.ribs = [i for i in items if isinstance(i, Ribs)]
        self.caps = [i for i in items if isinstance(i, SparCap)]
        self.spars = [i for i in items if isinstance(i, Spar)]
        self.webs = [i for i in items if isinstance(i, ShearWeb)]
        self.covers = [i for i in items if isinstance(i, Film)] + [
            i for i in items if isinstance(i, Skin) and not isinstance(i, Film)
        ]  # Outermost first
        self.leading = [i for i in items if type(i) is LeadingEdge]
        self.trailing = [i for i in items if type(i) is TrailingEdge]
        self.splits = [i for i in items if isinstance(i, ControlSurfaceSplit)]
        if self.webs and not (self.caps and self.caps[0].side == "both"):
            raise ValueError("A `ShearWeb` needs a `SparCap` with `side=\"both\"` before it, to lie between.")
        spans = onp.asarray(wing.span(_sectional=True), dtype=float).ravel()
        self.span_length = float(onp.sum(spans))
        self.xsec_fractions = onp.concatenate([[0.0], onp.cumsum(spans) / self.span_length])
        self.xc = onp.asarray(wing._outline_coordinates()[0], dtype=float)[:, 0]
        self.cover_cuts = [(s, x) for c in self.covers for s in ("upper", "lower") if c.side in ("both", s) for x in c.chord]
        self._stations: dict = {}
        self._centers: dict = {}
        self.hinges = [self._hinge_of(split) for split in self.splits]

    def station(self, span_fraction: float, plane=None) -> _Station:
        key = (round(span_fraction, 12), None if plane is None else tuple(onp.round(onp.concatenate(plane), 12)))
        if key not in self._stations:
            self._stations[key] = _Station(self.wing, span_fraction, plane, self.xc)
        return self._stations[key]

    def _hinge_of(self, split: ControlSurfaceSplit) -> tuple[float, list[tuple[float, float]]]:
        """The control surface's hinge point (x/c) and its spans (from, to) in span fractions."""
        hinge, spans = None, []
        for i, xsec in enumerate(self.wing.xsecs[:-1]):
            for surface in xsec.control_surfaces:
                if surface.name == split.name:
                    if not surface.trailing_edge:
                        raise ValueError(f"The control surface '{split.name}' is on the leading edge; only trailing-edge ones split.")
                    hinge = float(surface.hinge_point)
                    a, b = self.xsec_fractions[i], self.xsec_fractions[i + 1]
                    if spans and spans[-1][1] == a:
                        spans[-1] = (spans[-1][0], b)
                    else:
                        spans.append((a, b))
        if hinge is None:
            raise ValueError(f"The wing '{self.wing.name}' has no control surface named '{split.name}'.")
        return hinge, spans

    def _split_at(self, span_fraction: float, strictly: bool = False):
        """The split (and its hinge x/c) whose span holds this span fraction, or None."""
        for split, (hinge, spans) in zip(self.splits, self.hinges):
            for a, b in spans:
                if (a < span_fraction < b) if strictly else (a - 1e-12 <= span_fraction <= b + 1e-12):
                    return split, hinge
        return None

    # Covers
    def inset(self, st: _Station, extra_cuts=(), outside_of=None):
        """
        The outline inset by the covers (or by those outside the cover `outside_of`, plus half its thickness):
        (inset points, points, x/c, sides of edges, distance of each edge, original edges, steps).
        """
        points, xc, sides, edge_of = st.with_cuts([*self.cover_cuts, *extra_cuts])
        middle = (xc + onp.roll(xc, -1)) / 2
        distances, keys = [], []
        for e in range(len(points)):
            total, key = 0.0, []
            for c in self.covers:
                if c is outside_of:
                    total += _size(c.stock, "thickness") / 2
                    break
                if sides[e] and _covers_edge(c, sides[e], middle[e]):
                    total += _size(c.stock, "thickness")
                    key.append(id(c))
            distances.append(total * st.factor[edge_of[e]])
            keys.append(tuple(key))
        steps = [keys[i - 1] != keys[i] for i in range(len(keys))]
        distances = onp.array(distances)
        return _offset(points, distances, True, steps), points, xc, sides, distances, edge_of, steps

    def inner_polygon(self, st: _Station):
        """The outline inside the covers, as a shapely polygon (the trailing edge's crossing cut away)."""
        import shapely

        if st.inner is None:
            st.inner = _largest(shapely.make_valid(shapely.Polygon(self.inset(st)[0])))
        return st.inner

    def on_cover(self, st: _Station, side: str, x_over_c: float):
        """The point on the covers' inside at x/c on a side, the direction there (aft), and the inward normal."""
        inset, points, xc, sides, distances, _, _ = self.inset(st, [(side, x_over_c)])
        n = _left_normals(points, True)
        m = len(points)
        for e in range(m):
            f = (e + 1) % m
            if sides[e] == side and min(xc[e], xc[f]) <= x_over_c <= max(xc[e], xc[f]) and xc[e] != xc[f]:
                s = (x_over_c - xc[e]) / (xc[f] - xc[e])
                tangent = points[f] - points[e]
                tangent = tangent / onp.linalg.norm(tangent) * (1 if tangent[0] >= 0 else -1)
                return points[e] + s * (points[f] - points[e]) + distances[e] * n[e], tangent, n[e]
        raise ValueError(f"No point at x/c = {x_over_c} on the {side} side.")

    def _stack_inner(self, st, cap, side, span_fraction):
        """The point of the stack's inner face at the cap's center (u, v)."""
        point, _, normal = self.on_cover(st, side, cap.x_over_c)
        return point + normal * cap.thickness_at(span_fraction)

    def _sides(self, cap):
        return ("upper", "lower") if cap.side == "both" else (cap.side,)

    # Parts
    def build(self) -> list:
        Group = self.Group
        groups: dict[str, list] = {}
        moving: dict[str, list] = {split.name: [] for split in self.splits}
        self._caps(groups)
        self._spars(groups)
        self._webs(groups)
        self._sheets(groups, moving)
        self._edge_stock(groups, moving)
        self._ribs(groups, moving)
        out = [Group(name=name, parts=parts) for name, parts in groups.items() if parts]
        return out + [Group(name=name, parts=parts) for name, parts in moving.items() if parts]

    def _paths(self, end: float, extra=()) -> onp.ndarray:
        fractions = {0.0, float(end), *[f for f in self.xsec_fractions if f < end], *[f for f in extra if f < end]}
        return onp.array(sorted(fractions))

    def _caps(self, groups):
        from aerosandbox.geometry.part_shapes import Sweep

        for c, cap in enumerate(self.caps):
            for side in self._sides(cap):
                below = 0.0
                for k, layer in enumerate(cap.layers):
                    centers, normals = [], []
                    for f in self._paths(layer.ends_at):
                        st = self.station(f)
                        point, tangent, normal = self.on_cover(st, side, cap.x_over_c)
                        if cap._rods():
                            d = _size(layer.stock, "diameter")
                            center = point + tangent * cap._slots()[k] * d + normal * d / 2
                        else:
                            center = point + normal * (below + _size(layer.stock, "thickness") / 2)
                        centers.append(st.to_3d(center))
                        normals.append(st.direction_3d(normal))
                    if cap._rods():
                        section = _size(layer.stock, "diameter")
                    else:
                        section = (cap.width if cap.width is not None else _size(layer.stock, "width"), _size(layer.stock, "thickness"))
                        below += _size(layer.stock, "thickness")
                    for j, shape in enumerate(self._straight_pieces(section, centers, normals)):
                        name = f"spar cap {c + 1} {side} layer {k + 1}.{j + 1}"
                        groups.setdefault("spar caps", []).append(self.Volume(name=name, shape=shape, stock=layer.stock, group="spar_cap"))

    @staticmethod
    def _straight_pieces(section, centers, ups) -> list:
        """A `Sweep` from each center to the next, its height along the mean of the two `ups` (a `Sweep` keeps one
        direction of its height, so that a piece per bay follows the wing's dihedral and twist from bay to bay)."""
        from aerosandbox.geometry.part_shapes import Sweep

        return [
            Sweep(section=section, path=onp.array(centers[j : j + 2]), up=(ups[j] + ups[j + 1]) / 2)
            for j in range(len(centers) - 1)
            if onp.any(centers[j + 1] != centers[j])
        ]

    def _spars(self, groups):
        from aerosandbox.geometry.part_shapes import Sweep

        for s, spar in enumerate(self.spars):
            centers = [self.station(f).to_3d(self._spar_center(self.station(f), spar)) for f in self._paths(1.0)]
            d = _size(spar.stock, "diameter")
            for j in range(len(centers) - 1):
                shape = Sweep(section=d, path=onp.array(centers[j : j + 2]), inner_diameter=spar.stock.inner_diameter or 0.0)
                groups.setdefault("spars", []).append(self.Volume(name=f"spar {s + 1}.{j + 1}", shape=shape, stock=spar.stock, group="spar"))

    def _spar_center(self, st, spar):
        upper, _, _ = self.on_cover(st, "upper", spar.x_over_c)
        lower, _, _ = self.on_cover(st, "lower", spar.x_over_c)
        return (upper + lower) / 2

    def _stack_ends(self):
        return [layer.ends_at for cap in self.caps for layer in cap.layers]

    def _webs(self, groups):
        from aerosandbox.geometry.part_shapes import FormedSheet

        for w, web in enumerate(self.webs):
            cap = self.caps[0]
            fractions = self._paths(1.0, self._stack_ends())
            for j, (a, b) in enumerate(zip(fractions[:-1], fractions[1:])):
                sections = []
                for f in (a, b):
                    st = self.station(f)
                    bottom = self._stack_inner(st, cap, "lower", b)
                    top = self._stack_inner(st, cap, "upper", b)
                    sections.append(st.to_3d(onp.stack([bottom, top])))
                shape = FormedSheet(onp.array(sections), _size(web.stock, "thickness"), grain_deg=web.grain_deg)
                groups.setdefault("shear webs", []).append(
                    self.Volume(name=f"shear web {w + 1}.{j + 1}", shape=shape, stock=web.stock, group="shear_web")
                )

    def _bays(self) -> onp.ndarray:
        ends = [f for _, spans in self.hinges for span in spans for f in span]
        return self._paths(1.0, ends)

    def _sheets(self, groups, moving):
        from aerosandbox.geometry.part_shapes import FormedSheet

        bays = self._bays()
        for cover in self.covers:
            group = "films" if cover._group == "film" else "skins"
            kind = [other for other in self.items if type(other) is type(cover)]
            c = next(i for i, other in enumerate(kind) if other is cover)  # Its number among its kind
            for j, (a, b) in enumerate(zip(bays[:-1], bays[1:])):
                found = self._split_at((a + b) / 2, strictly=True)
                stretches = self._stretches(cover, found, (a, b))
                for name, kind, x0, x1, moves in stretches:
                    cuts = [(s, x) for s in ("upper", "lower") for x in (x0, x1)]
                    sections = [self._stretch(self.station(f), cover, kind, x0, x1, cuts) for f in (a, b)]
                    shape = FormedSheet(onp.array(sections), _size(cover.stock, "thickness"), grain_deg=cover.grain_deg)
                    volume = self.Volume(
                        name=f"{'' if not moves else found[0].name + ' '}{cover._group} {c + 1}.{j + 1}{name}",
                        shape=shape,
                        stock=cover.stock,
                        group=cover._group,
                    )
                    (moving[found[0].name] if moves else groups.setdefault(group, [])).append(volume)

    def _stretches(self, cover, found, bay):
        """The stretches of a cover in a bay: (name, kind "upper" / "lower" / "wrap", x0, x1, whether it moves)."""
        x0, x1 = cover.chord
        sides = ("upper", "lower") if cover.side == "both" else (cover.side,)
        if found is None or cover._group == "film" or not x0 < found[1] < x1:
            if cover.side == "both" and x0 == 0:
                return [("", "wrap", 0.0, x1, False)]
            return [(f" {s}", s, x0, x1, False) for s in sides]
        split, hinge = found
        chord = min(self.station(f).chord for f in bay)
        start = min(hinge + split.gap / chord, x1)
        out = [(f" {s} aft", s, start, x1, True) for s in sides]
        if cover.side == "both" and x0 == 0:
            return [("", "wrap", 0.0, hinge, False), *out]
        return [(f" {s}", s, x0, hinge, False) for s in sides] + out

    def _stretch(self, st, cover, kind, x0, x1, cuts):
        """A cover's mid-surface over a stretch at a station, in the wing's axes (n, 3): the stretch of the outline moved
        in by the covers outside it and half its own thickness, mitered at every point, so that its points match the
        outline's."""
        _, points, xc, _, distances, _, _ = self.inset(st, cuts, outside_of=cover)
        i_le = int(onp.argmin(xc))
        within = (xc >= x0 - 1e-12) & (xc <= x1 + 1e-12)
        upper = [i for i in _Station.chain("upper", len(xc), i_le, st.closed) if within[i]]
        lower = [i for i in _Station.chain("lower", len(xc), i_le, st.closed) if within[i]]
        chain = upper + lower[1:] if kind == "wrap" else (upper if kind == "upper" else lower)
        # Ring edge chain[k] joins chain[k] to chain[k + 1]; the ends move square to their own edges
        return st.to_3d(_offset(points[chain], distances[chain[:-1]], closed=False))

    def _edge_fractions(self, forward: bool) -> onp.ndarray:
        return self._paths(1.0) if forward else self._bays()

    def _edge_centers(self, item, forward: bool) -> onp.ndarray:
        """The edge stock's path (k, 3), at `_edge_fractions()`."""
        key = (id(item), forward)
        if key not in self._centers:
            w, h = _size(item.stock, "width"), _size(item.stock, "thickness")
            self._centers[key] = onp.array(
                [self.station(f).to_3d(self._fit(self.station(f), w, h, forward)) for f in self._edge_fractions(forward)]
            )
        return self._centers[key]

    def _edge_stock(self, groups, moving):
        kinds = ((self.leading, "leading edge", "leading_edge", True), (self.trailing, "trailing edge", "trailing_edge", False))
        for items, name, group, forward in kinds:
            for item in items:
                fractions = self._edge_fractions(forward)
                centers = self._edge_centers(item, forward)
                ups = [self.station(f).direction_3d([0.0, 1.0]) for f in fractions]
                section = (_size(item.stock, "width"), _size(item.stock, "thickness"))
                for j, (a, b) in enumerate(zip(fractions[:-1], fractions[1:])):
                    found = None if forward else self._split_at((a + b) / 2, True)
                    shape = self._straight_pieces(section, centers[j : j + 2], ups[j : j + 2])[0]
                    volume = self.Volume(
                        name=(f"{found[0].name} " if found else "") + f"{name} {j + 1}", shape=shape, stock=item.stock, group=group
                    )
                    (moving[found[0].name] if found else groups.setdefault(name + " stock", [])).append(volume)

    def _fit(self, st, width, height, forward: bool) -> onp.ndarray:
        """The center (u, v) of a rectangle as far forward (or aft) as it fits inside the covers, centered between them."""
        import shapely

        inner = self.inner_polygon(st)
        u_min, _, u_max, _ = inner.bounds

        def rectangle(u):
            front = u if forward else u - width
            extent = _vertical_extent(inner, front + width / 2)
            if extent is None:
                return None
            middle = sum(extent) / 2
            return shapely.box(front, middle - height / 2, front + width, middle + height / 2), middle

        def fits(u):
            r = rectangle(u)
            return r is not None and inner.contains(r[0])

        inside, outside = (st.chord / 2, u_min) if forward else (st.chord / 2, u_max)
        if not fits(inside):
            raise ValueError(f"The edge stock ({width * 1e3:g} x {height * 1e3:g} mm) does not fit in the section at {st.span_fraction}.")
        for _ in range(_FIT_STEPS):
            u = (inside + outside) / 2
            inside, outside = (u, outside) if fits(u) else (inside, u)
        r = rectangle(inside)
        assert r is not None
        front = inside if forward else inside - width
        return onp.array([front + width / 2, r[1]])

    def _edge_center(self, st, item, forward):
        """Where the edge stock's path crosses the rib's plane, in the plane (u, v)."""
        centers = self._edge_centers(item, forward)
        height = (centers - st.origin) @ st.normal
        for j in range(len(centers) - 1):
            if height[j] * height[j + 1] <= 0 and height[j] != height[j + 1]:
                s = height[j] / (height[j] - height[j + 1])
                return st.to_plane(centers[j] + s * (centers[j + 1] - centers[j]))
        return st.to_plane(centers[0] if abs(height[0]) < abs(height[-1]) else centers[-1])

    def _ribs(self, groups, moving):
        import shapely

        for item in self.ribs:
            for r, f in enumerate(item.stations):
                plane = None
                if not (isinstance(item.plane, str) and item.plane == "section"):
                    normal = onp.array([0.0, 1.0, 0.0]) if isinstance(item.plane, str) else onp.asarray(item.plane, dtype=float)
                    if isinstance(item.plane, str) and item.plane != "flight":
                        raise ValueError(f'`plane` must be "section", "flight" or a normal, not {item.plane!r}.')
                    plane = (self.station(f).origin, normal / onp.linalg.norm(normal))
                if plane is None:  # The end ribs lie inside the wing, their faces on its end planes
                    half = _size(item.stock, "thickness") / 2 / self.span_length
                    f = min(max(f, half), 1 - half)
                st = self.station(f, plane)
                body = self.inner_polygon(st)
                if body is None:
                    continue
                for edge in self.leading:
                    u = self._edge_center(st, edge, True)[0] + _size(edge.stock, "width") / 2
                    body = body.intersection(shapely.box(u, -_BIG, _BIG, _BIG))
                for edge in self.trailing:
                    u = self._edge_center(st, edge, False)[0] - _size(edge.stock, "width") / 2
                    body = body.intersection(shapely.box(-_BIG, -_BIG, u, _BIG))
                for cap in self.caps:
                    for side in self._sides(cap):
                        h = cap.thickness_at(f)
                        if h == 0:
                            continue
                        point, tangent, normal = self.on_cover(st, side, cap.x_over_c)
                        a, b = cap._extent(f)
                        notch = [point + tangent * s + normal * t for s, t in ((a, -_GROW), (b, -_GROW), (b, h), (a, h))]
                        body = body.difference(shapely.Polygon(notch))
                for spar in self.spars:
                    radius = _size(spar.stock, "diameter") / 2 / onp.cos(onp.pi / _HOLE_POINTS)
                    body = body.difference(shapely.Point(*self._spar_center(st, spar)).buffer(radius, quad_segs=_HOLE_POINTS // 4))
                if self.webs:
                    cap = self.caps[0]
                    bottom, top = self._stack_inner(st, cap, "lower", f), self._stack_inner(st, cap, "upper", f)
                    along = (top - bottom) / onp.linalg.norm(top - bottom)
                    across = onp.array([along[1], -along[0]]) * _size(self.webs[0].stock, "thickness") / 2
                    a, b = bottom - along * _BIG / 10, top + along * _BIG / 10
                    body = body.difference(shapely.Polygon([a - across, a + across, b + across, b - across]))
                if item.tabs is not None:
                    body = body.union(self._tabs(st, item.tabs, body, _size(item.stock, "thickness")))
                for x in item.lightening_holes:
                    u = x * st.chord
                    extent = _vertical_extent(body, u)
                    if extent is not None:
                        hole = shapely.Point(u, sum(extent) / 2).buffer(item.lightening_hole_size * (extent[1] - extent[0]) / 2, quad_segs=_HOLE_POINTS // 4)
                        if body.contains(hole):
                            body = body.difference(hole)
                pieces = [("", p, False) for p in _pieces(body)]
                found = self._split_at(f)
                if found is not None:
                    pieces = [x for _, p, _ in pieces for x in self._hinge_cut(st, p, *found)]
                pieces.sort(key=lambda x: x[1].centroid.x)
                fixed = [p for p in pieces if not p[2]]
                for k, (label, piece, moves) in enumerate(pieces):
                    if not moves and self.webs and len(fixed) == 2:
                        label = " nose" if piece is fixed[0][1] else " tail"
                    elif not moves and len(fixed) > 1:
                        label = f" piece {k + 1}"
                    volume = self._rib_volume(st, piece, item, f"{(found[0].name + ' ') if moves else ''}rib {r + 1}{label}")
                    (moving[found[0].name] if moves else groups.setdefault("ribs", [])).append(volume)

    def _tabs(self, st, tabs: JigTabs, body, thickness: float):
        import shapely

        a20, a22 = st.axes[2, 0], st.axes[2, 2]
        lift = thickness / 2 * abs(st.normal[2])  # So that the lower face's edge stands on the board, where it leans
        datum = lambda u: (tabs.datum_z + lift - st.origin[2] - a20 * u) / a22
        out = []
        for x in tabs.x_over_c:
            u = x * st.chord
            extent = _vertical_extent(body, u)
            if extent is None or datum(u) >= extent[0]:
                continue
            u0, u1 = u - tabs.width / 2, u + tabs.width / 2
            top = sum(extent) / 2
            out.append(shapely.Polygon([(u0, datum(u0)), (u1, datum(u1)), (u1, top), (u0, top)]))
        return shapely.union_all(out) if out else shapely.Polygon()

    def _hinge_cut(self, st, piece, split: ControlSurfaceSplit, hinge: float):
        """A rib's piece, cut at the hinge: [(label, piece, moves)]."""
        import shapely

        point, xc = st.side(split.hinge)
        u_h = float(onp.interp(hinge, xc, point[:, 0]))
        v_h = float(onp.interp(hinge, xc, point[:, 1]))
        lean = onp.tan(onp.radians(split.bevel_deg)) * _BIG
        away = _BIG if split.hinge == "lower" else -_BIG
        u0 = u_h + split.gap
        fixed = piece.intersection(shapely.box(-_BIG, -_BIG, u_h, _BIG))
        aft = shapely.Polygon([(u0, v_h - away), (u0, v_h), (u0 + lean, v_h + away), (_BIG, v_h + away), (_BIG, v_h - away)])
        aft = aft if aft.is_valid else aft.buffer(0)
        moving = piece.intersection(aft)
        return [("", p, False) for p in _pieces(fixed)] + [("", p, True) for p in _pieces(moving)]

    def _rib_volume(self, st, piece, item: Ribs, name: str):
        from aerosandbox.geometry.part_shapes import Extrusion

        outline = onp.asarray(piece.exterior.coords)[:-1]
        holes = [onp.asarray(ring.coords)[:-1] for ring in piece.interiors]
        shape = Extrusion(outline, _size(item.stock, "thickness"), holes=holes, grain=(1.0, 0.0))
        # The extrusion's (x, y, z) are the section's (u, v, -normal)
        axes = onp.stack([st.axes[:, 0], st.axes[:, 2], -st.axes[:, 1]], axis=1)
        return self.Volume(name=name, shape=shape, stock=item.stock, group="rib", frame=_rotation_frame(st.origin, axes))


##### The structure


# The structure that each `WingStructure` built last, while it lives: its id -> (a weak reference to it, the wing, the
# items, the groups)
_BUILT: dict[int, tuple] = {}


class WingStructure(AeroSandboxObject):
    """
    A wing's structure as parts: put it in a wing's `parts`, and its placement gives its ribs, spar caps, shear webs,
    skins, films, edge stock and spars as `Volume`s, in `Group`s ("ribs", "spar caps", ..., and one for each control
    surface's moving part), in the wing's axes; each with its `stock` and `group` ("rib", "spar_cap", "shear_web",
    "skin", "film", "leading_edge", "trailing_edge", "spar"), so that `airplane.volumes`, `mfg.bill_of_materials()`,
    `mfg.compare_mass()` and the CAD see them. A symmetric wing's structure has mirror images, as its other parts.

    Mass comes from the parts' geometry only. Groups meant to touch (glue lines) are listed in `TOUCHING`.

    Parameters
    ----------
    items : list
        The layout: `Ribs`, `SparCap`, `Spar`, `ShearWeb`, `Skin`, `Film`, `LeadingEdge`, `TrailingEdge` and
        `ControlSurfaceSplit` items, of numbers and `Stock`s.
    name : str
        A name.
    symmetric : bool | None
        As for other parts: None (the default), as its wing.

    Examples
    --------
    >>> balsa = mfg.STOCKS["balsa sheet 1/16 in, medium"]
    >>> structure = mfg.WingStructure(items=[mfg.Ribs(stations=[0, 0.5, 1], stock=balsa)])
    """

    frame = None
    # Once placed (see `_placed()`): a frozen copy of its wing as given, where that sits in airplane axes, and whether
    # it is a mirror image
    _wing = None
    _xyz = None
    _axes = None
    _mirror = False

    def __init__(self, items: Sequence, name: str = "structure", symmetric: bool | None = None):
        self.items = list(items)
        self.name = name
        self.symmetric = symmetric

    def __repr__(self) -> str:
        return f"WingStructure '{self.name}' ({len(self.items)} items)"

    def _placed(self, pose, mirror, parent) -> list:
        """
        Placed with the whole tree (as for an analysis), it is one read-only part that keeps a frozen copy of its wing,
        and builds its volumes only when they are read (`_placed_volumes()`): so the analyses of an airplane with a
        structure run with unknowns of an `Opti`, and reading its volumes raises the error of `numbers_only()`.
        """
        from aerosandbox.geometry.parts import _copy_without_tree, _put

        new = _copy_without_tree(self)
        if hasattr(parent, "section_at"):
            _put(new, "_wing", _copy_without_tree(parent))
        if pose is not None:
            _put(new, "_xyz", pose.xyz + 0.0)  # Not the array of a frame, which the user may change
            if pose.axes is not None:
                _put(new, "_axes", pose.axes + 0.0)
        _put(new, "_mirror", bool(mirror))
        return [new]

    def _volumes_in(self, parent, pose, mirror: bool, kind, out: list) -> None:
        """Place its volumes (built from its wing `parent`) at `pose` into `out`; if placed already, as it was placed."""
        from aerosandbox.geometry.parts import _place

        if self._wing is not None:  # A placed structure (as in a placed airplane, also one saved and loaded)
            out.extend(self._placed_volumes())
            return
        _place(self._parts_in(parent), kind, self, pose, mirror, out)

    def _placed_volumes(self) -> list:
        """The volumes of a placed structure, in airplane axes, built now (or kept from the last build)."""
        from aerosandbox.geometry.parts import _Pose, _placed_structure_volumes

        if self._wing is None:
            raise TypeError(f"The structure '{self.name}' must be a part of a Wing.")
        pose = None if self._xyz is None else _Pose(self._xyz, self._axes)
        return _placed_structure_volumes(self, pose, self._mirror)

    def _parts_in(self, wing) -> list:
        """Its parts in the wing's axes, as `Group`s of `Volume`s; built again only when the wing or the items change."""
        from aerosandbox.common import _make
        from aerosandbox.geometry.parts import _source

        if not hasattr(wing, "section_at"):
            raise TypeError(f"The structure '{self.name}' must be a part of a Wing, not of a {type(wing).__name__}.")
        what = f"The structure '{self.name}' (`mfg.WingStructure`)"
        numbers_only(self.items, what)
        numbers_only(wing, what, wing._batch_shape())
        # The wing without its frame and parts, as a placed structure keeps it; and the structure as given
        bare = _make(type(wing))
        bare.__dict__.update({k: v for k, v in vars(wing).items() if k not in ("frame", "parts")})
        owner = _source(self)
        key = id(owner)
        cached = _BUILT.get(key)
        if cached is not None and cached[0]() is owner and cached[1] == bare and cached[2] == self.items:
            return cached[3]
        with optional_package("cad"):
            import shapely  # noqa: F401
        groups = _Build(self, wing).build()
        reference = weakref.ref(owner, lambda r: _BUILT.pop(key, None) if _BUILT.get(key, (None,))[0] is r else None)
        _BUILT[key] = (reference, bare.copy(), [item.copy() for item in self.items], groups)
        return groups
