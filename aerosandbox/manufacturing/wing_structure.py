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
  that opens to the other side; its parts form a `Group` of its name. With a `spar`, a sheet stands on each side of
  the gap, between the covers' insides: the wing's false spar, its aft face at the hinge point, and the surface's
  front spar, its front face on the bevel; the ribs end at their faces.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as onp

from aerosandbox.common import AeroSandboxObject
from aerosandbox.geometry._common import numbers_only

if TYPE_CHECKING:
    from aerosandbox.geometry.wing import Wing
    from aerosandbox.numpy.typing import Vectorizable
    from aerosandbox.manufacturing.materials import Stock
    from aerosandbox.structures._built_up import _Sections

_GROW = 1e-3  # How far a notch or a cut reaches past what it cuts [m], so that it cuts clean (judged)
_SLIVER = 1e-8  # Pieces of a cut rib smaller than this [m^2] are left out (judged: 0.01 mm^2)
_INSIDE = 1e-5  # How far its parts reach out of the wing's surface [m], as `WingStructure` states (`mfg.check()` reads it)
_SAME_FRACTION = 1e-9  # Span fractions closer than this are one station (rounding, as linspace's 0.6000000000000001 and 0.6)
_REPEATED = 1e-9  # Points of a rib's outline closer than this [m] are one (judged: far below any size of a part)
_END_ROUNDING = 1e-9  # [m] A cover's end that reaches into a rib's inset by less than this (2 x area / perimeter of the overlap)
# does so by rounding, and the rib is not cut to it (judged: far below any size of a part, far above float64 rounding)
_STEP = 1e-6  # The step [of the span fraction, or m] to the sections beside a rib, which give the skin's rulings there
_FIT_STEPS = 40  # Bisection steps to fit the leading- and trailing-edge stock inside the covers (to 1e-12 of the chord)
_SLICE_TOLERANCE = 1e-9  # [m] A piece's centers are fitted to its slanted slices when a refit moves none by more
_SLICE_ROUNDS = 10  # The most rounds of that fit (each contracts by about size / (length cos^2): 0.03 to 0.05)
_Sides = Literal["upper", "lower", "both"]  # The sides of the wing that a spar cap or a cover lies on
_SPAR_TOLERANCE = 2.5e-7  # [m] A spar at a hinge has sections until its straight pieces depart from its faces by no
# more than this (judged: a quarter of the 0.001 mm by which `mfg.check()` measures its thickness, so that the two faces'
# departures stay within that)
_BIG = 1e3  # [m], larger than any wing, for half-planes
_HOLE_POINTS = 32  # Points of a round hole's polygon, which contains the circle
_PLANK_ALLOWANCE = 2e-3  # [m] Planks of a cover are this much narrower than their sheets: 1 mm at each edge, for the
# margins of a cut file (`mfg.nest(margin=)`, by default its gap, 0.5 mm) (judged)

# Groups of parts that are meant to touch (glue lines), for the checks of interference
TOUCHING = (
    ("rib", "spar_cap"), ("rib", "skin"), ("rib", "film"), ("rib", "shear_web"), ("rib", "leading_edge"),
    ("rib", "trailing_edge"), ("rib", "spar"), ("rib", "hinge_spar"), ("spar_cap", "shear_web"), ("spar_cap", "skin"),
    ("spar_cap", "film"), ("skin", "film"), ("skin", "leading_edge"), ("skin", "trailing_edge"), ("skin", "hinge_spar"),
    ("film", "leading_edge"), ("film", "trailing_edge"), ("film", "hinge_spar"),
)  # fmt: skip


##### Layout items


def _size(stock: "Stock", name: str) -> float:
    """A size of a stock (its "thickness", "width" or "diameter") [m], which the part needs."""
    size = getattr(stock, name)
    if size is None:
        raise ValueError(f"The stock '{stock.name}' has no {name}, which this part needs.")
    return float(size)


def _thickness(item) -> float:
    """The thickness of a skin, film or shear web [m]: its own, or its stock's."""
    return _size(item.stock, "thickness") if item.thickness is None else float(item.thickness)


class Layer(AeroSandboxObject):
    """
    One layer of a spar cap: a strip (stacked on the one before) or a rod (beside it), from the root to `ends_at`.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    stock : Stock
        A strip (its `thickness` and `width`) or a rod (its `diameter`).
    ends_at : float
        The span fraction where it ends (see `Wing.section_at()`): each layer ends at or before the one before it. It may
        be an unknown of an `Opti` for `WingStructure.sections()`, whose stations move with it.
    """

    def __init__(self, stock: "Stock", ends_at: "Vectorizable" = 1.0):
        self.stock = stock
        self.ends_at = ends_at

    def __repr__(self) -> str:
        return f"Layer({self.stock.name!r}, ends_at={self.ends_at})"


class JigTabs(AeroSandboxObject):
    """
    Tabs on each rib, from its lower edge down to a flat building board, the plane z = `datum_z` of the wing's axes, so
    that a twisted wing builds on a flat board: the lower edge of each tab's lower face stands on it. Each reaches up
    into the rib to its mean line, and stays between the rib's ends (at its edge stock, which it would overlap). A
    tab whose center the rib does not reach is left out.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    datum_z : float
        The board's height [m], in the wing's axes.
    width : float
        Each tab's width along the chord [m] (judged default: 4 mm, stiff enough to stand on).
    x_over_c : sequence of float
        Where the tabs are centered, as fractions of the chord.
    """

    def __init__(self, datum_z: float, width: float = 4e-3, x_over_c: Sequence[float] = (0.15, 0.75)):
        self.datum_z = datum_z
        self.width = width  # Judged default: stiff enough to stand on
        self.x_over_c = tuple(x_over_c)


class Ribs(AeroSandboxObject):
    """
    Ribs at span fractions `stations`, cut from sheet `stock`, each centered on its plane.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    stations : array-like
        The span fractions (see `Wing.section_at()`). A rib at 0 or 1 (in the section's plane) moves in by half its
        thickness, so that its face lies on the wing's end plane. An end rib lies parallel to the end plane, also
        with dihedral; at a root where a symmetric wing's halves meet, that plane is the plane of symmetry.
    stock : Stock
        A sheet.
    plane : str | array-like
        "section" (the default): each rib in the plane of the wing's cross-section there, interpolated along the
        rulings; "flight": parallel to the flight direction (normal to y); or a normal [x, y, z] in the wing's axes.
        The plane passes through the leading edge of the section at the station. Each rib is cut to where the web,
        caps, edge stock and spars lie between its two faces, so that it clears them also where they meet it at an
        angle (sweep, dihedral, a rib at an angle).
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
        *,
        plane: Literal["section", "flight"] | Sequence[float] = "section",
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
    ending at its own station, which staggers the ends. Each layer is a `Sweep` along the wing, one per bay, its ends cut
    by the bay's end planes (so a swept cap's length and mass include 1 / cos(sweep)), see `WingStructure`.
    A cap sits on the innermost of the covers' insides across its whole width: one that straddles a cover's end (a
    cap at a D-box's aft edge) sits on that cover, leaving a gap of its thickness on the other side, where builders
    fit a cap strip or sand.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    x_over_c : float
        Where along the chord its center lies (an unknown of an `Opti` too, for `WingStructure.sections()`).
    layers : list[Layer]
        From the skin in: strips stack, rods lie side by side (first in the middle, then aft, forward, ...).
    side : str
        "upper", "lower" or "both".
    width : float | None
        The width of a strip [m]. Default: the first layer's stock's `width`.
    """

    def __init__(
        self, x_over_c: "Vectorizable", layers: Sequence[Layer], *, side: _Sides = "both", width: float | None = None
    ):
        if side not in ("upper", "lower", "both"):
            raise ValueError(f'`side` must be "upper", "lower" or "both", not {side!r}.')
        from aerosandbox.numpy import is_number

        ends = [layer.ends_at for layer in layers]  # Numbers are checked; unknowns (for `sections()`) are the optimizer's
        if not layers or any(is_number(a) and is_number(b) and b > a for a, b in zip(ends, ends[1:])):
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
    """
    A rod or tube along the wing, centered between the covers' insides, through round holes in the ribs.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    stock : Stock
        A rod or tube (its `diameter`, and a tube's `inner_diameter`).
    x_over_c : float
        Where along the chord its center lies.
    """

    def __init__(self, stock: "Stock", x_over_c: float):
        self.stock = stock
        self.x_over_c = x_over_c


class ShearWeb(AeroSandboxObject):
    """
    A shear web between the first `SparCap`'s upper and lower stacks (their inner faces), of sheet `stock`, its grain at
    `grain_deg` from the span; it cuts each rib into a nose and a tail. A `FormedSheet` between each two stations where
    the wing or the stacks change, and between neighboring ribs: a piece per rib bay, as builders fit them, so that a web
    with its grain across the span (the default) comes from a sheet as sold; a bay wider across the grain than the
    stock's sheets (less 2 mm, as for planks) in even pieces along the span, edge-glued, each its own part, such as
    "shear web 1.2 piece 1", their joints in planes between the bay's end planes. Each bay ends in its rib's own
    mid-plane (the plane the rib is cut in, also for ribs at an angle), so that two bays' pieces meet inside the rib's
    slot without a gap; at the wing's ends, and where the stacks change, it ends in the section's plane (at the ends,
    the end plane, which the end rib's outer face lies on).

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    stock : Stock
        A sheet.
    between : str
        "caps": between the first `SparCap`'s stacks.
    grain_deg : float
        The angle of its grain from the span [degrees]: 90 (the default), vertical.
    thickness : float | None
        Its thickness [m], which may be an unknown of an `Opti` for `WingStructure.sections()` (the parts take numbers,
        `sol(structure)`); None (the default): the stock's.
    """

    thickness = None  # Also for a `ShearWeb` saved before it could be given

    def __init__(
        self, stock: "Stock", between: Literal["caps"] = "caps", grain_deg: float = 90.0, *, thickness: "Vectorizable | None" = None
    ):
        if between != "caps":
            raise ValueError('A `ShearWeb` lies between the caps: `between="caps"`.')
        self.stock = stock
        self.between = between
        self.grain_deg = grain_deg
        if thickness is not None:
            self.thickness = thickness


class Skin(AeroSandboxObject):
    """
    A sheet over the stretch `chord` (fractions of the chord) of the outline, on the upper, the lower or both sides: a
    D-box (`chord=(0, 0.3)`, both sides, around the nose) or a full skin. A `FormedSheet` in each bay between the wing's
    cross-sections (and a control surface's ends), formed to its mid-surface; the ribs move in under it only there.
    A cover wider than its stock's sheets as sold (`stock.sold_as`, less 2 mm for the cut file's margins) is cut along
    its rulings into spanwise planks, edge-glued, as few as fit and as even as they go: each its own part, such as
    "skin 1.1 plank 2", with an exact flat pattern. The whole cover's faces, the outline's offsets cut where they cross
    themselves round a nose sharper than the sheet's thickness, are cut with it, so that a seam there leaves no fold.
    Between the stations its faces are ruled; where an offset crosses itself round such a nose, the curve of the
    crossing is not straight, so the inner face departs from the inset of a rib between the stations (by up to 0.043 mm
    under sd7037's nose at a chord of 0.15 m, with 1/32 in balsa): `mfg.check()` measures that departure and allows it
    in the covers' contact with the ribs.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    stock : Stock
        A sheet (a film's: `Film`).
    chord : tuple[float, float]
        The stretch it covers, as fractions of the chord (numbers, or unknowns of an `Opti` for
        `WingStructure.sections()`).
    side : str
        "upper", "lower" or "both".
    grain_deg : float
        The angle of its grain from the span [degrees].
    thickness : float | None
        Its thickness [m], which may be an unknown of an `Opti` for `WingStructure.sections()` (the parts take numbers,
        `sol(structure)`); None (the default): the stock's.
    """

    _group = "skin"
    thickness = None  # Also for a `Skin` saved before it could be given

    def __init__(
        self, stock: "Stock", *, chord: tuple[float, float] = (0.0, 1.0), side: _Sides = "both", grain_deg: float = 0.0,
        thickness: "Vectorizable | None" = None,
    ):
        if side not in ("upper", "lower", "both"):
            raise ValueError(f'`side` must be "upper", "lower" or "both", not {side!r}.')
        self.stock = stock
        self.chord = tuple(chord)
        self.side = side
        self.grain_deg = grain_deg
        if thickness is not None:
            self.thickness = thickness


class Film(Skin):
    """
    A covering film over the stretch `chord` of the outline (all of it by default), outside any skin.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    _group = "film"


class LeadingEdge(AeroSandboxObject):
    """
    Leading-edge stock, as far forward as it fits inside the covers, centered between them; the ribs start at its aft
    face. A `Sweep` in each bay, its ends cut by the bay's end planes.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    stock : Stock
        A strip: its `width` lies along the chord, its `thickness` across.
    """

    def __init__(self, stock: "Stock"):
        self.stock = stock


class TrailingEdge(LeadingEdge):
    """
    Trailing-edge stock, as far aft as it fits inside the covers; the ribs end at its front face. As `LeadingEdge`.

    Experimental: its names, arguments and results may change in any 5.x release.
    """


class ControlSurfaceSplit(AeroSandboxObject):
    """
    Splits the ribs, skins and trailing-edge stock at the hinge line of the wing's `ControlSurface` named `name` (its
    `hinge_point` over the sections where it applies), and makes the moving part its own `Group` of that name. Ribs at
    its ends are split too; films are not (a film may be the hinge). The fixed part of a rib ends square to the chord at
    the hinge point, on the wing's surface; the moving part starts `gap` aft of it.

    With a `spar`, a sheet closes each side of the gap, between the covers' insides (its height follows them at each
    face): on the wing's side a false spar ("Aileron false spar 2", in the group "false spars"), square to the chord, its
    aft face at the hinge point; on the surface's side its front spar ("Aileron front spar 2", in the surface's group),
    its front face where the moving ribs started, leaning with the bevel. Each is a `FormedSheet` per bay of the wing,
    its grain along the span, its ends in the bay's end planes, as the edge stock's are; in a plane at an angle to it
    (sweep, a twisted bay), its faces are its thickness / cos apart, so that it is as thick as its stock. Where its
    faces are not straight along the span (a twisted bay, a swept hinge), it has sections within the bay, as many as
    keep its straight pieces within 0.25 um of its faces, on the covers' insides, and its thickness in the middle
    between two sections within 0.001 mm of its stock's, which `mfg.check()` measures (across its mesh's triangles, up
    to 0.4% less on a bay swept 30 degrees and twisted 4). The ribs end at the spar's face where it lies between their
    faces, so they are shorter by its thickness. A rib outside the split that reaches into its span (one less than half
    its thickness past the split's end) is not cut: it would jam the surface, and `mfg.check()` finds it overlapping
    the spars' ends; move it. A spar longer or wider than its stock's sheets comes in pieces along the span, as a shear web does ("...
    piece 1"). Their kind is "hinge_spar". `mfg.check()` turns the moving parts to the ends of their travel, the
    `ControlSurface`'s `deflection_limits_deg`.

    Experimental: its names, arguments and results may change in any 5.x release.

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
    spar : Stock | None
        A sheet for the spars at the hinge, on both sides of the gap; None (the default): none, the ribs' ends open.
    """

    spar = None  # Also for a `ControlSurfaceSplit` saved before it could be given

    def __init__(
        self, name: str, *, gap: float = 1e-3, bevel_deg: float = 0.0, hinge: Literal["upper", "lower"] = "lower",
        spar: "Stock | None" = None,
    ):
        if hinge not in ("upper", "lower"):
            raise ValueError(f'`hinge` must be "upper" or "lower", not {hinge!r}.')
        self.name = name
        self.gap = gap
        self.bevel_deg = bevel_deg
        self.hinge = hinge
        if spar is not None:
            self.spar = spar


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
    index = onp.arange(count)
    before = (index - 1) % count if closed else onp.maximum(index - 1, 0)
    after = index if closed else onp.minimum(index, count - 2)
    a, b, d_a, d_b = n[before], n[after], d[before][:, None], d[after][:, None]
    if not closed:  # The ends: square to their own edges
        a[0], d_a[0] = b[0], d_b[0]
        b[-1], d_b[-1] = a[-1], d_a[-1]
    determinant = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[:, None]
    parallel = onp.abs(determinant) < 1e-12
    safe = onp.where(parallel, 1.0, determinant)
    # Where the two offset lines a . v = d_a and b . v = d_b meet (Cramer's rule)
    meet = onp.concatenate([d_a * b[:, 1:] - a[:, 1:] * d_b, a[:, :1] * d_b - b[:, :1] * d_a], axis=1) / safe
    moved = p + onp.where(parallel, (d_a * a + d_b * b) / 2, meet)
    if not closed:
        moved[0], moved[-1] = p[0] + d_b[0] * b[0], p[-1] + d_a[-1] * a[-1]
    step = onp.zeros(count, dtype=bool) if steps is None else onp.asarray(steps, dtype=bool).copy()
    if not closed:
        step[[0, -1]] = False
    if not onp.any(step):
        return moved
    out = onp.empty((count + int(onp.sum(step)), 2))
    first = index + onp.cumsum(step) - step  # Where each point's (first) offset point goes
    out[first] = onp.where(step[:, None], p + d_a * a, moved)
    out[first[step] + 1] = (p + d_b * b)[step]
    return out


def _ended(chain: onp.ndarray, xc: onp.ndarray, close: float) -> onp.ndarray:
    """
    An open polyline (n, 2) whose last points, at x/c `xc` rising to its end, end at x/c `close`: those beyond it move
    onto the polyline's last piece before it, evenly, up to its point at `close`, so it keeps its points.
    """
    beyond = xc > close
    if not beyond[-1] or beyond.all():
        return chain
    m = len(chain) - 1 - int(onp.argmax(~beyond[::-1]))  # The last point before `close`
    s = (close - xc[m]) / (xc[m + 1] - xc[m])
    end = chain[m] + s * (chain[m + 1] - chain[m])
    out = chain.copy()
    share = onp.linspace(0, 1, len(chain) - m)[1:, None]
    out[m + 1 :] = (1 - share) * chain[m] + share * end
    return out


def _without_loops(chain: onp.ndarray, corner: int | None = None) -> onp.ndarray:
    """
    An open polyline (n, 2) without the loops that an offset makes where it moves in further than the outline's radius
    of curvature (a sheet thicker than a sharp nose's radius): it is cut where it crosses itself, as the offset of a
    region is, and the points of each loop, the widest first, move onto the path from the point before it to the
    crossing (where its point `corner` goes, such as the leading edge's, the same at every station, if it is in the
    loop; else its point nearest the crossing) and on to the point after it, so the polyline keeps its points, which
    match from station to station.
    """
    for _ in range(len(chain)):  # Each pass removes a loop
        a, b = chain[:-1], chain[1:]
        d = b - a
        # Segments i and j cross where a_i + s d_i = a_j + r d_j, 0 <= s, r <= 1
        cross = d[:, None, 0] * d[None, :, 1] - d[:, None, 1] * d[None, :, 0]
        w = a[None, :, :] - a[:, None, :]
        with onp.errstate(divide="ignore", invalid="ignore"):
            s = (w[..., 0] * d[None, :, 1] - w[..., 1] * d[None, :, 0]) / cross
            r = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / cross
        i, j = onp.nonzero((cross != 0) & (s >= 0) & (s <= 1) & (r >= 0) & (r <= 1))
        keep = j >= i + 2
        if not onp.any(keep):
            break
        i, j = i[keep], j[keep]
        widest = int(onp.argmax(j - i))
        first, last = int(i[widest]), int(j[widest]) + 1  # Points first + 1 to last - 1 are in the loop
        crossing = a[first] + s[first, last - 1] * d[first]  # Of segments first and last - 1
        nearest = first + 1 + int(onp.argmin(onp.linalg.norm(chain[first + 1 : last] - crossing, axis=1)))
        at = corner if corner is not None and first < corner < last else nearest
        k = onp.arange(first + 1, last)[:, None]  # Evenly from the point before to the crossing, then to the point after
        to, on = (k - first) / (at - first), (k - at) / (last - at)
        moved = onp.where(k <= at, (1 - to) * chain[first] + to * crossing, (1 - on) * crossing + on * chain[last])
        chain = chain.copy()
        chain[first + 1 : last] = moved
    return chain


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


def _slice(st: "_Station", along: onp.ndarray, up: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
    """
    The slice that the station's plane cuts from a straight piece along the unit vector `along`, its height along `up`
    (as `Sweep._frames()` makes its axes): its section's axes (across, up) projected along the piece onto the plane, in
    (u, v), so that the slice is center + x A + y B over the section's (x, y). The square section where the piece is
    square to the plane; stretched by 1 / cos and sheared where it is not.
    """
    up = up / onp.linalg.norm(up)
    up = up - onp.dot(up, along) * along
    up = up / onp.linalg.norm(up)
    across = onp.cross(up, along)
    slope = onp.dot(along, st.normal)
    project = lambda v: ((v - onp.dot(v, st.normal) / slope * along) @ st.axes)[[0, 2]]
    return project(across), project(up)


def _rotation_frame(origin, axes):
    """A `Frame` that puts a part's own axes at `axes` (columns), its origin at `origin`."""
    from scipy.spatial.transform import Rotation

    from aerosandbox.geometry.parts import Frame

    turn = Rotation.from_matrix(onp.array(axes, dtype=float)).as_rotvec()  # A copy: SciPy 1.15 refuses read-only arrays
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
    inset: Any = None  # Its inset by the covers, once found (see `_Build._inset_of()`)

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
        here = self.to_3d(self.points)
        edges = onp.roll(here, -1, axis=0) - here

        def factor(rulings):
            skin = onp.cross(edges, (rulings + onp.roll(rulings, -1, axis=0)) / 2)
            size = onp.linalg.norm(skin, axis=1)
            cosine = onp.sqrt(onp.clip(1 - (skin @ self.normal / onp.where(size == 0, 1, size)) ** 2, 1e-12, 1))
            return onp.where(size == 0, 1.0, 1 / cosine)

        # Of the skin on each side: they differ at a kink between two panels, where each panel's skin ends
        self.factor = onp.maximum(factor(here - a), factor(b - here))
        # The skin's inward unit normal at each edge, across the edge and the rulings (both panels' at a kink): not the
        # plane's own normal to the edge where the plane is not normal to the skin, such as at a symmetric wing's
        # root with dihedral, where rulings that run aft tilt the skin about them
        rulings = b - a
        skin = onp.cross(edges, (rulings + onp.roll(rulings, -1, axis=0)) / 2)
        inward = self.direction_3d(_left_normals(self.points, True))
        skin *= onp.sign(onp.sum(skin * inward, axis=1))[:, None]
        size = onp.linalg.norm(skin, axis=1)[:, None]
        self.skin = onp.where(size == 0, inward, skin / onp.where(size == 0, 1, size))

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


def _across_grain(flat: onp.ndarray, i: int, grain_deg: float) -> onp.ndarray:
    """The direction across the grain (at `grain_deg` from the span) of a flat pattern (2, n, 2) cut from ruling i
    (from its first station to its second, its own pattern's span)."""
    span = (flat[1, i] - flat[0, i]) / onp.linalg.norm(flat[1, i] - flat[0, i])
    g = onp.radians(grain_deg)
    return onp.array([-span[1], span[0]]) * onp.cos(g) - span * onp.sin(g)


def _sheet_width(stock: "Stock") -> float | None:
    """How wide a piece of a stock sold in sheets may be across the grain [m]: the sheet's width less
    `_PLANK_ALLOWANCE`; None for a stock without a sheet size."""
    size = stock.sold_as
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        return None
    return float(size[1]) - _PLANK_ALLOWANCE


def _planks(sections: onp.ndarray, stock: "Stock", grain_deg: float) -> list[tuple[int, int]]:
    """
    A cover's mid-surface between two stations (2, n, 3), cut along its rulings into spanwise planks, each the rulings
    (first, last) of its sections, neighbors sharing the ruling of their seam: as few as fit across the grain (at
    `grain_deg` from the span) in the width of the stock's sheets as sold less `_PLANK_ALLOWANCE`, and as even as they
    go (the widest as narrow as it can be). One plank, the whole, if it fits, or if the stock has no sheet size. A plank
    of one strip between two rulings that is still wider is kept (the cut files say so).
    """
    from aerosandbox.geometry.part_shapes import FormedSheet

    n = sections.shape[1]
    limit = _sheet_width(stock)
    if limit is None:
        return [(0, n - 1)]
    flat = FormedSheet(sections, 1.0)._unrolled().reshape(2, n, 2)  # Each plank's own pattern is a rigid copy of its part

    def widths(i: int) -> onp.ndarray:
        """Across the grain, of the planks from ruling i to each ruling after it (and itself)."""
        projected = flat[:, i:] @ _across_grain(flat, i, grain_deg)
        return onp.maximum.accumulate(projected.max(axis=0)) - onp.minimum.accumulate(projected.min(axis=0))

    def seams(limit: float) -> list[int]:
        out = [0]
        while out[-1] < n - 1:
            fits = onp.flatnonzero(widths(out[-1]) <= limit)
            out.append(out[-1] + max(int(fits[-1]) if len(fits) else 0, 1))
        return out

    found = seams(limit)
    if len(found) > 2:  # Even: the least limit that needs no more planks
        low = 0.0
        for _ in range(50):
            middle = (low + limit) / 2
            if len(seams(middle)) == len(found):
                limit = middle
            else:
                low = middle
        found = seams(limit)
    return list(zip(found[:-1], found[1:]))


def _web_pieces(sections: onp.ndarray, normals: onp.ndarray, stock: "Stock", grain_deg: float) -> list[tuple]:
    """
    A web's piece between two stations (2, 2, 3), with its end planes' normals (2, 3), cut along the span into pieces
    by the planks' rule (`_planks()`): as few as fit across the grain in the stock's sheets, and as even as they go,
    here equal in span, their number in closed form: ceil(edges / (limit - ends)), with the bay's edges and ends
    across the grain and the sheet's usable width `limit`, so a sheet only just wider across the grain than the ends
    (a 12 mm sheet at 45 degrees) gives many narrow pieces, but never more than that; one piece, the whole, if even its
    ends are wider than that (the cut files say so). So too along the grain, in the sheet's usable length (a web with
    its grain along the span, a spar at a hinge). Each piece's (sections, normals), its ends between the given ones on
    the piece's ruled surface, and in planes between theirs, which its neighbor shares.
    """
    from aerosandbox.geometry.part_shapes import FormedSheet

    def cut(m: int) -> list[tuple]:
        s = onp.linspace(0, 1, m + 1)[:, None, None]
        ends = (1 - s) * sections[0] + s * sections[1]
        planes = (1 - s[:, 0]) * normals[0] + s[:, 0] * normals[1]
        planes /= onp.linalg.norm(planes, axis=1, keepdims=True)
        return [(ends[k : k + 2], planes[k : k + 2]) for k in range(m)]

    # Across (and along) the grain, in its flat pattern (station, point): each end's extent, its height's, and each
    # edge's along the span; a piece of 1 / m of the span is at most ends + edges / m wide (long)
    flat = FormedSheet(sections, 1.0)._unrolled().reshape(2, 2, 2)
    across = _across_grain(flat, 0, grain_deg)
    size = stock.sold_as
    count = 1
    if isinstance(size, (tuple, list)) and len(size) == 2:
        along = onp.array([across[1], -across[0]])
        for direction, limit in ((across, float(size[1]) - _PLANK_ALLOWANCE), (along, float(size[0]) - _PLANK_ALLOWANCE)):
            ends = float(onp.max(onp.abs((flat[:, 1] - flat[:, 0]) @ direction)))
            edges = float(onp.max(onp.abs((flat[1] - flat[0]) @ direction)))
            if ends < limit:  # Else no piece fits: one, which the cut files say is too wide (long)
                count = max(count, int(onp.ceil(edges / (limit - ends))))
    return cut(count)


def _between(meshes, origin, normal, half: float) -> onp.ndarray:
    """The points (m, 3) of meshes ((points, faces), ...) within `half` of the plane (origin, unit normal): their
    vertices there, and where their edges cross the planes `half` to each side of it."""
    found = []
    for points, faces in meshes:
        d = (points - origin) @ normal
        edges = onp.unique(onp.sort(onp.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
        a, b = edges[:, 0], edges[:, 1]
        found.append(points[onp.abs(d) <= half])
        for level in (-half, half):  # Where its edges cross the rib's faces
            crossing = (d[a] - level) * (d[b] - level) < 0
            s = (level - d[a][crossing]) / (d[b][crossing] - d[a][crossing])
            found.append(points[a[crossing]] + s[:, None] * (points[b[crossing]] - points[a[crossing]]))
    return onp.concatenate(found)


def _signed_area(points: onp.ndarray) -> float:
    u, v = points[:, 0], points[:, 1]
    return float(onp.sum(u * onp.roll(v, -1) - onp.roll(u, -1) * v) / 2)


def _covers_edge(cover: Skin, side: str, x: float) -> bool:
    """Whether a cover covers an edge with this x/c in its middle, on this side; x/c clipped to [0, 1], so a cover from
    0 (or to 1) reaches the outline's own nose (or end), whatever its x/c there (below 0 at a cambered NACA nose)."""
    return cover.side in ("both", side) and cover.chord[0] <= min(max(x, 0.0), 1.0) <= cover.chord[1]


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
        spans = onp.asarray(wing.span(per_section=True), dtype=float).ravel()
        self.span_length = float(onp.sum(spans))
        self.xsec_fractions = onp.concatenate([[0.0], onp.cumsum(spans) / self.span_length])
        self.xc = onp.asarray(wing._outline_coordinates()[0], dtype=float)[:, 0]
        self.cover_cuts = [(s, x) for c in self.covers for s in ("upper", "lower") if c.side in ("both", s) for x in c.chord]
        self._stations: dict = {}
        self._centers: dict = {}
        self._web_shapes: list = []  # The web's pieces, once built, which the ribs' slots fit
        self._stock_shapes: dict = {}  # The `Sweep`s of each cap's side, spar and edge stock, which the ribs are cut to
        self._layers: dict = {}  # Each cap's side's layer's pieces, (from, to, `Sweep`), on which the next and the web sit
        self.hinges = [self._hinge_of(split) for split in self.splits]

    def station(self, span_fraction: float, plane=None) -> _Station:
        key = (round(span_fraction, 12), None if plane is None else tuple(onp.round(onp.concatenate(plane), 12)))
        if key not in self._stations:
            self._stations[key] = _Station(self.wing, span_fraction, plane, self.xc)
        return self._stations[key]

    def _hinge_of(self, split: ControlSurfaceSplit) -> list[tuple[float, float, float]]:
        """The panels of the control surface: (from, to) in span fractions, and the hinge point (x/c) of each, as its
        cross-section's `ControlSurface` gives it for that panel."""
        panels = []
        for i, xsec in enumerate(self.wing.xsecs[:-1]):
            for surface in xsec.control_surfaces:
                if surface.name == split.name:
                    if not surface.trailing_edge:
                        raise ValueError(f"The control surface '{split.name}' is on the leading edge; only trailing-edge ones split.")
                    panels.append((float(self.xsec_fractions[i]), float(self.xsec_fractions[i + 1]), float(surface.hinge_point)))
        if not panels:
            raise ValueError(f"The wing '{self.wing.name}' has no control surface named '{split.name}'.")
        return panels

    def _split_at(self, span_fraction: float, strictly: bool = False):
        """
        The split whose panels hold this span fraction, and the hinge x/c of that panel, or None. Where two panels meet,
        the outer one's (as `Wing.section_at()` takes the outer side of a step).
        """
        f = span_fraction
        for split, panels in zip(self.splits, self.hinges):
            for a, b, hinge in panels:
                if (a < f < b) if strictly else (a - 1e-12 <= f < b - 1e-12):
                    return split, hinge
            for a, b, hinge in panels:
                if not strictly and abs(f - b) <= 1e-12:  # The outer end of its last panel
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
                    total += _thickness(c) / 2
                    break
                if sides[e] and _covers_edge(c, sides[e], middle[e]):
                    total += _thickness(c)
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
            st.inner = _largest(shapely.make_valid(shapely.Polygon(self._inset_of(st)[0])))
        return st.inner

    def _inset_of(self, st: _Station):
        """`inset(st)` with the covers' cuts only, once for each station."""
        if st.inset is None:
            st.inset = self.inset(st)
        return st.inset

    def on_cover(self, st: _Station, side: str, x_over_c: float):
        """
        The point on the covers' inside at x/c on a side, the direction there (aft), and the inward normal, as long as a
        unit of thickness normal to the skin is in the plane (1 / cos(the angle between the plane and the skin), as the
        covers' insets), so that what stacks on the covers lies on them also in a plane at an angle to the skin.
        """
        # On the station's inset (the edge that holds x/c lies on the same line, cut there or not)
        _, points, xc, sides, distances, edge_of, _ = self._inset_of(st)
        n = _left_normals(points, True)
        m = len(points)
        for e in range(m):
            f = (e + 1) % m
            if sides[e] == side and min(xc[e], xc[f]) <= x_over_c <= max(xc[e], xc[f]) and xc[e] != xc[f]:
                s = (x_over_c - xc[e]) / (xc[f] - xc[e])
                tangent = points[f] - points[e]
                tangent = tangent / onp.linalg.norm(tangent) * (1 if tangent[0] >= 0 else -1)
                return points[e] + s * (points[f] - points[e]) + distances[e] * n[e], tangent, n[e] * st.factor[edge_of[e]]
        raise ValueError(f"No point at x/c = {x_over_c} on the {side} side.")

    @staticmethod
    def _skin_normal(st: _Station, side: str, x_over_c: float) -> onp.ndarray:
        """The skin's inward unit normal (3,) at x/c on a side, of the outline's edge that holds it (`_Station.skin`)."""
        m = len(st.points)
        for k in _Station.chain(side, m, st.i_le, st.closed)[:-1]:
            lo, hi = sorted((st.xc[k], st.xc[(k + 1) % m]))
            if lo <= x_over_c <= hi and lo != hi:
                return st.skin[k]
        raise ValueError(f"No point at x/c = {x_over_c} on the {side} side.")

    def on_cap(self, st: _Station, side: str, cap: "SparCap", span_fraction: float, slice=None):
        """
        `on_cover()` at the cap's x/c, moved in onto the innermost of its side's covers' insides across the cap's width (its
        `_extent()` along the cover): a cap that straddles a cover's end sits on that cover, leaving a gap of its
        thickness on the other side. With a piece's `slice` (A, B) there (`_slice()`), its width runs along A and its
        height along B, and the point moves in along B: (point, A, B), A aft; else (point, the tangent, the normal).
        """
        point, tangent, normal = self.on_cover(st, side, cap.x_over_c)
        a, b = cap._extent(span_fraction)
        inward = normal / onp.linalg.norm(normal)
        ring, _, _, sides, _, _, steps = self._inset_of(st)  # The covers' insides (a step where a cover ends)
        # Of this side only: each of the ring's points (two at a step, as `_offset()` makes them) is its outline's
        # point's, which is on this side if an edge beside it is
        mine = ((sides == side) | (onp.roll(sides, 1) == side))[onp.repeat(onp.arange(len(sides)), 1 + onp.asarray(steps, dtype=int))]
        ring, mine = onp.vstack([ring, ring[:1]]), onp.append(mine, mine[0])
        if slice is None:
            across, up, toward = tangent, normal, inward
            along, depth = (ring - point) @ tangent, (ring - point) @ inward
        else:  # In the slice's own axes: (ring - point) = along A + depth B
            across, up = slice
            across = across if across @ tangent >= 0 else -across
            toward = up
            along, depth = onp.linalg.solve(onp.column_stack([across, up]), (ring - point).T)
        found = [depth[mine & (along >= a) & (along <= b)]]
        for s in (a, b):  # Where the insides cross the sides of the cap's strip
            d0, d1 = along[:-1] - s, along[1:] - s
            crossing = (d0 * d1 < 0) & mine[:-1] & mine[1:]
            t = d0[crossing] / (d0[crossing] - d1[crossing])
            found.append(depth[:-1][crossing] + t * (depth[1:][crossing] - depth[:-1][crossing]))
        shift = max(0.0, float(onp.max(onp.concatenate(found), initial=0.0)))
        return point + toward * shift, across, up

    def _stack_inner(self, st, cap, side, span_fraction, thickness: float):
        """
        Where a web of this `thickness` meets the stack's inner face at the cap's center (u, v): along the normal from
        the cap's point on the covers, where the web's end, across its thickness, clears the inner face of the stack's
        innermost layer there (of a rod's, the center one's), as fitted; the stack's thickness along the normal where
        that is within `_SLICE_TOLERANCE` (as the caps' square fit).
        """
        point, _, normal = self.on_cap(st, side, cap, span_fraction)
        height = cap.thickness_at(span_fraction)
        k = 0 if cap._rods() else len(cap._present(span_fraction)) - 1
        half = height / 2 if cap._rods() else _size(cap.layers[k].stock, "thickness") / 2
        base, toward = st.to_3d(point), st.direction_3d(normal)
        across = st.direction_3d(onp.array([-normal[1], normal[0]]) / onp.linalg.norm(normal))  # Across the web's line
        found = []
        for origin, up, along in self._faces(self._layers[id(cap), side, k], st.span_fraction, half):
            web = onp.cross(along, toward)  # The web's normal, of a web along the cap
            side_step = across * thickness / 2 / abs(across @ web / onp.linalg.norm(web))  # To its faces, in the plane
            found.append(float(((origin - base) @ up + abs(side_step @ up)) / (toward @ up)))
        reach = max(found, default=height)
        return point + normal * (height if abs(reach - height) * onp.linalg.norm(normal) <= _SLICE_TOLERANCE else reach)

    def _beside(self, pieces, start: float, end: float, diameter: float, first: float, slot: int):
        """
        A rod of a cap's row over the bay from `start` to `end`, beside the first rod's piece there (of `pieces`: (from,
        to, `Sweep`), of diameter `first`): along it, in its frame, `slot` diameters aft of it (forward if negative), on
        the same face (its axis `diameter` / 2 off it), cut by the bay's end planes; so neighbors lie side by side,
        touching.
        """
        from aerosandbox.geometry.part_shapes import Sweep

        piece = next(shape for a, b, shape in pieces if a <= start and end <= b)
        across, up, along = piece._frames()[0][2]
        a, b = self.station(start), self.station(end)
        across = across if across @ a.axes[:, 0] >= 0 else -across  # Aft
        line = piece.path[0] + across * slot * diameter + up * (diameter - first) / 2
        ends = [line + along * float((st.origin - line) @ st.normal / (along @ st.normal)) for st in (a, b)]
        return Sweep(section=diameter, path=onp.array(ends), up=up, start_normal=a.normal, end_normal=b.normal)

    @staticmethod
    def _below_up(pieces, start: float, end: float) -> onp.ndarray:
        """The height direction of the piece of `pieces` (from, to, `Sweep`) under the bay from `start` to `end`."""
        return next(shape._frames()[0][2][1] for a, b, shape in pieces if a <= start and end <= b)

    @staticmethod
    def _faces(pieces, span_fraction: float, height: float) -> list:
        """The planes (a point, the normal, and the piece's direction) `height` along the height of each of the `pieces`
        (from, to, `Sweep`) that reach this span fraction, from its path."""
        out = []
        for start, end, shape in pieces:
            if start <= span_fraction <= end:
                _, up, along = shape._frames()[0][2]
                out.append((shape.path[0] + up * height, up, along))
        return out

    def _on_layer(self, st: _Station, side: str, cap: "SparCap", f: float, slice, under):
        """
        `on_cap()` with a piece's `slice` (A, B), on the layer below instead of the covers: the point moved along B from
        the cover's point until the slice's outer edge, across the cap's width, clears the inner face of each of its
        pieces that reach the station (`under`: those pieces, and half their thickness).
        """
        point, tangent, _ = self.on_cover(st, side, cap.x_over_c)
        across, up = slice
        across = across if across @ tangent >= 0 else -across
        base, a3, b3 = st.to_3d(point), st.direction_3d(across), st.direction_3d(up)
        shift = max(
            float((origin - base - x * a3) @ n / (b3 @ n)) for origin, n, _ in self._faces(under[0], f, under[1]) for x in cap._extent(f)
        )
        return point + up * shift, across, up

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
        self._hinge_spars(groups, moving)
        self._ribs(groups, moving)
        out = [Group(name=name, parts=parts) for name, parts in groups.items() if parts]
        return out + [Group(name=name, parts=parts) for name, parts in moving.items() if parts]

    def _paths(self, end: float, extra=()) -> onp.ndarray:
        fractions = sorted({0.0, float(end), *[f for f in self.xsec_fractions if f < end], *[f for f in extra if f < end]})
        kept = [fractions[0]]
        for f in fractions[1:]:  # One station for fractions within `_SAME_FRACTION`: the last of them (but 0)
            if f - kept[-1] > _SAME_FRACTION:
                kept.append(f)
            elif kept[-1] != 0.0:
                kept[-1] = f
        return onp.array(kept)

    def _caps(self, groups):
        for c, cap in enumerate(self.caps):
            for side in self._sides(cap):
                below, under = 0.0, None
                for k, layer in enumerate(cap.layers):
                    fractions = self._paths(layer.ends_at)
                    if cap._rods() and k > 0:  # Beside the first rod, along its pieces and in their frames: touching
                        spans = list(zip(fractions[:-1], fractions[1:]))
                        first = self._layers[id(cap), side, 0]
                        d0, d = _size(cap.layers[0].stock, "diameter"), _size(layer.stock, "diameter")
                        shapes = [self._beside(first, a, b, d, d0, cap._slots()[k]) for a, b in spans]
                        self._layers[id(cap), side, k] = [(*span, shape) for span, shape in zip(spans, shapes)]
                        for j, shape in enumerate(shapes):
                            name = f"spar cap {c + 1} {side} layer {k + 1}.{j + 1}"
                            self._stock_shapes.setdefault((id(cap), side), []).append(shape)
                            groups.setdefault("spar caps", []).append(self.Volume(name=name, shape=shape, stock=layer.stock, group="spar_cap"))
                        continue
                    normals = [self._skin_normal(self.station(f), side, cap.x_over_c) for f in fractions]
                    # Each bay's height: the skin's normals, or a strip on another, that one's (so their faces are parallel)
                    ups = self._bay_ups(normals) if under is None else [self._below_up(under[0], a, b) for a, b in zip(fractions[:-1], fractions[1:])]
                    if cap._rods():  # The layer's center from the point on the cap's place, along its slice's axes
                        d, slot = _size(layer.stock, "diameter"), cap._slots()[k]
                        layout = lambda point, across, up, d=d, slot=slot: point + across * slot * d + up * d / 2
                    else:  # Square: stacked by thickness; fitted: on the layer below's pieces (`_on_layer()`)
                        height = below + _size(layer.stock, "thickness") / 2
                        layout = lambda point, across, up, height=height: point + up * height
                    half = 0.0 if cap._rods() else _size(layer.stock, "thickness") / 2  # Used only on a strip below
                    place = lambda st, f, slices, side=side, cap=cap, layout=layout, under=under, half=half: self._cap_center(
                        st, side, cap, f, slices, layout, under, half
                    )
                    centers = self._fitted(fractions, ups, place)
                    if cap._rods():
                        section = _size(layer.stock, "diameter")
                    else:
                        section = (cap.width if cap.width is not None else _size(layer.stock, "width"), _size(layer.stock, "thickness"))
                        below += _size(layer.stock, "thickness")
                    ends = [self.station(f).normal for f in fractions]
                    shapes = self._straight_pieces(section, centers, ups, ends)
                    spans = [(fractions[j], fractions[j + 1]) for j in range(len(centers) - 1) if onp.any(centers[j + 1] != centers[j])]
                    self._layers[id(cap), side, k] = [(*span, shape) for span, shape in zip(spans, shapes)]
                    if not cap._rods():
                        under = (self._layers[id(cap), side, k], _size(layer.stock, "thickness") / 2)
                    for j, shape in enumerate(shapes):
                        name = f"spar cap {c + 1} {side} layer {k + 1}.{j + 1}"
                        self._stock_shapes.setdefault((id(cap), side), []).append(shape)
                        groups.setdefault("spar caps", []).append(self.Volume(name=name, shape=shape, stock=layer.stock, group="spar_cap"))

    def _cap_center(self, st: _Station, side: str, cap: "SparCap", f: float, slices, layout, under, half: float) -> onp.ndarray:
        """
        A cap's layer's center (u, v) at a station: `layout(point, across, up)` from `on_cap()`, as if the plane cut it
        square (`slices` None), or fitted to the slices of its pieces that end there: on the covers, or (a strip on
        one `under` it) on the inner faces of the layer below, half its thickness `half` in. Where two meet (a kink),
        one center: the mean of each one's own, moved in along their mean height by the least that puts it at or
        inside each one's own (by its height B).
        """
        if slices is None:
            return layout(*self.on_cap(st, side, cap, f))
        if under is None:
            own = [self.on_cap(st, side, cap, f, s) for s in slices]
            centers = [layout(*o) for o in own]
        else:
            own = [self._on_layer(st, side, cap, f, s, under) for s in slices]
            centers = [point + up * half for point, _, up in own]
        if len(centers) == 1:
            return centers[0]
        middle, up = onp.mean(centers, axis=0), onp.mean([o[2] for o in own], axis=0)
        move = 0.0
        for (_, across, height), center in zip(own, centers):
            behind, per = onp.linalg.solve(onp.column_stack([across, height]), onp.column_stack([middle - center, up]))[1]
            move = max(move, -float(behind) / float(per))
        return middle + up * move

    def _fitted(self, fractions, ups, place) -> onp.ndarray:
        """
        The centers (k, 3) of a chain of straight pieces through the stations at `fractions`, piece j's height along
        `ups[j]` (as `_straight_pieces()`): each center is `place(station, fraction, slices)` (u, v),
        fitted to the slices (`_slice()`) of the pieces that end there. As a slice depends on its piece's direction,
        and that on the centers, a fixed point: from the fit as if the planes cut the pieces square (slices None), each
        round fits the centers to the slices of the pieces between the last round's; the centers are accepted when a
        round moves none by more than `_SLICE_TOLERANCE` (so pieces square to their planes keep the square fit), in at
        most `_SLICE_ROUNDS` rounds, else it raises (each round contracts the moves by about size / (length cos^2): at
        most 0.05 measured, and 6 rounds at most, at a winglet's 90-degree kink; 10 leaves room for that).
        """
        stations = [self.station(f) for f in fractions]
        centers = onp.array([st.to_3d(place(st, f, None)) for st, f in zip(stations, fractions)])
        for _ in range(_SLICE_ROUNDS):
            slices: list[list] = [[] for _ in stations]
            for j in range(len(stations) - 1):
                along = centers[j + 1] - centers[j]
                length = float(onp.linalg.norm(along))
                if length == 0:  # No piece (as `_straight_pieces()`)
                    continue
                for i in (j, j + 1):
                    slices[i].append(_slice(stations[i], along / length, ups[j]))
            new = onp.array([st.to_3d(place(st, f, s or None)) for st, f, s in zip(stations, fractions, slices)])
            if onp.max(onp.linalg.norm(new - centers, axis=1)) <= _SLICE_TOLERANCE:
                return centers
            centers = new
        raise RuntimeError(
            f"The centers of a piece of '{self.wing.name}''s structure (stations {list(fractions)}) did not settle to "
            f"{_SLICE_TOLERANCE:g} m in {_SLICE_ROUNDS} rounds of fitting its slanted slices."
        )

    @staticmethod
    def _bay_ups(ups) -> list:
        """Each bay's height direction: the mean of its two stations' `ups`."""
        return [(ups[j] + ups[j + 1]) / 2 for j in range(len(ups) - 1)]

    @staticmethod
    def _straight_pieces(section, centers, ups, ends) -> list:
        """A `Sweep` from each center to the next, piece j's height along `ups[j]` (a `Sweep` keeps one direction of
        its height, so that a piece per bay follows the wing's dihedral and twist from bay to bay), cut at each end by
        the plane of the normal `ends` there (the bay's end planes, on which the centers lie)."""
        from aerosandbox.geometry.part_shapes import Sweep

        return [
            Sweep(section=section, path=onp.array(centers[j : j + 2]), up=ups[j], start_normal=ends[j], end_normal=ends[j + 1])
            for j in range(len(centers) - 1)
            if onp.any(centers[j + 1] != centers[j])
        ]  # fmt: skip

    def _spars(self, groups):
        from aerosandbox.geometry.part_shapes import Sweep

        for s, spar in enumerate(self.spars):
            stations = [self.station(f) for f in self._paths(1.0)]
            centers = [st.to_3d(self._spar_center(st, spar)) for st in stations]
            d = _size(spar.stock, "diameter")
            for j in range(len(centers) - 1):
                shape = Sweep(
                    section=d,
                    path=onp.array(centers[j : j + 2]),
                    inner_diameter=spar.stock.inner_diameter or 0.0,
                    start_normal=stations[j].normal,
                    end_normal=stations[j + 1].normal,
                )
                self._stock_shapes.setdefault(id(spar), []).append(shape)
                groups.setdefault("spars", []).append(self.Volume(name=f"spar {s + 1}.{j + 1}", shape=shape, stock=spar.stock, group="spar"))

    def _spar_center(self, st, spar):
        upper, _, _ = self.on_cover(st, "upper", spar.x_over_c)
        lower, _, _ = self.on_cover(st, "lower", spar.x_over_c)
        return (upper + lower) / 2

    def _stack_ends(self):
        return [layer.ends_at for cap in self.caps for layer in cap.layers]

    def _webs(self, groups):
        from aerosandbox.geometry.part_shapes import FormedSheet

        # Each piece ends in the plane of the rib there (the plane the rib is cut in), or of the section, as at the wing's
        # ends (on the end planes) and where the stacks change
        planes = {}
        for ribs in reversed(self.ribs):  # The first item's rib, where two are at one station
            for f in ribs.stations:
                if 0 < f < 1:
                    planes[round(f, 12)] = self._rib_plane(ribs, f)[1]
        for w, web in enumerate(self.webs):
            cap = self.caps[0]
            fractions = self._paths(1.0, [*self._stack_ends(), *(f for ribs in self.ribs for f in ribs.stations)])
            for j, (a, b) in enumerate(zip(fractions[:-1], fractions[1:])):
                sections, normals = [], []
                for f in (a, b):
                    st = self.station(f, planes.get(round(f, 12)))
                    bottom = self._stack_inner(st, cap, "lower", b, _thickness(web))
                    top = self._stack_inner(st, cap, "upper", b, _thickness(web))
                    sections.append(st.to_3d(onp.stack([bottom, top])))
                    normals.append(st.normal)
                pieces = _web_pieces(onp.array(sections), onp.array(normals), web.stock, web.grain_deg)
                for p, (piece, ends) in enumerate(pieces):
                    shape = FormedSheet(piece, _thickness(web), grain_deg=web.grain_deg, normals=ends)
                    self._web_shapes.append(shape)
                    name = f"shear web {w + 1}.{j + 1}" + (f" piece {p + 1}" if len(pieces) > 1 else "")
                    groups.setdefault("shear webs", []).append(
                        self.Volume(name=name, shape=shape, stock=web.stock, group="shear_web")
                    )

    def _bays(self) -> onp.ndarray:
        ends = [f for panels in self.hinges for a, b, _ in panels for f in (a, b)]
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
                for name, kind, x0, x1, moves in self._stretches(cover, found, (a, b)):
                    cuts = [(s, x) for s in ("upper", "lower") for x in (x0, x1)]
                    lines = onp.array([self._stretch(self.station(f), cover, kind, x0, x1, cuts) for f in (a, b)])
                    sections, faces = lines[:, 0], lines[:, 1:].transpose(1, 0, 2, 3)  # The faces: (2, 2, n, 3)
                    thickness = _thickness(cover)
                    planks = _planks(sections, cover.stock, cover.grain_deg)
                    for p, (first, last) in enumerate(planks):
                        shape = FormedSheet(
                            sections[:, first : last + 1], thickness, grain_deg=cover.grain_deg,
                            faces=faces[:, :, first : last + 1],
                        )  # fmt: skip
                        volume = self.Volume(
                            name=f"{'' if not moves else found[0].name + ' '}{cover._group} {c + 1}.{j + 1}{name}"
                            + (f" plank {p + 1}" if len(planks) > 1 else ""),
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
        """
        A cover's mid-surface and its two faces over a stretch at a station, in the wing's axes (3, n, 3): the stretch
        of the outline moved in by the covers outside it and half its own thickness (its inner face: the whole; its
        outer face: none), mitered at every point, so that its points match the outline's, as the ribs' insets are. Each
        is freed of the loop that it makes round a nose sharper than its offset (`_without_loops()`), as the ribs' insets
        are cut where they cross.
        """
        _, points, xc, _, distances, edge_of, _ = self.inset(st, cuts, outside_of=cover)
        half = _thickness(cover) / 2 * st.factor[edge_of]
        i_le = int(onp.argmin(xc))
        clipped = onp.clip(xc, 0.0, 1.0)  # As `_covers_edge()`
        within = (clipped >= x0 - 1e-12) & (clipped <= x1 + 1e-12)
        upper = [i for i in _Station.chain("upper", len(xc), i_le, st.closed) if within[i]]
        lower = [i for i in _Station.chain("lower", len(xc), i_le, st.closed) if within[i]]
        chain = upper + lower[1:] if kind == "wrap" else (upper if kind == "upper" else lower)
        # The mid-surface, the inner face, the outer face; ring edge chain[i] joins chain[i] to chain[i + 1], and the ends
        # move square to their own edges
        lines = [_offset(points[chain], (distances + k * half)[chain[:-1]], closed=False) for k in (0, 1, -1)]
        if x1 >= 1:  # To the trailing edge: the mid-surface ends where the covers' insides meet there, at this station
            ends = [self.inner_polygon(st).bounds[2] / st.chord] * 2
            for sign, line in zip((0, 1, -1), lines):  # The mid-surface first
                if sign:  # The faces end where the mid-surface's end, square to it, does
                    square = _offset(lines[0], sign * half[chain[:-1]], closed=False)
                    ends = [square[0, 0] / st.chord, square[-1, 0] / st.chord]
                at = line[:, 0] / st.chord  # Its own x/c (u / c)
                if kind != "lower":  # The upper side's end comes first
                    line[::-1] = _ended(line[::-1], at[::-1], ends[0])
                if kind != "upper":
                    line[:] = _ended(line, at, ends[1])
        # After the ends, so that only a fold round the nose is a loop
        nose = len(upper) - 1 if kind == "wrap" else None  # The leading edge's point, in the chain
        return st.to_3d(onp.array([_without_loops(line, nose) for line in lines]))

    def _edge_fractions(self, forward: bool) -> onp.ndarray:
        return self._paths(1.0) if forward else self._bays()

    def _edge_centers(self, item, forward: bool) -> onp.ndarray:
        """The edge stock's path (k, 3), at `_edge_fractions()`, fitted to its slanted slices (`_fitted()`)."""
        key = (id(item), forward)
        if key not in self._centers:
            w, h = _size(item.stock, "width"), _size(item.stock, "thickness")
            fractions = self._edge_fractions(forward)
            ups = self._bay_ups([self.station(f).direction_3d([0.0, 1.0]) for f in fractions])
            self._centers[key] = self._fitted(fractions, ups, lambda st, f, slices: self._fit(st, w, h, forward, slices))
        return self._centers[key]

    def _edge_stock(self, groups, moving):
        kinds = ((self.leading, "leading edge", "leading_edge", True), (self.trailing, "trailing edge", "trailing_edge", False))
        for items, name, group, forward in kinds:
            for item in items:
                fractions = self._edge_fractions(forward)
                centers = self._edge_centers(item, forward)
                ups = self._bay_ups([self.station(f).direction_3d([0.0, 1.0]) for f in fractions])
                ends = [self.station(f).normal for f in fractions]
                section = (_size(item.stock, "width"), _size(item.stock, "thickness"))
                for j, (a, b) in enumerate(zip(fractions[:-1], fractions[1:])):
                    found = None if forward else self._split_at((a + b) / 2, True)
                    shape = self._straight_pieces(section, centers[j : j + 2], ups[j : j + 1], ends[j : j + 2])[0]
                    volume = self.Volume(
                        name=(f"{found[0].name} " if found else "") + f"{name} {j + 1}", shape=shape, stock=item.stock, group=group
                    )
                    self._stock_shapes.setdefault(id(item), []).append(shape)
                    (moving[found[0].name] if found else groups.setdefault(name + " stock", [])).append(volume)

    def _hinge_spars(self, groups, moving):
        """Each split's spars at its hinge (`ControlSurfaceSplit`), per bay of each of its panels: in pieces that fit
        their sheets (by `_web_pieces()`'s count, even in span), each with the sections that `_spar_sections()` needs."""
        from aerosandbox.geometry.part_shapes import FormedSheet

        bays = self._bays()
        for split, panels in zip(self.splits, self.hinges):
            spar = split.spar
            if spar is None:
                continue
            t = _size(spar, "thickness")
            for a, b, hinge in panels:
                j = int(onp.argmin(onp.abs(bays - a)))  # Its bay's number, as its skins' and edge stock's
                normals = onp.array([self.station(f).normal for f in (a, b)])
                for moves, name in ((False, "false spar"), (True, "front spar")):
                    count = len(_web_pieces(self._spar_faces([a, b], split, hinge, moves, t).mean(axis=0), normals, spar, 0.0))
                    ends = onp.linspace(a, b, count + 1)
                    for p in range(count):
                        fractions, faces = self._spar_sections(ends[p], ends[p + 1], split, hinge, moves, t)
                        shape = FormedSheet(faces.mean(axis=0), t, normals=[self.station(f).normal for f in fractions], faces=faces)
                        self._stock_shapes.setdefault((id(split), moves), []).append(shape)
                        volume = self.Volume(
                            name=f"{split.name} {name} {j + 1}" + (f" piece {p + 1}" if count > 1 else ""),
                            shape=shape, stock=spar, group="hinge_spar",
                        )  # fmt: skip
                        (moving[split.name] if moves else groups.setdefault("false spars", [])).append(volume)

    def _spar_sections(self, a: float, b: float, split: ControlSurfaceSplit, hinge: float, moves: bool, t: float):
        """
        The span fractions of a spar piece's sections from `a` to `b`, and its faces there (`_spar_faces()`): a section
        in the middle of each stretch whose straight pieces depart from the faces there (each face's long edges, where
        they cross that station's plane) by more than `_SPAR_TOLERANCE`, until none does. So a twisted or swept bay's
        spar follows the covers' insides and keeps its thickness between its sections, to that tolerance (the
        departure falls as 1 / sections^2).
        """
        fractions = [a, b]
        while True:
            middles = [(f + g) / 2 for f, g in zip(fractions[:-1], fractions[1:]) if g - f > 2 * _SAME_FRACTION]
            trial = sorted([*fractions, *middles])
            faces = self._spar_faces(trial, split, hinge, moves, t)
            kept = list(fractions)
            for k in range(1, len(trial) - 1):
                if trial[k] not in middles:
                    continue
                st = self.station(trial[k])
                before, here, after = faces[:, k - 1], faces[:, k], faces[:, k + 1]  # (face, point, xyz)
                s = ((st.origin - before) @ st.normal) / ((after - before) @ st.normal)
                if onp.max(onp.linalg.norm(before + s[..., None] * (after - before) - here, axis=-1)) > _SPAR_TOLERANCE:
                    kept.append(trial[k])
            if len(kept) == len(fractions):
                return fractions, self._spar_faces(fractions, split, hinge, moves, t)
            fractions = sorted(kept)

    def _spar_faces(self, fractions, split: ControlSurfaceSplit, hinge: float, moves: bool, t: float) -> onp.ndarray:
        """
        The faces (front, aft) of a split's spar at the sections of these span fractions, each from the covers' inside
        on the lower side to the upper's (2, k, 2, 3): the false spar's (not `moves`) aft face square to the chord at the
        hinge point, the front spar's front face on the line where the moving ribs start (`gap` aft of it, leaning by the
        bevel). Its other face lies parallel, the sheet's thickness t from it normal to the sheet: in the station's
        plane, t / |m . n| from it, with m the face's normal in the plane and n the sheet's, from its mid-surface's edge
        and rulings (as `FormedSheet` offsets its faces); as n depends on the faces, a fixed point, settled to
        `_SLICE_TOLERANCE`.
        """
        import shapely

        stations = [self.station(f) for f in fractions]
        lean = onp.tan(onp.radians(split.bevel_deg)) * (1 if split.hinge == "lower" else -1) if moves else 0.0
        lines = []  # Per station: the face on the gap, as (its u at the hinge's height, that height)
        for st in stations:
            point, xc = st.side(split.hinge)
            u_h, v_h = float(onp.interp(hinge, xc, point[:, 0])), float(onp.interp(hinge, xc, point[:, 1]))
            lines.append((u_h + split.gap if moves else u_h, v_h))
        m = onp.array([1.0, -lean]) / onp.hypot(1.0, lean)  # Aft, normal to the faces in the plane

        def face(st, u, v_h):
            inner = self.inner_polygon(st)
            v = onp.array([inner.bounds[1] - st.chord, inner.bounds[3] + st.chord])
            found = shapely.get_coordinates(inner.intersection(shapely.LineString(onp.column_stack([u + lean * (v - v_h), v]))))
            if len(found) < 2:
                raise ValueError(f"The spar at the hinge of '{split.name}' does not fit in the section at {st.span_fraction}.")
            return st.to_3d(found[[onp.argmin(found[:, 1]), onp.argmax(found[:, 1])]])

        apart = [t * onp.hypot(1.0, lean)] * len(stations)  # Along u, at the hinge's height, as if the plane cut it square
        faces = None
        for _ in range(_SLICE_ROUNDS):
            new = []
            for st, (u, v_h), d in zip(stations, lines, apart):
                on_gap = face(st, u, v_h)
                other = face(st, u - d if not moves else u + d, v_h)
                new.append((other, on_gap) if not moves else (on_gap, other))  # (front, aft)
            new = onp.array(new).transpose(1, 0, 2, 3)  # (face, station, point, xyz)
            if faces is not None and onp.max(onp.linalg.norm(new - faces, axis=-1)) <= _SLICE_TOLERANCE:
                return new
            faces = new
            middle = faces.mean(axis=0)  # The mid-surface, as `FormedSheet` offsets it: n from its edge and rulings
            rulings = onp.gradient(middle, axis=0).mean(axis=1)
            for k, st in enumerate(stations):
                n = onp.cross(middle[k, 1] - middle[k, 0], rulings[k])
                apart[k] = t / abs(st.direction_3d(m) @ n / onp.linalg.norm(n)) * onp.hypot(1.0, lean)
        raise RuntimeError(
            f"The spar at the hinge of '{split.name}' on '{self.wing.name}' did not settle to {_SLICE_TOLERANCE:g} m in "
            f"{_SLICE_ROUNDS} rounds of fitting its faces to its thickness."
        )

    def _fit(self, st, width, height, forward: bool, slices=None) -> onp.ndarray:
        """
        The center (u, v) of a rectangle as far forward (or aft) as it fits inside the covers, centered between them; or
        of the slices (A, B) of the pieces that end there (`_slice()`), x A + y B over the section, all on one center.
        """
        import shapely

        inner = self.inner_polygon(st)
        u_min, _, u_max, _ = inner.bounds
        corners = onp.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]) * [width / 2, height / 2]
        half = 0.0 if slices is None else max(abs(A[0]) * width / 2 + abs(B[0]) * height / 2 for A, B in slices)

        def rectangle(u):
            front = u if forward else u - width
            center = front + width / 2 if slices is None else (u + half if forward else u - half)  # Its front (back) at u
            extent = _vertical_extent(inner, center)
            if extent is None:
                return None
            middle = sum(extent) / 2
            if slices is None:
                return [shapely.box(front, middle - height / 2, front + width, middle + height / 2)], center, middle
            return [shapely.Polygon(onp.array([center, middle]) + corners @ onp.stack([A, B])) for A, B in slices], center, middle

        def fits(u):
            r = rectangle(u)
            return r is not None and all(inner.contains(p) for p in r[0])

        inside, outside = (st.chord / 2, u_min) if forward else (st.chord / 2, u_max)
        if not fits(inside):
            raise ValueError(f"The edge stock ({width * 1e3:g} x {height * 1e3:g} mm) does not fit in the section at {st.span_fraction}.")
        for _ in range(_FIT_STEPS):
            u = (inside + outside) / 2
            inside, outside = (u, outside) if fits(u) else (inside, u)
        r = rectangle(inside)
        assert r is not None
        return onp.array([r[1], r[2]])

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
                f, plane = self._rib_plane(item, f)
                st = self.station(f, plane)
                body = self.inner_polygon(st)
                if body is None:
                    continue
                for side in (-1, 1):  # Inside the covers at both its faces too, where the wing tapers or is swept
                    face = self._face(st, f, side * _size(item.stock, "thickness") / 2)
                    if face is not None:
                        body = body.intersection(face)
                thick = _size(item.stock, "thickness")
                for end in self._cover_ends(st, f, thick):  # Where the covers end as built, between the stations
                    body = body.difference(end)
                # Each piece of stock cut away where it lies between the rib's faces (`_in_rib()`): wider than its
                # section where it meets the rib at an angle
                def inside(key, st=st) -> list:
                    found = [self._in_rib(st, thick, s) for s in self._stock_shapes.get(key, [])]
                    return [p for p in found if len(p) >= 3]

                for edge in self.leading:
                    u = self._edge_center(st, edge, True)[0] + _size(edge.stock, "width") / 2
                    u = max([u, *(float(onp.max(p[:, 0])) for p in inside(id(edge)))])
                    body = body.intersection(shapely.box(u, -_BIG, _BIG, _BIG))
                for edge in self.trailing:
                    u = self._edge_center(st, edge, False)[0] - _size(edge.stock, "width") / 2
                    u = min([u, *(float(onp.min(p[:, 0])) for p in inside(id(edge)))])
                    body = body.intersection(shapely.box(-_BIG, -_BIG, u, _BIG))
                for cap in self.caps:
                    for side in self._sides(cap):
                        h = cap.thickness_at(f)
                        if h == 0:
                            continue
                        point, tangent, normal = self.on_cap(st, side, cap, f)
                        a, b = cap._extent(f)
                        notch = [point + tangent * s + normal * t for s, t in ((a, -_GROW), (b, -_GROW), (b, h), (a, h))]
                        body = body.difference(shapely.Polygon(notch))
                        out = -normal / onp.linalg.norm(normal) * _GROW  # Past the cover's inside, to cut clean
                        for p in inside((id(cap), side)):
                            body = body.difference(shapely.MultiPoint(onp.concatenate([p, p + out])).convex_hull)
                for spar in self.spars:
                    radius = _size(spar.stock, "diameter") / 2 / onp.cos(onp.pi / _HOLE_POINTS)
                    body = body.difference(shapely.Point(*self._spar_center(st, spar)).buffer(radius, quad_segs=_HOLE_POINTS // 4))
                    for p in inside(id(spar)):
                        body = body.difference(shapely.MultiPoint(p).convex_hull)
                if self.webs:
                    body = body.difference(self._web_slot(st, _size(item.stock, "thickness")))
                if item.tabs is not None:
                    body = body.union(self._tabs(st, item.tabs, body, _size(item.stock, "thickness")))
                for x in item.lightening_holes:
                    u = x * st.chord
                    extent = _vertical_extent(body, u)
                    if extent is not None:
                        hole = shapely.Point(u, sum(extent) / 2).buffer(item.lightening_hole_size * (extent[1] - extent[0]) / 2, quad_segs=_HOLE_POINTS // 4)
                        if body.contains(hole):
                            body = body.difference(hole)
                found = self._split_at(f)
                pieces = [("", p, False) for p in _pieces(body)]
                if found is not None:
                    spars = [inside((id(found[0]), moves)) for moves in (False, True)]
                    pieces = [x for _, p, _ in pieces for x in self._hinge_cut(st, p, *found, spars)]
                pieces.sort(key=lambda x: x[1].centroid.x)
                fixed = [p for p in pieces if not p[2]]
                for k, (label, piece, moves) in enumerate(pieces):
                    if not moves and self.webs and len(fixed) == 2:
                        label = " nose" if piece is fixed[0][1] else " tail"
                    elif not moves and len(fixed) > 1:
                        label = f" piece {k + 1}"
                    volume = self._rib_volume(st, piece, item, f"{(found[0].name + ' ') if moves else ''}rib {r + 1}{label}")
                    (moving[found[0].name] if moves else groups.setdefault("ribs", [])).append(volume)

    def _cover_ends(self, st: _Station, span_fraction: float, thickness: float) -> list:
        """
        Where the covers' ends lie between the faces of a rib of this `thickness` at station `st`, seen in its plane,
        those that reach into the rib's inset by more than `_END_ROUNDING` (2 x area / perimeter of the overlap): of each
        stretch over the rib's bay, the convex hull of each end's last edge, between the rulings of its faces' points (as
        its `FormedSheet` is ruled). The
        inset's step where a cover ends is square to its edge in the rib's plane, as the cover's end is in the planes
        of its stations; where those planes are not parallel (at a symmetric wing's root with dihedral), the ruled end
        between them leaves the step (by 0.013 mm on a V-tail at 35 degrees).
        """
        import shapely

        body = self.inner_polygon(st)
        bays = self._bays()
        out = []
        for a, b in zip(bays[:-1], bays[1:]):
            if not a - _SAME_FRACTION <= span_fraction <= b + _SAME_FRACTION:
                continue
            found = self._split_at((a + b) / 2, strictly=True)
            for cover in self.covers:
                for _, kind, x0, x1, _ in self._stretches(cover, found, (a, b)):
                    cuts = [(s, x) for s in ("upper", "lower") for x in (x0, x1)]
                    p, q = (self._stretch(self.station(g), cover, kind, x0, x1, cuts)[1:] for g in (a, b))  # Inner, outer
                    for end in ([0, 1], [-1, -2]):
                        p0, q0 = p[:, end].reshape(-1, 3), q[:, end].reshape(-1, 3)
                        hull = []
                        for level in (-thickness / 2, thickness / 2):  # Where the rulings cross the rib's faces
                            s = (st.origin + level * st.normal - p0) @ st.normal / ((q0 - p0) @ st.normal)
                            hull.append(st.to_plane(p0 + s[:, None] * (q0 - p0)))
                        hull = shapely.MultiPoint(onp.concatenate(hull)).convex_hull
                        overlap = body.intersection(hull)
                        if overlap.length > 0 and 2 * overlap.area / overlap.length > _END_ROUNDING:  # Its depth, of a thin one
                            out.append(hull)
        return out

    def _in_rib(self, st: _Station, thickness: float, shape) -> onp.ndarray:
        """
        A part's points between the faces of a rib of this `thickness` at station `st`, seen in its plane (m, 2): the
        vertices of its mesh there and where the mesh's edges cross the faces, whose convex hull is where it lies in
        the rib (a round `Sweep` by the polygon round its circle, as the ribs' holes).
        """
        from aerosandbox.geometry.part_shapes import Sweep

        if isinstance(shape, Sweep) and not isinstance(shape.section, tuple):
            outline = shape._outline(_HOLE_POINTS) / onp.cos(onp.pi / _HOLE_POINTS)
            meshes = [shape._piece_mesh(*piece, outline=outline) for piece in shape._pieces()]
        else:
            meshes = [shape.mesh()]
        return st.to_plane(_between(meshes, st.origin, st.normal, thickness / 2))

    def _web_slot(self, st: _Station, thickness: float):
        """
        The slot that a rib of this `thickness` at station `st` has for the web, in its plane: where each piece of the web
        lies between the rib's two faces (`_in_rib()`: (thickness / 2) / cos wider than the web where it meets the rib at
        an angle, and leaning with it through the rib), reaching on along the web past the caps, so that it cuts the rib
        clean into a nose and a tail.
        """
        import shapely

        slots = []
        for shape in self._web_shapes:
            inside = self._in_rib(st, thickness, shape)
            if len(inside) < 3:
                continue
            line = st.to_plane(shape.sections[0])
            along = (line[1] - line[0]) / onp.linalg.norm(line[1] - line[0])
            slots.append(shapely.MultiPoint(onp.concatenate([inside - along * _BIG / 10, inside + along * _BIG / 10])).convex_hull)
        return shapely.union_all(slots) if slots else shapely.Polygon()

    def _rib_plane(self, item: Ribs, f: float):
        """A rib's span fraction and its mid-plane (point, normal), or None for the section's plane there."""
        plane = None
        kind = item.plane
        if isinstance(kind, str) and kind == "section" and (f <= 0 or f >= 1):
            # An end rib: parallel to the end plane, its face on it (at a root where the halves meet, the plane of
            # symmetry), so that it stays inside the wing, and off its mirror image, also with dihedral
            kind = self.station(min(max(f, 0.0), 1.0)).normal
        if not (isinstance(kind, str) and kind == "section"):
            normal = onp.array([0.0, 1.0, 0.0]) if isinstance(kind, str) else onp.asarray(kind, dtype=float)
            if isinstance(kind, str) and kind != "flight":
                raise ValueError(f'`plane` must be "section", "flight" or a normal, not {kind!r}.')
            middle = self.station(f)
            normal = normal / onp.linalg.norm(normal)
            normal = normal if normal @ middle.normal >= 0 else -normal  # Toward the span
            # The end ribs lie inside the wing, their faces on its end planes
            inward = (f <= 0) - (f >= 1)
            plane = (middle.origin + inward * _size(item.stock, "thickness") / 2 * normal, normal)
        if plane is None:  # The end ribs lie inside the wing, their faces on its end planes
            half = _size(item.stock, "thickness") / 2 / self.span_length
            f = min(max(f, half), 1 - half)
        return f, plane

    def _face(self, st: _Station, span_fraction: float, distance: float):
        """The outline inside the covers in the plane `distance` along a rib's normal, seen in the rib's plane."""
        import shapely

        try:
            face = self.station(span_fraction, (st.origin + distance * st.normal, st.normal))
        except ValueError:  # The plane is past the wing's end
            return None
        inner = self.inner_polygon(face)
        if inner is None:
            return None
        return shapely.Polygon(st.to_plane(face.to_3d(onp.asarray(inner.exterior.coords))))

    def _tabs(self, st, tabs: JigTabs, body, thickness: float):
        import shapely

        a20, a22 = st.axes[2, 0], st.axes[2, 2]
        lift = thickness / 2 * abs(st.normal[2])  # So that the lower face's edge stands on the board, where it leans
        datum = lambda u: (tabs.datum_z + lift - st.origin[2] - a20 * u) / a22
        start, _, end, _ = body.bounds  # The rib's ends, at its edge stock: a tab stays between them
        out = []
        for x in tabs.x_over_c:
            u = x * st.chord
            extent = _vertical_extent(body, u)
            if extent is None or datum(u) >= extent[0]:
                continue
            u0, u1 = max(u - tabs.width / 2, start), min(u + tabs.width / 2, end)
            top = sum(extent) / 2
            out.append(shapely.Polygon([(u0, datum(u0)), (u1, datum(u1)), (u1, top), (u0, top)]))
        return shapely.union_all(out) if out else shapely.Polygon()

    def _hinge_cut(self, st, piece, split: ControlSurfaceSplit, hinge: float, spars=((), ())):
        """
        A rib's piece, cut at the hinge: [(label, piece, moves)]. With the split's spars (`spars`: the false spar's and
        the front spar's points between the rib's faces, `_in_rib()`), the fixed part ends at the false spar's front
        face and the moving part starts at the front spar's aft face, where they lie in the rib: each cut is a straight
        line through the spar's farthest point there, so where the spar meets the rib at an angle that varies across
        its depth (a twisted or tapered bay), the rib touches it at that point and leaves a wedge-shaped gap elsewhere
        (5 to 19 um on the test wings), never an overlap.
        """
        import shapely

        point, xc = st.side(split.hinge)
        u_h = float(onp.interp(hinge, xc, point[:, 0]))
        v_h = float(onp.interp(hinge, xc, point[:, 1]))
        slope = onp.tan(onp.radians(split.bevel_deg)) * (1 if split.hinge == "lower" else -1)
        lean = onp.tan(onp.radians(split.bevel_deg)) * _BIG
        away = _BIG if split.hinge == "lower" else -_BIG
        u0 = max([u_h + split.gap, *(float(onp.max(p[:, 0] - slope * (p[:, 1] - v_h))) for p in spars[1])])
        u_h = min([u_h, *(float(onp.min(p[:, 0])) for p in spars[0])])
        fixed = piece.intersection(shapely.box(-_BIG, -_BIG, u_h, _BIG))
        aft = shapely.Polygon([(u0, v_h - away), (u0, v_h), (u0 + lean, v_h + away), (_BIG, v_h + away), (_BIG, v_h - away)])
        aft = aft if aft.is_valid else aft.buffer(0)
        moving = piece.intersection(aft)
        return [("", p, False) for p in _pieces(fixed)] + [("", p, True) for p in _pieces(moving)]

    def _rib_volume(self, st, piece, item: Ribs, name: str):
        import shapely

        from aerosandbox.geometry.part_shapes import Extrusion

        piece = shapely.remove_repeated_points(piece, _REPEATED)  # The cuts' unions leave points on points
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
    "skin", "film", "leading_edge", "trailing_edge", "spar", "hinge_spar"), so that `airplane.volumes`, `mfg.bill_of_materials()`,
    `mfg.compare_mass()` and the CAD see them. A symmetric wing's structure has mirror images, as its other parts.

    Mass comes from the parts' geometry only. Groups meant to touch (glue lines) are listed in `TOUCHING`.

    How far parts may reach out of the wing's surface (`wing.signed_distance()`): ribs (cut to the covers' insides at
    both their faces) and skins and films (offset in their sections' planes; their mid-surface ending where the covers'
    insides meet at a sharp trailing edge, its square end's corners slope x t / 2 to each side of that; across a nose sharper than their offset) lie inside, to 1e-5 m. So do the shear webs,
    whose ends lie in their ribs' mid-planes and the end planes (see `ShearWeb`), and the spars at a hinge, whose faces
    end on the covers' insides at their stations (see `ControlSurfaceSplit`). The spar caps, edge stock and spars
    are each a `Sweep`, straight in each bay, its ends cut by the bay's end planes (the plane of symmetry at a root where
    a symmetric wing's halves meet, the tip's, a kink's), so that none crosses the plane of symmetry. Each is placed by
    the slice that each station's plane cuts from it: its section projected along it onto the plane, stretched by
    1 / cos and sheared where it meets the plane at an angle (sweep, dihedral at a symmetric root, a kink), and turned
    by half a twisted bay's twist. A cap's slice sits on the covers (each further layer on the one below it), and edge
    stock's lies as far forward (aft) as it fits; as a slice depends on its piece's direction, the centers are a fixed
    point, settled to 1e-9 m (`_fitted()`), and a station where two pieces meet has one center, inside both. So the
    caps and edge stock lie inside to 1e-5 m, at their stations; between them, a straight piece's edges are chords of
    the skin (in a twisted bay, that leaves its rulings: below 1e-7 m at 2 degrees). A spar is centered between the
    covers, its round slice not fitted to them. The covers' inner faces are ruled between their stations, so round a
    nose sharper than their thickness they depart from the insets of the ribs between the stations (see `Skin`), by
    what `mfg.check()` measures and allows in their contact.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    items : list
        The layout: `Ribs`, `SparCap`, `Spar`, `ShearWeb`, `Skin`, `Film`, `LeadingEdge`, `TrailingEdge` and
        `ControlSurfaceSplit` items, of numbers and `Stock`s.
    name : str
        A name.
    symmetric : bool | None
        As for other parts: None (the default), as its wing.
    cut_at_root : Sequence[str]
        For `sections().deflections()` and `divergence_margin()`: the members not joined across the plane of
        symmetry (or to what a wing that is not symmetric starts at), by the names of `margins()`, such as
        `("trailing edge",)` or `("spar cap (lower)",)`, or without the side for both; their warping is free at the
        root. By default, every member is joined there. Experimental, as the class.

    Examples
    --------
    >>> balsa = mfg.STOCKS["balsa sheet 1/16 in, medium"]
    >>> structure = mfg.WingStructure(items=[mfg.Ribs(stations=[0, 0.5, 1], stock=balsa)])
    """

    frame = None
    cut_at_root: tuple = ()  # (Of structures saved before it)
    # Once placed (see `_placed()`): a frozen copy of its wing as given, where that sits in airplane axes, and whether
    # it is a mirror image
    _wing = None
    _xyz = None
    _axes = None
    _mirror = False
    _private_data = ("_wing", "_xyz", "_axes", "_mirror")  # What files hold of these; see `AeroSandboxObject`

    def __init__(self, items: Sequence, name: str = "structure", symmetric: bool | None = None, *, cut_at_root: Sequence[str] = ()):
        self.items = list(items)
        self.name = name
        self.symmetric = symmetric
        self.cut_at_root = tuple(cut_at_root)

    def __repr__(self) -> str:
        return f"WingStructure '{self.name}' ({len(self.items)} items)"

    def sections(self, wing: "Wing") -> "_Sections":
        """
        The built-up sections of this structure on `wing`, at stations along its structural line: stiffness, mass, the
        shear center and the margins of its members, from the same items as its parts, evaluated smoothly, so that every
        number may be an unknown of an `Opti` (the airfoils' Kulfan weights, the chords, a cap's `x_over_c`, a layer's
        `ends_at` and the `thickness` of skins and webs). Members count their stiffness where their stock has a
        `material`, and their mass in any case.

        Experimental: its names, arguments and results may change in any 5.x release.

        The sections are normal to the structure's line, per length along it, as a beam along the spar and
        `AeroelasticAnalysis` take them: the line runs at the first `SparCap`'s x/c (else the first `Spar`'s, else the
        quarter chord), straight between the wing's cross-sections, and each station's section is its airfoil squeezed
        along the chord by the cosine of the line's sweep (exact for a straight, prismatic wing; tapered, its sheets
        a little stiffer than the section cut normal to the line: at taper 0.4 and 30 degrees of sweep, EI +1.5% and GJ
        +4.8%, at 45 degrees +1.5% and +5.7%, at 10 degrees +0.7% and +1.9%, swept forward 30 degrees -1.6% and -4.7%).
        One convention holds for all of it: `y` is the length along the line, so a lift per span w is a force per length
        w * cos_sweep along it; bending moments are about the axis normal to the line in the wing's plane, torques about
        the line itself (nose up); and the x/c of the section (`shear_center_x_over_c`, `mass_x_over_c`) are fractions of
        the wing's chord, as `AeroelasticAnalysis(axis_x_over_c=, mass_x_over_c=)` takes them. Near a swept root, within about a
        chord of it, the real normal section crosses into the other half; there the sections go on as if the wing did,
        as a beam clamped at the line's root. The stations lie along each bay between the wing's cross-sections and the
        layers' ends, and move with the ends; where a layer ends, there is one station with it and one without.

        Parameters
        ----------
        wing : Wing
            The wing, of numbers or unknowns (the one that the optimizer changes, not a copy placed in an airplane).

        Returns
        -------
        The sections, each result of shape (..., n_stations): `y` (the length along the line from the root [m]),
        `cos_sweep` (of the line), `chord` (the wing's), `EI` and `EI_chordwise` [N m^2], `GJ` [N m^2] about the line,
        `shear_center_x_over_c` and `mass_x_over_c` (fractions of the chord, as `AeroelasticAnalysis(axis_x_over_c=)`
        takes its axis), `mass_per_length` [kg/m] along the line; `mass()` [kg], of both halves of a symmetric wing
        (without the ribs); and `margins(bending_moment=, shear=, torque=)`, the failure index of each mode of each
        member under loads along the line, whose `constraints()` go to `opti.subject_to()` and whose `sizing()` says,
        of a solution, what sizes each member and where; `deflections(loads)` and `divergence_margin(airplane, op_point)`,
        by a model of the walls along the span (see there).

        `EI` is the stiffness in bending up and down of a section free to bend fore and aft, as a wing under lift is:
        EI_zz - EI_xz^2 / EI_xx about the level axes through its neutral axis (Feather's D-box: 1.7 N m^2, where about
        the level axis it has 3.0); `EI_chordwise` is the other way round. Stresses count the product term, too; a beam
        of `EI` alone leaves out the coupling of the two bendings. Each cover is read at points along it, so its largest
        strain is where it is: at the ends of each of its pieces and where it runs parallel to the neutral axis, its
        shear where the walls cross that axis, and its compression in buckling where it is largest for the critical
        stress there, which grows with the local curvature (so a flatter point of less compression may buckle first).
        Round a nose whose radius is near a cover's thickness, the cover counts a little too much area, so mass and
        stiffness, there, near the neutral axis (at Feather's 91 mm tip: 1.2% at 0.8 mm of skin, 3.3% at 1.0 mm).

        The margins check each cap's and strip's strength at its corners (in tension and in compression, by
        `compressive_strength` where the material has one) and a cap's buckling on its web; each web's strength, its
        shear strength, and its buckling under compression, bending in its plane and shear together; each cover's
        strength, shear strength and buckling (compression and shear together, between its edges and the ribs,
        curved: along each piece, where its compression over its critical stress, with the square of its shear over its
        own, is largest); a spar tube's strength and shear strength; that each web fits between its caps, and the
        leading-edge stock between the covers (which, where it has no room, the sections put where it comes nearest to
        fitting: with numbers an error, in an optimization its margin says by how much). Not checked: bending fore and
        aft (drag, a launch's pull in the wing's plane), which `margins()` does not take; crippling, the ribs
        (crushing), bonds, a post-buckled skin, a skin's strength under its stress along the span and its shear
        together (each is checked alone, so a skin near both limits at one place may fail within its margins), and
        films, whose tension is not modeled (a film wrinkles at once under compression or shear; it carries its share
        of the torsion only while it stays taut).

        These are the numbers of section theory, far from the root. The root holds the sections' warping, so that near
        it the wing twists less, and about another axis (by lane "walls", 13% of the twist per torque for Feather's wing,
        whose carbon trailing-edge strip lies on an open film); a layer's end releases its force, which twists the wing
        a little, too. A member with stiffness that hangs on an open wall (a film, or a sheet on one side), as that
        strip, passes its force to the rest only over a length along the span: near the root and where members end, the
        wing is softer than `EI` (Feather's tip bends 3.7 mm, where a beam of `EI` bends 2.5), the forces of its caps and
        skins are off (its root's caps by 20%, the lower one in sign), and it twists less. Where such members make 10%
        of EI or more (the section without them), a warning names them, with the numbers. Below that, as on a wing of
        spruce caps and a web with balsa edges under film (6%), the margins near the root are off by up to that share,
        within the spread of the wood's own stiffness. The model of the walls along the span has all of this:
        `deflections(loads)` (the wing's deflection, twist and members' forces, and `.margins()`, the margins by the
        walls' own strains and flows) and `divergence_margin(airplane, op_point)`. Where a member with stiffness has no wall or web that carries its shear, no section stands for the wing's twist: a
        warning says so, and `GJ`, `shear_center_x_over_c` and `margins()` raise a `ValueError` (a number would
        mislead), while EI and the mass stand.

        Use it to size spars, D-boxes and skins in early design, and for the sign of a wing's twist under load and its
        divergence. Don't use it for: the root, and where members end, of a wing whose members hang on open walls (see
        above); the twist of a wing that is both tapered and swept by 45 degrees or more (GJ about 6% high); crippling,
        ribs, bonds, a skin after it buckles, films in tension, or a skin's combined stress and shear; concentrated
        loads and cut-outs (joiners, servo bays, holes for wires), which a section does not see; or any final stress
        report, which needs a model of the walls along the span, or finite elements, and tests.
        """
        from aerosandbox.structures._built_up import _Sections

        ribs = [f for item in self.items if isinstance(item, Ribs) for f in item.stations]
        return _Sections(wing, self._members(), self.name, ribs=ribs, cut_at_root=self.cut_at_root)

    def _members(self) -> list:
        """Its items as the plain members of `aerosandbox.structures._built_up`, outermost cover first."""
        from aerosandbox.structures import _built_up as b

        covers = [i for i in self.items if isinstance(i, Film)] + [
            i for i in self.items if isinstance(i, Skin) and not isinstance(i, Film)
        ]
        caps = [i for i in self.items if isinstance(i, SparCap)]
        kinds = [(covers, lambda i: i._group), (caps, lambda i: "spar cap")]
        kinds += [([i for i in self.items if type(i) is t], lambda i, n=n: n) for t, n in (
            (ShearWeb, "shear web"), (LeadingEdge, "leading edge"), (TrailingEdge, "trailing edge"), (Spar, "spar"))]  # fmt: skip
        names: dict[int, str] = {}
        for items, kind in kinds:
            for i in items:
                same = [j for j in items if kind(j) == kind(i)]
                names[id(i)] = kind(i) if len(same) == 1 else f"{kind(i)} {same.index(i) + 1}"
        out: list = []
        for c in covers:
            thickness = _size(c.stock, "thickness") if c.thickness is None else c.thickness
            out.append(b._Cover(names[id(c)], thickness, c.stock.density, c.stock.material, c.chord, c.side, c.grain_deg,
                                film=isinstance(c, Film) or c.stock.form == "film"))  # (By its stock, also as a `Skin`)
        for cap in caps:
            rods = cap._rods()
            layers = tuple((_size(layer.stock, "diameter" if rods else "thickness"), layer.ends_at, layer.stock.density)
                           for layer in cap.layers)  # fmt: skip
            width = None if rods else cap.width if cap.width is not None else _size(cap.layers[0].stock, "width")
            out.append(b._Stack(names[id(cap)], cap.x_over_c, layers, width, cap.layers[0].stock.material, cap.side, rods))
        for web in (i for i in self.items if type(i) is ShearWeb):
            if not caps:
                raise ValueError(f"The structure '{self.name}' has a `ShearWeb`, which lies between the caps, and no `SparCap`.")
            thickness = _size(web.stock, "thickness") if web.thickness is None else web.thickness
            out.append(b._Web(names[id(web)], caps[0].x_over_c, thickness, web.stock.material, web.stock.density, web.grain_deg))
        for edge in (i for i in self.items if type(i) in (LeadingEdge, TrailingEdge)):
            out.append(b._EdgeStock(names[id(edge)], _size(edge.stock, "width"), _size(edge.stock, "thickness"),
                                    edge.stock.material, edge.stock.density,
                                    "leading" if type(edge) is LeadingEdge else "trailing"))  # fmt: skip
        for spar in (i for i in self.items if type(i) is Spar):
            inner = spar.stock.inner_diameter
            out.append(b._Tube(names[id(spar)], spar.x_over_c, _size(spar.stock, "diameter"), 0.0 if inner is None else inner,
                               spar.stock.material, spar.stock.density))  # fmt: skip
        return out

    def _placed(self, pose, mirror, parent) -> list:
        """
        Placed with the whole tree (as for an analysis), it is one read-only part that keeps a frozen copy of its wing,
        and builds its volumes only when they are read (`_placed_volumes()`): so the analyses of an airplane with a
        structure run with unknowns of an `Opti`, and reading its volumes raises the error of `numbers_only()`.
        """
        from aerosandbox.geometry.parts import _compose, _copy_without_tree, _Pose, _put

        new = _copy_without_tree(self)
        if self._wing is not None:  # Placed already (such as in a placed airplane): as it was placed
            if pose is not None:
                here = _compose(pose, _Pose(0.0 * pose.xyz if self._xyz is None else self._xyz, self._axes))
                _put(new, "_xyz", here.xyz + 0.0)
                if here.axes is not None:
                    _put(new, "_axes", here.axes + 0.0)
            _put(new, "_mirror", bool(self._mirror or mirror))  # Its halves already, if it had them
            return [new]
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
        groups = _Build(self, wing).build()
        reference = weakref.ref(owner, lambda r: _BUILT.pop(key, None) if _BUILT.get(key, (None,))[0] is r else None)
        _BUILT[key] = (reference, bare.copy(), [item.copy() for item in self.items], groups)
        return groups
