"""
Hot-wire foam cutting: the root and tip templates of a foam panel of a wing, the synchronized path of the wire's two
ends on a four-axis machine's towers, its CSV and G-code files, and the size of the foam block.

The wire cuts a ruled surface: each position of the wire is a straight line between its two towers. For a wing with
`loft="straight"`, the surface between two cross-sections is ruled too, along the rulings that join matching points
of the airfoils (`Wing.section_at()` returns them in that order at every station). So the wire follows those rulings,
vertex by vertex: the k-th point of the kerfed root outline with the k-th point of the kerfed tip outline. The leading
and trailing edges match by construction, and so do two different airfoils at the ends. There is no matching by arc
length, which would depart from AeroSandbox's surface where the two outlines are not similar.

Inputs are in SI units (m, m/s); the files are in mm, whatever the units of the drawings (`mfg.DrawingStyle`): they are
machine files, and machines and their software take mm.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Sequence

import numpy as onp

from aerosandbox._files import _path, _to_write
from aerosandbox.geometry._common import numbers_only
from aerosandbox.geometry.polygon import Polygon

if TYPE_CHECKING:
    from aerosandbox.geometry.parts import Frame
    from aerosandbox.geometry.wing import Wing

_TOLERANCE = 0.05e-3
"""The largest distance [m] of the ruled cut from the wing's surface that `HotWireCut` accepts without a note: the
tolerance of a derived surface in AeroSandbox's definition of "exact" (as for the spline surfaces of the CAD)."""

_TICK = 2e-3
"""The length [m] of a synchronization mark on a template, inward from its edge."""


_CLEARANCE = 10e-3
"""How far [m] the wire's path starts and ends aft of the block, and its moves to and from there pass above it."""

_MITER_LIMIT = 2.0
"""At a convex corner, the farthest [in half kerfs] that the kerfed outline goes from the corner: sharper corners (a
mitered point beyond it, for corners under 60°, such as a sharp trailing edge) are cut off square at that distance."""


def _kerf_offset(outline: onp.ndarray, distance: float) -> onp.ndarray:
    """
    A closed polyline (N, 2) offset outward by `distance` (inward if negative), mitered, as pairs of points (N, 2, 2):
    each vertex moves to where the two offset lines of its edges meet, so it is exactly `distance` from the lines of
    both its edges (and each offset edge is parallel to its edge, at that distance), and both points of its pair are
    that point. On a straight edge and at a reflex corner, that is the distance to the outline; at a convex corner the
    vertex lies farther out, on the corner's bisector (by `distance / cos(half the turn)`), where a round offset
    (shapely's `buffer()`) would add an arc.

    A convex corner whose mitered point would lie more than `_MITER_LIMIT` times `distance` from it (a corner under
    60°, such as a sharp trailing edge, whose point grows without bound as it sharpens) is cut off square instead: by a
    line across the bisector at that distance, from one offset line to the other, the two points of the vertex's pair.
    The wire then passes twice the half kerf from the corner instead of once, so it leaves up to half a kerf of foam
    beyond the corner (0.4 mm for a kerf of 0.8 mm), to be sanded off; it is never closer than the half kerf to the
    outline. Edges of zero length (a closed trailing edge given twice) are skipped, so their two vertices get the same
    points.
    """
    points = onp.asarray(outline, dtype=float)
    n = len(points)
    edges = onp.roll(points, -1, axis=0) - points  # Edge i, from point i to point i + 1
    lengths = onp.linalg.norm(edges, axis=1)
    if onp.count_nonzero(lengths) < 3:
        raise ValueError("A kerf needs an outline of at least three distinct points.")
    area = 0.5 * onp.sum(points[:, 0] * onp.roll(points[:, 1], -1) - onp.roll(points[:, 0], -1) * points[:, 1])
    tangents = edges / onp.where(lengths == 0, 1, lengths)[:, None]
    normals = onp.sign(area) * onp.stack([tangents[:, 1], -tangents[:, 0]], axis=1)  # Outward
    real = onp.flatnonzero(lengths > 0)
    after = real[onp.searchsorted(real, onp.arange(n)) % len(real)]  # The first edge from each point on
    before = real[(onp.searchsorted(real, onp.arange(n)) - 1) % len(real)]  # The last edge to it
    n1, n2 = normals[before], normals[after]
    cosines = onp.sum(n1 * n2, axis=1)
    if onp.any(cosines <= -1 + 1e-12):
        raise ValueError(f"The outline turns back on itself at point {int(onp.argmin(cosines))}: no mitered kerf.")
    miter = points + distance * (n1 + n2) / (1 + cosines)[:, None]
    pairs = onp.stack([miter, miter], axis=1)
    t1, t2 = tangents[before], tangents[after]
    turns = onp.sign(area) * onp.sign(distance) * (t1[:, 0] * t2[:, 1] - t1[:, 1] * t2[:, 0])
    half = onp.sqrt((1 + cosines) / 2)  # The cosine of half the turn: the miter is distance / half from the corner
    for k in onp.flatnonzero((turns > 0) & (half * _MITER_LIMIT < 1)):
        share = (_MITER_LIMIT - half[k]) / (1 / half[k] - half[k])  # From the offset edge's end to the miter
        foot = (points[k] + distance * n1[k], points[k] + distance * n2[k])
        pairs[k] = [f + share * (miter[k] - f) for f in foot]
    return pairs


def _kerf_ends(root: onp.ndarray, tip: onp.ndarray, distance: float) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """
    The kerfed root and tip outlines (`_kerf_offset()`), matched point by point: a vertex cut off square at either end
    gives two points at both ends (the other end's mitered point twice), so the rulings still pair. Returns both
    outlines (M, 2) and the index (M,) of each point's vertex in the sections.
    """
    pairs = [_kerf_offset(uv, distance) for uv in (root, tip)]
    split = onp.any(pairs[0][:, 0] != pairs[0][:, 1], axis=1) | onp.any(pairs[1][:, 0] != pairs[1][:, 1], axis=1)
    index = onp.repeat(onp.arange(len(split)), onp.where(split, 2, 1))
    second = onp.concatenate([[False], index[1:] == index[:-1]])
    return pairs[0][index, second.astype(int)], pairs[1][index, second.astype(int)], index


class HotWireMachine:
    """
    A four-axis hot-wire foam cutter: two towers, each moving one end of the wire in its own plane (X along the chord,
    Y up), `tower_span` apart.

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    def __init__(self, tower_span: float, feed_max: float, axes: str = "XYUV"):
        """
        Parameters
        ----------
        tower_span : float
            The distance between the planes of the two towers [m], along the wire.
        feed_max : float
            The largest speed of the wire [m/s] at either tower: a cut file moves the faster tower at this speed.
        axes : str
            The G-code letters of the axes: the left tower's horizontal and vertical, then the right tower's. "XYUV"
            (LinuxCNC's foam cutters); many GRBL-based, FluidNC and Mach3 cutters use "XYZA".
        """
        if len(axes) != 4 or len(set(axes.upper())) != 4 or not axes.isalpha():
            raise ValueError(f"`axes` must be four different letters, such as \"XYUV\", not {axes!r}.")
        self.axes = axes.upper()
        if not tower_span > 0 or not feed_max > 0:
            raise ValueError(f"`tower_span` and `feed_max` must be positive, not {tower_span} and {feed_max}.")
        self.tower_span = float(tower_span)
        self.feed_max = float(feed_max)

    def __repr__(self) -> str:
        return f"HotWireMachine(tower_span={self.tower_span}, feed_max={self.feed_max}, axes={self.axes!r})"


@dataclass
class HotWireTemplate:
    """
    A template of one end of a foam panel, as plain data: the kerfed outline, which the wire rides along, with its
    numbered synchronization marks, all in the template's own plane [m].

    A point (u, v) of the template is at `origin + u * axes[0] + v * axes[1]` in the wing's geometry axes: `axes[0]`
    runs along the block's length (the machine's X) and `axes[1]` up (its Y), both in the end's plane, and the origin
    is where the block's datum line (its lower forward edge, along the wire) meets that plane. On an end square to the
    wire, (u, v) are the machine's (X, Y).

    Experimental: its names, arguments and results may change in any 5.x release.
    """

    end: Literal["root", "tip"]
    """ "root" or "tip"."""
    outline: Polygon
    """The kerfed outline [m]: the section, offset outward by half the kerf, mitered (see `HotWireCut`)."""
    marks: dict[int, onp.ndarray] = field(default_factory=dict)
    """Numbered synchronization marks: each a tick (2, 2) [m] from a vertex of the outline, inward, 2 mm long. A
    mark of the same number on the root and on the tip template is on one ruling, one position of the wire."""
    origin: onp.ndarray = field(default_factory=lambda: onp.zeros(3))
    axes: onp.ndarray = field(default_factory=lambda: onp.eye(3)[[0, 2]])


class HotWireCut:
    """
    One foam panel of a wing, cut by a hot wire: between two of its cross-sections (`panel`) or two fractions of its span
    (`span_fractions`), without control deflections, from numbers only (after a solve, `sol(wing)`).

    The panel's sections come from `Wing.section_at()`, the exact surface of the wing. Each is offset outward by half
    the kerf in its own plane, mitered: each vertex moves to where the offset lines of its two edges meet, so it is
    exactly half the kerf from the lines of both (from the outline itself at a reflex corner, and on the bisector of a
    convex corner, where a round offset would add an arc). Then the wire joins the k-th points of the two kerfed outlines
    (see the module's docstring), extended along each wire line to the planes of the towers. So the wire passes through
    both kerfed outlines exactly, and the files give the towers' positions. A wire cuts only ruled surfaces: for
    `loft="smooth"`, or a panel over several sections, the cut differs from the wing's surface between its ends, by
    `ruled_error`, and `notes` says so above 0.05 mm; the cut is still made. Where an end's plane is not square to the
    wire (a break in dihedral, or the root of a symmetric wing with dihedral), the block's faces are square to it: sand
    the core's ends to the templates' planes.

    The kerf is constant: a kerf that varies with the wire's speed waits for a measured need. Two effects of a
    constant kerf, both small, are not corrected:

    - The kerf is laid off in each end's plane, but the wire burns square to itself. Where a ruling leans from the end
      plane's normal by an angle a (sweep, taper), the foam's face then lies (kerf / 2)(1 - cos a) inside the wire's
      offset, so outside the wing's surface: first order in the kerf and second in a, 7.8 µm for a kerf of 0.8 mm and
      a = 11.3° (a sweep of 0.1 m over 0.5 m).
    - Between the ends, the wire's surface joins two offset outlines, which differs from the offset of a twisted ruled
      surface: 0.9 µm for a kerf of 0.8 mm and 6° of twist on a 0.2 m chord over 0.5 m.

    Measured together, along the surface's normal: 2.0 µm for a kerf of 0.8 mm on a panel with 4.6° of sweep, a taper
    from 0.25 to 0.18 m, 2.5° of twist and 3.4° of dihedral; it grows in proportion to the kerf.

    Machine axes: X along the panel's mean chord line, aft; S along the wire, from the root (the left tower) to the
    tip (the right tower), along the mean of the two ends' normals or against it; Y = X × S, up. So a panel that runs
    against its sections' normals, such as of a left wing drawn toward -y or a ventral fin drawn downward, lies upside
    down on the machine: its cut is the mirror image, in Y, of that of the same panel drawn the other way. Coordinates
    are from the block's datum, its lower forward edge at the root face; the panel is centered between the towers.

    Experimental: its names, arguments and results may change in any 5.x release.

    Attributes
    ----------
    ruled_error : float
        The largest distance [m] of AeroSandbox's surface from the ruled surface that the wire cuts (without kerf),
        measured in the planes of 7 sections between the panel's ends: zero to rounding for a straight loft between
        two cross-sections, and more for `loft="smooth"` or a panel over several sections.
    notes : list[str]
        What a user should know, in words: the ruled error when it exceeds 0.05 mm (the tolerance
        of a derived surface in AeroSandbox's definition of "exact"). Empty otherwise.
    datum : onp.ndarray
        The datum of the machine axes (3,), in the wing's geometry axes [m].
    axes : onp.ndarray
        The machine's axes X, S, Y (rows of a (3, 3) array), in the wing's geometry axes.
    towers : tuple[float, float]
        The S of the left (root) and right (tip) towers [m].
    """

    def __init__(
        self,
        wing: "Wing",
        panel: tuple[int, int] | None = None,
        *,
        kerf: float = 0.0,
        machine: HotWireMachine | None = None,
        margins: float | Sequence[float] = 10e-3,
        span_fractions: tuple[float, float] | None = None,
    ):
        """
        Parameters
        ----------
        wing : Wing
            The wing, with numbers only.
        panel : tuple[int, int] | None
            The indices (i, j) of the cross-sections at the panel's root and tip, i < j: (0, 1) is the wing's first
            section. Give this or `span_fractions`.
        kerf : float
            The width of the slot that the wire burns [m]; the path runs half of it outside the foam.
        machine : HotWireMachine | None
            The cutter; needed for `path()` and the files.
        margins : float | Sequence[float]
            Foam added on each side of the panel [m], for `block()`: one number, or (length, span, height). 10 mm
            by default.
        span_fractions : tuple[float, float] | None
            Instead of `panel`, the root and tip as fractions of the wing's span, as `Wing.section_at()` takes them.
        """
        numbers_only([wing, kerf, margins], "`mfg.HotWireCut`", wing._batch_shape())
        if (panel is None) == (span_fractions is None):
            raise ValueError("Give one of `panel` (two cross-section indices) and `span_fractions`.")
        if panel is not None:
            i, j = panel
            if not 0 <= i < j < len(wing.xsecs):
                raise ValueError(f"`panel` must be two indices i < j of the {len(wing.xsecs)} cross-sections, not {panel}.")
            starts = onp.concatenate([[0.0], onp.cumsum(onp.asarray(wing.span(per_section=True), dtype=float))])
            span_fractions = (float(starts[i] / starts[-1]), float(starts[j] / starts[-1]))
        assert span_fractions is not None
        if not kerf >= 0:
            raise ValueError(f"`kerf` must be zero or positive, not {kerf}.")
        self.wing = wing
        self.panel = panel
        self.span_fractions = (float(span_fractions[0]), float(span_fractions[1]))
        self.kerf = float(kerf)
        self.machine = machine
        self.margins = onp.broadcast_to(onp.asarray(margins, dtype=float), (3,)).copy()

        ### The ends: each section, kerfed in its own plane, in geometry axes, matched point by point
        sections = [wing.section_at(fraction) for fraction in self.span_fractions]
        uvs = [onp.asarray(polygon.coordinates, dtype=float) for polygon, _ in sections]
        if len(uvs[0]) != len(uvs[1]):
            raise ValueError("The root and tip sections have different numbers of points: no rulings to follow.")
        *kerfed_uvs, self._index = _kerf_ends(uvs[0], uvs[1], self.kerf / 2)
        ends = []
        for (_, frame), uv, kerfed in zip(sections, uvs, kerfed_uvs):
            turn = _turn(frame)
            origin = onp.asarray(frame.xyz, dtype=float)
            ends.append({
                "origin": origin,
                "turn": turn,  # Columns: the section's chord line, its normal, its up
                "section": origin + uv[self._index, :1] * turn[:, 0] + uv[self._index, 1:] * turn[:, 2],
                "kerfed": origin + kerfed[:, :1] * turn[:, 0] + kerfed[:, 1:] * turn[:, 2],
                "uv": uv,
                "kerfed_uv": kerfed,
            })
        self._ends = ends

        ### The machine's axes and datum
        span = ends[0]["turn"][:, 1] + ends[1]["turn"][:, 1]
        s_axis = span / onp.linalg.norm(span)
        if (ends[1]["origin"] - ends[0]["origin"]) @ s_axis < 0:  # From the root to the tip, against the normals
            s_axis = -s_axis
        chord = ends[0]["turn"][:, 0] + ends[1]["turn"][:, 0]
        x_axis = chord - (chord @ s_axis) * s_axis
        x_axis = x_axis / onp.linalg.norm(x_axis)
        y_axis = onp.cross(x_axis, s_axis)
        self.axes = onp.stack([x_axis, s_axis, y_axis])
        relative = onp.concatenate([end["kerfed"] for end in ends]) - ends[0]["origin"]
        local = relative @ self.axes.T  # (X, S, Y) from the root's leading edge
        low, high = local.min(axis=0), local.max(axis=0)
        self._extent = high - low  # Of the kerfed outlines, along X, S, Y
        self.datum = ends[0]["origin"] + (low - self.margins) @ self.axes
        if machine is not None and machine.tower_span < self._extent[1]:
            raise ValueError(
                f"The panel's ends are {self._extent[1]:.4g} m apart along the wire, more than the machine's "
                f"tower span of {machine.tower_span:.4g} m."
            )

        ### How far the wing's surface is from the ruled surface between the ends
        self.ruled_error = self._ruled_error()
        self.notes: list[str] = []
        if self.ruled_error > _TOLERANCE:
            self.notes.append(
                f"The wire cuts a ruled surface, which is up to {self.ruled_error * 1e3:.3g} mm from the wing's surface "
                f"between the panel's ends (more than the tolerance of {_TOLERANCE * 1e3:.3g} mm): the wing is smooth "
                "or the panel spans several sections. Cut it in shorter panels, or accept the difference."
            )

    def __repr__(self) -> str:
        where = f"panel={self.panel}" if self.panel is not None else f"span_fractions={self.span_fractions}"
        return f"HotWireCut({self.wing.name!r}, {where}, kerf={self.kerf})"

    def _to_machine(self, xyz: onp.ndarray) -> onp.ndarray:
        """Points (..., 3) in geometry axes, as machine coordinates (..., 3): X, S, Y from the datum."""
        return (xyz - self.datum) @ self.axes.T

    @property
    def towers(self) -> tuple[float, float]:
        """The S of the left (root) and right (tip) towers [m] from the datum: the panel is centered between them."""
        if self.machine is None:
            raise ValueError("The cut needs a `machine` for its path and files.")
        middle = self.margins[1] + self._extent[1] / 2
        return (float(middle - self.machine.tower_span / 2), float(middle + self.machine.tower_span / 2))

    def _ruled_error(self) -> float:
        """See `ruled_error`."""
        root, tip = (end["section"] for end in self._ends)
        a, b = self.span_fractions
        largest = 0.0
        for fraction in a + (b - a) * onp.linspace(0, 1, 9)[1:-1]:
            polygon, frame = self.wing.section_at(float(fraction))
            turn = _turn(frame)
            normal = turn[:, 1]
            # Where each ruling of the cut meets the plane of the section, in the section's own (u, v)
            dr, dt = (root - frame.xyz) @ normal, (tip - frame.xyz) @ normal
            share = dr / onp.where(dr == dt, 1, dr - dt)
            ruled = root + share[:, None] * (tip - root) - onp.asarray(frame.xyz)
            ruled_uv = onp.stack([ruled @ turn[:, 0], ruled @ turn[:, 2]], axis=1)
            distances = _distances_to_polyline(onp.asarray(polygon.coordinates, dtype=float), ruled_uv)
            largest = max(largest, float(distances.max()))
        return largest

    def templates(self) -> dict[str, HotWireTemplate]:
        """
        The root and tip templates, `{"root": ..., "tip": ...}`: each end's section offset outward by half the kerf,
        in its own plane, with numbered synchronization marks (see `HotWireTemplate`). Marks are at the trailing edge
        (1), the leading edge, and 8 vertices evenly between them on each side, by count: the same vertices, so the
        same rulings, on both templates.
        """
        n = len(self._ends[0]["uv"])
        leading = int(onp.argmin(self._ends[0]["uv"][:, 0]))
        indices = onp.unique(onp.concatenate([
            onp.round(onp.linspace(0, leading, 10)), onp.round(onp.linspace(leading, n - 1, 10))[1:-1]
        ]).astype(int))
        indices = onp.searchsorted(self._index, indices)  # The first kerfed point of each of those vertices
        out = {}
        for name, end in zip(("root", "tip"), self._ends):
            normal = end["turn"][:, 1] * onp.sign(end["turn"][:, 1] @ self.axes[1])  # Along S, so that v is along Y
            axis_u = self.axes[0] - (self.axes[0] @ normal) * normal
            axis_u = axis_u / onp.linalg.norm(axis_u)
            axis_v = onp.cross(axis_u, normal)
            # Where the datum line (datum + s * S) meets the end's plane
            origin = self.datum + ((end["origin"] - self.datum) @ normal) / (self.axes[1] @ normal) * self.axes[1]
            relative = end["kerfed"] - origin
            outline = onp.stack([relative @ axis_u, relative @ axis_v], axis=1)
            inward = end["section"] - origin
            inward = onp.stack([inward @ axis_u, inward @ axis_v], axis=1) - outline
            lengths = onp.linalg.norm(inward, axis=1)
            marks = {}
            for number, k in enumerate(indices, start=1):
                direction = inward[k] / lengths[k] if lengths[k] > 0 else onp.zeros(2)
                marks[number] = onp.stack([outline[k], outline[k] + _TICK * direction])
            out[name] = HotWireTemplate(name, Polygon(outline), marks, origin, onp.stack([axis_u, axis_v]))
        return out

    def path(self) -> onp.ndarray:
        """
        The wire's path at the two towers, (N, 4) [m]: columns XL, YL (the left tower, at the root's side) and XR, YR
        (the right one), in machine axes from the block's datum. Row k is the wire through the k-th points of the
        kerfed root and tip outlines, extended to the towers' planes. The path starts 10 mm aft of the block, level
        with the trailing edge, runs round the outline from the trailing edge over the upper side, and leaves to where
        it started. Where two points of the outline coincide (a closed trailing edge), so do their rows.

        Extended to the towers, the wire can pass below the block's bottom (Y < 0) outside the block, at a twisted
        panel's trailing edge: the block then needs a support at least that high under it (the files' headers give the
        lowest Y).
        """
        left, right = self.towers
        root, tip = (self._to_machine(end["kerfed"]) for end in self._ends)
        aft = self._extent[0] + 2 * self.margins[0] + _CLEARANCE
        entry = [onp.array([[aft, p[0, 1], p[0, 2]]]) for p in (root, tip)]
        root, tip = (onp.concatenate([e, p, p[:1], e]) for e, p in zip(entry, (root, tip)))
        columns = []
        for s in (left, right):
            share = ((s - root[:, 1]) / (tip[:, 1] - root[:, 1]))[:, None]
            at = root + share * (tip - root)
            columns += [at[:, 0], at[:, 2]]
        return onp.stack(columns, axis=1)

    def block(self) -> dict[str, float]:
        """
        The foam block [m], with the margins on each side: its `length` (along X, the chord), `span` (along the wire)
        and `height` (along Y), which hold both kerfed outlines.
        """
        size = self._extent + 2 * self.margins
        return {"length": float(size[0]), "span": float(size[1]), "height": float(size[2])}

    def _header(self) -> list[str]:
        assert self.machine is not None
        block = self.block()
        path = self.path()
        lowest = float(onp.min(path[:, [1, 3]])) * 1e3
        where = (
            f"cross-sections {self.panel[0]} to {self.panel[1]}" if self.panel is not None
            else f"span fractions {self.span_fractions[0]:.6g} to {self.span_fractions[1]:.6g}"
        )
        lines = [
            f"AeroSandbox hot-wire cut of the wing '{self.wing.name}', {where}",
            f"Kerf {self.kerf * 1e3:.4g} mm: the wire runs {self.kerf * 1e3 / 2:.4g} mm outside the foam",
            "Units mm. XL, YL: left tower, root side; XR, YR: right tower, tip side, G-code axes "
            f"{self.machine.axes}; from the block's lower forward edge",
            f"Towers {self.machine.tower_span * 1e3:.6g} mm apart; the faster one at {self.machine.feed_max * 60e3:.6g} mm/min",
            f"Block {block['length'] * 1e3:.1f} long x {block['span'] * 1e3:.1f} span x {block['height'] * 1e3:.1f} high mm, "
            f"the root face {self.towers[0] * -1e3:.2f} mm from the left tower",
            f"Ruled surface within {self.ruled_error * 1e3:.3g} mm of the wing's surface",
            f"Lowest wire point at the towers: Y {lowest:.3f} mm"
            + (": below the block's bottom, so set the block on a support at least that high" if lowest < 0 else ""),
            "No command heats the wire: switch it on before the first cut move, and off at the end",
        ]
        normals = self._ends[0]["turn"][:, 1] + self._ends[1]["turn"][:, 1]
        if normals @ self.axes[1] < 0:  # See the machine axes in the class's docstring
            k = int(onp.argmax(onp.abs(self.axes[2])))
            up = ("+" if self.axes[2][k] > 0 else "-") + "xyz"[k]
            lines.append(
                "The panel lies upside down: it runs against its sections' normals (as a left wing or a ventral fin), so "
                f"the upper side of its airfoils faces down, and its {up} side (in the wing's axes) up, as on the templates"
            )
        return lines + self.notes

    def write_csv(self, path: str | Path) -> Path:
        """
        Write the path as a CSV file: lines of '#' comments (the panel, kerf, units, block), then the columns XL, YL,
        XR, YR [mm] with 4 decimals. Returns the path.
        """
        path = _path(path)
        rows = self.path() * 1e3
        with open(_to_write(path), "w", encoding="utf-8") as f:
            f.writelines(f"# {line}\n" for line in self._header())
            f.write("XL,YL,XR,YR\n")
            f.writelines(",".join(f"{v:.4f}" for v in row) + "\n" for row in rows)
        return path

    def write_gcode(self, path: str | Path) -> Path:
        """
        Write the path as four-axis G-code [mm], in the machine's `axes` letters (X, Y the left tower and U, V the
        right one by default): `G1` moves in inverse-time feed (`G93`: F is 1 / the move's time in minutes), so that
        the faster tower of each move runs at the machine's `feed_max` whatever axes a controller measures its feed
        along; moves of zero length are skipped. The wire starts at the zero, the block's lower forward edge (or
        anywhere above it): rapid moves (`G0`) take it up to 10 mm above the block, aft to 10 mm behind it, and down to
        the path's start; after the cut, up and forward again, to end above the zero. Comments in parentheses give the
        panel, the kerf and the units. Returns the path.
        """
        assert self.machine is not None
        path = _path(path)
        rows = onp.round(self.path() * 1e3, 4)
        lengths = onp.max(onp.linalg.norm(onp.diff(rows, axis=0).reshape(-1, 2, 2), axis=2), axis=1)
        feed = self.machine.feed_max * 60e3  # mm/min
        top = round((self.block()["height"] + _CLEARANCE) * 1e3, 4)
        a, b, c, d = self.machine.axes

        def move(code: str, row: Sequence[float], f: str = "") -> str:
            return f"{code} {a}{row[0]:.4f} {b}{row[1]:.4f} {c}{row[2]:.4f} {d}{row[3]:.4f}{f}"

        above = [rows[0][0], top, rows[0][2], top]
        lines = [f"({line.replace('(', '').replace(')', '')})" for line in self._header()]
        lines += ["G21 (mm)", "G90 (absolute)", "G94 (units per minute)"]
        lines += [move("G0", [0, top, 0, top]), move("G0", above), move("G0", rows[0]), "G93 (inverse time)"]
        lines += [move("G1", row, f" F{feed / length:.6g}") for row, length in zip(rows[1:], lengths) if length > 0]
        lines += ["G94 (units per minute)", move("G0", above), move("G0", [0, top, 0, top]), "M2"]
        _to_write(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def _turn(frame: "Frame") -> onp.ndarray:
    """The turn of a `Frame` from `Wing.section_at()`, as a matrix whose columns are its x, y and z axes."""
    from scipy.spatial.transform import Rotation

    if frame.angle_deg == 0:
        return onp.eye(3)
    return Rotation.from_rotvec(onp.asarray(frame.axis, dtype=float) * onp.radians(frame.angle_deg)).as_matrix()


def _distances_to_polyline(points: onp.ndarray, polyline: onp.ndarray) -> onp.ndarray:
    """The distance of each point (N, 2) to the closed polyline (M, 2)."""
    a = polyline
    d = onp.roll(polyline, -1, axis=0) - a
    lengths = onp.sum(d * d, axis=1)
    t = onp.clip(onp.einsum("nmk,mk->nm", points[:, None] - a, d) / onp.where(lengths == 0, 1, lengths), 0, 1)
    nearest = a + t[..., None] * d
    return onp.min(onp.linalg.norm(points[:, None] - nearest, axis=2), axis=1)
