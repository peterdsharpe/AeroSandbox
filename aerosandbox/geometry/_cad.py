"""
The B-reps (CadQuery solids) of the outer surfaces of wings and fuselages, which `Airplane.generate_cadquery_geometry()`
and `aerosandbox.manufacturing` share: in mm, of the shape that they are given (the CAD of manufacturing is that of the
undeflected airplane, the shape that `mesh_body()` and `volume()` describe).

A wing's surface is `"faceted"`, ruled lofts of the polygons of its airfoils' points on the skin, whose corners are on
AeroSandbox's surface; or `"spline"`, AeroSandbox's surface itself, smooth for CNC and molds: for each piece of the
outline (a side, between its corners), one B-spline surface ruled between the cubic Hermite curves of the airfoils at
the same angle a of `_chart`, so at the same x/c (the same knots on every cross-section, so that the ruled surface joins
points of the same parameter), closed by the trailing edge's face and flat ends: its volume is `wing.volume()` to about
1e-9 (1e-7 for Kulfan airfoils), but where it thickens a trailing edge, which it measures and returns. A fuselage's
surface is built the same way, of B-splines through its outlines at the same angle (`fuselage_surface()`). A smooth loft is
built from its straight pieces (`subdivide_sections()`), as the analyses see it.

Mirror images are mirrored geometry (`Shape.mirror()`), never a mirrored `Location`, which makes an inside-out solid.

A cross-section without area (a pointed tip or root, of no chord, or a plate, of no thickness) ends a solid there: a
loft to a vertex, or to an edge. Where the wing has no area from one cross-section to the next (a plate or a sail), it
has no solid: its B-rep is its surface, a sheet of no thickness, and `OuterSurface.flat` says where.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as onp

from aerosandbox._optional_packages import optional_package

if TYPE_CHECKING:
    import cadquery as cq

    from aerosandbox.geometry.fuselage import Fuselage
    from aerosandbox.geometry.wing import Wing

_Surface = Literal["faceted", "spline"]  # A wing's outer surface in CAD: AeroSandbox's straight loft, or splines

SHARP = 1e-9
"""A trailing edge thinner than this [m] is sharp: its two points are one, a corner of the polygons."""


@dataclass
class ThickenedEdge:
    """A trailing edge that was thickened for a valid solid: at cross-section `xsec`, by `added_mm` [mm], at
    `point_mm` (the middle of the trailing edge, in geometry axes [mm])."""

    xsec: int
    added_mm: float
    point_mm: tuple[float, float, float]


@dataclass
class OuterSurface:
    """
    The B-rep of a part's outer surface, and how it differs from AeroSandbox's own surface.

    Attributes
    ----------
    solids : list
        The solid of the part (a compound of solids that touch, where a wing has a step), then that of its mirror image if
        it is symmetric.
    tolerance_mm : float | None
        The largest distance [mm] of the surface from AeroSandbox's: 0 for a faceted straight loft (whose corners are on
        it; its faces cut the curves by their chord error); for splines, between their points (see `wing_surface()`); None
        where not measured (smooth lofts, fuselages, or `measure=False`).
    thickened : list[ThickenedEdge]
        The trailing edges that were thickened, and by how much.
    volume_change_mm3 : float | None
        How much the thickening added to the volume [mm^3], of one half; None if not measured (`measure=False`).
    flat : list[tuple[int, int]]
        The runs of cross-sections (first, last) between which the wing has no thickness, so no solid: there, its
        B-rep is a sheet (a shell) of its surface.
    """

    solids: list = field(default_factory=list)
    tolerance_mm: float | None = 0.0
    thickened: list[ThickenedEdge] = field(default_factory=list)
    volume_change_mm3: float | None = 0.0
    flat: list[tuple[int, int]] = field(default_factory=list)


def adaptive_volume(shape: "cq.Shape", tolerance: float = 1e-9) -> float:
    """The volume of a B-rep by OpenCASCADE's adaptive integration to this relative tolerance (`Shape.Volume()` is not
    accurate enough for lofts)."""
    with optional_package("cad"):
        from OCP.BRepGProp import BRepGProp  # ty: ignore[missing-module-member]
        from OCP.GProp import GProp_GProps  # ty: ignore[missing-module-member]

    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, properties, tolerance)
    return properties.Mass()


def _without_area(outlines: onp.ndarray) -> onp.ndarray:
    """For each closed outline (point, xsec, xyz), whether it has no area: less than `SHARP` times its size, so that it is
    a point (no chord) or a line (no thickness), to rounding."""
    outlines = outlines - onp.mean(outlines, axis=0)
    area = 0.5 * onp.linalg.norm(onp.sum(onp.cross(outlines, onp.roll(outlines, -1, axis=0)), axis=0), axis=-1)
    return area <= SHARP * onp.max(onp.linalg.norm(outlines, axis=-1), axis=0)


def _groups(wing: "Wing", no_area: onp.ndarray) -> list[list[int]]:
    """
    The runs of cross-sections that make one solid each: where the wing has a step (e.g., in chord, or at the end of a
    deflected control surface), it is divided into solids that touch each other (fusing them into one is not robust, as
    their end faces almost coincide); so it is at a cross-section inside it without area (a neck), which a solid can't
    pass. A run of one cross-section has no solid.
    """
    groups = [[0]]
    for i in range(len(wing.xsecs) - 1):
        if not wing._section_has_span(i):
            groups.append([i + 1])
            continue
        groups[-1].append(i + 1)
        if no_area[i + 1] and i + 2 < len(wing.xsecs):
            groups.append([i + 1])
    return [group for group in groups if len(group) > 1]


def flat_runs(wing: "Wing") -> list[tuple[int, int]]:
    """The runs of cross-sections (first, last) between which a wing has no thickness, so no solid (see the module)."""
    no_area = _without_area(onp.array(wing._skin_outlines()[0], dtype=float))
    return [(group[0], group[-1]) for group in _groups(wing, no_area) if onp.all(no_area[group])]


def flat_text(runs: list[tuple[int, int]]) -> str:
    """What the runs of `flat_runs()` mean for the CAD, and the cure."""
    where = ", ".join(f"from cross-section {a} to {b}" for a, b in runs)
    return (f"it has no thickness {where}: a sheet, such as a plate or a sail, so its CAD there is that sheet, not a "
            f"solid. To build it as a solid, give its airfoils the thickness of what it is made of")


def _solid_of(faces: list) -> "cq.Solid":
    """The solid that faces close, sewn, its faces outward; `_BRepError` where they don't sew into one closed shell (as
    where an airfoil's sides cross all along it)."""
    import cadquery as cq

    shell = cq.Shell.makeShell(faces)
    if shell.ShapeType() != "Shell":
        raise _BRepError("its faces don't sew into one closed shell, as where the sides of an airfoil cross all along it")
    solid = cq.Solid.makeSolid(shell)
    return solid if adaptive_volume(solid, 1e-3) > 0 else cq.Solid(solid.wrapped.Reversed())


class _BRepError(RuntimeError):
    """A B-rep that can't be built from a wing's surface, for `mfg.check()` to name as a finding."""


def wing_surface(
    wing: "Wing",
    surface: _Surface = "faceted",
    minimum_airfoil_TE_thickness: float | None = None,
    split_leading_edge: bool = True,
    measure: bool = True,
) -> OuterSurface:
    """
    The B-rep of a wing's outer surface, in mm, of the shape given (deflect it before, if wanted).

    Parameters
    ----------
    wing : Wing
        The wing, numbers of one airplane.
    surface : Literal["faceted", "spline"]
        "faceted": ruled lofts of the polygons of the airfoils' points on the skin (see `Wing._skin_outlines()`): their
        corners lie on AeroSandbox's surface exactly, the airfoils' curves joined at the same x/c, and between them the
        facets cut the curves by their chord error. "spline": AeroSandbox's surface (see the module), as
        `Airplane.generate_cadquery_geometry()` builds it, with the points of all airfoils at the union of their x/c,
        cut at the root by the plane of symmetry as the skin is. It differs from AeroSandbox's surface where it thickens a
        trailing edge, and by the Hermite curves' error in x (about 1e-7 of the chord for 200 points), which
        `tolerance_mm` measures together, halfway between the points of each cross-section. (Before 5.0, OpenCASCADE's
        loft of splines joined them by its own parameter: 0.4% less volume on a wing from sd7037 to naca0012.)
    minimum_airfoil_TE_thickness : float | None
        For "spline": the least thickness of a trailing edge, as a fraction of the chord; thinner ones are thickened,
        and reported. None: 0.001. "faceted"
        thickens none: a sharp trailing edge is a corner of the polygons, where the faces are triangles.
    split_leading_edge : bool
        For "spline": whether to split each outline at the leading edge into an upper and a lower face; without, a
        side without corners joins the other in one face over the nose.
    measure : bool
        Whether to measure `tolerance_mm` and `volume_change_mm3`, which takes longer than building a spline loft
        (for a few hundred points, about ten times as long). If False, both are None.
    """
    from aerosandbox.geometry._common import numbers_only

    numbers_only(wing, "The CAD of a wing")
    with optional_package("cad"):
        import cadquery as cq
    if surface not in ("faceted", "spline"):
        raise ValueError(f'`surface` must be "faceted" or "spline", not {surface!r}.')
    smooth = wing.loft == "smooth" or wing._curve is not None
    result = OuterSurface(tolerance_mm=None if smooth or (surface == "spline" and not measure) else 0.0)
    if wing.loft == "smooth" and wing._curve is None:
        from aerosandbox.geometry._loft import PIECES

        wing = wing.subdivide_sections(PIECES)

    outlines = onp.array(wing._skin_outlines()[0], dtype=float)  # (point, xsec, xyz) [m]
    no_area = _without_area(outlines)
    if surface == "spline":
        minimum = 0.001 if minimum_airfoil_TE_thickness is None else minimum_airfoil_TE_thickness
        airfoils = []
        for xsec, flat in zip(wing.xsecs, no_area):
            af = xsec.airfoil
            if af.TE_thickness < minimum and not flat:  # (A section without area has no trailing edge to thicken)
                af = af.set_TE_thickness(thickness=minimum)
            airfoils.append(af)
        _report_thickening(wing, airfoils, result, measure)
        thick = wing.copy()
        for xsec, af in zip(thick.xsecs, airfoils):
            xsec.airfoil = af
        frames = wing._skin_frames()
        curves, distance = _spline_curves(
            wing, thick._charts(), split_leading_edge, frames, None if result.tolerance_mm is None else wing._charts()
        )
        if result.tolerance_mm is not None:
            result.tolerance_mm = distance
    points = 1000 * outlines  # [mm]
    solids = []
    for group in _groups(wing, no_area):
        if onp.all(no_area[group]):  # A plate, of no thickness: no solid, but its sheet
            result.flat.append((group[0], group[-1]))
            solids.append(_sheet(points[:, group]))
        else:
            try:
                solids.append(_spline_solid(curves, group, no_area) if surface == "spline" else _faceted_solid(points[:, group], no_area[group]))
            except _BRepError as error:
                raise _BRepError(f"Wing '{wing.name}', cross-sections {group[0]} to {group[-1]}: {error}") from None
    if not solids:
        raise ValueError(f"Wing '{wing.name}' has no span: it has no surface to build.")
    part = solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
    result.solids = [part, part.mirror("XZ")] if wing.symmetric else [part]
    return result


def _sheet(points: onp.ndarray) -> "cq.Shell":
    """The surface of a plate, of no thickness, from its closed outlines (point, xsec, xyz) [mm] (from the trailing edge
    over the upper side to the leading edge, then back under it): the ruled faces of the upper side."""
    import cadquery as cq

    nose = int(onp.argmax(onp.linalg.norm(points[:, 0] - points[0, 0], axis=-1)))
    upper = points[: nose + 1]
    faces = []
    for j in range(upper.shape[1] - 1):
        for k in range(nose):
            a, b, c, d = upper[k, j], upper[k + 1, j], upper[k + 1, j + 1], upper[k, j + 1]
            corners = [cq.Vector(*map(float, p)) for p, q in ((a, b), (b, c), (c, d), (d, a)) if onp.linalg.norm(p - q) > 1000 * SHARP]
            if len(corners) == 4:  # A ruled face, which need not be flat
                faces.append(cq.Face.makeRuledSurface(cq.Edge.makeLine(*corners[:2]), cq.Edge.makeLine(corners[3], corners[2])))
            elif len(corners) == 3:  # A triangle, where an edge has no length (a pointed tip)
                faces.append(cq.Face.makeFromWires(cq.Wire.makePolygon(corners, close=True)))
    return cq.Shell.makeShell(faces)


def _faceted_solid(points: onp.ndarray, no_area: onp.ndarray | None = None) -> "cq.Solid":
    """
    The solid of the straight loft of closed outlines (point, xsec, xyz) [mm]: a ruled face between each two
    corresponding edges (a triangle where an edge has no length, as at a sharp trailing edge, or a pointed tip) and
    flat end faces, but at an end without area (`no_area`, one for each outline).
    """
    import cadquery as cq

    def same(a: onp.ndarray, b: onp.ndarray) -> onp.ndarray:
        return onp.linalg.norm(a - b, axis=-1) < 1000 * SHARP

    points = points[~onp.all(same(points, onp.roll(points, -1, axis=0)), axis=1)]  # Points that repeat in all
    vectors = [[cq.Vector(*map(float, p)) for p in points[:, j]] for j in range(points.shape[1])]
    n = len(points)
    faces = []
    for j in range(points.shape[1] - 1):
        a, b = vectors[j], vectors[j + 1]
        for k in range(n):
            m = (k + 1) % n
            short_a, short_b = same(points[k, j], points[m, j]), same(points[k, j + 1], points[m, j + 1])
            if short_a and short_b:
                continue
            if short_a or short_b:  # A triangle
                corners = [a[k], b[m], b[k]] if short_a else [a[k], a[m], b[k]]
                faces.append(cq.Face.makeFromWires(cq.Wire.makePolygon(corners, close=True)))
            else:
                faces.append(cq.Face.makeRuledSurface(cq.Edge.makeLine(a[k], a[m]), cq.Edge.makeLine(b[k], b[m])))
    for j in (0, points.shape[1] - 1):  # The ends, without a repeated point
        if no_area is not None and no_area[j]:  # A vertex or an edge, where the side faces meet
            continue
        keep = ~same(points[:, j], onp.roll(points[:, j], -1, axis=0))
        faces.append(cq.Face.makeFromWires(cq.Wire.makePolygon([vectors[j][k] for k in onp.flatnonzero(keep)], close=True)))
    return _solid_of(faces)


def _outline_pieces(charts: list, split_leading_edge: bool) -> list[tuple]:
    """
    The pieces of the outlines of charts (`_chart`) that the spline surface lofts, the same for all: (side, angles, all
    straight), from the trailing edge over the upper side, then (if any has a nose of two points) the nose's line
    ("nose", None, True), then the lower side; the angles a in the order the outline runs. A side is divided at the
    corners of the charts (`_Chart.corners()`: of a polygon, and the hinges of a deflected airfoil, whose points jump
    there: its pieces meet at the turned point). Without `split_leading_edge`, smooth sides that meet at one point are one piece ("both"), whose angles run from -pi (the upper trailing edge) to pi.
    """
    from aerosandbox.geometry._chart import has_nose, union_knots

    def distinct(values: onp.ndarray) -> onp.ndarray:  # Angles 1e-9 apart at least (closer knots are an error of OCC)
        kept = [values[0]]
        for v in values[1:]:
            if v - kept[-1] > 1e-9:
                kept.append(v)
        kept[-1] = values[-1]
        return onp.array(kept)

    pieces: list[tuple] = []
    for side in (0, 1):
        knots = distinct(union_knots(charts, side))
        corners = distinct(onp.unique(onp.concatenate([knots[[0, -1]]] + [c.corners(side) for c in charts])))
        corners = onp.unique(knots[onp.argmin(onp.abs(knots[:, None] - corners[None, :]), axis=0)])  # On the knots
        spans = list(itertools.pairwise(corners))
        for a, b in spans[::-1] if side == 0 else spans:
            angles = knots[(knots >= a) & (knots <= b)]
            pieces.append((side, angles[::-1] if side == 0 else angles, all(c.linear[side] for c in charts)))
        if side == 0 and has_nose(charts):
            pieces.append(("nose", None, True))
    if not split_leading_edge and len(pieces) == 2 and not (pieces[0][2] or pieces[1][2]):
        pieces = [("both", onp.concatenate([-pieces[0][1], pieces[1][1][1:]]), False)]
    return pieces


def _piece_points(
    wing: "Wing", charts: list, piece: tuple, frames: tuple
) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """
    Of a piece of `_outline_pieces()`: its parameter s (-a on the upper side, a on the lower side, so that it grows along
    the outline), and the points on the skin [mm] (xsec, point, xyz) and their derivatives by s there, of each chart.
    At a corner, the derivative of the piece's own side of it.
    """
    side, angles, _ = piece
    if side == "both":
        parts = [_piece_points(wing, charts, (0, -angles[angles <= 0], False), frames),
                 _piece_points(wing, charts, (1, angles[angles > 0], False), frames)]
        return (onp.concatenate([parts[0][0], parts[1][0]]), onp.concatenate([parts[0][1], parts[1][1]], axis=1),
                onp.concatenate([parts[0][2], parts[1][2]], axis=1))
    sign = -1.0 if side == 0 else 1.0
    largest = onp.max(angles)
    at = onp.where(angles == largest, onp.nextafter(largest, 0.0), angles) if largest < onp.pi else angles
    rows = []
    for chart in charts:
        x, z, _, _ = chart.evaluate(side, angles)
        _, _, dx, dz = chart.evaluate(side, at)  # (At a corner, of this side of it)
        rows.append([onp.asarray(v, dtype=float) for v in (x, z, dx, dz)])
    x, z, dx, dz = (onp.stack([r[k] for r in rows], axis=0) for k in range(4))  # (xsec, point)
    xyz_le, xg, _, zg = (onp.asarray(f, dtype=float) for f in frames)
    chords = onp.asarray([float(xsec.chord) for xsec in wing.xsecs])[:, None, None]
    points = 1000 * (xyz_le[:, None] + chords * (x[..., None] * xg[:, None] + z[..., None] * zg[:, None]))
    slopes = 1000 * sign * chords * (dx[..., None] * xg[:, None] + dz[..., None] * zg[:, None])
    return sign * angles, points, slopes


def _bspline(points: onp.ndarray, parameters: onp.ndarray, slopes: onp.ndarray | None):
    """
    The B-spline curve through points [mm] at these parameters: of degree 1 without `slopes`; else the cubic Hermite
    curve with these derivatives, a B-spline of double knots at the parameters (C1), the same knots for any points.
    """
    from OCP.Geom import Geom_BSplineCurve  # ty: ignore[missing-module-member]
    from OCP.gp import gp_Pnt  # ty: ignore[missing-module-member]
    from OCP.TColgp import TColgp_Array1OfPnt  # ty: ignore[missing-module-member]
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal  # ty: ignore[missing-module-member]

    n = len(points)
    if slopes is None:
        poles, ends, inner, degree = list(points), 2, 1, 1
    else:  # The Bezier points of each interval: its ends, and a third of its length along the slopes from them
        h = onp.diff(parameters)[:, None]
        starts, stops = points[:-1] + h * slopes[:-1] / 3, points[1:] - h * slopes[1:] / 3
        poles = [points[0]] + [p for pair in zip(starts, stops) for p in pair] + [points[-1]]
        ends, inner, degree = 4, 2, 3
    array = TColgp_Array1OfPnt(1, len(poles))
    for i, p in enumerate(poles):
        array.SetValue(i + 1, gp_Pnt(*map(float, p)))
    knots, mults = TColStd_Array1OfReal(1, n), TColStd_Array1OfInteger(1, n)
    for i in range(n):
        knots.SetValue(i + 1, float(parameters[i]))
        mults.SetValue(i + 1, ends if i in (0, n - 1) else inner)
    return Geom_BSplineCurve(array, knots, mults, degree)


def _ruled_face(curves: list) -> "cq.Face":
    """The face of the B-spline surface that is ruled between curves of the same knots, one after the other: so the
    points of the same parameter on two of them are joined by straight lines."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace  # ty: ignore[missing-module-member]
    from OCP.Geom import Geom_BSplineSurface  # ty: ignore[missing-module-member]
    from OCP.TColgp import TColgp_Array2OfPnt  # ty: ignore[missing-module-member]
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal  # ty: ignore[missing-module-member]

    first, m = curves[0], len(curves)
    for curve in curves[1:]:
        if curve.NbPoles() != first.NbPoles() or any(curve.Knot(i) != first.Knot(i) for i in range(1, first.NbKnots() + 1)):
            raise _BRepError("its airfoils' splines have different knots")
    poles = TColgp_Array2OfPnt(1, first.NbPoles(), 1, m)
    for j, curve in enumerate(curves):
        for i in range(1, first.NbPoles() + 1):
            poles.SetValue(i, j + 1, curve.Pole(i))
    knots, mults = TColStd_Array1OfReal(1, m), TColStd_Array1OfInteger(1, m)
    for j in range(m):
        knots.SetValue(j + 1, float(j))
        mults.SetValue(j + 1, 2 if j in (0, m - 1) else 1)
    surface = Geom_BSplineSurface(poles, first.Knots(), knots, first.Multiplicities(), mults, first.Degree(), 1)
    return cq.Face(BRepBuilderAPI_MakeFace(surface, 1e-6).Face())


def _spline_solid(curves: list, group: list[int], no_area: onp.ndarray) -> "cq.Solid":
    """
    The solid of a run of cross-sections from the curves of `_spline_curves()` (xsec, piece): a ruled face for each
    piece, and the trailing edge's, where it is not sharp, and flat faces at the ends that have an area.
    """
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge  # ty: ignore[missing-module-member]

    def length(curve) -> float:
        return curve.StartPoint().Distance(curve.EndPoint()) + curve.Pole(1).Distance(curve.Pole(curve.NbPoles()))

    faces = []
    n = len(curves[group[0]])
    for k in range(n):
        column = [curves[j][k] for j in group]
        if max(length(c) for c in column) > 1e-6 or max(c.NbPoles() for c in column) > 2:
            faces.append(_ruled_face(column))
    for j in (group[0], group[-1]):
        if not no_area[j]:
            edges = [cq.Edge(BRepBuilderAPI_MakeEdge(c).Edge()) for c in curves[j] if c.NbPoles() > 2 or length(c) > 1e-6]
            faces.append(cq.Face.makeFromWires(cq.Wire.assembleEdges(edges)))
    return _solid_of(faces)


def _spline_curves(wing: "Wing", charts: list, split_leading_edge: bool, frames: tuple, reference: list | None = None):
    """
    For each cross-section, the B-spline curves [mm] of the pieces of its outline (`_outline_pieces()`), then the line
    of its trailing edge, of the same knots on all cross-sections, at the same parameter s (the angle a of `_chart`):
    so the ruled surface between two of them joins the same x/c. Through the charts' points at the union of their
    knots, with the charts' own derivatives (the cubic Hermite curve; a piece that is straight on all, of degree 1).
    With `reference` (the charts without thickened trailing edges), also the largest distance [mm] from these curves to
    the reference's at the same s, halfway between the points.
    """
    from aerosandbox.geometry._chart import has_nose

    n = len(wing.xsecs)
    curves: list[list] = [[] for _ in range(n)]
    distance = 0.0
    te = [((0, onp.array([onp.pi]), True)), ((1, onp.array([onp.pi]), True))]
    nose = [((0, onp.zeros(1), True)), ((1, onp.zeros(1), True))]
    for piece in _outline_pieces(charts, split_leading_edge) + [("trailing edge", None, True)]:
        if piece[0] in ("nose", "trailing edge"):  # A line from the upper side's end to the lower side's, or back
            ends = [_piece_points(wing, charts, p, frames)[1] for p in (nose if piece[0] == "nose" else te[::-1])]
            s, points, slopes = onp.array([0.0, 1.0]), onp.concatenate(ends, axis=1), None
        else:
            s, points, slopes = _piece_points(wing, charts, piece, frames)
            slopes = None if piece[2] else slopes
        made = [_bspline(points[j], s, None if slopes is None else slopes[j]) for j in range(n)]
        for j in range(n):
            curves[j].append(made[j])
        if reference is not None and piece[0] not in ("nose", "trailing edge") and len(s) > 1:
            middle = (s[:-1] + s[1:]) / 2
            side = piece[0] if piece[0] != "both" else "both"
            _, exact, _ = _piece_points(wing, reference, (side, onp.abs(middle) if side != "both" else middle, piece[2]), frames)
            for j in range(n):
                built = onp.array([[getattr(p, k)() for k in ("X", "Y", "Z")] for p in map(made[j].Value, map(float, middle))])
                distance = max(distance, float(onp.max(onp.linalg.norm(built - exact[j], axis=-1))))
    return curves, distance


def _report_thickening(wing: "Wing", airfoils: list, result: OuterSurface, measure: bool) -> None:
    """Record the trailing edges of `airfoils` (one for each cross-section) that are thicker than the wing's own, and
    with `measure`, the change of volume (else None)."""
    changed = [j for j, (xsec, af) in enumerate(zip(wing.xsecs, airfoils)) if af is not xsec.airfoil]
    if not changed:
        return
    xg, _, zg = wing._compute_frames()
    for j in changed:
        xsec = wing.xsecs[j]
        middle = onp.asarray(xsec.xyz_le, dtype=float) + float(xsec.chord) * xg[j]
        added = float(1000 * xsec.chord * (airfoils[j].TE_thickness - xsec.airfoil.TE_thickness))
        result.thickened.append(ThickenedEdge(j, added, (float(1000 * middle[0]), float(1000 * middle[1]), float(1000 * middle[2]))))
    if not measure:
        result.volume_change_mm3 = None
        return
    thick = wing.copy()
    for xsec, af in zip(thick.xsecs, airfoils):
        xsec.airfoil = af
    half = (lambda w: float(w.volume()) / (2 if w.symmetric else 1))
    result.volume_change_mm3 = 1e9 * (half(thick) - half(wing))


def _interpolated(points: onp.ndarray, parameters: onp.ndarray):
    """
    The cubic B-spline curve through points [mm] at these parameters, OpenCASCADE's interpolation: its knots are the
    parameters, the same for any points, and its poles are linear in the points. So between two such curves, the ruled
    surface of their poles joins the points of the same parameter.
    """
    from OCP.GeomAPI import GeomAPI_Interpolate  # ty: ignore[missing-module-member]
    from OCP.gp import gp_Pnt  # ty: ignore[missing-module-member]
    from OCP.TColgp import TColgp_HArray1OfPnt  # ty: ignore[missing-module-member]
    from OCP.TColStd import TColStd_HArray1OfReal  # ty: ignore[missing-module-member]

    array, knots = TColgp_HArray1OfPnt(1, len(points)), TColStd_HArray1OfReal(1, len(points))
    for i, (p, s) in enumerate(zip(points, parameters), start=1):
        array.SetValue(i, gp_Pnt(*map(float, p)))
        knots.SetValue(i, float(s))
    interpolation = GeomAPI_Interpolate(array, knots, False, 0.0)  # (Points may crowd, where a shape differs from the sharpest)
    interpolation.Perform()
    return interpolation.Curve()


def _at_point(curve, point: onp.ndarray):
    """A B-spline curve of the knots of `curve`, all of whose poles are at `point` [mm]: a pointed end."""
    from OCP.Geom import Geom_BSplineCurve  # ty: ignore[missing-module-member]
    from OCP.gp import gp_Pnt  # ty: ignore[missing-module-member]
    from OCP.TColgp import TColgp_Array1OfPnt  # ty: ignore[missing-module-member]

    poles = TColgp_Array1OfPnt(1, curve.NbPoles())
    for i in range(1, curve.NbPoles() + 1):
        poles.SetValue(i, gp_Pnt(*map(float, point)))
    return Geom_BSplineCurve(poles, curve.Knots(), curve.Multiplicities(), curve.Degree())


def fuselage_surface(fuse: "Fuselage", fuselage_tol: float = 1e-4) -> OuterSurface:
    """
    The B-rep of a fuselage's outer surface, in mm: AeroSandbox's surface itself, as a wing's "spline" surface is (see
    the module). For each piece of the outlines (between the corners where superellipses can have them: the axes, and
    the diagonals), one B-spline surface ruled between the cubic B-splines through the outlines' points at the same
    angle of `get_3D_coordinates()`, the same on every cross-section (1 degree apart as seen from the center of the
    sharpest superellipse, whose points are then evenly spread), closed by flat ends. So it is the straight surface
    between the cross-sections, also of blends of two superellipses (the pieces of `subdivide_sections()` between two
    shapes), within the splines' error between their points: its volume is `fuse.volume()` to about 1e-5 (2e-6 to 2e-5
    measured, 5e-9 for circles). A smooth
    loft is built from its straight pieces (`subdivide_sections()`), as the analyses see it. (Before 5.0, OpenCASCADE's
    loft of splines through each outline joined them by its own parameter: 2.3% less volume from a shape of 1.5 to
    8.) A pointed end (no width and no height) is a point of the surface; other cross-sections whose width or height is
    below `fuselage_tol` [m] are enlarged to it.
    """
    import copy

    from aerosandbox.geometry._common import numbers_only
    from aerosandbox.geometry.fuselage import _outline

    numbers_only(fuse, "The CAD of a fuselage")
    with optional_package("cad"):
        import cadquery  # noqa: F401
    if fuse.loft == "smooth" or fuse._curve is not None:
        from aerosandbox.geometry._loft import PIECES

        fuse = fuse.subdivide_sections(PIECES)

    # Where superellipses can have corners [deg]: a diamond (`shape=1`) on the axes, and a box on the diagonals.
    shapes = [float(s) for xsec in fuse.xsecs for s in xsec._terms()[0]]  # Of both superellipses of a blend
    corners = []
    if min(shapes) < 2:
        corners += [0, 90, 180, 270]
    if max(shapes) > 2:
        corners += [45, 135, 225, 315]
    corners = sorted(corners) or [0, 90, 180, 270]  # (Pieces that are open curves, also of an ellipse)
    corners.append(corners[0] + 360)
    # The angles of each piece: where the sharpest superellipse points in directions 1 degree apart
    sharpest = max(shapes)
    pieces = []
    for a, b in itertools.pairwise(corners):
        directions = onp.radians(onp.linspace(a, b, b - a + 1))
        d = onp.stack([onp.cos(directions), onp.sin(directions)], axis=1)
        d = d / onp.max(onp.abs(d), axis=1, keepdims=True)
        powers = onp.abs(d) ** (sharpest / 2)
        pieces.append((directions, onp.sign(d) * powers / onp.linalg.norm(powers, axis=1, keepdims=True)))

    n = len(fuse.xsecs)
    frames = fuse._compute_frames()
    curves: list[list] = [[] for _ in range(n)]
    points_at: dict[int, onp.ndarray] = {}
    for j, (xsec, yg, zg) in enumerate(zip(fuse.xsecs, *frames[1:])):
        height, width = float(xsec.height), float(xsec.width)
        center = 1000 * onp.asarray(xsec.xyz_c, dtype=float)
        if max(height, width) <= SHARP and j in (0, n - 1):  # A pointed end
            points_at[j] = center
            continue
        if height < fuselage_tol or width < fuselage_tol:  # Effectively a point: big enough to loft
            xsec = copy.deepcopy(xsec)
            xsec.height, xsec.width = max(height, fuselage_tol), max(width, fuselage_tol)
        terms = tuple([float(x) for x in t] for t in xsec._terms())
        for directions, (cosine, sine) in ((p[0], p[1].T) for p in pieces):
            y, z = _outline(terms, cosine, sine)
            points = center + 1000 * (onp.outer(y, onp.asarray(yg, float)) + onp.outer(z, onp.asarray(zg, float)))
            curves[j].append(_interpolated(points, directions))
    reference = next(j for j in range(n) if j not in points_at)
    for j, point in points_at.items():
        curves[j] = [_at_point(curve, point) for curve in curves[reference]]
    no_area = onp.array([j in points_at for j in range(n)])
    try:
        solid = _spline_solid(curves, list(range(n)), no_area)
    except _BRepError as error:
        raise _BRepError(f"Fuselage '{fuse.name}': {error}") from None
    return OuterSurface(solids=[solid], tolerance_mm=None)
