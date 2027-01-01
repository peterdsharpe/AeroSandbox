"""
The B-reps (CadQuery solids) of the outer surfaces of wings and fuselages, which `Airplane.generate_cadquery_geometry()`
and `aerosandbox.manufacturing` share: in mm, of the shape that they are given (the CAD of manufacturing is that of the
undeflected airplane, the shape that `mesh_body()` and `volume()` describe).

A wing's surface is `"faceted"`, ruled lofts of the polygons of its airfoils' own points, whose faces are AeroSandbox's
straight loft (`loft="straight"`) exactly, so that its volume is `wing.volume()`; or `"spline"`, ruled lofts of splines
through those points, smooth for CNC and molds, whose largest distance from the polygons is measured and returned. A
smooth loft is built from its straight pieces (`subdivide_sections()`), as the analyses see it.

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
        The largest distance [mm] of the surface from AeroSandbox's polygon loft (`Wing._skin_outlines()`): 0 for a
        faceted straight loft; for splines, measured in the planes of the cross-sections (see `wing_surface()`); None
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


def _loft(sections: list) -> "cq.Solid":
    """The ruled loft through wires, of which the first and the last may be points instead (a `cq.Vector`)."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex  # ty: ignore[missing-module-member]
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections  # ty: ignore[missing-module-member]

    builder = BRepOffsetAPI_ThruSections(True, True)
    for section in sections:
        if isinstance(section, cq.Vector):
            builder.AddVertex(BRepBuilderAPI_MakeVertex(section.toPnt()).Vertex())
        else:
            builder.AddWire(section.wrapped)
    builder.Build()
    return cq.Solid(builder.Shape())


def _ruled_solid(edges: list[list], lines: list[bool]) -> "cq.Solid":
    """
    The ruled loft of `_loft()` for a run of cross-sections whose first or last is a line, of a chord but no thickness
    (`lines`), where a solid ends in an edge: from the edges of each cross-section (from the trailing edge over the
    upper side, and one across the trailing edge, which a line has not), ruled faces between corresponding edges, a
    triangle from a trailing edge to the point of a line's, flat faces at the ends that are not lines, sewn into a solid.
    """
    import cadquery as cq

    faces = []
    for a, b in itertools.pairwise(edges):
        k = min(len(a), len(b))  # A line has no edge at its trailing edge
        faces += [cq.Face.makeRuledSurface(e, f) for e, f in zip(a[:k], b[:k])]
        if len(a) != len(b):
            edge, point = (a[k], b[0].startPoint()) if len(a) > k else (b[k], a[0].startPoint())
            faces.append(cq.Face.makeFromWires(cq.Wire.makePolygon([edge.startPoint(), edge.endPoint(), point], close=True)))
    faces += [cq.Face.makeFromWires(cq.Wire.assembleEdges(edges[j])) for j in (0, -1) if not lines[j]]
    return _solid_of(faces)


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


def _distance_to_polyline(samples: onp.ndarray, polyline: onp.ndarray) -> onp.ndarray:
    """The distance of each sample (n, 3) to a polyline (m, 3)."""
    a, b = polyline[:-1], polyline[1:]
    d = b - a
    t = onp.clip(onp.einsum("nmk,mk->nm", samples[:, None] - a, d) / onp.maximum(onp.sum(d * d, axis=1), 1e-300), 0, 1)
    return onp.min(onp.linalg.norm(samples[:, None] - (a + t[..., None] * d), axis=-1), axis=1)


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
        facets cut the curves by their chord error. "spline": ruled lofts of splines through those points (at the same x/c
        of all airfoils), as `Airplane.generate_cadquery_geometry()` builds them; the CAD program joins two splines by
        its own parameter (about the fraction of their length), not exactly at the same x/c between the points: on a
        straight wing from sd7037 to naca0012, 0.4% less volume than `volume()`. These differ from AeroSandbox's surface in three ways,
        which `tolerance_mm` measures together: the splines bulge between the points (about 0.01 mm on a chord of
        1 m with 200 points); a thickened trailing edge; and the splines lie in the planes of the cross-sections as
        given, where the skin of a symmetric wing whose root is on y = 0 is cut by that plane (see
        `Wing._skin_frames()`): with dihedral at the root, the spline root reaches past y = 0, by about half the root
        thickness times the sine of the dihedral, so that the two halves overlap there (6 mm on a 12% root of 1 m
        chord at 6 degrees, which is 1.2 mm from the skin). It is sampled along each spline in the planes of the cross-sections; between them, the
        ruled loft pairs the splines' points by their parameter, so its distance there can differ a little.
    minimum_airfoil_TE_thickness : float | None
        For "spline": the least thickness of a trailing edge, as a fraction of the chord; thinner ones are thickened,
        and reported (a loft of splines with a sharp trailing edge is often an invalid solid). None: 0.001. "faceted"
        thickens none: a sharp trailing edge is a corner of the polygons, where the faces are triangles.
    split_leading_edge : bool
        For "spline": whether to split each outline at the leading edge into an upper and a lower spline (see
        `Airplane.generate_cadquery_geometry()`).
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
        from aerosandbox.geometry.airplane import _divide_outlines

        minimum = 0.001 if minimum_airfoil_TE_thickness is None else minimum_airfoil_TE_thickness
        airfoils = []
        for xsec, flat in zip(wing.xsecs, no_area):
            af = xsec.airfoil
            if af.TE_thickness < minimum and not flat:  # (A section without area has no trailing edge to thicken)
                af = af.set_TE_thickness(thickness=minimum)
            airfoils.append(af)
        _report_thickening(wing, airfoils, result, measure)
        skin = None if result.tolerance_mm is None else 1000 * outlines

        def spline(points):
            vectors = [cq.Vector(*(1000 * float(x) for x in xyz)) for xyz in points]
            return cq.Edge.makeLine(*vectors) if len(vectors) == 2 else cq.Edge.makeSpline(vectors)

        wires, distances = [], [0.0]
        edge_lists: list = []  # Of each cross-section, its edges (a line's too), for `_ruled_solid()`
        for j, (xsec, outline, xg, _, zg) in enumerate(zip(wing.xsecs, _divide_outlines(airfoils, split_leading_edge), *wing._compute_frames())):
            parts = [xsec.xyz_le + xsec.chord * part @ onp.stack([xg, zg], axis=0) for part in outline]
            if no_area[j]:  # A point, where the loft ends in a vertex; or a line, its edges (see below)
                middle = onp.mean(outlines[:, j], axis=0)
                point = onp.max(onp.linalg.norm(outlines[:, j] - middle, axis=-1)) <= SHARP
                line = None if point or not split_leading_edge else [spline(part) for part in parts]  # (Else it doubles back)
                wires.append(cq.Vector(*(1000 * middle)) if point else line)
                edge_lists.append(line)
                continue
            edges = [spline(part) for part in parts]
            if skin is not None:  # How far each spline is from the skin's closed outline there [mm]
                outline_mm = onp.concatenate([skin[:, j], skin[:1, j]])
                for part, edge in zip(parts, edges):
                    start, end = edge._bounds()
                    samples = onp.array(
                        [edge.positionAt(t, mode="parameter").toTuple() for t in onp.linspace(start, end, 10 * len(part))]
                    )
                    distances.append(float(onp.max(_distance_to_polyline(samples, outline_mm))))
            if not onp.allclose(parts[0][0], parts[-1][-1], rtol=0, atol=1e-9):
                edges.append(cq.Edge.makeLine(edges[-1].endPoint(), edges[0].startPoint()))
            wires.append(cq.Wire.assembleEdges(edges))
            edge_lists.append(edges)
        if skin is not None:
            result.tolerance_mm = max(distances)
    points = 1000 * outlines  # [mm]
    solids = []
    for group in _groups(wing, no_area):
        if onp.all(no_area[group]):  # A plate, of no thickness: no solid, but its sheet
            result.flat.append((group[0], group[-1]))
            solids.append(_sheet(points[:, group]))
        elif surface == "spline" and all(isinstance(wires[j], (cq.Wire, cq.Vector)) for j in group):
            solids.append(_loft([wires[j] for j in group]).clean())
        elif surface == "spline" and all(isinstance(wires[j], (cq.Wire, list)) for j in group):  # An end at a line
            solids.append(_ruled_solid([edge_lists[j] for j in group], [isinstance(wires[j], list) for j in group]))
        else:
            try:
                solids.append(_faceted_solid(points[:, group], no_area[group]))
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


def fuselage_surface(fuse: "Fuselage", fuselage_tol: float = 1e-4) -> OuterSurface:
    """
    The B-rep of a fuselage's outer surface, in mm: a ruled loft of splines through points of its superellipses, 2
    degrees apart seen from the center, split at their corners (see `Airplane.generate_cadquery_geometry()`).
    A pointed end (no width and no height) is a vertex, where the loft ends; other cross-sections whose width or height
    is below `fuselage_tol` [m] are enlarged to it.
    """
    import copy

    import aerosandbox.numpy as np
    from aerosandbox.geometry._common import numbers_only

    numbers_only(fuse, "The CAD of a fuselage")
    with optional_package("cad"):
        import cadquery as cq

    def spline(points):
        return cq.Edge.makeSpline([cq.Vector(*(1000 * float(x) for x in xyz)) for xyz in points])

    # Where superellipses can have corners [deg]: a diamond (`shape=1`) on the axes, and a box on the diagonals.
    # A loft needs the same edges at all cross-sections.
    shapes = [xsec.shape for xsec in fuse.xsecs]
    corners = []
    if min(shapes) < 2:
        corners += [0, 90, 180, 270]
    if max(shapes) > 2:
        corners += [45, 135, 225, 315]
    corners = sorted(corners) or [90]
    corners.append(corners[0] + 360)

    xsec_wires = []
    for j, (xsec, yg, zg) in enumerate(zip(fuse.xsecs, *fuse._compute_frames()[1:])):
        height, width = float(xsec.height), float(xsec.width)
        if max(height, width) <= SHARP and j in (0, len(fuse.xsecs) - 1):  # A pointed end
            xsec_wires.append(cq.Vector(*(1000 * onp.asarray(xsec.xyz_c, dtype=float))))
            continue
        if height < fuselage_tol or width < fuselage_tol:  # Effectively a point: big enough to loft
            xsec = copy.deepcopy(xsec)
            xsec.height, xsec.width = max(height, fuselage_tol), max(width, fuselage_tol)

        # The points are 2 degrees apart, seen from the center. (With equal steps of the `theta` in
        # `get_3D_coordinates()`, almost all would be at the corners of a box.)
        edges = []
        for a, b in itertools.pairwise(corners):
            angles = np.linspace(a, b, (b - a) // 2 + 1)
            yz = np.stack([np.cosd(angles), np.sind(angles)], axis=1)
            yz = yz / np.max(np.abs(yz), axis=1, keepdims=True)
            radius = np.sum(np.abs(yz) ** xsec.shape, axis=1) ** (-1 / xsec.shape)
            yz = yz * radius[:, None] * np.array([xsec.width, xsec.height]) / 2
            edges.append(spline(xsec.xyz_c + yz @ np.stack([yg, zg], axis=0)))
        xsec_wires.append(cq.Wire.assembleEdges(edges))

    return OuterSurface(solids=[_loft(xsec_wires).clean()], tolerance_mm=None)
