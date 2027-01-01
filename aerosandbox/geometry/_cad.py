"""
The B-reps (CadQuery solids) of the outer surfaces of wings and fuselages, which `Airplane.generate_cadquery_geometry()`
and `aerosandbox.manufacturing` share: in mm, of the shape that they are given (the CAD of manufacturing is that of the
undeflected airplane, the shape that `mesh_body()` and `volume()` describe).

A wing's surface is `"faceted"`, ruled lofts of the polygons of its airfoils' own points, whose faces are AeroSandbox's
straight loft (`loft="straight"`) exactly, so that its volume is `wing.volume()`; or `"spline"`, ruled lofts of splines
through those points, smooth for CNC and molds, whose largest distance from the polygons is measured and returned. A
smooth loft is built from its straight pieces (`subdivide_sections()`), as the analyses see it.

Mirror images are mirrored geometry (`Shape.mirror()`), never a mirrored `Location`, which makes an inside-out solid.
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
    """

    solids: list = field(default_factory=list)
    tolerance_mm: float | None = 0.0
    thickened: list[ThickenedEdge] = field(default_factory=list)
    volume_change_mm3: float | None = 0.0


def adaptive_volume(shape: "cq.Shape", tolerance: float = 1e-9) -> float:
    """The volume of a B-rep by OpenCASCADE's adaptive integration to this relative tolerance (`Shape.Volume()` is not
    accurate enough for lofts)."""
    with optional_package("cad"):
        from OCP.BRepGProp import BRepGProp  # ty: ignore[missing-module-member]
        from OCP.GProp import GProp_GProps  # ty: ignore[missing-module-member]

    properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, properties, tolerance)
    return properties.Mass()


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

    if surface == "spline":
        from aerosandbox.geometry.airplane import _divide_outlines

        minimum = 0.001 if minimum_airfoil_TE_thickness is None else minimum_airfoil_TE_thickness
        airfoils = []
        for xsec in wing.xsecs:
            af = xsec.airfoil
            if af.TE_thickness < minimum:
                af = af.set_TE_thickness(thickness=minimum)
            airfoils.append(af)
        _report_thickening(wing, airfoils, result, measure)
        skin = None if result.tolerance_mm is None else 1000 * onp.array(wing._skin_outlines()[0], dtype=float)

        def spline(points):
            vectors = [cq.Vector(*(1000 * float(x) for x in xyz)) for xyz in points]
            return cq.Edge.makeLine(*vectors) if len(vectors) == 2 else cq.Edge.makeSpline(vectors)

        wires, distances = [], [0.0]
        outlines = _divide_outlines(airfoils, split_leading_edge)
        for j, (xsec, outline, xg, _, zg) in enumerate(zip(wing.xsecs, outlines, *wing._compute_frames())):
            # Pointed tips are enlarged to a tiny chord, to avoid a degenerate face there.
            # (The chord is negative if a deflected trailing edge is ahead of the nose.)
            chord = xsec.chord if onp.abs(xsec.chord) > 1e-4 else 1e-4
            parts = [xsec.xyz_le + chord * part @ onp.stack([xg, zg], axis=0) for part in outline]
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
        if skin is not None:
            result.tolerance_mm = max(distances)
    else:
        points = 1000 * onp.array(wing._skin_outlines()[0], dtype=float)  # (point, xsec, xyz) [mm]

    # Where the wing has a step (e.g., in chord, or at the end of a deflected control surface), it is divided into solids
    # that touch each other. (Fusing them into one is not robust, as their end faces almost coincide.)
    groups = [[0]]
    for i in range(len(wing.xsecs) - 1):
        if wing._section_has_span(i):
            groups[-1].append(i + 1)
        else:
            groups.append([i + 1])
    if surface == "spline":
        solids = [cq.Solid.makeLoft([wires[j] for j in group], ruled=True).clean() for group in groups if len(group) > 1]
    else:
        solids = [_faceted_solid(points[:, group]) for group in groups if len(group) > 1]
    part = solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
    result.solids = [part, part.mirror("XZ")] if wing.symmetric else [part]
    return result


def _faceted_solid(points: onp.ndarray) -> "cq.Solid":
    """
    The solid of the straight loft of closed outlines (point, xsec, xyz) [mm]: a ruled face between each two
    corresponding edges (a triangle where an edge has no length, as at a sharp trailing edge) and flat end faces.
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
        keep = ~same(points[:, j], onp.roll(points[:, j], -1, axis=0))
        faces.append(cq.Face.makeFromWires(cq.Wire.makePolygon([vectors[j][k] for k in onp.flatnonzero(keep)], close=True)))
    solid = cq.Solid.makeSolid(cq.Shell.makeShell(faces))
    return solid if adaptive_volume(solid, 1e-3) > 0 else cq.Solid(solid.wrapped.Reversed())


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
    Cross-sections whose width or height is below `fuselage_tol` [m] are enlarged to it.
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
    for xsec, yg, zg in zip(fuse.xsecs, *fuse._compute_frames()[1:]):
        height, width = float(xsec.height), float(xsec.width)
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

    return OuterSurface(solids=[cq.Solid.makeLoft(xsec_wires, ruled=True).clean()], tolerance_mm=None)
