"""
The consistency checks of a design's parts: `mfg.check(airplane)` says where its parts don't fit its own model, and by
how much, so that its CAD and drawings are exact (see the definition of "exact" in `aerosandbox.geometry._cad`).

The checks, each a `Finding.check`:

- "valid geometry": the outlines of flat parts and flat patterns are valid polygons, not self-crossing; sizes and
  volumes are positive; and where CadQuery is installed, each part's B-rep is a valid solid of positive volume. A
  wing's airfoils have sides that don't cross (where the lower side lies above the upper one, a wing has no inside),
  and where a wing has no thickness (a plate or a sail), it has no solid: its CAD is a sheet there.
- "tolerance": the wings' outer surfaces against AeroSandbox's own (the polygon loft): a spline surface's measured
  distance, a smooth loft's straight pieces' distance from its curves, against the limit; and each trailing edge that a
  spline surface thickens, with its size, place and change of volume.
- "inside the skin": every part of a wing's structure (a `mfg.WingStructure`'s parts, and parts of its kinds hung in a
  wing's `parts`) lies inside its wing's surface, within the tolerance that `WingStructure` states for its kind.
  A rib's jig tabs (`mfg.JigTabs`) exist only while it stands on the building board, and come off before covering:
  they are checked against what is there during the build (the board, the jigs of `mfg.jigs`, other ribs, caps),
  never against the surface, covers, films or skins; nor are the jigs used with them on the board (rails, incidence
  gauges, web squares); nor are the jigs that build a half (those, and cradles) against those that join the halves once
  the tabs are off (rests, the dihedral gauge, tip stands), nor one set of them (placed once, which builds one half at
  a time) against the other half's parts (mirror images).
- "interference": no two parts overlap, by their bounding boxes, then the volume and depth of each overlap (by
  manifold3d). Every pair is measured, those meant to touch (`mfg.TOUCHING`) too: within 0.001 mm plus what their
  kinds may reach by `WingStructure`'s stated tolerances, an overlap is a contact. A control surface with
  `deflection_limits_deg` is turned to both, or only as far as those of the other surfaces on its hinge allow: its
  parts split by `mfg.ControlSurfaceSplit` against the fixed parts of its structure, and its outer surface (aft of its
  hinge line) against the other parts of the airplane that it clears at rest (fuselages, booms, other wings, the other
  half of its wing, turned with it).
- "sizing model": each wing's faceted B-rep (CadQuery) at its cross-sections against `wing.section_at()`, and its
  volume against `wing.volume()`; each part's thickness (and a strip's or rod's section) against its stock's, and the
  length of stock that a strip, rod or tube takes against a length of it as sold (`mfg.nest()` raises for it); and each
  rib's split at a control surface's hinge against the airplane's wing's `ControlSurface` there, on both sides, and
  the spars at the hinge, at their ends, against it too, and their thickness between their sections.
- "can't be cut": each part cut from a sheet is no narrower than the sheet is thick (its outline's widest inscribed
  circle, against its stock's thickness); change the design where it is.
- "too thin": each part of a stock with a `min_wall` (printed or molded) is nowhere thinner than that: its thickness
  inward from the middle of each triangle of its mesh, to the opposite side.
- "structure's wing": a structure placed for a wing (`mfg.WingStructure`) keeps building for that wing as it was
  placed, also where its wing was replaced on a placed airplane; where the airplane's wing at its place differs, by
  how much.
- "film bridges": where a `mfg.Film` covers a hollow (concave) stretch of a side, at each rib (at each cross-section
  of the wing, if the structure has no ribs), the film bridges it, so that the wing flies a shape other than the
  design's: each such stretch, from where the film leaves the surface to where it meets it again, with the depth of
  the gap under the straight film, deepest first, where it is deeper than `tolerance_mm`. Each is found on the rib's
  piece nearest its deepest point. To design them away, see `KulfanAirfoil.curvature()`.

Sizes in the messages and in `Finding.amount` are in mm (areas in mm^2, volumes in mm^3); the design is in m. A check
never changes the design.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
from dataclasses import dataclass
from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as onp

from aerosandbox._findings import Finding as Finding, _MfgCheck as _Check  # One type of finding, with `asb.review()`

if TYPE_CHECKING:
    from aerosandbox.geometry._cad import _Surface
    from aerosandbox.geometry.airplane import Airplane
    from aerosandbox.geometry.parts import Volume
    from aerosandbox.geometry.wing import Wing
    from aerosandbox.manufacturing.wing_structure import WingStructure

_SAME = 1e-6  # Sizes closer than this [m] (0.001 mm) are the same (judged: rounding of the B-rep and the cuts)
_SAME_VOLUME = 1e-6  # Relative difference of volumes that are the same (judged: OCC's adaptive integration)
_THIN = 1e-6  # Overlaps thinner than this [m] (2 x volume / surface) are contacts (judged: float32 rounding of the meshes)
_CHUNK = 2000  # Points, rays or triangles at a time (a signed distance, a thickness), to bound the memory
_STRUCTURE = ("rib", "spar_cap", "shear_web", "skin", "film", "leading_edge", "trailing_edge", "spar", "hinge_spar")
_COVERS = ("skin", "film")  # Put on after the ribs come off the building board, and their jig tabs with it
_ON_THE_BOARD = ("rail", "incidence_gauge", "web_square")  # Jigs of `mfg.jigs` used there, before the covers
_BUILDING = (*_ON_THE_BOARD, "cradle")  # The jigs of `mfg.jigs` that build a half on its tabs
_JOINING = ("rest", "dihedral_gauge", "tip_stand")  # And those that hold the halves once the tabs are off

CHECKS = get_args(_Check)
"""The names of the checks, as in `Finding.check`."""


class Findings(list[Finding]):
    """
    The findings of `mfg.check()`, a list of `Finding`s.

    Experimental: its names, arguments and results may change in any 5.x release.

    Attributes
    ----------
    skipped : list[str]
        The checks that did not run, and why (an optional package that is not installed).
    """

    def __init__(self, findings: Iterable[Finding] = (), skipped: Iterable[str] = ()):
        super().__init__(findings)
        self.skipped: list[str] = list(skipped)

    def raise_if_any(self) -> None:
        """Raise a `ValueError` that lists the findings, if there are any."""
        if self:
            lines = "\n".join(f"- {finding}" for finding in self)
            raise ValueError(f"`mfg.check()` found {len(self)} problem{'s' if len(self) > 1 else ''}:\n{lines}")

    def __repr__(self) -> str:
        return f"Findings({list.__repr__(self)}, skipped={self.skipped!r})"


def check(
    airplane: "Airplane",
    surface: _Surface = "faceted",
    tolerance_mm: float = 0.05,
) -> Findings:
    """
    Check that the parts of an airplane fit its own model, and say where they don't, by how much (see the module).

    The checks of B-reps need CadQuery, and those of overlaps manifold3d (`pip install "aerosandbox[cad]"`); without them,
    they are listed in `Findings.skipped`.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    airplane : Airplane
        The airplane, numbers of one airplane (after a solve, `sol(airplane)`).
    surface : Literal["faceted", "spline"]
        The wings' outer surface of its CAD (see `mfg.export_step()`): "faceted" is AeroSandbox's straight loft exactly;
        "spline" is measured against it, and its thickened trailing edges are listed.
    tolerance_mm : float
        The limit of a surface's distance from AeroSandbox's own [mm]: a spline surface's, or a smooth loft's straight
        pieces' from its curves; and the depth of a hollow that a film bridges.

    Returns
    -------
    Findings
        A list of `Finding`s, empty if all is well; `raise_if_any()` raises an error that lists them. A film over a
        hollow deeper than `tolerance_mm` is a finding: the wing would fly another shape than the design's.

    Examples
    --------
    >>> mfg.check(airplane).raise_if_any()
    """
    from aerosandbox.manufacturing.outputs.cad import _check, _names
    from aerosandbox.manufacturing.wing_structure import ControlSurfaceSplit

    volumes = list(_check(airplane, "`mfg.check()`"))
    if surface not in ("faceted", "spline"):
        raise ValueError(f'`surface` must be "faceted" or "spline", not {surface!r}.')
    placed = airplane._placed()
    wings = list(placed.wings)
    structures = [part for part in placed.parts if hasattr(part, "_placed_volumes")]
    names = _names(volumes)
    has_cad = importlib.util.find_spec("cadquery") is not None
    has_manifold = importlib.util.find_spec("manifold3d") is not None
    skipped = []
    if not has_cad:
        skipped.append('the B-reps (valid solids, cuts and volumes of the wings, spline surfaces): needs CadQuery, pip install "aerosandbox[cad]"')
    if not has_manifold:
        skipped.append('the volumes of overlaps: needs manifold3d, pip install "aerosandbox[cad]"')

    out: list[Finding] = []
    _wing_sections(wings, out)
    invalid = _valid_geometry(volumes, names, has_cad, out)
    _tolerances(wings, surface, tolerance_mm, has_cad, out)
    good = [(v, n) for i, (v, n) in enumerate(zip(volumes, names)) if i not in invalid]
    broken = {names[i] for i in invalid}
    judged = []  # (part, name, its wing, its jig tabs' outlines) for the check of the skin
    tabbed: dict[str, list] = {}  # A rib's name -> the outlines of the jig tabs it has, which come off before covering
    ruled: dict[tuple[str, int], float] = {}  # Covers' departures from ribs' insets (`_ruled_departure()`) [m]
    bridges: list[Finding] = []
    splits: dict[tuple[int, str], Any] = {}  # The splits of control surfaces, by their wing's id and their name
    for structure in structures:
        wing = _structure_wing(structure, wings, out)
        if wing is not None:
            splits.update(((id(wing), s.name), s) for s in structure.items if isinstance(s, ControlSurfaceSplit))
            own = list(structure._placed_volumes())
            bridges += _film_bridges(structure, wing, own, _names(own), tolerance_mm)
            tabs = [item.tabs for item in structure.items if getattr(item, "tabs", None) is not None]
            outlines = [_tab_outlines(v, wing, tabs) if tabs and v.group == "rib" else [] for v in own]  # Once each
            judged += [(v, n, wing, o) for v, n, o in zip(own, _names(own), outlines) if n not in broken]
            _splits(structure, wing, out)
            if has_manifold:
                _travel(structure, wing, out)
            has = _has_tabs(own, outlines)
            _tab_heights(structure, own, outlines, has, out)
            tabbed.update((n, kept) for n, o, h in zip(_names(own), outlines, has) if (kept := [x for x, y in zip(o, h) if y]))
            ruled.update(_ruled_departure(structure))
    _inside(judged + [(v, n, w, []) for v, n, w in _in_wings(airplane, good, wings)], out)
    if has_manifold:
        _outer_travel(wings, list(placed.fuselages), splits, out)
        _interference(good, out, {n: o for n, o in tabbed.items() if n not in broken}, ruled)
    _stock_sizes(good, out)
    _walls(good, out)
    _cut_widths(good, out)
    if has_cad:
        _sections_and_volumes(wings, out)
    out += sorted(bridges, key=lambda finding: -finding.amount)
    return Findings(out, skipped)


##### Valid geometry


def _polygon_problem(outline, holes) -> tuple[str, float] | None:
    """Why a polygon (outline, holes) is not valid, and the area [m^2] where it differs from its valid form, or None."""
    import shapely

    polygon = shapely.Polygon(outline, holes)
    if polygon.is_valid:
        return None
    reason = shapely.is_valid_reason(polygon)
    rings = [onp.asarray(outline, dtype=float), *(onp.asarray(h, dtype=float) for h in holes)]
    signed = [0.5 * float(onp.sum(r[:, 0] * onp.roll(r[:, 1], -1) - onp.roll(r[:, 0], -1) * r[:, 1])) for r in rings]
    area = abs(signed[0]) - sum(abs(s) for s in signed[1:])
    return reason, abs(float(shapely.make_valid(polygon).area) - area)


def _sizes(shape) -> dict[str, float]:
    """The sizes of a shape that must be positive [m]."""
    sizes = {}
    for name in ("size", "semi_axes", "section"):
        value = getattr(shape, name, None)
        if value is not None:
            for k, x in enumerate(onp.atleast_1d(onp.asarray(value, dtype=float))):
                sizes[f"{name}[{k}]" if onp.ndim(value) else name] = float(x)
    for name in ("radius", "length", "thickness"):
        value = getattr(shape, name, None)
        if value is not None and not callable(value):
            sizes[name] = float(value)
    return sizes


def _valid_geometry(volumes, names, has_cad: bool, out: list) -> set[int]:
    """Check each part's polygons, sizes, volume and B-rep; return the indices of parts whose geometry is broken."""
    from aerosandbox.geometry.part_shapes import Extrusion, FormedSheet

    broken = set()
    given = set(names)
    for i, (volume, name) in enumerate(zip(volumes, names)):
        shape = volume.shape
        add = lambda what, amount, unit: out.append(Finding(name, "valid geometry", what, amount, unit))  # noqa: E731
        flat = shape.flat if isinstance(shape, FormedSheet) else shape
        if isinstance(flat, Extrusion):
            problem = _polygon_problem(flat.outline, flat.holes)
            if problem is not None:
                where = "flat pattern" if flat is not shape else "outline"
                add(f"its {where} is not a valid polygon ({problem[0]} [m]): {1e6 * problem[1]:.3f} mm^2 differ from its valid form",
                    1e6 * problem[1], "mm^2")  # fmt: skip
                broken.add(i)
                continue
        bad = {k: x for k, x in _sizes(shape).items() if not x > 0}
        for k, x in bad.items():
            add(f"its {k} is {1e3 * x:.3f} mm, not positive", 1e3 * x, "mm")
        size = float(volume.volume())
        if not size > 0:
            add(f"its volume is {1e9 * size:.3f} mm^3, not positive", 1e9 * size, "mm^3")
        if bad or not size > 0:
            broken.add(i)
            continue
        twin = volume._axes is not None and onp.linalg.det(onp.asarray(volume._axes, dtype=float)) < 0
        if has_cad and not (twin and name.removesuffix(" (mirror)") in given):  # A twin's B-rep is a mirror image
            from aerosandbox.geometry._cad import adaptive_volume
            from aerosandbox.manufacturing.outputs.cad import _volume_solid

            solid = _volume_solid(volume)
            solid_volume = adaptive_volume(solid, 1e-6)
            if not solid.isValid():
                add(f"its B-rep is not a valid solid (OpenCASCADE's check), of {solid_volume:.3f} mm^3", solid_volume, "mm^3")
            elif not solid_volume > 0:
                add(f"its B-rep's volume is {solid_volume:.3f} mm^3, not positive", solid_volume, "mm^3")
    return broken


def _brep(wing: "Wing", surface: _Surface, out: list, measure: bool) -> Any:
    """The wing's outer surface (`_cad.wing_surface()`), or None where OpenCASCADE can't build it, which is a finding."""
    from OCP.Standard import Standard_Failure  # ty: ignore[missing-module-member]

    from aerosandbox.geometry import _cad

    try:
        return _cad.wing_surface(wing, surface, measure=measure)
    except (Standard_Failure, _cad._BRepError) as error:
        out.append(Finding(wing.name or "wing", "valid geometry",
                           f"OpenCASCADE can't build its {surface} B-rep ({type(error).__name__}: {error})", 0.0, "mm"))  # fmt: skip
        return None


def _wing_sections(wings: list, out: list) -> None:
    """Each wing's cross-sections whose airfoil's sides cross in the shape as drawn (`_drawn_crossing()`) by more than
    `_SAME` (the deepest crossing, one finding for a wing); where a wing has no thickness, so no solid; and where it
    narrows to a neck, by the analyses' rule (`airfoil_stack._necks()`)."""
    from aerosandbox.geometry import _cad
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _crossing_text

    for wing in wings:
        name = wing.name or "wing"
        drawn: dict[int, Any] = {}  # Of each airfoil, once
        for xsec in wing.xsecs:
            if id(xsec.airfoil) not in drawn:
                drawn[id(xsec.airfoil)] = _drawn_crossing(xsec.airfoil)
        crossings = [(cross, j) for j, xsec in enumerate(wing.xsecs)
                     if (cross := drawn[id(xsec.airfoil)]) is not None and cross.depth * abs(float(xsec.chord)) > _SAME]  # fmt: skip
        if crossings:  # The deepest, in mm
            cross, j = max(crossings, key=lambda c: c[0].depth * abs(float(wing.xsecs[c[1]].chord)))
            mm = 1e3 * cross.depth * abs(float(wing.xsecs[j].chord))
            where = ", ".join(str(k) for _, k in crossings)
            out.append(Finding(name, "valid geometry",
                               f"the sides of its airfoil '{wing.xsecs[j].airfoil.name}' cross (at cross-section"
                               f"{'s' if len(crossings) > 1 else ''} {where}): the lower side lies above the upper one "
                               f"{_crossing_text(cross, f'{mm:.3f} mm at cross-section {j}')}, so the wing has no inside "
                               f"there. Change the airfoil (for a `KulfanAirfoil` in an optimization, keep `sides_apart() > 0`)",
                               mm, "mm"))  # fmt: skip
        runs = _cad.flat_runs(wing)
        if runs:
            out.append(Finding(name, "valid geometry", _cad.flat_text(runs), 0.0, "mm"))
        necks = _necks(wing)
        if necks:
            texts = []
            for neck in necks:
                where = f"cross-section{'s' * (len(neck.station) > 1)} {', '.join(map(str, neck.station))}"
                beside = (f"where it meets its mirror image, beside parts of it {1e3 * neck.before:.1f} mm thick" if neck.at_root
                          else f"between parts of it {1e3 * neck.before:.1f} and {1e3 * neck.after:.1f} mm thick")  # fmt: skip
                texts.append(f"a chord of {1e3 * neck.chord:.3f} mm at {where}, {beside}")
            out.append(Finding(name, "valid geometry", f"it narrows to {'; and to '.join(texts)}: a neck, not a wing, "
                                                      "which can't carry the loads of the parts beside it. Give it a chord of "
                                                      "at least the thickness beside it",
                               1e3 * min(neck.chord for neck in necks), "mm"))  # fmt: skip


def _drawn_crossing(airfoil) -> Any:
    """
    Where the sides of an airfoil cross in the shape as drawn, which the CAD builds (a `kulfan_airfoil._Crossing`), or
    None: of a `KulfanAirfoil`, its own shape, exactly (`kulfan_airfoil._thickness_of_values()`); of coordinates, the
    thickness of the one surface (`_chart`), its sides at the same x/c, at their points and 7 between each two. Any crossing beyond
    rounding (1e-9 of the chord): what gets built needs no tolerance of a fit, as the analyses' 0.1% of the chord is
    (0.05% of a 5 m root is 2.5 mm), so `_wing_sections()` reports those deeper than `_SAME`. Sides that lie on each
    other, as of a sail or a flat plate, don't cross.
    """
    import aerosandbox.numpy as np
    from aerosandbox.geometry.airfoil import KulfanAirfoil
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _crossing, _thickness_of_values

    if isinstance(airfoil, KulfanAirfoil):
        parameters = [np.get_value(x) for x in airfoil._shape_arrays()]
        return _crossing(*_thickness_of_values(*parameters, airfoil.N1, airfoil.N2), 1e-9)
    coordinates = getattr(airfoil, "coordinates", None)
    if coordinates is None:
        return None
    from aerosandbox.geometry import _chart

    chart = _chart.chart_of(airfoil)
    knots = onp.union1d(chart.knots(0), chart.knots(1))
    a = onp.append((knots[:-1, None] + onp.linspace(0, 1, 9)[None, :-1] * onp.diff(knots)[:, None]).ravel()[1:], onp.pi)
    (x, upper, _, _), (_, lower, _, _) = (chart.evaluate(side, a) for side in (0, 1))
    return _crossing(onp.asarray(x, dtype=float), onp.asarray(upper, dtype=float) - onp.asarray(lower, dtype=float), 1e-9)


def _necks(wing: "Wing") -> list:
    """Where a wing narrows to a neck, by the analyses' rule (`airfoil_stack._necks()`, with the largest thickness of
    each airfoil's Kulfan shape, as the analyses take it)."""
    from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _necks as necks_of
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _kulfan_shape, _thickness_of_values

    n = len(wing.xsecs)
    if n < 2:
        return []
    largest: dict[int, float] = {}
    for xsec in wing.xsecs:
        if id(xsec.airfoil) not in largest:
            kulfan = _kulfan_shape(xsec.airfoil)
            thickness = onp.nan if kulfan is None else _thickness_of_values(*kulfan._shape_arrays(), kulfan.N1, kulfan.N2)[1]
            largest[id(xsec.airfoil)] = float(onp.max(thickness))
    chords = onp.array([float(xsec.chord) for xsec in wing.xsecs])
    ys = onp.array([float(xsec.xyz_le[1]) for xsec in wing.xsecs])
    thickness = chords * onp.array([largest[id(xsec.airfoil)] for xsec in wing.xsecs])
    return necks_of(chords, ys, thickness, [bool(wing._section_has_span(i)) for i in range(n - 1)], bool(wing.symmetric))


##### Tolerances of "exact"


def _tolerances(wings: list, surface: _Surface, tolerance_mm: float, has_cad: bool, out: list) -> None:
    for wing in wings:
        name = wing.name or "wing"
        smooth = wing._curve is not None
        if smooth:  # Its straight pieces, which the CAD lofts, against its curves: at the middle of each ruling
            skin = onp.asarray(wing._skin_outlines()[0], dtype=float)
            middle = ((skin[:, :-1] + skin[:, 1:]) / 2).reshape(-1, 3)
            distance = 1e3 * float(onp.max(onp.abs(_distances(wing, middle))))
            if distance > tolerance_mm:
                out.append(Finding(name, "tolerance",
                                   f"its straight pieces lie up to {distance:.3f} mm from its smooth loft's curves (limit "
                                   f"{tolerance_mm:.3f} mm): give it more pieces", distance, "mm"))  # fmt: skip
        if surface != "spline" or not has_cad:
            continue
        from aerosandbox.geometry import _cad

        result = _brep(wing, "spline", out, measure=True)
        if result is None:
            continue
        if result.tolerance_mm is not None and result.tolerance_mm > tolerance_mm:
            out.append(Finding(name, "tolerance",
                               f"its spline surface lies up to {result.tolerance_mm:.3f} mm from its polygon loft (limit "
                               f"{tolerance_mm:.3f} mm)", result.tolerance_mm, "mm"))  # fmt: skip
        change = result.volume_change_mm3
        for edge in result.thickened:
            point = ", ".join(f"{x:.1f}" for x in edge.point_mm)
            out.append(Finding(name, "tolerance",
                               f"its spline surface thickens the trailing edge of cross-section {edge.xsec} by "
                               f"{edge.added_mm:.3f} mm, at ({point}) mm"
                               + ("" if change is None else f"; all thickened edges add {change:.1f} mm^3 to a half"),
                               edge.added_mm, "mm"))  # fmt: skip


##### Inside the skin


def _distances(body, points: onp.ndarray) -> onp.ndarray:
    """`body.signed_distance(points)` [m], in chunks."""
    if len(points) == 0:
        return onp.zeros(0)
    return onp.concatenate(
        [onp.asarray(body.signed_distance(chunk), dtype=float) for chunk in onp.array_split(points, -(-len(points) // _CHUNK))]
    )


def _pose_axes(frame) -> tuple[onp.ndarray, onp.ndarray]:
    pose = frame._pose(None)
    return onp.asarray(pose.xyz, dtype=float), (onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float))


def _planar_rings(volume: "Volume") -> list[onp.ndarray] | None:
    """The rings of a flat part's faces, or of a formed sheet's ends and stations, each in one plane, in airplane axes;
    None for other shapes."""
    from aerosandbox.geometry.part_shapes import Extrusion, FormedSheet

    shape = volume.shape
    if isinstance(shape, Extrusion):
        outline = onp.asarray(shape.outline, dtype=float)
        rings = [onp.column_stack([outline, onp.full(len(outline), z)]) for z in (-shape.thickness / 2, shape.thickness / 2)]
    elif isinstance(shape, FormedSheet):
        rings = list(onp.asarray(shape._rings(), dtype=float))
    else:
        return None
    xyz = onp.zeros(3) if volume._xyz is None else onp.asarray(volume._xyz, dtype=float)
    axes = onp.eye(3) if volume._axes is None else onp.asarray(volume._axes, dtype=float)
    return [xyz + ring @ axes.T for ring in rings]


def _outside_of_sections(wing: "Wing", rings: list[onp.ndarray], kept: onp.ndarray | None = None) -> float | None:
    """
    How far the points of rings, each in one plane, lie outside the wing's exact sections in those planes
    (`section_at(plane=...)`), measured in the planes [m], of the points that `kept` (one per point of each ring) keeps;
    None where a ring is not planar or a plane misses the wing.
    """
    import shapely

    worst = -onp.inf
    for ring in rings:
        if wing.symmetric and onp.mean(ring[:, 1]) * wing._side() < 0:  # The mirror image's
            ring = ring * onp.array([1.0, -1.0, 1.0])
        center = onp.mean(ring, axis=0)
        _, size, directions = onp.linalg.svd(ring - center)
        normal = directions[-1]
        if size[-1] > _SAME * onp.sqrt(len(ring)):
            return None
        try:
            polygon, frame = wing.section_at(plane=(center, normal))
        except ValueError:
            return None
        origin, axes = _pose_axes(frame)
        uv = ((ring - origin) @ axes)[:, [0, 2]]
        section = shapely.Polygon(onp.asarray(polygon.coordinates, dtype=float))
        apart = shapely.distance(shapely.points(uv), section.exterior)
        inside = shapely.contains_xy(section, uv[:, 0], uv[:, 1])
        signed = onp.where(inside, -apart, apart)
        worst = max(worst, float(onp.max(signed if kept is None else onp.where(kept, signed, -onp.inf))))
    return worst


def _tab_outlines(volume: "Volume", wing: "Wing", tabs: list) -> list:
    """
    The outlines of a rib's jig tabs (`mfg.JigTabs`), as (its `JigTabs`, its x/c, a shapely polygon in the rib's own
    axes' (x, y), and the x of its center line there): each tab's strip of the chord, from below the
    board up to the section's mean line, as `WingStructure` cuts it; [] for other shapes.
    """
    import shapely

    from aerosandbox.geometry.part_shapes import Extrusion

    if not isinstance(volume.shape, Extrusion):
        return []
    xyz = onp.zeros(3) if volume._xyz is None else onp.asarray(volume._xyz, dtype=float)
    axes = onp.eye(3) if volume._axes is None else onp.asarray(volume._axes, dtype=float)
    flip = onp.array([1.0, -1.0, 1.0]) if wing.symmetric and xyz[1] * wing._side() < 0 else onp.ones(3)  # A mirror image
    try:
        polygon, frame = wing.section_at(plane=(xyz * flip, axes[:, 2] * flip))
    except ValueError:
        return []
    origin, frame_axes = _pose_axes(frame)
    section = onp.asarray(polygon.coordinates, dtype=float)
    chord = float(onp.ptp(section[:, 0]))
    out = []
    for tab in tabs:
        for x in tab.x_over_c:
            u = x * chord
            cut = shapely.Polygon(section).intersection(shapely.LineString([(u, -1e3), (u, 1e3)]))
            if cut.is_empty:
                continue
            top = (cut.bounds[1] + cut.bounds[3]) / 2
            w = tab.width / 2 + _SAME
            corners = onp.array([(u - w, top - 1e3), (u + w, top - 1e3), (u + w, top), (u - w, top), (u, top)])
            points = (origin + corners[:, :1] * frame_axes[:, 0] + corners[:, 1:] * frame_axes[:, 2]) * flip
            local = ((points - xyz) @ axes)[:, :2]
            out.append((tab, x, shapely.Polygon(local[:4]), float(local[4, 0])))
    return out


def _off_tabs(volume: "Volume", outlines: list) -> onp.ndarray | None:
    """
    For a rib of a structure with jig tabs, which points of its outline (as in each face's ring of `_planar_rings()`)
    lie off its tabs (their `_tab_outlines()`): a tab stands from the rib down to the building board, out of the surface
    as it is meant to, so its own outline is not checked; the rest of the rib is. None for other shapes.
    """
    import shapely

    if not outlines:
        return None
    outline = onp.asarray(volume.shape.outline, dtype=float)
    return ~shapely.covers(shapely.union_all([p for _, _, p, _ in outlines]), shapely.points(outline))


def _without_tabs(volume: "Volume", outlines: list) -> tuple | None:
    """
    A rib's mesh without its jig tabs (their `_tab_outlines()`), placed as it is: of every piece left where a tab splits
    it; None if it has none, or if nothing of it lies outside them.
    """
    import shapely

    from aerosandbox.geometry.part_shapes import Extrusion

    if not outlines:
        return None
    shape = volume.shape
    tabs = shapely.union_all([p for _, _, p, _ in outlines])
    body = shapely.Polygon(shape.outline, list(shape.holes)).difference(tabs)
    bodies = [g for g in shapely.get_parts(body) if isinstance(g, shapely.Polygon) and g.area > 0]
    if not bodies:
        return None
    points, faces = [], []
    for g in bodies:
        p, f = Extrusion(onp.asarray(g.exterior.coords)[:-1], shape.thickness, holes=[onp.asarray(r.coords)[:-1] for r in g.interiors]).mesh()
        faces.append(onp.asarray(f) + sum(len(q) for q in points))
        points.append(onp.asarray(p))
    points, faces = onp.concatenate(points), onp.concatenate(faces)
    xyz = onp.zeros(3) if volume._xyz is None else onp.asarray(volume._xyz, dtype=float)
    axes = onp.eye(3) if volume._axes is None else onp.asarray(volume._axes, dtype=float)
    return xyz + onp.asarray(points) @ axes.T, onp.asarray(faces)[:, ::-1] if onp.linalg.det(axes) < 0 else onp.asarray(faces)


def _has_tabs(own: list, outlines: list) -> list[list[bool]]:
    """
    Which of its `_tab_outlines()` each of a structure's ribs' pieces (its placed volumes `own`) has: by
    `WingStructure`'s rule, a rib has a tab where it reaches the tab's center line (its pieces, split at a hinge, each
    take their part of it), so a piece of a rib that ends ahead of it (an aileron's sliver before a thick trailing
    edge) has none, though it may lie in the tab's strip.
    """
    import shapely

    def rib(volume) -> tuple:  # The pieces of a rib share its frame
        frame = [onp.zeros(3) if volume._xyz is None else volume._xyz, onp.eye(3) if volume._axes is None else volume._axes]
        return tuple(onp.round(onp.concatenate([onp.ravel(onp.asarray(x, dtype=float)) for x in frame]), 9))

    spans: dict[tuple, list] = {}  # The extent of each rib along its chord, over its pieces
    for volume, found in zip(own, outlines):
        if found:
            low, _, high, _ = shapely.Polygon(volume.shape.outline).bounds
            spans.setdefault(rib(volume), []).append((low, high))
    out = []
    for volume, found in zip(own, outlines):
        span = spans.get(rib(volume), [(0.0, 0.0)])
        low, high = min(a for a, _ in span), max(b for _, b in span)
        out.append([low <= middle <= high for _, _, _, middle in found])
    return out


def _tab_heights(structure, own: list, outlines: list, has: list, out: list) -> None:
    """
    Each jig tab of a structure's ribs (its placed volumes `own`, each with its `_tab_outlines()`) ends on its building
    board: the lowest point of the tab at z = `datum_z` of its wing's axes, to `WingStructure`'s tolerance ("sizing
    model": its height against the board's).
    The pieces of a rib without a tab there (`_has_tabs()`) are found only where they reach below the board.
    """
    import shapely

    from aerosandbox.manufacturing.outputs.cad import _names
    from aerosandbox.manufacturing.wing_structure import _INSIDE

    xyz = onp.zeros(3) if structure._xyz is None else onp.asarray(structure._xyz, dtype=float)
    axes = onp.eye(3) if structure._axes is None else onp.asarray(structure._axes, dtype=float)
    for volume, name, found, tabbed in zip(own, _names(own), outlines, has):
        if not found:
            continue
        v_xyz = onp.zeros(3) if volume._xyz is None else onp.asarray(volume._xyz, dtype=float)
        v_axes = onp.eye(3) if volume._axes is None else onp.asarray(volume._axes, dtype=float)
        flip = onp.array([1.0, -1.0, 1.0]) if volume._mirrored else onp.ones(3)
        shape = volume.shape
        piece = shapely.Polygon(shape.outline, list(shape.holes))
        for (tab, x, outline, _), had in zip(found, tabbed):
            flat = shapely.get_coordinates(piece.intersection(outline))  # Its outline in the tab's strip
            if len(flat) == 0:
                continue
            faces = shape.thickness * onp.array([-0.5, 0.5])
            local = onp.concatenate([onp.column_stack([flat, onp.full(len(flat), h)]) for h in faces])
            z = (((v_xyz + local @ v_axes.T) * flip - xyz) @ axes)[:, 2]  # In the wing's axes
            off = float(onp.min(z)) - float(tab.datum_z)
            if (had and abs(off) > _INSIDE) or off < -_INSIDE:
                out.append(Finding(name, "sizing model",
                                   f"its jig tab at x/c {x:g} ends {1e3 * abs(off):.3f} mm {'above' if off > 0 else 'below'} "
                                   f"its building board (z = {tab.datum_z:g} m)", 1e3 * off, "mm"))  # fmt: skip


def _ruled_departure(structure) -> dict[tuple[str, int], float]:
    """
    How far each of a structure's covers' inner faces, ruled between its bay's stations, departs from the inset of each
    rib between them [m], by (the cover's or its plank's name, the rib's number): the largest distance to the ruled
    face, in the rib's plane, of a point of the exact inset there (the outline offset by the covers, cut where it
    crosses itself, as the rib is cut) that lies beyond it, in the piece's slice. Below `_SAME`, the rounding of a
    bay's offsets that never cross themselves, it is none; it is more round a nose sharper than the cover's thickness,
    where the curve of the crossing is not straight (see `mfg.Skin`). Ribs at the stations are not listed: none.
    """
    import shapely

    from aerosandbox.manufacturing.wing_structure import _Build, _planks

    build = _Build(structure, structure._wing)
    ribs = [(r + 1, *build._rib_plane(item, f)) for item in build.ribs for r, f in enumerate(item.stations)]
    bays = build._bays()
    out: dict[tuple[str, int], float] = {}
    for cover in build.covers:
        c = [other for other in build.items if type(other) is type(cover)].index(cover) + 1  # As `_Build._sheets()`
        for j, (a, b) in enumerate(zip(bays[:-1], bays[1:])):
            between = [(r, f, plane) for r, f, plane in ribs if a < f < b]
            found = build._split_at((a + b) / 2, strictly=True)
            for name, kind, x0, x1, moves in (build._stretches(cover, found, (a, b)) if between else []):
                cuts = [(s, x) for s in ("upper", "lower") for x in (x0, x1)]
                (m0, i0, o0), (m1, i1, o1) = (build._stretch(build.station(f), cover, kind, x0, x1, cuts) for f in (a, b))
                part = f"{found[0].name + ' ' if moves else ''}{cover._group} {c}.{j + 1}{name}"
                planks = _planks(onp.array([m0, m1]), cover.stock, cover.grain_deg)
                for r, f, plane in between:
                    st = build.station(f, plane)

                    def ruled(p0, p1, st=st):  # The ruled face in the rib's plane, where each ruling meets it
                        s = ((st.origin - p0) @ st.normal) / ((p1 - p0) @ st.normal)
                        return st.to_plane(p0 + s[:, None] * (p1 - p0))

                    exact = st.to_plane(build._stretch(st, cover, kind, x0, x1, cuts)[1])
                    for p, (first, last) in enumerate(planks):  # Each piece's slice, and the points beyond its face
                        inner, outer = ruled(i0, i1)[first : last + 1], ruled(o0, o1)[first : last + 1]
                        slice_ = shapely.make_valid(shapely.Polygon(onp.concatenate([inner, outer[::-1]])))
                        beyond = shapely.contains_xy(slice_, exact[:, 0], exact[:, 1])
                        far = shapely.distance(shapely.LineString(inner), shapely.points(exact[beyond]))
                        worst = float(onp.max(far, initial=0.0))
                        out[part + (f" plank {p + 1}" if len(planks) > 1 else ""), r] = worst if worst > _SAME else 0.0
    return out


def _inside(judged: list, out: list) -> None:
    """
    Each part of a wing's structure (a structure's parts, and parts of its kinds hung in a wing's `parts`), against the
    surface of its wing: flat parts and formed sheets against the wing's exact sections in the planes of their faces and
    stations; other shapes by the wing's signed distance at the points of their meshes.
    """
    from aerosandbox.manufacturing.wing_structure import _INSIDE

    by_wing: dict[int, tuple] = {}
    for volume, name, wing, outlines in judged:
        points = onp.asarray(volume.mesh()[0], dtype=float)
        by_wing.setdefault(id(wing), (wing, []))[1].append((volume, name, points, outlines))
    for wing, found in by_wing.values():
        worst: list[float | None] = []
        for volume, _, _, outlines in found:
            rings = _planar_rings(volume)
            kept = _off_tabs(volume, outlines)
            worst.append(None if rings is None else _outside_of_sections(wing, rings, kept))
        rest = [i for i, w in enumerate(worst) if w is None]  # By the signed distance, in one call
        if rest:
            distances = _distances(wing, onp.concatenate([found[i][2] for i in rest]))
            ends = onp.cumsum([len(found[i][2]) for i in rest])[:-1]
            for i, d in zip(rest, onp.split(distances, ends)):
                worst[i] = float(onp.max(d))
        for (volume, name, _, _), distance in zip(found, worst):
            assert distance is not None  # Each found above
            if distance > _INSIDE:
                out.append(Finding(name, "inside the skin",
                                   f"it reaches {1e3 * distance:.3f} mm out of the surface of the wing '{wing.name}' "
                                   f"(its kind, {volume.group}, may reach {1e3 * _INSIDE:.3f} mm)", 1e3 * distance, "mm"))  # fmt: skip


def _in_wings(airplane: "Airplane", parts: list, wings: list) -> list:
    """The parts of a structure's kinds hung in a wing's `parts` (not by a structure), with their wing as placed."""
    from aerosandbox.geometry.parts import _source, _walk
    from aerosandbox.geometry.wing import Wing

    owner = {}
    for part in _walk(airplane.parts):  # As given; a wing's own parts last, so a wing in a wing owns its own
        if isinstance(part, Wing):
            for child in _walk(part.parts):
                owner[id(child)] = part
    placed = {id(_source(wing)): wing for wing in wings}
    found = []
    for volume, name in parts:
        wing = owner.get(id(_source(volume)))
        if volume.group in _STRUCTURE and wing is not None and id(wing) in placed:
            found.append((volume, name, placed[id(wing)]))
    return found


##### Interference


def _manifold(points: onp.ndarray, faces: onp.ndarray, shift: onp.ndarray) -> Any:
    import manifold3d

    mesh = manifold3d.Mesh(
        vert_properties=onp.ascontiguousarray(1e3 * (points - shift), dtype=onp.float32),
        tri_verts=onp.ascontiguousarray(faces, dtype=onp.uint32),
    )
    return manifold3d.Manifold(mesh)


def _volume_and_area(manifold) -> tuple[float, float]:
    """The volume [mm^3] and surface area [mm^2] of a manifold (manifold3d 3, or the names of 2)."""
    if hasattr(manifold, "volume"):
        return float(manifold.volume()), float(manifold.surface_area())
    return float(manifold.get_volume()), float(manifold.get_surface_area())


def _thickest(overlap, meshes: list, within: float) -> float:
    """
    How thick an overlap of two parts is at its thickest [mm]: the most that a vertex of it lies from either part's
    surface (each lies on one of them, and across the overlap from the other). Its vertices in groups along the overlap,
    each against the triangles within `within` [mm] of its own bounding box first, which settles it at or below
    `within`; above it, against all.
    """
    from aerosandbox.geometry.parts import Mesh

    points = onp.asarray(overlap.to_mesh().vert_properties, dtype=float)[:, :3]
    if len(points) == 0:
        return 0.0
    points = points[onp.argsort(points[:, int(onp.argmax(onp.ptp(points, axis=0)))])]  # Along the overlap
    boxes = [(p[f].min(axis=1), p[f].max(axis=1)) for p, f in meshes]  # Of each triangle

    def farthest(near: bool) -> float:
        found = 0.0
        for start in range(0, len(points), 64):  # Bounded memory: (points, triangles, 3) at a time
            group = points[start : start + 64]
            low, high = group.min(axis=0) - within, group.max(axis=0) + within
            for (p, f), (lo, hi) in zip(meshes, boxes):
                if near:
                    f = f[onp.all((lo <= high) & (hi >= low), axis=1)]
                if len(f) == 0:
                    return onp.inf
                found = max(found, float(onp.max(onp.abs(Mesh(p, f).signed_distance(group)))))
        return found

    found = farthest(True)
    return found if found <= within else farthest(False)


def _interference(parts: list, out: list, tabbed: dict | None = None, ruled: dict | None = None) -> None:
    """
    Overlaps of parts: bounding boxes first, then the volume of each overlap and its depth (2 x its volume / its
    surface, the thickness of a thin one; where that is within a contact, the thickest point, `_thickest()`, as a
    wedge reads half its depth by it). Every pair is measured, those meant to touch (`mfg.TOUCHING`) too: an
    overlap is a contact while its depth is within 0.001 mm plus how far each of the two parts' kinds may reach out of
    its place by `mfg.WingStructure`'s stated tolerance, 0 for other parts. A rib's jig
    tabs (`tabbed`: its name -> their `_tab_outlines()`) come off before it is covered, so against a cover they are not
    measured (`_without_tabs()`), nor are the jigs used on the board with them (`_ON_THE_BOARD`), nor the jigs that
    build a half against those that join the halves once the tabs are off (`_BUILDING`, `_JOINING`), nor one set of
    building jigs (placed once, without a mirror image) against the mirror images of the other half. A cover against a
    rib may reach further by its ruled face's departure from the ribs' inset (`ruled`: by its name and the rib's
    number, `_ruled_departure()` [m]; none if not listed).
    """
    import manifold3d

    from aerosandbox.manufacturing.wing_structure import _INSIDE

    meshes = [tuple(onp.asarray(x) for x in volume.mesh()) for volume, _ in parts]
    lost: set[str] = set()  # Ribs that lie wholly in their tabs' strips
    if len(meshes) < 2:
        return
    reach = [_INSIDE if volume.group in _STRUCTURE else 0.0 for volume, _ in parts]
    # One set of building jigs (placed once, no mirror image) builds one half at a time: not measured against the other's
    from aerosandbox.geometry.parts import _source

    placements = Counter(id(_source(volume)) for volume, _ in parts)
    one_set = [v.group in _BUILDING and placements[id(_source(v))] == 1 for v, _ in parts]
    mirrored = [v._axes is not None and onp.linalg.det(onp.asarray(v._axes, dtype=float)) < 0 for v, _ in parts]
    low = onp.array([m[0].min(axis=0) for m in meshes])
    high = onp.array([m[0].max(axis=0) for m in meshes])
    overlaps = onp.all((low[:, None] < high[None, :]) & (low[None, :] < high[:, None]), axis=-1)
    for i, j in zip(*onp.nonzero(onp.triu(overlaps, 1))):
        (a, name_a), (b, name_b) = parts[i], parts[j]
        kinds = {a.group, b.group}
        if kinds & set(_ON_THE_BOARD) and kinds & set(_COVERS) or kinds & set(_BUILDING) and kinds & set(_JOINING):
            continue  # Never there at once
        if one_set[i] and mirrored[j] or one_set[j] and mirrored[i]:
            continue
        shift = (onp.maximum(low[i], low[j]) + onp.minimum(high[i], high[j])) / 2  # Small numbers for float32
        mesh_a, mesh_b = meshes[i], meshes[j]
        for k, (rib, other) in enumerate(((name_a, b), (name_b, a))):
            if tabbed and rib in tabbed and other.group in _COVERS:
                bare = _without_tabs(parts[i if k == 0 else j][0], tabbed[rib])
                if bare is not None:
                    mesh_a, mesh_b = (bare, mesh_b) if k == 0 else (mesh_a, bare)
                elif rib not in lost:  # Measured as it is, tabs and all
                    lost.add(rib)
                    out.append(Finding(rib, "interference", "it lies wholly in its jig tabs' strips, so nothing of it is "
                                                             "left to measure against the covers without them", 0.0, "mm^3"))  # fmt: skip
        made: list[tuple[Any, str | None]] = []
        for mesh in (mesh_a, mesh_b):
            try:
                manifold = _manifold(*mesh, shift)
                status = manifold.status()
                made.append((manifold, None if status == manifold3d.Error.NoError else str(status)))
            except getattr(manifold3d, "ManifoldError", RuntimeError) as error:  # Raised for a mesh that is no manifold
                made.append((None, f"{type(error).__name__}: {error}"))
        bad = [(name, problem) for name, (_, problem) in zip((name_a, name_b), made) if problem is not None]
        if bad:
            out.append(Finding(bad[0][0], "interference", f"its mesh is not closed, so its overlaps can't be measured "
                                                          f"(manifold3d: {bad[0][1]})", 0.0, "mm^3"))  # fmt: skip
            continue
        ma, mb = made[0][0], made[1][0]
        assert ma is not None and mb is not None
        both = ma ^ mb
        overlap, area = _volume_and_area(both)  # [mm^3], [mm^2]
        depth = 2 * overlap / area if area > 0 else 0.0  # Of a thin overlap of even thickness, its thickness [mm]
        groups = {a.group: name_a, b.group: name_b}
        departure = 0.0
        cover = groups.get("skin", groups.get("film"))
        number = re.search(r"\brib (\d+)", groups.get("rib", ""))
        if ruled and cover and number:  # The pair's, by the names that `WingStructure` gives (a twin's too)
            part = cover.split(" (mirror)")[0]
            departure = ruled.get((part, int(number.group(1))), 0.0)
        allowed = 1e3 * (_THIN + reach[i] + reach[j] + departure)
        if 0 < overlap and depth <= allowed:  # A wedge reads half its depth so: its thickest point
            depth = max(depth, _thickest(both, [(1e3 * (m[0] - shift), m[1]) for m in (mesh_a, mesh_b)], allowed))
        if depth > allowed:
            out.append(Finding(f"{name_a} / {name_b}", "interference",
                               f"'{name_a}' and '{name_b}' overlap by {overlap:.3f} mm^3, {depth:.3f} mm deep (2 x "
                               f"volume / surface, or its thickest point; a contact of their kinds within {allowed:.3f} mm)", overlap, "mm^3"))  # fmt: skip


##### The sizing model


def _sections_and_volumes(wings: list, out: list) -> None:
    """
    Each straight wing's faceted B-rep against the model: its corners against `wing.section_at()` at each
    cross-section (its faces are the rulings between them), and its volume against that of the same polygons
    (`_faceted_volumes()`; `wing.volume()` is that of the curves through their points).
    """
    from scipy.spatial import KDTree

    from aerosandbox.geometry import _cad
    from aerosandbox.geometry.wing import _faceted_volumes

    for wing in wings:
        if wing._curve is not None:  # A smooth loft: its pieces against its curves are a tolerance (see above)
            continue
        name = wing.name or "wing"
        surface = _brep(wing, "faceted", out, measure=False)
        if surface is None:
            continue
        given = float(onp.sum(_faceted_volumes(onp.asarray(wing._skin_outlines()[0], dtype=float))))
        given = 2 * given if wing.symmetric else given
        built = sum(_cad.adaptive_volume(solid, 1e-8) for part in surface.solids for solid in part.Solids()) / 1e9
        if abs(built - given) > _SAME_VOLUME * abs(given):
            out.append(Finding(name, "sizing model",
                               f"its faceted B-rep's volume is {1e9 * built:.1f} mm^3, where that of its polygons is "
                               f"{1e9 * given:.1f} mm^3", 1e9 * (built - given), "mm^3"))  # fmt: skip
        spans = onp.asarray(wing.span(per_section=True), dtype=float).ravel()
        fractions = onp.concatenate([[0.0], onp.cumsum(spans) / onp.sum(spans)])
        sections = []
        for j, f in enumerate(fractions):
            if 0 < j < len(fractions) - 1 and fractions[j + 1] == f:  # The inner side of a step: section_at() gives the outer
                inner = wing.copy()
                inner.xsecs = wing.xsecs[: j + 1]
                polygon, frame = inner.section_at(1.0)
            else:
                polygon, frame = wing.section_at(float(f))
            origin, axes = _pose_axes(frame)
            uv = onp.asarray(polygon.coordinates, dtype=float)
            sections.append(origin + uv[:, :1] * axes[:, 0] + uv[:, 1:] * axes[:, 2])
        model = onp.concatenate(sections)
        corners = onp.array([v.toTuple() for v in surface.solids[0].Vertices()], dtype=float).reshape(-1, 3) / 1e3
        if len(corners) == 0:
            continue
        from_model, where = KDTree(corners).query(model)
        from_brep = KDTree(model).query(corners)[0]
        worst = float(max(onp.max(from_model), onp.max(from_brep)))
        if worst > _SAME:
            k = int(onp.argmax(from_model))
            f = float(fractions[onp.searchsorted(onp.cumsum([len(s) for s in sections]), k, side="right")])
            out.append(Finding(name, "sizing model",
                               f"its faceted B-rep's corners are up to {1e3 * worst:.3f} mm from `wing.section_at()` at "
                               f"its cross-sections (at span fraction {f:.3f})", 1e3 * worst, "mm"))  # fmt: skip


def _stock_sizes(parts: list, out: list) -> None:
    """Each part's thickness against its stock's: a flat part's and a formed sheet's, a strip's height (no wider than
    the strip), a rod's or tube's diameters; and the length of stock that a strip, rod or tube takes against a length
    as sold."""
    from aerosandbox.geometry.part_shapes import Extrusion, FormedSheet, Sweep
    from aerosandbox.manufacturing.outputs.cut_files import _TOLERANCE, _lengths, _stock_length

    for volume, name in parts:
        stock, shape = volume.stock, volume.shape
        if stock is None:
            continue
        sold = _lengths(stock)
        taken = _stock_length(shape) if isinstance(shape, Sweep) and sold is not None else 0.0
        if sold is not None and taken - sold[0] > _TOLERANCE:  # As `mfg.nest()`
            what = (f"it takes {1e3 * taken:.1f} mm of its stock '{stock.name}', longer than a length of it as sold, "
                    f"{1e3 * sold[0]:.1f} mm: join it from pieces, or use a longer stock")
            out.append(Finding(name, "sizing model", what, 1e3 * (taken - sold[0]), "mm"))
        pairs = []  # (which size, the part's, the stock's)
        if isinstance(shape, (Extrusion, FormedSheet)) and stock.thickness is not None:
            pairs.append(("thickness", shape.thickness, stock.thickness))
        elif isinstance(shape, Sweep) and isinstance(shape.section, tuple):
            width, height = shape.section
            if stock.thickness is not None:
                pairs.append(("height", height, stock.thickness))
            if stock.width is not None and width > float(stock.width) + _SAME:
                out.append(Finding(name, "sizing model", f"it is {1e3 * width:.3f} mm wide, wider than its stock "
                                                         f"'{stock.name}', {1e3 * float(stock.width):.3f} mm",
                                   1e3 * (width - float(stock.width)), "mm"))  # fmt: skip
        elif isinstance(shape, Sweep) and stock.diameter is not None:
            pairs.append(("diameter", shape.section, stock.diameter))
            pairs.append(("inner diameter", shape.inner_diameter, stock.inner_diameter or 0.0))
        for which, size, given in pairs:
            if abs(float(size) - float(given)) > _SAME:
                out.append(Finding(name, "sizing model", f"its {which} is {1e3 * float(size):.3f} mm, where its stock "
                                                         f"'{stock.name}' has {1e3 * float(given):.3f} mm",
                                   1e3 * (float(size) - float(given)), "mm"))  # fmt: skip


def _cut_widths(parts: list, out: list) -> None:
    """Each part cut from a sheet (an `Extrusion` of a stock with a thickness) is no narrower anywhere than the sheet is
    thick: its outline's widest inscribed circle's diameter, against its stock's thickness."""
    import shapely

    from aerosandbox.geometry.part_shapes import Extrusion

    for volume, name in parts:
        stock, shape = volume.stock, volume.shape
        if not isinstance(shape, Extrusion) or stock is None or stock.thickness is None:
            continue
        polygon = shapely.Polygon(shape.outline, list(shape.holes))
        width = 2 * shapely.length(shapely.maximum_inscribed_circle(polygon))
        if width < float(stock.thickness):
            out.append(Finding(name, "can't be cut", f"the widest circle in it is {1e3 * width:.3f} mm across, less than its stock "
                                                     f"'{stock.name}' is thick, {1e3 * float(stock.thickness):.3f} mm",
                               1e3 * width, "mm"))  # fmt: skip


def _walls(parts: list, out: list) -> None:
    """Each part of a stock with a `min_wall` (printed or molded) against it: the thinnest of its thicknesses inward from
    the middle of each triangle of its mesh (along the inward normal, to the nearest other triangle), where and over
    how much of its surface it is thinner. Only a thickness below `min_wall` counts, so each ray is tested only against
    the triangles whose pieces' boxes its first `min_wall` passes through (`_pieces()`, `_box_tree()`)."""
    for volume, name in parts:
        wall = None if volume.stock is None else getattr(volume.stock, "min_wall", None)
        if wall is None:
            continue
        points, faces = (onp.asarray(x) for x in volume.mesh())
        corners = onp.asarray(points, dtype=float)[faces[:, :3]]  # (triangle, corner, xyz)
        corners = corners[onp.all(onp.isfinite(corners), axis=(1, 2))]  # A point of NaN would be halved forever
        if len(corners) == 0:
            continue
        a, e1, e2 = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        normals = onp.cross(e1, e2)
        areas = onp.linalg.norm(normals, axis=1) / 2
        inward = -normals / onp.maximum(2 * areas, 1e-300)[:, None]
        if onp.sum(a * onp.cross(corners[:, 1], corners[:, 2])) < 0:  # Its triangles face inward
            inward = -inward
        centers = corners.mean(axis=1)
        depth = onp.full(len(centers), onp.inf)
        # Pieces of sides up to the wall, or up to a size that keeps their number near the triangles' (for a coarse mesh)
        sides = onp.linalg.norm(corners - onp.roll(corners, -1, axis=1), axis=2)
        size = max(float(wall), float(onp.sqrt(onp.mean(areas))), float(onp.sum(sides)) / (8 * len(areas)))
        low, high, owners = _pieces(corners, size)
        order, levels = _box_tree(low, high)
        for rows in onp.array_split(onp.arange(len(centers)), -(-len(centers) // (_CHUNK // 4))):
            ray, piece = _boxes_hit(levels, centers[rows], inward[rows], float(wall))
            ray, triangle = rows[ray], owners[order[piece]]
            keep = ray != triangle  # Not its own triangle
            ray, triangle = ray[keep], triangle[keep]
            for k in range(0, len(ray), 50 * _CHUNK):  # Möller-Trumbore, of each ray and triangle near it
                r, f = ray[k : k + 50 * _CHUNK], triangle[k : k + 50 * _CHUNK]
                d, o = inward[r], centers[r] - a[f]
                p = onp.cross(d, e2[f])
                det = onp.sum(p * e1[f], axis=-1)
                safe = onp.where(onp.abs(det) > 1e-300, det, 1.0)
                u, q = onp.sum(o * p, axis=-1) / safe, onp.cross(o, e1[f])
                v, t = onp.sum(d * q, axis=-1) / safe, onp.sum(q * e2[f], axis=-1) / safe
                hit = (onp.abs(det) > 1e-300) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
                onp.minimum.at(depth, r[hit], t[hit])
        thin = depth < wall - _SAME
        if onp.any(thin):
            k = int(onp.argmin(depth))
            at = ", ".join(f"{1e3 * x:.1f}" for x in centers[k])
            out.append(Finding(name, "too thin", f"its wall is {1e3 * depth[k]:.3f} mm thick at ({at}) mm, and thinner than "
                                                 f"{1e3 * wall:.3f} mm, what its stock '{volume.stock.name}' makes well, over "
                                                 f"{1e6 * onp.sum(areas[thin]):.1f} mm^2 of its surface: thicken it there",
                               1e3 * depth[k], "mm"))  # fmt: skip


def _pieces(corners: onp.ndarray, size: float) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """Triangles (n, corner, xyz), each halved across its longest side until none is longer than `size`: the boxes of
    the pieces (the least and the greatest xyz of each), and the index of the triangle that each is of. In groups of
    triangles, to bound the memory."""
    low, high, owners = [], [], []
    for start in range(0, len(corners), _CHUNK):
        c, of = corners[start : start + _CHUNK], onp.arange(start, min(start + _CHUNK, len(corners)))
        while len(c):
            sides = onp.linalg.norm(c - onp.roll(c, -1, axis=1), axis=2)  # Side k from corner k to k + 1
            longest = onp.argmax(sides, axis=1)
            small = sides[onp.arange(len(c)), longest] <= size
            low.append(c[small].min(axis=1))
            high.append(c[small].max(axis=1))
            owners.append(of[small])
            turn = (longest[~small, None] + onp.arange(3)) % 3  # Its longest side from corner 0 to 1
            c, of = onp.take_along_axis(c[~small], turn[:, :, None], axis=1), of[~small]
            middle = (c[:, 0] + c[:, 1]) / 2
            c = onp.concatenate([onp.stack([c[:, 0], middle, c[:, 2]], axis=1), onp.stack([middle, c[:, 1], c[:, 2]], axis=1)])  # fmt: skip
            of = onp.concatenate([of, of])
    return onp.concatenate(low), onp.concatenate(high), onp.concatenate(owners)


def _box_tree(low: onp.ndarray, high: onp.ndarray) -> tuple[onp.ndarray, list[tuple[onp.ndarray, onp.ndarray]]]:
    """A tree of boxes (n, xyz: the least and the greatest of each) in the order of their middles along a Morton curve
    (`order`, of 1024 steps along each axis): its levels, from the boxes themselves, grown by 1 nm for rounding, up to
    one around all, each box of a level around 8 of the level below."""
    middle = (low + high) / 2
    span = onp.ptp(middle, axis=0)
    step = onp.minimum(1023, 1024 * (middle - middle.min(axis=0)) / onp.where(span > 0, span, 1)).astype(onp.uint64)
    code = onp.zeros(len(low), dtype=onp.uint64)
    for axis in range(3):  # The bits of the steps along the axes, interleaved
        bits = step[:, axis]
        for shift, mask in ((16, 0x030000FF), (8, 0x0300F00F), (4, 0x030C30C3), (2, 0x09249249)):
            bits = (bits | (bits << onp.uint64(shift))) & onp.uint64(mask)
        code |= bits << onp.uint64(axis)
    order = onp.argsort(code, kind="stable")
    levels = [(low[order] - 1e-9, high[order] + 1e-9)]
    while len(levels[-1][0]) > 1:
        starts = onp.arange(0, len(levels[-1][0]), 8)
        levels.append((onp.minimum.reduceat(levels[-1][0], starts), onp.maximum.reduceat(levels[-1][1], starts)))
    return order, levels


def _boxes_hit(
    levels: list, origins: onp.ndarray, directions: onp.ndarray, length: float
) -> tuple[onp.ndarray, onp.ndarray]:
    """The pairs (segment, box) of segments, from `origins` along unit `directions`, `length` long, and the boxes of a
    `_box_tree()` (their places in its order) that they pass through or touch: from its top down, by slabs."""
    with onp.errstate(divide="ignore"):
        inverse = 1 / directions
    ray, node = onp.arange(len(origins)), onp.zeros(len(origins), dtype=int)
    for low, high in levels[-2::-1]:
        ray, node = onp.repeat(ray, 8), (8 * node[:, None] + onp.arange(8)).ravel()
        ray, node = ray[node < len(low)], node[node < len(low)]
        with onp.errstate(invalid="ignore"):  # 0 * inf, of a segment along a box's side: not within the slab
            ends = ((low[node] - origins[ray]) * inverse[ray], (high[node] - origins[ray]) * inverse[ray])
        first, last = onp.max(onp.fmin(*ends), axis=1), onp.min(onp.fmax(*ends), axis=1)
        hit = (first <= last) & (last >= 0) & (first <= length)
        ray, node = ray[hit], node[hit]
    return ray, node


def _hinge_point(polygon_uv: onp.ndarray, xc: onp.ndarray, hinge: float, side: str) -> tuple[float, float]:
    """(u, v) of the hinge point (x/c `hinge`) on a side of a section's outline (from the trailing edge over the upper
    side)."""
    i_le = int(onp.argmin(xc))
    order = onp.arange(i_le + 1)[::-1] if side == "upper" else onp.arange(i_le, len(xc))
    return float(onp.interp(hinge, xc[order], polygon_uv[order, 0])), float(onp.interp(hinge, xc[order], polygon_uv[order, 1]))


def _splits(structure, wing: "Wing", out: list) -> None:
    """
    Each rib's split at a control surface's hinge, against that `ControlSurface` of the wing at the structure's place,
    on both sides: the aftmost fixed piece of the rib ends at the hinge point, and each moving piece starts `gap` aft
    of it, on its front face, which leans aft by `bevel_deg` from the hinge's side (see `mfg.ControlSurfaceSplit`).
    With the split's spars, the rib's pieces end at the spars' faces where they lie in the rib instead, and each spar,
    at both its ends, has its face on the gap there: the false spar's aft face at the hinge point, the front spar's
    front face `gap` aft of it, leaning by the bevel; and its thickness in the middle between each two of its sections
    is its stock's.
    """
    import aerosandbox.numpy as np
    from aerosandbox.geometry.part_shapes import Extrusion
    from aerosandbox.manufacturing.outputs.cad import _names
    from aerosandbox.manufacturing.wing_structure import ControlSurfaceSplit, _between

    splits = [item for item in structure.items if isinstance(item, ControlSurfaceSplit)]
    if not splits:
        return
    volumes = list(structure._placed_volumes())
    xyz_le = onp.array([onp.asarray(np.asarray(x.xyz_le), dtype=float) for x in wing.xsecs])
    airfoil_xc = onp.asarray(wing._outline_coordinates()[0], dtype=float)[:, 0]
    ribs: dict[tuple, list] = {}  # The pieces of each rib, by its plane
    spars = []  # The spars at the hinges, not their mirror images
    for volume, name in zip(volumes, _names(volumes)):
        axes = onp.eye(3) if volume._axes is None else onp.asarray(volume._axes, dtype=float)  # None: not moved
        if volume.group == "rib" and isinstance(volume.shape, Extrusion) and onp.linalg.det(axes) > 0:
            key = tuple(onp.round(onp.concatenate([onp.asarray(volume._xyz, dtype=float), axes.ravel()]), 9))
            ribs.setdefault(key, []).append((volume, name))
        if volume.group == "hinge_spar" and onp.linalg.det(axes) > 0:
            spars.append((volume, name))

    def panel(middle, normal) -> int:
        """The panel of the wing that a point lies in, by the planes of its cross-sections (of this normal)."""
        return int(onp.clip(onp.max(onp.flatnonzero((xyz_le - middle) @ normal <= 1e-12), initial=0), 0, len(wing.xsecs) - 2))

    def hinge_of(split, k):
        return next((float(cs.hinge_point) for cs in wing.xsecs[k].control_surfaces if cs.name == split.name), None)

    for pieces in ribs.values():
        first = pieces[0][0]
        origin, axes = onp.asarray(first._xyz, dtype=float), onp.asarray(first._axes, dtype=float)
        normal = -axes[:, 2]  # The rib's axes are its section's (u, v, -normal)
        k = panel(origin, normal)
        try:
            polygon, frame = wing.section_at(plane=(origin, normal))
        except ValueError:
            continue  # Outside the wing: the check of the skin says so
        f_origin, f_axes = _pose_axes(frame)
        points = onp.asarray(polygon.coordinates, dtype=float)
        uv = ((f_origin + points[:, :1] * f_axes[:, 0] + points[:, 1:] * f_axes[:, 2] - origin) @ axes)[:, :2]
        chord = float(onp.ptp(points[:, 0]))
        xc = airfoil_xc if len(airfoil_xc) == len(points) else (points[:, 0] - points[:, 0].min()) / chord
        for split in splits:
            hinge = hinge_of(split, k)
            moving = [(v, n) for v, n in pieces if n.startswith(f"{split.name} rib")]
            fixed = [(v, n) for v, n in pieces if not n.startswith(f"{split.name} rib")]
            if hinge is None:
                for _, name in moving:
                    out.append(Finding(name, "sizing model", f"it moves with '{split.name}', which the wing "
                                                             f"'{wing.name}' has not here", 0.0, "mm"))  # fmt: skip
                continue
            u_h, v_h = _hinge_point(uv, xc, hinge, split.hinge)
            where = f"the hinge of '{split.name}' at x/c = {hinge:.4f}"
            lean = onp.tan(onp.radians(split.bevel_deg)) * (1 if split.hinge == "lower" else -1)
            # Where the split's spars lie in the rib, in its (u, v): the false spar's, the front spar's
            half = float(first.shape.thickness) / 2
            inside = [
                [((_between([v.mesh()], origin, normal, half) - origin) @ axes)[:, :2] for v, n in spars
                 if n.startswith(f"{split.name} {kind}")]
                for kind in ("false spar", "front spar")
            ]  # fmt: skip
            inside = [[p for p in found if len(p)] for found in inside]
            end, where_end = u_h, where
            if inside[0]:  # As `WingStructure` cuts it: at the least u of the false spar in the rib
                end = min(float(onp.min(p[:, 0])) for p in inside[0])
                where_end = f"the front face of the false spar of '{split.name}'"
            start, where_start = u_h + split.gap, f"{where} and its gap of {1e3 * split.gap:.3f} mm"
            if inside[1]:  # At the front spar's aft face in the rib, its line leaning by the bevel
                start = max(float(onp.max(p[:, 0] - lean * (p[:, 1] - v_h))) for p in inside[1])
                where_start = f"the aft face of the front spar of '{split.name}'"
            if fixed:
                ends = [float(onp.max(onp.asarray(v.shape.outline, dtype=float)[:, 0])) for v, _ in fixed]
                aft = max(ends) - end
                if abs(aft) > _SAME:
                    out.append(Finding(fixed[int(onp.argmax(ends))][1], "sizing model",
                                       f"it ends {1e3 * abs(aft):.3f} mm {'aft' if aft > 0 else 'ahead'} of {where_end}",
                                       1e3 * aft, "mm"))  # fmt: skip
            for volume, name in moving:
                outline = onp.asarray(volume.shape.outline, dtype=float)
                # Where its front face, a line leaning by the bevel, crosses the hinge's height: the least of each point's
                # u moved along that line to that height (points aft of the face give more)
                ahead = start - float(onp.min(outline[:, 0] - lean * (outline[:, 1] - v_h)))
                if abs(ahead) > _SAME:
                    out.append(Finding(name, "sizing model",
                                       f"it moves with '{split.name}', and starts {1e3 * abs(ahead):.3f} mm "
                                       f"{'ahead' if ahead > 0 else 'aft'} of {where_start}", 1e3 * ahead, "mm"))  # fmt: skip
    for volume, name in spars:  # Each spar's face on the gap, at its ends
        split = next((s for s in splits if name.startswith(f"{s.name} ")), None)
        if split is None:
            continue
        moves = name.startswith(f"{split.name} front spar")
        turn = onp.eye(3) if volume._axes is None else onp.asarray(volume._axes, dtype=float)
        sides = onp.asarray(volume.shape._sides(), dtype=float) @ turn.T  # (face, station, point, xyz)
        sides = sides if volume._xyz is None else onp.asarray(volume._xyz, dtype=float) + sides
        planes = onp.asarray(volume.shape.normals, dtype=float) @ turn.T
        lean = onp.tan(onp.radians(split.bevel_deg)) * (1 if split.hinge == "lower" else -1) if moves else 0.0
        worst, hinge, at_end = 0.0, None, 0  # Its face's largest distance from where it should be, at either end
        for j in range(sides.shape[1]):
            origin = sides[:, j].mean(axis=(0, 1))
            normal = planes[j] / onp.linalg.norm(planes[j])
            try:
                polygon, frame = wing.section_at(plane=(origin, normal))
            except ValueError:
                continue  # Outside the wing: the check of the skin says so
            f_origin, f_axes = _pose_axes(frame)
            points = onp.asarray(polygon.coordinates, dtype=float)
            uv = points[:, [0, 1]]
            chord = float(onp.ptp(points[:, 0]))
            xc = airfoil_xc if len(airfoil_xc) == len(points) else (points[:, 0] - points[:, 0].min()) / chord
            hinge = hinge_of(split, panel(sides.mean(axis=(0, 1, 2)), normal))  # The panel its middle lies in
            if hinge is None:
                out.append(Finding(name, "sizing model", f"it lies at the hinge of '{split.name}', which the wing "
                                                         f"'{wing.name}' has not here", 0.0, "mm"))  # fmt: skip
                break
            u_h, v_h = _hinge_point(uv, xc, hinge, split.hinge)
            face = ((sides[1 if not moves else 0, j] - f_origin) @ f_axes)[:, [0, 2]]  # On the gap: aft, or front
            off = face[:, 0] - lean * (face[:, 1] - v_h) - (u_h + (split.gap if moves else 0.0))
            if onp.max(onp.abs(off)) > abs(worst):
                worst, at_end = float(off[onp.argmax(onp.abs(off))]), j + 1
        # Its thickness between its sections, normal to the sheet: the aft face's edges' middles from the front face's
        # plane there (through its edges' middles, along the rulings)
        thick = []
        for j in range(sides.shape[1] - 1):
            middle = (sides[:, j] + sides[:, j + 1]) / 2  # (face, point, xyz)
            n = onp.cross(middle[0, 1] - middle[0, 0], (sides[:, j + 1] - sides[:, j]).mean(axis=(0, 1)))
            thick += list(onp.abs((middle[1] - middle[0, 0]) @ n) / onp.linalg.norm(n))
        off_t = max(thick, key=lambda x: abs(x - volume.shape.thickness), default=volume.shape.thickness) - volume.shape.thickness
        if abs(off_t) > _SAME:
            out.append(Finding(name, "sizing model", f"between its sections it is {1e3 * (volume.shape.thickness + off_t):.4f} "
                                                     f"mm thick, where its stock is {1e3 * volume.shape.thickness:.4f} mm",
                               1e3 * off_t, "mm"))  # fmt: skip
        if hinge is not None and abs(worst) > _SAME:
            kind = "front face" if moves else "aft face"
            at = f"{1e3 * split.gap:.3f} mm aft of the hinge" if moves else "the hinge point"
            out.append(Finding(name, "sizing model",
                               f"its {kind} lies {1e3 * abs(worst):.3f} mm {'aft' if worst > 0 else 'ahead'} of {at} of "
                               f"'{split.name}' at x/c = {hinge:.4f}, at its end {at_end}", 1e3 * worst, "mm"))  # fmt: skip


class _Turned:
    """A placed volume turned about a hinge line, for `_interference()`: its mesh, kind and axes."""

    def __init__(self, volume, point: onp.ndarray, axis: onp.ndarray, angle_deg: float):
        self._volume, self._point, self._axis, self._angle = volume, point, axis, onp.radians(angle_deg)
        self.group, self._axes = volume.group, volume._axes

    def mesh(self) -> tuple[onp.ndarray, onp.ndarray]:
        points, faces = self._volume.mesh()
        r = onp.asarray(points, dtype=float) - self._point
        c, s, a = onp.cos(self._angle), onp.sin(self._angle), self._axis
        return self._point + c * r + s * onp.cross(a, r) + (1 - c) * (r @ a)[:, None] * a, onp.asarray(faces)


def _limits(surface) -> tuple[float, float] | None:
    """A control surface's `deflection_limits_deg` as numbers, or None where they are not known (or not numbers)."""
    import aerosandbox.numpy as np

    limits = surface.deflection_limits_deg
    if limits is None or not all(np.is_number(x) and onp.size(x) == 1 for x in limits):
        return None
    return float(onp.ravel(limits[0])[0]), float(onp.ravel(limits[1])[0])


def _hinge_limits(wing: "Wing", name: str) -> tuple[float, float] | None:
    """
    The limits to which the control surface `name` of a wing turns: its `deflection_limits_deg` (`_limits()`, of its
    first cross-section), narrowed to those of the other surfaces on its hinge, on its cross-sections (at its hinge
    point, on its edge): the hinge turns only as far as all of them allow. None where its own are not known.
    """
    from aerosandbox.geometry.wing import _hinge_of

    own = next((cs for xsec in wing.xsecs for cs in xsec.control_surfaces if cs.name == name), None)
    limits = None if own is None else _limits(own)
    if limits is None:
        return None
    least, greatest = limits
    for xsec in wing.xsecs[:-1]:
        hinges = {_hinge_of(cs) for cs in xsec.control_surfaces if cs.name == name}
        for cs in xsec.control_surfaces:
            other = _limits(cs) if _hinge_of(cs) in hinges else None
            if other is not None:
                least, greatest = max(least, other[0]), min(greatest, other[1])
    return least, greatest


def _hinge_lines(wing: "Wing", name: str, side: str) -> list[tuple[onp.ndarray, onp.ndarray, Any, tuple]]:
    """
    The hinge line of each panel of a wing that the control surface `name` is on, on a side ("upper" or "lower"),
    through the hinge points at its cross-sections: (a point, its unit axis, toward the span, about which a positive
    angle turns the trailing edge down by the right-hand rule, the surface, and the (origin, axes) of the panel's two
    end sections, as `wing.section_at()`).
    """
    spans = onp.asarray(wing.span(per_section=True), dtype=float).ravel()
    fractions = onp.concatenate([[0.0], onp.cumsum(spans) / onp.sum(spans)])
    airfoil_xc = onp.asarray(wing._outline_coordinates()[0], dtype=float)[:, 0]
    hinges = []
    for i in range(len(wing.xsecs) - 1):
        surface = next((cs for cs in wing.xsecs[i].control_surfaces if cs.name == name), None)
        if surface is None or spans[i] == 0:
            continue
        ends, frames = [], []
        for f in fractions[i : i + 2]:
            polygon, frame = wing.section_at(float(f))
            origin, axes = _pose_axes(frame)
            uv = onp.asarray(polygon.coordinates, dtype=float)
            xc = airfoil_xc if len(airfoil_xc) == len(uv) else (uv[:, 0] - uv[:, 0].min()) / onp.ptp(uv[:, 0])
            u, v = _hinge_point(uv, xc, float(surface.hinge_point), side)
            ends.append(origin + u * axes[:, 0] + v * axes[:, 2])
            frames.append((origin, axes))
        axis = ends[1] - ends[0]
        axis = axis / onp.linalg.norm(axis) * onp.sign(axis @ frames[0][1][:, 1])  # Toward the span: + turns the trailing edge down
        hinges.append((ends[0], axis, surface, tuple(frames)))
    return hinges


def _travel(structure, wing: "Wing", out: list) -> None:
    """
    Each control surface split by a structure (`mfg.ControlSurfaceSplit`) whose `ControlSurface` has
    `deflection_limits_deg`, turned to both, each of its moving parts about the hinge line of its panel (on the
    hinge's side, through the hinge points at its cross-sections): the overlaps of its parts with the fixed parts of the
    structure ("interference"), but films (a film may be the hinge). The limits hold for each side on its own, so the
    other half, the mirror image, needs no check of its own.
    """
    from aerosandbox.manufacturing.outputs.cad import _names
    from aerosandbox.manufacturing.wing_structure import ControlSurfaceSplit

    splits = [s for s in structure.items if isinstance(s, ControlSurfaceSplit)]
    if not splits:
        return
    own = list(structure._placed_volumes())
    volumes = [(v, n) for v, n in zip(own, _names(own))
               if v._axes is None or onp.linalg.det(onp.asarray(v._axes, dtype=float)) > 0]  # fmt: skip
    groups = {group.name: {v.name for v in group.parts} for group in structure._parts_in(structure._wing)}
    for split in splits:
        mine = groups.get(split.name, set())
        moving = [(v, n) for v, n in volumes if v.name in mine]
        fixed = [(v, n) for v, n in volumes if v.name not in mine and v.group != "film"]
        hinges = _hinge_lines(wing, split.name, split.hinge)
        limits = _hinge_limits(wing, split.name) if hinges else None
        if limits is None or not moving:
            continue
        for angle in sorted(limits, key=lambda a: (abs(a), a)):
            turned = []
            for volume, name in moving:  # About the hinge line of the panel nearest its center
                center = onp.mean(onp.asarray(volume.mesh()[0], dtype=float), axis=0)
                point, axis, _, _ = min(hinges, key=lambda h: onp.linalg.norm(onp.cross(center - h[0], h[1])))
                turned.append((_Turned(volume, point, axis, angle), name))
            meshes = [t.mesh()[0] for t, _ in turned]
            low, high = onp.min([m.min(axis=0) for m in meshes], axis=0), onp.max([m.max(axis=0) for m in meshes], axis=0)
            near = [(v, n) for v, n in fixed if onp.all((onp.asarray(v.mesh()[0]).min(axis=0) < high) & (onp.asarray(v.mesh()[0]).max(axis=0) > low))]
            found: list[Finding] = []
            _interference(near + turned, found)
            names = {n for _, n in turned}
            for finding in found:
                pair = finding.part.split(" / ")
                if len(pair) == 2 and (pair[0] in names) != (pair[1] in names):
                    out.append(Finding(finding.part, "interference",
                                       f"with '{split.name}' turned to {angle:+.1f} deg, a limit of its travel "
                                       f"(`deflection_limits_deg`): {finding.what}. Give the split more `bevel_deg` or "
                                       f"`gap`, or the surface less travel", finding.amount, finding.unit))  # fmt: skip


def _rotation(point: onp.ndarray, axis: onp.ndarray, angle_deg: float) -> onp.ndarray:
    """The 3 x 4 matrix of a turn by an angle [deg] about an axis through a point, by the right-hand rule (Rodrigues)."""
    c, s = onp.cos(onp.radians(angle_deg)), onp.sin(onp.radians(angle_deg))
    cross = onp.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    turn = c * onp.eye(3) + s * cross + (1 - c) * onp.outer(axis, axis)
    return onp.column_stack([turn, point - turn @ point])


def _outer_travel(wings: list, fuselages: list, splits: dict, out: list) -> None:
    """
    Each control surface with `deflection_limits_deg`, of a wing with a structure or without, by the wing's outer
    surface: its part aft of the hinge (a plane square to the chord through its hinge line; `gap` aft of it, on the
    split's hinge side, if a structure splits it, `splits`: by the wing's id and the surface's name, else on the side it
    turns toward, as AeroSandbox's deflected shape), over the panels it is on, turned to each limit, against the other
    parts of the airplane that it clears at rest: the fuselages (and booms), the other wings, and the other half of its
    own wing, whose surface turns with it (the same way if it is symmetric, the other way, within the limits, if not).
    Not against its own half, which its model joins without a gap at its ends. An overlap with a wing counts only
    outside the fuselages, where a wing modeled through one is built: it ends at the fuselage's side.
    At the plane of symmetry, an overlap with its other half counts only if it needs a gap at the surface's end wider
    than a builder leaves anyway: its split's `gap`, or `ControlSurfaceSplit`'s default without one.
    """
    import manifold3d

    from aerosandbox.manufacturing.wing_structure import ControlSurfaceSplit

    if not any(_limits(cs) for w in wings for xsec in w.xsecs for cs in xsec.control_surfaces):
        return

    def solid(points, faces):
        """A closed mesh [m] as a manifold [mm], its triangles turned outward."""
        points, faces = 1e3 * onp.asarray(points, dtype=float), onp.asarray(faces)
        a, b, c = (points[faces[:, k]] for k in range(3))
        if onp.sum(a * onp.cross(b, c)) < 0:  # Six times its volume: inside out
            faces = faces[:, ::-1]
        return manifold3d.Manifold(manifold3d.Mesh(vert_properties=onp.ascontiguousarray(points, dtype=onp.float32),
                                                   tri_verts=onp.ascontiguousarray(faces, dtype=onp.uint32)))  # fmt: skip

    def depth(a, b) -> tuple[float, float, Any]:
        """The overlap of a surface with another part: its volume [mm^3], its depth [mm] and itself."""
        overlap = a ^ b if id(b) in fuselage_ids or inside is None else (a ^ b) - inside
        volume, area = _volume_and_area(overlap)
        return volume, (2 * volume / area if area > 0 else 0.0), overlap

    mirror = onp.array([[1.0, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0]])
    bodies = []
    for f in fuselages:  # Its mesh, closed at its ends
        points, faces = (onp.asarray(x) for x in f.mesh_body(method="tri", tangential_resolution=36))
        ring = onp.arange(36)
        last = len(points) - 36
        points = onp.concatenate([points, points[:36].mean(axis=0, keepdims=True), points[last:].mean(axis=0, keepdims=True)])
        ends = [onp.column_stack([onp.full(36, len(points) - 2), (ring + 1) % 36, ring]),
                onp.column_stack([onp.full(36, len(points) - 1), last + ring, last + (ring + 1) % 36])]  # fmt: skip
        bodies.append((f.name or "fuselage", solid(points, onp.concatenate([faces, *ends]))))
    fuselage_ids = {id(b) for _, b in bodies}
    inside = sum((b for _, b in bodies[1:]), bodies[0][1]) if bodies else None  # What the fuselages hold
    halves = {}
    for w in wings:
        half = solid(*w.mesh_body(method="tri", chordwise_resolution=24, mesh_symmetric=False))
        halves[id(w)] = [half] + ([half.transform(mirror)] if w.symmetric else [])
    for wing in wings:
        name = wing.name or "wing"
        others = bodies + [(f"{w.name or 'wing'}" + (" (mirror)" if k else ""), h)
                           for w in wings if w is not wing for k, h in enumerate(halves[id(w)])]  # fmt: skip
        for surface_name in dict.fromkeys(cs.name for xsec in wing.xsecs[:-1] for cs in xsec.control_surfaces):
            surface = next(cs for xsec in wing.xsecs for cs in xsec.control_surfaces if cs.name == surface_name)
            limits, symmetric = _hinge_limits(wing, surface_name), surface.symmetric
            if limits is None:
                continue
            least, greatest = limits
            split = splits.get((id(wing), surface_name))
            parts = {}  # The surface's part of the wing, by the hinge side, and its fixed rest
            for side in ("lower", "upper") if split is None else (split.hinge,):
                hinges = _hinge_lines(wing, surface_name, side)
                if not hinges:
                    break
                moving = []
                for point, axis, _, ((o0, a0), (o1, a1)) in hinges:
                    outward = onp.sign((o1 - o0) @ a0[:, 1]) * a0[:, 1]
                    inward = -onp.sign((o1 - o0) @ a1[:, 1]) * a1[:, 1]
                    aft = a0[:, 0] - (a0[:, 0] @ axis) * axis
                    aft = aft / onp.linalg.norm(aft)
                    gap = 0.0 if split is None else split.gap
                    piece = halves[id(wing)][0]
                    for normal, at in ((outward, o0), (inward, o1), (aft, point + gap * aft)):
                        piece = piece.trim_by_plane(tuple(normal), float(1e3 * normal @ at))
                    moving.append((piece, 1e3 * point, axis))
                parts[side] = moving
            if not parts:
                continue

            def side(angle: float) -> str:
                return split.hinge if split is not None else "lower" if angle >= 0 else "upper"

            def turned(angle: float):
                pieces = parts[side(angle)]
                return [p.transform(_rotation(at, axis, angle)) for p, at, axis in pieces]

            def state(angle: float) -> list:
                """The other parts as they are when the surface of this half is at an angle."""
                if not wing.symmetric:
                    return others
                other = angle if symmetric else min(max(-angle, least), greatest)
                rest = halves[id(wing)][0]
                for piece, _, _ in parts[side(other)]:
                    rest = rest - piece
                own = [rest] + turned(other)
                return others + [(f"{name} (mirror)", sum(own[1:], own[0]).transform(mirror))]

            clear = {n for n, b in state(0.0) if depth(sum(turned(0.0)[1:], turned(0.0)[0]), b)[1] <= 1e3 * _THIN}
            for angle in sorted(limits, key=lambda a: (abs(a), a)):
                pieces = turned(angle)
                mine = sum(pieces[1:], pieces[0])
                for other, body in state(angle):
                    volume, deep, overlap = depth(mine, body)
                    if other in clear and deep > 1e3 * _THIN:
                        low, high = onp.reshape(overlap.bounding_box(), (2, 3))
                        where = ", ".join(f"{k} = {a:.1f} to {b:.1f} mm" for k, a, b in zip("xyz", low, high))
                        cure = "Cut the surface clear of it there, or give it less travel"
                        if other == f"{name} (mirror)" and low[1] <= 0 <= high[1]:  # At the plane of symmetry
                            gap_mm = float(onp.max(onp.abs([low[1], high[1]])))
                            if gap_mm <= 1e3 * (inspect.signature(ControlSurfaceSplit).parameters["gap"].default if split is None else split.gap):
                                continue  # Less than the gap that a builder leaves at a surface's end
                            cure = (f"Leave a gap of {onp.ceil(10 * gap_mm) / 10:.1f} mm or more at its end at the plane "
                                    f"of symmetry, whatever is beside it (a fixed part there is hit the same way), or "
                                    f"give it less travel")  # fmt: skip
                        out.append(Finding(f"{name}: {surface_name} / {other}", "interference",
                                           f"with '{surface_name}' turned to {angle:+.1f} deg, a limit of its travel "
                                           f"(`deflection_limits_deg`), its outer surface hits '{other}', which it clears "
                                           f"at rest: they overlap by {volume:.3f} mm^3, {deep:.3f} mm deep (2 x volume / "
                                           f"surface), where {where}. {cure}", volume, "mm^3"))  # fmt: skip


##### A structure built for a wing the airplane no longer has


def _structure_wing(structure, wings: list, out: list) -> "Wing | None":
    """The airplane's wing at a placed structure's place (the nearest in shape); a Finding where it differs from the
    wing that the structure was built for."""
    from aerosandbox.geometry import parts as tree

    if structure._wing is None:
        return None
    pose = None if structure._xyz is None else tree._Pose(structure._xyz, structure._axes)
    mirror = bool(structure._mirror) if structure.symmetric is None else bool(structure._wing.symmetric)
    outer = tree._made  # Placed as its volumes are (see `_placed_structure_volumes()`)
    tree._made = set() if outer is None else outer
    try:
        own = structure._wing._placed(pose, mirror, None)[0]
    finally:
        tree._made = outer
    if not wings:
        out.append(Finding(structure.name, "structure's wing", f"it was built for the wing '{own.name}', and the "
                                                                "airplane has no wing", float("inf"), "mm"))  # fmt: skip
        return None

    def points(wing) -> onp.ndarray:
        return onp.asarray(wing._skin_outlines()[0], dtype=float).reshape(-1, 3)

    for wing in wings:  # The same by value: no need to measure
        if wing == own:
            return wing
    mine = points(own)
    differences = [
        max(float(onp.max(onp.abs(_distances(w, mine)))), float(onp.max(onp.abs(_distances(own, points(w))))))
        for w in wings
    ]
    k = int(onp.argmin(differences))
    if differences[k] > _SAME:
        out.append(Finding(structure.name, "structure's wing",
                           f"it was built for a wing '{own.name}' that differs from the airplane's wing "
                           f"'{wings[k].name}' at its place by up to {1e3 * differences[k]:.3f} mm; to build it for the "
                           "new wing, put it in that wing's `parts`", 1e3 * differences[k], "mm"))  # fmt: skip
    return wings[k]


##### Hollows that a film bridges


def _film_bridges(structure: "WingStructure", wing: "Wing", own: list, names: list[str], tolerance_mm: float) -> list[Finding]:
    """
    Where a structure's films bridge a hollow of the wing's surface deeper than `tolerance_mm`, at each rib (at each
    cross-section of the wing, if the structure has no ribs): a film stretched over a side follows the convex hull of
    the side's points that it covers, and leaves a gap under each straight stretch of the hull that skips points. Each
    gap, by its depth (the farthest point's distance from that stretch), its x/c from end to end, and that of its
    deepest point; on the rib's piece nearest that point, by its unique name in `names` (of the placed volumes `own`),
    else on the structure. One half of a symmetric wing.
    """
    import shapely

    from aerosandbox.manufacturing.wing_structure import Film, _Build, _covers_edge

    films = [item for item in structure.items if isinstance(item, Film)]
    if not films:
        return []
    build = _Build(structure, wing)
    if build.ribs:
        stations = [(None, *build._rib_plane(item, f)) for item in build.ribs for f in item.stations]
    else:
        stations = [(f"at cross-section {i + 1} of the wing '{wing.name}', ", float(f), None) for i, f in enumerate(build.xsec_fractions)]
    ribs = [(v, n, shapely.Polygon(v.shape.outline), v.shape.thickness) for v, n in zip(own, names) if v.group == "rib"]

    def part_at(point: onp.ndarray) -> str:  # The rib's piece nearest a point of the surface, by its distance in 3D
        def distance(rib) -> float:
            local = onp.asarray(rib[0]._to_own_axes(point), dtype=float)
            return shapely.distance(rib[2], shapely.Point(local[:2])) + max(abs(local[2]) - rib[3] / 2, 0.0)

        return min(ribs, key=distance)[1] if ribs else structure.name

    out = []
    for where, f, plane in stations:
        st = build.station(f, plane)
        for c, film in enumerate(films):
            label = "the film" if len(films) == 1 else f"film {c + 1}"
            for side, turn in (("upper", -1), ("lower", 1)):  # Outward is to the left of the lower side, to the right of the upper one
                points, xc = st.side(side)  # From the leading edge to the trailing edge
                covered = onp.array([_covers_edge(film, side, x) for x in xc])
                points, xc = points[covered], xc[covered]
                hull: list[int] = []
                for k in range(len(points)):
                    while len(hull) > 1 and turn * _cross(points[hull[-1]] - points[hull[-2]], points[k] - points[hull[-2]]) <= 0:
                        hull.pop()
                    hull.append(k)
                for i, j in zip(hull[:-1], hull[1:]):
                    if j - i < 2:
                        continue
                    along = (points[j] - points[i]) / onp.linalg.norm(points[j] - points[i])
                    depths = onp.abs(_cross(along, points[i + 1 : j] - points[i]))
                    deepest = int(onp.argmax(depths))
                    depth = 1e3 * float(depths[deepest])
                    if depth > tolerance_mm:
                        point = points[i + 1 + deepest]
                        out.append(Finding(structure.name if where else part_at(st.to_3d(point)), "film bridges",
                                           f"{where or ''}{label} of '{structure.name}' bridges a hollow of the {side} side "
                                           f"from x/c {xc[i]:.3f} to {xc[j]:.3f}, {depth:.3f} mm deep at x/c "
                                           f"{xc[i + 1 + deepest]:.3f} (limit {tolerance_mm:.3f} mm)", depth, "mm"))  # fmt: skip
    return out


def _cross(a: onp.ndarray, b: onp.ndarray) -> onp.ndarray:
    """The cross product of 2D vectors (..., 2), a number each."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
