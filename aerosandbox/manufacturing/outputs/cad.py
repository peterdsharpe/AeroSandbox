"""
The CAD of an airplane's tree of parts: one STEP assembly of everything, and an STL file of each part, in mm.

The wings' and fuselages' outer surfaces are those of the shared loft (`aerosandbox.geometry._cad`), at zero deflection:
faceted by default, which is AeroSandbox's own straight loft exactly. Every `Volume` is the B-rep of its shape. Mirror
twins are mirrored geometry, never a mirrored `Location`, which would make an inside-out solid.

Experimental: its names, arguments and results may change in any 5.x release.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as onp

from aerosandbox._files import _path, _to_write
from aerosandbox._optional_packages import optional_package
from aerosandbox.geometry.part_shapes import _tessellation

if TYPE_CHECKING:
    import cadquery as cq

    from aerosandbox.geometry._cad import _Surface
    from aerosandbox.geometry.airplane import Airplane
    from aerosandbox.geometry.parts import Volume

_DEFAULT_COLOR = "#b0b0b0"


def _check(airplane: "Airplane", what: str) -> tuple:
    """The placed volumes of an airplane of numbers, or one clear error (see `numbers_only()`)."""
    from aerosandbox.geometry._common import numbers_only

    numbers_only(airplane, what)
    volumes = airplane.volumes
    for volume in volumes:
        batch = onp.shape(volume._xyz)[:-1] if volume._xyz is not None else ()
        if batch:
            numbers_only(None, what, batch)
    return volumes


def _shape_solid(shape) -> "cq.Shape":
    """The B-rep of a volume's shape, in its own axes [m]."""
    import cadquery as cq

    from aerosandbox.geometry.parts import Box, Cylinder, Ellipsoid, Mesh

    if hasattr(shape, "_solid"):
        return shape._solid()
    if isinstance(shape, Box):
        x, y, z = (float(s) for s in shape.size)
        return cq.Solid.makeBox(x, y, z, pnt=cq.Vector(-x / 2, -y / 2, -z / 2))
    if isinstance(shape, Cylinder):
        r, length = float(shape.radius), float(shape.length)
        return cq.Solid.makeCylinder(r, length, pnt=cq.Vector(-length / 2, 0, 0), dir=cq.Vector(1, 0, 0))
    if isinstance(shape, Ellipsoid):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform  # ty: ignore[missing-module-member]
        from OCP.gp import gp_GTrsf  # ty: ignore[missing-module-member]

        transform = gp_GTrsf()
        for i, a in enumerate(shape.semi_axes, start=1):
            transform.SetValue(i, i, float(a))
        sphere = cq.Solid.makeSphere(1.0, angleDegrees1=-90, angleDegrees2=90)
        return cq.Shape.cast(BRepBuilderAPI_GTransform(sphere.wrapped, transform, True).Shape())
    if isinstance(shape, Mesh):
        points = onp.asarray(shape.points, dtype=float)
        faces = [
            cq.Face.makeFromWires(cq.Wire.makePolygon([cq.Vector(*points[i]) for i in face], close=True))
            for face in shape.faces
        ]
        return cq.Solid.makeSolid(cq.Shell.makeShell(faces))
    raise TypeError(f"No B-rep for the shape {type(shape).__name__}.")


def _transformed(solid: "cq.Shape", axes, xyz) -> "cq.Shape":
    """The solid [m], turned by `axes` (columns: its axes, a rotation) and moved by `xyz` [m], in mm, as new geometry."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform  # ty: ignore[missing-module-member]
    from OCP.gp import gp_Trsf  # ty: ignore[missing-module-member]

    trsf = gp_Trsf()
    a, t = onp.asarray(axes, dtype=float), 1000 * onp.asarray(xyz, dtype=float)
    trsf.SetValues(*a[0], t[0], *a[1], t[1], *a[2], t[2])
    return cq.Shape.cast(BRepBuilderAPI_Transform(solid.scale(1000).wrapped, trsf, True).Shape())


def _volume_solid(volume: "Volume", as_placed: bool = True) -> "cq.Shape":
    """
    The B-rep of a volume, in mm: in airplane axes as placed (`airplane.volumes`), or with `as_placed=False` in its own
    axes (a mirror twin mirrored about its own XZ plane), as it is made or printed.
    """
    with optional_package("cad"):
        import cadquery  # noqa: F401

    solid = _shape_solid(volume._get_shape())
    axes = onp.eye(3) if volume._axes is None else onp.asarray(volume._axes, dtype=float)
    xyz = onp.zeros(3) if volume._xyz is None else onp.asarray(volume._xyz, dtype=float)
    mirrored = onp.linalg.det(axes) < 0
    if not as_placed:
        placed = _transformed(solid, onp.eye(3), onp.zeros(3))
        return placed.mirror("XZ") if mirrored else placed
    if mirrored:  # The twin: its unmirrored pose, then mirrored geometry
        flip = onp.array([1.0, -1.0, 1.0])
        return _transformed(solid, axes * flip[:, None], xyz * flip).mirror("XZ")
    return _transformed(solid, axes, xyz)


def _names(volumes) -> list[str]:
    """A unique name for each placed volume: its own, and for a mirror twin its own with " (mirror)"."""
    names, seen = [], set()
    for volume in volumes:
        axes = volume._axes
        base = volume.name + (" (mirror)" if axes is not None and onp.linalg.det(onp.asarray(axes, float)) < 0 else "")
        name, i = base, 1
        while name in seen:
            name, i = f"{base} {i}", i + 1
        seen.add(name)
        names.append(name)
    return names


def _write_stl(path: Path, points: onp.ndarray, faces: onp.ndarray) -> None:
    """Write a mesh as a binary STL file."""
    corners = points[faces]
    normals = onp.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= onp.maximum(onp.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    records = onp.zeros(len(faces), dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    records["normal"], records["corners"] = normals, corners
    with open(_to_write(path), "wb") as file:
        file.write(b"AeroSandbox".ljust(80, b" "))
        file.write(onp.uint32(len(faces)).tobytes())
        file.write(records.tobytes())


def _color(color) -> "cq.Color":
    import cadquery as cq
    from matplotlib.colors import to_rgba

    return cq.Color(*to_rgba(_DEFAULT_COLOR if color is None else color))


def export_step(
    airplane: "Airplane",
    path: str | Path,
    surface: _Surface = "faceted",
) -> "cq.Assembly":
    """
    Write the airplane as one STEP assembly, in mm, with a named and colored solid for each part: the outer surfaces of
    its wings (each half) and fuselages, at zero deflection, and every `Volume` with its B-rep. Each part has its own name (with a
    number after it where two would share one); the assembly has the airplane's name, with " (airplane)" after it if
    a part has that name.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    airplane : Airplane
        The airplane, numbers of one airplane (after a solve, `sol(airplane)`).
    path : str | Path
        The STEP file.
    surface : Literal["faceted", "spline"]
        The wings' outer surfaces: "faceted", polygons whose corners are on AeroSandbox's surface, or "spline",
        AeroSandbox's surface itself, smooth, but for trailing edges thickened to 0.1% of the chord (see
        `aerosandbox.geometry._cad.wing_surface()`).

    Returns
    -------
    cq.Assembly
        The assembly that was written.
    """
    volumes = _check(airplane, "`mfg.export_step()`")  # Before the import: the error needs no CadQuery
    with optional_package("cad"):
        import cadquery as cq

    from aerosandbox._callers import _user_stacklevel
    from aerosandbox.geometry._cad import flat_text, fuselage_surface, wing_surface

    parts: list[tuple] = []  # (solid, unique name, color), named before the assembly, which may not share a name
    names: set[str] = set()

    def add(solid, name: str, color) -> None:
        unique, i = name, 1
        while unique in names:
            unique, i = f"{name} {i}", i + 1
        names.add(unique)
        parts.append((solid, unique, color))

    for wing in airplane.wings:
        name = wing.name or "wing"
        result = wing_surface(wing, surface, measure=False)
        if result.flat:  # Its sheet is in the file
            warnings.warn(f"Wing '{name}': {flat_text(result.flat)}.", stacklevel=_user_stacklevel())
        for i, solid in enumerate(result.solids):
            add(solid, name if i == 0 else f"{name} (mirror)", getattr(wing, "color", None))
    for fuselage in airplane.fuselages:
        add(fuselage_surface(fuselage).solids[0], fuselage.name or "fuselage", getattr(fuselage, "color", None))
    for volume, name in zip(volumes, _names(volumes)):
        add(_volume_solid(volume), name, volume.color)
    base = title = airplane.name or "airplane"
    i = 1
    while title in names:  # A part keeps its own name
        title, i = f"{base} (airplane)" + (f" {i}" if i > 1 else ""), i + 1
    assembly = cq.Assembly(name=title)
    for solid, name, color in parts:
        assembly.add(solid, name=name, color=_color(color))
    assembly.export(str(_to_write(path)), exportType="STEP")
    return assembly


def export_stl(
    airplane: "Airplane",
    folder: str | Path,
    group: str | None = None,
    as_printed: bool = False,
    tolerance_mm: float = 0.01,
    angular_tolerance_deg: float = 5.0,
) -> list[Path]:
    """
    Write an STL file of each part (each placed `Volume`, mirror twins too), in mm, named after the part.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    airplane : Airplane
        The airplane, numbers of one airplane.
    folder : str | Path
        Where to write the files; made if missing.
    group : str | None
        Only the parts of this group, such as "printed". None: all parts.
    as_printed : bool
        False: in airplane axes, where the parts sit. True: each in its own axes, as it is made or printed.
    tolerance_mm : float
        The largest distance of the triangles from the B-rep [mm].
    angular_tolerance_deg : float
        The largest angle between the normals of neighboring triangles on a curved face [degrees].

    Returns
    -------
    list[Path]
        The files written.
    """
    volumes = _check(airplane, "`mfg.export_stl()`")  # Before the import: the error needs no CadQuery
    with optional_package("cad"):
        import cadquery  # noqa: F401

    folder = _path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written, taken = [], set()
    for volume, name in zip(volumes, _names(volumes)):
        if group is not None and volume.group != group:
            continue
        # A name of its own also as a file's, where letters may not differ by case alone (macOS, Windows)
        base = re.sub(r"[^\w.-]+", "_", name).strip("_")
        stem, i = base, 1
        while stem.casefold() in taken:
            stem, i = f"{base}_{i}", i + 1
        taken.add(stem.casefold())
        file = folder / (stem + ".stl")
        solid = _volume_solid(volume, as_placed=not as_printed)
        _write_stl(file, *_tessellation(solid, tolerance_mm, float(onp.deg2rad(angular_tolerance_deg))))
        written.append(file)
    return written
