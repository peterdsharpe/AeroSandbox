"""
The shapes of the parts that an airplane is built from, for `asb.Volume(shape=...)`: a flat part cut from a sheet
(`Extrusion`), a length of stock along a path (`Sweep`), and any solid of CadQuery (`BRep`).

Like `Box` and `Mesh`, each gives its volume, centroid, inertia, mesh and signed distance in its own axes [m]. Their
mass properties come from the same geometry as their CAD: in closed form for `Extrusion` and `Sweep`, and from
OpenCASCADE's adaptive integration for `BRep` (never from `Shape.Volume()`, which is not accurate enough for lofts).

They take numbers only, as after a solve (`sol(airplane)`): their cuts and booleans have no derivatives to follow.
"""

from __future__ import annotations

import io
import weakref
from typing import TYPE_CHECKING, Any, Sequence

import numpy as onp

from aerosandbox._optional_packages import optional_package
from aerosandbox.common import AeroSandboxObject
from aerosandbox.geometry.common import numbers_only

if TYPE_CHECKING:
    import cadquery as cq


def _ring(points, what: str) -> onp.ndarray:
    """A closed polyline (n, 2) as an array of numbers, without the repeated first point."""
    numbers_only(points, what)
    ring = onp.asarray(getattr(points, "coordinates", points), dtype=float)
    if ring.ndim != 2 or ring.shape[1] != 2:
        batch = ring.shape[:-2] if ring.ndim > 2 else ()
        if batch:
            numbers_only(None, what, batch)
        raise ValueError(f"{what} needs a polygon of shape (n, 2), not {ring.shape}.")
    if len(ring) > 1 and onp.all(ring[0] == ring[-1]):
        ring = ring[:-1]
    if len(ring) < 3:
        raise ValueError(f"{what} needs a polygon of at least 3 points.")
    return ring


def _moments(ring: onp.ndarray) -> onp.ndarray:
    """
    The integrals over a polygon of [1, u, v, u^2, v^2, u v] (by Green's theorem, exact for straight edges), signed: positive
    if it runs counterclockwise.
    """
    u, v = ring[:, 0], ring[:, 1]
    u1, v1 = onp.roll(u, -1), onp.roll(v, -1)
    cross = u * v1 - u1 * v
    return onp.array(
        [
            onp.sum(cross) / 2,
            onp.sum((u + u1) * cross) / 6,
            onp.sum((v + v1) * cross) / 6,
            onp.sum((u * u + u * u1 + u1 * u1) * cross) / 12,
            onp.sum((v * v + v * v1 + v1 * v1) * cross) / 12,
            onp.sum((u * v1 + 2 * u * v + 2 * u1 * v1 + u1 * v) * cross) / 24,
        ]
    )


def _inertia_from_second(second: onp.ndarray, center: onp.ndarray, volume: float) -> onp.ndarray:
    """The inertia per mass about the centroid, from the second moments about the origin, as `Mesh` gives it."""
    covariance = second / volume - onp.outer(center, center)
    return onp.trace(covariance) * onp.eye(3) - covariance


def _distance_to_rings(points: onp.ndarray, rings: list[onp.ndarray]) -> onp.ndarray:
    """The signed distance in the plane from points (..., 2) to polygons with holes (the first ring is the outline)."""
    distance = onp.full(points.shape[:-1], onp.inf)
    inside = onp.zeros(points.shape[:-1], dtype=bool)
    for ring in rings:
        a, b = ring, onp.roll(ring, -1, axis=0)
        d = b - a
        p = points[..., None, :]
        t = onp.clip(onp.sum((p - a) * d, axis=-1) / onp.sum(d * d, axis=-1), 0, 1)
        distance = onp.minimum(distance, onp.min(onp.linalg.norm(p - a - t[..., None] * d, axis=-1), axis=-1))
        # Even-odd rule: a ray along +u crosses the edges
        crosses = (a[:, 1] > p[..., 1]) != (b[:, 1] > p[..., 1])
        at = a[:, 0] + (p[..., 1] - a[:, 1]) * d[:, 0] / onp.where(d[:, 1] == 0, 1, d[:, 1])
        inside ^= onp.sum(crosses & (p[..., 0] < at), axis=-1) % 2 == 1
    return onp.where(inside, -distance, distance)


def _box_distance(q: onp.ndarray) -> onp.ndarray:
    """The signed distance from q = |point| - half size, as in `Box`."""
    return onp.linalg.norm(onp.maximum(q, 0), axis=-1) + onp.minimum(onp.max(q, axis=-1), 0)


def _closed_mesh(points: onp.ndarray, faces: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
    """The mesh, with its faces turned to point out if they point in."""
    a, b, c = (points[faces[:, k]] for k in range(3))
    if onp.sum(a * onp.cross(b, c)) < 0:
        faces = faces[:, ::-1]
    return points, faces


class Extrusion(AeroSandboxObject):
    """
    A flat part, cut from a sheet: an outline with holes in the (u, v) plane of its own axes (x, y), extruded through its
    `thickness` along z, from -thickness/2 to thickness/2: centered, where Feather's `FlatPart` has its back face at
    w = 0 (so a placement from there moves by thickness/2 along w).

    Its mass properties are exact, in closed form from the polygons, with thickness^2 / 12 through the thickness. Its
    mesh is a constrained triangulation of the polygon (it needs shapely), and its B-rep a prism.

    Parameters
    ----------
    outline : array-like | Polygon
        The outline, (n, 2) [m], in either direction.
    thickness : float
        The thickness [m], as of the sheet.
    holes : list
        Holes, each (n, 2) [m], inside the outline.
    grain : array-like
        The direction of the grain in the (u, v) plane, for nesting it on a sheet.
    marks : list
        Lines to mark on the part, each (n, 2) [m]: a spar's place, a datum. They have no mass.
    """

    def __init__(
        self,
        outline,
        thickness: float,
        holes: Sequence = (),
        grain=(1.0, 0.0),
        marks: Sequence = (),
    ):
        what = "`asb.Extrusion`"
        numbers_only([thickness, grain, list(marks)], what)
        self.outline = _ring(outline, what)
        self.holes = [_ring(hole, what) for hole in holes]
        self.thickness = float(thickness)
        if not self.thickness > 0:
            raise ValueError(f"An `Extrusion` needs a positive thickness, not {thickness}.")
        self.grain = onp.asarray(grain, dtype=float)
        self.marks = [onp.asarray(mark, dtype=float) for mark in marks]

    def __repr__(self) -> str:
        return f"Extrusion ({len(self.outline)} points, {len(self.holes)} holes, {self.thickness * 1e3:g} mm thick)"

    def _plane_moments(self) -> onp.ndarray:
        """The integrals over the area, holes taken out, of [1, u, v, u^2, v^2, u v]."""
        m = _moments(self.outline)
        total = onp.sign(m[0]) * m
        for hole in self.holes:
            m = _moments(hole)
            total = total - onp.sign(m[0]) * m
        return total

    def area(self) -> float:
        """The area of the outline, holes taken out [m^2]."""
        return float(self._plane_moments()[0])

    def volume(self):
        return self.area() * self.thickness

    def _centroid(self):
        m = self._plane_moments()
        return onp.array([m[1] / m[0], m[2] / m[0], 0.0])

    def _inertia_per_mass(self):
        m, t = self._plane_moments(), self.thickness
        second = t * onp.array(
            [[m[3], m[5], 0.0], [m[5], m[4], 0.0], [0.0, 0.0, m[0] * t**2 / 12]]
        )
        return _inertia_from_second(second, self._centroid(), self.volume())

    def mesh(self):
        rings = [onp.asarray(r, dtype=float) for r in (self.outline, *self.holes)]
        key = (float(self.thickness), *((r.shape, r.tobytes()) for r in rings))
        found = _MESHES.pop(key, None)
        if found is None:
            found = self._mesh()
            if len(_MESHES) >= _FLAT_SIZE:
                del _MESHES[next(iter(_MESHES))]  # The one used longest ago
        _MESHES[key] = found  # Last: the newest
        return found[0].copy(), found[1].copy()

    def _mesh(self):
        with optional_package():
            import shapely

        rings = [self.outline, *self.holes]
        plane = onp.concatenate(rings)
        index = {tuple(p): i for i, p in enumerate(plane)}
        triangles = shapely.constrained_delaunay_triangles(shapely.Polygon(self.outline, self.holes))
        caps = onp.array(
            [[index[tuple(p)] for p in onp.asarray(tri.exterior.coords)[:3]] for tri in triangles.geoms]
        )
        n = len(plane)
        # Each triangle's normal along -z on the bottom face, +z on top
        a, b, c = (plane[caps[:, k]] for k in range(3))
        up = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0] > 0
        caps = onp.where(up[:, None], caps, caps[:, ::-1])
        faces = [caps[:, ::-1], caps + n]
        start = 0
        for ring in rings:
            i = start + onp.arange(len(ring))
            j = start + (onp.arange(len(ring)) + 1) % len(ring)
            # Outward for a counterclockwise outline; the check below turns each ring's wall as needed
            wall = onp.concatenate([onp.stack([i, j, j + n], 1), onp.stack([i, j + n, i + n], 1)])
            counterclockwise = _moments(ring)[0] > 0
            is_outline = start == 0
            faces.append(wall if counterclockwise == is_outline else wall[:, ::-1])
            start += len(ring)
        t = self.thickness / 2
        points = onp.concatenate(
            [onp.column_stack([plane, onp.full(n, -t)]), onp.column_stack([plane, onp.full(n, t)])]
        )
        return points, onp.concatenate(faces)

    def signed_distance(self, points):
        points = onp.asarray(points, dtype=float)
        across = _distance_to_rings(points[..., :2], [self.outline, *self.holes])
        through = onp.abs(points[..., 2]) - self.thickness / 2
        q = onp.stack([across, through], axis=-1)
        return onp.linalg.norm(onp.maximum(q, 0), axis=-1) + onp.minimum(onp.max(q, axis=-1), 0)

    def _solid(self) -> "cq.Shape":
        """The B-rep, a prism, in its own axes [m]."""
        with optional_package("cad"):
            import cadquery as cq

        def wire(ring):
            return cq.Wire.makePolygon([cq.Vector(u, v, 0) for u, v in ring], close=True)

        face = cq.Face.makeFromWires(wire(self.outline), [wire(hole) for hole in self.holes])
        t = self.thickness
        return cq.Solid.extrudeLinear(face, cq.Vector(0, 0, t)).translate(cq.Vector(0, 0, -t / 2))


class Sweep(AeroSandboxObject):
    """
    A length of stock along a path: a strip, a rod, a tube, along a polyline in its own axes.

    The section is a rectangle (`section=(width, height)`), whose height lies along `up` and whose width across it, or a
    circle (`section=diameter`), hollow with `inner_diameter` for a tube. Its mass properties are those of each straight
    piece as a rod of its length, plus the section's own inertia about the path, in closed form. At a bend, the pieces
    are counted to the corner point, as their lengths along the path: the volume of a rectangle's mitered B-rep is the
    same, but its centroid differs a little (6e-6 m on legs of 1 m at a right angle), and a round section's B-rep
    differs by about 1e-5 in volume (OpenCASCADE's integration). Each piece keeps its height along `up`, in its mesh and
    its B-rep alike, so on a bend out of one plane the pieces meet with a small step at the miter. A repeated point of
    the path (a piece of zero length) is left out.

    Its ends are square to the path, or cut by planes through the path's end points (`start_normal`, `end_normal`),
    such as a wing's end plane or a kink's, where two pieces meet without a gap or an overlap. A cut end keeps the
    volume (what it takes on one side of the path, it adds on the other), and moves the centroid and the inertia, in
    closed form too; the mesh, the signed distance and the B-rep end on the planes.
    The signed distance is exact, but outside near the rim of a round section's cut end, where it is the distance to
    the side and the end's plane combined as for a square end: there it errs by up to about the slope of the cut times
    the distance.

    Parameters
    ----------
    section : float | tuple[float, float]
        The diameter [m] of a round section, or (width, height) [m] of a rectangle.
    path : array-like
        The polyline (n, 3) [m] that the section's center follows.
    up : str | array-like | None
        The direction of the section's height ("x", "y", "z", or a vector), projected across each piece. A rectangle
        along `up` raises a ValueError that names the piece; for a round section, it does not matter. None (the
        default): "z", or "x" for a piece along z.
    inner_diameter : float
        The inner diameter of a tube [m]; 0 for a solid section.
    start_normal, end_normal : array-like | None
        The normal (3,) of the plane that cuts the path's start (end), through the path's first (last) point; its sign
        does not matter (the piece keeps the side of its path). None (the default): square to the first (last) piece.
        A plane that leaves an edge along the piece of no length (one nearly along the path) raises a ValueError.
    """

    start_normal = None  # Square ends, also for a `Sweep` saved before they could be cut
    end_normal = None

    def __init__(self, section, path, up=None, inner_diameter: float = 0.0, start_normal=None, end_normal=None):
        what = "`asb.Sweep`"
        numbers_only([section, path, up, inner_diameter, start_normal, end_normal], what)
        path = onp.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2:
            if path.ndim > 2:
                numbers_only(None, what, path.shape[:-2])
            raise ValueError(f"A `Sweep` needs a path of shape (n, 3), n >= 2, not {path.shape}.")
        if isinstance(section, (int, float, onp.number)) or onp.ndim(section) == 0:
            self.section = float(section)
        else:
            self.section = tuple(float(s) for s in section)
            if len(self.section) != 2:
                raise ValueError("A `Sweep`'s `section` is a diameter or (width, height).")
            if inner_diameter:
                raise ValueError("Only a round section (a diameter) has an `inner_diameter`.")
        if not onp.any(onp.diff(path, axis=0)):
            raise ValueError("A `Sweep` needs a path of some length, not one point.")
        self.path = path
        self.up = up
        self.inner_diameter = float(inner_diameter)
        if start_normal is not None:
            self.start_normal = onp.asarray(start_normal, dtype=float)
        if end_normal is not None:
            self.end_normal = onp.asarray(end_normal, dtype=float)
        self._pieces()  # Raises for a rectangle along `up`, or for a cut of no length

    def __repr__(self) -> str:
        return f"Sweep ({self.length() * 1e3:g} mm)"

    def length(self) -> float:
        """The length along the path [m]."""
        return float(onp.sum(onp.linalg.norm(onp.diff(self.path, axis=0), axis=1)))

    def _section_moments(self) -> tuple[float, float, float]:
        """The area [m^2], and its second moments about the center across the path and along `up` [m^4]."""
        if isinstance(self.section, tuple):
            w, h = self.section
            return w * h, w**3 * h / 12, w * h**3 / 12
        d, di = self.section, self.inner_diameter
        second = onp.pi * (d**4 - di**4) / 64
        return onp.pi * (d**2 - di**2) / 4, second, second

    def _frames(self):
        """For each piece: its start, its length, and its axes (across, up, along) as rows."""
        from aerosandbox.geometry.parts import _AXES

        frames = []
        for i, (a, b) in enumerate(zip(self.path[:-1], self.path[1:])):
            length = float(onp.linalg.norm(b - a))
            if length == 0:
                continue  # A repeated point
            along = (b - a) / length
            name = "z" if self.up is None else self.up
            up = onp.asarray(_AXES[name] if isinstance(name, str) else name, dtype=float)
            if self.up is None and abs(along[2]) > 0.999:
                up = onp.array([1.0, 0.0, 0.0])
            up = up / onp.linalg.norm(up)
            up = up - onp.dot(up, along) * along
            if onp.linalg.norm(up) < 1e-9:
                if isinstance(self.section, tuple):
                    raise ValueError(
                        f"The piece {i} of this `Sweep` (from {a} to {b}) runs along `up` = {self.up}, so the height of "
                        "its rectangle has no direction. Give an `up` across it."
                    )
                up = onp.eye(3)[onp.argmin(onp.abs(along))]  # A round section: any direction across it
                up = up - onp.dot(up, along) * along
            up = up / onp.linalg.norm(up)
            frames.append((a, length, onp.stack([onp.cross(up, along), up, along])))
        return frames

    def _reach(self, slope: onp.ndarray) -> float:
        """The most that the linear function slope . (across, up) takes over the section [m]."""
        if isinstance(self.section, tuple):
            return float(abs(slope[0]) * self.section[0] / 2 + abs(slope[1]) * self.section[1] / 2)
        return float(onp.linalg.norm(slope) * self.section / 2)

    def _pieces(self):
        """
        For each piece: its start, its length, its axes (as `_frames()`), and the slopes (2, 2) of its start's and its
        end's planes, each along the piece z = slope . (across, up) from its square end (0 for a square end).
        """
        frames = self._frames()
        out = []
        for i, (start, length, axes) in enumerate(frames):
            slopes = onp.zeros((2, 2))
            for k, normal in ((0, self.start_normal if i == 0 else None), (1, self.end_normal if i == len(frames) - 1 else None)):
                if normal is not None:
                    n = axes @ onp.asarray(normal, dtype=float)  # (across, up, along)
                    slopes[k] = -n[:2] / n[2] if n[2] != 0 else onp.inf
            if not self._reach(slopes[1] - slopes[0]) < length:
                raise ValueError(
                    f"The cut ends of this `Sweep` (normals {self.start_normal} and {self.end_normal}) leave an edge of "
                    f"its piece {i} (from {start} to {start + axes[2] * length}) of no length: give normals nearer its path."
                )
            out.append((start, length, axes, slopes))
        return out

    def volume(self):
        return self._section_moments()[0] * self.length()  # A cut through the path's end keeps it

    def _second(self):
        area, across, high = self._section_moments()
        first, second = onp.zeros(3), onp.zeros((3, 3))
        for start, length, axes, slopes in self._pieces():
            middle = start + axes[2] * length / 2
            first += area * length * middle
            second += area * length * (onp.outer(middle, middle) + onp.outer(axes[2], axes[2]) * length**2 / 12)
            second += length * (across * onp.outer(axes[0], axes[0]) + high * onp.outer(axes[1], axes[1]))
            if onp.any(slopes):
                # What the cuts add, in the piece's own (across, up, along) from its start: the integrals of the
                # wedges between the square ends and the planes, over the section (whose odd moments are zero)
                (b0, c0), (b1, c1) = slopes
                moment = onp.array([(b1 - b0) * across, (c1 - c0) * high, ((b1**2 - b0**2) * across + (c1**2 - c0**2) * high) / 2])
                local = onp.zeros((3, 3))
                local[0, 2] = local[2, 0] = length * b1 * across
                local[1, 2] = local[2, 1] = length * c1 * high
                local[2, 2] = length * (b1**2 * across + c1**2 * high)
                moved = moment @ axes
                first += moved
                second += onp.outer(start, moved) + onp.outer(moved, start) + axes.T @ local @ axes
        return first, second

    def _centroid(self):
        return self._second()[0] / self.volume()

    def _inertia_per_mass(self):
        return _inertia_from_second(self._second()[1], self._centroid(), self.volume())

    def _outline(self, n: int = 24) -> onp.ndarray:
        """The section's outline (k, 2) in (across, up), counterclockwise."""
        if isinstance(self.section, tuple):
            w, h = self.section
            return onp.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
        theta = onp.linspace(0, 2 * onp.pi, n, endpoint=False)
        return self.section / 2 * onp.column_stack([onp.cos(theta), onp.sin(theta)])

    def _piece_mesh(self, start, length, axes, slopes, outline=None) -> tuple[onp.ndarray, onp.ndarray]:
        """A closed mesh of one straight piece (of a tube: of its outer surface), its ends on their planes; of the
        section's `_outline()`, or of a given outline (k, 2)."""
        outline = self._outline() if outline is None else outline
        k = len(outline)
        i = onp.arange(k)
        j = (i + 1) % k
        fan = onp.arange(1, k - 1)
        ring = outline[:, :1] * axes[0] + outline[:, 1:] * axes[1] + start
        points = onp.concatenate(
            [ring + axes[2] * (outline @ slopes[0])[:, None], ring + axes[2] * (length + outline @ slopes[1])[:, None]]
        )
        faces = onp.concatenate(
            [
                onp.stack([i, j, j + k], 1),
                onp.stack([i, j + k, i + k], 1),
                onp.stack([0 * fan, fan + 1, fan], 1),
                onp.stack([0 * fan + k, fan + k, fan + 1 + k], 1),
            ]
        )
        return points, faces

    def mesh(self):
        """A closed mesh of each straight piece (of a tube: of its outer surface), its cut ends on their planes."""
        points, faces = [], []
        for piece in self._pieces():
            p, f = self._piece_mesh(*piece)
            faces.append(f + sum(len(q) for q in points))
            points.append(p)
        return _closed_mesh(onp.concatenate(points), onp.concatenate(faces))

    def signed_distance(self, points):
        """The distance to the nearest straight piece, negative inside (see the class for a round section's cut end)."""
        from aerosandbox.geometry.parts import Mesh

        points = onp.asarray(points, dtype=float)
        distance = onp.full(points.shape[:-1], onp.inf)
        for start, length, axes, slopes in self._pieces():
            local = (points - start) @ axes.T
            if isinstance(self.section, tuple) and onp.any(slopes):  # A convex polyhedron, which its mesh is exactly
                d = Mesh(*_closed_mesh(*self._piece_mesh(start, length, axes, slopes))).signed_distance(points)
                distance = onp.minimum(distance, d)
                continue
            if onp.any(slopes):  # How far past each end's plane, along its normal
                tilt = onp.sqrt(1 + onp.sum(slopes**2, axis=1))
                along = onp.maximum(
                    (local[..., :2] @ slopes[0] - local[..., 2]) / tilt[0],
                    (local[..., 2] - length - local[..., :2] @ slopes[1]) / tilt[1],
                )
            else:
                along = onp.abs(local[..., 2] - length / 2) - length / 2
            local[..., 2] -= length / 2
            if isinstance(self.section, tuple):
                d = _box_distance(onp.abs(local) - onp.array([*self.section, length]) / 2)
            else:
                radial = onp.linalg.norm(local[..., :2], axis=-1)
                across = onp.maximum(radial - self.section / 2, self.inner_diameter / 2 - radial)
                q = onp.stack([across, along], axis=-1)
                d = onp.linalg.norm(onp.maximum(q, 0), axis=-1) + onp.minimum(onp.max(q, axis=-1), 0)
            distance = onp.minimum(distance, d)
        return distance

    def _solid(self) -> "cq.Shape":
        """
        The B-rep in its own axes [m]: each straight piece a prism of its section in its own frame (as the mesh's), cut
        by its end planes (at a bend, the plane that halves it, so that a bend in one plane is mitered exactly; at the
        path's ends, square or the cut), the pieces fused.
        """
        with optional_package("cad"):
            import cadquery as cq

        pieces = self._pieces()
        size = float(onp.max(onp.atleast_1d(onp.asarray(self.section, dtype=float))))
        big = 4 * (self.length() + size)  # Longer and wider than any piece
        out = []
        for i, (start, length, axes, _) in enumerate(pieces):
            along = axes[2]
            origin = start - along * big
            plane = cq.Plane(origin=cq.Vector(*origin), xDir=cq.Vector(*axes[0]), normal=cq.Vector(*along))
            if isinstance(self.section, tuple):
                face = cq.Face.makeFromWires(cq.Wire.makePolygon([plane.toWorldCoords((u, v)) for u, v in self._outline()], close=True))
            else:
                circle = lambda d: cq.Wire.makeCircle(d / 2, cq.Vector(*origin), cq.Vector(*along))
                face = cq.Face.makeFromWires(circle(self.section), [circle(self.inner_diameter)] if self.inner_diameter else [])
            solid: Any = cq.Solid.extrudeLinear(face, cq.Vector(*(along * (length + 2 * big))))
            first = self.start_normal if i == 0 and self.start_normal is not None else (along if i == 0 else pieces[i - 1][2][2] + along)
            last = self.end_normal if i == len(pieces) - 1 and self.end_normal is not None else (
                along if i == len(pieces) - 1 else pieces[i + 1][2][2] + along
            )
            for point, normal, sign in ((start, first, 1.0), (start + along * length, last, -1.0)):
                n = onp.asarray(normal, dtype=float) / onp.linalg.norm(normal)
                inward = sign * (n if n @ along > 0 else -n)  # Toward the piece
                half = cq.Face.makePlane(big, big, basePnt=cq.Vector(*point), dir=cq.Vector(*inward))  # Centered there
                solid = solid.intersect(cq.Solid.extrudeLinear(half, cq.Vector(*(inward * (length + 2 * big)))))
            out.append(solid)
        solid = out[0].fuse(*out[1:]).clean() if len(out) > 1 else out[0]
        solids = solid.Solids()
        return solids[0] if len(solids) == 1 else solid


# The mass properties of each shape of a `BRep`, while it lives: a shape is fixed, so they are integrated once
_PROPERTIES: "weakref.WeakKeyDictionary[Any, tuple]" = weakref.WeakKeyDictionary()


class BRep(AeroSandboxObject):
    """
    Any solid of CadQuery (a `cq.Shape`, or a `cq.Workplane` with a solid), in its own axes [m]: a printed mount, a
    molded part, a part from another CAD program (`cq.importers.importStep()`, then scaled from mm with `.scale(1e-3)`).

    Its volume, centroid and inertia come from OpenCASCADE's adaptive integration (`BRepGProp`), asked for a relative
    tolerance of 1e-9 (asked for 1e-7, it is 3e-6 off on a spline ellipsoid). Its mesh is a tessellation, and its signed
    distance that of its mesh. The shape is fixed, as the counts of other objects are: a copy shares it, and it is no
    number to take derivatives by. `save()` writes it as OpenCASCADE's BREP text, exactly, and `asb.load()` reads it
    back.

    Parameters
    ----------
    shape : cq.Shape | cq.Workplane
        The solid [m].
    """

    _decides_the_model = ("shape",)

    def __init__(self, shape: Any):
        with optional_package("cad"):
            import cadquery as cq

        if isinstance(shape, cq.Workplane):
            shape = shape.findSolid()
        if not isinstance(shape, cq.Shape):
            raise TypeError(f"An `asb.BRep` needs a solid of CadQuery, not a {type(shape).__name__}.")
        self.shape = shape

    def __repr__(self) -> str:
        return f"BRep ({self.shape.ShapeType()})"

    def __eq__(self, other):
        """Equal if they hold the same shape, or shapes whose BREP texts are the same (also after `save()`, `load()`)."""
        return type(other) is BRep and (
            self.shape.isSame(other.shape) or _brep_text(self.shape) == _brep_text(other.shape)
        )

    __hash__ = None

    def _properties(self) -> tuple:
        """The volume, centroid and inertia per mass, integrated once for each shape (see `_PROPERTIES`)."""
        cached = _PROPERTIES.get(self.shape)
        if cached is not None:
            return cached
        from OCP.BRepGProp import BRepGProp  # ty: ignore[missing-module-member]
        from OCP.GProp import GProp_GProps  # ty: ignore[missing-module-member]

        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(self.shape.wrapped, properties, 1e-9)
        c, matrix = properties.CentreOfMass(), properties.MatrixOfInertia()
        # The inertia about the centroid, with -∫xy off the diagonal, as `Mesh` gives it
        inertia = onp.array([[matrix.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]) / properties.Mass()
        cached = _PROPERTIES[self.shape] = (properties.Mass(), onp.array([c.X(), c.Y(), c.Z()]), inertia)
        return cached

    def volume(self):
        return self._properties()[0]

    def _centroid(self):
        return self._properties()[1].copy()

    def _inertia_per_mass(self):
        return self._properties()[2].copy()

    def mesh(self, tolerance: float = 1e-4):
        """A tessellation, within `tolerance` [m] of the surface."""
        return _closed_mesh(*_tessellation(self.shape, tolerance))

    def signed_distance(self, points):
        from aerosandbox.geometry.parts import Mesh

        return Mesh(*self.mesh()).signed_distance(onp.asarray(points, dtype=float))

    def _solid(self) -> "cq.Shape":
        return self.shape


def _tessellation(shape: "cq.Shape", tolerance: float, angular_tolerance: float = 0.1) -> tuple:
    """
    A closed mesh of a solid, points (n, 3) and faces (m, 3), within `tolerance` of it (in its units): OpenCASCADE's
    triangles of each face, with the points that faces share (and those on a seam) joined, and the triangles of no area
    (at the poles of a sphere) left out.
    """
    from OCP.BRep import BRep_Tool  # ty: ignore[missing-module-member]
    from OCP.BRepMesh import BRepMesh_IncrementalMesh  # ty: ignore[missing-module-member]
    from OCP.TopAbs import TopAbs_REVERSED  # ty: ignore[missing-module-member]
    from OCP.TopLoc import TopLoc_Location  # ty: ignore[missing-module-member]

    # Meshed once, with an absolute deflection (`Shape.tessellate()` would mesh again, relative to the size). OpenCASCADE
    # bounds the deflection at the triangles' edges and nodes; their middles lie up to 1.7 times as far (measured on a
    # sphere's poles), so it is asked for half the tolerance.
    BRepMesh_IncrementalMesh(shape.wrapped, tolerance / 2, False, angular_tolerance)
    all_points, all_triangles = [], []
    offset = 0
    for face in shape.Faces():
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face.wrapped, location)
        if triangulation is None:
            continue
        transformation = location.Transformation()
        nodes = (triangulation.Node(i).Transformed(transformation) for i in range(1, triangulation.NbNodes() + 1))
        all_points.append(onp.array([[p.X(), p.Y(), p.Z()] for p in nodes]))
        order = (1, 3, 2) if face.wrapped.Orientation() == TopAbs_REVERSED else (1, 2, 3)
        triangles = (triangulation.Triangle(i) for i in range(1, triangulation.NbTriangles() + 1))
        all_triangles.append(onp.array([[t.Value(k) for k in order] for t in triangles]) - 1 + offset)
        offset += len(all_points[-1])
    points, triangles = onp.concatenate(all_points), onp.concatenate(all_triangles)
    size = onp.max(onp.ptp(points, axis=0))
    _, first, index = onp.unique(onp.round(points / size, 10), axis=0, return_index=True, return_inverse=True)
    faces = first[index.ravel()][onp.asarray(triangles, dtype=int)]
    kept = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    used, faces = onp.unique(faces[kept], return_inverse=True)
    return points[used], faces.reshape(-1, 3)


def _brep_text(shape: "cq.Shape") -> str:
    """The shape as OpenCASCADE's BREP text, which keeps it exactly."""
    buffer = io.BytesIO()
    shape.exportBrep(buffer)
    return buffer.getvalue().decode()


def _shape_from_brep_text(text: str) -> "cq.Shape":
    """The shape of a BREP text."""
    with optional_package("cad"):
        import cadquery as cq

    return cq.Shape.importBrep(io.BytesIO(text.encode()))


##### A sheet cut flat and formed to a ruled surface (its own block: other lanes edit `Extrusion`)


# The flat patterns of formed sheets by their inputs (sections, thickness, overlap, grain), the newest last, so that the
# copies that each placement makes unroll once
_FLAT: dict[tuple, Extrusion] = {}
_FLAT_SIZE = 1024
# The meshes of extrusions by their outlines, holes and thickness, the newest last, so that a check that meshes each
# part several times (and its mirror twin, of the same shape) triangulates it once
_MESHES: dict[tuple, tuple] = {}


class FormedSheet(AeroSandboxObject):
    """
    A sheet cut flat and formed to a ruled surface: a D-box, a skin, a film, a shear web.

    Its mid-surface is given by `sections`, polylines at stations along the span, (k, n, 3) [m] in its own axes, k >= 2:
    point i of each section lies on ruling i, so the surface between two stations is ruled, as a wing's loft is. Each
    quad of the rulings is two triangles, split along its diagonal from point i + 1 of a station to point i of the next.

    The flat pattern (`flat_outline()`) unrolls the triangles strip by strip between the rulings, each keeping its three
    sides: exact for a developable panel, where the flat area equals the 3D area; `developable_error()` says how far a
    twisted one is from that. Its mass is the flat pattern's area (`flat`, the `Extrusion` to cut) times the
    thickness; its centroid and inertia are the mid-surface's (a thin shell), and its mesh and B-rep are the mid-surface
    moved by thickness / 2 to each side.

    Parameters
    ----------
    sections : array-like
        The mid-surface's polylines (k, n, 3) [m].
    thickness : float
        The thickness [m], as of the sheet.
    overlap : float
        An allowance [m] all round the flat pattern, for a glued edge: the cut pattern grows by it (mitered), and so
        does the mass.
    grain_deg : float
        The direction of the grain on the flat pattern [degrees] from the span (the direction from the first section to
        the second), toward the rulings' point n - 1: 0 along the span, 90 across it.
    normals : array-like | None
        The normal (k, 3) of the plane that each section lies in, where its faces' points lie too, so that the sheet
        ends exactly on a given plane (a web's section is a line, which lies in many). None (the default): the plane
        through each section's points, or for a straight one, the one across the span. The mass does not depend on it.
    ends : tuple | None
        (before, after): the points (k, 3) of the sheet that it is cut from just before its sections' first points and
        after their last (either None), such as a plank's neighbors': there its faces end mitered with the edges to
        them, as the whole sheet's faces lie, so that neighbors share one face. None (the default): square to its own
        edges. The mass does not depend on it.
    faces : array-like | None
        The two faces' points (2, k, n, 3) [m], one per point of the sections, as `normals` and `ends` would give them,
        for a piece cut from a larger sheet whose faces were made whole: a plank of a cover whose faces were freed of
        the folds that their offset makes round a nose sharper than the sheet's thickness. None (the default): the
        mid-surface moved by thickness / 2 to each side. The mass does not depend on it.
    """

    normals = None  # The sections' own planes, also for a `FormedSheet` saved before they could be given
    ends = None  # Square, also for a `FormedSheet` saved before they could be mitered
    faces = None  # From the sections, also for a `FormedSheet` saved before they could be given

    def __init__(
        self, sections, thickness: float, overlap: float = 0.0, grain_deg: float = 0.0, normals=None, ends=None,
        faces=None,
    ):  # fmt: skip
        what = "`asb.FormedSheet`"
        numbers_only([sections, thickness, overlap, grain_deg, normals, ends, faces], what)
        sections = onp.asarray(sections, dtype=float)
        if sections.ndim != 3 or sections.shape[0] < 2 or sections.shape[1] < 2 or sections.shape[2] != 3:
            raise ValueError(f"A `FormedSheet` needs sections of shape (k, n, 3), k, n >= 2, not {sections.shape}.")
        self.sections = sections
        self.thickness = float(thickness)
        if not self.thickness > 0:
            raise ValueError(f"A `FormedSheet` needs a positive thickness, not {thickness}.")
        self.overlap = float(overlap)
        self.grain_deg = float(grain_deg)
        if normals is not None:
            self.normals = onp.asarray(normals, dtype=float)
            if self.normals.shape != (sections.shape[0], 3):
                raise ValueError(f"A `FormedSheet` needs a normal (k, 3) for each section, not {self.normals.shape}.")
        if ends is not None:
            self.ends = tuple(None if e is None else onp.asarray(e, dtype=float) for e in ends)
            if len(self.ends) != 2 or any(e is not None and e.shape != (sections.shape[0], 3) for e in self.ends):
                raise ValueError("A `FormedSheet`'s `ends` are (before, after), each None or a point (k, 3) per section.")
        if faces is not None:
            self.faces = onp.asarray(faces, dtype=float)
            if self.faces.shape != (2, *sections.shape):
                raise ValueError(f"A `FormedSheet` needs faces (2, k, n, 3), as its sections, not {self.faces.shape}.")
        self.flat  # It unrolls

    @property
    def flat(self) -> Extrusion:
        """The flat pattern to cut, with its overlap, as an `Extrusion`: made from the inputs, and kept while they stay."""
        sections = onp.asarray(self.sections, dtype=float)
        key = (sections.shape, sections.tobytes(), float(self.thickness), float(self.overlap), float(self.grain_deg))
        flat = _FLAT.pop(key, None)
        if flat is None:
            g = onp.radians(self.grain_deg)
            flat = Extrusion(self.flat_outline(self.overlap), self.thickness, grain=(onp.cos(g), onp.sin(g)))
            if len(_FLAT) >= _FLAT_SIZE:
                del _FLAT[next(iter(_FLAT))]  # The one used longest ago
        _FLAT[key] = flat  # Last: the newest
        return flat

    def developable_error(self) -> float:
        """
        How far the panel is from developable [m]: the largest distance between the two diagonals of a quad of its
        rulings, 0 where every quad is planar (as on a wing without twist). A sheet stretches or shears by about this
        much to lie on a twisted quad. The flat pattern keeps the sides of its triangles, so its area is theirs: exactly
        for two stations, as `mfg.WingStructure` makes them; with more, a twisted panel's pattern also opens between
        its strips.
        """
        s = onp.asarray(self.sections, dtype=float)
        a, b, c, d = s[:-1, :-1], s[1:, 1:], s[1:, :-1], s[:-1, 1:]
        normal = onp.cross(b - a, d - c)
        size = onp.linalg.norm(normal, axis=-1)
        gap = onp.abs(onp.sum((c - a) * normal, axis=-1)) / onp.where(size == 0, 1.0, size)
        return float(onp.max(onp.where(size == 0, 0.0, gap)))

    def __repr__(self) -> str:
        k, n, _ = self.sections.shape
        return f"FormedSheet ({k} sections of {n} points, {self.thickness * 1e3:g} mm thick)"

    def _triangles(self) -> onp.ndarray:
        """The triangles (m, 3) of indices into the sections' points, flattened (station j, point i -> j n + i), each
        counterclockwise in (station, point), strip by strip between the rulings."""
        k, n, _ = self.sections.shape
        j, i = onp.meshgrid(onp.arange(k - 1), onp.arange(n - 1), indexing="xy")
        j, i = j.ravel(), i.ravel()  # Strip i (between rulings i and i + 1), station j, in that order
        a, b, c, d = j * n + i, (j + 1) * n + i, j * n + i + 1, (j + 1) * n + i + 1
        return onp.stack([onp.stack([a, b, c], 1), onp.stack([b, d, c], 1)], axis=1).reshape(-1, 3)

    def _unrolled(self) -> onp.ndarray:
        """The points of the sections laid flat (k n, 2), each triangle keeping its sides."""
        points = self.sections.reshape(-1, 3)
        triangles = self._triangles()
        flat = onp.full((len(points), 2), onp.nan)
        a, b, _ = triangles[0]
        flat[a] = 0.0
        flat[b] = [onp.linalg.norm(points[b] - points[a]), 0.0]
        placed = ~onp.isnan(flat[:, 0])
        pending = list(range(len(triangles)))
        while pending:
            left = []
            for t in pending:
                tri = triangles[t]
                known = placed[tri]
                if known.all():
                    continue
                if known.sum() < 2:
                    left.append(t)
                    continue
                m = int(onp.flatnonzero(~known)[0])
                p, q, new = tri[(m + 1) % 3], tri[(m + 2) % 3], tri[m]  # Counterclockwise: `new` left of p -> q
                d = onp.linalg.norm(points[q] - points[p])
                r1, r2 = onp.linalg.norm(points[new] - points[p]), onp.linalg.norm(points[new] - points[q])
                along = (d**2 + r1**2 - r2**2) / (2 * d)
                across = onp.sqrt(max(r1**2 - along**2, 0.0))
                e = (flat[q] - flat[p]) / onp.linalg.norm(flat[q] - flat[p])
                flat[new] = flat[p] + along * e + across * onp.array([-e[1], e[0]])
                placed[new] = True
            if len(left) == len(pending):
                raise ValueError("A `FormedSheet`'s triangles are not connected.")
            pending = left
        return flat

    def flat_outline(self, overlap: float | None = None) -> onp.ndarray:
        """
        The flat pattern's outline (m, 2) [m], counterclockwise: the sections' first and last points and the first and
        last stations, unrolled (see the class), grown by `overlap` [m] (default: the sheet's own) with mitered corners.
        """
        k, n, _ = self.sections.shape
        flat = self._unrolled().reshape(k, n, 2)
        ring = onp.concatenate([flat[0, ::-1], flat[1:, 0], flat[-1, 1:], flat[-2:0:-1, -1]])
        overlap = self.overlap if overlap is None else overlap
        if overlap:
            with optional_package():
                import shapely

            grown = shapely.Polygon(ring).buffer(overlap, join_style="mitre", mitre_limit=10.0)
            ring = onp.asarray(grown.exterior.coords)[:-1]
        return ring if _moments(ring)[0] > 0 else ring[::-1]

    def area(self) -> float:
        """The area of the flat pattern [m^2], as cut."""
        return self.flat.area()

    def surface_area(self) -> float:
        """The area of the formed mid-surface [m^2]: the sum of its triangles."""
        return float(onp.sum(self._triangle_areas()[0]))

    def _triangle_areas(self):
        points = self.sections.reshape(-1, 3)
        a, b, c = (points[self._triangles()[:, k]] for k in range(3))
        return onp.linalg.norm(onp.cross(b - a, c - a), axis=1) / 2, a, b, c

    def volume(self):
        return self.area() * self.thickness

    def _centroid(self):
        areas, a, b, c = self._triangle_areas()
        return onp.sum(areas[:, None] * (a + b + c) / 3, axis=0) / onp.sum(areas)

    def _inertia_per_mass(self):
        areas, a, b, c = self._triangle_areas()
        s = a + b + c
        outer = lambda v: v[:, :, None] * v[:, None, :]
        # Of each triangle about the origin: area / 12 (a a^T + b b^T + c c^T + s s^T), a thin shell
        second = onp.sum(areas[:, None, None] * (outer(a) + outer(b) + outer(c) + outer(s)), axis=0) / 12
        return _inertia_from_second(second, self._centroid(), float(onp.sum(areas)))

    def _sides(self) -> onp.ndarray:
        """
        The two faces' points (2, k, n, 3): each section moved in its own plane by -thickness / 2 and +thickness / 2 from
        the mid-surface, measured along the surface's normal (so by (thickness / 2) / cos across a plane at an angle to
        the surface, such as the end of a swept panel), mitered at its corners (at most 4 times as far at a cusp), and at its ends with `ends`.
        Its `faces`, where given.
        """
        if self.faces is not None:
            return self.faces
        s, half = self.sections, self.thickness / 2
        before, after = (None, None) if self.ends is None else self.ends
        first, last = int(before is not None), int(after is not None)  # Points added to each section, then left out
        parts = [s]
        if before is not None:
            parts.insert(0, before[:, None])
        if after is not None:
            parts.append(after[:, None])
        s = onp.concatenate(parts, axis=1)
        rulings = onp.gradient(s, axis=0)
        faces = []
        for j in range(len(s)):
            p = s[j]
            edges = onp.diff(p, axis=0)
            along = edges / onp.linalg.norm(edges, axis=1, keepdims=True)
            span = onp.mean(rulings[j], axis=0)
            # The section's plane: as given, or through its points, or, for a straight section, the one across the span
            _, size, axes = onp.linalg.svd(p - onp.mean(p, axis=0))
            plane = axes[-1] if len(p) > 2 and size[1] > 1e-9 * size[0] else span - (span @ along[0]) * along[0]
            if self.normals is not None:
                plane = onp.asarray(self.normals[j], dtype=float)
            plane = plane / onp.linalg.norm(plane)
            surface = onp.cross(edges, (rulings[j][:-1] + rulings[j][1:]) / 2)
            surface /= onp.linalg.norm(surface, axis=1, keepdims=True)
            across = onp.cross(plane, along)
            across *= onp.sign(onp.sum(across * surface, axis=1, keepdims=True))
            distance = half / onp.maximum(onp.sum(across * surface, axis=1), 1e-3)
            # Each point where the offset lines of its two edges meet in the plane
            m_a, m_b = onp.concatenate([across[:1], across]), onp.concatenate([across, across[-1:]])
            d_a, d_b = onp.concatenate([distance[:1], distance]), onp.concatenate([distance, distance[-1:]])
            c = onp.sum(m_a * m_b, axis=1)
            parallel = 1 - c**2 < 1e-12
            denominator = onp.where(parallel, 1.0, 1 - c**2)
            alpha = onp.where(parallel, d_a / 2, (d_a - c * d_b) / denominator)
            beta = onp.where(parallel, d_b / 2, (d_b - c * d_a) / denominator)
            move = alpha[:, None] * m_a + beta[:, None] * m_b
            length = onp.linalg.norm(move, axis=1, keepdims=True)
            limit = 4 * onp.maximum(d_a, d_b)[:, None]
            faces.append(move * onp.minimum(1, limit / onp.maximum(length, 1e-300)))
        move = onp.array(faces)[:, first : s.shape[1] - last]
        s = s[:, first : s.shape[1] - last]
        return onp.stack([s - move, s + move])

    def _rings(self) -> onp.ndarray:
        """At each station, the closed ring (k, 2 n, 3) round the sheet's section: one face, then the other back."""
        inner, outer = self._sides()
        return onp.concatenate([inner, outer[:, ::-1]], axis=1)

    def mesh(self):
        rings = self._rings()
        k, m, _ = rings.shape
        faces = []
        q = onp.arange(m)
        for r in range(k - 1):
            a, b = r * m + q, r * m + (q + 1) % m
            first, second = onp.stack([a, b + m, b], 1), onp.stack([a, a + m, b + m], 1)
            # Each end's quad split from the first face's point here to the second face's at the next station (the end
            # where the ring closes too), so that a neighbor sharing the end (a plank) splits it alike
            first[-1], second[-1] = [a[-1], a[-1] + m, b[-1]], [b[-1], a[-1] + m, b[-1] + m]
            faces += [first, second]
        fan = onp.arange(1, m - 1)
        faces += [onp.stack([0 * fan, fan, fan + 1], 1), onp.stack([0 * fan + (k - 1) * m, fan + 1 + (k - 1) * m, fan + (k - 1) * m], 1)]
        return _closed_mesh(rings.reshape(-1, 3), onp.concatenate(faces))

    def signed_distance(self, points):
        from aerosandbox.geometry.parts import Mesh

        return Mesh(*self.mesh()).signed_distance(onp.asarray(points, dtype=float))

    def _solid(self) -> "cq.Shape":
        """The B-rep, a ruled loft of the rings round the sheet's sections, in its own axes [m]."""
        with optional_package("cad"):
            import cadquery as cq

        wires = [cq.Wire.makePolygon([cq.Vector(*p) for p in ring], close=True) for ring in self._rings()]
        return cq.Solid.makeLoft(wires, ruled=True)
