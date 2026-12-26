from pathlib import Path
from typing import TYPE_CHECKING

from scipy.spatial import cKDTree

import aerosandbox.numpy as np
from aerosandbox._optional_packages import optional_package

if TYPE_CHECKING:
    from aerosandbox.geometry.airplane import Airplane


class ClosedSurface:
    """
    The surface of a whole airplane as one closed mesh of triangles, whose points follow the airplane's dimensions.

    Each wing and fuselage gives a closed skin; the library `manifold3d` joins them, and removes what lies inside. Each
    point of the result is then written as a formula of the points of the skins: a corner of a skin, or where an edge of
    one skin goes through a triangle of another. So if the airplane's dimensions are PyTorch tensors, JAX arrays, or
    unknowns of an `asb.Opti`, so are the points, with derivatives also at the seams.

    Make it with `Airplane.closed_surface()`.

    Attributes
    ----------
    points : np.ndarray
        The points, an array of (n, 3), in the array library of the airplane's dimensions [m].
    faces : np.ndarray
        The triangles, an array of (m, 3) integers. Seen from outside, their corners go counterclockwise.
    parts : np.ndarray
        For each triangle, which part of the airplane it belongs to, an index into `part_names`.
    part_names : list[str]
        The names of the wings and fuselages, in this order.
    """

    def __init__(self, airplane: "Airplane", size: float):
        """
        Parameters
        ----------
        airplane : Airplane
            The airplane.
        size : float
            About how far apart the points are along the middle of the chords, and around the fuselages [m].
        """
        parts = self._get_parts(airplane)
        self.part_names = [part.name for part in parts]
        self._size = size
        skins = [part._closed_skin(size) for part in parts]
        self._skins = [faces for faces, _ in skins]
        self._point_functions = [get_points for _, get_points in skins]
        self._join(airplane)

    def _join(self, airplane: "Airplane") -> None:
        """Join the skins of the parts, and find the formula of each point."""
        with optional_package():
            import manifold3d

        parts = self._get_parts(airplane)
        x = [np.get_value(f(part)) for f, part in zip(self._point_functions, parts)]
        starts = np.cumsum([0] + [len(p) for p in x])
        x = np.concatenate(x)
        tolerance = 1e-10 * np.max(np.ptp(x, axis=0))

        ### Join them
        first_id = manifold3d.Manifold.reserve_ids(len(parts))
        solids, faces_of_parts = [], []
        for i, faces in enumerate(self._skins):
            # Points in the same place become one, and triangles without area go
            pairs = cKDTree(x[starts[i] : starts[i + 1]]).query_pairs(
                tolerance, output_type="ndarray"
            )
            same = np.arange(starts[i + 1] - starts[i])
            pairs = pairs[np.argsort(-pairs[:, 0])]  # Each point i < j, the lowest last
            same[pairs[:, 1]] = pairs[:, 0]
            faces = starts[i] + same[same][faces]
            faces = faces[np.all(faces != np.roll(faces, 1, axis=1), axis=1)]
            volume = np.sum(x[faces[:, 0]] * _get_normals(x, faces)) / 6
            if np.abs(volume) < 1e-9 * np.max(np.ptp(x, axis=0)) ** 3:
                raise ValueError(
                    f"'{self.part_names[i]}' has no volume, such as a flat plate, so it has no closed surface."
                )
            faces = faces if volume > 0 else faces[:, ::-1]
            faces_of_parts.append(faces)
            used, local = np.unique(faces, return_inverse=True)
            solids.append(
                manifold3d.Manifold(
                    manifold3d.Mesh64(
                        x[used],
                        np.reshape(local, (-1, 3)).astype(np.uint64),
                        run_index=np.array([0, 3 * len(faces)], dtype=np.uint64),
                        run_original_id=np.array([first_id + i], dtype=np.uint32),
                        face_id=np.arange(len(faces), dtype=np.uint64),
                    )
                )
            )
        mesh = manifold3d.Manifold.batch_boolean(
            solids, manifold3d.OpType.Add
        ).to_mesh64()
        points, self.faces = (
            np.asarray(mesh.vert_properties)[:, :3],
            np.asarray(mesh.tri_verts, dtype=int),
        )
        run_lengths = np.diff(np.asarray(mesh.run_index, dtype=int)) // 3
        self.parts = np.repeat(
            np.asarray(mesh.run_original_id, dtype=int) - first_id, run_lengths
        )
        offsets = np.cumsum([0] + [len(faces) for faces in faces_of_parts])
        sources = np.concatenate(faces_of_parts)[
            np.asarray(mesh.face_id, dtype=int) + offsets[self.parts]
        ]

        ### The formula of each point, from the triangle of a skin that each triangle of the result is a piece of
        vertices = np.ravel(self.faces)
        sources, parts = np.repeat(sources, 3, axis=0), np.repeat(self.parts, 3)
        # 1. A corner of a skin
        distances = np.linalg.norm(x[sources] - points[vertices][:, None], axis=2)
        rows = _get_best_rows(np.repeat(vertices, 3), np.ravel(distances))
        is_corner = np.ravel(distances)[rows] < 10 * tolerance
        self._corners, self._corner_sources = (
            np.flatnonzero(is_corner),
            np.ravel(sources)[rows][is_corner],
        )
        # 2. Where an edge of a skin goes through a triangle of another
        new = ~is_corner[vertices]
        vertices, sources, parts = vertices[new], sources[new], parts[new]
        edges = np.reshape(
            np.stack([sources, np.roll(sources, -1, axis=1)], axis=-1), (-1, 2)
        )
        directions = x[edges[:, 1]] - x[edges[:, 0]]
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        offsets = np.repeat(points[vertices], 3, axis=0) - x[edges[:, 0]]
        distances = np.linalg.norm(np.cross(offsets, directions), axis=1)
        edge_rows = _get_best_rows(np.repeat(vertices, 3), distances)
        of_vertex = np.unique(vertices, return_inverse=True)[1]
        normals = _get_normals(x, sources)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        sines = np.abs(np.sum(normals * directions[edge_rows][of_vertex], axis=1))
        sines *= parts != parts[edge_rows // 3][of_vertex]
        rows = _get_best_rows(vertices, -sines)
        is_pierced = (distances[edge_rows] < 10 * tolerance) & (sines[rows] > 1e-6)
        self._pierced, self._edges, self._planes = (
            vertices[rows][is_pierced],
            edges[edge_rows][is_pierced],
            sources[rows][is_pierced],
        )
        # 3. Else, such as where two parts are flush, or three meet: a point that moves with a triangle of a skin
        self._others, self._triangles = (
            vertices[rows][~is_pierced],
            sources[rows][~is_pierced],
        )
        a = np.concatenate(
            [np.swapaxes(x[self._triangles], 1, 2), np.ones((len(self._others), 1, 3))],
            axis=1,
        )
        b = np.concatenate(
            [points[self._others], np.ones((len(self._others), 1))], axis=1
        )
        self._weights = (np.linalg.pinv(a) @ b[:, :, None])[:, :, 0]

        self._order = np.argsort(
            np.concatenate([self._corners, self._pierced, self._others])
        )
        self.points = self.points_of(airplane)

    @staticmethod
    def _get_parts(airplane: "Airplane") -> list:
        return [*airplane.wings, *airplane.fuselages]

    def points_of(self, airplane: "Airplane") -> np.ndarray:
        """
        Return the points for an airplane with other dimensions, but with the same triangles.

        Within an optimization, this keeps the triangles where the parts are joined: make a new `ClosedSurface` after
        large steps (more than about 5% of a dimension).

        Parameters
        ----------
        airplane : Airplane
            An airplane with the same parts, and the same numbers of cross-sections.

        Returns
        -------
        np.ndarray
            The points, an array of (n, 3), in the array library of the airplane's dimensions [m].
        """
        x = np.concatenate(
            [
                f(part)
                for f, part in zip(self._point_functions, self._get_parts(airplane))
            ]
        )
        start = x[self._edges[:, 0]]
        along = x[self._edges[:, 1]] - start
        normals = _get_normals(x, self._planes)
        height = np.sum(
            normals * (x[self._planes[:, 0]] - start), axis=1, keepdims=True
        )
        pierced = start + along * height / np.sum(
            normals * along, axis=1, keepdims=True
        )
        others = np.sum(self._weights[:, :, None] * x[self._triangles], axis=1)
        return np.concatenate([x[self._corner_sources], pierced, others])[self._order]

    def export(self, filename: Path | str) -> None:
        """
        Write the surface to a file: STL, OBJ, PLY, GLB, or VTP, by the file's extension.

        Parameters
        ----------
        filename : Path | str
            The name of the file. VTP files also have the part of each triangle, as cell data "part".
        """
        points = np.get_value(self.points)
        if Path(filename).suffix.lower() == ".vtp":
            with optional_package():
                import pyvista as pv
            mesh = pv.PolyData.from_regular_faces(points, self.faces)
            mesh.cell_data["part"] = self.parts
            mesh.save(filename)
        else:
            with optional_package():
                import trimesh
            trimesh.Trimesh(points, self.faces, process=False).export(filename)


def _get_best_rows(groups: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """Return the row with the lowest cost of each group, in the order of the groups."""
    order = np.lexsort((costs, groups))
    return order[np.unique(groups[order], return_index=True)[1]]


def _get_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return a normal vector of each triangle, twice as long as its area."""
    a, b, c = (points[faces[:, i]] for i in range(3))
    return np.cross(b - a, c - a)
