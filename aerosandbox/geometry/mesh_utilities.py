import aerosandbox.numpy as np
from typing import Literal

_MeshMethod = Literal["quad", "tri"]  # Quadrilaterals or triangles: the faces of a mesh in (points, faces) format

"""
Documentation of (points, faces) standard format, which is an unstructured mesh format:

Meshes are given here in the common (points, faces) format. In this format, `points` is a Nx3 array, where each row 
gives the 3D coordinates of a vertex in the mesh. Entries into this array are floating-point, generally speaking.

`faces` is a Mx3 array in the case of a triangular mesh, or a Mx4 array in the case of a quadrilateral mesh. Each row 
in this array represents a face. The entries in each row are integers that correspond to the index of `points` where 
the vertex locations of that face are found. 

"""


def stack_meshes(
    *meshes: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Take in a series of tuples (points, faces) and merge them into a single tuple (points, faces).

    All (points, faces) tuples are meshes given in standard format.

    Parameters
    ----------
    *meshes : tuple[np.ndarray, np.ndarray]
        Any number of mesh tuples in standard (points, faces) format.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Points and faces of the combined mesh. Standard unstructured mesh format: A tuple of
        `points` and `faces`, where:

        * `points` is a `n x 3` array of points, where `n` is the number of points in the
          mesh.

        * `faces` is a `m x 3` array of faces if `method` is "tri", or a `m x 4` array of
          faces if `method` is "quad".

            * Each row of `faces` is a list of indices into `points`, which specifies a face.
    """
    if len(meshes) == 0:
        return np.zeros((0, 3)), np.zeros((0, 4), dtype=int)
    elif len(meshes) == 1:
        return meshes[0]
    elif len(meshes) == 2:
        points1, faces1 = meshes[0]
        points2, faces2 = meshes[1]

        faces2 = faces2 + len(points1)

        points = np.concatenate((points1, points2))
        faces = np.concatenate((faces1, faces2))

        return points, faces
    else:
        points, faces = stack_meshes(meshes[0], meshes[1])
        return stack_meshes((points, faces), *meshes[2:])


def convert_mesh_to_polydata_format(
    points: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a standard-format mesh to the format expected by PyVista.

    PyVista uses a slightly different convention for the standard (points, faces) format as
    described above. They give `faces` as a single 1D vector of roughly length (M*3), or
    (M*4) in the case of quadrilateral meshing. Basically, the mesh displayer goes down the
    `faces` array, and when it sees a number N, it interprets that as the number of vertices
    in the following face. Then, the next N entries are interpreted as integer references to
    the vertices of the face.

    This has the benefit of allowing for mixed tri/quad meshes.

    Parameters
    ----------
    points : np.ndarray
        `points` array of the original standard-format mesh.
    faces : np.ndarray
        `faces` array of the original standard-format mesh.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (points, faces), except that `faces` is now in a pyvista.PolyData compatible format.
    """
    faces = [[len(face), *face] for face in faces]
    faces = np.reshape(np.array(faces), -1)
    return points, faces


STRETCH = 2  # The length of the triangles of a closed skin along the part, relative to their width


def zip_rows(
    a: np.ndarray, b: np.ndarray, position_a: np.ndarray, position_b: np.ndarray
) -> np.ndarray:
    """
    Make a strip of triangles between two rows of points, which can have different numbers of points.

    Parameters
    ----------
    a, b : np.ndarray
        The indices of the points of each row.
    position_a, position_b : np.ndarray
        How far each point is along its row. Both rows must start and end at the same positions.

    Returns
    -------
    np.ndarray
        The triangles, as an array of `len(a) + len(b) - 2` rows with the indices of three points.
    """
    # Go along both rows at once, one edge at a time. Each edge makes a triangle with the current point of the other row.
    middles = np.concatenate(
        [position_a[1:] + position_a[:-1], position_b[1:] + position_b[:-1]]
    )
    on_b = np.argsort(middles, kind="stable") >= len(a) - 1
    i, j = np.cumsum(~on_b), np.cumsum(on_b)  # The points at the end of each edge
    return np.stack([a[i - ~on_b], np.where(on_b, b[j], a[i]), b[j - on_b]], axis=1)
