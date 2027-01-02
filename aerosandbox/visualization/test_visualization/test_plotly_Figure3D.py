import numpy as np
import pytest

pytest.importorskip("plotly")

from aerosandbox.visualization.plotly_Figure3D import (
    Figure3D,
    reflect_over_XZ_plane,
)


def test_reflect_over_XZ_plane():
    assert list(reflect_over_XZ_plane((1, 2, 3))) == [1, -2, 3]
    points = reflect_over_XZ_plane(np.array([[1, 2, 3], [4, 5, 6]]))
    np.testing.assert_array_equal(points, [[1, -2, 3], [4, -5, 6]])
    assert reflect_over_XZ_plane(np.ones((2, 3, 3)))[..., 1] == pytest.approx(-np.ones((2, 3)))  # A batch of points
    with pytest.raises(ValueError, match=r"of shape \(\.\.\., 3\)"):
        reflect_over_XZ_plane([(1, 2), (3, 4)])
    with pytest.raises(ValueError, match="a list of lists of three"):  # Points, or the rows x, y and z?
        reflect_over_XZ_plane([[1, 2, 3], [4, 5, 6], [7, 8, 9]])


def test_lines_and_streamlines():
    """`mirror=True` used to raise an error for tuples, as they are in the docstrings."""
    figure = Figure3D()
    figure.add_line([(0, 0, 0), (1, 1, 5)], mirror=True)
    figure.add_streamline([(0, 2, 0), (1, 3, 0)], mirror=True)
    mesh, line, streamline = figure.draw(show=False).data
    assert mesh.intensity is None  # A shape without values needs no color bar
    assert line.x == (0, 1, None, 0, 1, None)
    assert line.y == (0, 1, None, 0, -1, None)
    assert line.z == (0, 5, None, 0, 5, None)
    assert streamline.y == (2, 3, None, -2, -3, None)
    again = figure.draw(show=False)  # Drawn anew: it used to add its traces a second time
    assert len(again.data) == 3 and again.data[1].y == line.y


def test_faces():
    """Triangles with corners from the list of points, and the lines around them"""
    figure = Figure3D()
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    figure.add_tri(corners[:3], intensity=7, mirror=True)
    figure.add_quad(corners, intensity=8, mirror=True)
    figure.add_tri(corners[:3], outline=True)

    drawing = figure.draw(show=False, title="Title", colorbar_title="Cp")
    mesh, line, _ = drawing.data
    assert (drawing.layout.title.text, mesh.colorbar.title.text) == ("Title", "Cp")
    points = np.stack([mesh.x, mesh.y, mesh.z], axis=1)
    triangles = points[np.stack([mesh.i, mesh.j, mesh.k], axis=1)]
    assert len(triangles) == 1 + 1 + 2 + 2 + 1
    np.testing.assert_array_equal(triangles[0], corners[:3])
    np.testing.assert_array_equal(triangles[1], np.array(corners[:3]) * [1, -1, 1])
    np.testing.assert_array_equal(
        triangles[2:4], np.array(corners)[[[0, 1, 2], [0, 2, 3]]]
    )
    np.testing.assert_array_equal(triangles[4:6], triangles[2:4] * [1, -1, 1])
    assert list(mesh.intensity) == [7] * 6 + [8] * 8 + [0] * 3
    # By default, only quadrilaterals have an outline.
    assert line.x == (0, 1, 1, 0, 0, None) * 2 + (0, 1, 1, 0, None)

    with pytest.raises(ValueError, match="3 items"):
        figure.add_tri(corners)
    with pytest.raises(ValueError, match="4 items"):
        figure.add_quad(corners[:3])
