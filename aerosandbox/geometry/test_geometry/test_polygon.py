import matplotlib.pyplot as plt
import aerosandbox.numpy as np
from aerosandbox.geometry.polygon import Polygon
import pytest


def test_polygon_creation():
    p = Polygon(coordinates=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    assert p.n_points() == 4
    assert np.all(p.x() == np.array([0, 1, 1, 0]))
    assert np.all(p.y() == np.array([0, 0, 1, 1]))


def test_equality():
    p = Polygon(coordinates=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    assert p == p.deepcopy()
    assert p != p.translate(0.1, 0)


def test_translate_scale_rotate():
    p1 = Polygon(coordinates=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    p2 = (
        p1.translate(1, 1)
        .rotate(np.pi / 2, 1, 1)
        .scale(2, 1)
        .rotate(3 * np.pi / 2, 2, 1)
        .scale(1, 0.5)
        .translate(-2, -0.5)
    )

    assert np.allclose(p1.coordinates, p2.coordinates)


def test_perimeter():
    """
    perimeter() should treat the polygon as closed (like area(), centroid(),
    etc. do), including the edge connecting the last point back to the first,
    whether or not the coordinate list explicitly repeats the first point.
    """
    triangle_open = Polygon(coordinates=np.array([[0, 0], [1, 0], [0, 1]]))
    triangle_closed = Polygon(coordinates=np.array([[0, 0], [1, 0], [0, 1], [0, 0]]))
    expected_perimeter = 2 + 2**0.5

    assert triangle_open.perimeter() == pytest.approx(expected_perimeter)
    assert triangle_closed.perimeter() == pytest.approx(expected_perimeter)


def test_jaccard_similarity():
    pytest.importorskip("shapely")

    p1 = Polygon(coordinates=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    p2 = p1.copy()

    assert p1.jaccard_similarity(p2) == pytest.approx(1)
    assert p1.jaccard_similarity(p2.translate(0.5, 0)) == pytest.approx(1 / 3)
    assert p1.jaccard_similarity(p2.translate(1, 0)) == pytest.approx(0)
    assert p1.jaccard_similarity(p2.translate(1.5, 0)) == pytest.approx(0)
    assert p1.jaccard_similarity(p2.translate(0.5, 0.5)) == pytest.approx(1 / 7)
    assert p1.jaccard_similarity(p2.translate(1, 1)) == pytest.approx(0)

    assert p1.jaccard_similarity(p2.rotate(np.pi / 2, 0.5, 0.5)) == pytest.approx(1)
    line = Polygon(coordinates=np.array([[0, 0], [1, 1], [2, 2]]))
    assert line.jaccard_similarity(line) == 0


def test_contains_points():
    """Points on the upper and right edges count, too. The result has the shape of the inputs."""
    p = Polygon(coordinates=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    for x, y, is_inside in [
        *[(0.5, 0.5, True), (1, 1, True), (0.5, 1, True)],
        *[(-0.1, 0.5, False), (0.5, -0.1, False), (0.5, 1.1, False)],
    ]:
        assert p.contains_points(x, y) == is_inside

    x, y = np.meshgrid(np.array([-0.5, 0.5]), np.array([0.5, 1.5, 0.25]))
    assert np.all(p.contains_points(x, y) == ((x > 0) & (y < 1)))
    with pytest.raises(ValueError, match="broadcast"):
        p.contains_points(np.zeros(2), np.zeros(3))


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="The error for shapes that do not broadcast is there, but broadcasting is not.",
)
def test_contains_points_along_a_line():
    p = Polygon(coordinates=np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    assert list(p.contains_points(x=np.array([-0.5, 0.5]), y=0.5)) == [False, True]


@pytest.mark.parametrize(
    "corners, area, centroid, Ixx, Iyy, Ixy",
    [
        # https://en.wikipedia.org/wiki/List_of_second_moments_of_area, with the base b = 3 and the height h = 2
        ([[0, 0], [3, 0], [3, 2], [0, 2]], 6, [1.5, 1], 2, 4.5, 0),
        ([[0, 0], [3, 0], [0, 2]], 3, [1, 2 / 3], 2 / 3, 1.5, -0.5),
        ([[0, 0], [3, 0], [3, 2]], 3, [2, 2 / 3], 2 / 3, 1.5, 0.5),
    ],
    ids=["rectangle", "triangle", "mirrored triangle"],
)
def test_section_properties(corners, area, centroid, Ixx, Iyy, Ixy):
    """The moments are about the centroid, so they do not depend on where the polygon is."""
    offset = np.array([10, -5])
    p = Polygon(coordinates=np.array(corners) + offset)
    assert p.area() == pytest.approx(area)
    assert p.centroid() == pytest.approx(np.array(centroid) + offset)
    assert p.Ixx() == pytest.approx(Ixx)
    assert p.Iyy() == pytest.approx(Iyy)
    assert p.Ixy() == pytest.approx(Ixy, abs=1e-9)
    assert p.J() == pytest.approx(Ixx + Iyy)
    # Turned by 90 degrees, x and y change places
    turned = p.rotate(np.pi / 2)
    assert turned.Ixx() == pytest.approx(Iyy)
    assert turned.Ixy() == pytest.approx(-Ixy, abs=1e-9)


def test_draw():
    corners = np.array([[0, 0], [3, 0], [0, 2]])
    Polygon(coordinates=corners).draw(color="red")
    (patch,) = plt.gca().patches
    assert np.array(patch.get_xy())[:3] == pytest.approx(corners)
    assert plt.gca().get_aspect() == 1
