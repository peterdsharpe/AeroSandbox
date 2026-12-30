"""Tests of the airfoils in the UIUC database, and of `Airfoil.repanel()` on them."""

import importlib.util

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Array
from aerosandbox.geometry.airfoil.airfoil_families import get_UIUC_coordinates


def coordinates_of(airfoil: asb.Airfoil) -> Array:
    """The coordinates of an airfoil that has them."""
    assert airfoil.coordinates is not None
    return airfoil.coordinates


def find_problems(af: asb.Airfoil) -> list[str]:
    """Return everything that is wrong with an airfoil."""
    x, y = af.x(), af.y()
    distances = np.linalg.norm(np.diff(af.coordinates, axis=0), axis=1)
    thicknesses = af.local_thickness(np.linspace(np.min(x), np.max(x), 501))
    has_shapely = importlib.util.find_spec("shapely") is not None
    checks = {
        "has fewer than 4 points": af.n_points() < 4,
        "has a strange area": not 0 < af.area() < 0.6,
        "does not begin at x = 0": abs(np.min(x)) > 0.1,
        "does not end at x = 1": abs(np.max(x) - 1) > 0.1,
        "is far from the x-axis": np.max(np.abs(y)) > 0.5,
        "has duplicate points": np.any(distances == 0),
        "has a large gap between points": np.max(distances) > 0.8,
        "has a negative thickness": np.any(thicknesses < 0),
        "has a closed trailing edge without an angle": (
            af.TE_thickness == 0 and af.TE_angle_deg() <= 0
        ),
        "has surfaces that end at different x": abs(x[0] - x[-1]) > 0.02,
        "crosses itself": has_shapely and not af.as_shapely_polygon().is_valid,
    }
    return [problem for problem, is_present in checks.items() if is_present]


def test_airfoil_database_validity():
    """
    All airfoils have sensible shapes, with points that go from the trailing edge along the upper side to the leading
    edge, and back along the lower side.
    """
    problems = {}
    for name in asb.airfoil_names():
        coordinates = get_UIUC_coordinates(name)
        airfoil = asb.Airfoil(name, coordinates=coordinates)
        problems[name] = find_problems(airfoil)
        if not np.array_equal(coordinates_of(airfoil), coordinates):  # Turned around
            problems[name].append("has points in the opposite order")
    assert len(problems) > 2000
    assert {"sd7037", "ag24", "clarky"} <= set(problems)
    assert {name: p for name, p in problems.items() if p} == {}


# Those with the fewest points, the largest change in shape by `repanel()` in the whole database, and some usual ones
airfoils_to_repanel = (
    *("goe358", "goe300", "ea61009", "ea81006", "goe797"),
    *("e376", "e379", "as6097", "goe462", "goe417a", "m25", "ah7476"),
    *("naca0012", "sd7037", "ag24", "rae2822", "sc20714", "s1223", "fx63137"),
)


@pytest.mark.parametrize("name", airfoils_to_repanel)
def test_repanel(name):
    """
    The new airfoil has the asked number of points, at cosine-spaced distances along each side, and the same shape:
    where it has few points, the smooth curve through them is a little outside of the polygon.
    """
    pytest.importorskip("shapely")
    af = asb.Airfoil(name)
    new = af.repanel(n_points_per_side=100)
    assert new.n_points() == 199
    assert coordinates_of(new)[[0, 99, -1]] == pytest.approx(
        coordinates_of(af)[[0, af.LE_index(), -1]], abs=1e-9
    )
    assert af.jaccard_similarity(new) > 1 - 3 / af.n_points()

    distances = np.cumsum(np.linalg.norm(np.diff(new.coordinates, axis=0), axis=1))
    along_upper_side = distances[:99] / distances[98]
    assert along_upper_side == pytest.approx(np.cosspace(0, 1, 100)[1:], abs=5e-3)


def test_repanel_with_a_duplicate_point():
    af = asb.Airfoil("naca2412")
    af = asb.Airfoil(
        "Duplicate", np.concatenate([coordinates_of(af)[:50], coordinates_of(af)[49:]])
    )
    with pytest.raises(ValueError, match="duplicate point"):
        af.repanel()
