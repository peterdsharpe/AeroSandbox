import itertools
from typing import Any
import warnings

from aerosandbox.geometry.airfoil import Airfoil
import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import matplotlib.pyplot as plt
import pytest


def test_import_aerosandbox_without_plotly():
    """
    plotly is an optional dependency (only included in the `[full]` extra), so importing aerosandbox must succeed
    even when plotly is not installed. This runs in a subprocess with an import hook that simulates a missing plotly.
    """
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import sys
        import importlib.abc

        class BlockPlotly(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "plotly" or name.startswith("plotly."):
                    raise ModuleNotFoundError(f"No module named {name!r} (simulated)")

        sys.meta_path.insert(0, BlockPlotly())

        import aerosandbox  # Should not require plotly
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=os.environ,
    )
    assert result.returncode == 0, (
        f"`import aerosandbox` failed when plotly was unavailable:\n{result.stderr}"
    )


### Shapes


def test_NACA_0012_matches_published_ordinates():
    """
    I. H. Abbott and A. E. von Doenhoff, "Theory of Wing Sections", Appendix I. The area is the integral of the
    formula for the thickness, in NACA Report 460.
    """
    airfoil = Airfoil("naca0012")
    x = np.array([0.0125, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.95, 1])
    y = np.array(
        [1.894, 2.615, 3.555, 4.683, 5.738, 6.002, 5.803, 4.563, 2.623, 0.807, 0.126]
    )
    assert airfoil.local_thickness(x) / 2 == pytest.approx(y / 100, abs=2e-5)
    assert airfoil.local_camber(x) == pytest.approx(0, abs=1e-12)
    assert airfoil.max_thickness() == pytest.approx(0.12, rel=1e-3)
    assert airfoil.TE_thickness == pytest.approx(0.0252 * 0.1, rel=1e-3)
    assert airfoil.LE_radius() == pytest.approx(0.0158, rel=0.01)
    area = 0.6 * 2 * (0.2969 / 1.5 - 0.126 / 2 - 0.3516 / 3 + 0.2843 / 4 - 0.1015 / 5)
    assert airfoil.area() == pytest.approx(area, rel=1e-4)


def test_NACA_4412_matches_published_ordinates():
    """Theory of Wing Sections, Appendix III: points on both sides, and the camber of 4% at 40% of the chord."""
    airfoil = Airfoil("naca4412")
    x = np.array([0.05, 0.1, 0.2, 0.4, 0.6, 0.9])
    upper = np.array([4.73, 6.59, 8.80, 9.80, 8.14, 2.71]) / 100
    lower = np.array([-2.49, -2.86, -2.74, -1.80, -1.00, -0.22]) / 100
    camber, thickness = airfoil.local_camber(x), airfoil.local_thickness(x)
    assert camber + thickness / 2 == pytest.approx(upper, abs=1.5e-4)
    assert camber - thickness / 2 == pytest.approx(lower, abs=1.5e-4)
    assert airfoil.max_camber() == pytest.approx(0.04, abs=1e-4)
    assert airfoil.local_camber(0.4) == pytest.approx(0.04, abs=1e-4)


def test_normalize():
    """An airfoil that was turned, enlarged and moved comes back, with the changes that this needs."""
    airfoil = Airfoil("naca0012")
    moved = (
        airfoil.rotate(np.radians(-7))
        .scale(2, 2)
        .translate(translate_x=3, translate_y=-1)
    )
    assert moved._known_coordinates()[airfoil.LE_index()] == pytest.approx([3, -1])
    chord_line = np.mean(moved._known_coordinates()[[0, -1]], axis=0) - np.array([3, -1])
    assert chord_line == pytest.approx([2 * np.cosd(7), -2 * np.sind(7)])

    result = moved.normalize(return_dict=True)
    assert result.pop("airfoil").coordinates == pytest.approx(
        airfoil.coordinates, abs=1e-12
    )
    assert result == pytest.approx(
        dict(x_translation=-3, y_translation=1, scale_factor=0.5, rotation_angle_deg=7)
    )
    assert moved.normalize().coordinates == pytest.approx(
        airfoil.coordinates, abs=1e-12
    )


@pytest.mark.parametrize("thickness", [0, 0.001, 0.03])
@pytest.mark.parametrize("rotation", [0, 30])
def test_set_TE_thickness(thickness, rotation):
    """Both sides open like a wedge from the leading edge, so the thickness changes linearly along the chord."""
    airfoil = Airfoil("naca2412").rotate(np.radians(rotation))
    changed = airfoil.set_TE_thickness(thickness)
    assert changed.TE_thickness == pytest.approx(thickness, abs=1e-12)
    # The gap keeps its direction
    gap, old_gap = (af._known_coordinates()[0] - af._known_coordinates()[-1] for af in (changed, airfoil))
    assert gap == pytest.approx(old_gap * thickness / airfoil.TE_thickness, abs=1e-12)
    if rotation == 0:
        x = np.linspace(0, 0.99, 10)
        change = thickness - airfoil.TE_thickness
        assert changed.local_thickness(x) == pytest.approx(
            airfoil.local_thickness(x) + change * x, abs=1e-4
        )
        assert changed.area() == pytest.approx(airfoil.area() + change / 2, rel=1e-3)


@pytest.mark.parametrize(
    "TE_thickness, scale_x, scale_y",
    [(0, -1, 1), (0, 1, -1), (0, -1, -1), (0.02, 1, -1), (0.02, -1, 1), (0.02, -1, -1)],
)
def test_scale_by_a_negative_number(TE_thickness, scale_x, scale_y):
    """A mirrored airfoil has all points of the original, and still starts at its trailing edge on the upper side."""
    airfoil = Airfoil("naca4412").set_TE_thickness(TE_thickness)
    mirrored = airfoil.scale(scale_x, scale_y)
    x = np.linspace(0.05, 0.95, 10)
    assert mirrored.local_camber(scale_x * x) == pytest.approx(
        scale_y * airfoil.local_camber(x), abs=1e-4
    )
    assert mirrored.local_thickness(scale_x * x) == pytest.approx(
        airfoil.local_thickness(x), abs=1e-4
    )
    expected = airfoil.coordinates * np.array([scale_x, scale_y])
    assert set(map(tuple, mirrored._known_coordinates())) == set(map(tuple, expected))


def test_coordinates_as_2xN_array_or_list():
    """The first was silently corrupted, and the second silently discarded."""
    points = Airfoil("naca4412").coordinates
    for given in (points.T, points.tolist()):
        assert np.all(Airfoil("Given", coordinates=given).coordinates == points)


def test_coordinates_in_the_opposite_order(tmp_path):
    """Points that start on the lower surface gave a negative thickness, and wrong lift and drag."""
    e216 = Airfoil("e216")
    points = e216.coordinates
    path = tmp_path / "reversed.dat"
    path.write_text("\n".join(["E216", *[f"{x} {y}" for x, y in points[::-1]]]))
    for reversed_points in (points[::-1], points[::-1].tolist(), path):
        np.testing.assert_allclose(
            Airfoil("Reversed", coordinates=reversed_points).coordinates, points
        )

    upside_down = Airfoil("Upside down", coordinates=points * np.array([1, -1]))
    np.testing.assert_allclose(upside_down._known_coordinates(), e216.scale(1, -1)._known_coordinates())
    assert upside_down.max_thickness() == pytest.approx(e216.max_thickness())
    assert upside_down.local_camber(0.5) == pytest.approx(-e216.local_camber(0.5))

    # The shape of variables is not known, so they stay as they are
    scale_y = cas.MX.sym("scale_y")
    variable = Airfoil(
        "Variable", coordinates=np.stack([e216.x(), e216.y() * scale_y], axis=1)
    )
    coordinates = cas.Function("f", [scale_y], [variable.coordinates])(-1)
    np.testing.assert_allclose(coordinates.full(), points * np.array([1, -1]))


def _as_matrix(points):
    # Exercise a legacy input. Only constructing the matrix, not reading it in Airfoil, should warn.
    with pytest.warns(PendingDeprecationWarning, match="the matrix subclass"):
        return np.asmatrix(points)


@pytest.mark.parametrize(
    "convert",
    [
        _as_matrix,
        lambda points: points.astype(str),
        lambda points: points.astype(object),
        lambda points: pytest.importorskip("pandas").DataFrame(points),
        lambda points: np.transpose(points).tolist(),
    ],
    ids=["matrix", "text", "objects", "DataFrame", "2xN"],
)
def test_coordinates_of_any_type_become_floats(convert):
    expected = Airfoil("naca4412").coordinates
    for points in (expected, expected[::-1]):
        coordinates = Airfoil("Odd", coordinates=convert(points)).coordinates
        assert type(coordinates) is np.ndarray and coordinates.dtype == float
        np.testing.assert_array_equal(coordinates, expected)


def test_coordinates_of_small_integers_do_not_overflow():
    """The area of this triangle, 5000, is too large for its type, so the points were turned around."""
    points = [[100, 0], [0, 100], [0, 0]]
    airfoil = Airfoil("Triangle", coordinates=np.array(points, dtype=np.int8))
    np.testing.assert_array_equal(airfoil.coordinates, points)
    assert airfoil.area() == 5000


def test_a_subclass_can_have_its_own_area():
    """The constructor must not call it, since it may need what the subclass sets later."""

    class Scaled(Airfoil):
        def __init__(self, scale, **kwargs):
            super().__init__(**kwargs)
            self.scale_of_area = scale

        def area(self):
            return self.scale_of_area * super().area()

    assert Scaled(2, name="naca0012").area() == 2 * Airfoil("naca0012").area()


def test_coordinates_invalid_shape_input():
    """
    Arrays that can't be interpreted as [x, y] coordinates should raise an explicit ValueError.
    """
    with pytest.raises(ValueError):
        Airfoil("bad", coordinates=np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        Airfoil("bad", coordinates=np.ones((5, 3)))


def test_draw_with_an_unknown_backend():
    """It drew nothing and returned None."""
    with pytest.raises(ValueError, match="matplotlib"):
        Airfoil("naca0012").draw(backend="pyvista", show=False)  # ty: ignore[invalid-argument-type]  # On purpose


def test_TE_angle():
    """
    Builds a wedge-like "airfoil" whose trailing-edge half-angles are arctan(0.1 / 0.5) each, so the total TE angle
    is exactly 2 * atan2(0.1, 0.5). (Regression test for a dot-product typo in TE_angle().)
    """
    af = Airfoil(
        name="wedge",
        coordinates=np.array(
            [
                [1.0, 0.0],
                [0.5, 0.1],
                [0.0, 0.0],
                [0.5, -0.1],
                [1.0, 0.0],
            ]
        ),
    )
    expected_TE_angle = 2 * np.degrees(np.arctan2(0.1, 0.5))
    assert af.TE_angle_deg() == pytest.approx(expected_TE_angle, abs=1e-12)


@pytest.mark.parametrize(
    "upper_side",
    [[[1, 0.01], [0, 0.01]], [[1, 0], [0.5, 0.03]], [[1, 0], [0.7, 0.06], [0.3, 0.06]]],
    ids=["plate", "diamond", "hexagon"],
)
def test_repanel_and_blend_airfoils_with_corners(upper_side):
    """
    Polygons keep their straight edges, also if they are blended. (Before, splines through their few
    points gave them 1.4 to 13 times their area.) Smooth airfoils still get splines, such as this one
    of 20 points.
    """
    upper = np.array(upper_side)
    polygon = Airfoil(
        "polygon", np.concatenate([upper, [[0, 0]], upper[::-1] * np.array([1, -1])])
    )
    assert polygon.repanel(50).area() == pytest.approx(polygon.area(), rel=5e-3)
    thinner = polygon.scale(1, 0.5)
    assert polygon.blend_with_another_airfoil(thinner).area() == pytest.approx(
        0.75 * polygon.area(), rel=5e-3
    )

    coarse = Airfoil("coarse", Airfoil("naca0012")._known_coordinates()[::20])
    x, y = np.array([0.0125, 0.05, 0.2]), np.array([0.01894, 0.03555, 0.05738])
    assert np.allclose(coarse.repanel(100).local_thickness(x) / 2, y, atol=1e-3)



@pytest.mark.parametrize(
    "airfoil",
    [
        Airfoil("sd7037"), Airfoil("e297"), Airfoil("naca2412").repanel(12),
        Airfoil("flap", coordinates=Airfoil("naca2412").add_control_surface(deflection_deg=30, hinge_point_x=0.7).coordinates),
        asb.KulfanAirfoil("e423"),
    ],
    ids=["sd7037", "nose of two points (e297)", "12 points", "flap at 30 deg", "Kulfan"],
)
def test_chart(airfoil):
    """
    The curve of each side as a function of the angle a, at x/c = sin^2(a / 2) (`_chart`, the one surface between
    airfoils): through the points (and where the nose is between two, at the least x of the parabola through the point
    of the least x and its neighbors, a point of the spline), C1 but at corners (the hinge of a flap drawn into the
    points, where the spline would go beyond them), with exact derivatives by a; a Kulfan airfoil is its formula; and
    the same in PyTorch, with derivatives by the points. Away from the nose, the curve is linear in a point's z (Hyman's
    limiter of the spline's slopes put kinks there: at 4,072 points of 1,782 airfoils of the database).
    """
    flap = airfoil.name == "flap"
    import numpy as onp

    from aerosandbox.geometry import _chart

    chart = _chart.chart_of(airfoil)
    points = onp.asarray(airfoil.coordinates)
    if isinstance(airfoil, asb.KulfanAirfoil):
        assert _chart.outline(chart, chart.knots(0), chart.knots(1)) == pytest.approx(points, abs=1e-15)
        return
    assert isinstance(chart, _chart._PointsChart)
    curve = _chart.outline(chart, chart.knots(0), chart.knots(1), chart.nose)
    if len(curve) == len(points) + 1:  # With the nose between two points
        nose = int(onp.argmin(curve[:, 0]))
        assert chart.knots(0)[0] == 0 and curve[nose, 0] < points[:, 0].min()
        curve = onp.delete(curve, nose, axis=0)
    assert curve == pytest.approx(points, abs=1e-15)
    corners = 0
    for side in (0, 1):
        knots, z = chart.knots(side), onp.asarray(chart.z[side])
        a = onp.linspace(0, onp.pi, 20001)[1:-1]
        x, zs, dx, dz = chart.evaluate(side, a)
        h = 1e-6
        assert (chart.evaluate(side, a + h)[1] - chart.evaluate(side, a - h)[1]) / (2 * h) == pytest.approx(dz, abs=1e-6)
        inner = knots[1:-1]
        left, right = chart.evaluate(side, inner - 1e-9), chart.evaluate(side, inner + 1e-9)
        smooth = ~onp.isin(inner, chart.corners(side))
        corners += int(onp.sum(~smooth))
        assert left[3][smooth] == pytest.approx(right[3][smooth], abs=1e-6)  # C1 at the points, but corners
        if flap:  # Not beyond the points next to the hinge, where they run monotonically
            k = _chart._bisect(knots, a)
            d = onp.diff(z)
            monotone = onp.concatenate([[True], d[:-1] * d[1:] > 0, [True]])
            inside = monotone[k] & monotone[k + 1]
            low, high = onp.minimum(z[k], z[k + 1]), onp.maximum(z[k], z[k + 1])
            assert onp.all(((zs >= low - 1e-15) & (zs <= high + 1e-15))[inside])
    assert corners == (1 if flap else 0)
    torch = pytest.importorskip("torch")
    tensor = torch.tensor(points, dtype=torch.float64, requires_grad=True)
    (samples,), weights = _chart.samples([_chart.chart_of(Airfoil("tensor", tensor))])
    area = torch.sum(torch.as_tensor(weights) * samples[0] * samples[3])
    (exact,), w = _chart.samples([chart])
    assert float(area) == pytest.approx(float(onp.sum(w * exact[0] * exact[3])), rel=1e-13)
    (gradient,) = torch.autograd.grad(area, tensor)
    i, step = len(points) // 3, 1e-6
    areas = []
    for change in (step, -step, 1000 * step, -1000 * step):
        (s,), w = _chart.samples([_chart.chart_of(Airfoil("changed", points + change * (onp.arange(len(points)) == i)[:, None] * [0, 1]))])
        areas.append(onp.sum(w * s[0] * s[3]))
    assert float(gradient[i, 1]) == pytest.approx((areas[0] - areas[1]) / (2 * step), rel=1e-5, abs=1e-9)
    if not flap:  # Linear in that z, also where it moves by 1e-3 (with the flap's corner, its choice may change)
        assert (areas[2] - areas[3]) / 1000 == pytest.approx(areas[0] - areas[1], rel=1e-6, abs=1e-15)


@pytest.mark.parametrize("n", [17, 33])
def test_chart_of_a_cambered_nose(n):
    """
    The nose of a cambered airfoil is between two of its points: the chart's leading edge is at the least x of the
    parabola through the point of the least x and its neighbors, so the curve of a NACA 4412 of n cosine-spaced points
    a side stays within 1e-4 of the chord of the true one (the least sampled x as the nose: 1.1e-3 and 1.0e-3 for 17 and
    33 points; 4.6.2's spline by length: 7.6e-4 and 3.2e-4).
    """
    import numpy as onp

    from aerosandbox.geometry import _chart
    from aerosandbox.geometry.airfoil.airfoil_families import get_NACA_coordinates

    chart = _chart.chart_of(Airfoil("coarse", coordinates=get_NACA_coordinates("naca4412", n_points_per_side=n)))
    a = onp.linspace(0, onp.pi, 501)
    curve = onp.concatenate([onp.stack(chart.evaluate(side, a)[:2], axis=1) for side in (0, 1)])
    fine = onp.asarray(get_NACA_coordinates("naca4412", n_points_per_side=2001), float)
    start, step = fine[:-1], onp.diff(fine, axis=0)
    t = onp.clip(onp.sum((curve[:, None] - start) * step, axis=2) / onp.sum(step**2, axis=1), 0, 1)
    distances = onp.min(onp.linalg.norm(curve[:, None] - (start + t[..., None] * step), axis=2), axis=1)
    assert onp.max(distances) < 1e-4


def test_chart_of_points_in_other_orders():
    """
    Points that start at the nose and run round the loop (as 4.6 read them) give the same curve as those from the upper
    trailing edge; points of another order say how to give them; and traced points (`jax.jit()`) say what to do, where
    they raised an `IndexError`.
    """
    import numpy as onp

    from aerosandbox.geometry import _chart

    points = onp.asarray(Airfoil("sd7037").coordinates, float)  # (Its trailing edge one point, at both ends)
    nose = int(onp.argmin(points[:, 0]))
    a = onp.linspace(0, onp.pi, 101)
    rolled = _chart.chart_of(Airfoil("from the nose", coordinates=onp.roll(points[:-1], -nose, axis=0)))
    for side in (0, 1):
        assert rolled.evaluate(side, a)[1] == pytest.approx(_chart.chart_of(Airfoil("sd7037")).evaluate(side, a)[1], abs=1e-15)
    opened = points.copy()  # An open trailing edge, both its points at the most x: from the upper one, as given
    opened[0, 1], opened[-1, 1] = opened[0, 1] + 0.006, opened[-1, 1] - 0.006
    rolled = _chart.chart_of(Airfoil("open, from the nose", coordinates=onp.roll(opened, -nose, axis=0)))
    for side in (0, 1):
        assert rolled.evaluate(side, a)[1] == pytest.approx(_chart.chart_of(Airfoil("open", coordinates=opened)).evaluate(side, a)[1], abs=1e-15)
    lednicer = onp.concatenate([points[nose::-1], points[nose:]])  # Each side from the nose
    with pytest.raises(ValueError, match="from the upper trailing edge over the leading edge"):
        _chart.chart_of(Airfoil("Lednicer", coordinates=lednicer))
    jax = pytest.importorskip("jax")

    def volume(z):
        airfoil = Airfoil("traced", coordinates=jax.numpy.stack([jax.numpy.asarray(points[:, 0]), z], axis=1))
        return asb.Wing(xsecs=[asb.WingXSec([0, y, 0], 1.0, airfoil=airfoil) for y in (0, 1)]).volume()

    with pytest.raises(NotImplementedError, match="are traced"):
        jax.jit(jax.grad(volume))(jax.numpy.asarray(points[:, 1]))
    assert jax.grad(volume)(jax.numpy.asarray(points[:, 1])).shape == (len(points),)


@pytest.mark.parametrize("modify_polars", [True, False])
def test_add_control_surface(modify_polars):
    """
    A positive deflection turns the part behind the hinge, which is on the lower surface, down by this angle; the
    rest stays. (Airfoils without polar functions raised an AttributeError or gave a DeprecationWarning.)
    """
    airfoil = Airfoil("naca0012")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        deflected = airfoil.add_control_surface(
            deflection_deg=10, hinge_point_x=0.7, modify_polars=modify_polars
        )
    half_thickness = airfoil.local_thickness(0.7) / 2
    trailing_edge = np.mean(deflected._known_coordinates()[[0, -1]], axis=0)
    assert trailing_edge == pytest.approx(
        [
            0.7 + 0.3 * np.cosd(10) + half_thickness * np.sind(10),
            -half_thickness - 0.3 * np.sind(10) + half_thickness * np.cosd(10),
        ],
        abs=1e-3,
    )
    x = np.linspace(0, 0.6, 7)
    assert deflected.local_camber(x) == pytest.approx(0, abs=1e-12)
    assert deflected.local_thickness(x) == pytest.approx(airfoil.local_thickness(x))


def test_add_control_surface_with_polar_functions():
    """
    If the Airfoil has polar functions (deprecated constructor path), add_control_surface() should carry them
    over, with the changes in lift, drag, and moment due to the deflection.
    """
    with pytest.warns(DeprecationWarning, match="work until version 6.*subclass of `Airfoil`") as record:
        af = Airfoil(
            "naca0012",
            CL_function=lambda Re, alpha, mach=0, deflection=0: 0.1 * alpha,  # Called by name, as in 4.6
            CD_function=lambda alpha, Re, mach=0, deflection=0: 0.01,
            CM_function=lambda *, alpha, Re, mach=0: 0.001 * alpha,
        )
    assert record[0].filename == __file__  # Python only shows it if it is in user code

    kwargs = {"alpha_deg": 2, "Re": 1e6, "mach": 0}  # Those of add_control_surface() by name, as generate_polars()'
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        afd = af.add_control_surface(deflection_deg=10, hinge_point_x=0.7)

    # XFoil 6.99 gives changes of +0.679 (CL) and -0.0994 (CM), and a CD of 0.01146 instead of 0.00581.
    assert afd.CL_function(**kwargs) == pytest.approx(0.2 + 0.679, abs=0.05)
    assert afd.CD_function(**kwargs) == pytest.approx(0.01 * 1146 / 581, rel=0.15)
    assert afd.CM_function(**kwargs) == pytest.approx(0.002 - 0.0994, abs=0.01)

    # With modify_polars=False, the polar functions should be carried over unmodified.
    afd2 = af.add_control_surface(deflection_deg=10, modify_polars=False)
    assert afd2.CL_function(alpha=2, Re=1e6) == pytest.approx(0.1 * 2)  # ty: ignore[missing-argument, unknown-argument]  # A function of your own


@pytest.mark.parametrize("name", ["naca0012", "airfoil without coordinates"])
def test_add_control_surface_with_polar_functions_on_grids(name):
    """Polar functions work on 2D grids, and without coordinates, as they did in version 4.2."""
    with pytest.warns(DeprecationWarning):
        af = Airfoil(
            name,
            CL_function=lambda alpha, Re, mach=0: 0.1 * alpha,
            CD_function=lambda alpha, Re, mach=0: 0.01 + 0 * alpha,
            CM_function=lambda alpha, Re, mach=0: 0 * alpha,
        )
    assert (af.coordinates is None) == (name != "naca0012")
    afd = af.add_control_surface(
        deflection_deg=10, hinge_point_x=0.7, modify_coordinates=False
    )

    alpha, Re = np.meshgrid(np.array([0.0, 2.0, 4.0]), np.array([3e5, 1e6]))
    for function in [afd.CL_function, afd.CD_function, afd.CM_function]:
        on_grid = function(alpha_deg=alpha, Re=Re, mach=0)
        assert on_grid.shape == (2, 3)
        assert on_grid[1, 2] == pytest.approx(function(alpha_deg=4.0, Re=1e6, mach=0))

        broadcast = function(alpha_deg=alpha[:1, :], Re=Re[:, :1], mach=0)
        assert broadcast == pytest.approx(on_grid)

    # XFoil 6.99 gives a change of +0.679 for the NACA 0012.
    assert afd.CL_function(alpha_deg=2, Re=1e6, mach=0) == pytest.approx(0.879, abs=0.05)


def test_optimize_through_control_surface_deflections():
    af = Airfoil("naca0001")

    opti = asb.Opti()

    d = opti.variable(init_guess=5, lower=-90, upper=90)

    afd = af.add_control_surface(deflection_deg=d, hinge_point_x=0.75)

    opti.minimize((afd._known_coordinates()[0, 1] - 0.2) ** 2)

    sol = opti.solve(verbose=False)
    assert sol(d) == pytest.approx(np.arcsind(-0.2 / 0.25), abs=5)


def test_optimize_through_control_surface_deflections_for_CL():
    af = Airfoil("naca0012")
    af.coordinates = af._known_coordinates()[::5, :]

    opti = asb.Opti()

    d = opti.variable(init_guess=5, lower=-90, upper=90)

    aero = af.get_aero_from_neuralfoil(
        alpha_deg=0,
        Re=1e6,
        mach=0,
        control_surfaces=[asb.ControlSurface(deflection_deg=d, hinge_point=0.75)],
    )

    opti.minimize((aero["CL"] - 0.5) ** 2)

    sol = opti.solve(verbose=False)

    assert sol(d) == pytest.approx(7.4, abs=0.2)  # XFoil 6.99: 7.4 degrees


@pytest.mark.parametrize(
    "name, hinge_point, deflection, CL_xfoil, CD_xfoil, CM_xfoil",
    [
        ("naca0012", 0.6, 10, 0.998, 0.01300, -0.0891),
        ("naca0012", 0.7, 10, 0.8934, 0.01146, -0.0964),
        ("naca0012", 0.7, -10, -0.5393, 0.00654, 0.1161),
        ("naca0012", 0.8, 20, 1.0888, 0.01857, -0.1450),
        ("naca0012", 0.9, 10, 0.6053, 0.00795, -0.0772),
        ("naca4412", 0.7, 10, 1.2797, 0.01171, -0.1827),
        ("naca4412", 0.8, -15, -0.1815, 0.00873, 0.0513),
        ("naca4412", 0.9, 10, 1.0142, 0.00827, -0.1677),
    ],
)
def test_control_surface_aerodynamics_match_xfoil(
    name, hinge_point, deflection, CL_xfoil, CD_xfoil, CM_xfoil
):
    """
    Compare with XFoil 6.99, which deflects the flap with its own GDES command (Re = 1e6, alpha =
    2 deg). Over 766 such points (3 airfoils, hinges at 0.6 to 0.9, -25 to 25 deg, Re of 2e5 and
    1e6), the RMS errors are 0.04 (CL), 0.007 (CM), and 10% (CD).
    """
    aero = asb.KulfanAirfoil(name).get_aero_from_neuralfoil(
        alpha_deg=2,
        Re=1e6,
        control_surfaces=[
            asb.ControlSurface(hinge_point=hinge_point, deflection_deg=deflection)
        ],
    )
    assert aero["CL"] == pytest.approx(CL_xfoil, abs=0.08)
    assert aero["CD"] == pytest.approx(CD_xfoil, rel=0.15)
    assert aero["CM"] == pytest.approx(CM_xfoil, abs=0.016)


@pytest.mark.parametrize(
    "deflection, CL_measured, CM_measured",
    [(5, 0.87, -0.100), (10, 1.00, -0.151), (15, 1.09, -0.172), (30, 1.32, -0.225)],
)
def test_control_surface_aerodynamics_match_wind_tunnel(
    deflection, CL_measured, CM_measured
):
    """
    Compare with a Clark Y wing with a full-span, sealed, plain flap of 20% chord: C. J. Wenzinger,
    "Wind-Tunnel Investigation of Ordinary and Split Flaps on Airfoils of Different Profile", NACA
    Report 554, 1936, Figures 10 and 11 (Re = 609,000, alpha = 4.25 deg). CL and CM were read off
    the plots, to about 0.03 and 0.01.
    """
    CL_over_pi_AR = CL_measured / (
        np.pi * 6
    )  # The wing was rectangular, of aspect ratio 6
    aero = asb.KulfanAirfoil("clarky").get_aero_from_neuralfoil(
        alpha_deg=4.25
        - 1.17 * np.degrees(CL_over_pi_AR),  # Glauert's correction, tau = 0.17
        Re=609e3,
        control_surfaces=[
            asb.ControlSurface(hinge_point=0.8, deflection_deg=deflection)
        ],
    )
    assert aero["CL"] == pytest.approx(CL_measured, abs=0.12)
    assert aero["CM"] == pytest.approx(CM_measured, abs=0.035)


def test_leading_edge_control_surface_matches_xfoil():
    """
    Droop the first 25% of the chord by 10 deg. Changes from the clean airfoil are compared with
    XFoil 6.99, given the coordinates of the bent airfoil (Re = 1e6, alpha = 2 deg).
    """
    airfoil = asb.KulfanAirfoil("naca4412")
    droop = asb.ControlSurface(
        hinge_point=0.25, deflection_deg=-10, trailing_edge=False
    )
    clean = airfoil.get_aero_from_neuralfoil(alpha_deg=2, Re=1e6)
    drooped = airfoil.get_aero_from_neuralfoil(
        alpha_deg=2, Re=1e6, control_surfaces=[droop]
    )
    assert drooped["CL"] - clean["CL"] == pytest.approx(-0.088, abs=0.02)
    assert drooped["CM"] - clean["CM"] == pytest.approx(-0.0288, abs=0.006)


@pytest.mark.parametrize("deflection", [-5, 5, 12])
def test_leading_edge_control_surface_over_the_whole_chord(deflection):
    """
    This turns the airfoil about its trailing edge, and so changes the angle of attack. The moment is still about the
    quarter-chord point of the undeflected airfoil, away from which the lift and drag now act.
    """
    airfoil = asb.KulfanAirfoil("naca4412")
    kwargs: dict[str, Any] = {"Re": 1e6, "model_size": "xsmall"}
    surface = asb.ControlSurface(
        hinge_point=1, deflection_deg=deflection, trailing_edge=False
    )
    turned = airfoil.get_aero_from_neuralfoil(
        alpha_deg=2, control_surfaces=[surface], **kwargs
    )
    clean = airfoil.get_aero_from_neuralfoil(alpha_deg=2 + deflection, **kwargs)
    for key in ("CL", "CD"):
        assert turned[key] == pytest.approx(clean[key], rel=1e-9)

    x = 0.75 - 0.75 * np.cosd(deflection)  # From the old to the new quarter chord
    y = 0.75 * np.sind(deflection)
    normal_force = clean["CL"] * np.cosd(2) + clean["CD"] * np.sind(2)
    axial_force = clean["CD"] * np.cosd(2) - clean["CL"] * np.sind(2)
    assert turned["CM"] == pytest.approx(
        clean["CM"] - normal_force * x + axial_force * y, rel=1e-9
    )


@pytest.mark.parametrize("mach", [0, 0.6, 1.5])
def test_neuralfoil_at_all_angles_of_attack(mach):
    """
    A symmetric airfoil upside down is the same airfoil, 360 degrees are a full turn, and across the flow it is a flat
    plate: S. F. Hoerner, "Fluid-Dynamic Drag", gives a CD of 1.98 for that.
    """

    def aero(alpha):
        return asb.KulfanAirfoil("naca0012").get_aero_from_neuralfoil(
            alpha_deg=alpha, Re=1e6, mach=mach, model_size="xsmall"
        )

    alpha = np.array([3.0, 14.0, 40.0, 90.0, 130.0, 175.0])
    up, down, full_turn = aero(alpha), aero(-alpha), aero(alpha - 360)
    for key in ("CL", "CM"):
        assert down[key] == pytest.approx(-up[key], abs=1e-6)
    for key in ("CD", "Cpmin", "mach_crit"):
        assert down[key] == pytest.approx(up[key], rel=1e-6)
    assert down["Top_Xtr"] == pytest.approx(up["Bot_Xtr"], abs=1e-6)
    for key in up:
        assert full_turn[key] == pytest.approx(up[key], abs=1e-9)

    if mach == 0:
        assert up["CD"][3] == pytest.approx(1.98, rel=0.1)
        # In the model of Truong (2020), the suction of the round nose gives 0.09
        assert up["CL"][3] == pytest.approx(0, abs=0.2)
        assert up["CM"][3] == pytest.approx(-0.25 * up["CD"][3], rel=0.05)
    # In separated flow, the side in the wind stays laminar for longer
    assert up["Top_Xtr"][3] < up["Bot_Xtr"][3]


def test_control_surfaces_that_leave_the_shape_alone():
    airfoil = asb.KulfanAirfoil("naca4412")

    def aero(alpha, *control_surfaces):
        return airfoil.get_aero_from_neuralfoil(
            alpha_deg=alpha, Re=1e6, mach=0.3, control_surfaces=list(control_surfaces)
        )

    ### Zero deflection changes nothing at all
    flap = asb.ControlSurface(hinge_point=0.7, deflection_deg=0)
    slat = asb.ControlSurface(hinge_point=0.1, deflection_deg=0, trailing_edge=False)
    assert aero(3, flap, slat) == aero(3)

    ### If the whole airfoil turns, that is a change in angle of attack
    all_moving = asb.ControlSurface(hinge_point=0, deflection_deg=5)
    for key in ["CL", "CD"]:
        assert aero(3, all_moving)[key] == pytest.approx(aero(8)[key], rel=1e-9)


def test_control_surfaces_with_arrays():
    """Arrays of deflections, hinge points, and alphas give the same as one point at a time."""
    airfoil = asb.KulfanAirfoil("naca4412")
    alpha = np.array([-2.0, 1.0, 4.0])
    deflection = np.array([-10.0, 0.0, 20.0])
    hinge_point = np.array([0.6, 0.7, 0.8])

    def aero(alpha, deflection, hinge_point):
        return airfoil.get_aero_from_neuralfoil(
            alpha_deg=alpha,
            Re=1e6,
            control_surfaces=[
                asb.ControlSurface(hinge_point=hinge_point, deflection_deg=deflection),
                asb.ControlSurface(
                    hinge_point=0.15, deflection_deg=-5, trailing_edge=False
                ),
            ],
        )

    together = aero(alpha, deflection, hinge_point)
    for i in range(3):
        alone = aero(alpha[i], deflection[i], hinge_point[i])
        for key in ["CL", "CD", "CM"]:
            assert together[key][i] == pytest.approx(alone[key], rel=1e-9)


@pytest.mark.parametrize("trailing_edge", [True, False])
@pytest.mark.parametrize("inputs", [(0, 0.7, 0), (10, 0.75, 3), (-20, 0.3, 2)])
def test_control_surface_gradients(inputs, trailing_edge):
    """CasADi's values and gradients match those from NumPy, by finite differences."""
    airfoil = asb.KulfanAirfoil("naca4412")

    def aero(deflection, hinge_point, alpha):
        result = airfoil.get_aero_from_neuralfoil(
            alpha_deg=alpha,
            Re=1e6,
            mach=0.3,
            control_surfaces=[
                asb.ControlSurface(
                    deflection_deg=deflection,
                    hinge_point=hinge_point,
                    trailing_edge=trailing_edge,
                )
            ],
        )
        return [result[key] for key in ["CL", "CD", "CM"]]

    x = cas.MX.sym("x", 3)
    outputs = cas.vertcat(*aero(x[0], x[1], x[2]))
    function = cas.Function("f", [x], [outputs, cas.jacobian(outputs, x)])
    values, gradient = [result.full() for result in function(np.array(inputs))]

    assert values[:, 0] == pytest.approx(np.array(aero(*inputs)), rel=1e-9)

    for i, step in enumerate([1e-3, 1e-6, 1e-3]):
        change = np.zeros(3)
        change[i] = step
        finite_difference = (
            np.array(aero(*(np.array(inputs) + change)))
            - np.array(aero(*(np.array(inputs) - change)))
        ) / (2 * step)
        assert gradient[:, i] == pytest.approx(finite_difference, rel=1e-4, abs=1e-6)


@pytest.mark.parametrize(
    "name, CL, mach_dd_reference",
    [
        # NACA 0012, measured: K. W. Noonan and G. J. Bingham, NASA TP-1701, 1980, Figure 11
        ("naca0012", 0.0, 0.778),
        ("naca0012", 0.4, 0.713),
        ("naca0012", 0.7, 0.636),
        # NASA supercritical airfoils: C. D. Harris, NASA TP-2969, 1990, Figure 29
        ("sc20410", 0.4, 0.808),
        ("sc20710", 0.7, 0.777),  # Measured
        ("sc20714", 0.7, 0.740),  # Measured
        ("sc21010", 1.0, 0.729),
        # Airfoils that were not used to calibrate the model. SC1095: TP-1701 again. NACA 64A012: B. N.
        # Daley and R. S. Dick, NACA TN 3607, 1956, Figure 17
        ("sc1095", 0.0, 0.815),
        ("sc1095", 0.4, 0.715),
        ("n64012a", 0.0, 0.800),
        ("n64012a", 0.4, 0.763),
    ],
)
def test_drag_divergence_mach_number(name, CL, mach_dd_reference):
    """
    Compare with published drag-divergence Mach numbers, which were read off plots to about 0.01.

    Not covered, as the model is wrong there: the SC1095 and SC1095-R8 at a CL of 0.6 to 1.0, where the
    computed values are 0.05 to 0.12 above those measured in TP-1701.
    """
    airfoil = asb.KulfanAirfoil(name)
    alpha = np.linspace(-5, 8, 27)

    def CD_at_this_CL(mach):
        aero = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha, Re=5e6, mach=mach)
        n = (
            np.argmax(aero["CL"] > CL) + 1
        )  # The first crossing, so before any loss of lift
        return np.interp(CL, aero["CL"][:n], aero["CD"][:n])

    machs = np.arange(0.55, 0.9, 0.01)
    CDs = np.array([CD_at_this_CL(mach) for mach in machs])
    mach_dd = machs[:-1][np.diff(CDs) / 0.01 > 0.1][0] + 0.005

    assert mach_dd == pytest.approx(mach_dd_reference, abs=0.03)


@pytest.mark.parametrize(
    "name, mach, alpha, Re, CL_measured, CD_measured",
    [
        # C. D. Harris, NASA TM-81927, 1981, Figure 6, with his wall correction to alpha
        ("naca0012", 0.60, 5.73, 9.0e6, 0.820, 0.0165),
        ("naca0012", 0.70, 3.21, 9.0e6, 0.510, 0.0125),
        ("naca0012", 0.74, 4.04, 9.0e6, 0.620, 0.0368),
        ("naca0012", 0.78, 1.53, 9.0e6, 0.305, 0.0165),
        # P. H. Cook et al., AGARD AR-138, 1979, cases 6 and 9, with the usual corrections to alpha
        ("rae2822", 0.725, 2.44, 6.5e6, 0.743, 0.0127),
        ("rae2822", 0.730, 2.79, 6.5e6, 0.803, 0.0168),
    ],
)
def test_transonic_aerodynamics_match_wind_tunnel(
    name, mach, alpha, Re, CL_measured, CD_measured
):
    """
    Over all 38 points of the NACA 0012 at Mach 0.5 to 0.8, the RMS errors are 0.03 (CL) and 0.008
    (CD). At the start of the drag rise, the computed CD is typically 25 to 35% too low.
    """
    aero = asb.KulfanAirfoil(name).get_aero_from_neuralfoil(
        alpha_deg=alpha, Re=Re, mach=mach, xtr_upper=0.05, xtr_lower=0.05
    )
    assert aero["CL"] == pytest.approx(CL_measured, abs=0.11)
    assert aero["CD"] == pytest.approx(CD_measured, rel=0.4)


def test_lift_limit_at_high_subsonic_speed():
    """Compare with the NACA 0012 at Mach 0.5: a CL of at most 1.02 (NASA TM-81927, Figure 6)."""
    aero = asb.KulfanAirfoil("naca0012").get_aero_from_neuralfoil(
        alpha_deg=np.linspace(0, 16, 65),
        Re=9e6,
        mach=0.5,
        xtr_upper=0.05,
        xtr_lower=0.05,
    )
    assert np.max(aero["CL"]) == pytest.approx(1.02, abs=0.1)


def test_wave_drag():
    airfoil = asb.KulfanAirfoil("rae2822")

    def aero(mach):
        return airfoil.get_aero_from_neuralfoil(alpha_deg=1, Re=6.5e6, mach=mach)

    ### There is no wave drag at low speed. "CD" includes the wave drag at high speed.
    assert aero(0.5)["CD_wave"] == pytest.approx(0, abs=1e-6)
    assert aero(0.8)["CD_wave"] > 0.01
    assert aero(0.8)["CD"] - aero(0.8)["CD_wave"] == pytest.approx(
        aero(0.5)["CD"], abs=1e-6
    )

    ### CL, CD, and CM have no jumps along Mach number.
    aero_sweep = aero(np.linspace(0, 2, 2001))
    for key in ["CL", "CD", "CM"]:
        assert np.max(np.abs(np.diff(aero_sweep[key]))) < 0.01


def test_supersonic_lift_and_drag_due_to_lift():
    """Compare with linear theory of thin airfoils: CL = 4 * alpha / beta, and CD = CL * alpha."""
    airfoil = asb.KulfanAirfoil("naca0012")
    alpha, mach = 2, 1.5
    lifting, not_lifting = [
        airfoil.get_aero_from_neuralfoil(alpha_deg=a, Re=1e7, mach=mach)
        for a in (alpha, 0)
    ]
    CL_theory = 4 * np.radians(alpha) / (mach**2 - 1) ** 0.5
    CD_theory = CL_theory * np.radians(alpha)
    assert lifting["CL"] == pytest.approx(CL_theory, rel=0.1)
    assert lifting["CD"] - not_lifting["CD"] == pytest.approx(CD_theory, rel=0.2)


def test_lift_at_zero_mach_is_that_of_neuralfoil():
    import neuralfoil as nf

    airfoil = asb.KulfanAirfoil("naca4412")
    kwargs: dict[str, Any] = {"Re": 1e6, "model_size": "large"}
    aero = airfoil.get_aero_from_neuralfoil(alpha_deg=3, **kwargs, mach=0)
    raw = nf.get_aero_from_kulfan_parameters(
        airfoil.kulfan_parameters, alpha=3, **kwargs
    )
    assert aero["CL"] == pytest.approx(raw["CL"].item(), rel=1e-4)
    assert aero["CM"] == pytest.approx(raw["CM"].item(), rel=1e-4)
    # The pitching moment of an airfoil is "CM"; asked by the key of the 3D results, the error says so
    for a in (aero, asb.Airfoil("naca4412").get_aero_from_neuralfoil(alpha_deg=3, Re=1e6)):
        with pytest.raises(KeyError, match="pitching moment of an airfoil is 'CM'"):
            a["Cm"]
        assert "Cm" not in a


def test_model_sizes_are_neuralfoils():
    """`asb`'s copy of `neuralfoil.ModelSize`, which `import aerosandbox` does not import."""
    import typing

    import neuralfoil as nf

    from aerosandbox.geometry.airfoil.airfoil import ModelSize

    assert typing.get_args(ModelSize) == typing.get_args(nf.ModelSize)


def test_old_names_of_neuralfoil_model_sizes():
    """NeuralFoil 0.3 had eight model sizes, and 0.4 has five."""
    airfoil = asb.Airfoil("naca4412")
    kwargs: dict[str, Any] = {"alpha_deg": 3, "Re": 1e6}
    with pytest.warns(DeprecationWarning, match="xlarge"):
        old = airfoil.get_aero_from_neuralfoil(**kwargs, model_size="xxxlarge")  # ty: ignore[invalid-argument-type]  # On purpose
    new = airfoil.get_aero_from_neuralfoil(**kwargs, model_size="xlarge")
    assert old["CL"] == new["CL"]


@pytest.mark.parametrize(
    "AirfoilClass, tolerance",
    # NeuralFoil fits Kulfan parameters to an Airfoil by itself: in a similar way, but details depend on its version
    [(asb.Airfoil, 1e-3), (asb.KulfanAirfoil, 1e-9)],
)
def test_neuralfoil_boundary_layer(AirfoilClass, tolerance):
    """The keys of the boundary layer have the values that NeuralFoil gives."""
    import neuralfoil as nf

    airfoil = AirfoilClass("naca4412")
    alpha = np.array([0.0, 5.0])
    aero = airfoil.get_aero_from_neuralfoil(
        alpha_deg=alpha, Re=1e6, model_size="small", include_360_deg_effects=False
    )
    raw = nf.get_aero_from_airfoil(
        airfoil, alpha, 1e6, model_size="small", include_boundary_layer=True
    )
    for i, (old_name, name) in itertools.product(
        [0, 17, 31], [("theta", "theta"), ("H", "H"), ("ue/vinf", "ue_over_vinf")]
    ):
        for side in ("upper", "lower"):
            assert aero[f"{side}_bl_{old_name}_{i}"] == pytest.approx(
                raw["boundary_layer"][side][name][:, i], rel=tolerance
            )
    assert aero["Top_Xtr"] == pytest.approx(raw["transition"]["upper"], rel=tolerance)
    assert aero["Bot_Xtr"] == pytest.approx(raw["transition"]["lower"], rel=tolerance)


@pytest.mark.parametrize("AirfoilClass", [asb.Airfoil, asb.KulfanAirfoil])
def test_neuralfoil_takes_lists_and_grids(AirfoilClass):
    airfoil = AirfoilClass("naca4412")
    from_lists = airfoil.get_aero_from_neuralfoil(
        alpha_deg=[0, 5], Re=1e6, mach=[0, 0.3]
    )
    from_arrays = airfoil.get_aero_from_neuralfoil(
        alpha_deg=np.array([0, 5]), Re=1e6, mach=np.array([0, 0.3])
    )
    assert np.all(from_lists["CL"] == from_arrays["CL"])

    # A grid broadcasts as in NumPy, and gives the same as a loop
    grid = airfoil.get_aero_from_neuralfoil(
        alpha_deg=np.array([[0], [5]]), Re=1e6, mach=np.array([0, 0.3, 0.5])
    )
    assert np.shape(grid["CL"]) == (2, 3)
    for i, j in itertools.product(range(2), range(3)):
        point = airfoil.get_aero_from_neuralfoil(
            alpha_deg=[0, 5][i], Re=1e6, mach=[0, 0.3, 0.5][j]
        )
        assert grid["CL"][i, j] == pytest.approx(point["CL"], rel=1e-12)
    with pytest.raises(ValueError, match="empty batch"):
        airfoil.get_aero_from_neuralfoil(alpha_deg=[], Re=1e6)


@pytest.mark.parametrize("mach", [0.6, 0.74, 0.8, 1.05])
def test_transonic_gradients(mach):
    """CasADi's values and gradients match those from NumPy, by finite differences."""
    airfoil = asb.KulfanAirfoil("rae2822")

    def aero(alpha, mach):
        result = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha, Re=6.5e6, mach=mach)
        return [result[key] for key in ["CL", "CD", "CM", "CD_wave", "mach_dd"]]

    inputs = np.array([2.0, mach])
    x = cas.MX.sym("x", 2)
    outputs = cas.vertcat(*aero(x[0], x[1]))
    function = cas.Function("f", [x], [outputs, cas.jacobian(outputs, x)])
    values, gradient = [result.full() for result in function(inputs)]

    assert values[:, 0] == pytest.approx(np.array(aero(*inputs)), rel=1e-9)

    for i, change in enumerate(1e-5 * np.eye(2)):
        finite_difference = (
            np.array(aero(*(inputs + change))) - np.array(aero(*(inputs - change)))
        ) / 2e-5
        assert gradient[:, i] == pytest.approx(finite_difference, rel=1e-4, abs=1e-6)


def neuralfoil_coefficients(airfoil, alpha, Re=1e6):
    """NeuralFoil's CL, CD, and CM, where CM is about (0.25, 0) in the airfoil's coordinates."""
    aero = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha, Re=Re)
    return np.array([aero[key].item() for key in ["CL", "CD", "CM"]])


@pytest.mark.parametrize(
    "rotation, dx, dy, CM_xfoil",
    [
        (0, 0, 0, -0.0905),
        (0, 0.25, 0, -0.4087),
        (0, 0, -0.5, -0.0023),
        (-5, 0, 0.5, -0.1526),
    ],
)
def test_neuralfoil_moment_of_moved_airfoil_matches_xfoil(rotation, dx, dy, CM_xfoil):
    """Compare with XFoil 6.99, given the same coordinates (Re = 1e6, alpha = 8 deg)."""
    airfoil = asb.Airfoil("naca4412").rotate(np.radians(rotation)).translate(dx, dy)
    CM = neuralfoil_coefficients(airfoil, alpha=8)[2]
    assert CM == pytest.approx(CM_xfoil, abs=0.01)


def test_neuralfoil_coefficients_do_not_depend_on_how_the_airfoil_is_drawn():
    """
    Turning the airfoil and the wind together about the moment reference point, (0.25, 0), or
    enlarging the airfoil about it at the same chord Reynolds number, must change nothing.
    """
    airfoil = asb.Airfoil("naca4412").translate(0.3, -0.4)
    expected = neuralfoil_coefficients(airfoil, alpha=8)

    turned = airfoil.rotate(np.radians(-8), x_center=0.25)
    assert neuralfoil_coefficients(turned, alpha=0) == pytest.approx(expected, abs=1e-4)

    enlarged = airfoil.translate(-0.25, 0).scale(2, 2).translate(0.25, 0)
    assert neuralfoil_coefficients(enlarged, alpha=8, Re=0.5e6) == (
        pytest.approx(expected, abs=1e-4)
    )


@pytest.mark.parametrize("AirfoilClass", [asb.Airfoil, asb.KulfanAirfoil])
def test_neuralfoil_results_have_the_shape_of_the_inputs(AirfoilClass):
    airfoil = AirfoilClass("naca4412")
    flap = asb.ControlSurface(deflection_deg=5)

    aero = airfoil.get_aero_from_neuralfoil(
        alpha_deg=5, Re=1e6, control_surfaces=[flap]
    )
    assert all(np.ndim(value) == 0 for value in aero.values())
    assert f"{aero['CL']:.3f}" == f"{float(aero['CL']):.3f}"

    for alpha in (np.array([5.0]), np.linspace(0, 5, 3)):
        aero = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha, Re=1e6)
        assert all(np.shape(value) == np.shape(alpha) for value in aero.values())

    # Deflections broadcast with the operating points, too: two flap settings and three angles
    alpha, deflections = np.linspace(0, 6, 3), np.array([[0.0], [10.0]])
    flaps = [asb.ControlSurface(deflection_deg=deflections, hinge_point=0.8)]
    aero = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha, Re=1e6, control_surfaces=flaps)
    for i, j in itertools.product(range(2), range(3)):
        one = [asb.ControlSurface(deflection_deg=deflections[i, 0], hinge_point=0.8)]
        expected = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha[j], Re=1e6, control_surfaces=one)
        for key in ("CL", "CD", "CM"):
            assert aero[key][i, j] == pytest.approx(expected[key], rel=1e-9), key


def test_indexing_a_scalar_result_is_an_error():
    """Before version 4.3.0, such results were arrays of length 1; 4.3 to 4.6 warned that indexing them would be an error."""
    CL = asb.Airfoil("naca4412").get_aero_from_neuralfoil(alpha_deg=5, Re=1e6)["CL"]

    assert type(CL) is np.float64
    with pytest.raises(IndexError):
        CL[0]
    assert not np.iterable(CL)


def test_neuralfoil_with_numbers_takes_few_steps_through_the_array_layer():
    """
    With numbers, a call for a few points takes about 1 ms, and each function of `aerosandbox.numpy` that it calls adds
    its choice of the library. Converting the 200 results to floats, twice, once took 400 of these calls (2027-01-01).
    """
    import sys

    wrapper = np.exp.__code__  # That of all of `aerosandbox.numpy`'s functions
    airfoil = asb.Airfoil("naca4412")
    kwargs: dict[str, Any] = {"alpha_deg": np.linspace(0, 10, 22), "Re": 1e6, "mach": 0.3}
    airfoil.get_aero_from_neuralfoil(**kwargs)  # What loads once
    calls = []

    def profile(frame, event, arg):
        if event == "call" and frame.f_code is wrapper:
            calls.append(None)

    sys.setprofile(profile)
    try:
        airfoil.get_aero_from_neuralfoil(**kwargs)
    finally:
        sys.setprofile(None)
    assert 100 < len(calls) < 300  # 215 today; 653 before


def test_neuralfoil_sees_changes_of_the_coordinates(monkeypatch):
    """The Kulfan parameters are fitted once for each shape, and not again for each analysis."""
    from aerosandbox.geometry.airfoil import airfoil_families

    n_fits = []
    original = airfoil_families.get_kulfan_parameters
    monkeypatch.setattr(
        airfoil_families,
        "get_kulfan_parameters",
        lambda *args, **kwargs: n_fits.append(1) or original(*args, **kwargs),
    )

    def get_CL(airfoil):
        return airfoil.get_aero_from_neuralfoil(alpha_deg=0, Re=1e6)["CL"]

    airfoil = asb.Airfoil("naca4411")
    CL = get_CL(airfoil)
    assert get_CL(airfoil) == get_CL(asb.Airfoil("naca4411")) == CL
    assert len(n_fits) == 1

    airfoil._known_coordinates()[:, 1] *= -1  # In place, and so also in the wrong order
    airfoil.coordinates = airfoil._known_coordinates()[::-1]
    assert get_CL(airfoil) == pytest.approx(-CL, abs=1e-3)


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
@pytest.mark.parametrize("AirfoilClass", [asb.Airfoil, asb.KulfanAirfoil])
def test_draw(backend, AirfoilClass):
    """The outline, and the mean camber line if asked for."""
    pytest.importorskip(backend)
    airfoil = AirfoilClass("naca4412")
    figure = airfoil.draw(backend=backend, draw_mcl=True, show=False)
    if backend == "matplotlib":
        assert figure is plt.gca()  # The axes, as other draws give (it used to return None)
        outline, camber_line = [line.get_xydata() for line in plt.gca().lines]
    else:
        outline, camber_line = [np.stack([t.x, t.y], axis=1) for t in figure.data]
    assert outline == pytest.approx(airfoil.coordinates)
    assert np.max(np.asarray(camber_line)[:, 1]) == pytest.approx(airfoil.max_camber(), rel=1e-3)


def test_set_TE_thickness_to_a_variable():
    opti = asb.Opti()
    airfoil = asb.Airfoil("naca4412")
    result = airfoil.set_TE_thickness(opti.variable(init_guess=0.01)).coordinates
    assert opti.value(result, opti.initial()) == pytest.approx(
        airfoil.set_TE_thickness(0.01).coordinates
    )


@pytest.mark.parametrize("scale", [(1, -1), (-0.5, 1), (-0.5, -2), (0.5, 2)])
def test_scale_by_variables(scale):
    """Their signs change the order of the points, and the initial guess must not decide that."""
    opti = asb.Opti()
    x, y = opti.variable(init_guess=1), opti.variable(init_guess=1)
    airfoil = asb.Airfoil("naca4412").set_TE_thickness(0)
    scaled = airfoil.scale(x, y).coordinates
    flipped = asb.KulfanAirfoil("naca4412").scale(1, y)
    opti.subject_to([x == scale[0], y == scale[1]])
    opti.minimize(x)
    sol = opti.solve(verbose=False)
    assert sol(scaled) == pytest.approx(airfoil.scale(*scale).coordinates, abs=1e-6)
    expected = asb.KulfanAirfoil("naca4412").scale(1, scale[1])
    for name, value in expected.kulfan_parameters.items():
        result = sol(flipped.kulfan_parameters[name])
        assert result == pytest.approx(value, abs=1e-6)


def test_normalize_has_finite_derivatives_at_the_trailing_edge():
    """`normalize()` finds the leading edge by the squared distance from the trailing edge, so that derivatives by the
    trailing edge's own points are finite in PyTorch (the distance's square root has an infinite slope there)."""
    from typing import Any

    torch = pytest.importorskip("torch")
    numbers: Any = asb.Airfoil("naca2412").repanel(n_points_per_side=31).coordinates
    numbers[0] = numbers[-1] = [1, 0]  # A sharp trailing edge, so that its points are at zero distance from it
    coordinates: Any = torch.tensor(numbers, dtype=torch.float64, requires_grad=True)
    normalized: Any = asb.Airfoil(coordinates=coordinates).normalize()
    (normalized.coordinates**2).sum().backward()
    assert torch.isfinite(coordinates.grad).all()
    expected: Any = asb.Airfoil(coordinates=numbers).normalize()
    assert normalized.coordinates.detach().numpy() == pytest.approx(expected.coordinates, rel=1e-14, abs=1e-15)


def test_numbers_of_an_airfoil_that_are_tensors_which_require_grad():
    """A blend's fraction, a translation and a polygon's scale: they met NumPy's arrays as raw tensors, which raised
    ("Can't call numpy() on Tensor that requires grad", or another TypeError)."""
    torch = pytest.importorskip("torch")
    a, b = asb.Airfoil("naca4412"), asb.Airfoil("naca0012")
    kulfan, other = asb.KulfanAirfoil("naca2412"), asb.KulfanAirfoil("naca0012")
    polygon = asb.Polygon(a.coordinates)
    cases = {
        "blend": lambda f: a.blend_with_another_airfoil(b, f).coordinates,
        "Kulfan blend": lambda f: np.stack(kulfan.blend_with_another_airfoil(other, f).upper_weights),
        "translate": lambda f: a.translate(f, f).coordinates,
        "Polygon.scale": lambda f: polygon.scale(f, f).coordinates,
    }
    for name, function in cases.items():
        fraction = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
        value: Any = function(fraction)
        (gradient,) = torch.autograd.grad(value.sum(), fraction)
        h = 1e-6
        difference = (np.sum(function(0.3 + h)) - np.sum(function(0.3 - h))) / (2 * h)
        assert value.detach().numpy() == pytest.approx(function(0.3), rel=1e-12, abs=1e-14), name
        assert float(gradient) == pytest.approx(difference, rel=1e-6), name
    fractions = torch.tensor([0.0, 0.3, 1.0], dtype=torch.float64)
    blends = torch.vmap(cases["blend"])(fractions)
    assert blends.numpy() == pytest.approx(np.stack([cases["blend"](float(f)) for f in fractions]), rel=1e-12, abs=1e-14)


def test_corners_of_points_that_an_optimizer_moves_are_held():
    """
    Where the curve breaks (a flap's hinge drawn into the points) is a choice by the points' values: held in an
    `Opti` at its initial guess, with a warning where the solution would choose otherwise (a step of 4.8e-4 c^2 in
    the area of e423 at 36.75 degrees).
    """
    import numpy as onp

    flapped = Airfoil("e423").add_control_surface(deflection_deg=40, hinge_point_x=0.7, modify_polars=False)
    points = onp.asarray(flapped.coordinates, float)
    plain = onp.asarray(Airfoil("e423").coordinates, float)
    nose = int(onp.argmin(plain[:, 0]))
    smooth = points[:, 1].copy()  # The undeflected sides at the same x: no corner
    n = int(onp.argmin(points[:, 0]))
    smooth[: n + 1] = onp.interp(points[: n + 1, 0], plain[nose::-1, 0], plain[nose::-1, 1])
    smooth[n:] = onp.interp(points[n:, 0], plain[nose:, 0], plain[nose:, 1])
    opti = asb.Opti()
    z = opti.variable(init_guess=points[:, 1])
    wing = asb.Wing(xsecs=[asb.WingXSec([0, y, 0], 1.0, airfoil=Airfoil("var", coordinates=np.stack([points[:, 0], z], axis=1)))
                           for y in (0, 1)])  # fmt: skip
    opti.subject_to(wing.volume() >= 0)
    opti.minimize(np.sum((z - smooth) ** 2))
    with pytest.warns(UserWarning, match="where the curve of the airfoil 'var' has its nose, corners and straight sides"):
        opti.solve(verbose=False)
