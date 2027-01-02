"""Tests of `Wing.section_at()`, the exact cross-section of a wing's skin, for ribs and templates."""

import importlib.util
from typing import Literal

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def make_wing(loft: Literal["straight", "smooth"] = "straight", airfoils=("naca2412", "naca2412", "naca2412")) -> asb.Wing:
    """Tapered, swept, twisted, with dihedral that changes."""
    return asb.Wing(
        symmetric=True,
        loft=loft,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.0, twist_deg=3, airfoil=asb.Airfoil(airfoils[0])),
            asb.WingXSec(xyz_le=[0.3, 2, 0.2], chord=0.6, twist_deg=-1, airfoil=asb.Airfoil(airfoils[1])),
            asb.WingXSec(xyz_le=[0.7, 3, 0.6], chord=0.3, twist_deg=-4, airfoil=asb.Airfoil(airfoils[2])),
        ],
    )


def in_space(polygon: asb.Polygon, frame: asb.Frame) -> onp.ndarray:
    """The points of the section in geometry axes."""
    pose = frame._pose(None)
    return onp.array([pose.apply(onp.array([u, 0.0, v])) for u, v in polygon.coordinates])


def out_of_plane(points: onp.ndarray) -> float:
    return float(onp.linalg.svd(points - points.mean(axis=0), compute_uv=False)[-1])


def test_at_cross_sections_are_the_points_of_mesh_body(monkeypatch):
    """At the cross-sections, the section is exactly the skin's points of `mesh_body()` (here at the airfoils' own
    points), and the polygon's origin is the point with the least x/c."""
    wing = make_wing()
    polygons = [wing.section_at(fraction) for fraction in (0, 1)]
    from aerosandbox.geometry import _chart

    monkeypatch.setattr(_chart, "spaced", lambda charts, *args: wing._outline_coordinates())
    mesh_points, _ = wing.mesh_body(mesh_symmetric=False)
    mesh_points = mesh_points.reshape(-1, len(wing.xsecs), 3)
    for (polygon, frame), j in zip(polygons, (0, 2)):
        assert in_space(polygon, frame) == pytest.approx(mesh_points[:, j], abs=1e-12)
        assert polygon.coordinates[onp.argmin(wing._outline_coordinates()[j][:, 0])] == pytest.approx([0, 0], abs=1e-15)
    spans = onp.asarray(wing.span(per_section=True))
    polygon, frame = wing.section_at(spans[0] / onp.sum(spans))
    assert in_space(polygon, frame) == pytest.approx(mesh_points[:, 1], abs=1e-12)


def test_between_sections_on_the_rulings_and_planar():
    wing = make_wing()
    skin, _ = wing._skin_outlines()
    polygon, frame = wing.section_at(0.3)
    points = in_space(polygon, frame)
    assert out_of_plane(points) < 1e-12
    # Each point lies on its ruling, at the same fraction (the airfoils are the same)
    fractions = onp.sum((points - skin[:, 0]) * (skin[:, 1] - skin[:, 0]), axis=1) / onp.sum(
        (skin[:, 1] - skin[:, 0]) ** 2, axis=1
    )
    assert fractions == pytest.approx(fractions[0], abs=1e-12)
    assert points == pytest.approx(skin[:, 0] + fractions[:, None] * (skin[:, 1] - skin[:, 0]), abs=1e-12)
    # At 0.3 of the span, as `span()` measures it (along the quarter chords, in the YZ plane)
    quarter_chords = wing._compute_points(0.25)
    reached = fractions[0] * onp.linalg.norm((quarter_chords[1] - quarter_chords[0])[1:])
    assert reached == pytest.approx(0.3 * wing.span() / 2, rel=1e-12)
    # On the surface of `signed_distance()` (whose splines pass through the airfoils' points)
    assert onp.abs(wing.signed_distance(points)) == pytest.approx(0, abs=1e-9)
    # With different airfoils, still planar (cut by the plane of the interpolated cross-section)
    polygon, frame = make_wing(airfoils=("naca2412", "naca0012", "naca4412")).section_at(0.3)
    assert out_of_plane(in_space(polygon, frame)) < 1e-12


def test_cut_by_a_plane():
    wing = make_wing()
    skin, _ = wing._skin_outlines()
    polygon, frame = wing.section_at(plane=([0, 1.2, 0], [0, 1, 0]))
    points = in_space(polygon, frame)
    assert points[:, 1] == pytest.approx(1.2, abs=1e-12)  # On the plane
    assert frame._pose(None).turn(onp.array([0, 1.0, 0])) == pytest.approx([0, 1, 0], abs=1e-12)
    a, b = skin[:, 0], skin[:, 1]  # On its ruling
    fractions = (points[:, 1] - a[:, 1]) / (b[:, 1] - a[:, 1])
    assert points == pytest.approx(a + fractions[:, None] * (b - a), abs=1e-12)
    with pytest.raises(ValueError, match="once"):
        wing.section_at(plane=([0, 5, 0], [0, 1, 0]))
    # In the planes of the root (y = 0, where the skin is cut) and of the tip, with the normal either way: the
    # cross-sections themselves
    _, tip = wing.section_at(1.0)
    tip_normal = tip._pose(None).turn(onp.array([0, 1.0, 0]))
    for j, (point, normal) in ((0, ([0, 0, 0], onp.array([0, 1.0, 0]))), (2, (onp.array(tip.xyz), tip_normal))):
        for sign in (1, -1):
            polygon, frame = wing.section_at(plane=(point, sign * normal))
            assert in_space(polygon, frame) == pytest.approx(skin[:, j], abs=1e-12)
    # At a cross-section between two sections of a smooth loft, each ruling once
    smooth = make_wing("smooth")
    for sign in (1, -1):
        polygon, frame = smooth.section_at(plane=([0, 2, 0], [0, sign, 0]))
        assert in_space(polygon, frame)[:, 1] == pytest.approx(2, abs=1e-12)


def test_smooth_loft():
    """On the curve of the smooth loft: each point is on the surface of `signed_distance()` and `volume()`, which
    follows the curve, and the section is planar."""
    wing = make_wing("smooth")
    polygon, frame = wing.section_at(0.0)
    _, frames = wing._frames_of_curve()
    x, z = (onp.stack([c[:, k] for c in wing._outline_coordinates()], axis=1) for k in (0, 1))
    skin = wing._skin_points(x, z, wing._skin_frames(frames))
    assert in_space(polygon, frame) == pytest.approx(skin[:, 0], abs=1e-12)
    polygon, frame = wing.section_at(plane=([0, 1.2, 0], [0, 1, 0]))
    points = in_space(polygon, frame)
    assert points[:, 1] == pytest.approx(1.2, abs=1e-9)
    assert out_of_plane(points) < 1e-9
    assert onp.abs(wing.signed_distance(points)) == pytest.approx(0, abs=1e-7)
    polygon, frame = wing.section_at(0.4)
    points = in_space(polygon, frame)
    assert out_of_plane(points) < 1e-12
    assert onp.abs(wing.signed_distance(points)) == pytest.approx(0, abs=1e-7)
    ### Given from the tip, the same section, also in the piece next to the root, which is cut (was cut at the tip)
    for fraction in (0.05, 0.9):
        tip_first = in_space(*wing._reversed().section_at(1 - fraction))
        assert tip_first == pytest.approx(in_space(*wing.section_at(fraction)), abs=1e-9)


def test_numbers_only():
    opti = asb.Opti()
    wing = make_wing()
    wing.xsecs[1].chord = opti.variable(0.6)
    with pytest.raises(TypeError, match=r"sol\("):
        wing.section_at(0.5)
    wing = make_wing()
    wing.xsecs[1].chord = np.array([0.6, 0.5])
    with pytest.raises(TypeError, match="index one airplane of the batch"):
        wing.section_at(0.5)
    wing = make_wing()
    airfoil = asb.KulfanAirfoil("naca2412")  # A batch of weights, set after the constructor (which refuses them)
    airfoil.upper_weights = np.stack([airfoil.upper_weights] * 2)
    airfoil.lower_weights = np.stack([airfoil.lower_weights] * 2)
    wing.xsecs[1].airfoil = airfoil
    with pytest.raises(TypeError, match="index one airplane of the batch"):
        wing.section_at(0.5)
    if importlib.util.find_spec("torch"):  # Nor a tensor where it cuts (it raised PyTorch's error for one with derivatives)
        import torch

        with pytest.raises(TypeError, match=r"np\.get_value\(\)"):
            make_wing().section_at(torch.tensor(0.5, requires_grad=True))  # ty: ignore[invalid-argument-type]  # On purpose
