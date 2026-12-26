import copy
from pathlib import Path

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

pytest.importorskip("manifold3d")
from scipy.spatial import cKDTree

from aerosandbox.geometry.closed_surface import ClosedSurface


def make_airplane(span=9.0, width=0.8, airfoil=None):
    """A light airplane with a wing, a tail, a fin, a fuselage and a canopy."""
    airfoil = airfoil or asb.Airfoil("naca2412")
    tail_foil = asb.Airfoil("naca0010")
    wing = asb.Wing(
        name="Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec([1.5, 0, 0], 1.4, 2, airfoil),
            asb.WingXSec([1.7, span / 2, 0.3], 0.8, 0, airfoil),
        ],
    )
    tail = asb.Wing(
        name="Tail",
        symmetric=True,
        xsecs=[
            asb.WingXSec([5.2, 0, 0.1], 0.7, -2, tail_foil),
            asb.WingXSec([5.4, 1.4, 0.1], 0.4, -2, tail_foil),
        ],
    )
    fin = asb.Wing(
        name="Fin",
        xsecs=[
            asb.WingXSec([5.2, 0, 0.1], 0.8, 0, tail_foil),
            asb.WingXSec([5.6, 0, 1.3], 0.4, 0, tail_foil),
        ],
    )
    body = asb.Fuselage(
        name="Fuselage",
        xsecs=[
            asb.FuselageXSec([x, 0, 0], width=width * r, height=r, shape=2.5)
            for x, r in [(0, 0), (0.5, 0.8), (2.5, 1), (6, 0.2)]
        ],
    )
    canopy = asb.Fuselage(
        name="Canopy",
        xsecs=[
            asb.FuselageXSec([x, 0, 0.45], width=r * 0.6, height=r * 0.5)
            for x, r in [(1, 0), (1.8, 1), (2.8, 0)]
        ],
    )
    return asb.Airplane(wings=[wing, tail, fin], fuselages=[body, canopy])


def area_and_volume(points, faces):
    a, b, c = (points[faces[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    return np.sum(np.sum(normals**2, axis=1) ** 0.5) / 2, np.sum(a * normals) / 6


def assert_closed_and_free_of_cuts(surface):
    """Each edge belongs to two triangles, once in each direction, and no edge goes through a triangle."""
    points, faces = np.get_value(surface.points), surface.faces
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    codes = edges[:, 0] * len(points) + edges[:, 1]
    assert len(onp.unique(codes)) == len(codes)
    assert onp.isin(edges[:, 1] * len(points) + edges[:, 0], codes).all()
    # Pairs of triangles that are close, and edges of one that go through the other
    corners = points[faces]
    centers = corners.mean(axis=1)
    radii = onp.linalg.norm(corners - centers[:, None], axis=2).max(axis=1)
    levels = onp.ceil(onp.log2(radii + 1e-12))
    pairs = []
    for level in onp.unique(
        levels
    ):  # All triangles, against those of about the same size
        some = onp.flatnonzero(levels == level)
        near = cKDTree(centers[some]).query_ball_point(centers, radii + 2**level)
        pairs.append(
            onp.stack(
                [
                    onp.repeat(onp.arange(len(faces)), [len(n) for n in near]),
                    some[onp.concatenate(near).astype(int)],
                ],
                axis=1,
            )
        )
    i, j = onp.concatenate(pairs).T
    low, high = corners.min(axis=1), corners.max(axis=1)
    overlap = (i != j) & onp.all((low[i] <= high[j]) & (low[j] <= high[i]), axis=1)
    i, j = i[overlap], j[overlap]
    a, b, c = (corners[j, k] for k in range(3))
    normals = onp.cross(b - a, c - a)
    for k in range(3):
        u, v = faces[i, k], faces[i, (k + 1) % 3]
        hu, hv = (onp.sum((points[w] - a) * normals, axis=1) for w in (u, v))
        apart = (hu * hv < 0) & ~(
            (faces[j] == u[:, None]) | (faces[j] == v[:, None])
        ).any(axis=1)
        hit = (
            points[u]
            + (points[v] - points[u]) * (hu / onp.where(apart, hu - hv, 1))[:, None]
        )
        inside = [
            onp.sum(onp.cross(q - p, hit - p) * normals, axis=1)
            > 1e-9 * onp.sum(normals**2, axis=1)
            for p, q in ((a, b), (b, c), (c, a))
        ]
        assert not (apart & onp.all(inside, axis=0)).any()


def test_airplane():
    airplane = make_airplane()
    surface = airplane.closed_surface(triangles=5000)
    assert 4000 < len(surface.faces) < 6000
    assert_closed_and_free_of_cuts(surface)
    assert surface.part_names == ["Wing", "Tail", "Fin", "Fuselage", "Canopy"]
    assert set(surface.parts) == {0, 1, 2, 3, 4}
    # Less than the sum of the parts, which overlap
    area, volume = area_and_volume(surface.points, surface.faces)
    assert 0.8 * airplane.wings[0].volume() + airplane.fuselages[0].volume() < volume
    assert volume < sum(part.volume() for part in airplane.wings + airplane.fuselages)
    assert area < sum(w.area("wetted") for w in airplane.wings) + sum(
        f.area_wetted() for f in airplane.fuselages
    )


def test_exact_shapes():
    """A rectangular wing of a symmetric airfoil, and a cylinder with flat ends."""
    for trailing_edge in (0, 0.02):  # Sharp and blunt
        airfoil = asb.Airfoil("naca0012").set_TE_thickness(trailing_edge)
        wing = asb.Wing(xsecs=[asb.WingXSec([0, y, 0], 2, 0, airfoil) for y in (0, 3)])
        surface = asb.Airplane(wings=[wing]).closed_surface(triangles=5000)
        area, volume = area_and_volume(surface.points, surface.faces)
        assert volume == pytest.approx(airfoil.area() * 2**2 * 3, rel=3e-3)
        assert area == pytest.approx(
            airfoil.perimeter() * 2 * 3 + 2 * airfoil.area() * 2**2, rel=3e-3
        )
    cylinder = asb.Fuselage(
        xsecs=[asb.FuselageXSec([x, 0, 0], width=2, height=2) for x in (0, 4)]
    )
    surface = asb.Airplane(fuselages=[cylinder]).closed_surface(triangles=5000)
    area, volume = area_and_volume(surface.points, surface.faces)
    assert volume == pytest.approx(np.pi * 4, rel=2e-3)
    assert area == pytest.approx(2 * np.pi * 4 + 2 * np.pi, rel=2e-3)


def test_derivatives():
    """By the span and the width of the fuselage, against joining the same skins again after a small change."""
    torch = pytest.importorskip("torch")
    surface = ClosedSurface(make_airplane(), size=0.3)
    dimensions = torch.tensor([9.0, 0.8], dtype=torch.float64, requires_grad=True)
    points = surface.points_of(make_airplane(*dimensions))
    assert isinstance(points, torch.Tensor)
    gradients = onp.array(
        [
            torch.autograd.grad(q, dimensions, retain_graph=True)[0].numpy()
            for q in area_and_volume(points, surface.faces)
        ]
    )
    h, differences = 1e-5, []
    for step in (onp.array([h, 0]), onp.array([0, h])):
        joined = [copy.copy(surface) for sign in (1, -1)]
        for s, sign in zip(joined, (1, -1)):
            s._join(make_airplane(*(onp.array([9.0, 0.8]) + sign * step)))
        values = [onp.array(area_and_volume(s.points, s.faces)) for s in joined]
        differences.append((values[0] - values[1]) / (2 * h))
    # Exact, but for a few points where three parts meet, which move with a triangle of one of them
    assert gradients == pytest.approx(onp.array(differences).T, rel=1e-3)

    # The same with JAX, and with the unknowns of an optimization
    jax = pytest.importorskip("jax")
    with jax.enable_x64(True):
        volume = jax.grad(
            lambda d: area_and_volume(
                surface.points_of(make_airplane(d[0], d[1])), surface.faces
            )[1]
        )
        assert onp.asarray(volume(jax.numpy.array([9.0, 0.8]))) == pytest.approx(
            gradients[1], rel=1e-9
        )
    opti = asb.Opti()
    span = opti.variable(init_guess=9.0, lower_bound=8.5, upper_bound=9.5)
    _, volume = area_and_volume(surface.points_of(make_airplane(span)), surface.faces)
    opti.maximize(volume)
    solution = opti.solve(verbose=False)
    assert solution(span) == pytest.approx(9.5)
    expected = area_and_volume(surface.points_of(make_airplane(9.5)), surface.faces)[1]
    assert solution(volume) == pytest.approx(expected, rel=1e-6)


def test_random_airplanes():
    random = onp.random.default_rng(0)
    airfoils = [
        asb.Airfoil(name) for name in ("naca2412", "naca0012", "e216", "naca4418")
    ]
    for _ in range(20):

        def wing(x, z, span, chord, symmetric, vertical=False, y=0.0):
            spans = onp.sort(random.uniform(0.1, 0.9, 1))
            stations = onp.concatenate([[0], spans, [1]]) * span
            chords = chord * random.uniform(0.4, 1.1, 3)
            return asb.Wing(
                symmetric=symmetric,
                xsecs=[
                    asb.WingXSec(
                        [
                            x + s * random.uniform(-0.2, 0.5),
                            y if vertical else y + s,
                            z + (s if vertical else s * 0.1),
                        ],
                        c,
                        random.uniform(-5, 5),
                        airfoils[random.integers(4)],
                    )
                    for s, c in zip(stations, chords)
                ],
            )

        length, diameter = random.uniform(4, 10), random.uniform(0.3, 1.2)
        stations = (
            onp.concatenate([[0], onp.sort(random.uniform(0.1, 0.8, 3)), [1]]) * length
        )
        widths = (
            onp.concatenate(
                [
                    [random.choice([0, 0.3])],
                    random.uniform(0.6, 1, 3),
                    [random.choice([0, 0.3])],
                ]
            )
            * diameter
        )
        body = asb.Fuselage(
            xsecs=[
                asb.FuselageXSec(
                    [x, 0, random.uniform(-0.1, 0.1) * diameter],
                    width=w,
                    height=w * random.uniform(0.7, 1.4),
                    shape=random.uniform(2, 6),
                )
                for x, w in zip(stations, widths)
            ]
        )
        airplane = asb.Airplane(
            fuselages=[body],
            wings=[
                wing(
                    0.3 * length,
                    random.uniform(-0.3, 0.3) * diameter,
                    random.uniform(3, 8),
                    random.uniform(0.6, 1.6),
                    True,
                    y=random.choice([0, 0.3 * diameter]),
                ),
                wing(0.8 * length, 0.2 * diameter, 1.5, 0.6, True),
                wing(
                    0.8 * length,
                    0,
                    1.3,
                    0.7,
                    bool(random.integers(2)),
                    vertical=True,
                    y=random.choice([0, 0.8]),
                ),
            ],
        )
        assert_closed_and_free_of_cuts(airplane.closed_surface(triangles=1500))


def test_airplane_from_XFLR5():
    """Its wing and tail have a tiny gap at the root, so that their halves overlap."""
    folder = Path(__file__).parent / "sample_airplanes"
    airplane = asb.Airplane.from_XFLR5(folder / "glider.xml")
    assert_closed_and_free_of_cuts(airplane.closed_surface(triangles=3000))


def test_parts_that_do_not_touch():
    airplane = make_airplane()
    airplane.fuselages[1] = airplane.fuselages[1].translate([0, 0, 3])
    surface = airplane.closed_surface(triangles=5000)
    assert_closed_and_free_of_cuts(surface)
    volume = area_and_volume(surface.points, surface.faces)[1]
    canopy = surface.faces[surface.parts == 4]
    assert area_and_volume(surface.points, canopy)[1] == pytest.approx(
        airplane.fuselages[1].volume(), rel=0.1
    )
    assert volume > area_and_volume(surface.points, canopy)[1]


def test_flat_plate():
    plate = asb.Airfoil(coordinates=[[1, 0], [0, 0], [1, 0]])
    wing = asb.Wing(
        xsecs=[asb.WingXSec([0, y, 0], 1, 0, asb.Airfoil("naca0012")) for y in (0, 1)]
    )
    wing.xsecs[0].airfoil = wing.xsecs[1].airfoil = plate
    with pytest.raises(ValueError, match="no volume"):
        asb.Airplane(wings=[wing]).closed_surface(triangles=1000)


def test_files(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    pyvista = pytest.importorskip("pyvista")
    surface = make_airplane().closed_surface(triangles=3000)
    for extension in ("stl", "obj", "ply", "glb", "vtp"):
        surface.export(tmp_path / f"airplane.{extension}")
    mesh = trimesh.load(tmp_path / "airplane.stl")
    assert mesh.is_watertight and len(mesh.faces) == len(surface.faces)
    assert mesh.volume == pytest.approx(
        area_and_volume(surface.points, surface.faces)[1], rel=1e-5
    )
    mesh = pyvista.read(tmp_path / "airplane.vtp")
    assert (
        mesh.n_cells == len(surface.faces)
        and (mesh.cell_data["part"] == surface.parts).all()
    )
