import copy
import warnings
from pathlib import Path

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision

pytest.importorskip("manifold3d")
from scipy.spatial import KDTree

from aerosandbox.geometry.closed_surface import ClosedSurface, _get_normals


def make_airplane(span=9.0, width=0.8, airfoil=None):
    """A light airplane with a wing, a tail, a fin, a fuselage and a canopy."""
    airfoil = airfoil or asb.Airfoil("naca2412")
    tail_foil = asb.Airfoil("naca0010")
    wing = asb.Wing(
        name="Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec([1.5, 0, 0], 1.4, twist_deg=2, airfoil=airfoil),
            asb.WingXSec([1.7, span / 2, 0.3], 0.8, twist_deg=0, airfoil=airfoil),
        ],
    )
    tail = asb.Wing(
        name="Tail",
        symmetric=True,
        xsecs=[
            asb.WingXSec([5.2, 0, 0.1], 0.7, twist_deg=-2, airfoil=tail_foil),
            asb.WingXSec([5.4, 1.4, 0.1], 0.4, twist_deg=-2, airfoil=tail_foil),
        ],
    )
    fin = asb.Wing(
        name="Fin",
        xsecs=[
            asb.WingXSec([5.2, 0, 0.1], 0.8, twist_deg=0, airfoil=tail_foil),
            asb.WingXSec([5.6, 0, 1.3], 0.4, twist_deg=0, airfoil=tail_foil),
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


def with_points_of(surface, airplane):
    """The surface, with the points of another airplane: see `ClosedSurface.points_of()`."""
    surface = copy.copy(surface)
    surface.points = surface.points_of(airplane)
    return surface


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
        near = KDTree(centers[some]).query_ball_point(centers, radii + 2**level)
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
    area, volume = surface.area(), surface.volume()
    assert 0.8 * airplane.wings[0].volume() + airplane.fuselages[0].volume() < volume
    assert volume < sum(part.volume() for part in airplane.wings + airplane.fuselages)
    assert area < sum(w.area("wetted") for w in airplane.wings) + sum(
        f.area_wetted() for f in airplane.fuselages
    )


def test_exact_shapes():
    """A rectangular wing of a symmetric airfoil, and a cylinder with flat ends."""
    for trailing_edge in (0, 0.02):  # Sharp and blunt
        airfoil = asb.Airfoil("naca0012").set_TE_thickness(trailing_edge)
        wing = asb.Wing(
            xsecs=[
                asb.WingXSec([0, y, 0], 2, twist_deg=0, airfoil=airfoil) for y in (0, 3)
            ]
        )
        surface = asb.Airplane(wings=[wing]).closed_surface(triangles=5000)
        area, volume = surface.area(), surface.volume()
        assert volume == pytest.approx(airfoil.area() * 2**2 * 3, rel=3e-3)
        assert area == pytest.approx(
            airfoil.perimeter() * 2 * 3 + 2 * airfoil.area() * 2**2, rel=3e-3
        )
    cylinder = asb.Fuselage(
        xsecs=[asb.FuselageXSec([x, 0, 0], width=2, height=2) for x in (0, 4)]
    )
    surface = asb.Airplane(fuselages=[cylinder]).closed_surface(triangles=5000)
    area, volume = surface.area(), surface.volume()
    assert volume == pytest.approx(np.pi * 4, rel=2e-3)
    assert area == pytest.approx(2 * np.pi * 4 + 2 * np.pi, rel=2e-3)
    ### The pieces of a body between two shapes blend them (see `FuselageXSec._blend`): the same surface as the whole.
    ### (Superellipses through their corners, as before, had 4.8e-3 less volume.)
    body = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[0, 0, 0], radius=0),
            asb.FuselageXSec(xyz_c=[0.5, 0, 0], width=0.8, height=0.5, shape=1.5),
            asb.FuselageXSec(xyz_c=[2, 0, 0.1], width=1.2, height=0.9, shape=8),
            asb.FuselageXSec(xyz_c=[3, 0, 0.2], radius=0),
        ]
    )
    volumes = [asb.Airplane(fuselages=[f]).closed_surface(triangles=20000).volume() for f in (body, body.subdivide_sections(4))]
    assert volumes == pytest.approx([body.volume()] * 2, rel=6e-4)
    assert volumes[1] == pytest.approx(volumes[0], rel=1e-4)


def test_derivatives():
    """By the span and the width of the fuselage, against joining the same skins again after a small change."""
    torch = pytest.importorskip("torch")
    dimensions = torch.tensor([9.0, 0.8], dtype=torch.float64, requires_grad=True)
    surface = ClosedSurface(make_airplane(*dimensions), size=0.4)
    assert isinstance(surface.points, torch.Tensor)
    gradients = onp.array(
        [
            torch.autograd.grad(q, dimensions, retain_graph=True)[0].numpy()
            for q in (surface.area(), surface.volume())
        ]
    )
    h, differences = 1e-5, []
    for step in (onp.array([h, 0]), onp.array([0, h])):
        joined = [copy.copy(surface) for sign in (1, -1)]
        for s, sign in zip(joined, (1, -1)):
            s._join(make_airplane(*(onp.array([9.0, 0.8]) + sign * step)))
        values = [onp.array([s.area(), s.volume()]) for s in joined]
        differences.append((values[0] - values[1]) / (2 * h))
    # Exact, but for a few points where three parts meet, which move with a triangle of one of them
    assert gradients == pytest.approx(onp.array(differences).T, rel=1e-3)

    # The same with JAX, and with the unknowns of an optimization
    jax = pytest.importorskip("jax")
    with jax_in_double_precision():
        volume = jax.jit(  # Faster than one operation at a time
            jax.grad(lambda d: with_points_of(surface, make_airplane(*d)).volume())
        )
        assert onp.asarray(volume(jax.numpy.array([9.0, 0.8]))) == pytest.approx(
            gradients[1], rel=1e-9
        )

    # By the thickness of the wing's airfoil: the repaneled airfoils kept for numbers (`_cached()`) leave unknowns alone
    naca = onp.asarray(asb.Airfoil("naca2412").coordinates)

    def thickened(factor):
        airfoil = asb.Airfoil(coordinates=np.stack([naca[:, 0], np.multiply(naca[:, 1], factor)], axis=1))
        return with_points_of(surface, make_airplane(airfoil=airfoil)).volume()

    factor = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
    derivative = torch.autograd.grad(thickened(factor), factor)[0].item()
    volumes = [thickened(f) for f in (1.2 + h, 1.2 - h)]
    assert derivative == pytest.approx((volumes[0] - volumes[1]) / (2 * h), rel=1e-6)
    assert derivative > 0.01
    opti = asb.Opti()
    span = opti.variable(init_guess=9.0, lower=8.5, upper=9.5)
    surface = ClosedSurface(make_airplane(span), size=0.4)
    opti.maximize(surface.volume())
    solution = opti.solve(verbose=False)
    assert solution(span) == pytest.approx(9.5)
    expected = with_points_of(surface, make_airplane(9.5)).volume()
    assert solution(surface.volume()) == pytest.approx(expected, rel=1e-6)


def test_random_airplanes():
    random = onp.random.default_rng(0)
    airfoils = [
        asb.Airfoil(name) for name in ("naca2412", "naca0012", "e216", "naca4418")
    ]
    for _ in range(5):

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
                        twist_deg=random.uniform(-5, 5),
                        airfoil=airfoils[random.integers(4)],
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
        assert_closed_and_free_of_cuts(airplane.closed_surface(triangles=1000))


def test_airplane_from_XFLR5():
    """Its wing and tail have a tiny gap at the root, so that their halves overlap."""
    folder = Path(__file__).parent / "sample_airplanes"
    airplane = asb.Airplane.from_XFLR5(folder / "glider.xml")
    assert_closed_and_free_of_cuts(airplane.closed_surface(triangles=3000))


def test_deflected_control_V_tail_and_box_wing():
    airplane = make_airplane()
    airplane.parts[0].xsecs[0].control_surfaces = [
        asb.ControlSurface(symmetric=False, deflection_deg=15, hinge_point=0.75)
    ]
    airfoil = asb.Airfoil("naca0010")
    airplane.parts[1] = asb.Wing(
        name="V-tail",
        symmetric=True,
        xsecs=[
            asb.WingXSec([5.2, 0, 0.1], 0.7, twist_deg=0, airfoil=airfoil),
            asb.WingXSec([5.5, 1.2, 0.9], 0.4, twist_deg=0, airfoil=airfoil),
        ],
    )
    airplane.parts += [
        asb.Wing(
            name="Upper wing",
            symmetric=True,
            xsecs=[
                asb.WingXSec([1.8, y, 1.4], 0.8, twist_deg=0, airfoil=airfoil)
                for y in (0, 4.5)
            ],
        ),
        asb.Wing(
            name="Tip plate",
            symmetric=True,
            xsecs=[
                asb.WingXSec([1.75, 4.35, z], 0.7, twist_deg=0, airfoil=airfoil)
                for z in (0.1, 1.5)
            ],
        ),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # All in one piece
        assert_closed_and_free_of_cuts(airplane.closed_surface(triangles=3000))


def test_warnings_and_errors():
    airplane = make_airplane()
    airplane.fuselages = [
        airplane.fuselages[0],
        airplane.fuselages[1].translate([0, 0, 3]),
        *airplane.fuselages[2:],
    ]
    plate = asb.Airfoil(coordinates=[[1, 0], [0, 0], [1, 0]])
    flat = asb.Wing(
        name="Plate",
        xsecs=[asb.WingXSec([0, y, 2], 1, twist_deg=0, airfoil=plate) for y in (0, 1)],
    )
    airplane.parts.append(flat)
    with pytest.warns(UserWarning) as records:
        surface = airplane.closed_surface(triangles=2000)
    messages = " ".join(str(record.message) for record in records)
    assert "no volume" in messages and "Plate" in messages
    assert (
        "not in the largest one: Canopy" in messages
    )  # Only the parts of loose pieces
    assert_closed_and_free_of_cuts(surface)
    # Halves of a wing 2 µm apart are one piece; 0.2 m apart, two. Twin fins stay two.
    airfoil = asb.Airfoil("naca0012")
    for gap, pieces in ((2e-6, 1), (0.2, 2)):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec([0, y, 0], 1, twist_deg=0, airfoil=airfoil)
                for y in (gap / 2, 3)
            ],
        )
        fins = asb.Wing(
            symmetric=True,
            xsecs=[
                asb.WingXSec([0.5, 0.15, z], 0.5, twist_deg=0, airfoil=airfoil)
                for z in (0, 0.8)
            ],
        )
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            surface = asb.Airplane(wings=[wing, fins]).closed_surface(triangles=1000)
        assert_closed_and_free_of_cuts(surface)
        assert [str(r.message)[:24] for r in records] == ["The surface has 2 pieces"][
            : pieces - 1
        ]
        fin_points = np.get_value(surface.points)[surface.faces[surface.parts == 1]]
        assert fin_points[..., 1].min() < -0.1 and fin_points[..., 1].max() > 0.1
    with pytest.raises(ValueError, match="no wings or fuselages"):
        asb.Airplane().closed_surface()
    with pytest.raises(ValueError, match="with a volume"), pytest.warns(UserWarning):
        asb.Airplane(wings=[flat]).closed_surface(triangles=1000)


def test_files(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    pyvista = pytest.importorskip("pyvista")
    surface = make_airplane().closed_surface(triangles=3000)
    for extension in ("stl", "obj", "ply", "glb", "vtp"):
        surface.export(tmp_path / f"airplane.{extension}")
    mesh = trimesh.load_mesh(tmp_path / "airplane.stl")
    assert mesh.is_watertight and len(mesh.faces) == len(surface.faces)
    assert mesh.volume == pytest.approx(surface.volume(), rel=1e-5)
    mesh = pyvista.read(tmp_path / "airplane.vtp")
    assert (
        mesh.n_cells == len(surface.faces)
        and (mesh.cell_data["part"] == surface.parts).all()
    )


def surface_of(points, faces, ends=None):
    """A closed surface of any triangles, without an airplane; `ends` marks those left out as open ends."""
    surface = object.__new__(ClosedSurface)
    surface.points, surface.faces, surface._symmetric = points, faces, False
    surface._ends = onp.zeros(len(faces), dtype=int) if ends is None else ends
    return surface


def body_of_revolution(x, radii, m=32):
    """
    A surface of rings of m points at the stations x, with a point at the nose and an open base: without the jumps in
    the number of points per ring that `Fuselage._closed_skin()` makes, which add drag at Mach 1.
    """
    t = 2 * onp.pi * onp.arange(m) / m
    y, z = onp.outer(radii[1:], onp.cos(t)), onp.outer(radii[1:], onp.sin(t))
    rings = onp.stack([onp.repeat(x[1:], m), y.ravel(), z.ravel()], axis=1)
    points = onp.concatenate([[[x[0], 0, 0]], rings, [[x[-1], 0, 0]]])
    j = 1 + onp.arange(m)
    k = onp.roll(j, -1)  # The next point of a ring
    faces = [onp.stack([0 * j, k, j], axis=1)]  # The nose
    for i in range(len(x) - 2):
        a, b = i * m, (i + 1) * m
        faces += [onp.stack([a + j, a + k, b + j], axis=1), onp.stack([a + k, b + k, b + j], axis=1)]
    last = (len(x) - 2) * m
    faces.append(onp.stack([0 * j + len(points) - 1, last + j, last + k], axis=1))  # The base
    faces = onp.concatenate(faces)
    return surface_of(points, faces, ends=(onp.arange(len(faces)) >= len(faces) - m).astype(int))


def test_wave_drag_series_on_triangles():
    """
    The coefficients of the area distributions against a quadrature on each triangle, and the identities that they
    must meet: A_1 = 0 for a closed surface, pi L^2 A_2 / 16 = volume, the same after a translation, and a mirror image.
    """
    from scipy.spatial import ConvexHull
    from numpy.polynomial import chebyshev

    random = onp.random.default_rng(0)
    points = random.normal(size=(30, 3))
    points[:4, 0] = points[0, 0]  # Corners of the same X at Mach 1
    faces = ConvexHull(points).simplices
    a, b, c = (points[faces[:, i]] for i in range(3))
    outward = onp.sum(onp.cross(b - a, c - a) * (a - points.mean(axis=0)), axis=1) > 0
    faces = onp.where(outward[:, None], faces, faces[:, ::-1])
    normals = onp.cross(*(points[faces[:, i]] - points[faces[:, 0]] for i in (1, 2)))
    surface = surface_of(points, faces)
    # Gauss-Legendre on the square, mapped to the triangle, exact for these polynomials
    nodes, weights = onp.polynomial.legendre.leggauss(30)
    u, v = onp.meshgrid((nodes + 1) / 2, (nodes + 1) / 2, indexing="ij")
    weights = onp.outer(weights, weights) / 4 * (1 - u)
    angles, n_terms = onp.array([0.0, 37.0, 90.0, 200.0]), 40
    for mach in (1.0, 1.5):
        A, start, length = surface.area_series(mach, roll_angles_deg=angles, n_terms=n_terms)
        beta = onp.sqrt(mach**2 - 1)
        for j, theta in enumerate(onp.radians(angles)):
            X = points @ [1, -beta * onp.cos(theta), -beta * onp.sin(theta)]
            assert start[j] <= X.min() + 1e-12 and X.max() <= start[j] + length[j] + 1e-12
            tau = 1 - 2 * (X[faces] - start[j]) / length[j]
            tau = (
                tau[:, 0, None, None]
                + (tau[:, 1] - tau[:, 0])[:, None, None] * u
                + (tau[:, 2] - tau[:, 0])[:, None, None] * (1 - u) * v
            )
            for n in range(1, n_terms + 1):
                U = chebyshev.chebval(tau, chebyshev.chebder([0] * n + [1])) / n
                means = 2 * onp.sum(weights * U, axis=(1, 2))
                expected = -2 / (onp.pi * length[j]) * onp.sum(normals[:, 0] * means)
                assert A[j, n - 1] == pytest.approx(expected, abs=1e-12)
        assert A[:, 0] == pytest.approx(0, abs=1e-14)
        volume = onp.pi * length**2 * A[:, 1] / 16
        assert volume == pytest.approx(surface.volume(), rel=1e-12)
        moved = surface_of(points + [1.3, -2, 0.7], faces)
        assert moved.area_series(mach, roll_angles_deg=angles, n_terms=n_terms)[0] == pytest.approx(A, abs=1e-12)
        mirrored = surface_of(points * [1, -1, 1], faces[:, ::-1])
        mirrored_A = mirrored.area_series(mach, roll_angles_deg=180 - angles, n_terms=n_terms)[0]
        assert mirrored_A == pytest.approx(A, abs=1e-12)


def test_wave_drag_series_compiles_its_loop_once():
    """
    JAX traces one step of the Chebyshev recurrence of `area_series()`, so the gradient's program grows little with the
    number of terms (4.5 times from 8 to 64 when it was unrolled, then compiling 3 times slower at the defaults).
    """
    jax = pytest.importorskip("jax")
    from scipy.spatial import ConvexHull

    points = onp.random.default_rng(0).normal(size=(30, 3))
    faces = ConvexHull(points).simplices

    def size(n_terms):
        def f(p):
            return jax.numpy.sum(surface_of(p, faces).area_series(1.5, roll_angles_deg=[0, 45], n_terms=n_terms)[0] ** 2)

        return len(str(jax.make_jaxpr(jax.grad(f))(points)).splitlines())

    with jax_in_double_precision():
        assert size(64) < 3 * size(8)


def test_wave_drag_against_slices():
    """
    The coefficients against those of the areas of many cuts of the same triangles, by trimesh. The fuselage's base is
    open: the cuts are of the surface continued there by a prism along x, far beyond the interval (Harris's cylinder).
    """
    pytest.importorskip("trimesh")
    pytest.importorskip("networkx")  # trimesh's `section_multiplane()` needs it
    import trimesh
    from numpy.polynomial import chebyshev

    surface = make_airplane().closed_surface(triangles=3000)
    assert set(surface._ends) == {0, 1}  # The fuselage's flat base, and no open nose
    mach, angles, n_terms = 1.6, onp.array([-30.0, 60.0]), 12
    A, start, length = surface.area_series(mach, roll_angles_deg=angles, n_terms=n_terms)
    beta = onp.sqrt(mach**2 - 1)
    # The prism: from the rim of the base, the edges that no other triangle of the base has
    base = surface.faces[surface._ends == 1]
    edges = onp.concatenate([base[:, [0, 1]], base[:, [1, 2]], base[:, [2, 0]]])
    codes = edges @ [len(surface.points), 1]
    u, v = edges[~onp.isin(edges[:, ::-1] @ [len(surface.points), 1], codes)].T
    far = len(surface.points) + onp.arange(len(surface.points))  # The same points, far aft
    points = onp.concatenate([surface.points, surface.points + [10 * length.max(), 0, 0]])
    faces = onp.concatenate(
        [
            surface.faces[surface._ends == 0],
            onp.stack([u, v, far[v]], axis=1),
            onp.stack([u, far[v], far[u]], axis=1),
        ]
    )
    for j, theta in enumerate(onp.radians(angles)):
        X_of = points @ [1, -beta * onp.cos(theta), -beta * onp.sin(theta)]
        mesh = trimesh.Trimesh(  # In (X, y, z), so that the cuts are along x
            onp.stack([X_of, points[:, 1], points[:, 2]], axis=1), faces, process=False
        )
        X = onp.linspace(start[j], start[j] + length[j], 1001)
        cuts = mesh.section_multiplane([0, 0, 0], [1, 0, 0], X[1:])
        S = [0 if c is None else sum(p.area for p in c.polygons_closed) for c in cuts]
        S = onp.array([0, *S])
        tau = 1 - 2 * (X - start[j]) / length[j]
        for n in range(1, n_terms + 1):  # By parts, U_{n-1}' = T_n'' / n and U_{n-1}(-1) = (-1)^(n-1) n
            T = chebyshev.chebval(tau, chebyshev.chebder([0] * n + [1], 2))
            expected = 8 / (onp.pi * length[j] ** 2 * n) * onp.trapezoid(S * T, X)
            expected += 4 / (onp.pi * length[j]) * S[-1] * (-1) ** (n - 1) * n
            assert A[j, n - 1] == pytest.approx(expected, abs=2e-4 * onp.abs(A[j]).max())


def sears_haack_airplane(radius=0.5, length=10.0):
    xi = 0.5 - 0.5 * onp.cos(onp.linspace(0, onp.pi, 41))
    body = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([length * x, 0, 0], radius=radius * (4 * x * (1 - x)) ** 0.75)
            for x in xi
        ]
    )
    return asb.Airplane(fuselages=[body])


def test_wave_drag_sears_haack():
    """
    A Sears-Haack body has the drag of its formula, at Mach 1; and at Mach 2, in all roll angles. The mesh has a bit
    less volume, and its kinks add a bit of drag at Mach 1.
    """
    from aerosandbox.library.aerodynamics.transonic import (
        sears_haack_drag,
        wave_drag_area_from_series,
    )

    surface = sears_haack_airplane().closed_surface(triangles=8000)
    assert surface._symmetric
    expected = sears_haack_drag(0.5, 10.0)
    assert surface.wave_drag_area(1.0, n_roll_angles=1) == pytest.approx(expected, rel=1e-2)
    A = surface.area_series(2.0, roll_angles_deg=onp.linspace(0, 360, 12, endpoint=False), n_terms=64)[0]
    drags = wave_drag_area_from_series(A)
    assert drags == pytest.approx(expected, rel=1e-2)
    assert onp.ptp(drags) < 3e-3 * expected  # Different only by the mesh
    assert surface.wave_drag_area(2.0, n_roll_angles=3) == pytest.approx(drags[0], rel=3e-3)
    with pytest.raises(ValueError, match="Mach"):
        surface.wave_drag_area(0.9)


def test_wave_drag_derivatives():
    """By the span and the width of the fuselage, with PyTorch, JAX, and in an optimization, as in `test_derivatives`."""
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    dimensions = torch.tensor([9.0, 0.8], dtype=torch.float64, requires_grad=True)
    surface = ClosedSurface(make_airplane(*dimensions), size=0.4)
    kwargs = {"n_roll_angles": 8, "n_terms": 32}
    drag = surface.wave_drag_area(1.5, **kwargs)
    gradient = torch.autograd.grad(drag, dimensions)[0].numpy()
    h, differences = 1e-5, []
    for step in (onp.array([h, 0]), onp.array([0, h])):
        joined = [copy.copy(surface) for sign in (1, -1)]
        for s, sign in zip(joined, (1, -1)):
            s._join(make_airplane(*(onp.array([9.0, 0.8]) + sign * step)))
        values = [s.wave_drag_area(1.5, **kwargs) for s in joined]
        differences.append((values[0] - values[1]) / (2 * h))
    assert gradient == pytest.approx(differences, rel=1e-4)
    with jax_in_double_precision():
        function = jax.jit(
            jax.grad(
                lambda d: with_points_of(surface, make_airplane(*d)).wave_drag_area(
                    1.5, **kwargs
                )
            )
        )
        assert onp.asarray(function(jax.numpy.array([9.0, 0.8]))) == pytest.approx(
            gradient, rel=1e-9
        )

    # In an optimization: the drag plus (span - 9)^2 is least where the derivative of the drag is 2 (9 - span)
    opti = asb.Opti()
    span = opti.variable(init_guess=9.0, lower=8, upper=10)
    surface = ClosedSurface(make_airplane(span), size=0.4)
    opti.minimize(surface.wave_drag_area(1.5, **kwargs) + (span - 9) ** 2)
    best = opti.solve(verbose=False, max_runtime=120)(span)
    span = torch.tensor(best, dtype=torch.float64, requires_grad=True)
    drag = with_points_of(surface, make_airplane(span)).wave_drag_area(1.5, **kwargs)
    derivative = torch.autograd.grad(drag, span)[0].item()
    assert derivative == pytest.approx(2 * (9 - best), rel=1e-6)
    assert derivative == pytest.approx(gradient[0], rel=0.1)


def test_wave_drag_minimum_body():
    """At a given length and volume, the body of least wave drag is the Sears-Haack body."""
    from aerosandbox.library.aerodynamics.transonic import sears_haack_drag_from_volume

    length, volume = 10.0, 4.0
    xi = 0.5 - 0.5 * onp.cos(onp.linspace(0, onp.pi, 11))
    sears_haack = (16 * volume / (3 * onp.pi**2 * length)) ** 0.5 * (
        4 * xi * (1 - xi)
    ) ** 0.75

    def make_body(radii):
        radii = [0, *(radii[i] for i in range(9)), 0]
        xsecs = [asb.FuselageXSec([length * x, 0, 0], radius=r) for x, r in zip(xi, radii)]
        return asb.Airplane(fuselages=[asb.Fuselage(xsecs=xsecs)])

    radii = 0.9 * sears_haack[1:-1]
    for _ in range(2):  # New triangles for the solution, as the guide says
        opti = asb.Opti()
        unknowns = opti.variable(init_guess=radii, lower=0)
        surface = make_body(unknowns).closed_surface(triangles=2000)
        drag = surface.wave_drag_area(1.2, n_roll_angles=1, n_terms=32)
        opti.subject_to(surface.volume() == volume)
        opti.minimize(drag / 0.1)
        solution = opti.solve(verbose=False, max_runtime=120)
        radii = solution(unknowns)
    # A bit more drag, and radii a bit larger to hold the volume: the body has only 11 cross-sections, of 32 sides
    assert radii == pytest.approx(sears_haack[1:-1], rel=0.03)
    expected = sears_haack_drag_from_volume(volume, length)
    assert expected < solution(drag) < 1.2 * expected


def test_wave_drag_rectangular_wing():
    """
    The difference between rectangular wings of two spans, with the tips apart, is the drag of the airfoil in linear
    theory: c_d = (16 / 3) (t / c)^2 / beta for a biconvex one. Converges slowly with the roll angles: there is a peak
    where the Mach planes contain the leading and trailing edges.
    """
    mach, thickness = 2.0, 0.05
    x = 0.5 - 0.5 * onp.cos(onp.linspace(0, onp.pi, 41))
    upper = onp.stack([x, 2 * thickness * x * (1 - x)], axis=1)
    airfoil = asb.Airfoil(coordinates=onp.concatenate([upper[::-1], upper[1:] * [1, -1]]))
    drags = {}
    for span in (4.0, 8.0):
        wing = asb.Wing(
            symmetric=True,
            xsecs=[asb.WingXSec([0, y, 0], 1, airfoil=airfoil) for y in (0, span / 2)],
        )
        surface = asb.Airplane(wings=[wing]).closed_surface(triangles=3000)
        for n in (64, 128):
            drags[span, n] = surface.wave_drag_area(mach, n_roll_angles=n, n_terms=32)
    expected = 16 / 3 * thickness**2 / onp.sqrt(mach**2 - 1) * (8.0 - 4.0)
    differences = [drags[8.0, n] - drags[4.0, n] for n in (64, 128)]
    assert 0.6 * expected < differences[0] < differences[1] < expected
    extrapolated = 2 * differences[1] - differences[0]  # The error is about proportional to 1 / n_roll_angles
    assert extrapolated == pytest.approx(expected, rel=0.05)


def test_wave_drag_symmetry():
    """A symmetric airplane needs only half of the roll angles; one with a canopy off the middle, all of them."""
    surface = make_airplane().closed_surface(triangles=3000)
    assert surface._symmetric
    half = surface.wave_drag_area(1.4, n_roll_angles=8, n_terms=32)
    surface._symmetric = False  # The same angles, and their mirror images
    assert surface.wave_drag_area(1.4, n_roll_angles=8, n_terms=32) == pytest.approx(
        half, rel=1e-3
    )
    airplane = make_airplane()
    airplane.parts[4] = airplane.parts[4].translate([0, 0.1, 0])
    assert not airplane.closed_surface(triangles=3000)._symmetric
    # A fin that an optimization may twist
    airplane = make_airplane()
    twist = asb.Opti().variable(init_guess=0.0)
    airplane.parts[2].xsecs[0].twist_deg = twist
    assert not airplane.closed_surface(triangles=2000)._symmetric
    # And a canopy that it may move sideways
    airplane = make_airplane()
    airplane.parts[4].xsecs[1].xyz_c = np.array([1.8, asb.Opti().variable(init_guess=0.0), 0.45])
    assert not airplane.closed_surface(triangles=2000)._symmetric


def test_wave_drag_open_ends():
    """
    The flat ends of fuselages are open, as in Harris's program (NASA TM X-947): the series is that of the body
    continued by a cylinder of its end section, to infinity. So A_1 = 4 (S_base - S_nose) / (pi L), and a cylinder has
    no drag. A von Karman ogive has the drag of its formula; closed, its base is a sudden closure, with far more.
    """
    nacelle = asb.Fuselage(  # Open at both ends, as a nacelle that air flows through
        xsecs=[
            asb.FuselageXSec([x, 0, 0], radius=r) for x, r in [(0, 0.3), (1, 0.4), (2, 0.35)]
        ]
    )
    surface = asb.Airplane(fuselages=[nacelle]).closed_surface(triangles=3000)
    x = surface.points[surface.faces][:, :, 0]
    on_ends = onp.where(onp.all(x < 1e-12, axis=1), -1, 0) + onp.all(x > 2 - 1e-12, axis=1)
    assert onp.array_equal(surface._ends, on_ends) and set(on_ends) == {-1, 0, 1}
    normals = _get_normals(surface.points, surface.faces)[:, 0] / 2
    base, nose = onp.sum(normals[on_ends == 1]), -onp.sum(normals[on_ends == -1])
    assert base == pytest.approx(onp.pi * 0.35**2, rel=2e-2)
    for mach in (1.0, 1.5):
        A, _, length = surface.area_series(mach, roll_angles_deg=[0.0, 37.0, 90.0], n_terms=8)
        assert A[:, 0] == pytest.approx(4 * (base - nose) / (onp.pi * length), rel=1e-12)

    cylinder = asb.Fuselage(xsecs=[asb.FuselageXSec([x, 0, 0], radius=0.5) for x in (0, 4)])
    surface = asb.Airplane(fuselages=[cylinder]).closed_surface(triangles=3000)
    for mach in (1.0, 1.5, 3.0):
        assert surface.wave_drag_area(mach) < 1e-25

    length, base = 10.0, onp.pi * 0.25**2  # Of fineness ratio 20
    phi = onp.linspace(0, onp.pi, 41)
    radii = (base / onp.pi**2 * (phi - onp.sin(2 * phi) / 2)) ** 0.5
    xsecs = [asb.FuselageXSec([x, 0, 0], radius=r) for x, r in zip(length / 2 * (1 - onp.cos(phi)), radii)]
    surface = asb.Airplane(fuselages=[asb.Fuselage(xsecs=xsecs)]).closed_surface(triangles=4000)
    expected = 4 * base**2 / (onp.pi * length**2)
    assert surface.wave_drag_area(1.0, n_roll_angles=1, n_terms=32) == pytest.approx(expected, rel=2e-2)
    assert surface.wave_drag_area(2**0.5, n_roll_angles=1) == pytest.approx(expected, rel=3e-2)
    closed = copy.copy(surface)
    closed._ends = 0 * surface._ends
    assert closed.wave_drag_area(2**0.5, n_roll_angles=1) > 100 * expected


def test_wave_drag_open_base():
    """
    A Sears-Haack forebody, with its base open. Cut at its largest area, where dS/dx = 0, it has the drag of a
    quadrature of slender-body theory. Cut at 0.75 of its length, where dS/dx = J, the drag at Mach 1 grows with each
    doubling of n_terms by J^2 ln(2) / pi (A_n ~ J (-1)^n / n, with the base at the end of the interval), and above Mach
    1 it converges. The drag is the same on a longer interval.
    """
    length, radius = 10.0, 0.5
    S_max = onp.pi * radius**2

    def slope(x):  # dS/dx
        xi = x / length
        return S_max * 6 * (4 * xi * (1 - xi)) ** 0.5 * (1 - 2 * xi) / length

    # Cut at the largest area, against the sine series of dS/dx, from a midpoint rule
    end = length / 2
    phi = (onp.arange(20_000) + 0.5) * onp.pi / 20_000
    n = onp.arange(1, 501)
    A = 2 / len(phi) * onp.sin(onp.outer(n, phi)) @ slope(end / 2 * (1 - onp.cos(phi)))
    expected = onp.pi / 4 * onp.sum(n * A**2)
    xi = 0.5 - 0.5 * onp.cos(onp.linspace(0, onp.pi, 41))
    xsecs = [
        asb.FuselageXSec([end * x, 0, 0], radius=radius * (4 * x / 2 * (1 - x / 2)) ** 0.75)
        for x in xi
    ]
    surface = asb.Airplane(fuselages=[asb.Fuselage(xsecs=xsecs)]).closed_surface(triangles=4000)
    for mach in (1.0, 1.2, 2.0):
        assert surface.wave_drag_area(mach, n_roll_angles=1) == pytest.approx(expected, rel=2e-2)

    # Cut at 0.75 L, on rings without the kinks of the skin's
    end = 0.75 * length
    x = end / 2 * (1 - onp.cos(onp.linspace(0, onp.pi, 201)))
    m = 64
    surface = body_of_revolution(x, radius * (4 * x / length * (1 - x / length)) ** 0.75, m)
    J = slope(end) * m / (2 * onp.pi) * onp.sin(2 * onp.pi / m)  # Of the polygons
    drags = {
        (mach, n): surface.wave_drag_area(mach, n_roll_angles=1, n_terms=n)
        for mach in (1.0, 2.0)
        for n in (64, 128, 256)
    }
    for n in (64, 128):
        assert drags[1.0, 2 * n] - drags[1.0, n] == pytest.approx(J**2 * onp.log(2) / onp.pi, rel=5e-2)
        assert drags[2.0, 2 * n] - drags[2.0, n] < 0.15 * J**2 * onp.log(2) / onp.pi
    # A point that the triangles don't use, 0.5 L behind, makes the interval longer
    longer = surface_of(onp.concatenate([surface.points, [[1.5 * end, 0, 0]]]), surface.faces, surface._ends)
    assert longer.area_series(2.0, roll_angles_deg=[0.0], n_terms=8)[2] > 1.3 * surface.area_series(2.0, roll_angles_deg=[0.0], n_terms=8)[2]
    assert longer.wave_drag_area(2.0, n_roll_angles=1, n_terms=256) == pytest.approx(drags[2.0, 256], rel=1e-2)
