"""The shapes of parts: `Extrusion`, `Sweep`, and `BRep` (see `geometry/part_shapes.py`)."""

import numpy as onp
import pytest

import aerosandbox as asb

# An L-shaped plate with a square hole, in its own (u, v) plane [m]
OUTLINE = onp.array([[0, 0], [0.1, 0], [0.1, 0.02], [0.03, 0.02], [0.03, 0.06], [0, 0.06]])
HOLE = onp.array([[0.01, 0.01], [0.01, 0.02], [0.02, 0.02], [0.02, 0.01]])  # Clockwise, unlike the outline


def _by_hand(t):
    """The L plate as rectangles (+) and the hole (-): volume, centroid, and inertia per mass about the centroid."""
    rectangles = [((0, 0), (0.1, 0.02), 1), ((0, 0.02), (0.03, 0.06), 1), ((0.01, 0.01), (0.02, 0.02), -1)]
    V, first, second = 0.0, onp.zeros(3), onp.zeros((3, 3))
    for (u0, v0), (u1, v1), sign in rectangles:
        a, b = u1 - u0, v1 - v0
        v = sign * a * b * t
        c = onp.array([(u0 + u1) / 2, (v0 + v1) / 2, 0])
        V += v
        first += v * c
        second += v * (onp.outer(c, c) + onp.diag([a**2, b**2, t**2]) / 12)
    c = first / V
    covariance = second / V - onp.outer(c, c)
    return V, c, onp.trace(covariance) * onp.eye(3) - covariance


def test_extrusion_mass_properties_by_hand_and_by_its_prism():
    t = 1.6e-3
    shape = asb.Extrusion(OUTLINE, thickness=t, holes=[HOLE])
    V, c, inertia = _by_hand(t)
    assert shape.volume() == pytest.approx(V, rel=1e-12)
    assert onp.allclose(shape._centroid(), c, rtol=0, atol=1e-12 * 0.1)
    assert onp.allclose(shape._inertia_per_mass(), inertia, rtol=1e-12, atol=1e-12 * onp.max(inertia))
    # The mesh is closed and points out, with the same volume
    mesh = asb.Mesh(*shape.mesh())
    assert mesh.volume() == pytest.approx(V, rel=1e-12)
    assert onp.allclose(mesh._inertia_per_mass(), inertia, rtol=1e-9)
    # The signed distance: inside the plate, in the hole, outside
    d = shape.signed_distance(onp.array([[0.05, 0.01, 0], [0.015, 0.015, 0], [0.05, 0.05, 0]]))
    assert d[0] == pytest.approx(-t / 2) and d[1] == pytest.approx(0.005) and d[2] == pytest.approx(0.02)

    pytest.importorskip("cadquery")
    brep = asb.BRep(shape._solid())
    assert brep.volume() == pytest.approx(V, rel=1e-7)
    assert onp.allclose(brep._centroid(), c, atol=1e-7 * 0.1)
    assert onp.allclose(brep._inertia_per_mass(), inertia, rtol=1e-7, atol=1e-7 * onp.max(inertia))


def test_sweep_of_rods_and_strips_against_closed_form():
    L, d, di = 0.5, 6e-3, 4e-3
    tube = asb.Sweep(section=d, inner_diameter=di, path=[[0, 0, 0], [0, L, 0]])
    area = onp.pi * (d**2 - di**2) / 4
    assert tube.volume() == pytest.approx(area * L, rel=1e-14)
    assert onp.allclose(tube._centroid(), [0, L / 2, 0])
    axial = (d**2 + di**2) / 8  # Per mass, about the tube's own axis
    across = (d**2 + di**2) / 16 + L**2 / 12
    assert onp.allclose(onp.diag(tube._inertia_per_mass()), [across, axial, across], rtol=1e-12)
    # A strip along x, 3 mm wide (across, here y) and 0.3 mm high (z, up), with a bend: two pieces of rods
    w, h = 3e-3, 0.3e-3
    strip = asb.Sweep(section=(w, h), path=[[0, 0, 0], [0.2, 0, 0], [0.2, 0, 0.1]], up="y")
    assert strip.volume() == pytest.approx(w * h * 0.3, rel=1e-14)
    straight = asb.Sweep(section=(w, h), path=[[0, 0, 0], [0.2, 0, 0]])
    assert onp.allclose(onp.diag(straight._inertia_per_mass()),
                        [(w**2 + h**2) / 12, (0.2**2 + h**2) / 12, (0.2**2 + w**2) / 12], rtol=1e-12)  # fmt: skip
    assert asb.Mesh(*straight.mesh()).volume() == pytest.approx(w * h * 0.2, rel=1e-12)
    assert straight.signed_distance(onp.array([0.1, 0, 0])) == pytest.approx(-h / 2)

    # A rectangle along `up` has no direction for its height; a repeated point is left out
    with pytest.raises(ValueError, match="piece 1 of this `Sweep`"):
        asb.Sweep(section=(w, h), path=[[0, 0, 0], [0, 1, 0], [1, 1, 0]], up="x")
    with pytest.raises(ValueError, match="piece 0"):
        asb.Sweep(section=(w, h), path=[[0, 0, 0], [0, 0, 1]], up=[0, 0, 2])
    rod = asb.Sweep(section=d, path=[[0, 0, 0], [0, 0, L], [0, 0, L]], up="z")  # Round: `up` does not matter
    assert onp.allclose(onp.diag(rod._inertia_per_mass()), [d**2 / 16 + L**2 / 12] * 2 + [d**2 / 8], rtol=1e-12)

    pytest.importorskip("cadquery")
    assert asb.BRep(tube._solid()).volume() == pytest.approx(area * L, rel=1e-7)
    assert asb.BRep(rod._solid()).volume() == pytest.approx(rod.volume(), rel=1e-7)


def test_sweep_with_cut_ends_against_its_polyhedron_and_b_rep():
    """
    Ends cut by planes through the path's end points: the same volume, the centroid and inertia in closed form, against
    the exact polyhedron (a strip's mesh) and the B-rep (a tube's); the mesh, signed distance and B-rep end on the planes.
    """
    path = onp.array([[0.01, 0.0, 0.02], [0.03, 0.12, 0.0]])
    normals = onp.array([0.3, 1.0, -0.2]), onp.array([-0.4, -1.0, 0.1])  # Either sign
    w, h = 6e-3, 3e-3
    strip = asb.Sweep(section=(w, h), path=path, up=[0, 0.1, 1], start_normal=normals[0], end_normal=normals[1])
    square = asb.Sweep(section=(w, h), path=path, up=[0, 0.1, 1])
    assert strip.volume() == square.volume()  # What a cut takes on one side of the path, it adds on the other
    exact = asb.Mesh(*strip.mesh())  # A convex polyhedron of 8 points, exactly
    assert exact.volume() == pytest.approx(strip.volume(), rel=1e-12)
    assert onp.allclose(strip._centroid(), exact._centroid(), rtol=0, atol=1e-14)
    assert onp.max(onp.abs(strip._centroid() - square._centroid())) > 1e-8
    inertia = strip._inertia_per_mass()
    assert onp.allclose(inertia, exact._inertia_per_mass(), rtol=0, atol=1e-12 * onp.max(inertia))
    points = strip.mesh()[0]
    for ends, point, normal in ((points[:4], path[0], normals[0]), (points[4:], path[1], normals[1])):
        assert onp.allclose((ends - point) @ normal, 0, atol=1e-16)
    # The signed distance is the polyhedron's: 0 on its corners, and inside, how far to the nearest face
    assert onp.allclose(strip.signed_distance(points), 0, atol=1e-15)
    assert strip.signed_distance(path.mean(axis=0)) == pytest.approx(-h / 2, rel=1e-12)
    # A cut square to the path is the square end, bit for bit
    cut = asb.Sweep(section=(w, h), path=[[0, 0, 0], [0, 0.1, 0]], start_normal=[0, 1, 0], end_normal=[0, -2, 0])
    plain = asb.Sweep(section=(w, h), path=[[0, 0, 0], [0, 0.1, 0]])
    assert onp.array_equal(cut._centroid(), plain._centroid())
    assert onp.array_equal(cut._inertia_per_mass(), plain._inertia_per_mass())
    with pytest.raises(ValueError, match="of no length"):
        asb.Sweep(section=(w, h), path=path, start_normal=onp.cross(path[1] - path[0], [0, 0, 1]))  # Along the path
    # A tube: inside, the distance to its planes and walls, exactly
    d, di = 8e-3, 5e-3
    tube = asb.Sweep(section=d, inner_diameter=di, path=path, start_normal=normals[0], end_normal=normals[1])
    along, n = path[1] - path[0], normals[0] / onp.linalg.norm(normals[0])
    side = onp.cross(along, n) / onp.linalg.norm(onp.cross(along, n))  # Along the start plane
    inside = path[0] + 0.004 * along + side * (d + di) / 4  # In its wall, nearest the start plane
    assert tube.signed_distance(inside) == pytest.approx(-0.004 * abs(along @ n), rel=1e-9)
    assert 0.004 * abs(along @ n) < (d - di) / 4
    assert onp.allclose(tube.signed_distance(tube.mesh()[0]), 0, atol=1e-15)
    # Its mass properties, against a fine reference: the polygonal tubes of 4096 sides, outer less inner
    fine = []
    for diameter in (d, di):
        rod = asb.Sweep(section=diameter, path=path, start_normal=normals[0], end_normal=normals[1])
        rod._outline = lambda n=24, rod=rod: asb.Sweep._outline(rod, 4096)
        fine.append(asb.Mesh(*rod.mesh()))
    volumes = [m.volume() for m in fine]
    assert tube.volume() == pytest.approx(volumes[0] - volumes[1], rel=1e-6)
    centroid = (volumes[0] * fine[0]._centroid() - volumes[1] * fine[1]._centroid()) / (volumes[0] - volumes[1])
    assert onp.allclose(tube._centroid(), centroid, rtol=0, atol=1e-9)
    second = [v * (m._inertia_per_mass() + onp.trace(onp.outer(c, c)) * onp.eye(3) - onp.outer(c, c))
              for v, m, c in zip(volumes, fine, (fine[0]._centroid(), fine[1]._centroid()))]  # fmt: skip
    c = centroid
    inertia = (second[0] - second[1]) / (volumes[0] - volumes[1]) - (onp.trace(onp.outer(c, c)) * onp.eye(3) - onp.outer(c, c))
    assert onp.allclose(tube._inertia_per_mass(), inertia, rtol=0, atol=1e-6 * onp.max(inertia))

    pytest.importorskip("cadquery")
    for sweep in (strip, tube):
        brep = asb.BRep(sweep._solid())
        # OpenCASCADE integrates a cylinder cut slanted (its edges' curves on the cylinder approximated) to about 2e-5
        rel = 1e-9 if sweep is strip else 3e-5
        assert brep.volume() == pytest.approx(sweep.volume(), rel=rel)
        assert onp.allclose(brep._centroid(), sweep._centroid(), rtol=0, atol=rel * 0.1)
        scale = onp.max(sweep._inertia_per_mass())
        assert onp.allclose(brep._inertia_per_mass(), sweep._inertia_per_mass(), rtol=0, atol=10 * rel * scale)
        corners = onp.array([v.toTuple() for v in brep.shape.Vertices()])
        on_ends = [onp.abs((corners - p) @ (n / onp.linalg.norm(n))) < 1e-9 for p, n in zip(path, normals)]
        assert onp.all(on_ends[0] | on_ends[1])  # Its vertices: on the planes (a strip's 8, a tube's seams)


def test_sweep_b_rep_keeps_its_height_along_up_on_a_bent_path():
    """On a bent path not in one plane, the B-rep's section keeps its height along `up` on every leg, as the mesh (it
    turned about 7 degrees on the last leg, so a cut end's corners lay 0.6 mm from the mesh's)."""
    pytest.importorskip("cadquery")
    bent = onp.array([[0.0, 0.0, 0.0], [0.0, 0.2, 0.02], [0.05, 0.35, 0.1]])
    normal = onp.array([0.2, 0.3, 1.0])
    strip = asb.Sweep((0.01, 0.003), bent, end_normal=normal)
    corners = onp.array([v.toTuple() for v in asb.BRep(strip._solid()).shape.Vertices()])
    on_end = corners[onp.abs((corners - bent[2]) @ normal / onp.linalg.norm(normal)) < 1e-9]
    ring = strip.mesh()[0][-4:]  # The mesh's end ring
    assert len(on_end) == 4
    assert max(onp.min(onp.linalg.norm(on_end - p, axis=1)) for p in ring) < 1e-9


def test_formed_sheet_with_the_normals_of_its_sections():
    """A web's sections are lines: given their planes, its faces end in them; its mass does not change."""
    sections = [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.01]], [[0.05, 0.3, 0.0], [0.05, 0.3, 0.008]]]
    given = asb.FormedSheet(sections, 1e-3, normals=[[0, 1, 0], [0, 1, 0]])
    guessed = asb.FormedSheet(sections, 1e-3)  # The planes across the span, here swept
    points = given.mesh()[0]
    assert onp.allclose(points[:4, 1], 0, atol=1e-17) and onp.allclose(points[4:, 1], 0.3, atol=1e-16)
    assert onp.ptp(guessed.mesh()[0][:4, 1]) > 1e-4
    assert given.volume() == guessed.volume()
    with pytest.raises(ValueError, match="a normal"):
        asb.FormedSheet(sections, 1e-3, normals=[[0, 1, 0]])


def test_brep_cube_and_its_file(tmp_path):
    cq = pytest.importorskip("cadquery")
    a = 0.02
    cube = asb.BRep(cq.Solid.makeBox(a, a, a, pnt=cq.Vector(0.01, 0.0, -0.005)))
    assert cube.volume() == pytest.approx(a**3, rel=1e-12)
    assert onp.allclose(cube._centroid(), [0.02, 0.01, 0.005])
    assert onp.allclose(cube._inertia_per_mass(), onp.eye(3) * a**2 / 6, atol=1e-15)
    assert cube.signed_distance(onp.array([0.02, 0.01, 0.005])) == pytest.approx(-a / 2)
    # Integrated once for each shape
    from aerosandbox.geometry.part_shapes import _PROPERTIES

    assert _PROPERTIES[cube.shape][0] == cube.volume()
    # The shape is fixed: a copy shares it
    assert cube.copy().shape is cube.shape
    # save() and load() keep it exactly
    shape = cq.Solid.makeCylinder(0.0123456789, 0.1 / 3, pnt=cq.Vector(onp.pi / 100, 0, 0))
    volume = asb.Volume(name="mount", shape=asb.BRep(shape), density=1240)
    volume.save(tmp_path / "mount.asb", verbose=False)
    loaded = asb.load(tmp_path / "mount.asb", verbose=False)
    from aerosandbox.geometry.part_shapes import _brep_text

    assert loaded == volume and loaded.shape.shape is not shape
    assert _brep_text(loaded.shape.shape) == _brep_text(shape)  # The same geometry, to the last bit
    # (OpenCASCADE's integration of the two objects differs by rounding only)
    assert loaded.mass_properties().mass == pytest.approx(volume.mass_properties().mass, rel=1e-14)


def test_mirror_twins_and_stock():
    import aerosandbox.manufacturing as mfg

    balsa = mfg.STOCKS["balsa sheet 1/16 in, medium"]
    assert balsa.thickness is not None
    rib = asb.Volume(name="rib", group="rib", stock=balsa, symmetric=True,
                     frame=asb.Frame(xyz=[0.1, 0.3, 0], axis="x", angle_deg=90),
                     shape=asb.Extrusion(OUTLINE, thickness=balsa.thickness, holes=[HOLE]))  # fmt: skip
    assert rib.color == balsa.color
    # Defaults follow their inputs: the color that of the stock, the thickness of cloth its areal density's
    rib.stock = mfg.STOCKS["EPS foam 20 kg/m^3"]
    assert rib.color == "#ffffff" and asb.Volume(shape=rib.shape, stock=balsa, color="red").color == "red"
    rib.stock = balsa
    cloth = mfg.Stock("glass", "cloth", density=2540, areal_density=0.048)
    cloth.density = 1000
    assert cloth.thickness == pytest.approx(4.8e-5) and vars(cloth)["thickness"] is None  # Only the input is stored
    with pytest.raises(ValueError, match="stock"):
        asb.Volume(shape=asb.Box([1, 1, 1]), stock=balsa, density=100)
    airplane = asb.Airplane(parts=[rib])
    left, right = airplane.volumes
    a, b = left.mass_properties(), right.mass_properties()
    assert a.mass == pytest.approx(balsa.density * _by_hand(balsa.thickness)[0], rel=1e-12)
    assert a.mass == b.mass and a.y_cg == pytest.approx(-b.y_cg) and a.y_cg > 0
    assert asb.Volume(shape=rib.shape, stock=balsa, mass=1.0).mass_properties().mass == 1.0

    pytest.importorskip("cadquery")
    from aerosandbox.geometry._cad import adaptive_volume
    from aerosandbox.manufacturing.outputs.cad import _volume_solid

    v = [adaptive_volume(_volume_solid(x), 1e-7) for x in (left, right)]
    assert v[0] > 0 and v[1] == pytest.approx(v[0], rel=1e-9)
    assert v[0] == pytest.approx(left.volume() * 1e9, rel=1e-7)
    assert rib.volume() == pytest.approx(2 * left.volume())  # The rib by itself measures both sides


def test_numbers_only():
    opti = asb.Opti()
    with pytest.raises(TypeError, match="unknowns of an `Opti`"):
        asb.Extrusion(OUTLINE * opti.variable(1.0), thickness=1e-3)
    with pytest.raises(TypeError, match="unknowns of an `Opti`"):
        asb.Sweep(section=opti.variable(1e-3), path=[[0, 0, 0], [1, 0, 0]])
    with pytest.raises(TypeError, match="a batch of airplanes"):
        asb.Extrusion(onp.stack([OUTLINE, OUTLINE]), thickness=1e-3)
    torch = pytest.importorskip("torch")
    with pytest.raises(TypeError, match="arrays of torch"):
        asb.Extrusion(torch.tensor(OUTLINE), thickness=1e-3)
