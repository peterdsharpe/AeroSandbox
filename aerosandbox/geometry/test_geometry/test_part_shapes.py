"""The shapes of parts: `Extrusion`, `Sweep`, and `BRep` (see `geometry/part_shapes.py`)."""

import numpy as onp
import pytest

import aerosandbox as asb

pytest.importorskip("shapely")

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
    assert v[0] == pytest.approx(rib.volume() * 1e9, rel=1e-7)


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
