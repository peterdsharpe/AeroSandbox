"""The parts of an airplane's tree as CAD (STEP, STL) and as a bill of materials."""

import importlib.util

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.manufacturing as mfg


def _airplane() -> asb.Airplane:
    """A symmetric wing with two ribs and a spar cap of each side, a servo bought by mass, and a printed mount."""
    balsa, carbon = mfg.STOCKS["balsa sheet 1/16 in, medium"], mfg.STOCKS["carbon strip 0.3 x 3 mm"]
    foil = asb.Airfoil("naca2412")
    outline = onp.asarray(foil.coordinates) * 0.2
    assert balsa.thickness is not None and carbon.thickness is not None and carbon.width is not None
    ribs = [
        asb.Volume(name=f"rib_{i}", group="rib", stock=balsa, shape=asb.Extrusion(outline, thickness=balsa.thickness),
                   frame=asb.Frame(xyz=[0, y, 0], axis="x", angle_deg=90))
        for i, y in enumerate([0.1, 0.5])
    ]  # fmt: skip
    cap = asb.Volume(name="cap", group="spar_cap", stock=carbon,
                     shape=asb.Sweep(section=(carbon.width, carbon.thickness), path=[[0.05, 0, 0.01], [0.05, 0.6, 0.01]]))  # fmt: skip
    servo = asb.Volume(name="servo", group="bought", mass=4.2e-3, shape=asb.Box([0.02, 0.01, 0.008]),
                       frame=asb.Frame(xyz=[0.08, 0.3, 0]))  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[*ribs, cap, servo], xsecs=[
        asb.WingXSec(xyz_le=[0, y, 0], chord=0.2, airfoil=foil) for y in (0, 0.6)
    ])  # fmt: skip
    fuselage = asb.Fuselage(name="Pod", xsecs=[
        asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r) for x, r in [(-0.2, 0.0), (-0.1, 0.03), (0.3, 0.02), (0.6, 0.005)]
    ])  # fmt: skip
    mount = asb.Volume(name="mount", group="printed", stock=mfg.STOCKS["PETG filament 1.75 mm"],
                       shape=asb.Cylinder(radius=0.015, length=0.01), frame=asb.Frame(xyz=[-0.2, 0, 0]))  # fmt: skip
    return asb.Airplane(name="Glider", parts=[wing, fuselage, mount])


def test_bill_of_materials_by_hand():
    airplane = _airplane()
    bom = mfg.bill_of_materials(airplane)
    assert bom["name"] == ["rib_0", "rib_1", "cap", "servo", "mount"]
    assert bom["count"] == [2, 2, 2, 2, 1]
    balsa = mfg.STOCKS["balsa sheet 1/16 in, medium"]
    rib = airplane.parts[0].parts[0]
    rib_mass = balsa.density * rib.shape.area() * balsa.thickness
    cap_mass = 1550 * 3e-3 * 0.3e-3 * 0.6
    mount_mass = 1270 * onp.pi * 0.015**2 * 0.01
    by_hand = {"rib": 4 * rib_mass, "spar_cap": 2 * cap_mass, "bought": 2 * 4.2e-3, "printed": mount_mass}
    for group, mass in bom.mass_by_group().items():
        assert mass == pytest.approx(by_hand[group], rel=1e-12)
    assert bom["unit mass [kg]"][0] == pytest.approx(rib_mass, rel=1e-12)
    assert bom["length [m]"][2] == pytest.approx(0.6) and bom["area [m^2]"][0] == pytest.approx(rib.shape.area())
    mass_properties = airplane.mass_properties()
    assert bom.total_mass() == pytest.approx(mass_properties.mass, rel=1e-12)
    wing_only = asb.Airplane(parts=[airplane.parts[0].copy(), asb.Volume(name="bay", shape=asb.Box([1, 1, 1]))])
    wing_only.parts[0].parts = []
    with pytest.raises(ValueError, match="has a mass of zero"):  # As before: the wing has no density
        wing_only.mass_properties()
    assert abs(mass_properties.y_cg) < 1e-15  # The mirror twins
    assert "total mass [kg]" in str(bom).splitlines()[0]


def test_compare_mass_and_the_double_count():
    airplane = _airplane()
    parts = mfg.bill_of_materials(airplane).mass_by_group()
    rows = {row["group"]: row for row in mfg.compare_mass(airplane, {"rib": parts["rib"] * 1.03, "spar_cap": 1.0})}
    assert rows["rib"]["within tolerance"] and not rows["spar_cap"]["within tolerance"]
    assert rows["printed"]["model mass [kg]"] is None and not rows["printed"]["within tolerance"]
    rows = {row["group"]: row for row in mfg.compare_mass(airplane, {"Wing": 0.05})}
    assert "double count" in rows["Wing"]["note"] and not rows["Wing"]["within tolerance"]


def test_compare_mass_by_centers_of_gravity_and_inertias():
    """
    Groups given as `MassProperties`: a sizing model of point masses (a 69 g glider and a 1.15 kg RC model) passes where
    the parts are where it has them, as their own inertias are not judged; a group out of place fails by the shift of
    the airplane's center of gravity by hand; the total counts only the model's own groups.
    """
    P, V, B = asb.MassProperties, asb.Volume, asb.Box
    foil = asb.Airfoil("naca2412")

    def airplane(half_span, chords, parts):
        return asb.Airplane(parts=[asb.Wing(name="Wing", symmetric=True, xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=chords[0], airfoil=foil),
            asb.WingXSec(xyz_le=[0.03, half_span, 0.05], chord=chords[1], airfoil=foil),
        ]), *[V(n, B(s), mass=m, frame=asb.Frame(xyz), symmetric=bool(xyz[1]), group=n)
              for n, s, m, xyz in parts]])  # fmt: skip

    glider = airplane(0.75, (0.16, 0.11), [  # c_ref 136.5 mm
        ("battery", [0.05, 0.03, 0.01], 0.020, [-0.08, 0, -0.01]),
        ("radio", [0.03, 0.02, 0.01], 0.010, [-0.05, 0, -0.01]),
        ("mount", [0.04, 0.02, 0.02], 0.00674, [-0.0458, 0, -0.02]),
        ("airframe", [0.15, 1.4, 0.01], 0.030, [0.12, 0, 0]),
        ("horn", [0.008, 0.0012, 0.01], 0.0003, [0.78, 0.03, -0.008]),
    ])  # fmt: skip
    points = {v.group: P(v.mass * (1 + v.symmetric), *onp.asarray(v.frame.xyz) * [1, 0, 1]) for v in glider.parts[1:]}
    rows = mfg.compare_mass(glider, {**points, "mount": P(0.00674, 0.0386, 0, -0.02)})  # Typed in 84.4 mm aft (Feather)
    assert [r["group"] for r in rows if not r["within tolerance"]] == ["mount", "total"]
    assert rows[2]["CG shift [m]"][0] == pytest.approx(-0.00674 * 0.0844 / 0.06734, rel=1e-9)  # -8.45 mm, limit 1.37
    assert rows[2]["note"].startswith("moves the airplane's center of gravity by -8.4")

    rc = airplane(0.9, (0.25, 0.18), [  # c_ref 216.9 mm
        ("battery", [0.1, 0.035, 0.03], 0.30, [0.02, 0, -0.03]), ("motor", [0.04, 0.04, 0.04], 0.10, [-0.15, 0, 0]),
        ("wing", [0.2, 1.8, 0.02], 0.40, [0.1, 0, 0.01]), ("fuselage", [1.1, 0.06, 0.06], 0.25, [0.35, 0, -0.02]),
        ("tail", [0.12, 0.3, 0.01], 0.04, [0.96, 0.15, 0]), ("servo", [0.02, 0.01, 0.02], 0.01, [0.1, 0.4, 0]),
    ])  # fmt: skip
    points = {v.group: P(v.mass * (1 + v.symmetric), *onp.asarray(v.frame.xyz) * [1, 0, 1]) for v in rc.parts[1:]}
    rows = mfg.compare_mass(rc, points)
    assert all(r["within tolerance"] for r in rows)  # The wing a point mass, as models have it
    assert rows[-1]["note"] == "6 groups are point masses in the model: their own inertias are not judged"
    rows = mfg.compare_mass(rc, {**points, "battery": P(0.3, 0.03, 0, -0.03)})  # 10 mm aft: -2.61 mm, limit 2.17
    assert [r["group"] for r in rows if not r["within tolerance"]] == ["battery", "total"]
    total = mfg.compare_mass(rc, {g: m for g, m in points.items() if g != "wing"})[-1]  # The model has no wing
    assert total["model mass [kg]"] == pytest.approx(0.75, rel=1e-12) and not total["within tolerance"]

    wing = _airplane()  # Its servos in a symmetric wing, drawn once: both halves, with their inertias
    m, (a, b, c) = 4.2e-3, (0.02, 0.01, 0.008)
    servos = sum((P(mass=m, x_cg=0.08, y_cg=y, Ixx=m * (b**2 + c**2) / 12, Iyy=m * (a**2 + c**2) / 12,
                    Izz=m * (a**2 + b**2) / 12) for y in (0.3, -0.3)), start=P(mass=0))  # fmt: skip
    model = {"bought": servos, "rib": None, "glue": P(1e-3, 0.05)}  # No mass for the ribs: their row fails
    rows = {r["group"]: r for r in mfg.compare_mass(wing, model)}  # ty: ignore[invalid-argument-type]
    assert rows["bought"]["within tolerance"]
    assert rows["bought"]["inertia change"] == pytest.approx([0, 0, 0], abs=1e-12)
    assert rows["rib"]["difference"] is None and not rows["rib"]["within tolerance"]  # As with numbers
    assert rows["total"]["parts mass [kg]"] == pytest.approx(wing.mass_properties().mass + 1e-3, rel=1e-12)  # Glue
    assert mfg.compare_mass(wing, {"bought": P(mass=0)})[-1]["difference"] is None  # A model of no mass

    opti = asb.Opti()  # A model of an optimization: its solution
    x = opti.variable(init_guess=0.1)
    opti.minimize((x - 0.08) ** 2)
    sol = opti.solve(verbose=False)
    assert mfg.compare_mass(wing, {"bought": sol(P(2 * m, x))})[0]["within tolerance"]
    rows = mfg.compare_mass(wing, {"bought": cas.DM(0.0084)})  # ty: ignore[invalid-argument-type]
    assert rows[0]["within tolerance"]  # Numbers of CasADi, as before
    for bad, error in [({"bought": P(2 * m, x)}, "unknowns of an `Opti`"), ({"total": servos}, "row 'total'"),
                         ({"bought": P(mass=onp.array([m, 2 * m]))}, r"a batch of airplanes \(of shape \(2,\)\)")]:
        with pytest.raises((TypeError, ValueError), match=error):
            mfg.compare_mass(wing, bad)
    if importlib.util.find_spec("torch"):
        import torch

        rows = mfg.compare_mass(wing, {"bought": torch.tensor(0.0084)})  # ty: ignore[invalid-argument-type]
        assert rows[0]["within tolerance"]  # Without derivatives: numbers, as before
        with pytest.raises(TypeError, match="arrays of torch"):
            tensor = torch.tensor(0.0084, requires_grad=True)
            mfg.compare_mass(wing, {"bought": tensor})  # ty: ignore[invalid-argument-type]


def test_export_step_round_trip(tmp_path):
    cq = pytest.importorskip("cadquery")
    airplane = _airplane()
    path = tmp_path / "glider.step"
    mfg.export_step(airplane, path)
    imported = cq.Assembly.importStep(str(path))
    names = {}
    for shape, name, location, color in imported:
        names[name.split("/")[-1]] = (shape, color)
    leaves = {n for n in names if n not in ("Glider",) and names[n][0] is not None}
    expected = {"Wing", "Wing (mirror)", "Pod", "mount"} | {
        f"{n}{m}" for n in ("rib_0", "rib_1", "cap", "servo") for m in ("", " (mirror)")
    }
    assert leaves == expected
    from aerosandbox.geometry._cad import adaptive_volume

    shape, color = names["rib_0 (mirror)"]
    assert adaptive_volume(shape, 1e-7) > 0
    from matplotlib.colors import to_rgba

    balsa_color = mfg.STOCKS["balsa sheet 1/16 in, medium"].color
    assert color is not None and isinstance(balsa_color, str)
    assert onp.allclose(color.toTuple(), to_rgba(balsa_color), atol=1e-3)
    # The faceted wing is the loft of the polygons of the airfoils' points on AeroSandbox's skin
    from aerosandbox.geometry.wing import _faceted_volumes

    faceted = onp.sum(_faceted_volumes(onp.asarray(airplane.wings[0]._skin_outlines()[0], dtype=float)))
    assert adaptive_volume(names["Wing"][0], 1e-7) == pytest.approx(faceted * 1e9, rel=1e-6)


def test_export_stl(tmp_path):
    pytest.importorskip("cadquery")
    trimesh = pytest.importorskip("trimesh")
    files = mfg.export_stl(_airplane(), tmp_path, group="rib", as_printed=True, tolerance_mm=0.01)
    assert sorted(f.name for f in files) == ["rib_0.stl", "rib_0_mirror.stl", "rib_1.stl", "rib_1_mirror.stl"]
    mesh = trimesh.load_mesh(files[0])
    assert isinstance(mesh, trimesh.Trimesh)
    assert mesh.is_watertight and mesh.volume > 0
    rib = _airplane().parts[0].parts[0]
    assert mesh.volume == pytest.approx(rib.volume() * 1e9, rel=1e-7)  # A prism, in an STL file's float32
    # Curved solids are closed, too: the seams and the poles of a sphere's triangles are joined
    ball = asb.Airplane(parts=[asb.Volume(name="ball", shape=asb.Ellipsoid([0.03, 0.02, 0.01]))])
    mesh = trimesh.load_mesh(mfg.export_stl(ball, tmp_path / "ball", tolerance_mm=0.01)[0])
    assert isinstance(mesh, trimesh.Trimesh) and mesh.is_watertight
    assert mesh.volume == pytest.approx(4 / 3 * onp.pi * 6e-6 * 1e9, rel=1e-3)


def test_numbers_only(tmp_path):
    airplane = _airplane()
    opti = asb.Opti()
    airplane.parts[2].mass = opti.variable(1.0)
    with pytest.raises(TypeError, match="unknowns of an `Opti`"):
        mfg.bill_of_materials(airplane)
    batch = _airplane()
    batch.parts[2].frame = asb.Frame(xyz=onp.zeros((4, 3)))
    with pytest.raises(TypeError, match=r"a batch of airplanes \(of shape \(4,\)\)"):
        mfg.export_stl(batch, tmp_path)
    torch = pytest.importorskip("torch")
    tensor = _airplane()
    tensor.parts[2].mass = torch.tensor(0.01)
    with pytest.raises(TypeError, match="arrays of torch"):
        mfg.bill_of_materials(tensor)


def test_brep_of_every_shape():
    pytest.importorskip("cadquery")
    from aerosandbox.geometry._cad import adaptive_volume
    from aerosandbox.manufacturing.outputs.cad import _volume_solid

    box = asb.Box([0.03, 0.02, 0.01])
    shapes = [
        box,
        asb.Cylinder(radius=0.01, length=0.05),
        asb.Ellipsoid([0.03, 0.02, 0.01]),
        asb.Mesh(*box.mesh()),
        asb.Sweep(section=2e-3, path=[[0, 0, 0], [0.1, 0, 0]]),
    ]
    for shape in shapes:
        volume = asb.Volume(shape=shape, density=1, frame=asb.Frame(xyz=[0.1, 0.2, 0.3], axis="z", angle_deg=30))
        placed = asb.Airplane(parts=[volume]).volumes[0]
        solid = _volume_solid(placed)
        # (An ellipsoid is a sphere's B-splines, stretched: within 1e-6)
        assert adaptive_volume(solid) == pytest.approx(float(shape.volume()) * 1e9, rel=1e-6), shape
        mass_properties = placed.mass_properties()
        center = asb.BRep(solid)._centroid() / 1000
        assert onp.allclose(center, [mass_properties.x_cg, mass_properties.y_cg, mass_properties.z_cg], atol=1e-9)


def test_stl_tolerance_is_honored():
    """The triangles of a curved solid lie within `tolerance_mm` of its B-rep, and enclose a little less volume."""
    cq = pytest.importorskip("cadquery")
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex  # ty: ignore[missing-module-member]
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape  # ty: ignore[missing-module-member]
    from OCP.gp import gp_Pnt  # ty: ignore[missing-module-member]

    from aerosandbox.geometry.part_shapes import _tessellation
    from aerosandbox.manufacturing.outputs.cad import _volume_solid

    tolerance = 0.01  # [mm]
    sphere = cq.Solid.makeSphere(10.0, angleDegrees1=-90, angleDegrees2=90)
    ellipsoid = _volume_solid(asb.Airplane(parts=[asb.Volume(shape=asb.Ellipsoid([0.03, 0.02, 0.01]))]).volumes[0])
    for solid, volume in [(sphere, 4 / 3 * onp.pi * 1e3), (ellipsoid, 4 / 3 * onp.pi * 6e3)]:
        points, faces = _tessellation(solid, tolerance)
        centroids = points[faces].mean(axis=1)[:: max(1, len(faces) // 400)]
        shell = solid.Shells()[0].wrapped
        distances = []
        for c in centroids:
            extrema = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*c)).Vertex(), shell)
            distances.append(extrema.Value())
        assert max(distances) <= tolerance
        deficit = 1 - asb.Mesh(points, faces).volume() / volume
        assert 0 < deficit <= solid.Area() * tolerance / volume
