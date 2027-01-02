"""The parts of an airplane's tree as CAD (STEP, STL) and as a bill of materials."""

import importlib.util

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
    A group given as `MassProperties` is also judged by how far it moves the airplane's center of gravity along x and
    changes its inertias: the servos of both halves (the wing's parts drawn by symmetry) as by hand pass, 50 mm aft they
    move it by hand's amount; a group given as a number keeps its row, one not drawn counts in the total as the
    model has it.
    """
    airplane = _airplane()
    parts = mfg.bill_of_materials(airplane).mass_by_group()
    m, (a, b, c) = 4.2e-3, (0.02, 0.01, 0.008)  # Each servo: a box at x 0.08 m, y +-0.3 m

    def servos(x):
        return sum(asb.MassProperties(mass=m, x_cg=x, y_cg=y, Ixx=m * (b**2 + c**2) / 12, Iyy=m * (a**2 + c**2) / 12,
                                      Izz=m * (a**2 + b**2) / 12) for y in (0.3, -0.3))  # fmt: skip

    numbers = {"rib": parts["rib"] * 1.03, "spar_cap": parts["spar_cap"]}
    rows = {row["group"]: row for row in mfg.compare_mass(airplane, {**numbers, "bought": servos(0.08)})}
    assert rows["rib"] == mfg.compare_mass(airplane, numbers)[0]  # As without a MassProperties
    assert rows["bought"]["within tolerance"] and rows["bought"]["note"] == ""
    assert rows["bought"]["parts CG [m]"] == pytest.approx([0.08, 0, 0], abs=1e-15)
    assert rows["bought"]["CG shift [m]"] == pytest.approx([0, 0, 0], abs=1e-15)
    assert rows["bought"]["inertia change"] == pytest.approx([0, 0, 0], abs=1e-12)
    assert rows["total"]["within tolerance"] and rows["total"]["difference"] < 0  # The ribs: 3% heavier in the model

    glue = asb.MassProperties(mass=1e-3, x_cg=0.05)  # Not drawn
    rows = {row["group"]: row for row in mfg.compare_mass(airplane, {**numbers, "bought": servos(0.13), "glue": glue})}
    whole = numbers["rib"] + numbers["spar_cap"] + 2 * m + parts["printed"] + glue.mass  # "printed": parts only
    assert rows["bought"]["CG shift [m]"][0] == pytest.approx(-0.05 * 2 * m / whole, rel=1e-9)
    assert not rows["bought"]["within tolerance"]
    assert rows["bought"]["note"].startswith("moves the airplane's center of gravity by -")
    assert rows["glue"]["parts CG [m]"] is None and rows["glue"]["difference"] == -1
    assert rows["printed"] == {"group": "printed", "model mass [kg]": None, "parts mass [kg]": parts["printed"],
                               "difference": None, "within tolerance": False, "note": ""}  # fmt: skip
    drawn = airplane.mass_properties()
    assert rows["total"]["parts mass [kg]"] == pytest.approx(drawn.mass + glue.mass, rel=1e-12)
    x_cg = (drawn.mass * drawn.x_cg + glue.mass * 0.05) / (drawn.mass + glue.mass)  # With the glue
    assert rows["total"]["parts CG [m]"][0] == pytest.approx(x_cg, rel=1e-12)

    opti = asb.Opti()  # A model of an optimization: its solution
    x = opti.variable(init_guess=0.1)
    opti.minimize((x - 0.08) ** 2)
    sol = opti.solve(verbose=False)
    assert mfg.compare_mass(airplane, {"bought": sol(servos(x))})[0]["within tolerance"]
    with pytest.raises(TypeError, match="unknowns of an `Opti`"):
        mfg.compare_mass(airplane, {"bought": servos(x)})
    with pytest.raises(TypeError, match=r"a batch of airplanes \(of shape \(2,\)\)"):
        mfg.compare_mass(airplane, {"bought": asb.MassProperties(mass=onp.array([m, 2 * m]), x_cg=0.08)})
    if importlib.util.find_spec("torch"):
        import torch

        with pytest.raises(TypeError, match="arrays of torch"):
            mfg.compare_mass(airplane, {"rib": torch.tensor(0.01)})  # ty: ignore[invalid-argument-type]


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
    # The faceted wing is AeroSandbox's own loft
    assert adaptive_volume(names["Wing"][0], 1e-7) == pytest.approx(airplane.wings[0].volume() / 2 * 1e9, rel=1e-6)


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
