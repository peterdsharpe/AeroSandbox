import tempfile
import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def w(name: str, x0: float, twist: float) -> asb.Wing:
    """
    Creates a symmetric wing with MH60 airfoil sections and control surfaces.

    Args:
        name: Name identifier for the wing component.
        x0: X-axis position offset for the wing leading edge [m].
        twist: Twist angle at the wing tip [deg]. Root twist is 5 degrees less.

    Returns:
        Wing object with two cross-sections (root and tip), positioned at the specified x-offset.
        The wing spans 4 meters (2m each side from symmetry) with chords of 0.5m (root) and 0.4m (tip).
    """
    return asb.Wing(
        name=name,
        xsecs=[
            asb.WingXSec(
                xyz_le=np.array([0, 0, 0]),
                chord=0.5,
                twist=twist - 5,
                airfoil=asb.Airfoil("mh60"),
                control_surfaces=[asb.ControlSurface(symmetric=True)],
            ),
            asb.WingXSec(
                xyz_le=np.array([0, 2, 0]),
                chord=0.4,
                twist=twist,
                airfoil=asb.Airfoil("mh60"),
                control_surfaces=[asb.ControlSurface(symmetric=True)],
            ),
        ],
        symmetric=True,
    ).translate(np.array([x0, 0, 0]))


def f(name: str, x0: float) -> asb.Fuselage:
    """
    Creates a fuselage with a smooth profile that expands and contracts.

    Args:
        name: Name identifier for the fuselage component.
        x0: X-axis position offset for the fuselage start [m].

    Returns:
        Fuselage object with 5 cross-sections spanning 4 meters. The radius profile starts at
        0.1m, expands to 0.4m, maintains that width, then tapers back down through 0.2m to 0.1m.
    """
    return asb.Fuselage(
        name=name,
        xsecs=[
            asb.FuselageXSec(xyz_c=[x0 + x, 0, 0], radius=r)
            for x, r in [(0, 0.1), (1, 0.4), (2, 0.4), (3, 0.2), (4, 0.1)]
        ],
    )


def test_cadquery_export() -> None:
    """
    Tests that airplane geometry can be exported to STEP CAD format with proper component naming.

    Creates an airplane with two wings and a fuselage, exports it to a temporary STEP file,
    and verifies that all component names are preserved in the exported CAD geometry.
    This ensures that the CadQuery export pipeline correctly maintains component identity
    for downstream CAD/CAM workflows.
    """
    pytest.importorskip(
        "cadquery",
        reason="cadquery (an optional dependency) is not installed; skipping CAD export test.",
    )
    with tempfile.TemporaryDirectory() as tmpdirname:
        fname = f"{tmpdirname}/test.step"
        airplane = asb.Airplane(
            wings=[w("FrontWing", 1, 0), w("BackWing", 3, 5)],
            fuselages=[f("Fuselage", 0)],
        )
        airplane.export_cadquery_geometry(fname, split_leading_edge=False)
        step_file = open(fname).read()
        assert "'FrontWing'" in step_file
        assert "'BackWing'" in step_file
        assert "'Fuselage'" in step_file


def test_cadquery_kulfan_airfoil() -> None:
    """
    A wing of KulfanAirfoils gives the same CAD solid as one of the equivalent coordinate
    Airfoils. (Regression test for issue #192.)
    """
    pytest.importorskip("cadquery")

    def volume(airfoil: asb.Airfoil) -> float:
        wing = asb.Wing(
            xsecs=[
                asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in (0, 1)
            ]
        )
        assembly = asb.Airplane(wings=[wing]).generate_cadquery_geometry()
        return assembly.children[0].obj.Volume()

    sharp = asb.KulfanAirfoil("naca2412").set_TE_thickness(0)
    assert volume(sharp) == pytest.approx(volume(sharp.to_airfoil()), rel=1e-6)


def count_open_edges(solid) -> int:
    """
    Tessellates a CAD solid through an STL file, and counts the edges that are not shared by
    exactly two triangles.
    """
    trimesh = pytest.importorskip("trimesh")
    with tempfile.TemporaryDirectory() as tmpdirname:
        solid.exportStl(f"{tmpdirname}/solid.stl")
        mesh = trimesh.load(f"{tmpdirname}/solid.stl")
    _, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    return int(np.sum(counts != 2))


def make_wing(*xsecs, **kwargs) -> asb.Wing:
    """
    Creates a wing from (xyz_le, chord, twist, airfoil) tuples.
    """
    return asb.Wing(
        xsecs=[
            asb.WingXSec(xyz_le=xyz_le, chord=chord, twist=twist, airfoil=airfoil)
            for xyz_le, chord, twist, airfoil in xsecs
        ],
        **kwargs,
    )


naca4412 = asb.Airfoil("naca4412")
naca0018 = asb.Airfoil("naca0018")
sd7037 = asb.Airfoil("sd7037")
s1223 = asb.Airfoil("s1223")

wings = {
    "straight": make_wing(([0, 0, 0], 1, 0, naca4412), ([0, 2, 0], 1, 0, naca4412)),
    "twist_taper_sweep": make_wing(
        ([0, 0, 0], 1, 3, naca4412), ([0.3, 2, 0], 0.5, -5, naca4412)
    ),
    "dihedral_mixed_airfoils": make_wing(
        ([0, 0, 0], 0.2, 5, s1223),
        ([0.02, 1, 0.1], 0.12, -2, sd7037),
        ([0.05, 1.4, 0.4], 0.08, -5, naca0018),
        symmetric=True,
    ),
    "winglet": make_wing(
        ([0, 0, 0], 1, 0, naca0018),
        ([0, 2, 0], 1, 0, naca0018),
        ([0, 2, 2], 1, 0, naca0018),
    ),
    "pointed_tips": make_wing(
        ([0.5, -1, 0], 0, 0, naca0018),
        ([0, 0, 0], 1, 0, naca0018),
        ([0.5, 1, 0], 0, 0, naca0018),
    ),
    "blunt_trailing_edge": make_wing(
        ([0, 0, 0], 1, 0, sd7037.set_TE_thickness(0.02)),
        ([0.1, 1, 0], 0.7, 2, sd7037.set_TE_thickness(0.02)),
    ),
}


@pytest.mark.parametrize("wing", wings.values(), ids=wings.keys())
def test_cadquery_wings_are_valid_closed_solids(wing: asb.Wing) -> None:
    """
    Every wing is a valid and closed solid. Its volume matches that of the surface mesh, which
    is made independently of the CAD library, within 1.5%. (The mesh is slightly smaller, as it
    has flat facets; it also has no minimum trailing-edge thickness.)
    """
    pytest.importorskip("cadquery")
    trimesh = pytest.importorskip("trimesh")

    parts = (
        asb.Airplane(wings=[wing], s_ref=1, c_ref=1, b_ref=1)
        .generate_cadquery_geometry()
        .children
    )
    assert len(parts) == (2 if wing.symmetric else 1)

    points, faces = wing.mesh_body(method="tri", mesh_symmetric=False)
    mesh = trimesh.Trimesh(1000 * points, faces)
    for part in parts:
        assert part.obj.ShapeType() == "Solid"
        assert part.obj.isValid()
        assert part.obj.Volume() == pytest.approx(abs(mesh.volume), rel=0.015)
        assert count_open_edges(part.obj) == 0


def test_cadquery_deflected_control_surfaces() -> None:
    """
    The control surfaces of the exported wing have their deflections, opposite on the two sides for an
    aileron. The parts of the wing with different deflections are separate, valid solids.
    """
    pytest.importorskip("cadquery")
    wing = make_wing(
        ([0, 0, 0], 1, 0, naca0018),
        ([0, 1, 0], 1, 0, naca0018),
        ([0, 2, 0], 1, 0, naca0018),
        symmetric=True,
    )
    wing.xsecs[1].control_surfaces = [
        asb.ControlSurface(name="aileron", symmetric=False, deflection=20)
    ]
    right, left = asb.Airplane(wings=[wing]).generate_cadquery_geometry().children

    z_limits = []
    for part, y in [(right, 1.5), (left, -1.5)]:
        assert part.obj.isValid()
        assert len(part.obj.Solids()) == 2
        assert part.obj.Volume() / 1e9 == pytest.approx(wing.volume() / 2, rel=0.03)
        for solid in part.obj.Solids():
            assert solid.isValid()
            if np.abs(solid.Center().y / 1000 - y) < 0.1:
                trailing_edge = max(solid.Vertices(), key=lambda v: v.X)
                z_limits.append(trailing_edge.Z / 1000)

    ### The trailing edge moves by about 25% chord * sin(20 deg)
    assert z_limits == pytest.approx([-0.0855, 0.0855], abs=0.01)


def test_cadquery_control_surface_that_points_forward() -> None:
    """The deflected wing used to shrink to almost nothing if its trailing edge was ahead of its nose."""
    pytest.importorskip("cadquery")
    airfoil = asb.Airfoil("naca0012")
    surface = asb.ControlSurface(hinge_point=0.05, deflection=120)
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec(chord=1, airfoil=airfoil, control_surfaces=[surface]),
            asb.WingXSec(xyz_le=[0, 1, 0], chord=0.8, airfoil=airfoil),
        ]
    )
    (part,) = asb.Airplane(wings=[wing]).generate_cadquery_geometry().children
    assert part.obj.isValid()
    assert part.obj.Volume() / 1e9 == pytest.approx(wing.volume(), rel=0.1)


def test_cadquery_step_file_contains_solids(tmp_path) -> None:
    """
    A wing is still a valid solid, with the same volume, after it is read back from a STEP file.
    """
    cq = pytest.importorskip("cadquery")
    airplane = asb.Airplane(wings=[wings["twist_taper_sweep"]])
    filename = str(tmp_path / "airplane.step")
    airplane.export_cadquery_geometry(filename)

    (solid,) = cq.importers.importStep(filename).solids().vals()
    assert solid.isValid()
    assert solid.Volume() == pytest.approx(
        airplane.generate_cadquery_geometry().children[0].obj.Volume()
    )


@pytest.mark.parametrize(
    "normal",
    [[1, 0, 0], [0.8, 0.6, 0], [0, 1, 0], [0.6, 0, 0.8], [0, 0, 1], [0, 0, -1]],
)
def test_cadquery_tilted_cylinders(normal: list[float]) -> None:
    """
    A cylindrical fuselage and a cylindrical propulsor have the volume, wetted area, and
    position of the closed form (pi * r^2 * L, and 2 * pi * r * L) in every direction.
    """
    pytest.importorskip("cadquery")
    radius, length = 0.5, 3
    normal = np.array(normal)
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=x * normal, xyz_normal=normal, radius=radius)
            for x in (0, length)
        ]
    )
    propulsor = asb.Propulsor(xyz_normal=normal, radius=radius, length=length)
    airplane = asb.Airplane(
        fuselages=[fuselage], propulsors=[propulsor], s_ref=1, c_ref=1, b_ref=1
    )
    volume = np.pi * radius**2 * length

    assert fuselage.volume() == pytest.approx(volume)
    assert fuselage.area_wetted() == pytest.approx(
        2 * np.pi * radius * length, rel=0.002
    )
    for part in airplane.generate_cadquery_geometry().children:
        assert part.obj.isValid()
        assert part.obj.Volume() / 1e9 == pytest.approx(volume, rel=0.001)
        assert np.array(part.obj.Center().toTuple()) / 1e3 == pytest.approx(
            length / 2 * normal, abs=1e-3
        )


def test_cadquery_propulsor_disks() -> None:
    """
    A propulsor without a length becomes a circular face.
    """
    pytest.importorskip("cadquery")
    propulsors = [
        asb.Propulsor(name="Rotor", xyz_c=[1, y, 2], xyz_normal=[0, 0, 1], radius=0.3)
        for y in (-1, 1)
    ]
    airplane = asb.Airplane(propulsors=propulsors, s_ref=1, c_ref=1, b_ref=1)
    parts = airplane.generate_cadquery_geometry().children
    assert [part.name for part in parts] == ["Rotor", "Rotor_1"]
    for propulsor, part in zip(propulsors, parts):
        assert part.obj.Area() / 1e6 == pytest.approx(propulsor.xsec_area())
        assert np.array(part.obj.Center().toTuple()) / 1e3 == pytest.approx(
            propulsor.xyz_c
        )


if __name__ == "__main__":
    test_cadquery_export()
