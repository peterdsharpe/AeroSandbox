"""
Tests of the CAD export. The first one of these in each process takes some seconds, to import CadQuery.
"""

from typing import TYPE_CHECKING

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

if TYPE_CHECKING:
    import cadquery


def shape_of(part) -> "cadquery.Shape":
    """The solid of a part of `Airplane.generate_cadquery_geometry()`."""
    from cadquery import Shape

    assert isinstance(part.obj, Shape)
    return part.obj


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
        return shape_of(assembly.children[0]).Volume()

    sharp = asb.KulfanAirfoil("naca2412").set_TE_thickness(0)
    assert volume(sharp) == pytest.approx(volume(sharp.to_airfoil()), rel=1e-6)


def count_open_edges(solid, folder) -> int:
    """
    Tessellates a CAD solid (coarsely) through an STL file, and counts the edges that are not shared by
    exactly two triangles, of those with three corners: at a point where a loft ends (a pointed tip), OpenCASCADE's
    tessellation has triangles with two corners there, as for its own cones.
    """
    trimesh = pytest.importorskip("trimesh")
    path = str(folder / "solid.stl")
    solid.exportStl(path, tolerance=1, angularTolerance=0.5, parallel=False)
    mesh = trimesh.load_mesh(path)
    faces = mesh.faces[[len(set(face)) == 3 for face in mesh.faces]]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts != 2))


def make_wing(*xsecs, **kwargs) -> asb.Wing:
    """
    Creates a wing from (xyz_le, chord, twist, airfoil) tuples.
    """
    return asb.Wing(
        xsecs=[
            asb.WingXSec(xyz_le=xyz_le, chord=chord, twist_deg=twist, airfoil=airfoil)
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
def test_cadquery_wings_are_valid_closed_solids(wing: asb.Wing, tmp_path) -> None:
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
        assert shape_of(part).ShapeType() == "Solid"
        assert shape_of(part).isValid()
        assert shape_of(part).Volume() == pytest.approx(abs(mesh.volume), rel=0.015)
        assert count_open_edges(shape_of(part), tmp_path) == 0


def test_cadquery_corners() -> None:
    """
    Flat plates, diamond airfoils, and boxy or diamond-shaped fuselages keep their corners, also in a loft to a smooth
    airfoil. Before, one smooth curve went around them: this plate was 28% thick instead of 4%. The wings are the surface
    at the same x/c, also where the plate's nose, a line between two points, meets the diamond's, a point (their CAD was
    1.4% more, the loft of OpenCASCADE); the diamond's sharp trailing edge is thickened to 0.1% of the chord.
    """
    pytest.importorskip("cadquery")
    plate = asb.Airfoil(
        "plate", coordinates=[[1, 0.02], [0, 0.02], [0, -0.02], [1, -0.02]]
    )
    diamond = asb.Airfoil(
        "diamond", coordinates=[[1, 0], [0.6, 0.1], [0, 0], [0.6, -0.1], [1, 0]]
    )
    ends = [(plate, plate), (diamond, plate), (naca4412, plate)]
    airplane = asb.Airplane(
        wings=[
            make_wing(([0, 0, 0], 1, 0, a), ([0, 2, 0], 0.5, 0, b)) for a, b in ends
        ],
        fuselages=[
            asb.Fuselage(
                xsecs=[
                    asb.FuselageXSec([x, 0, 0], width=1, height=0.6, shape=shape)
                    for x in (0, 2)
                ]
            )
            for shape in (1, 100)
        ],
    )
    parts = [shape_of(part) for part in airplane.generate_cadquery_geometry().children]
    assert all(part.isValid() for part in parts)
    from aerosandbox.geometry._cad import adaptive_volume

    thickened = [wing.copy() for wing in airplane.wings]  # As the CAD thickens them
    for xsec in (x for wing in thickened for x in wing.xsecs):
        xsec.airfoil = xsec.airfoil.set_TE_thickness(0.001) if xsec.airfoil.TE_thickness < 0.001 else xsec.airfoil
    wings = [adaptive_volume(part) / 1e9 for part in parts[:3]]
    assert wings == pytest.approx([wing.volume() for wing in thickened], rel=1e-8)
    assert [part.Volume() / 1e9 for part in parts] == pytest.approx(
        [
            part.mass_properties(density=1).mass
            for part in (*airplane.wings, *airplane.fuselages)
        ],
        rel=0.015,
    )
    assert [len(part.Faces()) for part in parts] == [6, 8, 6, 6, 6]
    assert parts[0].BoundingBox().zlen == pytest.approx(40)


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
        asb.ControlSurface(name="aileron", symmetric=False, deflection_deg=20)
    ]
    right, left = asb.Airplane(wings=[wing]).generate_cadquery_geometry().children

    z_limits = []
    for part, y in [(right, 1.5), (left, -1.5)]:
        assert shape_of(part).isValid()
        assert len(shape_of(part).Solids()) == 2
        assert shape_of(part).Volume() / 1e9 == pytest.approx(wing.volume() / 2, rel=0.03)
        for solid in shape_of(part).Solids():
            assert solid.isValid()
            if np.abs(solid.Center().y / 1000 - y) < 0.1:
                trailing_edge = max(solid.Vertices(), key=lambda v: v.X)
                z_limits.append(trailing_edge.Z / 1000)

    ### The trailing edge moves by about 25% chord * sin(20 deg)
    assert z_limits == pytest.approx([-0.0855, 0.0855], abs=0.01)


def test_cadquery_control_surface_that_points_forward() -> None:
    """The deflected wing used to shrink to almost nothing if its trailing edge was ahead of its nose."""
    pytest.importorskip("cadquery")
    from aerosandbox.geometry._cad import adaptive_volume

    airfoil = asb.Airfoil("naca0012")
    surface = asb.ControlSurface(hinge_point=0.05, deflection_deg=120)
    wing = asb.Wing(
        xsecs=[
            asb.WingXSec(chord=1, airfoil=airfoil, control_surfaces=[surface]),
            asb.WingXSec(xyz_le=[0, 1, 0], chord=0.8, airfoil=airfoil),
        ]
    )
    (part,) = asb.Airplane(wings=[wing]).generate_cadquery_geometry().children
    assert shape_of(part).isValid()
    assert adaptive_volume(shape_of(part)) / 1e9 == pytest.approx(wing.volume(), rel=0.1)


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
    direction = np.array(normal)
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=x * direction, xyz_normal=direction, radius=radius)
            for x in (0, length)
        ]
    )
    propulsor = asb.Propulsor(xyz_normal=direction, radius=radius, length=length)
    airplane = asb.Airplane(
        fuselages=[fuselage], propulsors=[propulsor], s_ref=1, c_ref=1, b_ref=1
    )
    volume = np.pi * radius**2 * length

    assert fuselage.volume() == pytest.approx(volume)
    assert fuselage.area_wetted() == pytest.approx(
        2 * np.pi * radius * length, rel=0.002
    )
    for part in airplane.generate_cadquery_geometry().children:
        assert shape_of(part).isValid()
        assert shape_of(part).Volume() / 1e9 == pytest.approx(volume, rel=0.001)
        assert np.array(shape_of(part).Center().toTuple()) / 1e3 == pytest.approx(
            length / 2 * direction, abs=1e-3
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
        assert shape_of(part).Area() / 1e6 == pytest.approx(propulsor.xsec_area())
        assert np.array(shape_of(part).Center().toTuple()) / 1e3 == pytest.approx(
            propulsor.xyz_c
        )


@pytest.mark.parametrize("split_leading_edge", [True, False])
def test_cadquery_step_file(tmp_path, split_leading_edge) -> None:
    """
    A STEP file has the names of all components, and valid solids with the size of the originals.
    """
    cq = pytest.importorskip("cadquery")
    fuselage = asb.Fuselage(
        name="Pod",
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r)
            for x, r in [(0, 0), (1, 0.4), (2, 0.4), (4, 0.1)]
        ],
    )
    wing = make_wing(
        ([1, 0, 0], 0.5, 5, naca4412),
        ([1.2, 2, 0], 0.4, 0, naca4412),
        symmetric=True,
        name="Front wing",
    )
    airplane = asb.Airplane(wings=[wing], fuselages=[fuselage])
    path = tmp_path / "airplane.step"
    airplane.export_cadquery_geometry(str(path), split_leading_edge=split_leading_edge)

    for name in ("Front wing", "Front wing_1", "Pod"):
        assert f"'{name}'" in path.read_text()
    solids = cq.importers.importStep(str(path)).solids().vals()
    assert all(solid.isValid() for solid in solids)  # ty: ignore[missing-union-attribute]  # cadquery types `vals()` as any of its kinds of objects

    ### From mm to m. The volumes are not checked for single splines; and of splines, they are by `adaptive_volume()`:
    ### OpenCASCADE's own integration, with few points, gives 25% less for a wing, and 8% more for this fuselage.
    tips = sum(xsec.xsec_area() for xsec in wing.xsecs)
    half = wing.area("wetted") / 2 + tips
    areas = sorted(solid.Area() / 1e6 for solid in solids)  # ty: ignore[missing-union-attribute]  # As above
    assert areas == pytest.approx(
        [half, half, fuselage.area_wetted() + fuselage.area_base()], rel=5e-3
    )
    if split_leading_edge:
        from aerosandbox.geometry._cad import adaptive_volume

        volumes = sorted(adaptive_volume(solid) / 1e9 for solid in solids)  # ty: ignore[invalid-argument-type]  # As above
        half = wing.volume() / 2
        assert volumes == pytest.approx([half, half, fuselage.volume()], rel=5e-3)


def test_cadquery_export_to_a_path(tmp_path) -> None:
    """The type hint of `filename` is `Path | str`, as for all other exports."""
    pytest.importorskip("cadquery")
    airplane = asb.Airplane(wings=[wings["straight"]])
    airplane.export_cadquery_geometry(tmp_path / "airplane.step")


def test_cadquery_fuselage_pieces_between_shapes() -> None:
    """
    The pieces of a fuselage between two shapes blend both superellipses (see `FuselageXSec._blend`): their CAD runs
    through points of that outline, so within 1e-5 m of the whole's surface along its edges (its splines between
    points 1 degree apart), where the superellipses through their corners, as before, are 7.5e-5 m off (in OpenCASCADE's
    loft, before, 7.6e-3 m).
    """
    pytest.importorskip("cadquery")
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[0.5, 0, 0], width=0.8, height=0.5, shape=1.5),
            asb.FuselageXSec(xyz_c=[2, 0, 0.1], width=1.2, height=0.9, shape=8),
        ]
    )
    pieces = fuselage.subdivide_sections(4)
    fitted = pieces.copy()
    for xsec in fitted.xsecs:
        xsec.shape = xsec.shape  # A superellipse
    gaps = []
    for part in (pieces, fitted):
        (solid,) = asb.Airplane(fuselages=[part]).generate_cadquery_geometry().children
        solid = shape_of(solid)
        assert solid.isValid()
        edge_points = np.array(
            [edge.positionAt(t).toTuple() for edge in solid.Edges() for t in np.linspace(0, 1, 9)]
        ) / 1000
        gaps.append(np.abs(fuselage.signed_distance(edge_points)).max())
    assert gaps[0] < 1e-5
    assert gaps[1] == pytest.approx(7.5e-5, rel=0.1)


@pytest.mark.parametrize(
    "name",
    ["pointed ends", "flat ends, two shapes", "a point and a star", "tilted", "smooth", "pieces between shapes"],
)
def test_cadquery_fuselage_is_its_surface(name) -> None:
    """
    The CAD of a fuselage is its surface: one B-spline surface for each piece of the outlines, ruled between the
    curves of the cross-sections at the same angle, so a valid solid of the volume of `volume()` (of a smooth loft,
    that of its straight pieces, which the CAD is built of), within the splines' error (measured: 2e-6 to 2e-5). Before,
    it was OpenCASCADE's loft, which joined the outlines by its own parameter: from -0.6% (tilted) to -17% (smooth) of
    the volume.
    """
    pytest.importorskip("cadquery")
    from aerosandbox.geometry._cad import adaptive_volume, fuselage_surface
    from aerosandbox.geometry._loft import PIECES

    F = asb.FuselageXSec
    fuselages = {
        "pointed ends": [F([0, 0, 0], radius=0), F([1, 0, 0.1], width=1.0, height=0.6, shape=3),
                         F([2.5, 0, 0.1], width=0.8, height=0.9, shape=1.2), F([3, 0, 0.2], radius=0)],
        "flat ends, two shapes": [F([0.5, 0, 0], width=0.8, height=0.5, shape=1.5), F([2, 0, 0.1], width=1.2, height=0.9, shape=8)],
        "a point and a star": [F([0, 0, 0], radius=0), F([0.5, 0, 0], width=0.5, height=0.4, shape=0.7),
                               F([1.5, 0, 0], width=0.8, height=0.7, shape=10)],
        "tilted": [F([0, 0, 0], [1, 0.2, 0.1], width=0.6, height=0.4, shape=2.5),
                   F([2, 0.3, 0.2], [1, 0.2, 0.1], width=0.5, height=0.5, shape=5)],
        "smooth": [F([0, 0, 0], radius=0), F([0.6, 0, 0.05], radius=0.3), F([2, 0, 0.1], width=0.7, height=0.5, shape=3),
                   F([3, 0, 0.3], radius=0.05)],
    }
    if name == "pieces between shapes":
        fuselage = asb.Fuselage(xsecs=fuselages["flat ends, two shapes"]).subdivide_sections(3)
    else:
        fuselage = asb.Fuselage(xsecs=fuselages[name], loft="smooth" if name == "smooth" else "straight")
    (solid,) = fuselage_surface(fuselage).solids
    assert solid.isValid() and len(solid.Solids()) == 1
    reference = fuselage.subdivide_sections(PIECES) if name == "smooth" else fuselage
    assert adaptive_volume(solid, 1e-9) / 1e9 == pytest.approx(reference.volume(), rel=3e-5)
