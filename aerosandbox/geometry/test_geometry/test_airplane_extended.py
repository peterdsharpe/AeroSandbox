import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.geometry import (
    Airfoil,
    Airplane,
    Wing,
    WingXSec,
    Fuselage,
    FuselageXSec,
    Propulsor,
)
import pytest


def test_airplane_initialization_empty():
    """Test that creating an airplane with no components raises error."""
    with pytest.raises(ValueError):
        Airplane()


def test_airplane_initialization_with_name():
    """Test creating an airplane with a custom name and explicit reference values."""
    airplane = Airplane(name="TestPlane", s_ref=10, c_ref=1, b_ref=10)

    assert airplane.name == "TestPlane"
    assert airplane.s_ref == 10


def test_airplane_with_single_wing():
    """Test airplane with one wing, checking reference values."""
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 1, 0], chord=0.5),
        ]
    )

    airplane = Airplane(wings=[wing])

    ### Should auto-compute s_ref from wing area
    assert airplane.s_ref > 0
    assert airplane.c_ref > 0
    assert airplane.b_ref > 0


def test_airplane_with_multiple_wings():
    """Test airplane with multiple wings."""
    wing1 = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 1, 0], chord=0.5),
        ]
    )
    wing2 = Wing(
        xsecs=[
            WingXSec(xyz_le=[3, 0, 0], chord=0.5),
            WingXSec(xyz_le=[3, 0.5, 0], chord=0.25),
        ]
    )

    airplane = Airplane(wings=[wing1, wing2])

    assert len(airplane.wings) == 2
    ### Reference values should come from first wing
    assert airplane.s_ref == wing1.area()


def test_airplane_with_fuselage():
    """Test airplane with fuselage."""
    fuselage = Fuselage(
        xsecs=[
            FuselageXSec(xyz_c=[0, 0, 0], radius=0.5),
            FuselageXSec(xyz_c=[5, 0, 0], radius=0.5),
        ]
    )

    airplane = Airplane(fuselages=[fuselage])

    assert len(airplane.fuselages) == 1


def test_airplane_with_wing_and_fuselage():
    """Test airplane with both wing and fuselage."""
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 1, 0], chord=0.5),
        ]
    )
    fuselage = Fuselage(
        xsecs=[
            FuselageXSec(xyz_c=[0, 0, 0], radius=0.5),
            FuselageXSec(xyz_c=[5, 0, 0], radius=0.5),
        ]
    )

    airplane = Airplane(wings=[wing], fuselages=[fuselage])

    assert len(airplane.wings) == 1
    assert len(airplane.fuselages) == 1


def test_airplane_custom_reference_values():
    """Test airplane with custom reference values."""
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 1, 0], chord=0.5),
        ]
    )

    s_ref_custom = 10.0
    c_ref_custom = 2.0
    b_ref_custom = 5.0

    airplane = Airplane(
        wings=[wing], s_ref=s_ref_custom, c_ref=c_ref_custom, b_ref=b_ref_custom
    )

    assert airplane.s_ref == s_ref_custom
    assert airplane.c_ref == c_ref_custom
    assert airplane.b_ref == b_ref_custom


def test_airplane_custom_xyz_ref():
    """Test airplane with custom reference point."""
    xyz_ref_custom = [1.5, 0.0, 0.2]

    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 1, 0], chord=0.5),
        ]
    )

    airplane = Airplane(wings=[wing], xyz_ref=xyz_ref_custom)

    assert np.allclose(airplane.xyz_ref, xyz_ref_custom)


def test_airplane_analysis_specific_options():
    """Test airplane with analysis-specific options."""
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 1, 0], chord=0.5),
        ]
    )

    options = {asb.AeroBuildup: {"include_wave_drag": False}}

    airplane = Airplane(wings=[wing], analysis_specific_options=options)

    assert asb.AeroBuildup in airplane.analysis_specific_options
    assert not airplane.analysis_specific_options[asb.AeroBuildup]["include_wave_drag"]


def test_airplane_no_wings_no_fuselages_raises_error():
    """Test that airplane with no wings or fuselages raises error for reference values."""
    with pytest.raises(ValueError):
        Airplane()  ### Should raise ValueError for missing s_ref


def test_airplane_fuselage_only_reference_values():
    """Test that airplane with only fuselage uses fuselage for reference values."""
    fuselage = Fuselage(
        xsecs=[
            FuselageXSec(xyz_c=[0, 0, 0], radius=0.5),
            FuselageXSec(xyz_c=[5, 0, 0], radius=0.5),
        ]
    )

    airplane = Airplane(fuselages=[fuselage])

    ### Should use fuselage properties for reference
    assert airplane.s_ref > 0
    assert airplane.c_ref > 0


def test_airplane_with_propulsors():
    """Test airplane with propulsors."""
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 1, 0], chord=0.5),
        ]
    )
    propulsor = Propulsor(xyz_c=[0.5, 0, 0], radius=0.1)

    airplane = Airplane(wings=[wing], propulsors=[propulsor])

    assert len(airplane.propulsors) == 1


def test_airplane_wing_span_computation():
    """Test that wing span is correctly used for b_ref."""
    wing = Wing(
        symmetric=False,  ### Asymmetric wing
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 4, 0], chord=1.0),
        ],
    )

    airplane = Airplane(wings=[wing])

    ### b_ref should match the wing span
    assert np.isclose(airplane.b_ref, wing.span())


def test_airplane_wing_area_computation():
    """Test that wing area is correctly used for s_ref."""
    wing = Wing(
        symmetric=False,
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 2, 0], chord=1.0),
        ],
    )

    airplane = Airplane(wings=[wing])

    ### Should match wing area
    assert np.isclose(airplane.s_ref, wing.area())


def test_airplane_mac_computation():
    """Test that mean aerodynamic chord is correctly computed."""
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=2.0),
            WingXSec(xyz_le=[0, 4, 0], chord=1.0),
        ]
    )

    airplane = Airplane(wings=[wing])

    ### Should match wing MAC
    assert np.isclose(airplane.c_ref, wing.mean_aerodynamic_chord())


def test_airplane_empty_analysis_options():
    """Test airplane with empty analysis options."""
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 1, 0], chord=0.5),
        ]
    )

    airplane = Airplane(wings=[wing], analysis_specific_options={})

    assert airplane.analysis_specific_options == {}


def test_airplane_multiple_analysis_options():
    """Test airplane with multiple analysis-specific options."""
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 1, 0], chord=0.5),
        ]
    )

    options = {
        asb.AeroBuildup: {"include_wave_drag": True, "fuselage_lift_carry_over": 0.8},
        "custom_analysis": {"param1": 42},
    }

    airplane = Airplane(wings=[wing], analysis_specific_options=options)

    assert len(airplane.analysis_specific_options) == 2
    assert airplane.analysis_specific_options[asb.AeroBuildup]["include_wave_drag"]


def test_airplane_realistic_configuration():
    """Test a realistic airplane configuration."""
    ### Main wing
    main_wing = Wing(
        name="Main Wing",
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.5),
            WingXSec(xyz_le=[0.2, 5, 0], chord=0.8),
        ],
    )

    ### Horizontal stabilizer
    h_stab = Wing(
        name="H-Stab",
        xsecs=[
            WingXSec(xyz_le=[8, 0, 0], chord=0.6),
            WingXSec(xyz_le=[8.1, 1.5, 0], chord=0.4),
        ],
    )

    ### Fuselage
    fuselage = Fuselage(
        name="Fuselage",
        xsecs=[
            FuselageXSec(xyz_c=[0, 0, 0], radius=0.3),
            FuselageXSec(xyz_c=[5, 0, 0], radius=0.4),
            FuselageXSec(xyz_c=[10, 0, 0], radius=0.2),
        ],
    )

    airplane = Airplane(
        name="Conventional Aircraft",
        wings=[main_wing, h_stab],
        fuselages=[fuselage],
        xyz_ref=[5, 0, 0],
    )

    assert airplane.name == "Conventional Aircraft"
    assert len(airplane.wings) == 2
    assert len(airplane.fuselages) == 1
    assert airplane.s_ref > 0
    assert airplane.c_ref > 0
    assert airplane.b_ref > 0


def test_airplane_symmetric_wing():
    """Test airplane with symmetric wing."""
    wing = Wing(
        symmetric=True,
        xsecs=[
            WingXSec(xyz_le=[0, 0, 0], chord=1.0),
            WingXSec(xyz_le=[0, 2, 0], chord=0.5),
        ],
    )

    airplane = Airplane(wings=[wing])

    ### Symmetric wing should have doubled area
    expected_area = wing.area()
    assert np.isclose(airplane.s_ref, expected_area)


def test_export_XFLR_is_deprecated(monkeypatch):
    monkeypatch.setattr(asb.Airplane, "export_XFLR5_xml", lambda self: "xml")
    with pytest.warns(DeprecationWarning, match="export_XFLR5_xml") as record:
        assert asb.Airplane(s_ref=1, c_ref=1, b_ref=1).export_XFLR() == "xml"
    assert record[0].filename == __file__  # Python only shows it if it is in user code


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def rebuild_wing_as_XFLR5_does(wing_xml) -> np.ndarray:
    """
    Computes the leading- and trailing-edge points of a wing in an XFLR5 file, by the rules in the
    source code of XFLR5 v6 (`Wing::createSurfaces()` in wing.cpp, `Surface::setTwist()` in
    surface.cpp, and `Plane::createSurfaces()` in plane.cpp).

    Returns
    -------
    np.ndarray
        For each cross-section of the right half (or of a single fin), the leading- and
        trailing-edge points in geometry axes; shape (n, 2, 3).
    """
    tags = {element.tag: element.text for element in wing_xml}
    position = np.array([float(x) for x in tags["Position"].split(",")])
    is_fin = tags["isFin"] == "true"
    is_double_fin = tags["isDoubleFin"] == "true"
    assert tags["isSymFin"] == "false"

    sections = [
        {element.tag: element.text for element in section}
        for section in wing_xml.find("Sections")
    ]

    def get(key):
        return np.array([float(section[key]) for section in sections])

    ### Chain the sections along the span; each one is a flat panel, rotated by its dihedral
    side = -1 if is_fin and not is_double_fin else 1  # A single fin is a left surface
    dihedrals = get("Dihedral")[:-1]
    lengths = np.diff(get("y_position"))
    y0 = 0 if is_fin else get("y_position")[0]
    y = side * (y0 + np.concatenate([[0], np.cumsum(lengths * np.cosd(dihedrals))]))
    z = np.concatenate([[0], np.cumsum(lengths * np.sind(dihedrals))])
    quarter_chords = np.stack([get("xOffset") + get("Chord") / 4, y, z], axis=1)

    ### Twist each cross-section about its quarter-chord point, and an axis that is perpendicular to
    ### the mean normal vector of its neighboring sections. (At the root, `VNSide[0]` is (0, 0, 1).)
    normals = np.stack(
        [0 * dihedrals, -side * np.sind(dihedrals), np.cosd(dihedrals)], axis=1
    )
    points = []
    for i, twist in enumerate(get("Twist")):
        normal = (
            np.sum(normals[i - 1 : i + 1], axis=0) if i > 0 else np.array([0, 0, 1])
        )
        normal = normal / np.linalg.norm(normal)
        rotation = np.rotation_matrix_3D(
            np.radians(twist), np.array([0, normal[2], -normal[1]])
        )
        chord = get("Chord")[i]
        points.append(
            [
                quarter_chords[i] + rotation @ np.array([x * chord, 0, 0])
                for x in (-0.25, 0.75)
            ]
        )
    points = np.array(points)

    ### Fins are turned upright
    if is_double_fin:  # The right fin: +90 degrees about the x-axis
        points = np.stack([points[..., 0], -points[..., 2], points[..., 1]], axis=-1)
    elif is_fin:  # -90 degrees
        points = np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)

    ### Only a double fin uses the y-coordinate of the position
    if not is_double_fin:
        position[1] = 0
    return points + position


@pytest.mark.parametrize("twin_fins", [False, True])
def test_XFLR5_export_geometry(tmp_path, twin_fins):
    """
    XFLR5 rebuilds the same airplane, with dihedral, winglets, twist, and a gap between the wing halves.
    (Before, dihedral made wings smaller, vertical winglets vanished, and twin fins became one fin that
    was mirrored about its root.)
    """
    import xml.etree.ElementTree as ET

    airfoil = Airfoil("naca0012")

    def make_wing(*xsecs, **kwargs):
        return Wing(
            xsecs=[
                WingXSec(xyz_le=xyz_le, chord=chord, twist=twist, airfoil=airfoil)
                for xyz_le, chord, twist in xsecs
            ],
            **kwargs,
        )

    mainwing = make_wing(
        ([0.1, 0.2, 0.3], 1, 4),
        ([0.2, 2, 0.6], 0.8, 1),
        ([0.5, 3, 1.4], 0.5, -3),
        ([0.8, 3, 2], 0.3, 0),  # Vertical winglet
        symmetric=True,
    )
    elevator = make_wing(([4, 0, 0], 0.5, -2), ([4.1, 1, 0], 0.4, -2), symmetric=True)
    if twin_fins:
        fin = make_wing(
            ([4, 1, 0.1], 0.5, 2), ([4.2, 1.2, 0.8], 0.3, 1), symmetric=True
        )
    else:
        # The root has no twist, as XFLR5 always puts its quarter-chord point at y = 0.
        fin = make_wing(([4, 0, 0.1], 0.5, 0), ([4.2, 0.2, 0.8], 0.3, 5))

    xml = Airplane(wings=[mainwing, elevator, fin]).export_XFLR5_xml(
        tmp_path / "airplane.xml", mainwing=mainwing, elevator=elevator, fin=fin
    )
    wing_xmls = ET.fromstring(xml).find("Plane").findall("wing")
    assert (wing_xmls[2].find("isDoubleFin").text == "true") == twin_fins

    for wing, wing_xml in zip([mainwing, elevator, fin], wing_xmls):
        expected = [
            [wing._compute_xyz_of_WingXSec(i, x_nondim=x, z_nondim=0) for x in (0, 1)]
            for i in range(len(wing.xsecs))
        ]
        error = rebuild_wing_as_XFLR5_does(wing_xml) - np.array(expected)
        # XFLR5 twists the root about the y-axis (or z-axis), so with dihedral, its chord line also
        # turns towards the span. All else is the same, such as the incidence of the first panel.
        span = expected[1][0] - expected[0][0]
        span = np.array([0, span[1], span[2]]) / np.linalg.norm(span[1:])
        error[0] -= np.outer(error[0] @ span, span)
        # The twist axes differ slightly: they are parallel to the leading edge here, and to the
        # quarter-chord line in XFLR5 (as seen from the front).
        assert np.allclose(error, 0, atol=1e-3)


def test_XFLR5_export_of_a_vertical_wing_with_twist(tmp_path):
    """XFLR5 cannot twist the root of a vertical wing about its span, except if the wing is the fin."""

    def make_wing(name, *xyz_tip, **kwargs):
        return asb.Wing(
            name=name,
            xsecs=[
                asb.WingXSec([0, 0, 0], twist=1),
                asb.WingXSec([0, *xyz_tip], twist=1),
            ],
            **kwargs,
        )

    main_wing, fin = make_wing("Wing", 2, 0, symmetric=True), make_wing("Fin", 0, 1)
    airplane = asb.Airplane(wings=[main_wing, fin])
    with pytest.raises(ValueError, match="'Fin', as the wing is vertical"):
        airplane.export_XFLR5_xml(tmp_path / "airplane.xml")
    airplane.export_XFLR5_xml(tmp_path / "airplane.xml", mainwing=main_wing, fin=fin)


def test_XFLR5_export_warns_about_wings_that_XFLR5_mirrors(tmp_path):
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=Airfoil("naca0012"))
            for y in (-3, 3)
        ]
    )
    with pytest.warns(UserWarning, match="not symmetric"):
        Airplane(wings=[wing]).export_XFLR5_xml(tmp_path / "airplane.xml")


def test_airplane_aerodynamic_center_uses_chord_fraction():
    """
    Airplane.aerodynamic_center() passes its `chord_fraction` on to the wings.
    """
    wing = Wing(
        symmetric=True,
        xsecs=[
            WingXSec(xyz_le=[0, y, 0], chord=2, airfoil=Airfoil("naca0012"))
            for y in (0, 3)
        ],
    )
    airplane = Airplane(wings=[wing])
    for chord_fraction in [0, 0.25, 1]:
        assert airplane.aerodynamic_center(chord_fraction)[0] == pytest.approx(
            2 * chord_fraction
        )


@pytest.fixture
def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yield plt
    plt.close("all")


def make_airplane_with_rotors(**kwargs) -> Airplane:
    """
    Creates a wing with a span of 2 m, a disk that points up on a boom beyond each wing tip, and a
    cylinder in front.
    """
    return Airplane(
        wings=[
            Wing(
                symmetric=True,
                xsecs=[
                    WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=Airfoil("naca0012"))
                    for y in (0, 1)
                ],
                **kwargs,
            )
        ],
        propulsors=[
            Propulsor(xyz_c=[0.5, y, 0], xyz_normal=[0, 0, 1], radius=0.4)
            for y in (-1.5, 1.5)
        ]
        + [Propulsor(xyz_c=[-0.5, 0, 0], radius=0.2, length=0.3)],
    )


def test_draw_includes_propulsors_and_colors(pyplot):
    """
    Drawings show disks and cylinders, fit them into the limits of the axes, and use the color of
    the wing. `draw()` returns the Matplotlib axis.
    """
    airplane = make_airplane_with_rotors(color="red")

    ax = airplane.draw(backend="matplotlib", show=False, set_equal=False)
    assert ax.get_ylim() == pytest.approx((-1.9, 1.9))
    assert ax.get_xlim()[0] == pytest.approx(-0.8)
    assert len(ax.collections) == 1 + 3
    r, g, b = ax.collections[0].get_facecolor()[0][:3]
    assert r > 0 and g == b == 0  # Red, with shading

    ax = airplane.draw_wireframe(show=False, set_equal=False)
    assert ax.get_ylim() == pytest.approx((-1.9, 1.9))
    assert ax.get_xlim()[0] == pytest.approx(-0.8)


@pytest.mark.parametrize(
    "color", [np.array([1.0, 0, 0]), (1.0, 0, 0), (1.0, 0, 0, 0.5), "r", "#ff0000"]
)
def test_draw_with_every_kind_of_color(pyplot, color):
    """
    Colors may have any format that Matplotlib recognizes, including arrays, in all components.
    """
    airplane = make_airplane_with_rotors(color=color)
    airplane.fuselages = [
        Fuselage(
            xsecs=[FuselageXSec(xyz_c=[x, 0, 0], radius=0.1) for x in (0, 1)],
            color=color,
        )
    ]
    for propulsor in airplane.propulsors:
        propulsor.color = color

    ax = airplane.draw(backend="matplotlib", show=False)
    for collection in ax.collections:
        colors = collection.get_facecolor()
        assert np.all(colors[:, 0] > 0) and np.all(colors[:, 1:3] == 0)
    airplane.draw_three_view(show=False)
    airplane.draw_wireframe(show=False)


def test_draw_airplane_without_wings_and_fuselages(pyplot):
    """
    Airplanes with only propulsors can be drawn.
    """
    airplane = Airplane(
        propulsors=make_airplane_with_rotors().propulsors, s_ref=1, c_ref=1, b_ref=1
    )
    airplane.draw(backend="matplotlib", show=False)
    airplane.draw_three_view(show=False)
    airplane.draw_three_view(style="wireframe", show=False)


@pytest.mark.parametrize("backend", ["pyvista", "trimesh"])
def test_draw_with_mesh_backends_includes_propulsors(backend):
    pytest.importorskip(backend)
    mesh = make_airplane_with_rotors().draw(backend=backend, show=False)
    y_min, y_max = np.array(mesh.bounds).reshape(-1)[
        [2, 3] if backend == "pyvista" else [1, 4]
    ]
    assert (y_min, y_max) == pytest.approx((-1.9, 1.9))


def test_propulsor_mesh_is_closed_and_points_outward():
    trimesh = pytest.importorskip("trimesh")
    from aerosandbox.geometry.airplane import _mesh_propulsor

    propulsor = Propulsor(xyz_normal=[1, 2, 3], radius=0.5, length=2)
    mesh = trimesh.Trimesh(*_mesh_propulsor(propulsor))
    assert mesh.is_watertight
    assert mesh.is_winding_consistent
    assert mesh.volume == pytest.approx(propulsor.volume(), rel=0.01)


def test_draw_three_view_on_larger_grid(pyplot):
    """
    `axs` may have more than 2 rows and columns; the others are left empty.
    """
    _, axs = pyplot.subplots(2, 3, subplot_kw=dict(projection="3d"))
    make_airplane_with_rotors().draw_three_view(axs=axs, show=False)
    assert len(axs[1, 1].collections) > 0
    assert len(axs[0, 2].collections) == 0


def test_draw_shows_control_surface_deflections(pyplot):
    """
    A flap that is deflected down is drawn below the wing, in all drawing styles.
    """
    airplane = make_airplane_with_rotors()
    airplane.propulsors = []
    wing = airplane.wings[0]
    wing.xsecs[0].control_surfaces = [asb.ControlSurface(name="flap", hinge_point=0.7)]

    def get_lowest_points(airplane: Airplane) -> list[float]:
        return [
            draw(show=False, set_equal=False, **kwargs).get_zlim()[0]
            for draw, kwargs in [
                (airplane.draw, dict(backend="matplotlib")),
                (airplane.draw, dict(backend="matplotlib", thin_wings=True)),
                (airplane.draw_wireframe, dict()),
            ]
        ]

    assert min(get_lowest_points(airplane)) > -0.065  # Half the airfoil thickness

    deflected_airplane = airplane.with_control_deflections({"flap": 30})
    assert get_lowest_points(deflected_airplane) == pytest.approx(
        [-0.3 * np.sind(30)] * 3, abs=0.01
    )
