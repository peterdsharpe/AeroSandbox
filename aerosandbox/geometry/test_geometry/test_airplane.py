import functools
import importlib.util
import sys
import warnings
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Scalar
from aerosandbox.geometry import (
    Airfoil,
    Airplane,
    Fuselage,
    FuselageXSec,
    Propulsor,
    Wing,
    WingXSec,
)
from aerosandbox.tools._inspect_tools import codegen


def make_wing(half_span: float, chord: Scalar, **kwargs) -> Wing:
    """Creates a rectangular wing."""
    return Wing(
        xsecs=[
            WingXSec(xyz_le=[0, y, 0], chord=chord, airfoil=Airfoil("naca0012"))
            for y in (0, half_span)
        ],
        **kwargs,
    )


def test_reference_values():
    """
    They are those of the first wing, or else of the first fuselage, seen from above, unless they are given.

    The wing is tapered, has dihedral, and starts 0.5 m from the centerline: each side goes 6 m out and 2.5 m up, so it
    is 6.5 m long. The area and the span follow the dihedral, and both have the gap, the area with the mean geometric
    chord, 1.5 m, so that b_ref^2 / s_ref is the effective aspect ratio. The mean aerodynamic chord is 14/9 m.
    """
    wing = Wing(
        symmetric=True,
        xsecs=[
            WingXSec(xyz_le=xyz_le, chord=chord, airfoil=Airfoil("naca0012"))
            for xyz_le, chord in [([0, 0.5, 0], 2), ([1, 6.5, 2.5], 1)]
        ],
    )
    tail = make_wing(half_span=1, chord=0.5, symmetric=True)
    fuselage = Fuselage(
        xsecs=[FuselageXSec(xyz_c=[x, 0, 0], width=1, height=0.6) for x in (0, 8)]
    )

    def get_references(**kwargs):
        airplane = Airplane(**kwargs)
        return airplane.s_ref, airplane.c_ref, airplane.b_ref

    s_ref, c_ref, b_ref = get_references(wings=[wing, tail], fuselages=[fuselage])
    assert (s_ref, c_ref, b_ref) == pytest.approx((2 * (6.5 + 0.5) * 1.5, 14 / 9, 2 * (6.5 + 0.5)))
    assert b_ref**2 / s_ref == pytest.approx(wing.aspect_ratio("effective"))
    assert get_references(fuselages=[fuselage]) == pytest.approx((8, 8, 1))
    given: dict[str, Any] = dict(s_ref=3, c_ref=2, b_ref=1)
    assert get_references(wings=[wing], **given) == (3, 2, 1)
    assert get_references(**given) == (3, 2, 1)
    for name in given:  # Any that is missing
        some = {key: value for key, value in given.items() if key != name}
        with pytest.raises(ValueError, match=f"`{name}` was not provided"):
            getattr(Airplane(**some), name)
        assert not hasattr(Airplane(**some), name)  # (An `AttributeError` too: it raised the `ValueError`)

    airplane = Airplane(wings=[wing])
    assert airplane.name == "Untitled"
    assert np.all(airplane.xyz_ref == 0) and len(airplane.xyz_ref) == 3
    assert airplane.fuselages == airplane.propulsors == ()


def test_reference_values_follow_the_main_wing(tmp_path):
    """They used to be computed once, from the first wing, even if that was the tail."""
    tail = make_wing(half_span=1, chord=0.5, symmetric=True, name="Tail")
    wing = make_wing(half_span=5, chord=1, symmetric=True, name="Wing")
    with pytest.warns(UserWarning, match="main_wing='Wing'") as record:
        assert Airplane(wings=[tail, wing]).s_ref == pytest.approx(1)
        Airplane(wings=[tail, wing], s_ref=10, b_ref=10)
    assert "(area, chord, span)" in str(record[0].message)
    assert "(chord)" in str(record[1].message)
    with pytest.warns(UserWarning) as from_file:
        path = tmp_path / "airplane.xml"
        Airplane(wings=[tail, wing], main_wing="Tail").export_XFLR5_xml(path)
        Airplane.from_XFLR5(path)
    assert "'Tail', gives the reference" in str(from_file[-1].message)
    assert {w.filename for w in [*record, from_file[-1]]} == {__file__}
    with pytest.warns(UserWarning, match="Give each wing a name"):
        Airplane(wings=[make_wing(1, 1), make_wing(5, 1)])
    for name in ("Fin", "Wing"):
        with pytest.raises(ValueError, match=r"one wing.*\['Tail', 'Wing', 'Wing'\]"):
            Airplane(wings=[tail, wing, wing], main_wing=name)
    # The wing itself, of which the airplane keeps the name
    assert Airplane(wings=[tail, wing], main_wing=wing).main_wing == "Wing"
    with pytest.raises(ValueError, match=r"one wing.*\['Tail'\]"):
        Airplane(wings=[tail], main_wing=wing)
    with pytest.raises(ValueError, match=r"keeps its main wing by its name.*2 of its wings are named 'Untitled'\. Give each"):
        Airplane(wings=[make_wing(1, 1), big := make_wing(5, 1)], main_wing=big)  # Two, left "Untitled"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        airplane = Airplane(wings=[tail, wing], main_wing="Wing", c_ref=3)
        # A NumPy array of wings, which 4.x took
        assert Airplane(wings=np.array([wing, tail])).s_ref == pytest.approx(10)  # ty: ignore[invalid-argument-type]  # On purpose
        assert {"s_ref", "c_ref", "b_ref"} < set(dir(Airplane(wings=[wing])))
        Airplane(wings=[tail, wing], s_ref=1, c_ref=1, b_ref=1)
        Airplane(wings=[wing, wing.translate([1, 0, 0])])
        chord = asb.Opti().variable(init_guess=1)
        Airplane(wings=[tail, make_wing(half_span=5, chord=chord)], s_ref=chord)
        Airplane(wings=[wing], s_ref=np.ones(2))

    airplane.parts[1] = wing.subdivide_sections(2).deform(xyz_displacements=[0, 0, 0])
    airplane.save(tmp_path / "airplane.asb", verbose=False)
    code, _ = codegen(airplane)
    assert "c_ref=3" in code and "s_ref" not in code
    loaded = asb.load(tmp_path / "airplane.asb", verbose=False)
    assert isinstance(loaded, Airplane)
    for copy in (airplane, airplane.copy(), loaded):
        for xsec in copy.parts[1].xsecs:  # The second wing
            xsec.chord = 2
        assert [copy.s_ref, copy.c_ref, copy.b_ref] == pytest.approx([20, 3, 10])
        copy.s_ref = 7
        op_point = asb.OperatingPoint(velocity=10, alpha_deg=3)
        aero = asb.AeroBuildup(copy, op_point).run()
        qS = op_point.dynamic_pressure() * 7
        assert aero["CL"] == pytest.approx(aero["L"] / qS)
        del copy.s_ref
        assert copy.s_ref == pytest.approx(20)


def test_fixed_references_follow_changes_of_the_main_wing():
    """The analyses' references (`_with_fixed_references()`) are kept while the main wing is numbers: by all of it."""
    airplane = Airplane(wings=[make_wing(half_span=5, chord=1, symmetric=True)], c_ref=3)

    def fixed():
        copy = airplane._with_fixed_references()
        return [copy.s_ref, copy.c_ref, copy.b_ref]

    assert fixed() == fixed() == pytest.approx([10, 3, 10])
    wing = airplane.parts[0]
    wing.xsecs[1].chord = 2
    assert fixed() == pytest.approx([15, 3, 10])
    wing.xsecs[1].xyz_le = [0, 4, 0]
    assert fixed() == pytest.approx([12, 3, 8])
    wing.symmetric = False
    assert fixed() == pytest.approx([6, 3, 4])
    wing.xsecs[1].chord = asb.Opti().variable(init_guess=2)
    assert np.is_symbolic(fixed()[0])

    # Not kept, but right, for wings whose key can't be made: unhashable fixed parts, or a wing that contains itself
    def CL(edit):
        wing = make_wing(half_span=4, chord=1, symmetric=True)
        edit(wing)
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=3)
        return asb.AeroBuildup(Airplane(wings=[wing]), op_point).run()["CL"]

    expected = CL(lambda wing: None)
    assert CL(lambda wing: setattr(wing, "analysis_specific_options", {asb.AVL: {"tags": {1, 2}}})) == expected
    assert CL(lambda wing: setattr(wing.xsecs[1], "wing", wing)) == expected


@pytest.mark.parametrize(
    "package, use",
    [
        ("pyvista", lambda airplane: airplane.draw(backend="pyvista", show=False)),
        ("trimesh", lambda airplane: airplane.draw(backend="trimesh", show=False)),
        ("plotly", lambda airplane: airplane.draw(backend="plotly", show=False)),
        ("cadquery", lambda airplane: airplane.generate_cadquery_geometry()),
        (
            "plotly",
            lambda airplane: airplane.wings[0].xsecs[0].airfoil.draw(backend="plotly"),
        ),
    ],
)
def test_missing_optional_package(monkeypatch, package, use):
    """The error says how to install the optional packages."""
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec(xyz_le=[0, y, 0], airfoil=asb.Airfoil("naca0012"))
                    for y in [0, 1]
                ]
            )
        ]
    )
    for module in [m for m in sys.modules if m.split(".")[0] == package]:
        monkeypatch.setitem(sys.modules, module, None)  # Makes its import fail
    monkeypatch.setitem(sys.modules, package, None)
    for module in ["plotly", "plotly_Figure3D"]:  # Import these again
        monkeypatch.delitem(
            sys.modules, f"aerosandbox.visualization.{module}", raising=False
        )

    with pytest.raises(ModuleNotFoundError, match=package) as error:
        use(airplane)
    assert 'pip install "aerosandbox[full]"' in str(error.value)


def test_export_XFLR_is_deprecated(monkeypatch):
    monkeypatch.setattr(asb.Airplane, "export_XFLR5_xml", lambda self: "xml")
    with pytest.warns(DeprecationWarning, match="export_XFLR5_xml") as record:
        assert asb.Airplane(s_ref=1, c_ref=1, b_ref=1).export_XFLR() == "xml"
    assert record[0].filename == __file__  # Python only shows it if it is in user code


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
    airfoil = Airfoil("naca0012")

    def make_tapered_wing(*xsecs, **kwargs):
        return Wing(
            xsecs=[
                WingXSec(xyz_le=xyz_le, chord=chord, twist_deg=twist, airfoil=airfoil)
                for xyz_le, chord, twist in xsecs
            ],
            **kwargs,
        )

    main_wing = make_tapered_wing(
        ([0.1, 0.2, 0.3], 1, 4),
        ([0.2, 2, 0.6], 0.8, 1),
        ([0.5, 3, 1.4], 0.5, -3),
        ([0.8, 3, 2], 0.3, 0),  # Vertical winglet
        symmetric=True,
    )
    elevator = make_tapered_wing(
        ([4, 0, 0], 0.5, -2), ([4.1, 1, 0], 0.4, -2), symmetric=True
    )
    if twin_fins:
        fin = make_tapered_wing(
            ([4, 1, 0.1], 0.5, 2), ([4.2, 1.2, 0.8], 0.3, 1), symmetric=True
        )
    else:
        # The root has no twist, as XFLR5 always puts its quarter-chord point at y = 0.
        fin = make_tapered_wing(([4, 0, 0.1], 0.5, 0), ([4.2, 0.2, 0.8], 0.3, 5))

    xml = Airplane("Fish & <Chips>", wings=[main_wing, elevator, fin]).export_XFLR5_xml(
        tmp_path / "airplane.xml", main_wing=main_wing, elevator=elevator, fin=fin
    )
    plane = ET.fromstring(xml).find("Plane")
    assert plane is not None
    assert plane.findtext("Name") == "Fish & <Chips>"
    wing_xmls = plane.findall("wing")
    assert (wing_xmls[2].findtext("isDoubleFin") == "true") == twin_fins

    for wing, wing_xml in zip([main_wing, elevator, fin], wing_xmls):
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
                asb.WingXSec([0, 0, 0], twist_deg=1),
                asb.WingXSec([0, *xyz_tip], twist_deg=1),
            ],
            **kwargs,
        )

    main_wing, fin = make_wing("Wing", 2, 0, symmetric=True), make_wing("Fin", 0, 1)
    airplane = asb.Airplane(wings=[main_wing, fin])
    with pytest.raises(ValueError, match="'Fin', as the wing is vertical"):
        airplane.export_XFLR5_xml(tmp_path / "airplane.xml")
    airplane.export_XFLR5_xml(tmp_path / "airplane.xml", main_wing=main_wing, fin=fin)


def test_XFLR5_export_chooses_the_roles_of_wings(tmp_path):
    """The first three wings are the main wing, the elevator, and the fin, unless their roles are given."""
    wings = [make_wing(1, 1, name=name, symmetric=True) for name in "ABCD"]
    path = tmp_path / "airplane.xml"

    def export(wings, main=None, **kwargs):
        airplane = Airplane(wings=wings, main_wing=main)
        text = airplane.export_XFLR5_xml(path, **kwargs)
        assert path.read_text() == text
        plane = ET.fromstring(text).find("Plane")
        assert plane is not None
        # Without mass properties, there is 1 kg at the origin
        masses = plane.findall("Inertia/Point_Mass")
        assert sum(float(mass.findtext("Mass", "")) for mass in masses) == 1
        return {
            wing.findtext("Type"): wing.findtext("Name")
            for wing in plane.findall("wing")
        }

    for n in (1, 2, 3):
        with pytest.warns(UserWarning, match="No wings were specified"):
            roles = export(wings[:n])
        assert roles == dict(zip(("MAINWING", "ELEVATOR", "FIN"), "ABC"[:n]))
    with pytest.warns(UserWarning, match="No wings were specified"):
        roles = export(wings[:3], main="B")
    assert roles == {"MAINWING": "B", "ELEVATOR": "A", "FIN": "C"}

    a, b, c, d = wings
    assert export(wings[:3], main_wing=c, elevator=a, fin=b) == dict(
        MAINWING="C", ELEVATOR="A", FIN="B"
    )
    with pytest.warns(DeprecationWarning, match="`mainwing` is now `main_wing`"):  # The name of version 4
        assert export(wings[:3], mainwing=c, elevator=a, fin=b) == dict(MAINWING="C", ELEVATOR="A", FIN="B")
    # A wing by its name, as everywhere
    assert export(wings[:3], main_wing="C", elevator=a, fin="B") == dict(MAINWING="C", ELEVATOR="A", FIN="B")
    with pytest.raises(ValueError, match=r"`fin` must be one wing.*named 'D'.*\['A', 'B', 'C'\]"):
        export(wings[:3], main_wing="C", elevator=a, fin="D")
    with pytest.raises(ValueError, match="all wings must be specified"):
        export(wings[:3], main_wing=a)
    with (
        pytest.warns(UserWarning, match="No wings were specified"),
        pytest.raises(ValueError, match="too many"),
    ):
        export(wings)
    with pytest.raises(NotImplementedError, match="Fuselage"):
        export([a], main_wing=a, include_fuselages=True)


def test_XFLR5_export_warns_about_wings_that_XFLR5_mirrors(tmp_path):
    wing = Wing(
        xsecs=[
            WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=Airfoil("naca0012"))
            for y in (-3, 3)
        ]
    )
    with pytest.warns(UserWarning, match="not symmetric"):
        Airplane(wings=[wing]).export_XFLR5_xml(tmp_path / "airplane.xml")


def test_airplane_aerodynamic_center():
    """
    The mean of those of the wings, weighted by their areas seen from above (12 and 2 m^2), so a vertical fin does not
    count. The `chord_fraction` is that of each wing.
    """
    wing = make_wing(half_span=3, chord=2, symmetric=True)
    tail = make_wing(half_span=1, chord=1, symmetric=True).translate([7, 0, 0.7])
    fin = Wing(
        xsecs=[
            WingXSec(xyz_le=[9, 0, z], chord=1, airfoil=Airfoil("naca0012"))
            for z in (0, 2)
        ]
    )
    airplane = Airplane(wings=[wing, tail, fin])
    for fraction in [0, 0.25, 1]:
        x = (12 * 2 * fraction + 2 * (7 + fraction)) / 14
        assert airplane.aerodynamic_center(fraction) == pytest.approx([x, 0, 0.1])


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


def test_draw_includes_propulsors_and_colors():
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
def test_draw_with_every_kind_of_color(color):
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
    for propulsor in airplane.parts:
        if isinstance(propulsor, asb.Propulsor):
            propulsor.color = color

    ax = airplane.draw(backend="matplotlib", show=False)
    for collection in ax.collections:
        colors = collection.get_facecolor()
        assert np.all(colors[:, 0] > 0) and np.all(colors[:, 1:3] == 0)
    airplane.draw_three_view(style="3d", show=False)
    airplane.draw_wireframe(show=False)


@pytest.mark.parametrize("backend", ["pyvista", "plotly", "trimesh"])
def test_colors_in_other_backends(backend):
    """Each face has the color of its component, or light gray. Before, only Matplotlib used the colors."""
    pytest.importorskip(backend)
    airplane = make_airplane_with_rotors(color="red")
    [p for p in airplane.parts if isinstance(p, asb.Propulsor)][0].color = (0, 0, 1, 0.2)
    figure = airplane.draw(backend=backend, show=False)

    if backend == "pyvista":
        colors, centers = figure.cell_data["color"], figure.cell_centers().points
    elif backend == "plotly":
        (mesh,) = [trace for trace in figure.data if trace.type == "mesh3d"]
        colors = [[float(x) for x in c[5:-1].split(",")] for c in mesh.facecolor]
        colors = np.array(colors) * np.array([1, 1, 1, 255])
        points = np.stack([mesh.x, mesh.y, mesh.z], axis=1)
        centers = np.mean(points[np.stack([mesh.i, mesh.j, mesh.k])], axis=0)
    else:
        colors, centers = figure.visual.face_colors, figure.triangles_center

    ### The rotors are at y = -1.5 and 1.5, and the gray cylinder is in front of the wing
    x, y, _ = centers.T
    for color, is_there in [
        ([255, 0, 0, 255], (np.abs(y) < 1.01) & (x >= 0)),
        ([0, 0, 255, 51], y < -1.1),
        ([211, 211, 211, 255], (y > 1.1) | (x < -0.1)),
    ]:
        assert np.any(is_there)
        assert np.allclose(colors[is_there], color)


def test_draw_airplane_without_wings_and_fuselages():
    airplane = Airplane(
        propulsors=make_airplane_with_rotors().propulsors, s_ref=1, c_ref=1, b_ref=1
    )
    assert len(airplane.draw(backend="matplotlib", show=False).collections) == 3
    for style in ("shaded", "wireframe"):
        axs = airplane.draw_three_view(style=style, show=False)
        assert isinstance(axs, np.ndarray) and axs.shape == (2, 2)
        for ax in axs.flatten():
            assert len(ax.collections if style == "shaded" else ax.lines) >= 3


def test_mesh_body():
    """The mesh of a whole airplane has the volume of its parts, as all of its faces point outward."""
    radii = [(-1, 0), (0, 0.3), (3, 0.3), (4, 0)]
    fuselage = Fuselage(xsecs=[FuselageXSec([x, 0, 0], radius=r) for x, r in radii])
    wings = [make_wing(2, 1, symmetric=True), make_wing(1, 0.5)]
    airplane = Airplane(wings=wings, fuselages=[fuselage])

    points, triangles = airplane.mesh_body(method="tri")
    a, b, c = (points[triangles[:, i]] for i in range(3))
    volume = np.sum(a * np.cross(b, c)) / 6  # By the divergence theorem
    parts = [part.volume() for part in (*wings, fuselage)]
    assert volume == pytest.approx(sum(parts), rel=0.01)
    assert len(airplane.mesh_body(stack_meshes=False)) == 3

    points, quads = Airplane(wings=wings).mesh_body(thin_wings=True)
    diagonals = [points[quads[:, i + 2]] - points[quads[:, i]] for i in (0, 1)]
    area = np.sum(np.linalg.norm(np.cross(*diagonals), axis=1)) / 2
    assert area == pytest.approx(4 + 0.5)
    for part, mesh in ((wings[0], "mesh_body"), (wings[0], "mesh_thin_surface"), (fuselage, "mesh_body")):
        with pytest.raises(ValueError, match='"quad" or "tri"'):  # It gave a mesh without faces
            getattr(part, mesh)(method="quads")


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


def test_draw_three_view_on_larger_grid():
    """
    `axs` may have more than 2 rows and columns; the others are left empty.
    """
    _, axs = plt.subplots(2, 3, subplot_kw=dict(projection="3d"))
    make_airplane_with_rotors().draw_three_view(axs=axs, style="3d", show=False)
    assert len(axs[1, 1].collections) > 0
    assert len(axs[0, 2].collections) == 0


def test_draw_shows_control_surface_deflections():
    """
    A flap that is deflected down is drawn below the wing, in all drawing styles.
    """
    airplane = make_airplane_with_rotors()
    airplane.propulsors = []
    wing = airplane.parts[0]
    wing.xsecs[0].control_surfaces = [asb.ControlSurface(name="flap", hinge_point=0.7)]

    def get_lowest_points(airplane: Airplane) -> list[float]:
        return [
            airplane.draw(backend="matplotlib", show=False, set_equal=False).get_zlim()[0],
            airplane.draw(backend="matplotlib", thin_wings=True, show=False, set_equal=False).get_zlim()[0],
            airplane.draw_wireframe(show=False, set_equal=False).get_zlim()[0],
        ]

    assert min(get_lowest_points(airplane)) > -0.065  # Half the airfoil thickness

    deflected_airplane = airplane.with_control_deflections(deflections_deg={"flap": 30})
    assert get_lowest_points(deflected_airplane) == pytest.approx(
        [-0.3 * np.sind(30)] * 3, abs=0.01
    )
    for thing in (airplane, deflected_airplane):  # The original stays as it is
        (surface,) = thing.wings[0].xsecs[0].control_surfaces
        assert surface.deflection_deg == (30 if thing is deflected_airplane else 0)
    with pytest.raises(ValueError, match="no control surface with the name 'flpa'"):
        airplane.with_control_deflections(deflections_deg={"flpa": 30})


def test_draw_parts():
    """Wings and fuselages can be drawn alone, in the same ways as airplanes."""
    fuselage = Fuselage(
        xsecs=[FuselageXSec(xyz_c=[x, 0, 0], radius=0.1) for x in (0, 1)]
    )
    for part in (make_wing(1, 1), fuselage):
        assert len(part.draw(backend="matplotlib", show=False).collections) == 1
        assert len(part.draw_wireframe(show=False).lines) > 5
        assert part.draw_three_view(style="3d", show=False).shape == (2, 2)
        assert part.draw_three_view(show=False).title_block.title == "THREE-VIEW"  # The dimensioned 2D sheet


def test_draw_with_plotly():
    pytest.importorskip("plotly")
    figure = make_airplane_with_rotors().draw(backend="plotly", show=False)
    (mesh,) = [trace for trace in figure.data if trace.type == "mesh3d"]
    assert (min(mesh.y), max(mesh.y)) == pytest.approx((-1.9, 1.9))


def make_reviewed_airplane(chords=(0.3, 0.25, 0.15), airfoil=None, tail_root=0.12, tail_airfoil=None, dihedral=0.05) -> Airplane:
    """A wing, a tail and a fin for `asb.review()`, with faults where asked."""
    airfoil = airfoil or asb.KulfanAirfoil("naca2412")
    tail_airfoil = tail_airfoil or asb.KulfanAirfoil("naca0010")
    ys = (0, 0.8, 1.5) if len(chords) == 3 else np.linspace(0, 1.5, len(chords))
    wing = Wing(name="Wing", symmetric=True, xsecs=[
        WingXSec([0.25 * (0.3 - c), y, dihedral * y], c, airfoil=airfoil) for y, c in zip(ys, chords)])
    tail = Wing(name="Tail", symmetric=True, xsecs=[
        WingXSec([1.2, y, 0], c, airfoil=tail_airfoil) for y, c in ((0, tail_root), (0.05, 0.12), (0.4, 0.08))])
    fin = Wing(name="Fin", xsecs=[WingXSec([1.2, 0, 0], 0.15, airfoil=asb.KulfanAirfoil("naca0010")),
                                  WingXSec([1.3, 0, 0.25], 0.08, airfoil=asb.KulfanAirfoil("naca0010"))])
    return Airplane(name="Test", wings=[wing, tail, fin])  # fmt: skip


@pytest.mark.filterwarnings("error:.*design review")  # A part of the review that fails raises here
def test_review_points_at_faults_and_not_at_a_sound_airplane():
    airplane = make_reviewed_airplane()
    review = asb.review(airplane)
    assert review["findings"] == [] and review["errors"] == {}
    text = str(review)
    assert len(text.splitlines()) <= 45 and text == review["text"]
    assert text.index("Worth a look") < text.index("Sizes [mm")  # Last: the findings first
    # The sizes as data, in meters, one value for each cross-section, as the printout shows them in mm
    sizes = review["sizes"]["Wing"]
    assert list(sizes["chord"]) == [0.3, 0.25, 0.15] and sizes["from_root"][0] == 0 and sizes["span"] == pytest.approx(3.0, rel=1e-2)
    assert np.all(np.isnan(sizes["pinched"])) and sizes["shown"].dtype == bool
    assert sizes["thickest"][0] == pytest.approx(0.12 * 0.3, rel=0.05) and f"{1e3 * sizes['thickest'][0]:.1f}" in text
    assert review["references"] == pytest.approx({"s_ref": airplane.s_ref, "c_ref": airplane.c_ref, "b_ref": airplane.b_ref})
    assert review["analyses"] == {} and review["modes"] == {} and review["states"] == {}
    import pandas as pd

    assert len(pd.DataFrame(review["sizes"]["Wing"])) == 3

    foil = asb.KulfanAirfoil("naca2412")
    crossed = asb.KulfanAirfoil(upper_weights=foil.upper_weights, lower_weights=foil.upper_weights + 0.05,
                                leading_edge_weight=foil.leading_edge_weight)  # fmt: skip
    cases = {"sides cross": make_reviewed_airplane(airfoil=crossed),
             "chord grows outboard": make_reviewed_airplane(chords=(0.3, 0.2, 0.25)),
             "chord beyond the span": make_reviewed_airplane(chords=(0.3, 0.2, 150.0)),  # A tip chord in mm
             "almost no chord": make_reviewed_airplane(tail_root=0.001)}  # fmt: skip
    for check, faulty in cases.items():
        review = asb.review(faulty)
        (found,) = [f for f in review["findings"] if f.check == check]
        assert review["findings"][0].check == check or check == "chord grows outboard"  # Surely wrong first
        assert found.part in ("Wing", "Tail") and found.amount > 0
        assert f"{found.part}: {found.what}" in str(review)
        # Where, by index into the airplane, and the numbers compared, in meters
        wing = faulty.wings[found.data["wing"]]
        assert wing.name == found.part and faulty.parts[found.data["path"][0]].name == found.part
        assert found.data["xsecs"] in found.data["places"]
        if "chords" in found.data:
            inner, outer = found.data["xsecs"]
            assert found.data["chords"] == [wing.xsecs[inner].chord, wing.xsecs[outer].chord]
    assert found.data == {"wing": 1, "path": (1,), "xsecs": [0], "chord": 0.001, "places": [[0]],
                          "thickness_beside": pytest.approx(0.012, rel=0.05)}  # The tail's root: 1 mm of chord, 12 beside
    # A script repairs a finding by its path in the tree of parts as given, also of a wing in a group
    wing, tail, fin = make_reviewed_airplane(chords=(0.3, 0.2, 0.25)).parts
    nested = Airplane(name="Nested", parts=[tail, asb.Group("Main", parts=[fin, wing])], main_wing="Wing")
    (found,) = [f for f in asb.review(nested)["findings"] if f.check == "chord grows outboard"]
    assert found.data["path"] == (1, 1) and found.data["wing"] == 2 and found.data["xsecs"] == [1, 2]
    part = nested.parts[1].parts[1]
    part.xsecs[2].chord = part.xsecs[1].chord
    assert asb.review(nested)["findings"] == []
    # A pinched chord, which falls ever faster and then slower, is marked in the sizes at its place and by its depth;
    # one that falls fast and then slower all along, as a straight inboard trailing edge makes it, is not
    review = asb.review(make_reviewed_airplane(chords=(0.3, 0.28, 0.15, 0.13)))
    pinched = review["sizes"]["Wing"]["pinched"]
    assert np.flatnonzero(np.isfinite(pinched)).tolist() == [2] and pinched[2] == pytest.approx(0.055, abs=1e-4)
    assert "pinched: 55.0 mm narrower" in str(review)
    assert np.all(np.isnan(asb.review(make_reviewed_airplane(chords=(0.3, 0.15, 0.12)))["sizes"]["Wing"]["pinched"]))
    # Coefficients that refer by default to a first wing smaller than another: a line, and no tail volumes
    wing, tail, fin = make_reviewed_airplane().wings
    with pytest.warns(UserWarning, match="gives the reference values"):
        tail_first = Airplane(name="Test", wings=[tail, wing, fin])
    review = asb.review(tail_first)
    (found,) = [f for f in review["findings"] if f.check == "references"]
    assert "first wing, Tail" in found.what and "main_wing='Wing'" in found.what and found.data["largest_wing"] == 1
    assert review["sizes"]["Fin"]["tail_volume_vertical"] is None and found.data["largest_path"] == (1,)
    tail_first.main_wing = "Tail"  # The user's choice
    assert asb.review(tail_first)["findings"] == []
    # A volume that sticks out of the skin; a part of a wing's structure is `mfg.check()`'s to judge (a rib's jig tabs
    # stand out to the building board), also one of its kinds hung in a wing, but not one hung in the airplane
    def out_of_skin(height: float, group: str | None = None, in_wing: bool = False) -> list:
        airplane = make_reviewed_airplane()
        box = asb.Volume(name="Battery", shape=asb.Box([0.05, 0.03, height]), mass=0.1, group=group,
                         frame=asb.Frame(xyz=[0.1, 0.2, 0.01]))  # fmt: skip
        (airplane.parts[0].parts if in_wing else airplane.parts).append(box)
        return [f for f in asb.review(airplane)["findings"] if f.check == "outside the skin"]

    assert out_of_skin(0.01) == [] and out_of_skin(0.1, group="rib", in_wing=True) == []
    (found,) = out_of_skin(0.1)
    assert found.part == "Battery" and found.data["path"] == (3,) and 0.03 < found.data["out_by"] < 0.05
    assert [f.part for f in out_of_skin(0.1, group="rib")] == ["Battery"]

    # A coarse airfoil of coordinates: its sizes are its own, and its Kulfan fit's waves are not reported as its own
    diamond = asb.Airfoil(name="diamond", coordinates=[[1, 0], [0.5, 0.05], [0, 0], [0.5, -0.05], [1, 0]])
    review = asb.review(make_reviewed_airplane(tail_airfoil=diamond))
    assert "wavy side" not in [f.check for f in review["findings"]]
    assert review["sizes"]["Tail"]["thickest"][0] == pytest.approx(0.012, rel=0.01)  # 10% of 120 mm
    # Many wings: the sizes, last, are cut short, and all of them are in review["text"]; a wing of one section says so
    review = asb.review(Airplane(name="Crowded", wings=list(make_reviewed_airplane().wings) * 10))
    assert len(str(review).splitlines()) == 45 < len(review["text"].splitlines())
    assert str(review).splitlines()[-1].endswith('print(review["text"])') and len(review["sizes"]) == 30
    with pytest.warns(RuntimeWarning, match="a wing needs two or more"):
        review = asb.review(Airplane(name="One", wings=[Wing(name="Plank", xsecs=[WingXSec([0, 0, 0], 0.2)])]))
    assert review["errors"]["sizes"].startswith("ValueError: Plank has only one cross-section")


@pytest.mark.filterwarnings("error:.*design review")
def test_review_compares_analyses_at_the_same_lift_in_each_state():
    import functools
    import json

    airplane = make_reviewed_airplane()
    op_point = asb.OperatingPoint(velocity=np.array([10.0, 15.0]), alpha_deg=3.0)
    mass_props = asb.MassProperties(mass=np.array([[1.0], [1.4]]), x_cg=np.array([[0.05], [0.08]]), Ixx=0.1, Iyy=0.1, Izz=0.2)
    analyses = (asb.AeroBuildup, functools.partial(asb.AeroBuildup, model_size="medium"), asb.LiftingLine)
    review = asb.review(airplane, op_point, mass_props, analyses=analyses)
    text = str(review)
    assert len(text.splitlines()) <= 45
    assert "4 states: 10 to 15 m/s, 1 to 1.4 kg, CG at x = 50.0 to 80.0 mm" in text.splitlines()[0]
    names = ["AeroBuildup(model_size='small')", "AeroBuildup(model_size='medium')", "LiftingLine"]
    assert list(review["analyses"]) == names and review["states"]["shape"] == (2, 2)
    assert review["states"]["names"][1, 0].startswith("10 m/s, 1.4 kg")
    for name in names:  # Each value of the states in the shape of their batch: (2, 1) masses by (2,) speeds
        assert set(review["analyses"][name]) >= {"alpha_deg", "CL", "CD", "Cm", "x_np", "static_margin", "Cnb", "Clb"}
        assert all(np.shape(v) == (2, 2) for v in review["analyses"][name].values() if v is not None)
    assert np.shape(review["analyses"][names[0]]["analysis_confidence"]) == (2, 2)
    lift = {name: review["analyses"][name]["CL"] for name in names}
    for name in names[1:]:  # The same lift, at angles of their own
        assert np.abs(lift[name] - lift[names[0]]).max() <= 0.5e-3
    assert np.all(review["analyses"][names[0]]["alpha_deg"] == 3.0)
    assert not np.allclose(review["analyses"]["LiftingLine"]["alpha_deg"], 3.0)
    margin = review["analyses"][names[0]]["static_margin"]  # About each state's CG: 30 mm further aft, 30 mm less margin
    assert margin[0, 0] - margin[1, 0] == pytest.approx(0.03 / airplane.c_ref, rel=1e-2)
    spread = review["spread"]["static_margin"]
    assert np.all(spread == np.ptp([review["analyses"][name]["static_margin"] for name in names], axis=0))
    # Over +-2 degrees too, in one run of each analysis: as `Trim.get_static_margin(alpha_step_deg=2)` takes it; a row of its
    # own only where it decides otherwise than the local one
    low, high = (asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=10.0, alpha_deg=3.0 + step), xyz_ref=[0.05, 0, 0]).run()
                 for step in (-2, 2))  # fmt: skip
    secant = review["analyses"][names[0]]["static_margin_secant"]
    assert np.shape(secant) == (2, 2) and secant[0, 0] == pytest.approx(-(high["Cm"] - low["Cm"]) / (high["CL"] - low["CL"]), rel=1e-9)
    assert "static margin over ±2°, of c_ref" in text  # The small glider: 50.7% against 63.7% at 15 m/s, 1 kg
    assert np.shape(review["analyses"][names[0]]["static_margin_secant_past_stall"]) == (2, 2)
    assert np.shape(review["not_trimmed"]) == (2, 2) and review["not_trimmed"].dtype == bool
    assert "worst at" in text and "m/s, 1.4 kg" in text  # The states by speed and mass: the CG follows the mass
    assert np.shape(review["modes"]["spiral"]["eigenvalue_real"]) == (2, 2)
    assert set(review["seconds"]) >= {"geometry", "findings", "sizes", "second_opinion", "modes", *names}
    # As JSON, with arrays as lists and findings as their fields
    json.dumps(review, default=lambda x: x.tolist() if hasattr(x, "tolist") else vars(x))
    # Three speeds, no batch, and no mass properties: numbers where there is no batch
    review = asb.review(airplane, asb.OperatingPoint(velocity=np.array([10.0, 12.0, 15.0]), alpha_deg=3.0),
                        analyses=(asb.AeroBuildup,))  # fmt: skip
    assert np.shape(review["analyses"]["AeroBuildup"]["CL"]) == (3,) and review["analyses"]["AeroBuildup"]["static_margin"] is None
    assert review["analyses"]["AeroBuildup"]["static_margin_secant"] is None
    assert review["not_trimmed"] is None and review["modes"] == {} and review["spread"]["static_margin"] is None
    assert review["states"]["names"].shape == (3,) and review["states"]["names"][2].startswith("15 m/s")
    review = asb.review(airplane, asb.OperatingPoint(velocity=10.0, alpha_deg=3.0), asb.MassProperties(mass=1.0, x_cg=0.05, Ixx=0.1, Iyy=0.1, Izz=0.2),
                        analyses=(asb.AeroBuildup,))  # fmt: skip
    assert isinstance(review["analyses"]["AeroBuildup"]["static_margin"], float) and isinstance(review["not_trimmed"], bool)
    assert isinstance(review["modes"]["spiral"]["eigenvalue_real"], float) and review["states"]["shape"] == ()
    assert isinstance(review["states"]["names"], str) and review["least_confidence"]["states"] == [()]


@pytest.mark.filterwarnings("error:.*design review")
def test_review_shows_the_margin_over_two_degrees_where_it_decides_otherwise():
    """
    The row of the static margin over +-2 degrees, and its line: absent on the trim guide's light airplane with its
    center of gravity where the optimization of that guide puts it, whose margins read 5.0% both, on either side of
    0.05; shown on the small glider, whose margins differ by 21 points. A state whose upper angle is past
    the maximum lift is marked, left out of the row, and said.
    """
    naca2412, naca0012 = asb.Airfoil("naca2412"), asb.Airfoil("naca0012")
    elevator = asb.ControlSurface(name="Elevator", hinge_point=0.6)
    airplane = Airplane(wings=[
        Wing(symmetric=True, xsecs=[WingXSec([0, 0, 0], 1.63, airfoil=naca2412), WingXSec([0, 2.13, 0.04], 1.63, airfoil=naca2412),
                                    WingXSec([0.11, 5.08, 0.09], 1.13, airfoil=naca0012)]),
        Wing(symmetric=True, xsecs=[WingXSec([4.04, 0, -0.61], 1.12, twist_deg=-2, airfoil=naca0012, control_surfaces=[elevator]),
                                    WingXSec([4.34, 1.52, -0.61], 0.72, twist_deg=-2, airfoil=naca0012)]),
        Wing(xsecs=[WingXSec([4.04, 0, -0.30], 1.12, airfoil=naca0012), WingXSec([4.24, 0, 0.91], 0.81, airfoil=naca0012)]),
    ], fuselages=[asb.Fuselage(xsecs=[asb.FuselageXSec(xyz_c=[x, 0, z], radius=radius, shape=3) for x, z, radius in [
        (-1.52, -1.22, 0), (-1.50, -1.22, 0.46), (-0.61, -1.17, 0.52), (0, -0.91, 0.82), (1.63, -0.82, 0.70), (5.16, -0.67, 0.09)]])])
    mass = np.array([[560], [757]])  # The trim guide's loadings: with the pilot alone, and full
    loadings = asb.MassProperties(mass=mass, x_cg=0.5718 + np.array([[-0.16], [0]]), z_cg=-0.6, Ixx=mass * 1.3**2, Iyy=mass * 1.4**2,
                                  Izz=mass * 1.7**2)  # fmt: skip
    trims = asb.Trim(airplane, asb.OperatingPoint(velocity=np.array([30, 40, 50])), loadings, controls=["Elevator"])
    review = asb.review(trims.airplane, trims.op_point, loadings, analyses=(asb.AeroBuildup,))
    local, secant = (review["analyses"]["AeroBuildup"][key][1, 2] for key in ("static_margin", "static_margin_secant"))
    assert secant < 0.05 < local < secant + 0.001  # On both sides of 0.05, by less than a point: they decide alike
    assert "±2°" not in str(review) and not review["analyses"]["AeroBuildup"]["static_margin_secant_past_stall"].any()

    review = asb.review(make_reviewed_airplane(), asb.OperatingPoint(velocity=10.0, alpha_deg=np.array([14.0, 16.0])),
                        asb.MassProperties(mass=1.0, x_cg=0.05, Ixx=0.1, Iyy=0.1, Izz=0.2), analyses=(asb.AeroBuildup,))  # fmt: skip
    text, aero = str(review), review["analyses"]["AeroBuildup"]
    assert aero["static_margin"][0] == pytest.approx(0.64, abs=0.01) and aero["static_margin_secant"][0] == pytest.approx(0.43, abs=0.01)
    row = next(line for line in text.splitlines() if "static margin over ±2°, of c_ref" in line)
    assert "43.0%" in row and "alpha 14 deg" in row  # Its row, of the state below the stall alone
    assert "hold `trim.get_static_margin(alpha_step_deg=2)`; a trip (`xtr_upper=`, `xtr_lower=`) shows whether" in text
    assert list(aero["static_margin_secant_past_stall"]) == [False, True]
    assert "At alpha 16 deg, the upper end is past the maximum lift (AeroBuildup: CL 1.360 at +2°, 1.389 as given)" in text
    from aerosandbox.design_review import _decide_differently  # Its rule, of local and secant margins

    pairs = [(0.0502, 0.05), (0.048, 0.072), (0.64, 0.43), (0.045, 0.054), (-0.005, 0.006), (0.2, 0.24), (0.1, np.nan)]
    assert list(_decide_differently(*zip(*pairs))) == [False, True, True, False, True, False, False]


@pytest.mark.filterwarnings("error:.*design review")
def test_review_of_a_trimmed_batch_takes_the_deflections_of_each_state():
    """A `Trim` of loadings (2, 1) at one speed deflects the elevator (2, 1): three batches, of one shape."""
    airplane = make_reviewed_airplane()
    for xsec in airplane.parts[1].xsecs[:2]:
        xsec.control_surfaces = [asb.ControlSurface(name="Elevator", hinge_point=0.7)]
    mass_props = asb.MassProperties(mass=np.array([[1.0], [1.4]]), x_cg=np.array([[0.05], [0.08]]), Ixx=0.1, Iyy=0.1, Izz=0.2)
    trim = asb.Trim(airplane, asb.OperatingPoint(velocity=12.0), mass_props, controls=["Elevator"])
    analyses = (asb.AeroBuildup, asb.LiftingLine)
    review = asb.review(trim.airplane, trim.op_point, mass_props, analyses=analyses)
    assert review["errors"] == {} and review["states"]["shape"] == (2, 1)
    assert str(review).splitlines()[0].count("Elevator") == 1  # The states differ in it: once, of two cross-sections
    cm = review["analyses"]["AeroBuildup"]["Cm"]
    assert np.shape(cm) == (2, 1) and np.abs(cm).max() < 1e-4  # Trimmed in each state, by its own deflection
    for i in range(2):  # Each state as the review of it alone
        alone = asb.review(trim.airplane.with_control_deflections(deflections_deg={"Elevator": trim.deflections_deg["Elevator"][i, 0]}),
                           trim.op_point._map_inputs(lambda x: x[i, 0]), mass_props[i, 0], analyses=analyses)  # fmt: skip
        for name in ("AeroBuildup", "LiftingLine"):
            assert review["analyses"][name]["CL"][i, 0] == pytest.approx(alone["analyses"][name]["CL"], rel=1e-6)
        assert review["modes"]["short_period"]["damping_ratio"][i, 0] == pytest.approx(
            alone["modes"]["short_period"]["damping_ratio"], rel=1e-6)
    # An analysis with a reference point of its own is made again about each center of gravity: the same moments, modes
    moved = asb.review(trim.airplane, trim.op_point, mass_props,
                       analyses=(functools.partial(asb.AeroBuildup, xyz_ref=[0, 0, 0]), asb.LiftingLine))  # fmt: skip
    assert moved["analyses"]["AeroBuildup"]["Cm"] == pytest.approx(cm, abs=1e-9)
    assert moved["modes"]["short_period"]["damping_ratio"] == pytest.approx(review["modes"]["short_period"]["damping_ratio"], rel=1e-8)


@pytest.mark.filterwarnings("error:.*design review")
def test_review_modes_are_those_of_linearize():
    """
    The review's modes are those of `trim.linearize().modes()` at a trim, to the tolerance of its solver, where `get_modes()` gets a sign
    wrong: the phugoid of a glider at a low Reynolds number without the derivatives by the speed (`u=True` has them), and
    the spiral of a batch of steep climbs (level flight).
    """
    has_torch = importlib.util.find_spec("torch") is not None
    if has_torch:  # Before the objects that its tensors meet
        import torch

    def same_modes(review, trim):
        for mode, values in trim.linearize().modes().items():
            for key, value in values.items():
                assert np.asarray(review["modes"][mode][key]) == pytest.approx(np.asarray(value), rel=1e-6, abs=1e-6, nan_ok=True)

    # The glider of design-studies.qmd at 14 m/s (Re 240,000): the SD7037's moment changes with the speed, Cmu -0.019
    foil, tail_foil = asb.KulfanAirfoil("sd7037"), asb.KulfanAirfoil("naca0008")
    span, chord, mass, x_cg = 2.0, 0.322, 0.71, 0.095  # Its design for 8 h of building
    glider = Airplane(wings=[
        Wing(name="Wing", symmetric=True, xsecs=[WingXSec([0, 0, 0], chord, twist_deg=2, airfoil=foil),
                                                 WingXSec([0.1 * chord, span / 2, 0.05 * span], 0.5 * chord, airfoil=foil)]),
        Wing(name="Tail", symmetric=True, xsecs=[
            WingXSec([0.9, 0, 0], 0.11, airfoil=tail_foil, control_surfaces=[asb.ControlSurface("Elevator")]),
            WingXSec([0.93, 0.25, 0], 0.07, airfoil=tail_foil)]),
        Wing(name="Fin", xsecs=[WingXSec([0.86, 0, 0], 0.12, airfoil=tail_foil), WingXSec([0.92, 0, 0.16], 0.07, airfoil=tail_foil)]),
    ])  # fmt: skip
    mass_props = asb.MassProperties(mass=mass, x_cg=x_cg, Ixx=mass * (0.2 * span) ** 2, Iyy=0.05, Izz=mass * (0.25 * span) ** 2)
    glide = asb.Trim(glider, asb.OperatingPoint(velocity=14.0), mass_props, ["Elevator"], thrust=0)
    review = asb.review(glide.airplane, glide.op_point, mass_props, analyses=(asb.AeroBuildup,))
    same_modes(review, glide)
    assert review["modes"]["phugoid"]["eigenvalue_real"] > 0.1  # It grows (+0.18 1/s in a flight in time)
    for u, grows in [(False, False), (True, True)]:
        aero = asb.AeroBuildup(glide.airplane, glide.op_point).run_with_stability_derivatives(u=u)
        with warnings.catch_warnings():  # (Of the equations of level flight in a descent, and of no "Cmu")
            warnings.simplefilter("ignore")
            phugoid = asb.get_modes(glide.airplane, glide.op_point, mass_props, aero)["phugoid"]
        assert (phugoid["eigenvalue_real"] > 0.1) == grows
    assert "Modes by AeroBuildup, straight and descending at " in str(review)

    # Steep climbs, (2,) speeds by (2, 1) loadings: the spiral grows, where the equations of level flight say that it
    # dies out in 3 of the 4 states
    airplane = make_reviewed_airplane()
    for xsec in airplane.parts[1].xsecs[:2]:
        xsec.control_surfaces = [asb.ControlSurface(name="Elevator", hinge_point=0.7)]
    loadings = asb.MassProperties(mass=np.array([[1.0], [1.4]]), x_cg=np.array([[0.05], [0.07]]), Ixx=0.1, Iyy=0.1, Izz=0.2)
    climb = asb.Trim(airplane, asb.OperatingPoint(velocity=np.array([10.0, 14.0])), loadings, ["Elevator"], flight_path_angle_deg=20.0)
    review = asb.review(climb.airplane, climb.op_point, loadings, analyses=(asb.AeroBuildup,))
    same_modes(review, climb)
    assert np.shape(review["modes"]["spiral"]["eigenvalue_real"]) == (2, 2)
    assert np.all(review["modes"]["spiral"]["eigenvalue_real"] > 0) and "climbing at 20 deg (from its Trim)" in str(review)
    aero = asb.AeroBuildup(climb.airplane, climb.op_point, xyz_ref=loadings.xyz_cg).run_with_stability_derivatives()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.sum(asb.get_modes(climb.airplane, climb.op_point, loadings, aero)["spiral"]["eigenvalue_real"] < 0) == 3

    # A Trim of a tensor's speed keeps its climb, though the review reads the tensors as numbers
    one = asb.MassProperties(mass=1.0, x_cg=0.05, Ixx=0.1, Iyy=0.1, Izz=0.2)
    if has_torch:
        tensor = asb.Trim(airplane, asb.OperatingPoint(velocity=torch.tensor(14.0, dtype=torch.float64)), one, ["Elevator"],
                          flight_path_angle_deg=20.0)  # fmt: skip
        review = asb.review(tensor.airplane, tensor.op_point, one, analyses=(asb.AeroBuildup,))
        same_modes(review, tensor)  # Its modes, by PyTorch
        assert "climbing at 20 deg (from its Trim)" in str(review)

    # A steady turn, trimmed in all three axes: trimmed, though its moments balance the rotation's. (Its modes are the
    # factors that Newton's method splits, to about 1e-8 1/s.)
    airplane.parts[0].xsecs[1].control_surfaces = [asb.ControlSurface(name="Aileron", symmetric=False)]
    airplane.parts[2].xsecs[0].control_surfaces = [asb.ControlSurface(name="Rudder")]
    turn = asb.Trim(airplane, asb.OperatingPoint(velocity=14.0), one, ["Elevator", "Aileron", "Rudder"], bank_angle_deg=45.0)
    review = asb.review(turn.airplane, turn.op_point, one, analyses=(asb.AeroBuildup,))
    same_modes(review, turn)
    assert review["not_trimmed"] is False and "Not trimmed" not in str(review)
    assert "turning at a bank of 45 deg and level, with" in str(review)  # A Trim's own level flight: no hint


@pytest.mark.filterwarnings("error:.*design review")
def test_review_counts_the_moment_of_a_trims_thrust(tmp_path):
    """
    The moment of the thrust of a Trim's `propulsors`, which the analyses don't see, counts in "Not trimmed" while the
    op_point, the airplane's propulsors and the mass and CG are those of the trim: a high thrust line and one engine out
    are trimmed, also after a copy, a file, in batches, of an `Opti` and of tensors; the elevator moved by 2 deg is not.
    """
    has_torch = importlib.util.find_spec("torch") is not None
    if has_torch:  # Before the objects that its tensors meet
        import torch

    def make(propulsors):
        airplane = make_reviewed_airplane()
        for xsec in airplane.parts[1].xsecs[:2]:
            xsec.control_surfaces = [asb.ControlSurface(name="Elevator", hinge_point=0.7)]
        airplane.parts[0].xsecs[1].control_surfaces = [asb.ControlSurface(name="Aileron", symmetric=False)]
        airplane.parts[2].xsecs[0].control_surfaces = [asb.ControlSurface(name="Rudder")]
        airplane.propulsors = propulsors
        return airplane

    one = asb.MassProperties(mass=1.0, x_cg=0.05, Ixx=0.1, Iyy=0.1, Izz=0.2)
    high = make([asb.Propulsor("Motor", xyz_c=[-0.05, 0, 0.25], xyz_normal=[-1, 0, 0.1], radius=0.1)])  # As Feather's
    twin = make([asb.Propulsor(side, xyz_c=[0.0, y, 0.0], radius=0.1) for side, y in (("Left", -0.3), ("Right", 0.3))])
    cases = {"high thrust line": (high, ["Elevator"], {"Motor": 1.0}, 10.0),  # Climbing at 10 deg
             "one engine out": (twin, ["Elevator", "Aileron", "Rudder"], {"Left": 1.0, "Right": 0.0}, 0.0)}  # fmt: skip

    def review_of(airplane, op_point, mass_props=one):
        return asb.review(airplane, op_point, mass_props, analyses=(asb.AeroBuildup,))

    def trim_of(case, velocity=14.0, mass_props=one, **kwargs):
        airplane, controls, shares, gamma = cases[case]
        return asb.Trim(airplane, asb.OperatingPoint(velocity=velocity), mass_props, controls, flight_path_angle_deg=gamma,
                        propulsors=shares, **kwargs)  # fmt: skip

    for case in cases:
        trim = trim_of(case)
        review = review_of(trim.airplane, trim.op_point)
        assert review["not_trimmed"] is False and "Not trimmed" not in str(review), case
        moved = trim.airplane.with_control_deflections(deflections_deg={"Elevator": trim.deflections_deg["Elevator"] + 2})
        review = review_of(moved, trim.op_point)
        assert review["not_trimmed"] is True and "Not trimmed: Cm " in str(review), case
        assert "about the CG with its Trim's thrust. Trim first" in str(review)
        # Kept by a copy and a file; lost where the speed, the mass or the CG, or a propulsor is not the trim's
        thrust = trim.op_point._get_thrust_moment(trim.airplane, one)
        assert thrust is not None and np.abs(thrust[1 if case == "high thrust line" else 2]) > 0.05  # [N m]
        assert trim.op_point.copy()._get_thrust_moment(trim.airplane, one) == pytest.approx(thrust, rel=1e-12)
        trim.op_point.save(tmp_path / "op_point.asb", verbose=False)
        loaded = asb.load(tmp_path / "op_point.asb", verbose=False)
        assert loaded._get_thrust_moment(trim.airplane, one) == pytest.approx(thrust, rel=1e-12)
        faster = trim.op_point.copy()
        faster.velocity = 15.0
        assert faster._get_thrust_moment(trim.airplane, one) is None
        assert "about the CG without its Trim's thrust: the op_point changed since" in str(review_of(moved, faster))
        for mass_props in (asb.MassProperties(mass=1.1, x_cg=0.05), asb.MassProperties(mass=1.0, x_cg=0.06)):
            assert trim.op_point._get_thrust_moment(trim.airplane, mass_props) is None
        other = trim.airplane.copy()
        other.propulsors = [asb.Propulsor("Motor", xyz_c=[-0.05, 0, 0.2])]
        assert trim.op_point._get_thrust_moment(other, one) is None

    # A batch (3, 2) of speeds by loadings
    loadings = asb.MassProperties(mass=np.array([1.0, 1.2]), x_cg=np.array([0.05, 0.06]), Ixx=0.1, Iyy=0.1, Izz=0.2)
    batch = trim_of("high thrust line", np.array([[12.0], [14.0], [16.0]]), loadings)
    review = review_of(batch.airplane, batch.op_point, loadings)
    assert np.shape(review["not_trimmed"]) == (3, 2) and not np.any(review["not_trimmed"]) and "Not trimmed" not in str(review)

    # Of an `Opti`, after sol(...); of a tensor's speed
    opti = asb.Opti()
    speed = opti.variable(init_guess=13.0, lower=10.0)
    opti.minimize((speed - 14.0) ** 2)
    trim = trim_of("one engine out", speed, opti=opti)
    sol = opti.solve(verbose=False)
    assert review_of(sol(trim.airplane), sol(trim.op_point))["not_trimmed"] is False
    if has_torch:
        trim = trim_of("one engine out", torch.tensor(14.0, dtype=torch.float64))
        review = review_of(trim.airplane, trim.op_point)
        assert review["not_trimmed"] is False and "Not trimmed" not in str(review)


def test_review_says_what_a_failed_analysis_leaves_out():
    def broken(airplane, op_point):
        raise ValueError("no such wing")

    with pytest.warns(RuntimeWarning, match="broken .* failed, so broken's column is missing: ValueError: no such wing"):
        review = asb.review(make_reviewed_airplane(), asb.OperatingPoint(velocity=10.0, alpha_deg=3.0),
                            analyses=(asb.AeroBuildup, broken))  # fmt: skip
    assert review["errors"] == {"broken": "ValueError: no such wing"} and list(review["analyses"]) == ["AeroBuildup"]
    assert "broken failed, so its column is missing" in str(review)
    with pytest.raises(TypeError, match=r"asb.review\(sol\(airplane\)"):
        opti = asb.Opti()
        asb.review(make_reviewed_airplane(chords=(opti.variable(init_guess=0.3), 0.25, 0.15)))


@pytest.mark.filterwarnings("error:.*design review")
def test_review_judges_stability_about_the_center_of_gravity_only():
    airplane, op_point = make_reviewed_airplane(), asb.OperatingPoint(velocity=np.array([10.0, 15.0]), alpha_deg=3.0)
    aft = asb.MassProperties(mass=1.0, x_cg=np.array([[0.05], [0.8]]), Ixx=0.1, Iyy=0.1, Izz=0.2)  # Sound, then far aft
    review = asb.review(airplane, op_point, aft)
    unstable = [f for f in review["findings"] if f.check == "unstable"]
    assert unstable and review["findings"][0] == unstable[0]  # Before what is only worth a look
    assert unstable[0].part == "Test" and unstable[0].data["key"] == "static_margin"
    assert sorted(unstable[0].data["states"]) == [(1, 0), (1, 1)] and "state" not in unstable[0].data  # Aft
    worst = unstable[0].data["states"][0]
    assert unstable[0].data["values"] == {name: a["static_margin"][worst] for name, a in review["analyses"].items()}
    margins = np.array([a["static_margin"] for a in review["analyses"].values()])  # (analyses, 2, 2): the aft CG unstable
    assert np.all(margins[:, 0] > 0) and np.all(margins[:, 1] < 0)
    # Without mass properties, the moments are about xyz_ref, no center of gravity: nothing of stability is judged
    review = asb.review(airplane, op_point)
    assert review["findings"] == []
    assert review["analyses"]["AeroBuildup"]["static_margin"] is None and np.all(np.isfinite(review["analyses"]["AeroBuildup"]["x_np"]))
    assert review["modes"] == {}
    # Anhedral: it rolls toward the wind in a sideslip, a line after pitch
    review = asb.review(make_reviewed_airplane(dihedral=-0.2), op_point, aft)
    unstable = [f for f in review["findings"] if f.check == "unstable"]
    pitch, roll = unstable[0], unstable[-1]
    assert review["findings"][0] == pitch and roll.data["key"] == "Clb"
    assert "static margin" in pitch.what and "rolls toward the wind in a sideslip" in roll.what and "Cl_beta +" in roll.what


@pytest.mark.filterwarnings("error:.*design review")
def test_review_shows_the_throw_left_and_a_deflection_beyond_it():
    """
    A trimmed airplane's deflections, by state, against their `deflection_limits_deg`: how far each surface can still
    move, and "needs more throw than it has" beyond a limit, on either side of one that is not symmetric.
    """
    airplane = make_reviewed_airplane()
    for wing, surface in ((airplane.parts[1], asb.ControlSurface("Elevator", deflection_limits_deg=(-5, 10))),
                          (airplane.parts[0], asb.ControlSurface("Aileron", False, deflection_limits_deg=(-3, 20)))):
        wing.xsecs[1].control_surfaces = [surface]  # fmt: skip
    deflections: dict[str, Any] = {"Elevator": np.array([-6.0, -2.0, 1.0]), "Aileron": 4.0}
    trimmed = airplane.with_control_deflections(deflections_deg=deflections)
    review = asb.review(trimmed, asb.OperatingPoint(velocity=np.array([8.0, 12.0, 16.0]), alpha_deg=3.0),
                        analyses=(asb.AeroBuildup,))  # fmt: skip
    elevator, aileron = review["throw"]["Elevator"], review["throw"]["Aileron"]
    assert elevator["deflection_limits_deg"] == (-5.0, 10.0) and np.allclose(elevator["left_deg"], [-1, 3, 6])
    assert np.allclose(aileron["deflection_deg"], 4.0) and np.allclose(aileron["left_deg"], -1)  # Its mirrored side: -4
    found = {f.data["surface"]: f for f in review["findings"] if f.check == "needs more throw than it has"}
    assert found["Elevator"].part == "Tail" and found["Elevator"].data["states"] == [(0,)] and found["Elevator"].amount == 1
    assert found["Aileron"].data["xsecs"] == [1] and found["Aileron"].data["states"] == [(0,), (1,), (2,)]
    text = str(review)
    assert ("Tail: Elevator needs more throw than it has: -6.0 deg, beyond its least deflection of -5.0 "
            "(deflection_limits_deg), at 8 m/s (1 of 3 states)") in text  # fmt: skip
    assert ("Wing: Aileron needs more throw than it has: -4.0 deg on its mirrored side, beyond its least deflection of "
            "-3.0 (deflection_limits_deg), in 3 of 3 states\n") in text  # fmt: skip
    assert "  Elevator: -6.0 to 1.0, within -5.0 to 10.0: 1.0 beyond at 8 m/s" in text
    assert "  Aileron: 4.0, within -3.0 to 20.0: 1.0 beyond on its mirrored side\n" in text  # The same in all states
    # Within the limits: no finding; without any, no throw
    review = asb.review(airplane.with_control_deflections(deflections_deg={"Elevator": -2.0, "Aileron": 2.5}))
    assert review["findings"] == [] and review["throw"]["Elevator"]["left_deg"] == 3.0
    assert "  Elevator: -2.0, within -5.0 to 10.0: 3.0 left" in str(review)
    assert "  Aileron: 2.5, within -3.0 to 20.0: 0.5 left on its mirrored side" in str(review)
    assert asb.review(make_reviewed_airplane())["throw"] == {}
    # The limits bound the hinge: a flap on the aileron's adds to it on each side
    airplane.parts[0].xsecs[1].control_surfaces.append(asb.ControlSurface("Flap", deflection_deg=9.0))
    review = asb.review(airplane.with_control_deflections(deflections_deg={"Elevator": -2.0, "Aileron": 13.0}))
    assert review["throw"]["Aileron"]["left_deg"] == pytest.approx(-2)  # 9 + 13 on the right
    assert ("Wing: Aileron needs more throw than it has: 22.0 deg with Flap on its hinge, beyond its greatest deflection "
            "of 20.0") in str(review)  # fmt: skip
    assert "  Aileron: 13.0, within -3.0 to 20.0: 2.0 beyond with Flap on its hinge" in str(review)
    # A name on two wings: the side with the least throw left, with its wing and its limits
    two = make_reviewed_airplane()
    for wing, limits in ((two.parts[1], (-30, 30)), (two.parts[2], (-0.5, 0.5))):
        wing.xsecs[0].control_surfaces = [asb.ControlSurface("Elevator", deflection_limits_deg=limits)]
    review = asb.review(two.with_control_deflections(deflections_deg={"Elevator": 6.3}))
    (found,) = review["findings"]
    assert found.part == "Fin" and found.data["wing"] == 2 and review["throw"]["Elevator"]["deflection_limits_deg"] == (-0.5, 0.5)
    assert "  Elevator: 6.3, within -0.5 to 0.5: 5.8 beyond" in str(review)
    # One finding for a hinge, of the surface on it nearest a limit, though both have limits (a V-tail's); the Fin's
    # Elevator, another surface of the same name, has its own
    two.parts[1].xsecs[0].control_surfaces.append(asb.ControlSurface("Rudder", False, deflection_limits_deg=(-10, 10)))
    review = asb.review(two.with_control_deflections(deflections_deg={"Elevator": 6.0, "Rudder": 8.0}))
    (found,) = [f for f in review["findings"] if f.part == "Tail"]
    assert found.data["surface"] == "Rudder" and "Rudder needs more throw than it has: 14.0 deg with Elevator on its hinge" in found.what
    assert sorted(f.part for f in review["findings"]) == ["Fin", "Tail"]
    # A wing that its group mirrors has a mirrored side, too: the aileron's, at -4
    grouped = make_reviewed_airplane()
    wing = grouped.parts[0].copy()
    wing.symmetric = None
    wing.xsecs[1].control_surfaces = [asb.ControlSurface("Aileron", False, deflection_deg=4.0, deflection_limits_deg=(-3, 20))]
    grouped.parts = [asb.Group("Wings", parts=[wing], symmetric=True), *grouped.parts[1:]]
    review = asb.review(grouped)
    assert review["throw"]["Aileron"]["left_deg"] == pytest.approx(-1)
    assert "Aileron needs more throw than it has: -4.0 deg on its mirrored side" in str(review)


def test_an_airplane_without_a_reference_point():
    """`xyz_ref=[]` is none, as in version 4: an analysis takes its own, and raises an error without one."""
    op_point = asb.OperatingPoint(velocity=10.0, alpha_deg=3.0)
    airplane, reference = (Airplane(wings=[make_wing(1, 0.2)], xyz_ref=xyz) for xyz in ([], [0.1, 0, 0]))
    own = asb.AeroBuildup(airplane, op_point, xyz_ref=[0.1, 0, 0]).run()
    assert own["Cm"] == asb.AeroBuildup(reference, op_point).run()["Cm"]
    for analysis in (asb.AeroBuildup, asb.VortexLatticeMethod, asb.LiftingLine):
        with pytest.raises(ValueError, match="`xyz_ref` is an array of shape \\(0,\\)"):
            analysis(airplane, op_point).run()


def test_review_reads_tensors_as_numbers():
    torch = pytest.importorskip("torch")
    op_point = asb.OperatingPoint(velocity=10.0, alpha_deg=3.0)
    tensors = make_reviewed_airplane(chords=(torch.tensor(0.3, requires_grad=True), 0.25, 0.15))
    assert str(asb.review(tensors, op_point, analyses=(asb.AeroBuildup,))) == str(
        asb.review(make_reviewed_airplane(), op_point, analyses=(asb.AeroBuildup,)))
