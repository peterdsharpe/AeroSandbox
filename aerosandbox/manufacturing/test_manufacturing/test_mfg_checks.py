"""The consistency checks of a design's parts (`mfg.check()`): a clean glider passes, and each broken case fails its
check, by the right amount."""

import importlib.util
import re

import numpy as onp
import pytest
import shapely

import aerosandbox as asb
import aerosandbox.manufacturing as mfg
from aerosandbox.manufacturing.wing_structure import _rotation_frame

BALSA = mfg.STOCKS["balsa sheet 1/16 in, medium"]
THIN = mfg.STOCKS["balsa sheet 1/32 in, medium"]
CARBON = mfg.STOCKS["carbon strip 0.3 x 3 mm"]
SQUARE = mfg.STOCKS["balsa strip 3 x 3 mm, medium"]
FILM = mfg.STOCKS["covering film 30 g/m^2 (light)"]

# Flat from 20% to 60% of the chord on both sides, straight from there to the trailing edge: sizes by hand
HEXAGON = asb.Airfoil(
    "hexagon", coordinates=onp.array([[1, 0], [0.6, 0.06], [0.2, 0.06], [0, 0], [0.2, -0.04], [0.6, -0.04], [1, 0]])
)
CHORD = 0.2


def _glider(hinge=0.75, items=None, airfoil=HEXAGON, sweep_deg=0.0, twist_deg=0.0, chords=(CHORD, CHORD), dihedral_deg=0.0, tabs=None, limits=None):
    """A small glider: a symmetric wing with a structure and an aileron (with `limits` of its deflection), and a stabilizer."""
    surfaces = [asb.ControlSurface("Aileron", symmetric=False, hinge_point=hinge, deflection_limits_deg=limits)]
    span = 0.5
    cap = mfg.SparCap(x_over_c=0.4, layers=[mfg.Layer(CARBON, ends_at=1.0), mfg.Layer(CARBON, ends_at=0.6)])
    structure = mfg.WingStructure(name="Wing structure", items=items if items is not None else [
        mfg.Ribs(stations=onp.linspace(0, 1, 5), stock=BALSA, lightening_holes=[0.5], tabs=tabs), cap, mfg.ShearWeb(THIN),
        mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM), mfg.LeadingEdge(SQUARE), mfg.TrailingEdge(SQUARE),
        mfg.Spar(mfg.STOCKS["carbon rod 2 mm"], x_over_c=0.6), mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=chords[0], airfoil=airfoil, control_surfaces=surfaces),
        asb.WingXSec(xyz_le=[span * onp.tan(onp.radians(sweep_deg)), span, span * onp.tan(onp.radians(dihedral_deg))],
                     chord=chords[1], twist_deg=twist_deg,
                     airfoil=airfoil),
    ])  # fmt: skip
    stab = asb.Wing(name="Stabilizer", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0.6, 0, 0], chord=0.08, airfoil=asb.Airfoil("naca0008")),
        asb.WingXSec(xyz_le=[0.62, 0.15, 0], chord=0.06, airfoil=asb.Airfoil("naca0008")),
    ])  # fmt: skip
    return asb.Airplane(name="Glider", parts=[wing, stab])


def _of(findings, name):
    return [f for f in findings if f.check == name]


@pytest.mark.parametrize("shape", ["hexagon", "naca2412 swept, tapered, twisted", "swept 15", "swept 30", "V-tail 35", "jig tabs", "cap at the D-box's end"])
def test_check_passes_a_clean_glider(shape):
    if shape == "hexagon":
        airplane = _glider()
    elif shape.startswith("swept"):  # Its webs, caps, edge stock and spars meet the ribs at an angle
        airplane = _glider(sweep_deg=float(shape.split()[1]))
    elif shape == "V-tail 35":
        airplane = _glider(dihedral_deg=35)
    elif shape == "jig tabs":  # Tabs 12 to 20 mm down to the board, through the D-box and the film, which come later
        airplane = _glider(tabs=mfg.JigTabs(datum_z=-0.02))
    elif shape == "cap at the D-box's end":  # It sits on the D-box, a gap of its thickness aft (the drawings' glider)
        items = [mfg.Ribs(onp.linspace(0, 1, 7), BALSA, tabs=mfg.JigTabs(-0.02, x_over_c=(0.4, 0.8))),
                 mfg.SparCap(0.3, [mfg.Layer(CARBON), mfg.Layer(CARBON, ends_at=0.6)]), mfg.ShearWeb(THIN),
                 mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM), mfg.LeadingEdge(SQUARE), mfg.TrailingEdge(SQUARE),
                 mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30)]  # fmt: skip
        airplane = _glider(items=items)
    else:
        airplane = _glider(airfoil=asb.Airfoil("naca2412"), sweep_deg=3, twist_deg=-2, chords=(0.2, 0.14))
    findings = mfg.check(airplane)
    assert list(findings) == []
    findings.raise_if_any()
    has = {name: importlib.util.find_spec(name) is not None for name in ("cadquery", "manifold3d")}
    assert len(findings.skipped) == (not has["cadquery"]) + (not has["manifold3d"])
    # `asb.review()` leaves the structure's parts to it: a jig tab, which stands out to the building board, is not
    # "outside the skin"
    assert [f for f in asb.review(airplane)["findings"] if f.check == "outside the skin"] == []


def test_check_valid_geometry():
    """A self-crossing outline, by the area of its loops; a negative size; neither checked further."""
    bowtie = onp.array([[0, 0], [0.01, 0.01], [0.01, 0], [0, 0.01]])  # Two triangles of 25 mm^2
    airplane = _glider()
    airplane.parts += [
        asb.Volume(name="bowtie", shape=asb.Extrusion(bowtie, thickness=1e-3), stock=BALSA, frame=asb.Frame(xyz=[-1, 0, 0])),
        asb.Volume(name="inside out", shape=asb.Box([0.01, -0.02, 0.01]), mass=0.01, frame=asb.Frame(xyz=[-1, 0, 0])),
    ]
    findings = _of(mfg.check(airplane), "valid geometry")
    bowtie_found = [f for f in findings if f.part == "bowtie"]
    assert len(bowtie_found) == 1 and "Self-intersection" in bowtie_found[0].what
    assert bowtie_found[0].amount == pytest.approx(50.0, rel=1e-12) and bowtie_found[0].unit == "mm^2"
    box = {f.unit: f.amount for f in findings if f.part == "inside out"}
    assert box == {"mm": pytest.approx(-20.0, rel=1e-12), "mm^3": pytest.approx(-2000.0, rel=1e-12)}
    assert {f.part for f in findings} == {"bowtie", "inside out"}


def test_check_tolerance_of_smooth_loft():
    """A smooth loft's straight pieces against its curves: found below its distance, and not above."""
    airplane = _glider(items=[mfg.Ribs(stations=[0.5], stock=BALSA)])
    wing = airplane.parts[0]
    wing.loft = "smooth"
    wing.xsecs.insert(1, asb.WingXSec(xyz_le=[0.02, 0.25, 0.03], chord=0.18, airfoil=HEXAGON))
    found = _of(mfg.check(airplane, tolerance_mm=0), "tolerance")
    assert len(found) == 1 and found[0].part == "Wing" and found[0].amount > 0
    assert _of(mfg.check(airplane, tolerance_mm=1.01 * found[0].amount), "tolerance") == []


def test_check_tolerance_of_spline_surface():
    """A spline surface thickens each sharp trailing edge to 0.1% of its chord, and says by how much and where."""
    pytest.importorskip("cadquery")
    airplane = _glider(items=[mfg.Ribs(stations=[0.5], stock=BALSA)], chords=(0.2, 0.14))
    found = [f for f in _of(mfg.check(airplane, surface="spline"), "tolerance") if "thickens" in f.what]
    wing = [f for f in found if f.part == "Wing"]
    assert [f.amount for f in wing] == pytest.approx([0.2, 0.14], rel=1e-9)  # mm: 0.001 x the chord, which was 0
    assert "(200.0, 0.0, 0.0) mm" in wing[0].what  # The middle of the root's trailing edge


def test_check_rib_moved_out_of_the_skin():
    """A rib moved 1 mm up out of an uncovered wing, whose top is flat there: 1 mm."""
    airplane = _glider(items=[mfg.Ribs(stations=onp.linspace(0, 1, 5), stock=BALSA)])
    rib = next(v for v in airplane.volumes if v.name == "rib 3")
    axes = onp.asarray(rib._axes)
    airplane.parts[0].parts.append(asb.Volume(  # A rib of the user's, in the wing (axes as the airplane's)
        name="rib 3 moved", shape=rib.shape, stock=BALSA, group="rib",
        frame=_rotation_frame(onp.asarray(rib._xyz) + 1e-3 * axes[:, 1], axes),
    ))  # fmt: skip
    found = _of(mfg.check(airplane), "inside the skin")
    assert [f.part for f in found] == ["rib 3 moved", "rib 3 moved (mirror)"]
    assert [f.amount for f in found] == pytest.approx([1.0, 1.0], rel=1e-9) and found[0].unit == "mm"


def test_check_jig_tabs_only_are_out_of_the_skin():
    """A rib's jig tabs stand down to the board, so their own outline is not checked; the rest of the rib is: a rib with
    tabs moved 1 mm up out of its flat top is found by 1 mm."""
    import types
    from typing import Any, cast

    from aerosandbox.manufacturing.checks import _off_tabs, _outside_of_sections, _planar_rings, _tab_outlines

    tabs = mfg.JigTabs(datum_z=-0.02, x_over_c=(0.5, 0.65))  # On the tail, between the web and the hinge
    airplane = _glider(tabs=tabs)
    wing = airplane.wings[0]
    rib = next(v for v in airplane.volumes if v.name == "rib 3 tail")
    up = 1e-3 * onp.asarray(rib._axes)[:, 1]  # Up, in its plane
    moved: Any = cast(Any, types.SimpleNamespace(shape=rib.shape, _xyz=onp.asarray(rib._xyz) + up, _axes=rib._axes))
    rings = _planar_rings(rib)
    moved_rings = _planar_rings(moved)
    assert rings is not None and moved_rings is not None
    assert (_outside_of_sections(wing, rings) or 0) > 0.01  # Its tab, 12 mm below the wing
    assert (_outside_of_sections(wing, rings, _off_tabs(rib, _tab_outlines(rib, wing, [tabs]))) or 0) <= 1e-5
    found = _outside_of_sections(wing, moved_rings, _off_tabs(moved, _tab_outlines(moved, wing, [tabs])))
    assert found == pytest.approx(1e-3 - FILM.thickness, rel=1e-6)  # Under the film


@pytest.mark.parametrize("change, amount", [(-1e-3, -1.0), (5e-3, 5.0), (None, None)])
def test_check_jig_tabs_end_on_their_board(monkeypatch, change, amount):
    """Tabs 1 mm too long (through the board) or 5 mm short (off it): each found by how much [mm]; a rear tab not built
    (None): each rib that reaches its x/c, by its height above the board there."""
    from aerosandbox.manufacturing.wing_structure import JigTabs, _Build

    tabs = mfg.JigTabs(datum_z=-0.02)
    build = _Build._tabs

    def wrong(self, st, given, body, thickness):
        if change is None:
            return build(self, st, JigTabs(given.datum_z, given.width, given.x_over_c[:1]), body, thickness)
        return build(self, st, JigTabs(given.datum_z + change, given.width, given.x_over_c), body, thickness)

    monkeypatch.setattr(_Build, "_tabs", wrong)
    found = [f for f in mfg.check(_glider(tabs=tabs)) if "jig tab" in f.what]
    assert found and all(f.check == "sizing model" for f in found)
    if change is None:
        assert {f.what.split(" ends")[0] for f in found} == {"its jig tab at x/c 0.75"}
        assert min(f.amount for f in found) > 5  # [mm]: tabs 12 to 20 mm tall
        return
    assert [f.amount for f in found] == pytest.approx([amount] * len(found), abs=1e-6)


def test_check_jig_tabs_beside_a_thick_trailing_edge():
    """
    The guide's first draft: on sd7037's thin trailing edge, a 3 x 3 mm strip sits near x/c 0.8, where a tab is. A tab
    stays ahead of the strip (it overlapped it by 0.53 mm); an aileron's piece of rib that ends ahead of the tab's x/c
    has none, and is not a tab 64 mm above its board.
    """
    foil, chord = asb.Airfoil("sd7037"), 0.1588
    structure = mfg.WingStructure(items=[
        mfg.Ribs(onp.linspace(0, 1, 8), BALSA, tabs=mfg.JigTabs(datum_z=-0.03, x_over_c=(0.4, 0.8))),
        mfg.TrailingEdge(SQUARE), mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=chord, twist_deg=2, airfoil=foil,
                     control_surfaces=[asb.ControlSurface("Aileron", symmetric=False, hinge_point=0.75)]),
        asb.WingXSec(xyz_le=[0.075 * chord, 0.75, 0.04], chord=0.6 * chord, airfoil=foil),
    ])  # fmt: skip
    airplane = asb.Airplane(parts=[wing])
    sliver = next(v for v in airplane.volumes if v.name == "Aileron rib 7")
    assert onp.ptp(onp.asarray(sliver.shape.outline)[:, 0]) < 4e-3  # Between the hinge's gap and the strip, no tab
    found = mfg.check(airplane)  # The next one, at the tip, is narrower than its sheet is thick
    assert sorted((f.part, f.check) for f in found) == [("Aileron rib 8", "can't be cut"), ("Aileron rib 8 (mirror)", "can't be cut")]


def test_check_measures_a_sliver_in_a_tab_strip_it_has_no_tab_of():
    """
    The guide's glider on naca2412 at a 0.08 m root: the aileron's rib at the tip, a 0.5 mm^2 sliver between the hinge's
    bevel and the trailing edge's strip, ends ahead of the tab at x/c 0.8, so it has none there, though it lies wholly
    in that tab's strip, below the mean line. It is measured against the film as it is (the check raised: nothing was
    left of it without the tab). Narrower than its sheet is thick, it can't be cut.
    """
    pytest.importorskip("manifold3d")
    foil, chord = asb.Airfoil("naca2412"), 0.08
    flat = mfg.Stock("balsa strip 1.5 x 6 mm", "strip", density=160, thickness=1.5e-3, width=6e-3, sold_as=0.914, grain="length")
    structure = mfg.WingStructure(items=[
        mfg.Ribs([1], BALSA, tabs=mfg.JigTabs(datum_z=-0.02, x_over_c=(0.4, 0.8))), mfg.TrailingEdge(flat),
        mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30), mfg.Film(FILM),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=chord, twist_deg=2, airfoil=foil,
                     control_surfaces=[asb.ControlSurface("Aileron", symmetric=False, hinge_point=0.75)]),
        asb.WingXSec(xyz_le=[0.075 * chord, 0.75, 0.03], chord=0.7 * chord, airfoil=foil),
    ])  # fmt: skip
    airplane = asb.Airplane(parts=[wing])
    sliver = next(v for v in airplane.volumes if v.name == "Aileron rib 1")
    assert onp.ptp(onp.asarray(sliver.shape.outline)[:, 0]) < 1e-3
    found = [f for f in mfg.check(airplane) if f.part == "Aileron rib 1"]
    assert [f.check for f in found] == ["can't be cut"]
    assert 0 < found[0].amount < 1e3 * BALSA.thickness


def test_check_measures_every_piece_a_tab_leaves():
    """A tab that splits a rib in two takes off only itself: a cover that meets the smaller piece is found."""
    pytest.importorskip("manifold3d")
    from aerosandbox.manufacturing.checks import _interference

    rib = asb.Volume(name="rib", shape=asb.Extrusion([(0, 0), (10e-3, 0), (10e-3, 5e-3), (0, 5e-3)], 1.6e-3), stock=BALSA, group="rib")
    tab = (None, 0.65, shapely.box(6e-3, -1, 7e-3, 1), 6.5e-3)  # Across the rib: a piece of 6 mm and one of 3 mm
    for at, overlaps in ((8e-3, True), (6.2e-3, False)):  # On the smaller piece, or on the tab
        square = [(at, 1e-3), (at + 0.5e-3, 1e-3), (at + 0.5e-3, 4e-3), (at, 4e-3)]
        film = asb.Volume(name="film", shape=asb.Extrusion(square, 1e-2), stock=FILM, group="film")
        out = []
        _interference([(rib, "rib"), (film, "film")], out, {"rib": [tab]})
        assert [f.amount for f in out] == ([pytest.approx(0.5 * 3 * 1.6, rel=1e-4)] if overlaps else [])


def test_check_reports_a_mesh_that_is_no_manifold(monkeypatch):
    """A mesh that manifold3d can't take (it raises) is a finding that names the part, not an error."""
    pytest.importorskip("manifold3d")
    import manifold3d

    from aerosandbox.manufacturing import checks

    error = getattr(manifold3d, "ManifoldError", RuntimeError)
    made = checks._manifold

    def fails(points, faces, shift):
        if len(points) == 8 and onp.ptp(points[:, 1]) > 0.4:  # A strip along the span: a cap, edge stock
            raise error("Not manifold")
        return made(points, faces, shift)

    monkeypatch.setattr(checks, "_manifold", fails)
    found = [f for f in mfg.check(_glider()) if "not closed" in f.what]
    assert found and all(f.check == "interference" for f in found) and any("spar cap" in f.part for f in found)


def test_check_inside_only_a_wing_s_parts():
    """A fuselage boom of group "spar", outside every wing, is no part of a wing's structure."""
    airplane = _glider()
    airplane.parts.append(asb.Volume(name="boom", shape=asb.Box([0.5, 0.01, 0.01]), mass=0.02, group="spar",
                                     frame=asb.Frame(xyz=[0.4, 0, -0.05])))  # fmt: skip
    assert list(mfg.check(airplane)) == []


def _replaced(airplane, pick, make):
    """The airplane with the placed volumes that `pick` chooses made again by `make`."""
    volumes = list(airplane.volumes)
    airplane = airplane._placed().copy()  # Without frames or children
    airplane.volumes = [make(v) if pick(v) else v for v in volumes]
    return airplane


def _moved(volume, offset, shape=None):
    xyz = onp.zeros(3) if volume._xyz is None else onp.asarray(volume._xyz, dtype=float)
    axes = onp.eye(3) if volume._axes is None else onp.asarray(volume._axes, dtype=float)
    return asb.Volume(name=volume.name, shape=volume.shape if shape is None else shape, stock=volume.stock,
                      group=volume.group, frame=_rotation_frame(xyz + offset, axes))  # fmt: skip


def _right(volume) -> bool:
    return volume._axes is None or onp.linalg.det(onp.asarray(volume._axes, dtype=float)) > 0


def test_check_interference_of_parts_meant_to_touch():
    """Pairs meant to touch are measured too: spar caps moved 5 mm aft, off their notches, through the ribs; and two
    spar caps 1 mm apart, 3 mm wide."""
    pytest.importorskip("manifold3d")
    moved = _replaced(_glider(), lambda v: v.group == "spar_cap" and _right(v), lambda v: _moved(v, [5e-3, 0, 0]))
    found = _of(mfg.check(moved), "interference")
    assert found and all("rib" in f.part and "spar cap" in f.part for f in found)
    ribs = {name for f in found for name in f.part.split(" / ") if name.startswith("rib")}
    assert ribs == {f"rib {k} tail" for k in range(1, 6)}
    next_to = mfg.SparCap(x_over_c=0.41, layers=[mfg.Layer(CARBON, ends_at=1.0)])
    two = _glider(items=[mfg.Ribs(stations=[0.5], stock=BALSA), mfg.SparCap(0.4, [mfg.Layer(CARBON)]), next_to])
    caps = [f for f in _of(mfg.check(two), "interference") if f.part.count("spar cap") == 2]
    assert len(caps) == 4 and all(f.amount > 100 for f in caps)  # Upper and lower, and their mirror images [mm^3]


def test_check_finds_square_ends_across_the_plane_of_symmetry(monkeypatch):
    """
    Cut at their bays' end planes, a glider's caps, edge stock and spars, at 5 degrees of dihedral, pass; with square
    ends put back, they reach across the plane of symmetry into their mirror images: found.
    """
    pytest.importorskip("manifold3d")
    from aerosandbox.geometry.part_shapes import Sweep

    assert list(mfg.check(_glider(dihedral_deg=5))) == []
    cut = Sweep.__init__
    monkeypatch.setattr(Sweep, "__init__", lambda self, *a, start_normal=None, end_normal=None, **k: cut(self, *a, **k))
    found = _of(mfg.check(_glider(dihedral_deg=5)), "interference")
    pairs = [f.part.split(" / ") for f in found]
    across = {a for a, b in pairs if b == a + " (mirror)"}
    assert {"leading edge 1", "Aileron trailing edge 1", "spar 1.1"} <= across


def _slanted(case: str) -> asb.Airplane:
    """Wings whose pieces meet their stations at an angle: swept, a V-tail, a winglet, the drawing sheets' glider."""
    if case.startswith("glider"):
        return _glider(sweep_deg=float(case.split()[-1]))
    foil = asb.Airfoil("naca2412")
    strip = mfg.STOCKS["carbon rod 2 mm"] if case == "rods V-tail 45" else CARBON  # Rods side by side, or strips stacked
    cap = mfg.SparCap(0.3, [mfg.Layer(strip), mfg.Layer(strip, ends_at=0.6)], width=0.02 if case == "swept 40" else None)
    items = [mfg.Ribs(onp.linspace(0, 1, 5), BALSA), cap, mfg.ShearWeb(THIN), mfg.Skin(THIN, chord=(0, 0.3)),
             mfg.Film(FILM), mfg.LeadingEdge(SQUARE), mfg.TrailingEdge(SQUARE)]  # fmt: skip
    twists = [0.0, 0.0, 0.0]
    if case == "swept 40":  # With a cap 20 mm wide
        xsecs = [([0, 0, 0], 0.3), ([0.6 * onp.tan(onp.radians(40)), 0.6, 0.0], 0.18)]
    elif case.startswith("V-tail") or case == "rods V-tail 45":
        dihedral = onp.radians(float(case.split()[-1]))
        foil = asb.Airfoil("naca0010" if case == "V-tail 35" else "naca0012")
        xsecs = [([0, 0, 0], 0.16), ([0.06, 0.3 * onp.cos(dihedral), 0.3 * onp.sin(dihedral)], 0.12)]
    elif case == "winglet":
        xsecs = [([0, 0, 0], 0.2), ([0.03, 0.5, 0.02], 0.16), ([0.09, 0.52, 0.12], 0.12)]
    else:  # The drawing sheets' glider: tapered, twisted, with dihedral, its cap on the D-box's end, and jig tabs
        items = [mfg.Ribs(onp.linspace(0, 1, 7), BALSA, tabs=mfg.JigTabs(-0.03, x_over_c=(0.4, 0.8))), cap,
                 mfg.ShearWeb(THIN), mfg.Skin(THIN, chord=(0, 0.3)), mfg.LeadingEdge(SQUARE), mfg.TrailingEdge(SQUARE)]  # fmt: skip
        xsecs, twists = [([0, 0, 0], 0.2), ([0.03, 0.5, 0.03], 0.15)], [1.0, -1.0]
    wing = asb.Wing(name="Wing", symmetric=True, parts=[mfg.WingStructure(items=items)], xsecs=[
        asb.WingXSec(xyz_le=xyz, chord=chord, twist_deg=twist, airfoil=foil) for (xyz, chord), twist in zip(xsecs, twists)
    ])  # fmt: skip
    return asb.Airplane(parts=[wing])


@pytest.mark.parametrize("case", ["glider swept 15", "glider swept 30", "swept 40", "V-tail 35", "rods V-tail 45", "winglet", "sheets glider"])
def test_check_finds_no_slanted_piece_out_of_the_skin_but_a_moved_one(case):
    """
    Caps and edge stock are fitted by their slanted slices, so none reaches out of the skin, with no allowance for
    their slant (fitted square, trailing edges reached up to 0.39 mm out, and an allowance of up to 1.6 mm hid it);
    a copy of each, moved to reach 0.05 mm out, is found by that.
    """
    airplane = _slanted(case)
    wing, placed = airplane.parts[0], airplane.wings[0]
    for group in ("spar_cap", "leading_edge", "trailing_edge"):
        volume = next(v for v in airplane.volumes if v.group == group and not v._mirrored)
        points = onp.asarray(volume.mesh()[0], dtype=float)
        worst = points[int(onp.argmax(placed.signed_distance(points)))]
        step = 1e-7 * onp.eye(3)  # Out along the gradient of the signed distance, to 0.05 mm out
        out = onp.asarray(placed.signed_distance(worst + step), dtype=float) - onp.asarray(placed.signed_distance(worst - step), dtype=float)
        move = out / onp.linalg.norm(out) * (0.05e-3 - float(placed.signed_distance(worst[None])[0]))
        wing.parts.append(asb.Volume(name=f"moved {volume.name}", shape=volume.shape, stock=volume.stock, group=volume.group,
                                     frame=_rotation_frame(move, onp.eye(3))))  # fmt: skip
    found = _of(mfg.check(airplane), "inside the skin")
    assert sorted(f.part.replace(" (mirror)", "") for f in found) == sorted(2 * [v.name for v in wing.parts[1:]])
    assert [f.amount for f in found] == pytest.approx([0.05] * len(found), abs=0.005)


def test_check_finds_a_cap_moved_out_of_a_swept_skin():
    """At 30 degrees of sweep, the caps' allowance counts only what of their slanted ends points out of the skin: a cap
    moved 0.5 mm out is found (the allowance of half its size x tan(sweep), 0.87 mm here, hid it)."""
    airplane = _glider(sweep_deg=30)
    cap = next(v for v in airplane.volumes if v.name == "spar cap 1 upper layer 1.1")  # Under the film only
    up = [0, 0, FILM.thickness + 0.5e-3]
    airplane.parts[0].parts.append(asb.Volume(name="cap moved", shape=cap.shape, stock=CARBON, group="spar_cap",
                                              frame=_rotation_frame(up, onp.eye(3))))  # fmt: skip
    found = _of(mfg.check(airplane), "inside the skin")
    assert [f.part for f in found] == ["cap moved", "cap moved (mirror)"]
    assert [f.amount for f in found] == pytest.approx([0.5, 0.5], abs=0.01)


def test_check_thickness_against_the_stock():
    """Skin pieces half as thick as their stock: by half its thickness."""
    import copy

    def thin(volume):
        shape = copy.copy(volume.shape)
        shape.thickness = volume.shape.thickness / 2
        return _moved(volume, 0.0, shape)

    airplane = _replaced(_glider(), lambda v: v.group == "skin" and _right(v), thin)
    found = _of(mfg.check(airplane), "sizing model")
    assert found and {f.part for f in found} == {v.name for v in airplane.volumes if v.group == "skin" and _right(v)}
    assert [f.amount for f in found] == pytest.approx([-1e3 * THIN.thickness / 2] * len(found), rel=1e-9)


def test_check_strip_longer_than_its_stock_as_sold():
    """A 1.2 m piece of a strip sold in 1 m lengths: by 200 mm (and `mfg.nest()` raises for it)."""
    strips = [asb.Volume(name=name, stock=CARBON, shape=asb.Sweep((3e-3, 0.3e-3), [[0, 0, 0], [0, length, 0]]))
              for name, length in (("cap", 1.2), ("short", 0.9))]  # fmt: skip
    airplane = asb.Airplane(parts=strips)
    found = _of(mfg.check(airplane), "sizing model")
    assert [(f.part, f.unit) for f in found] == [("cap", "mm")] and found[0].amount == pytest.approx(200, rel=1e-12)
    assert "longer than a length of it as sold, 1000.0 mm" in found[0].what


def test_check_b_reps_of_mirror_twins_not_built_again(monkeypatch):
    pytest.importorskip("cadquery")
    from aerosandbox.manufacturing.outputs import cad

    built = []
    build = cad._volume_solid
    monkeypatch.setattr(cad, "_volume_solid", lambda volume, *a, **k: built.append(volume.name) or build(volume, *a, **k))
    airplane = _glider()
    assert list(mfg.check(airplane)) == []
    assert sorted(built) == sorted(v.name for v in airplane.volumes if _right(v))


def test_check_interference_by_overlap_volume():
    pytest.importorskip("manifold3d")
    airplane = _glider()
    box = asb.Box([0.1, 0.1, 0.1])
    airplane.parts += [
        asb.Volume(name="battery", shape=box, mass=0.1, frame=asb.Frame(xyz=[-1, 0, 0])),
        asb.Volume(name="servo", shape=box, mass=0.01, frame=asb.Frame(xyz=[-0.95, 0.02, 0])),  # 50 x 80 x 100 mm
        asb.Volume(name="touching", shape=box, mass=0.01, frame=asb.Frame(xyz=[-1, 0, 0.1])),  # Face to face
    ]
    found = _of(mfg.check(airplane), "interference")
    assert [f.part for f in found] == ["battery / servo"]
    assert found[0].amount == pytest.approx(50 * 80 * 100, rel=1e-5) and found[0].unit == "mm^3"


def test_check_wrong_split():
    """The aileron's hinge moved 10 mm after the structure was built, on the straight lower side (which rises 0.1 per
    unit aft there): from 75% to 70% of the chord, each rib's tail ends 10 mm aft of the hinge; to 80%, 10 mm ahead. The
    moving pieces' faces, leaning aft 30 degrees, lie parallel to where they should, 10 mm - tan(30 deg) x 1 mm apart
    along the chord, the other way, for both moves alike."""
    for hinge, amount in ((0.7, 10.0), (0.8, -10.0)):
        airplane = _glider()._placed().copy()  # A placed airplane: its structure, built already, stays
        wing = airplane.wings[0].copy()
        wing.xsecs[0].control_surfaces[0].hinge_point = hinge
        airplane.wings = [wing, airplane.wings[1]]
        findings = mfg.check(airplane)
        found = sorted(_of(findings, "sizing model"), key=lambda f: f.part)
        assert [f.part for f in found] == [f"Aileron rib {k}" for k in range(1, 6)] + [f"rib {k} tail" for k in range(1, 6)]
        tails, moving = [f.amount for f in found[5:]], [f.amount for f in found[:5]]
        assert tails == pytest.approx([amount] * 5, abs=1e-9)
        lower = 0.1 * 1e3 * CHORD * (hinge - 0.75)  # How much higher the new hinge is [mm]
        assert moving == pytest.approx([-amount - onp.tan(onp.radians(30)) * lower] * 5, abs=1e-9)
        assert _of(findings, "structure's wing") == []  # The same shape


def _with_hinge_spars(**split):
    return [
        mfg.Ribs(stations=onp.linspace(0, 1, 5), stock=BALSA, tabs=mfg.JigTabs(datum_z=-0.03, x_over_c=(0.2, 0.8))),
        mfg.SparCap(x_over_c=0.4, layers=[mfg.Layer(CARBON)]), mfg.ShearWeb(THIN), mfg.Skin(THIN, chord=(0, 0.3)),
        mfg.Film(FILM), mfg.LeadingEdge(SQUARE), mfg.TrailingEdge(SQUARE),
        mfg.ControlSurfaceSplit(split.pop("name", "Aileron"), gap=1e-3, spar=BALSA, **split),
    ]  # fmt: skip


def _v_tail(case: str) -> asb.Airplane:
    """
    A symmetric V-tail, its root on the plane of symmetry, at 35 or 37 degrees to the skin: "ruddervator", with a 0.3 c
    D-box, a ruddervator that hinges on its upper side, and spars at the hinge; "cap under the film", twisted -1
    degree, its cap and web under the film only (no D-box), or "cap, no covers" under none.
    """
    if case == "ruddervator":
        foil, dihedral, twist, chords, surfaces = asb.Airfoil("naca0012"), 35, 0.0, (0.16, 0.11), [asb.ControlSurface("Ruddervator", symmetric=False, hinge_point=0.7)]
        items = [mfg.Ribs(onp.linspace(0, 1, 4), BALSA), mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM), mfg.LeadingEdge(SQUARE),
                 mfg.TrailingEdge(SQUARE), mfg.ControlSurfaceSplit("Ruddervator", gap=1e-3, bevel_deg=20, hinge="upper", spar=BALSA)]  # fmt: skip
    else:
        foil, dihedral, twist, chords, surfaces = asb.Airfoil("naca0010"), 37, -1.0, (0.15, 0.09), []
        items = [mfg.Ribs(onp.linspace(0, 1, 5), BALSA), mfg.SparCap(0.3, layers=[mfg.Layer(CARBON)]), mfg.ShearWeb(BALSA),
                 *([] if case == "cap, no covers" else [mfg.Film(FILM)])]  # fmt: skip
    tail = asb.Wing(name="V-tail", symmetric=True, parts=[mfg.WingStructure(items=items)], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=chords[0], airfoil=foil, control_surfaces=surfaces),
        asb.WingXSec(xyz_le=[0.05, 0.25 * onp.cos(onp.radians(dihedral)), 0.25 * onp.sin(onp.radians(dihedral))],
                     chord=chords[1], twist_deg=twist, airfoil=foil),
    ])  # fmt: skip
    return asb.Airplane(name="V-tail", parts=[tail])


@pytest.mark.parametrize("case", ["cap under the film", "cap, no covers", "ruddervator"])
def test_check_passes_a_v_tail_s_root_but_finds_a_part_moved_0_05_mm(case):
    """
    At a V-tail's root, whose plane (of symmetry) is not normal to the skin: a cap under the film alone, or under no
    cover, has its height along the skin's normal and sits on the skin across its width (along the plane's own normal
    to the outline, tilted about the cap where the rulings run aft, an edge reached up to 0.11 mm out of the polygon
    loft), and the ribs are cut where the D-box ends between the stations (its ruled end left the ribs' steps, 0.013 mm
    into them): no findings, and the caps' corners inside `section_at()`'s polygons. A copy of the cap moved 0.05 mm out
    of the surface is found by that, and a copy of a rib moved 0.05 mm up into the D-box, 0.045 mm deep along the
    skin's normal, by its thickest point (2 x
    volume / surface read the wedge 0.019 mm deep).
    """
    import re

    airplane = _v_tail(case)
    assert list(mfg.check(airplane)) == []
    wing, placed = airplane.parts[0], airplane.wings[0]
    if case == "ruddervator":
        pytest.importorskip("manifold3d")  # Which measures the overlaps
        volume = next(v for v in airplane.volumes if v.name == "rib 2")
        axes = onp.asarray(volume._axes, dtype=float)
        frame = _rotation_frame(volume._xyz + 0.05e-3 * axes[:, 1], axes)  # Up in its plane
    else:
        caps = [v for v in airplane.volumes if v.group == "spar_cap" and not v._mirrored]
        for p in onp.concatenate([onp.asarray(v.mesh()[0], dtype=float) for v in caps]):  # One piece: its corners at the ends
            polygon, at = placed.section_at(0.0 if p[1] < 0.1 else 1.0)
            pose = at._pose(None)
            local = (p - onp.asarray(pose.xyz, dtype=float)) @ (onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float))
            ring, point = shapely.Polygon(onp.asarray(polygon.coordinates, dtype=float)), shapely.Point(local[0], local[2])
            assert abs(local[1]) < 1e-12 and (ring.contains(point) or ring.exterior.distance(point) < 1e-9), (p, ring.exterior.distance(point))  # On it, to rounding
        volume = caps[0]
        points = onp.asarray(volume.mesh()[0], dtype=float)
        worst = points[int(onp.argmax(placed.signed_distance(points)))]
        step = 1e-7 * onp.eye(3)  # Out along the gradient of the signed distance, to 0.05 mm out
        out = onp.asarray(placed.signed_distance(worst + step), dtype=float) - onp.asarray(placed.signed_distance(worst - step), dtype=float)
        frame = _rotation_frame(out / onp.linalg.norm(out) * (0.05e-3 - float(placed.signed_distance(worst[None])[0])), onp.eye(3))
    wing.parts.append(asb.Volume(name=f"moved {volume.name}", shape=volume.shape, stock=volume.stock, group=volume.group, frame=frame))
    found = mfg.check(airplane)
    if case == "ruddervator":
        found = [f for f in _of(found, "interference") if f.part.startswith("skin") and "moved rib 2" in f.part]
        assert sorted(f.part for f in found) == ["skin 1.1 plank 1 (mirror) / moved rib 2 (mirror)", "skin 1.1 plank 1 / moved rib 2"], found
        depths = [re.search(r"([\d.]+) mm deep", f.what) for f in found]  # 0.05 mm up, 0.045 mm along the skin's normal
        assert [float(d.group(1)) if d else None for d in depths] == pytest.approx([0.045, 0.045], abs=0.002)
    else:
        found = _of(found, "inside the skin")
        assert sorted(f.part for f in found) == [f"moved {volume.name}", f"moved {volume.name} (mirror)"]
        assert [f.amount for f in found] == pytest.approx([0.05, 0.05], abs=0.005)


@pytest.mark.parametrize("case", ["hexagon", "swept, tapered, twisted", "V-tail with a ruddervator"])
def test_check_passes_hinge_spars(case):
    """The spars at a hinge (`ControlSurfaceSplit(spar=)`), with the ribs' jig tabs: no findings, on a swept, tapered,
    twisted wing too, and on a V-tail whose ruddervator hinges on its upper side, with a D-box."""
    if case == "hexagon":
        airplane = _glider(items=_with_hinge_spars(bevel_deg=30))
    elif case == "swept, tapered, twisted":
        airplane = _glider(items=_with_hinge_spars(bevel_deg=30), airfoil=asb.Airfoil("naca2412"), sweep_deg=10,
                           twist_deg=-2, chords=(0.2, 0.14))  # fmt: skip
    else:
        airplane = _v_tail("ruddervator")
    assert {v.group for v in airplane.volumes} >= {"hinge_spar", "rib"}
    assert list(mfg.check(airplane)) == []


def test_check_measures_a_twisted_hinge_spar_s_thickness(monkeypatch):
    """Swept 30 degrees, twisted -4: the spars have sections within the bay, which keep them their stock's thickness
    between them (no findings); built without (a tolerance of 1 m), `mfg.check()` finds each thinner there."""
    from aerosandbox.manufacturing import wing_structure

    make = lambda: _glider(items=_with_hinge_spars(bevel_deg=30), airfoil=asb.Airfoil("naca2412"), sweep_deg=30,
                           twist_deg=-4, chords=(0.2, 0.12))  # fmt: skip
    airplane = make()
    assert all(v.shape.sections.shape[0] > 2 for v in airplane.volumes if v.group == "hinge_spar")
    assert list(mfg.check(airplane)) == []
    monkeypatch.setattr(wing_structure, "_SPAR_TOLERANCE", 1.0)
    found = [f for f in mfg.check(make()) if "thick" in f.what]
    assert {f.part for f in found} == {"Aileron false spar 1", "Aileron front spar 1"}
    assert all(f.amount < -1e-3 for f in found), found


def test_check_finds_a_rib_reaching_into_a_split_s_span():
    """An aileron on the outer panel only, and a rib 0.5 mm inboard of its end, which reaches 0.3 mm into the aileron's
    span: it is not cut (it would jam the aileron), so `mfg.check()` finds both spars' ends in it, 0.243 mm deep, in
    both halves; nothing else."""
    pytest.importorskip("manifold3d")  # Which measures the overlaps
    from aerosandbox.manufacturing.wing_structure import _Build

    surfaces = [asb.ControlSurface("Aileron", symmetric=False, hinge_point=0.72)]

    def make(stations):
        structure = mfg.WingStructure(items=[
            mfg.Ribs(stations, BALSA), mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM), mfg.LeadingEdge(SQUARE),
            mfg.TrailingEdge(SQUARE), mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30, spar=BALSA),
        ])  # fmt: skip
        wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=asb.Airfoil("naca2412")),
            asb.WingXSec(xyz_le=[0, 0.3, 0], chord=0.18, airfoil=asb.Airfoil("naca2412"), control_surfaces=surfaces),
            asb.WingXSec(xyz_le=[0, 0.5, 0], chord=0.13, twist_deg=-3, airfoil=asb.Airfoil("naca2412")),
        ])  # fmt: skip
        return structure, wing

    f1 = float(_Build(*make([0, 1]))._bays()[1])
    _, wing = make([0.0, 0.3, f1 - 0.5e-3 / 0.5, 0.8, 1.0])
    airplane = asb.Airplane(parts=[wing])
    found = mfg.check(airplane)
    assert sorted(f.part for f in found) == [
        "Aileron false spar 2 (mirror) / rib 3 (mirror)", "Aileron false spar 2 / rib 3",
        "rib 3 (mirror) / Aileron front spar 2 (mirror)", "rib 3 / Aileron front spar 2",
    ]  # fmt: skip
    assert {f.check for f in found} == {"interference"} and all("0.24" in f.what for f in found), found


def test_check_finds_a_hinge_spar_moved_by_0_05_mm(monkeypatch):
    """Both spars at the hinge built 0.05 mm aft of their places (the ribs cut to them): each found at its face on the
    gap, by 0.05 mm, and nothing else."""
    from aerosandbox.manufacturing.wing_structure import _Build

    faces = _Build._spar_faces
    monkeypatch.setattr(_Build, "_spar_faces", lambda self, *a: faces(self, *a) + onp.array([5e-5, 0, 0]))
    found = mfg.check(_glider(items=_with_hinge_spars(bevel_deg=30)))
    assert [(f.part, f.check) for f in found] == [("Aileron false spar 1", "sizing model"), ("Aileron front spar 1", "sizing model")]
    assert [f.amount for f in found] == pytest.approx([0.05, 0.05], abs=1e-9)
    assert "aft face lies 0.050 mm aft of the hinge point of 'Aileron'" in found[0].what


def test_check_faceted_brep_against_the_model(monkeypatch):
    """A B-rep of a wing whose root chord is 1% longer: its corners 2 mm off at the trailing edge, and its volume."""
    pytest.importorskip("cadquery")
    from aerosandbox.geometry import _cad

    build = _cad.wing_surface
    longer = {}

    def wrong(wing, *args, **kwargs):
        wing = wing.copy()
        wing.xsecs[0].chord = 1.01 * wing.xsecs[0].chord
        longer[wing.name] = float(wing.volume())
        return build(wing, *args, **kwargs)

    monkeypatch.setattr(_cad, "wing_surface", wrong)
    airplane = _glider(items=[mfg.Ribs(stations=[0.5], stock=BALSA)])
    found = {(f.part, f.unit): f.amount for f in _of(mfg.check(airplane), "sizing model")}
    assert found[("Wing", "mm")] == pytest.approx(1e3 * 0.01 * CHORD, rel=1e-6)
    given = float(airplane.wings[0].volume())
    assert found[("Wing", "mm^3")] == pytest.approx(1e9 * (longer["Wing"] - given), rel=1e-5)
    assert set(found) == {("Wing", "mm"), ("Wing", "mm^3"), ("Stabilizer", "mm"), ("Stabilizer", "mm^3")}


def test_check_structure_built_for_a_replaced_wing():
    """The wing moved up 1 mm after the structure was placed: the largest difference is 1 mm, on its flat top."""
    airplane = _glider()._placed().copy()  # A placed airplane: its structure, built already, stays
    wing = airplane.wings[0].copy()
    for xsec in wing.xsecs:
        xsec.xyz_le = onp.asarray(xsec.xyz_le) + [0, 0, 1e-3]
    airplane.wings = [wing, airplane.wings[1]]
    found = _of(mfg.check(airplane), "structure's wing")
    assert [f.part for f in found] == ["Wing structure"]
    assert found[0].amount == pytest.approx(1.0, rel=1e-6) and found[0].unit == "mm"


def test_check_film_bridges_hollows():
    """
    A film bridges the hollow aft lower side of the E387, and a little of its upper side at the trailing edge (0.055 mm),
    at each rib, deepest first: as deep as the section is from its convex hull, on the rib's piece there, where deeper
    than `tolerance_mm`. Without ribs, at the wing's cross-sections; only where the film covers. The convex airfoils of
    the clean gliders have no such findings.
    """
    e387 = asb.Airfoil("e387")
    airplane = _glider(airfoil=e387)  # Its ribs split by the web and at the aileron's hinge
    found = _of(mfg.check(airplane), "film bridges")
    assert [f.amount for f in found] == sorted((f.amount for f in found), reverse=True)

    def side(finding) -> str:
        return finding.what.split(" bridges a hollow of the ")[1].split()[0]

    assert {(f.part, side(f)) for f in found} == {(f"rib {r} tail", "lower") for r in range(1, 6)} | {
        (f"Aileron rib {r}", "upper") for r in range(1, 6)
    }
    assert all("the film of 'Wing structure'" in f.what and f.amount > 0.05 for f in found)
    section = shapely.Polygon(airplane.wings[0].section_at(0.5)[0].coordinates)
    depth = onp.max(shapely.distance(section.convex_hull.exterior, shapely.points(section.exterior.coords)))
    assert found[0].amount == pytest.approx(1e3 * depth, rel=1e-9) and found[0].unit == "mm"
    assert "lower side from x/c 0.155 to 1.000" in found[0].what
    assert {side(f) for f in _of(mfg.check(airplane, tolerance_mm=0.06), "film bridges")} == {"lower"}

    airplane = _glider(airfoil=e387, items=[mfg.Film(FILM, chord=(0, 0.6), side="lower")])
    found = _of(mfg.check(airplane), "film bridges")
    assert [f.part for f in found] == ["Wing structure"] * 2
    assert [f.what.split(", ")[0] for f in found] == [f"at cross-section {i} of the wing 'Wing'" for i in (1, 2)]
    assert float(found[0].what.split(" to ")[1].split(",")[0]) <= 0.6 and found[0].amount < 1e3 * depth


def test_check_raise_if_any_and_numbers_only():
    findings = mfg.Findings([mfg.Finding("rib 3", "inside the skin", "it reaches 1.000 mm out", 1.0, "mm")])
    with pytest.raises(ValueError, match="rib 3: it reaches 1.000 mm out"):
        findings.raise_if_any()
    opti = asb.Opti()
    airplane = _glider(items=[mfg.Ribs(stations=[0.5], stock=BALSA)], chords=(opti.variable(init_guess=0.2), CHORD))
    with pytest.raises(TypeError, match="sol"):
        mfg.check(airplane)


def test_check_describes_what_has_no_solid(tmp_path):
    """Pointed tips, a fin from a point and a step are ordinary solids; a flat plate has none and crossed sides no
    inside, which are findings that name the part, and `export_step()` goes on past them."""
    plate = asb.KulfanAirfoil("plate", upper_weights=onp.zeros(8), lower_weights=onp.zeros(8), leading_edge_weight=0,
                              TE_thickness=0)  # fmt: skip
    k = asb.Airfoil("naca0012").to_kulfan_airfoil().kulfan_parameters
    crossed = asb.KulfanAirfoil("crossed", **{**k, "lower_weights": k["lower_weights"] + onp.array([0, 0, 0, 0, .5, .5, .5, 0])})
    naca = asb.Airfoil("naca0010").repanel(n_points_per_side=25)  # Few points: the B-reps are quick

    def wing(name, sections, airfoil=naca, symmetric=True, hinge=None):  # (x, y, z, chord)
        surfaces = [] if hinge is None else [asb.ControlSurface("Elevon", hinge_point=hinge)]
        return asb.Wing(name=name, symmetric=symmetric, xsecs=[
            asb.WingXSec(xyz_le=s[:3], chord=s[3], airfoil=airfoil, control_surfaces=surfaces if i < len(sections) - 1 else [])
            for i, s in enumerate(sections)])  # fmt: skip

    airplane = asb.Airplane(name="Delta", parts=[  # Named as its wing
        wing("Delta", [(0, 0, 0, 0.5), (0.2, 0.25, 0, 0.3), (0.5, 0.4, 0.05, 0)], hinge=0.8),
        wing("Fin", [(0.3, 0, 0, 0), (0.35, 0, 0.1, 0.1)], symmetric=False),
        wing("Step", [(0, 0, -0.1, 0.2), (0, 0.1, -0.1, 0.2), (0, 0.1, -0.1, 0.15), (0, 0.2, -0.1, 0.15)]),
        wing("Tail", [(0.6, 0, 0, 0.1), (0.62, 0.15, 0, 0.0)], plate),
        wing("Canard", [(-0.3, 0, 0, 0.1), (-0.3, 0.1, 0, 0.1)], crossed),
        wing("Bowtie", [(0, 0, 0.2, 0.1), (0.04, 0.1, 0.2, 0.005), (0, 0.2, 0.2, 0.1)]),  # A neck, by the analyses' rule
    ])  # fmt: skip
    findings = mfg.check(airplane)
    assert [(f.part, f.check) for f in findings] == [("Tail", "valid geometry"), ("Canard", "valid geometry"), ("Bowtie", "valid geometry")]
    assert "narrows to a chord of 5.000 mm at cross-section 1, between parts of it" in findings[2].what
    assert findings[2].amount == pytest.approx(5)
    assert "no thickness from cross-section 0 to 1" in findings[0].what and "sheet" in findings[0].what
    assert "sides of its airfoil 'crossed' cross" in findings[1].what and "Change the airfoil" in findings[1].what
    assert findings[1].amount == pytest.approx(1e3 * 0.1 * -onp.min(crossed.local_thickness(onp.linspace(0, 1, 1001))), rel=0.05)
    if importlib.util.find_spec("cadquery") is not None:
        from aerosandbox.geometry._cad import adaptive_volume, wing_surface

        (delta, _) = wing_surface(airplane.wings[0], "spline").solids  # A cap of no area at the tip: its exact volume
        assert delta.isValid() and adaptive_volume(delta) * 2e-9 == pytest.approx(airplane.wings[0].volume(), rel=1e-6)
        with pytest.warns(UserWarning, match="Wing 'Tail': it has no thickness"):
            assembly = mfg.export_step(airplane, tmp_path / "delta.step")
        assert len(assembly.children) == 11 and assembly.name == "Delta (airplane)"
        assert [child.name for child in assembly.children][:2] == ["Delta", "Delta (mirror)"]  # Its own name


def test_check_finds_sides_that_cross_as_drawn():
    """Sides that cross by less than the analyses' tolerance (0.1% of the chord) still cross in what gets built: of a
    `KulfanAirfoil` given by its weights, and of coordinates. Sides that lie on each other (a sail, a flat plate) don't."""
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _sides_cross

    zero = onp.zeros(8)
    apart = onp.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.02, -0.03])  # Of the sides' weights: 0.06% near the trailing edge
    slight = asb.KulfanAirfoil("slight", upper_weights=apart / 2, lower_weights=-apart / 2, leading_edge_weight=0, TE_thickness=0)
    depth = -onp.min(slight.local_thickness(onp.linspace(0, 1, 2001)))
    assert 0 < depth < 1e-3 and _sides_cross(slight) is None  # Below the analyses' tolerance
    sail = asb.KulfanAirfoil("sail", upper_weights=zero + 0.05, lower_weights=zero + 0.05, leading_edge_weight=0, TE_thickness=0)
    plate = asb.KulfanAirfoil("plate", upper_weights=zero, lower_weights=zero, leading_edge_weight=0, TE_thickness=0)

    def wing(name, airfoil, z):
        return asb.Wing(name=name, xsecs=[asb.WingXSec(xyz_le=[0, y, z], chord=0.1, airfoil=airfoil) for y in (0, 0.1)])

    airplane = asb.Airplane(name="Sides", parts=[
        wing("Slight", slight, 0), wing("Coordinates", asb.Airfoil("slight", coordinates=slight.coordinates), 0.1),
        wing("Sail", sail, 0.2), wing("Plate", plate, 0.3),
    ])  # fmt: skip
    found = [f for f in mfg.check(airplane) if "sides of its airfoil" in f.what]
    assert [f.part for f in found] == ["Slight", "Coordinates"]
    assert found[0].amount == pytest.approx(1e3 * 0.1 * depth, rel=0.05)


def test_check_control_surface_travel():
    """Turned to the limits of its deflection, an aileron hinged below with a bevel of 30 degrees clears its fixed ribs
    to 20 degrees either way, but not 45 degrees up."""
    pytest.importorskip("manifold3d")

    def glider(limits):
        return _glider(items=[mfg.Ribs(stations=onp.linspace(0, 1, 3), stock=BALSA),
                              mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30)], limits=limits)  # fmt: skip

    assert list(mfg.check(glider((-20, 20)))) == []
    found = _of(mfg.check(glider((-45, 20))), "interference")
    assert found and all("Aileron rib" in f.part and "turned to -45.0 deg" in f.what and "deflection_limits_deg" in f.what
                         and "bevel_deg" in f.what for f in found)  # fmt: skip
    # The hinge turns only as far as all the surfaces on it allow: a flap on it, of (-20, 20), keeps it clear
    narrowed = glider((-45, 20))
    narrowed.parts[0].xsecs[0].control_surfaces.append(asb.ControlSurface("Flap", deflection_limits_deg=(-20, 20)))
    assert _of(mfg.check(narrowed), "interference") == []


def test_check_control_surface_travel_by_outer_surfaces():
    """Without a structure, by the outer surfaces: the ruddervators of a V-tail that meet at its root hit each other
    when they turn (about hinge lines that lean with the dihedral), and an elevator above a boom hits it turned down
    far enough; not where they start clear of the root, nor where the travel is less. (Its hinge line is square to
    the plane of symmetry: a swept one would turn the surfaces' roots into each other, flat too.)"""
    pytest.importorskip("manifold3d")

    def airplane(limits, root=0.0, dihedral_deg=35.0):
        surface = asb.ControlSurface("Ruddervator", hinge_point=0.7, deflection_limits_deg=limits)
        z = onp.tan(onp.radians(dihedral_deg))
        tail = asb.Wing(name="V-tail", symmetric=True, xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=0.1, airfoil=asb.Airfoil("naca0010"), control_surfaces=[] if root else [surface]),
            *([asb.WingXSec(xyz_le=[0, root, root * z], chord=0.1, airfoil=asb.Airfoil("naca0010"), control_surfaces=[surface])] if root else []),
            asb.WingXSec(xyz_le=[0.014, 0.2, 0.2 * z], chord=0.08, airfoil=asb.Airfoil("naca0010")),
        ])  # fmt: skip
        boom = asb.Fuselage(name="Boom", xsecs=[asb.FuselageXSec(xyz_c=[x, 0, -0.02], radius=0.006) for x in (-0.3, 0.12)])
        return asb.Airplane(name="V", parts=[tail, boom])

    found = _of(mfg.check(airplane((-15, 15))), "interference")
    assert found and {f.part for f in found} == {"V-tail: Ruddervator / V-tail (mirror)"}
    assert "turned to" in found[0].what and "clears at rest" in found[0].what and found[0].amount > 0
    assert _of(mfg.check(airplane((-15, 15), root=0.02)), "interference") == []
    # Flat, above the boom: only turned far enough down does it reach the boom
    assert _of(mfg.check(airplane((-10, 10), dihedral_deg=0.0)), "interference") == []
    found = _of(mfg.check(airplane((-10, 60), dihedral_deg=0.0)), "interference")
    assert [f.part for f in found] == ["V-tail: Ruddervator / Boom"] and "+60.0 deg" in found[0].what


def test_check_control_surface_travel_through_a_fuselage():
    """A trainer modeled from y = 0 through its fuselage, its halves tapered, so its hinge lines swept: the flaps and
    the one-piece elevator from the root turn into their mirror images only inside the fuselage, where the wing is not
    built, so nothing is found. With no fuselage, or on a thin boom, an overlap at the plane of symmetry is found where it
    needs a wider gap there than a builder leaves anyway, with its place and the cure, which clears it."""
    pytest.importorskip("manifold3d")

    def wing(name, rows, symmetric=True):  # rows: (x, y, z, chord, [its panel's control surfaces])
        return asb.Wing(name=name, symmetric=symmetric, xsecs=[
            asb.WingXSec(xyz_le=list(r[:3]), chord=r[3], airfoil=asb.Airfoil("naca2412"), control_surfaces=r[4] if len(r) > 4 else [])
            for r in rows])  # fmt: skip

    def surface(name, limits, symmetric=True):
        return [asb.ControlSurface(name, symmetric=symmetric, hinge_point=0.75, deflection_limits_deg=limits)]

    z = onp.tan(onp.radians(5))
    main = wing("Wing", [(0, 0, 0, 0.25, surface("Flap", (0, 40))), (0, 0.3, 0.3 * z, 0.225, surface("Aileron", (-25, 15), False)), (0.07, 0.8, 0.8 * z, 0.18)])
    fin = wing("Fin", [(0.8, 0, 0, 0.14, surface("Rudder", (-30, 30))), (0.88, 0, 0.18, 0.07)], symmetric=False)

    def tail(start=0.0, sweep_deg=None):
        if sweep_deg is None:  # Tapered: its hinge line at 75% of the chord swept
            return wing("Htail", [(0.8, 0, 0, 0.12, surface("Elevator", (-20, 20))), (0.84, 0.2, 0, 0.08)])
        rows = [(0.8 + y * onp.tan(onp.radians(sweep_deg)), y, 0, 0.3) for y in (start, start + 0.4)]  # Of one chord
        return wing("Htail", [(*rows[0], surface("Elevator", (-20, 20))), rows[1]])

    fuselage = asb.Fuselage(name="Fuselage", xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r) for x, r in
                                                     [(-0.3, 0.0), (-0.25, 0.05), (0.2, 0.06), (0.9, 0.02), (1.0, 0.01)]])  # fmt: skip
    assert _of(mfg.check(asb.Airplane(name="Trainer", parts=[main, tail(), fin, fuselage])), "interference") == []
    # No fuselage: a hinge swept 2 degrees needs less of a gap at the plane of symmetry than a builder leaves anyway
    assert _of(mfg.check(asb.Airplane(parts=[tail(sweep_deg=2)])), "interference") == []
    # Swept 20 degrees, it needs more: found, with its place and the gap to leave, also on a boom of 1 mm radius
    found = _of(mfg.check(asb.Airplane(parts=[tail(sweep_deg=20)])), "interference")
    assert {f.part for f in found} == {"Htail: Elevator / Htail (mirror)"} and all(0 < f.amount for f in found)
    (gap,) = {float(re.findall(r"Leave a gap of ([\d.]+) mm or more at its end at the plane of symmetry", f.what)[0]) for f in found}
    assert re.search(r"where x = [-\d.]+ to [-\d.]+ mm, y = -[\d.]+ to [\d.]+ mm, z = ", found[0].what)
    assert 1 < gap < 10 and "whatever is beside it" in found[0].what
    boom = asb.Fuselage(name="Boom", xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=0.001) for x in (0.3, 1.5)])
    assert {f.part for f in _of(mfg.check(asb.Airplane(parts=[tail(sweep_deg=20), boom])), "interference")} == {"Htail: Elevator / Htail (mirror)"}
    # The cure: the tail, and its elevator, end that gap from the plane of symmetry, nothing beside them
    assert _of(mfg.check(asb.Airplane(parts=[tail(start=1e-3 * gap, sweep_deg=20)])), "interference") == []


def test_check_printed_wall_too_thin():
    """A part of a stock with a `min_wall`: a plate 0.5 mm thick of PETG (0.8 mm), by its thickness; 2 mm passes."""
    petg = mfg.STOCKS["PETG filament 1.75 mm"]
    for thickness in (0.5e-3, 2e-3):
        plate = asb.Volume(name="bracket", group="printed", stock=petg, shape=asb.Box([0.02, 0.02, thickness]))
        found = _of(mfg.check(asb.Airplane(parts=[plate])), "too thin")
        assert [f.amount for f in found] == ([pytest.approx(0.5)] if thickness < 1e-3 else [])
        assert all("thinner than 0.800 mm, what its stock 'PETG filament 1.75 mm' makes well" in f.what for f in found)
    # A ring of 0.6 mm wall and 4 mm height, of 3200 triangles, by the rays that its boxes lead to: its wall, all over its sides
    t = onp.linspace(0, 2 * onp.pi, 400, endpoint=False)
    circle = onp.stack([onp.cos(t), onp.sin(t)], axis=1)
    ring = asb.Volume(name="ring", group="printed", stock=petg, shape=asb.Extrusion(0.03 * circle, 0.004, holes=[0.0294 * circle[::-1]]))
    (found,) = _of(mfg.check(asb.Airplane(parts=[ring])), "too thin")
    assert found.amount == pytest.approx(0.6, abs=1e-3)
    sides = float(re.findall(r"over ([\d.]+) mm\^2", found.what)[0])
    assert sides == pytest.approx(2 * onp.pi * (30 + 29.4) * 4, rel=1e-3)


@pytest.mark.parametrize("sweep_deg", [0.0, 30.0])
def test_check_rib_outlines_have_no_repeated_points(sweep_deg):
    """The ribs' cuts (unions of the stock's hulls) left points on points, edges of no length, so manifold3d refused a
    rib moved 1 mm out of place, and `mfg.check()` raised: none is left, and that move is a finding."""
    for volume in _glider(sweep_deg=sweep_deg, tabs=mfg.JigTabs(datum_z=-0.02)).volumes:
        if volume.group == "rib":
            for ring in [volume.shape.outline, *volume.shape.holes]:
                ring = onp.asarray(ring)
                assert onp.min(onp.linalg.norm(onp.roll(ring, -1, axis=0) - ring, axis=1)) > 1e-9, volume.name


def test_check_rib_moved_up_by_its_structure(monkeypatch):
    """A structure's own rib 3 tail built 1 mm up (tabs and all): found out of the skin, no error of manifold3d."""
    import shapely.affinity

    from aerosandbox.manufacturing.wing_structure import _Build

    build = _Build._rib_volume

    def moved(self, st, piece, item, name):
        return build(self, st, shapely.affinity.translate(piece, 0, 1e-3) if name == "rib 3 tail" else piece, item, name)

    monkeypatch.setattr(_Build, "_rib_volume", moved)
    found = [f for f in mfg.check(_glider(tabs=mfg.JigTabs(datum_z=-0.02))) if f.part.startswith("rib 3 tail")]
    assert {f.check for f in found} >= {"inside the skin"}
    assert not [f for f in found if "not closed" in f.what]
