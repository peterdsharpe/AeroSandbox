"""A wing's structure as parts (`mfg.WingStructure`): insets, notches, layer schedules, formed sheets, splits, masses."""

import importlib.util
import re

import numpy as onp
import pytest
import shapely

import aerosandbox as asb
import aerosandbox.manufacturing as mfg
from aerosandbox.manufacturing.checks import _ruled_departure
from aerosandbox.manufacturing.wing_structure import _INSIDE, _Build, _rotation_frame, _size

BALSA = mfg.STOCKS["balsa sheet 1/16 in, medium"]
THIN = mfg.STOCKS["balsa sheet 1/32 in, medium"]
CARBON = mfg.STOCKS["carbon strip 0.3 x 3 mm"]
SQUARE = mfg.STOCKS["balsa strip 3 x 3 mm, medium"]
FILM = mfg.STOCKS["covering film 30 g/m^2 (light)"]

# A hexagonal airfoil, flat from 20% to 60% of the chord on both sides, with a reflex dent at 15% on the lower side
HEXAGON = asb.Airfoil(
    "hexagon",
    coordinates=onp.array(
        [[1, 0], [0.6, 0.06], [0.2, 0.06], [0, 0], [0.1, -0.04], [0.15, -0.02], [0.2, -0.04], [0.6, -0.04], [1, 0]]
    ),
)


def _wing(airfoil=HEXAGON, sweep_deg=0.0, chords=(0.2, 0.2), twist_deg=0.0, dihedral=0.0, surfaces=(), span=0.5):
    tip = [span * onp.tan(onp.radians(sweep_deg)), span, dihedral]
    return asb.Wing(name="Wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=chords[0], airfoil=airfoil, control_surfaces=list(surfaces)),
        asb.WingXSec(xyz_le=tip, chord=chords[1], twist_deg=twist_deg, airfoil=airfoil),
    ])  # fmt: skip


def _distance_to_line(point, a, b):
    d = (b - a) / onp.linalg.norm(b - a)
    q = point - a
    return abs(q[0] * d[1] - q[1] * d[0])


def test_structure_dbox_insets_only_its_stretch_mitered():
    t = _size(THIN, "thickness")
    build = _Build(mfg.WingStructure(items=[mfg.Skin(THIN, chord=(0, 0.3))]), _wing())
    inset, points, xc, sides, distances, _, steps = build.inset(build.station(0.5))
    m = len(points)
    middle = (xc + onp.roll(xc, -1)) / 2
    covered = (middle <= 0.3) & (sides != "")
    assert onp.allclose(distances[covered], t, rtol=1e-12) and onp.all(distances[~covered] == 0)
    # Each offset point lies exactly its edges' distances from them: two points at a step, one (mitered) elsewhere
    k = 0
    for i in range(m):
        before, after = (i - 1) % m, i
        lines = [(points[e], points[(e + 1) % m], distances[e]) for e in (before, after)]
        if steps[i]:
            for (a, b, d), q in zip(lines, inset[k : k + 2]):
                assert _distance_to_line(q, a, b) == pytest.approx(d, abs=1e-15)
            k += 2
        else:
            for a, b, d in lines:
                assert _distance_to_line(inset[k], a, b) == pytest.approx(d, abs=1e-15)
            k += 1
    # The reflex dent (lower side, 15% of the chord) is mitered: one point, t from both its edges, inside the dent
    dent = int(onp.flatnonzero(onp.isclose(xc, 0.15))[0])
    assert not steps[dent]
    assert onp.count_nonzero(steps) == 2  # The D-box's two ends, at 30% of the chord
    # Aft of the D-box the rib reaches the outline
    rib = build.inner_polygon(build.station(0.5))
    aft = points[(xc > 0.35) & (xc < 0.95)]
    assert onp.max(shapely.distance(shapely.points(aft), rib.exterior)) < 1e-15


def test_structure_rib_at_an_angle_gets_t_over_cos():
    t, angle = _size(THIN, "thickness"), 20.0
    normal = [0.0, onp.cos(onp.radians(angle)), onp.sin(onp.radians(angle))]
    build = _Build(mfg.WingStructure(items=[mfg.Skin(THIN)]), _wing())
    station = build.station(0.5, (build.station(0.5).origin, onp.array(normal)))
    _, points, xc, sides, distances, _, _ = build.inset(station)
    after = onp.roll(xc, -1)
    flat = (sides == "lower") & (xc >= 0.2) & (after <= 0.6) & (after > xc)  # Edges along x
    assert onp.any(flat)
    # (to 1e-9: the rulings' directions come from the sections 1e-6 m to each side)
    assert onp.allclose(distances[flat], t / onp.cos(onp.radians(angle)), rtol=1e-9, atol=0)
    square = build.station(0.5)  # In the section's plane, normal to this skin: t
    assert onp.allclose(build.inset(square)[4][flat], t, rtol=1e-12)


def _cap():
    return mfg.SparCap(x_over_c=0.4, layers=[mfg.Layer(CARBON, ends_at=1.0), mfg.Layer(CARBON, ends_at=0.6)])


def test_structure_notch_depth_and_layer_schedule():
    cap = _cap()
    structure = mfg.WingStructure(items=[mfg.Ribs([0.5, 0.8], BALSA), cap, mfg.Skin(THIN, chord=(0, 0.3))])
    wing = _wing(chords=(0.24, 0.16))
    wing.parts = [structure]
    volumes = asb.Airplane(parts=[wing]).volumes[::2]
    t = _size(CARBON, "thickness")
    for f, layers in [(0.0, 2), (0.3, 2), (0.6, 2), (0.6 + 1e-9, 1), (1.0, 1)]:
        assert cap.thickness_at(f) == pytest.approx(layers * t, rel=1e-15)
    # Each layer ends at its own station
    build = _Build(structure, wing)
    end = build.station(0.6).to_3d(build.on_cover(build.station(0.6), "upper", 0.4)[0])
    second = [v for v in volumes if v.name.startswith("spar cap 1 upper layer 2")]
    assert onp.max([v.shape.path[-1, 1] for v in second]) == pytest.approx(end[1], abs=1e-12)
    # The notch is as deep as the stack, measured along the skin's inward normal from the skin's inside
    for r, f in enumerate([0.5, 0.8]):
        rib = next(v for v in volumes if v.name == f"rib {r + 1}")
        polygon = shapely.Polygon(rib.shape.outline, rib.shape.holes)
        point, _, normal = build.on_cover(build.station(f), "upper", 0.4)
        ray = shapely.LineString([point, point + normal * 0.01])
        hit = ray.intersection(polygon.exterior)
        depth = onp.min(onp.linalg.norm(shapely.get_coordinates(hit) - point, axis=1))
        # The stack normal to the skin, and what its slope adds through the rib's thickness (it clears the cap there too)
        assert 0 <= depth - cap.thickness_at(f) * onp.linalg.norm(normal) < 2e-5


def test_structure_parts_lie_inside_the_wing():
    """Within 0.2 mm: a rib's faces, half its thickness off its section, on a tapered wing (here 0.8 mm x 0.1); a
    Sweep's square end on a swept end plane (half its width x tan(sweep)); and a Sweep's height that keeps one direction
    over a twisted bay."""
    surfaces = [asb.ControlSurface("Aileron", symmetric=False, hinge_point=0.75)]
    wing = _wing(asb.Airfoil("naca2412"), sweep_deg=3, chords=(0.2, 0.14), twist_deg=-2, dihedral=0.03, surfaces=surfaces)
    wing.parts = [mfg.WingStructure(items=[
        mfg.Ribs(stations=onp.linspace(0, 1, 5), stock=BALSA, lightening_holes=[0.5]), _cap(), mfg.ShearWeb(THIN),
        mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM), mfg.LeadingEdge(SQUARE), mfg.TrailingEdge(SQUARE),
        mfg.Spar(mfg.STOCKS["carbon rod 2 mm"], x_over_c=0.6),
        mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30),
    ])]  # fmt: skip
    airplane = asb.Airplane(parts=[wing])
    placed = airplane.wings[0]
    volumes = airplane.volumes
    groups = {v.group for v in volumes}
    assert groups == {"rib", "spar_cap", "shear_web", "skin", "film", "leading_edge", "trailing_edge", "spar"}
    for volume in volumes[::2]:  # Each part, not its mirror image
        points = volume.mesh()[0]
        worst = max(onp.max(placed.signed_distance(chunk)) for chunk in onp.array_split(points, max(1, len(points) // 2000)))
        assert worst < 2e-4, volume.name


def test_structure_aileron_splits_at_its_hinge_over_its_sections():
    gap, hinge = 1e-3, 0.7
    surfaces = [asb.ControlSurface("Aileron", symmetric=False, hinge_point=hinge)]
    stations = [0.1, 0.4, 0.7, 0.9]
    structure = mfg.WingStructure(items=[
        mfg.Ribs(stations, BALSA), mfg.Skin(THIN), mfg.TrailingEdge(SQUARE),
        mfg.ControlSurfaceSplit("Aileron", gap=gap, bevel_deg=30, hinge="lower"),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=HEXAGON),
        asb.WingXSec(xyz_le=[0, 0.3, 0], chord=0.2, airfoil=HEXAGON, control_surfaces=surfaces),
        asb.WingXSec(xyz_le=[0.02, 0.5, 0], chord=0.15, airfoil=HEXAGON),
    ])  # fmt: skip
    groups = structure._parts_in(wing)
    aileron = next(g for g in groups if g.name == "Aileron")
    start = onp.cumsum([0, 0.3, onp.hypot(0.02, 0.2)])  # Not needed by the split: span by the quarter-chord line
    build = _Build(structure, wing)
    f0, f1 = build.xsec_fractions[1], build.xsec_fractions[2]
    assert f0 == pytest.approx(start[1] / start[2], rel=1e-2)
    moving_ribs = {v.name for v in aileron.parts if v.group == "rib"}
    assert moving_ribs == {f"Aileron rib {r + 1}" for r, f in enumerate(stations) if f0 <= f <= f1}
    assert {v.group for v in aileron.parts} == {"rib", "skin", "trailing_edge"}
    ribs = {v.name: v for g in groups if g.name == "ribs" for v in g.parts}
    for r, f in enumerate(stations):
        station = build.station(f)
        lower, xc = station.side("lower")
        u_h = onp.interp(hinge, xc, lower[:, 0])
        fixed = ribs[f"rib {r + 1}"].shape.outline
        if f0 <= f <= f1:
            moving = next(v for v in aileron.parts if v.name == f"Aileron rib {r + 1}").shape.outline
            assert onp.max(fixed[:, 0]) == pytest.approx(u_h, abs=1e-12)
            # The gap from the hinge point, and the bevel opening toward the upper side: the front face's points lie on
            # the line through (u_h + gap, v_h) that leans aft by 30 degrees going up
            v_h = onp.interp(hinge, xc, lower[:, 1])
            front = moving[moving[:, 0] < u_h + gap + 0.01]
            lean = (front[:, 0] - u_h - gap) / (front[:, 1] - v_h)
            assert len(front) >= 2 and onp.allclose(lean, onp.tan(onp.radians(30)), rtol=1e-9)
        else:
            assert onp.max(fixed[:, 0]) > u_h + 0.1 * station.chord
    # The skins split at the hinge only in the aileron's bay; the trailing edge stock there moves with it
    assert {v.name for v in aileron.parts if v.group != "rib"} == {
        "Aileron skin 1.2 upper aft", "Aileron skin 1.2 lower aft", "Aileron trailing edge 2"
    }


def _crossing(line, origin, normal):
    """Where a polyline (k, 3), straight between its points, crosses a plane."""
    d = (line - origin) @ normal
    j = int(onp.flatnonzero(d[:-1] * d[1:] <= 0)[0])
    s = d[j] / (d[j] - d[j + 1])
    return line[j] + s * (line[j + 1] - line[j])


def test_structure_hinge_spars_close_the_ribs_ends_at_the_gap():
    """
    With `spar=`, the aileron's swept, tapered panel gets a false spar and the aileron a front spar: the false spar's
    aft face square to the chord at the hinge point, the front spar's front face 1 mm aft of it, leaning 30 degrees (the
    gap and the bevel kept), at both ends; each face from the covers' inside on the lower side to the upper's; the
    faces the stock's thickness apart normal to them (t / cos in the planes, where the hinge line is swept); and each
    rib ending on a spar's face where it lies in the rib, to 1e-9 m.
    """
    gap, hinge, bevel = 1e-3, 0.7, 30.0
    t, t_rib = _size(BALSA, "thickness"), _size(BALSA, "thickness")
    surfaces = [asb.ControlSurface("Aileron", symmetric=False, hinge_point=hinge)]
    stations = [0.1, 0.4, 0.7, 0.9]
    structure = mfg.WingStructure(items=[
        mfg.Ribs(stations, BALSA), mfg.Skin(THIN), mfg.TrailingEdge(SQUARE),
        mfg.ControlSurfaceSplit("Aileron", gap=gap, bevel_deg=bevel, hinge="lower", spar=BALSA),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=HEXAGON),
        asb.WingXSec(xyz_le=[0, 0.3, 0], chord=0.2, airfoil=HEXAGON, control_surfaces=surfaces),
        asb.WingXSec(xyz_le=[0.04, 0.5, 0], chord=0.15, airfoil=HEXAGON),
    ])  # fmt: skip
    groups = {g.name: g.parts for g in structure._parts_in(wing)}
    build = _Build(structure, wing)
    f0, f1 = build.xsec_fractions[1], build.xsec_fractions[2]
    assert [v.name for v in groups["false spars"]] == ["Aileron false spar 2"]
    front = [v for v in groups["Aileron"] if v.group == "hinge_spar"]
    assert [v.name for v in front] == ["Aileron front spar 2"]
    lean = onp.tan(onp.radians(bevel))
    ribs = {v.name: v.shape.outline for parts in groups.values() for v in parts if v.group == "rib"}
    swept = False
    for spar, moves in ((groups["false spars"][0], False), (front[0], True)):
        assert spar.stock is BALSA and spar.shape.thickness == t
        faces = spar.shape._sides()  # (front, aft), station, (lower, upper), xyz
        # Not twisted: each face is planar, the other the thickness from it
        a, b, c = faces[0, 0, 0], faces[0, 0, 1], faces[0, 1, 0]
        n = onp.cross(b - a, c - a)
        n /= onp.linalg.norm(n)
        assert onp.max(onp.abs((faces[0].reshape(-1, 3) - a) @ n)) < 1e-12
        assert onp.abs((faces[1].reshape(-1, 3) - a) @ n) == pytest.approx([t] * faces[1, ..., 0].size, abs=1e-12)
        for k, f in ((0, f0), (-1, f1)):
            st = build.station(f)
            uv = st.to_plane(faces[:, k])  # (face, point, (u, v))
            lower, xc = st.side("lower")
            u_h, v_h = onp.interp(hinge, xc, lower[:, 0]), onp.interp(hinge, xc, lower[:, 1])
            on_gap = uv[0] if moves else uv[1]
            assert on_gap[:, 0] - (lean if moves else 0.0) * (on_gap[:, 1] - v_h) == pytest.approx([u_h + gap * moves] * 2, abs=1e-12)
            inner = build.inner_polygon(st)
            assert onp.max(shapely.distance(shapely.points(uv.reshape(-1, 2)), inner.exterior)) < 1e-12
            apart = abs(uv[1, 0, 0] - uv[0, 0, 0]) / onp.hypot(1, lean * moves)  # In the plane, normal to the faces
            swept |= apart > t * (1 + 1e-6)
        # Each rib in the panel ends on the spar's face, where it crosses the rib's faces (on its lower or upper edge)
        for r, f in enumerate(stations):
            if not f0 <= f <= f1:
                continue
            st = build.station(f)
            lower, xc = st.side("lower")
            v_h = onp.interp(hinge, xc, lower[:, 1])
            face = faces[1] if moves else faces[0]  # Its face on the rib: (station, (lower, upper), xyz)
            points = st.to_plane(onp.array([_crossing(face[:, i], st.origin + s * t_rib / 2 * st.normal, st.normal)
                                            for i in (0, 1) for s in (-1, 1)]))  # fmt: skip
            outline = ribs[f"Aileron rib {r + 1}" if moves else f"rib {r + 1}"]
            if moves:
                line = lambda p: p[:, 0] - lean * (p[:, 1] - v_h)
                assert onp.min(line(outline)) == pytest.approx(onp.max(line(points)), abs=1e-9)
            else:
                assert onp.max(outline[:, 0]) == pytest.approx(onp.min(points[:, 0]), abs=1e-9)
    assert swept  # The fit of the faces to the thickness was needed


def test_structure_hinge_spars_have_sections_where_their_bay_twists():
    """Swept 60 degrees, twisted -8, tapered 0.4: within the bay, the spars get sections, each one's faces exact
    (`_spar_faces()`), until their straight pieces lie within 0.25 um of the faces between them. So their long edges
    stay inside the wing (they reached 98 um out of it without sections), and the mesh's volume is the flat pattern's,
    to 1e-3 (0.7% less without sections, at 30 degrees of sweep)."""
    surfaces = [asb.ControlSurface("Aileron", symmetric=False, hinge_point=0.75)]
    wing = _wing(asb.Airfoil("naca2412"), sweep_deg=60, chords=(0.2, 0.08), twist_deg=-8, surfaces=surfaces)
    structure = mfg.WingStructure(items=[
        mfg.Ribs(onp.linspace(0, 1, 5), BALSA), mfg.Film(FILM), mfg.TrailingEdge(SQUARE),
        mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30, spar=BALSA),
    ])  # fmt: skip
    groups = {g.name: g.parts for g in structure._parts_in(wing)}
    spars = [v for parts in groups.values() for v in parts if v.group == "hinge_spar"]
    assert len(spars) >= 2
    for spar in spars:
        faces = spar.shape._sides()  # (face, station, point, xyz)
        assert faces.shape[1] > 2, spar.name
        edges = onp.concatenate([onp.linspace(faces[:, j], faces[:, j + 1], 21) for j in range(faces.shape[1] - 1)])
        assert onp.max(wing.signed_distance(edges.reshape(-1, 3))) < 1e-9, spar.name  # Inside, or on the tip's plane
        points, triangles = spar.shape.mesh()
        a, b, c = (points[triangles[:, k]] for k in range(3))
        volume = abs(onp.sum(a * onp.cross(b, c)) / 6)
        assert volume == pytest.approx(spar.shape.volume(), rel=1e-3), spar.name


@pytest.mark.parametrize("span", [0.5, 1.0])
def test_structure_hinge_spars_weigh_their_stock_and_fit_its_sheets(span):
    """
    On the uncovered hexagon, 0.25 (c - u) deep aft of 60% of the chord, a spar is as deep as that at its mid-surface:
    the false spar's, t / 2 ahead of the hinge point, and the front spar's, gap + t / 2 aft of it (no bevel). Each weighs
    its stock's density x t x its depth x its length, which `mfg.compare_mass()` sets beside a model's; one longer than
    its sheet (36 in, less 2 mm) comes in even pieces along the span.
    """
    gap, hinge, chord = 1e-3, 0.75, 0.2
    t = _size(BALSA, "thickness")
    wing = _wing(span=span, surfaces=[asb.ControlSurface("Aileron", symmetric=False, hinge_point=hinge)])
    wing.parts = [mfg.WingStructure(items=[
        mfg.Ribs(onp.linspace(0, 1, 5), BALSA), mfg.ControlSurfaceSplit("Aileron", gap=gap, spar=BALSA),
    ])]  # fmt: skip
    airplane = asb.Airplane(parts=[wing])
    depth = lambda u: 0.25 * (chord - u)
    u_h = hinge * chord
    expected = 2 * BALSA.density * t * span * (depth(u_h - t / 2) + depth(u_h + gap + t / 2))  # Both halves
    assert mfg.bill_of_materials(airplane).mass_by_group()["hinge_spar"] == pytest.approx(expected, rel=1e-12)
    row = next(r for r in mfg.compare_mass(airplane, {"hinge_spar": expected}) if r["group"] == "hinge_spar")
    assert row["within tolerance"] and abs(row["difference"]) < 1e-12
    spars = [v for v in airplane.volumes[::2] if v.group == "hinge_spar"]
    pieces = [""] if span < 0.9 else [" piece 1", " piece 2"]
    assert [v.name for v in spars] == [f"Aileron {kind} spar 1{p}" for kind in ("false", "front") for p in pieces]
    for v in spars:
        flat = v.shape.flat.outline
        assert onp.ptp(flat[:, 0]) == pytest.approx(span / len(pieces), rel=1e-12)  # Along its grain
        assert onp.ptp(flat[:, 0]) <= 36 * 0.0254 - 2e-3  # The sheet as sold, less 1 mm at each end


def test_structure_swept_cap_weighs_one_over_cos_sweep():
    def cap_mass(sweep_deg):
        wing = _wing(sweep_deg=sweep_deg)
        wing.parts = [mfg.WingStructure(items=[mfg.SparCap(0.4, [mfg.Layer(CARBON)], side="upper")])]
        return mfg.bill_of_materials(asb.Airplane(parts=[wing])).mass_by_group()["spar_cap"]

    assert cap_mass(30) / cap_mass(0) == pytest.approx(1 / onp.cos(onp.radians(30)), rel=1e-12)


def test_structure_formed_skin_unrolls_to_its_area():
    wing = _wing(asb.Airfoil("naca2412"), sweep_deg=10, chords=(0.25, 0.12))  # Tapered, not twisted: developable
    wing.parts = [mfg.WingStructure(items=[mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM)])]
    sheets = [v for v in asb.Airplane(parts=[wing]).volumes if v.group in ("skin", "film")]
    assert len(sheets) == 8  # Each half's film, and its D-box (0.62 c = 155 mm wide at the root) in three planks
    for v in sheets:
        assert v.shape.area() == pytest.approx(v.shape.surface_area(), rel=1e-9)
        assert v.stock is not None
        assert v.mass_properties().mass == pytest.approx(v.shape.area() * v.shape.thickness * v.stock.density, rel=1e-12)
    # A panel by hand: a flat trapezoid bent along a ruling
    sheet = asb.FormedSheet([[[0, 0, 0], [0.1, 0, 0], [0.1, 0, 0.1]], [[0, 1, 0], [0.2, 1, 0], [0.2, 1, 0.2]]], 1e-3)
    assert sheet.area() == pytest.approx(0.15 + 0.15 * onp.sqrt(1.01), rel=1e-12)
    grown = asb.FormedSheet(sheet.sections, 1e-3, overlap=0.01)
    assert grown.area() > sheet.area() + 0.01 * 2.4


def test_structure_bill_of_materials_by_hand():
    span, chord = 0.5, 0.2
    t_cap, w_cap, t_web, t_rib = _size(CARBON, "thickness"), _size(CARBON, "width"), _size(THIN, "thickness"), _size(BALSA, "thickness")
    stations = [0, 0.5, 1]
    wing = _wing(span=span, chords=(chord, chord))
    wing.parts = [mfg.WingStructure(items=[
        mfg.Ribs(stations, BALSA), mfg.SparCap(0.4, [mfg.Layer(CARBON)]), mfg.ShearWeb(THIN), mfg.TrailingEdge(SQUARE),
    ])]  # fmt: skip
    airplane = asb.Airplane(parts=[wing])
    bom = mfg.bill_of_materials(airplane)
    groups = bom.mass_by_group()
    depth = 0.1 * chord  # The flat stretch's depth
    web_height = depth - 2 * t_cap
    # The rib: the hexagon less two notches and the web's slot (between the notches), up to the trailing-edge stock
    hexagon = shapely.Polygon(onp.asarray(HEXAGON.coordinates) * chord)
    te = next(v for v in airplane.volumes if v.group == "trailing_edge").shape.path[0]
    rib_area = hexagon.intersection(shapely.box(-1, -1, te[0] - _size(SQUARE, "width") / 2, 1)).area - 2 * w_cap * t_cap - t_web * web_height
    assert groups["rib"] == pytest.approx(2 * len(stations) * rib_area * t_rib * BALSA.density, rel=1e-9)
    assert groups["spar_cap"] == pytest.approx(2 * 2 * w_cap * t_cap * span * CARBON.density, rel=1e-12)
    assert groups["shear_web"] == pytest.approx(2 * web_height * span * t_web * THIN.density, rel=1e-12)
    assert groups["trailing_edge"] == pytest.approx(2 * _size(SQUARE, "width") * _size(SQUARE, "thickness") * span * SQUARE.density, rel=1e-12)
    assert bom.total_mass() == pytest.approx(airplane.mass_properties().mass, rel=1e-12)
    assert airplane.mass_properties().y_cg == pytest.approx(0, abs=1e-15)
    rows = mfg.compare_mass(airplane, model={"rib": groups["rib"] * 1.01, "spar_cap": groups["spar_cap"]}, tolerance=0.05)
    assert {row["group"] for row in rows} >= {"rib", "spar_cap"}
    double = mfg.compare_mass(airplane, model={"Wing": 0.05})  # The model also gives the wing, with its structure, a mass
    assert double[0]["note"].startswith("double count")


def test_structure_needs_numbers():
    opti = asb.Opti()
    wing = _wing(chords=(opti.variable(init_guess=0.2), 0.2))
    wing.parts = [mfg.WingStructure(items=[mfg.Ribs([0, 1], BALSA)])]
    with pytest.raises(TypeError, match=r"sol\(airplane\)"):
        asb.Airplane(parts=[wing]).volumes
    with pytest.raises(TypeError, match="must be a part of a Wing"):
        asb.Airplane(parts=[mfg.WingStructure(items=[])]).volumes


def test_structure_solids():
    pytest.importorskip("cadquery")
    wing = _wing()
    wing.parts = [mfg.WingStructure(items=[mfg.Ribs([0.5], BALSA), mfg.Skin(THIN, chord=(0, 0.3)), mfg.SparCap(0.4, [mfg.Layer(CARBON)])])]
    for v in asb.Airplane(parts=[wing]).volumes[::2]:
        solid = v.shape._solid()
        assert solid.isValid()
        assert asb.BRep(solid).volume() == pytest.approx(v.shape.volume() if v.group != "skin" else v.shape.surface_area() * v.shape.thickness, rel=2e-3)


def test_structure_jig_tabs_stand_on_the_datum():
    datum = -0.03
    wing = _wing(asb.Airfoil("naca2412"), chords=(0.2, 0.14), twist_deg=-4, dihedral=0.05)
    wing.parts = [mfg.WingStructure(items=[mfg.Ribs([0.2, 0.9], BALSA, tabs=mfg.JigTabs(datum_z=datum))])]
    for rib in asb.Airplane(parts=[wing]).volumes[::2]:
        points = rib.mesh()[0]  # In airplane axes, which are the wing's here
        assert onp.min(points[:, 2]) == pytest.approx(datum, abs=1e-12)
        lowest = points[onp.isclose(points[:, 2], datum, atol=1e-12)]
        assert len(lowest) == 4  # The two tabs' bottom edges, on the lower face (the rib leans with the dihedral)


def _sized_airplane(chord):
    """A wing with a structure, its root chord `chord` (a number or an unknown of an `Opti`)."""
    foil = asb.Airfoil("naca2412")
    structure = mfg.WingStructure(name="Wing structure", items=[
        mfg.Ribs(stations=onp.linspace(0, 1, 4), stock=BALSA), _cap(), mfg.Skin(THIN, chord=(0, 0.3)),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=chord, airfoil=foil),
        asb.WingXSec(xyz_le=[0.02, 0.6, 0.03], chord=0.12, airfoil=foil),
    ])  # fmt: skip
    return asb.Airplane(name="Sized", parts=[wing])


def _same(a, b) -> bool:
    """Whether two lists of placed volumes are the same, bit for bit."""
    def numbers(v):
        shape = v.shape
        arrays = [getattr(shape, k) for k in ("outline", "path", "sections") if hasattr(shape, k)]
        arrays += list(getattr(shape, "holes", [])) + [v._xyz, v._axes]
        return [onp.asarray(x) for x in arrays]

    return len(a) == len(b) and all(
        x.name == y.name and all(onp.array_equal(p, q) for p, q in zip(numbers(x), numbers(y))) for x, y in zip(a, b)
    )


def test_structure_with_unknowns_lets_analyses_run(tmp_path):
    opti = asb.Opti()
    chord = opti.variable(init_guess=0.2, lower=0.1, upper=0.3)
    airplane = _sized_airplane(chord)
    op_point = asb.OperatingPoint(velocity=10, alpha_deg=4)
    for analysis in (asb.VortexLatticeMethod, asb.LiftingLine):
        analysis(airplane=airplane, op_point=op_point).run()
    aero = asb.AeroBuildup(airplane=airplane, op_point=op_point).run()
    opti.subject_to(aero["L"] >= 6.0)
    opti.minimize(aero["D"])
    # Reading the structure's numbers raises the error of `numbers_only()`, naming the structure; never leaves it out
    with pytest.raises(TypeError, match=r"The structure 'Wing structure'.*unknowns of an `Opti`"):
        airplane.volumes
    with pytest.raises(TypeError, match=r"The structure 'Wing structure'.*unknowns of an `Opti`"):
        airplane._placed().volumes
    with pytest.raises(TypeError, match="unknowns of an `Opti`"):
        airplane.mass_properties()
    with pytest.raises(TypeError, match="unknowns of an `Opti`"):
        mfg.bill_of_materials(airplane)
    with pytest.raises(TypeError, match="unknowns of an `Opti`"):
        mfg.export_stl(airplane, tmp_path)
    sol = opti.solve(verbose=False)
    solved = sol(airplane)
    # After the solve, the same volumes as an airplane given those numbers, bit for bit, by every way of reading them
    reference = _sized_airplane(float(sol(chord))).volumes
    assert len(reference) > 0
    assert _same(solved.volumes, reference)
    assert _same(solved._placed().volumes, reference)
    assert _same(solved._view().volumes, reference)
    mass = solved.mass_properties()
    assert mass.mass == _sized_airplane(float(sol(chord))).mass_properties().mass
    assert mfg.bill_of_materials(solved).total_mass() == pytest.approx(mass.mass, rel=1e-12)


def _worst_outside(wing_placed, volume) -> float:
    points = volume.mesh()[0]
    return max(onp.max(wing_placed.signed_distance(c)) for c in onp.array_split(points, max(1, len(points) // 2000)))


def test_structure_covers_reach_a_nose_below_zero():
    """NACA 4-digit airfoils have x/c below 0 at a cambered nose: a cover from 0 covers it too."""
    t = _size(THIN, "thickness")
    wing = _wing(asb.Airfoil("naca2412"))
    assert onp.min(onp.asarray(asb.Airfoil("naca2412").coordinates)[:, 0]) < 0
    wing.parts = [mfg.WingStructure(items=[mfg.Ribs([0.5], BALSA), mfg.Skin(THIN, chord=(0, 0.3))])]
    airplane = asb.Airplane(parts=[wing])
    rib = next(v for v in airplane.volumes if v.group == "rib")
    points = rib.mesh()[0]
    under = points[points[:, 0] < 0.29 * 0.2]  # Under the D-box
    assert onp.max(airplane.wings[0].signed_distance(under)) <= -t + 1e-9


def test_structure_splits_each_panel_at_its_own_hinge():
    hinges = (0.6, 0.8)
    structure = mfg.WingStructure(items=[mfg.Ribs([0.5, 0.8], BALSA), mfg.Skin(THIN), mfg.ControlSurfaceSplit("Aileron")])
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=HEXAGON),
        asb.WingXSec(xyz_le=[0, 0.3, 0], chord=0.2, airfoil=HEXAGON,
                     control_surfaces=[asb.ControlSurface("Aileron", symmetric=False, hinge_point=hinges[0])]),
        asb.WingXSec(xyz_le=[0, 0.6, 0], chord=0.2, airfoil=HEXAGON,
                     control_surfaces=[asb.ControlSurface("Aileron", symmetric=False, hinge_point=hinges[1])]),
        asb.WingXSec(xyz_le=[0, 0.9, 0], chord=0.2, airfoil=HEXAGON),
    ])  # fmt: skip
    ribs = {v.name: v for v in asb.Airplane(parts=[wing]).volumes[::2]}
    for r, hinge in enumerate(hinges):
        u_h = hinge * 0.2  # The hexagon's lower side is straight from 0.6 to 1
        assert onp.max(ribs[f"rib {r + 1}"].shape.outline[:, 0]) == pytest.approx(u_h, abs=1e-12)
    skins = [v for v in asb.Airplane(parts=[wing]).volumes[::2] if v.name.startswith("Aileron skin")]
    assert len(skins) == 4


def test_structure_parts_stay_inside_a_swept_wing():
    """
    At 30 degrees of sweep, with a sharp trailing edge: ribs (cut to both their faces) and skins (ending where the
    covers close at the trailing edge), and the caps and edge stock (cut at the end planes) within 1e-5 m.
    """
    sweep = 30
    wing = _wing(asb.Airfoil("naca2412"), sweep_deg=sweep, chords=(0.2, 0.14), span=0.4)
    wing.parts = [mfg.WingStructure(items=[
        mfg.Ribs(stations=[0, 0.5, 1], stock=BALSA), mfg.Ribs(stations=[0.25, 0.75], stock=BALSA, plane="flight"),
        mfg.SparCap(0.3, [mfg.Layer(CARBON)]), mfg.Skin(THIN), mfg.TrailingEdge(SQUARE),
    ])]  # fmt: skip
    airplane = asb.Airplane(parts=[wing])
    placed = airplane.wings[0]
    for volume in airplane.volumes[::2]:
        assert _worst_outside(placed, volume) < 1e-5, volume.name


def test_structure_flight_end_ribs_lie_inside():
    wing = _wing(asb.Airfoil("naca2412"))
    wing.parts = [mfg.WingStructure(items=[mfg.Ribs([0, 1], BALSA, plane="flight")])]
    root, _, tip, _ = asb.Airplane(parts=[wing]).volumes
    t = _size(BALSA, "thickness")
    assert onp.min(root.mesh()[0][:, 1]) == pytest.approx(0, abs=1e-12)
    assert onp.max(tip.mesh()[0][:, 1]) == pytest.approx(0.5, abs=1e-12)
    assert onp.ptp(root.mesh()[0][:, 1]) == pytest.approx(t, rel=1e-9)


def test_formed_sheet_follows_its_inputs_and_measures_its_twist():
    flat = [[[0, 0, 0], [0.1, 0, 0]], [[0, 0.5, 0], [0.1, 0.5, 0]]]
    sheet = asb.FormedSheet(flat, thickness=1e-3)
    assert sheet.area() == pytest.approx(0.05, rel=1e-12) and sheet.developable_error() == 0
    sheet.overlap = 0.01
    assert sheet.area() == pytest.approx(asb.FormedSheet(flat, 1e-3, overlap=0.01).area(), rel=1e-12)
    sheet.overlap = 0.0
    sheet.sections = sheet.sections * 2
    assert sheet.area() == pytest.approx(sheet.surface_area(), rel=1e-12) == pytest.approx(0.2, rel=1e-12)
    # A twisted quad is not developable: its diagonals are this far apart
    twisted = asb.FormedSheet([[[0, 0, 0], [0.1, 0, 0]], [[0, 0.5, 0], [0.1, 0.5, 0.01]]], thickness=1e-3)
    gap = 0.0005 / onp.sqrt(0.005**2 + 0.001**2 + 0.1**2)  # By hand: |w . (u x v)| / |u x v| of the diagonals u, v
    assert twisted.developable_error() > 1e-3
    assert twisted.developable_error() == pytest.approx(gap, rel=1e-12)
    # The structure's D-box on an untwisted tapered wing is developable; on a twisted one, it says how far it is not
    for twist, developable in ((0, True), (-6, False)):
        wing = _wing(asb.Airfoil("naca2412"), chords=(0.25, 0.12), twist_deg=twist)
        wing.parts = [mfg.WingStructure(items=[mfg.Skin(THIN, chord=(0, 0.3))])]
        error = asb.Airplane(parts=[wing]).volumes[0].shape.developable_error()
        assert (error < 1e-12) if developable else (error > 1e-6)


def test_structure_stays_as_placed_when_the_wings_are_set(tmp_path):
    """
    Setting the wings of an airplane with a structure, whose wing holds it, raises. On a placed airplane, as an analysis
    has it, the structure is a part of its own: it stays as it was placed, built for its wing as it was, also in a file.
    """
    mass = _sized_airplane(0.2).mass_properties().mass
    nested = _sized_airplane(0.2)
    with pytest.raises(TypeError, match=r"airplane.replace\(name, part\)"):
        nested.wings = nested.wings
    twice = _sized_airplane(0.2)._placed().copy()
    twice.wings = twice.wings
    twice.wings = twice.wings
    assert twice.mass_properties().mass == mass
    path = tmp_path / "airplane.asb"
    _sized_airplane(0.2)._placed().save(path)
    loaded = asb.load(path)
    loaded.wings = loaded.wings
    assert loaded.mass_properties().mass == mass
    edited = _sized_airplane(0.2)._placed().copy()
    wing = edited.wings[0].copy()
    wing.xsecs[0].chord = 0.3
    edited.wings = [wing]  # The structure stays, built for the wing as it was placed
    assert edited.mass_properties().mass == mass
    assert {v.group for v in edited.volumes} == {"rib", "spar_cap", "skin"}


def test_structure_aeroelastic_analysis_runs():
    """It sets the airplane's wings to the deformed ones: the lift is that of the same airplane without a structure, and
    the deformed airplane keeps the structure's mass."""
    options = dict(op_point=asb.OperatingPoint(velocity=20, alpha_deg=4), EI=50.0, GJ=20.0, axis_x_over_c=0.3,
                   mass_per_length=0.2, mass_x_over_c=0.4)  # fmt: skip
    airplane = _sized_airplane(0.2)
    result = asb.AeroelasticAnalysis(airplane=airplane, **options).run()
    plain = _sized_airplane(0.2)
    plain.parts[0].parts = []
    assert 0.1 < result["CL"] < 1
    assert result["CL"] == asb.AeroelasticAnalysis(airplane=plain, **options).run()["CL"]
    deformed = result["deformed_airplane"]
    assert deformed.mass_properties().mass == airplane.mass_properties().mass


def test_structure_double_count_on_a_placed_airplane():
    airplane = _sized_airplane(0.2)
    for a in (airplane, airplane._placed()):
        assert mfg.compare_mass(a, model={"Wing": 0.05})[0]["note"].startswith("double count")


def test_structure_sheet_round_a_nose_sharper_than_its_offset():
    """naca0004's nose radius (0.35 mm at 0.2 m) is less than a 1/32 in D-box's mid-surface offset: no fold."""
    wing = _wing(asb.Airfoil("naca0004"), chords=(0.2, 0.15))
    wing.parts = [mfg.WingStructure(items=[mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM)])]
    airplane = asb.Airplane(parts=[wing])
    for volume in airplane.volumes[::2]:
        assert _worst_outside(airplane.wings[0], volume) < 1e-5, volume.name


def test_structure_sheet_round_a_nose_sharper_than_its_thickness_has_no_fold(monkeypatch):
    """Its inner face lies a whole thickness in (0.8 mm, over naca0004's nose radius of 0.35 mm): no loop in either
    face, so its mesh and B-rep are valid solids (planks too: a seam at the nose), as thick as the sheet (each loop cut
    at its crossing), and clear of the ribs, but for what the ruled face departs from their insets between the stations
    (`_ruled_departure()`, of each cover piece and rib: for sd7037 at 0.15 m, up to 0.04 mm at the ribs between the
    stations, none at those on them); so for sd7037, e387 and sd7003 at a chord of 0.08 m. A rib moved 0.05 mm into
    the skin, past its departure, is found: on sd7037 at 0.15 m, and on naca2412, whose offsets never cross.
    """
    t = _size(THIN, "thickness")
    cases = [("naca0004", (0.2, 0.15)), ("sd7037", (0.08, 0.056)), ("e387", (0.08, 0.056)), ("sd7003", (0.08, 0.056)),
             ("sd7037", (0.15, 0.1)), ("naca2412", (0.2, 0.15))]  # fmt: skip
    for airfoil, chords in cases:
        wing = _wing(asb.Airfoil(airfoil), chords=chords)
        wing.parts = [mfg.WingStructure(items=[mfg.Ribs(onp.linspace(0, 1, 4), BALSA), mfg.Skin(THIN, chord=(0, 0.3))])]
        airplane = asb.Airplane(parts=[wing])
        covers = [v for v in airplane.volumes[::2] if v.group == "skin"]
        assert covers
        for volume in covers:
            for inner, outer in zip(*volume._get_shape()._sides()):  # At each station, in its plane
                center = inner.mean(axis=0)
                axes = onp.linalg.svd(onp.concatenate([inner, outer]) - center)[2][:2].T
                inner, outer = (shapely.LineString((p - center) @ axes) for p in (inner, outer))
                assert inner.is_simple and outer.is_simple, volume.name
                thickness = [outer.distance(shapely.Point(p)) for p in inner.coords[1:-1]]  # Ends and seams: mitered
                assert t - _INSIDE <= min(thickness) and max(thickness) <= t + _INSIDE, (airfoil, volume.name)  # To 0.01 mm
            if importlib.util.find_spec("cadquery") is not None:
                assert volume._get_shape()._solid().isValid(), volume.name
        if all(importlib.util.find_spec(name) is not None for name in ("cadquery", "manifold3d")):
            assert list(mfg.check(airplane)) == [], (airfoil, chords)
            structure = next(p for p in airplane._placed().parts if hasattr(p, "_placed_volumes"))
            departures = _ruled_departure(structure)  # [m], by (cover, rib), of the ribs between the stations
            assert {r for _, r in departures} == {2, 3}
            if airfoil == "naca2412":
                assert set(departures.values()) == {0.0}
            if airfoil == "naca2412" or chords[0] == 0.15:  # A rib moved 0.05 mm up into the skin, past its departure
                departure = max(d for (_, r), d in departures.items() if r == 2)
                assert (departure > 0.01e-3) == (airfoil == "sd7037"), departure
                made = _Build._rib_volume

                def forward(self, st, piece, item, name):
                    volume = made(self, st, piece, item, name)
                    if name != "rib 2":
                        return volume
                    axes = onp.stack([st.axes[:, 0], st.axes[:, 2], -st.axes[:, 1]], axis=1)
                    frame = _rotation_frame(st.origin + (departure + 0.05e-3) * st.axes[:, 2], axes)
                    return asb.Volume(name=name, shape=volume.shape, stock=volume.stock, group="rib", frame=frame)

                monkeypatch.setattr(_Build, "_rib_volume", forward)
                wing.parts = [mfg.WingStructure(items=list(wing.parts[0].items))]
                found = [f for f in mfg.check(asb.Airplane(parts=[wing])) if f.check == "interference"]
                assert found and all("rib 2" in f.part for f in found)
                monkeypatch.undo()


def test_structure_film_over_a_dbox_round_a_sharp_nose_lies_on_it(monkeypatch):
    """
    A film over a 1/32 in D-box, on a wing washed out by 2 degrees (as the guide's glider), whose quads are not planar: the
    film's inner face is the D-box's outer face, point for point and triangle for triangle (each face of a
    `FormedSheet` split along the mid-surface's diagonals), so the two only touch; for sd7037 and e387 at chords of
    0.08 and 0.15 m. A rib moved 0.05 mm into the D-box, past its departure, is still found.
    """
    for airfoil in ("sd7037", "e387"):
        for chords in ((0.08, 0.056), (0.15, 0.1)):
            wing = _wing(asb.Airfoil(airfoil), 1.0, chords, twist_deg=-2.0, dihedral=0.03, span=0.75)
            items = [mfg.Ribs(onp.linspace(0, 1, 4), BALSA), mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM)]
            wing.parts = [mfg.WingStructure(items=items)]
            airplane = asb.Airplane(parts=[wing])
            volumes = airplane.volumes[::2]
            film_points, film_triangles = next(v for v in volumes if v.group == "film").mesh()
            film_set = {tuple(sorted(t)) for t in film_triangles.tolist()}
            for skin in (v for v in volumes if v.group == "skin"):
                points, triangles = skin.mesh()
                k, n, _ = skin.shape.sections.shape
                outer = (onp.arange(len(points)) % (2 * n)) >= n  # Of the ring at each station: inner face, outer back
                on_face = triangles[onp.all(outer[triangles], axis=1)]
                assert len(on_face) == 2 * (k - 1) * (n - 1)
                gaps = onp.linalg.norm(points[:, None] - film_points[None], axis=-1)
                nearest = onp.argmin(gaps, axis=1)
                used = onp.unique(on_face)
                assert onp.max(gaps[used, nearest[used]]) < 1e-9, (airfoil, chords, skin.name)
                assert {tuple(sorted(t)) for t in nearest[on_face].tolist()} <= film_set, (airfoil, chords, skin.name)
            if all(importlib.util.find_spec(name) is not None for name in ("cadquery", "manifold3d")):
                found = [f for f in mfg.check(airplane) if f.check != "film bridges"]  # Both are hollow aft below
                assert found == [], (airfoil, chords)
    if not all(importlib.util.find_spec(name) is not None for name in ("cadquery", "manifold3d")):
        return
    structure = next(p for p in airplane._placed().parts if hasattr(p, "_placed_volumes"))  # e387 at 0.15 m
    departure = max(d for (_, r), d in _ruled_departure(structure).items() if r == 2)
    made = _Build._rib_volume

    def forward(self, st, piece, item, name):
        volume = made(self, st, piece, item, name)
        if name != "rib 2":
            return volume
        axes = onp.stack([st.axes[:, 0], st.axes[:, 2], -st.axes[:, 1]], axis=1)
        frame = _rotation_frame(st.origin + (departure + 0.05e-3) * st.axes[:, 2], axes)
        return asb.Volume(name=name, shape=volume.shape, stock=volume.stock, group="rib", frame=frame)

    monkeypatch.setattr(_Build, "_rib_volume", forward)
    wing.parts = [mfg.WingStructure(items=items)]
    found = [f for f in mfg.check(asb.Airplane(parts=[wing])) if f.check == "interference"]
    assert found and all("rib 2" in f.part for f in found)


def test_structure_full_skin_ends_where_its_stations_covers_meet():
    """On a tapered wing, each station's skin ends at that station's meeting point, not at the narrowest's."""
    wing = _wing(asb.Airfoil("naca2412"), chords=(0.25, 0.12))
    structure = mfg.WingStructure(items=[mfg.Skin(THIN)])
    wing.parts = [structure]
    skin = asb.Airplane(parts=[wing]).volumes[0]
    build = _Build(structure, wing)
    for k, f in enumerate((0.0, 1.0)):
        station = build.station(f)
        end = onp.max(station.to_plane(skin.shape.sections[k])[:, 0])
        meet = build.inner_polygon(station).bounds[2]
        assert abs(end - meet) < 1e-9  # The mid-surface ends there


def test_formed_sheets_unroll_once(monkeypatch):
    from aerosandbox.geometry.part_shapes import FormedSheet

    airplane = _sized_airplane(0.2)
    airplane.mass_properties()
    calls = []
    unrolled = FormedSheet._unrolled
    monkeypatch.setattr(FormedSheet, "_unrolled", lambda self: calls.append(1) or unrolled(self))
    airplane.mass_properties()  # Its placed copies of the sheets unrolled already
    assert calls == []


def test_structure_offsets_vectorized_and_insets_once(monkeypatch):
    from aerosandbox.manufacturing.wing_structure import _offset

    points = onp.asarray(asb.Airfoil("naca2412").coordinates)[:-1] * 0.2
    middle = (points[:, 0] + onp.roll(points[:, 0], -1)) / 2
    distances = onp.where(middle < 0.06, 1.6e-3, 0.8e-3)  # A D-box over a film: two covers, then one
    steps = distances != onp.roll(distances, 1)

    def by_vertex(p, d, closed, steps):  # Each vertex where the offset lines of its two edges meet
        n = len(p)
        segments = (onp.roll(p, -1, axis=0) - p) if closed else onp.diff(p, axis=0)
        normals = onp.stack([-segments[:, 1], segments[:, 0]], 1) / onp.linalg.norm(segments, axis=1)[:, None]
        out = []
        for i in range(n):
            if not closed and i in (0, n - 1):
                e = 0 if i == 0 else n - 2
                out.append(p[i] + d[e] * normals[e])
                continue
            a, b = (i - 1) % n, i
            if steps is not None and steps[i]:
                out += [p[i] + d[a] * normals[a], p[i] + d[b] * normals[b]]
            else:
                out.append(p[i] + onp.linalg.solve(onp.stack([normals[a], normals[b]]), [d[a], d[b]]))
        return onp.array(out)

    for closed, step in ((True, steps), (True, None), (False, None)):
        expected = by_vertex(points, distances, closed, step)
        got = _offset(points, distances[: len(points) - (not closed)], closed, step)
        assert got.shape == expected.shape and onp.max(onp.abs(got - expected)) < 1e-12  # Cramer vs LU: rounding
    # The covers' inside at a station is found once, also for each point on it
    structure = mfg.WingStructure(items=[mfg.Skin(THIN, chord=(0, 0.3))])
    build = _Build(structure, _wing(asb.Airfoil("naca2412")))
    station = build.station(0.5)
    build.on_cover(station, "upper", 0.25)
    calls = []
    inset = _Build.inset
    monkeypatch.setattr(_Build, "inset", lambda self, *a, **k: calls.append(1) or inset(self, *a, **k))
    for x in (0.1, 0.25, 0.6):
        build.on_cover(station, "lower", x)
    build.inner_polygon(station)
    assert calls == []


def _glider(dbox_stock=THIN):
    """A glider's wing of 0.2 m root and 0.12 m tip chord, 0.75 m semispan, 13 ribs, a web and a D-box (0 to 30%)."""
    structure = mfg.WingStructure(items=[
        mfg.Ribs(stations=onp.linspace(0, 1, 13), stock=BALSA), mfg.SparCap(0.3, [mfg.Layer(CARBON)]), mfg.ShearWeb(BALSA),
        mfg.Skin(dbox_stock, chord=(0, 0.3)), mfg.Film(FILM),
    ])  # fmt: skip
    wing = _wing(asb.Airfoil("sd7037"), chords=(0.2, 0.12), span=0.75)
    wing.parts = [structure]
    return asb.Airplane(parts=[wing]).volumes


def test_structure_webs_per_rib_bay_and_wide_covers_in_planks():
    """Webs fit between neighboring ribs; a D-box wider than its 3 in sheets comes in spanwise planks that cover it."""
    volumes = _glider()
    stations = onp.linspace(0, 1, 13)
    webs = [v for v in volumes if v.group == "shear_web"][::2]  # Each half's, not their mirror images
    assert len(webs) == len(stations) - 1
    ends = sorted({round(float(y) / 0.75, 12) for v in webs for y in v.shape.sections[:, :, 1].ravel()})
    assert onp.allclose(ends, stations, rtol=0, atol=1e-12)  # Each between two ribs (a straight wing: y on a station)
    # The D-box, 0.62 c round the nose (124 mm at the root), in planks no wider than a 76.2 mm sheet less 2 mm
    skins = [v for v in volumes if v.group == "skin"]
    assert [v.name for v in skins[::2]][:2] == ["skin 1.1 plank 1", "skin 1.1 plank 2"]  # Each followed by its twin
    for v in skins:
        assert v.stock is not None and v.stock.grain == "length"
        assert v.shape.grain_deg == 0  # Along the span
    for sheet in mfg.nest(volumes, THIN):  # They nest, each grain along its sheet
        for part in sheet.parts:
            assert abs(part.grain[1]) < 1e-12 * onp.linalg.norm(part.grain)
            assert onp.ptp(part.outline[:, 1]) <= 0.0762 - 2e-3 + 1e-12
    mfg.nest(volumes, BALSA)  # Ribs and webs (the web's grain across the span) nest on 3 in sheets
    # The same D-box from one wide sheet: one part, which the planks cover exactly, of the same mass
    wide = mfg.Stock("balsa 1/32, wide", "sheet", THIN.density, thickness=THIN.thickness, sold_as=(1.0, 0.5), grain="length")
    whole = [v for v in _glider(wide) if v.group == "skin"]
    assert [v.name for v in whole] == ["skin 1.1", "skin 1.1"]
    planks = skins[::2]
    joined = onp.concatenate([planks[0].shape.sections] + [p.shape.sections[:, 1:] for p in planks[1:]], axis=1)
    assert onp.array_equal(joined, whole[0].shape.sections)  # Along its rulings, seams shared
    mass = sum(v.mass_properties().mass for v in skins)
    assert mass == pytest.approx(sum(v.mass_properties().mass for v in whole), rel=1e-12)
    assert sum(v.shape.area() for v in planks) == pytest.approx(whole[0].shape.surface_area(), rel=1e-12)


def test_structure_planks_meet_on_one_mitered_face():
    """
    Neighboring planks share their seam's face, mitered as the whole cover's: they don't overlap (square to their own
    edges at a seam round the nose, they did by 316 mm^3), weigh what the whole does, and unroll to flat edges of equal
    length along the seam.
    """
    from aerosandbox.manufacturing.checks import _manifold, _volume_and_area

    pytest.importorskip("manifold3d")
    planks = [v for v in _glider() if v.group == "skin" and not v._mirrored and v.name.startswith("skin 1.1 plank")]
    assert len(planks) == 2
    first, second = (v.shape for v in planks)
    assert onp.allclose(first._sides()[:, :, -1], second._sides()[:, :, 0], rtol=0, atol=1e-15)  # One face
    shift = onp.mean(first.sections.reshape(-1, 3), axis=0)
    overlap = _manifold(*first.mesh(), shift) ^ _manifold(*second.mesh(), shift)
    assert _volume_and_area(overlap)[0] == pytest.approx(0, abs=1e-9)  # [mm^3]
    wide = mfg.Stock("balsa 1/32, wide", "sheet", THIN.density, thickness=THIN.thickness, sold_as=(1.0, 0.5), grain="length")
    whole = next(v for v in _glider(wide) if v.name == "skin 1.1")
    mass = sum(v.mass_properties().mass for v in planks)
    assert mass == pytest.approx(whole.mass_properties().mass, rel=1e-12)
    # The seam is a ruling of each: its flat edge (from the first station to the second) as long on both patterns
    flat = [shape._unrolled().reshape(2, -1, 2) for shape in (first, second)]
    seam = [onp.linalg.norm(flat[0][1, -1] - flat[0][0, -1]), onp.linalg.norm(flat[1][1, 0] - flat[1][0, 0])]
    assert seam[0] == pytest.approx(seam[1], rel=1e-12)
    assert seam[0] == pytest.approx(onp.linalg.norm(first.sections[1, -1] - first.sections[0, -1]), rel=1e-12)


def test_structure_webs_wider_than_their_sheet_in_pieces():
    """A web's piece between ribs 150 mm apart, its grain across the span, comes in 3 even pieces from 3 in sheets
    (74.2 mm each, less the margins), edge-glued in a shared plane: they nest, and weigh what the whole does."""

    def webs(stock, grain_deg=90.0):
        structure = mfg.WingStructure(items=[
            mfg.Ribs(onp.linspace(0, 1, 6), BALSA), mfg.SparCap(0.3, [mfg.Layer(CARBON)]), mfg.ShearWeb(stock, grain_deg=grain_deg),
        ])  # fmt: skip
        wing = _wing(asb.Airfoil("sd7037"), chords=(0.2, 0.12), span=0.75)
        wing.parts = [structure]
        return [v for v in asb.Airplane(parts=[wing]).volumes if v.group == "shear_web"]

    wide = mfg.Stock("balsa 1/32, wide", "sheet", THIN.density, thickness=THIN.thickness, sold_as=(1.0, 0.5), grain="length")
    whole, pieces = webs(wide), webs(THIN)
    assert len(whole) == 2 * 5 and len(pieces) == 2 * 5 * 3
    names = [v.name for v in pieces[::2]]
    assert names[:4] == [f"shear web 1.1 piece {p}" for p in (1, 2, 3)] + ["shear web 1.2 piece 1"]
    for sheet in mfg.nest(pieces, THIN):  # Across a sheet, with its grain along the sheet's
        for part in sheet.parts:
            assert onp.ptp(part.outline[:, 1]) <= 0.0762 - 2e-3 + 1e-12
    first = [v.shape for v in pieces[::2][:3]]
    for a, b in zip(first[:-1], first[1:]):  # Each joint one line, in one plane, and one face
        assert onp.array_equal(a.sections[1], b.sections[0]) and onp.array_equal(a.normals[1], b.normals[0])
        assert onp.allclose(a._sides()[:, 1], b._sides()[:, 0], rtol=0, atol=1e-15)
    # The same ruled surface: a bay's quad, slightly twisted (the caps follow the tapered covers), in finer triangles
    assert sum(s.surface_area() for s in first) == pytest.approx(whole[0].shape.surface_area(), rel=1e-8)
    mass = sum(v.mass_properties().mass for v in pieces)
    assert mass == pytest.approx(sum(v.mass_properties().mass for v in whole), rel=1e-8)
    # Its grain along the span, and taller than a 10 mm sheet: no cut along the span helps, so one piece per bay
    narrow = mfg.Stock("narrow", "sheet", THIN.density, thickness=THIN.thickness, sold_as=(1.0, 0.01), grain="length")
    assert len(webs(narrow, grain_deg=0.0)) == 2 * 5
    # At 45 degrees on a 12 mm sheet: a bay too tall for it stays one piece, the others in as many as fit, each fitting
    narrow = mfg.Stock("narrow", "sheet", THIN.density, thickness=THIN.thickness, sold_as=(1.0, 0.012), grain="length")
    slanted = webs(narrow, grain_deg=45.0)
    split = [v for v in slanted if " piece " in v.name]
    assert len({v.name.split(" piece ")[0] for v in slanted}) == 5 and 0 < len(split) < len(slanted)
    mfg.nest(split, narrow)


def test_structure_root_rib_of_halves_that_meet_stays_off_its_mirror_image():
    """With dihedral, the root rib's outer face lies on the plane of symmetry, never across it."""
    for airfoil, dihedral in [(HEXAGON, 0.05), (asb.Airfoil("sd7037"), 0.04)]:
        wing = _wing(airfoil, chords=(0.2, 0.12), dihedral=dihedral, span=0.75)
        wing.parts = [mfg.WingStructure(items=[mfg.Ribs([0, 0.5, 1], BALSA), mfg.Skin(THIN, chord=(0, 0.3))])]
        volumes = asb.Airplane(parts=[wing]).volumes
        root = next(v for v in volumes if v.group == "rib")
        y = root.mesh()[0][:, 1]
        assert y.min() >= -1e-12 and y.min() == pytest.approx(0, abs=1e-12)
        assert y.max() == pytest.approx(_size(BALSA, "thickness"), abs=1e-12)  # In the plane of symmetry
        mirror = next(v for v in volumes if v.group == "rib" and v is not root)
        assert mirror.mesh()[0][:, 1].max() <= 1e-12


@pytest.mark.parametrize("case", ["V-tail", "winglet"])
def test_structure_ribs_and_skins_lie_inside_end_planes_and_kinks(case):
    """Each rib's and skin's faces lie inside the surface to 1e-5 m: the end ribs parallel to the end planes (a V-tail's
    root at 35 degrees of dihedral, its tip), and the skins where two panels meet at a kink (a winglet canted 76 deg)."""
    items = [mfg.Ribs(onp.linspace(0, 1, 5), BALSA), mfg.SparCap(0.3, [mfg.Layer(CARBON)]), mfg.ShearWeb(THIN),
             mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM)]  # fmt: skip
    naca = asb.Airfoil("naca0010" if case == "V-tail" else "naca2412")
    if case == "V-tail":
        tips = [([0.06, 0.2 * onp.cos(onp.radians(35)), 0.2 * onp.sin(onp.radians(35))], 0.08)]
    else:
        tips = [([0.03, 0.5, 0.02], 0.14), ([0.09, 0.52, 0.1], 0.07)]
    wing = asb.Wing(name="Wing", symmetric=True, parts=[mfg.WingStructure(items=items)], xsecs=[
        asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=naca) for xyz, chord in [([0, 0, 0], 0.12 if case == "V-tail" else 0.2), *tips]
    ])  # fmt: skip
    airplane = asb.Airplane(parts=[wing])
    placed = airplane.wings[0]
    volumes = [v for v in airplane.volumes if v.group in ("rib", "skin", "film")]
    assert {v.group for v in volumes} == {"rib", "skin", "film"}
    for volume in volumes:
        assert onp.max(placed.signed_distance(volume.mesh()[0])) <= 1e-5, volume.name
    root, twin = [v for v in volumes if v.group == "rib"][:2]  # The root rib and its mirror image meet at y = 0
    assert root.mesh()[0][:, 1].min() >= -1e-12 and twin.mesh()[0][:, 1].max() <= 1e-12


def _stock_ends_case(case: str) -> asb.Airplane:
    """A symmetric wing with every kind of stock (caps, a web, edge stock, a spar), for the tests of their ends."""
    stations, plane = onp.linspace(0, 1, 5), "section"
    airfoil = asb.Airfoil("naca2412")
    if case == "V-tail":
        airfoil = asb.Airfoil("naca0010")
        xsecs = [([0, 0, 0], 0.16), ([0.06, 0.3 * onp.cos(onp.radians(35)), 0.3 * onp.sin(onp.radians(35))], 0.12)]
    elif case == "polyhedral":
        xsecs = [([0, 0, 0], 0.2), ([0.01, 0.3, 0.3 * onp.tan(onp.radians(3))], 0.18), ([0.03, 0.5, 0.07], 0.14)]
    elif case == "winglet":
        xsecs = [([0, 0, 0], 0.2), ([0.03, 0.5, 0.02], 0.16), ([0.09, 0.52, 0.12], 0.12)]
    else:  # Ribs at 5 degrees, on a swept wing with dihedral
        xsecs = [([0, 0, 0], 0.2), ([0.4 * onp.tan(onp.radians(10)), 0.4, 0.03], 0.14)]
        stations, plane = onp.linspace(0.05, 0.95, 7), [onp.sin(onp.radians(5)), onp.cos(onp.radians(5)), 0.0]
    structure = mfg.WingStructure(items=[
        mfg.Ribs(stations, BALSA, plane=plane), mfg.SparCap(0.3, [mfg.Layer(CARBON), mfg.Layer(CARBON, ends_at=0.6)]),
        mfg.ShearWeb(THIN), mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM), mfg.LeadingEdge(SQUARE),
        mfg.TrailingEdge(SQUARE), mfg.Spar(mfg.STOCKS["carbon rod 2 mm"], x_over_c=0.55),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=airfoil) for xyz, chord in xsecs
    ])  # fmt: skip
    return asb.Airplane(parts=[wing])


STOCK_ENDS_CASES = ["V-tail", "polyhedral", "winglet", "ribs at 5 degrees"]


@pytest.mark.parametrize("case", STOCK_ENDS_CASES)
def test_structure_stock_ends_on_the_end_planes(case):
    """
    Caps, webs, edge stock and spars, cut at their bays' end planes, never cross the plane of symmetry into their mirror
    images (with square ends, a V-tail's leading edge did by 1.26 mm), and lie inside the surface to 1e-5 m, also
    where a piece meets its end plane at a large angle (a V-tail's root, a winglet's kink): each is fitted by its
    slanted slice there (with its square section fitted instead, the V-tail's trailing edge reached 0.28 mm out).
    """
    airplane = _stock_ends_case(case)
    placed = airplane.wings[0]
    kinds = ("spar_cap", "shear_web", "leading_edge", "trailing_edge", "spar")
    volumes = [v for v in airplane.volumes if v.group in kinds]
    assert {v.group for v in volumes} == set(kinds)
    for volume in volumes:
        assert _worst_outside(placed, volume) <= 1e-5, volume.name
        y = volume.mesh()[0][:, 1]
        assert (y.max() <= 1e-12) if volume._mirrored else (y.min() >= -1e-12), volume.name


@pytest.mark.parametrize("case", ["V-tail 60", "twist 5 over 50 mm"])
def test_structure_cap_layers_stack_face_on_face(case):
    """
    A layer ending at 0.6 takes the height direction of the one below it, so their faces are parallel and it lies on
    it across its width at both ends (with its own ends' normals, it was rolled 3.7 degrees on a V-tail at 60
    degrees, one edge 0.2 mm off).
    """
    if case == "V-tail 60":
        foil, xsecs, twists = asb.Airfoil("naca0010"), [([0, 0, 0], 0.16), ([0.06, 0.15, 0.3 * onp.sin(onp.radians(60))], 0.12)], (0, 0)
    else:
        foil, xsecs, twists = asb.Airfoil("naca2412"), [([0, 0, 0], 0.2), ([0, 0.05, 0], 0.2)], (0, 5)
    structure = mfg.WingStructure(items=[
        mfg.Ribs([0, 1], BALSA), mfg.SparCap(0.3, [mfg.Layer(CARBON), mfg.Layer(CARBON, ends_at=0.6)]),
        mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=xyz, chord=chord, twist_deg=twist, airfoil=foil) for (xyz, chord), twist in zip(xsecs, twists)
    ])  # fmt: skip
    caps = [v for v in asb.Airplane(parts=[wing]).volumes if v.group == "spar_cap" and not v._mirrored]
    for side in ("upper", "lower"):
        (first,) = [v.shape for v in caps if f"{side} layer 1." in v.name]
        (second,) = [v.shape for v in caps if f"{side} layer 2." in v.name]
        _, up, _ = first._frames()[0][2]
        across2, up2, _ = second._frames()[0][2]
        assert abs(float(up @ up2)) == pytest.approx(1, abs=1e-12)  # Parallel faces
        w, t = second.section
        face = first.path[0] + up * first.section[1] / 2  # Layer 1's inner face
        corners = [p + across2 * x - up2 * t / 2 for p in second.path for x in (-w / 2, w / 2)]
        assert [float((c - face) @ up) for c in corners] == pytest.approx([0.0] * 4, abs=1e-8)  # On it, edge to edge


@pytest.mark.parametrize("dihedral", [45, 60])
def test_structure_rods_of_a_cap_lie_side_by_side(dihedral):
    """
    A cap's further rods lie along the first rod's pieces, in their frames: parallel to it, their axes one diameter
    apart, touching and not overlapping (each fitted along its own direction, neighbors overlapped by 20.8 um on a
    V-tail at 45 degrees).
    """
    rod = mfg.STOCKS["carbon rod 2 mm"]
    d = _size(rod, "diameter")
    structure = mfg.WingStructure(items=[
        mfg.Ribs([0, 1], BALSA), mfg.SparCap(0.3, [mfg.Layer(rod), mfg.Layer(rod, ends_at=0.6), mfg.Layer(rod, ends_at=0.6)]),
        mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM),
    ])  # fmt: skip
    tip = [0.06, 0.3 * onp.cos(onp.radians(dihedral)), 0.3 * onp.sin(onp.radians(dihedral))]
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=xyz, chord=chord, airfoil=asb.Airfoil("naca0012")) for xyz, chord in [([0, 0, 0], 0.16), (tip, 0.12)]
    ])  # fmt: skip
    caps = [v for v in asb.Airplane(parts=[wing]).volumes if v.group == "spar_cap" and not v._mirrored]
    for side in ("upper", "lower"):
        (first,) = [v.shape for v in caps if f"{side} layer 1." in v.name]
        _, _, along = first._frames()[0][2]
        for k in (2, 3):  # Aft of it, and forward
            (rod_k,) = [v.shape for v in caps if f"{side} layer {k}." in v.name]
            assert float(along @ rod_k._frames()[0][2][2]) == pytest.approx(1, abs=1e-12)
            for p in rod_k.path:
                offset = (p - first.path[0]) - ((p - first.path[0]) @ along) * along
                assert onp.linalg.norm(offset) == pytest.approx(d, abs=1e-8)  # Touching, not overlapping


def test_structure_fit_of_slanted_slices_settles_in_few_rounds(monkeypatch):
    """
    Each piece's centers are a fixed point of fitting them to its slices, which contracts by about size / (length
    cos^2): on a V-tail at 35 degrees and a winglet, it settles to 1e-9 m within 5 rounds (with 1 round, it raises).
    A straight, unswept wing's pieces are square to their planes, and keep the square fit, bit for bit.
    """
    from aerosandbox.manufacturing import wing_structure as ws

    for case in ("V-tail", "winglet"):
        monkeypatch.setattr(ws, "_SLICE_ROUNDS", 5)
        assert _stock_ends_case(case).volumes
        monkeypatch.setattr(ws, "_SLICE_ROUNDS", 1)
        with pytest.raises(RuntimeError, match="did not settle"):
            _stock_ends_case(case).volumes
    monkeypatch.undo()

    def straight():
        wing = _wing(asb.Airfoil("naca2412"))
        wing.parts = [mfg.WingStructure(items=[
            mfg.Ribs(onp.linspace(0, 1, 5), BALSA), mfg.SparCap(0.3, [mfg.Layer(CARBON), mfg.Layer(CARBON, ends_at=0.6)]),
            mfg.ShearWeb(THIN), mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM), mfg.LeadingEdge(SQUARE),
            mfg.TrailingEdge(SQUARE),
        ])]  # fmt: skip
        return [(v.name, v.mesh()[0]) for v in asb.Airplane(parts=[wing]).volumes]

    fitted = straight()
    monkeypatch.setattr(_Build, "_fitted", lambda self, fractions, ups, place: onp.array(
        [self.station(f).to_3d(place(self.station(f), f, None)) for f in fractions]
    ))  # fmt: skip
    square = straight()
    assert [name for name, _ in fitted] == [name for name, _ in square]
    assert all(onp.array_equal(a, b) for (_, a), (_, b) in zip(fitted, square))


@pytest.mark.parametrize("case", STOCK_ENDS_CASES)
def test_structure_web_joints_lie_in_their_ribs_mid_planes(case):
    """
    Each end of a web piece (both faces) lies in its rib's mid-plane, also for ribs at an angle (with the sections'
    planes, 28 of 28 joints missed their ribs, by 3.6 mm in the median), or on an end plane, or where the stack changes.
    """
    airplane = _stock_ends_case(case)
    planes = [(v._xyz, onp.asarray(v._axes)[:, 2]) for v in airplane.volumes if v.group == "rib" and not v._mirrored]
    wing = airplane.parts[0]  # As given
    build = _Build(wing.parts[0], wing)
    for f in build._paths(1.0, build._stack_ends()):  # The end planes, kinks, and where the caps' layers end
        planes.append((build.station(f).origin, build.station(f).normal))
    webs = [v for v in airplane.volumes if v.group == "shear_web" and not v._mirrored]
    bays: dict = {}  # A bay's pieces (a web wider than its sheet comes in pieces, joined in planes of their own)
    for web in webs:
        bays.setdefault(web.name.split(" piece ")[0], []).append(web.mesh()[0])
    for name, pieces in bays.items():
        for ring in (pieces[0][:4], pieces[-1][4:]):  # Each end's two faces, at its two points
            assert min(onp.max(onp.abs((ring - p) @ n)) for p, n in planes) <= 1e-9, name
@pytest.mark.parametrize("case", ["swept 15", "swept 30", "V-tail"])
def test_structure_ribs_clear_their_stock_at_an_angle(case):
    """
    Where the web, caps, edge stock and spars meet a rib at an angle, the rib is cut to where they lie between its
    faces, so they don't overlap it (with a slot as wide as the web, 0.79 mm, 30 degrees of sweep overlapped 6.7 mm^3).
    """
    from aerosandbox.manufacturing.checks import _manifold, _volume_and_area

    pytest.importorskip("manifold3d")
    if case == "V-tail":
        airplane = _stock_ends_case("V-tail")
    else:
        sweep = float(case.split()[1])
        wing = _wing(asb.Airfoil("naca2412"), sweep_deg=sweep, chords=(0.25, 0.25), span=0.6)
        wing.parts = [mfg.WingStructure(items=[
            mfg.Ribs(onp.linspace(0, 1, 5), BALSA), mfg.SparCap(0.3, [mfg.Layer(CARBON)]), mfg.ShearWeb(THIN),
            mfg.Skin(THIN, chord=(0, 0.3)), mfg.LeadingEdge(SQUARE), mfg.TrailingEdge(SQUARE),
            mfg.Spar(mfg.STOCKS["carbon rod 2 mm"], x_over_c=0.55),
        ])]  # fmt: skip
        airplane = asb.Airplane(parts=[wing])
    volumes = [v for v in airplane.volumes if not v._mirrored]
    ribs = [v for v in volumes if v.group == "rib"]
    stock = [v for v in volumes if v.group in ("shear_web", "spar_cap", "leading_edge", "trailing_edge", "spar")]
    shift = onp.mean(ribs[0].mesh()[0], axis=0)
    worst = 0.0
    for rib in ribs:
        a = _manifold(*rib.mesh(), shift)
        low, high = onp.min(rib.mesh()[0], axis=0), onp.max(rib.mesh()[0], axis=0)
        for part in stock:
            p = part.mesh()[0]
            if onp.all(onp.min(p, axis=0) <= high) and onp.all(onp.max(p, axis=0) >= low):
                volume, area = _volume_and_area(a ^ _manifold(*part.mesh(), shift))
                worst = max(worst, 2 * volume / area if area > 0 else 0.0)  # Its depth [mm]
    assert worst < 1e-3  # [mm]: contacts, the float32 rounding of the meshes


def test_structure_planks_of_a_v_tail_meet_without_overlap():
    """Off a flat wing, the planks' shared seam face is twisted: both split it along the same diagonal (they overlapped by
    4.3 mm^3 on a V-tail)."""
    from aerosandbox.manufacturing.checks import _manifold, _volume_and_area

    pytest.importorskip("manifold3d")
    skins = [v for v in _stock_ends_case("V-tail").volumes if v.group == "skin" and not v._mirrored and " plank " in v.name]
    assert len(skins) >= 2
    pairs = [(a, b) for a, b in zip(skins[:-1], skins[1:]) if a.name.split(" plank")[0] == b.name.split(" plank")[0]]
    assert pairs
    for a, b in pairs:
        shift = onp.mean(a.shape.sections.reshape(-1, 3), axis=0)
        assert _volume_and_area(_manifold(*a.shape.mesh(), shift) ^ _manifold(*b.shape.mesh(), shift))[0] < 1e-6  # [mm^3]


def test_structure_stations_that_differ_by_rounding_are_one():
    """Ribs at linspace(0, 1, 6) (0.6000000000000001) beside a layer ending at 0.6: one station, no web piece of no
    length (its mesh was NaN, and `mfg.check()` raised)."""
    wing = _wing(asb.Airfoil("naca2412"))
    wing.parts = [mfg.WingStructure(items=[
        mfg.Ribs(onp.linspace(0, 1, 6), BALSA), mfg.SparCap(0.3, [mfg.Layer(CARBON), mfg.Layer(CARBON, ends_at=0.6)]),
        mfg.ShearWeb(THIN),
    ])]  # fmt: skip
    webs = [v for v in asb.Airplane(parts=[wing]).volumes if v.group == "shear_web" and not v._mirrored]
    assert len({v.name.split(" piece ")[0] for v in webs}) == 5  # Bays (each in pieces that fit a 3 in sheet)
    for web in webs:
        assert onp.all(onp.isfinite(web.mesh()[0])) and web.shape.surface_area() > 1e-4


def test_structure_cap_straddling_a_cover_s_end_sits_on_it():
    """
    A cap centered on the D-box's end sits on the D-box across its width: no overlap with it (its forward half ran
    through the D-box by its thickness), and a gap of the D-box's thickness to the film aft; the web follows.
    """
    from aerosandbox.manufacturing.checks import _manifold, _volume_and_area

    wing = _wing()  # Flat from 20 % to 60 %, untapered
    structure = mfg.WingStructure(items=[
        mfg.Ribs([0, 0.5, 1], BALSA), mfg.SparCap(0.3, [mfg.Layer(CARBON)]), mfg.ShearWeb(THIN),
        mfg.Skin(THIN, chord=(0, 0.3)), mfg.Film(FILM),
    ])  # fmt: skip
    wing.parts = [structure]
    build = _Build(structure, wing)
    st = build.station(0.5)
    cap = build.caps[0]
    for side in ("upper", "lower"):
        point, _, normal = build.on_cap(st, side, cap, 0.5)
        aft, _, _ = build.on_cover(st, side, 0.31)  # Under the film only
        gap = (point - aft) @ normal / onp.linalg.norm(normal)
        assert gap == pytest.approx(_size(THIN, "thickness"), abs=1e-9)
    pytest.importorskip("manifold3d")
    volumes = [v for v in asb.Airplane(parts=[wing]).volumes if not v._mirrored]
    skins = [v for v in volumes if v.group == "skin"]
    for part in (v for v in volumes if v.group in ("spar_cap", "shear_web")):
        for skin in skins:
            shift = onp.mean(skin.mesh()[0], axis=0)
            overlap = _volume_and_area(_manifold(*part.mesh(), shift) ^ _manifold(*skin.mesh(), shift))[0]
            assert overlap < 1e-6, (part.name, skin.name)  # [mm^3]


##### The sections of the same items (`WingStructure.sections()`)

_GROUP_OF = {"skin": "skin", "film": "film", "spar cap": "spar_cap", "shear web": "shear_web", "leading edge": "leading_edge",
             "trailing edge": "trailing_edge", "spar": "spar"}  # fmt: skip


def _full_glider(case):
    foil = asb.Airfoil("naca2412")
    layers = [mfg.Layer(CARBON), mfg.Layer(CARBON, ends_at=0.6)]
    web = [mfg.ShearWeb(THIN)]
    if case == "rods, no web":
        layers, web = [mfg.Layer(mfg.STOCKS["carbon rod 1 mm"]), mfg.Layer(mfg.STOCKS["carbon rod 1 mm"], ends_at=0.5)], []
    items = [mfg.Ribs(onp.linspace(0, 1, 5), BALSA), mfg.SparCap(0.3, layers), *web, mfg.Skin(THIN, chord=(0, 0.3)),
             mfg.Film(FILM), mfg.LeadingEdge(SQUARE), mfg.TrailingEdge(SQUARE), mfg.Spar(mfg.STOCKS["carbon rod 2 mm"], 0.6)]  # fmt: skip
    if case == "V-tail 35":
        wing = _wing(foil, chords=(0.2, 0.15), dihedral=0.5 * onp.sin(onp.radians(35)))
        wing.xsecs[1].xyz_le = onp.array([0, 0.5 * onp.cos(onp.radians(35)), 0.5 * onp.sin(onp.radians(35))])
    else:
        wing = _wing(foil, sweep_deg=15, chords=(0.25, 0.12), twist_deg=-3)
    structure = mfg.WingStructure(items=items)
    wing.parts = [structure]
    return structure, wing


@pytest.mark.parametrize("case", ["swept 15, tapered, twisted", "V-tail 35", "rods, no web"])
def test_structure_sections_weigh_as_the_parts(case):
    """
    One description, two evaluators: each group's mass within 0.5% and its center along the chord within 0.5 mm. The
    sections are normal to the spar, along which a member at another sweep counts its area in their planes and its mass
    per length along the spar, a sheet its thickness in the stations' planes, the plane of symmetry ends the
    members at a V-tail's root, rods lie side by side, and edge stock as far forward (aft) as it fits.
    """
    structure, wing = _full_glider(case)
    airplane = asb.Airplane(parts=[wing])
    secs = structure.sections(wing)
    groups = mfg.bill_of_materials(airplane).mass_by_group()
    x_le = onp.asarray(secs._le[0])
    for member, group in _GROUP_OF.items():
        if group not in groups:
            continue
        assert float(secs._mass_of(member)) == pytest.approx(groups[group], rel=0.005), member
        props = [v.mass_properties() for v in airplane.volumes if v.group == group]
        x_parts = sum(p.mass * p.x_cg for p in props) / sum(p.mass for p in props)
        m, mx = (onp.asarray(secs._results[key, member]) for key in ("mass", "mass x"))
        x_sections = secs._integral(mx / secs.cos_sweep + m * x_le) / secs._integral(m)  # From its section normal to the spar
        assert x_sections == pytest.approx(x_parts, abs=5e-4), member
    assert float(secs.mass()) == pytest.approx(sum(groups[g] for g in groups if g != "rib"), rel=0.005)


def test_structure_sections_of_unknowns():
    """
    Every number may be an unknown: a layer's end, the thicknesses of skin and web, the cap's place, the chord. At the
    initial guess, the numbers' results; the stations move with the layer's end; batch axes lead.
    """
    from aerosandbox.structures import Material

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    carbon = mfg.Stock("carbon", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))

    def make(end, t_skin, t_web, x_cap, chord):
        foil = asb.KulfanAirfoil("naca2412")
        items = [mfg.SparCap(x_cap, [mfg.Layer(carbon), mfg.Layer(carbon, ends_at=end)]), mfg.ShearWeb(balsa, thickness=t_web),
                 mfg.Skin(balsa, chord=(0, x_cap), thickness=t_skin), mfg.Film(FILM)]  # fmt: skip
        wing = _wing(foil, sweep_deg=10, chords=(chord, 0.6 * chord))
        return mfg.WingStructure(items=items).sections(wing)

    guess = (0.6, 1e-3, 0.5e-3, 0.3, 0.2)
    opti = asb.Opti()
    secs = make(*[opti.variable(init_guess=g) for g in guess])
    numbers = make(*guess)
    for key in ("y", "cos_sweep", "EI", "GJ", "shear_center_x_over_c", "mass_per_length", "mass_x_over_c"):
        assert opti.value(getattr(secs, key), opti.initial()) == pytest.approx(getattr(numbers, key), rel=1e-12), key
    assert opti.value(secs.mass(), opti.initial()) == pytest.approx(numbers.mass(), rel=1e-12)
    y = onp.asarray(numbers.y)
    assert onp.sum(onp.isclose(y, 0.6 * y[-1])) == 2  # One station with the layer, one without
    batch = make(0.6, onp.array([1e-3, 2e-3]), 0.5e-3, 0.3, 0.2)  # A batch of skins
    assert onp.shape(batch.EI) == (2, len(y))
    assert batch.EI[0] == pytest.approx(numbers.EI, rel=1e-12)


@pytest.mark.parametrize("sweep_deg", [10.0, 30.0, 45.0, -30.0])
def test_structure_sections_of_a_swept_wing_are_normal_to_its_spar(sweep_deg):
    """
    A straight wing swept along its spar has the sections of the unswept wing of the same normal section (the airfoil
    squeezed along its chord by cos, the chord times cos, the span over cos), per length along the spar, as a beam along
    it takes them: the streamwise cuts had EI 1 / cos too high, EI_chordwise 1 / cos^3, GJ 1.22 at 30 degrees, and a
    shear center 1.4% of the chord aft. `y` runs along the spar, and the same loads along it give the same margins.
    """
    from aerosandbox.structures import Material

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    carbon = mfg.Stock("carbon", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))
    items = lambda: [mfg.SparCap(0.3, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Skin(balsa, chord=(0, 0.3))]  # noqa: E731
    foil, cos = asb.KulfanAirfoil("naca2412"), onp.cos(onp.radians(sweep_deg))
    squeezed = asb.KulfanAirfoil(upper_weights=foil.upper_weights / cos, lower_weights=foil.lower_weights / cos,
                                 leading_edge_weight=foil.leading_edge_weight / cos, TE_thickness=foil.TE_thickness / cos)  # fmt: skip
    swept = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=foil),
                                            asb.WingXSec(xyz_le=[0.75 * onp.tan(onp.radians(sweep_deg)), 0.75, 0], chord=0.2, airfoil=foil)])  # fmt: skip
    normal = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2 * cos, airfoil=squeezed),
                                             asb.WingXSec(xyz_le=[0, 0.75 / cos, 0], chord=0.2 * cos, airfoil=squeezed)])  # fmt: skip
    s, n = mfg.WingStructure(items=items()).sections(swept), mfg.WingStructure(items=items()).sections(normal)
    assert onp.asarray(s.cos_sweep) == pytest.approx(cos) and onp.asarray(s.y) == pytest.approx(onp.asarray(n.y))
    for key in ("EI", "EI_chordwise", "GJ", "shear_center_x_over_c", "mass_per_length", "mass_x_over_c"):
        assert onp.asarray(getattr(s, key)) == pytest.approx(onp.asarray(getattr(n, key)), rel=1e-9), key
    assert float(s.mass()) == pytest.approx(float(n.mass()), rel=1e-9)
    loads = lambda secs: dict(bending_moment=40 * cos * (secs.y[-1] - secs.y) ** 2 / 2, shear=40 * cos * (secs.y[-1] - secs.y))  # noqa: E731
    for a, b in zip(s.margins(**loads(s)).rows, n.margins(**loads(n)).rows):
        assert onp.asarray(a["failure_index"]) == pytest.approx(onp.asarray(b["failure_index"]), rel=1e-9, abs=1e-12)


def test_structure_sections_warn_of_a_member_without_a_path_for_its_shear():
    """
    A cap under the film alone has stiffness and nothing to carry its shear: a warning names it, and GJ, the shear
    center and the margins raise (EI and the mass stand); with a web, or a skin, silent.
    """
    import warnings

    from aerosandbox.structures import Material

    carbon = mfg.Stock("carbon", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))
    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    wing = _wing(asb.KulfanAirfoil("naca2412"))
    with pytest.warns(UserWarning, match=r"spar cap \(upper\), spar cap \(lower\) have stiffness along the span, but no wall"):
        secs = mfg.WingStructure(items=[mfg.SparCap(0.3, [mfg.Layer(carbon)]), mfg.Film(FILM)]).sections(wing)
    for read in (lambda: secs.GJ, lambda: secs.shear_center_x_over_c, lambda: secs.margins(bending_moment=1.0)):
        with pytest.raises(ValueError, match="not those of the wing"):
            read()
    assert onp.all(onp.asarray(secs.EI) > 0) and float(secs.mass()) > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mfg.WingStructure(items=[mfg.SparCap(0.3, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Film(FILM)]).sections(wing)
        with warnings.catch_warnings():  # (Without a web, the caps on the open D-box's lips hang on it: said apart)
            warnings.filterwarnings("ignore", message=".*hang on an open wall")
            mfg.WingStructure(items=[mfg.SparCap(0.3, [mfg.Layer(carbon)]), mfg.Skin(balsa, chord=(0, 0.3))]).sections(wing)
        # Edge stock of no material counts its mass only, and has no margins
        secs = mfg.WingStructure(items=[mfg.SparCap(0.3, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Skin(balsa, chord=(0, 0.3)),
                                        mfg.TrailingEdge(SQUARE)]).sections(wing)
        assert "trailing edge" not in {row["member"] for row in secs.margins(bending_moment=1.0).rows}
        # A film's stock given as a `Skin` is a film, too: no margins (the review's Mylar had a buckling index of 2.9e6)
        mylar = mfg.Stock("Mylar", "film", 1390, thickness=12e-6, material=Material(4e9, 4e9 / 2.6, 1390, 1e8, 5e7))
        secs = mfg.WingStructure(items=[mfg.SparCap(0.3, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Skin(balsa, chord=(0, 0.3)),
                                        mfg.Skin(mylar, chord=(0.3, 1))]).sections(wing)  # fmt: skip
        assert {row["member"] for row in secs.margins(bending_moment=1.0).rows} == {
            "spar cap (upper)", "spar cap (lower)", "shear web", "skin 1 (upper)", "skin 1 (lower)"}
    # Where the airfoil is thinner than the caps and covers stacked (Feather's at 0.45 c: 1 mm), no web fits: an
    # optimizer of the shear center went there (GJ 10% low, the shear center 2.8% of the chord ahead of the finite elements)
    feather = _wing(_feather_airfoil(), chords=(0.21, 0.21))
    thin = mfg.Stock("balsa 1/64", "sheet", 160, thickness=0.0254 / 64, material=balsa.material)
    with pytest.warns(UserWarning, match=r"its shear web has no room between the caps at [\d.]+ m along the spar \(they overlap by 0\.\d+ mm\)"):
        mfg.WingStructure(items=[mfg.SparCap(0.45, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Skin(thin, chord=(0, 0.45))]).sections(feather)


def test_structure_sections_of_leading_edge_stock_without_room():
    """
    Leading-edge stock thicker than the gap between the covers even where it comes nearest to fitting (thick skins at a
    small tip): with numbers an error that says by how much; in an optimization the sections put it there, as where it
    just fits, and its margin holds it, so that a solve that starts without room ends where it just fits (where the
    sections had NaN, IPOPT stopped: Invalid_Number_Detected).
    """
    import warnings

    from aerosandbox.structures import Material

    carbon = Material(140e9, 5e9, 1550, 1.2e9, 50e6)
    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    rod = mfg.Stock("carbon rod", "strip", 1550, thickness=3e-3, width=3e-3, material=carbon)
    wing = _wing(asb.KulfanAirfoil("naca2412"), chords=(0.2, 0.05))  # 6 mm thick at the tip

    def structure(t):
        return mfg.WingStructure(items=[mfg.SparCap(0.3, [mfg.Layer(mfg.Stock("carbon strip", "strip", 1550, thickness=0.3e-3, width=3e-3, material=carbon))]),
                                        mfg.ShearWeb(balsa), mfg.Skin(balsa, chord=(0, 0.3), thickness=t), mfg.LeadingEdge(rod)])  # fmt: skip

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        structure(0.8e-3).sections(wing)
    with pytest.raises(ValueError, match=r"its leading edge has no room between the covers at [\d.]+ m along the spar: it is [\d.]+ mm thicker"):
        structure(2.4e-3).sections(wing)
    opti = asb.Opti()
    t = opti.variable(init_guess=2.4e-3, lower=0.2e-3, upper=2.5e-3)
    secs = structure(t).sections(wing)
    fits = {k: c for k, c in secs.margins().constraints().items() if "fits between the covers" in k}
    assert list(fits) == ["structure: leading edge fits between the covers"]
    opti.subject_to(list(fits.values()))
    opti.minimize(-secs.GJ[-1])
    sol = opti.solve(verbose=False)
    assert onp.all(onp.isfinite(onp.asarray(sol(secs.GJ))))
    index = next(row["failure_index"] for row in sol(secs.margins()).rows if row["mode"] == "fits between the covers")
    assert float(onp.max(index)) == pytest.approx(1, abs=1e-6)  # Thickest where the rod just fits at the tip
    assert 0.8e-3 < float(sol(t)) < 2.4e-3


def test_structure_sections_size_a_wing_whose_layers_end_where_they_want():
    """
    A sizing solve: the caps' layer ends, the D-box's and the web's thicknesses are unknowns, the margins are the
    constraints; the layers end within the span, as whole layers (no rounding), every margin holds at the solution, the
    solve warns of no held choice, and the same structure of the solution's numbers has the same margins.
    """
    import warnings

    from aerosandbox.structures import Material

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    strip = mfg.Stock("carbon strip", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))

    def structure(ends, t_skin, t_web):
        return mfg.WingStructure(items=[
            mfg.Ribs(onp.linspace(0, 1, 16), balsa),
            mfg.SparCap(0.3, [mfg.Layer(strip), mfg.Layer(strip, ends_at=ends[0]), mfg.Layer(strip, ends_at=ends[1])]),
            mfg.ShearWeb(balsa, thickness=t_web), mfg.Skin(balsa, chord=(0, 0.3), thickness=t_skin),
        ])  # fmt: skip

    foil = asb.KulfanAirfoil("naca2412")
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=foil),
                                           asb.WingXSec(xyz_le=[0, 0.75, 0], chord=0.2, airfoil=foil)])  # fmt: skip
    w = 40.0  # Lift per span [N/m], uniform

    def margins(secs):
        return secs.margins(bending_moment=w * (0.75 - secs.y) ** 2 / 2, shear=w * (0.75 - secs.y))

    opti = asb.Opti()
    ends = opti.variable(init_guess=onp.array([0.7, 0.4]), lower=0, upper=1)
    opti.subject_to(ends[1] <= ends[0])
    t_skin, t_web = (opti.variable(init_guess=0.8e-3, lower=0.2e-3, upper=3e-3) for _ in range(2))
    secs = structure(ends, t_skin, t_web).sections(wing)
    m = margins(secs)
    opti.subject_to(m.constraints(), source="physics")
    opti.minimize(secs.mass() / 0.01)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol = opti.solve(verbose=False)
    assert not [str(c.message) for c in caught if "choices" in str(c.message)]
    e = onp.asarray(sol(ends))
    assert 0.02 < e[1] < e[0] < 0.98
    solved = sol(m)
    assert max(float(onp.max(row["failure_index"])) for row in solved.rows) <= 1 + 1e-6
    sizing = solved.sizing()  # Rows of what sizes each member, which print as a table
    assert {row["member"] for row in sizing} >= {"skin (upper)", "shear web", "spar cap (upper)"}
    assert max(row["failure_index"] for row in sizing) == pytest.approx(1, abs=1e-6)
    assert "skin (upper)" in str(sizing)
    again = margins(structure(e, float(sol(t_skin)), float(sol(t_web))).sections(wing))
    for row, number in zip(solved.rows, again.rows):  # Each margin: of a mode read at points, the largest (their places may differ)
        largest = [onp.max(onp.asarray(r["failure_index"]), axis=-1) if r["points"] else onp.asarray(r["failure_index"]) for r in (row, number)]
        assert largest[1] == pytest.approx(largest[0], rel=1e-5, abs=1e-9)


def test_structure_sections_take_the_torque_about_their_line():
    """
    `margins(torque=)` is about the structure's line (the cap's x/c): a shear there with the torque of a force at the
    shear center, V (x_line - x_sc) c, twists the section not at all, so its webs and skins carry that shear's flow alone.
    """
    from aerosandbox.structures import Material

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    strip = mfg.Stock("carbon strip", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))
    items = [mfg.SparCap(0.3, [mfg.Layer(strip)]), mfg.ShearWeb(balsa), mfg.Skin(balsa, chord=(0, 0.3))]
    secs = mfg.WingStructure(items=items).sections(_wing(asb.KulfanAirfoil("naca2412"), sweep_deg=10, chords=(0.2, 0.12)))
    V = 10.0 + 0 * secs.y
    c = secs.chord * secs.cos_sweep
    at_center = secs.margins(shear=V, torque=V * (0.3 - secs.shear_center_x_over_c) * c)
    per_unit = {(row["member"], row["mode"]): row for row in secs._results["margins"]}
    rows = [row for row in at_center.rows if row["mode"] == "shear strength"]
    assert {row["member"] for row in rows} == {"shear web", "skin (upper)", "skin (lower)"}
    for row in rows:
        unit = per_unit[row["member"], row["mode"]]
        flow = (V[:, None] if row["points"] else V) * onp.asarray(unit["shear"])
        assert onp.max(row["failure_index"], axis=0) == pytest.approx(onp.abs(flow) / unit["strength"], rel=1e-9)


@pytest.mark.parametrize("closed", [True, False])
def test_structure_sections_flows_carry_the_loads(closed):
    """
    The shear flows that the margins' rows read (a shear's, and a torque's about the shear center, as `margins()` takes
    it from the line) add up over each section to the load: a vertical force of the shear, and a moment about the line of
    the torque, less what the walls' and caps' own torsion carry; for a shear alone, a torque alone, and both with either
    sign, on a cambered D-box (closed) and with the upper skin alone (open). A bending moment changes no shear row. (A
    torque's closed flow had the wrong sign, off by twice the torque about the shear center: the tests of a shear at the
    shear center, and the finite elements' of GJ and the shear center, have no torque about it.)
    """
    import warnings

    from aerosandbox.structures import Material

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    strip = mfg.Stock("carbon strip", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))
    skin = mfg.Skin(balsa, chord=(0, 0.3)) if closed else mfg.Skin(balsa, chord=(0, 0.3), side="upper")
    items = [mfg.SparCap(0.3, [mfg.Layer(strip)]), mfg.ShearWeb(balsa), skin]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (Open: the lower cap hangs on its web alone)
        secs = mfg.WingStructure(items=items).sections(_wing(asb.KulfanAirfoil("naca4412"), sweep_deg=10, chords=(0.2, 0.12)))
    s = secs._results["section"]
    unit, q_T = s._unit_flows, s._torque_flows
    assert (q_T is not None) == closed
    x_line = 0.3 * onp.asarray(secs._chord_n)
    closed_GJ = 0.0 if q_T is None else onp.sum(onp.asarray(s._twist_flows) * onp.asarray(s._Omega), axis=-1)
    own = 1 - closed_GJ / onp.asarray(s.GJ)  # Of a torque, the share of the walls' and caps' own torsion
    for V, T in ((10.0, 0.0), (0.0, 0.5), (10.0, 0.5), (10.0, -0.5), (-10.0, 0.3)):
        T_sc = onp.asarray(secs._torque_about_shear_center(V, T))
        force = V * onp.asarray(unit["rise"]) + (0.0 if q_T is None else T_sc * onp.sum(q_T * onp.asarray(s._rise), axis=-1))
        moment = V * onp.asarray(unit["torque"]) + (0.0 if q_T is None else T_sc * onp.sum(q_T * onp.asarray(s._Omega), axis=-1))
        moment = moment - T_sc * own  # About the neutral axis, as r x t (x aft, z up): a torque nose up is negative
        tolerance = 1e-3 * (abs(V) * onp.max(x_line) + abs(T))  # (Swept 10 degrees, the flows' resultant is the shear to 5e-4)
        assert force == pytest.approx(V + 0 * force, abs=1e-3 * abs(V) + 1e-12)
        assert moment - force * (x_line - onp.asarray(s.x_na)) == pytest.approx(-T + 0 * force, abs=tolerance)
    shear = [r["failure_index"] for r in secs.margins(shear=10.0, torque=0.5).rows if r["mode"] == "shear strength"]
    bent = [r["failure_index"] for r in secs.margins(bending_moment=20.0, shear=10.0, torque=0.5).rows if r["mode"] == "shear strength"]
    for a, b in zip(shear, bent):
        assert onp.asarray(b) == pytest.approx(onp.asarray(a), rel=1e-12)


def test_structure_sections_of_tensors_and_a_batch_of_vmap():
    """PyTorch: tensors give the numbers' results (float32 to its precision, with derivatives); `vmap()` batches lead."""
    torch = pytest.importorskip("torch")
    from aerosandbox.structures import Material

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    strip = mfg.Stock("carbon", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))
    foil = asb.KulfanAirfoil("naca2412")

    def EI(t_skin):
        structure = mfg.WingStructure(items=[mfg.SparCap(0.3, [mfg.Layer(strip), mfg.Layer(strip, ends_at=0.6)]),
                                             mfg.ShearWeb(balsa), mfg.Skin(balsa, chord=(0, 0.3), thickness=t_skin)])  # fmt: skip
        return structure.sections(_wing(foil, sweep_deg=5, chords=(0.2, 0.12))).EI

    thicknesses = [0.6e-3, 0.8e-3, 1.0e-3]
    numbers = onp.stack([EI(t) for t in thicknesses])
    t = torch.tensor(0.8e-3, dtype=torch.float32, requires_grad=True)
    single = EI(t)
    single.sum().backward()
    assert single.dtype == torch.float32 and t.grad is not None
    assert single.detach().numpy() == pytest.approx(numbers[1], rel=1e-5)
    batch = torch.vmap(EI)(torch.tensor(thicknesses, dtype=torch.float64))
    assert batch.numpy() == pytest.approx(numbers, rel=1e-12)


def _feather_airfoil() -> asb.KulfanAirfoil:
    """Feather's root airfoil (its chord 0.21 m, spar at 0.319 c)."""
    return asb.KulfanAirfoil(
        upper_weights=[0.06902734, 0.36013002, -0.19176369, 0.41187882, -0.03964196, 0.15223998, 0.13885759, 0.13366122],
        lower_weights=[-0.06902734, 0.37549227, -0.88174026, 1.49987148, -0.84241402, 0.18563885, 0.41006429, -0.21268086],
        leading_edge_weight=-0.1401579640946181, TE_thickness=0.0008679640806596008,
    )  # fmt: skip


def _feather_items(aft):
    from aerosandbox.structures import Material

    balsa = Material(80e6 / 0.037, 80e6, 160, 1e7, 1e6, transverse_modulus=0.015 * 80e6 / 0.037)
    sheet = mfg.Stock("balsa 1/64", "sheet", 160, thickness=0.0254 / 64, material=balsa)
    web = mfg.Stock("balsa 1/32", "sheet", 160, thickness=0.0254 / 32, material=balsa)
    strip = mfg.Stock("carbon 0.3 x 3", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 5e7))
    EA_rod = 140e9 * onp.pi / 4 * 0.25e-6 + 80e6 / 0.037 * 1.5875e-3**2
    rod = mfg.Stock("rod", "strip", 1550, thickness=1.5875e-3, width=1.5875e-3, material=Material(EA_rod / 1.5875e-3**2, 5e9, 1550, 1e9, 1e7))
    mylar = mfg.Stock("Mylar", "film", 1390, thickness=7.5e-6, material=Material(4e9, 4e9 / 2.6, 1390, 1e8, 5e7))
    x = 0.3185834766155563
    items = [mfg.SparCap(x, [mfg.Layer(strip)]), mfg.ShearWeb(web), mfg.Skin(sheet, chord=(0, x)), mfg.LeadingEdge(rod)]
    aft_item = {"film on top": mfg.Film(mylar, chord=(x, 1), side="upper"), "balsa on top": mfg.Skin(sheet, chord=(x, 1), side="upper"),
                "balsa on both sides": mfg.Skin(sheet, chord=(x, 1))}.get(aft)  # fmt: skip
    return items + ([aft_item, mfg.TrailingEdge(strip)] if aft_item is not None else [])


@pytest.mark.parametrize(
    "aft, reference",
    [  # Far from the root of a wing 40 chords long: two wall models along the span (lane "walls", and Feather's fe.py)
        (None, (0.215, 0.208)),
        ("film on top", (0.385, 0.372)),  # A carbon trailing-edge strip on an open wall: 0.157 c, before its flow fed it
        ("balsa on top", (0.396,)),  # 0.119 c before
        ("balsa on both sides", (0.364,)),  # A closed aft cell
    ],
)
def test_structure_sections_of_a_strip_on_an_open_wall(aft, reference):
    """
    The shear center of Feather's root section where its strip lies on an open wall, against wall models along the span
    far from the root; where the strip hangs on an open wall (film or a sheet on top), a warning says that near the root
    the wing is softer and its forces are off, with EI without the strip (Feather: 6.3 N m^2 counted in full, 2.2 without,
    its force 41% of the cap's), else silent; its warping length (the root holds the warping: 13% of the twist at Feather's half
    span, for a model along the span). No station of Feather's tapered, dihedral wing gives NaN (its trailing edge's stock had 13).
    """
    import warnings

    foil = _feather_airfoil()
    c = 0.20987661344479835
    long = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=c, airfoil=foil),
                                           asb.WingXSec(xyz_le=[0, 40 * c, 0], chord=c, airfoil=foil)])  # fmt: skip
    open_wall = aft in ("film on top", "balsa on top")
    lag = r"its trailing edge hangs on an open wall, .* EI [\d.]+ N m\^2, where without it [\d.]+, and its force there is \d+% of the largest cap's"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        secs = mfg.WingStructure(items=_feather_items(aft)).sections(long)
    assert [re.search(lag, str(w.message)) is not None for w in caught] == ([True] if open_wall else [])
    assert float(onp.mean(secs.shear_center_x_over_c)) == pytest.approx(onp.mean(reference), abs=0.012)
    if aft == "film on top":  # Its warping length sqrt(E Gamma / GJ), for models along the span: 0.143 m (lane "walls")
        section = secs._results["section"]
        length = onp.sqrt(onp.asarray(section._warping()) / onp.asarray(section.GJ))
        assert length == pytest.approx(0.143, rel=0.03)
    if aft == "film on top":  # Feather's planform: chords at its stations, 12.8 degrees of dihedral
        eta = onp.arange(8) / 7
        chords = [0.2099, 0.2048, 0.1997, 0.1946, 0.1764, 0.1480, 0.1197, 0.0913]
        half, dihedral = 1.489055724476123 / 2, onp.radians(12.794708167201831)
        wing = asb.Wing(symmetric=True, xsecs=[
            asb.WingXSec(xyz_le=[(0.3186 * (chords[0] - ch)), e * half * onp.cos(dihedral), e * half * onp.sin(dihedral)], chord=ch, airfoil=foil)
            for e, ch in zip(eta, chords)
        ])  # fmt: skip
        with pytest.warns(UserWarning, match=lag):
            secs = mfg.WingStructure(items=_feather_items(aft)).sections(wing)
        for value in (secs.GJ, secs.shear_center_x_over_c, secs.EI, secs.mass_per_length):
            assert onp.all(onp.isfinite(value))
        assert onp.all(onp.diff(secs.shear_center_x_over_c) > -0.01)  # Smooth along the span, no jumps




##### The walls along the span (`sections().deflections()`, `divergence_margin()`)

# Feather's half wing (Feather-RC-Glider 4708e9b, designs/feather.json): its cross-sections' leading edges [m], chords [m]
# and twists [deg]; here all of its root airfoil (Feather's own change along the span)
_FEATHER_LE = [[0.0, 0.0, 0.0], [0.01859, 0.10369, 0.023688], [0.020357, 0.11355, 0.025914], [0.037181, 0.20744, 0.047113],
               [0.040214, 0.224366, 0.050923], [0.055774, 0.311204, 0.070474], [0.059829, 0.32967, 0.074618],
               [0.078566, 0.414978, 0.093788], [0.081543, 0.426855, 0.09648], [0.103264, 0.513492, 0.116135],
               [0.104571, 0.518704, 0.117319], [0.121818, 0.587515, 0.132797], [0.13058, 0.622467, 0.140683],
               [0.136745, 0.647058, 0.146246], [0.147678, 0.690661, 0.156128], [0.154347, 0.717258, 0.162167],
               [0.156588, 0.726196, 0.164198]]  # fmt: skip
_FEATHER_CHORDS = [0.209877, 0.2048, 0.204317, 0.199719, 0.19889, 0.194636, 0.191386, 0.176375, 0.173129, 0.149448, 0.148024,
                   0.129223, 0.119671, 0.11295, 0.101032, 0.093762, 0.091319]  # fmt: skip
_FEATHER_TWISTS = [0.0, 0.1201, 0.109, 0.0032, -0.0267, -0.1801, -0.2281, -0.4499, -0.4632, -0.5599, -0.5657, -0.8494, -0.9936,
                   -1.0855, -1.2484, -1.3478, -1.3813]  # fmt: skip


def _feather_glider() -> asb.Wing:
    root = _feather_airfoil()
    tip = asb.KulfanAirfoil(  # Its airfoils blend linearly along the span from the root's to this
        upper_weights=[0.10464580386309072, -0.020682945933119583, 0.38756454281551467, -0.24998078536109367, 0.49592226894900093,
                       -0.17138174799509548, 0.333647012348783, 0.30849931697567523],
        lower_weights=[-0.10464580386309072, 0.10245853618043196, -0.257835318344826, 1.0774720918231764, -1.4351581972052703,
                       1.4097240727649964, -0.5237888783966622, 0.2845492992035463],
        leading_edge_weight=0.11839011757090542, TE_thickness=root.TE_thickness,
    )  # fmt: skip
    along = onp.linalg.norm(onp.array(_FEATHER_LE)[:, 1:], axis=1)
    blend = lambda e: asb.KulfanAirfoil(**{k: (1 - e) * onp.asarray(getattr(root, k)) + e * onp.asarray(getattr(tip, k)) for k in  # noqa: E731
                                           ("upper_weights", "lower_weights", "leading_edge_weight", "TE_thickness")})
    return asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec(xyz_le=le, chord=c, twist_deg=t, airfoil=blend(e))
                                                        for le, c, t, e in zip(_FEATHER_LE, _FEATHER_CHORDS, _FEATHER_TWISTS, along / along[-1])])  # fmt: skip


def _schrenk_loads(wing, lift=0.328, strips=200) -> dict:
    """Of a symmetric wing's half: Schrenk's lift (`lift` [N] on it) at the quarter chord, as `get_spanwise_loads()` gives it."""
    le = onp.array([x.xyz_le for x in wing.xsecs], dtype=float)
    chords = onp.array([x.chord for x in wing.xsecs], dtype=float)
    along = onp.concatenate([[0], onp.cumsum(onp.linalg.norm(onp.diff(le[:, 1:], axis=0), axis=1))])
    edges = onp.linspace(0, along[-1], strips + 1)
    s = (edges[1:] + edges[:-1]) / 2
    c = onp.interp(s, along, chords)
    points = onp.stack([onp.interp(s, along, le[:, k]) for k in range(3)], axis=-1) + onp.stack([c / 4, 0 * c, 0 * c], axis=-1)
    shape = 4 / onp.pi * onp.sqrt(1 - (s / along[-1]) ** 2) + c / onp.trapezoid(chords, along / along[-1])
    per_span = lift * shape / onp.sum(shape * onp.diff(edges))
    span = le[-1, 1:] - le[0, 1:]
    up = onp.array([0.0, -span[1], span[0]]) / onp.linalg.norm(span)
    return dict(x=points[:, 0], y=points[:, 1], z=points[:, 2], width=onp.diff(edges), chord=c, F_g_per_span=per_span[:, None] * up,
                torque_per_span=0 * s)  # fmt: skip


def test_structure_walls_of_feather():
    """
    Feather's half wing at 1 g (Schrenk, at the quarter chord), its carbon trailing-edge strip on the open film: it twists
    nose up, between Feather's own wall code (fe.py, 1.00 deg) and a shell model with real ribs (1.03 to 1.19), about a
    line from 0.28 c near the root to 0.38 c at the tip (the sections' shear center: 0.38 to 0.44 c); its strip carries
    2.1 N at the root. Cut at the root, the strip carries nothing there, the wing twists nose down, and its divergence
    margin at 60 m/s is on the safe side, where a pair of complex eigenvalues leads. Loads of another wing raise.
    """
    import warnings

    wing = _feather_glider()
    loads = _schrenk_loads(wing)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*hangs on an open wall|.*has no room between the caps")
        joined = mfg.WingStructure(items=_feather_items("film on top")).sections(wing)
        cut = mfg.WingStructure(items=_feather_items("film on top"), cut_at_root=("trailing edge",)).sections(wing)
    d = joined.deflections(loads)
    tip = onp.degrees(float(d.twist[-1]))
    assert 1.00 < tip < 1.19
    assert tip == pytest.approx(1.0487, rel=1e-3)  # Of these walls (lane "walls": 1.049 by its prototype, 16 points)
    assert float(d.deflection[-1]) == pytest.approx(3.647e-3, rel=1e-3)
    assert float(d.forces["trailing edge"][0]) == pytest.approx(2.1, rel=0.05)
    y = onp.asarray(joined.y)
    axis = [float(onp.interp(f * y[-1], y, d._axis)) for f in (0.1, 1.0)]
    assert axis == pytest.approx([0.28, 0.38], abs=0.01)
    assert re.search(r"at the tip: [\d.]+ mm up, twisted \+1\.\d+ deg \(nose up: wash-in\)", str(d))
    d_cut = cut.deflections(loads)
    assert float(d_cut.twist[-1]) < 0 and abs(float(d_cut.forces["trailing edge"][0])) < 0.05
    with pytest.raises(ValueError, match="no member 'strip' to cut at the root"):
        mfg.WingStructure(items=_feather_items(None), cut_at_root=("strip",)).sections(wing).deflections(loads)
    # Loads of another wing raise; those of this one bent, or at another line along the chord, are taken
    with pytest.raises(ValueError, match=r"lie off its wing 'Wing': .* aft of its trailing edge .* of another wing"):
        joined.deflections({**loads, "x": loads["x"] + 0.8})
    with pytest.raises(ValueError, match="beyond its tip"):
        joined.deflections({**loads, "y": 1.5 * loads["y"], "z": 1.5 * loads["z"]})
    joined.deflections({**loads, "x": loads["x"] + loads["chord"] / 2, "z": loads["z"] + 0.1 * loads["y"] ** 2})
    # Cut, a pair of complex eigenvalues leads the feedback, of which the wing does not diverge: the margin, on the safe
    # side, says so (the power steps of lane "walls" read 20.6, led by a negative eigenvalue 11 times larger)
    with pytest.warns(UserWarning, match=r"reads -0\.81: a pair of complex eigenvalues .* on the safe side; by its real eigenvalues alone it is 0\.20 \(it diverges at 6\d\.\d m/s\)\."):
        assert float(cut.divergence_margin(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=60.0))) == pytest.approx(-0.815, abs=2e-3)


def _tip_load(secs, force=(0.0, 0.0, 1.0), torque=0.0, aft=0.0):
    """One strip at the line's tip point (moved `aft` [m] normal to the line in the wing's plane), as `get_spanwise_loads()`."""
    line = onp.asarray(secs._wing._compute_points(secs._f0, 0.0), dtype=float)
    along = (line[-1] - line[0]) / onp.linalg.norm(line[-1] - line[0])
    normal = onp.array([1.0, 0, 0]) - along[0] * along  # Aft, normal to the line
    tip = line[-1] + aft * normal / onp.linalg.norm(normal)
    return dict(x=tip[:1], y=tip[1:2], z=tip[2:3], width=onp.ones(1), F_g_per_span=onp.array([force], dtype=float),
                torque_per_span=onp.array([torque], dtype=float))  # fmt: skip


def test_structure_walls_against_the_sections_and_a_closed_form():
    """
    Far from the root of a long prismatic wing (Feather's root section, its strip on the film), the walls twist as the
    sections' GJ and about their shear center (Saint-Venant's limit, which the sections compute by another path); rigid
    motions of a swept, tapered, twisted wing with a tube spar strain nothing; a box swept 30 degrees under a tip lift at
    its shear center twists in the flight direction as -sin(sweep) M / EI along the line (the bend of sweep: 44% less
    without the walls' rule for fibres across the stations' planes).
    """
    import warnings

    from scipy import sparse

    from aerosandbox.structures import Material

    foil = _feather_airfoil()
    c = 0.20987661344479835
    long = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=c, airfoil=foil) for y in onp.linspace(0, 40 * c, 11)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*hangs on an open wall")
        secs = mfg.WingStructure(items=_feather_items("film on top")).sections(long)
    y = onp.asarray(secs.y)
    middle = (y > 0.3 * y[-1]) & (y < 0.7 * y[-1])
    rate = lambda d: onp.polyfit(y[middle], onp.asarray(d.twist)[middle], 1)[0]  # noqa: E731
    by_torque, by_lift = rate(secs.deflections(_tip_load(secs, force=(0, 0, 0), torque=1.0))), rate(secs.deflections(_tip_load(secs)))
    assert 1 / by_torque == pytest.approx(float(onp.mean(secs.GJ)), rel=0.005)
    x_sc = float(secs._f0) + by_lift / by_torque / c
    assert x_sc == pytest.approx(float(onp.mean(secs.shear_center_x_over_c)), abs=0.005)
    # Rigid motions
    tube = mfg.Stock("carbon tube 6 x 4 mm", "tube", 1550, diameter=6e-3, inner_diameter=4e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 5e7))
    structure = mfg.WingStructure(items=[*_feather_items("film on top"), mfg.Spar(tube, 0.6)])
    wing = _wing(_feather_airfoil(), sweep_deg=15, chords=(0.25, 0.12), twist_deg=-3, dihedral=0.05)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*hangs on an open wall")
        walls = structure.sections(wing)._walls_model()
    rows, columns, values = walls._triplets()
    N = walls.P * walls.nd
    K = sparse.csc_matrix((onp.asarray(values, dtype=float), (rows, columns)), shape=(N, N))
    X, Z = (onp.asarray(v)[walls.first] for v in (walls.X, walls.Z))
    ys = onp.asarray(walls.y)[walls.first]
    n = walls.n
    ones = onp.ones((walls.P, n))
    for u, v, w, theta in ((ones, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (-Z, 0, ys, 0), (X, -ys, 0, 0)):  # u, about x, about z
        r = onp.zeros((walls.P, walls.nd))
        r[:, :n], r[:, n], r[:, n + 1], r[:, n + 2] = u, v, w, theta
        assert onp.linalg.norm(K @ r.ravel()) <= 1e-12 * abs(K).max() * onp.linalg.norm(r)
    # The bend of sweep
    al = Material(70e9, 27e9, 2780, 3e8, 2e8)
    items = [mfg.SparCap(0.3, [mfg.Layer(mfg.Stock("Al cap", "strip", 2780, thickness=3e-3, width=20e-3, material=al))]),
             mfg.ShearWeb(mfg.Stock("Al 2 mm", "sheet", 2780, thickness=2e-3, material=al), grain_deg=0.0),
             mfg.Skin(mfg.Stock("Al 1 mm", "sheet", 2780, thickness=1e-3, material=al), chord=(0, 0.3))]  # fmt: skip
    tan, L = onp.tan(onp.radians(30)), 20.0
    swept = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[s * tan, s, 0], chord=1.0, airfoil=asb.KulfanAirfoil("naca2412"))
                                            for s in onp.linspace(0, L, 11)])  # fmt: skip
    secs = mfg.WingStructure(items=items).sections(swept)
    x_sc = float(onp.mean(secs.shear_center_x_over_c))
    d = secs.deflections(_tip_load(secs, aft=(x_sc - 0.3) * float(secs._chord_n[0])))
    y = onp.asarray(secs.y)
    middle = (y > 0.3 * y[-1]) & (y < 0.7 * y[-1])
    slope = onp.gradient(onp.asarray(d.twist), y)[middle]
    closed = -0.5 * (y[-1] - y[middle]) / onp.asarray(secs.EI)[middle]
    assert slope == pytest.approx(closed, rel=0.01)


def test_structure_walls_diverge_as_the_aeroelastic_analysis():
    """
    A straight wing of a closed balsa box, 8 chords long: the speed at which `divergence_margin()` is 0 is that of
    `AeroelasticAnalysis` (the same vortex lattice; a beam of the sections' EI and GJ about the axis that the walls twist
    about), 2.8% above it, where the root holds the walls' warping (the beam has none); the margin is 1 - q times the
    largest real part of the feedback's eigenvalues, also of a batch, and in single precision (the walls solve in double
    precision: PyTorch's float32 read 0.14 for 0.42; JAX needs it enabled). Where two eigenvalues meet, the leading one stays a number, with
    numbers, PyTorch and in an `Opti` that starts there.
    """
    import aerosandbox.numpy as np
    from aerosandbox.structures import Material
    from aerosandbox.structures._walls import _feedback, _leading, _twists

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    carbon = mfg.Stock("carbon", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))
    foil = asb.KulfanAirfoil("naca2412")
    wing = asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=foil),
                                                        asb.WingXSec(xyz_le=[0, 1.6, 0], chord=0.2, airfoil=foil)])  # fmt: skip
    airplane = asb.Airplane(wings=[wing])

    def box(t=None):
        return mfg.WingStructure(items=[mfg.SparCap(0.4, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Skin(balsa, thickness=t)]).sections(wing)

    secs = box()
    axis = float(onp.mean(secs.deflections(_schrenk_loads(wing))._axis[-3:]))
    at = asb.OperatingPoint(velocity=25.0)
    margin = float(secs.divergence_margin(airplane, at))
    lam = onp.linalg.eigvals(_twists(secs._walls_model(), _feedback(secs, airplane, at)[0]))
    assert 1 - margin == pytest.approx(float(at.dynamic_pressure()) * float(onp.max(lam.real)), rel=1e-12)
    speed = 25 / onp.sqrt(1 - margin)
    analysis = asb.AeroelasticAnalysis(airplane=airplane, op_point=at, EI=float(onp.mean(secs.EI)), GJ=float(onp.mean(secs.GJ)), axis_x_over_c=axis)
    assert speed / analysis.get_divergence_speed() == pytest.approx(1.028, abs=0.01)
    batch = secs.divergence_margin(airplane, asb.OperatingPoint(velocity=onp.array([20.0, 25.0])))
    assert onp.asarray(batch)[1] == pytest.approx(margin, rel=1e-9)
    if importlib.util.find_spec("torch") is not None:
        import torch

        single = box(torch.tensor(0.8e-3, dtype=torch.float32)).divergence_margin(airplane, at)
        assert single.dtype == torch.float32 and float(single) == pytest.approx(margin, abs=1e-6)
    if importlib.util.find_spec("jax") is not None:
        import jax

        if not jax.config.jax_enable_x64:  # (Loads of JAX: a structure of JAX takes seconds to build)
            with pytest.raises(ValueError, match=r"jax\.config\.update\(\"jax_enable_x64\", True\)"):
                secs.deflections({k: jax.numpy.asarray(v) for k, v in _schrenk_loads(wing).items()})
    # Two eigenvalues 1 +- sqrt(p), which meet at p = 0
    leading = lambda M: _leading([M], lambda M: M, lambda V: M @ V, np.shape(M)[:-1])  # noqa: E731
    meeting = lambda p: np.stack([np.stack([1 + 0 * p, 1 + 0 * p]), np.stack([p, 1 + 0 * p])])  # noqa: E731
    assert [float(v) for v in leading(meeting(0.0))] == [1.0, 0.0]
    assert [float(v) for v in leading(meeting(-0.25))] == pytest.approx([1.0, 0.5])
    opti = asb.Opti()
    p = opti.variable(init_guess=0.0)
    lead = leading(meeting(p))[0]
    opti.subject_to(lead <= 1.5)
    opti.minimize((p - 1) ** 2)
    sol = opti.solve(verbose=False)
    assert sol(p) == pytest.approx(0.25, abs=1e-6) and sol(lead) == pytest.approx(float(leading(meeting(sol(p)))[0]), rel=1e-12)
    if importlib.util.find_spec("torch") is not None:
        p = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        assert onp.isfinite(float(torch.autograd.grad(leading(meeting(p))[0], p)[0]))


def test_structure_walls_that_hold_nothing():
    """
    Walls with a cover of no thickness (or less) have no stiffness that holds them: an error that names the member and
    the station, with numbers, in PyTorch and at an `Opti`'s initial guess (was SciPy's "Factor is exactly singular",
    and from PyTorch a twist of the indefinite stiffness); at a step of the solver there, NaN, which IPOPT takes back, so
    that a sizing from far above its optimum, without a lower bound on the thickness, converges.
    """
    from aerosandbox.structures import Material

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    carbon = mfg.Stock("carbon", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))
    foil = asb.KulfanAirfoil("naca2412")
    wing = asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=foil),
                                                        asb.WingXSec(xyz_le=[0, 1.6, 0], chord=0.2, airfoil=foil)])  # fmt: skip
    airplane, loads, at = asb.Airplane(wings=[wing]), _schrenk_loads(wing), asb.OperatingPoint(velocity=16.0)

    def box(t):
        return mfg.WingStructure(items=[mfg.SparCap(0.4, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Skin(balsa, thickness=t)]).sections(wing)

    said = r"at 0 m along the spar, its skin \(lower\) has a shear stiffness G t of 0 N/m, as a thickness of 0 or less gives"
    with pytest.raises(ValueError, match=said):
        box(0.0).deflections(loads)
    if importlib.util.find_spec("torch") is not None:
        import torch

        with pytest.raises(ValueError, match=said):
            box(torch.tensor(0.0, dtype=torch.float64)).divergence_margin(airplane, at)
    opti = asb.Opti()
    with pytest.raises(ValueError, match=r"its skin \(lower\) has a shear stiffness G t of -1e\+04 N/m"):
        box(opti.variable(init_guess=-0.1e-3)).deflections(loads)
    opti = asb.Opti()
    t = opti.variable(init_guess=2e-3, scale=1e-3)
    secs = box(t)
    margin = secs.divergence_margin(airplane, at)
    opti.set_initial(t, -0.2e-3)
    assert onp.isnan(opti.value(margin, opti.initial())) and onp.isnan(opti.value(secs.deflections(loads).twist[-1], opti.initial()))
    opti.set_initial(t, 2e-3)
    opti.subject_to(margin >= 0)
    opti.minimize(secs.mass() / 0.01)
    sol = opti.solve(verbose=False)
    assert 0 < sol(t) < 1e-3 and float(sol(margin)) == pytest.approx(0, abs=1e-6)
    assert float(box(float(sol(t))).divergence_margin(airplane, at)) == pytest.approx(0, abs=1e-6)


def test_structure_walls_margins():
    """
    `deflections(loads).margins()`, the rows of `margins()` by the walls' own strains and shear flows: far from the root of
    a long closed balsa box under a tip lift at its shear center, those of `margins()` under the loads along the line
    (within 1%), and at the line, whose torque about the shear center twists it (within 3%: the skins' shear 1.1% apart;
    `margins()` read the torque's flow backwards before, 1.4 times an aluminium D-box's web shear); at the root, where
    the caps lag behind plane sections, its caps' strength more; the same constraints by name. Under a lift spread along
    the span, a shorter box's skins soft in shear lag: the walls move stress from its caps to its skins. A cover's buckling reads
    the walls' own strain, and the largest index along each piece. Swept 30 degrees either way, read on the sections
    normal to the line, each row within 3% but the skins' shear and buckling, which the walls' rigid streamwise stations
    raise; their flows carry the shear on the normal cut; a load beyond the tip keeps its moment; a swept open nose warns.
    """
    import warnings

    from aerosandbox.structures import Material

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    carbon = mfg.Stock("carbon", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))
    foil = asb.KulfanAirfoil("naca2412")
    wing = asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.2, airfoil=foil) for y in onp.linspace(0, 4, 9)])
    secs = mfg.WingStructure(items=[mfg.SparCap(0.4, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Skin(balsa)]).sections(wing)
    y = onp.asarray(secs.y)
    middle = (y > 0.3 * y[-1]) & (y < 0.7 * y[-1])

    def largest(row):  # Of the worst sign and point
        r = onp.asarray(row["failure_index"], dtype=float)
        r = r.max(axis=-1) if row["points"] else r
        return r.max(axis=0) if row["signs"] else r

    for aft, within in (((float(onp.mean(secs.shear_center_x_over_c)) - 0.4) * 0.2, 0.01), (0.0, 0.03)):
        walls = secs.deflections(_tip_load(secs, force=(0.0, 0.0, 20.0), aft=aft)).margins()
        beam = secs.margins(bending_moment=20 * (y[-1] - y), shear=20 + 0 * y, torque=-20 * aft + 0 * y)
        assert set(walls.constraints()) == set(beam.constraints())
        for w, b in zip(walls.rows, beam.rows):
            assert (w["member"], w["mode"]) == (b["member"], b["mode"])
            assert largest(w)[middle] == pytest.approx(largest(b)[middle], rel=within)
            if w["member"].startswith("spar cap") and w["mode"] == "strength":
                assert largest(w)[0] > 1.01 * largest(b)[0]
    # Under a lift spread along the span (Schrenk's), on a shorter box (its half span 8 chords) whose balsa skins are soft
    # in shear (E / G = 30), the walls' shear lag moves stress from the caps to the skins, which plane sections lack: at
    # three quarters of the span the caps' 0.80 times, the skins' 1.22; with skins ten times stiffer in shear, within 2%
    short = asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=0.2, airfoil=foil) for y in onp.linspace(0, 1.6, 9)])
    stiff = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    for sheet, caps, skins in ((balsa, 0.80, 1.22), (stiff, 1.0, 1.0)):
        secs = mfg.WingStructure(items=[mfg.SparCap(0.3, [mfg.Layer(carbon)]), mfg.ShearWeb(sheet), mfg.Skin(sheet)]).sections(short)
        loads = _schrenk_loads(short, lift=100.0)
        i = int(round(0.75 * (len(onp.asarray(secs.y)) - 1)))
        ratio = {(w["member"], w["mode"]): largest(w)[i] / largest(b)[i]
                 for w, b in zip(secs.deflections(loads).margins().rows, secs.margins(loads).rows)}  # fmt: skip
        assert ratio["spar cap (upper)", "strength"] == pytest.approx(caps, abs=0.03)
        assert ratio["skin (upper)", "strength"] == pytest.approx(skins, abs=0.03)
    # A cover's buckling reads the walls' own strain along it (the strength's): an open nose under a tip torque warps,
    # which a plane has none of (one that bounds the strain from above read 2.6 to 5.4 times its compression), and the
    # search finds the largest index of a dense reading
    from aerosandbox.structures._built_up import _buckled
    from aerosandbox.structures._walls import _State

    aluminium = mfg.Stock("aluminium", "sheet", 2780, thickness=2e-3, material=Material(70e9, 27e9, 2780, 3e8, 2e8))
    nose = asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=1.0, airfoil=asb.KulfanAirfoil("naca0012"))
                                                        for y in onp.linspace(0, 4, 9)])  # fmt: skip
    secs = mfg.WingStructure(items=[mfg.Skin(aluminium, chord=(0, 0.3))]).sections(nose)
    _, walls, u, _ = secs.deflections(_tip_load(secs, torque=100.0))._solved
    s, state = secs._results["section"], _State(walls, u, secs)
    theta = onp.zeros((*onp.shape(s.chord), len(s.pieces), 1)) + onp.linspace(0, onp.pi, 401)
    x, z, _, _, nx, nz, fiber = s._points_at(theta)
    d, E = s.depth[0][..., None], s._layers[0][4]
    c = onp.asarray(s.chord)[..., None, None]
    compression = -E / fiber * state.strain(("covers", theta), c * x + d * nx, c * z + d * nz)
    rows = [r for r in s._margin_data(state) if r["mode"] == "buckling"]
    assert len(rows) == 2
    for row in rows:
        here = [q for q, (side, _) in enumerate(s.pieces) if f"({side})" in row["member"] and s.mask[0, q]]
        read, critical, shear, _ = row["at"](theta[:, here])
        assert read == pytest.approx(compression[:, here], rel=1e-9, abs=1e-12 * onp.max(onp.abs(compression)))
        dense = onp.max(read / critical + (shear / onp.asarray(row["shear_critical"])[..., None, None]) ** 2, axis=(-1, -2))
        assert onp.max(_buckled(row, 1.0, 1.0, 0.0), axis=-1) == pytest.approx(dense, rel=1e-4)
    # Swept 30 degrees either way, loads as `get_spanwise_loads()` gives them (a point aft of the line's tip, in the wing's
    # axes): the walls turn them to the line, and the rows are read on the sections normal to it, so that far from the
    # root each row is that of `margins(loads)` (read on the streamwise sections, a web's buckling read 0.55 times, the
    # skins' 2.0 to 2.5 times), but the skins' shear, and so their buckling, up to 1.3 times, at most 2.5% below: the walls'
    # sections are rigid in their planes, as ribs everywhere (shells of this box with ribs 1 to 2 chords apart read
    # within 4% of `margins()` between them); on the cut normal to the line, the walls' flows carry the shear
    for sweep in (30.0, -30.0):
        swept = asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec(xyz_le=[y * onp.tan(onp.radians(sweep)), y, 0], chord=0.2, airfoil=foil)
                                                             for y in onp.linspace(0, 4, 9)])  # fmt: skip
        secs = mfg.WingStructure(items=[mfg.SparCap(0.4, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Skin(balsa)]).sections(swept)
        y = onp.asarray(secs.y)
        middle = (y > 0.3 * y[-1]) & (y < 0.7 * y[-1])
        loads = _tip_load(secs, force=(0.0, 0.0, 20.0), aft=0.02)
        d = secs.deflections(loads)
        with warnings.catch_warnings():  # (Closed: no warning of the walls' own torsion)
            warnings.filterwarnings("error", message=".*own torsion")
            walls_margins = d.margins()
        for w, b in zip(walls_margins.rows, secs.margins(loads).rows):
            ratio = largest(w)[middle] / largest(b)[middle]
            if w["member"].startswith("skin") and w["mode"] in ("shear strength", "buckling"):
                assert onp.all((ratio > 0.975) & (ratio < 1.45))
            else:
                assert ratio == pytest.approx(1.0, abs=0.03)
        _, walls, u, _ = d._solved  # Its flows (over their thickness in the stations' planes per their own) and their rise
        flows = walls._strains(u)[2]
        e = int(onp.argmin(abs((walls.y[walls.e0] + walls.y[walls.e0 + 1]) / 2 - 2.0)))
        thick = (walls.thick[walls.e0[e]] + walls.thick[walls.e0[e] + 1]) / 2
        q = onp.concatenate([flows[e, : len(thick)] / thick, flows[e, len(thick) :]])
        Z = (walls.Z[walls.e0[e]] + walls.Z[walls.e0[e] + 1]) / 2
        assert sum(q[i] * (Z[b] - Z[a]) for i, (a, b) in enumerate(walls.elements)) == pytest.approx(20.0, rel=0.01)
    # A load beyond the tip (as this one, at the shear center of a swept line's tip) keeps its moment about the chord's
    # direction: it lost e sin^2(sweep) of its arm about the line, kept at the tip
    from aerosandbox.structures._walls import _hats

    yp = onp.array([0.0, 1.0, 2.0])
    assert _hats(onp.array([2.3]), yp) @ onp.ones(3) == pytest.approx(1.0) and _hats(onp.array([2.3]), yp) @ yp == pytest.approx(2.3)
    # Swept, an open C-nose's walls, held in their turning by their own torsion, twist and shear it under bending where
    # a beam does not: a warning says so (the closed box above is silent)
    aluminium = mfg.Stock("aluminium", "sheet", 2780, thickness=4e-3, material=Material(70e9, 27e9, 2780, 3e8, 2e8))
    swept = asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec(xyz_le=[y * onp.tan(onp.radians(30)), y, 0], chord=0.2, airfoil=foil)
                                                         for y in onp.linspace(0, 1.5, 5)])  # fmt: skip
    secs = mfg.WingStructure(items=[mfg.Skin(aluminium, chord=(0, 0.3))]).sections(swept)
    at = (float(onp.mean(secs.shear_center_x_over_c)) - secs._f0) * 0.2 * onp.cos(onp.radians(30))
    with pytest.warns(UserWarning, match=r"held in their turning by the open walls' own torsion \(\d+% of its GJ\).* skin \(upper\)'s up to"):
        secs.deflections(_tip_load(secs, aft=at)).margins()


def test_structure_sections_take_the_loads_of_an_analysis():
    """
    `sections.margins(loads)` takes `get_spanwise_loads()` as it comes: swept 30 degrees, its bending moment and torque
    about the line are those of `"internal_M_g"` turned to it (at 30 degrees, its own 'bending_moment' is 14% low and
    its 'torque' off in sign); straight, the same margins as the keywords of its 'bending_moment', 'shear' and 'torque';
    of the left half, of the right; loads and keywords together raise.
    """
    from aerosandbox.structures import Material
    from aerosandbox.structures._walls import line_loads

    balsa = mfg.Stock("balsa", "sheet", 160, thickness=0.8e-3, material=Material(3e9, 0.1e9, 160, 20e6, 2e6, transverse_modulus=0.05e9))
    carbon = mfg.Stock("carbon", "strip", 1550, thickness=0.3e-3, width=3e-3, material=Material(140e9, 5e9, 1550, 1.2e9, 50e6))
    foil = asb.KulfanAirfoil("naca2412")
    for sweep in (30.0, 0.0):
        wing = asb.Wing(name="Wing", symmetric=True, xsecs=[asb.WingXSec(xyz_le=[y * onp.tan(onp.radians(sweep)), y, 0], chord=0.2, airfoil=foil)
                                                            for y in onp.linspace(0, 1.0, 3)])  # fmt: skip
        secs = mfg.WingStructure(items=[mfg.SparCap(0.4, [mfg.Layer(carbon)]), mfg.ShearWeb(balsa), mfg.Skin(balsa)]).sections(wing)
        analysis = asb.VortexLatticeMethod(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=20.0, alpha_deg=5.0), spanwise_resolution=24)
        loads = analysis.get_spanwise_loads(wing, axis_x_over_c=0.4)
        M, V, T = (onp.asarray(v) for v in line_loads(secs, loads))
        y = onp.asarray(secs.y)
        # The reference: its moment about the line, turned to it at each strip, interpolated along the line
        xyz = onp.stack([loads["x"], loads["y"], loads["z"]], axis=-1)
        line = onp.gradient(xyz, axis=0)
        line = line / onp.linalg.norm(line, axis=-1, keepdims=True)
        normal = onp.array([1.0, 0.0, 0.0]) - line[:, :1] * line
        normal = normal / onp.linalg.norm(normal, axis=-1, keepdims=True)
        cos_sweep = onp.linalg.norm(line[:, 1:], axis=-1)
        along = loads["distance_from_root"][0] / cos_sweep[0] + onp.concatenate([[0], onp.cumsum(onp.diff(loads["distance_from_root"]) / cos_sweep[1:])])
        inside = (y > along[0]) & (y < along[-1])
        for mine, theirs in ((M, onp.sum(loads["internal_M_g"] * normal, axis=-1)), (V, loads["shear"]), (T, onp.sum(loads["internal_M_g"] * line, axis=-1))):
            assert mine[inside] == pytest.approx(onp.interp(y[inside], along, theirs), abs=0.01 * onp.max(onp.abs(M)))
        if sweep:
            assert M[0] > 1.1 * float(loads["bending_moment"][0])
            left = analysis.get_spanwise_loads(wing, side="left", axis_x_over_c=0.4)
            assert onp.asarray(line_loads(secs, left)) == pytest.approx(onp.asarray(line_loads(secs, loads)), rel=1e-6, abs=1e-9)
        else:
            by_hand = secs.margins(**{k: onp.interp(y, along, loads[k]) for k in ("bending_moment", "shear", "torque")})
            for a, b in zip(secs.margins(loads).rows, by_hand.rows):
                at = lambda row: (lambda r: r.max(axis=-1) if row["points"] else r)(onp.asarray(row["failure_index"]))[..., inside]  # noqa: E731
                assert at(a) == pytest.approx(at(b), rel=0.02, abs=0.02 * onp.max(onp.abs(at(b))))
    with pytest.raises(ValueError, match="not both"):
        secs.margins(loads, shear=1.0)


def _feather_planform() -> asb.Wing:
    """The tests' Feather planform: its spar line straight and level, 12.8 degrees of dihedral, its root airfoil."""
    eta = onp.arange(8) / 7
    chords = [0.2099, 0.2048, 0.1997, 0.1946, 0.1764, 0.1480, 0.1197, 0.0913]
    half, dihedral = 1.489055724476123 / 2, onp.radians(12.794708167201831)
    return asb.Wing(name="Wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[(0.3186 * (chords[0] - ch)), e * half * onp.cos(dihedral), e * half * onp.sin(dihedral)], chord=ch,
                     airfoil=_feather_airfoil()) for e, ch in zip(eta, chords)
    ])  # fmt: skip


def _feather_sized(t_skin=0.0254 / 64, cut_at_root=()):
    from aerosandbox.structures import Material

    items = _feather_items("film on top")
    sheet = items[2].stock
    items[2] = mfg.Skin(sheet, chord=items[2].chord, thickness=t_skin)
    return mfg.WingStructure(items=items, cut_at_root=cut_at_root)


@pytest.mark.filterwarnings("ignore:.*hangs on an open wall")
def test_structure_walls_in_an_optimization():
    """
    The least D-box skin of a wing of Feather's section that does not diverge below 1.1 times the speed where its drawn
    skin does: the margin is active at the solution, and the same structure of the solution's numbers has the same margin;
    the derivative of the twist by the skin's thickness, in an `Opti` and by PyTorch, is that of differences.
    """
    wing = _wing(_feather_airfoil(), chords=(0.21, 0.12), span=0.75)
    airplane = asb.Airplane(wings=[wing])
    drawn = float(_feather_sized().sections(wing).divergence_margin(airplane, asb.OperatingPoint(velocity=10.0)))
    at = asb.OperatingPoint(velocity=1.1 * 10 / onp.sqrt(1 - drawn))
    opti = asb.Opti()
    t = opti.variable(init_guess=0.0254 / 64, lower=0.1e-3, upper=3e-3)
    secs = _feather_sized(t).sections(wing)
    margin = secs.divergence_margin(airplane, at)
    opti.subject_to(margin >= 0)
    opti.minimize(secs.mass() / 0.01)
    sol = opti.solve(verbose=False)
    assert float(sol(margin)) == pytest.approx(0, abs=1e-6)
    assert sol(t) > 0.0254 / 64
    again = _feather_sized(float(sol(t))).sections(wing).divergence_margin(airplane, at)
    assert float(again) == pytest.approx(0, abs=1e-6)
    import aerosandbox.numpy as np

    # Derivatives of the tip's twist under a tip load
    loads = _schrenk_loads(wing)

    def tip(t):
        return _feather_sized(t).sections(wing).deflections(loads).twist[..., -1]

    h, t0 = 1e-7, 0.0254 / 64
    difference = (8 * (tip(t0 + h) - tip(t0 - h)) - (tip(t0 + 2 * h) - tip(t0 - 2 * h))) / (12 * h)
    opti = asb.Opti()
    tv = opti.variable(init_guess=t0)
    assert opti.value(np.gradient_of(tip, tv), opti.initial()) == pytest.approx(difference, rel=1e-5)
    if importlib.util.find_spec("torch") is not None:
        import torch

        tt = torch.tensor(t0, dtype=torch.float64, requires_grad=True)
        assert float(torch.autograd.grad(tip(tt), tt)[0]) == pytest.approx(difference, rel=1e-5)


@pytest.mark.filterwarnings("ignore:.*hangs on an open wall")
def test_structure_walls_of_a_batch_of_loads():
    """
    Several speeds x several angles of attack, of `LiftingLine`, with their load factors: each case's deflections, forces
    and twist are those of the case alone; the wing's weight pulls the tip down by what it adds alone (it is linear).
    """
    wing = _feather_planform()
    airplane = asb.Airplane(wings=[wing])
    secs = _feather_sized().sections(wing)
    speeds, alphas = onp.array([[8.0], [11.0]]), onp.array([2.0, 5.0, 8.0])
    loads = asb.LiftingLine(airplane=airplane, op_point=asb.OperatingPoint(velocity=speeds, alpha_deg=alphas)).get_spanwise_loads(wing)
    n = onp.array([[1.0], [2.0]])
    d = secs.deflections(loads, load_factor=n)
    S = len(onp.asarray(secs.y))
    assert onp.shape(d.twist) == onp.shape(d.deflection) == onp.shape(d.forces["trailing edge"]) == (2, 3, S)
    for i, j in ((0, 0), (1, 2)):
        one = {k: (v[i, j] if onp.ndim(v) > 1 and onp.shape(v)[:2] == (2, 3) else v) for k, v in loads.items()}
        alone = secs.deflections(one, load_factor=float(n[i, 0]))
        assert onp.asarray(d.twist)[i, j] == pytest.approx(onp.asarray(alone.twist), rel=1e-9)
        assert onp.asarray(d.forces["spar cap (upper)"])[i, j] == pytest.approx(onp.asarray(alone.forces["spar cap (upper)"]), rel=1e-9)
    one = {k: (v[1, 1] if onp.ndim(v) > 1 and onp.shape(v)[:2] == (2, 3) else v) for k, v in loads.items()}
    weight = secs.deflections({**one, "F_g_per_span": 0 * one["F_g_per_span"], "torque_per_span": 0 * one["torque_per_span"]}, load_factor=1.0)
    air = secs.deflections(one)
    assert onp.asarray(d.deflection)[1, 1] == pytest.approx(onp.asarray(air.deflection) + 2 * onp.asarray(weight.deflection), rel=1e-9)
    assert float(weight.deflection[-1]) < 0


def test_structure_sections_are_silent_on_a_classic_film_wing():
    """
    A classic rib wing (spruce caps with a web, balsa leading and trailing edges, all under Mylar): its edges hang on
    the film, but the section without them has only 6% less EI, within the wood's own spread, so no warning; Feather's
    carbon strip on film (64%) warns (`test_structure_sections_of_a_strip_on_an_open_wall`).
    """
    import warnings

    from aerosandbox.structures import Material

    balsa = Material(3e9, 0.1e9, 160, 12e6, 1.5e6, transverse_modulus=0.05e9)
    spruce = Material(10e9, 0.7e9, 450, 60e6, 6e6, transverse_modulus=0.6e9)
    items = [
        mfg.SparCap(0.25, [mfg.Layer(mfg.Stock("spruce 3 x 6", "strip", 450, thickness=3e-3, width=6e-3, material=spruce))]),
        mfg.ShearWeb(mfg.Stock("balsa 0.8", "sheet", 160, thickness=0.8e-3, material=balsa)),
        mfg.LeadingEdge(mfg.Stock("balsa 6 x 6", "strip", 160, thickness=6e-3, width=6e-3, material=balsa)),
        mfg.TrailingEdge(mfg.Stock("balsa 3 x 12", "strip", 160, thickness=3e-3, width=12e-3, material=balsa)),
        mfg.Film(mfg.Stock("Mylar", "film", 1390, thickness=7.5e-6, material=Material(4e9, 4e9 / 2.6, 1390, 1e8, 5e7))),
    ]
    foil = asb.Airfoil("sd7037")
    wing = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, 0, 0], chord=0.22, airfoil=foil),
                                           asb.WingXSec(xyz_le=[0.12, 0.75, 0.06], chord=0.12, airfoil=foil)])  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # (Not of the arithmetic inside)
        secs = mfg.WingStructure(items=items).sections(wing)
    hung = secs._results["hung"]
    assert hung["names"] == ("leading edge", "trailing edge")
    share = onp.max(onp.abs(1 - onp.asarray(hung["EI"]) / onp.asarray(secs.EI)))
    assert 0.05 < share < 0.1
