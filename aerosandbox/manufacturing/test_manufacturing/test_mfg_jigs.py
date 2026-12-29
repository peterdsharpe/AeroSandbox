"""Building jigs (`mfg.jigs.for_structure()`): cradles, comb rails and incidence gauges on a flat board; mirrors."""

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.manufacturing as mfg

shapely = pytest.importorskip("shapely")

DATUM = -0.04
PLY = mfg.STOCKS["plywood, poplar, 3 mm"]
BALSA = mfg.STOCKS["balsa sheet 1/16 in, medium"]
CAP = mfg.STOCKS["carbon strip 0.5 x 5 mm"]
SQUARE = mfg.STOCKS["balsa strip 3 x 3 mm, medium"]
TWISTS = (1.0, -2.0, -5.0)
FIRST_DIHEDRAL = onp.arctan2(0.02, 0.3)  # Of the first panel


def _wing(symmetric=True, frame=None, parts=(), flat=False):
    """Tapered and swept, with a break in dihedral (unless flat) and twist at each cross-section."""
    foil = asb.Airfoil("naca2412")
    z = (0, 0, 0) if flat else (0, 0.02, 0.06)
    return asb.Wing(name="Wing", symmetric=symmetric, frame=frame, parts=list(parts), xsecs=[
        asb.WingXSec(xyz_le=[0, 0, z[0]], chord=0.2, twist_deg=TWISTS[0], airfoil=foil),
        asb.WingXSec(xyz_le=[0.02, 0.3, z[1]], chord=0.17, twist_deg=TWISTS[1], airfoil=foil),
        asb.WingXSec(xyz_le=[0.05, 0.5, z[2]], chord=0.12, twist_deg=TWISTS[2], airfoil=foil),
    ])  # fmt: skip


def _break(wing) -> float:
    """The span fraction of the middle cross-section."""
    spans = onp.asarray(wing.span(_sectional=True), dtype=float)
    return float(spans[0] / onp.sum(spans))


def _in_airplane_axes(volume, uv, z=0.0) -> onp.ndarray:
    """Points (n, 2) of a placed flat part's plane at z (its mid-plane by default), in airplane axes."""
    uv = onp.asarray(uv, dtype=float)
    return volume._xyz + onp.concatenate([uv, onp.full((len(uv), 1), z)], axis=1) @ onp.asarray(volume._axes).T


def _plane(wing, f):
    """The origin and axes (columns: u, normal, v) of `section_at(f)`."""
    _, frame = wing.section_at(f)
    pose = frame._pose(None)
    return onp.asarray(pose.xyz), onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)


def _lower_side(wing, f) -> onp.ndarray:
    """The lower side of `section_at(f)`, from the leading edge, in the wing's axes (n, 3)."""
    polygon, _ = wing.section_at(f)
    origin, axes = _plane(wing, f)
    points = onp.asarray(polygon.coordinates, dtype=float)
    lower = points[int(onp.argmin(onp.linalg.norm(points, axis=1))) :]
    return origin + lower[:, :1] * axes[:, 0] + lower[:, 1:] * axes[:, 2]


def _nearest(points, others) -> onp.ndarray:
    """The distance of each point (n, 3) to the nearest of `others` (m, 3)."""
    return onp.linalg.norm(points[:, None] - others[None], axis=2).min(axis=1)


def _top(polygon, u) -> float:
    """The highest v of a shapely polygon at u."""
    cut = polygon.intersection(shapely.LineString([(u, -1), (u, 1)]))
    return float(cut.bounds[3])


def _bottom(polygon, u) -> float:
    cut = polygon.intersection(shapely.LineString([(u, -1), (u, 1)]))
    return float(cut.bounds[1])


def test_jigs_cradles_stand_on_the_datum_and_follow_the_lower_surface():
    wing = _wing()
    stations = [0.1, 0.5, 0.9]
    jigs = mfg.jigs.for_structure(asb.Airplane(parts=[wing]), "Wing", datum_z=DATUM, cradles_at=stations)
    placed = jigs.airplane.volumes[::2]  # Each followed by its mirror image
    assert [v.name for v in placed] == ["cradle 1", "cradle 2", "cradle 3"] and {v.group for v in placed} == {"cradle"}
    for cradle, f in zip(placed, stations):
        points = cradle.mesh()[0]
        assert onp.min(points[:, 2]) == pytest.approx(DATUM, abs=1e-9)
        # The lower edge of its lower face stands on the board, the cradle leaning with the dihedral
        assert onp.count_nonzero(onp.abs(points[:, 2] - DATUM) < 1e-9) == 2
        # Every point of the section's lower side is a point of the cut
        assert onp.max(_nearest(_lower_side(wing, f), _in_airplane_axes(cradle, cradle.shape.outline))) < 1e-9
        assert cradle.shape.thickness == PLY.thickness and cradle.stock == PLY

    # With a clearance, the cut lies that far below the surface, normal to it (mitered: its points no nearer)
    clearance = 0.5e-3
    airplane = asb.Airplane(parts=[wing])
    jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, cradles_at=[0.5], clearance=clearance)
    lower = jigs.cradles[0].shape.outline[3:-1][::-1]  # The cut, from the leading edge
    polygon, _ = wing.section_at(0.5)
    points = onp.asarray(polygon.coordinates, dtype=float)
    surface = shapely.LineString(points[int(onp.argmin(onp.linalg.norm(points, axis=1))) :])
    distances = shapely.distance(shapely.points(lower), surface)
    assert onp.min(distances) == pytest.approx(clearance, rel=1e-9)
    assert onp.max(distances) < 1.01 * clearance


def test_jigs_gauges_give_the_angle_in_their_plane_and_their_tolerance():
    wing = _wing()
    stations = [0.0, _break(wing), 1.0]
    jigs = mfg.jigs.for_structure(asb.Airplane(parts=[wing]), "Wing", datum_z=DATUM, gauges_at=stations)
    gauges = jigs.gauges
    # At a symmetric root, in the plane of symmetry: the twist about the first panel's span, seen in that plane
    root = onp.degrees(onp.arctan(onp.tan(onp.radians(TWISTS[0])) / onp.cos(FIRST_DIHEDRAL)))
    assert gauges[0].angle_deg == pytest.approx(root, abs=1e-6) and abs(root - TWISTS[0]) > 2e-3
    for gauge, twist in zip(gauges[1:], TWISTS[1:]):
        assert gauge.angle_deg == pytest.approx(twist, abs=1e-6)
    for gauge, chord in zip(gauges, (0.2, 0.17, 0.12)):
        assert gauge.reads == "surface"
        assert gauge.length == pytest.approx(chord, rel=1e-4)  # From the leading to the lower trailing edge
        assert gauge.edge_tolerance == pytest.approx(gauge.length * onp.tan(onp.radians(0.25)), rel=1e-12)
    assert gauges[0].edge_tolerance == pytest.approx(0.87e-3, abs=0.005e-3)  # 0.25 degrees over 200 mm
    assert "surface): +1.00 deg" in gauges[0].label and "0.87 mm over 200 mm is 0.25 deg" in gauges[0].label

    placed = jigs.airplane.volumes[::2]
    assert [v.name for v in placed] == [g.name for g in gauges] and {v.group for v in placed} == {"incidence_gauge"}
    t = PLY.thickness
    for gauge, volume in zip(gauges, placed):
        points = volume.mesh()[0]
        assert onp.min(points[:, 2]) == pytest.approx(DATUM, abs=1e-9)
        # Beside its station, its face on the station's plane: on the root's side below 0.5, else the tip's
        origin, axes = _plane(wing, gauge.span_fraction)
        normal = (-1 if gauge.span_fraction < 0.5 else 1) * axes[:, 1]
        across = (points - origin) @ normal
        assert onp.min(across) == pytest.approx(0, abs=1e-12) and onp.max(across) == pytest.approx(t, abs=1e-12)
        # Its top edge is the station's lower side, moved across to the gauge's plane
        expected = _lower_side(wing, gauge.span_fraction) + t / 2 * normal
        assert onp.max(_nearest(expected, _in_airplane_axes(volume, volume.shape.outline))) < 1e-9


def _ribbed(symmetric=True, items=(), flat=False, stations=(0, 0.25, 0.5, 0.75, 1), tabs=True, plane="section"):
    ribs = mfg.Ribs(stations, BALSA, plane=plane, tabs=mfg.JigTabs(DATUM, x_over_c=(0.4, 0.8)) if tabs else None)
    return _wing(symmetric=symmetric, flat=flat, parts=[mfg.WingStructure(items=[ribs, *items])])


def test_jigs_gauge_at_a_rib_cut_by_a_web_stays_below_the_wing_and_cradles_go_beside_it():
    """
    A rib cut into a nose and a tail by a shear web leaves a slot: the gauge there stops at the wing's lower surface (it
    reached up 1 km through the slot, so that every cradle "met" it).
    """
    wing = _ribbed(items=[mfg.SparCap(0.3, layers=[mfg.Layer(CAP)]), mfg.ShearWeb(BALSA)])
    jigs = mfg.jigs.for_structure(asb.Airplane(parts=[wing]), "Wing", datum_z=DATUM, cradles_at=[0.1, 0.6],
                                  gauges_at=[0.5])  # fmt: skip
    (gauge,) = jigs.gauges
    assert gauge.reads == "rib" and len(jigs.cradles) == 2
    outline = shapely.Polygon(gauge.volume.shape.outline)
    polygon, _ = wing.section_at(0.5)
    section = shapely.Polygon(polygon.coordinates)
    assert outline.bounds[3] < section.bounds[3] - 0.5 * (section.bounds[3] - section.bounds[1])  # No spike up the slot


def test_jigs_gauge_reads_the_rib_under_a_skin_notched_clear_of_cap_and_strips():
    wing = _ribbed(symmetric=False, items=[
        mfg.SparCap(0.25, layers=[mfg.Layer(CAP)]), mfg.Skin(BALSA, chord=(0, 0.3)), mfg.LeadingEdge(SQUARE),
        mfg.TrailingEdge(SQUARE),
    ])  # fmt: skip
    airplane = asb.Airplane(parts=[wing])
    jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, gauges_at=[0.5])
    (gauge,) = jigs.gauges
    assert gauge.reads == "rib" and "reads the rib" in gauge.label
    rib = next(v for v in airplane.volumes if v.name == "rib 3")
    # Both in the plane of the section at 0.5 (the rib's, and the gauge's beside it): their (u, v) are the section's
    origin, axes = _plane(wing, 0.5)
    assert rib._xyz is not None and onp.allclose(rib._xyz, origin, rtol=0, atol=1e-15)
    rib_polygon = shapely.Polygon(rib.shape.outline)
    gauge_polygon = shapely.Polygon(gauge.volume.shape.outline)
    polygon, _ = wing.section_at(0.5)
    section = shapely.Polygon(polygon.coordinates)
    chord = float(section.bounds[2])
    for x in (0.08, 0.12, 0.18, 0.55, 0.65, 0.9):  # Clear of the caps, strips, tabs and rails
        u = x * chord
        assert _top(gauge_polygon, u) == pytest.approx(_bottom(rib_polygon, u), abs=1e-9)
        if x < 0.3:  # Under the skin: the rib's edge is a skin's thickness above the surface
            assert _bottom(rib_polygon, u) - _bottom(section, u) > 0.9 * BALSA.thickness
    # Notched 1 mm clear of the lower cap (5 mm wide, at 25% of the chord, on the skin's inside)
    cap = next(v for v in airplane.volumes if v.name.startswith("spar cap 1 lower"))
    path = cap.shape.path
    along = path[1] - path[0]
    middle = path[0] + along * ((origin - path[0]) @ axes[:, 1]) / (along @ axes[:, 1])  # Where it crosses the plane
    center = (middle - origin) @ axes[:, [0, 2]]  # The cap's center in the plane
    # (to 1e-5 m: the cap is straight in its bay, a few µm off its place on the covers at the station)
    assert _top(gauge_polygon, center[0]) <= center[1] - CAP.thickness / 2 - 1e-3 + 1e-5
    assert _top(gauge_polygon, center[0] - 2.4e-3) < center[1] - CAP.thickness / 2 - 0.9e-3
    # Its foot on the board, notched over the rails there
    placed = jigs.airplane.volumes
    assert [v.name for v in placed] == ["rail 1.1", "rail 2.1", "incidence gauge 1"]
    assert onp.min(placed[2].mesh()[0][:, 2]) == pytest.approx(DATUM, abs=1e-9)
    for rail in jigs.rails:  # Nothing of the gauge within 1 mm of a rail, at the board
        points = _in_airplane_axes(placed[2], gauge.volume.shape.outline)
        low = points[points[:, 2] < DATUM + PLY.thickness]
        assert onp.min(shapely.distance(shapely.points(low[:, :2]), shapely.Polygon(rail.shape.outline))) > 0.9e-3


def test_jigs_gauge_clears_a_rib_in_any_plane():
    for plane in ("section", "flight"):
        wing = _ribbed(flat=True, stations=(0, 0.25, 1), tabs=False, plane=plane)
        airplane = asb.Airplane(parts=[wing])
        jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, gauges_at=[0.25])
        rib = next(v for v in airplane.volumes if v.name == "rib 2")
        gauge = jigs.airplane.volumes[0]
        # On the root's side, touching the rib
        assert onp.max(gauge.mesh()[0][:, 1]) == pytest.approx(onp.min(rib.mesh()[0][:, 1]), abs=1e-12)


def test_jigs_cradles_go_between_ribs():
    airplane = asb.Airplane(parts=[_ribbed()])
    with pytest.raises(ValueError, match="cradle 1, at the span fraction 0.5, meets a rib"):
        mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, cradles_at=[0.5])
    with pytest.raises(ValueError, match="meets the incidence gauge 1"):
        mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, cradles_at=[0.6], gauges_at=[0.6])
    jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, cradles_at=[0.6])
    assert [v.name for v in jigs.airplane.volumes[::2]] == ["cradle 1", "rail 1.1", "rail 2.1"]


def test_jigs_stay_clear_of_the_spars_at_a_hinge():
    """Cradles under an aileron with spars at its hinge (`ControlSurfaceSplit(spar=)`), uncovered, the rails under its
    ribs' tabs (one behind the hinge) and a gauge beside a rib there don't meet the spars: they touch at most, by float32
    rounding. (Untwisted and untapered, with dihedral: where the wing twists or tapers, a cradle's faces, cut to its
    mid-plane's section, reach into the wing's surface, and so into the spars too.)"""
    pytest.importorskip("manifold3d")
    from aerosandbox.manufacturing.checks import _manifold, _volume_and_area

    foil = asb.Airfoil("naca2412")
    wing = asb.Wing(name="Wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=foil),
        asb.WingXSec(xyz_le=[0, 0.3, 0], chord=0.2, airfoil=foil,
                     control_surfaces=[asb.ControlSurface("Aileron", symmetric=False, hinge_point=0.75)]),
        asb.WingXSec(xyz_le=[0, 0.5, 0], chord=0.2, airfoil=foil),
    ], parts=[mfg.WingStructure(items=[
        mfg.Ribs(onp.linspace(0, 1, 6), BALSA, tabs=mfg.JigTabs(DATUM, x_over_c=(0.4, 0.8))), mfg.TrailingEdge(SQUARE),
        mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30, spar=BALSA),
    ])])  # fmt: skip
    airplane = asb.Airplane(parts=[wing])
    jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, cradles_at=[0.7, 0.9], gauges_at=[0.8])
    spars = [v for v in airplane.volumes if v.group == "hinge_spar"]
    assert {v.name for v in spars} == {"Aileron false spar 2", "Aileron front spar 2"}
    plates = jigs.airplane.volumes
    assert {v.group for v in plates} == {"cradle", "rail", "incidence_gauge"}
    for plate in plates:
        for spar in spars:
            (p, f), (q, g) = plate.mesh(), spar.mesh()
            shift = (onp.minimum(p.max(axis=0), q.max(axis=0)) + onp.maximum(p.min(axis=0), q.min(axis=0))) / 2
            volume, area = _volume_and_area(_manifold(p, f, shift) ^ _manifold(q, g, shift))  # [mm^3], [mm^2]
            assert volume == 0 or 2 * volume / area < 1e-4, (plate.name, spar.name)


def test_jigs_rail_pockets_meet_the_tabs():
    fit = 0.15e-3
    airplane = asb.Airplane(parts=[_ribbed()])
    jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, fit=fit, cradles_at=[0.4], gauges_at=[0.6])
    rails = [v for v in jigs.airplane.volumes[::2] if v.group == "rail"]
    assert [r.name for r in rails] == ["rail 1.1", "rail 2.1"] and len(jigs.rails) == 2
    height = PLY.thickness
    ribs = [v for v in airplane.volumes[::2] if v.group == "rib"]
    assert len(ribs) == 5
    for rail in rails:
        assert onp.min(rail.mesh()[0][:, 2]) == pytest.approx(DATUM, abs=1e-12)
        assert len(rail.shape.holes) == len(ribs)
        assert shapely.Polygon(rail.shape.outline, rail.shape.holes).is_valid
    for rib in ribs:
        outline = rib.shape.outline
        heights = _in_airplane_axes(rib, outline)[:, 2]
        feet = outline[onp.abs(heights - heights.min()) < 1e-9]  # The tabs' bottom corners, two each
        assert len(feet) == 4
        feet = feet[onp.argsort(feet[:, 0])]
        axes = onp.asarray(rib._axes)
        for rail, corners in zip(rails, (feet[:2], feet[2:])):
            # Where the tab's side edges, on both faces, cross the rail's bottom (the board) and top faces
            points = []
            for x, y in corners:
                for z in (-BALSA.thickness / 2, BALSA.thickness / 2):
                    base = _in_airplane_axes(rib, [[x, y]], z)[0]
                    for level in (DATUM, DATUM + height):
                        s = (level - base[2]) / axes[2, 1]
                        if s >= -1e-9:
                            points.append((base + s * axes[:, 1])[:2])
            assert len(points) in (6, 8)  # The lower face's edges on the board, and all four at the rail's top
            pocket = next(
                shapely.Polygon(h) for h in rail.shape.holes if shapely.Polygon(h).contains(shapely.Point(points[0]))
            )
            hull = shapely.MultiPoint(points).convex_hull
            assert pocket.buffer(1e-12).contains(hull)
            # Each wall of the pocket lies fit / 2 beyond the tab, square to itself
            ring = onp.asarray(shapely.geometry.polygon.orient(pocket).exterior.coords)
            edges = onp.diff(ring, axis=0)
            outward = onp.stack([edges[:, 1], -edges[:, 0]], axis=1) / onp.linalg.norm(edges, axis=1)[:, None]
            corners = onp.asarray(hull.exterior.coords)
            beyond = onp.sum(outward * ring[:-1], axis=1) - onp.max(outward @ corners.T, axis=1)
            assert onp.allclose(beyond, fit / 2, rtol=0, atol=1e-9)


def test_jigs_stand_on_the_tabs_board():
    airplane = asb.Airplane(parts=[_ribbed()])  # Tabs on DATUM
    jigs = mfg.jigs.for_structure(airplane, "Wing", cradles_at=[0.6])  # Their board, by default
    assert onp.min(jigs.airplane.volumes[0].mesh()[0][:, 2]) == pytest.approx(DATUM, abs=1e-9)
    for board in (DATUM - 0.01, DATUM + 0.005):
        message = rf"`datum_z` = {board * 1e3:g} mm, is not that of the ribs' tabs .*, -40 mm"
        with pytest.raises(ValueError, match=message):
            mfg.jigs.for_structure(airplane, "Wing", datum_z=board, cradles_at=[0.6])
    with pytest.raises(ValueError, match="has no tabs"):
        mfg.jigs.for_structure(asb.Airplane(parts=[_wing()]), "Wing", cradles_at=[0.6])


def test_jigs_rails_split_to_fit_their_sheet():
    airplane = asb.Airplane(parts=[_ribbed(stations=onp.linspace(0, 1, 9))])
    whole = mfg.jigs.for_structure(airplane, "Wing").rails  # 3 mm poplar plywood, sold as 0.3 x 0.6 m
    assert [r.name for r in whole] == ["rail 1.1", "rail 2.1"]
    small = mfg.Stock("plywood, 3 mm, small sheets", "sheet", 450, thickness=3e-3, sold_as=(0.2, 0.1))
    split = mfg.jigs.for_structure(airplane, "Wing", stock=small).rails
    for k, rail in enumerate(whole):
        pieces = [r for r in split if r.name.startswith(f"rail {k + 1}.")]
        assert len(pieces) >= 3
        outlines = [shapely.Polygon(p.shape.outline) for p in pieces]
        for p, outline in zip(pieces, outlines):  # Each fits the sheet, its pockets whole inside it
            corners = onp.asarray(shapely.minimum_rotated_rectangle(outline).exterior.coords)
            sides = sorted(onp.linalg.norm(corners[1:3] - corners[:2], axis=1))
            assert sides[1] <= 0.2 + 1e-12 and sides[0] <= 0.1 + 1e-12
            assert all(outline.contains(shapely.Polygon(h)) for h in p.shape.holes)
        # End to end: together they are the whole rail, every pocket in one of them, each butting the next
        assert sum(o.area for o in outlines) == pytest.approx(shapely.Polygon(rail.shape.outline).area, rel=1e-12)
        assert sum(len(p.shape.holes) for p in pieces) == len(rail.shape.holes) == 9
        assert sum(p.shape.area() for p in pieces) == pytest.approx(rail.shape.area(), rel=1e-12)
        for a, b in zip(outlines[:-1], outlines[1:]):
            joint = a.intersection(b)
            assert joint.area < 1e-15 and joint.length > 5e-3


def test_jigs_are_mirrored_for_a_symmetric_wing_and_follow_its_frame():
    jigs = mfg.jigs.for_structure(
        asb.Airplane(parts=[_wing()]), "Wing", datum_z=DATUM, cradles_at=[0, 0.4, 1], gauges_at=[0, 1]
    )
    volumes = jigs.airplane.volumes
    assert len(volumes) == 10
    for volume, image in zip(volumes[::2], volumes[1::2]):
        assert image.name == volume.name
        assert onp.allclose(image.mesh()[0], volume.mesh()[0] * [1, -1, 1], rtol=0, atol=1e-15)
        assert image.volume() == pytest.approx(volume.volume(), rel=1e-15)
        a, b = volume.mass_properties(), image.mass_properties()
        assert b.mass == pytest.approx(a.mass, rel=1e-15) and b.y_cg == pytest.approx(-a.y_cg, abs=1e-15)
    # The end cradles lie inside the wing's span, their faces on its end planes (as ribs); the root's gauge outside it
    cradles, gauges = volumes[:6:2], volumes[6::2]
    assert onp.min([onp.min(v.mesh()[0][:, 1]) for v in cradles]) == pytest.approx(0, abs=1e-12)
    origin, axes = _plane(_wing(), 1.0)
    assert onp.max((cradles[2].mesh()[0] - origin) @ axes[:, 1]) == pytest.approx(0, abs=1e-12)
    assert onp.max(gauges[0].mesh()[0][:, 1]) == pytest.approx(0, abs=1e-12)

    # One side only; and placed where the wing is, the board in the wing's axes
    moved = _wing(symmetric=False, frame=asb.Frame(xyz=[0.3, 0.1, 0.2]))
    jigs = mfg.jigs.for_structure(asb.Airplane(parts=[moved]), "Wing", datum_z=DATUM, cradles_at=[0.4], gauges_at=[1])
    assert [v.name for v in jigs.airplane.volumes] == ["cradle 1", "incidence gauge 1"]
    for volume in jigs.airplane.volumes:
        assert onp.min(volume.mesh()[0][:, 2]) == pytest.approx(DATUM + 0.2, abs=1e-9)
    assert jigs.gauges[0].angle_deg == pytest.approx(TWISTS[2], abs=1e-6)


def test_jigs_bill_of_materials_sees_them():
    airplane = asb.Airplane(name="Glider", parts=[_wing()])
    jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, cradles_at=[0.2, 0.7], gauges_at=[1])
    assert jigs.airplane.name == "Glider jigs"
    bom = mfg.bill_of_materials(jigs.airplane)
    assert bom["name"] == ["cradle 1", "cradle 2", "incidence gauge 1"] and bom["count"] == [2, 2, 2]
    assert bom["stock"] == [PLY.name] * 3
    for row, part in zip(bom, jigs.cradles + [jigs.gauges[0].volume]):
        assert row["area [m^2]"] == pytest.approx(part.shape.area(), rel=1e-15)
        assert row["total mass [kg]"] == pytest.approx(2 * PLY.density * part.shape.volume(), rel=1e-12)
    assert airplane.volumes == ()  # The airplane itself has no jigs


def test_jigs_step(tmp_path):
    pytest.importorskip("cadquery")
    airplane = asb.Airplane(parts=[_ribbed()])
    jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, cradles_at=[0.6], gauges_at=[1])
    path = tmp_path / "jigs.step"
    mfg.export_step(jigs.airplane, path)
    assert path.stat().st_size > 0


def test_jigs_take_numbers_and_a_board_below_the_wing():
    airplane = asb.Airplane(parts=[_wing()])
    with pytest.raises(ValueError, match="lower `datum_z`"):
        mfg.jigs.for_structure(airplane, "Wing", datum_z=0.0, cradles_at=[0.1])
    with pytest.raises(ValueError, match="one wing named 'Tail'"):
        mfg.jigs.for_structure(airplane, "Tail", datum_z=DATUM)
    opti = asb.Opti()
    wing = _wing()
    wing.xsecs[0].chord = opti.variable(init_guess=0.2)
    with pytest.raises(TypeError, match="needs numbers of one airplane"):
        mfg.jigs.for_structure(asb.Airplane(parts=[wing]), "Wing", datum_z=DATUM, cradles_at=[0.5])
