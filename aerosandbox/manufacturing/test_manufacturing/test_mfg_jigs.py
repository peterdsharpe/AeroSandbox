"""Building jigs (`mfg.jigs.for_structure()`): combs on the board, cut to the lower surface; gauges; mirrors."""

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.manufacturing as mfg

shapely = pytest.importorskip("shapely")

DATUM = -0.04
PLY = mfg.STOCKS["plywood, poplar, 3 mm"]
BALSA = mfg.STOCKS["balsa sheet 1/16 in, medium"]
TWISTS = (0.0, -2.0, -5.0)


def _wing(symmetric=True, frame=None, parts=()):
    """Tapered and swept, with a break in dihedral and twist at each cross-section."""
    foil = asb.Airfoil("naca2412")
    return asb.Wing(name="Wing", symmetric=symmetric, frame=frame, parts=list(parts), xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, twist_deg=TWISTS[0], airfoil=foil),
        asb.WingXSec(xyz_le=[0.02, 0.3, 0.02], chord=0.17, twist_deg=TWISTS[1], airfoil=foil),
        asb.WingXSec(xyz_le=[0.05, 0.5, 0.06], chord=0.12, twist_deg=TWISTS[2], airfoil=foil),
    ])  # fmt: skip


def _break(wing) -> float:
    """The span fraction of the middle cross-section."""
    spans = onp.asarray(wing.span(_sectional=True), dtype=float)
    return float(spans[0] / onp.sum(spans))


def _in_airplane_axes(volume, uv) -> onp.ndarray:
    """Points (n, 2) of a placed flat part's mid-plane, in airplane axes."""
    uv = onp.asarray(uv, dtype=float)
    return volume._xyz + onp.concatenate([uv, onp.zeros((len(uv), 1))], axis=1) @ onp.asarray(volume._axes).T


def _lower_side(wing, f) -> onp.ndarray:
    """The lower side of `section_at(f)`, from the leading edge, in the wing's axes (n, 3)."""
    polygon, frame = wing.section_at(f)
    pose = frame._pose(None)
    axes = onp.eye(3) if pose.axes is None else onp.asarray(pose.axes, dtype=float)
    points = onp.asarray(polygon.coordinates, dtype=float)
    lower = points[int(onp.argmin(onp.linalg.norm(points, axis=1))) :]
    return onp.asarray(pose.xyz, dtype=float) + lower[:, :1] * axes[:, 0] + lower[:, 1:] * axes[:, 2]


def test_jigs_combs_stand_on_the_datum_and_follow_the_lower_surface():
    wing = _wing()
    stations = [0.1, 0.5, 0.9]
    jigs = mfg.jigs.for_structure(asb.Airplane(parts=[wing]), "Wing", datum_z=DATUM, combs_at=stations)
    placed = jigs.airplane.volumes[::2]  # Each followed by its mirror image
    assert [v.name for v in placed] == ["comb 1", "comb 2", "comb 3"] and {v.group for v in placed} == {"comb"}
    for comb, f in zip(placed, stations):
        points = comb.mesh()[0]
        assert onp.min(points[:, 2]) == pytest.approx(DATUM, abs=1e-9)
        # The lower edge of its lower face stands on the board: one edge of the foot, the comb leaning with the dihedral
        assert onp.count_nonzero(onp.abs(points[:, 2] - DATUM) < 1e-9) == 2
        # Every point of the section's lower side is a point of the cut
        cut = _in_airplane_axes(comb, comb.shape.outline)
        expected = _lower_side(wing, f)
        distances = onp.linalg.norm(expected[:, None] - cut[None], axis=2).min(axis=1)
        assert onp.max(distances) < 1e-9
        assert comb.shape.thickness == PLY.thickness and comb.stock == PLY

    # With a clearance, the cut lies that far below the surface, normal to it (mitered: its points no nearer)
    clearance = 0.5e-3
    airplane = asb.Airplane(parts=[wing])
    jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, combs_at=[0.5], clearance=clearance)
    comb = jigs.combs[0]
    lower = jigs.combs[0].shape.outline[3:-1][::-1]  # The cut, from the leading edge
    polygon, _ = wing.section_at(0.5)
    points = onp.asarray(polygon.coordinates, dtype=float)
    surface = shapely.LineString(points[int(onp.argmin(onp.linalg.norm(points, axis=1))) :])
    distances = shapely.distance(shapely.points(lower), surface)
    assert onp.min(distances) == pytest.approx(clearance, rel=1e-9)
    assert onp.max(distances) < 1.01 * clearance
    assert comb.name == "comb 1"


def test_jigs_gauges_give_the_twist_and_their_tolerance():
    wing = _wing(parts=[mfg.WingStructure(items=[mfg.Ribs([0, 0.25, 1], BALSA)])])
    stations = [0.0, _break(wing), 1.0, 0.25]
    jigs = mfg.jigs.for_structure(asb.Airplane(parts=[wing]), "Wing", datum_z=DATUM, gauges_at=stations)
    gauges = jigs.gauges
    for gauge, twist in zip(gauges, TWISTS):
        assert gauge.angle_deg == pytest.approx(twist, abs=1e-6)
    chords = (0.2, 0.17, 0.12)
    for gauge, chord in zip(gauges, chords):
        assert gauge.length == pytest.approx(chord, rel=1e-4)  # From the leading to the lower trailing edge
        assert gauge.edge_tolerance == pytest.approx(gauge.length * onp.tan(onp.radians(0.25)), rel=1e-12)
    assert gauges[0].edge_tolerance == pytest.approx(0.87e-3, abs=0.005e-3)  # 0.25 degrees over 200 mm
    assert "+0.00 deg" in gauges[0].label and "0.87 mm over 200 mm is 0.25 deg" in gauges[0].label

    placed = jigs.airplane.volumes[::2]
    assert [v.name for v in placed] == [g.name for g in gauges] and {v.group for v in placed} == {"incidence_gauge"}
    t, rib = PLY.thickness, BALSA.thickness
    for gauge, volume, beside in zip(gauges, placed, (0.0, 0.0, 0.0, rib / 2)):
        points = volume.mesh()[0]
        assert onp.min(points[:, 2]) == pytest.approx(DATUM, abs=1e-9)
        # Beside its station: on the root's side below 0.5, else the tip's, past the rib there
        _, frame = wing.section_at(gauge.span_fraction)
        pose = frame._pose(None)
        side = -1 if gauge.span_fraction < 0.5 else 1
        normal = side * (onp.eye(3) if pose.axes is None else onp.asarray(pose.axes))[:, 1]
        across = (points - onp.asarray(pose.xyz)) @ normal
        assert onp.min(across) == pytest.approx(beside, abs=1e-12)
        assert onp.max(across) == pytest.approx(beside + t, abs=1e-12)
        # Its top edge is the station's lower side, moved across to the gauge's plane
        top = _in_airplane_axes(volume, volume.shape.outline[2:])
        expected = _lower_side(wing, gauge.span_fraction)[::-1] + (beside + t / 2) * normal
        assert onp.max(onp.linalg.norm(top - expected, axis=1)) < 1e-9


def test_jigs_are_mirrored_for_a_symmetric_wing_and_follow_its_frame():
    jigs = mfg.jigs.for_structure(
        asb.Airplane(parts=[_wing()]), "Wing", datum_z=DATUM, combs_at=[0, 0.4, 1], gauges_at=[0, 1]
    )
    volumes = jigs.airplane.volumes
    assert len(volumes) == 10
    for volume, image in zip(volumes[::2], volumes[1::2]):
        assert image.name == volume.name
        assert onp.allclose(image.mesh()[0], volume.mesh()[0] * [1, -1, 1], rtol=0, atol=1e-15)
        assert image.volume() == pytest.approx(volume.volume(), rel=1e-15)
        a, b = volume.mass_properties(), image.mass_properties()
        assert b.mass == pytest.approx(a.mass, rel=1e-15) and b.y_cg == pytest.approx(-a.y_cg, abs=1e-15)
    # The end combs lie inside the wing's span, their faces on its end planes (as ribs); the root's gauge outside it
    combs, gauges = volumes[:6:2], volumes[6::2]
    assert onp.min([onp.min(v.mesh()[0][:, 1]) for v in combs]) == pytest.approx(0, abs=1e-12)
    _, frame = _wing().section_at(1.0)
    tip = frame._pose(None)
    beyond = (combs[2].mesh()[0] - onp.asarray(tip.xyz)) @ onp.asarray(tip.axes)[:, 1]
    assert onp.max(beyond) == pytest.approx(0, abs=1e-12)
    assert onp.max(gauges[0].mesh()[0][:, 1]) == pytest.approx(0, abs=1e-12)

    # One side only; and placed where the wing is, the board in the wing's axes
    moved = _wing(symmetric=False, frame=asb.Frame(xyz=[0.3, 0.1, 0.2]))
    jigs = mfg.jigs.for_structure(asb.Airplane(parts=[moved]), "Wing", datum_z=DATUM, combs_at=[0.4], gauges_at=[1])
    assert [v.name for v in jigs.airplane.volumes] == ["comb 1", "incidence gauge 1"]
    for volume in jigs.airplane.volumes:
        assert onp.min(volume.mesh()[0][:, 2]) == pytest.approx(DATUM + 0.2, abs=1e-9)
    assert jigs.gauges[0].angle_deg == pytest.approx(TWISTS[2], abs=1e-6)


def test_jigs_bill_of_materials_sees_them():
    airplane = asb.Airplane(name="Glider", parts=[_wing()])
    jigs = mfg.jigs.for_structure(airplane, "Wing", datum_z=DATUM, combs_at=[0.2, 0.7], gauges_at=[1])
    assert jigs.airplane.name == "Glider jigs"
    bom = mfg.bill_of_materials(jigs.airplane)
    assert bom["name"] == ["comb 1", "comb 2", "incidence gauge 1"] and bom["count"] == [2, 2, 2]
    assert bom["stock"] == [PLY.name] * 3
    for row, comb in zip(bom, jigs.combs + [jigs.gauges[0].volume]):
        assert row["area [m^2]"] == pytest.approx(comb.shape.area(), rel=1e-15)
        assert row["total mass [kg]"] == pytest.approx(2 * PLY.density * comb.shape.volume(), rel=1e-12)
    assert airplane.volumes == ()  # The airplane itself has no jigs


def test_jigs_step(tmp_path):
    pytest.importorskip("cadquery")
    jigs = mfg.jigs.for_structure(asb.Airplane(parts=[_wing()]), "Wing", datum_z=DATUM, combs_at=[0.5], gauges_at=[1])
    path = tmp_path / "jigs.step"
    mfg.export_step(jigs.airplane, path)
    assert path.stat().st_size > 0


def test_jigs_take_numbers_and_a_board_below_the_wing():
    airplane = asb.Airplane(parts=[_wing()])
    with pytest.raises(ValueError, match="lower `datum_z`"):
        mfg.jigs.for_structure(airplane, "Wing", datum_z=0.0, combs_at=[0.1])
    with pytest.raises(ValueError, match="one wing named 'Tail'"):
        mfg.jigs.for_structure(airplane, "Tail", datum_z=DATUM)
    opti = asb.Opti()
    wing = _wing()
    wing.xsecs[0].chord = opti.variable(init_guess=0.2)
    with pytest.raises(TypeError, match="needs numbers of one airplane"):
        mfg.jigs.for_structure(asb.Airplane(parts=[wing]), "Wing", datum_z=DATUM, combs_at=[0.5])
