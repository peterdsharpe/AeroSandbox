import re

import numpy as onp
import pytest
from scipy.spatial.transform import Rotation

import aerosandbox as asb
import aerosandbox.manufacturing as mfg
from aerosandbox.manufacturing.hot_wire import _CLEARANCE, _MITER_LIMIT, _TICK, _TOLERANCE, _kerf_ends, _kerf_offset

KERF = 0.8e-3


def _wing(**kwargs) -> asb.Wing:
    """Swept, tapered and twisted, with dihedral that changes at the middle cross-section, and a second airfoil."""
    foil = asb.Airfoil("naca2412")
    return asb.Wing(name="Wing", symmetric=True, xsecs=[
        asb.WingXSec([0, 0, 0], chord=0.25, twist_deg=3, airfoil=foil),
        asb.WingXSec([0.04, 0.5, 0.03], chord=0.18, twist_deg=0.5, airfoil=foil),
        asb.WingXSec([0.09, 0.9, 0.09], chord=0.10, twist_deg=-2, airfoil=asb.Airfoil("naca0010")),
    ], **kwargs)


def _cut(wing: asb.Wing, panel=(0, 1), **kwargs) -> mfg.HotWireCut:
    return mfg.HotWireCut(wing, panel=panel, kerf=KERF, machine=mfg.HotWireMachine(1.2, 4e-3), **kwargs)


def _plane(wing: asb.Wing, fraction: float):
    """The section at a span fraction: its points (u, v), the frame's origin and its turn (columns x, normal, z)."""
    polygon, frame = wing.section_at(fraction)
    turn = onp.eye(3) if frame.angle_deg == 0 else Rotation.from_rotvec(
        onp.asarray(frame.axis) * onp.radians(frame.angle_deg)).as_matrix()
    return onp.asarray(polygon.coordinates), onp.asarray(frame.xyz), turn


def _sharp_wing() -> asb.Wing:
    """A root with a sharp, closed trailing edge (E387), cut off square by the kerf, and a tip with a blunt one."""
    return asb.Wing(name="Sharp", xsecs=[
        asb.WingXSec([0, 0, 0], chord=0.25, twist_deg=2, airfoil=asb.Airfoil("e387")),
        asb.WingXSec([0.03, 0.6, 0.02], chord=0.15, airfoil=asb.Airfoil("naca2412")),
    ])


@pytest.mark.parametrize("wing, panel", [(_wing(), (0, 1)), (_wing(), (1, 2)), (_sharp_wing(), (0, 1))])
def test_each_wire_line_passes_through_both_kerfed_outlines(wing, panel):
    """The wire, rebuilt in 3D from the towers' points, meets each end's plane at the kerfed outline's point of the
    same row (to 1e-9 m); the templates hold the same points, with numbered marks on the same rulings."""
    cut = _cut(wing, panel)
    uvs = [_plane(wing, fraction)[0] for fraction in cut.span_fractions]
    kerfed_ends = _kerf_ends(uvs[0], uvs[1], KERF / 2)[:2]
    path = cut.path()[1:-2]  # Without the entry, the closing point and the exit
    left, right = cut.towers
    x_axis, s_axis, y_axis = cut.axes
    tower_l = cut.datum + path[:, :1] * x_axis + left * s_axis + path[:, 1:2] * y_axis
    tower_r = cut.datum + path[:, 2:3] * x_axis + right * s_axis + path[:, 3:4] * y_axis
    templates = cut.templates()
    for end, fraction, kerfed in zip(("root", "tip"), cut.span_fractions, kerfed_ends):
        _, origin, turn = _plane(wing, fraction)
        normal = turn[:, 1]
        share = ((origin - tower_l) @ normal / ((tower_r - tower_l) @ normal))[:, None]
        hit = tower_l + share * (tower_r - tower_l) - origin
        assert onp.abs(hit @ normal).max() < 1e-12
        assert onp.abs(onp.stack([hit @ turn[:, 0], hit @ turn[:, 2]], axis=1) - kerfed).max() < 1e-9
        template = templates[end]
        points = template.origin + onp.asarray(template.outline.coordinates) @ template.axes
        assert onp.abs((points - origin) @ normal).max() < 1e-12
        assert onp.abs((points - origin) @ turn[:, [0, 2]] - kerfed).max() < 1e-12
    assert templates["root"].marks.keys() == templates["tip"].marks.keys() and len(templates["root"].marks) == 18
    for template in templates.values():
        outline = onp.asarray(template.outline.coordinates)
        for tick in template.marks.values():
            assert onp.min(onp.linalg.norm(outline - tick[0], axis=1)) == 0
            assert onp.linalg.norm(tick[1] - tick[0]) == pytest.approx(_TICK, rel=1e-12)


def test_kerf_offset_is_mitered_and_exact():
    """Each vertex is exactly kerf/2 from the lines of both its edges, outside; at a reflex corner that is its distance
    to the outline itself; at a convex corner it lies on the bisector, d / cos(half the turn) from the corner. A closed
    trailing edge (a point given twice) keeps the count."""
    d = KERF / 2
    uv = _plane(_wing(), 0.3)[0]
    l_shape = onp.array([[0, 0], [0.1, 0], [0.1, 0.03], [0.03, 0.03], [0.03, 0.1], [0, 0.1], [0, 0]])  # Closed twice
    for outline in (uv, l_shape):
        pairs = _kerf_offset(outline, d)
        assert pairs.shape == (len(outline), 2, 2) and onp.all(pairs[:, 0] == pairs[:, 1])  # No corner cut off
        kerfed = pairs[:, 0]
        for k, point in enumerate(outline):
            for a, b in ((outline[k - 1], point), (point, outline[(k + 1) % len(outline)])):
                if onp.all(a == b):
                    continue
                t = (b - a) / onp.linalg.norm(b - a)
                v = kerfed[k] - a
                assert t[1] * v[0] - t[0] * v[1] == pytest.approx(d, abs=1e-15)  # Right of the edge: outside
    kerfed = _kerf_offset(l_shape, d)[:, 0]
    assert onp.allclose(kerfed[3], [0.03 + d, 0.03 + d], atol=1e-15, rtol=0)  # Reflex: d from both edges, the outline
    assert onp.allclose(kerfed[1], [0.1 + d, -d], atol=1e-15, rtol=0)  # Convex: d * sqrt(2) from the corner
    assert onp.allclose(kerfed[0], kerfed[-1], atol=0, rtol=0)
    with pytest.raises(ValueError, match="turns back"):
        _kerf_offset(onp.array([[0, 0], [1, 0], [0.5, 0], [0.5, 1]]), d)


def test_sharp_trailing_edge_is_cut_off_square():
    """At E387's sharp, closed trailing edge, the mitered point would be 12 mm aft (chord 250 mm, kerf 0.8 mm): it is
    cut off square at `_MITER_LIMIT` half kerfs from the edge, each end of the cut on an edge's offset line. The wire
    stays at least half the kerf from the outline, and the block is the chord's length plus about a kerf."""
    d = KERF / 2
    uv = _plane(_sharp_wing(), 0.0)[0]
    pairs = _kerf_offset(uv, d)
    cut_off = onp.flatnonzero(onp.any(pairs[:, 0] != pairs[:, 1], axis=1))
    assert 0 in cut_off and onp.all(uv[cut_off] == uv[0])  # Only the trailing edge (given several times)
    corner, (q1, q2) = uv[0], pairs[0]
    bisector = (q1 + q2) / 2 - corner
    assert onp.linalg.norm(bisector) == pytest.approx(_MITER_LIMIT * d, rel=1e-12)
    assert abs((q2 - q1) @ bisector) < 1e-15  # Square to the bisector
    others = onp.flatnonzero(onp.any(uv != corner, axis=1))
    for q, a, b in ((q1, uv[others[-1]], corner), (q2, corner, uv[others[0]])):  # On the offset lines of the edges before and after
        t = (b - a) / onp.linalg.norm(b - a)
        assert t[1] * (q - a)[0] - t[0] * (q - a)[1] == pytest.approx(d, abs=1e-15)
    from aerosandbox.manufacturing.hot_wire import _distances_to_polyline

    kerfed = _kerf_ends(uv, uv, d)[0]
    dense = onp.concatenate([kerfed + f * (onp.roll(kerfed, -1, axis=0) - kerfed) for f in onp.linspace(0, 1, 5)])
    assert _distances_to_polyline(dense, uv).min() == pytest.approx(d, rel=1e-9)
    cut = _cut(_sharp_wing(), margins=0)
    assert cut.block()["length"] < 0.25 + 2 * KERF


def test_kerf_is_close_to_the_offset_of_the_ruled_surface():
    """Joining the kerfed ends differs from offsetting the ruled surface of a twisted, tapered, swept panel by a small
    term: measured along the surface's normal, at the middle of each edge, along the rulings."""
    wing = _wing()
    cut = _cut(wing)
    (root, tip), (root_k, tip_k) = ([end[key] for end in cut._ends] for key in ("section", "kerfed"))
    errors = []
    for t in onp.linspace(0, 1, 11):
        surface, wire = ((1 - t) * a + t * b for a, b in ((root, tip), (root_k, tip_k)))
        middle_s = (surface + onp.roll(surface, -1, axis=0)) / 2
        middle_w = (wire + onp.roll(wire, -1, axis=0)) / 2
        edge = onp.roll(surface, -1, axis=0) - surface
        keep = onp.linalg.norm(edge, axis=1) > 0
        normal = onp.cross(tip - root, edge)[keep]
        normal /= onp.linalg.norm(normal, axis=1, keepdims=True)
        offset = onp.abs(onp.sum((middle_w - middle_s)[keep] * normal, axis=1))
        errors.append(onp.abs(offset - KERF / 2))
    error = onp.max(errors)
    assert error < 3e-6  # 2.0 µm: mostly (kerf / 2)(1 - cos a), for rulings that lean by a


def test_csv_and_gcode_read_back_with_the_feed_limit(tmp_path):
    """Both files give the path's points to their 4 decimals of a mm, and in the G-code the faster tower of every
    move runs at `feed_max` (inverse-time feed)."""
    cut = _cut(_wing(), (1, 2), margins=(5e-3, 10e-3, 3e-3))
    path = cut.path() * 1e3
    text = cut.write_csv(tmp_path / "panel.csv").read_text()
    assert "Kerf 0.8 mm" in text and "Units mm" in text and "cross-sections 1 to 2" in text
    rows = onp.loadtxt(tmp_path / "panel.csv", delimiter=",", comments="#", skiprows=0, dtype=str)
    assert list(rows[0]) == ["XL", "YL", "XR", "YR"]
    assert onp.abs(rows[1:].astype(float) - path).max() <= 0.5e-4 + 1e-9

    gcode = cut.write_gcode(tmp_path / "panel.nc").read_text().splitlines()
    assert gcode[0].startswith("(AeroSandbox hot-wire cut") and "G93 (inverse time)" in gcode

    def numbers(start: str) -> onp.ndarray:  # X, Y, U, V (and F) of each line that starts so
        return onp.array([re.findall(r" [XYUVF](\S+)", line) for line in gcode if line.startswith(start)], dtype=float)

    rapids, moves = numbers("G0 "), numbers("G1 ")
    assert rapids.shape == (5, 4) and moves.shape[1] == 5
    # From the zero up above the block, aft behind it, down to the start; then up and forward again: never through it
    block = cut.block()
    top, aft = (block["height"] + _CLEARANCE) * 1e3, (block["length"] + _CLEARANCE) * 1e3
    assert onp.allclose(rapids[[0, 4]], [0, top, 0, top]) and onp.allclose(rapids[[1, 3]], [aft, top, aft, top])
    assert onp.all(rapids[2] == onp.round(path[0], 4)) and onp.allclose(path[[0, -1], 0], aft)
    points = onp.concatenate([rapids[2:3], moves[:, :4]])
    printed = onp.round(path, 4)
    printed = printed[onp.concatenate([[True], onp.any(onp.diff(printed, axis=0) != 0, axis=1)])]  # Moves of length 0
    assert len(points) == len(printed) and onp.abs(points - printed).max() == 0
    steps = onp.diff(points, axis=0)
    faster = onp.maximum(onp.linalg.norm(steps[:, :2], axis=1), onp.linalg.norm(steps[:, 2:], axis=1))
    assert onp.allclose(faster * moves[:, 4], 4e-3 * 60e3, rtol=1e-5, atol=0)  # mm/min on every move


@pytest.mark.parametrize("axis", [1, 2], ids=["left wing", "ventral fin"])
def test_a_panel_drawn_against_its_normals_is_the_mirror_image_of_its_twin(axis):
    """
    A left wing drawn toward -y, or a ventral fin drawn downward, runs against its sections' normals. Its root is at
    the left tower all the same, as the files say, in a right-handed frame: it lies upside down, and its path is that of
    its twin drawn the other way, mirrored in Y. The root used to be at the right tower, under the left tower's label.
    """
    foil = asb.Airfoil("naca2412")

    def panel(sign: float) -> mfg.HotWireCut:
        xsecs = []
        for x, s, t, chord, twist in [(0, 0, 0, 0.25, 3), (0.04, 0.5, 0.03, 0.18, 0.5)]:  # Chordwise, spanwise, out
            # (A fin drawn downward is its twin's mirror image only without twist and lean, whose sides follow its own)
            xyz = [x, sign * s, t] if axis == 1 else [x, 0, sign * s]
            twist = twist if axis == 1 else 0
            xsecs.append(asb.WingXSec(xyz, chord=chord, twist_deg=twist, airfoil=foil))
        return _cut(asb.Wing(name="Panel", xsecs=xsecs))

    twin, cut = panel(1), panel(-1)
    for c in (twin, cut):
        root, tip = (c._to_machine(end["origin"])[1] for end in c._ends)
        assert root < tip and onp.linalg.det(c.axes) == pytest.approx(1)
    assert cut.towers == pytest.approx(twin.towers) and cut.block() == pytest.approx(twin.block())
    path, mirrored = cut.path(), twin.path()
    assert path[:, [0, 2]] == pytest.approx(mirrored[:, [0, 2]], abs=1e-12)
    assert path[:, [1, 3]] == pytest.approx(cut.block()["height"] - mirrored[:, [1, 3]], abs=1e-12)
    for template in cut.templates().values():  # Also in the machine's axes, (X, Y) where the end is square
        assert template.axes @ cut.axes[[0, 2]].T == pytest.approx(onp.eye(2), abs=0.1)
    # The files say so, and which side faces up: the lower one of a left wing, the right one (+y) of a ventral fin
    upside_down = [line for line in cut._header() if "lies upside down" in line]
    assert len(upside_down) == 1 and ("-z side" if axis == 1 else "+y side") in upside_down[0]
    assert not any("upside down" in line for line in twin._header())


def test_block_of_a_swept_tapered_twisted_panel():
    """A panel without dihedral, twisted +3° to -3° (so the block is square to the geometry axes): the block holds both
    kerfed sections (shapely's mitered buffer, built from the airfoil by hand), plus the margins on each side."""
    import shapely
    foil = asb.Airfoil("naca2412")
    ends = [([0, 0, 0], 0.25, 3), ([0.08, 0.7, 0], 0.12, -3)]
    wing = asb.Wing(name="Wing", xsecs=[asb.WingXSec(xyz, chord=c, twist_deg=t, airfoil=foil) for xyz, c, t in ends])
    margins = onp.array([5e-3, 10e-3, 3e-3])
    block = _cut(wing, margins=margins).block()
    bounds = []
    for xyz, chord, twist in ends:
        a = onp.radians(twist)
        x, z = (onp.asarray(foil.coordinates) * chord).T
        section = onp.stack([xyz[0] + x * onp.cos(a) + z * onp.sin(a), xyz[2] - x * onp.sin(a) + z * onp.cos(a)], 1)
        bounds.append(shapely.Polygon(section).buffer(KERF / 2, join_style="mitre", mitre_limit=1e3).bounds)
    low, high = onp.min(onp.array(bounds)[:, :2], axis=0), onp.max(onp.array(bounds)[:, 2:], axis=0)
    expected = [high[0] - low[0] + 2 * margins[0], 0.7 + 2 * margins[1], high[1] - low[1] + 2 * margins[2]]
    assert [block["length"], block["span"], block["height"]] == pytest.approx(expected, abs=1e-10)


def test_ruled_error_of_a_smooth_wing():
    """A straight panel is ruled (no note); a smooth loft is not: the cut gives how far, in m and in its notes."""
    straight = _cut(_wing())
    assert straight.ruled_error < 1e-12 and straight.notes == []
    smooth = _cut(_wing(loft="smooth"), (1, 2))
    # The smooth loft's leading edge leaves the straight line between the ends by about its sagitta
    _, middle, _ = _plane(smooth.wing, sum(smooth.span_fractions) / 2)
    (_, root, _), (_, tip, _) = (_plane(smooth.wing, f) for f in smooth.span_fractions)
    share = (middle - root) @ (tip - root) / ((tip - root) @ (tip - root))
    sagitta = onp.linalg.norm(middle - root - share * (tip - root))
    assert _TOLERANCE < smooth.ruled_error and 0.5 * sagitta < smooth.ruled_error < 2 * sagitta
    assert len(smooth.notes) == 1 and f"{smooth.ruled_error * 1e3:.3g} mm" in smooth.notes[0]
    # Across a kink of the dihedral, a panel of two sections is not ruled either
    assert _cut(_wing(), (0, 2)).ruled_error > 1e-3


def test_numbers_only():
    """An unknown of an `Opti` and a tensor each get the one error of `numbers_only()`."""
    opti = asb.Opti()
    wing = _wing()
    wing.xsecs[1].chord = opti.variable(init_guess=0.18)
    with pytest.raises(TypeError, match=r"`mfg.HotWireCut` needs numbers.*sol\(airplane\)"):
        _cut(wing)
    torch = pytest.importorskip("torch")
    wing = _wing()
    wing.xsecs[1].twist_deg = torch.tensor(0.5)
    with pytest.raises(TypeError, match="arrays of torch"):
        _cut(wing)
    with pytest.raises(ValueError, match="tower span"):
        mfg.HotWireCut(_wing(), panel=(0, 2), machine=mfg.HotWireMachine(0.5, 4e-3))
