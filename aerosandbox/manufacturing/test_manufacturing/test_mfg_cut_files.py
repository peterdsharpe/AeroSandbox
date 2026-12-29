"""Cut files: flat parts nested on sheets with their grain (`mfg.nest()`), written as SVG and DXF and read back."""

import re
import xml.etree.ElementTree as ElementTree

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.manufacturing as mfg
from aerosandbox.manufacturing.outputs.cad import _names

shapely = pytest.importorskip("shapely")
ezdxf = pytest.importorskip("ezdxf")

BALSA = mfg.STOCKS["balsa sheet 1/16 in, medium"]
THIN = mfg.STOCKS["balsa sheet 1/32 in, medium"]
GAP = 0.5e-3
SVG = "{http://www.w3.org/2000/svg}"
LWPolyline = pytest.importorskip("ezdxf.entities").LWPolyline


def _circle(center, radius, n=16):
    theta = onp.linspace(0, 2 * onp.pi, n, endpoint=False)
    return onp.asarray(center) + radius * onp.column_stack([onp.cos(theta), onp.sin(theta)])


def _panel(stock=BALSA) -> asb.FormedSheet:
    """A conical panel (developable): an arc of 120 degrees at the root, a smaller one at the tip, 0.3 m apart."""
    theta = onp.radians(onp.linspace(-60, 60, 13))
    arc = lambda radius, y: onp.column_stack([radius * onp.cos(theta), onp.full_like(theta, y), radius * onp.sin(theta)])
    assert stock.thickness is not None
    return asb.FormedSheet([arc(0.03, 0.0), arc(0.02, 0.3)], stock.thickness)


def _airplane(stock=BALSA) -> asb.Airplane:
    """A symmetric wing with tapered ribs (a hole and a mark each), a gusset whose grain runs at 30 degrees, and a panel."""
    foil = onp.asarray(asb.Airfoil("naca2412").coordinates)
    assert stock.thickness is not None
    parts = []
    for i, (y, chord) in enumerate(zip(onp.linspace(0, 0.5, 6), onp.linspace(0.15, 0.1, 6))):
        rib = asb.Extrusion(
            foil * chord, stock.thickness, holes=[_circle([0.3 * chord, 0.02 * chord], 0.02 * chord)],
            marks=[[[0.25 * chord, -0.02 * chord], [0.25 * chord, 0.06 * chord]]],
        )  # fmt: skip
        parts.append(asb.Volume(name=f"rib_{i}", group="rib", stock=stock, shape=rib,
                                frame=asb.Frame(xyz=[0, y, 0], axis="x", angle_deg=90)))  # fmt: skip
    gusset = asb.Extrusion([[0, 0], [0.04, 0], [0, 0.03]], stock.thickness, grain=(onp.cos(onp.pi / 6), onp.sin(onp.pi / 6)))
    parts.append(asb.Volume(name="gusset", stock=stock, shape=gusset, frame=asb.Frame(xyz=[0.05, 0.02, 0])))
    parts.append(asb.Volume(name="panel", group="skin", stock=stock, shape=_panel(stock)))
    wing = asb.Wing(name="Wing", symmetric=True, parts=parts, xsecs=[
        asb.WingXSec(xyz_le=[0, y, 0], chord=c, airfoil=asb.Airfoil("naca2412")) for y, c in [(0, 0.15), (0.5, 0.1)]
    ])  # fmt: skip
    return asb.Airplane(name="Glider", parts=[wing])


def _cut_shapes(sheets):
    """Each nested part's shape as it is cut, by name: a shapely polygon [m] of its own outline and holes."""
    return {p.name: shapely.Polygon(p.shape.outline, p.shape.holes) for s in sheets for p in s.parts}


def _read_svg(path):
    """The cut paths of an SVG file by their titles, each a list of rings (n, 2) [mm], y up; and the root."""
    root = ElementTree.parse(path).getroot()
    cut = next(g for g in root.iter(f"{SVG}g") if g.get("id") == "cut")
    rings = {}
    for element in cut.iter(f"{SVG}path"):
        title = element.find(f"{SVG}title")
        assert title is not None and title.text is not None
        d = element.get("d", "")
        rings[title.text] = [
            onp.array(re.findall(r"-?\d+(?:\.\d+)?", piece), dtype=float).reshape(-1, 2) * [1, -1]
            for piece in d.split("M")[1:]
        ]
    return rings, root


def _read_dxf(path, sheets):
    """The CUT polylines of a DXF file, grouped by part (its outline, then its holes, in order), by name."""
    from ezdxf import units

    document = ezdxf.readfile(path)
    assert document.units == units.MM
    polylines = iter(document.modelspace().query('LWPOLYLINE[layer=="CUT"]'))
    rings = {}
    for sheet in sheets:
        for part in sheet.parts:
            rings[part.name] = []
            for _ in range(1 + len(part.holes)):
                polyline = next(polylines)
                assert isinstance(polyline, LWPolyline)
                rings[part.name].append(onp.array(polyline.get_points("xy")))
    assert next(polylines, None) is None
    return rings, document


def test_cut_files_read_back_with_each_part_as_cut(tmp_path):
    """Both files keep each part's area and perimeter to 1e-9, and its outline as nested on its sheet (so its grain)."""
    sheets = mfg.nest(_airplane().volumes, BALSA, gap=GAP)
    svg, _ = _read_svg(mfg.write_svg(sheets, tmp_path / "balsa.svg"))
    dxf, _ = _read_dxf(mfg.write_dxf(sheets, tmp_path / "balsa.dxf"), sheets)
    shapes = _cut_shapes(sheets)
    nested = {p.name: p for s in sheets for p in s.parts}
    assert set(svg) == set(dxf) == set(shapes) == set(nested)
    for read in (svg, dxf):
        for name, rings in read.items():
            polygon = shapely.Polygon(rings[0] / 1e3, [ring / 1e3 for ring in rings[1:]])
            assert polygon.is_valid
            assert polygon.area == pytest.approx(shapes[name].area, rel=1e-9, abs=0)
            assert polygon.length == pytest.approx(shapes[name].length, rel=1e-9, abs=0)
            # As nested, up to where the sheet sits in the file
            part = nested[name]
            for ring, expected in zip(rings, [part.outline, *part.holes]):
                ring, expected = ring / 1e3, onp.asarray(expected)
                assert onp.allclose(ring - ring.min(axis=0), expected - expected.min(axis=0), rtol=0, atol=2e-12)


def test_nest_keeps_the_gap_on_the_sheet():
    volumes = _airplane().volumes
    sheets = mfg.nest(volumes, BALSA, gap=GAP)
    length, width = 36 * 0.0254, 3 * 0.0254  # As sold
    names = [p.name for s in sheets for p in s.parts]
    assert len(names) == len(set(names)) == len(volumes) == 2 * (6 + 1 + 1)  # Each part and its mirror twin
    for sheet in sheets:
        assert sheet.size == (length, width)
        polygons = [part._polygon() for part in sheet.parts]
        assert all(p.is_valid for p in polygons)
        for part, polygon in zip(sheet.parts, polygons):
            x0, y0, x1, y1 = polygon.bounds
            assert min(x0, y0, length - x1, width - y1) >= GAP - 1e-12, part.name  # The margin: by default the gap
        for i in range(len(polygons)):
            for j in range(i):
                assert polygons[i].distance(polygons[j]) >= GAP - 1e-12, (sheet.parts[i].name, sheet.parts[j].name)
        assert sheet.fraction_used() == pytest.approx(sum(p.area for p in polygons) / (length * width), rel=1e-12)
    assert len(sheets) < len(names) / 2  # Several parts share a sheet
    # A mirror twin is cut as the mirror image of its half's part
    for part in (p for s in sheets for p in s.parts):
        assert part.mirrored == part.name.endswith("(mirror)")
        assert part._polygon().area == pytest.approx(part.shape.area(), rel=1e-12)


def test_nest_keeps_each_grain_along_the_sheets():
    across = mfg.Stock("balsa, grain across", "sheet", 160, thickness=BALSA.thickness, sold_as=(0.4, 0.4), grain="width")
    for stock, direction_deg in [(BALSA, 0.0), (across, 90.0)]:
        volumes = _airplane(stock).volumes
        parts = {p.name: p for s in mfg.nest(volumes, stock, gap=GAP) for p in s.parts}
        assert len(parts) == len(volumes)
        for part in parts.values():
            angle = onp.arctan2(part.grain[1], part.grain[0]) - onp.radians(direction_deg)
            assert abs(onp.angle(onp.exp(2j * angle))) / 2 < 1e-9, part.name  # Along the sheet's, either way
            assert onp.linalg.norm(part.grain) == pytest.approx(onp.linalg.norm(part.shape.grain), rel=1e-12)
        # The gusset, its grain at 30 degrees in its own axes, turned by the sheet's less 30 degrees (or 180 more); its
        # mirror twin mirrored first, its grain at -30 degrees, then turned by the sheet's plus 30
        for name, turn_deg, determinant in [("gusset", direction_deg - 30, 1), ("gusset (mirror)", direction_deg + 30, -1)]:
            transform = parts[name].transform[:2, :2]
            assert parts[name].mirrored == (determinant < 0)
            assert onp.linalg.det(transform) == pytest.approx(determinant, abs=1e-15)
            angle = onp.arctan2(transform[1, 0], transform[0, 0]) - onp.radians(turn_deg)
            assert abs(onp.angle(onp.exp(2j * angle))) / 2 < 1e-9


def test_nest_lays_the_spars_at_a_hinge_along_the_sheets():
    """An aileron's spars at its hinge (`ControlSurfaceSplit(spar=)`) are cut from the sheets, their grain (along the
    span) and their length along the sheet's; 1.2 m long, each comes in two pieces that fit a 36 in sheet."""
    surfaces = [asb.ControlSurface("Aileron", symmetric=False, hinge_point=0.75)]
    wing = asb.Wing(name="Wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, y, 0], chord=0.2, airfoil=asb.Airfoil("naca2412"), control_surfaces=surfaces) for y in (0, 1.2)
    ], parts=[mfg.WingStructure(items=[mfg.Ribs([0, 0.5, 1], BALSA), mfg.ControlSurfaceSplit("Aileron", spar=BALSA)])])  # fmt: skip
    spars = [p for s in mfg.nest(asb.Airplane(parts=[wing]).volumes, BALSA, gap=GAP) for p in s.parts if " spar " in p.name]
    assert len(spars) == 8  # Both spars, both halves, two pieces each
    for part in spars:
        angle = onp.arctan2(part.grain[1], part.grain[0])
        assert abs(onp.angle(onp.exp(2j * angle))) / 2 < 1e-9, part.name
        on_sheet = part.shape.outline @ part.transform[:2, :2].T
        assert onp.ptp(on_sheet[:, 0]) == pytest.approx(0.6, rel=1e-9), part.name


def test_formed_sheet_unrolls_to_its_lengths(tmp_path):
    """On the sheet and in the DXF: the flat pattern's edges, the rulings among them, are those of the formed panel."""
    panel = _panel()
    volume = asb.Volume(name="panel", stock=BALSA, shape=panel)
    sheets = mfg.nest([volume], BALSA)
    dxf, _ = _read_dxf(mfg.write_dxf(sheets, tmp_path / "panel.dxf"), sheets)
    sections = panel.sections
    rulings = onp.linalg.norm(sections[1] - sections[0], axis=-1)[[0, -1]]
    edges_3d = onp.concatenate([onp.linalg.norm(onp.diff(s, axis=0), axis=-1) for s in sections] + [rulings])
    for ring in [sheets[0].parts[0].outline, dxf["panel"][0] / 1e3]:
        edges = onp.linalg.norm(onp.roll(ring, -1, axis=0) - ring, axis=-1)
        assert onp.allclose(onp.sort(edges), onp.sort(edges_3d), rtol=1e-9, atol=0)
        for ruling in rulings:  # Its two rulings, each as long as in 3D
            assert onp.min(onp.abs(edges - ruling)) / ruling < 1e-9
    assert panel.area() == pytest.approx(panel.surface_area(), rel=1e-12)


def test_cut_files_carry_a_50_mm_square_on_each_sheet(tmp_path):
    short = mfg.Stock("balsa sheet 12 x 3 in", "sheet", 160, thickness=BALSA.thickness, sold_as=(0.3048, 0.0762), grain="length")
    sheets = mfg.nest(_airplane(short).volumes, short, gap=GAP)
    assert len(sheets) >= 2
    _, root = _read_svg(mfg.write_svg(sheets, tmp_path / "cut" / "balsa.svg"))  # Into a new folder
    # One unit of the viewBox is one mm
    width, height = (float(root.get(key, "").removesuffix("mm")) for key in ("width", "height"))
    assert [float(v) for v in root.get("viewBox", "").split()[2:]] == [width, height]
    squares = [e for e in root.iter(f"{SVG}path") if (e.get("id") or "").startswith("calibration")]
    texts = [e.text for e in root.iter(f"{SVG}text")]
    _, document = _read_dxf(mfg.write_dxf(sheets, tmp_path / "dxf" / "balsa.dxf"), sheets)
    space = document.modelspace()
    lines = [onp.array(e.get_points("xy")) for e in space.query('LWPOLYLINE[layer=="TEXT"]') if isinstance(e, LWPolyline)]
    dxf_squares = [p for p in lines if len(p) == 4 and onp.allclose(onp.ptp(p, axis=0), 50.0, rtol=0, atol=1e-12)]
    dxf_texts = [e.dxf.text for e in space.query("TEXT")]
    svg_squares = [
        onp.array(re.findall(r"-?\d+(?:\.\d+)?", e.get("d", "")), dtype=float).reshape(-1, 2) for e in squares
    ]
    assert len(svg_squares) == len(dxf_squares) == len(sheets)
    assert all(a[:, 1].min() < b[:, 1].min() for a, b in zip(svg_squares, svg_squares[1:]))  # The first sheet at the top
    assert all(a[:, 1].min() > b[:, 1].min() for a, b in zip(dxf_squares, dxf_squares[1:]))  # (y up)
    for square in svg_squares + dxf_squares:
        sides = onp.linalg.norm(onp.roll(square, -1, axis=0) - square, axis=-1)
        assert onp.allclose(sides, 50.0, rtol=0, atol=2e-9)  # The SVG to 1e-9 mm
    assert texts.count("50 x 50 mm") == dxf_texts.count("50 x 50 mm") == len(sheets)
    for sheet in sheets:  # Each part's name on it
        for part in sheet.parts:
            assert part.name in texts and part.name in dxf_texts
    with pytest.raises(ValueError, match="at least one sheet"):
        mfg.write_svg([], tmp_path / "empty.svg")


def test_nest_fills_the_room_left_on_a_sheet_before_a_new_one():
    """A square goes into the notch of a U that fills its sheet (inside the margins), not on a sheet of its own."""
    card = mfg.Stock("card", "sheet", 700, thickness=1e-3, sold_as=(0.1, 0.05), grain="length")
    u = [[0, 0], [0.099, 0], [0.099, 0.049], [0.065, 0.049], [0.065, 0.019], [0.035, 0.019], [0.035, 0.049], [0, 0.049]]
    square = [[0, 0], [0.02, 0], [0.02, 0.02], [0, 0.02]]
    volumes = [
        asb.Volume(name=name, stock=card, shape=asb.Extrusion(outline, 1e-3))
        for name, outline in [("u", u), ("square", square), ("square 2", square)]
    ]
    sheets = mfg.nest(volumes, card, gap=GAP)
    assert [[p.name for p in s.parts] for s in sheets] == [["u", "square"], ["square 2"]]
    u_part, in_notch = sheets[0].parts
    assert in_notch._polygon().distance(u_part._polygon()) >= GAP - 1e-12
    assert onp.min(in_notch.outline[:, 1]) == pytest.approx(0.0195 + GAP, abs=1e-8)  # Down to the notch's floor
    # The same parts give the same sheets
    again = mfg.nest(volumes, card, gap=GAP)
    assert all(onp.array_equal(p.transform, q.transform) for s, t in zip(sheets, again) for p, q in zip(s.parts, t.parts))


def test_nest_turns_a_part_by_90_degrees_only_without_grain():
    card = mfg.Stock("card", "sheet", 700, thickness=1e-3, sold_as=(0.1, 0.3))
    strip = asb.Volume(name="strip", stock=card, shape=asb.Extrusion([[0, 0], [0.25, 0], [0.25, 0.02], [0, 0.02]], 1e-3))
    (sheet,) = mfg.nest([strip], card)
    assert onp.allclose(onp.abs(sheet.parts[0].grain), [0, 1], atol=1e-15)  # Turned
    grained = mfg.Stock("card", "sheet", 700, thickness=1e-3, sold_as=(0.1, 0.3), grain="length")
    strip.stock = grained
    with pytest.raises(ValueError, match=r"'strip' is 250\.0 x 20\.0 mm.*100\.0 x 300\.0 mm"):
        mfg.nest([strip], grained)
    with pytest.raises(ValueError, match="sold in sheets"):
        mfg.nest([strip], mfg.STOCKS["EPS foam 20 kg/m^3"])  # In blocks
    assert mfg.nest([strip], BALSA) == [] == mfg.nest([strip], mfg.STOCKS["carbon rod 1 mm"])  # No parts of that stock


def test_nest_strips_end_to_end_on_lengths_as_sold():
    """Pieces of a strip sold in 1 m lengths go end to end, a gap apart, the longest first, each on the first length
    where it fits; a cut end takes its reach more; a piece longer than a length raises."""
    carbon = mfg.STOCKS["carbon strip 0.3 x 3 mm"]

    def piece(name, length, end_normal=None):
        strip = asb.Sweep((3e-3, 0.3e-3), [[0, 0, 0], [0, length, 0]], end_normal=end_normal)
        return asb.Volume(name=name, stock=carbon, shape=strip)

    cut = [1.0, 1.0, 0.0]  # 45 degrees across the strip's width: 1.5 mm more
    volumes = [piece("a", 0.3), piece("b", 0.6), piece("c", 0.5, end_normal=cut), piece("d", 0.3), piece("rib", 0.1)]
    volumes[-1].stock = BALSA
    lengths = mfg.nest(volumes, carbon, gap=GAP)
    assert len(lengths) == 2  # The number to buy
    assert [[p.name for p in s.parts] for s in lengths] == [["b", "a"], ["c", "d"]]
    for sheet in lengths:
        assert sheet.size == (1.0, 3e-3)
        ends = [(p.outline[:, 0].min(), p.outline[:, 0].max()) for p in sheet.parts]
        assert ends[0][0] == 0 and ends[-1][1] <= 1.0
        assert all(b[0] - a[1] == pytest.approx(GAP, abs=1e-15) for a, b in zip(ends[:-1], ends[1:]))
        assert all(onp.ptp(p.outline[:, 1]) == pytest.approx(3e-3) for p in sheet.parts)
    assert onp.ptp(lengths[1].parts[0].outline[:, 0]) == pytest.approx(0.5 + 1.5e-3, rel=1e-12)
    with pytest.raises(ValueError, match=r"'long' takes 1200\.0 mm of 'carbon strip 0\.3 x 3 mm', .* 1000\.0 mm"):
        mfg.nest([piece("long", 1.2)], carbon)


def test_nest_needs_numbers():
    opti = asb.Opti()
    volume = asb.Volume(name="box", stock=BALSA, shape=asb.Box([opti.variable(init_guess=0.1), 0.1, 0.1]))
    with pytest.raises(TypeError, match="sol\\(airplane\\)"):
        mfg.nest([volume], BALSA)


def test_nest_a_glider_wing_structure(tmp_path):
    """The flat parts of a small glider's structure (ribs cut by the web, a D-box, a film) nest and write."""
    film = mfg.STOCKS["covering film 30 g/m^2 (light)"]
    structure = mfg.WingStructure(items=[
        mfg.Ribs(stations=onp.linspace(0, 1, 9), stock=BALSA, lightening_holes=[0.6]),
        mfg.SparCap(x_over_c=0.3, layers=[mfg.Layer(mfg.STOCKS["carbon strip 0.3 x 3 mm"])]),
        mfg.ShearWeb(THIN),  # Its grain across the span: a piece per rib bay fits a 3 in sheet
        mfg.Skin(THIN, chord=(0, 0.25)), mfg.Film(film),
        mfg.TrailingEdge(mfg.STOCKS["balsa strip 3 x 3 mm, medium"]),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.12, airfoil=asb.Airfoil("naca2412")),
        asb.WingXSec(xyz_le=[0.02, 0.45, 0.02], chord=0.09, airfoil=asb.Airfoil("naca2412")),
    ])  # fmt: skip
    volumes = asb.Airplane(parts=[wing]).volumes
    for stock in (BALSA, THIN, film):
        sheets = mfg.nest(volumes, stock, gap=GAP)
        parts = [p for s in sheets for p in s.parts]
        flat = [v for v in volumes if v.stock == stock and isinstance(v.shape, (asb.Extrusion, asb.FormedSheet))]
        assert len(parts) == len(flat) > 0
        svg, _ = _read_svg(mfg.write_svg(sheets, tmp_path / "cut.svg"))
        dxf, _ = _read_dxf(mfg.write_dxf(sheets, tmp_path / "cut.dxf"), sheets)
        shapes = _cut_shapes(sheets)
        for read in (svg, dxf):
            for name, rings in read.items():
                polygon = shapely.Polygon(rings[0] / 1e3, [ring / 1e3 for ring in rings[1:]])
                assert polygon.area == pytest.approx(shapes[name].area, rel=1e-9, abs=0)
                assert polygon.length == pytest.approx(shapes[name].length, rel=1e-9, abs=0)
        for sheet in sheets:
            polygons = [part._polygon() for part in sheet.parts]
            assert min((a.distance(b) for i, a in enumerate(polygons) for b in polygons[:i]), default=GAP) >= GAP - 1e-12
    # A skin's unrolled rulings, each piece between two stations, are as long as on the wing
    index = next(i for i, v in enumerate(volumes) if v.group == "skin")
    skin, name = volumes[index].shape, _names(volumes)[index]
    outline = next(p for s in mfg.nest(volumes, THIN, gap=GAP) for p in s.parts if p.name == name).outline
    edges = onp.linalg.norm(onp.roll(outline, -1, axis=0) - outline, axis=-1)
    for ruling in onp.linalg.norm(onp.diff(skin.sections[:, [0, -1]], axis=0), axis=-1).ravel():
        assert onp.min(onp.abs(edges - ruling)) / ruling < 1e-9
