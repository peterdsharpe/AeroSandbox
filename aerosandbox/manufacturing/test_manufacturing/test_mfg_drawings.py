import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as onp  # noqa: E402
import pytest  # noqa: E402

import aerosandbox as asb  # noqa: E402
import aerosandbox.manufacturing as mfg  # noqa: E402
from aerosandbox.manufacturing.outputs.cad import _names  # noqa: E402


def _v_tail_airplane() -> asb.Airplane:
    """A symmetric wing with dihedral and twist, and a V-tail."""
    foil = asb.Airfoil("naca2412")
    wing = asb.Wing(name="Wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.25, twist_deg=3, airfoil=foil),
        asb.WingXSec(xyz_le=[0.02, 0.5, 0.035], chord=0.2, twist_deg=1, airfoil=foil),
        asb.WingXSec(xyz_le=[0.06, 1.1, 0.12], chord=0.1, twist_deg=-1.5, airfoil=foil),
    ])
    tail = asb.Wing(name="V-tail", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0.9, 0, 0.02], chord=0.14, twist_deg=-1, airfoil=asb.Airfoil("naca0010")),
        asb.WingXSec(xyz_le=[1.0, 0.2, 0.19], chord=0.08, twist_deg=-1, airfoil=asb.Airfoil("naca0010")),
    ])
    fuselage = asb.Fuselage(name="Pod", xsecs=[
        asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r) for x, r in [(-0.3, 0), (-0.2, 0.05), (0.3, 0.04), (1.0, 0.01)]
    ])
    return asb.Airplane(name="V-tail glider", wings=[wing, tail], fuselages=[fuselage])


def _engine_out_airplane() -> asb.Airplane:
    """The airplane of docs/examples/engine-out-glide.qmd: a wing in three sections, a stabilizer and a fin."""
    s, c = asb.Airfoil("naca0012"), asb.Airfoil("naca2412")
    return asb.Airplane(name="Engine-out", wings=[
        asb.Wing(name="Wing", symmetric=True, xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.63, airfoil=c),
            asb.WingXSec(xyz_le=[0, 2.13, 0.04], chord=1.63, airfoil=c),
            asb.WingXSec(xyz_le=[0.11, 5.08, 0.09], chord=1.13, airfoil=s)]),
        asb.Wing(name="Stabilizer", symmetric=True, xsecs=[
            asb.WingXSec(xyz_le=[4.04, 0, -0.61], chord=1.12, twist_deg=-2, airfoil=s),
            asb.WingXSec(xyz_le=[4.34, 1.52, -0.61], chord=0.72, twist_deg=-2, airfoil=s)]),
        asb.Wing(name="Fin", xsecs=[
            asb.WingXSec(xyz_le=[4.04, 0, -0.30], chord=1.12, airfoil=s),
            asb.WingXSec(xyz_le=[4.24, 0, 0.91], chord=0.81, airfoil=s)]),
    ])


def test_one_to_one_is_exact(tmp_path):
    """A 100 mm square at 1:1 is 100 mm on the paper, in the figure's transform and in the PDF's page size."""
    sheet = mfg.Sheet("letter", scale="1:1")
    view = mfg.View("top", (1, 0, 0), (0, 1, 0), scale=1, origin=(50.0, 50.0))
    square = view(onp.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]]))
    sheet.line(onp.concatenate([square, square[:1]]))
    pixels = sheet.ax.transData.transform(square)
    mm = pixels / sheet.fig.dpi * 25.4
    assert onp.allclose(onp.diff(mm[:3], axis=0), [[100, 0], [0, 100]], atol=1e-6, rtol=0)
    path = sheet.save(tmp_path / "square.pdf")
    box = re.search(rb"/MediaBox \[ *0 0 ([\d.]+) ([\d.]+) *\]", path.read_bytes())
    assert box is not None
    assert onp.allclose([float(box[1]), float(box[2])], [11 * 72, 8.5 * 72], atol=1e-9)  # Letter, landscape [pt]
    sheet.close()


def test_papers_are_the_paper_sizes():
    """The type of `paper` lists the keys of `PAPER_SIZES`."""
    import typing

    from aerosandbox.manufacturing.outputs.drawings import _Paper

    assert typing.get_args(_Paper) == tuple(mfg.PAPER_SIZES)


_DIGITS = {"mm": 1, "m": 3}  # Of lengths, as written in each unit


@pytest.mark.parametrize("units", ["mm", "auto"])  # Both airplanes are over 2 m: "auto" is m
@pytest.mark.parametrize("make", [_v_tail_airplane, _engine_out_airplane])
def test_dimensions_equal_the_geometry(make, units):
    airplane = make()
    view = mfg.ThreeView(airplane, style=mfg.DrawingStyle(units="mm") if units == "mm" else mfg.DrawingStyle())
    sheet = view.draw()
    texts = " | ".join(t.get_text() for t in sheet.ax.texts)
    sheet.close()
    found = {d.name: d for d in view.dimensions}
    assert len(found) == len(view.dimensions), "Each dimension once"
    unit = "mm" if units == "mm" else "m"
    assert {d.unit for d in view.dimensions} <= {unit, "deg"}
    for d in view.dimensions:  # As written on the sheet
        assert f"{d.value:.{_DIGITS.get(d.unit, 2)}f}" in texts, d
    k, tolerance = (1000, 0.05) if unit == "mm" else (1, 0.0005)  # Per m, half the last digit
    for wing in airplane.wings:
        name = wing.name
        le = onp.array([x.xyz_le for x in wing.xsecs])
        assert found[f"{name}: root chord"].value == pytest.approx(wing.xsecs[0].chord * k, abs=tolerance)
        assert found[f"{name}: tip chord"].value == pytest.approx(wing.xsecs[-1].chord * k, abs=tolerance)
        assert found[f"{name}: MAC"].value == pytest.approx(wing.mean_aerodynamic_chord() * k, abs=tolerance)
        assert found[f"{name}: MAC leading edge x"].value == pytest.approx(
            wing.aerodynamic_center(chord_fraction=0)[0] * k, abs=tolerance)
        for i, xsec in enumerate(wing.xsecs):
            assert found[f"{name}: incidence {i}"].value == pytest.approx(xsec.twist_deg, abs=0.005)
        if name == "Fin":
            assert found["Fin: root chord"].view == "side"
            assert found["Fin: span"].view == "side"
            assert found["Fin: span"].value == pytest.approx((le[-1, 2] - le[0, 2]) * k, abs=tolerance)
            assert "Fin: dihedral 0" not in found
            continue
        assert found[f"{name}: span"].value == pytest.approx(2 * onp.abs(le[:, 1]).max() * k, abs=tolerance)
        if all(x.twist_deg == 0 for x in wing.xsecs):  # Else the quarter-chord points' y differ from the edges'
            assert found[f"{name}: span"].value == pytest.approx(
                wing.span(type="y", include_centerline_distance=True) * k, abs=tolerance)
        assert found[f"{name}: span"].view == "top"
        for i in range(len(le) - 1):
            d = onp.degrees(onp.arctan2(le[i + 1, 2] - le[i, 2], le[i + 1, 1] - le[i, 1]))
            assert found[f"{name}: dihedral {i}"].value == pytest.approx(d, abs=0.005)
    if make is _v_tail_airplane:
        assert found["V-tail: dihedral 0"].value == pytest.approx(onp.degrees(onp.arctan2(0.17, 0.2)), abs=0.005)
        assert found["Wing: dihedral 1"].unit == "deg"
        assert found["V-tail: span"].view == "top"


def test_steep_v_tail_has_span_and_dihedral():
    """A symmetric tail at 50 degrees is no fin: its span is in the top view, its dihedral in the front view."""
    airplane = _v_tail_airplane()
    tail = airplane.wings[1]
    airplane.wings = [airplane.wings[0], asb.Wing(name="V-tail", symmetric=True, xsecs=[
        tail.xsecs[0], asb.WingXSec(xyz_le=[1.0, 0.15, 0.02 + 0.15 * onp.tan(onp.radians(50))], chord=0.08,
                                    airfoil=tail.xsecs[0].airfoil)])]
    view = mfg.ThreeView(airplane, style=mfg.DrawingStyle(units="mm"))
    view.draw().close()
    found = {d.name: d for d in view.dimensions}
    assert found["V-tail: span"].value == pytest.approx(300.0) and found["V-tail: span"].view == "top"
    assert found["V-tail: dihedral 0"].value == pytest.approx(50.0, abs=0.005)
    assert found["V-tail: dihedral 0"].view == "front"


def test_cg_and_static_margin():
    airplane = _v_tail_airplane()
    mass = asb.MassProperties(mass=1.0, x_cg=0.05, y_cg=0, z_cg=0.01)
    view = mfg.ThreeView(airplane, mass_props=mass, op_point=asb.OperatingPoint(velocity=12),
                         style=mfg.DrawingStyle(units="mm"))
    sheet = view.draw()
    texts = " | ".join(t.get_text() for t in sheet.ax.texts)
    sheet.close()
    found = {d.name: d for d in view.dimensions}
    assert found["CG x"].value == 50.0
    x_np = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=12), xyz_ref=[0.05, 0, 0.01]) \
        .run_with_stability_derivatives(alpha=True, beta=False, p=False, q=False, r=False)["x_np"]
    margin = (x_np - 0.05) / airplane.wings[0].mean_aerodynamic_chord() * 100
    assert found["static margin"].value == pytest.approx(margin, abs=0.005)
    assert found["static margin"].unit == "% MAC"
    low, high = (asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=12, alpha_deg=step), xyz_ref=[0.05, 0, 0.01]).run()
                 for step in (-2, 2))  # Over +-2 degrees: the one to hold in an optimization
    secant = -(high["Cm"] - low["Cm"]) / (high["CL"] - low["CL"]) * airplane.c_ref / airplane.wings[0].mean_aerodynamic_chord()
    assert found["static margin over ±2°"].value == pytest.approx(secant * 100, abs=0.005)
    assert "static margin 42.18% MAC" in texts and "over ±2°" not in texts  # 37.95%: 4 points off, on one side


def test_third_angle_placement():
    """Third angle (ASME Y14.3): the top view above the front view, the right-side view right of it, aligned."""
    view = mfg.ThreeView(_v_tail_airplane())
    view.draw().close()
    front, top, side = view.views["front"], view.views["top"], view.views["side"]
    point = onp.array([0.3, 0.4, 0.05])
    assert top(point)[0] == pytest.approx(front(point)[0])  # Top and front share the sheet's x
    assert side(point)[1] == pytest.approx(front(point)[1])  # Side and front share the sheet's y
    assert top([-0.3, 0, 0])[1] > front([0, 0, 0.2])[1] + 10  # Top (its nose) above front (its fin tips)
    assert side([-0.3, 0, 0])[0] > front([0, -1.1, 0])[0] + 10  # Side (its nose) right of front (its left tip)
    assert front([0, 1, 0])[0] < front([0, 0, 0])[0]  # Seen from ahead: the right wing on the sheet's left
    assert top([1, 0, 0])[1] > top([0, 0, 0])[1]  # Top view: the nose (toward the front view) down
    assert side([1, 0, 0])[0] > side([0, 0, 0])[0]  # Side view: the nose (toward the front view) left


def test_package_pages_and_title_block(tmp_path):
    package = mfg.DrawingPackage(_v_tail_airplane(), name="Test glider", paper="tabloid", design_id="abc123")
    sheets = package.add(mfg.ThreeView())
    package.add(mfg.Sheet("a4", title="NOTES"))
    path = package.save(tmp_path / "package.pdf")
    assert len(re.findall(rb"/Type /Page\b", path.read_bytes())) == 2
    block = sheets[0].title_block
    assert (block.name, block.design_id, block.sheet, block.of, block.units) == (
        "Test glider", "abc123", 1, 2, "m, angles in degrees")  # 2.2 m wide: in m
    assert block.scale == sheets[0].scale and re.fullmatch(r"1:[\d.]+", block.scale)
    assert block.software.startswith("AeroSandbox ") and re.fullmatch(r"\d{4}-\d\d-\d\d", block.date)
    texts = {t.get_text() for t in sheets[0].ax.texts}
    assert {"Test glider", "SHEET 1 OF 2", "DESIGN abc123", f"SCALE {block.scale}"} <= texts
    sheet = mfg.Sheet(design_id="")  # Outside a git repository: no DESIGN field
    sheet._draw_title_block()
    assert not any(t.get_text().startswith("DESIGN") for t in sheet.ax.texts)
    sheet.close()
    assert package.sheets[1].title_block.sheet == 2
    assert sheets[0].size == (431.8, 279.4) and package.sheets[1].size == (297.0, 210.0)
    package.close()


def test_design_id_runs_git_once_per_drawing(tmp_path, monkeypatch):
    """The default design id is the git hash of the folder at each drawing ("-dirty" once a file changed), looked up
    once per sheet; a package's sheets and a given id run no git."""
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("no git")
    run = subprocess.run
    git = lambda *args: run(  # noqa: E731
        ["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (tmp_path / "a.txt").write_text("a")
    git("add", "a.txt")
    git("-c", "user.name=T", "-c", "user.email=t@t", "commit", "-qm", "a")
    head = git("rev-parse", "--short", "HEAD")
    runs = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: runs.append(args[0]) or run(args, **kwargs))
    monkeypatch.chdir(tmp_path)
    airplane = _v_tail_airplane()
    package = mfg.DrawingPackage(airplane, design_id="abc123")
    package.add(mfg.ThreeView())
    package.save(tmp_path / "package.pdf")
    package.close()
    assert runs == []
    for expected in (head, head + "-dirty"):
        sheet = mfg.ThreeView().draw(airplane)
        assert f"DESIGN {expected}" in {t.get_text() for t in sheet.ax.texts}
        sheet.close()
        (tmp_path / "a.txt").write_text("b")
    assert runs == ["git"] * 4  # status and rev-parse, once per sheet
    sheet = mfg.Sheet()
    sheet.title_block.design_id = "mine"  # Set before it is drawn: kept
    sheet._draw_title_block()
    assert "DESIGN mine" in {t.get_text() for t in sheet.ax.texts}
    sheet.close()


def test_extension_lines_lie_under_the_object():
    """Extension lines start a gap off their points, under every face (zorder >= 1) and outline (10): where one runs
    along the object, as a section's depth does from its lowest point, the object hides it."""
    sheet = mfg.Sheet()
    sheet.dimension((50.0, 50.0), (150.0, 60.0), at=80.0, label="100.0", along="x")
    extensions = [line for line in sheet.ax.lines if onp.ptp(onp.asarray(line.get_xydata())[:, 0]) == 0]
    assert len(extensions) == 2
    for line, y in zip(extensions, (50.0, 60.0)):
        assert line.get_zorder() < 1
        assert onp.asarray(line.get_xydata())[:, 1].min() == pytest.approx(y + 1.0)  # The gap
    sheet.close()


def test_package_leaves_no_figures_open(tmp_path):
    """Pyplot lets go of the figures of a package's sheets (more than 20 would warn), which still save."""
    before = set(plt.get_fignums())
    package = mfg.DrawingPackage(_v_tail_airplane(), design_id="")
    package.add(mfg.ThreeView())
    for _ in range(3):
        package.add(mfg.Sheet())
    assert set(plt.get_fignums()) <= before
    assert len(package.sheets) == 4
    assert len(re.findall(rb"/Type /Page\b", package.save(tmp_path / "package.pdf").read_bytes())) == 4
    package.close()


def test_numbers_only():
    opti = asb.Opti()
    airplane = asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=opti.variable(init_guess=0.2), airfoil=asb.Airfoil("naca0012")),
        asb.WingXSec(xyz_le=[0, 1, 0], chord=0.1, airfoil=asb.Airfoil("naca0012")),
    ])])
    before = set(plt.get_fignums())
    with pytest.raises(TypeError, match=r"sol\(airplane\)"):
        mfg.ThreeView(airplane).draw()
    for number in set(plt.get_fignums()) - before:  # Only its own: the module's fixture keeps its figures open
        plt.close(number)


##### The sheets of a structure, its parts and its jigs

BALSA = mfg.STOCKS["balsa sheet 1/16 in, medium"]
THIN = mfg.STOCKS["balsa sheet 1/32 in, medium"]
CARBON = mfg.STOCKS["carbon strip 0.3 x 3 mm"]
SQUARE = mfg.STOCKS["balsa strip 3 x 3 mm, medium"]
DATUM = -0.03
MM_PER_PT = 25.4 / 72


def structured_glider() -> asb.Airplane:
    """A small glider: a tapered, twisted wing with dihedral, a structure, an aileron; a stabilizer and a pod."""
    foil = asb.Airfoil("naca2412")
    cap = mfg.SparCap(x_over_c=0.3, layers=[mfg.Layer(CARBON, ends_at=1.0), mfg.Layer(CARBON, ends_at=0.6)])
    structure = mfg.WingStructure(name="Wing structure", items=[
        mfg.Ribs(stations=onp.linspace(0, 1, 7), stock=BALSA, tabs=mfg.JigTabs(DATUM, x_over_c=(0.4, 0.8))), cap,
        mfg.ShearWeb(THIN), mfg.Skin(THIN, chord=(0, 0.3)), mfg.LeadingEdge(SQUARE), mfg.TrailingEdge(SQUARE),
        mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30),
    ])  # fmt: skip
    wing = asb.Wing(name="Wing", symmetric=True, parts=[structure], xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, twist_deg=1, airfoil=foil,
                     control_surfaces=[asb.ControlSurface("Aileron", symmetric=False, hinge_point=0.75)]),
        asb.WingXSec(xyz_le=[0.03, 0.5, 0.03], chord=0.15, twist_deg=-1, airfoil=foil),
    ])  # fmt: skip
    stabilizer = asb.Wing(name="Stabilizer", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0.6, 0, 0], chord=0.08, airfoil=asb.Airfoil("naca0008")),
        asb.WingXSec(xyz_le=[0.62, 0.15, 0], chord=0.06, airfoil=asb.Airfoil("naca0008")),
    ])  # fmt: skip
    pod = asb.Fuselage(name="Pod", xsecs=[
        asb.FuselageXSec(xyz_c=[x, 0, -0.01], radius=r) for x, r in [(-0.2, 0), (-0.15, 0.025), (0.1, 0.02), (0.65, 0.005)]
    ])  # fmt: skip
    return asb.Airplane(name="Structured glider", parts=[wing, stabilizer, pod])


def glider_package(airplane: asb.Airplane | None = None) -> tuple[mfg.DrawingPackage, dict]:
    """The full package of the glider: every kind of sheet, as `DrawingPackage.add()` takes them."""
    airplane = structured_glider() if airplane is None else airplane
    jigs = mfg.jigs.for_structure(airplane, "Wing", cradles_at=[1 / 12, 0.75], gauges_at=[0, 1])
    sources = {
        "three-view": mfg.ThreeView(),
        "plan": mfg.WingPlan("Wing"),
        "section": mfg.SectionView("Wing", 0.25),
        "spar schedule": mfg.SparSchedule("Wing"),
        "ribs": mfg.PartsAtScale(group="rib"),
        "board": mfg.BoardPlan(jigs, wing="Wing"),
        "bill of materials": mfg.BillOfMaterialsSheet(),
        "masses": mfg.MassTable(model={"rib": 0.01, "spar_cap": 0.005, "Wing": 0.05}),
        "notes": mfg.Notes(notes=["A NOTE OF THE DESIGNER'S."]),
    }
    package = mfg.DrawingPackage(airplane, name="Structured glider", design_id="abc123")
    counts = {name: len(package.add(source)) for name, source in sources.items()}
    return package, {"sources": sources, "counts": counts, "jigs": jigs, "airplane": airplane}


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    package, found = glider_package()
    with matplotlib.rc_context({"pdf.compression": 0}):
        path = package.save(tmp_path_factory.mktemp("package") / "glider.pdf")
    found["path"], found["package"] = path, package
    yield found
    package.close()


def _text_boxes(sheet) -> list[tuple[str, onp.ndarray]]:
    """Each visible text of a sheet and its box [mm]: (x0, y0), (x1, y1)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = sheet.fig.canvas
    renderer = (canvas if hasattr(canvas, "get_renderer") else FigureCanvasAgg(sheet.fig)).get_renderer()
    to_mm = sheet.ax.transData.inverted()
    return [
        (t.get_text(), to_mm.transform(t.get_window_extent(renderer).get_points()))
        for t in sheet.ax.texts
        if t.get_text().strip() and t.get_visible()
    ]


def _overlaps(sheet) -> list[tuple[str, str]]:
    """Pairs of texts whose boxes overlap by more than 0.1 mm each way (Feather's test of its sheets)."""
    boxes = _text_boxes(sheet)
    return [
        (a, b)
        for i, (a, p) in enumerate(boxes)
        for b, q in boxes[i + 1 :]
        if min(p[1, 0], q[1, 0]) - max(p[0, 0], q[0, 0]) > 0.1 and min(p[1, 1], q[1, 1]) - max(p[0, 1], q[0, 1]) > 0.1
    ]


def _pdf_points(path) -> onp.ndarray:
    """Every point of the paths (moveto, lineto) of an uncompressed PDF [mm on the page]."""
    found = re.findall(rb"(-?[\d.]+) (-?[\d.]+) [ml]\b", path.read_bytes())
    return onp.array([[float(x), float(y)] for x, y in found]) * MM_PER_PT


def test_package_of_a_glider_pages_title_blocks_and_legible(drawn):
    package, counts = drawn["package"], drawn["counts"]
    n = len(package.sheets)
    assert sum(counts.values()) == n and all(c >= 1 for c in counts.values()), counts
    assert counts["ribs"] >= 2 and counts["board"] >= 2  # Tiled at 1:1
    assert len(re.findall(rb"/Type /Page\b", drawn["path"].read_bytes())) == n
    for i, sheet in enumerate(package.sheets):
        texts = {t.get_text() for t in sheet.ax.texts}
        assert {f"SHEET {i + 1} OF {n}", "Structured glider", "DESIGN abc123"} <= texts, i
        assert sheet.title_block.title and re.fullmatch(r"1:[\d.]+|as noted", sheet.title_block.scale)
        assert _overlaps(sheet) == [], (i + 1, sheet.title_block.title, _overlaps(sheet)[:5])
        for text, box in _text_boxes(sheet):  # Inside the border
            assert box.min() >= sheet.margin - 0.1 and box[1, 0] <= sheet.size[0] - sheet.margin + 0.1, (i + 1, text)
            assert box[1, 1] <= sheet.size[1] - sheet.margin + 0.1, (i + 1, text)


def test_wing_plan_dimensions_are_the_wing_s(drawn):
    plan = drawn["sources"]["plan"]
    wing = next(w for w in drawn["airplane"].wings if w.name == "Wing")
    found = {d.name: d for d in plan.dimensions}
    assert found["Wing: span of one half"].value == pytest.approx(500.0)
    assert found["Wing: root chord"].value == pytest.approx(200.0) and found["Wing: tip chord"].value == pytest.approx(150.0)
    for r, f in enumerate(onp.linspace(0, 1, 7)):
        _, frame = wing.section_at(f)
        assert found[f"Wing: rib {r + 1} station"].value == pytest.approx(frame.xyz[1] * 1000, abs=0.05)
    texts = " | ".join(t.get_text() for t in drawn["package"].sheets[drawn["counts"]["three-view"]].ax.texts)
    for d in plan.dimensions:  # As written on the sheet
        assert (f"{d.value:.1f}" if d.unit == "mm" else f"{d.value:.2f}") in texts, d


def _in_window(ring, window) -> onp.ndarray:
    return (window[0] <= ring[:, 0]) & (ring[:, 0] <= window[1]) & (window[2] <= ring[:, 1]) & (ring[:, 1] <= window[3])


def test_parts_at_one_to_one_are_exact_in_the_pdf(drawn):
    """Each rib lies in the PDF's coordinates exactly where the nest puts it, to 1e-6 mm, on the tiles that show it."""
    parts, ribs = drawn["sources"]["ribs"], [v for v in drawn["airplane"].volumes if v.group == "rib"]
    points = _pdf_points(drawn["path"])
    assert {name for _, name, _, _ in parts.drawn} == set(_names(ribs))  # Every rib, and its mirror twin
    shapes = {name: shape for name, shape in zip(_names(ribs), (v.shape for v in ribs))}
    # Outlines of 128 points or more, which Matplotlib simplifies (drops points of) unless told not to
    assert any(len(ring) >= 128 for _, _, ring, _ in parts.drawn)
    for _, name, ring, window in parts.drawn:
        shown = ring[_in_window(ring, window)]
        nearest = onp.abs(points[None, :, :] - shown[:, None, :]).max(axis=2).min(axis=1)
        assert nearest.max() < 1e-6, name
        own = onp.asarray(shapes[name].outline) * 1000
        # Turned and moved, never scaled: every distance between its points as in the part
        assert onp.allclose(onp.sort(onp.linalg.norm(ring - ring.mean(axis=0), axis=1)),
                            onp.sort(onp.linalg.norm(own - own.mean(axis=0), axis=1)), rtol=0, atol=1e-6)
    sizes = {d.name: d.value for d in parts.dimensions}
    assert sizes["rib 1 nose: length"] == pytest.approx(onp.ptp(shapes["rib 1 nose"].outline[:, 0]) * 1000, abs=0.05)


def test_board_plan_rails_at_one_to_one(drawn):
    board, jigs = drawn["sources"]["board"], drawn["jigs"]
    points = _pdf_points(drawn["path"])
    assert {name for _, name, _, _ in board.drawn} == {rail.name for rail in jigs.rails}
    for _, name, ring, window in board.drawn:
        rail = next(r for r in jigs.rails if r.name == name)
        own = onp.asarray(rail.shape.outline) * 1000
        assert onp.allclose(onp.sort(onp.linalg.norm(ring - ring.mean(axis=0), axis=1)),
                            onp.sort(onp.linalg.norm(own - own.mean(axis=0), axis=1)), rtol=0, atol=1e-6)
        shown = ring[_in_window(ring, window)]
        assert onp.abs(points[None] - shown[:, None]).max(axis=2).min(axis=1).max() < 1e-6
    lengths = {d.name: d.value for d in board.dimensions}
    for rail in jigs.rails:
        assert lengths[f"{rail.name}: length"] == pytest.approx(onp.ptp(rail.shape.outline, axis=0).max() * 1000, abs=0.05)


def test_section_view_layers_are_the_layout_s(drawn):
    section = drawn["sources"]["section"]
    wing = next(w for w in drawn["airplane"].parts if getattr(w, "name", None) == "Wing")
    cap = wing.parts[0].items[1]
    found = {d.name: d.value for d in section.dimensions}
    polygon, _ = wing.section_at(0.25)
    u = onp.asarray(polygon.coordinates)[:, 0]
    assert found["Wing: chord at 0.25"] == pytest.approx(onp.ptp(u) * 1000, abs=0.05)
    for side in ("upper", "lower"):
        assert found[f"spar cap at 0.3 c {side}: stack"] == pytest.approx(cap.thickness_at(0.25) * 1000, abs=0.005)
    assert cap.thickness_at(0.25) == pytest.approx(2 * CARBON.thickness)
    assert found["skin over 0 to 0.3 c, both: thickness"] == pytest.approx(THIN.thickness * 1000, abs=0.005)
    assert {"rib", "spar_cap", "shear_web", "skin", "leading_edge", "trailing_edge"} - {"rib"} <= set(section.cuts)
    # The cut caps: two stacks, each as high as the schedule says (area over width; their slant adds 1 / cos), of two
    # layers face on face (each its own cut, as they touch but don't overlap)
    caps = section.cuts["spar_cap"]
    pieces = list(getattr(caps, "geoms", [caps]))
    middle = onp.mean([p.centroid.y for p in pieces])
    stacks = [[p for p in pieces if (p.centroid.y > middle) == up] for up in (True, False)]
    assert [len(s) for s in stacks] == [2, 2] and all(s[0].distance(s[1]) < 1e-8 for s in stacks)
    heights = sorted(sum(p.area for p in s) / CARBON.width for s in stacks)
    assert heights == pytest.approx([cap.thickness_at(0.25)] * 2, rel=0.02)


def test_spar_schedule_ends_and_lengths(drawn):
    schedule = drawn["sources"]["spar schedule"]
    airplane = drawn["airplane"]
    wing = next(w for w in airplane.parts if getattr(w, "name", None) == "Wing")
    found = {d.name: d.value for d in schedule.dimensions}
    for side in ("upper", "lower"):
        for k, ends in enumerate((1.0, 0.6)):
            _, frame = wing.section_at(ends)
            assert found[f"cap 1 {side} layer {k + 1}: ends at"] == pytest.approx(frame.xyz[1] * 1000, abs=0.05)
            length = sum(v.shape.length() for v in airplane.volumes[::2]
                         if v.name.startswith(f"spar cap 1 {side} layer {k + 1}."))
            assert found[f"cap 1 {side} layer {k + 1}: length"] == pytest.approx(length * 1000, abs=0.05)


def test_bill_of_materials_and_mass_tables(drawn):
    airplane = drawn["airplane"]
    bom = mfg.bill_of_materials(airplane)
    sources = drawn["sources"]
    assert {d.name: d.value for d in sources["bill of materials"].dimensions}["total mass"] == pytest.approx(
        bom.total_mass() * 1000, abs=0.005)
    masses = sources["masses"]
    found = {d.name: d.value for d in masses.dimensions}
    mass = airplane.mass_properties()
    assert found["total mass"] == pytest.approx(mass.mass * 1000, abs=0.005)
    assert [found[f"CG {a}"] for a in "xyz"] == pytest.approx([mass.x_cg * 1000, mass.y_cg * 1000, mass.z_cg * 1000],
                                                              abs=0.05)
    assert masses.rows == mfg.compare_mass(airplane, {"rib": 0.01, "spar_cap": 0.005, "Wing": 0.05})
    assert any(row["note"].startswith("double count") for row in masses.rows)
    texts = " ".join(t.get_text() for s in drawn["package"].sheets for t in s.ax.texts)
    assert "double count" in texts and "A NOTE OF THE DESIGNER'S." in texts
    notes = sources["notes"]
    assert isinstance(notes.findings, mfg.Findings)
    for finding in notes.findings:
        assert finding.part in texts and finding.what[:30] in texts


def test_notes_list_given_findings():
    finding = mfg.Finding("Wing", "tolerance", "trailing edge thickened by 0.12 mm at y 0 to 500 mm", 0.12, "mm")
    package = mfg.DrawingPackage(name="Notes", design_id="")
    (sheet,) = package.add(mfg.Notes(findings=[finding]))
    assert any("trailing edge thickened by 0.12 mm" in t.get_text() for t in sheet.ax.texts)
    package.close()


def test_draw_three_view_both_styles():
    airplane = _v_tail_airplane()
    sheet = airplane.draw_three_view(show=False)
    assert isinstance(sheet, mfg.Sheet) and sheet.size == (279.4, 215.9)
    view = mfg.ThreeView(airplane)
    view.draw().close()
    assert [(d.name, d.value) for d in sheet.dimensions] == [(d.name, d.value) for d in view.dimensions]
    sheet.close()
    for style in ("3d", "wireframe"):
        axs = airplane.draw_three_view(style=style, show=False)
        assert isinstance(axs, onp.ndarray) and axs.shape == (2, 2) and all(ax.name == "3d" for ax in axs.ravel())
        plt.close(axs[0, 0].figure)  # Only its own: the module's fixture keeps its figures open
    with pytest.raises(ValueError, match="axs"):
        airplane.draw_three_view(axs=axs, show=False)
    with pytest.raises(ValueError, match="style"):
        airplane.draw_three_view(style="pencil", show=False)  # ty: ignore[no-matching-overload]


def test_package_has_gauges_registration_marks_clear_of_texts_and_every_part_named_or_keyed(drawn):
    package, counts = drawn["package"], drawn["counts"]
    assert [g.name for g in drawn["jigs"].gauges] == ["incidence gauge 1", "incidence gauge 2"]
    board = package.sheets[sum(list(counts.values())[:5]) : sum(list(counts.values())[:6])]
    named = {t.get_text() for s in board for t in s.ax.texts if t.get_visible()}
    assert {"incidence gauge 1", "incidence gauge 2", "cradle 1", "cradle 2"} <= named  # Each named on a tile
    marks = 0
    for i, sheet in enumerate(package.sheets):
        crosses = [line.get_xydata() for line in sheet.ax.lines if line.get_zorder() == 30]
        marks += len(crosses)
        for text, box in _text_boxes(sheet):
            for segment in crosses:
                p = onp.linspace(segment[0], segment[-1], 50)
                inside = (box[0, 0] < p[:, 0]) & (p[:, 0] < box[1, 0]) & (box[0, 1] < p[:, 1]) & (p[:, 1] < box[1, 1])
                assert not inside.any(), (i + 1, text)
    assert marks > 0
    # Each rib on the 1:1 sheets: named on it, or numbered with its name in the key
    ribs = package.sheets[sum(list(counts.values())[:4]) : sum(list(counts.values())[:5])]
    texts = {t.get_text() for s in ribs for t in s.ax.texts if t.get_visible()}
    keyed = {m[2] for t in texts if (m := re.fullmatch(r"\s*(\d+)  (.+)", t))}
    for name in {name for _, name, _, _ in drawn["sources"]["ribs"].drawn}:
        assert name in texts or name in keyed, name
    # Sheet 1: what the MAC stations measure
    assert sum("MAC at y = " in t.get_text() for t in package.sheets[0].ax.texts) == 2


def test_notes_group_findings_by_check_and_kind_of_part():
    findings = [mfg.Finding(f"rib {i} tail{m}", "inside the skin", f"it reaches {a:.3f} mm out", a, "mm")
                for i, a in [(1, 21.1), (2, 26.8), (7, 55.4)] for m in ("", " (mirror)")]
    findings.append(mfg.Finding("spar cap 1 upper layer 1.1 / skin 1.1 plank 1", "interference", "overlap", 221.2, "mm^3"))
    package = mfg.DrawingPackage(name="Notes", design_id="")
    sheets = package.add(source := mfg.Notes(findings=findings))
    assert [(g["check"], g["kind"], g["count"], g["worst"], g["part"]) for g in source.groups] == [
        ("inside the skin", "rib tail", 6, 55.4, "rib 7 tail"),
        ("interference", "spar cap upper layer / skin plank", 1, 221.2, "spar cap 1 upper layer 1.1 / skin 1.1 plank 1"),
    ]
    texts = [t.get_text() for s in sheets for t in s.ax.texts]
    assert any(t.startswith("1. INSIDE THE SKIN, rib tail: 6 PARTS; WORST 55.400 mm, rib 7 tail") for t in texts)
    assert "DETAILS" in texts and sum("it reaches" in t for t in texts) == 6
    package.close()


@pytest.mark.parametrize("version, software", [
    ("5.0.0.dev0", "AeroSandbox 5.0 (development)"), ("5.0.0", "AeroSandbox 5.0.0"), ("5.1.0rc1", "AeroSandbox 5.1.0rc1"),
])  # fmt: skip
def test_title_block_names_the_version(monkeypatch, version, software):
    monkeypatch.setattr(asb, "__version__", version, raising=False)
    assert mfg.TitleBlock().software == software


def test_title_block_version_of_a_source_folder(monkeypatch):
    """Run from its source folder (not installed), its version is pyproject.toml's, never "unknown"."""
    monkeypatch.setattr(asb, "__version__", "unknown", raising=False)
    software = mfg.TitleBlock().software
    assert "unknown" not in software and software.startswith("AeroSandbox 5.")


def _inside_border(sheet) -> list[str]:
    """The texts of a sheet that reach past its border."""
    m, (w, h) = sheet.margin, sheet.size
    return [t for t, b in _text_boxes(sheet) if b.min() < m - 0.1 or b[1, 0] > w - m + 0.1 or b[1, 1] > h - m + 0.1]


def test_three_view_of_a_wing_of_many_sections_keeps_its_scale():
    """The front page's wing, 16 cross-sections: its lists wrap in the data table, which never sets the scale."""
    y = onp.linspace(0, 1, 16)
    wing = asb.Wing(symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[-0.25 / 4, y[i], 0], chord=0.25, airfoil=asb.Airfoil("naca0012")) for i in range(16)
    ])  # fmt: skip
    sheet = wing.draw_three_view(show=False)
    assert int(sheet.scale[2:]) <= 25 and _inside_border(sheet) == []
    sheet.close()
    huge = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=10, airfoil=asb.Airfoil("naca0012"))
                                           for y in (0, 300)])  # fmt: skip
    sheet = huge.draw_three_view(show=False)  # 600 m wide: past the scales of SCALES, never an error
    assert isinstance(sheet, mfg.Sheet) and int(sheet.scale[2:]) >= 2000 and _inside_border(sheet) == []
    sheet.close()


def test_draw_three_view_has_its_title_block_before_saving():
    sheet = _v_tail_airplane().draw_three_view(show=False)
    assert isinstance(sheet, mfg.Sheet)
    texts = {t.get_text() for t in sheet.ax.texts}
    assert {"V-tail glider", "THREE-VIEW", "SHEET 1 OF 1", "THIRD ANGLE"} <= texts
    sheet.close()


def test_wing_plan_table_and_ordinates_from_one_origin():
    """A root 40 mm off the plane of symmetry: the table and the ordinates both give y from the root's leading edge."""
    foil = asb.Airfoil("naca2412")
    wing = asb.Wing(name="Wing", symmetric=True, parts=[
        mfg.WingStructure(items=[mfg.Ribs(stations=[0, 0.5, 1], stock=BALSA)])], xsecs=[
        asb.WingXSec(xyz_le=[0.01, 0.04, 0], chord=0.2, twist_deg=2, airfoil=foil),
        asb.WingXSec(xyz_le=[0.05, 0.54, 0.05], chord=0.15, twist_deg=-1, airfoil=asb.Airfoil("naca0012")),
    ])  # fmt: skip
    package = mfg.DrawingPackage(asb.Airplane(name="Offset", parts=[wing]), design_id="")
    (sheet,) = package.add(plan := mfg.WingPlan("Wing"))
    found = {d.name: d.value for d in plan.dimensions}
    rows = [t.get_text() for t in sheet.ax.texts if re.match(r"\s+\d+\s+\d\.\d{4}", t.get_text())]
    assert len(rows) == 3
    for r, f in enumerate((0, 0.5, 1)):
        _, frame = wing.section_at(f)
        y, x = (frame.xyz[1] - 0.04) * 1000, (frame.xyz[0] - 0.01) * 1000
        assert found[f"Wing: rib {r + 1} station"] == pytest.approx(y, abs=0.05)
        assert found[f"Wing: rib {r + 1} leading edge x"] == pytest.approx(x, abs=0.05)
        cells = rows[r].split()
        assert float(cells[3]) == found[f"Wing: rib {r + 1} station"] and float(cells[2]) == found[f"Wing: rib {r + 1} leading edge x"]
        assert float(cells[5]) == found[f"Wing: rib {r + 1} incidence"]
    assert found["Wing: rib 3 incidence"] == pytest.approx(-1.0, abs=0.005)  # At a cross-section, its twist

    assert found["Wing: rib 1 incidence"] == pytest.approx(2.0, abs=0.005)  # Its own plane: off the plane of symmetry
    assert rows[0].endswith("naca2412") and rows[1].endswith("naca2412 to naca0012") and rows[2].endswith("naca0012")
    assert not any("540.0" in t.get_text() for t in sheet.ax.texts)  # The absolute y of the tip
    package.close()


def test_plan_and_section_show_the_spars_at_a_hinge():
    """With spars at the aileron's hinge, the section view cuts both, each as thick as its sheet across its height
    (the front spar leaning 30 degrees), and the plan draws a line along each."""
    lines = []
    for spar in (None, BALSA):
        airplane = structured_glider()
        structure = airplane.parts[0].parts[0]
        structure.items[-1] = mfg.ControlSurfaceSplit("Aileron", gap=1e-3, bevel_deg=30, spar=spar)
        package = mfg.DrawingPackage(airplane, name="Glider")
        section, plan = mfg.SectionView("Wing", 0.25), mfg.WingPlan("Wing")
        package.add(section)
        lines.append(sum(len(sheet.ax.lines) for sheet in package.add(plan)))
        package.close()
    pieces = sorted(getattr(section.cuts["hinge_spar"], "geoms", [section.cuts["hinge_spar"]]), key=lambda p: p.centroid.x)
    assert len(pieces) == 2
    for piece, lean in zip(pieces, (0.0, 30.0)):
        _, v0, _, v1 = piece.bounds
        assert piece.area == pytest.approx(BALSA.thickness * (v1 - v0) / onp.cos(onp.radians(lean)), rel=0.05)
    assert lines[1] == lines[0] + 2


def test_section_view_thickness_is_the_airfoil_s(drawn):
    found = {d.name: d.value for d in drawn["sources"]["section"].dimensions}
    wing = next(w for w in drawn["airplane"].parts if getattr(w, "name", None) == "Wing")
    polygon, _ = wing.section_at(0.25)
    uv = onp.asarray(polygon.coordinates)
    chord = onp.ptp(uv[:, 0])
    assert found["Wing: thickness at 0.25"] == pytest.approx(asb.Airfoil("naca2412").max_thickness() * chord * 1000, abs=0.05)
    assert found["Wing: depth at 0.25"] == pytest.approx(onp.ptp(uv[:, 1]) * 1000, abs=0.05)
    assert found["Wing: depth at 0.25"] > found["Wing: thickness at 0.25"] + 0.1


def test_notes_keep_each_finding_on_one_sheet_with_the_header():
    findings = [mfg.Finding(f"part {i}", "interference", f"finding {i}: " + "overlap by a lot, " * 12 + f"end {i}.", i, "mm")
                for i in range(80)]
    package = mfg.DrawingPackage(name="Notes", design_id="")
    sheets = package.add(mfg.Notes(findings=findings))
    assert len(sheets) >= 3
    where = {}
    for k, sheet in enumerate(sheets):
        texts = [t.get_text() for t in sheet.ax.texts]
        if k:
            assert texts[1].startswith("PART") and texts[1].endswith("WHAT"), texts[:3]  # After the title
        for i in range(80):
            for word in (f"part {i} ", f"end {i}."):
                if any(word in t for t in texts):
                    where.setdefault(i, set()).add(k)
    assert all(len(sheets_of) == 1 for sheets_of in where.values()) and len(where) == 80
    package.close()


def test_tiles_have_a_check_scale_and_the_board_the_wing_s_outline(drawn):
    package, counts = drawn["package"], drawn["counts"]
    start = sum(list(counts.values())[:4])
    tiles = package.sheets[start : start + counts["ribs"] + counts["board"]]
    for sheet in tiles:
        assert "20 mm" in {t.get_text() for t in sheet.ax.texts}
        sizes = [tuple(onp.round(onp.ptp(line.get_xydata(), axis=0), 9)) for line in sheet.ax.lines]
        assert (20.0, 20.0) in sizes and (100.0, 0.0) in sizes
    board = drawn["sources"]["board"]
    wing = next(w for w in drawn["airplane"].parts if getattr(w, "name", None) == "Wing")
    le, te = wing._compute_points(0.0), wing._compute_points(1.0)
    assert onp.allclose(board.outline, onp.concatenate([le, te[::-1], le[:1]]))
    first = package.sheets[start + counts["ribs"]]
    dashed = [line for line in first.ax.lines if line.get_zorder() == 3 and len(line.get_xydata()) == len(board.outline)]
    assert len(dashed) == 1  # The outline at 1:1
    xy = dashed[0].get_xydata()
    assert onp.allclose(onp.linalg.norm(onp.diff(xy, axis=0), axis=1),
                        onp.linalg.norm(onp.diff(board.outline[:, [1, 0]], axis=0), axis=1) * 1000, atol=1e-6)


def test_no_tile_is_blank_and_the_board_takes_six_sheets(drawn):
    from matplotlib.collections import LineCollection

    package, counts = drawn["package"], drawn["counts"]
    start = sum(list(counts.values())[:4])
    assert counts["board"] <= 6
    for sheet in package.sheets[start : start + counts["ribs"] + counts["board"]]:
        if not sheet._windows:  # The key's sheet
            assert any(t.get_text().startswith("KEY") for t in sheet.ax.texts)
            continue
        for x0, x1, y0, y1 in sheet._windows:
            inner = (x0 + 0.5, x1 - 0.5, y0 + 0.5, y1 - 0.5)  # Not its frame
            drawn_lines = [line.get_xydata() for line in sheet.ax.lines if line.get_zorder() != 30]
            drawn_lines += [p for c in sheet.ax.collections if isinstance(c, LineCollection) for p in c.get_segments()]
            assert any(((inner[0] < p[:, 0]) & (p[:, 0] < inner[1]) & (inner[2] < p[:, 1]) & (p[:, 1] < inner[3])).any()
                       for p in drawn_lines), sheet.title_block.title


def test_three_view_summarizes_long_lists():
    foil = asb.Airfoil("naca0012")
    y = onp.linspace(0, 1, 16)
    flat = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, v, 0], chord=0.2, airfoil=foil) for v in y])
    twists = [2.0, 1.5, 0.5, -0.5, 0.0, 0.25]
    twisted = asb.Wing(symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, v, 0.1 * v], chord=0.2, twist_deg=w, airfoil=foil) for v, w in zip(onp.linspace(0, 1, 6), twists)
    ])  # fmt: skip
    two = asb.Wing(symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0, v, 0.1 * v], chord=0.2, twist_deg=1, airfoil=foil)
                                          for v in (0, 1)])  # fmt: skip
    for wing, expected in [(flat, ["incidence 0.00 at all 16 sections", "dihedral 0.00 at all 15 panels"]),
                           (two, ["incidence 1.00 at both sections", "dihedral 5.71 (one panel)"]),
                           (twisted, ["incidence 2.00 root, 0.25 tip, range -0.50 to 2.00 (6 sections)",
                                      "dihedral 5.71 at all 5 panels"])]:  # fmt: skip
        view = mfg.ThreeView(asb.Airplane(name="Lists", wings=[wing]))
        sheet = view.draw()
        texts = {t.get_text().strip() for t in sheet.ax.texts}
        assert set(expected) <= texts, texts
        assert len({d.name for d in view.dimensions if "incidence" in d.name}) == len(wing.xsecs)  # Each as data
        sheet.close()


##### The style: units, colors, patterns, line widths


def _plank(span: float) -> asb.Airplane:
    """A flying wing `span` [m] wide, its longest extent."""
    foil = asb.Airfoil("naca0012")
    return asb.Airplane(name="Plank", wings=[asb.Wing(name="Wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=0.3, airfoil=foil), asb.WingXSec(xyz_le=[0.05, span / 2, 0], chord=0.2,
                                                                                airfoil=foil)])])  # fmt: skip


@pytest.mark.parametrize("span, unit, text", [(1.9, "mm", "1900.0"), (2.1, "m", "2.100")])
def test_units_are_mm_up_to_2_m_and_m_above(span, unit, text):
    """Peter's rule: an airplane of 2 m or less is drawn in mm, a larger one in m, on every sheet and in the data."""
    package = mfg.DrawingPackage(_plank(span), design_id="")
    view = mfg.ThreeView()
    (sheet,) = package.add(view)
    texts = {t.get_text() for t in sheet.ax.texts}
    assert sheet.title_block.units == f"{unit}, angles in degrees"
    assert text in texts and f"DIMENSIONS IN {unit}, ANGLES IN DEGREES. THIRD-ANGLE PROJECTION." in texts
    assert any(t.endswith(f"{unit} AT {sheet.scale}") for t in texts)  # The scale bar
    found = {d.name: d for d in view.dimensions}
    assert (found["Wing: span"].value, found["Wing: span"].unit) == (float(text), unit)
    alone = _plank(span).draw_three_view(show=False)  # Drawn alone, by the same rule
    assert isinstance(alone, mfg.Sheet)
    assert alone.title_block.units == f"{unit}, angles in degrees"
    alone.close()
    package.close()


def test_units_given_win():
    for span, style, text in [(1.9, mfg.DrawingStyle(units="m"), "1.900"), (2.1, mfg.DrawingStyle(units="mm"), "2100.0")]:
        units = style.units
        assert style.units_for(_plank(span)) == units
        package = mfg.DrawingPackage(_plank(span), design_id="", style=style)
        (sheet,) = package.add(mfg.ThreeView())
        assert text in {t.get_text() for t in sheet.ax.texts} and sheet.title_block.units.startswith(f"{units},")
        package.close()
        sheet = _plank(span).draw_three_view(show=False, drawing_style=style)
        assert isinstance(sheet, mfg.Sheet)
        assert text in {t.get_text() for t in sheet.ax.texts}
        sheet.close()
    assert mfg.DrawingStyle(units="m").text(0.0003, fine=True) == "0.00030"  # Thin stock: two digits finer
    with pytest.raises(ValueError, match="units"):
        mfg.DrawingStyle(units="ft")  # ty: ignore[invalid-argument-type]


def _fills(sheet) -> set[str]:
    """The colors of a sheet's fills: its patches' and polygon collections' faces, as "#rrggbb"."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_hex

    found = {to_hex(p.get_facecolor()) for p in sheet.ax.patches if p.get_facecolor()[3] > 0}
    for c in sheet.ax.collections:
        if isinstance(c, PolyCollection):
            found |= {to_hex(f) for f in c.get_facecolor()}
    return found


def test_the_same_kind_has_the_same_color_on_every_sheet(drawn):
    """Each kind of part is filled in its color on every sheet that draws it; a section's cuts hatched by material."""
    package, counts = drawn["package"], drawn["counts"]
    sheets, start = {}, 0
    for name, count in counts.items():
        sheets[name] = package.sheets[start : start + count]
        start += count
    color = {kind: str(mfg.DrawingStyle().color(kind)).lower() for kind in ("wing", "control_surface", "rib", "spar_cap",
                                                                      "skin", "leading_edge", "rail", "cradle")}
    where = {"wing": ["three-view"], "control_surface": ["three-view", "plan"], "rib": ["plan", "ribs", "board"],
             "spar_cap": ["plan", "section", "spar schedule"], "skin": ["plan", "section"],
             "leading_edge": ["plan", "section"], "rail": ["board"], "cradle": ["board"]}
    for kind, names in where.items():
        for name in names:
            assert any(color[kind] in _fills(s) for s in sheets[name]), (kind, name)
    tiles = [s for s in sheets["ribs"] if s._windows]
    assert all(color["rib"] in _fills(s) for s in tiles)  # Every tile of the ribs at 1:1
    hatches = {p.get_hatch() for p in sheets["section"][0].ax.patches} - {None}
    assert {"///", "xxx"} <= hatches  # Balsa (wood) and carbon (composite)
    grain = {p.get_hatch() for s in tiles for p in s.ax.patches} - {None}
    assert grain & {"-", "|"}  # Balsa's grain on the parts at 1:1
    three_view = sheets["three-view"][0]
    heavy = mfg.DrawingStyle().lw("heavy")
    assert any(onp.allclose(c.get_linewidth(), heavy) for c in three_view.ax.collections)  # Its outlines: heavy


def test_a_style_s_colors_take_effect():
    """A user's color for a kind, and for one part by its name, on every sheet; a new kind's color from its name."""
    airplane = structured_glider()
    jigs = mfg.jigs.for_structure(airplane, "Wing", cradles_at=[0.75], gauges_at=[0], joining=True)
    style = mfg.DrawingStyle(colors={"rib": "#123456", "Aileron": "#654321"})
    package = mfg.DrawingPackage(airplane, design_id="", style=style)
    plan = package.add(mfg.WingPlan("Wing"))
    ribs = package.add(mfg.PartsAtScale(group="rib"))
    board = package.add(mfg.BoardPlan(jigs, wing="Wing"))
    default = str(mfg.DrawingStyle().color("rib")).lower()
    for sheets in (plan, ribs, board):
        assert any("#123456" in _fills(s) for s in sheets)
        assert not any(default in _fills(s) for s in sheets)
    assert "#654321" in _fills(plan[0])  # The aileron's area, by its name
    package.close()
    built_in = set(mfg.DrawingStyle.KIND_COLORS.values())
    assert mfg.DrawingStyle().color("battery") == "#EEEEBB"  # By a hash of its name: the same on every run
    for kind in ["battery", "servo", "motor", "hatch", "tail_boom", "landing_gear", "propeller", "pushrod", "boom"]:
        assert mfg.DrawingStyle().color(kind) not in built_in, kind  # Never a built-in kind's
    assert mfg.DrawingStyle(colors={"battery": None}).color("battery") is None


def test_cut_files_stay_in_mm_without_fills(tmp_path):
    """Machine files are in mm with no fills or hatches, whatever the style of the package's drawings."""
    import ezdxf

    airplane = structured_glider()
    style = mfg.DrawingStyle(units="m", colors={"rib": "#123456"}, patterns={"wood": "xx"})
    package = mfg.DrawingPackage(airplane, design_id="", style=style)
    ribs = package.add(mfg.PartsAtScale(group="rib"))
    assert ribs[0].title_block.units.startswith("m,") and "#123456" in _fills(ribs[0])  # The drawings take the style
    package.close()
    sheets = mfg.nest(airplane.volumes, BALSA)
    svg = mfg.write_svg(sheets, tmp_path / "ribs.svg").read_text()
    assert re.search(r'<svg [^>]*width="[\d.]+mm" height="[\d.]+mm"', svg)
    assert set(re.findall(r'fill="([^"]*)"', svg)) <= {"none", "#000000"} and "<pattern" not in svg  # Text only
    document = ezdxf.readfile(mfg.write_dxf(sheets, tmp_path / "ribs.dxf"))
    assert document.header["$INSUNITS"] == 4  # mm
    assert not list(document.modelspace().query("HATCH SOLID"))


def test_each_sheet_takes_the_units_of_its_own_subject():
    """Peter (2026-12-29): with "auto", each sheet is in mm or m by its own subject; a table's columns by their values."""
    airplane = structured_glider()
    wing = airplane.parts[0]
    wing.xsecs[1].xyz_le = [0.03, 1.25, 0.03]  # 2.5 m wide; one half, its ribs and sections well under 2 m
    package = mfg.DrawingPackage(airplane, design_id="")
    sheets = {name: package.add(source)[0] for name, source in [
        ("three-view", mfg.ThreeView()), ("plan", mfg.WingPlan("Wing")), ("section", mfg.SectionView("Wing", 0.25)),
        ("ribs", mfg.PartsAtScale(group="rib")), ("bill", mfg.BillOfMaterialsSheet()),
        ("masses", mfg.MassTable())]}  # fmt: skip
    units = {name: sheet.title_block.units.split(",")[0] for name, sheet in sheets.items()}
    assert units == {"three-view": "m", "plan": "mm", "section": "mm", "ribs": "mm", "bill": "as in the columns",
                     "masses": "g"}
    assert sheets["masses"].title_block.units == "g, m"  # The center of gravity: by the airplane
    texts = " ".join(t.get_text() for t in sheets["bill"].ax.texts)
    assert re.search(r"AREA mm²\s+THICKNESS mm\s+LENGTH mm", texts)
    assert " 0.79 " in texts and "0.00079" not in texts  # A skin's thickness, in mm
    package.close()
    style = mfg.DrawingStyle(units="m")  # One unit everywhere
    package = mfg.DrawingPackage(airplane, design_id="", style=style)
    (section,) = package.add(mfg.SectionView("Wing", 0.25))
    (bill,) = package.add(mfg.BillOfMaterialsSheet())
    assert section.title_block.units.startswith("m,")
    assert "THICKNESS m" in " ".join(t.get_text() for t in bill.ax.texts)
    package.close()


def test_a_subclass_s_defaults_and_materials_take_effect():
    class Mine(mfg.DrawingStyle):
        KIND_COLORS = {**mfg.DrawingStyle.KIND_COLORS, "rib": "#010203"}
        PATTERNS = {**mfg.DrawingStyle.PATTERNS, "wood": "oo"}
        LINE_WIDTHS = {**mfg.DrawingStyle.LINE_WIDTHS, "heavy": 1.0}

    mine = Mine()
    balsa, steel = BALSA, mfg.Stock("steel wire 1 mm", "rod", 7850, diameter=1e-3, family="metal")
    assert (mine.color("rib"), mine.pattern(balsa), mine.lw("heavy")) == ("#010203", "oo", pytest.approx(72 / 25.4))
    default = mfg.DrawingStyle()
    assert default.material(steel) == "metal" and default.pattern(steel) not in (default.pattern(balsa), None)
    assert default.material(CARBON) == "composite" and default.material(mfg.Stock("mine", "sheet", 500)) is None
    with pytest.raises(ValueError, match="family"):
        mfg.Stock("ore", "block", 5000, family="rock")  # ty: ignore[invalid-argument-type]  # On purpose
    package = mfg.DrawingPackage(structured_glider(), design_id="", style=mine)
    (plan,) = package.add(mfg.WingPlan("Wing"))
    assert "#010203" in _fills(plan)
    package.close()


def test_three_view_of_a_big_airplane_fits_on_letter_and_lists_equal_values_once():
    """A 65 m airplane on Letter (the default paper of `draw_three_view()`), its equal dihedrals once."""
    foil = asb.Airfoil("naca0012")
    wing = asb.Wing(name="Wing", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[30 + 0.4 * y, y, y * onp.tan(onp.radians(6))], chord=12 - 0.15 * y, airfoil=foil)
        for y in (0, 8, 16, 24, 32.4)])  # fmt: skip
    fuselage = asb.Fuselage(name="Fuselage", xsecs=[
        asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r) for x, r in [(0, 0), (6, 3), (65, 3), (78, 0.5)]])
    view = mfg.ThreeView(asb.Airplane(name="Big", wings=[wing], fuselages=[fuselage]))
    sheet = view.draw()  # Letter
    assert int(sheet.scale[2:]) >= 1000 and _inside_border(sheet) == [] and _overlaps(sheet) == []
    texts = [t.get_text() for t in sheet.ax.texts]
    assert "  dihedral 6.00 at all 4 panels" in texts
    assert texts.count("6.00°") == 1  # One label for the value, the panels' in `dimensions`
    assert len([d for d in view.dimensions if d.name.startswith("Wing: dihedral")]) == 4
    title = next(t for t in sheet.ax.texts if t.get_text() == "FRONT VIEW")
    label = next(t for t in sheet.ax.texts if t.get_text() == "6.00°")
    assert label.get_position()[1] > title.get_position()[1]  # Not below the view's name
    sheet.close()


def test_three_view_labels_panels_drawn_as_one_line_once():
    """A wing of 16 panels whose dihedral changes a little from each to the next, as Feather's (12.65 to 12.87 degrees),
    and then a polyhedral tip: one label for the panels that the front view draws as one straight line, one for the tip,
    none over another; each panel's dihedral is in `dimensions`."""
    foil = asb.Airfoil("naca0012")
    angles = 12.76 + 0.11 * onp.sin(onp.linspace(0, 6, 16))  # [deg]
    y = onp.linspace(0, 0.64, 17)
    z = onp.concatenate([[0], onp.cumsum(onp.diff(y) * onp.tan(onp.radians(angles)))])
    xsecs = [asb.WingXSec(xyz_le=[0, a, b], chord=0.2, airfoil=foil) for a, b in zip(y, z)]
    xsecs.append(asb.WingXSec(xyz_le=[0, 0.75, z[-1] + 0.11 * onp.tan(onp.radians(30))], chord=0.1, airfoil=foil))
    view = mfg.ThreeView(asb.Airplane(name="Many panels", wings=[asb.Wing(name="Wing", symmetric=True, xsecs=xsecs)]))
    sheet = view.draw()
    labels = [t.get_text() for t in sheet.ax.texts if t.get_text().endswith("°")]
    assert labels == [f"{angles.min():.2f} to {angles.max():.2f}°", "30.00°"] and _overlaps(sheet) == []
    dihedrals = [d.value for d in view.dimensions if d.name.startswith("Wing: dihedral")]
    assert dihedrals == pytest.approx([*angles, 30], abs=0.005)
    sheet.close()


##### What each view shows (`_visibility`): exact, whatever the draw order


def _tail_through_fuselage(z_tail: float = 0.03) -> asb.Airplane:
    """Peter's case (2026-12-29): a stabilizer through a fuselage, just above its axis, and a fin through its top."""
    s = asb.Airfoil("naca0010")
    return asb.Airplane(name="Tail", wings=[
        asb.Wing(name="Stabilizer", symmetric=True, xsecs=[
            asb.WingXSec(xyz_le=[0.8, 0, z_tail], chord=0.2, airfoil=s),
            asb.WingXSec(xyz_le=[0.9, 0.35, z_tail], chord=0.1, airfoil=s)]),
        asb.Wing(name="Fin", xsecs=[
            asb.WingXSec(xyz_le=[0.8, 0, 0], chord=0.2, airfoil=s),
            asb.WingXSec(xyz_le=[0.9, 0, 0.3], chord=0.1, airfoil=s)]),
    ], fuselages=[asb.Fuselage(name="Fuselage", xsecs=[
        asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r) for x, r in [(0, 0), (0.15, 0.1), (1.05, 0.1), (1.1, 0.05)]])])


def _topmost_color(sheet, xy) -> str | None:
    """The fill that a sheet shows at a point [mm]: of the topmost patch or polygon there, as "#rrggbb"."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_hex
    from matplotlib.patches import Patch

    found = []
    for artist in sheet.ax.get_children():
        if isinstance(artist, Patch) and artist.get_facecolor()[3] > 0:
            path = artist.get_patch_transform().transform_path(artist.get_path())
            if path.contains_point(xy):
                found.append((artist.get_zorder(), to_hex(artist.get_facecolor())))
        elif isinstance(artist, PolyCollection):
            colors = artist.get_facecolor()
            for i, path in enumerate(artist.get_paths()):
                if path.contains_point(xy):
                    found.append((artist.get_zorder(), to_hex(colors[i % len(colors)])))
    return max(found, key=lambda f: f[0])[1] if found else None


def _dashed_lines(sheet) -> list:
    """The dashed lines of a sheet's line collections."""
    from matplotlib.collections import LineCollection

    return [c for c in sheet.ax.collections if isinstance(c, LineCollection) and c.get_linestyle()[0][1] is not None]


def test_a_stabilizer_through_a_fuselage_shows_only_outside_it():
    """Peter's case: from above, the fuselage hides the stabilizer's root, though the stabilizer's mean point is
    above the fuselage's (as a painter's algorithm per part ordered them); the fin through its top shows above it."""
    view = mfg.ThreeView(_tail_through_fuselage())
    sheet = view.draw()
    style = mfg.DrawingStyle()
    fuselage, wing = str(style.color("fuselage")).lower(), str(style.color("wing")).lower()
    top, side = view.views["top"], view.views["side"]
    assert _topmost_color(sheet, top([0.9, 0.05, 0.03])) == fuselage  # Its root, inside the fuselage
    assert _topmost_color(sheet, top([0.95, 0.25, 0.03])) == wing  # Outboard of the fuselage
    assert _topmost_color(sheet, side([0.9, 0.0, 0.07])) == fuselage  # The fin's root, inside it
    assert _topmost_color(sheet, side([0.95, 0.0, 0.2])) == wing
    assert _dashed_lines(sheet)  # By default, what the fuselage hides is dashed (the stabilizer's root)
    sheet.close()
    sheet = mfg.ThreeView(_tail_through_fuselage(), style=mfg.DrawingStyle(hidden_lines=False)).draw()
    assert _dashed_lines(sheet) == []  # Only what is seen
    sheet.close()


def test_hidden_lines_and_see_through_are_options():
    """By default, dashed lines show the stabilizer's root inside the fuselage; `fill_opacity` composites the fuselage over
    the stabilizer there, in one exact color; a lone wing's far half, behind its near half in the side view, adds none."""
    from aerosandbox.manufacturing.outputs.drawings import _composite

    style = mfg.DrawingStyle(fill_opacity=0.5)
    view = mfg.ThreeView(_tail_through_fuselage(), style=style)
    sheet = view.draw()
    assert _dashed_lines(sheet)
    root = _topmost_color(sheet, view.views["top"]([0.9, 0.05, 0.03]))
    assert root == _composite([style.color("fuselage"), style.color("wing")], 0.5)
    sheet.close()
    lone = asb.Airplane(name="Wing", wings=[_v_tail_airplane().wings[0]])
    sheet = mfg.ThreeView(lone).draw()
    assert _dashed_lines(sheet) == []  # Hidden only by its own solid, in every view
    sheet.close()
    with pytest.raises(ValueError, match="fill_opacity"):
        mfg.DrawingStyle(fill_opacity=0)


def _depth_buffer(scene, px: float) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """The solid nearest at each pixel center (px [mm] apart) of a scene's triangles, and the pixels' centers."""
    uv = scene.uv
    lo, hi = uv.reshape(-1, 2).min(axis=0), uv.reshape(-1, 2).max(axis=0)
    X, Y = onp.meshgrid(*(lo[k] + (onp.arange(int((hi[k] - lo[k]) / px) + 1) + 0.5) * px for k in range(2)))
    depth, body = onp.full(X.shape, -onp.inf), onp.full(X.shape, -1)
    for k, t in enumerate(uv):
        (u0, v0), (u1, v1), (u2, v2) = t
        i0, j0 = onp.maximum(onp.floor((t.min(axis=0) - lo) / px).astype(int), 0)
        i1, j1 = onp.ceil((t.max(axis=0) - lo) / px).astype(int) + 1
        x, y = X[j0:j1, i0:i1], Y[j0:j1, i0:i1]
        det = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
        a = ((x - u0) * (v2 - v0) - (u2 - u0) * (y - v0)) / det
        b = ((u1 - u0) * (y - v0) - (x - u0) * (v1 - v0)) / det
        z = scene.pa[k] * x + scene.pb[k] * y + scene.pc[k]
        nearer = (a >= 0) & (b >= 0) & (a + b <= 1) & (z > depth[j0:j1, i0:i1])
        depth[j0:j1, i0:i1][nearer], body[j0:j1, i0:i1][nearer] = z[nearer], scene.owner[k]
    return body, X, Y


@pytest.mark.parametrize("make", [_tail_through_fuselage, _v_tail_airplane])
def test_each_view_shows_what_a_depth_buffer_does(make):
    """What each solid shows in each view, against a depth buffer of the same triangles at 0.1 mm: at most 0.1% of
    the pixels differ, each within a pixel of an edge between what solids show; and the faces depart from the polygon
    lofts by at most the tolerance at the drawing's scale (0.1 mm on paper)."""
    import shapely

    from aerosandbox.manufacturing.outputs import _visibility as vis
    from aerosandbox.manufacturing.outputs.drawings import _wing_skins

    airplane = make()
    view = mfg.ThreeView(airplane)
    sheet = view.draw()
    sheet.close()
    px = 0.1
    for name, scene in view._scenes.items():
        body, X, Y = _depth_buffer(scene, px)
        exact = onp.full(X.shape, -1)
        for b in range(len(scene.solids)):
            exact[shapely.contains_xy(scene.visible(b), X, Y)] = b
        wrong = exact != body
        assert wrong.sum() <= 1e-3 * (body >= 0).sum(), name
        if wrong.any():
            edges = shapely.union_all([shapely.boundary(scene.visible(b)) for b in range(len(scene.solids))])
            assert shapely.distance(edges, shapely.points(X[wrong], Y[wrong])).max() <= px, name
    mm_per_m = view.views["top"].mm_per_m
    for wing in airplane.wings:
        for points, _ in _wing_skins(wing):
            simple = points[vis._kept(points, vis._SIMPLIFY / mm_per_m)]
            assert vis._warp(vis._refined(simple, (vis.TOLERANCE - vis._SIMPLIFY) / mm_per_m)) * mm_per_m <= \
                vis.TOLERANCE - vis._SIMPLIFY + 1e-12
            a, b = simple, onp.roll(simple, -1, axis=0)  # Each point dropped lies near its section's ring as kept
            for i in range(points.shape[1]):
                p, q, ab = points[:, None, i], a[None, :, i], b[None, :, i] - a[None, :, i]
                t = onp.clip(onp.sum((p - q) * ab, axis=-1) / onp.maximum(onp.sum(ab * ab, axis=-1), 1e-300), 0, 1)
                far = onp.linalg.norm(p - q - t[..., None] * ab, axis=-1).min(axis=1).max()
                assert far * mm_per_m <= vis._SIMPLIFY + 1e-9


def test_a_twisted_loft_is_split_until_its_quads_are_within_the_tolerance():
    """A quad's diagonal departs from the bilinear quad by |p00 + p11 - p10 - p01| / 4: sections are added along the
    rulings (on the loft) until that is within the tolerance."""
    from aerosandbox.manufacturing.outputs._visibility import _refined, _warp

    theta = onp.linspace(0, 2 * onp.pi, 9)[:-1]
    ring = onp.stack([onp.cos(theta), onp.zeros_like(theta), 0.1 * onp.sin(theta)], axis=-1)
    turned = ring @ onp.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float).T + [0, 1, 0]  # 90 degrees about y
    loft = onp.stack([ring, turned], axis=1)
    assert _warp(loft) > 0.1
    refined = _refined(loft, 1e-3)
    assert _warp(refined) <= 1e-3 and onp.allclose(refined[:, [0, -1]], loft)


def test_wing_plan_shows_a_spar_cap_over_the_rib_it_crosses(drawn):
    """On the wing's plan, the spar cap in a rib's notch is seen over the rib, which a fixed order drew over it."""
    from aerosandbox.manufacturing.outputs.drawings import _in_axes, _rib_number, _volumes_of

    plan = drawn["sources"]["plan"]
    sheet = drawn["package"].sheets[drawn["counts"]["three-view"]]
    wing = next(w for w in drawn["airplane"].parts if getattr(w, "name", None) == "Wing")
    volumes = _volumes_of(wing)
    rib = next(v for v in volumes if v.group == "rib" and _rib_number(v.name) == 3)
    cap = max((v for v in volumes if v.group == "spar_cap"), key=lambda v: float(_in_axes(v, v._get_shape().path)[:, 2].max()))
    y = float(onp.mean(rib.mesh()[0][:, 1]))
    path = _in_axes(cap, cap._get_shape().path)
    x, z = (float(onp.interp(y, path[:, 1], path[:, k])) for k in (0, 2))
    style = mfg.DrawingStyle()
    for dx in (-0.001, 0.001):  # Over the rib's notches, either side of the web (the cap is 3 mm wide)
        assert _topmost_color(sheet, plan.view([x + dx, y, z])) == str(style.color("spar_cap")).lower()
    assert _topmost_color(sheet, plan.view([x - 0.01, y, z])) == str(style.color("rib")).lower()


def test_hash_colors_are_as_light_as_the_built_in_kinds():
    """Every color a new kind can get is a light pastel: at least as light as the darkest built-in kind's fill."""
    from matplotlib.colors import to_rgb

    from aerosandbox.manufacturing.outputs.drawings import _HASHED

    def luminance(color: str) -> float:  # WCAG's relative luminance
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    darkest = min(luminance(c) for c in mfg.DrawingStyle.KIND_COLORS.values() if c is not None)
    assert all(luminance(c) >= darkest for c in _HASHED), [(c, luminance(c), darkest) for c in _HASHED]


def _near(pieces: onp.ndarray, line, within: float) -> onp.ndarray:
    """Which pieces (k, 2, 2) [mm] lie, both ends, within `within` [mm] of a shapely geometry."""
    import shapely

    return (shapely.distance(line, shapely.points(pieces[:, 0])) <= within) & (
        shapely.distance(line, shapely.points(pieces[:, 1])) <= within)


def _flat_plate(n: int = 40, camber: float = 0.0) -> asb.Airfoil:
    """A plate of no thickness: its upper and lower points the same, on a parabolic camber line."""
    x = onp.cos(onp.linspace(0, onp.pi, n)) * 0.5 + 0.5
    z = camber * 4 * x * (1 - x)
    return asb.Airfoil(name="flat plate", coordinates=onp.concatenate([onp.stack([x, z], 1),
                                                                       onp.stack([x[::-1][1:], z[::-1][1:]], 1)]))


def _plain_wing(foil, y_root: float = 0.0, name: str = "W", z_tip: float = 0.05) -> asb.Wing:
    return asb.Wing(name=name, symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0.3, y_root, 0], chord=0.3, airfoil=foil),
                                                      asb.WingXSec(xyz_le=[0.4, 0.7, z_tip], chord=0.15, airfoil=foil)])


def _planform(view, wing):
    import shapely

    le, te = wing._compute_points(0.0), wing._compute_points(1.0)
    half = onp.concatenate([le, te[::-1]])
    return shapely.union_all([shapely.Polygon(view(half)), shapely.Polygon(view(half * onp.array([1, -1, 1])))])


def _unlined(scene) -> float:
    """The most [mm] of what one solid shows, in a scene, whose edge has no seen line within 0.02 mm."""
    import shapely

    lines = shapely.union_all(shapely.linestrings(scene.seen)).buffer(0.02) if len(scene.seen) else shapely.Polygon()
    return max((scene.visible(b).boundary.difference(lines).length for b in range(len(scene.solids))), default=0.0)


@pytest.mark.parametrize("y_root, z_tip", [(0.1, 0.0), (0.1, 0.05), (0.1 - 1e-4, 0.05), (0.1 + 1e-4, 0.05)])
def test_a_wing_root_on_a_fuselage_s_flat_side_keeps_the_fuselage_s_fill_and_outline(y_root, z_tip):
    """A box fuselage with a wing's root on its side (or 0.1 mm inside or outside), the wing flat or with dihedral: from
    above, the box is filled and its side's outline, above the wing, is seen along all its length."""
    import shapely

    box = asb.Fuselage(name="Box", xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], width=0.2, height=0.2, shape=50)
                                          for x in (0, 0.2, 0.8, 1.0)])
    wing = _plain_wing(asb.Airfoil("naca0012"), y_root, z_tip=z_tip)
    view = mfg.ThreeView(asb.Airplane(name="Box", wings=[wing], fuselages=[box]))
    sheet = view.draw()
    top = view.views["top"]
    assert _topmost_color(sheet, top([0.5, 0.0, 0.1])) == str(mfg.DrawingStyle().color("fuselage")).lower()
    side = shapely.LineString(top(onp.array([[0.0, 0.1, 0.1], [1.0, 0.1, 0.1]])))
    seen = view._scenes["top"].seen
    along = seen[_near(seen, side, 0.05)]
    assert onp.linalg.norm(along[:, 1] - along[:, 0], axis=1).sum() >= 0.99 * side.length
    sheet.close()


@pytest.mark.parametrize("camber, with_fuselage", [(0.0, True), (0.0, False), (0.08, True), (0.08, False)])
def test_a_flat_plate_wing_draws_only_its_outline(camber, with_fuselage):
    """A wing of zero thickness, whose sides lie on each other, flat or cambered: from above, no line inside its
    planform but the fuselage's; in every view, every edge of what each part shows is drawn; alone, it draws too."""
    import shapely

    wing = _plain_wing(_flat_plate(camber=camber), z_tip=0.05 if camber == 0 else 0.0)
    fuselages = [asb.Fuselage(name="F", xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=r)
                                               for x, r in [(0, 0), (0.1, 0.1), (0.9, 0.1), (1.0, 0)]])]
    view = mfg.ThreeView(asb.Airplane(name="Plate", wings=[wing], fuselages=fuselages if with_fuselage else []))
    sheet = view.draw()
    scene = view._scenes["top"]
    inner = _planform(scene.view, wing).buffer(-0.5)
    if with_fuselage:
        inner = inner.difference(scene.visible(1).buffer(0.5))
    assert not shapely.intersects(inner, shapely.points(scene.seen.mean(axis=1))).any()
    assert len(view._scenes["front"].seen)
    for name, each in view._scenes.items():
        assert _unlined(each) <= 0.05, name
    sheet.close()


def test_degenerate_parts_draw_cleanly():
    """A fuselage of one section (a disc) is filled and outlined by its ring; a fin given as symmetric on the plane of
    symmetry is one solid, filled, with its tip; two equal wings draw as one."""
    import shapely

    style = mfg.DrawingStyle()
    foil = asb.Airfoil("naca0012")
    disc = asb.Airplane(name="Disc", fuselages=[asb.Fuselage(name="One", xsecs=[asb.FuselageXSec(xyz_c=[0, 0, 0], radius=0.1)])])
    view = mfg.ThreeView(disc)
    sheet = view.draw()
    front = view.views["front"]
    ring = shapely.Point(front([0, 0, 0])).buffer(0.1 * front.mm_per_m, quad_segs=64).exterior
    seen = view._scenes["front"].seen
    assert len(seen) and _near(seen, ring, 0.05).all()
    assert _topmost_color(sheet, front([0, 0, 0])) == str(style.color("fuselage")).lower()
    sheet.close()

    fin = asb.Wing(name="Fin", symmetric=True, xsecs=[asb.WingXSec(xyz_le=[0.8, 0, 0], chord=0.2, airfoil=foil),
                                                      asb.WingXSec(xyz_le=[0.9, 0, 0.3], chord=0.1, airfoil=foil)])
    view = mfg.ThreeView(asb.Airplane(name="Fin", wings=[fin]))
    sheet = view.draw()
    side = view.views["side"]
    assert _topmost_color(sheet, side([0.92, 0, 0.15])) == str(style.color("wing")).lower()
    tip = shapely.LineString(side(onp.array([[0.9, 0, 0.3], [1.0, 0, 0.3]])))
    along = view._scenes["side"].seen[_near(view._scenes["side"].seen, tip, 0.1)]
    assert onp.linalg.norm(along[:, 1] - along[:, 0], axis=1).sum() >= 0.9 * tip.length
    sheet.close()

    twins = asb.Airplane(name="Twins", wings=[_plain_wing(foil), _plain_wing(foil, name="W2")])
    view = mfg.ThreeView(twins)
    sheet = view.draw()
    scene = view._scenes["top"]
    outline = _planform(scene.view, twins.wings[0]).boundary
    assert _near(scene.seen, outline, 0.05).all() and _dashed_lines(sheet) == []
    sheet.close()


def test_the_board_plan_draws_hidden_lines_only_when_asked():
    airplane = structured_glider()
    jigs = mfg.jigs.for_structure(airplane, "Wing", cradles_at=[0.75], gauges_at=[0])
    for hidden_lines in (True, False):
        package = mfg.DrawingPackage(airplane, design_id="", style=mfg.DrawingStyle(hidden_lines=hidden_lines))
        board = package.add(mfg.BoardPlan(jigs, wing="Wing"))
        assert any(_dashed_lines(s) for s in board) == hidden_lines  # The rails under the ribs
        package.close()
