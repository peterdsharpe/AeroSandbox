import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as onp  # noqa: E402
import pytest  # noqa: E402

import aerosandbox as asb  # noqa: E402
import aerosandbox.manufacturing as mfg  # noqa: E402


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


@pytest.mark.parametrize("make", [_v_tail_airplane, _engine_out_airplane])
def test_dimensions_equal_the_geometry(make):
    airplane = make()
    view = mfg.ThreeView(airplane)
    sheet = view.draw()
    texts = " | ".join(t.get_text() for t in sheet.ax.texts)
    sheet.close()
    found = {d.name: d for d in view.dimensions}
    assert len(found) == len(view.dimensions), "Each dimension once"
    for d in view.dimensions:  # As written on the sheet
        assert (f"{d.value:.1f}" if d.unit == "mm" else f"{d.value:.2f}") in texts, d
    for wing in airplane.wings:
        name = wing.name
        le = onp.array([x.xyz_le for x in wing.xsecs])
        assert found[f"{name}: root chord"].value == pytest.approx(wing.xsecs[0].chord * 1000, abs=0.05)
        assert found[f"{name}: tip chord"].value == pytest.approx(wing.xsecs[-1].chord * 1000, abs=0.05)
        assert found[f"{name}: MAC"].value == pytest.approx(wing.mean_aerodynamic_chord() * 1000, abs=0.05)
        assert found[f"{name}: MAC leading edge x"].value == pytest.approx(
            wing.aerodynamic_center(chord_fraction=0)[0] * 1000, abs=0.05)
        for i, xsec in enumerate(wing.xsecs):
            assert found[f"{name}: incidence {i}"].value == pytest.approx(xsec.twist_deg, abs=0.005)
        if name == "Fin":
            assert found["Fin: root chord"].view == "side"
            assert found["Fin: span"].view == "side"
            assert found["Fin: span"].value == pytest.approx((le[-1, 2] - le[0, 2]) * 1000, abs=0.05)
            assert "Fin: dihedral 0" not in found
            continue
        assert found[f"{name}: span"].value == pytest.approx(2 * onp.abs(le[:, 1]).max() * 1000, abs=0.05)
        if all(x.twist_deg == 0 for x in wing.xsecs):  # Else the quarter-chord points' y differ from the edges'
            assert found[f"{name}: span"].value == pytest.approx(
                wing.span(type="y", include_centerline_distance=True) * 1000, abs=0.05)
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
    view = mfg.ThreeView(airplane)
    view.draw().close()
    found = {d.name: d for d in view.dimensions}
    assert found["V-tail: span"].value == pytest.approx(300.0) and found["V-tail: span"].view == "top"
    assert found["V-tail: dihedral 0"].value == pytest.approx(50.0, abs=0.005)
    assert found["V-tail: dihedral 0"].view == "front"


def test_cg_and_static_margin():
    airplane = _v_tail_airplane()
    mass = asb.MassProperties(mass=1.0, x_cg=0.05, y_cg=0, z_cg=0.01)
    view = mfg.ThreeView(airplane, mass_props=mass, op_point=asb.OperatingPoint(velocity=12))
    view.draw().close()
    found = {d.name: d for d in view.dimensions}
    assert found["CG x"].value == 50.0
    x_np = asb.AeroBuildup(airplane, asb.OperatingPoint(velocity=12), xyz_ref=[0.05, 0, 0.01]) \
        .run_with_stability_derivatives(alpha=True, beta=False, p=False, q=False, r=False)["x_np"]
    margin = (x_np - 0.05) / airplane.wings[0].mean_aerodynamic_chord() * 100
    assert found["static margin"].value == pytest.approx(margin, abs=0.005)
    assert found["static margin"].unit == "% MAC"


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
        "Test glider", "abc123", 1, 2, "mm, angles in degrees")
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


def test_numbers_only():
    opti = asb.Opti()
    airplane = asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=[0, 0, 0], chord=opti.variable(init_guess=0.2), airfoil=asb.Airfoil("naca0012")),
        asb.WingXSec(xyz_le=[0, 1, 0], chord=0.1, airfoil=asb.Airfoil("naca0012")),
    ])])
    with pytest.raises(TypeError, match=r"sol\(airplane\)"):
        mfg.ThreeView(airplane).draw()
    plt.close("all")
