"""
Tests of `asb.Airplane.from_AVL()`, `asb.Airplane.from_XFLR5()`, and their siblings in
`asb.MassProperties`. The files in `sample_airplanes` were written for these tests.
"""

import re
import shutil
import subprocess
import warnings
from pathlib import Path

import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import pytest

samples = Path(__file__).parent / "sample_airplanes"
inch = 0.0254

requires_avl = pytest.mark.skipif(
    shutil.which("avl") is None, reason="The AVL executable is not on PATH."
)

MINIMAL_AVL = """\
Title
0
0 0 0
1 1 1
0 0 0
SURFACE
Wing
4 1.0 4 1.0
SECTION
0 0 0 1 0
SECTION
0 1 0 1 0
"""


def read_AVL_text(folder: Path, text: str) -> asb.Airplane:
    path = folder / "airplane.avl"
    path.write_text(text)
    return asb.Airplane.from_AVL(path)


def corners(wing: asb.Wing) -> np.ndarray:
    """The leading- and trailing-edge points of all cross-sections; shape (n, 2, 3)."""
    return np.array(
        [
            [wing._compute_xyz_of_WingXSec(i, x_nondim=x, z_nondim=0) for x in (0, 1)]
            for i in range(len(wing.xsecs))
        ]
    )


@pytest.fixture(scope="module")
def trainer() -> tuple[asb.Airplane, str]:
    """The airplane in trainer.avl, and the warning that comes with it."""
    with pytest.warns(UserWarning) as record:
        airplane = asb.Airplane.from_AVL(samples / "trainer.avl")
    assert len(record) == 1
    return airplane, str(record[0].message)


@pytest.fixture(scope="module")
def glider() -> asb.Airplane:
    with pytest.warns(UserWarning) as record:
        airplane = asb.Airplane.from_XFLR5(samples / "glider.xml")
    (message,) = (str(warning.message) for warning in record)
    assert "Line 20: the frames of the body 'Pod'" in message
    assert "Lines 138, 147: the twist and tilt of 'Fins' turn" in message
    return airplane


def test_AVL_geometry(trainer):
    """
    SCALE, TRANSLATE and ANGLE are applied, and Lunit in trainer.mass converts inches to meters.
    """
    airplane, _ = trainer
    assert airplane.name == "Trainer"
    assert np.allclose(airplane.xyz_ref, np.array([2.5, 0, 0.5]) * inch)
    assert np.isclose(airplane.s_ref, 640 * inch**2)
    assert np.isclose(airplane.c_ref, 8 * inch)
    assert np.isclose(airplane.b_ref, 80 * inch)

    wing, stab, fin, other_fin = airplane.wings
    assert [w.name for w in airplane.wings[:3]] == ["Main wing", "Stab", "Fin"]
    assert wing.symmetric and stab.symmetric
    assert np.allclose(
        [xsec.xyz_le for xsec in wing.xsecs],
        np.array([[0.5, 0, 1], [0.9, 20, 2], [1.5, 40, 3]]) * inch,
    )
    assert np.allclose([xsec.chord for xsec in wing.xsecs], np.array([9, 8, 6]) * inch)
    assert np.allclose([xsec.twist_deg for xsec in wing.xsecs], [1.5, 1, -0.5])

    foils = [xsec.airfoil for w in (wing, stab) for xsec in w.xsecs]
    assert [foil.name for foil in foils] == [
        *("Trainer Foil 10%", "Trainer Foil 10%", "naca2412"),
        *("naca0000", "Airfoil of line 71", "naca0000"),
    ]
    assert np.isclose(foils[0].max_camber(), 0.03, atol=1e-3)
    assert np.isclose(foils[4].max_thickness(), 0.08)


def test_AVL_mirrored_surface_away_from_the_centerline(trainer):
    """
    YDUPLICATE about y = 1 inch makes a second fin; its cross-sections are in reversed order, which keeps
    the upper sides of the airfoils where AVL has them.
    """
    fin, other_fin = trainer[0].wings[2:]
    assert not fin.symmetric and not other_fin.symmetric
    mirrored = corners(fin) * np.array([1, -1, 1]) + np.array([0, 2 * inch, 0])
    assert np.allclose(corners(other_fin)[::-1], mirrored)
    assert [len(xsec.control_surfaces) for xsec in other_fin.xsecs] == [1, 0]
    assert other_fin.xsecs[0].control_surfaces[0].name == "rudder (mirrored)"


def test_AVL_control_surfaces(trainer):
    """A control surface goes from one section to the next one if both have its CONTROL keyword."""
    airplane, _ = trainer
    names = [
        [[surface.name for surface in xsec.control_surfaces] for xsec in wing.xsecs]
        for wing in airplane.wings[:3]
    ]
    assert names == [
        [["flap"], ["aileron"], []],
        [["elevator"], ["elevator"], []],
        [["rudder"], []],
    ]
    flap = airplane.wings[0].xsecs[0].control_surfaces[0]
    aileron = airplane.wings[0].xsecs[1].control_surfaces[0]
    elevator = airplane.wings[1].xsecs[1].control_surfaces[0]
    assert flap.symmetric and not aileron.symmetric
    assert flap.hinge_point == 0.75 and flap.deflection_deg == 0
    assert np.isclose(elevator.hinge_point, 0.55)  # From 0.6 to 0.5


def test_AVL_options(trainer):
    """What only AVL uses goes to `asb.AVL`, and so into the file that it writes."""
    airplane, _ = trainer
    wing, stab = airplane.wings[:2]
    options = wing.analysis_specific_options[asb.AVL]
    assert options["component"] == 1
    assert (options["chordwise_resolution"], options["spanwise_spacing"]) == (10, -1.1)
    assert not stab.analysis_specific_options[asb.AVL]["wing_level_spanwise_spacing"]
    xsec_options = wing.xsecs[0].analysis_specific_options[asb.AVL]
    assert xsec_options["cl_alpha_factor"] == 1.09
    assert xsec_options["drag_polar"] == dict(  # Sorted by CL, like in AVL
        CL1=-0.4, CD1=0.018, CL2=0.3, CD2=0.007, CL3=1.2, CD3=0.02
    )

    text = asb.AVL(airplane, op_point=None).write_avl()
    assert "\n10   1   16   -1.1\n" in text
    assert "\n0.012\n" in text
    assert "\n-0.4 0.018 0.3 0.007 1.2 0.02\n" in text


def test_AVL_body(trainer):
    (body,) = trainer[0].fuselages
    assert body.name == "Pod"
    assert np.isclose(body.length(), 30 * inch)
    assert np.allclose(body.xsecs[0].xyz_c, np.array([-6, 0, -1]) * inch)
    assert np.allclose(
        [xsec.width / 2 for xsec in body.xsecs], np.array([0, 1, 1.5, 1, 0]) * inch
    )


# A tailless airplane with two booms, and with things that AeroSandbox reads differently or not at all
TWIN_BOOM_AVL = """\
Twin boom
0.0
0  0  0
1.0  0.5  2.0
0.1  0.0  0.0
SURFACE
Wing
8  1.0  12  -2.0
YDUPLICATE
0.0
SECTION
0  0  0  0.5  2
CLAF
2.5
CONTROL
flap  1.0  0.7  0 0 0  1
SECTION
0  0.4  0  0.5  2
CONTROL
flap  0.5  0.7  0 0 0  1
CONTROL
aileron  1.0  0.75  0 0 0  -2
CONTROL
aileron  1.0  0.8  0 0 0  -2
CONTROL
slat  1.0  -0.15  0 0 0  1
SECTION
0  1  0  0.5  2
CONTROL
aileron  1.0  0.8  0 0 0  -2
CONTROL
slat  1.0  -0.15  0 0 0  1
SURFACE
All-moving tail
4  1.0  4  1.0
NOLOAD
NOWAKE
YDUPLICATE
0.0
SECTION
2  0  0  0.2  0
CLAF
0.95
CONTROL
pitch  1.0  0.0  0 1 0  1
SECTION
2  0.4  0  0.2  0
CONTROL
pitch  1.0  0.0  0 1 0  1
BODY
Boom
10  1.0
YDUPLICATE
0.0
SCALE
2.0  1.0  1.0
TRANSLATE
0.2  0.4  0.1
BFILE 0.25 0.75
boom.dat
BODY
Without a file
10  1.0
BODY
Pod
10  1.0
YDUPLICATE
0.0
BFILE
boom.dat
"""


def write_boom_dat(folder: Path) -> None:
    """Write a body with a diameter of 0.1, a length of 1, flat ends, and points at different x on its two sides."""
    x_top, x_bottom = [1, 0.8, 0.5, 0.2, 0], [0, 0.4, 1]
    points = [(x, 0.05) for x in x_top] + [(x, -0.05) for x in x_bottom]
    text = "\n".join(["Boom", *[f"{x} {y}" for x, y in points]])
    (folder / "boom.dat").write_text(text)


def test_AVL_file_that_is_read_differently(tmp_path):
    """The rest of what AVL files can have, and the lines that the warning gives for it."""
    write_boom_dat(tmp_path)
    with pytest.warns(UserWarning) as record:
        airplane = read_AVL_text(tmp_path, TWIN_BOOM_AVL)
    (message,) = [str(warning.message) for warning in record]

    lines = TWIN_BOOM_AVL.splitlines()
    for text, note in [
        ("2.5", "takes CLAF = 1 instead of 2.5"),
        ("flap  1.0", "the gain of 'flap' varies"),
        ("aileron  1.0  0.8", "takes only the last CONTROL 'aileron'"),
        ("aileron  1.0  0.8", "the mirrored 'aileron' deflects -2 times as much"),
        ("NOLOAD", "only `asb.AVL` knows NOLOAD"),
        ("NOWAKE", "only `asb.AVL` knows NOWAKE"),
        ("Without a file", "ignores this BODY without a BFILE"),
        ("Pod", "the body 'Pod' lies in its mirror plane"),
    ]:
        number = next(i for i, line in enumerate(lines, 1) if line.startswith(text))
        pattern = (
            rf"Lines? (\d+, )*({number}|{number - 1})(, \d+)*: .*{re.escape(note)}"
        )
        assert re.search(pattern, message), (note, message)
    assert message.count("\n") == 8

    wing, tail = airplane.wings
    flap, aileron, slat = [
        surface for xsec in wing.xsecs for surface in xsec.control_surfaces
    ]
    assert (flap.name, flap.hinge_point, flap.trailing_edge) == ("flap", 0.7, True)
    assert (aileron.name, aileron.hinge_point) == ("aileron", 0.8)
    assert not aileron.symmetric
    assert (slat.name, slat.hinge_point, slat.trailing_edge) == ("slat", 0.15, False)
    assert [
        xsec.analysis_specific_options[asb.AVL]["cl_alpha_factor"]
        for xsec in (wing.xsecs[0], tail.xsecs[0])
    ] == [1, 0.95]
    (pitch,) = tail.xsecs[0].control_surfaces  # The whole tail moves
    assert (pitch.hinge_point, pitch.trailing_edge, pitch.symmetric) == (0, True, True)

    # The boom is twice as long as in its file, of which it has the middle half
    boom, mirrored_boom, pod = airplane.fuselages
    assert [body.name for body in airplane.fuselages] == [
        "Boom",
        "Boom (mirrored)",
        "Pod",
    ]
    assert np.allclose(mirrored_boom.xsecs[0].xyz_c, [0.2 + 2 * 0.25, -0.4, 0.1])
    assert np.allclose(mirrored_boom.xsecs[-1].xyz_c, [0.2 + 2 * 0.75, -0.4, 0.1])
    for body in airplane.fuselages:
        assert np.isclose(body.volume(), np.pi / 4 * 0.1**2 * 1)

    text = asb.AVL(airplane, op_point=None).write_avl()
    assert text.count("NOLOAD") == text.count("NOWAKE") == 1
    assert "\n8   1.0   12   -2.0\n" in text or "\n8   1   12   -2\n" in text


def test_AVL_mirrored_body(tmp_path):
    """YDUPLICATE makes a second body on the other side, and leaves the first one where it is."""
    write_boom_dat(tmp_path)
    with pytest.warns(UserWarning):
        boom, mirrored_boom, _ = read_AVL_text(tmp_path, TWIN_BOOM_AVL).fuselages
    assert mirrored_boom.xsecs[0].xyz_c[1] == -0.4
    assert boom.xsecs[0].xyz_c[1] == 0.4


def test_AVL_warning_has_all_that_is_different(trainer):
    """Nothing is dropped in silence: the warning gives it with its line numbers."""
    _, message = trainer
    lines = (samples / "trainer.avl").read_text().splitlines()
    for number, text, expected in [
        (46, "aileron", "one unit of AVL's control variable 'aileron' deflects"),
        (78, "elevator", "the x/c of the hinge of 'elevator' varies"),
        (80, "incidence", "the DESIGN variable 'incidence' is not read"),
        (87, "Surface", "'Fin' becomes two wings"),
    ]:
        assert lines[number - 1].lower().startswith(text.lower())
        assert re.search(rf"Lines? (\d+, )*{number}(, \d+)*: {expected}", message)
    assert message.count("\n") == 4


@pytest.mark.parametrize(
    "old, new, error",
    [
        ("0 1 0 1 0", "0 1 0 one 0", "line 12: expected 5 number"),
        ("0 0 0\n1 1 1", "-1 0 0\n1 1 1", "line 3: AeroSandbox has no antisymmetric"),
        ("SECTION\n0 1 0 1 0\n", "", "line 6: a SURFACE needs at least two"),
        ("SURFACE\nWing\n4 1.0 4 1.0\n", "", "line 6: 'SECTION' must come after"),
        ("4 1.0 4 1.0", "4 1.0", "line 10: Nspan and Sspace must be given"),
        ("0 1 0 1 0\n", "0 1 0 1 0\nNACA\n23012", "line 14: .* not NACA 23012"),
        ("0 1 0 1 0\n", "0 1 0 1 0\nAFILE\nx-1.dat", "line 14: there is no airfoil"),
        ("0 1 0 1 0\n", "0 1 0 1 0\nCLAF", "the file ends too early"),
        ("0 1 0 1 0\n", "0 1 0 1 0\nAIRF\n0 0\n1 0", "fewer than 3 points"),
        (
            "SECTION\n0 0",
            "BODY\nPod\n4 1\nBFIL\nx-1.dat\nSECTION\n0 0",
            "line 13: there is no '.*x-1.dat'",
        ),
    ],
)
def test_AVL_errors_have_line_numbers(tmp_path, old, new, error):
    assert old in MINIMAL_AVL
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        read_AVL_text(tmp_path, MINIMAL_AVL.replace(old, new))


@pytest.mark.parametrize(
    "old, new, warning",
    [
        ("Title\n0\n", "Title\n0.3\n", "Line 2: the Mach number"),
        ("0 0 0\n1 1 1", "0 1 -2\n1 1 1", "Line 3: .*ground_effect_height=-2"),
        ("0 0 0\n1 1 1", "1 0 0\n1 1 1", "Line 3: iYsym = 1"),
        ("SECTION\n0 0", "NOLOAD\nSECTION\n0 0", "Line 9: only `asb.AVL` knows NOLOAD"),
        ("SECTION\n0 0", "Hello\nSECTION\n0 0", "Line 9: ignored .*'Hello'"),
        ("0 1 0 1 0\n", "0 1 0 1 0\nAFILE\nag35.dat", "Line 14: there is no file"),
        ("0 1 0 1 0\n", "0 1 0 1 0\nCONTROL\nflap 1 .7", "Line 14: .* no effect"),
    ],
)
def test_AVL_warnings_have_line_numbers(tmp_path, old, new, warning):
    assert old in MINIMAL_AVL
    with pytest.warns(UserWarning, match=warning):
        airplane = read_AVL_text(tmp_path, MINIMAL_AVL.replace(old, new))
    assert airplane.wings[0].symmetric == ("iYsym" in warning)


def test_AVL_control_axis(tmp_path):
    """
    A CONTROL turns about its axis (XYZhvec) by the right-hand rule. If the axis points inboard, a
    positive control variable moves the trailing edge up.
    """
    for axis, gain, deflection in [("0 0 0", 2, 2), ("0 1 0", 2, 2), ("0 -1 0", 2, -2)]:
        control = f"CONTROL\ndeflections_0_0 {gain} 0.7 {axis} 1\n"
        text = MINIMAL_AVL.replace(" 0 1 0\n", f" 0 1 0\n{control}")
        airplane = read_AVL_text(tmp_path, text)
        # Files written by AeroSandbox have the deflections as gains
        assert (
            airplane.wings[0].xsecs[0].control_surfaces[0].deflection_deg == deflection
        )

    with pytest.warns(UserWarning, match="45 degrees from the axis"):
        read_AVL_text(tmp_path, text.replace("0 -1 0", "1 1 0"))


@pytest.mark.parametrize("x_max", [1.0, 1.5])  # AVL limits the range to 0 to 1
def test_AVL_airfoil_range(tmp_path, x_max):
    """
    An airfoil file with a range of x/c gives the surface that part of the airfoil, with its slope: here
    the rear 40% of a NACA 4412, where the camber line falls from 0.0356 to 0.
    """
    asb.Airfoil("naca4412").write_dat(tmp_path / "foil.dat")
    with pytest.warns(UserWarning, match="only a part of an airfoil"):
        airplane = read_AVL_text(
            tmp_path,
            MINIMAL_AVL.replace(
                "0 0 0 1 0\n", f"0 0 0 1 0\nAFIL 0.6 {x_max}\nfoil.dat\n"
            ),
        )
    camber = airplane.wings[0].xsecs[0].airfoil.local_camber(np.array([0, 0.5, 1]))
    x = np.array([0.6, 0.8, 1])
    exact = 0.04 / 0.36 * (0.2 + 0.8 * x - x**2)
    assert np.allclose(camber, exact / 0.4, atol=2e-3)

    # The thickness is that of a NACA 0012 there, but the nose is rounded over the first 5%
    foil = airplane.wings[0].xsecs[0].airfoil
    thickness = asb.Airfoil("naca0012").local_thickness(np.array([0.62, 0.8, 0.96]))
    assert np.allclose(
        foil.local_thickness(np.array([0.05, 0.5, 0.9])), thickness / 0.4, rtol=0.02
    )
    assert foil.local_thickness(0) == 0
    assert np.isclose(
        foil.local_thickness(0.025) / foil.local_thickness(0.05), 0.75**0.5, rtol=0.05
    )


def make_airplane() -> asb.Airplane:
    """An airplane with a flap, ailerons, a slat, winglets, twin fins, and a fuselage."""
    airfoil = asb.Airfoil("naca2412")

    def xsec(xyz_le, chord, twist, *control_surfaces):
        return asb.WingXSec(
            xyz_le,
            chord,
            twist_deg=twist,
            airfoil=airfoil,
            control_surfaces=list(control_surfaces),
        )

    return asb.Airplane(
        name="Round trip",
        xyz_ref=[0.3, 0, 0.1],
        wings=[
            asb.Wing(
                name="Wing",
                symmetric=True,
                xsecs=[
                    xsec(
                        [0, 0, 0],
                        1,
                        3,
                        asb.ControlSurface(
                            "Flap", True, deflection_deg=10, hinge_point=0.75
                        ),
                    ),
                    xsec(
                        [0.2, 2, 0.2],
                        0.8,
                        1,
                        asb.ControlSurface(
                            "Aileron", False, deflection_deg=-4, hinge_point=0.8
                        ),
                        asb.ControlSurface(
                            "Slat",
                            True,
                            deflection_deg=5,
                            hinge_point=0.15,
                            trailing_edge=False,
                        ),
                    ),
                    xsec([0.5, 3, 0.5], 0.5, -1),
                    xsec([0.8, 3.1, 1.1], 0.3, 0),
                ],
            ),
            asb.Wing(
                name="Fins",
                symmetric=True,
                xsecs=[
                    xsec(
                        [4, 1, 0],
                        0.5,
                        2,
                        asb.ControlSurface(
                            "Rudder", False, deflection_deg=5, hinge_point=0.6
                        ),
                    ),
                    xsec([4.2, 1.2, 0.7], 0.3, 1),
                ],
            ),
        ],
        fuselages=[
            asb.Fuselage(
                name="Fuselage",
                xsecs=[  # With a flat nose
                    asb.FuselageXSec([-1, 0, 0], radius=0),
                    asb.FuselageXSec([-1, 0, 0], radius=0.1),
                    asb.FuselageXSec([1, 0, 0.1], radius=0.3),
                    asb.FuselageXSec([4, 0, 0.2], radius=0.05),
                ],
            )
        ],
    )


def test_AVL_round_trip(tmp_path):
    """What AeroSandbox writes, it reads again, and without a warning."""
    airplane = make_airplane()
    airplane.export_AVL(tmp_path / "airplane.avl")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = asb.Airplane.from_AVL(tmp_path / "airplane.avl")

    for attribute in ("s_ref", "c_ref", "b_ref", "xyz_ref"):
        assert np.allclose(getattr(result, attribute), getattr(airplane, attribute))
    for old, new in zip(airplane.wings, result.wings, strict=True):
        assert (new.name, new.symmetric) == (old.name, old.symmetric)
        assert np.allclose(corners(new), corners(old))
        for old_xsec, new_xsec in zip(old.xsecs, new.xsecs, strict=True):
            assert new_xsec.airfoil.jaccard_similarity(old_xsec.airfoil) > 0.99
            for old_surface, new_surface in zip(
                old_xsec.control_surfaces, new_xsec.control_surfaces, strict=True
            ):
                assert new_surface.name == old_surface.name
                for attribute in (
                    *("symmetric", "deflection_deg", "hinge_point"),
                    "trailing_edge",
                ):
                    assert getattr(new_surface, attribute) == pytest.approx(
                        getattr(old_surface, attribute)
                    )
    old, new = airplane.fuselages[0], result.fuselages[0]
    assert len(new.xsecs) == len(old.xsecs)
    assert np.isclose(new.volume(), old.volume(), rtol=1e-3)
    for old_xsec, new_xsec in zip(old.xsecs, new.xsecs):  # Also at the flat nose
        assert np.allclose(new_xsec.xyz_c, old_xsec.xyz_c)
        assert np.isclose(new_xsec.width, old_xsec.width, atol=1e-6)


def test_AVL_export_of_controls(tmp_path):
    """
    In an exported file, controls work and have their names, and a flap over two sections is one control. Before, the gain
    of each was its deflection, so that those without one did nothing in AVL. AVL applies a control between two
    neighboring sections if both have it, and reads only one of each name.
    """

    def flap(hinge_point=0.7, **kwargs):
        return asb.ControlSurface("Inner flap", hinge_point=hinge_point, **kwargs)

    long_names = ["left outboard aileron", "left outboard airbrake"]
    surfaces = [
        *([flap()], [flap(deflection_deg=10)], [flap(0.8)], [], [flap()]),
        *([asb.ControlSurface(name, symmetric=False, deflection_limits_deg=(-25, 15))] for name in long_names),
        [],
    ]
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, y, 0],
                chord=1,
                airfoil=asb.Airfoil("naca0012"),
                control_surfaces=surfs,
            )
            for y, surfs in enumerate(surfaces)
        ],
    )
    airplane = asb.Airplane(wings=[wing])
    airplane.export_AVL(tmp_path / "airplane.avl")

    text = (tmp_path / "airplane.avl").read_text()
    sections = [
        {line.split()[0]: line.split()[1:3] for line in re.findall(".* # defl.*", s)}
        for s in text.split("\nSECTION\n")[1:]
    ]
    applied = [
        {name: card for name, card in inner.items() if name in outer}
        for inner, outer in zip(sections[:-1], sections[1:])
    ]
    assert applied == [
        *[{"Inner_flap": ["1", "0.7"]}] * 2,
        {"Inner_flap_2": ["1", "0.8"]},
        {},
        {"Inner_flap": ["1", "0.7"]},
        {"left_outboard_a": ["1", "0.75"]},
        {"left_outboard_2": ["1", "0.75"]},
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = asb.Airplane.from_AVL(tmp_path / "airplane.avl").wings[0]
    for old, new in zip(wing.xsecs, result.xsecs, strict=True):
        assert new.control_surfaces == old.control_surfaces

    # Limits in the comment that are not a least and a greater number are a note, and unknown
    for bad in ["15,-25", "up,down", "-25,15,3", "nan,15"]:
        (tmp_path / "bad.avl").write_text(text.replace("limits=-25,15", f"limits={bad}"))
        with pytest.warns(UserWarning, match=f"'left outboard aileron' in its comment, '{re.escape(bad)}'"):
            read = asb.Airplane.from_AVL(tmp_path / "bad.avl").wings[0]
        surface = read.xsecs[5].control_surfaces[0]
        assert (surface.name, surface.deflection_limits_deg) == ("left outboard aileron", None)
    # So is a deflection that is not a number: 0
    for bad, shown, limits in [("up limits=", "up", (-25, 15)), ("nan limits=", "nan", (-25, 15)), ("5limits=", "5limits=-25,15", None)]:
        (tmp_path / "bad.avl").write_text(text.replace("deflection=0 limits=", f"deflection={bad}"))
        with pytest.warns(UserWarning, match=f"the deflection of 'left outboard aileron' in its comment, '{shown}'"):
            read = asb.Airplane.from_AVL(tmp_path / "bad.avl").wings[0]
        surface = read.xsecs[5].control_surfaces[0]
        assert (surface.name, surface.deflection_deg, surface.deflection_limits_deg) == ("left outboard aileron", 0, limits)


def test_AVL_export_without_fuselages(tmp_path):
    airplane = make_airplane()
    airplane.export_AVL(tmp_path / "airplane.avl", include_fuselages=False)
    assert "BODY" not in (tmp_path / "airplane.avl").read_text()
    assert len(list(tmp_path.glob("*.fuse*"))) == 0
    assert len(airplane.fuselages) == 1  # Not changed

    # Also of a tree: a pod on the wing, and a tail in a group
    pod = asb.Fuselage(xsecs=airplane.fuselages[0].copy().xsecs, frame=asb.Frame([0, 0, -0.1], on=asb.On(0.5, 0.2)))
    wing = asb.Wing(symmetric=True, xsecs=airplane.wings[0].copy().xsecs, parts=[pod])
    tree = asb.Airplane(parts=[wing, asb.Group("tail", frame=asb.Frame([3, 0, 0]), parts=[airplane.wings[1].copy()])])
    tree.export_AVL(tmp_path / "tree.avl", include_fuselages=False)
    read = asb.Airplane.from_AVL(tmp_path / "tree.avl")
    assert read.fuselages == () and read.wings[1].xsecs[0].xyz_le == pytest.approx(tree.wings[1].xsecs[0].xyz_le)


def run_AVL(folder: Path, name: str) -> dict[str, float]:
    """Run AVL on a file in `folder`, at an angle of attack, a sideslip angle, and a roll rate."""
    keys = ["plop", "g", "", "oper", "a a 3", "b b 2", "r r 0.03", "x", "st"]
    subprocess.run(
        ["avl", name],
        input="\n".join([*keys, f"{name}.txt", "", "", "quit", ""]),
        text=True,
        cwd=folder,
        stdout=subprocess.DEVNULL,
        timeout=120,
    )
    return asb.AVL._parse_unformatted_data_output(
        (folder / f"{name}.txt").read_text(), data_identifier=" =", overwrite=False
    )


@requires_avl
def test_AVL_results_agree_with_the_original_file(tmp_path, trainer):
    """
    AVL gives the same results for trainer.avl and for the airplane that AeroSandbox reads from it and
    writes back. (AeroSandbox moves the hinge of the elevator, so this is without deflections.)
    """
    for file in samples.iterdir():
        if file.suffix != ".mass":  # AVL would load it
            shutil.copy(file, tmp_path)
    trainer[0].export_AVL(tmp_path / "again.avl")

    original, again = run_AVL(tmp_path, "trainer.avl"), run_AVL(tmp_path, "again.avl")
    for key in ("CLtot", "Cmtot", "CYtot", "Cltot", "Cntot", "CDind", "CDvis"):
        assert again[key] == pytest.approx(original[key], rel=5e-3, abs=2e-5), key


@requires_avl
@pytest.mark.parametrize("name", ["naca0012", "naca4412"])
@pytest.mark.parametrize("x_range", ["0.1 1.0", "0.3 1.0", "0.6 1.0", "0.3 0.7"])
def test_AVL_results_agree_for_part_of_an_airfoil(tmp_path, name, x_range):
    """
    The same for surfaces that have only a part of an airfoil (such as a flap of its own). Its front is
    blunt, and AVL needs a round one to find the leading edge. (Before, CL was wrong by up to 3 times.)
    """
    asb.Airfoil(name).repanel(80).write_dat(tmp_path / "foil.dat")
    text = MINIMAL_AVL.replace("4 1.0 4 1.0", "8 1.0 12 1.0\nYDUPLICATE\n0")
    text = text.replace(" 1 0\n", f" 1 0\nAFILE {x_range}\nfoil.dat\n")
    read_AVL_text(tmp_path, text).export_AVL(tmp_path / "again.avl")

    original, again = run_AVL(tmp_path, "airplane.avl"), run_AVL(tmp_path, "again.avl")
    assert again["CLtot"] == pytest.approx(original["CLtot"], rel=1e-2)
    assert again["Cmtot"] == pytest.approx(original["Cmtot"], rel=1e-2)


def test_AVL_mass():
    """
    The items of trainer.mass are added up by hand here. The multipliers (*) and addends (+) apply to
    the lines after them, and AVL's products of inertia have the opposite sign.
    """
    gram = 1e-3
    expected = (
        asb.MassProperties(400 * gram, 4 * inch, 0, 2 * inch)
        + asb.MassProperties(60 * gram, 32 * inch, 0, 2 * inch)
        + asb.MassProperties(300 * gram, -5 * inch, 0, 0)
    )
    own_inertia = np.array([6.2e4, 3e3, 6.3e4]) * gram * inch**2
    expected.Ixx += own_inertia[0]
    expected.Iyy += own_inertia[1]
    expected.Izz += own_inertia[2]
    assert asb.MassProperties.from_AVL(samples / "trainer.mass").allclose(expected)


def test_AVL_mass_round_trip(tmp_path):
    mass_props = asb.MassProperties(
        3, 0.3, 0.01, 0.05, 2, 4, 5, Ixy=0.3, Iyz=0.1, Ixz=0.2
    )
    mass_props.export_AVL_mass_file(tmp_path / "airplane.mass")
    assert asb.MassProperties.from_AVL(tmp_path / "airplane.mass").allclose(mass_props)


def test_AVL_mass_units(tmp_path):
    """Units can also be given by their names. A density other than that at sea level is not read."""
    path = tmp_path / "airplane.mass"
    path.write_text(
        "Lunit = 1.0 ft\nMunit = 1.0 slug\nTunit = 1.0 s\ng = 32.18\nrho = 0.001\n2 10 0 0\n"
    )
    with pytest.warns(UserWarning, match=r"Line 5: rho = 0\.515") as record:
        mass_props = asb.MassProperties.from_AVL(path)
    assert "Line 4" not in str(record[0].message)
    assert np.isclose(mass_props.mass, 2 * 14.59390)
    assert np.isclose(mass_props.x_cg, 3.048)

    path.write_text("Lunit = 1 furlong\n1 0 0 0")
    error = r"line 1: the unit 'furlong' is not known\. Use one of: m, cm, mm, ft, in,"
    with pytest.raises(ValueError, match=error):
        asb.MassProperties.from_AVL(path)

    path.write_text("no masses here")
    with pytest.raises(ValueError, match="has no masses"):
        asb.MassProperties.from_AVL(path)

    # The unit of length also matters for the airplane; like AVL, only "Lunit" is understood
    path.write_text("LUNIT = 0.0254 m\n1 0 0 0")
    with pytest.warns(UserWarning, match="Line 1: ignored, .* 'LUNIT = 0.0254 m'"):
        assert read_AVL_text(tmp_path, MINIMAL_AVL).b_ref == 1


def test_XFLR5_wing(glider):
    """
    XFLR5 chains flat panels along the span, each of them turned by its dihedral, and twists each
    section about its quarter-chord point (`Wing::createSurfaces()` and `Surface::setTwist()` in the
    source code of XFLR5 v6).
    """
    wing = glider.wings[
        0
    ]  # The main wing comes first, though it is not the first in the file
    assert wing.name == "Wing" and wing.symmetric
    assert np.allclose([xsec.chord for xsec in wing.xsecs], [0.2, 0.18, 0.11])
    # At the root, the axis of the twist is the y-axis, whatever the dihedral
    root_twist = np.arctan2d(np.sind(2) * np.cosd(3), np.cosd(2))
    assert np.allclose([xsec.twist_deg for xsec in wing.xsecs], [root_twist, 1, -1])
    # The names are not those of the files; the second one is the title in "trainer foil.dat"
    assert [x.airfoil.name for x in wing.xsecs] == ["Clark Y"] * 2 + [
        "Trainer Foil 10%"
    ]

    quarter_chords = 0.75 * corners(wing)[:, 0] + 0.25 * corners(wing)[:, 1]
    y = np.array([0, 0.6 * np.cosd(3), 0.6 * np.cosd(3) + 0.4 * np.cosd(12)])
    z = np.array([0, 0.6 * np.sind(3), 0.6 * np.sind(3) + 0.4 * np.sind(12)]) + 0.03
    x = np.array([0, 0.01, 0.06]) + np.array([0.2, 0.18, 0.11]) / 4
    assert np.allclose(quarter_chords, np.stack([x, y, z], axis=1), atol=1e-5)


def test_XFLR5_tilt_and_twin_fins(glider):
    """
    The tail is tilted by -2 degrees about the leading edge of its root. The fins are the panels of a
    wing, turned upright; their negative dihedral leans them outboard, and their tilt is a toe angle.
    (`Wing::createSurfaces()` in the source code of XFLR5 v6)
    """
    tail, fins = glider.wings[1:]
    tilt = np.rotation_matrix_3D(np.radians(-2), "y")
    flat = np.array([[[0, 0, 0], [0.12, 0, 0]], [[0.02, 0.25, 0], [0.12, 0.25, 0]]])
    assert np.allclose(
        corners(tail), flat @ tilt.T + np.array([0.7, 0, 0.02]), atol=2e-5
    )

    assert fins.symmetric
    toe = np.rotation_matrix_3D(np.radians(-1), "z")
    y, z = 0.15 * np.sind(10), 0.15 * np.cosd(10)
    upright = np.array([[[0, 0, 0], [0.1, 0, 0]], [[0.03, y, z], [0.1, y, z]]])
    assert np.allclose(
        corners(fins), upright @ toe.T + np.array([0.72, 0.25, 0.02]), atol=3e-4
    )


@pytest.mark.parametrize("is_mirrored", [False, True])
def test_XFLR5_single_fin(tmp_path, is_mirrored):
    """
    A single fin is the left half of a wing, turned upright, so the upper side of its airfoil is on the
    right. With `isSymFin`, it is mirrored about its root.
    """
    text = (samples / "glider.xml").read_text()
    text = text.replace("<isDoubleFin>true", "<isDoubleFin>false").replace(
        "NACA 0009", "NACA 4409"
    )
    text = text.replace("Trainer Foil 10%", "sd7037")
    text = text.replace("<Tilt_angle>  1.000", "<Tilt_angle>  0.000")
    text = text.replace("<Position>        720,         250,", "<Position>720, 0,")
    if is_mirrored:
        fin_start = text.index("<Name>Fins")
        text = text[:fin_start] + text[fin_start:].replace(
            "<isSymFin>false", "<isSymFin>true"
        )
    path = tmp_path / "glider.xml"
    path.write_text(text)
    with pytest.warns(UserWarning):
        fins = asb.Airplane.from_XFLR5(path).wings[2:]
    assert len(fins) == (2 if is_mirrored else 1)
    for fin, direction in zip(fins, (1, -1)):
        assert not fin.symmetric
        root, tip = (fin._compute_xyz_of_WingXSec(i, 0.4, 0) for i in (0, 1))
        assert np.isclose(tip[2] - root[2], direction * 0.15 * np.cosd(10), atol=1e-4)
        # The camber is towards the right
        camber = fin.xsecs[0].airfoil.local_camber(np.array([0.4]))[0]
        towards_top = fin._compute_xyz_of_WingXSec(0, 0.4, 1) - root
        assert np.sign(camber * towards_top[1]) == 1


def test_XFLR5_body(glider):
    """The middle frame is a rectangle of 60 mm by 60 mm, with its center at z = 10 mm."""
    (body,) = glider.fuselages
    assert np.allclose(body.xsecs[1].xyz_c, [0.05, 0, 0.01])
    assert np.isclose(body.xsecs[1].width, 0.06)
    assert np.isclose(body.xsecs[1].height, 0.06)
    assert np.isclose(body.xsecs[1].xsec_area(), 0.06**2, rtol=0.02)


def test_XFLR5_mass(glider, tmp_path):
    """
    The masses are those of the battery, the servo (in the coordinates of its wing), the wing and the
    body. A wing's own mass is spread over its volume.
    """
    mass_props = asb.MassProperties.from_XFLR5(samples / "glider.xml")
    assert np.isclose(mass_props.mass, 0.2 + 0.01 + 0.3 + 0.1)
    assert np.isclose(mass_props.y_cg, 0.01 * 0.3 / 0.61)
    assert np.allclose(glider.xyz_ref, mass_props.xyz_cg)

    ### Only a straight wing: compare with a uniform rod along the span
    text = (samples / "glider.xml").read_text()
    text = re.sub(
        r"(<Point_Mass>.*?</Point_Mass>|<body>.*?</body>)", "", text, flags=re.S
    )
    text = re.sub(r"<(Dihedral|Twist|xOffset)>[^<]*<", r"<\1>0<", text)
    text = re.sub(r"<Chord>[^<]*<", "<Chord>100<", text)
    text = re.sub(r">(Clark Y|Trainer Foil 10%)<", ">NACA 0012<", text)
    path = tmp_path / "wing.xml"
    path.write_text(text)
    mass_props = asb.MassProperties.from_XFLR5(path)
    assert np.isclose(mass_props.mass, 0.3)
    assert np.isclose(mass_props.Ixx, 0.3 * 2**2 / 12, rtol=1e-3)
    centroid = asb.Airfoil("naca0012").centroid()
    assert np.allclose(mass_props.xyz_cg, [0.1 * centroid[0], 0, 0.03], atol=1e-6)


@pytest.mark.parametrize(
    "n_points, area, shape", [(91, np.pi, 2), (3, 2, 1)], ids=["round", "diamond"]
)
def test_XFLR5_tube(tmp_path, n_points, area, shape):
    """
    A tube with a radius of 0.1 m and a length of 1 m, in centimeters. XFLR5 spreads the mass of a body along its top,
    bottom and sides, so its inertia is that of a thin round tube: m r^2, and m (r^2 / 2 + L^2 / 12).
    """
    angles = np.linspace(-90, 90, n_points)
    frames = "".join(
        f"<frame><Position>{x}, 0, 0</Position>"
        + "".join(
            f"<point>{x}, {10 * np.cosd(a)}, {10 * np.sind(a)}</point>" for a in angles
        )
        + "</frame>"
        for x in (0, 100)
    )
    path = tmp_path / "tube.xml"
    path.write_text(
        "<explane><Units><length_unit_to_meter>0.01</length_unit_to_meter></Units><Plane><Name>Tube</Name>"
        "<body><Name>Tube</Name><Position>20, 0, 5</Position><Inertia><Volume_Mass>2</Volume_Mass></Inertia>"
        f"{frames}</body></Plane></explane>"
    )
    with pytest.warns(UserWarning, match="superellipses"):
        airplane = asb.Airplane.from_XFLR5(path)
    (tube,) = airplane.fuselages
    assert np.isclose(tube.volume(), area * 0.1**2, rtol=1e-3)
    assert np.allclose([xsec.shape for xsec in tube.xsecs], shape, atol=0.01)

    mass_props = asb.MassProperties.from_XFLR5(path)
    assert np.allclose(mass_props.xyz_cg, [0.7, 0, 0.05])
    assert np.isclose(mass_props.mass, 2)
    assert np.isclose(mass_props.Ixx, 2 * 0.1**2)
    transverse = 2 * (0.1**2 / 2 + 1 / 12)
    assert np.allclose([mass_props.Iyy, mass_props.Izz], transverse, rtol=3e-3)


def test_XFLR5_missing_airfoil(tmp_path):
    text = (samples / "glider.xml").read_text().replace("Clark Y", "My Foil")
    path = tmp_path / "glider.xml"
    path.write_text(text)
    with pytest.raises(
        ValueError, match=r"'My Foil' \(line 97\)\n.*'Trainer Foil"
    ) as e:
        asb.Airplane.from_XFLR5(path)
    assert "NACA" not in str(e.value)

    foil = asb.Airfoil("sd7037")
    with pytest.warns(UserWarning, match="frames of the body"):
        airplane = asb.Airplane.from_XFLR5(
            path, airfoils={"my foil": foil, "Trainer Foil 10%": foil}
        )
    assert airplane.parts[0].xsecs[0].airfoil is foil

    path.write_text(
        text.replace("My Foil", "GOE 383 AIRFOIL")
    )  # The title in goe383.dat
    with pytest.warns(UserWarning, match="frames of the body"):
        airplane = asb.Airplane.from_XFLR5(path, airfoils={"Trainer Foil 10%": foil})
    assert np.array_equal(
        airplane.wings[0].xsecs[0].airfoil._known_coordinates(),
        asb.Airfoil("goe383")._known_coordinates(),
    )


def test_XFLR5_bad_files(tmp_path):
    path = tmp_path / "file.xml"
    for text, error in [
        ("<explane>", "not a valid XML file"),
        ("<Polar/>", "not a plane from XFLR5"),
        ("<explane/>", "must have one <Plane>"),
        (
            "<explane><Plane>\n<body/></Plane></explane>",
            "line 2: .* fewer than 2 frames",
        ),
        (
            "<explane><Plane>\n<body><frame/></body></Plane></explane>",
            "line 2: this frame has no points",
        ),
        (
            "<explane><Plane>\n<wing/></Plane></explane>",
            "line 2: .* fewer than 2 sections",
        ),
        (
            "<explane><Plane>\n<wing><Position>1, 2</Position><Sections>"
            + "<Section/>" * 2
            + "</Sections></wing></Plane></explane>",
            "line 2: <position> must have 3 number",
        ),
    ]:
        path.write_text(text)
        with pytest.raises(ValueError, match=error):
            asb.Airplane.from_XFLR5(path, airfoils={"": asb.Airfoil("naca0012")})


def write_XFLR5_wing(path: Path, sections: list[tuple], tilt: float = 0) -> None:
    """Write a main wing; `sections` has y_position, chord, xOffset, dihedral, and twist of each."""
    tags = ("y_position", "Chord", "xOffset", "Dihedral", "Twist")
    text = "\n".join(
        "<Section>"
        + "".join(f"<{tag}>{x}</{tag}>" for tag, x in zip(tags, section, strict=True))
        + "<Left_Side_FoilName>naca0010</Left_Side_FoilName>"
        + "<Right_Side_FoilName>naca0010</Right_Side_FoilName></Section>"
        for section in sections
    )
    path.write_text(
        f"<explane><Plane><wing><Name>Wing</Name><Type>MAINWING</Type><Tilt_angle>{tilt}</Tilt_angle>"
        f"<Sections>\n{text}</Sections></wing></Plane></explane>"
    )


def test_XFLR5_root_twist_with_dihedral(tmp_path):
    """
    XFLR5 twists the root about the y-axis, whatever the dihedral (`VNSide[0]` in
    `Wing::createSurfaces()`). In a V-tail, this gives less incidence, and turns the root chord sideways.
    """
    path = tmp_path / "wing.xml"
    write_XFLR5_wing(path, [(0, 0.2, 0, 37, -4), (0.4, 0.1, 0.02, 0, -4)])
    with pytest.warns(
        UserWarning, match=r"Line 2: the twist .* by 2\.4 degrees towards"
    ):
        wing = asb.Airplane.from_XFLR5(path).wings[0]
    incidence = -np.arctan2d(np.sind(4) * np.cosd(37), np.cosd(4))
    assert np.allclose([xsec.twist_deg for xsec in wing.xsecs], [incidence, -4])


def test_XFLR5_step(tmp_path):
    """
    XFLR5 skips panels that are shorter than 0.1 mm. Two different sections there are a step in the wing,
    with the leading edges at the same y and z; two equal ones are the same as one.
    """
    path = tmp_path / "wing.xml"
    root, inner, tip = (0, 0.2, 0, 3, 0), (0.5, 0.2, 0, 45, 0), (1, 0.1, 0.1, 0, 2)
    outer = (0.50005, 0.15, 0.05, 30, 2)

    write_XFLR5_wing(path, [root, inner, outer, tip])
    airplane = asb.Airplane.from_XFLR5(path)
    xsecs = airplane.wings[0].xsecs
    assert np.allclose([xsec.chord for xsec in xsecs], [0.2, 0.2, 0.15, 0.1])
    assert np.allclose([xsec.twist_deg for xsec in xsecs], [0, 0, 2, 2], atol=1e-6)
    y, z = 0.5 * np.cosd(3), 0.5 * np.sind(3)
    assert np.allclose(xsecs[1].xyz_le, [0, y, z])
    assert np.allclose(xsecs[2].xyz_le, [0.05, y, z], atol=1e-4)
    assert np.allclose(xsecs[1].xyz_le[1:], xsecs[2].xyz_le[1:], rtol=0, atol=1e-12)

    def CL(airplane):
        op_point = asb.OperatingPoint(velocity=10, alpha_deg=4)
        return asb.VortexLatticeMethod(
            airplane, op_point, spanwise_resolution=4, chordwise_resolution=3
        ).run()["CL"]

    # Without the step
    write_XFLR5_wing(path, [root, outer, tip])
    smooth = asb.Airplane.from_XFLR5(path)
    assert np.isclose(CL(airplane), CL(smooth), rtol=0.15)
    write_XFLR5_wing(path, [root, (0.5, *outer[1:3], 45, 2), outer, tip])
    same = asb.Airplane.from_XFLR5(path)
    assert np.allclose(corners(same.wings[0]), corners(smooth.wings[0]), atol=1e-4)


def test_XFLR5_unused_sections(tmp_path):
    """A section at the tip without a span does nothing, and a wing without any span is an error."""
    path = tmp_path / "wing.xml"
    root, tip = (0, 0.2, 0, 3, 0), (0.5, 0.2, 0, 0, 0)
    write_XFLR5_wing(path, [root, tip, (0.5, 0.1, 0, 0, 0)])
    with pytest.warns(UserWarning, match="Line 4: like XFLR5, ignores this section"):
        assert len(asb.Airplane.from_XFLR5(path).wings[0].xsecs) == 2

    write_XFLR5_wing(path, [root, root])
    with pytest.raises(ValueError, match="line 1: the wing 'Wing' has no span"):
        asb.Airplane.from_XFLR5(path)


def test_XFLR5_airfoil_without_a_name(tmp_path):
    """It does not get the airfoil in a file without a title."""
    path = tmp_path / "wing.xml"
    write_XFLR5_wing(path, [(0, 1, 0, 0, 0), (1, 1, 0, 0, 0)])
    path.write_text(path.read_text().replace("naca0010", ""))
    (tmp_path / "foil.dat").write_text("\n1 0\n0.5 0.1\n0 0\n0.5 -0.1\n1 0\n")
    with pytest.raises(ValueError, match=r"'' \(line 2\)"):
        asb.Airplane.from_XFLR5(path)


def test_XFLR5_round_trip(tmp_path):
    """
    A tapered wing with dihedral, twist, and a step, a V-tail, and a leaning fin come back as they were.
    """
    airfoil = asb.Airfoil("naca2412")

    def make_wing(name, *xsecs, symmetric=True):
        xsecs = [
            asb.WingXSec(*xsec[:2], twist_deg=xsec[2], airfoil=airfoil)
            for xsec in xsecs
        ]
        return asb.Wing(name=name, xsecs=xsecs, symmetric=symmetric)

    wings = [
        make_wing(
            "Wing",
            ([0, 0.1, 0.2], 1, 3),
            ([0.1, 2, 0.4], 0.8, 1),
            ([0.2, 2, 0.4], 0.6, 0),
            ([0.5, 3, 0.8], 0.4, -2),
        ),
        make_wing("V-tail", ([4, 0, 0.2], 0.5, -4), ([4.2, 0.8, 0.8], 0.3, -4)),
        # XFLR5 puts the quarter-chord point of the root of a single fin at y = 0, so that has no twist
        make_wing(
            "Fin", ([3, 0, 0], 0.5, 0), ([3.1, 0.1, -0.5], 0.3, 2), symmetric=False
        ),
    ]
    mass_props = asb.MassProperties(3, 0.3, 0, 0.05, 2, 4, 5, Ixz=0.2)
    path = tmp_path / "airplane.xml"
    with pytest.warns(UserWarning, match="cannot twist the root of the wing 'V-tail'"):
        asb.Airplane(name="Round trip", wings=wings).export_XFLR5_xml(
            path,
            mass_props=mass_props,
            main_wing=wings[0],
            elevator=wings[1],
            fin=wings[2],
        )
    # The fin's airfoils are turned over in the file (see `test_XFLR5_round_trip_of_a_cambered_single_fin()`)
    upside_down = {"naca2412 (upside down)": airfoil.scale(1, -1)}
    with pytest.warns(UserWarning, match="turn this chord line"):
        result = asb.Airplane.from_XFLR5(path, airfoils=upside_down)
    assert result.name == "Round trip"
    assert np.allclose(result.xyz_ref, mass_props.xyz_cg, atol=1e-6)
    for old, new in zip(wings, result.wings, strict=True):
        assert (new.name, new.symmetric) == (old.name, old.symmetric)
        # AeroSandbox twists about the leading edge and XFLR5 about the quarter chord, which changes the
        # local dihedral slightly
        assert np.allclose(corners(new), corners(old), atol=1e-3)
        assert np.allclose(
            [xsec.twist_deg for xsec in new.xsecs],
            [xsec.twist_deg for xsec in old.xsecs],
            atol=0.02,
        )
    assert asb.MassProperties.from_XFLR5(path, upside_down).allclose(mass_props, atol=1e-5)


def test_airplane_from_file_in_optimization(trainer):
    """
    An airplane from a file works like any other: here, IPOPT trims it with the elevator, and the
    derivative that it uses agrees with a finite difference.
    """
    airplane, _ = trainer

    def moment(deflection, alpha=2.0):
        return asb.VortexLatticeMethod(
            airplane=airplane.with_control_deflections(
                deflections_deg={"elevator": deflection}
            ),
            op_point=asb.OperatingPoint(velocity=15, alpha_deg=alpha),
            spanwise_resolution=2,
            chordwise_resolution=3,
        ).run()["Cm"]

    opti = asb.Opti()
    deflection = opti.variable(init_guess=0)
    Cm = moment(deflection)
    opti.subject_to(Cm == 0)
    sol = opti.solve(verbose=False)
    trimmed = sol(deflection)
    assert abs(moment(trimmed)) < 1e-6
    finite_difference = (moment(trimmed + 0.1) - moment(trimmed - 0.1)) / 0.2
    assert np.isclose(sol(cas.jacobian(Cm, deflection)), finite_difference, rtol=1e-3)


def test_XFLR5_round_trip_of_a_cambered_single_fin(tmp_path):
    """
    XFLR5's single fin has the upper side of its airfoils on the right, so the export writes them turned over (with a
    warning, as XFLR5 needs their files), and the fin comes back with its camber on the same side, drawn either way.
    """
    airfoil = asb.Airfoil("naca2412")
    for order in (1, -1):
        xsecs = [
            asb.WingXSec([1.2 + 0.15 * k, 0, 0.4 * k], 0.18 - 0.08 * k, twist_deg=2 * k, airfoil=airfoil)
            for k in (0, 1)
        ][::order]
        fin = asb.Wing(name="Fin", xsecs=xsecs)
        path = tmp_path / "fin.xml"
        with pytest.warns(UserWarning, match=r"naca2412 \(upside down\)"):
            asb.Airplane(wings=[fin]).export_XFLR5_xml(path, fin=fin)
        # As the warning says
        turned = airfoil.scale(1, -1)
        turned.name = "naca2412 (upside down)"
        turned.write_dat(tmp_path / "naca2412 (upside down).dat")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            (back,) = asb.Airplane.from_XFLR5(path).wings
        for x in (0.3, 0.6):  # Points on the camber lines, as sets: the order may differ
            given = fin._compute_points(x, np.array([airfoil.local_camber(x)] * 2).ravel())
            read = back._compute_points(x, np.array([xsec.airfoil.local_camber(x) for xsec in back.xsecs]).ravel())
            assert sorted(map(tuple, np.round(read, 3))) == sorted(map(tuple, np.round(given, 3)))
