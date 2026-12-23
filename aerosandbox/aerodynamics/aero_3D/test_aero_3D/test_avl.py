import sys
from pathlib import Path, PureWindowsPath

import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def is_tool(name):
    """Check whether `name` is on PATH and marked as executable."""

    # from whichcraft import which
    from shutil import which

    return which(name) is not None


avl_present = is_tool("avl")

requires_avl = pytest.mark.skipif(
    not avl_present,
    reason="The AVL executable is not on PATH; try installing AVL from https://web.mit.edu/drela/Public/web/avl/",
)


def sanity_check_results(res: dict) -> None:
    """
    Basic sanity checks on AVL results for a lifting airplane at alpha = 10 deg.
    """
    assert res["alpha"] == pytest.approx(10, abs=1e-3)
    assert res["CL"] > 0
    assert res["CD"] > 0
    for key in ["CL", "CD", "Cm", "L", "D"]:
        assert np.isfinite(res[key])


@requires_avl
def test_conventional():
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.conventional import (
        airplane,
    )

    analysis = asb.AVL(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
    )
    sanity_check_results(analysis.run())


@requires_avl
def test_vanilla():
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.vanilla import (
        airplane,
    )

    analysis = asb.AVL(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
    )
    sanity_check_results(analysis.run())


@requires_avl
def test_flat_plate():
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.flat_plate import (
        airplane,
    )

    analysis = asb.AVL(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
    )
    sanity_check_results(analysis.run())


@requires_avl
def test_flat_plate_mirrored():
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.flat_plate_mirrored import (
        airplane,
    )

    analysis = asb.AVL(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
    )
    sanity_check_results(analysis.run())


def make_flapped_wing_airplane(
    aileron_deflection: float = 0.0,
    elevator_deflection: float = 0.0,
) -> asb.Airplane:
    """
    A simple two-surface airplane with an antisymmetric aileron on the wing and a
    symmetric elevator on the horizontal tail.
    """
    wing = asb.Wing(
        name="Main Wing",
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, 0, 0],
                chord=1,
                airfoil=asb.Airfoil("naca0012"),
                control_surfaces=[
                    asb.ControlSurface(
                        name="Aileron",
                        symmetric=False,
                        hinge_point=0.75,
                        deflection=aileron_deflection,
                    )
                ],
            ),
            asb.WingXSec(xyz_le=[0, 4, 0], chord=1, airfoil=asb.Airfoil("naca0012")),
        ],
    )
    htail = asb.Wing(
        name="H Tail",
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, 0, 0],
                chord=0.5,
                airfoil=asb.Airfoil("naca0012"),
                control_surfaces=[
                    asb.ControlSurface(
                        name="Elevator",
                        symmetric=True,
                        hinge_point=0.75,
                        deflection=elevator_deflection,
                    )
                ],
            ),
            asb.WingXSec(
                xyz_le=[0, 1.5, 0], chord=0.5, airfoil=asb.Airfoil("naca0012")
            ),
        ],
    ).translate([4, 0, 0])
    return asb.Airplane(
        name="TwoSurf",
        wings=[wing, htail],
        s_ref=8,
        c_ref=1,
        b_ref=8,
    )


def test_control_surface_deflections_written_to_avl_file():
    """
    Regression test for https://github.com/peterdsharpe/AeroSandbox/issues/134:

    Each control surface's user-specified deflection is written as the gain of its CONTROL
    cards [deg deflection / unit control variable]. The run keystrokes then set all control
    variables to 1 ('d1 d1 1', etc.), deflecting each surface by its own amount.

    Commit 8704f5df accidentally wrote gain = 1 instead (without updating the keystrokes),
    which made AVL silently ignore all user-specified deflections and instead deflect the
    first control surface by exactly 1 degree.
    """
    analysis = asb.AVL(
        airplane=make_flapped_wing_airplane(
            aileron_deflection=5,
            elevator_deflection=-10.5,
        ),
        op_point=asb.OperatingPoint(velocity=10, alpha=3),
    )

    avl_string = analysis.write_avl()  # String mode; no files written

    control_lines = [
        line for line in avl_string.split("\n") if line.startswith("deflections_")
    ]

    # Each control surface writes its CONTROL card to both bounding sections.
    # Aileron: gain = 5, antisymmetric (SgnDup = -1)
    assert control_lines.count("deflections_0_0 5 0.75 0 0 0 -1") == 2
    # Elevator: gain = -10.5, symmetric (SgnDup = +1)
    assert control_lines.count("deflections_0_0 -10.5 0.75 0 0 0 1") == 2
    assert len(control_lines) == 4

    # The keystrokes must set the control variable to exactly 1, so that each surface
    # deflects by (gain * 1) = its own user-specified deflection.
    keystrokes = analysis._default_keystroke_file_contents()
    assert [k for k in keystrokes if k.startswith("d1 ")] == ["d1 d1 1"]


def make_wing_airplane(*control_surfaces: list[asb.ControlSurface]) -> asb.Airplane:
    """
    A rectangular wing with 1-meter-wide sections, given the control surfaces of each section.
    """
    airfoil = asb.Airfoil("naca0012")
    xsecs = [
        asb.WingXSec(xyz_le=[0, i, 0], chord=1, airfoil=airfoil, control_surfaces=surfs)
        for i, surfs in enumerate([*control_surfaces, []])
    ]
    return asb.Airplane(
        wings=[asb.Wing(symmetric=True, xsecs=xsecs)],
        s_ref=2 * len(control_surfaces),
        c_ref=1,
        b_ref=2 * len(control_surfaces),
    )


def test_control_surfaces_do_not_affect_each_other_in_avl_file():
    """
    AVL applies a control variable between two neighboring sections if both have a CONTROL card
    for it, and reads only the last such card on each section. By that rule, each wing section
    must get the deflections of its own control surfaces, and no others.
    """
    deflections = [[10], [2, -3], [], [7], [7], [-1], [], [], [4, 5]]
    analysis = asb.AVL(
        airplane=make_wing_airplane(
            *[[asb.ControlSurface(deflection=d) for d in ds] for ds in deflections]
        ),
        op_point=asb.OperatingPoint(velocity=10),
    )

    cards = [  # For each cross-section, the last gain of each control variable
        {
            line.split()[0]: float(line.split()[1])
            for line in section.split("\n")
            if line.startswith("deflections_")
        }
        for section in analysis.write_avl().split("\nSECTION\n")[1:]
    ]
    applied = [
        [(inboard[name], outboard[name]) for name in inboard if name in outboard]
        for inboard, outboard in zip(cards[:-1], cards[1:])
    ]
    assert applied == [[(d, d) for d in ds] for ds in deflections]

    # All of the control variables must be set to 1
    n_variables = len({name for card in cards for name in card})
    keystrokes = analysis._default_keystroke_file_contents()
    for n in range(1, n_variables + 1):
        assert f"d{n} d{n} 1" in keystrokes


def test_sidecar_files_are_given_by_bare_names(tmp_path, monkeypatch):
    """
    The .avl file refers to its airfoil (AFIL) and fuselage (BFIL) files by their names, without
    a folder, on every OS (Windows paths are emulated here). AVL runs in the folder of these
    files, so it would look for a relative path in the wrong place, and silently use flat
    airfoils and no fuselages.
    """
    monkeypatch.setattr("aerosandbox.aerodynamics.aero_3D.avl.Path", PureWindowsPath)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "folder").mkdir()

    airplane = make_flapped_wing_airplane()
    airplane.fuselages = [
        asb.Fuselage(
            name="Fuselage",
            xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=0.1) for x in [0, 1]],
        )
    ]
    analysis = asb.AVL(airplane=airplane, op_point=asb.OperatingPoint(velocity=10))

    lines = analysis.write_avl("folder/airplane.avl").split("\n")

    assert "airplane.avl.af0" in lines
    assert "airplane.avl.fuse0" in lines


@requires_avl
def test_working_directory_does_not_change_results(tmp_path, monkeypatch):
    """
    AVL finds the airfoils and fuselages in every working directory: a temporary one, a relative
    one, and one with a path of more than 256 characters (which AVL would cut off).
    """
    monkeypatch.chdir(tmp_path)
    airplane = make_flapped_wing_airplane()
    for xsec in airplane.wings[0].xsecs:
        xsec.airfoil = asb.Airfoil("naca4412")

    results = []
    for directory in [None, "relative", tmp_path / ("a" * 130) / ("b" * 130)]:
        if directory is not None:
            Path(directory).mkdir(parents=True)
        res = asb.AVL(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=10, alpha=0),
            working_directory=directory,
            timeout=60,
        ).run()
        results.append(res["CL"])

    assert results[0] > 0.2  # From the camber
    assert results == pytest.approx([results[0]] * 3)


@requires_avl
def test_long_non_ascii_names():
    """
    AVL cuts off the names of wings after 40 bytes, and of airplanes after 60, which splits the last
    character of these names. The results can still be read.
    """
    airplane = make_flapped_wing_airplane()
    airplane.name = "x" * 59 + "é"
    airplane.wings[0].name = "x" * 39 + "é"
    res = asb.AVL(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=10, alpha=3),
        timeout=60,
    ).run()
    assert res["CL"] > 0


@pytest.mark.skipif(sys.platform == "win32", reason="Uses an executable script.")
def test_missing_airfoil_file_raises(tmp_path):
    """
    If AVL reports that it could not open an airfoil file, an error is raised. (AVL itself goes on
    with a flat airfoil.) AVL is emulated here by a script that prints its message.
    """
    fake_avl = tmp_path / "fake_avl"
    fake_avl.write_text(
        f"#!{sys.executable}\n"
        "print(' **   Airfoil file not found  : airplane.avl.af0')\n"
        "open('output.txt', 'w').close()\n"
    )
    fake_avl.chmod(0o755)
    analysis = asb.AVL(
        airplane=make_flapped_wing_airplane(),
        op_point=asb.OperatingPoint(velocity=10),
        avl_command=str(fake_avl),
        timeout=60,
    )
    with pytest.raises(FileNotFoundError, match="airplane.avl.af0"):
        analysis.run()


@requires_avl
def test_control_surface_deflection_changes_avl_results():
    """
    Regression test (behavioral) for
    https://github.com/peterdsharpe/AeroSandbox/issues/134: deflecting a symmetric
    trailing-edge elevator downwards must increase lift and pitch the airplane
    nose-down, relative to the undeflected airplane at the same operating point.
    """
    op_point = asb.OperatingPoint(velocity=10, alpha=3)

    res_undeflected = asb.AVL(
        airplane=make_flapped_wing_airplane(elevator_deflection=0),
        op_point=op_point,
    ).run()
    res_deflected = asb.AVL(
        airplane=make_flapped_wing_airplane(elevator_deflection=10),
        op_point=op_point,
    ).run()

    assert res_deflected["CL"] > res_undeflected["CL"] + 0.01
    assert res_deflected["Cm"] < res_undeflected["Cm"] - 0.01


def test_write_avl_string_mode(tmp_path):
    """
    Regression test: write_avl(filepath=None) used to raise TypeError (from
    Path(None)) despite the docstring promising a string return, and wrote
    airfoil sidecar files to literal 'None.af0' paths in the current directory.
    """
    import os

    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.vanilla import (
        airplane,
    )

    analysis = asb.AVL(
        airplane=airplane,
        op_point=asb.OperatingPoint(alpha=10),
    )

    original_cwd = os.getcwd()
    os.chdir(tmp_path)  # So any (undesired) sidecar file writes are detectable
    try:
        avl_string = analysis.write_avl()  # filepath=None -> string mode
        assert isinstance(avl_string, str)
        assert "SURFACE" in avl_string
        assert airplane.name in avl_string
        assert os.listdir(tmp_path) == []  # String mode must not write any files
    finally:
        os.chdir(original_cwd)

    # File mode should write the same contents, and also return them
    filepath = tmp_path / "airplane.avl"
    returned_string = analysis.write_avl(filepath)
    assert filepath.is_file()
    assert filepath.read_text() == returned_string

    # write_avl_bfile has the same string-mode contract
    bfile_string = asb.AVL.write_avl_bfile(fuselage=airplane.fuselages[0])
    assert isinstance(bfile_string, str)
    assert airplane.fuselages[0].name in bfile_string


def test_parse_unformatted_data_output_at_end_of_string():
    """
    Regression test: values (or trailing blanks) that end exactly at the end of
    the string used to raise IndexError, since the scan loops indexed `s[i]`
    before checking bounds.
    """
    # Value ends exactly at end-of-string (no trailing newline)
    assert asb.AVL.parse_unformatted_data_output("CLtot =   1.01454") == {
        "CLtot": 1.01454
    }

    # Multiline, with the last value at end-of-string
    assert asb.AVL.parse_unformatted_data_output("CLtot = 1.0\nCDtot = 0.5") == {
        "CLtot": 1.0,
        "CDtot": 0.5,
    }

    # Identifier followed only by blanks to end-of-string
    result = asb.AVL.parse_unformatted_data_output("CLtot =    ")
    assert list(result.keys()) == ["CLtot"]
    assert np.isnan(result["CLtot"])

    # A realistic AVL output block should parse identically with or without a
    # trailing newline.
    s = (
        "  Alpha =   0.43348     pb/2V =  -0.00000\n"
        "  CLtot =   1.01454\n"
        "  CDvis =   0.00000     CDind = 0.0291513\n"
    )
    parsed_with_newline = asb.AVL.parse_unformatted_data_output(s)
    parsed_without_newline = asb.AVL.parse_unformatted_data_output(s.rstrip("\n"))
    assert parsed_with_newline == parsed_without_newline
    assert parsed_with_newline["CLtot"] == 1.01454


@requires_avl
def test_neighboring_control_surfaces_in_avl():
    """
    AVL is linear in the control deflections, so a wing with several control surfaces must give
    the sum of the results that each of them gives alone.
    """
    flap = asb.ControlSurface(symmetric=True, deflection=10)
    aileron = asb.ControlSurface(symmetric=False, deflection=2)

    def run(*control_surfaces):
        res = asb.AVL(
            airplane=make_wing_airplane(*control_surfaces),
            op_point=asb.OperatingPoint(velocity=10, alpha=0),
        ).run()
        return np.array([res["CL"], res["Cl"], res["Cm"]])

    assert run([flap], [aileron], [], [flap]) == pytest.approx(
        run([flap], [], [], []) + run([], [aileron], [], []) + run([], [], [], [flap]),
        abs=1e-4,
    )


if __name__ == "__main__":
    pytest.main()
