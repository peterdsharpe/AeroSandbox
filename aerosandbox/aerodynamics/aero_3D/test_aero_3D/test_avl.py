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
        line for line in avl_string.split("\n") if line.startswith("deflect")
    ]

    # Each control surface writes its CONTROL card to both bounding sections.
    # Aileron: gain = 5, antisymmetric (SgnDup = -1)
    assert control_lines.count("deflections_0_0 5 0.75 0 0 0 -1  # Aileron") == 2
    # Elevator: gain = -10.5, symmetric (SgnDup = +1)
    assert control_lines.count("deflect_1_0_0 -10.5 0.75 0 0 0 1  # Elevator") == 2
    assert len(control_lines) == 4

    # The keystrokes must set the control variable to exactly 1, so that each surface
    # deflects by (gain * 1) = its own user-specified deflection.
    keystrokes = analysis._default_keystroke_file_contents()
    assert [k for k in keystrokes if k.startswith("d")][1:] == ["d1 d1 1", "d2 d2 1"]


@pytest.mark.parametrize("n_wings, n_variables", [(2, 6), (10, 30), (11, 3)])
def test_each_wing_has_its_own_control_variables(n_wings, n_variables):
    """
    The derivatives by the deflections of a flap and an elevator used to be one sum. (AVL has room
    for 30 variables; an airplane that needs more shares them, as before.)
    """
    [wing] = make_wing_airplane(*[[asb.ControlSurface(deflection=1)]] * 4).wings
    plain_wing = asb.Wing(xsecs=[asb.WingXSec(xyz_le=[0, y, 0]) for y in (0, 1)])
    analysis = asb.AVL(
        airplane=asb.Airplane(wings=[plain_wing] + [wing] * n_wings),
        op_point=asb.OperatingPoint(velocity=10),
    )
    names = [
        line.split()[0]
        for line in analysis.write_avl().split("\n")
        if line.startswith("deflect")
    ]
    assert len(set(names)) == n_variables
    assert names[0] == "deflections_0_0"
    assert max(len(name) for name in names) <= 15  # AVL confuses longer ones
    keystrokes = analysis._default_keystroke_file_contents()
    assert f"d{n_variables} d{n_variables} 1" in keystrokes
    assert f"d{n_variables + 1} d{n_variables + 1} 1" not in keystrokes


@requires_avl
def test_control_derivatives_of_each_wing():
    """Each derivative is about the change of the coefficient by the deflection of that surface."""

    def run(**deflections):
        return asb.AVL(
            airplane=make_flapped_wing_airplane(**deflections),
            op_point=asb.OperatingPoint(velocity=10, alpha=3),
            timeout=120,
        ).run()

    both = run(aileron_deflection=5, elevator_deflection=-10)
    aileron = run(aileron_deflection=5, elevator_deflection=0)
    elevator = run(aileron_deflection=0, elevator_deflection=-10)
    assert both["Cmd02"] == pytest.approx(both["Cm"] - aileron["Cm"], rel=0.05)
    assert both["Cld01"] == pytest.approx(both["Cl"] - elevator["Cl"], rel=0.05)
    assert abs(both["Cmd01"]) < 0.01 * abs(both["Cmd02"])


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


def test_airfoil_files_have_the_points_of_the_airfoils(tmp_path):
    """
    Airfoils are written as they are, so that writing an airplane that came from AVL does not change its
    results. (Before, a spline replaced their points by 99 others, which gave a flat plate a wavy
    surface.) Only if AVL has no room for all points (300), there are fewer.
    """
    plate = np.array([[1, 0.02], [0, 0.01], [0, -0.01], [1, 0]])
    airfoils = [asb.Airfoil("plate", coordinates=plate), asb.Airfoil("naca4412")]
    assert len(airfoils[1].coordinates) > 300
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil)
            for y, airfoil in enumerate(airfoils)
        ],
    )
    asb.AVL(asb.Airplane(wings=[wing]), None).write_avl(tmp_path / "x.avl")
    assert np.allclose(np.loadtxt(tmp_path / "x.avl.af0", skiprows=1), plate)
    assert 150 < len(np.loadtxt(tmp_path / "x.avl.af1", skiprows=1)) <= 300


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


def test_axes_of_results():
    """
    The coefficients and derivatives must be in the axes that the other analyses use: wind axes for
    CL, CD and CY, and body axes for Cl, Cm and Cn.

    The input is what AVL 3.40 gives for an airplane with a T-tail that climbs, slips and turns. The
    expected derivatives are central differences of AVL's total coefficients, after the conversion
    to these axes, over +-2 degrees or +-0.05 in the nondimensional rates.
    """
    body_axis_results = """
  CXtot =   0.11556     Cltot =  -0.06509     Cl'tot =  -0.06640
  CYtot =   0.00280     Cmtot =  -0.81971
  CZtot =  -0.91622     Cntot =  -0.01401     Cn'tot =  -0.00482

 Geometry-axis derivatives...

                    axial   vel. u     sideslip vel. v      normal  vel. w
                  ----------------    ----------------    ----------------
 x force CX  |    CXu =   0.008508    CXv =   0.044636    CXw =   1.373418
 y force CY  |    CYu =  -0.027683    CYv =  -0.254976    CYw =   0.199709
 z force CZ  |    CZu =  -1.041729    CZv =  -0.061795    CZw =  -5.431584
 x mom.  Cl  |    Clu =  -0.063019    Clv =  -0.226309    Clw =  -0.024257
 y mom.  Cm  |    Cmu =  -0.907573    Cmv =  -0.129616    Cmw =  -3.945273
 z mom.  Cn  |    Cnu =   0.006235    Cnv =   0.081119    Cnw =  -0.135028

                      roll rate  p       pitch rate  q         yaw rate  r
                  ----------------    ----------------    ----------------
 x force CX  |    CXp =   0.179920    CXq =   2.546059    CXr =  -0.024527
 y force CY  |    CYp =   0.129778    CYq =   0.537731    CYr =   0.274546
 z force CZ  |    CZp =   0.007112    CZq = -12.725099    CZr =   0.138465
 x mom.  Cl  |    Clp =  -0.530294    Clq =   0.074679    Clr =   0.193332
 y mom.  Cm  |    Cmp =  -0.096771    Cmq = -41.268170    Cmr =   0.156684
 z mom.  Cn  |    Cnp =  -0.163494    Cnq =  -0.325681    Cnr =  -0.102401

                  deflections_ d01
                  ----------------
 x force CX  |   CXd01 =   0.002342
 y force CY  |   CYd01 =   0.000331
 z force CZ  |   CZd01 =  -0.044124
 x mom.  Cl  |   Cld01 =  -0.000071
 y mom.  Cm  |   Cmd01 =  -0.200687
 z mom.  Cn  |   Cnd01 =  -0.000205
"""
    analysis = asb.AVL(
        airplane=make_flapped_wing_airplane(),
        op_point=asb.OperatingPoint(velocity=20, alpha=8, beta=6),
    )
    res = analysis._convert_axes_of_results(
        analysis.parse_unformatted_data_output(body_axis_results, data_identifier=" =")
    )

    names = ["CL", "CD", "CY", "Cl", "Cm", "Cn"]
    expected = {
        "a": [5.3273, 0.2864, 0.2317, -0.0150, -3.7569, -0.1338],
        "b": [-0.1207, -0.0181, -0.2436, -0.2180, 0.0225, 0.0819],
        "p": [0.0180, -0.1917, 0.1104, -0.5303, -0.0967, -0.1635],
        "q": [12.9556, -0.8024, 0.4563, 0.0747, -41.2681, -0.3257],
        "r": [-0.1406, -0.0237, 0.2736, 0.1933, 0.1567, -0.1024],
    }
    for variable, derivatives in expected.items():
        for name, derivative in zip(names, derivatives):
            assert res[name + variable] == pytest.approx(derivative, rel=2e-3, abs=5e-4)

    # The magnitude of the total force does not depend on the axes. The drag does: AVL gives
    # 0.01308, along the stability axes.
    assert res["CL"] == pytest.approx(0.92338, abs=2e-5)
    assert res["CD"] == pytest.approx(0.01271, abs=2e-5)
    assert res["CL"] ** 2 + res["CD"] ** 2 + res["CY"] ** 2 == pytest.approx(
        0.11556**2 + 0.00280**2 + 0.91622**2, rel=1e-6
    )
    assert res["CLd01"] == pytest.approx(0.04402, abs=1e-5)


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
