import shutil
import sys
from typing import Any
from pathlib import Path, PureWindowsPath

import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


requires_avl = pytest.mark.skipif(
    shutil.which("avl") is None,
    reason="The AVL executable is not on PATH; try installing AVL from https://web.mit.edu/drela/Public/web/avl/",
)


@requires_avl
def test_against_vortex_lattice():
    """
    With wings alone, without its thickness correction, and with all surfaces in one component, AVL has the same theory
    as `VortexLatticeMethod`. So all forces, moments and derivatives of an airplane that slips and turns must agree, in
    all axes. A fuselage makes it less stable.
    """
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.vanilla import (
        airplane,
    )

    def make_airplane(fuselages):
        return asb.Airplane(
            wings=[
                asb.Wing(
                    symmetric=wing.symmetric,
                    xsecs=[
                        asb.WingXSec(
                            xyz_le=xsec.xyz_le,
                            chord=xsec.chord,
                            twist_deg=xsec.twist_deg,
                            airfoil=xsec.airfoil,
                            analysis_specific_options={asb.AVL: {"cl_alpha_factor": 1}},
                        )
                        for xsec in wing.xsecs
                    ],
                    analysis_specific_options={asb.AVL: {"component": 1}},
                )
                for wing in airplane.wings
            ],
            fuselages=fuselages,
            xyz_ref=airplane.xyz_ref,
            s_ref=9,
            c_ref=0.9,
            b_ref=10,
        )

    op_point = asb.OperatingPoint(
        velocity=20, alpha_deg=3, beta_deg=4, p=0.3, q=0.4, r=-0.2
    )
    avl = asb.AVL(make_airplane([]), op_point, timeout=60).run()
    vlm = asb.VortexLatticeMethod(
        make_airplane([]), op_point, spanwise_resolution=8, chordwise_resolution=6
    ).run_with_stability_derivatives()

    # The lift is 1640 N and the drag 20 N; the moments are -1410, -290 and -26 Nm in body axes.
    for keys, tolerance in [(("F_g", "F_b", "F_w"), 2), (("M_g", "M_b", "M_w"), 8)]:
        for key in keys:
            assert np.array(avl[key]) == pytest.approx(
                np.array(vlm[key]), abs=tolerance
            ), key
    assert avl["CD"] == pytest.approx(vlm["CD"], abs=0.0005)  # Of 0.0092
    for coefficient in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert avl[coefficient] == pytest.approx(vlm[coefficient], abs=0.004)
        for variable in "abpqr":
            key = coefficient + variable
            assert avl[key] == pytest.approx(vlm[key], rel=0.01, abs=0.008), key
    assert avl["x_np"] == pytest.approx(vlm["x_np"], abs=0.005)

    with_fuselage = asb.AVL(
        make_airplane(airplane.fuselages), op_point, timeout=60
    ).run()
    assert avl["Cma"] + 0.1 < with_fuselage["Cma"] < 0


@requires_avl
def test_ground_effect():
    """The ground makes more lift and less induced drag. If it is far away, it changes nothing."""

    def run(**kwargs):
        airplane = make_wing_airplane([], [], [], [])
        op_point = asb.OperatingPoint(velocity=10, alpha_deg=4)
        aero = asb.AVL(airplane, op_point, timeout=60, **kwargs).run()
        return np.array([aero["CL"], aero["CD"] / aero["CL"] ** 2])

    free = run()
    near, far = [
        run(ground_effect_height=height) for height in (-1, -100)
    ]
    assert far == pytest.approx(free, rel=1e-3)
    assert near[0] > 1.1 * free[0]
    assert near[1] < 0.6 * free[1]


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
                        deflection_deg=aileron_deflection,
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
                        deflection_deg=elevator_deflection,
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
        op_point=asb.OperatingPoint(velocity=10, alpha_deg=3),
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
    [wing] = make_wing_airplane(*[[asb.ControlSurface(deflection_deg=1)]] * 4).wings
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
    """
    Each derivative is about the change of the coefficient by the deflection of that surface. (Before
    https://github.com/peterdsharpe/AeroSandbox/issues/134, AVL ignored the deflections.) An elevator with its trailing
    edge up pushes the tail down and the nose up.
    """

    def run(**deflections):
        return asb.AVL(
            airplane=make_flapped_wing_airplane(**deflections),
            op_point=asb.OperatingPoint(velocity=10, alpha_deg=3),
            timeout=120,
        ).run()

    both = run(aileron_deflection=5, elevator_deflection=-10)
    aileron = run(aileron_deflection=5, elevator_deflection=0)
    elevator = run(aileron_deflection=0, elevator_deflection=-10)
    assert both["Cmd02"] == pytest.approx(both["Cm"] - aileron["Cm"], rel=0.05)
    assert both["Cld01"] == pytest.approx(both["Cl"] - elevator["Cl"], rel=0.05)
    assert abs(both["Cmd01"]) < 0.01 * abs(both["Cmd02"])
    assert both["Cm"] > aileron["Cm"] + 0.2
    assert both["CL"] < aileron["CL"] - 0.05
    assert both["Cl"] < -0.03  # The right aileron is down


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
            *[[asb.ControlSurface(deflection_deg=d) for d in ds] for ds in deflections]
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
    for xsec in airplane.parts[0].xsecs:  # The first wing, as given
        xsec.airfoil = asb.Airfoil("naca4412")

    results = []
    for directory in [None, "relative", tmp_path / ("a" * 130) / ("b" * 130)]:
        if directory is not None:
            Path(directory).mkdir(parents=True)
        res = asb.AVL(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=10, alpha_deg=0),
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
    airplane.parts[0].name = "x" * 39 + "é"
    res = asb.AVL(
        airplane=airplane,
        op_point=asb.OperatingPoint(velocity=10, alpha_deg=3),
        timeout=60,
    ).run()
    assert res["CL"] > 0


# What AVL 3.40 writes for `make_flapped_wing_airplane(5, -10)` with `c_ref=0.8`, about [0.3, 0, 0.1], at the operating
# point of `test_run_with_emulated_avl()`: the commands "ST" and "SB", without the parts that are equal.
AVL_TOTAL_FORCES = """
 Configuration: TwoSurf
     # Surfaces =   4
     # Strips   =  48
     # Vortices = 576

  Sref =  8.0000       Cref = 0.80000       Bref =  8.0000
  Xref = 0.30000       Yref =  0.0000       Zref = 0.10000

 Standard axis orientation,  X fwd, Z down

 Run case:  -unnamed-

  Alpha =   3.00000     pb/2V =   0.04000     p'b/2V =   0.03366
  Beta  =   4.00000     qc/2V =   0.00800
  Mach  =     0.029     rb/2V =  -0.12000     r'b/2V =  -0.12193

  CXtot =   0.01115     Cltot =  -0.07757     Cl'tot =  -0.07759
  CYtot =   0.00248     Cmtot =   0.02037
  CZtot =  -0.33563     Cntot =  -0.00252     Cn'tot =   0.00155

  CLtot =   0.33575
  CDtot =   0.00643
  CDvis =   0.00000     CDind = 0.0064324
  CLff  =   0.31945     CDff  = 0.0098285    | Trefftz
  CYff  =   0.00000         e =    0.4131    | Plane

   deflections_0_0 =   1.00000
   deflect_1_0_0   =   1.00000

 ---------------------------------------------------------------
"""
AVL_STABILITY_AXIS_DERIVATIVES = """
 Stability-axis derivatives...

                             alpha                beta
                  ----------------    ----------------
 z' force CL |    CLa =   5.427613    CLb =  -0.036232
 y  force CY |    CYa =   0.032969    CYb =  -0.000128
 x' mom.  Cl'|    Cla =  -0.054929    Clb =  -0.022211
 y  mom.  Cm |    Cma =  -2.063712    Cmb =  -0.024991
 z' mom.  Cn'|    Cna =   0.033480    Cnb =   0.001388

                     roll rate  p'      pitch rate  q'        yaw rate  r'
                  ----------------    ----------------    ----------------
 z' force CL |    CLp =   0.121176    CLq =  14.585269    CLr =  -0.267367
 y  force CY |    CYp =   0.061766    CYq =   0.071108    CYr =  -0.003910
 x' mom.  Cl'|    Clp =  -0.541755    Clq =  -0.265091    Clr =   0.077847
 y  mom.  Cm |    Cmp =   0.021376    Cmq = -39.289197    Cmr =   0.024958
 z' mom.  Cn'|    Cnp =  -0.022096    Cnq =   0.022508    Cnr =  -0.002457

 Neutral point  Xnp =   0.604180

 Clb Cnr / Clr Cnb  =   0.504850    (  > 1 if spirally stable )
"""
AVL_BODY_AXIS_DERIVATIVES = """
 Geometry-axis derivatives...

                    axial   vel. u     sideslip vel. v      normal  vel. w
                  ----------------    ----------------    ----------------
 x force CX  |    CXu =  -0.015900    CXv =   0.000000    CXw =   0.499251
 y force CY  |    CYu =  -0.000290    CYv =  -0.000000    CYw =   0.040507
 z force CZ  |    CZu =  -0.234461    CZv =   0.000000    CZw =  -5.454160
 x mom.  Cl  |    Clu =  -0.117162    Clv =  -0.030943    Clw =  -0.123881
 y mom.  Cm  |    Cmu =   0.465856    Cmv =  -0.000000    Cmw =  -2.043717
 z mom.  Cn  |    Cnu =  -0.000422    Cnv =   0.000000    Cnw =  -0.053328

                      roll rate  p       pitch rate  q         yaw rate  r
                  ----------------    ----------------    ----------------
 x force CX  |    CXp =   0.087514    CXq =   1.022817    CXr =  -0.003238
 y force CY  |    CYp =   0.061886    CYq =   0.071108    CYr =  -0.000672
 z force CZ  |    CZp =  -0.130602    CZq = -14.551681    CZr =   0.260846
 x mom.  Cl  |    Clp =  -0.543192    Clq =  -0.265906    Clr =   0.049508
 y mom.  Cm  |    Cmp =   0.020040    Cmq = -39.289197    Cmr =   0.026042
 z mom.  Cn  |    Cnp =  -0.050435    Cnq =   0.008603    Cnr =  -0.001020

                  deflections_ d01     deflect_1_0_ d02
                  ----------------    ----------------
 x force CX  |   CXd01 =  -0.002284   CXd02 =  -0.005848
 y force CY  |   CYd01 =   0.000081   CYd02 =  -0.000290
 z force CZ  |   CZd01 =  -0.026160   CZd02 =   0.096451
 x mom.  Cl  |   Cld01 =  -0.048572   Cld02 =   0.001091
 y mom.  Cm  |   Cmd01 =  -0.004224   Cmd02 =   0.448054
 z mom.  Cn  |   Cnd01 =  -0.000455   Cnd02 =   0.000109
"""


def make_fake_avl(folder: Path, code: str) -> str:
    """Write a script that stands in for AVL. It runs in the working directory, with the keystrokes in its input."""
    fake_avl = folder / "fake_avl"
    fake_avl.write_text(f"#!{sys.executable}\n{code}")
    fake_avl.chmod(0o755)
    return str(fake_avl)


uses_fake_avl = pytest.mark.skipif(
    sys.platform == "win32", reason="Uses an executable script."
)


@uses_fake_avl
def test_run_with_emulated_avl(tmp_path):
    """The operating point goes to AVL as it expects it, and its results come back in all axes, with units."""
    output = AVL_TOTAL_FORCES + AVL_STABILITY_AXIS_DERIVATIVES
    body = AVL_TOTAL_FORCES + AVL_BODY_AXIS_DERIVATIVES
    fake_avl = make_fake_avl(
        tmp_path,
        "import sys\n"
        "open('keystrokes.txt', 'w').write(sys.stdin.read())\n"
        f"open('output.txt', 'w').write({output!r})\n"
        f"open('body_axis_derivatives.txt', 'w').write({body!r})\n",
    )
    airplane = make_flapped_wing_airplane(aileron_deflection=5, elevator_deflection=-10)
    airplane.c_ref = 0.8
    op_point = asb.OperatingPoint(
        velocity=10, alpha_deg=3, beta_deg=4, p=0.1, q=0.2, r=-0.3
    )
    aero = asb.AVL(
        airplane,
        op_point,
        xyz_ref=[0.3, 0, 0.1],
        avl_command=fake_avl,
        working_directory=tmp_path,
        timeout=60,
    ).run(run_command="d2 pm 0")

    ### In AVL, "r", "p" and "y" set the roll, pitch and yaw rates p b / 2V, q c / 2V and r b / 2V
    keystrokes = (tmp_path / "keystrokes.txt").read_text().split("\n")
    inputs = {k[:3]: float(k[4:]) for k in keystrokes if k[1:2] == " " and k[0] in "abrpy"}  # fmt: skip
    assert inputs == pytest.approx(
        {"a a": 3, "b b": 4, "r r": 0.04, "p p": 0.008, "y y": -0.12}
    )
    assert "v 10.0" in keystrokes
    mach = [float(k.removeprefix("mn ")) for k in keystrokes if k.startswith("mn ")]
    assert mach == pytest.approx([10 / 340.3], rel=1e-4)
    assert keystrokes.index("d2 pm 0") == keystrokes.index("x") - 1
    assert "0.3 0.0 0.1" in (tmp_path / "airplane.avl").read_text().split("\n")

    assert [aero[key] for key in ("alpha_deg", "beta_deg", "mach")] == [3, 4, 0.029]
    assert [aero[key] for key in "pqr"] == pytest.approx([0.1, 0.2, -0.3])
    assert aero["x_np"] == 0.60418
    with pytest.raises(KeyError, match="'Xnp' is now 'x_np'"):
        aero["Xnp"]
    assert aero["Clb Cnr / Clr Cnb"] == pytest.approx(0.50485, rel=1e-3)  # As AVL does

    ### AVL's body axes point forward, right and down; geometry axes point back, right and up
    qS = 0.5 * 1.225 * 10**2 * 8
    F_b = qS * np.array([0.01115, 0.00248, -0.33563])
    M_b = qS * np.array([8 * -0.07757, 0.8 * 0.02037, 8 * -0.00252])
    flip = np.array([-1, 1, -1])
    assert np.array(aero["F_b"]) == pytest.approx(F_b, rel=1e-5)
    assert np.array(aero["F_g"]) == pytest.approx(F_b * flip, rel=1e-5)
    assert np.array(aero["M_b"]) == pytest.approx(M_b, rel=1e-5)
    assert np.array(aero["M_g"]) == pytest.approx(M_b * flip, rel=1e-5)
    assert [aero["l_b"], aero["m_b"], aero["n_b"]] == list(aero["M_b"])

    ### In wind axes, x points into the wind
    x_w = np.array([np.cosd(3) * np.cosd(4), np.sind(4), np.sind(3) * np.cosd(4)])
    assert aero["M_w"][0] == pytest.approx(M_b @ x_w, rel=1e-5)
    assert np.linalg.norm(aero["M_w"]) == pytest.approx(np.linalg.norm(M_b))
    assert -aero["D"] == aero["F_w"][0] == pytest.approx(F_b @ x_w, rel=1e-4)
    assert aero["L"] == pytest.approx(0.33575 * qS, rel=1e-4)

    ### A batch, here of reference points, runs AVL once for each point; a file holds one
    points = np.array([[0.3, 0, 0.1], [0.5, 0, 0.1]])
    batch = asb.AVL(
        airplane, op_point, xyz_ref=points, avl_command=fake_avl, working_directory=tmp_path, timeout=60
    ).run()
    assert np.shape(batch["CL"]) == (2,) and np.shape(batch["F_g"]) == (2, 3)
    assert "0.5 0.0 0.1" in (tmp_path / "airplane.avl").read_text().split("\n")
    with pytest.raises(ValueError, match="An .avl file needs a single reference point"):
        asb.AVL(airplane, None, xyz_ref=points).write_avl()


@uses_fake_avl
def test_timeout(tmp_path):
    """If AVL hangs, it is stopped, and the user reads what to do."""
    analysis = asb.AVL(
        airplane=make_flapped_wing_airplane(),
        op_point=asb.OperatingPoint(velocity=10),
        avl_command=make_fake_avl(tmp_path, "import time\ntime.sleep(60)\n"),
        timeout=0.1,
    )
    with pytest.warns(UserWarning, match="`timeout`"):
        with pytest.raises(FileNotFoundError, match="`avl_command`"):
            analysis.run()


@uses_fake_avl
def test_missing_airfoil_file_raises(tmp_path):
    """If AVL reports that it could not open an airfoil file, an error is raised. (AVL goes on with a flat airfoil.)"""
    analysis = asb.AVL(
        airplane=make_flapped_wing_airplane(),
        op_point=asb.OperatingPoint(velocity=10),
        avl_command=make_fake_avl(
            tmp_path,
            "print(' **   Airfoil file not found  : airplane.avl.af0')\n"
            "open('output.txt', 'w').close()\n",
        ),
        timeout=60,
    )
    with pytest.raises(FileNotFoundError, match="airplane.avl.af0"):
        analysis.run()


def test_options_in_avl_file():
    """The keywords and the order of the numbers are those of AVL's documentation, `avl_doc.txt`."""
    options: dict[type | str, dict[str, Any]] = {
        asb.AVL: dict(
            wing_level_spanwise_spacing=False,
            component=4,
            no_wake=True,
            no_alpha_beta=True,
            no_load=True,
            drag_polar=dict(CL1=-0.5, CD1=0.02, CL2=0.1, CD2=0.01, CL3=1.2, CD3=0.03),
        )
    }
    xsec_options: dict[type | str, dict[str, Any]] = {
        asb.AVL: dict(
            cl_alpha_factor=1.1, spanwise_resolution=7, spanwise_spacing="-sine"
        )
    }
    slat = asb.ControlSurface(trailing_edge=False, hinge_point=0.15, deflection_deg=2)
    wing = asb.Wing(
        name="Left wing",
        xsecs=[
            asb.WingXSec(
                xyz_le=[0.1 * y, y, 0.2],
                chord=1.5,
                twist_deg=3,
                airfoil=asb.Airfoil("naca0010"),
                control_surfaces=[slat],
                analysis_specific_options=xsec_options,
            )
            for y in (-2, 0)
        ],
        analysis_specific_options=options,
    )
    airplane = asb.Airplane(
        name="Glider",
        wings=[wing, asb.Wing(symmetric=True, xsecs=wing.xsecs[1:] * 2)],
        s_ref=3,
        c_ref=1.5,
        b_ref=2,
        analysis_specific_options={asb.AVL: dict(profile_drag_coefficient=0.004)},
    )
    text = asb.AVL(
        airplane,
        op_point=None,
        xyz_ref=[1, 2, 3],
        ground_effect_height=-1.5,
    ).write_avl()
    lines = [
        line.split("!")[0].split()
        for line in text.split("\n")
        if line and line[0] != "#"
    ]

    # Mach; the symmetries in y and z, and the height of the ground; S, c, b; the reference point; the profile drag
    assert lines[0] == ["Glider"]
    header = [[float(x) for x in line] for line in lines[1:6]]
    assert header == [[0], [0, 1, -1.5], [3, 1.5, 2], [1, 2, 3], [0.004]]

    first_wing = lines[6 : lines.index(["SURFACE"], 7)]
    assert first_wing[:3] == [["SURFACE"], ["Left", "wing"], ["12", "1"]]
    for keyword in ("NOWAKE", "NOALBE", "NOLOAD"):
        assert [keyword] in first_wing
        assert lines.count([keyword]) == 1
    assert first_wing[first_wing.index(["COMPONENT"]) + 1] == ["4"]
    assert first_wing[first_wing.index(["CDCL"]) + 1] == "-0.5 0.02 0.1 0.01 1.2 0.03".split()  # fmt: skip
    assert first_wing[first_wing.index(["SECTION"]) + 1] == "-0.2 -2 0.2 1.5 3 7 -2".split()  # fmt: skip
    assert first_wing[first_wing.index(["CLAF"]) + 1] == ["1.1"]
    # A hinge of a leading-edge device has a negative position
    assert first_wing[first_wing.index(["CONTROL"]) + 1][1:3] == ["2", "-0.15"]
    assert lines.index(["YDUPLICATE"]) > lines.index(["SURFACE"], 7)  # Only the second

    # The height of the ground alone turns it on, as in `VortexLatticeMethod`; the deprecated `ground_effect` must agree
    with pytest.warns(DeprecationWarning, match="leave it out"):
        assert asb.AVL(airplane, None, [1, 2, 3], ground_effect=True, ground_effect_height=-1.5).write_avl() == text
    with pytest.raises(ValueError, match="give the z-location of the ground"):
        asb.AVL(airplane, asb.OperatingPoint(), ground_effect=True)
    with pytest.raises(ValueError, match="`ground_effect=False` and a `ground_effect_height` disagree"):
        asb.AVL(airplane, asb.OperatingPoint(), ground_effect=False, ground_effect_height=-1.5)
    with pytest.raises(ValueError, match="on or below the ground, which is at z = 0.3"):
        asb.AVL(airplane, asb.OperatingPoint(), ground_effect_height=0.3).write_avl()


def test_fuselage_file():
    """From the end along the top to the nose, and back along the bottom. A cross-section counts by its area."""
    fuselage = asb.Fuselage(
        name="Body",
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0.2, z], width=width, height=height)
            for x, z, width, height in [(1, 0.1, 0.4, 0.9), (3, 0.2, 0.2, 0.2)]
        ],
    )
    name, *points = asb.AVL._write_avl_bfile(fuselage).split("\n")
    assert name == "Body"
    points = np.array([[float(x) for x in point.split()] for point in points])
    assert points == pytest.approx(np.array([[3, 0.3], [1, 0.4], [3, 0.1]]))


def test_write_avl_to_a_string_or_a_file(tmp_path, monkeypatch):
    """
    `write_avl()` returns the contents of the file, and writes nothing without a filepath. (It used to raise an error, and
    to write airfoils to "None.af0".)
    """
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.vanilla import (
        airplane,
    )

    monkeypatch.chdir(tmp_path)
    analysis = asb.AVL(airplane=airplane, op_point=asb.OperatingPoint(alpha_deg=10))
    assert airplane.name in analysis.write_avl()
    assert list(tmp_path.iterdir()) == []

    returned_string = analysis.write_avl(tmp_path / "airplane.avl")
    assert (tmp_path / "airplane.avl").read_text() == returned_string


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
    assert asb.AVL._parse_unformatted_data_output("CLtot =   1.01454") == {
        "CLtot": 1.01454
    }

    # Multiline, with the last value at end-of-string
    assert asb.AVL._parse_unformatted_data_output("CLtot = 1.0\nCDtot = 0.5") == {
        "CLtot": 1.0,
        "CDtot": 0.5,
    }

    # Its name in 4.6, which is not part of the API since 5.0
    avl = asb.AVL(asb.Airplane(wings=[]), asb.OperatingPoint())
    for owner in (avl, asb.AVL):
        with pytest.warns(DeprecationWarning, match="`AVL.parse_unformatted_data_output` is now `AVL._parse_unformatted_data_output`"):
            assert owner.parse_unformatted_data_output("CLtot = 1.0") == {"CLtot": 1.0}

    # Identifier followed only by blanks to end-of-string
    result = asb.AVL._parse_unformatted_data_output("CLtot =    ")
    assert list(result.keys()) == ["CLtot"]
    assert np.isnan(result["CLtot"])

    # A realistic AVL output block should parse identically with or without a
    # trailing newline.
    s = (
        "  Alpha =   0.43348     pb/2V =  -0.00000\n"
        "  CLtot =   1.01454\n"
        "  CDvis =   0.00000     CDind = 0.0291513\n"
    )
    parsed_with_newline = asb.AVL._parse_unformatted_data_output(s)
    parsed_without_newline = asb.AVL._parse_unformatted_data_output(s.rstrip("\n"))
    assert parsed_with_newline == parsed_without_newline
    assert parsed_with_newline["CLtot"] == 1.01454


def test_parse_a_key_that_appears_twice():
    """This is an error, unless the user says which one counts."""
    text = "CLtot = 1.0\nCDtot = 0.5\nCLtot = 2.0"
    parse = asb.AVL._parse_unformatted_data_output
    with pytest.raises(ValueError, match="CLtot"):
        parse(text)
    assert parse(text, overwrite=False) == {"CLtot": 1, "CDtot": 0.5}
    assert parse(text, overwrite=True) == {"CLtot": 2, "CDtot": 0.5}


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
        op_point=asb.OperatingPoint(velocity=20, alpha_deg=8, beta_deg=6),
    )
    res = analysis._convert_axes_of_results(
        analysis._parse_unformatted_data_output(body_axis_results, data_identifier=" =")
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
    flap = asb.ControlSurface(symmetric=True, deflection_deg=10)
    aileron = asb.ControlSurface(symmetric=False, deflection_deg=2)

    def run(*control_surfaces):
        res = asb.AVL(
            airplane=make_wing_airplane(*control_surfaces),
            op_point=asb.OperatingPoint(velocity=10, alpha_deg=0),
        ).run()
        return np.array([res["CL"], res["Cl"], res["Cm"]])

    assert run([flap], [aileron], [], [flap]) == pytest.approx(
        run([flap], [], [], []) + run([], [aileron], [], []) + run([], [], [], [flap]),
        abs=1e-4,
    )


def _left_panel(order=1):
    """A left wing with dihedral, a cambered airfoil, washout and a flap on its inner section."""
    xsecs = [
        asb.WingXSec(
            xyz_le=[0.1 * y, -y, 0.05 * y],
            chord=0.2 - 0.1 * y,
            twist_deg=3 - 4 * y,
            airfoil=asb.Airfoil("naca4412"),
            # Without AVL's thickness correction, as the VLM has none: with it, AVL's lift is 9% higher here
            analysis_specific_options={asb.AVL: {"cl_alpha_factor": 1}},
        )
        for y in (0, 0.5, 1)
    ]
    xsecs[0].control_surfaces = [asb.ControlSurface(name="flap", deflection_deg=5)]
    return asb.Airplane(
        wings=[asb.Wing(name="Left", xsecs=xsecs)], s_ref=0.15, c_ref=0.15, b_ref=1
    )


def test_left_wing_is_written_from_its_tip(tmp_path):
    """
    AVL turns the incidence (Ainc) and the controls about the axis from each section to the next, so a wing that runs
    toward -y is written from its tip, toward +y. Then Ainc is the twist, and the file gives back the same wing.
    """
    airplane = _left_panel()
    path = tmp_path / "left.avl"
    airplane.export_AVL(path)
    text = path.read_text()
    lines = [line.split("!")[0].split() for line in text.split("\n") if line and line[0] != "#"]
    sections = [lines[i + 1] for i, line in enumerate(lines) if line == ["SECTION"]]
    assert [float(s[1]) for s in sections] == [-1, -0.5, 0]
    assert [float(s[4]) for s in sections] == [-1, 1, 3]
    controls = [i for i, line in enumerate(lines) if line == ["CONTROL"]]
    starts = [i for i, line in enumerate(lines) if line == ["SECTION"]]
    assert starts[1] < controls[0] < starts[2] < controls[1]  # On the inner section, now the last one

    (wing,) = asb.Airplane.from_AVL(path).wings
    (given,) = airplane.wings
    assert wing.mesh_body()[0] == pytest.approx(given._reversed().mesh_body()[0], abs=1e-5)
    assert [surf.deflection_deg for x in wing.xsecs for surf in x.control_surfaces] == [5]
    assert wing.xsecs[1].control_surfaces[0].name == "flap"


@requires_avl
def test_left_wing_in_avl():
    """In AVL, a left wing has the lift of the right one, and the opposite roll, as in `VortexLatticeMethod`."""
    op_point = asb.OperatingPoint(velocity=20, alpha_deg=2)
    left = _left_panel()
    right = left.copy()
    for xsec in right.parts[0].xsecs:  # The wing as given: `airplane.wings` gives read-only copies
        xsec.xyz_le = xsec.xyz_le * np.array([1, -1, 1])
    avl_left, avl_right = (asb.AVL(a, op_point, timeout=60).run() for a in (left, right))
    vlm = asb.VortexLatticeMethod(left, op_point, spanwise_resolution=8).run()
    assert avl_left["CL"] > 0.5
    for key, sign in dict(CL=1, Cm=1, Cl=-1, Cn=-1).items():
        assert avl_left[key] == pytest.approx(sign * avl_right[key], rel=1e-3, abs=1e-4), key
        assert avl_left[key] == pytest.approx(vlm[key], rel=0.05, abs=0.005), key


@requires_avl
def test_symmetric_wing_drawn_on_either_side_from_either_end():
    """
    In AVL, a symmetric wing has the same results drawn on the right or the left, from its root or from its tip, in
    sideslip and roll too. (Before, the reference span of a wing drawn on the left from its root was -0.52 m instead of 9.08 m.)
    """

    def run(side, order):
        rows = [([0.0, 0.3, 0.05], 1.2, 3.0), ([0.15, 2.0, 0.2], 1.0, 1.0), ([0.5, 4.5, 0.6], 0.5, -2.0)]
        xsecs = [
            asb.WingXSec(xyz_le=[x, side * y, z], chord=c, twist_deg=t, airfoil=asb.Airfoil("naca4412"))
            for (x, y, z), c, t in rows
        ]
        airplane = asb.Airplane(wings=[asb.Wing(symmetric=True, xsecs=xsecs[::order])], xyz_ref=[0.25, 0, 0])
        op_point = asb.OperatingPoint(velocity=20, alpha_deg=4, beta_deg=3, p=0.05)
        return asb.AVL(airplane, op_point, timeout=60).run()

    right = run(1, 1)
    for side, order in [(-1, 1), (1, -1), (-1, -1)]:
        drawn = run(side, order)
        for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
            assert drawn[key] == pytest.approx(right[key], rel=1e-3, abs=1e-5), (side, order, key)
