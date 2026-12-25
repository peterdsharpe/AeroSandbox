"""
Tests for the AeroSandbox XFoil interface.

Most of these tests exercise the keystroke-generation and output-parsing logic directly,
and hence do NOT require the XFoil binary. Tests that do require the binary are gated
behind a skipif and will skip cleanly if XFoil is not on PATH.
"""

import shutil
import sys

import pandas as pd
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

xfoil_present = shutil.which("xfoil") is not None


def make_airfoil() -> asb.Airfoil:
    return asb.Airfoil("naca2412")


def capture_run_commands(xf: asb.XFoil):
    """
    Replaces xf._run_xfoil with a stub that records the keystroke commands it receives,
    so that run-scheduling logic can be tested without the XFoil binary.

    Returns a list; after calling xf.alpha() / xf.cl(), the list contains the individual
    keystroke lines that would have been sent to XFoil.
    """
    captured_lines = []

    def fake_run_xfoil(run_command: str, read_bl_data_from=None):
        captured_lines.clear()
        captured_lines.extend(run_command.split("\n"))
        return {"alpha": np.array([]), "CL": np.array([])}

    xf._run_xfoil = fake_run_xfoil
    return captured_lines


### Keystrokes


def test_options_reach_xfoil():
    """The defaults of XFoil are Re = 0, which means inviscid flow, n_crit = 9, and no trips."""

    def get_keystrokes(**kwargs):
        xf = asb.XFoil(airfoil=make_airfoil(), **kwargs)
        return xf._default_keystrokes("airfoil.dat", "output.txt")

    inviscid = get_keystrokes()
    assert "load airfoil.dat" in inviscid
    assert not any(k.startswith(("v ", "xtr")) or k == "vpar" for k in inviscid)

    keystrokes = get_keystrokes(
        Re=123456, mach=0.3, n_crit=5, xtr_upper=0.1, xtr_lower=0.2, max_iter=42
    )
    for keystroke in ["v 123456", "m 0.3", "xtr 0.1 0.2", "iter 42"]:
        assert keystroke in keystrokes
    assert keystrokes[keystrokes.index("vpar") :][:4] == [
        "vpar",
        "xtr 0.1 0.2",
        "n 5",
        "",
    ]
    for kwargs in [{"n_crit": 5}, {"xtr_upper": 0.5}, {"xtr_lower": 0.5}]:
        assert "vpar" in get_keystrokes(**kwargs)

    assert "ppar" in keystrokes
    assert "ppar" not in get_keystrokes(xfoil_repanel=False)

    assert "full" in get_keystrokes(full_potential=True)
    assert "full" not in keystrokes

    # XFoil writes the polar's header at "pacc", so a later "cinc" would be missing from it
    assert keystrokes.index("cinc") < keystrokes.index("pacc")


def test_hinge_moment_keystrokes():
    """
    `hinge_point_x=None` turns the hinge moment off. (Previously, it raised a TypeError.) Otherwise, it is
    computed at each point.
    """
    for hinge_point_x, n_expected in [(0.75, 1), (None, 0)]:
        xf = asb.XFoil(airfoil=make_airfoil(), hinge_point_x=hinge_point_x)
        keystrokes = xf._default_keystrokes("airfoil.dat", "output.txt")
        # The hinge is on the camber line, at 2 * 0.02 / 0.6^2 * (0.25 * 0.6 - 0.25^2 / 2) = 0.0132
        fnew = [k.split() for k in keystrokes if k.startswith("fnew")]
        assert len(fnew) == keystrokes.count("hinc") == n_expected
        for _, x, y in fnew:
            assert (float(x), float(y)) == pytest.approx((0.75, 0.0132), abs=2e-4)

        commands = capture_run_commands(xf)
        for run in (xf.alpha, xf.cl):
            run([0.1, 0.2])
            assert commands.count("fmom") == 2 * n_expected


def test_supersonic_mach_raises():
    with pytest.raises(ValueError, match="supersonic"):
        asb.XFoil(airfoil=make_airfoil(), mach=1.0)


### Run-scheduling / ordering logic


@pytest.mark.parametrize("method", ["alpha", "cl"])
@pytest.mark.parametrize(
    "inputs, start_at, expected",
    [
        # With `start_at=None`, "the inputs are run as a single sequence in the order given". They used to be sorted.
        ([5, 3, 4], None, [5, 3, 4]),
        ([-5, 3], None, [-5, 3]),
        # Two sweeps that diverge from `start_at`, whatever the order. "init" starts the second one afresh.
        ([5, -5, 10, -10, 0], 0, [5, 10, "init", 0, -5, -10]),
        (np.array([1.0, 4.0, 3.0]), 2, [3, 4, "init", 1]),
        ([-1, 1], 0, [1, "init", -1]),
        # A single sweep, if all are on the same side
        ([1, 2, 3], 0, [1, 2, 3]),
        (7, 0, [7]),
    ],
)
def test_order_of_runs(method, inputs, start_at, expected):
    xf = asb.XFoil(airfoil=make_airfoil(), hinge_point_x=None)
    commands = capture_run_commands(xf)
    getattr(xf, method)(inputs, start_at=start_at)

    prefix = {"alpha": "a ", "cl": "cl "}[method]
    scheduled = [
        float(line.removeprefix(prefix)) if line.startswith(prefix) else line
        for line in commands
    ]
    assert scheduled == expected


### Process-failure diagnostics

needs_posix = pytest.mark.skipif(
    sys.platform == "win32", reason="Uses a POSIX shell script."
)


def make_fake_xfoil_executable(tmp_path, body: str):
    """
    Creates a small POSIX shell script that stands in for the XFoil executable.
    The script consumes stdin (the keystrokes), then executes `body`.
    """
    script = tmp_path / "fake_xfoil.sh"
    script.write_text("#!/bin/sh\ncat > /dev/null\n" + body + "\n")
    script.chmod(0o755)
    return str(script)


def test_missing_executable_raises_xfoil_error():
    """
    A nonexistent XFoil executable should raise a descriptive XFoilError, not a raw
    FileNotFoundError. (Regression test.)
    """
    xf = asb.XFoil(
        airfoil=make_airfoil(),
        xfoil_command="nonexistent_xfoil_binary_a8f3b2",
    )
    with pytest.raises(asb.XFoil.XFoilError, match="PATH"):
        xf.alpha(5)


@needs_posix
@pytest.mark.parametrize(
    "exit_code, message",
    [(139, "segmentation"), (136, "(?s)floating point.*apt install")],
)
def test_crash_raises_descriptive_error(tmp_path, exit_code, message):
    """These messages could never appear once, so that users got a generic 'no output file' error."""
    xf = asb.XFoil(
        airfoil=make_airfoil(),
        xfoil_command=make_fake_xfoil_executable(tmp_path, f"exit {exit_code}"),
    )
    with pytest.raises(asb.XFoil.XFoilError, match=message):
        xf.alpha(5)


@needs_posix
def test_no_output_file(tmp_path):
    """Without a new output file, there is an error, even if there is one from an earlier run."""
    (tmp_path / "output.txt").write_text(FAKE_POLAR)
    xf = asb.XFoil(
        airfoil=make_airfoil(),
        xfoil_command=make_fake_xfoil_executable(tmp_path, "exit 0"),
        working_directory=tmp_path,
    )
    with pytest.raises(asb.XFoil.XFoilError, match="output file"):
        xf.alpha(5)
    assert (tmp_path / "airfoil.dat").exists()  # For debugging


@needs_posix
def test_timeout(tmp_path):
    xf = asb.XFoil(
        airfoil=make_airfoil(),
        xfoil_command=make_fake_xfoil_executable(tmp_path, "exec sleep 100"),
        timeout=0.05,
    )
    with (
        pytest.warns(UserWarning, match="timed out"),
        pytest.raises(asb.XFoil.XFoilError, match="output file"),
    ):
        xf.alpha(5)


### Output-parsing logic


@needs_posix
def test_malformed_output_file_raises_xfoil_error(tmp_path):
    """
    An output file with no separator line (e.g., truncated output) should raise the
    intended XFoilError; previously it raised UnboundLocalError instead.
    (Regression test.)
    """
    xf = asb.XFoil(
        airfoil=make_airfoil(),
        xfoil_command=make_fake_xfoil_executable(
            tmp_path,
            "printf 'garbage\\nno separator here\\n' > output.txt",
        ),
    )
    with pytest.raises(asb.XFoil.XFoilError, match="malformed"):
        xf.alpha(5)


FAKE_POLAR = """\
       XFOIL         Version 6.99

 Calculated polar for: NACA 2412

 1 1 Reynolds number fixed          Mach number fixed

 xtrf =   1.000 (top)        1.000 (bottom)
 Mach =   0.000     Re =     1.000 e 6     Ncrit =   9.000

   alpha    CL        CD       CDp       CM      Cpmin    Xcpmin   Chinge   Top_Xtr  Bot_Xtr
  ------ -------- --------- --------- -------- -------- -------- -------- -------- --------
   5.000   0.9200   0.00800   0.00150  -0.0500  -1.5000   0.0300  -0.0100   0.4500   0.9000
   3.000   0.7010   0.00612   0.00098  -0.0525  -1.1000   0.0400  -0.0080   0.5715   0.9457
"""


@needs_posix
def test_polar_parsing_without_binary(tmp_path):
    """
    Parses a realistic (fixture) XFoil polar file, without needing the XFoil binary.
    Also checks that results are returned sorted by alpha, as documented.
    """
    polar_file = tmp_path / "polar.txt"
    polar_file.write_text(FAKE_POLAR)

    xf = asb.XFoil(
        airfoil=make_airfoil(),
        xfoil_command=make_fake_xfoil_executable(
            tmp_path,
            f"cp '{polar_file}' output.txt",
        ),
    )
    result = xf.alpha([3, 5])

    assert result["alpha"] == pytest.approx([3, 5])
    assert result["CL"] == pytest.approx([0.7010, 0.9200])
    assert result["CD"] == pytest.approx([0.00612, 0.00800])


@needs_posix
@pytest.mark.parametrize(
    "polar, extra_results",
    [
        pytest.param(
            """\
   alpha    CL        CD       CDp       CM      Cpmin    Chinge   Top_Xtr  Bot_Xtr
  ------ -------- --------- --------- -------- -------- --------- -------- --------
   4.000   0.7167   0.00702   0.00235  -0.0566  -1.3900   0.00513   0.3864   0.9999
""",
            {},
            id="6.97",
        ),
        pytest.param(
            """\
   alpha    CL        CD       CDp       CM      Cpmin    Chinge   Top_Xtr  Bot_Xtr  Top_Itr  Bot_Itr
  ------ -------- --------- --------- -------- -------- --------- -------- -------- -------- --------
   4.000   0.7168   0.00702   0.00117  -0.0566  -1.3904   0.00513   0.3866   0.9999  68.7118 279.0000
""",
            {"Top_Itr": 68.7118, "Bot_Itr": 279},
            id="6.99 for Unix",
        ),
        pytest.param(
            """\
   alpha    CL        CD       CDp       CM      Cpmin   XCpmin   Chinge   Top_Xtr  Bot_Xtr
  ------ -------- --------- --------- -------- -------- -------- -------- -------- --------
   4.000   0.7169   0.00702   0.00235  -0.0567  -1.3896   0.0160  0.00511   0.3865   0.9999
""",
            {"Xcpmin": 0.0160},
            id="6.99 for Windows",
        ),
        pytest.param(
            """\
   alpha    CL        CD       CDp       CM      Cpmin    Top_Xtr  Bot_Xtr
  ------ -------- --------- --------- -------- -------- -------- --------
   4.000   0.7167   0.00702   0.00235  -0.0566  -1.3900   0.3864   0.9999
""",
            {"Chinge": None},
            id="6.97 without hinge moment",  # This used to be an IndexError
        ),
        pytest.param(  # The labels Bot_Xtr and Top_Itr are the wrong way around here
            """\
   alpha    CL        CD       CDp       CM      Cpmin    Chinge    Top_Xtr  Bot_Xtr   Top_Itr  Bot_Itr
  ------ -------- --------- --------- -------- -------- ---------  -------- --------  -------- --------
   4.000   0.7170   0.00702   0.00117  -0.0567  -1.3905   0.00513    0.3862  69.7917   0.9999 279.0000
""",
            {"Top_Itr": 69.7917, "Bot_Itr": 279},
            id="6.996",
        ),
    ],
)
def test_polar_parsing_of_each_xfoil_version(tmp_path, polar, extra_results):
    """
    Each release of XFoil writes different polar columns. These are the polars that real builds
    write for a NACA 2412 at Re = 1e6 and alpha = 4 deg, so they must all give the same results.
    """
    (tmp_path / "polar.txt").write_text(polar)
    xf = asb.XFoil(
        airfoil=make_airfoil(),
        Re=1e6,
        xfoil_command=make_fake_xfoil_executable(
            tmp_path, f"cp '{tmp_path / 'polar.txt'}' output.txt"
        ),
    )
    result = xf.alpha(4)

    expected = {
        "alpha": 4,
        "CL": 0.7168,
        "CD": 0.00702,
        "CM": -0.0566,
        "Cpmin": -1.390,
        "Chinge": 0.00512,
        "Top_Xtr": 0.3864,
        "Bot_Xtr": 0.9999,
        **extra_results,
    }
    for key, value in expected.items():
        if value is None:
            assert key not in result
        else:
            assert result[key] == pytest.approx([value], rel=5e-3), key
    assert pd.DataFrame(result).shape == (1, len(polar.split("\n")[0].split()))


# From real builds, for a NACA 2412 at alpha = 4 deg, Re = 1e6 and Mach 0.3: the first point, one close to the
# stagnation point, and the first one of the wake.
BOUNDARY_LAYERS = {
    "6.97": """\
#    s        x        y     Ue/Vinf    Dstar     Theta      Cf       H
   0.00000  1.00008  0.00126  0.90969  0.008200  0.004236  0.001013     1.898
   1.02541 -0.00004  0.00261  0.00406  0.000074  0.000032  0.021637     2.250
   2.04139  1.00010 -0.00001  0.90969  0.014841  0.005004  0.000000     2.920
""",
    "6.99 for Unix": """\
#    s        x        y     Ue/Vinf    Dstar     Theta      Cf       H       H*        P         m          K          tau         Di
   0.00000  1.00008  0.00126  0.90968  0.008198  0.004236  0.001013    1.8981    1.6039  0.00351  0.00746  0.00511
   1.02541 -0.00004  0.00261  0.00326  0.000075  0.000032  0.021649    2.2479    1.6181  0.00003  0.00007  0.00005
   2.04139  1.00010 -0.00001  0.90968  0.014841  0.005003  0.000000    2.9201
""",
    "6.99 for Windows": """\
#    s        x        y     Ue/Vinf    Dstar     Theta      Cf       H        CD       CT
   0.00000  1.00008  0.00126  0.90965  0.008202  0.004236  0.001012     1.936  0.001380  0.048416
   1.02541 -0.00004  0.00261  0.00458  0.000074  0.000032  0.021689     2.298  0.006347  0.000000
   2.04139  1.00010 -0.00001  0.90965  0.014861  0.005004  0.000000     2.970  0.003772  0.054808
""",
}


@needs_posix
@pytest.mark.parametrize("method", ["alpha", "cl"])
@pytest.mark.parametrize(
    "version",
    [
        "6.97",
        *[
            pytest.param(
                version,
                marks=pytest.mark.xfail(
                    raises=AssertionError,
                    strict=True,
                    reason="XFoil 6.99 writes more columns, which shift all others, so all of `bl_data` is wrong.",
                ),
            )
            for version in ["6.99 for Unix", "6.99 for Windows"]
        ],
    ],
)
def test_boundary_layer_data(tmp_path, method, version):
    """
    Each point gets the data of its own dump file. At a stagnation point, the pressure coefficient of
    compressible flow is ((1 + 0.2 M^2)^3.5 - 1) / (0.7 M^2): 1.0226 at Mach 0.3.
    """
    (tmp_path / "output").write_text(FAKE_POLAR)
    dumps = {
        "alpha": ("dump_a_3.00000000.txt", "dump_a_5.00000000.txt"),
        "cl": ("dump_cl_0.70100000.txt", "dump_cl_0.92000000.txt"),
    }[method]
    dump = BOUNDARY_LAYERS[version]
    (tmp_path / "dump_1").write_text(dump)
    (tmp_path / "dump_2").write_text(dump.replace("0.000000  ", "0.000001  "))
    xf = asb.XFoil(
        airfoil=make_airfoil(),
        Re=1e6,
        mach=0.3,
        include_bl_data=True,
        xfoil_command=make_fake_xfoil_executable(
            tmp_path,
            f"cp '{tmp_path}/output' output.txt\n"
            + "\n".join(
                f"cp '{tmp_path}/dump_{i}' {name}" for i, name in enumerate(dumps, 1)
            ),
        ),
    )
    result = getattr(xf, method)({"alpha": [3, 5], "cl": [0.701, 0.92]}[method])

    assert result["alpha"] == pytest.approx([3, 5])
    first, second = result["bl_data"]
    assert first["cf"].iloc[-1] == 0
    assert second["cf"].iloc[-1] == 1e-6

    assert list(first["s"]) == [0, 1.02541, 2.04139]
    assert list(first["x"]) == [1.00008, -0.00004, 1.00010]
    assert first["theta"][0] == 0.004236
    assert first["H"][0] == pytest.approx(1.9, abs=0.04)
    assert first["Cp"][1] == pytest.approx(1.0226, abs=1e-3)
    assert first["Cp"][0] == pytest.approx(1 - 0.9097**2, rel=0.06)  # Little changed
    assert first["Re_theta"][0] == pytest.approx(0.9097 * 0.004236 * 1e6, rel=1e-3)


### Tests requiring the XFoil binary


@pytest.fixture(scope="session")
def functional_xfoil():
    """
    Skips the requesting test if no functional XFoil binary is available on PATH.

    (Some XFoil builds are present on PATH but unable to run - e.g., builds that crash
    with a floating-point exception at startup - so this checks with a smoke test.)
    """
    if not xfoil_present:
        pytest.skip("XFoil is not on PATH.")
    try:
        result = asb.XFoil(airfoil=make_airfoil(), Re=1e6).alpha(3)
    except asb.XFoil.XFoilError as e:
        if "malformed" in str(
            e
        ):  # XFoil ran; our own parsing of its output is what failed.
            raise
        pytest.skip(f"The XFoil binary on PATH is not functional ({e}).")
    if len(result["alpha"]) == 0:
        pytest.skip("The XFoil binary on PATH did not converge a trivial case.")


def test_xfoil_results(functional_xfoil):
    """
    A NACA 2412 in the wind tunnel, at a Reynolds number of 3.1e6 (Abbott, von Doenhoff & Stivers, NACA Report
    824, 1945): a lift coefficient of about 0.25 at 0 degrees, a lift slope of 0.105 per degree, a moment
    coefficient of -0.05, and a drag coefficient of 0.0065. The point at 60 degrees does not converge, so it
    is left out.
    """
    result = asb.XFoil(airfoil=make_airfoil(), Re=3.1e6).alpha([4, 0, -4, 60])
    assert result["alpha"] == pytest.approx([-4, 0, 4])
    assert result["CL"][1] == pytest.approx(0.25, abs=0.03)
    assert (result["CL"][2] - result["CL"][0]) / 8 == pytest.approx(0.105, rel=0.12)
    assert result["CM"] == pytest.approx([-0.05] * 3, abs=0.01)
    assert result["CD"][1] == pytest.approx(0.0065, abs=0.0015)
    assert result["Chinge"][1] > 0  # XFoil's sign


def test_xfoil_options(functional_xfoil):
    """The options do what they say: trips, turbulence, inviscid flow, the Mach number, lift as the input."""

    def run(**kwargs):
        return asb.XFoil(airfoil=make_airfoil(), **{"Re": 1e6, **kwargs}).alpha(4)

    reference = run()
    tripped = run(xtr_upper=0.1, xtr_lower=0.2)
    assert tripped["Top_Xtr"] == pytest.approx([0.1])
    assert tripped["Bot_Xtr"] == pytest.approx([0.2])
    assert tripped["CD"] > 1.3 * reference["CD"]
    assert run(n_crit=12)["Top_Xtr"] > reference["Top_Xtr"] + 0.02
    assert run(Re=0)["CD"] == 0

    # In inviscid flow, a bit more than by the Prandtl-Glauert rule, which is for thin airfoils
    ratio = run(Re=0, mach=0.4)["CL"] / run(Re=0)["CL"]
    assert 1 < ratio * (1 - 0.4**2) ** 0.5 < 1.04

    by_lift = asb.XFoil(airfoil=make_airfoil(), Re=1e6).cl(reference["CL"])
    assert by_lift["alpha"] == pytest.approx([4], abs=0.01)

    without_hinge = run(hinge_point_x=None)
    assert "Chinge" not in without_hinge
    assert without_hinge["CL"] == pytest.approx(reference["CL"])


def test_xfoil_boundary_layer_data(functional_xfoil):
    """The lift is the integral of the surface pressure."""
    result = asb.XFoil(airfoil=make_airfoil(), Re=1e6, include_bl_data=True).alpha(4)
    if isinstance(result["bl_data"][0].index, pd.MultiIndex):
        pytest.xfail("XFoil 6.99 shifts the columns. See `test_boundary_layer_data()`.")
    surface = result["bl_data"][0].iloc[:279]  # The rest is the wake
    x, y, Cp = [np.append(surface[k], surface[k].iloc[0]) for k in ("x", "y", "Cp")]
    Cp = (Cp[1:] + Cp[:-1]) / 2
    CL = np.sum(Cp * np.diff(x)) * np.cosd(4) + np.sum(Cp * np.diff(y)) * np.sind(4)
    assert CL == pytest.approx(result["CL"][0], rel=0.01)
    assert np.min(surface["Cp"]) == pytest.approx(result["Cpmin"][0], abs=0.01)
