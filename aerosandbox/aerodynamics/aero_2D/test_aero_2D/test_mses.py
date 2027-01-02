"""
Tests of the interface to MSES, which do not need MSES, MSET and MPLOT.

They replace `subprocess.run` by stand-ins for these programs.
"""

import subprocess
from pathlib import Path

import pytest

import aerosandbox as asb


class FakePrograms:
    """Stands in for `subprocess.run`. Records what each program gets."""

    def __init__(self, diverges_at_mach=(), mset_error=None):
        self.diverges_at_mach = diverges_at_mach
        self.mset_error = mset_error
        self.mesh_alphas = []
        self.cases = []  # Mach number, angle of attack, Reynolds number
        self.trips = []  # As the two numbers in the file

    def __call__(self, command, input, cwd, **kwargs):
        stdout = ""
        if '"mset"' in command:
            if self.mset_error is not None:
                raise subprocess.CalledProcessError(
                    returncode=1, cmd="mset", output="", stderr=self.mset_error
                )
            self.mesh_alphas.append(float(input.split("\n")[10]))
        elif '"mses"' in command:
            lines = (Path(cwd) / "mses.case").read_text().split("\n")
            mach, _, alpha = lines[2].split("|")[0].split()
            self.cases.append((float(mach), float(alpha), float(lines[4].split()[0])))
            self.trips.append([float(x) for x in lines[5].split("|")[0].split()])
            if float(mach) not in self.diverges_at_mach:
                stdout = "Converged on tolerance"
        elif '"mplot"' in command:
            mach, alpha, _ = self.cases[-1]
            stdout = f" Ma  =  {mach}   alfa =  {alpha}\n CL  =  0.5   top Xtr =  0.3   bot Xtr =  0.9\n"
        else:
            raise ValueError(f"Unexpected command: {command}")
        return subprocess.CompletedProcess(
            command, returncode=0, stdout=stdout, stderr=""
        )


@pytest.fixture
def run_mses(monkeypatch):
    def run(programs, options=None, **kwargs):
        monkeypatch.setattr(subprocess, "run", programs)
        return asb.MSES(
            airfoil=asb.Airfoil("naca0012"),
            use_xvfb=False,
            verbosity=0,
            **(options or {}),
        ).run(**kwargs)

    return run


def test_sweep_with_an_unconverged_point(run_mses, capsys):
    """
    That point is left out, and the next one starts from a new mesh, for its own angle of attack. With
    `verbosity=0`, nothing is printed.
    """
    programs = FakePrograms(diverges_at_mach=[0.7])
    result = run_mses(
        programs, alpha_deg=[1, 2, 3, 4], Re=1e6, mach=[0.6, 0.7, 0.5, 0.4]
    )

    assert programs.cases == [
        (0.6, 1, 1e6),
        (0.7, 2, 1e6),
        (0.5, 3, 1e6),
        (0.4, 4, 1e6),
    ]
    assert programs.mesh_alphas == [1, 3]
    assert capsys.readouterr().out == ""
    assert list(result["mach"]) == [0.6, 0.5, 0.4]
    assert list(result["alpha_deg"]) == [1, 3, 4]
    assert list(result["Top_Xtr"]) == [0.3] * 3  # As in the results of XFoil
    assert list(result["Bot_Xtr"]) == [0.9] * 3
    with pytest.raises(KeyError, match="'xtr_top' is now 'Top_Xtr'"):  # The key of version 4
        result["xtr_top"]


def test_trips(run_mses):
    """
    The trip on the upper surface comes first: Drela, "A User's Guide to MSES 3.05", 2007, Section 1.2, "XTRS1
    XTRP1", where S is the suction side, and P the pressure side.
    https://web.mit.edu/drela/Public/web/mses/mses.pdf
    """
    programs = FakePrograms()
    run_mses(programs, options={"xtr_upper": 0.1, "xtr_lower": 0.6})
    assert programs.trips == [[0.1, 0.6]]


def test_terminate_after_an_unconverged_point(run_mses):
    """This used to be ignored if `verbosity` was 0."""
    programs = FakePrograms(diverges_at_mach=[0.7])
    result = run_mses(
        programs,
        options={"behavior_after_unconverged_run": "terminate"},
        alpha_deg=2,
        mach=[0.6, 0.7, 0.8],
    )
    assert len(programs.cases) == 2
    assert list(result["mach"]) == [0.6]


def test_no_converged_runs_returns_empty_dict(run_mses):
    """This used to be a KeyError."""
    assert run_mses(FakePrograms(diverges_at_mach=[0.7]), mach=0.7) == {}


@pytest.mark.parametrize(
    "stderr, error, message",
    [
        # Used to be ignored, so that MSES ran without a mesh, and failed later
        ("Some other failure", subprocess.CalledProcessError, "mset"),
        ("Xlib: BadName (named color or font does not exist)", RuntimeError, "X11"),
    ],
)
def test_mset_failure(run_mses, stderr, error, message):
    with pytest.raises(error, match=message):
        run_mses(FakePrograms(mset_error=stderr), alpha_deg=3)


@pytest.mark.parametrize("mset_alpha, expected", [(None, 7.0), (4.0, 4.0)])
def test_mset_alpha(run_mses, mset_alpha, expected):
    """The first mesh is for `mset_alpha`, or, if that is None, for the first angle of attack."""
    programs = FakePrograms()
    run_mses(programs, options={"mset_alpha_deg": mset_alpha}, alpha_deg=[7.0, 8.0])
    assert programs.mesh_alphas == [expected]
