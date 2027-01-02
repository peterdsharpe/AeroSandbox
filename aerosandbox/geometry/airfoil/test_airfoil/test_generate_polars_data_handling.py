"""
Tests for Airfoil.generate_polars() data handling and the polar functions that it makes.

Most of these tests monkeypatch asb.XFoil with a synthetic-data stand-in, so they do not require the xfoil binary.
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


class FakeXFoil:
    """A stand-in for asb.XFoil that returns plausible synthetic polar data."""

    def __init__(self, airfoil, Re, **kwargs):
        self.airfoil = airfoil
        self.Re = Re

    def alpha(self, *, alpha_deg):
        alpha = onp.reshape(onp.asarray(alpha_deg, dtype=float), -1)
        return {
            "alpha_deg": alpha,
            "CL": 0.11 * alpha,
            "CD": 0.01 + 2e-4 * alpha**2,
            "CDp": 0.005 + 1e-4 * alpha**2,
            "CM": -0.002 * alpha,
            "Cpmin": -1 - 0.1 * onp.abs(alpha),
            "Xcpmin": 0.3 * onp.ones_like(alpha),
            "Chinge": 0.01 * alpha,
            "Top_Xtr": 0.7 - 0.02 * alpha,
            "Bot_Xtr": 0.7 + 0.02 * alpha,
        }


@pytest.fixture
def fake_xfoil(monkeypatch):
    import aerosandbox.aerodynamics.aero_2D as aero_2D

    monkeypatch.setattr(aero_2D, "XFoil", FakeXFoil)


def test_generate_polars_symmetric_data_mirroring(fake_xfoil):
    """
    With make_symmetric_polars=True, sign-sensitive columns must be mirrored correctly:
    alpha/CL/CM/Chinge are antisymmetric, CD/CDp/Re/Cpmin/Xcpmin are symmetric, and
    Top_Xtr/Bot_Xtr swap with each other.
    """
    af = asb.Airfoil("naca0012")
    af.generate_polars(
        alphas_deg=np.linspace(0, 10, 6),
        Res=np.geomspace(1e5, 1e6, 2),
        make_symmetric_polars=True,
    )
    data = af.xfoil_data

    n = len(data["alpha_deg"]) // 2
    first = {k: v[:n] for k, v in data.items()}
    second = {k: v[n:] for k, v in data.items()}

    for key in ["alpha_deg", "CL", "CM", "Chinge"]:  # Antisymmetric quantities
        assert second[key] == pytest.approx(-first[key])

    for key in ["CD", "CDp", "Re", "Cpmin", "Xcpmin"]:  # Symmetric quantities
        assert second[key] == pytest.approx(first[key])

    # Top- and bottom-surface transition locations swap when mirrored:
    assert second["Top_Xtr"] == pytest.approx(first["Bot_Xtr"])
    assert second["Bot_Xtr"] == pytest.approx(first["Top_Xtr"])

    # Physical sanity: transition locations are x/c values, so they must be non-negative.
    assert onp.all(onp.array(data["Top_Xtr"]) >= 0)
    assert onp.all(onp.array(data["Bot_Xtr"]) >= 0)


@pytest.mark.parametrize("folder", ["", "new/folder/"])
def test_generate_polars_cache(fake_xfoil, tmp_path, monkeypatch, folder):
    """
    The second airfoil takes its polars from the file, without XFoil. The folder of the file is made if necessary. (A
    file without a folder crashed in `os.makedirs("")`.)
    """
    monkeypatch.chdir(tmp_path)
    kwargs: dict[str, Any] = dict(
        alphas_deg=np.linspace(-5, 5, 6),
        Res=np.geomspace(1e5, 1e6, 2),
        cache_filename=f"{folder}polars_cache.json",
    )
    first, second = asb.Airfoil("naca0012"), asb.Airfoil("naca0012")
    first.generate_polars(**kwargs)

    monkeypatch.setattr(FakeXFoil, "alpha", None)
    second.generate_polars(**kwargs)
    assert second.xfoil_data["CL"] == pytest.approx(
        0.11 * second.xfoil_data["alpha_deg"]
    )
    assert second.CL_function(alpha_deg=4, Re=3e5) == first.CL_function(alpha_deg=4, Re=3e5)


def test_polars_from_XFoil_data():
    """
    The polar functions of a NACA 0012, from a file with XFoil's results. Below stall, they go through these. Beyond,
    they are those of a flat plate, and with Mach number, lift follows the Prandtl-Glauert rule, until there is wave
    drag.
    """
    af = asb.Airfoil("naca0012")
    af.generate_polars(cache_filename=Path(__file__).parent / "naca0012.json")
    data = af.xfoil_data
    is_attached = (np.abs(data["alpha_deg"]) < 9) & (data["Re"] > 2e5)
    assert np.sum(is_attached) > 50
    alpha, Re, CL, CD, CM = (
        data[key][is_attached] for key in ("alpha_deg", "Re", "CL", "CD", "CM")
    )
    assert af.CL_function(alpha_deg=alpha, Re=Re) == pytest.approx(CL, abs=0.03)
    assert af.CD_function(alpha_deg=alpha, Re=Re) == pytest.approx(CD, rel=0.05)
    assert af.CM_function(alpha_deg=alpha, Re=Re) == pytest.approx(CM, abs=0.01)
    # The angle in degrees by name, as everywhere; `alpha` was its name in version 4
    with pytest.raises(TypeError, match="`alpha` is now `alpha_deg`"):
        af.CD_function(alpha=2, Re=1e6)  # ty: ignore[missing-argument, unknown-argument]  # On purpose
    with pytest.raises(TypeError, match="give `alpha_deg`, `Re`, `mach` by name"):
        af.CM_function(2, 1e6)  # ty: ignore[missing-argument, too-many-positional-arguments]  # On purpose

    # Upside down, and after a full turn
    alpha = np.array([2.0, 8.0, 45.0, 90.0])
    CL, CD = af.CL_function(alpha_deg=alpha, Re=1e6), af.CD_function(alpha_deg=alpha, Re=1e6)
    assert af.CL_function(alpha_deg=-alpha, Re=1e6) == pytest.approx(-CL, abs=0.03)
    assert af.CD_function(alpha_deg=-alpha, Re=1e6) == pytest.approx(CD, rel=0.05)
    assert af.CL_function(alpha_deg=alpha + 360, Re=1e6) == pytest.approx(CL)
    # In the model of Truong (2020), the suction of the round nose gives 0.09
    assert CL[3] == pytest.approx(0, abs=0.2)
    assert CD[3] == pytest.approx(1.98, rel=0.1)  # Hoerner, "Fluid-Dynamic Drag"

    def ratio(function, mach):
        return function(alpha_deg=2, Re=1e6, mach=mach) / function(alpha_deg=2, Re=1e6)

    for function in (af.CL_function, af.CM_function):
        assert ratio(function, 0.5) == pytest.approx(1 / (1 - 0.5**2) ** 0.5, rel=0.03)
    assert ratio(af.CD_function, 0.5) == pytest.approx(1)
    assert ratio(af.CD_function, 0.85) > 3
    # Linear theory for the lift slope: 4 / beta instead of 2 pi
    assert ratio(af.CL_function, 1.5) == pytest.approx(
        4 / (1.5**2 - 1) ** 0.5 / (2 * np.pi), rel=0.1
    )


def test_plot_polars(fake_xfoil):
    """Lift, drag, moment, and lift-to-drag ratio, with a line for each Reynolds number."""
    af = asb.Airfoil("naca0012")
    alphas, Res = np.linspace(-5, 5, 6), np.array([1e5, 1e6])
    af.generate_polars(alphas_deg=alphas, Res=Res)
    af.plot_polars(alphas_deg=alphas, Res=Res, show=False)
    axes = plt.gcf().axes
    for ax, function in zip(
        axes, [af.CL_function, af.CD_function, af.CM_function], strict=False
    ):
        for line, Re in zip(ax.lines, Res, strict=True):
            assert line.get_ydata() == pytest.approx(function(alpha_deg=alphas, Re=Re))
    CL, CD, _, lift_to_drag = [onp.asarray(ax.lines[0].get_ydata()) for ax in axes]
    assert lift_to_drag == pytest.approx(CL / CD)


@pytest.mark.parametrize("Re", [1e5, 2e5, 1e6])
def test_generate_polars_at_a_single_reynolds_number(fake_xfoil, Re):
    """
    The standard deviation of the constant Re is not exactly zero for some values, due to rounding.
    It must not change the scale of the alpha axis, which made CL wrong by a factor of 2 to 10.
    """
    af = asb.Airfoil("naca0012")
    af.generate_polars(
        alphas_deg=np.linspace(-8, 12, 21),
        Res=np.array([Re]),
        include_compressibility_effects=False,
    )
    assert af.CL_function(alpha_deg=4, Re=Re) == pytest.approx(0.44, rel=0.01)
    assert af.CD_function(alpha_deg=4, Re=Re) == pytest.approx(0.0132, rel=0.02)


def test_generate_polars_accepts_lists(fake_xfoil):
    alphas, Res = [-5, 0, 5], [1e5, 1e6]
    CLs = []
    options: list[dict[str, Any]] = [
        dict(alphas_deg=alphas, Res=Res),
        dict(alphas_deg=np.array(alphas), Res=np.array(Res)),
    ]
    for kwargs in options:
        af = asb.Airfoil("naca0012")
        af.generate_polars(**kwargs)
        CLs.append(af.CL_function(alpha_deg=4, Re=3e5))
    assert CLs[0] == CLs[1]
