"""
Tests for Airfoil.generate_polars() data handling (cache pathing and symmetric-polar mirroring).

These tests monkeypatch asb.XFoil with a synthetic-data stand-in, so they do not require the xfoil binary.
"""

import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
import pytest


class FakeXFoil:
    """A stand-in for asb.XFoil that returns plausible synthetic polar data."""

    def __init__(self, airfoil, Re, **kwargs):
        self.airfoil = airfoil
        self.Re = Re

    def alpha(self, alpha):
        alpha = onp.reshape(onp.asarray(alpha, dtype=float), -1)
        return {
            "alpha": alpha,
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
        alphas=np.linspace(0, 10, 6),
        Res=np.geomspace(1e5, 1e6, 2),
        make_symmetric_polars=True,
    )
    data = af.xfoil_data

    n = len(data["alpha"]) // 2
    first = {k: v[:n] for k, v in data.items()}
    second = {k: v[n:] for k, v in data.items()}

    for key in ["alpha", "CL", "CM", "Chinge"]:  # Antisymmetric quantities
        assert second[key] == pytest.approx(-first[key])

    for key in ["CD", "CDp", "Re", "Cpmin", "Xcpmin"]:  # Symmetric quantities
        assert second[key] == pytest.approx(first[key])

    # Top- and bottom-surface transition locations swap when mirrored:
    assert second["Top_Xtr"] == pytest.approx(first["Bot_Xtr"])
    assert second["Bot_Xtr"] == pytest.approx(first["Top_Xtr"])

    # Physical sanity: transition locations are x/c values, so they must be non-negative.
    assert onp.all(onp.array(data["Top_Xtr"]) >= 0)
    assert onp.all(onp.array(data["Bot_Xtr"]) >= 0)


def test_generate_polars_cache_filename_without_directory(
    fake_xfoil, tmp_path, monkeypatch
):
    """
    A cache_filename with no directory component (i.e., a bare filename in the current directory)
    should work, rather than crashing in os.makedirs('').
    """
    monkeypatch.chdir(tmp_path)

    af = asb.Airfoil("naca0012")
    af.generate_polars(
        alphas=np.linspace(-5, 5, 6),
        Res=np.geomspace(1e5, 1e6, 2),
        cache_filename="polars_cache.json",
    )

    assert (tmp_path / "polars_cache.json").exists()


@pytest.mark.parametrize("Re", [1e5, 2e5, 1e6])
def test_generate_polars_at_a_single_reynolds_number(fake_xfoil, Re):
    """
    The standard deviation of the constant Re is not exactly zero for some values, due to rounding.
    It must not change the scale of the alpha axis, which made CL wrong by a factor of 2 to 10.
    """
    af = asb.Airfoil("naca0012")
    af.generate_polars(
        alphas=np.linspace(-8, 12, 21),
        Res=np.array([Re]),
        include_compressibility_effects=False,
    )
    assert af.CL_function(4, Re) == pytest.approx(0.44, rel=0.01)
    assert af.CD_function(4, Re) == pytest.approx(0.0132, rel=0.02)


def test_generate_polars_accepts_lists(fake_xfoil):
    alphas, Res = [-5, 0, 5], [1e5, 1e6]
    CLs = []
    for kwargs in [
        dict(alphas=alphas, Res=Res),
        dict(alphas=np.array(alphas), Res=np.array(Res)),
    ]:
        af = asb.Airfoil("naca0012")
        af.generate_polars(**kwargs)
        CLs.append(af.CL_function(alpha=4, Re=3e5))
    assert CLs[0] == CLs[1]


if __name__ == "__main__":
    pytest.main([__file__])
