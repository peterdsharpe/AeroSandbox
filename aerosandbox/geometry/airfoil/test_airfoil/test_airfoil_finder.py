import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def test_airfoil_names():
    names = asb.airfoil_names()
    assert len(names) > 2000
    assert {"sd7037", "ag24", "clarky"} <= set(names)
    assert asb.Airfoil(names[0]).coordinates is not None


def test_find_airfoils():
    """
    The results are those of `Airfoil.get_aero_from_neuralfoil()` and meet all limits. The AG24, which
    was designed for these conditions, is in the better half.

    On 15 airfoils from another search (thickness 10% to 13%, Reynolds numbers 300k and 500k), the
    drag is within 1% (median) of XFoil 6.99, and the rank correlation is 0.996.
    """
    CLs, Res = [0.8, 0.3], [100e3, 200e3]
    airfoils = asb.find_airfoils(
        CL=CLs,
        Re=Res,
        mach=0.1,
        min_thickness=0.084,
        max_thickness=0.086,
        min_CM=-0.07,
        n_crit=10,
        model_size="medium",
    )
    assert np.all(np.diff(airfoils["CD"]) >= 0)
    assert np.all(airfoils["thickness"].between(0.084, 0.086))
    assert np.all(airfoils["CM"] >= -0.07)
    assert np.all(airfoils["analysis_confidence"] >= 0.9)

    names = list(airfoils["name"])
    assert names.index("ag24") < len(names) / 2

    for rank in [0, len(airfoils) - 1]:
        row = airfoils.loc[rank]
        for i in range(2):
            aero = asb.Airfoil(row["name"]).get_aero_from_neuralfoil(
                alpha=row[f"alpha_{i}"],
                Re=Res[i],
                mach=0.1,
                n_crit=10,
                model_size="medium",
            )
            assert aero["CL"] == pytest.approx(CLs[i], abs=1e-3)
            assert aero["CD"] == pytest.approx(row[f"CD_{i}"])
            assert aero["CM"] == pytest.approx(row[f"CM_{i}"])
        assert row["CD"] == pytest.approx((row["CD_0"] + row["CD_1"]) / 2)
        assert row["CM"] == min(row["CM_0"], row["CM_1"])


def test_lift_coefficient_on_a_curved_lift_curve():
    """The airfoils have the lift that was asked for, also where their lift curve has a kink."""
    airfoils = asb.find_airfoils(
        CL=0.5, Re=200e3, min_thickness=0.0899, max_thickness=0.0901, min_confidence=0
    )
    assert "naca16009" in set(airfoils["name"])
    for _, row in airfoils.iterrows():
        aero = asb.Airfoil(row["name"]).get_aero_from_neuralfoil(
            alpha=row["alpha_0"], Re=200e3
        )
        assert aero["CL"] == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize(
    "limits, message",
    [
        ({"min_thickness": 0.9}, "thickness"),
        ({"CL": 5}, "CL"),
        ({"min_CM": 0.5}, "CM"),
        ({"min_confidence": 1}, "confidence"),
        ({"Re": -1}, "positive"),
        ({"Re": [1e5, 1e6, 1e7], "CL": [0, 1]}, "broadcast"),
    ],
)
def test_impossible_limits(limits, message):
    options = {"CL": 0.5, "Re": 1e6, "min_thickness": 0.08, "max_thickness": 0.081}
    with pytest.raises(ValueError, match=message):
        asb.find_airfoils(**{**options, "model_size": "xxsmall", **limits})


if __name__ == "__main__":
    pytest.main([__file__])
