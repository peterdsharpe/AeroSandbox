import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


@pytest.mark.parametrize(
    "name, same_as",
    [
        ("NACA 2412", "naca2412"),
        ("naca-0012", "naca0012"),
        ("SD7037", "sd7037"),
        ("Clark Y", "clarky"),
        ("AG45C-03", "ag45c-03"),
        ("AG45C03", "ag45c03"),
        ("hl73-650REV", "HL73-650rev"),
    ],
)
def test_airfoil_name_in_other_spellings(name, same_as):
    np.testing.assert_array_equal(
        asb.Airfoil(name).coordinates, asb.Airfoil(same_as).coordinates
    )


def test_unknown_airfoil_name():
    with pytest.warns(UserWarning, match="no coordinates"):
        airfoil = asb.Airfoil("not an airfoil")
    with pytest.raises(ValueError, match="'not an airfoil' has no coordinates"):
        airfoil.get_aero_from_neuralfoil(alpha=3, Re=1e6)


if __name__ == "__main__":
    pytest.main([__file__])
