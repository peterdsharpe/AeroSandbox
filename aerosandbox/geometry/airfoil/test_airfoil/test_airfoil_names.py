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
    assert airfoil.coordinates is None
    assert airfoil.n_points() == 0
    for method in (airfoil.x, airfoil.y):
        with pytest.raises(ValueError, match="'not an airfoil' has no coordinates"):
            method()
    with pytest.raises(ValueError, match="'not an airfoil' has no coordinates"):
        airfoil.get_aero_from_neuralfoil(alpha_deg=3, Re=1e6)
    with pytest.raises(ValueError, match="'not an airfoil' has no coordinates"):
        airfoil.TE_thickness
    assert not hasattr(airfoil, "TE_thickness")  # (It raised the `ValueError`)

    wing = asb.Wing(
        xsecs=[asb.WingXSec(xyz_le=[0, y, 0], chord=1, airfoil=airfoil) for y in (0, 1)]
    )
    with pytest.raises(ValueError, match="'not an airfoil' has no coordinates"):
        asb.AeroBuildup(asb.Airplane(wings=[wing]), asb.OperatingPoint()).run()
    for read in (wing.volume, wing.mesh_body, lambda: wing.signed_distance([0.5, 0.5, 0])):  # The wing named, and why
        with pytest.raises(ValueError, match="'not an airfoil' of the wing 'Untitled' has no coordinates: its name"):
            read()
