import pytest

import aerosandbox.tools.units as u
from aerosandbox.library.weights.torenbeek_weights import mass_propeller


def test_mass_propeller():
    """
    Torenbeek (1976), Table 8-9; also Roskam, "Airplane Design", Part V, Eq. 6.14:

        W = 0.108 * (D * P * sqrt(B))^0.78174, in pounds, feet and horsepower.

    A Lockheed C-130H has four-bladed propellers of 13.5 ft and 4591 hp:
    0.108 * (13.5 * 4591 * 2)^0.78174 = 1035 lb.
    """
    mass = mass_propeller(
        propeller_diameter=13.5 * u.foot,
        propeller_power=4591 * u.horsepower,
        n_blades=4,
    )
    assert mass / u.lbm == pytest.approx(1035, rel=1e-3)


if __name__ == "__main__":
    pytest.main([__file__])
