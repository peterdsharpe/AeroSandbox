import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox.library.weights.torenbeek_weights import (
    mass_fuselage_simple,
    mass_propeller,
    mass_wing,
    mass_wing_basic_structure,
    mass_wing_high_lift_devices,
    mass_wing_simple,
)


def make_DC_9_30_wing():
    """Span 93.4 ft, area 1,001 ft^2, taper ratio 0.25, and 24.5 degrees of sweep."""
    span, area = 93.4 * u.foot, 1001 * u.foot**2
    root_chord = 2 * area / span / 1.25
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[y * np.tand(24.5) - chord / 4, y, 0],
                chord=chord,
                airfoil=asb.Airfoil(airfoil),
                control_surfaces=[asb.ControlSurface("flap", hinge_point=0.78)],
            )
            for y, chord, airfoil in [
                (0, root_chord, "naca0012"),
                (span / 2, 0.25 * root_chord, "naca0010"),
            ]
        ],
    )


def test_mass_wing_against_weight_statement():
    """
    The wing of a DC-9-30 weighs 11,391 lb (Stanford AA241, "Sample Aircraft Weight Statements").
    Takeoff weight 108,000 lb. The airspeeds are estimates.
    """
    wing = make_DC_9_30_wing()
    kwargs = {
        "wing": wing,
        "design_mass_TOGW": 108e3 * u.lbm,
        "ultimate_load_factor": 3.75,
        "suspended_mass": (108e3 - 11391) * u.lbm,
    }
    mass = 11391 * u.lbm
    assert mass_wing_simple(**kwargs) == pytest.approx(mass, rel=0.25)
    assert mass_wing(
        **kwargs, never_exceed_airspeed=175, max_airspeed_for_flaps=85
    ) == pytest.approx(mass, rel=0.25)


def test_mass_wing_engine_relief():
    """
    Torenbeek, Appendix C: k_e = 0.95 for two engines on the wing, and 1 for none. `mass_wing` did
    not pass this on to the basic structure, and always assumed two.
    """
    kwargs = {
        "wing": make_DC_9_30_wing(),
        "design_mass_TOGW": 108e3 * u.lbm,
        "ultimate_load_factor": 3.75,
        "suspended_mass": 97e3 * u.lbm,
        "never_exceed_airspeed": 175,
    }
    basic = mass_wing_basic_structure(**kwargs, k_e=1)
    assert mass_wing_basic_structure(**kwargs) == pytest.approx(0.95 * basic)

    flaps = mass_wing_high_lift_devices(kwargs["wing"], max_airspeed_for_flaps=85)
    kwargs["max_airspeed_for_flaps"] = 85
    assert mass_wing(**kwargs, k_e=1) == pytest.approx(
        basic + 1.2 * (flaps + 0.015 * basic)
    )
    assert mass_wing(**kwargs) == pytest.approx(
        0.95 * basic + 1.2 * (flaps + 0.015 * 0.95 * basic)
    )


def test_mass_fuselage_simple():
    """
    Torenbeek, Eq. 8-16: W = 0.23 * sqrt(V_D * l_t / (b_f + h_f)) * S_G^1.2, in kg, m, and m/s
    (equivalent airspeed), for a cylinder of 3 m in diameter and 20 m in length.
    """
    fuselage = asb.Fuselage(
        xsecs=[asb.FuselageXSec(xyz_c=[x, 0, 0], radius=1.5) for x in [0, 20]]
    )
    S_G = fuselage.area_wetted()
    assert mass_fuselage_simple(
        fuselage, never_exceed_airspeed=150, wing_to_tail_distance=10
    ) == pytest.approx(0.23 * (150 * 10 / 6) ** 0.5 * S_G**1.2, rel=0.01)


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
