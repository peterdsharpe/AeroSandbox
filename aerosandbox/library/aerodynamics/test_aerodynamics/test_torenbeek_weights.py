import functools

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
    # The wing, the design mass, the ultimate load factor and the suspended mass
    loads = (wing, 108e3 * u.lbm, 3.75, (108e3 - 11391) * u.lbm)
    mass = 11391 * u.lbm
    assert mass_wing_simple(*loads) == pytest.approx(mass, rel=0.25)
    assert mass_wing(
        *loads, never_exceed_airspeed=175, max_airspeed_for_flaps=85
    ) == pytest.approx(mass, rel=0.25)


def test_mass_wing_engine_relief():
    """
    Torenbeek, Appendix C: k_e = 0.95 for two engines on the wing, and 1 for none. `mass_wing` did
    not pass this on to the basic structure, and always assumed two.
    """
    # The wing, the design mass, the ultimate load factor, the suspended mass and the airspeeds
    inputs = (make_DC_9_30_wing(), 108e3 * u.lbm, 3.75, 97e3 * u.lbm, 175, 85)
    none, two, four = [
        parts["mass_basic_wing"]
        for parts in (
            mass_wing(*inputs, return_dict=True, k_e=1),
            mass_wing(*inputs, return_dict=True),
            mass_wing(*inputs, return_dict=True, k_e=0.90),
        )
    ]
    assert two == pytest.approx(0.95 * none)
    assert four == pytest.approx(0.90 * none)


def test_mass_wing_by_hand():
    """
    Torenbeek, Eq. 8-12 and Appendix C (Eqs. C-2 to C-10), with the geometry of this wing in closed
    form: 24.5 degrees of sweep at the quarter chord, a taper ratio of 0.25, and 12% thickness at
    the root.
    """
    wing = make_DC_9_30_wing()
    b, S, W, W_s, n = 93.4 * u.foot, 1001 * u.foot**2, 49e3, 44e3, 3.75
    root_chord = 2 * S / b / 1.25

    def cos_sweep(x_over_c):
        tan = np.tand(24.5) - (x_over_c - 0.25) * 0.75 * root_chord / (b / 2)
        return (1 + tan**2) ** -0.5

    b_s = b / cos_sweep(0.5)  # The "structural" span
    simple = (
        W_s
        * 6.67e-3  # 4.90e-3 for airplanes of less than 5670 kg
        * b_s**0.75
        * (1 + (1.905 / b_s) ** 0.5)
        * n**0.55
        * ((b_s / (0.12 * root_chord)) / (W_s / S)) ** 0.30
    )
    assert mass_wing_simple(wing, W, n, W_s) == pytest.approx(simple, rel=2e-3)
    assert mass_wing_simple(
        wing, 1000, n, W_s, main_gear_mounted_to_wing=False
    ) == pytest.approx(
        0.95 * 4.90 / 6.67 * simple, rel=5e-3
    )

    basic = (
        4.58e-3
        * (1 + (1.905 / b_s) ** 0.5)  # k_no
        * 1.25**0.4  # k_lambda
        * (  # k_st, with a never-exceed airspeed of 175 m/s
            1
            + 9.06e-4
            * ((b * cos_sweep(0)) ** 3 / W)
            * (1.75 / 0.12) ** 2
            * cos_sweep(0.5)
        )
        * (n * (0.8 * W_s + 0.2 * W)) ** 0.55
        * b**1.675
        * 0.12**-0.45
        * cos_sweep(0.5) ** -1.325
    )
    # The wing, the design mass, the ultimate load factor, the suspended mass and the never-exceed airspeed
    inputs = (wing, W, n, W_s, 175)
    assert mass_wing_basic_structure(*inputs, k_e=1) == pytest.approx(basic, rel=2e-3)
    assert mass_wing_basic_structure(
        *inputs, k_e=1, main_gear_mounted_to_wing=False
    ) == pytest.approx(0.95 * basic, rel=2e-3)
    # A strut at 40% of the half-span: k_b = 1 - 0.4^2
    assert mass_wing_basic_structure(
        *inputs, k_e=1, strut_y_location=0.4 * b / 2
    ) == pytest.approx(0.84**0.55 * basic, rel=2e-3)
    parts = mass_wing_basic_structure(*inputs, k_e=1, return_dict=True)
    assert (parts["mass_wing_basic"], parts["span_structural"]) == (pytest.approx(basic, rel=2e-3), pytest.approx(b_s))
    with pytest.raises(KeyError, match="cos_sweep_half_chord"):  # In degrees, without `_deg`: gone in version 5
        parts["sweep_half_chord"]

    S_f = wing.control_surface_area()
    assert S_f == pytest.approx(0.22 * S, rel=1e-3)
    flaps = (
        S_f
        * 2.706
        * (S_f * b_s) ** (3 / 16)
        * (0.85**2 * np.sind(40) * cos_sweep(1) / 0.12) ** 0.75
    )
    assert mass_wing_high_lift_devices(
        wing, max_airspeed_for_flaps=85, flap_deflection_angle_deg=40
    ) == pytest.approx(flaps, rel=2e-3)
    assert mass_wing_high_lift_devices(  # Double-slotted Fowler flaps with moving vanes
        wing,
        max_airspeed_for_flaps=85,
        flap_deflection_angle_deg=40,
        k_f1=1.3,
        k_f2=1.25,
    ) == pytest.approx(1.3 * 1.25 * flaps, rel=2e-3)

    parts = mass_wing(
        *inputs,
        k_e=1,
        max_airspeed_for_flaps=85,
        flap_deflection_angle_deg=40,
        return_dict=True,
    )
    assert parts["mass_wing_total"] == pytest.approx(
        basic + 1.2 * (flaps + 0.015 * basic), rel=2e-3
    )
    assert parts["mass_basic_wing"] == pytest.approx(basic, rel=2e-3)
    with pytest.raises(KeyError, match="input"):  # A key before version 5
        parts["wing"]
    assert mass_wing(
        *inputs,
        k_e=1,
        max_airspeed_for_flaps=85,
        flap_deflection_angle_deg=40,
        main_gear_mounted_to_wing=False,
        strut_y_location=0.4 * b / 2,
    ) == pytest.approx(0.95 * 0.84**0.55 * basic * 1.018 + 1.2 * flaps, rel=2e-3)

    # The flaps are the control surfaces at the trailing edge that deflect alike on both sides, not the ailerons (which
    # counted) or slats, or those of `flap_area`. `mass_wing()` takes the factors of the kind of flaps, too.
    wing.xsecs[0].control_surfaces += [
        asb.ControlSurface("aileron", symmetric=False, hinge_point=0.8),
        asb.ControlSurface("slat", hinge_point=0.15, trailing_edge=False),
    ]
    flaps_of = functools.partial(mass_wing_high_lift_devices, wing, 85, flap_deflection_angle_deg=40)
    assert flaps_of() == pytest.approx(flaps, rel=2e-3)
    assert flaps_of(flap_area=S_f / 2) == pytest.approx(0.5 ** (19 / 16) * flaps, rel=2e-3)
    assert flaps_of(flap_area=0.0) == 0
    parts = mass_wing(
        *inputs, max_airspeed_for_flaps=85, flap_deflection_angle_deg=40, k_f1=1.3, k_f2=1.25, return_dict=True
    )
    assert parts["mass_high_lift_devices"] == pytest.approx(1.3 * 1.25 * flaps, rel=2e-3)

    # Torenbeek's factor for a strut, 1 - (2 y / b)^2, leaves no wing at the tip, and NaN beyond
    with pytest.raises(ValueError, match="between the root and the tip"):
        mass_wing_basic_structure(*inputs, strut_y_location=b / 2)


def test_mass_fuselage_simple():
    """
    Torenbeek, Eq. 8-16: W = 0.23 * sqrt(V_D * l_t / (b_f + h_f)) * S_G^1.2, in kg, m, and m/s
    (equivalent airspeed), for a cylinder of 3 m in width, 4 m in height, and 20 m in length. The
    nose, which is thinner, does not count.
    """
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x, 0, 0], width=width, height=height)
            for x, width, height in [(0, 1, 1), (3, 3, 4), (20, 3, 4)]
        ]
    )
    S_G = fuselage.area_wetted()
    assert mass_fuselage_simple(
        fuselage, never_exceed_airspeed=150, wing_to_tail_distance=10
    ) == pytest.approx(0.23 * (150 * 10 / 7) ** 0.5 * S_G**1.2, rel=5e-3)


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
