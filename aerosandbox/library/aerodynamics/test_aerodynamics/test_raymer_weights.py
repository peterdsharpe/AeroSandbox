"""
Regression tests for the Raymer weight-buildup models in
`aerosandbox/library/weights/raymer_cargo_transport_weights.py` and
`aerosandbox/library/weights/raymer_general_aviation_weights.py`.

(Placed in this directory as the nearest existing test directory to
`aerosandbox/library/weights/`, which has no test directory of its own.)

Expected values are computed by hand, directly from the equations in Raymer,
"Aircraft Design: A Conceptual Approach" (6th Ed., 2018), Sections 15.3.2
("Cargo/Transport Weights") and 15.3.3 ("General Aviation Weights"). Raymer's
equations use British units (lengths in ft unless otherwise noted; weights in
lb) and give weights in lb; the AeroSandbox functions take and return SI units.
"""

from collections.abc import Callable, Sequence

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox.library.weights import (
    nicolai_weights_light_metal_utility as nicolai,
)
from aerosandbox.library.weights import raymer_cargo_transport_weights as raymer_ct
from aerosandbox.library.weights import raymer_general_aviation_weights as raymer_ga
from aerosandbox.library.weights import raymer_miscellaneous


def make_transport_geometry() -> tuple[asb.Fuselage, asb.Wing]:
    """
    Makes 737-800-class fuselage + main wing geometry:
    fuselage length 129.5 ft, wing span 112.6 ft, with two control-surface
    functions (aileron, flap) on the main wing.
    """
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[0, 0, 0], radius=1.88),
            asb.FuselageXSec(xyz_c=[129.5 * u.foot, 0, 0], radius=1.88),
        ]
    )
    main_wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[0, 0, 0],
                chord=7.32,
                airfoil=asb.Airfoil("naca2412"),
                control_surfaces=[
                    asb.ControlSurface(name="Aileron"),
                    asb.ControlSurface(name="Flap"),
                ],
            ),
            asb.WingXSec(
                xyz_le=[4, 112.6 / 2 * u.foot, 0],
                chord=1.26,
                airfoil=asb.Airfoil("naca2412"),
            ),
        ],
    )
    return fuselage, main_wing


def test_cargo_transport_mass_nacelles_returns_kg():
    """
    Raymer Eq. 15.31 (Section 15.3.2, "British Units, Results in Pounds"):

        W_nacelle_group = 0.6724 K_ng N_Lt^0.10 N_w^0.294 N_z^0.119
                          * W_ec^0.611 N_en^0.984 S_n^0.224

    Checks that the result is correctly converted from lb to kg (regression
    test for a missing `* u.lbm` factor). 737/CFM56-class inputs.
    """
    mass = raymer_ct.mass_nacelles(
        nacelle_length=15 * u.foot,
        nacelle_width=7 * u.foot,
        nacelle_height=7 * u.foot,
        ultimate_load_factor=3.75,
        mass_per_engine=4301 * u.lbm,
        n_engines=2,
        is_pylon_mounted=True,
        engines_have_thrust_reversers=True,
    )

    ### Hand computation, in Raymer's units (lb, ft):
    # W_ec = 2.331 * W_en^0.901 * K_p * K_tr = 2.331 * 4301^0.901 * 1 * 1.18
    #      = 5167.4 lb
    # S_n (sides, top and bottom of a box) = 2 * 15 * (7 + 7) = 420 ft^2
    # W_nacelle_group = 0.6724 * 1.017 * 15^0.10 * 7^0.294 * 3.75^0.119
    #                   * 5167.4^0.611 * 2^0.984 * 420^0.224
    #                 = 2642.3 lb = 1198.5 kg
    #
    # Loose relative tolerance since the code (intentionally) smooths W_ec
    # with a softmax against the bare engine mass; this tolerance is far
    # smaller than the 2.205x error from a missing lb -> kg conversion.
    assert mass == pytest.approx(2642.3 * u.lbm, rel=0.02)


def test_cargo_transport_mass_instruments():
    """
    Raymer Eq. 15.37: W_instruments = 4.509 K_r K_tp N_c^0.541 N_en (L_f + B_w)^0.5

    Regression test for (L_f + B_w) mistyped as (L_f * B_w).
    """
    fuselage, main_wing = make_transport_geometry()

    mass = raymer_ct.mass_instruments(
        fuselage=fuselage,
        main_wing=main_wing,
        n_engines=2,
        n_crew=2,
    )

    ### Hand computation, in Raymer's units (lb, ft):
    # W_instruments = 4.509 * 1 * 1 * 2^0.541 * 2 * (129.5 + 112.6)^0.5
    #               = 204.16 lb = 92.60 kg
    assert mass == pytest.approx(204.157 * u.lbm, rel=1e-3)


def test_cargo_transport_mass_hydraulics():
    """
    Raymer Eq. 15.38: W_hydraulics = 0.2673 N_f (L_f + B_w)^0.937

    Regression test for (L_f + B_w) mistyped as (L_f * B_w).
    """
    fuselage, main_wing = make_transport_geometry()
    airplane = asb.Airplane(wings=[main_wing], fuselages=[fuselage])

    mass = raymer_ct.mass_hydraulics(
        airplane=airplane,
        fuselage=fuselage,
        main_wing=main_wing,
    )

    ### Hand computation, in Raymer's units (lb, ft), with
    ### N_f = 2 control-surface functions (aileron, flap):
    # W_hydraulics = 0.2673 * 2 * (129.5 + 112.6)^0.937
    #              = 91.59 lb = 41.54 kg
    assert mass == pytest.approx(91.587 * u.lbm, rel=1e-3)
    # The main wing by its name, as everywhere
    assert raymer_ct.mass_hydraulics(airplane, fuselage, main_wing=main_wing.name) == pytest.approx(mass, rel=1e-12)


def test_general_aviation_mass_main_landing_gear():
    """
    Raymer Eq. 15.50: W_main_landing_gear = 0.095 (N_l W_l)^0.768 (L_m / 12)^0.409

    where "L_m = extended length of main landing gear, in." - so (L_m / 12) is
    the gear length in feet. Regression test for the length being divided by
    12 twice (i.e., inches / 144).

    C172-class inputs: W = 2450 lb, L_m = 26 in, and N_l = 1.5 * 3 with Raymer's typical gear load
    factor of 3, the default, and the design TOGW for W_l.
    """
    mass = raymer_ga.mass_main_landing_gear(
        main_gear_length=26 * u.inch,
        design_mass_TOGW=2450 * u.lbm,
    )

    ### Hand computation, in Raymer's units (lb, in)
    assert mass == pytest.approx(0.095 * (4.5 * 2450) ** 0.768 * (26 / 12) ** 0.409 * u.lbm)


def test_general_aviation_mass_nose_landing_gear():
    """
    Raymer Eq. 15.51: W_nose_landing_gear = 0.125 (N_l W_l)^0.566 (L_n / 12)^0.845

    where "L_n = extended nose gear length, in." - so (L_n / 12) is the gear
    length in feet. Regression test for the length being divided by 12 twice.

    C172-class inputs: W = 2450 lb, L_n = 20 in, and N_l = 1.5 * 3 with Raymer's typical gear load
    factor of 3, the default, and the design TOGW for W_l.
    """
    mass = raymer_ga.mass_nose_landing_gear(
        nose_gear_length=20 * u.inch,
        design_mass_TOGW=2450 * u.lbm,
    )

    ### Hand computation, in Raymer's units (lb, in)
    assert mass == pytest.approx(0.125 * (4.5 * 2450) ** 0.566 * (20 / 12) ** 0.845 * u.lbm)


def make_wing(
    area_sqft: float,
    aspect_ratio: float,
    control_surfaces: Sequence[asb.ControlSurface] = (),
    t_over_c: tuple[str, str] = ("15", "10"),
    taper_ratio: float = 1.0,
    sweep: float = 0.0,
) -> asb.Wing:
    """
    A wing with an airfoil of the first thickness at the root, and of the second at the tip.
    Thicknesses are in percent of the chord, and the sweep is that of the quarter chord.
    """
    span = (area_sqft * aspect_ratio) ** 0.5 * u.foot
    root_chord = 2 * span / aspect_ratio / (1 + taper_ratio)
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[y * np.tand(sweep) - chord / 4, y, 0],
                chord=chord,
                airfoil=asb.Airfoil(f"naca00{thickness}"),
                control_surfaces=list(control_surfaces),
            )
            for y, chord, thickness in [
                (0, root_chord, t_over_c[0]),
                (span / 2, taper_ratio * root_chord, t_over_c[1]),
            ]
        ],
    )


def test_sweep_and_taper():
    """
    The powers of the cosine of the sweep and of the taper ratio in Raymer, Eqs. 15.25 to 15.27 and
    15.46 to 15.48. (In 15.25, the taper ratio enters as (1 + taper ratio)^0.1.)
    """
    loading = (1000, 5.7)  # Design mass [kg] and ultimate load factor
    cruise = asb.OperatingPoint(velocity=60)
    straight = make_wing(200, 7)
    swept_and_tapered = make_wing(200, 7, taper_ratio=0.3, sweep=35)
    cos = np.cosd(35)

    def check(mass: Callable[[asb.Wing], float], factor: float) -> None:
        assert mass(swept_and_tapered) / mass(straight) == pytest.approx(
            factor, rel=1e-3
        )

    check(lambda w: raymer_ct.mass_wing(w, *loading), cos**-1 * (1.3 / 2) ** 0.1)
    check(lambda w: raymer_ct.mass_hstab(w, *loading, 5, 1), cos**-1)
    check(lambda w: raymer_ct.mass_vstab(w, *loading, 5), cos**-1)
    check(
        lambda w: raymer_ga.mass_wing(w, *loading, 0, cruise),
        cos ** (-2 * 0.6 + 0.3) * 0.3**0.04,
    )
    check(
        lambda w: raymer_ga.mass_hstab(w, *loading, cruise),
        cos ** (-2 * 0.043 + 0.12) * 0.3**-0.02,
    )
    check(
        lambda w: raymer_ga.mass_vstab(w, *loading, cruise),
        cos ** (-2 * 0.357 + 0.49) * 0.3**0.039,
    )


def test_cargo_transport_wing_and_controls_without_control_surfaces():
    """
    The equations contain powers of the control surface area and of the number of functions, so
    that an airplane without `ControlSurface` objects used to get masses of 0 kg.
    """
    loading = (100e3 * u.lbm, 3.75)
    plain = make_wing(1000, 9)
    flapped = make_wing(1000, 9, [asb.ControlSurface("flap", hinge_point=0.9)])

    # Eq. 15.25, with (t/c) = 0.10 at the tip, and S_cs = 100 ft^2
    expected = (
        0.0051
        * (100e3 * 3.75) ** 0.557
        * 1000**0.649
        * 9**0.5
        * 0.10**-0.4
        * 2**0.1
        * 100**0.1
    ) * u.lbm
    assert raymer_ct.mass_wing(plain, *loading) == pytest.approx(expected, rel=5e-3)
    assert raymer_ct.mass_wing(flapped, *loading) == pytest.approx(expected, rel=5e-3)
    assert raymer_ct.mass_wing(
        plain, *loading, control_surface_area=200 * u.foot**2
    ) == pytest.approx(expected * 2**0.1, rel=5e-3)

    fuselage, _ = make_transport_geometry()
    airplane = asb.Airplane(wings=[plain], fuselages=[fuselage])
    I_yy = 2e6 * u.lbm * u.foot**2
    # Eqs. 15.34 and 15.38, with 4 functions
    assert raymer_ct.mass_flight_controls(airplane, I_yy) == pytest.approx(
        145.9 * 4**0.554 * 100**0.20 * 2**0.07 * u.lbm, rel=1e-3
    )
    assert raymer_ct.mass_hydraulics(airplane, fuselage, plain) == pytest.approx(
        0.2673 * 4 * (129.5 + 9000**0.5) ** 0.937 * u.lbm, rel=1e-3
    )


def test_control_surface_on_last_cross_section():
    """
    Control surfaces on the last cross-section have no area, so the wing counts as one without
    control surfaces. It used to weigh 0 kg.
    """
    wing = make_wing(1000, 9)
    expected = raymer_ct.mass_wing(wing, 45e3, ultimate_load_factor=3.75)
    wing.xsecs[-1].control_surfaces = [asb.ControlSurface("aileron")]
    assert wing.control_surface_area() == 0
    assert expected > 0
    assert raymer_ct.mass_wing(wing, 45e3, 3.75) == pytest.approx(expected)
    assert raymer_ct.mass_flight_controls(asb.Airplane(wings=[wing]), 1e6) > 0


def test_thickness_to_chord():
    """Lift surfaces are sized by their thinnest section, unless a thickness is given."""
    wing = make_wing(200, 7)
    op_point = asb.OperatingPoint(velocity=60)
    wing_args = (wing, 1000, 5.7)
    ga_wing_args = (*wing_args, 0, op_point)
    ga_tail_args = (*wing_args, op_point)

    def check(default: float, mass: Callable[[float], float], exponent: float) -> None:
        thinnest = mass(0.10)
        assert default == pytest.approx(thinnest, rel=5e-3)
        assert mass(0.15) / thinnest == pytest.approx(1.5**exponent)

    check(
        raymer_ct.mass_wing(*wing_args),
        lambda t: raymer_ct.mass_wing(*wing_args, thickness_to_chord=t),
        -0.4,
    )
    check(
        raymer_ct.mass_vstab(*wing_args, 5),
        lambda t: raymer_ct.mass_vstab(*wing_args, 5, thickness_to_chord=t),
        -0.5,
    )
    check(
        raymer_ga.mass_wing(*ga_wing_args),
        lambda t: raymer_ga.mass_wing(*ga_wing_args, thickness_to_chord=t),
        -0.3,
    )
    check(
        raymer_ga.mass_hstab(*ga_tail_args),
        lambda t: raymer_ga.mass_hstab(*ga_tail_args, thickness_to_chord=t),
        -0.12,
    )
    check(
        raymer_ga.mass_vstab(*ga_tail_args),
        lambda t: raymer_ga.mass_vstab(*ga_tail_args, thickness_to_chord=t),
        -0.49,
    )

    # A smooth minimum: exact for equal sections, however many; close to the thinnest of different ones; and where
    # the root and the tip are equally thick, the slope is continuous
    airfoil = asb.KulfanAirfoil("naca0012")
    t = airfoil.max_thickness()
    for n in [1, 2, 50]:
        assert raymer_ct._thinnest([t] * n) == pytest.approx(t, rel=1e-14)
    thinner = raymer_ct._thinnest([t] * 49 + [0.9 * t])
    assert 0.9 * t < thinner < 0.9 * t + 0.01 * t

    def mass(x):
        for xsec, scale in zip(wing.xsecs, [1 + 2 * x, 1 - x]):
            xsec.airfoil = airfoil.scale(scale_y=scale)
        return raymer_ct.mass_wing(
            wing, design_mass_TOGW=1000, ultimate_load_factor=5.7
        )

    h = 1e-7
    left, right = (mass(0) - mass(-h)) / h, (mass(h) - mass(0)) / h
    assert left == pytest.approx(right, rel=1e-2)
    assert abs(right) > 0.1 * mass(0)

    # In single precision, too: the weights of the thinnest reach exp(100), beyond what it holds (which gave NaN)
    torch = pytest.importorskip("torch")
    thicknesses = torch.tensor([0.15, 0.15, 0.15, 0.01], dtype=torch.float32)
    assert float(raymer_ct._thinnest(thicknesses)) == pytest.approx(0.01, rel=1e-5)


def test_cargo_transport_wing_against_weight_statement():
    """
    The DC-9-30: 108,000 lb, 1,001 ft^2, 93.4 ft, 24.5 deg of sweep; its wing weighs 11,391 lb
    (Stanford AA241, "Sample Aircraft Weight Statements"). The equation is about 25% too light for
    this airplane; see the module docstring.
    """
    span, area = 93.4 * u.foot, 1001 * u.foot**2
    root_chord = 2 * area / span / 1.25
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[
                    y * np.tand(24.5) - chord / 4,
                    y,
                    0,
                ],
                chord=chord,
                airfoil=asb.Airfoil(airfoil),
                control_surfaces=[asb.ControlSurface("flap", hinge_point=0.75)],
            )
            for y, chord, airfoil in [
                (0, root_chord, "naca0012"),
                (span / 2, 0.25 * root_chord, "naca0010"),
            ]
        ],
    )
    mass = raymer_ct.mass_wing(wing, 108e3 * u.lbm, ultimate_load_factor=3.75)
    assert mass / (11391 * u.lbm) == pytest.approx(0.77, abs=0.05)


def test_gear_load_factor():
    """
    Raymer: the ultimate landing load factor is 1.5 times the gear load factor, which is about 3.
    SUAVE uses the same: with 95,000 lb, 100 in, 8 main wheels, 2 struts, and 110 knots,
    0.0106 * 95000^0.888 * 4.5^0.25 * 100^0.4 * 8^0.321 * 2^-0.5 * 110^0.1 lb.
    """
    main_gear = (100 * u.inch, 110 * u.knot, 95e3 * u.lbm)
    expected = (
        0.0106
        * 95e3**0.888
        * 4.5**0.25
        * 100**0.4
        * 8**0.321
        * 2**-0.5
        * 110**0.1
        * u.lbm
    )
    assert raymer_ct.mass_main_landing_gear(
        *main_gear, n_wheels=8, n_shock_struts=2
    ) == pytest.approx(expected)

    # Raymer Eq. 15.30: a nose gear of 80 in with 2 (default) or 4 wheels
    nose_gear = (80 * u.inch, 95e3 * u.lbm)
    for n_wheels, mass in [
        (2, raymer_ct.mass_nose_landing_gear(*nose_gear, gear_load_factor=3)),
        (
            4,
            raymer_ct.mass_nose_landing_gear(
                *nose_gear, gear_load_factor=3, n_wheels=4
            ),
        ),
    ]:
        assert mass == pytest.approx(
            0.032 * 95e3**0.646 * 4.5**0.2 * 80**0.5 * n_wheels**0.45 * u.lbm
        )

    # `n_gear`, the name of 4.6, was documented as the number of gears, with defaults of 2 and 1, but is the gear load
    # factor: it works as there, with a warning. By default, 4.6 gave gears lighter by 10% to 46%.
    for function, exponent, n_gear in [
        (raymer_ct.mass_nose_landing_gear, 0.2, 1),
        (raymer_ga.mass_nose_landing_gear, 0.566, 1),
        (raymer_ga.mass_main_landing_gear, 0.768, 2),
    ]:
        with pytest.warns(DeprecationWarning, match="`n_gear` is now `gear_load_factor`"):
            old = function(1.0, 1000, n_gear=n_gear)
        assert function(1.0, 1000) / old == pytest.approx((3 / n_gear) ** exponent)
        assert old == function(1.0, 1000, gear_load_factor=n_gear)
        for gear_load_factor in (4, 3.0):  # Given with the old name, it raises, also as the default
            with pytest.raises(TypeError, match="give `gear_load_factor` alone"):
                function(1.0, 1000, n_gear=2, gear_load_factor=gear_load_factor)
        with pytest.raises(TypeError, match="give .*`n_gear`.* by name"):
            function(1.0, 1000, 2)  # ty: ignore[too-many-positional-arguments]  # A call of 4.6 by position, on purpose


def test_fixed_gear_is_lighter_by_1_4_percent_of_takeoff_mass():
    """
    Raymer, Section 15.2: the landing gear of a light airplane is about 5.7% of its takeoff mass,
    and 1.4% of the takeoff mass lighter if it is fixed. The saving used to be half of that.
    """
    for function in [
        raymer_ga.mass_main_landing_gear,
        raymer_ga.mass_nose_landing_gear,
    ]:
        assert function(0.6, 1111, is_retractable=False) / function(
            0.6, 1111
        ) == pytest.approx((5.7 - 1.4) / 5.7)


def test_general_aviation_hydraulics():
    """
    Raymer Eq. 15.55: W = K_h W_dg^0.8 M^0.5. A light airplane with hydraulic brakes only, of
    2450 lb (K_h = 0.013, M = 0.1): 0.013 * 2450^0.8 * 0.1^0.5 = 2.1 lb.
    """
    atmosphere = asb.Atmosphere()
    op_point = asb.OperatingPoint(atmosphere, 0.1 * atmosphere.speed_of_sound())
    assert raymer_ga.mass_hydraulics(
        fuselage_width=1.07,
        cruise_op_point=op_point,
        design_mass_TOGW=2450 * u.lbm,
        K_h=0.013,
    ) == pytest.approx(2.11 * u.lbm, rel=0.01)

    # The default K_h is a fit to Raymer's values.
    for mach, K_h in [(0.25, 0.05), (0.5, 0.11), (0.75, 0.12)]:
        op_point = asb.OperatingPoint(atmosphere, mach * atmosphere.speed_of_sound())
        kwargs = {"design_mass_TOGW": 2450 * u.lbm}
        assert raymer_ga.mass_hydraulics(1.07, op_point, **kwargs) == pytest.approx(
            raymer_ga.mass_hydraulics(1.07, op_point, K_h=K_h, **kwargs), rel=0.2
        )

    # The width of the fuselage is ignored; the takeoff mass, which the equation needs, is required. (Without it, 4.6
    # put the width in feet where the weight in pounds belongs, and gave a mass near zero, with a warning.)
    assert raymer_ga.mass_hydraulics(None, op_point, 2450 * u.lbm) == raymer_ga.mass_hydraulics(1.07, op_point, **kwargs)
    with pytest.raises(TypeError, match="design_mass_TOGW"):
        raymer_ga.mass_hydraulics(1.07, op_point)  # ty: ignore[missing-argument]  # On purpose


def test_general_aviation_lifting_surfaces():
    """
    Raymer Eqs. 15.46 to 15.48, for unswept, untapered surfaces of 12% thickness, 2500 lb, an
    ultimate load factor of 5.7, and a dynamic pressure of 30 psf.
    """
    op_point = asb.OperatingPoint(velocity=(2 * 30 * u.psf / 1.225) ** 0.5)
    loading = (2500 * u.lbm, 5.7)
    WN = 2500 * 5.7
    wing = make_wing(174, 7)
    assert raymer_ga.mass_wing(
        wing,
        *loading,
        mass_fuel_in_wing=300 * u.lbm,
        cruise_op_point=op_point,
        thickness_to_chord=0.12,
    ) / u.lbm == pytest.approx(
        0.036 * 174**0.758 * 300**0.0035 * 7**0.6 * 30**0.006 * 12**-0.3 * WN**0.49,
        rel=2e-3,
    )
    tail = make_wing(36, 4)
    assert raymer_ga.mass_hstab(
        tail, *loading, op_point, thickness_to_chord=0.12
    ) / u.lbm == pytest.approx(
        0.016 * WN**0.414 * 30**0.168 * 36**0.896 * 12**-0.12 * 4**0.043, rel=2e-3
    )
    assert raymer_ga.mass_vstab(
        tail, *loading, op_point, thickness_to_chord=0.12
    ) / u.lbm == pytest.approx(
        0.073 * WN**0.376 * 30**0.122 * 36**0.873 * 12**-0.49 * 4**0.357, rel=2e-3
    )

    # Without fuel in the wing, the factor of the fuel is 1, with a derivative of 0, also for each case of a batch (which
    # raised) and for tensors (which lost their derivatives)
    def wing_mass(fuel):
        return raymer_ga.mass_wing(wing, *loading, fuel, op_point, thickness_to_chord=0.12)

    fuel = np.array([0, 300 * u.lbm])
    assert wing_mass(fuel) == pytest.approx([wing_mass(0), wing_mass(300 * u.lbm)])
    assert wing_mass(0) == pytest.approx(0.036 * 174**0.758 * 7**0.6 * 30**0.006 * 12**-0.3 * WN**0.49 * u.lbm, rel=2e-3)
    torch = pytest.importorskip("torch")
    fuel = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad(wing_mass(fuel), fuel)
    assert gradient == 0


def test_general_aviation_fuselage():
    """Raymer Eq. 15.49, with a wetted area of about 300 ft^2, and no pressurization."""
    fuselage = asb.Fuselage(
        xsecs=[
            asb.FuselageXSec(xyz_c=[x * u.foot, 0, 0], radius=2 * u.foot)
            for x in [0, 24]
        ]
    )
    S_f = fuselage.area_wetted() / u.foot**2
    assert S_f == pytest.approx(2 * 3.1416 * 2 * 24, rel=0.1)
    cruise = asb.OperatingPoint(velocity=(2 * 30 * u.psf / 1.225) ** 0.5)
    args = (fuselage, 2500 * u.lbm, 5.7, 9, cruise, 15 * u.foot)
    expected = (
        0.052 * S_f**1.086 * (2500 * 5.7) ** 0.177 * 15**-0.051 * 9**-0.072 * 30**0.241
    )
    assert raymer_ga.mass_fuselage(*args) / u.lbm == pytest.approx(expected, rel=2e-3)
    volume = fuselage.volume() / u.foot**3
    assert raymer_ga.mass_fuselage(
        *args, pressure_differential=5 * u.psi
    ) / u.lbm == pytest.approx(expected + 11.9 * (volume * 5) ** 0.271, rel=2e-3)


def test_general_aviation_systems():
    """
    Raymer Eqs. 15.52 to 15.59: engine, fuel system, flight controls, avionics, electrical, air
    conditioning, and furnishings, evaluated by hand in Raymer's units.
    """
    lb = u.lbm
    assert raymer_ga.mass_engines_installed(1, 258 * lb) / lb == pytest.approx(
        2.575 * 258**0.922
    )
    assert raymer_ga.mass_fuel_system(
        fuel_volume=56 * u.gallon, n_tanks=2, n_engines=1, fraction_in_integral_tanks=1
    ) / lb == pytest.approx(2.49 * 56**0.726 * 0.5**0.363 * 2**0.242)
    fuselage, _ = make_transport_geometry()
    wing = make_wing(174, 7)
    airplane = asb.Airplane(wings=[wing], fuselages=[fuselage])
    assert raymer_ga.mass_flight_controls(
        airplane, 2500 * lb, ultimate_load_factor=5.7
    ) / lb == pytest.approx(
        0.053 * 129.5**1.536 * (174 * 7) ** (0.371 / 2) * 1.425**0.80, rel=1e-3
    )
    assert raymer_ga.mass_flight_controls(
        airplane, 2500 * lb, ultimate_load_factor=5.7, main_wing=wing.name
    ) == pytest.approx(raymer_ga.mass_flight_controls(airplane, 2500 * lb, ultimate_load_factor=5.7), rel=1e-12)
    assert raymer_ga.mass_avionics(40 * lb) / lb == pytest.approx(2.117 * 40**0.933)
    assert raymer_ga.mass_electrical(40 * lb, 60 * lb) / lb == pytest.approx(
        12.57 * 100**0.51
    )
    atmosphere = asb.Atmosphere()
    op_point = asb.OperatingPoint(atmosphere, 0.2 * atmosphere.speed_of_sound())
    assert raymer_ga.mass_air_conditioning_and_anti_ice(
        2500 * lb, 1, 3, 60 * lb, op_point
    ) / lb == pytest.approx(0.265 * 2500**0.52 * 4**0.68 * 60**0.17 * 0.2**0.08)
    assert raymer_ga.mass_furnishings(5000 * lb) / lb == pytest.approx(
        0.0582 * 5000 - 65, rel=1e-3
    )
    # That is negative below 1117 lb. The furnishings are not.
    assert raymer_ga.mass_furnishings(500 * lb) > 0


def test_cargo_transport_tails_and_fuselage():
    """Raymer Eqs. 15.26 to 15.28, for unswept, untapered tails, evaluated by hand."""
    lb = u.lbm
    W, N = 150e3, 3.75
    loading = (W * lb, N)
    elevator = asb.ControlSurface("elevator", hinge_point=0.75)
    hstab = make_wing(350, 6, [elevator])
    assert raymer_ct.mass_hstab(
        hstab,
        *loading,
        wing_to_hstab_distance=55 * u.foot,
        fuselage_width_at_hstab_intersection=6 * u.foot,
    ) / lb == pytest.approx(
        0.0379
        * (1 + 6 / 2100**0.5) ** -0.25
        * W**0.639
        * N**0.10
        * 350**0.75
        * 55**-1
        * (0.3 * 55) ** 0.704
        * 6**0.166
        * 1.25**0.1,
        rel=2e-3,
    )

    # The radii of gyration are 30% and 100% of the distance to the tail, unless given.
    hstab_args, vstab_args = (hstab, 68e3, 3.75, 15, 2), (hstab, 68e3, 3.75, 15)
    assert raymer_ct.mass_hstab(
        *hstab_args, aircraft_y_radius_of_gyration=0.6 * 15
    ) == pytest.approx(2**0.704 * raymer_ct.mass_hstab(*hstab_args))
    assert raymer_ct.mass_vstab(
        *vstab_args, aircraft_z_radius_of_gyration=2 * 15
    ) == pytest.approx(2**0.875 * raymer_ct.mass_vstab(*vstab_args))

    vstab = make_wing(280, 2)
    assert raymer_ct.mass_vstab(
        vstab,
        *loading,
        wing_to_vstab_distance=55 * u.foot,
        is_t_tail=True,
        thickness_to_chord=0.12,
    ) / lb == pytest.approx(
        0.0026
        * 2**0.225
        * W**0.556
        * N**0.536
        * 55**-0.5
        * 280**0.5
        * 55**0.875
        * 2**0.35
        * 0.12**-0.5,
        rel=2e-3,
    )
    fuselage, _ = make_transport_geometry()
    S_f = fuselage.area_wetted() / u.foot**2
    assert raymer_ct.mass_fuselage(
        fuselage, *loading, L_over_D=17, main_wing=None, n_cargo_doors=1
    ) / lb == pytest.approx(
        0.3280 * 1.06 * (W * N) ** 0.5 * 129.5**0.25 * S_f**0.302 * 17**0.10
    )


def test_cargo_transport_systems():
    """Raymer Eqs. 15.32 to 15.45, and the text around them, evaluated by hand."""
    lb = u.lbm
    fuselage, _ = make_transport_geometry()
    S_f = fuselage.area_wetted() / u.foot**2
    for actual, expected in [
        (raymer_ct.mass_engine_controls(2, 50 * u.foot), 5 * 2 + 0.80 * 100),
        (raymer_ct.mass_starter(2, 5000 * lb), 49.19 * 10**0.541),
        (
            raymer_ct.mass_fuel_system(6875 * u.gallon, 3, fraction_in_integral_tanks=1.0),
            2.405 * 6875**0.606 * 0.5 * 3**0.5,
        ),
        (raymer_ct.mass_APU(200 * lb), 440),
        (
            raymer_ct.mass_electrical(60e3, 100 * u.foot, 2),
            7.291 * 60**0.782 * 100**0.346 * 2**0.10,
        ),
        (raymer_ct.mass_avionics(1400 * lb), 1.73 * 1400**0.983),
        (
            raymer_ct.mass_furnishings(6, 6000 * lb, fuselage),
            0.0577 * 6**0.1 * 6000**0.393 * S_f**0.75,
        ),
        (
            raymer_ct.mass_air_conditioning(6, 160, 9000 * u.foot**3, 1400 * lb),
            62.36 * 166**0.25 * 9**0.604 * 1400**0.10,
        ),
        (raymer_ct.mass_anti_ice(150e3 * lb), 300),
        (raymer_ct.mass_handling_gear(150e3 * lb), 45),
        (raymer_ct.mass_military_cargo_handling_system(500 * u.foot**2), 1200),
        # Raymer, Table 15.3
        (raymer_miscellaneous.mass_seat("passenger"), 32),
        (raymer_miscellaneous.mass_seat("flight_deck"), 60),
        (raymer_miscellaneous.mass_seat("troop"), 11),
        (raymer_miscellaneous.mass_lavatories(160, "short-haul"), 0.31 * 160**1.33),
        (raymer_miscellaneous.mass_lavatories(300, "long-haul"), 1.11 * 300**1.33),
        (raymer_miscellaneous.mass_lavatories(8, "business-jet"), 3.90 * 8**1.33),
        # Nicolai, "Fundamentals of Aircraft and Airship Design", Vol. I, Chapter 20
        (
            nicolai.mass_landing_gear(26 * u.inch, 2450 * lb, 5.7),
            0.054 * 26**0.501 * (2450 * 5.7) ** 0.684,
        ),
    ]:
        assert actual / lb == pytest.approx(expected, rel=1e-3)


def test_factors_for_configurations():
    """
    Raymer's factors for the kind of airplane (Sections 15.3.2 and 15.3.3), and for advanced
    composites, as the middle of his ranges (Table 15.4: for example, 0.85 to 0.90 for a wing).
    """
    fuselage, _ = make_transport_geometry()
    wing = make_wing(1000, 9, taper_ratio=0.25, sweep=25)
    airplane = asb.Airplane(wings=[wing], fuselages=[fuselage])
    loading = (68e3, 3.75)  # Design mass [kg] and ultimate load factor
    surface = (wing, *loading)

    def check(modified: float, base: float, factor: float) -> None:
        assert modified / base == pytest.approx(factor, rel=2e-3)

    check(
        raymer_ct.mass_wing(*surface, use_advanced_composites=True),
        raymer_ct.mass_wing(*surface),
        0.875,
    )
    check(
        raymer_ct.mass_hstab(*surface, 17, 2, use_advanced_composites=True),
        raymer_ct.mass_hstab(*surface, 17, 2),
        0.855,
    )
    vstab = raymer_ct.mass_vstab(*surface, 17)
    check(
        raymer_ct.mass_vstab(*surface, 17, use_advanced_composites=True), vstab, 0.855
    )
    check(raymer_ct.mass_vstab(*surface, 17, is_t_tail=True), vstab, 2**0.225)

    # Of the wing on the fuselage, with a span of 9000^0.5 ft and a fuselage of 129.5 ft
    K_ws = 0.75 * (1.5 / 1.25) * (9000**0.5 / 129.5 * np.tand(25))
    body = (fuselage, *loading, 17)
    bare = raymer_ct.mass_fuselage(*body, None)
    check(
        raymer_ct.mass_fuselage(*body, None, use_advanced_composites=True), bare, 0.925
    )
    check(raymer_ct.mass_fuselage(*body, wing), bare, (1 + K_ws) ** 0.04)
    check(raymer_ct.mass_fuselage(*body, None, n_cargo_doors=2), bare, 1.12 / 1.06)
    check(raymer_ct.mass_fuselage(*body, None, has_aft_clamshell_door=True), bare, 1.12)
    check(
        raymer_ct.mass_fuselage(*body, None, landing_gear_mounted_on_fuselage=True),
        bare,
        1.12,
    )

    main, nose = (2.5, 60, 68e3), (2, 68e3)
    main_mass = raymer_ct.mass_main_landing_gear(*main)
    nose_mass = raymer_ct.mass_nose_landing_gear(*nose)
    check(
        raymer_ct.mass_main_landing_gear(*main, use_advanced_composites=True),
        main_mass,
        0.975,
    )
    check(raymer_ct.mass_main_landing_gear(*main, is_kneeling=True), main_mass, 1.126)
    check(
        raymer_ct.mass_nose_landing_gear(*nose, use_advanced_composites=True),
        nose_mass,
        0.975,
    )
    check(raymer_ct.mass_nose_landing_gear(*nose, is_kneeling=True), nose_mass, 1.15)

    nacelles = (5, 2, 2, 3.75, 2000, 2)
    engines = raymer_ct.mass_nacelles(*nacelles)
    check(
        raymer_ct.mass_nacelles(*nacelles, use_advanced_composites=True), engines, 0.925
    )
    check(raymer_ct.mass_nacelles(*nacelles, is_pylon_mounted=True), engines, 1.017)
    light = (5, 2, 2, 3.75, 50, 2)
    light_engines = raymer_ct.mass_nacelles(*light)
    check(
        raymer_ct.mass_nacelles(*light, engines_have_propellers=True),
        light_engines,
        1.4**0.611,
    )
    check(
        raymer_ct.mass_nacelles(*light, engines_have_thrust_reversers=True),
        light_engines,
        1.18**0.611,
    )

    panel = (fuselage, wing, 2, 2)
    instruments = raymer_ct.mass_instruments(*panel)
    check(
        raymer_ct.mass_instruments(*panel, engine_is_reciprocating=True),
        instruments,
        1.133,
    )
    check(
        raymer_ct.mass_instruments(*panel, engine_is_turboprop=True), instruments, 0.793
    )
    check(
        raymer_ct.mass_flight_controls(
            airplane, 1e6, fraction_of_mechanical_controls=1
        ),
        raymer_ct.mass_flight_controls(airplane, 1e6),
        1 / 2,
    )

    cruise = asb.OperatingPoint(velocity=60)
    ga_wing = (*surface, 100, cruise)
    ga_tail = (*surface, cruise)
    ga_body = (fuselage, *loading, 10, cruise, 17)
    check(
        raymer_ga.mass_wing(*ga_wing, use_advanced_composites=True),
        raymer_ga.mass_wing(*ga_wing),
        0.875,
    )
    check(
        raymer_ga.mass_hstab(*ga_tail, use_advanced_composites=True),
        raymer_ga.mass_hstab(*ga_tail),
        0.855,
    )
    ga_vstab = raymer_ga.mass_vstab(*ga_tail)
    check(raymer_ga.mass_vstab(*ga_tail, use_advanced_composites=True), ga_vstab, 0.855)
    check(raymer_ga.mass_vstab(*ga_tail, is_t_tail=True), ga_vstab, 1.2)
    check(
        raymer_ga.mass_fuselage(*ga_body, use_advanced_composites=True),
        raymer_ga.mass_fuselage(*ga_body),
        0.925,
    )
    check(
        raymer_ga.mass_main_landing_gear(1, 1000, use_advanced_composites=True),
        raymer_ga.mass_main_landing_gear(1, 1000),
        0.975,
    )
    check(
        raymer_ga.mass_nose_landing_gear(1, 1000, use_advanced_composites=True),
        raymer_ga.mass_nose_landing_gear(1, 1000),
        0.975,
    )


def test_general_aviation_flight_controls_need_the_main_wing_and_fuselage():
    """With several wings or fuselages, the user has to say which is the main one."""
    fuselage, _ = make_transport_geometry()
    wing, tail = make_wing(174, 7), make_wing(36, 4)
    airplane = asb.Airplane(wings=[wing, tail], fuselages=[fuselage, fuselage])

    def mass(airplane, **kwargs):
        return raymer_ga.mass_flight_controls(airplane, 1000, 5.7, **kwargs)

    with pytest.raises(ValueError, match="wing"):
        mass(airplane, fuselage=fuselage)
    with pytest.raises(ValueError, match="fuselage"):
        mass(airplane, main_wing=wing)
    expected = pytest.approx(mass(asb.Airplane(wings=[wing], fuselages=[fuselage])))
    assert mass(airplane, fuselage=fuselage, main_wing=wing) == expected
    wing.name = airplane.main_wing = "Wing"
    assert mass(airplane, fuselage=fuselage) == expected
    assert 0 < mass(asb.Airplane(wings=[wing])) < np.inf


def test_bad_names_raise():
    with pytest.raises(ValueError, match="kind"):
        raymer_miscellaneous.mass_seat("window")  # ty: ignore[invalid-argument-type]  # On purpose
    with pytest.raises(ValueError, match="aircraft_type"):
        raymer_miscellaneous.mass_lavatories(100, "airliner")  # ty: ignore[invalid-argument-type]  # On purpose


def test_cargo_transport_all_moving_hstab():
    """
    Raymer Eq. 15.26: K_uht is 1.143 for an all-moving horizontal tail, and 1 for all others. The
    last factor is for the area of the elevator, which an all-moving tail does not have.
    """

    def mass(*control_surfaces):
        hstab = make_wing(350, 6, control_surfaces)
        return raymer_ct.mass_hstab(hstab, 68e3, 3.75, 17, 2)

    elevator = asb.ControlSurface("elevator", hinge_point=0.75)
    stabilator = asb.ControlSurface("stabilator", hinge_point=0)
    assert mass(elevator) == pytest.approx(1.25**0.1 * mass())
    assert mass(stabilator) == pytest.approx(1.143 * mass())


if __name__ == "__main__":
    pytest.main([__file__])
