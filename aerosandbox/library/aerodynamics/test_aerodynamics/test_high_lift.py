import itertools
from typing import Literal

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics import (
    Cl_max_airfoil,
    high_lift_airfoil,
    high_lift_wing,
)

# The devices that `high_lift_airfoil()` knows
Device = Literal[
    "plain", "split", "slotted", "double-slotted", "fowler", "leading-edge flap", "slat"
]


def rms(x):
    return onp.sqrt(onp.mean(onp.square(x)))


@pytest.fixture(scope="module")
def get_airfoil():
    """Get airfoils in Kulfan parameters. Otherwise, each analysis converts them again, which is slow."""
    airfoils = {}

    def get(name):
        if name not in airfoils:
            airfoils[name] = asb.Airfoil(name).normalize().to_kulfan_airfoil()
        return airfoils[name]

    return get


def make_wing(
    deflection=0.0,
    slat_deflection=0.0,
    tip_chord=1.0,
    airfoil="naca4415",
    sweep=0.0,
    dihedral=0.0,
    semispan=5.0,
):
    """A wing with a flap from 10% to 60% of the semispan, and a slat along the whole span."""
    airfoil = asb.Airfoil(airfoil)
    slat = asb.ControlSurface(
        name="Slat",
        trailing_edge=False,
        hinge_point=0.15,
        deflection_deg=-slat_deflection,
    )
    flap = asb.ControlSurface(name="Flap", hinge_point=0.75, deflection_deg=deflection)
    aileron = asb.ControlSurface(name="Aileron", symmetric=False, deflection_deg=10)
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[
                    semispan * eta * np.tand(sweep),
                    semispan * eta,
                    semispan * eta * np.tand(dihedral),
                ],
                chord=2 - (2 - tip_chord) * eta,
                airfoil=airfoil,
                control_surfaces=surfaces,
            )
            for eta, surfaces in [
                (0, [slat]),
                (0.1, [slat, flap]),
                (0.6, [slat, aileron]),
                (1, []),
            ]
        ],
    )


def make_op_point(velocity, mean_aerodynamic_chord, Re):
    """Wind tunnels are often pressurized, so give the Reynolds number apart from the airspeed."""
    atmosphere = asb.Atmosphere()
    viscosity = velocity * mean_aerodynamic_chord / Re
    density = atmosphere.density()
    atmosphere.kinematic_viscosity = lambda: viscosity
    atmosphere.dynamic_viscosity = lambda: viscosity * density
    return asb.OperatingPoint(atmosphere, velocity=velocity)


def test_Cl_max_of_airfoils_at_high_Reynolds_number(get_airfoil):
    """
    Measurements at a Reynolds number of 9e6, smooth: Datcom, Tables 4.1.1-A and -B, which are from
    Abbott, von Doenhoff & Stivers, "Summary of Airfoil Data", NACA Report 824, 1945.
    """
    measured = {
        "naca0006": 0.92,
        "naca0009": 1.32,
        "naca1412": 1.58,
        "naca2412": 1.68,
        "naca2418": 1.47,
        "naca4412": 1.67,
        "naca4415": 1.64,
        "naca4418": 1.53,
        "naca4421": 1.47,
        "naca4424": 1.38,
        "naca23012": 1.79,
        "naca23018": 1.60,
        "naca63209": 1.40,
        "naca633418": 1.57,
        "naca64206": 1.03,
        "naca642415": 1.65,
        "naca65210": 1.40,
        "naca652415": 1.61,
        "naca654421": 1.56,
        "naca662215": 1.50,
    }
    errors = [
        Cl_max_airfoil(get_airfoil(name), Re=9e6, method="datcom") / Cl_max - 1
        for name, Cl_max in measured.items()
    ]
    assert rms(errors) < 0.055
    assert abs(onp.mean(errors)) < 0.02


def test_Cl_max_at_lower_Reynolds_numbers(get_airfoil):
    """
    Measurements: Loftin & Smith, "Aerodynamic Characteristics of 15 NACA Airfoil Sections at Seven
    Reynolds Numbers from 0.7e6 to 9.0e6", NACA TN 1945, 1949, Figures 19 and 22.
    """
    Re = onp.array([0.7, 1, 1.5, 2, 3, 6, 9]) * 1e6
    measured = {
        "naca0012": [1.06, 1.16, 1.24, 1.34, 1.53, 1.595, 1.59],
        "naca4412": [1.37, 1.385, 1.44, 1.49, 1.505, 1.63, 1.665],
        "naca4415": [1.42, 1.395, 1.41, 1.47, 1.42, 1.57, 1.63],
        "naca23012": [1.175, 1.30, 1.43, 1.505, 1.61, 1.745, 1.795],
        "naca642415": [1.20, 1.245, 1.315, 1.375, 1.48, 1.615, 1.645],
        "naca643418": [1.225, 1.255, 1.30, 1.31, 1.35, 1.485, 1.57],
    }
    errors = onp.array(
        [
            Cl_max_airfoil(get_airfoil(name), Re, method="datcom") / onp.array(Cl_max)
            - 1
            for name, Cl_max in measured.items()
        ]
    )
    assert rms(errors) < 0.08
    assert abs(onp.mean(errors)) < 0.03


def test_Cl_max_of_a_modern_airfoil(get_airfoil):
    """
    The NASA LS(1)-0417, or GA(W)-1, has a maximum lift coefficient of 2.0 at a Reynolds number of
    6e6: McGhee & Beasley, "Low-Speed Aerodynamic Characteristics of a 17-Percent-Thick Airfoil
    Section Designed for General Aviation Applications", NASA TN D-7428, 1973, page 1. The charts for
    NACA airfoils do not hold for it.
    """
    airfoil = get_airfoil("ls417")
    Cl_max = Cl_max_airfoil(airfoil, Re=6e6)
    assert Cl_max == pytest.approx(2.0, rel=0.08)
    assert Cl_max_airfoil(airfoil, Re=6e6, method="datcom") < 1.6
    # An airfoil given by coordinates, whose chord line is not quite horizontal
    assert Cl_max_airfoil(asb.Airfoil("ls417"), Re=6e6) == pytest.approx(
        Cl_max, rel=2e-3
    )


def test_Cl_max_is_smooth(get_airfoil):
    """
    The maximum of NeuralFoil's lift has no kink where the best of the samples at whole degrees switches from one to the
    next, as for the NACA 4412 at a Reynolds number of 72,611 (from 14 to 15 degrees; the slope by ln(Re) was 0.065 on one
    side and 0.155 on the other). In an optimization, its derivatives are those of the lift at the maximum.
    """
    airfoil = get_airfoil("naca4412")

    def get_Cl_max(ln_Re):
        return Cl_max_airfoil(airfoil, Re=np.exp(ln_Re))

    ln_Re, step = onp.log(72610.7), 1e-6
    middle = get_Cl_max(ln_Re)
    left = (middle - get_Cl_max(ln_Re - step)) / step
    right = (get_Cl_max(ln_Re + step) - middle) / step
    assert left == pytest.approx(right, rel=1e-3)

    opti = asb.Opti()
    x = opti.variable(init_guess=ln_Re)
    slope = opti.value(np.gradient_of(get_Cl_max, x))
    assert slope == pytest.approx((left + right) / 2, rel=1e-3)


def test_Cl_max_takes_the_largest_of_several_peaks(get_airfoil):
    """
    At low Reynolds numbers, NeuralFoil's lift of the NACA 4412 has peaks at 11.5 and 18 degrees, and the samples at
    whole degrees can rank them wrongly. Cl_max is the largest of all peaks, so it does not jump where the best sample
    switches (it jumped from 0.92903 to 0.93850 between Reynolds numbers of 39,010 and 39,034), and it is the maximum of a
    fine sampling.
    """
    airfoil = get_airfoil("naca4412")
    Re = onp.array([39010.4, 39034.3])
    Cl_max = Cl_max_airfoil(airfoil, Re=Re)
    alphas = onp.linspace(0, 25, 2501)
    fine = airfoil.get_aero_from_neuralfoil(
        alpha_deg=onp.tile(alphas, 2), Re=onp.repeat(Re, len(alphas))
    )["CL"].reshape(2, -1)
    assert Cl_max == pytest.approx(fine.max(axis=1), abs=1e-5)
    assert Cl_max[1] - Cl_max[0] == pytest.approx(fine.max(axis=1)[1] - fine.max(axis=1)[0], abs=1e-5)
    # The NACA 23012 at 52,710: the samples' best is at 25 degrees, but the maximum is at 8.7
    assert Cl_max_airfoil(get_airfoil("naca23012"), Re=52710) == pytest.approx(0.96470, abs=1e-5)


def test_Cl_max_where_the_lift_falls_off_a_cliff_or_peaks_at_an_end(get_airfoil):
    """
    At a Reynolds number of 5e4 and Mach 0.65, the lift of the NACA 4412 peaks near 9 degrees and falls to 0.80 by 9.45:
    Cl_max is that peak, not the lift at 25 degrees (1.1796), also at Mach 0.6536. At 1e4, the lift rises up to 25
    degrees, so every candidate starts at an end (this crashed).
    """
    airfoil = get_airfoil("naca4412")
    alphas = onp.linspace(0, 25, 5001)
    mach = onp.array([0.6516, 0.6536])
    fine = [
        airfoil.get_aero_from_neuralfoil(alpha_deg=alphas, Re=5e4, mach=m)["CL"].max()
        for m in mach
    ]
    assert Cl_max_airfoil(airfoil, Re=5e4, mach=mach) == pytest.approx(fine, abs=1e-5)
    at_25 = airfoil.get_aero_from_neuralfoil(alpha_deg=25, Re=1e4, mach=mach)["CL"]
    assert Cl_max_airfoil(airfoil, Re=1e4, mach=mach) == pytest.approx(at_25, abs=1e-12)


def test_Cl_max_holds_its_peaks_in_an_optimization(get_airfoil):
    """
    In an `Opti`, which samples are local maxima is held from the initial guess, so Cl_max does not jump where they
    change (the NACA 4412 at Mach 0.6 went 1.32810 -> 1.29544 between Reynolds numbers of 42,213 and 42,171). It is the
    fine maximum there, and its derivatives are those of numbers also where the maximum is at the end of the range.
    """
    airfoil = get_airfoil("naca4412")
    opti = asb.Opti()
    Re = opti.parameter(42213.42)
    Cl_max = Cl_max_airfoil(airfoil, Re=Re, mach=0.6)
    alphas = onp.linspace(9, 12, 3001)
    for value in (42213.42, 42170.55):
        opti.set_value(Re, value)
        fine = airfoil.get_aero_from_neuralfoil(alpha_deg=alphas, Re=value, mach=0.6)["CL"].max()
        assert opti.value(Cl_max) == pytest.approx(fine, abs=1e-6)

    # Built where the maximum is inside the range, evaluated where it is at 25 degrees
    opti = asb.Opti()
    log_Re = opti.parameter(onp.log(1e5))
    Cl_max = Cl_max_airfoil(airfoil, Re=np.exp(log_Re))
    slope = np.gradient_of(lambda x: Cl_max_airfoil(airfoil, Re=np.exp(x)), log_Re)
    opti.set_value(log_Re, onp.log(1e4))
    step = 1e-4
    numbers = [Cl_max_airfoil(airfoil, Re=1e4 * onp.exp(sign * step)) for sign in (-1, 1)]
    assert opti.value(slope) == pytest.approx((numbers[1] - numbers[0]) / (2 * step), rel=1e-3)


def test_Cl_max_finds_a_peak_between_samples(get_airfoil):
    """
    The lift of the NACA 4412 at Mach 0.6 and a Reynolds number of 42,100 peaks at 10.7 degrees, between samples at
    whole degrees of which neither is a local maximum. The slopes at the samples show it (it was 3% low).
    """
    airfoil = get_airfoil("naca4412")
    alphas = onp.linspace(9, 12, 3001)
    fine = airfoil.get_aero_from_neuralfoil(alpha_deg=alphas, Re=42100, mach=0.6)["CL"].max()
    assert Cl_max_airfoil(airfoil, Re=42100, mach=0.6) == pytest.approx(fine, abs=1e-6)


def test_Cl_max_falls_with_mach_number(get_airfoil):
    Cl_max = Cl_max_airfoil(
        get_airfoil("naca2412"),
        Re=9e6,
        mach=onp.array([0, 0.2, 0.5, 0.7]),
        method="datcom",
    )
    # NeuralFoil's gain at Mach 0.2 is held under +1%
    assert Cl_max[0] < Cl_max[1] < 1.01 * Cl_max[0]
    assert Cl_max[0] > Cl_max[2] > Cl_max[3] > 0.5


def test_datcom_Cl_max_rises_with_Reynolds_number():
    """
    The chart's data rise with the Reynolds number for every nose (dy), so Cl_max does, too, from 3e6 to 1e9, for noses
    across the chart (NACA 0004 to 0015: dy 1 to 4), at Mach 0. The cubic through the chart's points overshot them and
    fell toward 25e6 for dy 1.5 to 2.5 (the NACA 0008 by 0.016 from 1.8e7), and its continuation fell on (by 0.128 to
    1e9). Below 3e6, it falls no more than NeuralFoil's own Cl_max (a reference Reynolds number that fell below 3e6 made
    the NACA 0007 fall by 0.10 near 1e6).
    """
    Re = onp.geomspace(1e5, 1e9, 300)

    def largest_fall(x):
        return onp.max(onp.maximum.accumulate(x) - x)

    for thickness in range(4, 16):
        airfoil = asb.KulfanAirfoil(f"naca00{thickness:02d}")
        Cl_max = Cl_max_airfoil(airfoil, Re=Re, method="datcom")
        assert onp.min(onp.diff(Cl_max[Re >= 3e6])) >= -1e-12, thickness
        assert largest_fall(Cl_max) <= largest_fall(Cl_max_airfoil(airfoil, Re=Re)) + 1e-4, thickness


@pytest.mark.parametrize("mach", [0, 0.3])
def test_datcom_Cl_max_falls_only_where_NeuralFoils_ratio_falls(mach):
    """
    Cl_max by Datcom is the chart at a reference Reynolds number, both rising with Re, times a cap of NeuralFoil's ratio
    of Cl_max at Re and at the reference, which rises with slope at most 1. So between neighbouring Reynolds numbers, it
    falls by no more than the chart times the fall of the ratio, and not where the ratio does not fall. (A soft minimum
    of the ratio and 1 turned back toward 1 as a gain grew, so that Cl_max fell just above 3e6 at Mach 0.3. A fall of
    NeuralFoil's own ratio, as below 3e6, is allowed here: `test_datcom_Cl_max_rises_with_Reynolds_number` bounds it.)
    """
    from aerosandbox.library.aerodynamics.high_lift import _Cl_max_from_charts, _reference_Re

    Re = onp.geomspace(1e5, 1e9, 120)
    Re_reference = _reference_Re(Re)
    names = [f"naca00{thickness:02d}" for thickness in range(4, 16)] + ["naca2412", "naca23012", "naca64a010"]
    for name in names:
        airfoil = asb.KulfanAirfoil(name)
        Cl_max = Cl_max_airfoil(airfoil, Re=Re, mach=mach, method="datcom")
        ratio = Cl_max_airfoil(airfoil, Re=Re, mach=mach) / Cl_max_airfoil(airfoil, Re=Re_reference)
        chart = _Cl_max_from_charts(airfoil, Re_reference)
        fall_of_ratio = onp.maximum(ratio[:-1] - ratio[1:], 0)
        assert onp.all(onp.diff(Cl_max) >= -chart[:-1] * fall_of_ratio - 1e-12), name


def test_cap_of_NeuralFoils_gain():
    """It keeps a loss as it is, holds a gain under +1%, and rises with the ratio."""
    from aerosandbox.library.aerodynamics.high_lift import _cap_gain

    ratio = onp.linspace(0.5, 1.5, 100_001)
    capped = _cap_gain(ratio)
    assert onp.min(onp.diff(capped)) >= 0
    assert onp.array_equal(capped[ratio <= 1], ratio[ratio <= 1])
    assert _cap_gain(1.0) == 1
    assert onp.max(capped) <= 1.01
    step = 1e-6
    assert (_cap_gain(1 + step) - 1) / step == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("library", ["opti", "torch"])
def test_datcom_Cl_max_is_smooth_at_the_edges_of_the_charts(get_airfoil, library):
    """
    The charts span Reynolds numbers of 3e6 to 25e6. Above them, the chart is continued with its value and slope; the
    reference Reynolds number at which the charts are taken is exactly 3e6 below 3e6, and joins Re itself at 6e6, the
    chart's second point, with its value and slope. So Cl_max has no kink at 3e6, 6e6 or 25e6, where an optimizer would
    meet it (Peter Sharpe's rule, 2026-12-27). For the NACA 2412, the slopes by ln(Re) were 0.1005 and 0.1849 at 3e6,
    and 0.2095 and 0 at 25e6. The derivatives equal central differences. (JAX takes a minute to trace this; the change
    is the same `where` in every library.)
    """
    from aerosandbox.numpy._dispatch import jacobian_of

    airfoil = get_airfoil("naca2412")

    def get_Cl_max(ln_Re):
        return Cl_max_airfoil(airfoil, Re=np.exp(ln_Re), method="datcom")

    # On both sides of each edge, in one run
    ln_Re, h = onp.log([3e6, 3e6, 6e6, 6e6, 25e6, 25e6]) + [-1e-3, 1e-3] * 3, 1e-5
    differences = (get_Cl_max(ln_Re + h) - get_Cl_max(ln_Re - h)) / (2 * h)
    if library == "opti":
        opti = asb.Opti()
        x = opti.parameter(ln_Re)
        slopes = onp.diag(opti.value(jacobian_of(get_Cl_max, x)))
    else:
        torch = pytest.importorskip("torch")
        x = torch.tensor(ln_Re, dtype=torch.float64)
        slopes = onp.diag(jacobian_of(get_Cl_max, x).numpy())
    assert slopes == pytest.approx(differences, rel=1e-5)
    assert slopes[[0, 2, 4]] == pytest.approx(slopes[[1, 3, 5]], rel=1e-2)


@pytest.mark.parametrize(
    "device, tolerance, cases",
    [
        # Airfoil, chord fraction, deflection, increment in maximum lift: calculated in the Datcom, measured
        (
            "plain",
            0.25,
            [
                ("naca0009", 0.25, 10, 0.27, 0.23),
                ("naca0006", 0.30, 50, 0.91, 0.76),
                ("naca0009", 0.20, 30, 0.56, 0.43),
                ("naca0009", 0.30, 30, 0.64, 0.57),
                ("naca0009", 0.40, 30, 0.66, 0.53),
            ],
        ),
        (
            "split",
            0.16,
            [
                ("naca65210", 0.20, 60, 0.75, 0.78),
                ("naca0012", 0.20, 60, 0.84, 0.69),
                ("naca1410", 0.20, 60, 0.74, 0.82),
                ("naca23012", 0.20, 60, 0.84, 0.98),
                ("naca23012", 0.10, 60, 0.59, 0.75),
                ("naca23021", 0.40, 60, 1.73, 1.54),
            ],
        ),
        (
            "slotted",
            0.12,
            [
                ("naca65210", 0.25, 30, 0.79, 0.87),
                ("naca23012", 0.30, 40, 1.24, 1.36),
                ("naca23012", 0.2566, 30, 0.88, 1.03),
                ("naca23012", 0.40, 40, 1.27, 1.30),
            ],
        ),
        (
            "double-slotted",
            0.17,
            [
                ("naca65210", 0.312, 40, 1.20, 1.33),
                ("naca65210", 0.312, 50, 1.47, 1.20),
                ("naca23021", 0.32, 50, 2.30, 1.86),
                ("naca23012", 0.30, 50, 1.65, 1.63),
                ("naca23012", 0.40, 40, 1.82, 1.91),
            ],
        ),
        (
            "fowler",
            0.18,
            [
                ("naca65210", 0.25, 35, 1.03, 1.04),
                ("naca23012", 0.2667, 40, 1.47, 1.09),
                ("naca23012", 0.30, 40, 1.65, 1.75),
                ("naca23012", 0.40, 30, 1.71, 1.70),
            ],
        ),
    ],
)
def test_maximum_lift_of_airfoils_with_flaps(get_airfoil, device, tolerance, cases):
    """Datcom, Table 6.1.1.3-A: its own calculations, which use the same method, and measurements."""
    calculated, datcom, measured = onp.array(
        [
            (
                high_lift_airfoil(
                    get_airfoil(name),
                    device,
                    deflection_deg=deflection,
                    chord_fraction=chord,
                )["delta_Cl_max"],
                datcom,
                measured,
            )
            for name, chord, deflection, datcom, measured in cases
        ]
    ).T
    assert calculated == pytest.approx(datcom, rel=0.09)
    assert onp.mean(onp.abs(calculated / measured - 1)) < tolerance


def test_maximum_lift_of_airfoils_with_leading_edge_devices(get_airfoil):
    """
    Datcom, Table 6.1.1.3-B: measurements of NACA TN 3007, TN 3040 and TN 459. The Datcom says that the
    method is good up to 30 degrees for flaps, and 20 degrees for slats, but lists the others, too.
    """
    measurements: list[tuple[str, Device, float, float, float]] = [
        ("naca64a010", "leading-edge flap", 0.15, 15, 0.39),
        ("naca64a010", "leading-edge flap", 0.15, 30, 0.56),
        ("naca64a010", "leading-edge flap", 0.15, 45, 0.46),
        ("naca64a010", "slat", 0.17, 15, 0.66),
        ("naca64a010", "slat", 0.17, 25.6, 0.90),
        ("clarky", "slat", 0.13, 11.5, 0.76),
        ("clarky", "slat", 0.13, 14, 0.79),
        ("clarky", "slat", 0.13, 16.5, 0.76),
        ("clarky", "slat", 0.13, 19, 0.77),
        ("clarky", "slat", 0.13, 21.5, 0.55),
        ("clarky", "slat", 0.13, 24, 0.722),
        ("clarky", "slat", 0.13, 26.5, 0.715),
    ]
    errors = [
        high_lift_airfoil(
            get_airfoil(name), device, deflection_deg=deflection, chord_fraction=chord
        )["delta_Cl_max"]
        - measured
        for name, device, chord, deflection, measured in measurements
    ]
    assert onp.mean(onp.abs(errors)) < 0.15


@pytest.mark.parametrize(
    "airfoil, device, chord, Re, deflections, extensions, delta_Cl, delta_Cm, tolerance",
    [
        # Tables 6.1.1.1-A to -E, and 6.1.2.1-C and -E
        ("naca0009", "plain", 0.2, 2.76e6, [10, 20, 30, 40, 50, 60], 0, [0.42, 0.74, 0.85, 0.99, 1.15, 1.24], None, 0.12),
        ("naca0009", "plain", 0.5, 3.4e6, [10, 20, 30, 40, 45], 0, [0.80, 1.02, 1.25, 1.52, 1.65], None, 0.05),
        ("naca23012", "split", 0.1, 3.5e6, [15, 30, 45, 60], 0, [0.37, 0.64, 0.82, 0.94], [-0.085, -0.145, -0.185, -0.195], 0.08),
        ("naca23012", "split", 0.3, 3.5e6, [15, 30, 45, 60], 0, [0.63, 1.06, 1.37, 1.55], None, 0.08),
        ("naca23012", "slotted", 0.257, 3.5e6, [10, 20, 30, 40, 50], [0.03, 0.05, 0.06, 0.07, 0.08], [0.48, 1.0, 1.48, 1.64, 1.59], [-0.110, -0.240, -0.355, -0.395, -0.355], 0.10),
        ("naca65210", "slotted", 0.25, 6e6, [29.1, 39.1, 49.1], [0.075, 0.078, 0.076], [1.45, 1.78, 1.72], [-0.360, -0.420, -0.395], 0.13),
        ("naca23012", "fowler", 0.25, 3.5e6, [40], [0.25], [1.98], [-0.62], 0.10),
        ("naca64210", "double-slotted", 0.3125, 6e6, [55], [0.139], [2.61], [-0.633], 0.08),
        ("naca1410", "double-slotted", 0.3125, 6e6, [50], [0.141], [2.49], [-0.606], 0.06),
        ("naca23012", "double-slotted", 0.32, 3.5e6, [60], [0.221], [2.53], [-0.713], 0.15),
    ],
)  # fmt: skip
def test_lift_and_moment_at_zero_angle_of_attack(
    get_airfoil, airfoil, device, chord, Re, deflections, extensions, delta_Cl, delta_Cm, tolerance
):  # fmt: skip
    """Measurements, listed in the Datcom. The tolerances are for the mean error."""
    result = high_lift_airfoil(
        get_airfoil(airfoil),
        device,
        deflection_deg=onp.array(deflections),
        chord_fraction=chord,
        chord_extension=onp.array(extensions),
        Re=Re,
    )
    errors = onp.abs(result["delta_Cl_0"] / onp.array(delta_Cl) - 1)
    assert onp.mean(errors) < tolerance
    if delta_Cm is not None:
        errors = onp.abs(result["delta_Cm"] / onp.array(delta_Cm) - 1)
        assert onp.mean(errors) < tolerance


@pytest.mark.parametrize("device", ["leading-edge flap", "slat"])
def test_lift_and_moment_of_leading_edge_devices(get_airfoil, device):
    """
    Thin-airfoil theory (Glauert): a slope of the camber line of dz/dx adds a lift coefficient of
    -2 * integral(dz/dx * (1 - cos(t)) dt), and a moment coefficient about the quarter chord of
    1/2 * integral(dz/dx * (cos(2 t) - cos(t)) dt), where x = (1 - cos(t)) / 2. With the nose down by 10
    degrees, dz/dx is +10 degrees ahead of the hinge.
    """
    result = high_lift_airfoil(
        get_airfoil("naca2412"), device, deflection_deg=10, chord_fraction=0.2
    )
    n = 100_000
    t = (onp.arange(n) + 0.5) * onp.pi / n
    slope = onp.where((1 - onp.cos(t)) / 2 < 0.2, onp.radians(10), 0)
    assert result["delta_Cl_0"] == pytest.approx(
        -2 * onp.sum(slope * (1 - onp.cos(t))) * onp.pi / n, rel=1e-3
    )
    assert result["delta_Cm"] == pytest.approx(
        onp.sum(slope * (onp.cos(2 * t) - onp.cos(t))) / 2 * onp.pi / n, rel=1e-3
    )


def test_drag_of_flaps(get_airfoil):
    """
    Compare with another fit to measurements: Young, "The Aerodynamic Characteristics of Flaps", ARC
    R&M 2622, 1947, as given by McCormick, "Aerodynamics, Aeronautics, and Flight Mechanics", 1979.
    """
    flaps: list[tuple[Device, onp.ndarray, float]] = [
        ("plain", onp.array([20, 40, 60]), 0.2),
        ("slotted", onp.array([20, 30, 40]), 0.25),
    ]
    plain, slotted = (
        high_lift_airfoil(
            get_airfoil("naca23012"),
            device,
            deflection_deg=deflections,
            chord_fraction=chord,
        )
        for device, deflections, chord in flaps
    )
    assert plain["delta_Cd"] == pytest.approx(
        1.7 * 0.2**1.38 * np.sind([20, 40, 60]) ** 2, abs=0.006
    )
    assert slotted["delta_Cd"] == pytest.approx(
        0.9 * 0.25**1.38 * np.sind([20, 30, 40]) ** 2, abs=0.01
    )


def test_no_effect_without_deflection(get_airfoil):
    for device in ["plain", "split", "slotted", "double-slotted", "fowler", "slat"]:
        result = high_lift_airfoil(
            get_airfoil("naca2412"), device, deflection_deg=0, chord_fraction=0.2
        )
        if device == "slat":
            assert onp.isnan(result.pop("delta_Cd"))  # There is no method for it
        for increment in result.values():
            assert increment == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize(
    "taper, aspect_ratio, root, twist, Re, chord, CL_max",
    [
        (2.5, 8.04, "naca4416", -4.5, 4.32e6, 1.990, 1.54),
        (2.5, 10.05, "naca4420", -3.5, 3.49e6, 1.592, 1.43),
        (2.5, 12.06, "naca4424", -3.0, 2.87e6, 1.328, 1.27),
        (2.5, 8.04, "naca4424", -2.4, 4.32e6, 1.990, 1.37),
        (3.5, 8.03, "naca4415", -3.0, 4.00e6, 2.070, 1.54),
        (3.5, 10.04, "naca4418", -3.0, 4.00e6, 1.656, 1.45),
        (3.5, 12.06, "naca4422", -3.0, 4.00e6, 1.380, 1.33),
    ],
)
def test_clean_wings_against_measurements(
    get_airfoil, taper, aspect_ratio, root, twist, Re, chord, CL_max
):
    """
    Neely, Bollech, Westrick & Graham, "Experimental and Calculated Characteristics of Several NACA
    44-Series Wings", NACA TN 1270, 1947, Tables I and II. With measured airfoil data, the same method
    is 0 to 0.12 low there. All wings stalled first in the inboard 60 percent of the span.

    The report gives the root and a "construction tip" (its chord and twist), with parabolic tips over the outer 5% of
    the semispan; it does not say how the sections in between were made. Here, the wing is straight from the root to the
    construction tip, so its airfoils in between count by their chords. That lowers the result by 0.03 on average,
    compared with a blend by the span alone.
    """
    span = 4.572
    root_chord = 2 * span / aspect_ratio / (1 + 1 / taper)
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec([-0.25 * c, y, 0], c, twist_deg=t, airfoil=get_airfoil(name))
            for y, c, t, name in [
                (0, root_chord, 0, root),
                (span / 2, root_chord / taper, twist, "naca4412"),
            ]
        ],
    )
    result = high_lift_wing(
        wing, make_op_point(50, chord * 0.3048, Re), Cl_max_method="datcom"
    )
    assert -0.15 < result["CL_max"] / CL_max - 1 < 0.02
    assert 0.1 < result["y_stall"] / (span / 2) < 0.65


def test_swept_wing_stalls_at_the_tip():
    """
    Schneider, "A Comparison of the Spanwise Loading Calculated by Various Methods with Experimental
    Loadings Obtained on a 45 Degree Sweptback Wing of Aspect Ratio 8.02", NACA Report 1208, 1954: the
    tip had begun to stall at a lift coefficient of 1.01 with fences, and at a lower one without.
    """
    airfoil = asb.Airfoil("naca64a010").blend_with_another_airfoil(
        asb.Airfoil("naca633018"), 0.25
    )  # Close to the NACA 63(1)A012 of the test
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec([y - chord / 4, y, 0], chord, airfoil=airfoil)
            for y, chord in [(0, 1.379), (4.01, 0.45 * 1.379)]
        ],
    )
    result = high_lift_wing(
        wing, make_op_point(60, 1.05, Re=4e6), Cl_max_method="datcom"
    )
    assert 0.7 < result["CL_max"] < 1.01
    assert result["y_stall"] / 4.01 > 0.7


def test_dihedral_and_winglets():
    """
    Dihedral lowers the maximum lift by its cosine only, and winglets do not change it. The force on the
    narrow strips beside a bend must not look like a stall.
    """
    op_point = asb.OperatingPoint(velocity=40)
    devices: dict[str, Device] = {"Flap": "slotted"}

    def analyze(wing):
        result = high_lift_wing(wing, op_point, devices)
        lift = {
            key: result[key] * wing.area()
            for key in ["CL_max", "delta_CL_0", "delta_CD"]
        }
        return result, lift

    flat_wing = make_wing(30)
    flat, flat_lift = analyze(flat_wing)
    for dihedral in (5, 10):
        result, _ = analyze(make_wing(30, dihedral=dihedral))
        for key in ["CL_max", "delta_CL_0"]:
            assert result[key] == pytest.approx(flat[key] * np.cosd(dihedral))
        assert result["y_stall"] == pytest.approx(flat["y_stall"])

    for y, z in [(5.05, 0.8), (5, 0.8), (5, -0.8), (4.9, 0.8)]:
        wing = make_wing(30)
        wing.xsecs.append(
            asb.WingXSec([0.6, y, z], 0.5, airfoil=wing.xsecs[-1].airfoil)
        )
        result, lift = analyze(wing)
        assert lift == pytest.approx(flat_lift)
        assert result["y_stall"] == pytest.approx(flat["y_stall"])
        # The moment about a point further aft
        shift = wing.aerodynamic_center()[0] - flat_wing.aerodynamic_center()[0]
        assert result["delta_CM"] * wing.area() * wing.mean_aerodynamic_chord() == (
            pytest.approx(
                flat["delta_CM"] * flat_wing.area() * flat_wing.mean_aerodynamic_chord()
                + flat_lift["delta_CL_0"] * shift
            )
        )


def test_winglets_with_optimization_variables():
    """They are found if span and sweep are variables. If the angle is one, there is an error."""

    def get_lift(semispan=5.0, sweep=0.0, dy=0.0, dz=0.8, dihedral=0.0):
        wing = make_wing(30, semispan=semispan, sweep=sweep, dihedral=dihedral)
        if dy is not None:
            x, y, z = [wing.xsecs[-1].xyz_le[i] for i in range(3)]
            wing.xsecs.append(
                asb.WingXSec(
                    [x + 0.5, y + dy, z + dz], 0.5, airfoil=wing.xsecs[-1].airfoil
                )
            )
        return (
            high_lift_wing(wing, asb.OperatingPoint(velocity=40))["CL_max"]
            * wing.area()
        )

    opti = asb.Opti()

    def get_lift_with_variables(variables, **kwargs):
        """Get the lift, with some inputs as parameters of an optimization problem."""
        parameters = {k: opti.parameter(value=v) for k, v in variables.items()}
        lift = get_lift(**parameters, **kwargs)
        return opti.value(lift)

    # A vertical winglet does not change the lift, at any height
    planform = {"semispan": 5.5, "sweep": 10.0}
    lift = get_lift_with_variables({**planform, "dz": 0.6}, dy=0)
    assert lift == pytest.approx(get_lift(**planform, dy=None))

    # A flat extension of the tip does
    lift = get_lift_with_variables({"dy": 0.6}, dz=0)
    assert lift == pytest.approx(get_lift(dy=0.6, dz=0))
    assert lift > 1.05 * get_lift(dy=None)

    for variable in ["dy", "dz"]:
        with pytest.raises(ValueError, match="leave the winglet out of the wing"):
            get_lift(**{"dy": 0.05, variable: opti.variable(init_guess=0.5)})

    # Without a size at the initial guess, there is no way to tell from that
    height = opti.variable(init_guess=0)
    with pytest.raises(ValueError, match="leave the winglet out of the wing"):
        get_lift(dy=0.1 * height, dz=height)


@pytest.mark.parametrize("sweep", [-30, 0, 30])
def test_maximum_lift_does_not_depend_on_the_strips(sweep):
    """More cross-sections close to the root of the same wing give narrower strips there."""
    op_point = asb.OperatingPoint(velocity=40)
    CL_max, CL_max_with_narrow_strips = (
        high_lift_wing(
            asb.Wing(
                symmetric=True,
                xsecs=[
                    asb.WingXSec(
                        [y * np.tand(sweep), y, 0], 1.6, airfoil=asb.Airfoil("naca2415")
                    )
                    for y in ys
                ],
            ),
            op_point,
        )["CL_max"]
        for ys in [(0, 5), (0, 0.1, 0.3, 5)]
    )
    assert CL_max_with_narrow_strips == pytest.approx(CL_max, rel=0.03)


def test_airplanes_against_measurements(get_airfoil):
    """
    The maximum lift of light airplanes, with flaps up, in a takeoff position, and down. They were
    measured in the full-scale wind tunnel at NASA Langley, without propellers:

    - A light single-engine low-wing airplane: Shivers, Fink & Ware, NASA TN D-5857, 1970, Fig. 4.
    - A light twin: Fink & Freeman, NASA TN D-4983, 1969, Fig. 4. It does not say which type its flaps are.
    - A mockup of a light twin with split flaps: Fink, Shivers & Greer, NASA TN D-6238, 1971, Fig. 8.
    - A mockup of a light single-engine high-wing airplane: Greer, Shivers, Fink & Carter, NASA TN
      D-7149, 1973, Fig. 5. Its flap chord is an estimate.

    And, only to see if the results are plausible, that of two airliners in flight, with flaps down:
    Rudolph, "High-Lift Systems on Commercial Subsonic Airliners", NASA CR-4746, 1996, Fig. 2.29, with a
    maximum lift of 1.54 times that on approach (page 41). Their airfoils, taper, and some sizes of
    flaps and slats are estimates; the other sizes and the angles are from pages 68 and 76.

    Other flap spans and chords are from the drawings.
    """

    def analyze(
        span,
        area,
        taper,
        airfoils,
        flap,  # Start and end, as fractions of the semispan, chord fraction, type, chord extension
        deflection,
        op_point,
        twist=-3.0,
        sweep=0.0,
        dihedral=0.0,
        slat=None,  # The same, and the deflection
        method="datcom",
    ):
        root_chord = 2 * area / span / (1 + taper)
        stations = {**{eta: None for eta in flap[:2]}, **dict(airfoils)}
        xsecs = []
        for eta in sorted(stations):
            chord = root_chord * (1 - (1 - taper) * eta)
            surfaces = []
            if flap[0] <= eta < flap[1]:
                surfaces.append(
                    asb.ControlSurface(
                        name="Flap", hinge_point=1 - flap[2], deflection_deg=deflection
                    )
                )
            if slat and slat[0] <= eta < slat[1]:
                surfaces.append(
                    asb.ControlSurface(
                        name="Slat",
                        trailing_edge=False,
                        hinge_point=slat[2],
                        deflection_deg=-slat[3],
                    )
                )
            for (eta_a, a), (eta_b, b) in itertools.pairwise(airfoils):
                if eta_a <= eta <= eta_b:
                    # The surface is straight from a to b, so their airfoils count by their chords
                    blend = (eta - eta_a) / (eta_b - eta_a)
                    blend = blend * (1 - (1 - taper) * eta_b) / (1 - (1 - taper) * eta)
                    airfoil = (
                        get_airfoil(b)
                        if blend == 1
                        else get_airfoil(a)
                        if blend == 0
                        else get_airfoil(a).blend_with_another_airfoil(
                            get_airfoil(b), blend
                        )
                    )
            x_quarter_chord = eta * span / 2 * np.tand(sweep)
            xsecs.append(
                asb.WingXSec(
                    [
                        x_quarter_chord - chord / 4,
                        eta * span / 2,
                        eta * span / 2 * np.tand(dihedral),
                    ],
                    chord,
                    twist_deg=twist * eta,
                    airfoil=airfoil,
                    control_surfaces=surfaces,
                )
            )
        devices, extensions = {"Flap": flap[3]}, {"Flap": flap[4]}
        if slat:
            devices["Slat"] = "slat"
        wing = asb.Wing(symmetric=True, xsecs=xsecs)
        return high_lift_wing(wing, op_point, devices, extensions, Cl_max_method=method)

    tunnel = asb.OperatingPoint(velocity=28)
    approach = asb.OperatingPoint(velocity=65)

    low_wing_single = {
        "span": 10.20, "area": 16.70, "taper": 0.53, "dihedral": 7.5, "op_point": tunnel,
        "airfoils": [(0, "naca4415"), (1, "naca6410")],
        "flap": (0.133, 0.663, 0.20, "slotted", 0),
    }  # fmt: skip
    light_twin = {
        "span": 10.97, "area": 16.50, "taper": 0.49, "dihedral": 5, "op_point": tunnel, "twist": 0,
        "airfoils": [(0, "naca642215"), (1, "naca642215")],
        "flap": (0.109, 0.623, 0.22, "plain", 0),
    }  # fmt: skip
    twin_with_split_flaps = {
        "span": 11.26, "area": 16.65, "taper": 0.66, "dihedral": 5, "op_point": tunnel,
        "airfoils": [(0, "naca23018"), (0.33, "naca23015"), (1, "naca23009")],
        "flap": (0.14, 0.656, 0.29, "split", 0),
    }  # fmt: skip
    high_wing_single = {
        "span": 11.20, "area": 16.25, "taper": 0.73, "dihedral": 1.5, "op_point": tunnel,
        "airfoils": [(0, "naca642215"), (1, "naca641112")],
        "flap": (0.109, 0.636, 0.30, "slotted", 0.05),
    }  # fmt: skip
    bae_146 = {
        "span": 26.34, "area": 77.3, "taper": 0.36, "sweep": 15, "dihedral": -3, "op_point": approach, "method": "neuralfoil",
        "airfoils": [(0, "sc20714"), (1, "sc20412")],
        "flap": (0.136, 0.79, 0.33, "fowler", 0.32),
    }  # fmt: skip
    airbus_a320 = {
        "span": 34.1, "area": 122.4, "taper": 0.24, "sweep": 25, "dihedral": 5, "op_point": approach, "method": "neuralfoil",
        "airfoils": [(0, "sc20714"), (1, "sc20412")],
        "flap": (0.11, 0.78, 0.25, "fowler", 0.15),
        "slat": (0.11, 1.0, 0.17, 27),
    }  # fmt: skip

    datcom_errors, neuralfoil_errors = [], []
    for airplane, CL_max_flaps_up, flaps_down in [
        # The maximum lift with flaps up, and at two deflections
        (low_wing_single, 1.38, [(20, 1.60), (30, 1.65)]),
        (light_twin, 1.24, [(15, 1.45), (27, 1.60)]),
        (twin_with_split_flaps, 1.47, [(15, 1.52), (35, 1.65)]),
        (high_wing_single, 1.57, [(10, 1.85), (30, 2.15)]),
    ]:
        results = [
            analyze(**airplane, deflection=deflection) for deflection, _ in flaps_down
        ]
        measured = onp.array([CL_max_flaps_up, *[CL_max for _, CL_max in flaps_down]])
        # The effect of flaps does not depend on the method for the clean wing (see the test below)
        flap_effect = onp.array([0, *[result["delta_CL_max"] for result in results]])
        clean = analyze(**airplane, deflection=0, method="neuralfoil")["CL_max"]
        datcom_errors.extend((results[0]["CL_max_clean"] + flap_effect) / measured - 1)
        neuralfoil_errors.extend((clean + flap_effect) / measured - 1)

    assert rms(datcom_errors) < 0.14
    assert onp.max(onp.abs(datcom_errors)) < 0.25
    # Too high for these NACA airfoils
    assert rms(neuralfoil_errors) < 0.2

    airliners = [
        analyze(**bae_146, deflection=33)["CL_max"] / (1.54 * 2.01) - 1,
        analyze(**airbus_a320, deflection=40)["CL_max"] / (1.54 * 1.80) - 1,
    ]
    assert onp.max(onp.abs(airliners)) < 0.2


def test_methods_for_the_maximum_lift_of_a_wing():
    """For a thick NACA airfoil, NeuralFoil gives more lift, and only the clean wing changes."""
    op_point = asb.OperatingPoint(velocity=40)
    wing = make_wing(30)
    neuralfoil = high_lift_wing(wing, op_point)
    datcom = high_lift_wing(wing, op_point, Cl_max_method="datcom")
    assert 1.05 < neuralfoil["CL_max_clean"] / datcom["CL_max_clean"] < 1.35
    assert neuralfoil["delta_CL_max"] == pytest.approx(datcom["delta_CL_max"])
    assert neuralfoil["CL_max"] == pytest.approx(
        neuralfoil["CL_max_clean"] + neuralfoil["delta_CL_max"]
    )


def test_wing_with_devices():
    op_point = asb.OperatingPoint(velocity=40)
    clean = high_lift_wing(make_wing(), op_point)
    flapped = high_lift_wing(make_wing(35), op_point, devices={"Flap": "slotted"})
    both = high_lift_wing(
        make_wing(35, slat_deflection=15),
        op_point,
        devices={"Flap": "slotted", "Slat": "slat"},
    )

    # The aileron has no effect
    for key in ["delta_CL_max", "delta_CL_0", "delta_CD", "delta_CM"]:
        assert clean[key] == pytest.approx(0, abs=1e-9)
    assert clean["CL_max"] == clean["CL_max_clean"] == flapped["CL_max_clean"]

    assert flapped["CL_max"] > clean["CL_max"] + 0.3
    assert flapped["delta_CL_0"] > 0.3
    assert flapped["delta_CD"] > 0
    assert flapped["delta_CM"] < 0
    assert both["CL_max"] > flapped["CL_max"] + 0.3
    assert both["delta_CL_0"] < flapped["delta_CL_0"]


def test_sweep_lowers_the_maximum_lift_of_flaps():
    """
    Datcom, Fig. 6.1.4.3-10: by the factor (1 - 0.08 cos^2) * cos^(3/4) of the sweep of the quarter chord, which is
    0.920 for a straight wing, and 0.844 at 30 degrees. For the same deflection parallel to the flow.
    """
    straight, swept = [
        high_lift_wing(
            make_wing(deflection, sweep=sweep, tip_chord=2.0),
            asb.OperatingPoint(velocity=40),
            devices={"Flap": "slotted"},
        )["delta_CL_max"]
        for sweep, deflection in [
            (0, 30),
            (30, np.degrees(np.arctan(np.tand(30) / np.cosd(30)))),
        ]
    ]
    assert swept / straight == pytest.approx(0.8439 / 0.92, rel=1e-3)


@pytest.mark.parametrize(
    "sweep, semispan, is_full_span, tolerance",
    [
        (0, 5, False, 0.05),
        (25, 5, False, 0.05),
        (45, 5, False, 0.15),
        (0, 1.5, False, 0.15),
        (25, 5, True, 0.12),
    ],
)
def test_lift_of_flaps_against_the_vortex_lattice_method(
    get_airfoil, sweep, semispan, is_full_span, tolerance
):
    """
    The lift that a flap adds to a wing, relative to what it adds to an airfoil, and where this lift acts.
    Without viscosity, the airfoil's lift is that of thin-airfoil theory.
    """
    op_point = asb.OperatingPoint(velocity=40)

    def make(deflection):
        wing = make_wing(deflection, sweep=sweep, semispan=semispan)
        if is_full_span:
            flap = wing.xsecs[1].control_surfaces[1]
            for xsec in wing.xsecs[:-1]:
                xsec.control_surfaces = [flap]
        return wing

    def run(deflection):
        return asb.VortexLatticeMethod(
            asb.Airplane(
                wings=[make(deflection)], xyz_ref=make(0).aerodynamic_center()
            ),
            op_point,
            spanwise_resolution=8,
        ).run()

    hinge = onp.arccos(1 - 2 * 0.25)
    inviscid = 2 * (hinge + onp.sin(hinge)) * onp.radians(5)
    airfoil = high_lift_airfoil(
        get_airfoil("naca4415"),
        "plain",
        deflection_deg=5,
        chord_fraction=0.25,
        Re=op_point.reynolds(1.65),  # At the middle of the flap
    )
    wing = high_lift_wing(make(5), op_point)

    delta_CL = run(5)["CL"] - run(0)["CL"]
    delta_Cm = run(5)["Cm"] - run(0)["Cm"]
    assert wing["delta_CL_0"] / airfoil["delta_Cl_0"] == pytest.approx(
        delta_CL / inviscid, rel=0.09
    )
    # Where the added lift acts, as a fraction of the mean chord
    assert wing["delta_CM"] / wing["delta_CL_0"] == pytest.approx(
        delta_Cm / delta_CL, abs=tolerance
    )


def check_gradient(function, values, steps, directions=None):
    """
    Compare automatic differentiation with finite differences: for each input, or along some directions,
    which are combinations of the steps.
    """
    opti = asb.Opti()
    parameters = [opti.parameter(value=value) for value in values]
    result = function(*parameters)
    assert opti.value(result) == pytest.approx(function(*values))
    gradient = opti.value(
        cas.densify(cas.jacobian(result, cas.vertcat(*parameters)))
    )

    for direction in onp.eye(len(steps)) if directions is None else directions:
        step = onp.array(steps) * direction
        higher, lower = onp.array(values) + step, onp.array(values) - step
        difference = (function(*higher) - function(*lower)) / 2
        assert gradient @ step == pytest.approx(
            difference, rel=1e-3, abs=1e-6 * float(onp.linalg.norm(step))
        )


@pytest.mark.parametrize(
    "device",
    ["plain", "split", "slotted", "double-slotted", "fowler", "leading-edge flap", "slat"],
)  # fmt: skip
def test_gradients_of_airfoils(get_airfoil, device):
    """With respect to the deflection, the sizes, the Reynolds number, and the airfoil's shape."""
    airfoil = get_airfoil("naca2412").to_kulfan_airfoil()

    def function(deflection, chord_fraction, chord_extension, Re, weight):
        weights = [weight, *airfoil.upper_weights[1:]]
        result = high_lift_airfoil(
            asb.KulfanAirfoil(
                name="Shape",
                lower_weights=airfoil.lower_weights,
                upper_weights=np.array(weights),
                leading_edge_weight=airfoil.leading_edge_weight,
                TE_thickness=airfoil.TE_thickness,
            ),
            device,
            deflection_deg=deflection,
            chord_fraction=chord_fraction,
            chord_extension=chord_extension,
            Re=Re,
        )
        return (
            result["delta_Cl_max"]
            + 2 * result["delta_Cl_0"]
            + (0 if device in ("leading-edge flap", "slat") else 3 * result["delta_Cd"])
            + result["delta_Cm"]
        )

    check_gradient(
        function,
        values=[18.0, 0.22, 0.1, 4e6, float(airfoil.upper_weights[0])],
        steps=[1e-3, 1e-5, 1e-3, 1e3, 1e-5],
    )


def test_gradients_of_a_wing():
    """With respect to the deflections, the wing's shape, and the airspeed."""

    def function(deflection, slat_deflection, tip_chord, velocity, sweep, semispan):
        result = high_lift_wing(
            make_wing(
                deflection,
                slat_deflection,
                tip_chord,
                sweep=sweep,
                dihedral=5,
                semispan=semispan,
            ),
            asb.OperatingPoint(velocity=velocity),
            devices={"Flap": "slotted", "Slat": "slat"},
            Cl_max_method="datcom",
        )
        return result["CL_max"] + result["delta_CL_0"] + result["delta_CM"]

    check_gradient(
        function,
        values=[32.0, 13.0, 1.1, 25.0, 12.0, 5.5],
        steps=[1e-2, 1e-2, 1e-4, 1e-2, 1e-2, 1e-3],
        directions=[[1, 1, 1, 1, 1, 1], [1, -1, 1, -1, 1, -1]],
    )


def test_optimize_a_flap():
    """Find the smallest flap deflection that gives a wing the lift it needs."""
    opti = asb.Opti()
    deflection = opti.variable(init_guess=10, lower=0, upper=60)
    result = high_lift_wing(
        make_wing(deflection),
        asb.OperatingPoint(velocity=40),
        devices={"Flap": "slotted"},
    )
    opti.subject_to(result["CL_max"] > 1.8)
    opti.minimize(result["delta_CD"])
    sol = opti.solve(verbose=False)
    assert 10 < sol(deflection) < 45
    assert sol(result["CL_max"]) == pytest.approx(1.8, abs=1e-4)


def test_errors(get_airfoil):
    op_point = asb.OperatingPoint(velocity=40)
    with pytest.raises(ValueError, match="Unknown high-lift device"):
        high_lift_airfoil(
            get_airfoil("naca2412"),
            "Fowler flap",  # ty: ignore[invalid-argument-type]  # Not a device, on purpose
            deflection_deg=30,
            chord_fraction=0.2,
        )
    with pytest.raises(ValueError, match="no control surfaces named"):
        high_lift_wing(make_wing(), op_point, devices={"flap": "slotted"})
    with pytest.raises(ValueError, match="does not fit"):
        high_lift_wing(make_wing(), op_point, devices={"Flap": "slat"})
    with pytest.raises(ValueError, match="between 0 and 1"):
        high_lift_airfoil(
            get_airfoil("naca2412"), "slotted", deflection_deg=30, chord_fraction=25
        )
    # A batch of operating points: each result in its shape, equal to single calls
    batch = high_lift_wing(make_wing(), asb.OperatingPoint(velocity=onp.array([[20.0], [30.0]])))
    assert onp.shape(batch["CL_max"]) == (2, 1)
    assert batch["CL_max"][1, 0] == pytest.approx(high_lift_wing(make_wing(), asb.OperatingPoint(velocity=30.0))["CL_max"])

    # A wing from tip to tip, one towards negative y, a vertical tail
    for symmetric, tips in [
        (False, [(-5, 0), (5, 0)]),
        (True, [(0, 0), (-5, 0)]),
        (False, [(0, 0), (0, 2)]),
        (True, [(0, 0), (0, 2)]),
        (True, [(0, 0), (1, 1.2)]),  # A steep V-tail
    ]:
        wing = asb.Wing(
            symmetric=symmetric,
            xsecs=[
                asb.WingXSec([0, y, z], 1, airfoil=get_airfoil("naca2412"))
                for y, z in tips
            ],
        )
        with pytest.raises(ValueError, match="from the root to the tip"):
            high_lift_wing(wing, op_point)

    # Rounding errors are fine
    wing = make_wing()
    expected = high_lift_wing(wing, op_point)["CL_max"]
    wing.xsecs[0].xyz_le = onp.array([0, -1e-17, 0])
    assert high_lift_wing(wing, op_point)["CL_max"] == pytest.approx(expected)

    with pytest.raises(ValueError, match="method for the maximum lift"):
        high_lift_wing(make_wing(), op_point, Cl_max_method="xfoil")  # ty: ignore[invalid-argument-type]  # Not a method, on purpose
