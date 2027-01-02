"""
`aerosandbox.library.aeroacoustics`: BPM's airfoil self-noise against RP-1218's own predictions and the UCI data, its
scaling laws, exact derivatives in all libraries, no kinks where BPM has breaks, the A-weighting of IEC 61672-1, and the
1/3-octave bands. RP-1218 gives no table for bluntness noise: `studies/AirfoilSelfNoise/smooth_forms.py` checks its
smooth forms against the published pieces.
"""

import importlib.util
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library import aeroacoustics as aa
from aerosandbox.numpy._dispatch import gradient_of, jacobian_of

### RP-1218, tables D2 and D3: the output of BPM's own code. Columns: frequency [Hz], then the SPL_1/3 [dB] of the
### pressure side, the suction side, separation, laminar vortex shedding (D2) or the tip vortex (D3), and the total.
### -100 is the code's floor.
TABLE_D2 = [  # Fig. 45(a): 30.48 cm chord, untripped, alpha* = 1.516 deg, 71.3 m/s, span 45.72 cm, at 1.22 m
    [100, 20.654, 28.704, -100, -17.142, 29.336],
    [125, 24.461, 31.965, -100, -13.285, 32.676],
    [160, 28.291, 35.244, -75.254, -9.018, 36.042],
    [200, 31.437, 37.937, -49.243, -5.161, 38.815],
    [250, 34.309, 40.4, -27.506, -1.304, 41.356],
    [315, 37.023, 42.736, -9.03, 2.69, 43.768],
    [400, 39.577, 44.949, 6.266, 6.82, 46.057],
    [500, 41.761, 46.859, 17.532, 10.677, 48.034],
    [630, 43.845, 48.706, 26.603, 14.671, 49.954],
    [800, 45.839, 50.503, 33.718, 18.801, 51.849],
    [1000, 47.581, 52.106, 38.756, 22.658, 53.568],
    [1250, 49.233, 53.664, 42.692, 26.515, 55.255],
    [1600, 50.987, 55.368, 46.294, 30.782, 57.106],
    [2000, 52.533, 56.907, 49.334, 37.725, 58.817],
    [2500, 54.074, 57.75, 51.298, 47.262, 60.167],
    [3150, 55.57, 57.5, 50.766, 48.959, 60.496],
    [4000, 56.044, 56.082, 47.711, 41.796, 59.455],
    [5000, 55.399, 54.541, 44.617, 32.428, 58.208],
    [6300, 53.84, 52.942, 40.974, 28.433, 56.553],
    [8000, 52.19, 51.253, 36.227, 24.304, 54.821],
    [10000, 50.638, 49.614, 30.419, 20.447, 53.192],
    [12500, 49.044, 47.89, 22.834, 16.59, 51.523],
    [16000, 47.202, 45.851, 11.842, 12.323, 49.591],
    [20000, 45.436, 43.863, -0.924, 8.466, 47.731],
    [25000, 43.549, 41.71, -16.833, 4.609, 45.737],
    [31500, 41.44, 39.279, -37.092, 0.614, 43.503],
    [40000, 39.065, 36.522, -62.593, -3.515, 40.987],
]
TABLE_D3 = [  # Fig. 91: 15.24 cm chord, tripped, alpha* = 5.4 deg, 71.3 m/s, span 30.5 cm, rounded tip at 7.7 deg
    [100, 19.913, 43.883, -19.803, -34.005, 43.9],
    [125, 23.788, 46.159, -0.396, -24.312, 46.184],
    [160, 27.673, 48.459, 16.851, -14.255, 48.498],
    [200, 30.853, 50.372, 29.124, -5.769, 50.452],
    [250, 33.746, 52.155, 38.723, 2.145, 52.407],
    [315, 36.47, 53.894, 46.334, 9.738, 54.662],
    [400, 39.024, 55.609, 52.245, 16.94, 57.32],
    [500, 41.202, 57.165, 56.46, 23.074, 59.897],
    [630, 43.274, 58.766, 59.996, 28.824, 62.489],
    [800, 45.252, 60.36, 63.297, 34.121, 65.13],
    [1000, 46.98, 60.94, 65.719, 38.475, 67.016],
    [1250, 48.62, 60.473, 65.697, 42.257, 66.917],
    [1600, 50.364, 58.874, 62.909, 45.774, 64.582],
    [2000, 51.911, 57.328, 59.818, 48.349, 62.363],
    [2500, 53.456, 55.775, 56.383, 50.351, 60.58],
    [3150, 54.709, 54.122, 51.975, 51.821, 59.364],
    [4000, 54.799, 52.336, 45.974, 52.694, 58.443],
    [5000, 53.761, 50.565, 38.55, 52.917, 57.439],
    [6300, 52.162, 48.597, 28.51, 52.544, 56.204],
    [8000, 50.507, 46.387, 15.081, 51.512, 54.736],
    [10000, 48.936, 44.132, -0.755, 49.955, 53.078],
    [12500, 47.311, 41.665, -20.241, 47.826, 51.11],
    [16000, 45.415, 38.655, -46.603, 44.802, 48.594],
    [20000, 43.583, 35.65, -75.275, 41.466, 46.075],
    [25000, 41.611, 32.347, -100, 37.557, 43.405],
    [31500, 39.39, 28.582, -100, 32.904, 40.555],
    [40000, 36.873, 24.291, -100, 27.449, 37.552],
]

NU = 1.4529e-5  # RP-1218's kinematic viscosity [m^2/s]


def thicknesses(delta_star_pressure, delta_star_suction, delta_pressure, delta_suction):
    """The keywords of `airfoil_self_noise()` for the boundary layers [m]."""
    return {
        "displacement_thickness_pressure": delta_star_pressure,
        "displacement_thickness_suction": delta_star_suction,
        "boundary_layer_thickness_pressure": delta_pressure,
        "boundary_layer_thickness_suction": delta_suction,
    }


def bpm_case(f, chord, velocity, alpha, span, tripped, **kwargs):
    bl = aa.naca0012_boundary_layer_thicknesses(
        velocity * chord / NU, alpha_deg=alpha, chord=chord, tripped=tripped
    )
    return aa.airfoil_self_noise(
        f, velocity, chord, span, alpha_deg=alpha, **bl, distance=1.22, tripped=tripped, **kwargs
    )


@pytest.mark.parametrize(
    "table, case, fourth",
    [
        (
            TABLE_D2,
            {"chord": 0.3048, "alpha": 1.516, "span": 0.4572, "tripped": False},
            "laminar_vortex_shedding",
        ),
        (
            TABLE_D3,
            {
                "chord": 0.1524,
                "alpha": 5.4,
                "span": 0.305,
                "tripped": True,
                "tip_alpha_deg": 7.7,
            },
            "tip_vortex",
        ),
    ],
    ids=["D2", "D3"],
)
def test_rp1218_predictions(table, case, fourth):
    """Each mechanism, band by band, within 0.2 dB of the output of BPM's code in RP-1218, where it is within 30 dB of
    the total."""
    table = onp.array(table)
    spl = bpm_case(table[:, 0], velocity=71.3, **case)
    for column, key in enumerate(
        ["pressure_side", "suction_side", "separation", fourth, "total"], start=1
    ):
        audible = table[:, column] > table[:, -1] - 30
        assert spl[key][audible] == pytest.approx(table[audible, column], abs=0.2), key


def test_uci_data():
    """BPM's measured spectra of its tripped models (UCI's "Airfoil Self-Noise"): errors as BPM's own model has them."""
    path = (
        Path(aa.__file__).parent / "datasets/airfoil_self_noise/airfoil_self_noise.dat"
    )
    f, alpha, chord, velocity, delta_star_suction, scaled_spl = onp.loadtxt(
        path, encoding="utf-8"
    ).T
    bl = aa.naca0012_boundary_layer_thicknesses(
        Re=velocity * chord / NU, alpha_deg=alpha, chord=chord, tripped=True  # `Re`, as everywhere
    )
    assert bl["displacement_thickness_suction"] == pytest.approx(
        delta_star_suction, rel=0.0025
    )
    mach = velocity / 340.46
    measured = scaled_spl + 10 * onp.log10(
        delta_star_suction * mach**5 * 0.4572 / 1.22**2
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Some are stalled
        error = (
            aa.airfoil_self_noise(
                f, velocity, chord, 0.4572, alpha_deg=alpha, **bl, distance=1.22
            )["total"]
            - measured
        )
    assert onp.mean(error) == pytest.approx(-1.6, abs=0.1)
    assert onp.sqrt(onp.mean(error**2)) == pytest.approx(5.1, abs=0.1)
    largest = chord == 0.3048
    assert onp.sqrt(onp.mean(error[largest] ** 2)) == pytest.approx(1.55, abs=0.05)


def test_scaling():
    """50 log10(U) at fixed Strouhal numbers and boundary layers (Re_c above 8e5, no angle), 10 log10 of the span, as of the
    number of blades, and -20 log10 of the distance."""
    f = (
        10 ** onp.linspace(1, 6, 501)
    )  # Dense, so that the sum is the integral over log f: shifts of the peak don't matter

    def overall(velocity=50.0, span=0.5, distance=2.0):
        spl = aa.airfoil_self_noise(
            f,
            velocity,
            1.0,
            span,
            alpha_deg=0.0,
            **thicknesses(2e-3, 2e-3, 1e-2, 1e-2),
            distance=distance,
        )
        return 10 * onp.log10(onp.sum(10 ** (spl["total"] / 10)))

    reference = overall()
    assert overall(velocity=100.0) - reference == pytest.approx(
        50 * onp.log10(2), abs=1e-5
    )
    assert overall(span=1.0) - reference == pytest.approx(10 * onp.log10(2), abs=1e-12)
    assert overall(distance=4.0) - reference == pytest.approx(
        -20 * onp.log10(2), abs=1e-12
    )


ANGLES = {  # At Mach 0.147: the sides swap at 0 deg, separation noise begins at 0.80 deg, and stall is at 8.09 deg
    "negative": -3.0,
    "sign blend": 0.2,
    "separation blend": 1.3,
    "attached": 6.0,
    "stall blend": 8.0,
    "stalled": 12.0,
}


@pytest.mark.parametrize(
    "library, angle",
    [(library, angle) for library in ("numbers", "opti") for angle in ANGLES]
    + [("torch", "stall blend"), ("jax", "stall blend")],
)
def test_exact_derivatives(library, angle, request):
    """The overall level of all mechanisms, against central differences, also within the blends of regimes."""
    f = aa.third_octave_band_centers(200, 20000)

    def overall(x):
        spl = aa.airfoil_self_noise(
            f,
            x[0],
            x[1],
            0.3,
            alpha_deg=x[2],
            **thicknesses(x[3], x[4], x[5], x[6]),
            distance=1.5,
            theta_deg=x[7],
            phi_deg=80.0,
            tripped=False,
            tip_alpha_deg=x[8],
            trailing_edge_thickness=x[9],
            trailing_edge_angle_deg=x[10],
        )
        return 10 * np.log10(np.sum(10 ** (spl["total"] / 10)))

    x0 = onp.array(
        [
            50.0,
            0.12,
            ANGLES[angle],
            1.2e-3,
            2.5e-3,
            6e-3,
            9e-3,
            110.0,
            5.0,
            1.5e-3,
            10.0,
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Near stall
        step = 1e-6 * x0
        expected = [
            (overall(x0 + s) - overall(x0 - s)) / (2 * s[i])
            for i, s in enumerate(onp.diag(step))
        ]
        x = x0
        if library == "torch":
            x = pytest.importorskip("torch").tensor(x0)
        elif library == "jax":
            jax = pytest.importorskip("jax")
            request.getfixturevalue("jax_with_double_precision")
            x = jax.numpy.asarray(x0)
        if library == "opti":
            opti = asb.Opti()
            variable = opti.variable(init_guess=x0)
            opti.subject_to(variable == x0)
            gradient = opti.solve(verbose=False)(gradient_of(overall, variable))
        else:
            gradient = gradient_of(overall, x)
    assert onp.asarray(np.get_value(gradient)) == pytest.approx(
        expected,
        rel=1e-5,
        abs=1e-5,  # Central differences have errors of about 1e-6 here
    )


def test_smooth_forms_within_their_budgets():
    """Each smooth form against BPM's published piecewise function, by the study that chose its width."""
    study = Path(__file__).parents[4] / "studies/AirfoilSelfNoise/smooth_forms.py"
    if not study.exists():
        pytest.skip("The studies are not in this copy of AeroSandbox.")
    spec = importlib.util.spec_from_file_location("smooth_forms", study)
    assert spec is not None and spec.loader is not None
    smooth_forms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smooth_forms)
    for name, (budget, _) in smooth_forms.cases.items():
        assert smooth_forms.largest_error(name) <= budget * 1.001, name


log10 = onp.log10


def g5_breaks(ratio):
    """The shape G5 of bluntness noise, of eta, at h / delta*_avg = ratio, and its breaks: eta0 (eq. 80), 0, 0.03616."""
    m, mu = aa._m(log10(ratio)), aa._mu(log10(ratio))
    eta0 = -m * mu**2 / (6.25 + (m * mu) ** 2) ** 0.5
    return (lambda eta: aa._G5_shape(eta, m, mu)), [eta0, 0.0, 0.03616]


BREAKS: dict[
    str, tuple[Callable, list]
] = {  # Each smooth form, of the variable it is joined in, and where BPM's published function has its breaks
    "A_min": (aa._A_min, [-0.244, -0.204, 0.204, 0.244]),
    "A_max": (aa._A_max, [-0.321, -0.13, 0.13, 0.321]),
    "B_min": (aa._B_min, [-0.145, -0.13, 0.13, 0.145]),
    "B_max": (aa._B_max, [-0.187, -0.1, 0.1, 0.187]),
    "a0": (lambda x: aa._a0(10**x), [log10(9.52e4), log10(8.57e5)]),
    "b0": (lambda x: aa._b0(10**x), [log10(9.52e4), log10(8.57e5)]),
    "K1": (lambda x: aa._K1(10**x), [log10(2.47e5), log10(8.0e5)]),
    "delta_K1": (lambda x: aa._delta_K1(12.5, 10**x), [log10(5000)]),
    "St2": (aa._log10_St2_over_St1, [1.33, 12.5]),
    "alpha0": (aa._alpha0_deg, [(12.5 - 4.651) / 23.43]),
    "St1_prime": (lambda x: aa._log10_St1_prime(10**x), [log10(1.3e5), log10(4.0e5)]),
    "Rc0": (aa._log10_Rc0, [3.0]),
    "G1": (aa._G1, [log10(0.5974), log10(0.8545), log10(1.17), log10(1.674)]),
    "G2": (aa._G2, [log10(0.3237), log10(0.5689), log10(1.7579), log10(3.0889)]),
    "St3_peak": (lambda x: aa._log10_St3_peak(x, 14.0), [log10(0.2)]),
    "G4": (lambda x: aa._G4(x, 14.0), [log10(5.0)]),
    "mu": (aa._mu, [log10(0.25), log10(0.62), log10(1.15)]),
    "m": (aa._m, [log10(b) for b in (0.02, 0.5, 0.62, 1.15, 1.2)]),
    **{f"G5 at h/delta* = {ratio}": g5_breaks(ratio) for ratio in (0.4, 1.17)},
    "delta_star_0": (
        lambda x: log10(
            aa.naca0012_boundary_layer_thicknesses(10**x, alpha_deg=0.0, chord=1.0, tripped=True)[
                "displacement_thickness_pressure"
            ]
        ),
        [log10(3e5)],
    ),
    **{
        f"delta{star}_suction_{'tripped' if tripped else 'untripped'}": (
            lambda alpha, tripped=tripped, key=key: log10(
                aa.naca0012_boundary_layer_thicknesses(
                    1e6, alpha_deg=alpha, chord=1.0, tripped=tripped
                )[key]
            ),
            [5.0 if tripped else 7.5, 12.5],
        )
        for tripped in (True, False)
        for star, key in (
            ("_star", "displacement_thickness_suction"),
            ("", "boundary_layer_thickness_suction"),
        )
    },
}


def total_level_of_alpha(alpha, mach=0.2):
    """The overall level of a tripped section with a tip, as a function of the angle of attack (also the tip's)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spl = aa.airfoil_self_noise(
            aa.third_octave_band_centers(100, 20000),
            mach * 340.46,
            0.2,
            0.5,
            alpha_deg=alpha,
            **thicknesses(1e-3, 3e-3, 5e-3, 8e-3),
            distance=2.0,
            tip_alpha_deg=alpha,
        )["total"]
    return 10 * onp.log10(onp.sum(10 ** (spl / 10)))


gamma0, gamma = 23.43 * 0.2 + 4.651, 27.094 * 0.2 + 3.31
BREAKS["regimes"] = (
    total_level_of_alpha,
    [
        -0.5,
        0.0,
        0.5,
        gamma0 - 0.5,
        gamma0 + 0.5,
        gamma0 - gamma,
        gamma0 - gamma + 1,
        gamma0 + gamma - 1,
        gamma0 + gamma,
    ],
)


@pytest.mark.parametrize("name", BREAKS)
def test_no_kinks(name):
    """At each break of BPM's piecewise functions, and of its regimes, the slopes on both sides agree (no kink)."""
    function, breaks = BREAKS[name]
    for b in breaks:
        h = 1e-7 * max(1, abs(b))
        left = (function(b) - function(b - h)) / h
        right = (function(b + h) - function(b)) / h
        assert right == pytest.approx(left, rel=1e-3, abs=1e-3), b


@pytest.mark.parametrize("name", [name for name in BREAKS if name != "regimes"])
def test_curvature_near_joins(name):
    """Near each join, the second derivative is at most max|slope| / width, as for a logistic switch between two lines
    (a quarter of the change of slope over the width): no feature sharper than the join, such as a floor."""
    function, breaks = BREAKS[name]
    width = aa._WIDTHS[name.split(" ")[0]]
    for b in breaks:
        x = b + onp.linspace(-8 * width, 8 * width, 1601)
        h = width / 100
        before, here, after = function(x - h), function(x), function(x + h)
        slope = onp.abs(after - before).max() / (2 * h)
        assert onp.abs(after - 2 * here + before).max() / h**2 <= slope / width, b


def test_negative_angles():
    """BPM's symmetry: at -alpha, the result at alpha with the sides exchanged, beyond the blend over +-0.5 deg; the tip's
    noise is even in its angle. And the mean-square pressures give the levels and add up to the total."""
    f = aa.third_octave_band_centers(100, 20000)
    sides = [1.2e-3, 2.5e-3, 6e-3, 9e-3]
    for alpha in (0.5, 4.0, 9.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Near stall
            positive = aa.airfoil_self_noise(
                f,
                50.0,
                0.12,
                0.3,
                alpha_deg=alpha,
                **thicknesses(*sides),
                tip_alpha_deg=alpha,
                distance=1.22,
                tripped=False,
            )
            negative = aa.airfoil_self_noise(
                f,
                50.0,
                0.12,
                0.3,
                alpha_deg=-alpha,
                **thicknesses(*[sides[i] for i in (1, 0, 3, 2)]),
                tip_alpha_deg=-alpha,
                distance=1.22,
                tripped=False,
            )
        for key in positive["mean_square_pressure"]:
            assert negative["mean_square_pressure"][key] == pytest.approx(
                positive["mean_square_pressure"][key], rel=1e-12, abs=0
            ), (alpha, key)
    squares = positive["mean_square_pressure"]
    assert 10 * onp.log10(squares["separation"] / 20e-6**2) == pytest.approx(
        positive["separation"], rel=1e-14
    )
    assert sum(v for k, v in squares.items() if k != "total") == pytest.approx(
        squares["total"], rel=1e-14
    )


def test_across_zero_angle():
    """Within +-0.5 deg, where the sides swap roles: tripped, with unequal sides, BPM's total, nearly continuous there,
    stays within 0.15 dB of its values at +-0.5 deg in each band; on BPM's NACA 0012, the result is even in the angle,
    with exact slopes (dual numbers) and second derivatives that agree on both sides of 0 and of +-0.5 deg."""
    f = aa.third_octave_band_centers(100, 20000)
    total = aa.airfoil_self_noise(
        f[:, None],
        50.0,
        0.12,
        0.3,
        alpha_deg=onp.linspace(-0.5, 0.5, 41),
        **thicknesses(1e-3, 3e-3, 5e-3, 8e-3),
        distance=1.22,
    )["total"]
    ends = total[:, [0, -1]]
    assert onp.all(total > ends.min(axis=1, keepdims=True) - 0.15)
    assert onp.all(total < ends.max(axis=1, keepdims=True) + 0.15)

    def overall(alpha):
        return np.sum(
            bpm_case(f, 0.1016, 71.3, alpha, 0.45, False, tip_alpha_deg=alpha)[
                "mean_square_pressure"
            ]["total"]
        )

    for alpha in (0.2, 0.45):
        assert overall(-alpha) == pytest.approx(overall(alpha), rel=1e-12)

    def slope(alpha):
        return float(jacobian_of(overall, onp.float64(alpha)))

    h = 1e-4
    for b in (-0.5, 0.0, 0.5):
        here = slope(b)
        assert here == pytest.approx(
            (overall(b + 1e-6) - overall(b - 1e-6)) / 2e-6, rel=1e-6, abs=1e-9
        )
        assert (slope(b + h) - here) / h == pytest.approx(
            (here - slope(b - h)) / h, rel=2e-3
        ), b
    assert slope(0.0) == pytest.approx(0, abs=1e-12)


def test_a_weighting():
    """IEC 61672-1's table, at the exact base-10 frequencies the standard computes it at, and 0 dB at 1 kHz."""
    table = {  # Band number n, f = 1000 * 10 ** (n / 10) Hz: A-weighting [dB]
        -20: -70.4,
        -18: -56.7,
        -16: -44.7,
        -14: -34.6,
        -12: -26.2,
        -10: -19.1,
        -8: -13.4,
        -6: -8.6,
        -4: -4.8,
        -2: -1.9,
        0: 0.0,
        1: 0.6,
        2: 1.0,
        3: 1.2,
        4: 1.3,
        5: 1.2,
        6: 1.0,
        7: 0.5,
        8: -0.1,
        9: -1.1,
        10: -2.5,
        11: -4.3,
        12: -6.6,
        13: -9.3,
    }
    f = 1000 * 10 ** (onp.array(list(table)) / 10)
    assert aa.a_weighting_dB(f) == pytest.approx(list(table.values()), abs=0.05)
    assert aa.a_weighting_dB(1000.0) == 0


def test_third_octave_bands():
    """The band filters: unity at the centre, an effective bandwidth (the integral of the weight over the frequency) of
    exactly the band's, and what all bands measure of a tone that sweeps across them."""
    centers = aa.third_octave_band_centers(20, 20000)
    assert len(centers) == 31
    assert centers[[0, 17, 30]] == pytest.approx([19.9526, 1000, 19952.6], rel=1e-5)
    assert aa.third_octave_band_weights(1000.0, [1000.0]) == pytest.approx([1.0])
    f = onp.exp(onp.linspace(onp.log(1000) - 4, onp.log(1000) + 4, 400001))
    weights = aa.third_octave_band_weights(f, [1000.0])[:, 0]
    assert onp.trapezoid(weights, f) == pytest.approx(
        1000 * (10**0.05 - 10**-0.05), rel=1e-8
    )
    tone = 10 ** onp.linspace(2, 3, 1001)
    measured = onp.sum(aa.third_octave_band_weights(tone, centers), axis=-1)
    assert onp.mean(measured) == pytest.approx(1, abs=1e-3)
    level = 10 * onp.log10(measured)
    assert -0.64 < level.min() and level.max() < 0.2

    # In an `Opti`, as many tones as bands: a column of the tones and a vector of the bands of the same length would be an
    # ambiguous pair, which arrays of an optimization refuse
    tones, centers = onp.array([700.0, 1000.0, 1300.0]), aa.third_octave_band_centers(800, 1250)
    opti = asb.Opti()
    weights = aa.third_octave_band_weights(opti.parameter(tones), centers)
    assert onp.shape(weights) == (3, 3)
    assert opti.value(weights) == pytest.approx(
        aa.third_octave_band_weights(tones, centers), rel=1e-12
    )
