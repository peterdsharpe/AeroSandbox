"""
Airfoil self-noise, A-weighting and 1/3-octave bands.

Broadband airfoil self-noise is the semi-empirical model of Brooks, Pope and Marcolini [1] (BPM), in smooth forms that
give exact derivatives with NumPy, PyTorch, JAX and the unknowns of an `Opti`:

* Each of BPM's piecewise functions keeps its published pieces, joined by logistic switches. Each function has one
  transition width: the largest for which the smooth form stays within 0.1 dB of the published function, or within 0.001
  in the base-10 logarithm of a length, Strouhal or Reynolds number (0.1 dB at 100 dB per decade, the steepest slope of
  BPM's spectral shapes). Square roots and denominators are kept positive off their pieces by soft floors whose
  softness is tied to the same width. `studies/AirfoilSelfNoise/smooth_forms.py` finds the widths and prints the
  largest errors.
* BPM's regime switches are blends over 1 degree of the angle of attack, by a step that is C-infinity and exactly 0
  and 1 outside the degree, centred on BPM's switch: the swap of the sides' roles at 0 (BPM's symmetry), where BPM
  is evaluated once with the parameters of the two roles blended (see `airfoil_self_noise()`), and the stall at
  alpha*_0, in mean-square pressure. The ellipse of the separation-noise level ends with vertical tangents at
  gamma_0 -+ gamma, where BPM cuts it off; there the degree lies inside the ellipse, so that the step, flat to all
  orders, takes the tangents away.
* The listing's cap of the bluntness shape G5 (at its shape for h / delta*_avg = 0.25) is a soft minimum that is exact
  where the two are equal, as at the peak, and within 0.1 dB elsewhere.

Against BPM's piecewise model, whole spectra are within 0.27 dB on the 1,503 bands of the UCI data (outside the blends
of regimes, which change 11 of its 106 spectra by up to 18 dB), and within 0.2 dB of the tables of RP-1218's own code
(tables D2 and D3) where a mechanism is within 30 dB of the total (0.1 dB but for the tip, 0.19 dB at 100 Hz, which has
no smooth pieces: a 0.3% Strouhal offset against the listing, cause not found). Bluntness noise is within 0.23 dB of
the pieces within 30 dB of its peak, and its peaks are exact. Everything is C-infinity in all inputs where they are
physical (positive lengths and speeds).

References
----------
.. [1] T. F. Brooks, D. S. Pope and M. A. Marcolini, "Airfoil Self-Noise and Prediction", NASA Reference Publication
       1218, 1989. https://ntrs.nasa.gov/citations/19890016302
.. [2] IEC 61672-1:2013, "Electroacoustics - Sound level meters - Part 1: Specifications", Annex E.
.. [3] ANSI S1.11-2004, "Specification for Octave-Band and Fractional-Octave-Band Analog and Digital Filters", Annex B.
"""

import warnings
from aerosandbox._callers import _user_stacklevel
from typing import Any

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy.typing import ArrayLike, Vectorizable

### Transition widths of the smooth forms (see the module's docstring), in the units of the variable each function is
### joined in. Found by `studies/AirfoilSelfNoise/smooth_forms.py`, which also gives their largest errors.
_WIDTHS = {
    "A_min": 0.0239,  # in log10(St / St_peak)
    "A_max": 0.0341,
    "B_min": 0.00476,
    "B_max": 0.0156,
    "a0": 0.0231,  # in log10(Re_c)
    "b0": 0.0231,
    "K1": 0.0372,  # in log10(Re_c)
    "delta_K1": 0.0197,  # in log10(Re_delta*), for alpha* = 12.5 deg
    "St2": 0.0284,  # in degrees
    "St1_prime": 0.00813,  # in log10(Re_c)
    "Rc0": 0.0376,  # in degrees
    "G1": 0.0025,  # in log10(St' / St'_peak)
    "G2": 0.0262,  # in log10(Re_c / Re_c0)
    "alpha0": 0.00153,  # in Mach number
    "St3_peak": 0.0115,  # in log10(h / delta*_avg)
    "G4": 0.019,
    "mu": 0.0132,
    "m": 0.000625,
    "G5": 0.000353,  # in log10(St''' / St'''_peak)
    "delta_star_0": 0.0126,  # in log10(Re_c)
    "delta_star_suction_tripped": 0.0136,  # in degrees
    "delta_suction_tripped": 0.0287,
    "delta_suction_untripped": 0.0163,
    "delta_star_suction_untripped": 0.0127,
}

_REGIME_BLEND_DEG = 1.0  # Width of the blends of regimes [deg]


def _joined(x, pieces, breaks, width):
    """
    The pieces of a piecewise function of `x`, joined smoothly at `breaks` (ascending) by logistic switches of `width`.

    Each piece must be finite for all `x`: off its interval, its weight is small but not zero.
    """
    switches = [0.5 + 0.5 * np.tanh((x - b) / (2 * width)) for b in breaks]
    weights = [1 - switches[0]]
    weights += [switches[i] - switches[i + 1] for i in range(len(switches) - 1)]
    weights += [switches[-1]]
    return sum(weight * piece for weight, piece in zip(weights, pieces))


def _positive(x, slope, width):
    """
    `x` on a piece that `_joined()` joins over `width`, kept positive off it, as roots and logarithms there need: a
    soft maximum of `x` and its own softness, `scale * log(exp(x / scale) + e)`, whose softness `scale` is how much `x`
    changes over `width` where it reaches zero (`slope` is |dx/d(variable)| there), so that it is as smooth as the join.
    It tends to `x` where `x` is many times `scale`, and to `scale` where `x` is negative. The smooth forms' widths
    include its error.
    """
    scale = slope * width
    return scale * np.logaddexp(x / scale, 1.0)


def _sqrt_of_positive(x, slope, width):
    """`sqrt(_positive(x, slope, width))`."""
    return _positive(x, slope, width) ** 0.5


def _smoothstep(t):
    """
    0 for t <= 0, 1 for t >= 1, and g(t) / (g(t) + g(1 - t)) with g(t) = exp(-1/t) between: C-infinity, since all
    derivatives of g are 0 at t = 0.
    """

    def g(t):
        positive = t > 0
        return np.where(positive, np.exp(-1 / np.where(positive, t, 1)), 0)

    return g(t) / (g(t) + g(1 - t))


### Spectral shapes and amplitudes of turbulent-boundary-layer trailing-edge noise, RP-1218 eqs. 35 to 50


def _A_min(a):
    """RP-1218 eq. 35, of the signed a = log10(St / St_peak) (BPM's shape is even in a)."""

    def cubic(a):
        return -142.795 * a**3 + 103.656 * a**2 - 57.757 * a + 6.006

    def line(a):
        return -32.665 * a + 3.981

    peak = (
        _sqrt_of_positive(
            67.552 - 886.788 * a**2, 2 * (67.552 * 886.788) ** 0.5, _WIDTHS["A_min"]
        )
        - 8.219
    )
    return _joined(
        a,
        [cubic(-a), line(-a), peak, line(a), cubic(a)],
        [-0.244, -0.204, 0.204, 0.244],
        _WIDTHS["A_min"],
    )


def _A_max(a):
    """RP-1218 eq. 36."""

    def cubic(a):
        return -4.669 * a**3 + 3.491 * a**2 - 16.699 * a + 1.149

    def line(a):
        return -15.901 * a + 1.098

    peak = (
        _sqrt_of_positive(
            67.552 - 886.788 * a**2, 2 * (67.552 * 886.788) ** 0.5, _WIDTHS["A_max"]
        )
        - 8.219
    )
    return _joined(
        a,
        [cubic(-a), line(-a), peak, line(a), cubic(a)],
        [-0.321, -0.13, 0.13, 0.321],
        _WIDTHS["A_max"],
    )


def _B_min(b):
    """RP-1218 eq. 41."""

    def cubic(b):
        return -817.810 * b**3 + 355.210 * b**2 - 135.024 * b + 10.619

    def line(b):
        return -83.607 * b + 8.138

    peak = (
        _sqrt_of_positive(
            16.888 - 886.788 * b**2, 2 * (16.888 * 886.788) ** 0.5, _WIDTHS["B_min"]
        )
        - 4.109
    )
    return _joined(
        b,
        [cubic(-b), line(-b), peak, line(b), cubic(b)],
        [-0.145, -0.13, 0.13, 0.145],
        _WIDTHS["B_min"],
    )


def _B_max(b):
    """RP-1218 eq. 42."""

    def cubic(b):
        return -80.541 * b**3 + 44.174 * b**2 - 39.381 * b + 2.344

    def line(b):
        return -31.330 * b + 1.854

    peak = (
        _sqrt_of_positive(
            16.888 - 886.788 * b**2, 2 * (16.888 * 886.788) ** 0.5, _WIDTHS["B_max"]
        )
        - 4.109
    )
    return _joined(
        b,
        [cubic(-b), line(-b), peak, line(b), cubic(b)],
        [-0.187, -0.10, 0.10, 0.187],
        _WIDTHS["B_max"],
    )


def _a0(reynolds_number):
    """RP-1218 eq. 38: where the shape A is -20 dB."""
    return _joined(
        np.log10(reynolds_number),
        [0.57, -9.57e-13 * (reynolds_number - 8.57e5) ** 2 + 1.13, 1.13],
        [np.log10(9.52e4), np.log10(8.57e5)],
        _WIDTHS["a0"],
    )


def _b0(reynolds_number):
    """RP-1218 eq. 44: where the shape B is -20 dB."""
    return _joined(
        np.log10(reynolds_number),
        [0.30, -4.48e-13 * (reynolds_number - 8.57e5) ** 2 + 0.56, 0.56],
        [np.log10(9.52e4), np.log10(8.57e5)],
        _WIDTHS["b0"],
    )


def _A(a, reynolds_number):
    """RP-1218 eqs. 39 and 40: the shape A, interpolated between A_min and A_max at the chord Reynolds number."""
    a0 = _a0(reynolds_number)
    A_min_a0 = _A_min(a0)
    ratio = (-20 - A_min_a0) / (_A_max(a0) - A_min_a0)
    A_min = _A_min(a)
    return A_min + ratio * (_A_max(a) - A_min)


def _B(b, reynolds_number):
    """RP-1218 eqs. 45 and 46."""
    b0 = _b0(reynolds_number)
    B_min_b0 = _B_min(b0)
    ratio = (-20 - B_min_b0) / (_B_max(b0) - B_min_b0)
    B_min = _B_min(b)
    return B_min + ratio * (_B_max(b) - B_min)


def _K1(reynolds_number):
    """RP-1218 eq. 47 [dB]."""
    x = np.log10(reynolds_number)
    return _joined(
        x,
        [-4.31 * x + 156.3, -9.0 * x + 181.6, 128.5],
        [np.log10(2.47e5), np.log10(8.0e5)],
        _WIDTHS["K1"],
    )


def _delta_K1(alpha_deg, reynolds_number_displacement_pressure):
    """RP-1218 eq. 48 [dB]."""
    x = np.log10(reynolds_number_displacement_pressure)
    return alpha_deg * _joined(
        x, [1.43 * x - 5.29, 0], [np.log10(5000)], _WIDTHS["delta_K1"]
    )


def _log10_St2_over_St1(alpha_deg):
    """RP-1218 eq. 34."""
    return _joined(
        alpha_deg,
        [0, 0.0054 * (alpha_deg - 1.33) ** 2, np.log10(4.72)],
        [1.33, 12.5],
        _WIDTHS["St2"],
    )


def _alpha0_deg(mach):
    """The stall angle alpha*_0 of RP-1218 section 5.1.2: gamma_0 of eq. 50 or 12.5 degrees, whichever is less."""
    return _joined(
        mach,
        [23.43 * mach + 4.651, 12.5],
        [(12.5 - 4.651) / 23.43],
        _WIDTHS["alpha0"],
    )


### Laminar-boundary-layer vortex-shedding noise, RP-1218 eqs. 53 to 60


def _log10_St1_prime(reynolds_number):
    """RP-1218 eq. 55."""
    x = np.log10(reynolds_number)
    return _joined(
        x,
        [np.log10(0.18), np.log10(0.001756) + 0.3931 * x, np.log10(0.28)],
        [np.log10(1.3e5), np.log10(4.0e5)],
        _WIDTHS["St1_prime"],
    )


def _log10_Rc0(alpha_deg):
    """RP-1218 eq. 59."""
    return _joined(
        alpha_deg,
        [0.215 * alpha_deg + 4.978, 0.120 * alpha_deg + 5.263],
        [3.0],
        _WIDTHS["Rc0"],
    )


def _G1(x):
    """RP-1218 eq. 57, of x = log10(St' / St'_peak)."""
    peak = -5.076 + _sqrt_of_positive(
        2.484 - 506.25 * x**2, 2 * (2.484 * 506.25) ** 0.5, _WIDTHS["G1"]
    )
    return _joined(
        x,
        [
            39.8 * x - 11.12,
            98.409 * x + 2.0,
            peak,
            -98.409 * x + 2.0,
            -39.8 * x - 11.12,
        ],
        [np.log10(0.5974), np.log10(0.8545), np.log10(1.17), np.log10(1.674)],
        _WIDTHS["G1"],
    )


def _G2(x):
    """RP-1218 eq. 58, of x = log10(Re_c / Re_c0)."""
    return _joined(
        x,
        [
            77.852 * x + 15.328,
            65.188 * x + 9.125,
            -114.052 * x**2,
            -65.188 * x + 9.125,
            -77.852 * x + 15.328,
        ],
        [np.log10(0.3237), np.log10(0.5689), np.log10(1.7579), np.log10(3.0889)],
        _WIDTHS["G2"],
    )


### Trailing-edge bluntness vortex-shedding noise, RP-1218 eqs. 70 to 82, of x = log10(h / delta*_avg) and the
### trailing-edge angle psi [deg]


def _log10_St3_peak(x, psi_deg):
    """RP-1218 eq. 72: the peak of St''' = f h / U."""
    ratio = 10**x
    # At least 1 on its piece, ratio >= 0.2; zero at ratio = 0.0468, with a slope of 16.16 per decade
    denominator = _positive(
        1 + 0.235 / ratio - 0.0132 / ratio**2, 16.16, _WIDTHS["St3_peak"]
    )
    return _joined(
        x,
        [
            np.log10(0.1 * ratio + 0.095 - 0.00243 * psi_deg),
            np.log10((0.212 - 0.0045 * psi_deg) / denominator),
        ],
        [np.log10(0.2)],
        _WIDTHS["St3_peak"],
    )


def _G4(x, psi_deg):
    """RP-1218 eq. 74 [dB]."""
    return (
        _joined(x, [17.5 * x + 157.5, 169.7], [np.log10(5.0)], _WIDTHS["G4"])
        - 1.114 * psi_deg
    )


def _mu(x):
    """RP-1218 eq. 78."""
    ratio = 10**x
    return _joined(
        x,
        # 0.1211 as in RP-1218's listing: the text's 0.1221 is a typo, since 0.1211 makes eq. 78 continuous at 0.25
        [0.1211, -0.2175 * ratio + 0.1755, -0.0308 * ratio + 0.0596, 0.0242],
        [np.log10(0.25), np.log10(0.62), np.log10(1.15)],
        _WIDTHS["mu"],
    )


def _m(x):
    """RP-1218 eq. 79 [dB per decade of the Strouhal number]."""
    ratio = 10**x
    return _joined(
        x,
        [
            0,
            68.724 * ratio - 1.35,
            308.475 * ratio - 121.23,
            224.811 * ratio - 69.35,
            1583.28 * ratio - 1631.59,
            268.344,
        ],
        [np.log10(b) for b in (0.02, 0.5, 0.62, 1.15, 1.2)],
        _WIDTHS["m"],
    )


def _G5_shape(eta, m, mu):
    """RP-1218 eqs. 76, 80 and 81 [dB], of eta = log10(St''' / St'''_peak)."""
    m_mu_squared = (m * mu) ** 2
    eta0 = (
        -m * mu**2 / (6.25 + m_mu_squared) ** 0.5
    )  # Where the line is tangent to the ellipse
    k = 2.5 * (6.25 / (6.25 + m_mu_squared)) ** 0.5 - 2.5 - m * eta0
    ellipse = 2.5 * _sqrt_of_positive(1 - (eta / mu) ** 2, 2 / mu, _WIDTHS["G5"]) - 2.5
    # This ellipse ends with a vertical tangent where the line begins
    right = (
        _sqrt_of_positive(
            1.5625 - 1194.99 * eta**2, 2 * (1.5625 * 1194.99) ** 0.5, _WIDTHS["G5"]
        )
        - 1.25
    )
    return _joined(
        eta,
        [m * eta + k, ellipse, right, -155.543 * eta + 4.375],
        [eta0, 0, 0.03616],
        _WIDTHS["G5"],
    )


def _G5(eta, x, psi_deg):
    """RP-1218 eqs. 75 and 82 [dB]: between the shapes for psi = 0 and 14 degrees, capped as in RP-1218's listing."""
    ratio = 10**x
    x_psi0 = np.log10(6.724 * ratio**2 - 4.019 * ratio + 1.107)
    G5_psi0 = _G5_shape(eta, _m(x_psi0), _mu(x_psi0))
    G5_psi14 = _G5_shape(eta, _m(x), _mu(x))
    G5 = G5_psi0 + 0.0714 * psi_deg * (G5_psi14 - G5_psi0)
    # RP-1218's listing (which made its figs. 98 and 99) caps G5 at the shape for psi = 14 deg and h / delta*_avg = 0.25,
    # by min(G5, G5_cap) = (G5 + G5_cap) / 2 - |G5 - G5_cap| / 2, here with |d| softened to d tanh(d / 0.718 dB): exact
    # where the two are equal, as at the peak (both 0 dB), and where they are far apart, and at most 0.1 dB above the
    # minimum between (0.139 times the softness). Capping h / delta*_avg at 0.25 instead gives the listing's result
    # only for psi = 14 deg, and is up to 7 dB off between 0 and 14 deg.
    x_cap = np.log10(0.25)
    G5_cap = _G5_shape(eta, _m(x_cap), _mu(x_cap))
    difference = G5 - G5_cap
    return (G5 + G5_cap) / 2 - difference * np.tanh(difference / 0.718) / 2


def _directivity_high(mach, theta_deg, phi_deg):
    """RP-1218 eq. B1, with the convection Mach number 0.8 M."""
    theta = np.radians(theta_deg)
    return (
        2
        * np.sin(theta / 2) ** 2
        * np.sin(np.radians(phi_deg)) ** 2
        / ((1 + mach * np.cos(theta)) * (1 + 0.2 * mach * np.cos(theta)) ** 2)
    )


def _directivity_low(mach, theta_deg, phi_deg):
    """RP-1218 eq. B2."""
    theta = np.radians(theta_deg)
    return (np.sin(theta) * np.sin(np.radians(phi_deg))) ** 2 / (
        1 + mach * np.cos(theta)
    ) ** 4


def _blended_sin_phi_squared(n_y, n_z):
    """sin(Phi_e)^2 = n_z^2 / (n_y^2 + n_z^2), blended with its mean, 1/2, within 1 degree of the chord line."""
    transverse = n_y**2 + n_z**2
    beside = _smoothstep(transverse / np.radians(_REGIME_BLEND_DEG) ** 2)
    sin_phi_squared = n_z**2 / np.where(transverse > 0, transverse, 1)
    return beside * sin_phi_squared + (1 - beside) / 2


def _directivities_from_direction(mach, direction, sin_phi_squared=None):
    """
    RP-1218 eqs. B1 and B2 in terms of the direction (n_x, n_y, n_z) to the observer in the section's axes: with
    cos(Theta_e) = n_x and sin(Phi_e)^2 = n_z^2 / (n_y^2 + n_z^2), 2 sin(Theta_e / 2)^2 sin(Phi_e)^2 = (1 - n_x)
    sin(Phi_e)^2, and (sin(Theta_e) sin(Phi_e))^2 = n_z^2. Only sin(Phi_e)^2 has no limit on the chord line (n_y = n_z =
    0), so within 1 degree of it (the width of the blends of regimes), it is blended with its mean over Phi_e, 1/2, by
    the C-infinity step in the squared distance from the line: BPM's form exactly outside that cone. A given
    `sin_phi_squared` replaces that blend.
    """
    n_x, n_y, n_z = direction
    if sin_phi_squared is None:
        sin_phi_squared = _blended_sin_phi_squared(n_y, n_z)
    high = (
        (1 - n_x) * sin_phi_squared / ((1 + mach * n_x) * (1 + 0.2 * mach * n_x) ** 2)
    )
    low = n_z**2 / (1 + mach * n_x) ** 4
    return high, low


def airfoil_self_noise(
    frequency: ArrayLike,
    velocity: ArrayLike,
    chord: ArrayLike,
    span: ArrayLike,
    *,
    alpha_deg: ArrayLike,
    displacement_thickness_pressure: ArrayLike,
    displacement_thickness_suction: ArrayLike,
    boundary_layer_thickness_pressure: ArrayLike,
    boundary_layer_thickness_suction: ArrayLike,
    distance: ArrayLike,
    theta_deg: ArrayLike = 90.0,
    phi_deg: ArrayLike = 90.0,
    direction: tuple[ArrayLike, ArrayLike, ArrayLike] | None = None,
    tripped: bool = True,
    tip_alpha_deg: ArrayLike | None = None,
    trailing_edge_thickness: ArrayLike | None = None,
    trailing_edge_angle_deg: ArrayLike | None = None,
    speed_of_sound: ArrayLike = 340.46,
    kinematic_viscosity: ArrayLike = 1.4529e-5,
) -> dict[str, Any]:
    """
    Compute the broadband self-noise of an airfoil section in a uniform flow, in 1/3-octave bands at an observer.

    This is the model of Brooks, Pope and Marcolini (NASA RP-1218, 1989, eqs. 24 to 82, and B1 and B2), in smooth forms
    (see the docstring of this module): turbulent-boundary-layer trailing-edge noise from the pressure and the suction
    sides, separation noise, which grows with the angle of attack and is all that remains past stall, laminar vortex
    shedding (with `tripped=False`), tip-vortex noise (with `tip_alpha_deg`) and vortex shedding from a blunt trailing edge
    (with `trailing_edge_thickness`). Each is a mean-square pressure, so those of several sections, mechanisms or blades
    add: B equal blades are 10 log10(B) dB louder than one.

    BPM was fitted to NACA 0012 sections of 2.5 to 30.5 cm chord at speeds up to 71.3 m/s (Mach 0.21) and chord Reynolds
    numbers up to 1.5e6. Its levels scale with the fifth power of the speed (50 log10 U dB) at fixed Strouhal number
    and boundary layers.

    The boundary layer thicknesses at the trailing edge are inputs:
    `naca0012_boundary_layer_thicknesses()` gives BPM's own correlations, which reproduce its predictions. For other
    airfoils, `asb.Airfoil.get_aero_from_neuralfoil()` gives the boundary layers at its last station, x/c = 0.98: the
    displacement thickness of a side is H theta, from "upper_bl_H_31" and "upper_bl_theta_31" (in chords; "lower_..."
    for the lower side), and the boundary layer thickness, which only laminar vortex shedding uses, is about
    delta = theta (3.15 + 1.72 / (H - 1)) + delta*, XFoil's closure. On the UCI data (the tripped models), NeuralFoil's
    displacement thicknesses are about half of BPM's correlations (BPM's trip, grit from the leading edge to 20% of
    the chord, thickened the boundary layers), which lowers the predictions by about 6 dB.

    Angles of attack: the sides named "pressure" and "suction" in the arguments are those at positive angles, where the
    flow comes from the pressure side. At negative angles they swap roles, by BPM's symmetry, which it was fitted for
    on the symmetric NACA 0012: the result at -alpha is that at alpha with the two sides' thicknesses exchanged, and its
    "pressure_side" and "suction_side" are of the sides in those roles. Between -0.5 and 0.5 degrees, the two roles are
    blended (C-infinity), so that the result is BPM's beyond 0.5 degrees either way. With the step w from 0 to 1 of the
    other blends, BPM is evaluated once, at the angle alpha (2 w - 1), an even C-infinity form of |alpha|: the
    turbulent-boundary-layer noise of each side has its own thickness, and the parameters of its role (the Strouhal
    number of the spectrum's peak, and delta K1, which only the pressure side has) are blended by w and 1 - w, as are
    the two sides' mean squares into "pressure_side" and "suction_side"; separation noise and laminar vortex shedding,
    which BPM gives of the side in one role, take the thicknesses of the two sides blended by w. A choice, which is even
    in the angle for a symmetric section. There BPM's tripped total is continuous, with a kink (0.11 dB between -0.5
    and 0.5 degrees in a band, with sides of 1 and 3 mm at 50 m/s); against a blend of the mean-square pressures of
    BPM's results at the two angles, a band differs by up to 0.03 dB tripped (0.03 dB on a NACA 4412 rotor station at
    zero lift, with NeuralFoil's boundary layers), and untripped, where BPM's laminar vortex shedding jumps (by up to
    15 dB in a band), by up to 4.5 dB (0.7 dB overall).

    At angles above alpha*_0 (gamma_0 of RP-1218 eq. 50, about 9.3 degrees at Mach 0.2, or 12.5 degrees, whichever is
    less), the flow is stalled: the pressure- and suction-side terms vanish, and separation noise has the low-frequency
    directivity. The two regimes are blended over 1 degree centred on alpha*_0, as each regime switch here is, and
    numeric inputs above alpha*_0 - 0.5 degree give a warning. In an optimization, constrain the angle below
    alpha*_0 - 0.5 degree to stay in BPM's attached regime.

    Smooth forms, and what they change: where BPM's published model switches between regimes (the swap of the sides'
    roles at zero angle, where its laminar vortex shedding and separation noise jump, the stall at alpha*_0, the ends of
    the separation-noise ellipse), this blends the two regimes (at zero angle, as above, else their mean-square
    pressures) over a width of 1 degree of the angle of attack.
    The width is a choice: the result is exactly BPM's outside that degree (0.5 degree to either side of the swap and of
    the stall; for the ellipse, the degree lies just inside each end), and inside the blend it differs from the
    published jump (by up to 18 dB on 11 of the 106 spectra of the UCI data, where BPM itself jumps). Where BPM's
    pieces join continuously, the joins are smooth within 0.1 dB of the published pieces (or 0.001 in the base-10
    logarithm of a length, Strouhal or Reynolds number), and approach the pieces exponentially away from the joins; see
    the module's docstring for each width.
    Given as a `direction`, the high-frequency directivity is also smoothed within 1 degree of the chord line, where
    BPM's form has no limit, and is BPM's exactly outside: see `direction`.

    Parameters
    ----------
    frequency : ArrayLike
        The centre frequencies of the 1/3-octave bands [Hz], as from `third_octave_band_centers()`.
    velocity : ArrayLike
        The speed of the flow at the section [m/s].
    chord : ArrayLike
        The chord [m].
    span : ArrayLike
        The span of the section [m], which the observer sees at `distance`.
    alpha_deg : ArrayLike
        The effective angle of attack alpha* [deg], of either sign. In a wind tunnel with an open jet, this is less than
        the geometric angle (RP-1218 eq. 1).
    displacement_thickness_pressure : ArrayLike
        The displacement thickness at the trailing edge of the boundary layer on the side that is the pressure side at
        positive angles [m].
    displacement_thickness_suction : ArrayLike
        The displacement thickness at the trailing edge of the boundary layer on the other side [m].
    boundary_layer_thickness_pressure : ArrayLike
        The thickness of the boundary layer at the trailing edge on the side that is the pressure side at positive angles
        [m]. Only laminar vortex shedding uses it, and the next.
    boundary_layer_thickness_suction : ArrayLike
        The thickness of the boundary layer at the trailing edge on the other side [m], which laminar vortex shedding
        uses at negative angles.
    distance : ArrayLike
        The distance from the trailing edge to the observer [m]. BPM's measurements were at 1.22 m.
    theta_deg : ArrayLike
        The angle between the chord line downstream of the trailing edge and the observer [deg]: 90 is beside the
        airfoil, 180 upstream. RP-1218's Theta_e (appendix B).
    direction : tuple[ArrayLike, ArrayLike, ArrayLike] | None
        Instead of `theta_deg` and `phi_deg`, the unit vector (n_x, n_y, n_z) from the trailing edge to the observer in
        RP-1218's axes of the section: along the chord downstream, along the span, and normal to the chord, towards
        the suction side at positive angles. BPM's directivities are then (1 - n_x) sin(Phi_e)^2 and n_z^2 (times their
        convective factors), with sin(Phi_e)^2 = n_z^2 / (n_y^2 + n_z^2): C-infinity in the direction, unlike the
        angles, except on the chord line itself (n_y = n_z = 0), ahead of the leading edge and behind the trailing edge,
        where sin(Phi_e)^2 has no limit: it goes from 0 to 1 by the direction from which the line is approached. Within 1
        degree of the chord line (the width of the blends of regimes), sin(Phi_e)^2 is blended with its mean over
        Phi_e, 1/2, by the same C-infinity step, in the squared distance from the line: a choice, for Peter's rule that
        results be C^1. Its effect: BPM's form exactly outside that cone; on the line itself, the mean over Phi_e;
        behind the trailing edge, the factor 1 - n_x makes the change negligible anyway.
    phi_deg : ArrayLike
        The angle between the span and the observer's projection on the plane normal to the chord [deg]: 90 is in the
        plane of the section. RP-1218's Phi_e.
    tripped : bool
        Whether the boundary layers are turbulent at the trailing edge (tripped, as on most rotors and wings at high
        Reynolds numbers). If False, the result also has laminar vortex shedding, as BPM predicts for its untripped
        models.
    tip_alpha_deg : ArrayLike | None
        If given, the section ends at a rounded tip with this angle of attack [deg] (RP-1218's alpha'_TIP, eq. 66: for
        a rotor blade, the geometric angle of the tip scaled by its lift slope dL'/dy over that of a large-aspect-ratio
        wing), and the result also has tip-vortex noise. Of either sign: the noise is even in it, and goes to zero at
        zero angle (smoothly, by the same blend over 1 degree centred on 0). RP-1218's form for flat tips (eq. 67) was
        never confirmed by measurements, and isn't given.
    trailing_edge_thickness : ArrayLike | None
        If given, the thickness h of a blunt trailing edge [m], and the result also has its vortex-shedding noise
        (RP-1218 eqs. 70 to 82). Zero gives no bluntness noise, which goes to zero smoothly (at least as h^3) as h does.
    trailing_edge_angle_deg : ArrayLike | None
        With `trailing_edge_thickness`, the angle between the upper and lower surfaces just upstream of the trailing
        edge [deg], RP-1218's Psi: 0 for a flat plate, 14 for BPM's NACA 0012. BPM's form was measured between 0 and 14
        degrees, and is extrapolated beyond. `Airfoil.TE_angle_deg()`, the angle between the last panels of the
        coordinates, is defined differently, and reads about 2 degrees more on NACA sections: 16.0 on the NACA 0012,
        15.8 on the NACA 4412.
    speed_of_sound : ArrayLike
        The speed of sound [m/s]. The default is RP-1218's.
    kinematic_viscosity : ArrayLike
        The kinematic viscosity of the air [m^2/s]. The default is RP-1218's.

    Returns
    -------
    dict[str, Any]
        The sound pressure levels in the 1/3-octave bands at `frequency` [dB re 20 uPa], broadcast over the inputs:

        * "pressure_side", "suction_side" and "separation": turbulent-boundary-layer trailing-edge noise.
        * "laminar_vortex_shedding", with `tripped=False`.
        * "tip_vortex", with `tip_alpha_deg`.
        * "bluntness", with `trailing_edge_thickness`.
        * "total": all of them.
        * "mean_square_pressure": a dict of the mean-square pressures [Pa^2] that these levels are of, with the same
          keys. These add over sections, blades and mechanisms.

        A mechanism that is absent, such as separation noise at small angles or the pressure side past stall, has a
        mean-square pressure of zero and a level of -inf dB, whose derivatives are NaN: differentiate mean-square
        pressures, or the total.

    Examples
    --------
    BPM's 30.48 cm NACA 0012, tripped, at zero angle and 71.3 m/s, seen from 1.22 m (RP-1218 fig. 11(a)):

    >>> import aerosandbox.numpy as np
    >>> from aerosandbox.library.aeroacoustics import (
    ...     airfoil_self_noise, naca0012_boundary_layer_thicknesses, third_octave_band_centers)
    >>> f = third_octave_band_centers(1000, 10000)
    >>> bl = naca0012_boundary_layer_thicknesses(
    ...     reynolds_number=71.3 * 0.3048 / 1.4529e-5, alpha_deg=0, chord=0.3048, tripped=True)
    >>> spl = airfoil_self_noise(
    ...     f, velocity=71.3, chord=0.3048, span=0.4572, alpha_deg=0, **bl, distance=1.22)
    >>> np.round(spl["total"][[0, 5, 10]], 1)
    array([62.7, 59. , 50. ])
    """
    mach = np.adopt(velocity) / np.adopt(speed_of_sound)
    if direction is None:
        theta_deg, phi_deg = np.adopt(theta_deg), np.adopt(phi_deg)
        directivities = (
            _directivity_high(mach, theta_deg, phi_deg),
            _directivity_low(mach, theta_deg, phi_deg),
        )
    else:
        directivities = _directivities_from_direction(
            mach, tuple(map(np.adopt, direction))
        )
    mean_squares = _airfoil_self_noise(
        directivities,
        frequency,
        velocity,
        chord,
        span,
        alpha_deg,
        displacement_thickness_pressure=displacement_thickness_pressure,
        displacement_thickness_suction=displacement_thickness_suction,
        boundary_layer_thickness_pressure=boundary_layer_thickness_pressure,
        boundary_layer_thickness_suction=boundary_layer_thickness_suction,
        distance=distance,
        tripped=tripped,
        tip_alpha_deg=tip_alpha_deg,
        trailing_edge_thickness=trailing_edge_thickness,
        trailing_edge_angle_deg=trailing_edge_angle_deg,
        speed_of_sound=speed_of_sound,
        kinematic_viscosity=kinematic_viscosity,
    )
    reference_pressure = 20e-6  # [Pa]
    mean_square_pressure = {
        key: value * reference_pressure**2 for key, value in mean_squares.items()
    }
    with onp.errstate(
        divide="ignore"
    ):  # An absent mechanism, as past stall, is at -inf dB
        levels = {
            key: 10 * np.log10(value / reference_pressure**2)
            for key, value in mean_square_pressure.items()
        }
    return {**levels, "mean_square_pressure": mean_square_pressure}


def _airfoil_self_noise(
    directivities,
    frequency,
    velocity,
    chord,
    span,
    alpha_deg,
    *,
    displacement_thickness_pressure,
    displacement_thickness_suction,
    boundary_layer_thickness_pressure,
    boundary_layer_thickness_suction,
    distance,
    tripped,
    tip_alpha_deg,
    trailing_edge_thickness,
    trailing_edge_angle_deg,
    speed_of_sound,
    kinematic_viscosity,
) -> dict[str, Any]:
    """
    `airfoil_self_noise()`, given the directivities (high, low) of RP-1218's eqs. B1 and B2 with their convective
    factors: the mean squares of its mechanisms and their "total", relative to (20 uPa)^2, without the levels.
    """
    frequency, velocity, chord, span, alpha_deg = map(
        np.adopt, (frequency, velocity, chord, span, alpha_deg)
    )
    displacement_thickness_pressure, displacement_thickness_suction = map(
        np.adopt, (displacement_thickness_pressure, displacement_thickness_suction)
    )
    boundary_layer_thickness_pressure, boundary_layer_thickness_suction = map(
        np.adopt, (boundary_layer_thickness_pressure, boundary_layer_thickness_suction)
    )
    distance, speed_of_sound, kinematic_viscosity = map(
        np.adopt, (distance, speed_of_sound, kinematic_viscosity)
    )
    if tip_alpha_deg is not None:
        tip_alpha_deg = np.adopt(tip_alpha_deg)
    if trailing_edge_thickness is not None:
        if trailing_edge_angle_deg is None:
            raise ValueError(
                "With `trailing_edge_thickness`, give `trailing_edge_angle_deg`."
            )
        trailing_edge_thickness = np.adopt(trailing_edge_thickness)
        trailing_edge_angle_deg = np.adopt(trailing_edge_angle_deg)
    mach = velocity / speed_of_sound
    reynolds_number = velocity * chord / kinematic_viscosity
    alpha0_deg = _alpha0_deg(mach)
    if (
        np.is_number(alpha_deg)
        and np.is_number(mach)
        and onp.any(onp.abs(alpha_deg) > alpha0_deg - _REGIME_BLEND_DEG / 2)
    ):
        warnings.warn(
            "The angle of attack is within 0.5 degree of BPM's stall angle alpha*_0, or past it: the noise is "
            "blended into, or is, that of BPM's model of stalled flow.",
            stacklevel=_user_stacklevel(),
        )
    directivity_high, directivity_low = directivities
    # The dimensionless scaling of eqs. 25 to 30, without the thickness
    scale = mach**5 * span / distance**2

    ### At negative angles, the sides swap roles: BPM at -alpha with the sides exchanged. BPM runs once, at the angle
    ### alpha (2 w - 1), an even C-infinity |alpha|, with the step w of the swap: each side's turbulent-boundary-layer
    ### noise has its own thickness, and the parameters of its role (the Strouhal number of the spectrum's peak, and
    ### delta K1, only of the pressure side) are blended by w between the two roles; separation and laminar shedding
    ### take the thicknesses of the sides in their roles, blended by w. Outside the degree, w is exactly 0 or 1: BPM's.
    positive = _smoothstep(alpha_deg / _REGIME_BLEND_DEG + 0.5)

    def blend(at_positive, at_negative):
        return positive * at_positive + (1 - positive) * at_negative

    def boundary_layer_noise(alpha, delta_star_p, delta_star_s, delta_p):
        """
        The mean squares of the mechanisms, relative to (20 uPa)^2, at the angle `alpha` >= 0, of the sides that are the
        pressure (`delta_star_p`) and the suction side (`delta_star_s`) at positive angles, and of the boundary layer
        thickness `delta_p` of the side in the pressure role.
        """
        ### Turbulent boundary layer, trailing edge: eqs. 24 to 50
        log10_St1 = np.log10(0.02) - 0.6 * np.log10(mach)
        log10_St2 = log10_St1 + _log10_St2_over_St1(alpha)
        log10_St1_mean = np.log10((10**log10_St1 + 10**log10_St2) / 2)
        K1 = _K1(reynolds_number)

        def side(delta_star, log10_St_peak, delta_K1):
            return (
                delta_star
                * scale
                * directivity_high
                * 10
                ** (
                    (
                        _A(
                            np.log10(frequency * delta_star / velocity) - log10_St_peak,
                            reynolds_number,
                        )
                        + K1
                        - 3
                        + delta_K1
                    )
                    / 10
                )
            )

        def delta_K1(delta_star):
            return _delta_K1(alpha, velocity * delta_star / kinematic_viscosity)

        side_p = side(
            delta_star_p,
            blend(log10_St1, log10_St1_mean),
            positive * delta_K1(delta_star_p),
        )
        side_s = side(
            delta_star_s,
            blend(log10_St1_mean, log10_St1),
            (1 - positive) * delta_K1(delta_star_s),
        )
        pressure, suction = blend(side_p, side_s), blend(side_s, side_p)  # By role
        # Separation noise, of the side in the suction role (BPM jumps there between the sides' thicknesses)
        delta_star_s = blend(delta_star_s, delta_star_p)
        St_suction = frequency * delta_star_s / velocity

        ### K2 - K1 of eq. 49, as a factor of mean-square pressure. Its ellipse ends with vertical tangents at
        ### gamma_0 -+ gamma, where BPM jumps to no separation noise below and to -12 dB above: blends over 1 degree
        ### within the ellipse, whose steps are flat to all orders at its ends, so that the product is C-infinity there.
        gamma = 27.094 * mach + 3.31
        gamma0 = 23.43 * mach + 4.651
        beta = 72.65 * mach + 10.74
        beta0 = -34.19 * mach - 13.82
        q = 1 - ((alpha - gamma0) / gamma) ** 2
        inside = q > 0
        ellipse = 10 ** (
            (np.where(inside, np.where(inside, q, 1) ** 0.5, 0) * beta + beta0) / 10
        )
        above = _smoothstep((alpha - (gamma0 + gamma)) / _REGIME_BLEND_DEG + 1)
        K2_minus_K1_energy = _smoothstep(
            (alpha - (gamma0 - gamma)) / _REGIME_BLEND_DEG
        ) * ((1 - above) * ellipse + above * 10**-1.2)
        log10_St_suction_over_St2 = np.log10(St_suction) - log10_St2
        separation_attached = (
            delta_star_s
            * scale
            * directivity_high
            * 10 ** ((_B(log10_St_suction_over_St2, reynolds_number) + K1) / 10)
            * K2_minus_K1_energy
        )
        separation_stalled = (
            delta_star_s
            * scale
            * directivity_low
            * 10 ** ((_A(log10_St_suction_over_St2, 3 * reynolds_number) + K1) / 10)
            * K2_minus_K1_energy
        )
        stalled = _smoothstep((alpha - alpha0_deg) / _REGIME_BLEND_DEG + 0.5)
        mean_squares = {
            "pressure_side": (1 - stalled) * pressure,
            "suction_side": (1 - stalled) * suction,
            "separation": (1 - stalled) * separation_attached
            + stalled * separation_stalled,
        }

        ### Laminar boundary layer, vortex shedding: eqs. 53 to 60
        if not tripped:
            log10_St_peak = _log10_St1_prime(reynolds_number) - 0.04 * alpha
            mean_squares["laminar_vortex_shedding"] = (
                delta_p
                * scale
                * directivity_high
                * 10
                ** (
                    (
                        _G1(np.log10(frequency * delta_p / velocity) - log10_St_peak)
                        + _G2(np.log10(reynolds_number) - _log10_Rc0(alpha))
                        + 171.04
                        - 3.03 * alpha
                    )
                    / 10
                )
            )
        return mean_squares

    mean_squares = boundary_layer_noise(
        alpha_deg * (2 * positive - 1),
        displacement_thickness_pressure,
        displacement_thickness_suction,
        blend(boundary_layer_thickness_pressure, boundary_layer_thickness_suction),
    )

    ### Tip vortex, rounded tip: eqs. 61 to 65, even in the tip's angle, which goes into them as |alpha| by a blend
    ### over 1 degree centred on 0: zero only at 0, where the mean square goes to zero flat to all orders
    if tip_alpha_deg is not None:
        tip_angle = tip_alpha_deg * (
            2 * _smoothstep(tip_alpha_deg / _REGIME_BLEND_DEG + 0.5) - 1
        )
        lifting = tip_angle > 0
        tip_angle = np.where(lifting, tip_angle, 1)
        vortex_size = 0.008 * tip_angle * chord
        mach_max = (1 + 0.036 * tip_angle) * mach
        St_tip = frequency * vortex_size / (mach_max * speed_of_sound)
        mean_squares["tip_vortex"] = np.where(
            lifting,
            mach**2
            * mach_max**3
            * vortex_size**2
            * directivity_high
            / distance**2
            * 10 ** ((126 - 30.5 * (np.log10(St_tip) + 0.3) ** 2) / 10),
            0,
        )

    ### Blunt trailing edge, vortex shedding: eqs. 70 to 82
    if trailing_edge_thickness is not None:
        # A sharp trailing edge (h = 0) has none: the mean square goes to zero at least as h^3, so 0 there matches its
        # value and its slope. (The other branch takes h = 1 there, which keeps its derivatives finite.)
        blunt = trailing_edge_thickness > 0
        h = np.where(blunt, trailing_edge_thickness, 1)
        x = np.log10(
            2 * h / (displacement_thickness_pressure + displacement_thickness_suction)
        )
        eta = np.log10(frequency * h / velocity) - _log10_St3_peak(
            x, trailing_edge_angle_deg
        )
        mean_squares["bluntness"] = np.where(
            blunt,
            h
            * mach**0.5
            * scale
            * directivity_high
            * 10
            ** (
                (_G4(x, trailing_edge_angle_deg) + _G5(eta, x, trailing_edge_angle_deg))
                / 10
            ),
            0,
        )

    mean_squares["total"] = sum(mean_squares.values())
    return mean_squares


def naca0012_boundary_layer_thicknesses(
    reynolds_number: ArrayLike,
    *,
    alpha_deg: ArrayLike,
    chord: ArrayLike,
    tripped: bool,
) -> dict[str, Vectorizable]:
    """
    Compute BPM's correlations of the boundary layers at the trailing edge of a NACA 0012 (RP-1218, eqs. 2 to 16).

    These are fits to hot-wire measurements on BPM's models (2.5 to 30.5 cm chord, alpha* from 0 to 25 degrees), in
    smooth forms (see the docstring of this module). With `airfoil_self_noise()`, they give BPM's own predictions. A
    tripped boundary layer is BPM's heavy trip (grit from the leading edge to 20% of the chord).

    The section is symmetric: at a negative angle, the side that is the pressure side at positive angles (named so in
    the result, as in `airfoil_self_noise()`) has the suction side's boundary layer, and the other way round. The two
    are blended over 1 degree centred on 0, as in `airfoil_self_noise()`, and are BPM's beyond 0.5 degrees.

    Parameters
    ----------
    reynolds_number : ArrayLike
        The chord Reynolds number.
    alpha_deg : ArrayLike
        The effective angle of attack alpha* [deg].
    chord : ArrayLike
        The chord [m].
    tripped : bool
        Whether the boundary layers are tripped. If False, they are BPM's natural transition.

    Returns
    -------
    dict[str, Vectorizable]
        The keywords of `airfoil_self_noise()`, in meters: "displacement_thickness_pressure",
        "displacement_thickness_suction", "boundary_layer_thickness_pressure" and "boundary_layer_thickness_suction".

    Examples
    --------
    >>> from aerosandbox.library.aeroacoustics import naca0012_boundary_layer_thicknesses
    >>> bl = naca0012_boundary_layer_thicknesses(1.5e6, alpha_deg=0, chord=0.3048, tripped=True)
    >>> round(float(bl["displacement_thickness_suction"]) * 1000, 3)  # [mm]
    2.662
    """
    reynolds_number, alpha_deg, chord = map(
        np.adopt, (reynolds_number, alpha_deg, chord)
    )
    x = np.log10(reynolds_number)
    if tripped:
        log10_delta0 = 1.892 - 0.9045 * x + 0.0596 * x**2
        log10_delta_star0 = _joined(
            x,
            [np.log10(0.0601) - 0.114 * x, 3.411 - 1.5397 * x + 0.1059 * x**2],
            [np.log10(0.3e6)],
            _WIDTHS["delta_star_0"],
        )
    else:
        log10_delta0 = 1.6569 - 0.9045 * x + 0.0596 * x**2
        log10_delta_star0 = 3.0187 - 1.5397 * x + 0.1059 * x**2

    def suction(alpha):
        """log10 of the suction side's delta / delta_0 and delta* / delta*_0, eqs. 11, 12, 14 and 15."""
        if tripped:
            return _joined(
                alpha,
                [
                    0.0311 * alpha,
                    np.log10(0.3468) + 0.1231 * alpha,
                    np.log10(5.718) + 0.0258 * alpha,
                ],
                [5.0, 12.5],
                _WIDTHS["delta_suction_tripped"],
            ), _joined(
                alpha,
                [
                    0.0679 * alpha,
                    np.log10(0.381) + 0.1516 * alpha,
                    np.log10(14.296) + 0.0258 * alpha,
                ],
                [5.0, 12.5],
                _WIDTHS["delta_star_suction_tripped"],
            )
        return _joined(
            alpha,
            [
                0.03114 * alpha,
                np.log10(0.0303) + 0.2336 * alpha,
                np.log10(12.0) + 0.0258 * alpha,
            ],
            [7.5, 12.5],
            _WIDTHS["delta_suction_untripped"],
        ), _joined(
            alpha,
            [
                0.0679 * alpha,
                np.log10(0.0162) + 0.3066 * alpha,
                np.log10(52.42) + 0.0258 * alpha,
            ],
            [7.5, 12.5],
            _WIDTHS["delta_star_suction_untripped"],
        )

    def sides(alpha):
        """(delta*, delta) of the pressure side, then of the suction side, at a positive angle, eqs. 8, 9 and above."""
        log10_delta_suction, log10_delta_star_suction = suction(alpha)
        return (
            chord * 10 ** (log10_delta_star0 - 0.0432 * alpha + 0.00113 * alpha**2),
            chord * 10 ** (log10_delta0 - 0.04175 * alpha + 0.00106 * alpha**2),
        ), (
            chord * 10 ** (log10_delta_star0 + log10_delta_star_suction),
            chord * 10 ** (log10_delta0 + log10_delta_suction),
        )

    positive = _smoothstep(alpha_deg / _REGIME_BLEND_DEG + 0.5)
    (p_plus, s_plus), (p_minus, s_minus) = sides(alpha_deg), sides(-alpha_deg)[::-1]
    p = [positive * a + (1 - positive) * b for a, b in zip(p_plus, p_minus)]
    s = [positive * a + (1 - positive) * b for a, b in zip(s_plus, s_minus)]
    return {
        "displacement_thickness_pressure": p[0],
        "displacement_thickness_suction": s[0],
        "boundary_layer_thickness_pressure": p[1],
        "boundary_layer_thickness_suction": s[1],
    }


def a_weighting_dB(frequency: ArrayLike) -> Vectorizable:
    """
    Compute the A-weighting of IEC 61672-1 at a frequency [dB]: what to add to a level there for dBA.

    This is the standard's closed form (Annex E), from its four poles, normalised to exactly 0 dB at 1 kHz.

    Parameters
    ----------
    frequency : ArrayLike
        The frequency [Hz].

    Returns
    -------
    Vectorizable
        The A-weighting [dB].

    Examples
    --------
    >>> from aerosandbox.library.aeroacoustics import a_weighting_dB
    >>> round(float(a_weighting_dB(100.0)), 1)
    -19.1
    """

    def response(f2):
        return (
            12194.217**4
            * f2**2
            / (
                (f2 + 20.598997**2)
                * ((f2 + 107.65265**2) * (f2 + 737.86223**2)) ** 0.5
                * (f2 + 12194.217**2)
            )
        )

    return 20 * np.log10(response(np.adopt(frequency) ** 2) / response(1000.0**2))


def third_octave_band_centers(
    f_min: float = 20.0, f_max: float = 20000.0
) -> np.ndarray:
    """
    Give the exact centre frequencies of the 1/3-octave bands from the one that contains `f_min` to that of `f_max`.

    These are the base-10 midband frequencies of IEC 61260-1 and ANSI S1.11: 1000 * 10 ** (n / 10) Hz. Their nominal
    names round them (for example, 1259 Hz is "1250 Hz").

    Parameters
    ----------
    f_min : float
        A frequency in the lowest band [Hz].
    f_max : float
        A frequency in the highest band [Hz].

    Returns
    -------
    np.ndarray
        The centre frequencies [Hz].

    Examples
    --------
    >>> from aerosandbox.library.aeroacoustics import third_octave_band_centers
    >>> third_octave_band_centers(800, 2000).round(1)
    array([ 794.3, 1000. , 1258.9, 1584.9, 1995.3])
    """
    n_min = int(np.round(10 * np.log10(f_min / 1000)))
    n_max = int(np.round(10 * np.log10(f_max / 1000)))
    return 1000 * 10 ** (np.arange(n_min, n_max + 1) / 10)


def third_octave_band_weights(
    frequency: ArrayLike, band_centers: ArrayLike
) -> Vectorizable:
    """
    Compute how much of the mean-square pressure of a tone each 1/3-octave band measures: the squared magnitude of
    ANSI S1.11's band filter, a Butterworth band-pass filter of order 3, at the tone's frequency.

    The filter's design factor Q_d makes its effective bandwidth, the integral of the weight over the frequency, exactly
    the band's. The weights are smooth in the tone's frequency, so a band's level doesn't jump when a tone moves from
    one band to the next, as when the speed of a rotor changes. As in a real 1/3-octave analyser, a tone at a band's
    centre counts fully in that band and 1.1% (-19.5 dB) in each neighbour, and all bands together measure it between
    0.63 dB low (at the edge between two bands) and 0.19 dB high (at a centre), right on average over frequency.

    Parameters
    ----------
    frequency : ArrayLike
        The tone frequencies [Hz], of any shape.
    band_centers : ArrayLike
        The centre frequencies of the bands [Hz], a 1D array, as from `third_octave_band_centers()`.

    Returns
    -------
    Vectorizable
        The weights, with the shape of `frequency` and one more axis, for the bands. A band's mean-square pressure is
        the sum over tones of weight * mean-square pressure.

    Examples
    --------
    >>> from aerosandbox.library.aeroacoustics import third_octave_band_weights, third_octave_band_centers
    >>> third_octave_band_weights(1000.0, third_octave_band_centers(800, 1250)).round(4)
    array([0.0113, 1.    , 0.0113])
    """
    band_ratio = 10**0.1  # Between the centres of neighbouring bands
    order = 3
    quality = 1 / (band_ratio**0.5 - band_ratio**-0.5)  # Q_r: centre over bandwidth
    quality = (
        quality * (np.pi / (2 * order)) / np.sin(np.pi / (2 * order))
    )  # Q_d: the effective bandwidth is the band's
    # The bands a row: a vector would divide a column of as many frequencies as an ambiguous pair, which arrays of an
    # optimization refuse
    ratio = np.expand_dims(np.adopt(frequency), -1) / np.reshape(
        np.adopt(band_centers), (1,) * np.ndim(frequency) + (-1,)
    )
    return 1 / (1 + (quality * (ratio - 1 / ratio)) ** (2 * order))
