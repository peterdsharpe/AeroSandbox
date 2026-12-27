"""
Airfoil self-noise, A-weighting and 1/3-octave bands.

Broadband airfoil self-noise is the semi-empirical model of Brooks, Pope and Marcolini [1] (BPM), in smooth forms that
give exact derivatives with NumPy, PyTorch, JAX and the unknowns of an `Opti`:

* Each of BPM's piecewise functions keeps its published pieces, joined by logistic switches. Each function has one
  transition width: the largest for which the smooth form stays within 0.1 dB of the published function, or within 0.001
  in the base-10 logarithm of a length, Strouhal or Reynolds number (0.1 dB at 100 dB per decade, the steepest slope of
  BPM's spectral shapes). `studies/AirfoilSelfNoise/smooth_forms.py` finds the widths and prints the largest errors.
* BPM's regime switches, the stall at an angle of attack alpha*_0 and the ends of the ellipse of the separation-noise
  level at gamma_0 -+ gamma, are blends in mean-square pressure over 1 degree of the angle of attack, by a step that is
  C-infinity and exactly 0 and 1 outside the degree. This also takes away the vertical tangents of the ellipse.

Against BPM's piecewise model, whole spectra are within 0.27 dB on the 1,503 bands of the UCI data (outside the blends
of regimes, which change 11 of its 106 spectra by up to 22 dB), and within 0.2 dB of the tables of RP-1218's own code
(tables D2 and D3) where a mechanism is within 30 dB of the total. Bluntness noise is within 0.1 dB of the pieces
within 30 dB of its peak. Everything is C-infinity in all inputs where they are physical (positive lengths, speeds and angles of attack).

References
----------
.. [1] T. F. Brooks, D. S. Pope and M. A. Marcolini, "Airfoil Self-Noise and Prediction", NASA Reference Publication
       1218, 1989. https://ntrs.nasa.gov/citations/19890016302
.. [2] IEC 61672-1:2013, "Electroacoustics - Sound level meters - Part 1: Specifications", Annex E.
.. [3] ANSI S1.11-2004, "Specification for Octave-Band and Fractional-Octave-Band Analog and Digital Filters", Annex B.
"""

import warnings

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy.typing import ArrayLike, Vectorizable

### Transition widths of the smooth forms (see the module's docstring), in the units of the variable each function is
### joined in. Found by `studies/AirfoilSelfNoise/smooth_forms.py`, which also gives their largest errors.
_WIDTHS = {
    "A_min": 0.0352,  # in log10(St / St_peak)
    "A_max": 0.0425,
    "B_min": 0.00731,
    "B_max": 0.0262,
    "a0": 0.0231,  # in log10(Re_c)
    "b0": 0.0231,
    "K1": 0.0372,  # in log10(Re_c)
    "delta_K1": 0.0197,  # in log10(Re_delta*), for alpha* = 12.5 deg
    "St2": 0.0284,  # in degrees
    "St1_prime": 0.00813,  # in log10(Re_c)
    "Rc0": 0.0376,  # in degrees
    "G1": 0.00442,  # in log10(St' / St'_peak)
    "G2": 0.0262,  # in log10(Re_c / Re_c0)
    "alpha0": 0.00153,  # in Mach number
    "St3_peak": 0.0317,  # in log10(h / delta*_avg)
    "G4": 0.019,
    "mu": 0.0132,
    "m": 0.000625,
    "G5": 0.000353,  # in log10(St''' / St'''_peak)
    "delta_star_0": 0.0126,  # in log10(Re_c)
    "delta_star_suction_tripped": 0.0136,  # in degrees
    "delta_star_suction_untripped": 0.0127,
}

_REGIME_BLEND_DEG = (
    1.0  # Width of the blends at the stall and at the cut-off of separation noise [deg]
)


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


def _sqrt_of_positive(x, smallest):
    """
    `sqrt(x)` where `x >= smallest > 0`, and finite with finite derivatives elsewhere, as `_joined()` needs: the square
    root of a soft maximum of `x` and `smallest / 2`, which is `x` on `x >= smallest` to exp(-40).
    """
    scale = smallest / 80
    return (scale * np.logaddexp(x / scale, 40.0)) ** 0.5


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
        _sqrt_of_positive(67.552 - 886.788 * a**2, 67.552 - 886.788 * 0.204**2) - 8.219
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
        _sqrt_of_positive(67.552 - 886.788 * a**2, 67.552 - 886.788 * 0.13**2) - 8.219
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
        _sqrt_of_positive(16.888 - 886.788 * b**2, 16.888 - 886.788 * 0.13**2) - 4.109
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
        _sqrt_of_positive(16.888 - 886.788 * b**2, 16.888 - 886.788 * 0.10**2) - 4.109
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
        2.484 - 506.25 * x**2, 2.484 - 506.25 * np.log10(0.8545) ** 2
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
    denominator = (
        1 + 0.235 / ratio - 0.0132 / ratio**2
    )  # At least 1 on its piece, ratio >= 0.2
    denominator = np.logaddexp(80 * denominator, 40.0) / 80  # Kept positive off it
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
        [0.1221, -0.2175 * ratio + 0.1755, -0.0308 * ratio + 0.0596, 0.0242],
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
    ellipse = (
        2.5 * _sqrt_of_positive(1 - (eta / mu) ** 2, 6.25 / (6.25 + m_mu_squared)) - 2.5
    )
    # This ellipse ends with a vertical tangent where the line begins: its argument is floored over the width of the join
    scale = 2 * 1194.99 * 0.03616 * _WIDTHS["G5"]
    right = (
        scale * np.logaddexp((1.5625 - 1194.99 * eta**2) / scale, 1.0)
    ) ** 0.5 - 1.25
    return _joined(
        eta,
        [m * eta + k, ellipse, right, -155.543 * eta + 4.375],
        [eta0, 0, 0.03616],
        _WIDTHS["G5"],
    )


def _G5(eta, x, psi_deg):
    """RP-1218 eqs. 75 and 82 [dB]: between the shapes for psi = 0 and 14 degrees."""
    ratio = 10**x
    x_psi0 = np.log10(6.724 * ratio**2 - 4.019 * ratio + 1.107)
    G5_psi0 = _G5_shape(eta, _m(x_psi0), _mu(x_psi0))
    G5_psi14 = _G5_shape(eta, _m(x), _mu(x))
    return G5_psi0 + 0.0714 * psi_deg * (G5_psi14 - G5_psi0)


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


def airfoil_self_noise(
    frequency: ArrayLike,
    velocity: ArrayLike,
    chord: ArrayLike,
    span: ArrayLike,
    alpha_deg: ArrayLike,
    displacement_thickness_pressure: ArrayLike,
    displacement_thickness_suction: ArrayLike,
    boundary_layer_thickness_pressure: ArrayLike,
    *,
    distance: ArrayLike,
    theta_deg: ArrayLike = 90.0,
    phi_deg: ArrayLike = 90.0,
    tripped: bool = True,
    tip_alpha_deg: ArrayLike | None = None,
    trailing_edge_thickness: ArrayLike | None = None,
    trailing_edge_angle_deg: ArrayLike | None = None,
    speed_of_sound: ArrayLike = 340.46,
    kinematic_viscosity: ArrayLike = 1.4529e-5,
) -> dict[str, Vectorizable]:
    """
    Compute the broadband self-noise of an airfoil section in a uniform flow, in 1/3-octave bands at an observer.

    This is the model of Brooks, Pope and Marcolini (NASA RP-1218, 1989, eqs. 24 to 82, and B1 and B2), in smooth forms
    (see the docstring of this module): turbulent-boundary-layer trailing-edge noise from the pressure and the suction
    sides, separation noise, which grows with the angle of attack and is all that remains past stall, laminar vortex
    shedding (with `tripped=False`), tip-vortex noise (with `tip_alpha_deg`) and vortex shedding from a blunt trailing edge
    (with `trailing_edge_thickness`). Each is a mean-square pressure, so
    levels of several sections, mechanisms or blades add as `10 * log10(sum(10 ** (SPL / 10)))`: B equal blades are
    10 log10(B) dB louder than one.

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

    Angles of attack are positive, as in BPM: the pressure side is the side the flow comes from. At angles above
    alpha*_0 (gamma_0 of RP-1218 eq. 50, about 9.3 degrees at Mach 0.2, or 12.5 degrees, whichever is less), the flow
    is stalled: the pressure- and suction-side terms vanish, and separation noise has the low-frequency directivity.
    Between alpha*_0 - 1 degree and alpha*_0, the mean-square pressures of the two regimes are blended smoothly, and
    numeric inputs there or past it give a warning. In an optimization, constrain the angle below alpha*_0 - 1 degree to
    stay in BPM's attached regime.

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
        The effective angle of attack alpha* [deg], positive. In a wind tunnel with an open jet, this is less than the
        geometric angle (RP-1218 eq. 1).
    displacement_thickness_pressure : ArrayLike
        The displacement thickness of the pressure side's boundary layer at the trailing edge [m].
    displacement_thickness_suction : ArrayLike
        The displacement thickness of the suction side's boundary layer at the trailing edge [m].
    boundary_layer_thickness_pressure : ArrayLike
        The thickness of the pressure side's boundary layer at the trailing edge [m]. Only laminar vortex shedding uses
        it.
    distance : ArrayLike
        The distance from the trailing edge to the observer [m]. BPM's measurements were at 1.22 m.
    theta_deg : ArrayLike
        The angle between the chord line downstream of the trailing edge and the observer [deg]: 90 is beside the
        airfoil, 180 upstream. RP-1218's Theta_e (appendix B).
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
        wing), and the result also has tip-vortex noise. Must be positive. RP-1218's form for flat tips (eq. 67) was
        never confirmed by measurements, and isn't given.
    trailing_edge_thickness : ArrayLike | None
        If given, the thickness h of a blunt trailing edge [m], and the result also has its vortex-shedding noise
        (RP-1218 eqs. 70 to 82). Must be positive: leave it out for a sharp trailing edge.
    trailing_edge_angle_deg : ArrayLike | None
        With `trailing_edge_thickness`, the angle between the upper and lower surfaces just upstream of the trailing
        edge [deg], RP-1218's Psi: 0 for a flat plate, 14 for BPM's NACA 0012. BPM's form is between 0 and 14 degrees.
    speed_of_sound : ArrayLike
        The speed of sound [m/s]. The default is RP-1218's.
    kinematic_viscosity : ArrayLike
        The kinematic viscosity of the air [m^2/s]. The default is RP-1218's.

    Returns
    -------
    dict[str, Vectorizable]
        The sound pressure levels in the 1/3-octave bands at `frequency` [dB re 20 uPa], broadcast over the inputs:

        * "pressure_side", "suction_side" and "separation": turbulent-boundary-layer trailing-edge noise.
        * "laminar_vortex_shedding", with `tripped=False`.
        * "tip_vortex", with `tip_alpha_deg`.
        * "bluntness", with `trailing_edge_thickness`.
        * "total": all of them.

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
    array([62.6, 59. , 50. ])
    """
    frequency, velocity, chord, span, alpha_deg = map(
        np.adopt, (frequency, velocity, chord, span, alpha_deg)
    )
    displacement_thickness_pressure, displacement_thickness_suction = map(
        np.adopt, (displacement_thickness_pressure, displacement_thickness_suction)
    )
    boundary_layer_thickness_pressure = np.adopt(boundary_layer_thickness_pressure)
    distance, theta_deg, phi_deg, speed_of_sound, kinematic_viscosity = map(
        np.adopt, (distance, theta_deg, phi_deg, speed_of_sound, kinematic_viscosity)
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
        and np.any(np.asarray(alpha_deg) > alpha0_deg - _REGIME_BLEND_DEG)
    ):
        warnings.warn(
            "The angle of attack is within 1 degree of BPM's stall angle alpha*_0, or past it: the noise is "
            "blended into, or is, that of BPM's model of stalled flow.",
            stacklevel=2,
        )
    directivity_high = _directivity_high(mach, theta_deg, phi_deg)
    directivity_low = _directivity_low(mach, theta_deg, phi_deg)
    # The dimensionless scaling of eqs. 25 to 30, without the thickness
    scale = mach**5 * span / distance**2

    ### Turbulent boundary layer, trailing edge: eqs. 24 to 50, as mean-square pressures relative to (20 uPa)^2
    St_pressure = frequency * displacement_thickness_pressure / velocity
    St_suction = frequency * displacement_thickness_suction / velocity
    log10_St1 = np.log10(0.02) - 0.6 * np.log10(mach)
    log10_St2 = log10_St1 + _log10_St2_over_St1(alpha_deg)
    log10_St1_mean = np.log10((10**log10_St1 + 10**log10_St2) / 2)
    K1 = _K1(reynolds_number)
    delta_K1 = _delta_K1(
        alpha_deg, velocity * displacement_thickness_pressure / kinematic_viscosity
    )
    pressure = (
        displacement_thickness_pressure
        * scale
        * directivity_high
        * 10
        ** (
            (_A(np.log10(St_pressure) - log10_St1, reynolds_number) + K1 - 3 + delta_K1)
            / 10
        )
    )
    suction = (
        displacement_thickness_suction
        * scale
        * directivity_high
        * 10
        ** ((_A(np.log10(St_suction) - log10_St1_mean, reynolds_number) + K1 - 3) / 10)
    )

    ### K2 - K1 of eq. 49, as a factor of mean-square pressure. Its ellipse ends with vertical tangents at
    ### gamma_0 -+ gamma, where BPM jumps to no separation noise below and to -12 dB above: blends over 1 degree, whose
    ### steps are flat to all orders at those ends, so that the product is C-infinity there.
    gamma = 27.094 * mach + 3.31
    gamma0 = 23.43 * mach + 4.651
    beta = 72.65 * mach + 10.74
    beta0 = -34.19 * mach - 13.82
    q = 1 - ((alpha_deg - gamma0) / gamma) ** 2
    inside = q > 0
    ellipse = 10 ** (
        (np.where(inside, np.where(inside, q, 1) ** 0.5, 0) * beta + beta0) / 10
    )
    above = _smoothstep((alpha_deg - (gamma0 + gamma)) / _REGIME_BLEND_DEG + 1)
    K2_minus_K1_energy = _smoothstep(
        (alpha_deg - (gamma0 - gamma)) / _REGIME_BLEND_DEG
    ) * ((1 - above) * ellipse + above * 10**-1.2)
    log10_St_suction_over_St2 = np.log10(St_suction) - log10_St2
    separation_attached = (
        displacement_thickness_suction
        * scale
        * directivity_high
        * 10 ** ((_B(log10_St_suction_over_St2, reynolds_number) + K1) / 10)
        * K2_minus_K1_energy
    )
    separation_stalled = (
        displacement_thickness_suction
        * scale
        * directivity_low
        * 10 ** ((_A(log10_St_suction_over_St2, 3 * reynolds_number) + K1) / 10)
        * K2_minus_K1_energy
    )
    stalled = _smoothstep((alpha_deg - alpha0_deg) / _REGIME_BLEND_DEG + 1)
    mean_squares = {
        "pressure_side": (1 - stalled) * pressure,
        "suction_side": (1 - stalled) * suction,
        "separation": (1 - stalled) * separation_attached
        + stalled * separation_stalled,
    }

    ### Laminar boundary layer, vortex shedding: eqs. 53 to 60
    if not tripped:
        log10_St_peak = _log10_St1_prime(reynolds_number) - 0.04 * alpha_deg
        mean_squares["laminar_vortex_shedding"] = (
            boundary_layer_thickness_pressure
            * scale
            * directivity_high
            * 10
            ** (
                (
                    _G1(
                        np.log10(
                            frequency * boundary_layer_thickness_pressure / velocity
                        )
                        - log10_St_peak
                    )
                    + _G2(np.log10(reynolds_number) - _log10_Rc0(alpha_deg))
                    + 171.04
                    - 3.03 * alpha_deg
                )
                / 10
            )
        )

    ### Tip vortex, rounded tip: eqs. 61 to 65
    if tip_alpha_deg is not None:
        vortex_size = 0.008 * tip_alpha_deg * chord
        mach_max = (1 + 0.036 * tip_alpha_deg) * mach
        St_tip = frequency * vortex_size / (mach_max * speed_of_sound)
        mean_squares["tip_vortex"] = (
            mach**2
            * mach_max**3
            * vortex_size**2
            * directivity_high
            / distance**2
            * 10 ** ((126 - 30.5 * (np.log10(St_tip) + 0.3) ** 2) / 10)
        )

    ### Blunt trailing edge, vortex shedding: eqs. 70 to 82
    if trailing_edge_thickness is not None:
        x = np.log10(
            2
            * trailing_edge_thickness
            / (displacement_thickness_pressure + displacement_thickness_suction)
        )
        eta = np.log10(
            frequency * trailing_edge_thickness / velocity
        ) - _log10_St3_peak(x, trailing_edge_angle_deg)
        mean_squares["bluntness"] = (
            trailing_edge_thickness
            * mach**0.5
            * scale
            * directivity_high
            * 10
            ** (
                (_G4(x, trailing_edge_angle_deg) + _G5(eta, x, trailing_edge_angle_deg))
                / 10
            )
        )

    mean_squares["total"] = sum(mean_squares.values())
    with onp.errstate(
        divide="ignore"
    ):  # A mechanism that is absent, as past stall, is at -inf dB
        return {key: 10 * np.log10(value) for key, value in mean_squares.items()}


def naca0012_boundary_layer_thicknesses(
    reynolds_number: ArrayLike,
    alpha_deg: ArrayLike,
    *,
    chord: ArrayLike,
    tripped: bool,
) -> dict[str, Vectorizable]:
    """
    Compute BPM's correlations of the boundary layers at the trailing edge of a NACA 0012 (RP-1218, eqs. 2 to 16).

    These are fits to hot-wire measurements on BPM's models (2.5 to 30.5 cm chord, alpha* from 0 to 25 degrees), in
    smooth forms (see the docstring of this module). With `airfoil_self_noise()`, they give BPM's own predictions. A
    tripped boundary layer is BPM's heavy trip (grit from the leading edge to 20% of the chord).

    Parameters
    ----------
    reynolds_number : ArrayLike
        The chord Reynolds number.
    alpha_deg : ArrayLike
        The effective angle of attack alpha* [deg], positive.
    chord : ArrayLike
        The chord [m].
    tripped : bool
        Whether the boundary layers are tripped. If False, they are BPM's natural transition.

    Returns
    -------
    dict[str, Vectorizable]
        The keywords of `airfoil_self_noise()`, in meters: "displacement_thickness_pressure",
        "displacement_thickness_suction" and "boundary_layer_thickness_pressure".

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
        log10_suction = _joined(
            alpha_deg,
            [
                0.0679 * alpha_deg,
                np.log10(0.381) + 0.1516 * alpha_deg,
                np.log10(14.296) + 0.0258 * alpha_deg,
            ],
            [5.0, 12.5],
            _WIDTHS["delta_star_suction_tripped"],
        )
    else:
        log10_delta0 = 1.6569 - 0.9045 * x + 0.0596 * x**2
        log10_delta_star0 = 3.0187 - 1.5397 * x + 0.1059 * x**2
        log10_suction = _joined(
            alpha_deg,
            [
                0.0679 * alpha_deg,
                np.log10(0.0162) + 0.3066 * alpha_deg,
                np.log10(52.42) + 0.0258 * alpha_deg,
            ],
            [7.5, 12.5],
            _WIDTHS["delta_star_suction_untripped"],
        )
    return {
        "displacement_thickness_pressure": chord
        * 10 ** (log10_delta_star0 - 0.0432 * alpha_deg + 0.00113 * alpha_deg**2),
        "displacement_thickness_suction": chord
        * 10 ** (log10_delta_star0 + log10_suction),
        "boundary_layer_thickness_pressure": chord
        * 10 ** (log10_delta0 - 0.04175 * alpha_deg + 0.00106 * alpha_deg**2),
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
    ratio = np.expand_dims(np.adopt(frequency), -1) / np.adopt(band_centers)
    return 1 / (1 + (quality * (ratio - 1 / ratio)) ** (2 * order))
