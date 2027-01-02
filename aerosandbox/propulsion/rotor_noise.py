"""
Noise of propellers and rotors, tonal and broadband, from a blade element momentum analysis.

Experimental: its names, arguments and results may change in any 5.x release.
"""

import math
from typing import Any

import numpy as onp

from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _without_default_transition
from aerosandbox.common import ExplicitAnalysis, _are_known_to_be_equal, _as_vector_array, _shape_of_vectors
from aerosandbox.library.aeroacoustics import (
    _airfoil_self_noise,
    _blended_sin_phi_squared,
    _directivities_from_direction,
    a_weighting_dB,
    third_octave_band_centers,
    third_octave_band_weights,
)
from aerosandbox.numpy.typing import Array, ArrayLike
from aerosandbox.propulsion.blade_element_momentum import BladeElementMomentum
import aerosandbox.numpy as np

# Gauss-Legendre points for the integral of the thickness along the chord, in an angle u with x/c = (1 - cos(u)) / 2,
# where the thickness of a round leading edge is smooth. With 24, the thickness noise of a NACA 4412 and of a Clark Y
# (from their coordinates, which `local_thickness()` joins by straight lines) changes by less than 0.01 dB from 24 to 96
# points (in `test_rotor_noise.py`), and their area is within 0.01% of that of the polygon of their coordinates (0.1% for
# an Eppler 63, a thin cambered plate).
_CHORDWISE_RESOLUTION = 24

_REFERENCE_PRESSURE = 20e-6  # [Pa]

# Azimuths of a blade at which the sharp factor of the broadband directivity, sin(Phi_e)^2, is sampled for its
# projection on the trigonometric polynomials that `azimuth_resolution` resolves (see `RotorNoise._broadband()`): the
# greater of these two, the second per azimuth, so that the error keeps falling with `azimuth_resolution` (these samples
# are of the direction alone, which is cheap). With 16 azimuths, on the two rotors and the observers of the study in
# `azimuth_resolution`'s description, the worst band errs by 0.020 dB with 256 samples, 0.010 with 512, 0.0086 with
# 1,024 and 2,048 (then the 16 azimuths decide), against 4,096.
_DIRECTIVITY_AZIMUTH_RESOLUTION = 1024
_DIRECTIVITY_OVERSAMPLING = 64


def _bessel(order: ArrayLike, x: Array, y: Array) -> tuple[Array, Array]:
    """
    Return the real and imaginary parts of B_n = 1 / (2 pi) * (integral of exp(i (n t - x cos(t) - y sin(t))) over a
    period), for integer orders n >= 1, in any array library and in `Opti`, with exact derivatives.

    With x = z cos(phi) and y = z sin(phi), B_n = (-i)^n exp(i n phi) J_n(z), where J_n is the Bessel function of the
    first kind. So |B_n| = |J_n(z)|, and with y = 0, B_n = (-i)^n J_n(x). In terms of x and y, B_n has no kink where z =
    sqrt(x^2 + y^2) is zero, as it is a sum of smooth functions of x and y: it is C-infinity there.

    This is the trapezoid rule with N points. As the integrand is periodic, the rule gives B_n plus aliases of the orders
    kN - n and kN + n for k >= 1, each at most (z / 2)^j / j! in size, of order j. N is n plus the smallest count j for
    which this bound, at z = n and for j - 1 (which bounds the derivative too), is below the machine epsilon of double
    precision. So, N depends on the largest order alone, and the result is B_n to rounding for z <= n.

    Parameters
    ----------
    order : ArrayLike
        The orders n, integers of at least 1. They broadcast with `x` and `y`.
    x, y : Array
        The two components of the argument, with sqrt(x^2 + y^2) from 0 to n. Beyond n (supersonic sources), the error
        is larger.

    Returns
    -------
    tuple[Array, Array]
        The real and the imaginary parts of B_n, in the shape that `order`, `x` and `y` broadcast to.
    """
    order = onp.asarray(order)
    n_max = max(int(onp.max(order)), 1)
    extra = 1
    while extra * math.log(n_max / 2) - math.lgamma(extra + 1) >= -53 * math.log(2):
        extra += 1
    n_points = n_max + extra + 1
    t = 2 * onp.pi * onp.arange(n_points) / n_points

    def with_points(a):  # A last axis for the points
        return np.reshape(a, (*np.shape(a), 1))

    angle = (
        order[..., None] * t - with_points(x) * onp.cos(t) - with_points(y) * onp.sin(t)
    )
    return (
        np.sum(np.cos(angle), axis=-1) / n_points,
        np.sum(np.sin(angle), axis=-1) / n_points,
    )


def _zero_lift_angle_deg(airfoil) -> Array:
    """
    Return the angle of attack of zero lift of an airfoil by thin-airfoil theory [deg], from its camber line z(x):
    alpha_L0 = -1 / pi * (integral from 0 to pi of z / (1 - x) du), with x = (1 - cos(u)) / 2 and z measured from the
    chord line through the camber line's ends (Gauss-Legendre in u, at the points of the thickness). With the
    coordinates of a NACA 4412, -4.06 degrees (-4.15 for its defined mean line).
    """
    u, weights = onp.polynomial.legendre.leggauss(_CHORDWISE_RESOLUTION)
    u = onp.pi / 2 * (u + 1)
    weights = onp.pi / 2 * weights
    x = (1 - onp.cos(u)) / 2
    ends = airfoil.local_camber(x_over_c=onp.array([0.0, 1.0]))
    camber = (
        np.reshape(airfoil.local_camber(x_over_c=x), -1)
        - ends[0] * (1 - x)
        - ends[1] * x
    )
    return np.degrees(-np.sum(weights * camber / (1 - x)) / np.pi)


class RotorNoise(ExplicitAnalysis):
    """
    The noise of a propeller or a rotor at observers in the far field: the tones at the blade passing frequency and its
    harmonics, from the steady loads and the thickness of its blades, and the broadband noise of their boundary layers
    and tips, in 1/3-octave bands, with overall and A-weighted levels.

    Experimental: its names, arguments and results may change in any 5.x release.

    Tones
    -----

    This is Hanson's helicoidal-surface theory, in the frequency domain:

    * Hanson, "Helicoidal Surface Theory for Harmonic Noise of Propellers in the Far Field", AIAA Journal 18(10),
      1980. https://doi.org/10.2514/3.50873

    * Magliozzi, Hanson and Amiet, "Propeller and Propfan Noise", Chapter 1 of "Aeroacoustics of Flight Vehicles",
      NASA RP-1258, Vol. 1, 1991. https://ntrs.nasa.gov/citations/19920001380

    The loads come from `BladeElementMomentum`: its thrust and torque per length of the blade at each station, as
    forces at the quarter chord, and the section's pitching moment about it, as a couple. Together, these give the
    noise of the load along the chord to first order in its spread, wherever its center of pressure is. For a single
    station without moment in hover, the loading noise is Gutin's (1936, NACA TM 1195), and in forward flight, that of
    Garrick and Watkins (NACA Report 1198, 1954). The thickness noise integrates the local thickness of each station's
    airfoil along the chord, with the phase of each point. In terms of the blades' thrust T', torque Q' and pitching
    moment M' per length, chord c and thickness t(x) along the chord, at radius r', the m-th harmonic is:

        p_m = sqrt(2) * | i mB^2 / (4 pi r Dp) * integral of e^(-i k_x / 4) [(Omega / c0) T' cos(theta) / Dp - Q' / r'^2
                              - i k_x M' / (c W) ((Omega / c0) Omega r' cos(theta) / Dp - Vx / r')] J_mB dr'
                          - rho mB^3 Omega^2 / (4 pi r Dp^3) * integral of [integral of t(x) e^(i k_x x / c) dx] J_mB dr' |

    with B blades turning at Omega [rad/s], the Bessel function J_mB of argument mB Omega r' sin(theta) / (c0 Dp), and
    k_x = mB Omega c / (W Dp), where W^2 = Vx^2 + Omega^2 r'^2 and x is measured from mid-chord, towards the trailing
    edge. Here r and theta are the distance and the angle from the propeller's axis (forwards) at which the sound was
    emitted, and Dp = 1 - Mx cos(theta), with the flight Mach number Mx = Vx / c0. The couple is made of forces normal
    to the helix that the blade follows, so it has a thrust of Omega r' / W and a torque of -Vx r' / W per unit force.
    The integrals are sums over the stations of `BladeElementMomentum`.

    Broadband noise
    ---------------
    Each station of each blade is an airfoil section of BPM's model (`aerosandbox.library.aeroacoustics
    .airfoil_self_noise()`, NASA RP-1218): turbulent-boundary-layer trailing-edge noise of both sides, separation noise,
    the tip vortex at the last station, and the bluntness of the trailing edge, from its thickness and angle
    (`Airfoil.TE_thickness` and `TE_angle_deg()`, interpolated between the cross-sections; zero thickness gives none,
    smoothly). `TE_angle_deg()` is the angle between the last panels, defined differently from BPM's Psi: it reads
    about 2 degrees more on NACA sections (16.0 on the NACA 0012, whose Psi is BPM's 14); past BPM's measured 0 to 14
    degrees, its bluntness noise is extrapolated. Its
    inputs are the station's chord, its width as the span, the local speed W of `BladeElementMomentum` (with the induced
    velocities: the air near the blade moves), and each side's displacement thickness H theta at the trailing edge from
    NeuralFoil at the station's angle of attack, Reynolds and Mach numbers, with the analysis's n_crit, xtr and model
    size. The boundary layers are taken as turbulent at the trailing edge (BPM's "tripped"), as in Zawodny et al.'s
    predictions with BPM, so laminar vortex shedding is left out, and the boundary layer thickness that only it uses
    does not matter. NeuralFoil predicts otherwise on small rotors: on a NACA 4412 at Reynolds numbers of 13,000 to
    100,000, the pressure side is laminar to the trailing edge, and the suction side separates laminar up to about
    30,000. BPM's laminar vortex shedding (`tripped=False`) changes the Zawodny case below by less than 0.1 dB, as its
    form gives little at these angles and Reynolds numbers.

    BPM's angle of attack is the section's angle from zero lift, alpha - alpha_L0, with alpha_L0 from thin-airfoil
    theory of the airfoil's camber line, once per airfoil (-4.06 degrees for a NACA 4412): geometric, smooth, equal to
    CL / (2 pi) in attached thin-airfoil flow, and still rising past stall. On strongly cambered sections at low Reynolds
    numbers, thin-airfoil theory overestimates |alpha_L0| by up to about 4 degrees (E63: -8.3 against NeuralFoil's -4.4;
    S1223: -14.4 against -9.8), which pushes more stations into stall. BPM was fitted to the symmetric NACA 0012,
    for which it is the geometric angle. On small rotors such as Zawodny's, BPM's stall model shapes the result: at
    3600, 4200 and 4800 rpm, 23, 21 and 19 of its 34 stations are within 0.5 degree of BPM's stall angle alpha*_0 (5 to
    9 degrees at these Mach numbers) or past it, which gives a warning; there, separation noise replaces the trailing-
    edge noise of attached flow. Against the measurements below, the geometric angle gives 11 to 13 such stations, and
    CL / (2 pi), which falls again past the maximum lift, 19 to 21; their broadband spectra are 2.4 and 2.8 dB higher on
    average (RMS errors 8.9 and 9.0 dB, against 14.2), their overall levels 1.8 and 0.8 dB lower, and their A-weighted
    levels 2.3 and 1.1 dB lower.

    The observer is placed in each section's axes (RP-1218's: from its trailing edge, along the chord downstream, along
    the radius, and normal to the chord towards the suction side) when the sound it hears left the section, at
    `azimuth_resolution` azimuths of the blade, equally spaced (the periodic trapezoid rule over a revolution); BPM gets
    the distance and the direction of the sound in these axes. Where an observer passes near a section's chord line, the
    directivity's factor sin(Phi_e)^2 changes within about a degree of azimuth, which no affordable number of equal
    steps resolves; the integrand is the product of that factor and of smooth ones, so the factor is replaced by its
    projection on the trigonometric polynomials that the azimuths resolve (of order `azimuth_resolution` / 2), computed
    from the direction alone at many more azimuths: the sum over the azimuths is then the integral of that factor times
    the trigonometric interpolant of the smooth ones (product integration), whose error is only that of the smooth
    factors. It is a linear filter, so the result stays C-infinity, with exact derivatives. The sections move through the air, so the band that an
    observer hears at a frequency f comes from the band at f d, with d = (1 - M_r) / (1 - M_o), the Mach numbers M_r of
    the section (from its motion, without the induced velocities: the air far away is at rest) and M_o of the observer
    towards the observer; and the band mean squares are weighted by d, the observer's time per time of the source (so
    spectral densities by d^2; codes in Amiet's form, which weight densities by omega_e / omega, differ by one factor of
    d at each azimuth). Mean squares add over mechanisms, stations, azimuths and blades. The tones go into the bands by
    the weights of ANSI S1.11's band filters; the overall level is the sum of the bands' broadband mean squares (so it
    counts broadband noise only within `band_frequencies`) and of the tones' (at any frequency), and the A-weighted
    level weights each band at its centre and each tone at its own frequency (IEC 61672-1).

    Smoothness: this composition adds no blends of its own. BPM's high-frequency directivity, (1 - n_x) sin(Phi_e)^2
    in the section's axes with sin(Phi_e)^2 = n_z^2 / (n_y^2 + n_z^2), has no limit on the chord line, ahead of the
    leading edge and behind the trailing edge, and that line moves with the twist; `airfoil_self_noise()` blends
    sin(Phi_e)^2 with its mean over Phi_e, 1/2, within 1 degree of the line, by a C-infinity step: a choice, for Peter's
    rule that results be C^1. It is BPM's form exactly outside that cone, and the mean over Phi_e on the line itself.
    Within BPM's model, its regime switches (the sides' roles at zero angle, the stall) are blended over
    1 degree of the angle of attack, also a choice: exactly BPM's outside that degree, and a blend of BPM's two regimes
    inside it (of their inputs at zero angle); its continuous joins are within 0.1 dB of the published pieces. See
    `airfoil_self_noise()`.

    Assumptions and limits
    ----------------------
    * The observers move with the propeller, as in a wind tunnel, or as a microphone on the airplane, so the tones have
      no Doppler shift. Their positions are in the same axes as the propeller's `xyz_c` and `xyz_normal` (geometry axes).

    * Far field: the observers are much farther away than the propeller's radius and than a wavelength / (2 pi). At 13
      radii and a wavelength of 1.5 times the distance, the dipole's near field is about 0.2 dB.

    * Only the steady loads of axial flow: no tones from inflow distortion, edgewise flight, or the airframe's wakes,
      and no broadband noise from turbulence that the rotor ingests. On a small rotor, these can be as loud as the
      tones above the first few harmonics.

    * Subsonic helical tip speeds (no quadrupoles, no shocks). Blades without sweep and lean, as `Propeller` has none.

    * Several propellers add their mean square pressures (no coherence). No ground reflection.

    * On the propeller's axis, the steady loads give no tones: their mean square is zero, and their SPL is -inf. The mean
      squares are smooth functions of the position (C-infinity, also on the axis, as the Bessel functions take the two
      coordinates of the observer in the propeller's disk, not its distance from the axis) and of all other inputs.

    * Compared with the measurements of Zawodny, Boyd and Burley (NASA, 2016) of an APC 11x4.7 SF rotor in hover (2
      blades, at 3600, 4200 and 4800 rpm, at 1.9 m, from 45 degrees below to 45 degrees above its plane), with its
      geometry from the UIUC Propeller Database as NACA 4412 blades, the blade passing tone is 1.2 dB too low on average,
      from 3.5 dB too low to 0.2 dB too high at each point. The thrust of `BladeElementMomentum` is 17 to 19% lower than
      measured, at Reynolds numbers of 13,000 to 100,000, with a NACA 4412 in place of the unknown airfoils; with the
      loads scaled to the measured thrust, the tone is 0.2 dB too low on average, from 2.7 dB too low to 1.2 dB too
      high. The largest errors are at 45 degrees above the plane, upstream, where the noise of the thrust and that of the
      torque partly cancel. See `studies/RotorTonalNoise`.

      The broadband spectrum 45 degrees below the plane (630 Hz to 31.5 kHz, of the paper's broadband-extracted signal)
      is 9.3 dB too low on average (RMS 14.2 dB, from -32.1 to +7.7 dB): 1.1 dB too high from 3.15 to 12.5 kHz, around
      its peak; 20.4 dB too low below 2 kHz, where the paper notes tonal content left in the extracted signal, and where
      turbulence ingested from the chamber's recirculation and the motor's broadband noise, which are not modelled, may
      add; and 12.0 dB too low from 16 kHz, where laminar trailing edges (above) and the blades' real trailing edges are
      candidates. The overall levels, with the motor's noise in the measurements, are 2.4 dB too low on average (from
      -4.4 to +0.7 dB), and the A-weighted ones 3.1 dB too low (from -7.6 to +2.3 dB).

    Examples
    --------
    The tones of a drone's rotor in hover, at 2 m below it and 1 m to the side, and at 2 m from it in its plane:

    >>> import aerosandbox as asb
    >>> import aerosandbox.tools.units as u
    >>>
    >>> rotor = asb.Propeller.from_diameter_and_pitch(
    ...     diameter=11 * u.inch,
    ...     pitch=4.7 * u.inch,
    ...     xyz_normal=[0, 0, 1],  # Thrust upwards
    ... )
    >>> analysis = asb.BladeElementMomentum(
    ...     propeller=rotor,
    ...     op_point=asb.OperatingPoint(velocity=0),
    ...     rpm=4800,
    ... )
    >>> noise = asb.RotorNoise(
    ...     analysis=analysis,
    ...     observer_positions=np.array([[1, 0, -2], [2, 0, 0]]),
    ... ).run()
    >>> noise["tone_frequency"]  # 160, 320, 480 Hz...
    >>> noise["tone_SPL"]  # One row per observer, one column per harmonic [dB]
    >>> noise["tonal_OASPL"]  # The overall level of the tones at each observer [dB]

    Inside an optimization problem, pass the results of the analysis as well, so that it runs only once:

    >>> opti = asb.Opti()
    >>> rpm = opti.variable(init_guess=5000, lower=1000)
    >>> analysis = asb.BladeElementMomentum(
    ...     propeller=rotor, op_point=asb.OperatingPoint(velocity=0), rpm=rpm, opti=opti
    ... )
    >>> aero = analysis.run()
    >>> noise = asb.RotorNoise(analysis=analysis, analysis_results=aero, observer_positions=np.array([[2, 0, -1]])).run()
    >>> opti.subject_to(aero["thrust"] >= 3)
    >>> opti.minimize(noise["tonal_OASPL"][0])
    >>> sol = opti.solve()
    """

    # Counts, which fix the layout of the model
    _decides_the_model = ("n_harmonics", "azimuth_resolution")

    def __init__(
        self,
        analysis: BladeElementMomentum,
        observer_positions: ArrayLike,
        *,
        n_harmonics: int = 10,
        broadband: bool = True,
        azimuth_resolution: int = 16,
        band_frequencies: ArrayLike | None = None,
        analysis_results: dict[str, Any] | None = None,
    ):
        """
        Set up a tonal noise analysis.

        Use `run()` to get its results.

        Parameters
        ----------
        analysis : BladeElementMomentum
            The analysis of the propeller, which gives its geometry, operating point and loads. With arrays of operating
            points or rpm, the axes of that batch come first in each result, as in the results of the analysis. Its airfoils must give a pitching
            moment ("CM"), as NeuralFoil does; otherwise, the results are NaN.
        observer_positions : ArrayLike
            Positions of the observers (microphones), an array of shape (..., 3) [m], such as (n, 3) for n of them; one
            position, of shape (3,), gives results without an axis of observers. In the same axes as the propeller's
            `xyz_c` and `xyz_normal`, usually geometry axes. They move with the propeller.
        n_harmonics : int
            Number of harmonics of the blade passing frequency to compute, from the first. With subsonic tips, the steady
            loads give tones that fall fast with the harmonic: with 10, the overall level of the tones is within 0.01 dB
            of that with 40 for tip Mach numbers up to 0.7 (in `test_rotor_noise.py`). With 2 blades, it is within 0.13 dB
            at 0.8, and 0.5 dB at 0.85, in hover and at a flight Mach number of 0.09. With more blades, the error is
            smaller.
        broadband : bool
            Whether to compute the broadband noise and the bands. Without, `run()` gives only the tones, much faster.
        azimuth_resolution : int
            Number of azimuths of a blade, over a revolution, at which the broadband noise is computed (the periodic
            trapezoid rule, with the sharp factor of the directivity integrated exactly: see above). On two rotors (the
            0.28 m one of the tests, twist 27 to 7 degrees, at 5000 rpm, and Zawodny et al.'s APC 11x4.7 with NACA 4412
            sections, 22 to 4 degrees, at 4800 rpm) in hover, and at 15 m/s and 6000 rpm, at observers 1.9 m away from
            2 degrees below the least twist to 2 above the greatest, every 0.25 degree, against 4,096 azimuths, the worst
            band within 30 dB of the peak errs by 0.089 dB with 8, 0.021 with 12, and 0.0086 with 16; the overall level
            by 0.0017, 0.0009 and 0.0003 dB. At the worst elevations of three of those cases, against 8,192 azimuths,
            it keeps falling: 0.0074 dB with 16, 0.0011 with 24, 0.0004 with 32, 0.00005 with 48, 0.00002 with 64, and
            below 0.000005 from 96. At tip Mach 0.69 (the 0.28 m rotor at 16,000 rpm), in hover and at 60 m/s, the
            worst band errs by at most 0.0006 dB with 16, against 2,048.
        band_frequencies : ArrayLike | None
            The centre frequencies of the 1/3-octave bands [Hz]. By default, those from 20 Hz to 20 kHz, the audible range:
            `third_octave_band_centers(20, 20000)` of `aerosandbox.library.aeroacoustics`.
        analysis_results : dict[str, Any] | None
            The results of `analysis.run()`, if you have them already. Otherwise, `run()` runs the analysis. In an
            optimization, pass them, since each run adds the unknowns of the analysis to the problem again.
        """
        self.analysis = analysis
        self.observer_positions = observer_positions
        self.n_harmonics = n_harmonics
        self.broadband = broadband
        self.azimuth_resolution = azimuth_resolution
        self.band_frequencies = (
            third_octave_band_centers(20, 20000)
            if band_frequencies is None
            else band_frequencies
        )
        self.analysis_results = analysis_results

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n\t"
            f"analysis={self.analysis}\n\t"
            f"observer_positions={self.observer_positions}\n\t"
            f"n_harmonics={self.n_harmonics}\n)"
        )

    def run(self) -> dict[str, Any]:
        """
        Run the analysis.

        Returns
        -------
        dict[str, Any]
            A dictionary. Where the analysis has a batch of operating points, the axes of that batch come first in each
            result but "band_frequency", as in the results of the analysis, such as (n_points, n_observers, n_harmonics);
            the axes of the observers are those of `observer_positions` without its last one:

            - "tone_frequency" : frequency of each harmonic, m B rpm / 60 [Hz]. Shape (n_harmonics,).
            - "tone_mean_square" : mean square pressure of each tone, its rms pressure squared [Pa^2]. Shape
              (n_observers, n_harmonics). Those of other sources, such as other propellers, add to it.
            - "tone_mean_square_loading", "tone_mean_square_thickness" : the same, of the loads alone and of the thickness
              alone [Pa^2]. They have a phase between them, so they do not add up to that of the tone.
            - "tone_SPL" : sound pressure level of each tone [dB re 20 micropascals]. Shape (n_observers, n_harmonics).
              In single precision, quiet tones keep fewer digits: a level 35 dB below the loudest tone errs by some
              0.03 dB, one 70 dB below it by up to 1 dB, and near the axis, where all tones are quiet, "tonal_OASPL"
              by some 0.06 dB (a 10-inch propeller, 3 m ahead and 0.2 m off its axis). "OASPL" and "dBA", with
              the broadband noise, hold to about 1e-5 dB.
            - "tonal_OASPL" : the overall level of these tones, from the sum of their mean squares [dB re 20
              micropascals]. Shape (n_observers,).
            - "band_frequency" : the centre frequencies of the bands [Hz]. Shape (n_bands,).
            - "broadband_mean_square", "broadband_SPL" : the broadband noise in each band [Pa^2, and dB re 20
              micropascals]. Shape (n_observers, n_bands).
            - "band_mean_square", "band_SPL" : the same, of the broadband noise and the tones [Pa^2, and dB].
            - "OASPL" : the overall level of the bands' broadband noise and of the tones [dB re 20 micropascals]. Shape
              (n_observers,).
            - "dBA" : the same, A-weighted [dBA].

            The levels are -inf where the mean squares are zero, as for the tones on the axis, with derivatives that are
            NaN there: differentiate the mean squares, or constrain them.
        """
        analysis = self.analysis
        propeller = analysis.propeller
        results = (
            analysis.run() if self.analysis_results is None else self.analysis_results
        )
        n_blades = propeller.n_blades

        ##### Stations along the blade, with one column per operating point
        interpolate, difference = analysis._station_matrices()
        n_stations = len(interpolate)
        batch_shape = np.shape(results["thrust"])

        def results_at_stations(key):  # One row per station, one column per point
            return np.transpose(np.reshape(results[key], (-1, n_stations)))

        thrust_per_length = results_at_stations("thrust_per_length")
        torque_per_length = results_at_stations("torque_per_length")
        n_points = np.shape(thrust_per_length)[1]

        def as_stations(x):  # Axes: observer, harmonic, station, point
            return np.reshape(x, (1, 1, n_stations, -1))

        def as_points(x):
            return np.reshape(
                np.ones((1, n_points)) * np.reshape(x, (1, -1)), (1, 1, 1, n_points)
            )

        radii = np.reshape(np.array([xsec.radius for xsec in propeller.xsecs]), (-1, 1))
        r = as_stations(np.reshape(results["r"], (-1, 1)))
        dr = as_stations(difference @ radii)
        chord = as_stations(np.reshape(results["chord"], (-1, 1)))
        thrust_per_length = as_stations(thrust_per_length)
        torque_per_length = as_stations(torque_per_length)

        atmosphere = analysis.op_point.atmosphere
        omega = as_points(analysis.rpm * (2 * np.pi / 60))
        Vx = as_points(analysis._axial_velocity())
        speed_of_sound = as_points(atmosphere.speed_of_sound())
        density = as_points(atmosphere.density())
        Mx = Vx / speed_of_sound

        ##### Where the sound that reaches each observer was emitted, relative to the propeller's hub
        observers = _as_vector_array(self.observer_positions, "observer_positions", rows_in_version_4=False)
        positions = np.reshape(observers, (-1, 3)) - np.reshape(
            np.array(propeller.xyz_c), (1, 3)
        )
        normal = propeller.xyz_normal / np.linalg.norm(propeller.xyz_normal)
        # Two directions in the propeller's disk. Any pair gives the same results. Here, from the axis of the geometry
        # that is farthest from the normal (by its value, which is fixed).
        reference = onp.eye(3)[onp.argmin(onp.abs(onp.ravel(np.get_value(normal))))]
        first = reference - (reference @ normal) * normal
        first = first / np.linalg.norm(first)  # At least sqrt(2/3) before
        second = np.cross(normal, first)

        def as_observers(a):
            return np.reshape(a, (-1, 1, 1, 1))

        x = as_observers(positions @ normal)  # Along the axis, forwards
        # In the disk: two coordinates, as the distance from the axis would have a kink on it
        y1 = as_observers(positions @ first)
        y2 = as_observers(positions @ second)

        S0 = (x**2 + (1 - Mx**2) * (y1**2 + y2**2)) ** 0.5  # Zero only at the hub
        distance = (Mx * x + S0) / (1 - Mx**2)
        doppler = S0 / distance  # 1 - Mx cos(theta)
        cos_theta = (x + Mx * distance) / distance

        ##### The harmonics
        harmonic = onp.arange(1, self.n_harmonics + 1).reshape(1, -1, 1, 1)
        order = harmonic * n_blades
        # The argument of the Bessel functions is mB Omega r' sin(theta) / (c0 Dp), with y / distance for sin(theta)
        scale = order * omega * r / (speed_of_sound * doppler * distance)
        bessel_real, bessel_imaginary = _bessel(order, scale * y1, scale * y2)

        # The chordwise wavenumber, along the helix that the blade follows, with the speed W of the blade in the air
        helical_speed = (Vx**2 + (omega * r) ** 2) ** 0.5
        k_x = order * omega * chord / (helical_speed * doppler)

        # Loading: thrust and torque at the quarter chord, and the pitching moment M' about it, as a couple of forces
        # normal to the helix there. A force F at x/c gives F e^(i k_x (x/c - 1/2)); the couple, -i k_x M' / c
        # e^(-i k_x / 4), as the limit of two opposite forces close together. Together, they are the chordwise load
        # to first order in k_x times its spread, for any center of pressure, also where the lift is zero.
        prefactor = harmonic * n_blades**2 / (4 * np.pi * distance * doppler)
        force = prefactor * (
            omega / speed_of_sound * thrust_per_length * cos_theta / doppler
            - torque_per_length / r**2
        )
        # A unit force normal to the helix has a thrust of Omega r / W and a torque of -Vx r / W
        moment_over_chord = as_stations(
            0.5 * results_at_stations("velocity") ** 2 * results_at_stations("CM")
        ) * (density * chord)
        couple = (
            prefactor
            * moment_over_chord
            / helical_speed
            * (omega**2 * r / speed_of_sound * cos_theta / doppler - Vx / r)
        )
        cos_shift, sin_shift = np.cos(k_x / 4), np.sin(k_x / 4)  # Of the quarter chord
        loading_at_station_real = force * cos_shift - k_x * couple * sin_shift
        loading_at_station_imaginary = -force * sin_shift - k_x * couple * cos_shift
        loading_real = np.sum(
            (
                loading_at_station_real * bessel_real
                - loading_at_station_imaginary * bessel_imaginary
            )
            * dr,
            axis=2,
        )
        loading_imaginary = np.sum(
            (
                loading_at_station_real * bessel_imaginary
                + loading_at_station_imaginary * bessel_real
            )
            * dr,
            axis=2,
        )

        # Thickness: the airfoil's thickness along the chord, at Gauss points in u, with x/c = (1 - cos(u)) / 2
        u, weights = onp.polynomial.legendre.leggauss(_CHORDWISE_RESOLUTION)
        u = onp.pi / 2 * (u + 1)
        weights = onp.pi / 2 * weights * onp.sin(u) / 2  # Times dx/du
        thickness = interpolate @ np.stack(
            [
                np.reshape(
                    xsec.airfoil.local_thickness(x_over_c=(1 - onp.cos(u)) / 2), -1
                )
                for xsec in propeller.xsecs
            ]
        )
        thickness = np.reshape(thickness * weights, (1, 1, n_stations, 1, -1))
        # From mid-chord, towards the trailing edge
        phase = k_x[..., None] * (-onp.cos(u) / 2)
        factor = (
            -density
            * harmonic**2
            * n_blades**3
            * omega**2
            / (4 * np.pi * distance * doppler**3)
            * chord**2
            * dr
        )
        spectrum_real = np.sum(thickness * np.cos(phase), axis=-1)
        spectrum_imaginary = np.sum(thickness * np.sin(phase), axis=-1)
        thickness_real = np.sum(
            factor
            * (spectrum_real * bessel_real - spectrum_imaginary * bessel_imaginary),
            axis=2,
        )
        thickness_imaginary = np.sum(
            factor
            * (spectrum_real * bessel_imaginary + spectrum_imaginary * bessel_real),
            axis=2,
        )

        ##### Levels. The loading noise is i times its sum.
        mean_square = 2 * (
            (thickness_real - loading_imaginary) ** 2
            + (thickness_imaginary + loading_real) ** 2
        )
        mean_square_loading = 2 * (loading_real**2 + loading_imaginary**2)
        mean_square_thickness = 2 * (thickness_real**2 + thickness_imaginary**2)
        frequency = (
            np.reshape(harmonic, (-1, 1))
            * n_blades
            * np.reshape(omega, (1, -1))
            / (2 * np.pi)
        )

        # The axes of the points first, in the shape of the batch of the analysis (none for one point), and then those of
        # the observers, in the shape of `observer_positions` without its last axis (none for one observer)
        observer_shape = _shape_of_vectors(self.observer_positions)

        def finalize(x, observers=True):
            x = np.moveaxis(x, -1, 0)
            own = np.shape(x)[2:] if observers else np.shape(x)[1:]
            return np.reshape(x, (*batch_shape, *(observer_shape if observers else ()), *own))

        def level(x):
            return finalize(10 * np.log10(x / _REFERENCE_PRESSURE**2))

        tonal = {
            "tone_frequency": finalize(frequency, observers=False),
            "tone_mean_square": finalize(mean_square),
            "tone_mean_square_loading": finalize(mean_square_loading),
            "tone_mean_square_thickness": finalize(mean_square_thickness),
            "tone_SPL": level(mean_square),
            "tonal_OASPL": level(np.sum(mean_square, axis=1)),
        }
        if not self.broadband:
            return tonal

        ##### Broadband noise, and the bands
        bands = np.reshape(np.array(self.band_frequencies), -1)
        broadband = self._broadband(
            results=results,
            results_at_stations=results_at_stations,
            interpolate=interpolate,
            dr=dr,
            observer=(x, y1, y2),
            omega=omega,
            Mx=Mx,
            speed_of_sound=speed_of_sound,
            bands=bands,
        )  # Axes: observer, band, point
        tones = np.reshape(
            mean_square, (*np.shape(mean_square), 1)
        )  # A last axis for the bands
        weights = third_octave_band_weights(
            np.reshape(frequency, (1, *np.shape(frequency))), bands
        )
        band_mean_square = broadband + np.transpose(
            np.sum(tones * weights, axis=1), (0, 2, 1)
        )
        a_weights = 10 ** (a_weighting_dB(bands) / 10)
        a_weighted = np.sum(
            broadband * np.reshape(a_weights, (1, -1, 1)), axis=1
        ) + np.sum(mean_square * 10 ** (a_weighting_dB(frequency) / 10)[None], axis=1)
        overall = np.sum(broadband, axis=1) + np.sum(mean_square, axis=1)
        return {
            "band_frequency": bands,
            "broadband_mean_square": finalize(broadband),
            "broadband_SPL": level(broadband),
            "band_mean_square": finalize(band_mean_square),
            "band_SPL": level(band_mean_square),
            "OASPL": level(overall),
            "dBA": level(a_weighted),
            **tonal,
        }

    def _broadband(
        self,
        *,
        results,
        results_at_stations,
        interpolate,
        dr,
        observer,
        omega,
        Mx,
        speed_of_sound,
        bands,
    ):
        """
        Return the mean-square pressure of the broadband noise in each band [Pa^2], with axes observer, band, point.

        Axes here: observer, band, station, azimuth, point.
        """
        analysis = self.analysis
        propeller = analysis.propeller
        atmosphere = analysis.op_point.atmosphere
        n_stations = len(interpolate)

        def expand(a):  # From the axes (observer, harmonic, station, point) of `run()`
            return np.reshape(a, (np.shape(a)[0], 1, np.shape(a)[2], 1, np.shape(a)[3]))

        def at_stations(key):
            return np.reshape(results_at_stations(key), (1, 1, n_stations, 1, -1))

        x, y1, y2 = (expand(a) for a in observer)
        omega, Mx, speed_of_sound = (expand(a) for a in (omega, Mx, speed_of_sound))
        span = expand(dr)
        r = np.reshape(results["r"], (1, 1, -1, 1, 1))
        chord = np.reshape(results["chord"], (1, 1, -1, 1, 1))
        twist = np.radians(np.reshape(results["twist_deg"], (1, 1, -1, 1, 1)))

        def emission(azimuth):
            """
            The distance [m] and direction, in the disk's and the section's axes, from which the sound reaches the
            observer from the trailing edge of each station, at each azimuth (axis 3) when it left.
            """
            cos_azimuth, sin_azimuth = onp.cos(azimuth), onp.sin(azimuth)
            # The chord, from the leading to the trailing edge, is -(cos(twist) e_phi + sin(twist) e_axis), as the blade
            # moves along e_phi, with e_r = (cos, sin) and e_phi = (-sin, cos) in the disk. The load acts at the quarter
            # chord, on the radius.
            aft = 0.75 * chord * np.cos(twist)
            X_axis = x + 0.75 * chord * np.sin(twist)
            X_1 = y1 - (r * cos_azimuth + aft * sin_azimuth)
            X_2 = y2 - (r * sin_azimuth - aft * cos_azimuth)
            # In the air, the hub moves forwards at Mx: the sound travels R = c0 (t - tau) from where the trailing edge
            # was
            R = (
                Mx * X_axis
                + (Mx**2 * X_axis**2 + (1 - Mx**2) * (X_axis**2 + X_1**2 + X_2**2))
                ** 0.5
            ) / (1 - Mx**2)
            n_axis, n_1, n_2 = (X_axis + Mx * R) / R, X_1 / R, X_2 / R
            n_phi = -sin_azimuth * n_1 + cos_azimuth * n_2
            n_chord = (
                -np.sin(twist) * n_axis - np.cos(twist) * n_phi
            )  # RP-1218's x_e, downstream
            n_span = cos_azimuth * n_1 + sin_azimuth * n_2  # y_e
            n_normal = (
                np.cos(twist) * n_axis - np.sin(twist) * n_phi
            )  # z_e, towards the suction side
            return R, n_axis, n_phi, (n_chord, n_span, n_normal)

        def azimuths(n):
            return np.reshape(2 * onp.pi * onp.arange(n) / n, (1, 1, 1, -1, 1))

        n_azimuths = self.azimuth_resolution
        R, n_axis, n_phi, direction = emission(azimuths(n_azimuths))
        # Doppler: the source moves at Mx e_axis + Omega r / c0 e_phi through the air, the observer at Mx e_axis. A
        # band at the observer comes from one at this factor times its frequency, and an interval of the observer's time
        # is this factor times one of the source's.
        doppler = (1 - Mx * n_axis - omega * r / speed_of_sound * n_phi) / (
            1 - Mx * n_axis
        )

        ##### The sharp factor of the directivity, by product integration over the azimuth
        # The integrand is A sin(Phi_e)^2 + B, with A and B smooth in the azimuth, and sin(Phi_e)^2 sharp where the
        # observer passes near a section's chord line, within about a degree of it. The trapezoid rule's sum of A g
        # over n azimuths is the integral of A g, up to the modes of A of order n / 2 and above, if g is a trigonometric
        # polynomial of order n / 2 (half the top mode for an even n), so sin(Phi_e)^2 is replaced by its projection on
        # those, from many samples of the direction alone: the trapezoid rule's accuracy for A, with sin(Phi_e)^2
        # integrated exactly. A linear filter, so C-infinity and differentiable. The projection goes below 0 at some
        # azimuths (to about -0.1), and the sum equals the integral of A sin(Phi_e)^2, which is not negative, only up to
        # A's modes of order n / 2 and above: a band's total is not positive by construction, only where A varies slowly
        # around the azimuth (as on the tests' rotors, at every elevation). No floor, which would be a kink.
        n_fine = max(
            _DIRECTIVITY_AZIMUTH_RESOLUTION, _DIRECTIVITY_OVERSAMPLING * n_azimuths
        )
        if n_fine == n_azimuths:  # The projection is the identity
            sin_phi_squared = _blended_sin_phi_squared(*direction[1:])
        else:
            _, _, _, (_, n_span_fine, n_normal_fine) = emission(azimuths(n_fine))
            modes = onp.arange(n_azimuths // 2 + 1)
            weights = onp.where(
                (modes == 0) | (2 * modes == n_azimuths), 1.0, 2.0
            )  # Cosines of +-m, of the top mode once for an even n

            def cosines_and_sines(n):
                angle = 2 * onp.pi * onp.arange(n)[:, None] / n * modes
                return onp.cos(angle), onp.sin(angle)

            (cos_coarse, sin_coarse), (cos_fine, sin_fine) = map(
                cosines_and_sines, (n_azimuths, n_fine)
            )
            projection = (
                weights * cos_coarse @ cos_fine.T + weights * sin_coarse @ sin_fine.T
            ) / n_fine
            sin_phi_squared = projection @ _blended_sin_phi_squared(
                n_span_fine, n_normal_fine
            )

        ##### The boundary layers at the trailing edge, from NeuralFoil, as in `BladeElementMomentum`
        airfoils = []  # Pairs of an airfoil and its share at each station
        for i, xsec in enumerate(propeller.xsecs):
            for j, (airfoil, share) in enumerate(airfoils):
                if _are_known_to_be_equal(xsec.airfoil, airfoil):
                    airfoils[j] = (airfoil, share + interpolate[:, i])
                    break
            else:
                airfoils.append((xsec.airfoil, interpolate[:, i]))
        keys = (
            "upper_bl_theta_31",
            "upper_bl_H_31",
            "lower_bl_theta_31",
            "lower_bl_H_31",
        )
        layers = {key: 0 for key in keys}
        n_points = np.shape(results_at_stations("Re"))[1]
        for airfoil, share in airfoils:
            rows = onp.nonzero(share)[0]

            def flatten(key):
                return np.reshape(results_at_stations(key)[rows, :], -1)

            aero = airfoil.get_aero_from_neuralfoil(
                alpha_deg=flatten("alpha_deg"),
                Re=flatten("Re"),
                mach=flatten("mach"),
                n_crit=analysis.n_crit,
                **_without_default_transition(
                    {"xtr_upper": analysis.xtr_upper, "xtr_lower": analysis.xtr_lower}
                ),
                model_size=analysis.model_size,
            )
            scatter = onp.eye(n_stations)[:, rows] * share[rows]
            for key in keys:
                layers[key] = layers[key] + scatter @ np.reshape(
                    aero[key], (len(rows), n_points)
                )

        def thicknesses(side):  # Displacement and boundary layer thicknesses [m]
            theta = (
                np.reshape(layers[f"{side}_bl_theta_31"], (1, 1, n_stations, 1, -1))
                * chord
            )
            H = np.reshape(layers[f"{side}_bl_H_31"], (1, 1, n_stations, 1, -1))
            # delta from Green's correlation, as in XFoil (BLVAR), without its cap at 12 theta, which is a kink and
            # only acts for H below about 1.2
            return H * theta, theta * (3.15 + 1.72 / (H - 1)) + H * theta

        displacement_suction, boundary_layer_suction = thicknesses("upper")
        displacement_pressure, boundary_layer_pressure = thicknesses("lower")

        ##### The angle of attack from zero lift, with the zero-lift angle of each airfoil's camber line
        zero_lift_deg = interpolate @ np.stack(
            [_zero_lift_angle_deg(xsec.airfoil) for xsec in propeller.xsecs]
        )
        alpha_deg = at_stations("alpha_deg") - np.reshape(
            zero_lift_deg, (1, 1, n_stations, 1, 1)
        )
        tip = onp.zeros((1, 1, n_stations, 1, 1))
        tip[:, :, -1] = 1

        # The trailing edge's thickness and angle, from each airfoil (zero thickness gives no bluntness noise)
        bluntness = {
            "trailing_edge_thickness": np.reshape(
                interpolate
                @ np.stack([xsec.airfoil.TE_thickness for xsec in propeller.xsecs]),
                (1, 1, -1, 1, 1),
            )
            * chord,
            "trailing_edge_angle_deg": np.reshape(
                interpolate
                @ np.stack([xsec.airfoil.TE_angle_deg() for xsec in propeller.xsecs]),
                (1, 1, -1, 1, 1),
            ),
        }

        noise = _airfoil_self_noise(
            _directivities_from_direction(
                at_stations("velocity") / speed_of_sound, direction, sin_phi_squared
            ),
            np.reshape(bands, (1, -1, 1, 1, 1)) * doppler,
            velocity=at_stations("velocity"),
            chord=chord,
            span=span,
            alpha_deg=alpha_deg,
            displacement_thickness_pressure=displacement_pressure,
            displacement_thickness_suction=displacement_suction,
            boundary_layer_thickness_pressure=boundary_layer_pressure,
            boundary_layer_thickness_suction=boundary_layer_suction,
            distance=R,
            tripped=True,
            tip_alpha_deg=alpha_deg * tip,
            speed_of_sound=speed_of_sound,
            kinematic_viscosity=expand(
                np.reshape(
                    np.ones(n_points) * atmosphere.kinematic_viscosity(), (1, 1, 1, -1)
                )
            ),
            **bluntness,
        )
        mean_square = noise["total"] * _REFERENCE_PRESSURE**2 * doppler
        # All blades, by the periodic trapezoid rule over the azimuth, and all stations
        return (
            propeller.n_blades
            * np.sum(np.sum(mean_square, axis=3), axis=2)
            / self.azimuth_resolution
        )
