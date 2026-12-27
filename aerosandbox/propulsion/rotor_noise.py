"""Tonal noise of propellers and rotors, from the loads of a blade element momentum analysis."""

import math
from typing import Any

import numpy as onp

from aerosandbox.common import ExplicitAnalysis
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


class RotorNoise(ExplicitAnalysis):
    """
    The tonal noise of a propeller or a rotor: the tones at the blade passing frequency and its harmonics, from the
    steady loads and the thickness of its blades, at observers in the far field.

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

    Assumptions and limits:

    * The observers move with the propeller, as in a wind tunnel, or as a microphone on the airplane, so the tones have
      no Doppler shift. Their positions are in the same axes as the propeller's `xyz_c` and `xyz_normal` (geometry axes).

    * Far field: the observers are much farther away than the propeller's radius and than a wavelength / (2 pi). At 13
      radii and a wavelength of 1.5 times the distance, the dipole's near field is about 0.2 dB.

    * Only the steady loads of axial flow: no tones from inflow distortion, edgewise flight, or the airframe's wakes, and
      no broadband noise. On a small rotor, these can be as loud as the tones above the first few harmonics.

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
    ...     observer_positions=[[1, 0, -2], [2, 0, 0]],
    ... ).run()
    >>> noise["tone_frequency"]  # 160, 320, 480 Hz...
    >>> noise["tone_SPL"]  # One row per observer, one column per harmonic [dB]
    >>> noise["tonal_OASPL"]  # The overall level of the tones at each observer [dB]

    Inside an optimization problem, pass the results of the analysis as well, so that it runs only once:

    >>> opti = asb.Opti()
    >>> rpm = opti.variable(init_guess=5000, lower_bound=1000)
    >>> analysis = asb.BladeElementMomentum(
    ...     propeller=rotor, op_point=asb.OperatingPoint(velocity=0), rpm=rpm, opti=opti
    ... )
    >>> aero = analysis.run()
    >>> noise = asb.RotorNoise(analysis=analysis, analysis_results=aero, observer_positions=[[2, 0, -1]]).run()
    >>> opti.subject_to(aero["thrust"] >= 3)
    >>> opti.minimize(noise["tonal_OASPL"][0])
    >>> sol = opti.solve()
    """

    # Counts, which fix the layout of the model
    _decides_the_model = ("n_harmonics",)

    def __init__(
        self,
        analysis: BladeElementMomentum,
        observer_positions: ArrayLike,
        *,
        n_harmonics: int = 10,
        analysis_results: dict[str, Any] | None = None,
    ):
        """
        Set up a tonal noise analysis.

        Use `run()` to get its results.

        Parameters
        ----------
        analysis : BladeElementMomentum
            The analysis of the propeller, which gives its geometry, operating point and loads. With arrays of operating
            points or rpm, each result gets a last axis with one element per point. Its airfoils must give a pitching
            moment ("CM"), as NeuralFoil does; otherwise, the results are NaN.
        observer_positions : ArrayLike
            Positions of the observers (microphones), an array of shape (n, 3) [m]. In the same axes as the propeller's
            `xyz_c` and `xyz_normal`, usually geometry axes. They move with the propeller.
        n_harmonics : int
            Number of harmonics of the blade passing frequency to compute, from the first. With subsonic tips, the steady
            loads give tones that fall fast with the harmonic: with 10, the overall level of the tones is within 0.01 dB
            of that with 40 for tip Mach numbers up to 0.7 (in `test_rotor_noise.py`). With 2 blades, it is within 0.13 dB
            at 0.8, and 0.5 dB at 0.85, in hover and at a flight Mach number of 0.09. With more blades, the error is
            smaller.
        analysis_results : dict[str, Any] | None
            The results of `analysis.run()`, if you have them already. Otherwise, `run()` runs the analysis. In an
            optimization, pass them, since each run adds the unknowns of the analysis to the problem again.
        """
        self.analysis = analysis
        self.observer_positions = observer_positions
        self.n_harmonics = n_harmonics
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
            A dictionary. Each result has a last axis with one element per operating point if the analysis has several:

            - "tone_frequency" : frequency of each harmonic, m B rpm / 60 [Hz]. Shape (n_harmonics,).
            - "tone_mean_square" : mean square pressure of each tone, its rms pressure squared [Pa^2]. Shape
              (n_observers, n_harmonics). Those of other sources, such as other propellers, add to it.
            - "tone_mean_square_loading", "tone_mean_square_thickness" : the same, of the loads alone and of the thickness
              alone [Pa^2]. They have a phase between them, so they do not add up to that of the tone.
            - "tone_SPL" : sound pressure level of each tone [dB re 20 micropascals]. Shape (n_observers, n_harmonics).
            - "tonal_OASPL" : the overall level of these tones, from the sum of their mean squares [dB re 20
              micropascals]. Shape (n_observers,).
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
        has_scalar_inputs = np.ndim(results["thrust"]) == 0

        def results_at_stations(key):  # One row per station, one column per point
            return np.reshape(results[key], (n_stations, -1))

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
        positions = np.reshape(np.array(self.observer_positions), (-1, 3)) - np.reshape(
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

        def finalize(x):  # Without the axis of the points, if there is a single one
            return x[..., 0] if has_scalar_inputs else x

        return {
            "tone_frequency": finalize(frequency),
            "tone_mean_square": finalize(mean_square),
            "tone_mean_square_loading": finalize(mean_square_loading),
            "tone_mean_square_thickness": finalize(mean_square_thickness),
            "tone_SPL": finalize(10 * np.log10(mean_square / _REFERENCE_PRESSURE**2)),
            "tonal_OASPL": finalize(
                10 * np.log10(np.sum(mean_square, axis=1) / _REFERENCE_PRESSURE**2)
            ),
        }
