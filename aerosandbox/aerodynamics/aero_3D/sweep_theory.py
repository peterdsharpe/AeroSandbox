import functools

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import check_at_solution, hold
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _AirfoilStack
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    _log_smooth_step,
)
from aerosandbox.geometry import ControlSurface
from aerosandbox.geometry.airfoil.kulfan_airfoil import _BETA_SQUARED_AT_MACH_0
from aerosandbox.numpy.typing import Vectorizable


def _tall(array):
    return np.reshape(array, (-1, 1))


def _wide(array):
    return np.reshape(array, (1, -1))


def _unite(values) -> Vectorizable:
    """
    Combine numbers from 0 to 1 for different things, such as how close a place is to each section of a wing, into how
    close it is to any of them: 1 minus the product of 1 minus each. This is at least their maximum, exactly 1 where one
    is, and smooth where two of them cross. (For the same thing seen twice, see `_combine()`.)
    """
    product = 1
    for value in values:
        product = product * (1 - value)
    return 1 - product


def _combine(values) -> Vectorizable:
    """
    Combine numbers from 0 to 1 that say the same thing, seen twice, such as how close a fin at the root is to each half of
    a symmetric wing, or a joint seen from both wings, into one: the sum of their squares over their sum (a Lehmer mean).
    Where one is much larger than the others, it is about that one, as their maximum is; where several are equal, it is
    exactly their value, so that a wing drawn as two halves gives what the whole one gives; zeros do not count. Unlike the
    maximum, it is smooth where two of them cross.

    Its second derivatives are about 1 / (their sum), and overflow where all are below about 1e-154; for such values,
    use `_combine_logarithms()`.
    """
    values = list(values)
    total = sum(values)
    total_of_squares = sum(value**2 for value in values)
    return np.where(total > 0, total_of_squares / np.where(total > 0, total, 1), 0)


def _combine_logarithms(logarithms) -> Vectorizable:
    """
    The `_combine()` of all entries of these arrays together, given by their logarithms (-inf for 0): exp(s) times the
    sum of exp(2 (l - s)) over that of exp(l - s), with s the largest logarithm. That is the same for any s, so a hard
    maximum is smooth there; both sums are then at least 1, so that the derivatives stay finite where all values are
    tiny, and their squares underflow. Where all are 0, so is the result.
    """
    logarithms = list(logarithms)
    shift = np.max(logarithms[0])
    for array in logarithms[1:]:
        shift = np.fmax(shift, np.max(array))
    total = sum(np.sum(_shifted_exp(array, shift)) for array in logarithms)
    total_of_squares = sum(np.sum(_shifted_exp(2 * array, 2 * shift)) for array in logarithms)
    is_any = total > 0
    return np.where(
        is_any, np.exp(np.where(is_any, shift, 0)) * total_of_squares / np.where(is_any, total, 1), 0
    )


def _shifted_exp(logarithms: Vectorizable, shift: Vectorizable) -> Vectorizable:
    """
    Return exp(logarithms - shift), where the logarithms may be -inf, for weights of 0, and the shift is their largest
    one, as in a softmax: a weighted mean by these is that by the weights, whose sums can underflow where the weights are
    Gaussians far from their centers, and whose second derivatives then divide by 0. The mean does not depend on the
    shift, so a hard maximum is smooth there. Where all are -inf, so is the shift; then each is 0.
    """
    return np.exp(logarithms - np.where(shift > -np.inf, shift, 0))


def _get_positions_along_wings(
    strips: dict[tuple[int, str], tuple[int, int]],
    strip_centers: dict[tuple[int, str], np.ndarray],
    chord_vectors: np.ndarray,
    vortex_centers: np.ndarray,
    vortex_bound_leg: np.ndarray,
) -> np.ndarray:
    """
    Find where each strip lies along the lifting line of its wing.

    This is the length of the lifting line from the plane of symmetry to the center of the strip [m],
    without its parts along the chord. It is negative on the left side. If a wing folds back over
    itself, such as a box wing, its halves are far from each other in this sense, although they are
    close in space.

    Parameters
    ----------
    strips : dict[tuple[int, str], tuple[int, int]]
        For each half of each wing, its first and last strip (plus 1); see `_SpanwiseLoads`.
    strip_centers : dict[tuple[int, str], np.ndarray]
        For the same halves, where the center of each strip lies between its edges; see there, too.
    chord_vectors, vortex_centers, vortex_bound_leg : np.ndarray
        As in `_compute_forward_directions()`.

    Returns
    -------
    np.ndarray
        The positions of the N strips [m].
    """
    chord_directions = chord_vectors / _tall(np.linalg.norm(chord_vectors, axis=1))
    leg_x = np.sum(vortex_bound_leg * chord_directions, axis=1)
    widths = (np.sum(vortex_bound_leg**2, axis=1) - leg_x**2) ** 0.5

    positions = []
    for (wing, side), (start, stop) in strips.items():
        width = widths[start:stop]
        length = np.cumsum(width) - width * (1 - strip_centers[wing, side])
        y = vortex_centers[start:stop, 1]
        # Which end is the root, and on which side of the plane the tip is: held in an optimization, so that the root
        # may cross the plane (then its distance from it is negative) without a kink or a jump
        root_is_first, side_of_tip = hold(
            _root_and_side,
            y,
            message=f"which end of a half of the wing {wing} is its root, and on which side its tip lies",
        )
        y = side_of_tip * y
        position = np.where(
            root_is_first,
            y[0] + length - length[0],
            y[-1] + length[-1] - length,  # The wing is drawn from its tip to its root
        )
        positions.append(position if side == "right" else -position)
    return np.concatenate(positions)


def _root_and_side(y):
    """Whether the first of the y of a half's strips is nearer the plane of symmetry, and the sign of the other one's."""
    root_is_first = np.abs(y[0]) <= np.abs(y[-1])
    return root_is_first, np.where(np.where(root_is_first, y[-1], y[0]) < 0, -1.0, 1.0)


def _compute_forward_directions(
    normal_directions: np.ndarray,
    chord_vectors: np.ndarray,
    vortex_bound_leg: np.ndarray,
    positions: np.ndarray,
    wing_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the direction perpendicular to the lifting line, as each strip of a wing feels it.

    By simple sweep theory, only the flow perpendicular to the lifting line gives lift. But this
    holds for a long swept wing. The flow at a strip can't follow a bend of the lifting line that is
    much shorter than the chord, such as at a step in chord or at the root of a swept wing. So the
    slope of the lifting line is averaged along the span here, with Gaussian weights. Their total
    width is half of the chord.

    This width moves the smoothed lifting line at the root of a swept wing back by sweep / (2 pi)
    chords, for small sweep angles in radians. That is how far the aerodynamic center there moves:
    D. Küchemann, "A Simple Method for Calculating the Span and Chordwise Loading on Straight and
    Swept Wings of any Given Aspect Ratio at Subsonic Speeds", ARC R&M 2935, 1952.

    Parameters
    ----------
    normal_directions : np.ndarray
        The unit normal vectors of the N strips, in geometry axes. Nx3, as are the next two.
    chord_vectors : np.ndarray
        The vectors from the leading edge to the trailing edge [m].
    vortex_bound_leg : np.ndarray
        The vectors along the bound vortices [m].
    positions : np.ndarray
        The results of `_get_positions_along_wings()`.
    wing_indices : np.ndarray
        For each strip, which wing it belongs to, or which lifting line (as in `_find_nearby_parts_of_lifting_lines()`).
        A wing does not feel the sweep of another one.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The unit vectors in the plane of each strip that point forward and perpendicular to the
        lifting line (Nx3), and the cosines of the sweep angles that the strips feel.
    """
    chords = np.linalg.norm(chord_vectors, axis=1)
    chord_directions = chord_vectors / _tall(chords)
    span_directions = np.cross(normal_directions, chord_directions)

    # Split each bound leg into its parts along the chord and along the span.
    leg_x = np.sum(vortex_bound_leg * chord_directions, axis=1)
    leg_y = np.sum(vortex_bound_leg * span_directions, axis=1)

    ### Average the slope of the lifting line (rows: where it is felt, columns: where it is swept)
    # A strip that is wide compared to the chord counts as a Gaussian with the same variance.
    squared_widths = np.add(_tall(chords**2 / 4), _wide(np.pi / 6 * leg_y**2))
    weights = (
        (_tall(wing_indices) == _wide(wing_indices))
        * np.exp(
            -np.pi * np.add(_tall(positions), -_wide(positions)) ** 2 / squared_widths
        )
        / squared_widths**0.5
    )
    tan_sweeps = (weights @ leg_x) / (weights @ leg_y)
    cos_sweeps = 1 / (1 + tan_sweeps**2) ** 0.5

    forward_directions = (
        span_directions * _tall(tan_sweeps) - chord_directions
    ) * _tall(cos_sweeps)
    return forward_directions, cos_sweeps


def _find_nearby_parts_of_lifting_lines(
    left_vortex_vertices: np.ndarray,
    right_vortex_vertices: np.ndarray,
    chord_vectors: np.ndarray,
    positions: np.ndarray,
    wing_indices: np.ndarray,
    lifting_lines: np.ndarray,
    joints: list[tuple],
    wake_direction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute how much of the lifting line each strip of a wing sees as straight, because it is so close.

    These are Gaussian weights, from 1 next to a strip to 0 far from it, along the lifting line. Where wings are
    joined, such as a wing and its winglet, the lifting line goes on in the other wing. Each of the two has a strong
    vortex there. These only cancel if a strip next to the joint sees both lines as straight.

    The width of the straight part follows from thin-airfoil theory, for small sweep angles. In a
    real wing, the vorticity is spread over the chord as on a flat plate, and a section weighs its
    downwash as in reverse flow (M. Munk, "The Reversal Theorem of Linearized Supersonic Airfoil
    Theory", Journal of Applied Physics, 1950). The mean logarithm of the distance between the two
    then replaces the infinite velocity of a line by that of a line which is cut off at exp(1.5) / 8 =
    0.56 chords. The Gaussian weights here cut it off at the same distance if their total width is
    exp(1.5 + Euler's constant / 2) * sqrt(pi) / 8 = 1.325 chords. (For larger sweep, theory gives less:
    1.2 chords at 30 degrees, and 0.8 at 60. But then, the lift along the span and the aerodynamic
    center agree less well with those of the vortex-lattice method, so this is not used.)

    If the chords of two strips differ, the width follows from the mean of their squares. So the first
    strip sees the second one as the second sees the first. This is needed for the right induced drag:
    only then, the drag from the velocities at the lifting line is that of the wake far downstream.

    Parameters
    ----------
    left_vortex_vertices, right_vortex_vertices : np.ndarray
        The ends of the N bound vortices, in geometry axes [m]. Nx3.
    chord_vectors, positions, wing_indices : np.ndarray
        As in `_compute_forward_directions()`.
    lifting_lines : np.ndarray
        For each strip, the lifting line that it belongs to, along which `positions` run. This is its wing, or the
        other half of it; see `_SpanwiseLoads._get_positions_along_lifting_lines()`.
    joints : list[tuple]
        The ends of the wings that may be joined to another wing. Each is a tuple of the index of the wing, the
        (y, z) coordinates of its end [m], the direction (y, z) from there into the wing, its chord there [m], and how
        well it is joined to each of the wings, from 0 to 1.
    wake_direction : np.ndarray
        The direction of the trailing vortices: a unit vector in geometry axes.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Two NxN matrices, with the strips that see the lifting line as rows. The first has the weights. The second has
        how far the other part of the lifting line stays downstream of this strip when it is made straight [m]. This
        is not zero where two wings run next to each other from their joint, and their lifting lines pass it at
        different places, such as those of a wing and a strut behind its front spar.
    """
    squared_chords = np.sum(chord_vectors**2, axis=1)
    squared_widths = 1.325**2 * np.add(_tall(squared_chords), _wide(squared_chords)) / 2

    is_same_line = _tall(lifting_lines) == _wide(lifting_lines)
    exponents = -np.pi * np.add(_tall(positions), -_wide(positions)) ** 2 / squared_widths
    weights = is_same_line * np.exp(exponents)
    log_weights = np.where(is_same_line, exponents, -np.inf)  # For the mean of the offsets below
    offsets = 0 * weights

    spans = right_vortex_vertices - left_vortex_vertices
    for wing, (y, z), direction, chord, joined in joints:
        is_on_wing = 1.0 * (wing_indices == wing)
        others = [i for i in range(np.length(joined)) if i != wing]
        is_joined = sum(joined[i] * (wing_indices == i) for i in others)
        if np.is_number(is_joined) and np.all(is_joined == 0):
            continue

        # Find the point of each strip that is closest to the joint, as seen from the front
        dy, dz = y - left_vortex_vertices[:, 1], z - left_vortex_vertices[:, 2]
        t = np.clip(
            (dy * spans[:, 1] + dz * spans[:, 2])
            / (spans[:, 1] ** 2 + spans[:, 2] ** 2),
            0,
            1,
        )
        closest_points = left_vortex_vertices + _tall(t) * spans
        squared_distances = (closest_points[:, 1] - y) ** 2 + (
            closest_points[:, 2] - z
        ) ** 2
        squared_radius = (0.05 * chord + 1e-6) ** 2  # Of the joint
        log_closeness = -squared_distances / squared_radius
        closeness = np.exp(log_closeness)
        x = closest_points @ wake_direction

        # Find where the lifting line of each wing passes the joint, along the wake: the mean by the closeness of its
        # strips, by their logarithms, as their sum underflows far from the joint (in single precision, from 0.5 chords)
        x_at_joint = 0
        for i in [wing, *others]:
            logarithms = np.where(wing_indices == i, log_closeness, -np.inf)
            weights_of_x = _shifted_exp(logarithms, np.max(logarithms))
            x_at_joint = x_at_joint + (wing_indices == i) * (
                np.sum(weights_of_x * x) / np.sum(weights_of_x)
            )

        # Find the angle between this wing and each direction in which the other one goes on from the joint. At a
        # small angle, the offset between the two lines matters over a long way, as for a strut. At a right angle or
        # more, as for a winglet, a fin or an H-tail, the strong vortices at the joint only cancel without it.
        # At an angle below 60 degrees, the offset counts in full, and above 90, not at all; in between, it fades by the
        # smooth step S(2 cos), combined over the strips of each wing near the joint. Each strip is seen from its closest
        # point toward both of its ends, each by the part of the strip on that side: so for a strip that ends at the joint,
        # the cosine is exact, and the side of no length has none, without dividing by its length.
        span_lengths = (spans[:, 1] ** 2 + spans[:, 2] ** 2) ** 0.5
        log_steps = []  # Far from the joint, the steps are tiny, and their squares underflow
        for vertices in (left_vortex_vertices, right_vortex_vertices):
            dy, dz = [vertices[:, k] - closest_points[:, k] for k in (1, 2)]
            cosines = (dy * direction[0] + dz * direction[1]) / span_lengths
            log_steps.append(_log_smooth_step(2 * closeness * cosines))
        has_offset = sum(
            (wing_indices == i)
            * _combine_logarithms(np.where(wing_indices == i, log_step, -np.inf) for log_step in log_steps)
            for i in others
        )

        def pair(quantity):
            """Turn a quantity of the other wings into one of the pairs of this wing with each of these."""
            return np.multiply(_tall(is_on_wing), _wide(quantity)) + np.multiply(
                _tall(quantity), _wide(is_on_wing)
            )

        # The distance of each strip from the joint, along the lifting line through it: d far from the joint, but
        # d^2 / (d^2 + r^2)^(1/2), with r the joint's radius above, so that it has no kink where the joint opens, as d has
        distances = squared_distances / (squared_distances + squared_radius) ** 0.5
        joined_pairs = pair(is_joined)
        exponents = -np.pi * np.add(_tall(distances), _wide(distances)) ** 2 / squared_widths
        is_paired = joined_pairs > 0
        log_weights_here = np.where(
            is_paired, np.log(np.where(is_paired, joined_pairs, 1)) + exponents, -np.inf
        )
        offsets_here = np.add(_wide(x_at_joint), -_tall(x_at_joint)) * pair(has_offset)
        # The offset is that of the closer part, by the weights squared: continuous where two parts are equally close,
        # where it used to jump from one offset to the other. Only the weight times the offset counts
        # (`_straighten_lifting_line()`), and that goes to 0 with the weight, also where the offset has no limit. The
        # mean is taken by the logarithms of the weights: far apart on a wing, their squares are below 1e-200.
        shift = np.fmax(log_weights, log_weights_here)
        old, new = _shifted_exp(2 * log_weights, 2 * shift), _shifted_exp(2 * log_weights_here, 2 * shift)
        total = old + new  # At least 1, or 0 where both weights are
        offsets = np.where(
            total > 0, (old * offsets + new * offsets_here) / np.where(total > 0, total, 1), 0
        )
        # The weight is the Lehmer mean of the two (as in `_combine()`), by their logarithms: the same where only one
        # counts, or both are equal, as where the two ends of a closed joint see a pair alike, and smooth where they
        # cross, as their maximum is not. (Their union, 1 - (1 - a)(1 - b), would count a closed joint twice: 0.75 for
        # two of 0.5.)
        total_of_weights = _shifted_exp(log_weights, shift) + _shifted_exp(log_weights_here, shift)
        is_any = total_of_weights > 0
        # The mean is 2(2^(1/2) - 1) = 0.83 to 1 of the larger weight, or 0.
        mean = np.where(is_any, total / np.where(is_any, total_of_weights, 1), 0)
        weights = np.exp(np.where(is_any, shift, 0)) * mean
        log_weights = np.where(is_any, shift + np.log(np.where(is_any, mean, 1)), -np.inf)

    return weights, offsets


def _straighten_lifting_line(
    left_vortex_vertices: np.ndarray,
    right_vortex_vertices: np.ndarray,
    vortex_centers: np.ndarray,
    weights: np.ndarray,
    offsets: np.ndarray,
    wake_direction: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Compute the shape of the lifting line, as each strip of a wing sees it.

    The velocity that a vortex line induces on itself is infinite where it bends, and where its
    circulation changes and it is not at right angles to its trailing vortices. On a mesh, it grows
    with the logarithm of the number of strips. So near each strip, the lifting line is made straight
    here, at right angles to the trailing vortices. For this, its vertices are shifted along these. An
    unswept lifting line does not change.

    J. Reid and D. Hunsaker, "General Approach to Lifting-Line Theory, Applied to Wings with Sweep",
    Journal of Aircraft, 2021, solve this problem in a similar way: they remove the curvature of the
    lifting line at each control point, and make the trailing vortices leave it at right angles.

    Parameters
    ----------
    left_vortex_vertices, right_vortex_vertices : np.ndarray
        The ends of the N bound vortices, in geometry axes [m]. Nx3.
    vortex_centers : np.ndarray
        The centers of the bound vortices [m]. Nx3.
    weights, offsets : np.ndarray
        The output of `_find_nearby_parts_of_lifting_lines()`.
    wake_direction : np.ndarray
        The direction of the trailing vortices: a unit vector in geometry axes.

    Returns
    -------
    tuple[list[np.ndarray], list[np.ndarray]]
        The x, y and z coordinates of the left and of the right vertices [m]. These are NxN: each row has
        the vertices as the strip of this row sees them.
    """

    def shift_along_wake(vertices):
        distances = np.add(
            _wide(vertices @ wake_direction), -_tall(vortex_centers @ wake_direction)
        )
        shifts = weights * (offsets - distances)
        return [
            np.add(_wide(vertices[:, i]), shifts * wake_direction[i]) for i in range(3)
        ]

    return shift_along_wake(left_vortex_vertices), shift_along_wake(
        right_vortex_vertices
    )


def _get_swept_section_aerodynamics(
    airfoil_stack: _AirfoilStack,
    alphas: np.ndarray,
    cos_sweeps: np.ndarray,
    control_surfaces: list[ControlSurface],
    **kwargs,
) -> dict[str, np.ndarray]:
    """
    Compute the aerodynamics of the sections of a swept wing, by simple sweep theory.

    The airfoils are looked up as the flow along the chord sees them. In the plane perpendicular to
    the lifting line, the chord is shorter, so the angle of attack and the slopes of the camber line
    are larger by 1 / cos(sweep). So are the lift and moment coefficients, if they are based on the
    dynamic pressure of the perpendicular flow. The deflection of a flap is given in that plane, and
    is smaller along the chord. The drag is mostly friction, and stays the same.

    The maximum lift of a wing is thus proportional to cos(sweep), as in D. Raymer, "Aircraft
    Design: A Conceptual Approach", 5th ed., 2012, Eq. 12.15.

    Parameters
    ----------
    airfoil_stack : _AirfoilStack
        The airfoils of the N sections, along the chord.
    alphas : np.ndarray
        The angles of attack along the chord [degrees]. In terms of the flow in the plane
        perpendicular to the lifting line, this is arctan2d(V_normal * cos_sweeps, V_aft).
    cos_sweeps : np.ndarray
        The cosines of the sweep angles.
    control_surfaces : list[ControlSurface]
        The control surfaces, from `_stack_control_surfaces()`.
    **kwargs
        Other arguments of `Airfoil.get_aero_from_neuralfoil()`.

    Returns
    -------
    dict[str, np.ndarray]
        CL and CM are based on the dynamic pressure of the flow perpendicular to the lifting line,
        and CD on that of the whole flow.
    """
    aero = airfoil_stack.get_aero_from_neuralfoil(
        alpha_deg=alphas,
        control_surfaces=_along_chord(control_surfaces, cos_sweeps),
        **kwargs,
    )
    return {
        "CL": aero["CL"] / cos_sweeps,
        "CD": aero["CD"],
        "CM": aero["CM"] / cos_sweeps,
    }


def _get_moment_of_curvature(
    normal_changes: np.ndarray,
    V_normal: np.ndarray,
    V_aft: np.ndarray,
    mach: np.ndarray,
) -> np.ndarray:
    """
    Compute the moment coefficient about the quarter chord that a flow which curves along the chord adds to the sections,
    as rotation rates and an `added_velocity` that varies along the chord give it.

    By thin-airfoil theory, a normal velocity that changes linearly along the chord acts as a camber of the airfoil: the
    lift is that at the angle of attack of the three-quarter chord point (Pistolesi), and the moment about the quarter
    chord is -pi / 4 times the change of the angle of attack from 1/4 to 3/4 of the chord (Katz and Plotkin, Low-Speed
    Aerodynamics, Sec. 5.3: A_1 of a linear camber slope). With compressibility, it is larger by Prandtl and Glauert's
    1 / beta, as the moment of the airfoils is in `KulfanAirfoil.get_aero_from_neuralfoil()`. The change of the angle
    is to first order in the change of the flow, as in thin-airfoil theory, so it is smooth at any angle.

    By simple sweep theory, the section is the one in the plane perpendicular to the lifting line, whose chord is
    c cos(sweep), and the change is taken across it. The rest of the change along the streamwise chord is along the
    lifting line: a twist along the span, which the circulation meets. So a pitch rate q changes the angle by
    q c cos(sweep) / (2 V), where a camber of the same streamwise slope would give 1 / cos^2(sweep) of that.

    Parameters
    ----------
    normal_changes : np.ndarray
        The change of the velocity normal to the sections from 1/4 to 3/4 of their chords in the plane perpendicular to
        the lifting line [m/s].
    V_normal, V_aft : np.ndarray
        The velocity normal to the sections, with that of the vortices, and that toward their trailing edges, in that
        plane [m/s].
    mach : np.ndarray
        The Mach numbers of the flow in that plane, which the airfoils get.

    Returns
    -------
    np.ndarray
        The moment coefficients of the sections in that plane, based on its dynamic pressure, as CM of
        `_get_swept_section_aerodynamics()`.
    """
    beta_squared_ideal = 1 - mach**2
    beta = (np.softmax(beta_squared_ideal, -beta_squared_ideal, softness=0.5) / _BETA_SQUARED_AT_MACH_0) ** 0.5
    alpha_changes = normal_changes * V_aft / (V_normal**2 + V_aft**2 + 1e-30)
    return -np.pi / 4 * alpha_changes / beta


def _check_flow_along_lifting_lines(
    analysis_name: str,
    velocities: np.ndarray,
    normal_directions: np.ndarray,
    forward_directions: np.ndarray,
) -> None:
    """
    Warn where the flow that a strip meets, `velocities` [m/s], is within 5 degrees of its lifting line, as along the span
    of a wing in a sideslip of 90 degrees (by `np._dispatch.check_at_solution()`: with numbers at once, in an `Opti` at
    its solution). There its airfoil sees almost no flow, at a Reynolds number of almost 0, and its drag coefficient
    multiplies the dynamic pressure of the whole flow, so the drag is too high, and far too high within about 1 degree.
    """
    V_perpendicular_squared = (
        np.sum(velocities * normal_directions, axis=-1) ** 2 + np.sum(velocities * forward_directions, axis=-1) ** 2
    )
    check_at_solution(
        functools.partial(_flow_along_lifting_lines, analysis_name),
        V_perpendicular_squared,
        np.sum(velocities**2, axis=-1),
    )


def _flow_along_lifting_lines(analysis_name: str, V_perpendicular_squared, V_squared) -> str | None:
    """For `_check_flow_along_lifting_lines()`: what is wrong, with the values of the squared speeds."""
    along = onp.asarray(V_perpendicular_squared) < onp.sin(onp.radians(5)) ** 2 * onp.asarray(V_squared)
    if not onp.any(along):
        return None
    along = onp.reshape(along, (-1, along.shape[-1]))  # (points of a batch, strips)
    where = f"at {onp.sum(onp.any(along, axis=0))} of {along.shape[1]} strips"
    if len(along) > 1:
        where += f" in {onp.sum(onp.any(along, axis=1))} of {len(along)} operating points"
    return (
        f"{analysis_name}: {where}, the flow is within 5 degrees of their lifting line, as along the span of a wing "
        "in a sideslip of 90 degrees, or of an unswept fin at an angle of attack of 90 degrees. Their airfoils see "
        "almost no flow there, so their drag is too high, and far too high within about 1 degree. `AeroBuildup` "
        "estimates it better."
    )


def _along_chord(
    control_surfaces: list[ControlSurface], cos_sweeps: Vectorizable
) -> list[ControlSurface]:
    """The control surfaces as the flow along the chord sees them: their deflections are smaller."""
    return [
        ControlSurface(
            deflection_deg=surf.deflection_deg * cos_sweeps,
            hinge_point=surf.hinge_point,
            trailing_edge=surf.trailing_edge,
        )
        for surf in control_surfaces
    ]


def _get_swept_section_lift_with_slopes(
    airfoil_stack: _AirfoilStack,
    alphas: np.ndarray,
    cos_sweeps: np.ndarray,
    control_surfaces: list[ControlSurface],
    Re: np.ndarray,
    mach: np.ndarray,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    For numbers: the lift coefficients of `_get_swept_section_aerodynamics()`, and their derivatives by the angles of
    attack [1/degree], from one run (`_AirfoilStack._get_lift_with_derivatives()`). None if some airfoils have their own
    method.
    """
    results = airfoil_stack._get_lift_with_derivatives(
        alphas,
        Re,
        mach,
        control_surfaces=_along_chord(control_surfaces, cos_sweeps),
        order=1,
        **kwargs,
    )
    if results is None:
        return None
    CL, slopes = results
    return CL / cos_sweeps, slopes / cos_sweeps


# A replacement of `_get_swept_section_aerodynamics()`, such as in a test, has none: then its own lift counts
setattr(  # noqa: B010 (a function has no such attribute)
    _get_swept_section_aerodynamics,
    "lift_with_slopes",
    _get_swept_section_lift_with_slopes,
)
