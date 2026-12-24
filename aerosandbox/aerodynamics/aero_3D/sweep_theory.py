import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _AirfoilStack
from aerosandbox.geometry import ControlSurface


def _tall(array):
    return np.reshape(array, (-1, 1))


def _wide(array):
    return np.reshape(array, (1, -1))


def _get_offsets(
    points: np.ndarray, vortex_centers: np.ndarray, chord_directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find where M points (columns) lie, seen from the centers of N bound vortices (rows).

    Returns the offsets along the chord at the vortex center [m], and the squares of the distances
    perpendicular to this chord [m^2]. Both are NxM.
    """
    offsets = [
        np.add(_wide(points[:, i]), -_tall(vortex_centers[:, i])) for i in range(3)
    ]
    along_chord = sum(offsets[i] * _tall(chord_directions[:, i]) for i in range(3))
    return along_chord, sum(offset**2 for offset in offsets) - along_chord**2


def _compute_forward_directions(
    normal_directions: np.ndarray,
    chord_vectors: np.ndarray,
    vortex_centers: np.ndarray,
    vortex_bound_leg: np.ndarray,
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
        The unit normal vectors of the N strips, in geometry axes. Nx3, as are the next three.
    chord_vectors : np.ndarray
        The vectors from the leading edge to the trailing edge [m].
    vortex_centers : np.ndarray
        The centers of the bound vortices [m].
    vortex_bound_leg : np.ndarray
        The vectors along the bound vortices [m].
    wing_indices : np.ndarray
        For each strip, which wing it belongs to. A wing does not feel the sweep of another one.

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

    ### Find the distances between all strips (rows: where it is felt, columns: where it is swept)
    _, squared_distances = _get_offsets(
        vortex_centers, vortex_centers, chord_directions
    )

    ### Average the slope of the lifting line
    # A strip that is wide compared to the chord counts as a Gaussian with the same variance.
    squared_widths = np.add(_tall(chords**2 / 4), _wide(np.pi / 6 * leg_y**2))
    weights = (
        (_tall(wing_indices) == _wide(wing_indices))
        * np.exp(-np.pi * squared_distances / squared_widths)
        / squared_widths**0.5
    )
    tan_sweeps = (weights @ leg_x) / (weights @ leg_y)
    cos_sweeps = 1 / (1 + tan_sweeps**2) ** 0.5

    forward_directions = (
        span_directions * _tall(tan_sweeps) - chord_directions
    ) * _tall(cos_sweeps)
    return forward_directions, cos_sweeps


def _straighten_lifting_line(
    vortex_vertices: np.ndarray,
    chord_vectors: np.ndarray,
    vortex_centers: np.ndarray,
    wing_indices: np.ndarray,
) -> list[np.ndarray]:
    """
    Compute the shape of the lifting line, as each strip of a wing sees it.

    The velocity that a vortex line induces on itself is infinite where it bends, and where its
    circulation changes and it is not at right angles to its trailing vortices. On a mesh, it grows
    with the logarithm of the number of strips. So near each strip, the lifting line is made straight
    here, at right angles to the chord. For this, its vertices are shifted along the chord. An unswept
    lifting line does not change.

    J. Reid and D. Hunsaker, "General Approach to Lifting-Line Theory, Applied to Wings with Sweep",
    Journal of Aircraft, 2021, solve this problem in a similar way: they remove the curvature of the
    lifting line at each control point, and make the trailing vortices leave it at right angles.

    The width of the straight part follows from thin-airfoil theory, for small sweep angles. In a
    real wing, the vorticity is spread over the chord as on a flat plate, and a section weighs its
    downwash as in reverse flow (M. Munk, "The Reversal Theorem of Linearized Supersonic Airfoil
    Theory", Journal of Applied Physics, 1950). The mean logarithm of the distance between the two
    then replaces the infinite velocity of a line by that of a line which is cut off at exp(1.5) / 8 =
    0.56 chords. The Gaussian weights here cut it off at the same distance if their total width is
    exp(1.5 + Euler's constant / 2) * sqrt(pi) / 8 = 1.325 chords.

    Parameters
    ----------
    vortex_vertices : np.ndarray
        The ends of the N bound vortices on one side, in geometry axes [m]. Nx3.
    chord_vectors, vortex_centers, wing_indices : np.ndarray
        As in `_compute_forward_directions()`.

    Returns
    -------
    list[np.ndarray]
        The x, y and z coordinates of the vertices [m]. These are NxN: each row has the vertices as
        the strip of this row sees them.
    """
    chords = np.linalg.norm(chord_vectors, axis=1)
    chord_directions = chord_vectors / _tall(chords)
    along_chord, squared_distances = _get_offsets(
        vortex_vertices, vortex_centers, chord_directions
    )
    weights = (_tall(wing_indices) == _wide(wing_indices)) * np.exp(
        -np.pi * squared_distances / _tall((1.325 * chords) ** 2)
    )
    return [
        np.add(
            _wide(vortex_vertices[:, i]),
            -weights * along_chord * _tall(chord_directions[:, i]),
        )
        for i in range(3)
    ]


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
        alpha=alphas,
        control_surfaces=[
            ControlSurface(
                deflection=surf.deflection * cos_sweeps, hinge_point=surf.hinge_point
            )
            for surf in control_surfaces
        ],
        **kwargs,
    )
    return {
        "CL": aero["CL"] / cos_sweeps,
        "CD": aero["CD"],
        "CM": aero["CM"] / cos_sweeps,
    }
