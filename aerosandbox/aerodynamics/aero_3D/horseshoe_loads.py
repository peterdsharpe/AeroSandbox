import warnings
from collections.abc import Callable
from typing import Any, Literal

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    _get_solid_core_factor,
)
from aerosandbox._callers import _user_stacklevel
from aerosandbox._renamed import guide, with_guide
from aerosandbox.common import _as_vector_array
from aerosandbox.performance import OperatingPoint

# The backends of the draw() of the horseshoe analyses (VortexLatticeMethod, LiftingLine, NonlinearLiftingLine)
_DrawBackend = Literal["plotly", "pyvista"]

# In this file, a vector quantity at N points and K operating points is a list of its [x, y, z]
# components, where each component is an N x K array.


def _cross(a: list[np.ndarray], b: list[np.ndarray]) -> list[np.ndarray]:
    """Compute the cross product of two vectors, given as lists of components that broadcast."""
    return [
        np.multiply(a[1], b[2]) - np.multiply(a[2], b[1]),
        np.multiply(a[2], b[0]) - np.multiply(a[0], b[2]),
        np.multiply(a[0], b[1]) - np.multiply(a[1], b[0]),
    ]


def _components(vectors: np.ndarray) -> list[np.ndarray]:
    """Turn an N x 3 array into a list of its three columns, each N x 1."""
    return [np.reshape(vectors[:, i], (-1, 1)) for i in range(3)]


def _wide(quantity, op_point: OperatingPoint) -> np.ndarray:
    """Make a quantity of an operating point, which may be a scalar, a 1 x K array."""
    return np.reshape(np.multiply(quantity, np.ones(len(op_point))), (1, -1))


def _is_vectorized(op_point: OperatingPoint) -> bool:
    """Return whether an operating point is a batch, with arrays. For these, results are arrays, too."""
    return op_point._batch_shape() != ()


def _check_run_symmetric(owner: str, run_symmetric_if_possible: bool | None) -> None:
    """Check the deprecated `run_symmetric_if_possible` of an analysis: False works until version 6, True never did."""
    if run_symmetric_if_possible is None:
        return
    if run_symmetric_if_possible:
        raise with_guide(
            NotImplementedError(
                f"{owner}(): `run_symmetric_if_possible=True` was never implemented (it raised in version 4, too). "
                "Leave it out."
            )
        )
    warnings.warn(
        f"{owner}(): `run_symmetric_if_possible` is deprecated and has no effect. It works until version 6: leave it "
        "out." + guide(),
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )


def _check_ground_effect(owner: str, ground_effect: bool | None, ground_effect_height: Any) -> bool:
    """
    Return whether an analysis (`VortexLatticeMethod`, `AVL`) has a ground: `ground_effect_height` alone turns it on. The
    deprecated `ground_effect` works until version 6 where it agrees with the height, and raises where it does not.
    """
    has_ground = ground_effect_height is not None
    if ground_effect is None:
        return has_ground
    if ground_effect and not has_ground:  # Version 4 put the ground at z = 0
        raise with_guide(
            ValueError(
                f"{owner}(): with `ground_effect=True`, give the z-location of the ground, in geometry axes, as "
                "`ground_effect_height`, and leave out `ground_effect`: the height alone turns the ground on."
            )
        )
    if not ground_effect and has_ground:
        raise with_guide(
            ValueError(
                f"{owner}(): `ground_effect=False` and a `ground_effect_height` disagree. For a ground, give only "
                "`ground_effect_height`, which turns it on; for none, leave out both."
            )
        )
    warnings.warn(
        f"{owner}(): `ground_effect` is deprecated, and works until version 6: leave it out, as "
        "`ground_effect_height` alone turns the ground on." + guide(),
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )
    return has_ground


def _get_single_operating_point(
    op_point: OperatingPoint, subject: str
) -> OperatingPoint:
    """
    Get an operating point without arrays. A batch of one becomes a single point, and larger ones raise an error.
    `subject` says what can't handle these.
    """
    shape = op_point._batch_shape()
    if shape == ():
        return op_point
    if np.prod(shape) > 1:
        raise ValueError(
            f"{subject} can't take a batch of operating points (here of shape {shape}), but only a single operating "
            "point. Make a loop over them, such as `[... for i in range(len(op_point))]` with `op_point[i]`."
        )
    return op_point[(0,) * len(shape)]


def _arms(points: np.ndarray, xyz_ref) -> list[np.ndarray]:
    """
    Get N points (Nx3) relative to the moment reference point, which is also the center of rotation, as components: each
    N x 1 for one reference point, or N x K for K of them, one for each operating point of a vector (see
    `aerosandbox.common._check_vectors()`).
    """
    reference = _as_vector_array(xyz_ref)
    if np.ndim(reference) == 1:  # As a row
        return _components(np.add(points, -np.reshape(reference, (1, 3))))
    return [
        np.add(np.reshape(points[:, i], (-1, 1)), -np.reshape(reference[..., i], (1, -1)))
        for i in range(3)
    ]


def _relative_to(points: np.ndarray, xyz_ref) -> np.ndarray:
    """
    Get N points (Nx3) relative to the moment reference point, which is also the center of rotation: Nx3 for one
    reference point, or K x N x 3 for K of them, one for each operating point of a vector (see
    `aerosandbox.common._check_vectors()`).
    """
    return np.add(points, -np.expand_dims(_as_vector_array(xyz_ref), -2))


def _get_single_reference_point(xyz_ref, subject: str) -> np.ndarray:
    """
    Get the moment reference point as a single point, of shape (3,). A batch of one becomes it, and larger ones raise an
    error. `subject` says what can't handle these.
    """
    point = _as_vector_array(xyz_ref)
    if np.ndim(point) > 1 and np.size(point) > 3:
        raise ValueError(
            f"{subject} needs a single reference point `xyz_ref`, but here is a batch of shape {np.shape(point)[:-1]}. Make "
            "a loop over them, with `xyz_ref=points[i]`."
        )
    return np.reshape(point, 3)


def _get_points_on_strip(
    x_over_c: float | np.ndarray,
    leading_edge_vertices: np.ndarray,
    trailing_edge_vertices: np.ndarray,
    wake_direction: np.ndarray,
) -> np.ndarray:
    """
    Get points on the edges of flat strips that lie along their own trailing vortices.

    As in AVL, the lattice does not follow the twist (or the camber) of the wing, which only turns the
    normal vectors. This is the standard linearization for thin wings. If vortices lay on the twisted
    surface, their trailing legs would pass above or below the rest of their strip. Narrow strips,
    such as those at a wing tip, then give wild results. And if a wing has dihedral and twist at its
    root, its two halves would not meet there, since each twists about its own spanwise axis.

    Parameters
    ----------
    x_over_c : float | np.ndarray
        Where the points lie along the chord. A scalar, or Nx1.
    leading_edge_vertices, trailing_edge_vertices : np.ndarray
        The leading and trailing edges of the wing at N strip edges, in geometry axes [m]. Nx3.
    wake_direction : np.ndarray
        The direction of the trailing vortices: a unit vector in geometry axes.

    Returns
    -------
    np.ndarray
        The points, in geometry axes [m]. Nx3.
    """
    chord_vectors = trailing_edge_vertices - leading_edge_vertices
    lengths = (np.sum(chord_vectors**2, axis=1) + 1e-30) ** 0.5
    # A length has no derivative at zero, as at a pointed wing tip. There, the x-component has almost the right one.
    chords = np.where(lengths > 1e-14, lengths, chord_vectors[:, 0])
    distances = x_over_c * np.reshape(chords, (-1, 1))
    return leading_edge_vertices + distances @ np.reshape(wake_direction, (1, -1))


def _compute_freestream_velocities(
    op_point: OperatingPoint, arms: list[np.ndarray]
) -> list[np.ndarray]:
    """
    Compute the velocity of the undisturbed air at points that move with the airplane.

    Parameters
    ----------
    op_point : OperatingPoint
        The operating point, which may be vectorized (length K).
    arms : list[np.ndarray]
        The N points, relative to the center of rotation, in geometry axes [m], as components, each N x 1 or N x K (see
        `_arms()`).

    Returns
    -------
    list[np.ndarray]
        The components of the freestream velocity plus that due to rotation, in geometry axes [m/s].
    """
    steady_velocity = op_point.convert_axes(
        -op_point.velocity, 0, 0, from_axes="wind", to_axes="geometry"
    )
    # The air turns the other way than the airplane. The signs convert from body to geometry axes.
    angular_velocity = [-op_point.p, op_point.q, -op_point.r]
    rotation_velocities = _cross(arms, [_wide(x, op_point) for x in angular_velocity])
    return [
        np.add(_wide(steady, op_point), rotation)
        for steady, rotation in zip(steady_velocity, rotation_velocities)
    ]


def _add_velocity_field(
    velocities: list[np.ndarray],
    added_velocity: Callable[[np.ndarray], np.ndarray] | None,
    points: np.ndarray,
) -> list[np.ndarray]:
    """
    Add the `added_velocity` of an analysis, a function of points, to velocities at N points, given as components, each
    N x 1 or N x K. Without a field, return them as they are. The points are an Nx3 array, in geometry axes [m].
    """
    return _add_velocities(
        velocities, None if added_velocity is None else added_velocity(points)
    )


def _add_velocities(
    velocities: list[np.ndarray], added: np.ndarray | None
) -> list[np.ndarray]:
    """
    Add the values of an `added_velocity` at N points, an Nx3 array, to velocities there, given as components, each N x 1
    or N x K. Without them (None), return the velocities as they are.
    """
    if added is None:
        return velocities
    return [
        np.add(velocity, np.reshape(added[..., i], (-1, 1)))
        for i, velocity in enumerate(velocities)
    ]


def _compute_filament_loads(
    op_point: OperatingPoint,
    xyz_ref: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    vortex_strengths: np.ndarray,
    centers: np.ndarray | None = None,
    induced_velocities: list[np.ndarray] | None = None,
    added_velocity: Callable[[np.ndarray], np.ndarray] | None = None,
    added_at_centers: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Compute the loads on straight vortex filaments, by the Kutta-Joukowski theorem.

    Parameters
    ----------
    op_point : OperatingPoint
        The operating point, which may be vectorized (length K).
    xyz_ref : np.ndarray
        The moment reference point, which is also the center of rotation, in geometry axes [m]: one, or one for each of
        the K operating points (see `_arms()`).
    start, end : np.ndarray
        The ends of each of the N filaments, in geometry axes [m]. The circulation runs from `start`
        to `end`. Nx3.
    vortex_strengths : np.ndarray
        The strength of each filament [m^2/s]. NxK.
    centers : np.ndarray | None
        The point on each filament whose velocity counts, and where the force acts, in geometry axes
        [m]. Nx3. Defaults to the middle.
    induced_velocities : list[np.ndarray] | None
        The velocities at `centers`, in geometry axes [m/s], in addition to those of the freestream
        and the rotation. Defaults to zero.
    added_velocity : Callable[[np.ndarray], np.ndarray] | None
        The velocity field that the analysis adds to the freestream, as its argument of this name.
    added_at_centers : np.ndarray | None
        Its values at `centers`, Nx3, where they are known: then they are taken in place of `added_velocity`.

    Returns
    -------
    tuple[list[np.ndarray], list[np.ndarray]]
        The force [N] on each filament and its moment about `xyz_ref` [Nm], in geometry axes.
    """
    if centers is None:
        centers = (start + end) / 2
    arms = _arms(centers, xyz_ref)
    velocities = _compute_freestream_velocities(op_point, arms)
    if added_at_centers is None:
        velocities = _add_velocity_field(velocities, added_velocity, centers)
    else:
        velocities = _add_velocities(velocities, added_at_centers)
    if induced_velocities is not None:
        velocities = [a + b for a, b in zip(velocities, induced_velocities)]
    strengths = np.multiply(
        _wide(op_point.atmosphere.density(), op_point), vortex_strengths
    )
    forces = [
        component * strengths
        for component in _cross(velocities, _components(end - start))
    ]
    return forces, _cross(arms, forces)


def _compute_chordwise_leg_loads(
    op_point: OperatingPoint,
    xyz_ref: np.ndarray,
    left_vortex_vertices: np.ndarray,
    right_vortex_vertices: np.ndarray,
    left_trailing_edge_vertices: np.ndarray,
    right_trailing_edge_vertices: np.ndarray,
    vortex_strengths: np.ndarray,
    added_velocity: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Compute the loads on the parts of the trailing vortices that lie on the wing.

    Each horseshoe vortex leaves its bound leg along the chord, and becomes free only at the
    trailing edge. Up to there, it carries a force like the bound leg does, by the Kutta-Joukowski
    theorem. In sideslip or with roll and yaw rates, this gives much of the side force and of the
    rolling and yawing moments of a lifting wing. Without these, the forces of a symmetric wing
    cancel.

    As in AVL (Drela & Youngren, https://web.mit.edu/drela/Public/web/avl/), the velocity here is
    that of the freestream and of the rotation, plus `added_velocity`, without the induced velocity.

    Parameters
    ----------
    op_point : OperatingPoint
        The operating point, which may be vectorized (length K).
    xyz_ref : np.ndarray
        The moment reference point, which is also the center of rotation, in geometry axes [m].
    left_vortex_vertices, right_vortex_vertices : np.ndarray
        The ends of the bound leg of each of the N horseshoe vortices, in geometry axes [m]. Nx3.
    left_trailing_edge_vertices, right_trailing_edge_vertices : np.ndarray
        The points on the trailing edge behind these vertices, in geometry axes [m]. Nx3.
    vortex_strengths : np.ndarray
        The strength of each horseshoe vortex [m^2/s]. NxK.
    added_velocity : Callable[[np.ndarray], np.ndarray] | None
        The velocity field that the analysis adds to the freestream, as its argument of this name.

    Returns
    -------
    tuple[list[np.ndarray], list[np.ndarray]]
        The force [N] and the moment about `xyz_ref` [Nm] on both legs of each horseshoe vortex, in
        geometry axes.
    """
    # The circulation runs from the left trailing edge to the bound leg, and back on the right.
    left_forces, left_moments = _compute_filament_loads(
        op_point,
        xyz_ref,
        start=left_trailing_edge_vertices,
        end=left_vortex_vertices,
        vortex_strengths=vortex_strengths,
        added_velocity=added_velocity,
    )
    right_forces, right_moments = _compute_filament_loads(
        op_point,
        xyz_ref,
        start=right_vortex_vertices,
        end=right_trailing_edge_vertices,
        vortex_strengths=vortex_strengths,
        added_velocity=added_velocity,
    )
    return (
        [left + right for left, right in zip(left_forces, right_forces)],
        [left + right for left, right in zip(left_moments, right_moments)],
    )


def _compute_wake_drag_influences(
    left_vertices: np.ndarray,
    right_vertices: np.ndarray,
    centers: np.ndarray,
    left_wake_vertices: np.ndarray,
    right_wake_vertices: np.ndarray,
    wake_direction: np.ndarray,
    vortex_core_radius: float,
    solid_core_radius: np.ndarray | tuple[np.ndarray, ...],
) -> np.ndarray:
    """
    Compute the induced drag that the wakes of some strips cause on others, far downstream.

    Far downstream (in the "Trefftz plane"), the wake of each strip is a pair of straight vortices.
    By the conservation of energy, the induced drag of a strip is that of its circulation in half of
    the velocity that all of these pairs induce there. This is much more accurate than the drag from
    the velocities at the wing itself, which converge very slowly with the number of strips where the
    vortices bend, such as at the root of a swept wing. AVL's manual, too, calls this drag "generally
    more reliable" (Drela & Youngren, https://web.mit.edu/drela/Public/web/avl/).

    Parameters
    ----------
    left_vertices, right_vertices : np.ndarray
        The left and right ends of the trailing edge of the M strips whose drag we want, in geometry
        axes [m]. Mx3.
    centers : np.ndarray
        The point between these two whose velocity counts, in geometry axes [m]. Mx3.
    left_wake_vertices, right_wake_vertices : np.ndarray
        Where the trailing vortices of the N strips that cause the drag begin, in geometry axes [m]. Nx3.
    wake_direction : np.ndarray
        The direction of the trailing vortices: a unit vector in geometry axes.
    vortex_core_radius, solid_core_radius : float, np.ndarray
        The radii of the vortex cores [m], as in `calculate_induced_velocity_horseshoe()`. The second is an
        Mx1 array, for the M strips, or a tuple of them.

    Returns
    -------
    np.ndarray
        An MxN matrix A [-]. If the N strips have the circulations `gammas_wake`, and the M strips
        `gammas`, then `density * gammas * (A @ gammas_wake)` is the drag of each of the M strips [N].
    """

    def project(vectors):
        """Get the components of vectors in the Trefftz plane, as a list of columns."""
        along_wake = np.reshape(vectors @ wake_direction, (-1, 1))
        return _components(vectors - along_wake @ np.reshape(wake_direction, (1, -1)))

    spans, centers = project(right_vertices - left_vertices), project(centers)

    def compute(vertices):
        offsets = [
            np.add(center, -np.reshape(vertex, (1, -1)))
            for center, vertex in zip(centers, project(vertices))
        ]
        distance_squared = sum(offset**2 for offset in offsets)
        return (
            sum(offset * span for offset, span in zip(offsets, spans))
            / (distance_squared + vortex_core_radius**2)
            * _get_solid_core_factor(distance_squared, solid_core_radius)
        )

    return (compute(left_wake_vertices) - compute(right_wake_vertices)) / (4 * np.pi)
