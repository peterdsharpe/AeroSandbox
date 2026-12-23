import aerosandbox.numpy as np
from aerosandbox.performance import OperatingPoint


def _compute_chordwise_leg_loads(
    op_point: OperatingPoint,
    xyz_ref: np.ndarray,
    left_vortex_vertices: np.ndarray,
    right_vortex_vertices: np.ndarray,
    left_trailing_edge_vertices: np.ndarray,
    right_trailing_edge_vertices: np.ndarray,
    vortex_strengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the loads on the parts of the trailing vortices that lie on the wing.

    Each horseshoe vortex leaves its bound leg along the chord, and becomes free only at the
    trailing edge. Up to there, it carries a force like the bound leg does, by the Kutta-Joukowski
    theorem. In sideslip or with roll and yaw rates, this gives much of the side force and of the
    rolling and yawing moments of a lifting wing. Without these, the forces of a symmetric wing
    cancel.

    As in AVL (Drela & Youngren, https://web.mit.edu/drela/Public/web/avl/), the velocity here is
    that of the freestream and of the rotation, without the induced velocity.

    Parameters
    ----------
    op_point : OperatingPoint
        The operating point.
    xyz_ref : np.ndarray
        The moment reference point, which is also the center of rotation, in geometry axes [m].
    left_vortex_vertices, right_vortex_vertices : np.ndarray
        The ends of the bound leg of each of the N horseshoe vortices, in geometry axes [m]. Nx3.
    left_trailing_edge_vertices, right_trailing_edge_vertices : np.ndarray
        The points on the trailing edge behind these vertices, in geometry axes [m]. Nx3.
    vortex_strengths : np.ndarray
        The strength of each horseshoe vortex [m^2/s].

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The force [N] and the moment about `xyz_ref` [Nm] on both legs of each horseshoe vortex, in
        geometry axes. Both are Nx3.
    """
    xyz_ref = np.reshape(np.array(xyz_ref), (1, -1))
    freestream_velocity = np.reshape(
        op_point.compute_freestream_velocity_geometry_axes(), (1, -1)
    )

    def leg_loads(start, end):
        arm = np.add((start + end) / 2, -xyz_ref)
        velocities = np.add(
            freestream_velocity, op_point.compute_rotation_velocity_geometry_axes(arm)
        )
        forces = (
            op_point.atmosphere.density()
            * np.cross(velocities, end - start, axis=1)
            * np.reshape(vortex_strengths, (-1, 1))
        )
        return forces, np.cross(arm, forces, axis=1)

    # The circulation runs from the left trailing edge to the bound leg, and back on the right.
    left_forces, left_moments = leg_loads(
        left_trailing_edge_vertices, left_vortex_vertices
    )
    right_forces, right_moments = leg_loads(
        right_vortex_vertices, right_trailing_edge_vertices
    )
    return left_forces + right_forces, left_moments + right_moments
