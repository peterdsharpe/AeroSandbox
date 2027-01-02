"""Rotation matrix utilities for the AeroSandbox NumPy-like interface.

This module provides functions for generating rotation matrices in 2D and 3D.
"""

from typing import Literal, overload
from aerosandbox.numpy._dispatch import is_number as _is_number, numpy as _onp
from aerosandbox.numpy.typing import Vectorizable, ArrayLike, Array

# What `aerosandbox.numpy` takes from here
__all__ = ["rotation_matrix_2D", "rotation_matrix_3D", "rotation_matrix_from_euler_angles", "is_valid_rotation_matrix"]

# A principal axis, for `rotation_matrix_3D()`
_Axis = Literal["x", "y", "z", "X", "Y", "Z"]


def _as_matrix(rot: list[list[Vectorizable]]) -> Array:
    """The array of the entries of a matrix, with the shape of the batch of their arrays first: (..., n, n)."""
    entries = [entry for row in rot for entry in row]
    if all(getattr(entry, "ndim", 0) == 0 for entry in entries):  # Numbers (`np.ndim()` would make arrays of them)
        return _onp.array(rot)
    n = len(rot)
    if _is_number(entries):  # NumPy's arrays: one array of the rows, whose two axes then go last (a view)
        if len({getattr(entry, "shape", ()) for entry in entries}) > 1:  # Constant entries, as 0 and 1, take the batch's shape
            entries = _onp.broadcast_arrays(*entries)
            rot = [list(entries[i * n : (i + 1) * n]) for i in range(n)]
        matrix = _onp.array(rot)
        return matrix.transpose((*range(2, matrix.ndim), 0, 1))
    # Gives the constant entries the same shape as the others
    entries = _onp.broadcast_arrays(*entries)
    return _onp.reshape(_onp.stack(entries, axis=-1), _onp.shape(entries[0]) + (len(rot), len(rot)))


@overload
def rotation_matrix_2D(
    angle: Vectorizable,
    as_array: Literal[True] = True,
) -> Array: ...


@overload
def rotation_matrix_2D(
    angle: Vectorizable,
    as_array: Literal[False],
) -> list[list[Vectorizable]]: ...


def rotation_matrix_2D(
    angle: Vectorizable,
    as_array: bool = True,
) -> Array | list[list[Vectorizable]]:
    """Give the 2D rotation matrix for a counterclockwise rotation.

    Parameters
    ----------
    angle : Vectorizable
        Angle by which to rotate, in radians.
    as_array : bool, optional
        If True (default), return an array. If False, return a list of lists.

    Returns
    -------
    Array | list[list[Vectorizable]]
        The 2x2 rotation matrix: for an array of angles, of the shape `angle.shape + (2, 2)`, so that `R @ v[..., None]`
        turns a vector for each angle. The entries of the list of lists have the shape of `angle`.
    """
    s = _onp.sin(angle)
    c = _onp.cos(angle)
    rot: list[list[Vectorizable]] = [[c, -s], [s, c]]
    if as_array:
        return _as_matrix(rot)
    else:
        return rot


@overload
def rotation_matrix_3D(
    angle: Vectorizable,
    axis: ArrayLike | _Axis,
    as_array: Literal[True] = True,
    axis_already_normalized: bool = False,
) -> Array: ...


@overload
def rotation_matrix_3D(
    angle: Vectorizable,
    axis: ArrayLike | _Axis,
    as_array: Literal[False],
    axis_already_normalized: bool = False,
) -> list[list[Vectorizable]]: ...


def rotation_matrix_3D(
    angle: Vectorizable,
    axis: ArrayLike | _Axis,
    as_array: bool = True,
    axis_already_normalized: bool = False,
) -> Array | list[list[Vectorizable]]:
    """Give the 3D rotation matrix for a rotation about a given axis.

    An implementation of the axis-angle rotation matrix formula.

    Parameters
    ----------
    angle : Vectorizable
        The angle to rotate by, in radians. Direction of rotation corresponds
        to the right-hand rule. Can be vectorized.
    axis : ArrayLike | str
        The axis to rotate about. Can be:

        - A string: 'x', 'y', or 'z' for principal axes
        - An array of shape (3,), or (..., 3) for an axis of each case of a
          batch, with the components along the last axis
        - A list or tuple ``[x, y, z]``, one axis, whose components are
          numbers or arrays of a batch that broadcast, as in AeroSandbox 4

        Before AeroSandbox 5.0, an array of a batch of axes had the shape
        (3, N); for N other than 3, that raises a `ValueError` now.
    as_array : bool, optional
        If True (default), return an array. If False, return a list of lists.
    axis_already_normalized : bool, optional
        If True, skip axis normalization for speed. Default is False.

    Returns
    -------
    Array | list[list[Vectorizable]]
        The 3x3 rotation matrix: for a batch of angles or axes, of the shape of the batch and then (3, 3), so that
        `R @ v[..., None]` turns a vector for each case. The entries of the list of lists have the shape of the batch.

    References
    ----------
    .. [1] https://en.wikipedia.org/wiki/Rotation_matrix#Rotation_matrix_from_axis_and_angle
    """
    s = _onp.sin(angle)
    c = _onp.cos(angle)

    if isinstance(axis, str):
        if axis.lower() == "x":
            rot = [[1, 0, 0], [0, c, -s], [0, s, c]]
        elif axis.lower() == "y":
            rot = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        elif axis.lower() == "z":
            rot = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        else:
            raise ValueError("If `axis` is a string, it must be `x`, `y`, or `z`.")
    else:
        if isinstance(axis, (list, tuple)):  # One vector [x, y, z], by the rule for vectors (`common._check_vectors()`)
            if len(axis) != 3 or any(isinstance(u, (list, tuple)) for u in axis):
                raise ValueError(
                    "`axis` is a list of other than three numbers or arrays, but a list is one axis [x, y, z], whose x, y and z may "
                    "be arrays of a batch. Write `np.array(axes)` for a list of axes [[x, y, z], ...], or "
                    "`[np.array(xs), np.array(ys), np.array(zs)]` for lists of components [xs, ys, zs]."
                )
            ux, uy, uz = axis
        else:
            shape = _onp.shape(axis)
            if len(shape) == 0 or shape[-1] != 3:
                raise ValueError(
                    f"`axis` must be `x`, `y`, `z`, a list [x, y, z], or an array of the shape (3,) or (..., 3), not "
                    f"{shape}."
                    + (
                        " Before AeroSandbox 5.0, a batch of axes had the shape (3, N): pass `list(axis)` or"
                        " `np.moveaxis(axis, 0, -1)`."
                        if shape[:1] == (3,)
                        else ""
                    )
                )
            if len(shape) > 1:
                axis = _onp.asarray(axis)
            ux = axis[..., 0] if len(shape) > 1 else axis[0]
            uy = axis[..., 1] if len(shape) > 1 else axis[1]
            uz = axis[..., 2] if len(shape) > 1 else axis[2]

        if not axis_already_normalized:
            norm = (ux**2 + uy**2 + uz**2) ** 0.5
            ux = ux / norm
            uy = uy / norm
            uz = uz / norm

        rot = [
            [
                c + ux**2 * (1 - c),
                ux * uy * (1 - c) - uz * s,
                ux * uz * (1 - c) + uy * s,
            ],
            [
                uy * ux * (1 - c) + uz * s,
                c + uy**2 * (1 - c),
                uy * uz * (1 - c) - ux * s,
            ],
            [
                uz * ux * (1 - c) - uy * s,
                uz * uy * (1 - c) + ux * s,
                c + uz**2 * (1 - c),
            ],
        ]

    if as_array:
        return _as_matrix(rot)
    else:
        return rot


@overload
def rotation_matrix_from_euler_angles(
    roll_angle: Vectorizable = 0,
    pitch_angle: Vectorizable = 0,
    yaw_angle: Vectorizable = 0,
    as_array: Literal[True] = True,
) -> Array: ...


@overload
def rotation_matrix_from_euler_angles(
    roll_angle: Vectorizable = 0,
    pitch_angle: Vectorizable = 0,
    yaw_angle: Vectorizable = 0,
    as_array: Literal[False] = ...,
) -> list[list[Vectorizable]]: ...


def rotation_matrix_from_euler_angles(
    roll_angle: Vectorizable = 0,
    pitch_angle: Vectorizable = 0,
    yaw_angle: Vectorizable = 0,
    as_array: bool = True,
) -> Array | list[list[Vectorizable]]:
    """Give the rotation matrix corresponding to Euler angle rotations.

    Uses the standard (yaw, pitch, roll) Euler angle convention where:

    1. First, a rotation about x is applied (roll)
    2. Second, a rotation about y is applied (pitch)
    3. Third, a rotation about z is applied (yaw)

    In matrix form: R = R_z(yaw) @ R_y(pitch) @ R_x(roll).

    To transform from body axes to earth axes, pre-multiply your vector:

        vector_earth = rotation_matrix_from_euler_angles(...) @ vector_body

    Parameters
    ----------
    roll_angle : Vectorizable, optional
        Rotation about the x-axis, in radians. Default is 0.
    pitch_angle : Vectorizable, optional
        Rotation about the y-axis, in radians. Default is 0.
    yaw_angle : Vectorizable, optional
        Rotation about the z-axis, in radians. Default is 0.
    as_array : bool, optional
        If True (default), return an array. If False, return a list of lists.

    Returns
    -------
    Array | list[list[Vectorizable]]
        The 3x3 rotation matrix: for arrays of angles, of their broadcast shape and then (3, 3), so that
        `R @ v[..., None]` turns a vector for each case. The entries of the list of lists have the shape of the angles.

    References
    ----------
    .. [1] http://planning.cs.uiuc.edu/node102.html
    """
    sa = _onp.sin(yaw_angle)
    ca = _onp.cos(yaw_angle)
    sb = _onp.sin(pitch_angle)
    cb = _onp.cos(pitch_angle)
    sc = _onp.sin(roll_angle)
    cc = _onp.cos(roll_angle)

    rot = [
        [ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc],
        [sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc],
        [-sb, cb * sc, cb * cc],
    ]

    if as_array:
        return _as_matrix(rot)
    else:
        return rot


def is_valid_rotation_matrix(a: Array, tol: float = 1e-9) -> bool | Array:
    """Check whether a matrix satisfies the properties of a rotation matrix.

    Tests for:

    - Volume-preserving (determinant = 1)
    - Right-handedness of output reference frame
    - Orthogonality of output reference frame

    Parameters
    ----------
    a : Array
        The matrix to test, or a batch of them, of shape (..., n, n).
    tol : float, optional
        Tolerance for floating-point comparisons. Default is 1e-9, for double precision: in single precision, give
        about 1e-6.

    Returns
    -------
    bool
        True if the matrix is a valid rotation matrix, False otherwise. For a batch, an array of these, of shape (...).
    """
    is_volume_preserving_and_right_handed = _onp.abs(_onp.linalg.det(a) - 1) < tol
    eye_approx = _onp.swapaxes(a, -1, -2) @ a
    is_orthogonality_preserving = _onp.all(_onp.abs(eye_approx - _onp.eye(_onp.shape(a)[-1])) < tol, axis=(-2, -1))
    valid = is_volume_preserving_and_right_handed & is_orthogonality_preserving
    return bool(valid) if _onp.ndim(a) == 2 else valid
