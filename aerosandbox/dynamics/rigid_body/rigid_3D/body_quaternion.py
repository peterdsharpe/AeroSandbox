import numpy as onp

from aerosandbox.dynamics.rigid_body.rigid_3D.body_euler import (
    DynamicsRigidBody3DBodyEuler,
)
import aerosandbox.numpy as np
from aerosandbox.weights.mass_properties import MassProperties
from aerosandbox.numpy.typing import Array, Vectorizable
from typing import Any, Self


class DynamicsRigidBody3DBodyQuaternion(DynamicsRigidBody3DBodyEuler):
    """
    Simulate rigid-body dynamics in 3D, with velocity in body axes and the attitude as a quaternion.

    The same as `DynamicsRigidBody3DBodyEuler`, but the attitude is a quaternion instead of the Euler angles, so that
    nothing is singular: use it for loops, tail-sitters, flips, and tumbles, where the pitch angle reaches ±90°.

    State variables:

    * `x_e`, `y_e`, `z_e`: position, in Earth axes. [meters]
    * `u_b`, `v_b`, `w_b`: velocity, in body axes. [m/s]
    * `q0`, `q1`, `q2`, `q3`: the attitude, as a quaternion, scalar first. [-]
    * `p`, `q`, `r`: angular velocity, in body axes. [rad/sec]

    The control variables are those of `DynamicsRigidBody3DBodyEuler`: `Fx_b`, `Fy_b`, `Fz_b`, `Mx_b`, `My_b`, `Mz_b`,
    and the angular momenta `hx_b`, `hy_b`, `hz_b`.

    Below, Q = (q0, q1, q2, q3) is the quaternion; `q` is the pitch rate, as in the Euler class.

    Q turns body axes into Earth axes: v_earth = Q * v_body * conj(Q), by Hamilton's product, so that
    q0 = cos(angle / 2) and (q1, q2, q3) = sin(angle / 2) * axis for a turn by `angle` about `axis`, the same in both
    axes. Its rotation matrix is that of the Euler angles, R_z(psi) @ R_y(theta) @ R_x(phi), and its derivative is
    Q * (0, p, q, r) / 2 (Stevens, Lewis, and Johnson, "Aircraft Control and Simulation", 3rd ed., Wiley, 2016,
    Ch. 1, on quaternions).

    The attitude is that of Q / |Q|, for a quaternion of any length but zero: the rotation matrix and the Euler angles
    divide by |Q|^2. The equations of motion keep |Q| constant, so there is no constraint to add: start with |Q| = 1,
    as `from_euler_angles()` and `from_rotation_matrix()` give. Discrete time steps change it by the order of their
    own error.

    Q and -Q are the same attitude. Over time, the quaternion moves on continuously: after a full turn, it is -Q of
    the start, and after two, Q again. So:

    * Fix the quaternion at the start, by all four components. This also sets |Q| = 1.
    * Constrain the attitude at the end by three components, or by quantities that are the same for Q and -Q, such as
      `phi`, `theta`, `psi`, or the axes from `convert_axes()`. All four components give an equality more than the
      attitude has degrees of freedom, as |Q| is fixed already.
    * Take initial guesses from `from_euler_angles()` with continuous angles, or from `from_rotation_matrix()`: both
      give a quaternion that does not jump to -Q between points.

    `phi`, `theta`, and `psi` are computed from the quaternion. `Trim` and `get_modes()` don't use a dynamics class:
    give them `dyn.op_point`, which is the same for both classes.

    The mass properties, `mass_props`, are in geometry axes (x aft, y toward the right wingtip, z up), as
    `Airplane.mass_properties()` gives them.

    Parameters
    ----------
    added_mass : Array | None
        By name: the added mass of the air, as for `DynamicsRigidBody3DBodyEuler`. Experimental: may change in any 5.x
        release.

    Examples
    --------
    A body that spins at 1 rad/s about its y-axis pitches up through 90° without trouble:

    >>> dyn = asb.DynamicsRigidBody3DBodyQuaternion(
    >>>     asb.MassProperties(mass=1, Ixx=1, Iyy=1, Izz=1), q=1
    >>> )
    >>> loop = dyn.simulate(np.linspace(0, 2 * np.pi, 9), lambda dyn: None)
    >>> print(np.degrees(loop.theta))  # 0, 45, 90, 45, 0, -45, -90, -45, 0
    """

    def __init__(
        self,
        mass_props: MassProperties | None = None,
        x_e: Vectorizable = 0,
        y_e: Vectorizable = 0,
        z_e: Vectorizable = 0,
        u_b: Vectorizable = 0,
        v_b: Vectorizable = 0,
        w_b: Vectorizable = 0,
        q0: Vectorizable = 1,
        q1: Vectorizable = 0,
        q2: Vectorizable = 0,
        q3: Vectorizable = 0,
        p: Vectorizable = 0,
        q: Vectorizable = 0,
        r: Vectorizable = 0,
        *,
        added_mass: Array | None = None,
    ):
        # Initialize state variables
        self.mass_props = MassProperties(mass=0) if mass_props is None else mass_props
        self.added_mass = added_mass  # See `DynamicsRigidBody3DBodyEuler`
        self.x_e = x_e
        self.y_e = y_e
        self.z_e = z_e
        self.u_b = u_b
        self.v_b = v_b
        self.w_b = w_b
        self.q0 = q0
        self.q1 = q1
        self.q2 = q2
        self.q3 = q3
        self.p = p
        self.q = q
        self.r = r

        # Initialize control variables
        self.Fx_b = 0
        self.Fy_b = 0
        self.Fz_b = 0
        self.Mx_b = 0
        self.My_b = 0
        self.Mz_b = 0
        self.hx_b = 0
        self.hy_b = 0
        self.hz_b = 0

    @classmethod
    def from_euler_angles(
        cls,
        mass_props: MassProperties | None = None,
        phi: Vectorizable = 0,
        theta: Vectorizable = 0,
        psi: Vectorizable = 0,
        **state: Any,
    ) -> Self:
        """
        Make an instance whose attitude is given by Euler angles, in the convention of `DynamicsRigidBody3DBodyEuler`.

        It is smooth in the angles, which may be variables of an optimization, and gives a quaternion that moves on
        continuously where they do, also beyond ±180°.

        Parameters
        ----------
        mass_props : MassProperties | None
            The mass properties, in geometry axes.
        phi, theta, psi : Vectorizable
            Roll, pitch, and yaw angle. [rad]
        **state : Any
            The other states, such as `u_b` or `p`.

        Returns
        -------
        Self
            A new instance, with a quaternion of length 1.

        Examples
        --------
        >>> dyn = asb.DynamicsRigidBody3DBodyQuaternion.from_euler_angles(theta=np.pi / 2, u_b=10)
        >>> print(dyn.q0, dyn.q2)  # cos(45°), sin(45°)
        """
        s_phi, c_phi = np.sin(phi / 2), np.cos(phi / 2)
        s_the, c_the = np.sin(theta / 2), np.cos(theta / 2)
        s_psi, c_psi = np.sin(psi / 2), np.cos(psi / 2)
        return cls(
            mass_props,
            q0=c_phi * c_the * c_psi + s_phi * s_the * s_psi,
            q1=s_phi * c_the * c_psi - c_phi * s_the * s_psi,
            q2=c_phi * s_the * c_psi + s_phi * c_the * s_psi,
            q3=c_phi * c_the * s_psi - s_phi * s_the * c_psi,
            **state,
        )

    @classmethod
    def from_rotation_matrix(
        cls,
        mass_props: MassProperties | None = None,
        rotation_matrix: onp.ndarray | None = None,
        **state: Any,
    ) -> Self:
        """
        Make an instance whose attitude is given by a rotation matrix, from body axes to Earth axes.

        This is the matrix whose columns are the body axes in Earth axes, as `np.rotation_matrix_from_euler_angles()`
        gives it. It takes numbers only (e.g., for initial guesses, or a measured attitude): which formula is
        accurate depends on the matrix, so the result is not smooth in it.

        Parameters
        ----------
        mass_props : MassProperties | None
            The mass properties, in geometry axes. First, as in `from_euler_angles()` and the constructor.
        rotation_matrix : onp.ndarray
            The rotation matrix, of shape (3, 3), or (N, 3, 3) for N points of a trajectory.
        **state : Any
            The other states, such as `u_b` or `p`.

        Returns
        -------
        Self
            A new instance, with a quaternion of length 1. For a trajectory, each quaternion is the one of Q and -Q
            that is nearer to the one before, so that guesses do not jump between them.

        Examples
        --------
        >>> rot = np.rotation_matrix_from_euler_angles(pitch_angle=np.pi / 2)
        >>> dyn = asb.DynamicsRigidBody3DBodyQuaternion.from_rotation_matrix(rotation_matrix=rot)
        >>> print(np.degrees(dyn.theta))  # 90
        """
        if not (mass_props is None or isinstance(mass_props, MassProperties)) or isinstance(
            rotation_matrix, MassProperties
        ):
            raise TypeError(
                "`from_rotation_matrix()` takes `mass_props` first, as `from_euler_angles()` and the constructor, and then "
                "`rotation_matrix`: write `from_rotation_matrix(mass_props, rotation_matrix)`, or give them by name."
            )
        if rotation_matrix is None:
            raise TypeError("`from_rotation_matrix()` needs `rotation_matrix`.")
        if np.is_symbolic(rotation_matrix):
            raise TypeError(
                "`from_rotation_matrix()` takes numbers. In an optimization, use `from_euler_angles()`, or the "
                "quaternion itself."
            )
        rot = onp.asarray(rotation_matrix, dtype=float)
        if rot.ndim not in (2, 3) or rot.shape[-2:] != (3, 3):
            raise ValueError(
                f"`rotation_matrix` must have the shape (3, 3), or (N, 3, 3) for N points of a trajectory, not "
                f"{rot.shape}."
                + (
                    " The points come first: pass `np.moveaxis(rotation_matrix, -1, 0)`."
                    if rot.ndim == 3 and rot.shape[:2] == (3, 3)
                    else ""
                )
            )
        # To half of the digits of its numbers: a measured matrix is orthogonal only to its precision
        dtype = onp.asarray(rotation_matrix).dtype
        tol = float(onp.finfo(dtype if dtype.kind == "f" else float).eps) ** 0.5
        if not all(np.is_valid_rotation_matrix(r, tol) for r in rot.reshape(-1, 3, 3)):
            raise ValueError(
                "`rotation_matrix` is not a rotation: orthogonal, with a determinant of 1. For N points of a trajectory, "
                "its shape is (N, 3, 3), with the points first."
            )
        rot = onp.moveaxis(rot, (-2, -1), (0, 1))  # The entries first, as the formulas below take them
        # 4 q q^T, from the diagonal and the sums and differences of the other entries
        trace = rot[0, 0] + rot[1, 1] + rot[2, 2]
        diagonal = [1 + trace] + [1 + 2 * rot[i, i] - trace for i in range(3)]
        q0q1, q0q2, q0q3 = (
            rot[2, 1] - rot[1, 2],
            rot[0, 2] - rot[2, 0],
            rot[1, 0] - rot[0, 1],
        )
        q1q2, q1q3, q2q3 = (
            rot[0, 1] + rot[1, 0],
            rot[0, 2] + rot[2, 0],
            rot[1, 2] + rot[2, 1],
        )
        outer = onp.array(
            [
                [diagonal[0], q0q1, q0q2, q0q3],
                [q0q1, diagonal[1], q1q2, q1q3],
                [q0q2, q1q2, diagonal[2], q2q3],
                [q0q3, q1q3, q2q3, diagonal[3]],
            ]
        )
        # The row of the largest component is 4 q_i q, the most accurate
        largest = onp.asarray(onp.argmax(onp.array(diagonal), axis=0))
        row = onp.take_along_axis(outer, largest[None, None], axis=0)[0]
        quaternion = row / onp.sqrt(onp.take_along_axis(row, largest[None], axis=0))
        quaternion = quaternion / onp.linalg.norm(quaternion, axis=0)
        if quaternion.ndim > 1:  # Along a trajectory, no jumps between Q and -Q
            steps = onp.sum(quaternion[:, 1:] * quaternion[:, :-1], axis=0)
            signs = onp.cumprod(onp.where(steps < 0, -1.0, 1.0), axis=0)
            quaternion[:, 1:] *= signs
        return cls(
            mass_props, **dict(zip(["q0", "q1", "q2", "q3"], quaternion)), **state
        )

    @property
    def state(self):
        return {
            "x_e": self.x_e,
            "y_e": self.y_e,
            "z_e": self.z_e,
            "u_b": self.u_b,
            "v_b": self.v_b,
            "w_b": self.w_b,
            "q0": self.q0,
            "q1": self.q1,
            "q2": self.q2,
            "q3": self.q3,
            "p": self.p,
            "q": self.q,
            "r": self.r,
        }

    @property
    def phi(self) -> Vectorizable:
        """Return the roll angle [rad], from -π to π, in the convention of `DynamicsRigidBody3DBodyEuler`."""
        q0, q1, q2, q3 = self.q0, self.q1, self.q2, self.q3
        return np.arctan2(2 * (q2 * q3 + q0 * q1), q0**2 - q1**2 - q2**2 + q3**2)

    @property
    def theta(self) -> Vectorizable:
        """
        Return the pitch angle [rad], from -π/2 to π/2, in the convention of `DynamicsRigidBody3DBodyEuler`.

        At ±π/2, the derivatives of the Euler angles are infinite, but those of the quaternion are not.
        """
        q0, q1, q2, q3 = self.q0, self.q1, self.q2, self.q3
        cos_times_norm = (
            (q0**2 + q1**2 - q2**2 - q3**2) ** 2 + (2 * (q1 * q2 + q0 * q3)) ** 2
        ) ** 0.5
        return np.arctan2(2 * (q0 * q2 - q1 * q3), cos_times_norm)

    @property
    def psi(self) -> Vectorizable:
        """Return the yaw angle [rad], from -π to π, in the convention of `DynamicsRigidBody3DBodyEuler`."""
        q0, q1, q2, q3 = self.q0, self.q1, self.q2, self.q3
        return np.arctan2(2 * (q1 * q2 + q0 * q3), q0**2 + q1**2 - q2**2 - q3**2)

    def _body_to_earth(self) -> list[list[Vectorizable]]:
        """Give the rotation matrix from body axes to Earth axes of Q / |Q|, as a list of its rows."""
        q0, q1, q2, q3 = self.q0, self.q1, self.q2, self.q3
        scale = 1 / (q0**2 + q1**2 + q2**2 + q3**2)
        return [
            [
                (q0**2 + q1**2 - q2**2 - q3**2) * scale,
                2 * (q1 * q2 - q0 * q3) * scale,
                2 * (q1 * q3 + q0 * q2) * scale,
            ],
            [
                2 * (q1 * q2 + q0 * q3) * scale,
                (q0**2 - q1**2 + q2**2 - q3**2) * scale,
                2 * (q2 * q3 - q0 * q1) * scale,
            ],
            [
                2 * (q1 * q3 - q0 * q2) * scale,
                2 * (q2 * q3 + q0 * q1) * scale,
                (q0**2 - q1**2 - q2**2 + q3**2) * scale,
            ],
        ]

    def state_derivatives(self) -> dict[str, Vectorizable]:
        """
        Compute the state derivatives (i.e., equations of motion) for a body in 3D space.

        Those of the velocity and the angular velocity are those of `DynamicsRigidBody3DBodyEuler`, and that of the
        quaternion Q = (q0, q1, q2, q3) is Q * (0, p, q, r) / 2.

        Returns
        -------
        dict[str, Vectorizable]
            The time derivative of each of the 13 states, by name, in the order of `state`.
        """
        u, v, w = self.u_b, self.v_b, self.w_b
        p, q, r = self.p, self.q, self.r
        q0, q1, q2, q3 = self.q0, self.q1, self.q2, self.q3
        d_u, d_v, d_w, d_p, d_q, d_r = self._velocity_and_rate_derivatives()
        d_xe, d_ye, d_ze = (
            row[0] * u + row[1] * v + row[2] * w for row in self._body_to_earth()
        )
        return {
            "x_e": d_xe,
            "y_e": d_ye,
            "z_e": d_ze,
            "u_b": d_u,
            "v_b": d_v,
            "w_b": d_w,
            "q0": -(p * q1 + q * q2 + r * q3) / 2,
            "q1": (p * q0 + r * q2 - q * q3) / 2,
            "q2": (q * q0 - r * q1 + p * q3) / 2,
            "q3": (r * q0 + q * q1 - p * q2) / 2,
            "p": d_p,
            "q": d_q,
            "r": d_r,
        }
