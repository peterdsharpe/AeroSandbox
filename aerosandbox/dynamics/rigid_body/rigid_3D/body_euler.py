from aerosandbox.dynamics.rigid_body.common_rigid_body import (
    _DynamicsRigidBodyBaseClass,
)
import aerosandbox.numpy as np
from aerosandbox.weights.mass_properties import MassProperties
from aerosandbox.numpy.typing import Array, PointLike, Vectorizable
from aerosandbox.dynamics.point_mass.common_point_mass import _DynamicsAxes, _numbers_by_position, _vector_components


def _sincos(x):
    """
    Compute the sine and cosine of `x` [radians], and remove rounding errors from their zeros.

    For example, `np.cos(np.pi / 2)` gives 6e-17, and this gives exactly 0. (Only for plain numbers.)

    Returns
    -------
    tuple
        A tuple of (sin(x), cos(x)).
    """
    return tuple(
        np.zeros_like(value)
        if np.is_number(value) and np.all(np.abs(value) < 1e-15)
        else value
        for value in (np.sin(x), np.cos(x))
    )


class DynamicsRigidBody3DBodyEuler(_DynamicsRigidBodyBaseClass):
    """
    Simulate rigid-body dynamics in 3D, with velocity in body axes and angles as Euler angles.

    Dynamics instance:

    * simulating a rigid body
    * in 3D
    * with velocity parameterized in body axes
    * and angle parameterized in Euler angles

    State variables:

    * `x_e`: x-position, in Earth axes. [meters]
    * `y_e`: y-position, in Earth axes. [meters]
    * `z_e`: z-position, in Earth axes. [meters]
    * `u_b`: x-velocity, in body axes. [m/s]
    * `v_b`: y-velocity, in body axes. [m/s]
    * `w_b`: z-velocity, in body axes. [m/s]
    * `phi`: roll angle. Uses yaw-pitch-roll Euler angle convention. [rad]
    * `theta`: pitch angle. Uses yaw-pitch-roll Euler angle convention. [rad]
    * `psi`: yaw angle. Uses yaw-pitch-roll Euler angle convention. [rad]
    * `p`: x-angular-velocity, in body axes. [rad/sec]
    * `q`: y-angular-velocity, in body axes. [rad/sec]
    * `r`: z-angular-velocity, in body axes. [rad/sec]

    Control variables:

    * `Fx_b`: Force along the body-x axis. [N]
    * `Fy_b`: Force along the body-y axis. [N]
    * `Fz_b`: Force along the body-z axis. [N]
    * `Mx_b`: Moment about the body-x axis. [Nm]
    * `My_b`: Moment about the body-y axis. [Nm]
    * `Mz_b`: Moment about the body-z axis. [Nm]
    * `hx_b`: Angular momentum (e.g., propellers) about the body-x axis. [kg*m^2/sec]
    * `hy_b`: Angular momentum (e.g., propellers) about the body-y axis. [kg*m^2/sec]
    * `hz_b`: Angular momentum (e.g., propellers) about the body-z axis. [kg*m^2/sec]

    The mass properties, `mass_props`, are in geometry axes (x aft, y toward the right wingtip, z up), as
    `Airplane.mass_properties()` gives them.

    Parameters
    ----------
    added_mass : Array | None
        By name: the added mass of the air, a matrix (..., 6, 6) in body axes about the center of gravity, for
        [u_b, v_b, w_b, p, q, r], such as from `asb.added_mass()`. The equations of motion then solve
        (M + M_a) d[u_b, v_b, w_b, p, q, r]/dt = F - (the terms of the velocity, with the body's own mass M only), as the
        docstring of `asb.added_mass()` explains. None (the default) leaves it out. Experimental: may change in any 5.x
        release.
    """

    added_mass: Array | None = None  # Also for the 2D subclass, which has none, and for objects saved before it

    def __init__(
        self,
        mass_props: MassProperties | None = None,
        x_e: Vectorizable = 0,
        y_e: Vectorizable = 0,
        z_e: Vectorizable = 0,
        u_b: Vectorizable = 0,
        v_b: Vectorizable = 0,
        w_b: Vectorizable = 0,
        phi: Vectorizable = 0,
        theta: Vectorizable = 0,
        psi: Vectorizable = 0,
        p: Vectorizable = 0,
        q: Vectorizable = 0,
        r: Vectorizable = 0,
        *,
        added_mass: Array | None = None,
    ):
        # Initialize state variables
        self.mass_props = MassProperties(mass=0) if mass_props is None else mass_props
        self.added_mass = added_mass
        self.x_e = x_e
        self.y_e = y_e
        self.z_e = z_e
        self.u_b = u_b
        self.v_b = v_b
        self.w_b = w_b
        self.phi = phi
        self.theta = theta
        self.psi = psi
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

    @property
    def state(self):
        return {
            "x_e": self.x_e,
            "y_e": self.y_e,
            "z_e": self.z_e,
            "u_b": self.u_b,
            "v_b": self.v_b,
            "w_b": self.w_b,
            "phi": self.phi,
            "theta": self.theta,
            "psi": self.psi,
            "p": self.p,
            "q": self.q,
            "r": self.r,
        }

    @property
    def control_variables(self):
        return {
            "Fx_b": self.Fx_b,
            "Fy_b": self.Fy_b,
            "Fz_b": self.Fz_b,
            "Mx_b": self.Mx_b,
            "My_b": self.My_b,
            "Mz_b": self.Mz_b,
            "hx_b": self.hx_b,
            "hy_b": self.hy_b,
            "hz_b": self.hz_b,
        }

    def state_derivatives(self):
        """
        Compute the state derivatives (i.e., equations of motion) for a body in 3D space.

        Based on Section 9.8.2 of Flight Vehicle Aerodynamics by Mark Drela.

        Returns
        -------
        dict
            Time derivatives of each of the 12 state variables, given in a dictionary:

                {
                    "xe"   : d_xe,
                    "ye"   : d_ye,
                    "ze"   : d_ze,
                    "u"    : d_u,
                    "v"    : d_v,
                    "w"    : d_w,
                    "phi"  : d_phi,
                    "theta": d_theta,
                    "psi"  : d_psi,
                    "p"    : d_p,
                    "q"    : d_q,
                    "r"    : d_r,
                }
        """
        ### Shorthand everything so we're not constantly "self."-ing:
        u = self.u_b
        v = self.v_b
        w = self.w_b
        phi = self.phi
        theta = self.theta
        psi = self.psi
        p = self.p
        q = self.q
        r = self.r
        d_u, d_v, d_w, d_p, d_q, d_r = self._velocity_and_rate_derivatives()

        # Do the trig
        sphi, cphi = _sincos(phi)
        sthe, cthe = _sincos(theta)
        spsi, cpsi = _sincos(psi)

        ##### Equations of Motion

        ### Position derivatives
        d_xe = (
            (cthe * cpsi) * u
            + (sphi * sthe * cpsi - cphi * spsi) * v
            + (cphi * sthe * cpsi + sphi * spsi) * w
        )
        d_ye = (
            (cthe * spsi) * u
            + (sphi * sthe * spsi + cphi * cpsi) * v
            + (cphi * sthe * spsi - sphi * cpsi) * w
        )
        d_ze = (-sthe) * u + (sphi * cthe) * v + (cphi * cthe) * w
        ### Angle derivatives
        if np.is_number(cthe) and np.all(cthe == 0):
            d_phi = 0
        else:
            d_phi = p + q * sphi * sthe / cthe + r * cphi * sthe / cthe

        d_theta = q * cphi - r * sphi

        if np.is_number(cthe) and np.all(cthe == 0):
            d_psi = 0
        else:
            d_psi = q * sphi / cthe + r * cphi / cthe

        return {
            "x_e": d_xe,
            "y_e": d_ye,
            "z_e": d_ze,
            "u_b": d_u,
            "v_b": d_v,
            "w_b": d_w,
            "phi": d_phi,
            "theta": d_theta,
            "psi": d_psi,
            "p": d_p,
            "q": d_q,
            "r": d_r,
        }

    def _velocity_and_rate_derivatives(self) -> tuple[Vectorizable, ...]:
        """
        Give the derivatives of `u_b`, `v_b`, `w_b`, `p`, `q`, and `r`, which do not depend on how the attitude is
        described.
        """
        u = self.u_b
        v = self.v_b
        w = self.w_b
        p = self.p
        q = self.q
        r = self.r
        X = self.Fx_b
        Y = self.Fy_b
        Z = self.Fz_b
        L = self.Mx_b
        M = self.My_b
        N = self.Mz_b
        self.mass_props._check_that_it_has_inertia()
        mass = self.mass_props.mass
        # From geometry axes to body axes, x and z change their signs.
        Ixx = self.mass_props.Ixx
        Iyy = self.mass_props.Iyy
        Izz = self.mass_props.Izz
        Ixy = -self.mass_props.Ixy
        Iyz = -self.mass_props.Iyz
        Ixz = self.mass_props.Ixz
        hx = self.hx_b
        hy = self.hy_b
        hz = self.hz_b

        ### Velocity derivatives
        d_u = (X / mass) - q * w + r * v
        d_v = (Y / mass) - r * u + p * w
        d_w = (Z / mass) - p * v + q * u

        ### Angular velocity derivatives
        RHS_L = (
            L
            - (Izz - Iyy) * q * r
            - Iyz * (q**2 - r**2)
            - Ixz * p * q
            + Ixy * p * r
            - hz * q
            + hy * r
        )
        RHS_M = (
            M
            - (Ixx - Izz) * r * p
            - Ixz * (r**2 - p**2)
            - Ixy * q * r
            + Iyz * q * p
            - hx * r
            + hz * p
        )
        RHS_N = (
            N
            - (Iyy - Ixx) * p * q
            - Ixy * (p**2 - q**2)
            - Iyz * r * p
            + Ixz * r * q
            - hy * p
            + hx * q
        )
        i11, i22, i33, i12, i23, i13 = np.linalg.inv_symmetric_3x3(
            Ixx, Iyy, Izz, Ixy, Iyz, Ixz
        )

        if self.added_mass is not None:  # (M + M_a) d(nu)/dt = M (the accelerations without it)
            rigid = [
                [mass, 0, 0, 0, 0, 0],
                [0, mass, 0, 0, 0, 0],
                [0, 0, mass, 0, 0, 0],
                [0, 0, 0, Ixx, Ixy, Ixz],
                [0, 0, 0, Ixy, Iyy, Iyz],
                [0, 0, 0, Ixz, Iyz, Izz],
            ]
            right = [mass * d_u, mass * d_v, mass * d_w, RHS_L, RHS_M, RHS_N]
            entries = [x for row in rigid for x in row] + right
            shape = np.broadcast_shapes(*[np.shape(x) for x in entries], np.shape(self.added_mass)[:-2])
            entries = [np.broadcast_to(x, shape) for x in entries]
            matrix = np.reshape(np.stack(entries[:36], axis=-1), (*shape, 6, 6)) + self.added_mass
            rates = np.linalg.solve(matrix, np.stack(entries[36:], axis=-1)[..., None])[..., 0]
            return tuple(rates[..., i] for i in range(6))

        d_p = i11 * RHS_L + i12 * RHS_M + i13 * RHS_N
        d_q = i12 * RHS_L + i22 * RHS_M + i23 * RHS_N
        d_r = i13 * RHS_L + i23 * RHS_M + i33 * RHS_N

        return d_u, d_v, d_w, d_p, d_q, d_r

    def _body_to_earth(self) -> list[list[Vectorizable]]:
        """Give the rotation matrix from body axes to Earth axes, as a list of its rows."""
        sphi, cphi = _sincos(self.phi)
        sthe, cthe = _sincos(self.theta)
        spsi, cpsi = _sincos(self.psi)
        return [
            [
                cthe * cpsi,
                sphi * sthe * cpsi - cphi * spsi,
                cphi * sthe * cpsi + sphi * spsi,
            ],
            [
                cthe * spsi,
                sphi * sthe * spsi + cphi * cpsi,
                cphi * sthe * spsi - sphi * cpsi,
            ],
            [-sthe, sphi * cthe, cphi * cthe],
        ]

    def convert_axes(
        self,
        x_from: Vectorizable,
        y_from: Vectorizable,
        z_from: Vectorizable,
        from_axes: _DynamicsAxes,
        to_axes: _DynamicsAxes,
    ) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
        """
        Convert a vector from one axis frame to another.

        Converts a vector [x_from, y_from, z_from], as given in the `from_axes` frame, to an
        equivalent vector [x_to, y_to, z_to], as given in the `to_axes` frame.

        Identical to OperatingPoint.convert_axes(), but adds in "earth" as a valid axis frame. For
        more documentation, see the docstring of OperatingPoint.convert_axes(). As there, write
        `*np.unstack(v, axis=-1)` for a vector `v` of shape `(..., 3)`, not `*v`, which passes its
        points.

        Both `from_axes` and `to_axes` should be a string, one of:

        * "geometry"
        * "body"
        * "wind"
        * "stability"
        * "earth"

        Parameters
        ----------
        x_from : Vectorizable
            x-component of the vector, in `from_axes` frame.
        y_from : Vectorizable
            y-component of the vector, in `from_axes` frame.
        z_from : Vectorizable
            z-component of the vector, in `from_axes` frame.
        from_axes : str
            The axes to convert from.
        to_axes : str
            The axes to convert to.

        Returns
        -------
        tuple[Vectorizable, Vectorizable, Vectorizable]
            The x-, y-, and z-components of the vector, in `to_axes` frame. Given as a tuple.
        """
        if from_axes == to_axes:
            return x_from, y_from, z_from

        if from_axes == "earth" or to_axes == "earth":
            rot = self._body_to_earth()

        if from_axes == "earth":
            x_b, y_b, z_b = (
                rot[0][i] * x_from + rot[1][i] * y_from + rot[2][i] * z_from
                for i in range(3)
            )
        else:
            x_b, y_b, z_b = self.op_point.convert_axes(
                x_from, y_from, z_from, from_axes=from_axes, to_axes="body"
            )

        if to_axes == "earth":
            x_to, y_to, z_to = (
                row[0] * x_b + row[1] * y_b + row[2] * z_b for row in rot
            )
        else:
            x_to, y_to, z_to = self.op_point.convert_axes(
                x_b, y_b, z_b, from_axes="body", to_axes=to_axes
            )

        return x_to, y_to, z_to

    @_numbers_by_position("force")
    def add_force(
        self,
        Fx: Vectorizable = 0,
        Fy: Vectorizable = 0,
        Fz: Vectorizable = 0,
        *,
        force: PointLike | None = None,
        axes: _DynamicsAxes = "body",
    ):
        """
        Add a force (in whichever axis system you choose) to this Dynamics instance.

        Note that, for this class, the default axis system is `axes="body"` (this class's native
        axis system), which differs from other Dynamics classes. So always give `axes` in code that
        works with several of them.

        Parameters
        ----------
        Fx, Fy, Fz : Vectorizable
            Force in the x-, y- and z-direction in the axis system chosen, by name if arrays. [N]
        force : PointLike | None
            The whole force, of shape `(..., 3)`, such as `aero["F_b"]`, in place of its components. [N]
        axes : Literal["geometry", "body", "wind", "stability", "earth"]
            The axis system that the specified force is in.
        """
        if force is not None:
            Fx, Fy, Fz = _vector_components(force, "force", rows_in_version_4=False)
        Fx_b, Fy_b, Fz_b = self.convert_axes(
            x_from=Fx, y_from=Fy, z_from=Fz, from_axes=axes, to_axes="body"
        )
        self.Fx_b = self.Fx_b + Fx_b
        self.Fy_b = self.Fy_b + Fy_b
        self.Fz_b = self.Fz_b + Fz_b

    @_numbers_by_position("moment")
    def add_moment(
        self,
        Mx: Vectorizable = 0,
        My: Vectorizable = 0,
        Mz: Vectorizable = 0,
        *,
        moment: PointLike | None = None,
        axes: _DynamicsAxes = "body",
    ):
        if moment is not None:
            Mx, My, Mz = _vector_components(moment, "moment", rows_in_version_4=False)
        Mx_b, My_b, Mz_b = self.convert_axes(
            x_from=Mx, y_from=My, z_from=Mz, from_axes=axes, to_axes="body"
        )
        self.Mx_b = self.Mx_b + Mx_b
        self.My_b = self.My_b + My_b
        self.Mz_b = self.Mz_b + Mz_b

    @property
    def speed(self):
        """Return the speed of the object, expressed as a scalar."""
        return (
            self.u_b**2
            + self.v_b**2
            + self.w_b**2
            + 1e-30  # To avoid gradient singularities
        ) ** 0.5

    # `alpha_deg` and `beta_deg` are inherited from _DynamicsRigidBodyBaseClass.


if __name__ == "__main__":
    import aerosandbox as asb

    dyn = DynamicsRigidBody3DBodyEuler(mass_props=asb.MassProperties(mass=1))
