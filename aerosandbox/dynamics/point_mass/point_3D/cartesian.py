from aerosandbox.common import _Results
from aerosandbox.dynamics.point_mass.common_point_mass import (
    _DynamicsPointMassBaseClass,
    _DynamicsAxes,
    _one_at_rest,
    _vector_components,
    _numbers_by_position,
)
from aerosandbox.weights.mass_properties import MassProperties
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import PointLike, Vectorizable


class DynamicsPointMass3DCartesian(_DynamicsPointMassBaseClass):
    """
    Simulate point-mass dynamics in 3D, with velocity parameterized in Cartesian coordinates.

    Dynamics instance:

    * simulating a point mass
    * in 3D
    * with velocity parameterized in Cartesian coordinates

    State variables:

    * `x_e`: x-position, in Earth axes. [meters]
    * `y_e`: y-position, in Earth axes. [meters]
    * `z_e`: z-position, in Earth axes. [meters]
    * `u_e`: x-velocity, in Earth axes. [m/s]
    * `v_e`: y-velocity, in Earth axes. [m/s]
    * `w_e`: z-velocity, in Earth axes. [m/s]

    Indirect control variables:

    * `alpha_deg`: Angle of attack. [degrees]
    * `beta_deg`: Sideslip angle. [degrees]
    * `bank`: Bank angle. [radians]

    Control variables:

    * `Fx_e`: Force along the Earth-x axis. [N]
    * `Fy_e`: Force along the Earth-y axis. [N]
    * `Fz_e`: Force along the Earth-z axis. [N]
    """

    def __init__(
        self,
        mass_props: MassProperties | None = None,
        x_e: Vectorizable = 0,
        y_e: Vectorizable = 0,
        z_e: Vectorizable = 0,
        u_e: Vectorizable = 0,
        v_e: Vectorizable = 0,
        w_e: Vectorizable = 0,
        *,
        alpha_deg: Vectorizable = 0,
        beta_deg: Vectorizable = 0,
        bank: Vectorizable = 0,
    ):
        # Initialize state variables
        self.mass_props = MassProperties(mass=0) if mass_props is None else mass_props
        self.x_e = x_e
        self.y_e = y_e
        self.z_e = z_e
        self.u_e = u_e
        self.v_e = v_e
        self.w_e = w_e

        # Initialize indirect control variables
        self.alpha_deg = alpha_deg
        self.beta_deg = beta_deg
        self.bank = bank

        # Initialize control variables
        self.Fx_e = 0
        self.Fy_e = 0
        self.Fz_e = 0

    @property
    def state(self) -> dict[str, Vectorizable]:
        return {
            "x_e": self.x_e,
            "y_e": self.y_e,
            "z_e": self.z_e,
            "u_e": self.u_e,
            "v_e": self.v_e,
            "w_e": self.w_e,
        }

    @property
    def control_variables(self) -> dict[str, Vectorizable]:
        return _Results(
            {
                "alpha_deg": self.alpha_deg,
                "beta_deg": self.beta_deg,
                "bank": self.bank,
                "Fx_e": self.Fx_e,
                "Fy_e": self.Fy_e,
                "Fz_e": self.Fz_e,
            }
        )

    def state_derivatives(self) -> dict[str, Vectorizable]:
        return {
            "x_e": self.u_e,
            "y_e": self.v_e,
            "z_e": self.w_e,
            "u_e": self.Fx_e / self.mass_props.mass,
            "v_e": self.Fy_e / self.mass_props.mass,
            "w_e": self.Fz_e / self.mass_props.mass,
        }

    @property
    def speed(self) -> float:
        """
        Return the speed [m/s], computed from the Earth-axes velocity components.
        """
        return (
            self.u_e**2
            + self.v_e**2
            + self.w_e**2
            + 1e-30  # To avoid gradient singularities
        ) ** 0.5

    @property
    def gamma(self):
        """
        Return the flight path angle, in radians.

        Positive flight path angle indicates positive vertical speed.
        """
        return np.arctan2(
            -self.w_e,
            (self.u_e**2 + self.v_e**2 + 1e-30)  # To avoid gradient singularities
            ** 0.5
            + _one_at_rest(self.u_e**2 + self.v_e**2 + self.w_e**2),
        )

    @property
    def track(self):
        """
        Return the track angle, in radians.

        * Track of 0 == North == aligned with x_e axis
        * Track of np.pi / 2 == East == aligned with y_e axis
        """
        return np.arctan2(
            self.v_e,
            self.u_e + _one_at_rest(self.u_e**2 + self.v_e**2),
        )

    def convert_axes(
        self,
        x_from: Vectorizable,
        y_from: Vectorizable,
        z_from: Vectorizable,
        from_axes: _DynamicsAxes,
        to_axes: _DynamicsAxes,
    ) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
        if from_axes == to_axes:
            return x_from, y_from, z_from

        if not (from_axes == "earth" and to_axes == "earth"):
            rot_w_to_e = np.rotation_matrix_from_euler_angles(
                roll_angle=self.bank,
                pitch_angle=self.gamma,
                yaw_angle=self.track,
                as_array=False,
            )

        if from_axes == "earth":
            x_e = x_from
            y_e = y_from
            z_e = z_from
        elif from_axes == "wind":
            x_e = (
                rot_w_to_e[0][0] * x_from
                + rot_w_to_e[0][1] * y_from
                + rot_w_to_e[0][2] * z_from
            )
            y_e = (
                rot_w_to_e[1][0] * x_from
                + rot_w_to_e[1][1] * y_from
                + rot_w_to_e[1][2] * z_from
            )
            z_e = (
                rot_w_to_e[2][0] * x_from
                + rot_w_to_e[2][1] * y_from
                + rot_w_to_e[2][2] * z_from
            )
        else:
            x_w, y_w, z_w = self.op_point.convert_axes(
                x_from, y_from, z_from, from_axes=from_axes, to_axes="wind"
            )
            x_e = (
                rot_w_to_e[0][0] * x_w + rot_w_to_e[0][1] * y_w + rot_w_to_e[0][2] * z_w
            )
            y_e = (
                rot_w_to_e[1][0] * x_w + rot_w_to_e[1][1] * y_w + rot_w_to_e[1][2] * z_w
            )
            z_e = (
                rot_w_to_e[2][0] * x_w + rot_w_to_e[2][1] * y_w + rot_w_to_e[2][2] * z_w
            )

        if to_axes == "earth":
            x_to = x_e
            y_to = y_e
            z_to = z_e
        elif to_axes == "wind":
            x_to = (
                rot_w_to_e[0][0] * x_e + rot_w_to_e[1][0] * y_e + rot_w_to_e[2][0] * z_e
            )
            y_to = (
                rot_w_to_e[0][1] * x_e + rot_w_to_e[1][1] * y_e + rot_w_to_e[2][1] * z_e
            )
            z_to = (
                rot_w_to_e[0][2] * x_e + rot_w_to_e[1][2] * y_e + rot_w_to_e[2][2] * z_e
            )
        else:
            x_w = (
                rot_w_to_e[0][0] * x_e + rot_w_to_e[1][0] * y_e + rot_w_to_e[2][0] * z_e
            )
            y_w = (
                rot_w_to_e[0][1] * x_e + rot_w_to_e[1][1] * y_e + rot_w_to_e[2][1] * z_e
            )
            z_w = (
                rot_w_to_e[0][2] * x_e + rot_w_to_e[1][2] * y_e + rot_w_to_e[2][2] * z_e
            )
            x_to, y_to, z_to = self.op_point.convert_axes(
                x_w, y_w, z_w, from_axes="wind", to_axes=to_axes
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
        axes: _DynamicsAxes = "earth",
    ) -> None:
        """
        Add a force (in whichever axis system you choose) to this Dynamics instance.

        Note that, for this class, the default axis system is `axes="earth"` (this class's native
        axis system), which differs from other Dynamics classes. So always give `axes` in code that
        works with several of them.

        Parameters
        ----------
        Fx, Fy, Fz : Vectorizable
            Force in the x-, y- and z-direction in the axis system chosen, by name if arrays. [N]
        force : PointLike | None
            The whole force, of shape `(..., 3)`, such as `aero["F_w"]`, in place of its components. [N]
        axes : Literal["geometry", "body", "wind", "stability", "earth"]
            The axis system that the specified force is in.
        """
        if force is not None:
            Fx, Fy, Fz = _vector_components(force, "force", rows_in_version_4=False)
        Fx_e, Fy_e, Fz_e = self.convert_axes(
            x_from=Fx, y_from=Fy, z_from=Fz, from_axes=axes, to_axes="earth"
        )
        self.Fx_e = self.Fx_e + Fx_e
        self.Fy_e = self.Fy_e + Fy_e
        self.Fz_e = self.Fz_e + Fz_e


if __name__ == "__main__":
    dyn = DynamicsPointMass3DCartesian()
