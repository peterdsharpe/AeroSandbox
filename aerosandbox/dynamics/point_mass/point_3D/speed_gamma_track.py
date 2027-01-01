from aerosandbox.common import _Results
from aerosandbox.dynamics.point_mass.common_point_mass import (
    _DynamicsPointMassBaseClass,
    _DynamicsAxes,
    _vector_components,
    _numbers_by_position,
)
from aerosandbox.weights.mass_properties import MassProperties
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import PointLike, Vectorizable


class DynamicsPointMass3DSpeedGammaTrack(_DynamicsPointMassBaseClass):
    """
    Simulate point-mass dynamics in 3D, with velocity parameterized in speed-gamma-track space.

    Dynamics instance:

    * simulating a point mass
    * in 3D
    * with velocity parameterized in speed-gamma-track space

    State variables:

    * `x_e`: x-position, in Earth axes. [meters]
    * `y_e`: y-position, in Earth axes. [meters]
    * `z_e`: z-position, in Earth axes. [meters]
    * `speed`: Speed; equivalent to u_w, the x-velocity in wind axes. [m/s]
    * `gamma`: Flight path angle. [radians]
    * `track`: Track angle. [radians]
        * Track of 0 == North == aligned with x_e axis
        * Track of np.pi / 2 == East == aligned with y_e axis

    Indirect control variables:

    * `alpha_deg`: Angle of attack. [degrees]
    * `beta_deg`: Sideslip angle. [degrees]
    * `bank`: Bank angle. [radians]

    Control variables:

    * `Fx_w`: Force along the wind-x axis. [N]
    * `Fy_w`: Force along the wind-y axis. [N]
    * `Fz_w`: Force along the wind-z axis. [N]

    At zero speed, the direction of motion is undefined, and the equations of motion divide by zero. So, give
    the speed an initial guess that is not zero. For trajectories that start or end at rest, use
    `DynamicsPointMass3DCartesian`.
    """

    def __init__(
        self,
        mass_props: MassProperties | None = None,
        x_e: Vectorizable = 0,
        y_e: Vectorizable = 0,
        z_e: Vectorizable = 0,
        speed: Vectorizable = 0,
        gamma: Vectorizable = 0,
        track: Vectorizable = 0,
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
        self.speed = speed
        self.gamma = gamma
        self.track = track

        # Initialize indirect control variables
        self.alpha_deg = alpha_deg
        self.beta_deg = beta_deg
        self.bank = bank

        # Initialize control variables
        self.Fx_w = 0
        self.Fy_w = 0
        self.Fz_w = 0

    @property
    def state(self) -> dict[str, Vectorizable]:
        return {
            "x_e": self.x_e,
            "y_e": self.y_e,
            "z_e": self.z_e,
            "speed": self.speed,
            "gamma": self.gamma,
            "track": self.track,
        }

    @property
    def control_variables(self) -> dict[str, Vectorizable]:
        return _Results(
            {
                "alpha_deg": self.alpha_deg,
                "beta_deg": self.beta_deg,
                "bank": self.bank,
                "Fx_w": self.Fx_w,
                "Fy_w": self.Fy_w,
                "Fz_w": self.Fz_w,
            }
        )

    def state_derivatives(self) -> dict[str, Vectorizable]:
        d_speed = self.Fx_w / self.mass_props.mass

        sb = np.sin(self.bank)
        cb = np.cos(self.bank)

        force_gamma_direction = (
            -cb * self.Fz_w - sb * self.Fy_w
        )  # Force in the direction that acts to increase gamma
        force_track_direction = (
            -sb * self.Fz_w + cb * self.Fy_w
        )  # Force in the direction that acts to increase track

        d_gamma = force_gamma_direction / self.mass_props.mass / self.speed
        d_track = (
            force_track_direction
            / self.mass_props.mass
            / self.speed
            / np.cos(self.gamma)
        )

        return {
            "x_e": self.u_e,
            "y_e": self.v_e,
            "z_e": self.w_e,
            "speed": d_speed,
            "gamma": d_gamma,
            "track": d_track,
        }

    @property
    def u_e(self):
        """
        Return the x-velocity in Earth axes [m/s], computed from speed, gamma, and track.
        """
        return self.speed * np.cos(self.gamma) * np.cos(self.track)

    @property
    def v_e(self):
        """
        Return the y-velocity in Earth axes [m/s], computed from speed, gamma, and track.
        """
        return self.speed * np.cos(self.gamma) * np.sin(self.track)

    @property
    def w_e(self):
        """
        Return the z-velocity in Earth axes [m/s], computed from speed and gamma.
        """
        return -self.speed * np.sin(self.gamma)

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

        if from_axes == "earth" or to_axes == "earth":
            rot_w_to_e = np.rotation_matrix_from_euler_angles(
                roll_angle=self.bank,
                pitch_angle=self.gamma,
                yaw_angle=self.track,
                as_array=False,
            )

        if from_axes == "wind":
            x_w = x_from
            y_w = y_from
            z_w = z_from
        elif from_axes == "earth":
            x_w = (
                rot_w_to_e[0][0] * x_from
                + rot_w_to_e[1][0] * y_from
                + rot_w_to_e[2][0] * z_from
            )
            y_w = (
                rot_w_to_e[0][1] * x_from
                + rot_w_to_e[1][1] * y_from
                + rot_w_to_e[2][1] * z_from
            )
            z_w = (
                rot_w_to_e[0][2] * x_from
                + rot_w_to_e[1][2] * y_from
                + rot_w_to_e[2][2] * z_from
            )
        else:
            x_w, y_w, z_w = self.op_point.convert_axes(
                x_from, y_from, z_from, from_axes=from_axes, to_axes="wind"
            )

        if to_axes == "wind":
            x_to = x_w
            y_to = y_w
            z_to = z_w
        elif to_axes == "earth":
            x_to = (
                rot_w_to_e[0][0] * x_w + rot_w_to_e[0][1] * y_w + rot_w_to_e[0][2] * z_w
            )
            y_to = (
                rot_w_to_e[1][0] * x_w + rot_w_to_e[1][1] * y_w + rot_w_to_e[1][2] * z_w
            )
            z_to = (
                rot_w_to_e[2][0] * x_w + rot_w_to_e[2][1] * y_w + rot_w_to_e[2][2] * z_w
            )
        else:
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
        axes: _DynamicsAxes = "wind",
    ) -> None:
        """
        Add a force (in whichever axis system you choose) to this Dynamics instance.

        Note that, for this class, the default axis system is `axes="wind"` (this class's native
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
        Fx_w, Fy_w, Fz_w = self.convert_axes(
            x_from=Fx, y_from=Fy, z_from=Fz, from_axes=axes, to_axes="wind"
        )
        self.Fx_w = self.Fx_w + Fx_w
        self.Fy_w = self.Fy_w + Fy_w
        self.Fz_w = self.Fz_w + Fz_w


if __name__ == "__main__":
    dyn = DynamicsPointMass3DSpeedGammaTrack()
