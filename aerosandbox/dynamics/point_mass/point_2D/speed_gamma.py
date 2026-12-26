from aerosandbox.common import _Results
from aerosandbox.dynamics.point_mass.point_3D.speed_gamma_track import (
    DynamicsPointMass3DSpeedGammaTrack,
)
from aerosandbox.weights.mass_properties import MassProperties
from aerosandbox.numpy.typing import Vectorizable


class DynamicsPointMass2DSpeedGamma(DynamicsPointMass3DSpeedGammaTrack):
    """
    Simulate point-mass dynamics in 2D, with velocity parameterized in speed-gamma space.

    Dynamics instance:

    * simulating a point mass
    * in 2D
    * with velocity parameterized in speed-gamma space.

    State variables:

    * `x_e`: x-position, in Earth axes. [meters]
    * `z_e`: z-position, in Earth axes. [meters]
    * `speed`: Speed; equivalent to u_w, the x-velocity in wind axes. [m/s]
    * `gamma`: Flight path angle. [rad]

    Indirect control variables:

    * `alpha_deg`: Angle of attack. [degrees]

    Control variables:

    * `Fx_w`: Force along the wind-x axis. [N]
    * `Fz_w`: Force along the wind-z axis. [N]

    At zero speed, the direction of motion is undefined, and the equations of motion divide by zero. So, give
    the speed an initial guess that is not zero. For trajectories that start or end at rest, use
    `DynamicsPointMass2DCartesian`.
    """

    def __init__(
        self,
        mass_props: MassProperties | None = None,
        x_e: Vectorizable = 0,
        z_e: Vectorizable = 0,
        speed: Vectorizable = 0,
        gamma: Vectorizable = 0,
        *,
        alpha_deg: Vectorizable = 0,
    ):
        # Initialize state variables
        self.mass_props = MassProperties(mass=0) if mass_props is None else mass_props
        self.x_e = x_e
        self.y_e = 0
        self.z_e = z_e
        self.speed = speed
        self.gamma = gamma
        self.track = 0
        self.bank = 0

        # Initialize indirect control variables
        self.alpha_deg = alpha_deg
        self.beta_deg = 0
        self.bank = 0

        # Initialize control variables
        self.Fx_w = 0
        self.Fy_w = 0
        self.Fz_w = 0

    @property
    def state(self) -> dict[str, Vectorizable]:
        return {
            "x_e": self.x_e,
            "z_e": self.z_e,
            "speed": self.speed,
            "gamma": self.gamma,
        }

    @property
    def control_variables(self) -> dict[str, Vectorizable]:
        return _Results(
            {
                "alpha_deg": self.alpha_deg,
                "Fx_w": self.Fx_w,
                "Fz_w": self.Fz_w,
            }
        )

    def state_derivatives(self) -> dict[str, Vectorizable]:
        derivatives = super().state_derivatives()
        return {k: derivatives[k] for k in self.state.keys()}


if __name__ == "__main__":
    dyn = DynamicsPointMass2DSpeedGamma()
