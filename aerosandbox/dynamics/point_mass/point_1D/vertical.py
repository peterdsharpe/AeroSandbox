from aerosandbox.dynamics.point_mass.point_3D.cartesian import (
    DynamicsPointMass3DCartesian,
)
from aerosandbox.weights.mass_properties import MassProperties
from aerosandbox.numpy.typing import Vectorizable


class DynamicsPointMass1DVertical(DynamicsPointMass3DCartesian):
    """
    Simulate point-mass dynamics in 1D, oriented vertically.

    Dynamics instance:

    * simulating a point mass
    * in 1D, oriented vertically (i.e., the .add_gravity_force() method will have an effect)

    State variables:

    * `z_e`: z-position, in Earth axes. [meters]
    * `w_e`: z-velocity, in Earth axes. [m/s]

    Control variables:

    * `Fz_e`: Force along the Earth-z axis. [N]
    """

    def __init__(
        self,
        mass_props: MassProperties | None = None,
        z_e: Vectorizable = 0,
        w_e: Vectorizable = 0,
    ):
        # Initialize state variables
        self.mass_props = MassProperties(mass=0) if mass_props is None else mass_props
        self.x_e = 0
        self.y_e = 0
        self.z_e = z_e
        self.u_e = 0
        self.v_e = 0
        self.w_e = w_e

        # Initialize indirect control variables
        self.alpha_deg = 0
        self.beta_deg = 0
        self.bank = 0

        # Initialize control variables
        self.Fx_e = 0
        self.Fy_e = 0
        self.Fz_e = 0

    @property
    def state(self) -> dict[str, Vectorizable]:
        return {
            "z_e": self.z_e,
            "w_e": self.w_e,
        }

    @property
    def control_variables(self) -> dict[str, Vectorizable]:
        return {
            "Fz_e": self.Fz_e,
        }

    def state_derivatives(self) -> dict[str, Vectorizable]:
        derivatives = super().state_derivatives()
        return {k: derivatives[k] for k in self.state.keys()}


if __name__ == "__main__":
    dyn = DynamicsPointMass1DVertical()
