import aerosandbox.numpy as np
from aerosandbox.dynamics.point_mass.common_point_mass import (
    _DynamicsPointMassBaseClass,
    _DynamicsAxes,
    _one_at_rest,
)
from abc import ABC, abstractmethod
from aerosandbox import OperatingPoint, Atmosphere
from aerosandbox.numpy.typing import PointLike, Vectorizable


class _DynamicsRigidBodyBaseClass(_DynamicsPointMassBaseClass, ABC):
    # TODO: add method for force at offset (i.e., add moment and force)

    @abstractmethod
    def add_moment(
        self,
        Mx: Vectorizable = 0,
        My: Vectorizable = 0,
        Mz: Vectorizable = 0,
        *,
        moment: PointLike | None = None,
        axes: _DynamicsAxes = "body",
    ) -> None:
        """
        Add a moment (in whichever axis system you choose) to this Dynamics instance.

        Give a vector, such as a result of an analysis, as `add_moment(moment=aero["M_b"], axes="body")`, or its
        components by name, as `add_moment(My=pitching_moment, axes="body")`. By position, components can only be
        numbers; arrays raise a `TypeError`, as in `add_force()`.

        Parameters
        ----------
        Mx : Vectorizable
            Moment about the x-axis in the axis system chosen. Assumed these moments are applied
            about the center of mass. [Nm]
        My : Vectorizable
            Moment about the y-axis in the axis system chosen. Assumed these moments are applied
            about the center of mass. [Nm]
        Mz : Vectorizable
            Moment about the z-axis in the axis system chosen. Assumed these moments are applied
            about the center of mass. [Nm]
        moment : PointLike | None
            The whole moment, of shape `(..., 3)`, in place of its components. [Nm]
        axes : Literal["geometry", "body", "wind", "stability", "earth"]
            The axis system that the specified moment is in. One of:

            * "geometry"
            * "body"
            * "wind"
            * "stability"
            * "earth"

        Returns
        -------
        None
            (Operates in-place.)
        """
        pass

    @property
    def op_point(self):
        return OperatingPoint(
            atmosphere=Atmosphere(altitude=self.altitude),
            velocity=self.speed,
            alpha_deg=self.alpha_deg,
            beta_deg=self.beta_deg,
            p=self.p,
            q=self.q,
            r=self.r,
        )

    @property
    def alpha_deg(self):
        """Return the angle of attack [deg]."""
        return np.arctan2d(
            self.w_b,
            self.u_b + _one_at_rest(self.u_b**2 + self.w_b**2),
        )

    @property
    def beta_deg(self):
        """Return the sideslip angle, in degrees."""
        return np.arctan2d(
            self.v_b,
            (self.u_b**2 + self.w_b**2 + 1e-30)  # To avoid gradient singularities
            ** 0.5
            + _one_at_rest(self.u_b**2 + self.v_b**2 + self.w_b**2),
        )

    @property
    def rotational_kinetic_energy(self):
        """
        Compute the kinetic energy [J] from rotational motion.

            KE = 0.5 * omega^T @ I @ omega

        where `omega = [p, q, r]` is the angular velocity vector and `I` is the inertia tensor
        (about the center of mass), including the products of inertia, both in body axes.
        `mass_props` is in geometry axes, where x and z point the other way, so `Ixy` and `Iyz`
        change their signs. They are the inertia-tensor *elements* (i.e., I12 = -sum(m * x * y),
        etc.); see the `MassProperties` docstring.

        Returns
        -------
        float
            Kinetic energy [J]
        """
        return 0.5 * (
            self.mass_props.Ixx * self.p**2
            + self.mass_props.Iyy * self.q**2
            + self.mass_props.Izz * self.r**2
        ) + (
            self.mass_props.Ixz * self.p * self.r
            - self.mass_props.Ixy * self.p * self.q
            - self.mass_props.Iyz * self.q * self.r
        )

    @property
    def kinetic_energy(self):
        return self.translational_kinetic_energy + self.rotational_kinetic_energy
