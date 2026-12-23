import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy.integrate_discrete import integrate_discrete_intervals
from typing import Callable

import casadi as cas


class TubeSparBendingStructure(asb.ImplicitAnalysis):
    """
    Model the bending of a cantilever tube spar using Euler-Bernoulli beam theory.

    See the `__init__` method for details and usage examples.
    """

    @asb.ImplicitAnalysis.initialize
    def __init__(
        self,
        length: float,
        diameter_function: float | Callable[[np.ndarray], np.ndarray] | None = None,
        wall_thickness_function: float
        | Callable[[np.ndarray], np.ndarray]
        | None = None,
        bending_point_forces: dict[float, float] | None = None,
        bending_distributed_force_function: float
        | Callable[[np.ndarray], np.ndarray] = 0.0,
        points_per_point_load: int = 20,
        elastic_modulus_function: float
        | Callable[[np.ndarray], np.ndarray] = 175e9,  # Pa
        EI_guess: float | None = None,
        assume_thin_tube: bool = True,
    ):
        """
        Initialize a structural model that simulates bending of a cantilever tube spar.

        Based on beam theory (static, linear elasticity). This tube spar is assumed to have
        uniform wall thickness in the azimuthal direction, but not necessarily along its length.
        The diameter of the tube spar and elastic modulus may vary along its length.

        Governing equation is Euler-Bernoulli beam theory:

            (E * I * u(y)'')'' = q(y)

        where:

        * y is the distance along the spar, with a cantilever support at y=0 and a free tip at
          y=length.
        * E is the elastic modulus
        * I is the bending moment of inertia
        * u(y) is the local displacement at y.
        * q(y) is the force-per-unit-length at y. (In other words, a Dirac delta is a point load.)
        * ()' is a derivative w.r.t. y.

        Any applicable constraints relating to stress, buckling, ovalization, gauge limits,
        displacement, etc. should be applied after initialization of this class.

        Parameters
        ----------
        length : float
            Length of the spar [m]. Spar is assumed to go from y=0 (cantilever support) to
            y=length (free tip).
        diameter_function : float | Callable[[np.ndarray], np.ndarray] | None
            The diameter of the tube as a function of the distance along the spar y. Refers to
            the nominal diameter (e.g., the arithmetic mean of the inner diameter and outer
            diameter of the tube; the "centerline" diameter). In terms of data types, this can be
            one of:

            * None, in which case it's interpreted as a design variable to optimize over. Assumes
              that the value can freely vary along the length of the spar. In this case, also
              constrain the diameter to a practical minimum. (The tip carries no moment, so the
              optimizer would otherwise shrink the tube there to nothing, where it can fail.)

            * a scalar optimization variable (see asb.ImplicitAnalysis documentation to see how
              to link an Opti instance to this analysis), in which case it's interpreted as a
              design variable to optimize over that's uniform along the length of the spar.

            * a float, in which case it's interpreted as a uniform value along the spar

            * a function (or other callable) in the form f(y), where y is the coordinate along
              the length of the spar. This function should be vectorized (e.g., a vector input of
              y values produces a vector output).
        wall_thickness_function : float | Callable[[np.ndarray], np.ndarray] | None
            The wall thickness of the tube as a function of the distance along the spar y. In
            terms of data types, this can be one of:

            * None, in which case it's interpreted as a design variable to optimize over. Assumes
              that the value can freely vary along the length of the spar.

            * a scalar optimization variable (see asb.ImplicitAnalysis documentation to see how
              to link an Opti instance to this analysis), in which case it's interpreted as a
              design variable to optimize over that's uniform along the length of the spar.

            * a float, in which case it's interpreted as a uniform value along the spar

            * a function (or other callable) in the form f(y), where y is the coordinate along
              the length of the spar. This function should be vectorized (e.g., a vector input of
              y values produces a vector output).
        bending_point_forces : dict[float, float] | None
            Point loads on the spar, such as from a rotor boom, an engine, or a battery. This is a
            dictionary; syntax is {location: force}, with the location y in meters and the force in
            Newtons. Forces have the same direction as `bending_distributed_force_function`: if that
            is an upward lift, then a weight is a negative force. Both the locations and the forces
            can be optimization variables. For example, two weights:

            >>> bending_point_forces={1.5: -20 * 9.81, 3: -5 * 9.81}
        bending_distributed_force_function : float | Callable[[np.ndarray], np.ndarray]
            The (distributed) load per unit span applied to the spar, as a function of the
            distance along the spar y. Should be in units of force per unit length. In terms of
            data types, this can be one of:

            * a scalar optimization variable (see asb.ImplicitAnalysis documentation to see how
              to link an Opti instance to this analysis), in which case it's interpreted as a
              design variable to optimize over that's uniform along the length of the spar.

            * a float, in which case it's interpreted as a uniform value along the spar

            * a function (or other callable) in the form f(y), where y is the coordinate along
              the length of the spar. This function should be vectorized (e.g., a vector input of
              y values produces a vector output).

              If `length` is an optimization variable, this function needs a finite slope at the
              tip. An elliptical load doesn't have that, so add a small number under the root:
              `(1 - (y / length) ** 2 + 1e-6) ** 0.5`.
        points_per_point_load : int
            Controls the discretization resolution of the beam: the number of nodes along the spar.
            Point loads don't add nodes, and don't need to be at a node.
        elastic_modulus_function : float | Callable[[np.ndarray], np.ndarray]
            The elastic modulus [Pa] of the spar as a function of the distance along the spar y.
            In terms of data types, can be one of:

            * a scalar optimization variable (see asb.ImplicitAnalysis documentation to see how
              to link an Opti instance to this analysis), in which case it's interpreted as a
              design variable to optimize over that's uniform along the length of the spar.

            * a float, in which case it's interpreted as a uniform value along the spar

            * a function (or other callable) in the form f(y), where y is the coordinate along
              the length of the spar. This function should be vectorized (e.g., a vector input of
              y values produces a vector output).
        EI_guess : float | None
            Provides an initial guess for the bending stiffness EI, which is used in problems
            where spar diameter and thickness is not known at the outset. If not provided, a
            heuristic will be used to calculate this.
        assume_thin_tube : bool
            Makes assumptions that are applicable in the limit of a thin-walled
            (wall_thickness << diameter) tube. This greatly increases numerical stability.

            Relative error of this assumption in the thin-walled limit is:

                (wall_thickness / diameter) ^ 2

            So, for t/d = 0.1, the relative error is roughly 1%.

        Examples
        --------
        >>> opti = asb.Opti()
        >>>
        >>> span = 34
        >>> half_span = span / 2
        >>> lift = 200 * 9.81
        >>>
        >>> beam = TubeSparBendingStructure(
        >>>     opti=opti,
        >>>     length=half_span,
        >>>     diameter_function=0.12,
        >>>     points_per_point_load=100,
        >>>     bending_distributed_force_function=lambda y: (lift / span) * (
        >>>             4 / np.pi * (1 - (y / half_span) ** 2) ** 0.5
        >>>     ),  # Elliptical
        >>>     # bending_distributed_force_function=lambda y: lift / span * np.ones_like(y) # Uniform
        >>> )
        >>> opti.subject_to([
        >>>     beam.stress_axial <= 500e6,  # Stress constraint, for upward loads
        >>>     beam.stress_axial >= -500e6,  # Stress constraint, for downward loads
        >>>     beam.u[-1] <= 3,  # Tip displacement constraint
        >>>     beam.wall_thickness > 1e-3  # Gauge constraint
        >>> ])
        >>> mass = beam.volume() * 1600  # Density of carbon fiber [kg/m^3]
        >>>
        >>> opti.minimize(mass / 100)
        >>> sol = opti.solve()
        >>>
        >>> beam = sol(beam)
        >>>
        >>> print(f"{sol(mass)} kg")
        >>>
        >>> beam.draw()
        """
        ### Parse the inputs
        self.length = length
        self.diameter_function = diameter_function
        self.wall_thickness_function = wall_thickness_function

        if bending_point_forces is None:
            bending_point_forces = {}

        self.bending_point_forces = bending_point_forces

        self.bending_distributed_force_function = bending_distributed_force_function
        self.points_per_point_load = points_per_point_load
        self.elastic_modulus_function = elastic_modulus_function

        # Opti requires initial guesses and scales that are numbers, but inputs can be optimization variables.
        def initial_guess_of(x):
            return float(self.opti.debug.value(x, self.opti.initial()))

        length_scale = initial_guess_of(length)

        if EI_guess is None and diameter_function is not None:
            try:
                diameter_guess = float(diameter_function)
            except (TypeError, RuntimeError):
                diameter_guess = 1

            try:
                wall_thickness_guess = float(wall_thickness_function)
            except (TypeError, RuntimeError):
                wall_thickness_guess = 0.01

            try:
                E_guess = float(elastic_modulus_function)
            except (TypeError, RuntimeError):
                E_guess = 175e9

            if assume_thin_tube:
                I_guess = np.pi / 8 * diameter_guess**3 * wall_thickness_guess
            else:
                I_guess = (
                    np.pi
                    / 64
                    * (
                        (diameter_guess + wall_thickness_guess) ** 4
                        - (diameter_guess - wall_thickness_guess) ** 4
                    )
                )
            EI_guess = E_guess * I_guess

        self.assume_thin_tube = assume_thin_tube

        ### Discretize
        y = np.linspace(0, length, points_per_point_load)

        N = np.length(y)

        ### Evaluate the beam properties
        wall_thickness_guess = 1e-2

        if isinstance(diameter_function, Callable):
            diameter = diameter_function(y)
        elif diameter_function is None:
            diameter = self.opti.variable(
                init_guess=length_scale / 30, n_vars=N, lower_bound=0.0
            )
            wall_thickness_guess = length_scale / 3000
        else:
            diameter = diameter_function * np.ones_like(y)

        if isinstance(wall_thickness_function, Callable):
            wall_thickness = wall_thickness_function(y)
        elif wall_thickness_function is None:
            wall_thickness = self.opti.variable(
                init_guess=wall_thickness_guess,
                n_vars=N,
                lower_bound=0,
                upper_bound=diameter,
            )
        else:
            wall_thickness = wall_thickness_function * np.ones_like(y)

        if isinstance(bending_distributed_force_function, Callable):
            distributed_force = bending_distributed_force_function(y)
        else:
            distributed_force = bending_distributed_force_function * np.ones_like(y)

        if isinstance(elastic_modulus_function, Callable):
            elastic_modulus = elastic_modulus_function(y)
        else:
            elastic_modulus = elastic_modulus_function * np.ones_like(y)

        ### Evaluate the beam properties
        if assume_thin_tube:
            moment_of_inertia = np.pi / 8 * diameter**3 * wall_thickness
        else:
            moment_of_inertia = (
                np.pi
                / 64
                * ((diameter + wall_thickness) ** 4 - (diameter - wall_thickness) ** 4)
            )
        EI = elastic_modulus * moment_of_inertia

        ### Evaluate the contributions of the point loads. These have closed forms, so that the
        ### loads can be at any location, not only at a node.
        point_moment = np.zeros(N)
        point_shear = np.zeros(N)
        for y_point, force in bending_point_forces.items():
            if not np.is_casadi_type([y_point, length]) and not 0 <= y_point <= length:
                raise ValueError(
                    f"Got a point load at y = {y_point} m, which is not on the spar (0 to {length} m)."
                )
            point_moment = point_moment + force * np.fmax(y_point - y, 0)
            point_shear = point_shear - np.where(y < y_point, force, 0)

        ### Compute the characteristic force magnitude, for use in variable scaling.
        # This is the sum of the magnitudes of all loads [N], since the net force can be zero.
        force_scale = initial_guess_of(
            np.sum(
                integrate_discrete_intervals(
                    np.abs(distributed_force), x=y, method="trapezoidal"
                )
            )
            + sum(np.abs(force) for force in bending_point_forces.values())
        )
        if force_scale == 0:  # E.g., the default no-load case
            force_scale = 1.0

        if EI_guess is None:  # The diameter is unknown.
            # The stiffness for which a uniform load bends the tip by 10% of the length: F * L^3 / (8 * EI)
            EI_guess = force_scale * length_scale**2 / (8 * 0.1)

        self.EI_guess = EI_guess

        ### Compute the initial guess
        u = self.opti.variable(
            init_guess=np.zeros_like(y),
            scale=force_scale * length_scale**4 / EI_guess,
        )
        du = self.opti.derivative_of(
            u,
            with_respect_to=y,
            derivative_init_guess=np.zeros_like(y),
            derivative_scale=force_scale * length_scale**3 / EI_guess,
        )
        ddu = self.opti.derivative_of(
            du,
            with_respect_to=y,
            derivative_init_guess=np.zeros_like(y),
            derivative_scale=force_scale * length_scale**2 / EI_guess,
        )
        distributed_shear = self.opti.derivative_of(
            EI * ddu - point_moment,
            with_respect_to=y,
            derivative_init_guess=np.zeros_like(y),
            derivative_scale=force_scale * length_scale,
        )
        self.opti.constrain_derivative(
            variable=distributed_shear, with_respect_to=y, derivative=distributed_force
        )
        dEIddu = distributed_shear + point_shear

        self.opti.subject_to(
            [u[0] == 0, du[0] == 0, ddu[-1] == 0, distributed_shear[-1] == 0]
        )

        bending_moment = -EI * ddu
        shear_force = -dEIddu

        stress_axial = elastic_modulus * ddu * (diameter + wall_thickness) / 2

        self.y = y
        self.diameter = diameter
        self.wall_thickness = wall_thickness
        self.distributed_force = distributed_force
        self.elastic_modulus = elastic_modulus
        self.I = moment_of_inertia
        self.u = u
        self.du = du
        self.ddu = ddu
        self.dEIddu = dEIddu
        self.bending_moment = bending_moment
        self.shear_force = shear_force
        self.stress_axial = stress_axial

    def volume(self) -> float | cas.MX:
        """
        Compute the volume of structural material in the tube spar.

        Returns
        -------
        float | cas.MX
            The volume of the tube spar's material [m^3].
        """
        if self.assume_thin_tube:
            return np.sum(
                np.pi
                * integrate_discrete_intervals(
                    self.diameter * self.wall_thickness,
                    multiply_by_dx=False,
                    method="trapezoidal",
                )
                * np.diff(self.y)
            )
        else:
            return np.sum(
                np.pi
                / 4
                * integrate_discrete_intervals(
                    (self.diameter + self.wall_thickness) ** 2
                    - (self.diameter - self.wall_thickness) ** 2,
                    multiply_by_dx=False,
                    method="trapezoidal",
                )
                * np.diff(self.y)
            )

    def total_force(self) -> float | cas.MX:
        """
        Compute the total force applied to the spar.

        Obtained by integrating the distributed force along the length of the spar, and adding the
        point loads.

        Returns
        -------
        float | cas.MX
            The total applied force [N].
        """
        return np.sum(
            integrate_discrete_intervals(
                self.distributed_force,
                x=self.y,
                method="trapezoidal",
            )
        ) + sum(self.bending_point_forces.values())

    def draw(self, show: bool = True) -> None:
        """
        Plot the spanwise distributions of the beam's key quantities.

        Plots displacement, local load, axial stress, bending stiffness, tube diameter, and wall
        thickness against the spanwise coordinate y.

        Parameters
        ----------
        show : bool
            Whether to show the plot after creating it.
        """
        import matplotlib.pyplot as plt
        import aerosandbox.tools.pretty_plots as p
        from aerosandbox.tools.string_formatting import eng_string

        plot_quantities = {
            "Displacement [m]": self.u,
            # "Local Slope [deg]": np.arctan2d(self.du, 1),
            "Local Load [N/m]": self.distributed_force,
            "Axial Stress [MPa]": self.stress_axial / 1e6,
            r"Bending $EI$ [N $\cdot$ m$^2$]": self.elastic_modulus * self.I,
            "Tube Diameter [m]": self.diameter,
            "Wall Thickness [m]": self.wall_thickness,
        }

        fig, ax = plt.subplots(2, 3, figsize=(8, 6), sharex="all")

        for i, (k, v) in enumerate(plot_quantities.items()):
            plt.sca(ax.flatten()[i])
            plt.plot(
                self.y,
                v,
                # ".-"
            )
            if k == "Local Load [N/m]":
                for y_point, force in self.bending_point_forces.items():
                    plt.axvline(y_point, color="k", linestyle="--")
                    plt.annotate(
                        eng_string(force, unit="N"),
                        xy=(y_point, 0.98),
                        xycoords=("data", "axes fraction"),
                        rotation=90,
                        ha="right",
                        va="top",
                    )
            plt.ylabel(k)
            plt.xlim(
                np.min(self.y),
                np.max(self.y),
            )

        for a in ax[-1, :]:
            a.set_xlabel(r"$y$ [m]")

        if show:
            p.show_plot("Tube Spar Bending Structure")


if __name__ == "__main__":
    import aerosandbox.tools.units as u

    opti = asb.Opti()

    span = 112 * u.foot
    lift = 229 * u.lbm * 9.81
    half_span = span / 2

    beam = TubeSparBendingStructure(
        opti=opti,
        length=half_span,
        diameter_function=3.5
        * u.inch,  # lambda y: (3.5 * u.inch) - (3.5 - 1.25) * u.inch * (y / half_span),
        points_per_point_load=100,
        bending_distributed_force_function=lambda y: (
            (lift / span) * (4 / np.pi * (1 - (y / half_span) ** 2) ** 0.5)
        ),  # Elliptical
        # bending_distributed_force_function=lambda y: lift / span * np.ones_like(y) # Uniform,
        elastic_modulus_function=228e9,
    )
    opti.subject_to(
        [
            beam.stress_axial <= 500e6,  # Stress constraint
            beam.u[-1] <= 2,  # Tip displacement constraint
            beam.wall_thickness > 0.1e-3,  # Gauge constraint
        ]
    )
    mass = beam.volume() * 1600  # Density of carbon fiber [kg/m^3]

    opti.minimize(mass / (lift / 9.81))
    sol = opti.solve()

    beam = sol(beam)

    print(f"{sol(mass)} kg per half-wing")

    beam.draw()

    computed_spar_mass = 2 * sol(mass)

    vehicle_mass = lift / 9.81
    ultimate_load_factor = 2

    cruz_estimated_spar_mass = (span * 1.17e-1 + span**2 * 1.10e-2) * (
        1 + (ultimate_load_factor * vehicle_mass / 100 - 2) / 4
    )
