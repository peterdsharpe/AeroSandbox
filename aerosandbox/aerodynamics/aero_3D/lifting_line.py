from aerosandbox._optional_packages import optional_package
from aerosandbox import AeroSandboxObject, ExplicitAnalysis
from aerosandbox.common import _float_results
import aerosandbox.numpy as np
from aerosandbox.geometry import Airplane
from aerosandbox.performance import OperatingPoint
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _stack_control_surfaces,
)
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _compute_chordwise_leg_loads,
    _get_single_operating_point,
)
from aerosandbox.aerodynamics.aero_3D.spanwise_loads import _SpanwiseLoads
from aerosandbox.aerodynamics.aero_3D.sweep_theory import (
    _compute_forward_directions,
    _get_positions_along_wings,
    _get_swept_section_aerodynamics,
    _straighten_lifting_line,
)
from aerosandbox.aerodynamics.aero_3D.singularities.point_source import (
    calculate_induced_velocity_point_source,
)
import casadi as cas
import warnings
from typing import Callable, Literal, TYPE_CHECKING
from aerosandbox.aerodynamics.aero_3D.aero_buildup import AeroBuildup
from aerosandbox.numpy.typing import Vectorizable
from dataclasses import dataclass
import aerosandbox.geometry.mesh_utilities as mesh_utils

if TYPE_CHECKING:
    from aerosandbox.geometry import Airfoil, ControlSurface


### Define some helper functions that take a vector and make it a Nx1 or 1xN, respectively.
# Useful for broadcasting with matrices later.
def tall(array):
    """
    Reshape an array into a tall (Nx1) column vector.
    """
    return np.reshape(array, (-1, 1))


def wide(array):
    """
    Reshape an array into a wide (1xN) row vector.
    """
    return np.reshape(array, (1, -1))


def _stop_derivatives(x: cas.MX) -> cas.MX:
    """
    Return the same values, but with zero derivatives.

    `cas.stop_diff(x, 1)` alone would do this too, but it evaluates everything that `x` depends on once
    more.
    """
    symbol = cas.MX.sym("x", *x.shape)
    return cas.Function("stop", [symbol], [cas.stop_diff(symbol, 1)])(x)


class LiftingLine(_SpanwiseLoads, ExplicitAnalysis):
    """
    An implicit aerodynamics analysis based on lifting line theory.

    Includes modifications for nonzero sweep and dihedral + multiple wings.

    Nonlinear, and includes viscous effects based on 2D data: each wing section has the lift, drag
    and moment of its airfoil at its own angle of attack, which includes the downwash of all wings. So
    it includes profile drag, wave drag, stall, control surfaces, and rotation rates. Fuselages have the
    same forces as in `AeroBuildup`. Propulsors are left out.

    It takes one operating point at a time: use `AeroBuildup` or `VortexLatticeMethod` for arrays.

    The maximum lift is thus about as accurate as that of NeuralFoil's 2D data, which is often too
    high, most of all for thick airfoils. Past stall, the results are rough estimates.

    The sections of a swept wing follow simple sweep theory. At small angles of attack, the lift is usually
    a little higher than that of `VortexLatticeMethod`: by up to about 10% for aspect ratios of 6 or more,
    also with up to 60 degrees of sweep, strakes, or rounded tips. For unswept wings, it is up to 15% at an
    aspect ratio of 4 and up to 30% at 2. It is also 20% for biplanes with a gap of one chord. The lift of
    the vortices over a sharp, highly swept leading edge is not included.

    If the lift of the sections does not converge, `run()` warns. It can't do so if the inputs are
    optimization variables, so run the analysis again with the numbers of the solution to check.

    Examples
    --------
    >>> analysis = asb.LiftingLine(
    >>>     airplane=my_airplane,
    >>>     op_point=asb.OperatingPoint(
    >>>         velocity=100, # m/s
    >>>         alpha=5, # deg
    >>>         beta=4, # deg
    >>>         p=0.01, # rad/sec
    >>>         q=0.02, # rad/sec
    >>>         r=0.03, # rad/sec
    >>>     )
    >>> )
    >>> outputs = analysis.run()
    """

    _initial_vortex_strengths = (
        None  # Where the solver starts. By default, it makes a guess.
    )

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: list[float] | None = None,
        model_size: Literal[
            "xxsmall",
            "xsmall",
            "small",
            "medium",
            "large",
            "xlarge",
            "xxlarge",
            "xxxlarge",
        ] = "medium",
        run_symmetric_if_possible: bool = False,
        verbose: bool = False,
        spanwise_resolution: int = 4,
        spanwise_spacing_function: Callable[
            [float, float, int], np.ndarray
        ] = np.cosspace,
        vortex_core_radius: float | None = None,
        align_trailing_vortices_with_wind: bool = False,
    ):
        """
        Initialize and conduct a LiftingLine analysis.

        Parameters
        ----------
        airplane : Airplane
            An Airplane object that you want to analyze.
        op_point : OperatingPoint
            The OperatingPoint that you want to analyze the Airplane at.
        xyz_ref : list[float] | None
            The moment reference point, in geometry axes. Defaults to `airplane.xyz_ref`.
        model_size : str
            The size of the NeuralFoil model to use for 2D airfoil aerodynamics. One of
            "xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge", or "xxxlarge".
        run_symmetric_if_possible : bool
            If this flag is True and the problem formulation is XZ-symmetric, the solver will
            attempt to exploit the symmetry. This results in roughly half the number of governing
            equations.
        verbose : bool
            If True, prints progress messages during the analysis.
        spanwise_resolution : int
            The number of spanwise panels that each wing section is subdivided into. Use 8 or more
            for the drag of wings with some sections that are much shorter than the others, such as a
            blended winglet. With 4, its induced drag can be up to 30% too low.
        spanwise_spacing_function : Callable[[float, float, int], np.ndarray]
            A function (e.g., `np.linspace` or `np.cosspace`) that determines how the spanwise
            panels are spaced within each wing section.
        vortex_core_radius : float | None
            The regularization radius of each vortex core [m]. By default, 1e-8 m, except for the
            influence of one wing's wake on another wing (e.g., on the tail), where it is 1% of
            the mean length of the bound legs. Otherwise, the results can be badly wrong when a
            trailing vortex of one wing passes close to a control point of another. The wider
            core is used only to solve the governing equations, not in `get_velocity_at_points()`.
        align_trailing_vortices_with_wind : bool
            If True, trailing vortex legs are aligned with the freestream direction; if False,
            they extend in the +x (geometry axes) direction.
        """
        super().__init__()

        ### Set defaults
        if xyz_ref is None:
            xyz_ref = airplane.xyz_ref

        ### Initialize
        self.airplane = airplane
        self.op_point = op_point
        self.xyz_ref = xyz_ref
        self.model_size = model_size
        self.verbose = verbose
        self.spanwise_resolution = spanwise_resolution
        self.spanwise_spacing_function = spanwise_spacing_function
        self.vortex_core_radius = vortex_core_radius
        self.align_trailing_vortices_with_wind = align_trailing_vortices_with_wind

        ### Determine whether you should run the problem as symmetric
        self.run_symmetric = False
        if run_symmetric_if_possible:
            raise NotImplementedError(
                "LiftingLine with symmetry detection not yet implemented!"
            )
            # try:
            #     self.run_symmetric = (  # Satisfies assumptions
            #             self.op_point.beta == 0 and
            #             self.op_point.p == 0 and
            #             self.op_point.r == 0 and
            #             self.airplane.is_entirely_symmetric()
            #     )
            # except RuntimeError:  # Required because beta, p, r, etc. may be non-numeric (e.g. opti variables)
            #     pass

    def __repr__(self):
        return (
            self.__class__.__name__
            + "(\n\t"
            + "\n\t".join(
                [
                    f"airplane={self.airplane}",
                    f"op_point={self.op_point}",
                    f"xyz_ref={self.xyz_ref}",
                ]
            )
            + "\n)"
        )

    @dataclass(
        eq=False
    )  # Uses the `__eq__()` of AeroSandboxObject, which can compare arrays
    class AeroComponentResults(AeroSandboxObject):
        """
        Hold the aerodynamic forces and moments computed on a single airplane component.
        """

        s_ref: float  # Reference area [m^2]
        c_ref: float  # Reference chord [m]
        b_ref: float  # Reference span [m]
        op_point: OperatingPoint
        F_g: list[
            float | np.ndarray
        ]  # An [x, y, z] list of forces in geometry axes [N]
        M_g: list[
            float | np.ndarray
        ]  # An [x, y, z] list of moments about geometry axes [Nm]

        def __repr__(self):
            F_w = self.F_w
            M_b = self.M_b
            return (
                self.__class__.__name__
                + "(\n\t"
                + "\n\t".join(
                    [
                        f"L={-F_w[2]},",
                        f"Y={F_w[1]},",
                        f"D={-F_w[0]},",
                        f"l_b={M_b[0]},",
                        f"m_b={M_b[1]},",
                        f"n_b={M_b[2]},",
                    ]
                )
                + "\n)"
            )

        @property
        def F_b(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of forces in body axes [N].
            """
            return self.op_point.convert_axes(
                *self.F_g, from_axes="geometry", to_axes="body"
            )

        @property
        def F_w(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of forces in wind axes [N].
            """
            return self.op_point.convert_axes(
                *self.F_g, from_axes="geometry", to_axes="wind"
            )

        @property
        def M_b(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of moments about body axes [Nm].
            """
            return self.op_point.convert_axes(
                *self.M_g, from_axes="geometry", to_axes="body"
            )

        @property
        def M_w(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of moments about wind axes [Nm].
            """
            return self.op_point.convert_axes(
                *self.M_g, from_axes="geometry", to_axes="wind"
            )

        @property
        def L(self) -> Vectorizable:
            """
            The lift force [N]. Definitionally, this is in wind axes.
            """
            return -self.F_w[2]

        @property
        def Y(self) -> Vectorizable:
            """
            The side force [N]. Definitionally, this is in wind axes.
            """
            return self.F_w[1]

        @property
        def D(self) -> Vectorizable:
            """
            The drag force [N]. Definitionally, this is in wind axes.
            """
            return -self.F_w[0]

        @property
        def l_b(self) -> Vectorizable:
            """
            The rolling moment [Nm] in body axes. Positive is roll-right.
            """
            return self.M_b[0]

        @property
        def m_b(self) -> Vectorizable:
            """
            The pitching moment [Nm] in body axes. Positive is nose-up.
            """
            return self.M_b[1]

        @property
        def n_b(self) -> Vectorizable:
            """
            The yawing moment [Nm] in body axes. Positive is nose-right.
            """
            return self.M_b[2]

    def run(self) -> dict:
        """
        Compute the aerodynamic forces.

        Returns
        -------
        dict
            A dictionary with keys:

            - 'F_g' : an [x, y, z] list of forces in geometry axes [N]
            - 'F_b' : an [x, y, z] list of forces in body axes [N]
            - 'F_w' : an [x, y, z] list of forces in wind axes [N]
            - 'M_g' : an [x, y, z] list of moments about geometry axes [Nm]
            - 'M_b' : an [x, y, z] list of moments about body axes [Nm]
            - 'M_w' : an [x, y, z] list of moments about wind axes [Nm]
            - 'L' : the lift force [N]. Definitionally, this is in wind axes.
            - 'Y' : the side force [N]. This is in wind axes.
            - 'D' : the drag force [N]. Definitionally, this is in wind axes.
            - 'l_b', the rolling moment, in body axes [Nm]. Positive is roll-right.
            - 'm_b', the pitching moment, in body axes [Nm]. Positive is pitch-up.
            - 'n_b', the yawing moment, in body axes [Nm]. Positive is nose-right.
            - 'CL', the lift coefficient [-]. Definitionally, this is in wind axes.
            - 'CY', the sideforce coefficient [-]. This is in wind axes.
            - 'CD', the drag coefficient [-]. Definitionally, this is in wind axes.
            - 'Cl', the rolling coefficient [-], in body axes
            - 'Cm', the pitching coefficient [-], in body axes
            - 'Cn', the yawing coefficient [-], in body axes

            Nondimensional values are nondimensionalized using reference values in the
            LiftingLine.airplane object.

            The operating point must be a single one. For arrays of them, make a loop.
        """
        self.op_point = _get_single_operating_point(self.op_point, "LiftingLine")

        aerobuildup = AeroBuildup(
            airplane=self.airplane,
            op_point=self.op_point,
            xyz_ref=self.xyz_ref,
        )

        wing_aero = self.wing_aerodynamics()

        fuselage_aero_components = [
            aerobuildup.fuselage_aerodynamics(
                fuselage=fuse,
                include_induced_drag=True,
            )
            for fuse in self.airplane.fuselages
        ]

        aero_components = [wing_aero] + fuselage_aero_components

        ### Sum up the forces
        F_g_total = [sum([comp.F_g[i] for comp in aero_components]) for i in range(3)]
        M_g_total = [sum([comp.M_g[i] for comp in aero_components]) for i in range(3)]

        ##### Start to assemble the output
        output = {
            "F_g": F_g_total,
            "M_g": M_g_total,
        }

        ##### Add in other metrics
        output["F_b"] = self.op_point.convert_axes(
            *F_g_total, from_axes="geometry", to_axes="body"
        )
        output["F_w"] = self.op_point.convert_axes(
            *F_g_total, from_axes="geometry", to_axes="wind"
        )
        output["M_b"] = self.op_point.convert_axes(
            *M_g_total, from_axes="geometry", to_axes="body"
        )
        output["M_w"] = self.op_point.convert_axes(
            *M_g_total, from_axes="geometry", to_axes="wind"
        )

        output["L"] = -output["F_w"][2]
        output["Y"] = output["F_w"][1]
        output["D"] = -output["F_w"][0]
        output["l_b"] = output["M_b"][0]
        output["m_b"] = output["M_b"][1]
        output["n_b"] = output["M_b"][2]

        ##### Compute dimensionalization factor
        qS = self.op_point.dynamic_pressure() * self.airplane.s_ref
        c = self.airplane.c_ref
        b = self.airplane.b_ref

        ##### Add nondimensional forces, and nondimensional quantities.
        output["CL"] = output["L"] / qS
        output["CY"] = output["Y"] / qS
        output["CD"] = output["D"] / qS
        output["Cl"] = output["l_b"] / qS / b
        output["Cm"] = output["m_b"] / qS / c
        output["Cn"] = output["n_b"] / qS / b

        ##### Add the component aerodynamics, for reference
        output["wing_aero"] = wing_aero
        output["fuselage_aero_components"] = fuselage_aero_components

        # ##### Add the drag breakdown
        # output["D_profile"] = sum([
        #     comp.D for comp in aero_components
        # ])
        # output["D_induced"] = D_induced

        return _float_results(output)

    def run_with_stability_derivatives(
        self,
        alpha=True,
        beta=True,
        p=True,
        q=True,
        r=True,
    ) -> dict[str, float | np.ndarray | list[float | np.ndarray]]:
        """
        Compute the aerodynamic forces and moments on the airplane, and the stability derivatives.

        Arguments essentially determine which stability derivatives are computed. If a stability
        derivative is not needed, leaving it False will speed up the computation.

        Parameters
        ----------
        alpha : bool
            If True, compute the stability derivatives with respect to the angle of attack
            (alpha).
        beta : bool
            If True, compute the stability derivatives with respect to the sideslip angle (beta).
        p : bool
            If True, compute the stability derivatives with respect to the body-axis roll rate
            (p).
        q : bool
            If True, compute the stability derivatives with respect to the body-axis pitch rate
            (q).
        r : bool
            If True, compute the stability derivatives with respect to the body-axis yaw rate
            (r).

        Returns
        -------
        dict[str, float | np.ndarray | list[float | np.ndarray]]
            A dictionary with keys:

            - 'F_g' : an [x, y, z] list of forces in geometry axes [N]
            - 'F_b' : an [x, y, z] list of forces in body axes [N]
            - 'F_w' : an [x, y, z] list of forces in wind axes [N]
            - 'M_g' : an [x, y, z] list of moments about geometry axes [Nm]
            - 'M_b' : an [x, y, z] list of moments about body axes [Nm]
            - 'M_w' : an [x, y, z] list of moments about wind axes [Nm]
            - 'L'   : the lift force [N]. Definitionally, this is in wind axes.
            - 'Y'   : the side force [N]. This is in wind axes.
            - 'D'   : the drag force [N]. Definitionally, this is in wind axes.
            - 'l_b' : the rolling moment, in body axes [Nm]. Positive is roll-right.
            - 'm_b' : the pitching moment, in body axes [Nm]. Positive is pitch-up.
            - 'n_b' : the yawing moment, in body axes [Nm]. Positive is nose-right.
            - 'CL'  : the lift coefficient [-]. Definitionally, this is in wind axes.
            - 'CY'  : the sideforce coefficient [-]. This is in wind axes.
            - 'CD'  : the drag coefficient [-]. Definitionally, this is in wind axes.
            - 'Cl'  : the rolling coefficient [-], in body axes
            - 'Cm'  : the pitching coefficient [-], in body axes
            - 'Cn'  : the yawing coefficient [-], in body axes

            Along with additional keys, depending on the value of the `alpha`, `beta`, `p`, `q`,
            and `r` arguments. For example, if `alpha=True`, then the following additional keys
            will be present:

                - 'CLa' : the lift coefficient derivative with respect to alpha [1/rad]
                - 'CDa' : the drag coefficient derivative with respect to alpha [1/rad]
                - 'CYa' : the sideforce coefficient derivative with respect to alpha [1/rad]
                - 'Cla' : the rolling moment coefficient derivative with respect to alpha [1/rad]
                - 'Cma' : the pitching moment coefficient derivative with respect to alpha [1/rad]
                - 'Cna' : the yawing moment coefficient derivative with respect to alpha [1/rad]
                - 'x_np': the neutral point location in the x direction [m]

            Nondimensional values are nondimensionalized using reference values in the
            LiftingLine.airplane object.

            The operating point must be a single one. For arrays of them, make a loop.
        """
        self.op_point = _get_single_operating_point(self.op_point, "LiftingLine")

        do_analysis: dict[str, bool] = {
            "alpha": alpha,
            "beta": beta,
            "p": p,
            "q": q,
            "r": r,
        }

        abbreviations: dict[str, str] = {
            "alpha": "a",
            "beta": "b",
            "p": "p",
            "q": "q",
            "r": "r",
        }
        finite_difference_amounts: dict[str, float] = {
            "alpha": 0.001,
            "beta": 0.001,
            "p": 0.001 * (2 * self.op_point.velocity) / self.airplane.b_ref,
            "q": 0.001 * (2 * self.op_point.velocity) / self.airplane.c_ref,
            "r": 0.001 * (2 * self.op_point.velocity) / self.airplane.b_ref,
        }
        scaling_factors: dict[str, float] = {
            "alpha": np.degrees(1),
            "beta": np.degrees(1),
            "p": (2 * self.op_point.velocity) / self.airplane.b_ref,
            "q": (2 * self.op_point.velocity) / self.airplane.c_ref,
            "r": (2 * self.op_point.velocity) / self.airplane.b_ref,
        }

        # Compute the point analysis, which returns a dictionary that we will later add key:value pairs to.
        run_base = self.run()

        # Note for the loops below: here, "derivative numerator" and "... denominator" refer to the quantity being
        # differentiated and the variable of differentiation, respectively. In other words, in the expression df/dx,
        # the "numerator" is f, and the "denominator" is x. I realize that this would make a mathematician cry (as a
        # partial derivative is not a fraction), but the reality is that there seems to be no commonly-accepted name
        # for these terms. (Curiously, this contrasts with integration, where there is an "integrand" and a "variable
        # of integration".)

        for d in do_analysis.keys():
            if not do_analysis[
                d
            ]:  # Basically, if the parameter from the function input is not True,
                continue  # Skip this run.
                # This way, you can (optionally) speed up this routine if you only need static derivatives,
                # or longitudinal derivatives, etc.

            # These lines make a copy of the original operating point, incremented by the finite difference amount
            # along the variable defined by derivative_denominator.
            # Don't increment in place (`+=`): the copy is shallow, so this would change the user's arrays.
            incremented_op_point = self.op_point.copy()
            if d == "alpha":
                incremented_op_point.alpha = (
                    incremented_op_point.alpha + finite_difference_amounts["alpha"]
                )
            elif d == "beta":
                incremented_op_point.beta = (
                    incremented_op_point.beta + finite_difference_amounts["beta"]
                )
            elif d == "p":
                incremented_op_point.p = (
                    incremented_op_point.p + finite_difference_amounts["p"]
                )
            elif d == "q":
                incremented_op_point.q = (
                    incremented_op_point.q + finite_difference_amounts["q"]
                )
            elif d == "r":
                incremented_op_point.r = (
                    incremented_op_point.r + finite_difference_amounts["r"]
                )
            else:
                raise ValueError(f"Invalid value of d: {d}!")

            aerobuildup_incremented = self.copy()
            aerobuildup_incremented.op_point = incremented_op_point
            # Past stall, there can be several solutions. So start from the one that was found.
            aerobuildup_incremented._initial_vortex_strengths = self.vortex_strengths
            run_incremented = aerobuildup_incremented.run()

            for derivative_numerator in [
                "CL",
                "CD",
                "CY",
                "Cl",
                "Cm",
                "Cn",
            ]:
                derivative_name = derivative_numerator + abbreviations[d]  # Gives "CLa"
                run_base[derivative_name] = (
                    (  # Finite-difference out the derivatives
                        run_incremented[derivative_numerator]
                        - run_base[derivative_numerator]
                    )
                    / finite_difference_amounts[d]
                    * scaling_factors[d]
                )

            ### Try to compute and append neutral point, if possible
            if d == "alpha":
                Cma = run_base["Cma"]
                CLa = np.where(
                    run_base["CLa"] == 0,
                    np.nan,
                    run_base["CLa"],
                )

                run_base["x_np"] = self.xyz_ref[0] - (Cma / CLa * self.airplane.c_ref)

            if d == "beta":
                Cnb = run_base["Cnb"]
                CYb = np.where(
                    run_base["CYb"] == 0,
                    np.nan,
                    run_base["CYb"],
                )

                run_base["x_np_lateral"] = self.xyz_ref[0] - (
                    Cnb / CYb * self.airplane.b_ref
                )

        return _float_results(run_base)

    def wing_aerodynamics(self) -> AeroComponentResults:
        """
        Compute the aerodynamic forces and moments on the wings, using the lifting-line model.

        Returns
        -------
        AeroComponentResults
            The aerodynamic forces and moments on the wings.
        """
        if self.verbose:
            print("Meshing...")

        ##### Make Panels
        front_left_vertices = []
        back_left_vertices = []
        back_right_vertices = []
        front_right_vertices = []
        airfoils: list[Airfoil] = []
        control_surfaces: list[list[ControlSurface]] = []
        wing_indices = []  # For each panel, which wing it belongs to
        self._strips = {}

        for i, wing in enumerate(
            self.airplane.wings
        ):  # subdivide the wing in more spanwise sections
            if self.spanwise_resolution > 1:
                wing = wing.subdivide_sections(
                    ratio=self.spanwise_resolution,
                    spacing_function=self.spanwise_spacing_function,
                )

            self._add_strips(i, wing)

            points, faces = wing.mesh_thin_surface(
                method="quad",
                chordwise_resolution=1,
                add_camber=False,
            )

            front_left_vertices.append(points[faces[:, 0], :])
            back_left_vertices.append(points[faces[:, 1], :])
            back_right_vertices.append(points[faces[:, 2], :])
            front_right_vertices.append(points[faces[:, 3], :])
            wing_indices.append(np.full(len(faces), i))

            wing_airfoils = []
            wing_control_surfaces = []

            for j, (xsec_a, xsec_b) in enumerate(
                zip(wing.xsecs[:-1], wing.xsecs[1:])
            ):  # Do the right side
                if not wing._section_has_span(j):
                    continue  # As in `Wing.mesh_thin_surface()`

                wing_airfoils.append(
                    xsec_a.airfoil.blend_with_another_airfoil(
                        airfoil=xsec_b.airfoil,
                        blend_fraction=0.5,
                    )
                )
                wing_control_surfaces.append(xsec_a.control_surfaces)

            airfoils.extend(wing_airfoils)
            control_surfaces.extend(wing_control_surfaces)

            if wing.symmetric:  # Do the left side, if applicable
                airfoils.extend(wing_airfoils)

                def mirror_control_surface(surf: "ControlSurface") -> "ControlSurface":
                    if surf.symmetric:
                        return surf
                    else:
                        surf = surf.copy()
                        surf.deflection *= -1
                        return surf

                symmetric_wing_control_surfaces = [
                    [mirror_control_surface(surf) for surf in surfs]
                    for surfs in wing_control_surfaces
                ]

                control_surfaces.extend(symmetric_wing_control_surfaces)

        front_left_vertices = np.concatenate(front_left_vertices)
        back_left_vertices = np.concatenate(back_left_vertices)
        back_right_vertices = np.concatenate(back_right_vertices)
        front_right_vertices = np.concatenate(front_right_vertices)
        wing_indices = np.concatenate(wing_indices)

        ### Compute panel statistics
        diag1 = front_right_vertices - back_left_vertices
        diag2 = front_left_vertices - back_right_vertices
        cross = np.cross(diag1, diag2)
        cross_norm = np.linalg.norm(cross, axis=1)
        normal_directions = cross / tall(cross_norm)
        areas = cross_norm / 2

        # Compute the location of points of interest on each panel
        left_vortex_vertices = 0.75 * front_left_vertices + 0.25 * back_left_vertices
        right_vortex_vertices = 0.75 * front_right_vertices + 0.25 * back_right_vertices
        vortex_centers = (left_vortex_vertices + right_vortex_vertices) / 2
        vortex_bound_leg = right_vortex_vertices - left_vortex_vertices
        vortex_bound_leg_norm = np.linalg.norm(vortex_bound_leg, axis=1)
        chord_vectors = (back_left_vertices + back_right_vertices) / 2 - (
            front_left_vertices + front_right_vertices
        ) / 2
        chords = np.linalg.norm(chord_vectors, axis=1)
        positions_along_wings = _get_positions_along_wings(
            strips=self._strips,
            chord_vectors=chord_vectors,
            vortex_centers=vortex_centers,
            vortex_bound_leg=vortex_bound_leg,
        )
        local_forward_direction, cos_sweeps = _compute_forward_directions(
            normal_directions=normal_directions,
            chord_vectors=chord_vectors,
            vortex_bound_leg=vortex_bound_leg,
            positions=positions_along_wings,
            wing_indices=wing_indices,
        )

        ### Set the vortex core radii
        if self.vortex_core_radius is None:
            vortex_core_radius = 1e-8
            # Widen the wake of each wing where it influences other wings. The radius is the same for
            # all vortices, so that the adjacent trailing legs of neighboring vortices still cancel.
            is_on_other_wing = tall(wing_indices) != wide(wing_indices)
            trailing_vortex_core_radius = 1e-8 + is_on_other_wing * (
                0.01 * np.mean(vortex_bound_leg_norm)
            )  # Control points are rows, and vortices are columns
        else:
            vortex_core_radius = self.vortex_core_radius
            trailing_vortex_core_radius = self.vortex_core_radius

        ### Save things to the instance for later access
        self.front_left_vertices = front_left_vertices
        self.back_left_vertices = back_left_vertices
        self.back_right_vertices = back_right_vertices
        self.front_right_vertices = front_right_vertices
        self.airfoils: list[Airfoil] = airfoils
        self.control_surfaces: list[list[ControlSurface]] = control_surfaces
        self.normal_directions = normal_directions
        self.areas = areas
        self.left_vortex_vertices = left_vortex_vertices
        self.right_vortex_vertices = right_vortex_vertices
        self.vortex_centers = vortex_centers
        self.vortex_bound_leg = vortex_bound_leg
        self.chord_vectors = chord_vectors
        self.chords = chords
        self.local_forward_direction = local_forward_direction
        self.n_panels = areas.shape[0]

        ##### Setup Operating Point
        if self.verbose:
            print("Calculating the freestream influence...")
        steady_freestream_velocity = (
            self.op_point.compute_freestream_velocity_geometry_axes()
        )  # Direction the wind is GOING TO, in geometry axes coordinates
        steady_freestream_direction = (
            self.op_point.compute_freestream_direction_geometry_axes()
        )

        rotation_freestream_velocities = (
            self.op_point.compute_rotation_velocity_geometry_axes(
                np.add(vortex_centers, -wide(np.array(self.xyz_ref)))
            )
        )

        freestream_velocities = np.add(
            wide(steady_freestream_velocity), rotation_freestream_velocities
        )
        # Nx3, represents the freestream velocity at each panel collocation point (c)

        # freestream_influences = np.sum(freestream_velocities * normal_directions, axis=1)

        ### Save things to the instance for later access
        self.steady_freestream_velocity = steady_freestream_velocity
        self.steady_freestream_direction = steady_freestream_direction
        self.freestream_velocities = freestream_velocities

        ##### Compute the flow at each section, in the plane perpendicular to the lifting line
        # Rotation rates curve the flow along the chord. By thin-airfoil theory, the lift is that of
        # the angle of attack at 3/4 of the chord.
        velocity_changes_along_half_chord = (
            self.op_point.compute_rotation_velocity_geometry_axes(chord_vectors / 2)
        )
        V_normal = np.sum(
            (freestream_velocities + velocity_changes_along_half_chord)
            * normal_directions,
            axis=1,
        )
        V_aft = np.sum(freestream_velocities * -local_forward_direction, axis=1)
        V_perpendicular = (V_normal**2 + V_aft**2 + 1e-100) ** 0.5  # Not 0 in still air

        machs = V_perpendicular / self.op_point.atmosphere.speed_of_sound()
        Res = np.maximum(  # NeuralFoil takes the logarithm
            V_perpendicular * chords / self.op_point.atmosphere.kinematic_viscosity(), 1
        )

        airfoil_stack = _AirfoilStack(airfoils)
        stacked_control_surfaces = _stack_control_surfaces(control_surfaces)

        def get_section_aerodynamics(alphas):
            return _get_swept_section_aerodynamics(
                airfoil_stack,
                alphas=alphas,
                cos_sweeps=cos_sweeps,
                Re=Res,
                mach=machs,
                control_surfaces=stacked_control_surfaces,
                model_size=self.model_size,
            )

        ##### Setup Geometry
        ### Calculate AIC matrix
        if self.verbose:
            print("Calculating the collocation influence matrix...")

        left_vertices_seen, right_vertices_seen = _straighten_lifting_line(
            left_vortex_vertices=left_vortex_vertices,
            right_vortex_vertices=right_vortex_vertices,
            chord_vectors=chord_vectors,
            vortex_centers=vortex_centers,
            positions=positions_along_wings,
            wing_indices=wing_indices,
        )
        u_centers_unit, v_centers_unit, w_centers_unit = (
            calculate_induced_velocity_horseshoe(
                x_field=tall(vortex_centers[:, 0]),
                y_field=tall(vortex_centers[:, 1]),
                z_field=tall(vortex_centers[:, 2]),
                x_left=left_vertices_seen[0],
                y_left=left_vertices_seen[1],
                z_left=left_vertices_seen[2],
                x_right=right_vertices_seen[0],
                y_right=right_vertices_seen[1],
                z_right=right_vertices_seen[2],
                trailing_vortex_direction=(
                    steady_freestream_direction
                    if self.align_trailing_vortices_with_wind
                    else np.array([1, 0, 0])
                ),
                gamma=1.0,
                vortex_core_radius=vortex_core_radius,
                trailing_vortex_core_radius=trailing_vortex_core_radius,
            )
        )

        AIC = (
            u_centers_unit * tall(normal_directions[:, 0])
            + v_centers_unit * tall(normal_directions[:, 1])
            + w_centers_unit * tall(normal_directions[:, 2])
        )
        # Influence of panel j's vortex strength [m^2/s] on panel i's normal-flow-velocity [m/s]

        ##### Calculate Vortex Strengths
        if self.verbose:
            print("Calculating vortex center strengths...")

        CL_per_vortex_strength = 2 / (
            V_perpendicular * chords * cos_sweeps
        )  # From the Kutta-Joukowski theorem

        # Solve for the vortex strengths that give each section the lift coefficient of its airfoil
        # at its own angle of attack, with Newton's method.
        def get_alphas(vortex_strengths):
            """
            Compute the angles of attack of the sections along their chords [degrees], and the
            derivatives of these by the vortex strengths.
            """
            V_normal_total = (V_normal + AIC @ vortex_strengths) * cos_sweeps
            V_squared = V_normal_total**2 + V_aft**2 + 1e-100  # Not 0 in still air
            return (
                np.arctan2d(V_normal_total, V_aft),
                AIC * tall(np.degrees(cos_sweeps * V_aft / V_squared)),
            )

        def get_residuals(vortex_strengths):
            """
            Compute by how much the lift coefficients differ, the slopes of the airfoils' ones, and the
            derivatives of the angles of attack by the vortex strengths.
            """
            alphas, alpha_influences = get_alphas(vortex_strengths)
            CLs = get_section_aerodynamics(alphas)["CL"]
            CLas = (get_section_aerodynamics(alphas + 1e-5)["CL"] - CLs) / 1e-5
            return (
                CL_per_vortex_strength * vortex_strengths - CLs,
                CLas,
                alpha_influences,
            )

        def get_jacobian(CLas, alpha_influences):
            return np.diag(CL_per_vortex_strength) - tall(CLas) * alpha_influences

        thin_airfoil_CLas = 2 * np.pi * np.radians(1) / cos_sweeps
        vortex_strengths = self._initial_vortex_strengths
        if vortex_strengths is None:
            residuals, _, alpha_influences = get_residuals(0 * V_normal)
            vortex_strengths = -np.linalg.solve(
                get_jacobian(thin_airfoil_CLas, alpha_influences), residuals
            )
        is_symbolic = np.is_casadi_type(AIC @ vortex_strengths + V_normal)
        for step in range(12 if is_symbolic else 80):
            residuals, CLas, alpha_influences = get_residuals(vortex_strengths)
            largest_residual = 1 if is_symbolic else np.max(np.abs(residuals))
            if largest_residual < 1e-10:
                break
            if largest_residual > 1e-3:
                # Past stall, the slope is zero or negative. A small positive one keeps the steps
                # short. Close to a solution, the true slope is needed to stay there.
                CLas = np.maximum(CLas, 0.15 * thin_airfoil_CLas)
            change = np.linalg.solve(get_jacobian(CLas, alpha_influences), residuals)
            # The few cases that are left after 50 steps jump back and forth across a solution, such as at
            # a kink in the lift curve of an airfoil at a low Reynolds number. Half steps end this.
            vortex_strengths = vortex_strengths - (change if step < 50 else change / 2)

        if isinstance(vortex_strengths, cas.MX):
            # Don't differentiate through these steps, which would be slow, but take the derivatives from
            # the equations that they solve. For this, add Newton steps whose value is zero, but not
            # their derivatives: one for right first derivatives, and another for the second ones.
            vortex_strengths = _stop_derivatives(vortex_strengths)
            _, CLas, alpha_influences = get_residuals(vortex_strengths)
            jacobian = _stop_derivatives(get_jacobian(CLas, alpha_influences))
            for _ in range(2):
                residuals, _, _ = get_residuals(vortex_strengths)
                vortex_strengths = vortex_strengths - np.linalg.solve(
                    jacobian, residuals - _stop_derivatives(residuals)
                )
        self.vortex_strengths = vortex_strengths

        ##### Evaluate the aerodynamics with induced effects
        alphas, _ = get_alphas(vortex_strengths)
        section_aero = get_section_aerodynamics(alphas)
        CDs = section_aero["CD"]
        CMs = section_aero["CM"]

        if not np.is_casadi_type(vortex_strengths):
            CL_error = np.max(
                np.abs(CL_per_vortex_strength * vortex_strengths - section_aero["CL"])
            )
            if CL_error > 0.02:
                warnings.warn(
                    f"LiftingLine did not converge: the lift coefficient of a wing section is off by {CL_error:.2g}.\n"
                    "This happens past stall, where lifting-line theory may have several solutions, or none.\n"
                    "Treat these results as rough estimates.",
                    stacklevel=2,
                )

        ##### Calculate forces
        ### Calculate Near-Field Forces and Moments
        # Governing Equation: The force on a straight, small vortex filament is F = rho * cross(V, l) * gamma,
        # where rho is density, V is the velocity vector, cross() is the cross product operator,
        # l is the vector of the filament itself, and gamma is the circulation.

        if self.verbose:
            print("Calculating induced forces on each panel...")
        # Calculate the induced velocity at the center of each bound leg

        velocities = freestream_velocities + np.concatenate(
            [
                influence @ tall(vortex_strengths)
                for influence in (u_centers_unit, v_centers_unit, w_centers_unit)
            ],
            axis=1,
        )

        velocity_magnitudes = np.linalg.norm(velocities, axis=1)

        # Calculate forces_inviscid_geometry, the force on the ith panel. Note that this is in GEOMETRY AXES,
        # not WIND AXES or BODY AXES.
        Vi_cross_li = np.cross(velocities, vortex_bound_leg, axis=1)

        forces_inviscid_geometry = (
            self.op_point.atmosphere.density()
            * Vi_cross_li
            * tall(self.vortex_strengths)
        )
        moments_inviscid_geometry = np.cross(
            np.add(vortex_centers, -wide(np.array(self.xyz_ref))),
            forces_inviscid_geometry,
        )

        # Add the loads on the chordwise legs, which run from the bound legs to the trailing edge
        leg_forces_geometry, leg_moments_geometry = _compute_chordwise_leg_loads(
            op_point=self.op_point,
            xyz_ref=self.xyz_ref,
            left_vortex_vertices=left_vortex_vertices,
            right_vortex_vertices=right_vortex_vertices,
            left_trailing_edge_vertices=back_left_vertices,
            right_trailing_edge_vertices=back_right_vertices,
            vortex_strengths=tall(self.vortex_strengths),
        )
        forces_inviscid_geometry = forces_inviscid_geometry + np.concatenate(
            leg_forces_geometry, axis=1
        )
        moments_inviscid_geometry = moments_inviscid_geometry + np.concatenate(
            leg_moments_geometry, axis=1
        )

        # Calculate total forces and moments
        force_inviscid_geometry = np.sum(forces_inviscid_geometry, axis=0)
        moment_inviscid_geometry = np.sum(moments_inviscid_geometry, axis=0)

        if self.verbose:
            print("Calculating profile forces and moments...")
        forces_profile_geometry = (
            0.5
            * self.op_point.atmosphere.density()
            * velocities
            * tall(velocity_magnitudes)
            * tall(CDs)
            * tall(areas)
        )

        moments_profile_geometry = np.cross(
            np.add(vortex_centers, -wide(np.array(self.xyz_ref))),
            forces_profile_geometry,
        )
        force_profile_geometry = np.sum(forces_profile_geometry, axis=0)
        moment_profile_geometry = np.sum(moments_profile_geometry, axis=0)

        # Compute pitching moment

        bound_leg_YZ = np.concatenate(  # Same as vortex_bound_leg, but with x-components zeroed out.
            [
                np.zeros((self.n_panels, 1)),
                vortex_bound_leg[:, 1:],
            ],
            axis=1,
        )  # Note: a copy, so that we don't modify `self.vortex_bound_leg` in-place.
        moments_pitching_geometry = (
            (0.5 * self.op_point.atmosphere.density() * tall(V_perpendicular**2))
            * tall(CMs)
            * tall(chords**2)
            * bound_leg_YZ
        )
        moment_pitching_geometry = np.sum(moments_pitching_geometry, axis=0)

        if self.verbose:
            print("Calculating total forces and moments...")

        force_total_geometry = np.add(force_inviscid_geometry, force_profile_geometry)
        moment_total_geometry = (
            np.add(moment_inviscid_geometry, moment_profile_geometry)
            + moment_pitching_geometry
        )

        # The whole load on each panel, for `get_spanwise_loads()`
        self.forces_geometry = forces_inviscid_geometry + forces_profile_geometry
        self.moments_geometry = (
            moments_inviscid_geometry
            + moments_profile_geometry
            + moments_pitching_geometry
        )

        return self.AeroComponentResults(
            s_ref=self.airplane.s_ref,
            c_ref=self.airplane.c_ref,
            b_ref=self.airplane.b_ref,
            op_point=self.op_point,
            F_g=force_total_geometry,
            M_g=moment_total_geometry,
        )

    def get_induced_velocity_at_points(
        self, points: np.ndarray, vortex_strengths: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Compute the induced velocity at a set of points in the flowfield.

        Parameters
        ----------
        points : np.ndarray
            A Nx3 array of points that you would like to know the induced velocities at. Given in
            geometry axes.
        vortex_strengths : np.ndarray | None
            The strength of each horseshoe vortex. If None, uses `LiftingLine.vortex_strengths`
            (which requires that the analysis has already been run).

        Returns
        -------
        np.ndarray
            A Nx3 of the induced velocity at those points. Given in geometry axes.
        """
        if vortex_strengths is None:
            try:
                vortex_strengths = self.vortex_strengths
            except AttributeError:
                raise ValueError(
                    "`LiftingLine.vortex_strengths` doesn't exist, so you need to pass in the `vortex_strengths` parameter."
                )

        u_induced, v_induced, w_induced = calculate_induced_velocity_horseshoe(
            x_field=tall(points[:, 0]),
            y_field=tall(points[:, 1]),
            z_field=tall(points[:, 2]),
            x_left=wide(self.left_vortex_vertices[:, 0]),
            y_left=wide(self.left_vortex_vertices[:, 1]),
            z_left=wide(self.left_vortex_vertices[:, 2]),
            x_right=wide(self.right_vortex_vertices[:, 0]),
            y_right=wide(self.right_vortex_vertices[:, 1]),
            z_right=wide(self.right_vortex_vertices[:, 2]),
            trailing_vortex_direction=(
                self.steady_freestream_direction
                if self.align_trailing_vortices_with_wind
                else np.array([1, 0, 0])
            ),
            gamma=wide(vortex_strengths),
            vortex_core_radius=(
                1e-8 if self.vortex_core_radius is None else self.vortex_core_radius
            ),
        )
        u_induced = np.sum(u_induced, axis=1)
        v_induced = np.sum(v_induced, axis=1)
        w_induced = np.sum(w_induced, axis=1)

        V_induced = np.stack([u_induced, v_induced, w_induced], axis=1)

        return V_induced

    def get_velocity_at_points(
        self,
        points: np.ndarray,
        vortex_strengths: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Compute the velocity at a set of points in the flowfield.

        Parameters
        ----------
        points : np.ndarray
            A Nx3 array of points that you would like to know the velocities at. Given in
            geometry axes.
        vortex_strengths : np.ndarray | None
            The strength of each horseshoe vortex. If None, uses `LiftingLine.vortex_strengths`
            (which requires that the analysis has already been run).

        Returns
        -------
        np.ndarray
            A Nx3 of the velocity at those points. Given in geometry axes.
        """
        V_induced = self.get_induced_velocity_at_points(
            points=points,
            vortex_strengths=vortex_strengths,
        )

        rotation_freestream_velocities = np.array(
            self.op_point.compute_rotation_velocity_geometry_axes(
                np.add(points, -wide(np.array(self.xyz_ref)))
            )
        )

        freestream_velocities = np.add(
            wide(self.steady_freestream_velocity), rotation_freestream_velocities
        )

        V = V_induced + freestream_velocities

        # if self.airplane.fuselages:
        #     V_induced_fuselage = self.calculate_fuselage_influences(
        #         points=points
        #     )
        #     V = V + V_induced_fuselage

        return V

    def calculate_fuselage_influences(self, points: np.ndarray) -> np.ndarray:
        """
        Compute the velocity influence of the fuselages at a set of points in the flowfield.

        Models each fuselage as a series of point sources along its centerline.

        Parameters
        ----------
        points : np.ndarray
            A Nx3 array of points that you would like to know the fuselage influences at. Given
            in geometry axes.

        Returns
        -------
        np.ndarray
            A Nx3 array of the fuselage-induced velocity at those points. Given in geometry axes.
        """
        this_fuse_centerline_points = []  # fuselage sections centres
        this_fuse_radii = []

        for fuse in self.airplane.fuselages:  # iterating through the airplane fuselages
            for xsec_num in range(
                len(fuse.xsecs)
            ):  # iterating through the current fuselage sections
                this_fuse_xsec = fuse.xsecs[xsec_num]
                this_fuse_centerline_points.append(this_fuse_xsec.xyz_c)
                this_fuse_radii.append(this_fuse_xsec.width / 2)

        this_fuse_centerline_points = np.stack(this_fuse_centerline_points, axis=0)
        this_fuse_centerline_points = (
            this_fuse_centerline_points[1:, :] + this_fuse_centerline_points[:-1, :]
        ) / 2
        this_fuse_radii = np.array(this_fuse_radii)

        areas = np.pi * this_fuse_radii**2
        freestream_x_component = (
            self.op_point.compute_freestream_velocity_geometry_axes()[0]
        )  # TODO add in rotation corrections, add in doublets for alpha
        sigmas = freestream_x_component * np.diff(areas)

        u_induced_fuse, v_induced_fuse, w_induced_fuse = (
            calculate_induced_velocity_point_source(
                x_field=tall(points[:, 0]),
                y_field=tall(points[:, 1]),
                z_field=tall(points[:, 2]),
                x_source=wide(this_fuse_centerline_points[:, 0]),
                y_source=wide(this_fuse_centerline_points[:, 1]),
                z_source=wide(this_fuse_centerline_points[:, 2]),
                sigma=wide(sigmas),
                viscous_radius=0.0001,
            )
        )

        # # Compressibility
        # dy *= self.beta
        # dz *= self.beta

        # For now, we're just putting a point source at the middle... # TODO make an actual line source
        # source_x = (dx[:, 1:] + dx[:, :-1]) / 2
        # source_y = (dy[:, 1:] + dy[:, :-1]) / 2
        # source_z = (dz[:, 1:] + dz[:, :-1]) / 2

        fuselage_influences_x = np.sum(u_induced_fuse, axis=1)
        fuselage_influences_y = np.sum(v_induced_fuse, axis=1)
        fuselage_influences_z = np.sum(w_induced_fuse, axis=1)

        fuselage_influences = np.stack(
            [fuselage_influences_x, fuselage_influences_y, fuselage_influences_z],
            axis=1,
        )

        return fuselage_influences

    def calculate_streamlines(
        self,
        seed_points: np.ndarray | None = None,
        n_steps: int = 300,
        length: float | None = None,
    ) -> np.ndarray:
        """
        Compute streamlines, starting at specific seed points.

        After running this function, a new instance variable `LiftingLine.streamlines` is
        computed.

        Uses simple forward-Euler integration with a fixed spatial stepsize (i.e., velocity
        vectors are normalized before ODE integration). After investigation, it's not worth doing
        fancier ODE integration methods (adaptive schemes, RK substepping, etc.), due to the
        near-singular conditions near vortex filaments.

        Parameters
        ----------
        seed_points : np.ndarray | None
            A Nx3 ndarray that contains a list of points where streamlines are started. Will be
            auto-calculated if not specified.
        n_steps : int
            The number of individual streamline steps to trace. Minimum of 2.
        length : float | None
            The approximate total length of the streamlines desired, in meters. Will be
            auto-calculated if not specified.

        Returns
        -------
        streamlines : np.ndarray
            A 3D array with dimensions: (n_seed_points) x (3) x (n_steps). Consists of
            streamlines data.

            Result is also saved as an instance variable, LiftingLine.streamlines.
        """
        if self.verbose:
            print("Calculating streamlines...")
        if length is None:
            length = self.airplane.c_ref * 5
        if seed_points is None:
            left_TE_vertices = self.back_left_vertices
            right_TE_vertices = self.back_right_vertices
            N_streamlines_target = 200
            seed_points_per_panel = np.maximum(
                1, N_streamlines_target // len(left_TE_vertices)
            )

            nondim_node_locations = np.linspace(0, 1, seed_points_per_panel + 1)
            nondim_seed_locations = (
                nondim_node_locations[1:] + nondim_node_locations[:-1]
            ) / 2

            seed_points = np.concatenate(
                [
                    x * left_TE_vertices + (1 - x) * right_TE_vertices
                    for x in nondim_seed_locations
                ]
            )

        streamlines = np.empty((len(seed_points), 3, n_steps))
        streamlines[:, :, 0] = seed_points
        for i in range(1, n_steps):
            V = self.get_velocity_at_points(streamlines[:, :, i - 1])
            streamlines[:, :, i] = streamlines[
                :, :, i - 1
            ] + length / n_steps * V / tall(np.linalg.norm(V, axis=1))

        self.streamlines = streamlines

        if self.verbose:
            print("Streamlines calculated.")

        return streamlines

    def draw(
        self,
        c: np.ndarray | None = None,
        cmap: str | None = None,
        colorbar_label: str | None = None,
        show: bool = True,
        show_kwargs: dict | None = None,
        draw_streamlines=True,
        recalculate_streamlines=False,
        backend: str = "pyvista",
    ):
        """
        Draw the solution.

        Note: Must be called on a SOLVED AeroProblem object. To solve an AeroProblem, use
        opti.solve(). To substitute a solved solution, use ap = sol(ap).
        """
        if show_kwargs is None:
            show_kwargs = {}

        if c is None:
            c = self.vortex_strengths
            colorbar_label = "Vortex Strengths"

        if draw_streamlines:
            if (not hasattr(self, "streamlines")) or recalculate_streamlines:
                self.calculate_streamlines()

        if backend == "plotly":
            from aerosandbox.visualization.plotly_Figure3D import Figure3D

            fig = Figure3D()

            for i in range(len(self.front_left_vertices)):
                fig.add_quad(
                    points=[
                        self.front_left_vertices[i, :],
                        self.back_left_vertices[i, :],
                        self.back_right_vertices[i, :],
                        self.front_right_vertices[i, :],
                    ],
                    intensity=c[i],
                    outline=True,
                )

            if draw_streamlines:
                for i in range(self.streamlines.shape[0]):
                    fig.add_streamline(self.streamlines[i, :, :].T)

            return fig.draw(
                show=show,
                colorbar_title=colorbar_label,
                **show_kwargs,
            )

        elif backend == "pyvista":
            with optional_package():
                import pyvista as pv

            plotter = pv.Plotter()
            plotter.title = "ASB LiftingLine"
            plotter.add_axes()
            plotter.show_grid(color="gray")

            ### Draw the airplane mesh
            points = np.concatenate(
                [
                    self.front_left_vertices,
                    self.back_left_vertices,
                    self.back_right_vertices,
                    self.front_right_vertices,
                ]
            )
            N = len(self.front_left_vertices)
            range_N = np.arange(N)
            faces = tall(range_N) + wide(np.array([0, 1, 2, 3]) * N)

            mesh = pv.PolyData(
                *mesh_utils.convert_mesh_to_polydata_format(points, faces)
            )
            scalar_bar_args = {}
            if colorbar_label is not None:
                scalar_bar_args["title"] = colorbar_label
            plotter.add_mesh(
                mesh=mesh,
                scalars=c,
                show_edges=True,
                show_scalar_bar=c is not None,
                scalar_bar_args=scalar_bar_args,
                cmap=cmap,
            )

            ### Draw the streamlines
            if draw_streamlines:
                import aerosandbox.tools.pretty_plots as p

                for i in range(self.streamlines.shape[0]):
                    plotter.add_mesh(
                        pv.Spline(self.streamlines[i, :, :].T),
                        color=p.adjust_lightness("#7700FF", 1.5),
                        opacity=0.7,
                        line_width=1,
                    )

            if show:
                plotter.show(**show_kwargs)
            return plotter

        else:
            raise ValueError("Bad value of `backend`!")
            # # Fuselages
            # for fuse_id in range(len(self.airplane.fuselages)):
            #     fuse: Fuselage = self.airplane.fuselages[fuse_id]
            #
            #     for xsec_id in range(len(fuse.xsecs) - 1):
            #         xsec_1: FuselageXSec = fuse.xsecs[xsec_id]
            #         xsec_2: FuselageXSec = fuse.xsecs[xsec_id + 1]
            #
            #         r1 = xsec_1.equivalent_radius(preserve="area")
            #         r2 = xsec_2.equivalent_radius(preserve="area")
            #         points_1 = np.zeros((fuse.xsec_perimeter, 3))
            #         points_2 = np.zeros((fuse.xsec_perimeter, 3))
            #         for point_index in range(fuse.xsec_perimeter):
            #             from aerosandbox.numpy import rotation_matrix_3D
            #             rot = rotation_matrix_3D(
            #                 2 * np.pi * point_index / fuse.xsec_perimeter,
            #                 [1, 0, 0],
            #                 True
            #             ).toarray()
            #             points_1[point_index, :] = rot @ np.array([0, 0, r1])
            #             points_2[point_index, :] = rot @ np.array([0, 0, r2])
            #         points_1 = points_1 + np.array(xsec_1.xyz_c).reshape(-1)
            #         points_2 = points_2 + np.array(xsec_2.xyz_c).reshape(-1)
            #
            #         for point_index in range(fuse.circumferential_panels):
            #
            #             fig.add_quad(points=[
            #                 points_1[(point_index) % fuse.xsec_perimeter, :],
            #                 points_1[(point_index + 1) % fuse.xsec_perimeter, :],
            #                 points_2[(point_index + 1) % fuse.xsec_perimeter, :],
            #                 points_2[(point_index) % fuse.xsec_perimeter, :],
            #             ],
            #                 intensity=0,
            #             )

            # if draw_streamlines:
            #     if (not hasattr(self, 'streamlines')) or recalculate_streamlines:
            #         if self.verbose:
            #             print("Calculating streamlines...")
            #         seed_points = (back_left_vertices + back_right_vertices) / 2
            #         self.calculate_streamlines(seed_points=seed_points)
            #
            #     if self.verbose:
            #         print("Parsing streamline data...")
            #     n_streamlines = self.streamlines[0].shape[0]
            #     n_timesteps = len(self.streamlines)
            #
            #     for streamlines_num in range(n_streamlines):
            #         streamline = [self.streamlines[ts][streamlines_num, :] for ts in range(n_timesteps)]
            #         fig.add_streamline(
            #             points=streamline,
            #             mirror=self.run_symmetric
            #         )


if __name__ == "__main__":
    import aerosandbox as asb
    import aerosandbox.numpy as np
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                symmetric=False,
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, 0, 0], chord=1, airfoil=asb.Airfoil("naca0012")
                    ),
                    asb.WingXSec(
                        xyz_le=[0, 5, 0], chord=1, airfoil=asb.Airfoil("naca0012")
                    ),
                ],
            )
        ]
    )

    ll = LiftingLine(
        airplane=airplane,
        op_point=OperatingPoint(
            velocity=100,
            alpha=5,
            beta=0,
        ),
        xyz_ref=[0.25, 0, 0],
        spanwise_resolution=5,
    )

    aero = ll.run()

    print(aero["CL"])
    print(aero["CL"] / aero["CD"])

    @np.vectorize
    def get_aero(resolution):
        return LiftingLine(
            airplane=airplane,
            op_point=OperatingPoint(
                velocity=100,
                alpha=5,
                beta=0,
            ),
            xyz_ref=[0.25, 0, 0],
            spanwise_resolution=resolution,
        ).run()

    resolutions = 1 + np.arange(20)
    aeros = get_aero(resolutions)

    fig, ax = plt.subplots(3, 1)
    ax[0].semilogx(resolutions, [aero["CL"] for aero in aeros])
    ax[0].plot(
        resolutions,
        np.array([aero["CL"] for aero in aeros]) * (resolutions) / (resolutions + 0.3),
        # np.array([aero["CL"] for aero in aeros]) * (resolutions) / (resolutions + 0.3),
    )
    ax[1].plot(resolutions, [aero["CD"] for aero in aeros])
    ax[1].plot(
        resolutions,
        np.array([aero["CD"] for aero in aeros]) * (resolutions + 0.2) / (resolutions),
    )
    ax[2].plot(resolutions, [aero["CL"] / aero["CD"] for aero in aeros])
    p.show_plot()
