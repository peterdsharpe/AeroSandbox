from aerosandbox import ExplicitAnalysis
from aerosandbox.common import AeroSandboxObject, _float_results
from aerosandbox.geometry import Airplane, Wing, Fuselage
from aerosandbox.performance import OperatingPoint
import aerosandbox.library.aerodynamics as aero
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.fuselage_aerodynamics_utilities import (
    critical_mach,
    jorgensen_eta,
    fuselage_base_drag_coefficient,
    fuselage_form_factor,
    munk_apparent_mass_factor,
)
from aerosandbox.library.aerodynamics import transonic
import aerosandbox.library.aerodynamics as aerolib
from aerosandbox.library.aerodynamics.inviscid import (
    _inviscid_span_efficiency,
    _relative_aspect_ratios_of_a_vee,
)
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.softmax_scalefree import (
    softmax_scalefree,
)
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_wake import WingWake
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from aerosandbox.geometry import ControlSurface


class AeroBuildup(ExplicitAnalysis):
    """
    A workbook-style aerodynamics buildup.

    This is a fast estimate of the viscous forces and moments on a whole airplane. It works at any angle of attack and
    sideslip, takes arrays of operating points, and can be used inside an optimization.

    What it includes:

    - Wings: lift, profile drag, wave drag and pitching moment of each section, from the airfoil's aerodynamics
      (NeuralFoil) at the local flow angle, Reynolds number and Mach number, corrected for the finite span. Control
      surfaces, sweep, dihedral (including V-tails), and roll, pitch and yaw rates.
    - Induced drag: of each wing, and of the wings on each other, from the flow in the Trefftz plane.
    - The flow that wings induce on each other, such as the downwash of the wing on the tail.
    - Fuselages: lift and moments from slender-body theory with viscous crossflow; friction, base and wave drag. A
      fuselage also acts as an end plate for a fin whose first cross-section lies on its surface.

    What it leaves out:

    - The distribution of lift within each section of a wing (between two cross-sections), so each wing should have a few
      sections if it has twist, taper or partial-span control surfaces.
    - The influence of fuselages on symmetric wings, of wings on fuselages, and of the tailplane as an end plate for the
      fin. For airplanes with a fuselage, `Cnb` is therefore too low, by 38% to 73% for the four airplanes that we
      checked.
    - The variation of the flow within each section due to roll and yaw rates. With one section from root to tip, the
      moments that a wing makes due to these rates (`Clp`, `Clr`, `Cnp`) are 25% to 30% smaller than with many sections.
      Use `Wing.subdivide_sections()` if you need them.
    - A good estimate for wings that leave a gap at the fuselage. Their static margins can be off by 10% of the chord or
      more. Draw wings through the fuselage, to the plane of symmetry.
    - A good estimate for wings that fold back over themselves, such as a C-wing or a box wing, if they are drawn as one
      `Wing`. Their lift is 20% to 35% too high, and a ring gets 30% too little induced drag. It is better to draw the
      part that folds back as a separate `Wing`.
    - The roll due to sideslip of an unswept wing without dihedral, and the lift due to pitch rate of a wing alone.
    - Propulsors, ground effect, and interference drag.

    `VortexLatticeMethod`, `LiftingLine` and `AVL` solve for the distribution of lift.

    Examples
    --------
    >>> import aerosandbox as asb
    >>> wing = asb.Wing(
    ...     symmetric=True,
    ...     xsecs=[
    ...         asb.WingXSec(xyz_le=[0, 0, 0], chord=0.2, airfoil=asb.Airfoil("sd7037")),
    ...         asb.WingXSec(xyz_le=[0.05, 1, 0.1], chord=0.1, airfoil=asb.Airfoil("sd7037")),
    ...     ],
    ... )
    >>> analysis = asb.AeroBuildup(  # This sets up the analysis, but doesn't execute calculation
    ...     airplane=asb.Airplane(wings=[wing], xyz_ref=[0.05, 0, 0]),
    ...     op_point=asb.OperatingPoint(velocity=10, alpha=5),
    ... )
    >>> aero = analysis.run()  # This executes the actual aero analysis.
    >>> lift_to_drag = aero["L"] / aero["D"]
    >>> # Same, but also gets stability derivatives:
    >>> aero = analysis.run_with_stability_derivatives()
    >>> neutral_point = aero["x_np"]  # [m]
    """

    default_analysis_specific_options = {
        Fuselage: dict(
            E_wave_drag=2.5,  # Wave drag efficiency factor
            # Defined by Raymer, "Aircraft Design: A Conceptual Approach", 2nd Ed. Chap. 12.5.9 "Supersonic Parasite Drag".
            # Notated there as "E_WD".
            #
            # Various recommendations:
            #   * For a perfect Sears-Haack body, 1.0
            #   * For a clean aircraft with smooth volume distribution (e.g., BWB), 1.2
            #   * For a "more typical supersonic...", 1.8 - 2.2
            #   * For a "poor supersonic design", 2.5 - 3.0
            #   * The F-15 has E_WD = 2.9.
            nose_fineness_ratio=3,  # Fineness ratio (length / diameter) of the nose section of the fuselage.
            # Impacts wave drag calculations, among other things.
        ),
    }

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: np.ndarray | list[float] | None = None,
        model_size: Literal["small", "large"] = "small",
        include_wave_drag: bool = True,
    ):
        """
        Initialize a new AeroBuildup analysis as an object.

        Note: to run the analysis, you need to first instantiate the object, then call the .run()
        method.

        Parameters
        ----------
        airplane : Airplane
            The airplane to analyze.
        op_point : OperatingPoint
            The operating point to analyze at. Note that this can be vectorized (i.e., attributes
            of the OperatingPoint object can be arrays, in which case AeroBuildup analysis will be
            vectorized).
        xyz_ref : np.ndarray | list[float] | None
            The reference point for the aerodynamic forces and moments. This is the point about
            which the moments are taken, and the point at which the forces are applied. Defaults
            to the airplane's xyz_ref.
        model_size : Literal["small", "large"]
            The size of the NeuralFoil model to use for 2D airfoil aerodynamics.
        include_wave_drag : bool
            Whether to include wave drag in the analysis. Defaults to True.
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
        self.include_wave_drag = include_wave_drag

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
        span_effective: float
        # The effective span of the component's Trefftz-plane wake, used for induced drag calculations. For symmetric
        # wings, this is the span of the flat wing with the same induced drag at the same vertical force. [m]
        oswalds_efficiency: float  # The inviscid part of Oswald's efficiency factor [-]
        sectional_loads: list[tuple[list, list]]
        # The force of each section [N], and its point of application relative to `xyz_ref` [m], in geometry axes
        sectional_circulations: list = field(default_factory=list)
        # For wings, the bound circulation of each section [m^2/s], in the same order
        sectional_alphas_zero_lift: list = field(default_factory=list)
        # For wings, the zero-lift angle of attack of the airfoil of each section [deg], in the same order
        D_wave: float | np.ndarray = 0.0  # The wave drag [N], which `D` includes
        analysis_confidence: float | np.ndarray = 1.0
        # For wings, the lowest confidence of NeuralFoil in any of the airfoil analyses [-]
        sectional_D_induced: list = field(default_factory=list)
        # For wings, the drag that the wing induces on each of its own sections [N], in the order of `sectional_loads`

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
                        f"span_effective={self.span_effective}, oswalds_efficiency={self.oswalds_efficiency},",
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
                self.F_g[0],
                self.F_g[1],
                self.F_g[2],
                from_axes="geometry",
                to_axes="body",
            )

        @property
        def F_w(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of forces in wind axes [N].
            """
            return self.op_point.convert_axes(
                self.F_g[0],
                self.F_g[1],
                self.F_g[2],
                from_axes="geometry",
                to_axes="wind",
            )

        @property
        def M_b(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of moments about body axes [Nm].
            """
            return self.op_point.convert_axes(
                self.M_g[0],
                self.M_g[1],
                self.M_g[2],
                from_axes="geometry",
                to_axes="body",
            )

        @property
        def M_w(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of moments about wind axes [Nm].
            """
            return self.op_point.convert_axes(
                self.M_g[0],
                self.M_g[1],
                self.M_g[2],
                from_axes="geometry",
                to_axes="wind",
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

    def run(
        self,
    ) -> dict[str, float | np.ndarray | list[float | np.ndarray]]:
        """
        Compute the aerodynamic forces and moments on the airplane.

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
            - 'D_profile', the drag [N] except for the induced drag: friction, pressure and wave drag
            - 'D_induced', the induced drag [N]
            - 'D_wave', the wave drag of wings and fuselages [N], which 'D_profile' includes
            - 'analysis_confidence', the lowest confidence [-] that NeuralFoil has in the analysis of any
              airfoil on the airplane, from 0 to 1. If it is low, a part of the airplane is probably
              stalled, or outside of the range that NeuralFoil was trained on.
            - 'wing_aero_components' and 'fuselage_aero_components', lists with the forces and
              moments on each wing and fuselage

            Nondimensional values are nondimensionalized using reference values in the
            AeroBuildup.airplane object.

            Data types:

            - The "L", "Y", "D", "l_b", "m_b", "n_b", "CL", "CY", "CD", "Cl", "Cm", and "Cn"
              keys are:

                - floats if the OperatingPoint object is not vectorized (i.e., if all
                  attributes of OperatingPoint are floats, not arrays).

                - arrays if the OperatingPoint object is vectorized (i.e., if any attribute
                  of OperatingPoint is an array).

            - The "F_g", "F_b", "F_w", "M_g", "M_b", and "M_w" keys are always lists, which
              will contain either floats or arrays, again depending on whether the
              OperatingPoint object is vectorized or not.
        """

        ### Compute the forces on each component
        wings = self.airplane.wings
        wing_aero_components = [
            self.wing_aerodynamics(wing=wing, include_induced_drag=False)
            for wing in wings
        ]
        if len(wings) > 1:
            # Repeat this with the velocities that the wings induce on each other (e.g., the downwash on the tail),
            # which follow from the lift found above.
            wakes = [WingWake(wing) for wing in wings]
            wing_aero_components = [
                self.wing_aerodynamics(
                    wing=wing,
                    include_induced_drag=False,
                    _section_kwargs=[
                        dict(induced_velocity=velocity, alpha_zero_lift=alpha)
                        for velocity, alpha in zip(
                            self._induced_velocities_on_wing(
                                i, wakes, wing_aero_components
                            ),
                            wing_aero_components[i].sectional_alphas_zero_lift,
                        )
                    ],
                )
                for i, wing in enumerate(wings)
            ]
        fuselage_aero_components = [
            self.fuselage_aerodynamics(fuselage=fuse, include_induced_drag=False)
            for fuse in self.airplane.fuselages
        ]

        aero_components = wing_aero_components + fuselage_aero_components

        ### Sum up the forces
        F_g_total = [sum([comp.F_g[i] for comp in aero_components]) for i in range(3)]
        M_g_total = [sum([comp.M_g[i] for comp in aero_components]) for i in range(3)]

        ##### Add in the induced drag
        Q = self.op_point.dynamic_pressure() + 1e-100  # Avoids 0 / 0 at zero airspeed

        drag_direction_g = self.op_point.convert_axes(
            -1, 0, 0, from_axes="wind", to_axes="geometry"
        )

        def get_lift(F_g):  # The part of a force that is normal to the freestream
            drag = np.dot(F_g, drag_direction_g, manual=True)
            return [F_g[i] - drag * drag_direction_g[i] for i in range(3)]

        ### Find the induced drag of each section, and its point of application
        sectional_D_induced = []

        # The induced drag of each wing by itself
        for component in wing_aero_components:
            for sect_D, (_, sect_xyz) in zip(
                component.sectional_D_induced, component.sectional_loads
            ):
                sectional_D_induced.append((sect_D, sect_xyz))

        # The induced drag that the wings cause on each other
        density = self.op_point.atmosphere.density()
        for i, component in enumerate(wing_aero_components):
            for j, other in enumerate(wing_aero_components):
                if i == j:
                    continue
                influence = wakes[i].drag_influence(wakes[j])
                for k, (_, sect_xyz) in enumerate(component.sectional_loads):
                    sect_D = (
                        density
                        * component.sectional_circulations[k]
                        * sum(
                            influence[k, m] * circulation
                            for m, circulation in enumerate(
                                other.sectional_circulations
                            )
                        )
                    )
                    sectional_D_induced.append((sect_D, sect_xyz))

        # The fuselages add their lift to the wake with the largest span
        if len(fuselage_aero_components) > 0:
            D_per_lift_squared = 1 / (
                Q
                * np.pi
                * softmax_scalefree(
                    [
                        comp.span_effective**2 * comp.oswalds_efficiency
                        for comp in aero_components
                    ]
                )
            )
            lift_total = get_lift(F_g_total)
            lift_wings = [
                sum(get_lift(comp.F_g)[i] for comp in wing_aero_components)
                for i in range(3)
            ]
            for component in fuselage_aero_components:
                for sect_F_g, sect_xyz in component.sectional_loads:
                    sect_D = (
                        np.dot(
                            sect_F_g,
                            [lift_total[i] + lift_wings[i] for i in range(3)],
                            manual=True,
                        )
                        * D_per_lift_squared
                    )
                    sectional_D_induced.append((sect_D, sect_xyz))

        ### Sum it up
        D_induced = sum(sect_D for sect_D, _ in sectional_D_induced)
        for sect_D, sect_xyz in sectional_D_induced:
            sect_M_g = np.cross(sect_xyz, drag_direction_g, manual=True)
            for i in range(3):
                F_g_total[i] = F_g_total[i] + sect_D * drag_direction_g[i]
                M_g_total[i] = M_g_total[i] + sect_D * sect_M_g[i]

        ##### Start to assemble the output
        output = {
            "F_g": F_g_total,
            "M_g": M_g_total,
        }

        ##### Add in other metrics
        output["F_b"] = self.op_point.convert_axes(
            F_g_total[0],
            F_g_total[1],
            F_g_total[2],
            from_axes="geometry",
            to_axes="body",
        )
        output["F_w"] = self.op_point.convert_axes(
            F_g_total[0],
            F_g_total[1],
            F_g_total[2],
            from_axes="geometry",
            to_axes="wind",
        )
        output["M_b"] = self.op_point.convert_axes(
            M_g_total[0],
            M_g_total[1],
            M_g_total[2],
            from_axes="geometry",
            to_axes="body",
        )
        output["M_w"] = self.op_point.convert_axes(
            M_g_total[0],
            M_g_total[1],
            M_g_total[2],
            from_axes="geometry",
            to_axes="wind",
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
        output["wing_aero_components"] = wing_aero_components
        output["fuselage_aero_components"] = fuselage_aero_components

        ##### Add the drag breakdown
        output["D_profile"] = sum([comp.D for comp in aero_components])
        output["D_induced"] = D_induced
        output["D_wave"] = sum([comp.D_wave for comp in aero_components])

        ##### Add the lowest confidence of any of the airfoil analyses
        output["analysis_confidence"] = 1.0
        for comp in wing_aero_components:
            output["analysis_confidence"] = np.minimum(
                output["analysis_confidence"], comp.analysis_confidence
            )

        return _float_results(output)

    @staticmethod
    def _induced_velocities_on_wing(
        index: int,
        wakes: list[WingWake],
        wing_aero_components: list[AeroComponentResults],
    ) -> list[list]:
        """
        Compute the velocities that all other wings induce on a wing.

        Returns
        -------
        A list with an [x, y, z] velocity for each section of the wing [m/s], in geometry axes, in the order of
        `AeroComponentResults.sectional_loads`.
        """
        velocities = [
            [0.0, 0.0, 0.0] for _ in wing_aero_components[index].sectional_loads
        ]
        for j, other in enumerate(wing_aero_components):
            if j == index:
                continue
            influences = wakes[index].velocity_influence(wakes[j])
            for k, velocity in enumerate(velocities):
                for i in range(3):
                    for m, circulation in enumerate(other.sectional_circulations):
                        velocity[i] = velocity[i] + influences[i][k, m] * circulation
        return velocities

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
            AeroBuildup.airplane object.

            Data types:

            - The "L", "Y", "D", "l_b", "m_b", "n_b", "CL", "CY", "CD", "Cl", "Cm", and "Cn"
              keys are:

                - floats if the OperatingPoint object is not vectorized (i.e., if all
                  attributes of OperatingPoint are floats, not arrays).

                - arrays if the OperatingPoint object is vectorized (i.e., if any attribute
                  of OperatingPoint is an array).

            - The "F_g", "F_b", "F_w", "M_g", "M_b", and "M_w" keys are always lists, which
              will contain either floats or arrays, again depending on whether the
              OperatingPoint object is vectorized or not.
        """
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
            # The addition is not done in-place, since `copy()` is shallow, so this would change the user's arrays.
            incremented_op_point = self.op_point.copy()
            setattr(
                incremented_op_point,
                d,
                getattr(self.op_point, d) + finite_difference_amounts[d],
            )

            aerobuildup_incremented = self.copy()
            aerobuildup_incremented.op_point = incremented_op_point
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

    def _end_plate_factor_of_fuselages(self, wing: Wing) -> float | np.ndarray:
        """
        Compute the factor by which the fuselages raise the effective aspect ratio of a wing on one side, such as a fin.

        A fuselage acts on a fin as an end plate, and speeds up the crossflow around the fin's root. A fin with a height
        `s` above the axis of a cylinder with radius `R` lifts more than the same fin in isolation, by the factor::

            1 + 6 * (R / s) + (R / s)^2

        This is exact for slender shapes, where the lift is proportional to the aspect ratio. So, the factor is applied
        to the aspect ratio here, which gives a smaller gain for fins with larger aspect ratios. It follows from the
        apparent mass in crossflow of a circle (radius R) with a line that extends to s: the Joukowski transformation
        turns this into a plate with a length of `(s + R)^2 / s`, and the apparent mass of the circle is subtracted, as
        the lift of the fuselage itself is computed separately. For the method, see Bryson, "Stability Derivatives for a
        Slender Missile with Application to a Wing-Body-Vertical-Tail Configuration", J. Aeronautical Sciences, 1953; and
        Nielsen, "Missile Aerodynamics", 1960, Ch. 10.

        The root (the first cross-section) belongs on the surface of the fuselage, since the factor applies to the part of
        the fin that is outside of the fuselage. A root that is drawn inside of the fuselage gives too much lift, here as
        in the rest of AeroBuildup. The effect fades out for a root that does not touch the fuselage, which includes one
        behind its tail. At a gap of one fuselage radius, it is gone.
        """
        root = wing._compute_xyz_of_WingXSec(0, x_nondim=0.5, z_nondim=0)
        tip = wing._compute_xyz_of_WingXSec(-1, x_nondim=0.5, z_nondim=0)

        factor = 1.0
        for fuselage in self.airplane.fuselages:
            # Interpolate the center (y, z) and the size of the fuselage at the root of the fin
            sections = [
                [xsec.xyz_c[1], xsec.xyz_c[2], xsec.width, xsec.height]
                for xsec in fuselage.xsecs
            ]
            y, z, width, height = sections[0]
            for i, (xsec_a, xsec_b) in enumerate(
                zip(fuselage.xsecs[:-1], fuselage.xsecs[1:])
            ):
                fraction = np.clip(
                    (root[0] - xsec_a.xyz_c[0])
                    / (xsec_b.xyz_c[0] - xsec_a.xyz_c[0] + 1e-100),
                    0,
                    1,
                )
                y, z, width, height = [
                    value + fraction * (b - a)
                    for value, a, b in zip(
                        (y, z, width, height), sections[i], sections[i + 1]
                    )
                ]

            # The radius is the extent of the fuselage in the direction of the tip
            tip_distance = ((tip[1] - y) ** 2 + (tip[2] - z) ** 2 + 1e-100) ** 0.5
            radius = (
                (width / 2 * (tip[1] - y)) ** 2
                + (height / 2 * (tip[2] - z)) ** 2
                + 1e-100
            ) ** 0.5 / tip_distance

            # The gap has a part normal to the axis, and a part ahead of the nose or behind the tail
            root_distance = ((root[1] - y) ** 2 + (root[2] - z) ** 2 + 1e-100) ** 0.5
            gap_squared = (
                np.maximum(root_distance - radius, 0) ** 2
                + np.maximum(fuselage.xsecs[0].xyz_c[0] - root[0], 0) ** 2
                + np.maximum(root[0] - fuselage.xsecs[-1].xyz_c[0], 0) ** 2
            )
            attachment = (1 - np.minimum(gap_squared / radius**2, 1)) ** 2
            ratio = np.minimum(radius / tip_distance, 1)
            factor = factor + attachment * (6 * ratio + ratio**2)

        return factor

    def wing_aerodynamics(
        self,
        wing: Wing,
        include_induced_drag: bool = True,
        _section_kwargs: list[dict] | None = None,
    ) -> AeroComponentResults:
        """
        Estimate the aerodynamic forces, moments, and derivatives on a wing in isolation.

        Moments are computed about `AeroBuildup.xyz_ref`, the moment reference point of this
        analysis.

        Parameters
        ----------
        wing : Wing
            A Wing object that you wish to analyze.
        include_induced_drag : bool
            Whether to include induced drag in the computed forces.

        Returns
        -------
        AeroComponentResults
            The aerodynamic forces and moments on the wing.
        """
        ##### Alias a few things for convenience
        op_point = self.op_point
        # wing_options = self.get_options(wing) # currently no wing options

        ##### Compute general wing properties
        wing_MAC = wing.mean_aerodynamic_chord()
        wing_taper = wing.taper_ratio()
        wing_sweep = wing.mean_sweep_angle()

        ##### Compute the wing span properties
        sectional_spans = wing.span(
            type="yz",
            include_centerline_distance=False,
            _sectional=True,
        )
        half_span = sum(sectional_spans)
        if len(wing.xsecs) > 0:
            span_inboard_to_YZ_plane = np.inf
            for i in range(len(wing.xsecs)):
                span_inboard_to_YZ_plane = np.minimum(
                    span_inboard_to_YZ_plane,
                    np.abs(
                        wing._compute_xyz_of_WingXSec(i, x_nondim=0.25, z_nondim=0)[1]
                    ),
                )
        else:
            span_inboard_to_YZ_plane = 0

        ##### Compute the wing area properties
        xsec_chords = [xsec.chord for xsec in wing.xsecs]
        sectional_chords = [
            (inner_chord + outer_chord) / 2
            for inner_chord, outer_chord in zip(xsec_chords[1:], xsec_chords[:-1])
        ]
        sectional_areas = [
            span * chord for span, chord in zip(sectional_spans, sectional_chords)
        ]
        half_area = sum(sectional_areas)
        area_inboard_to_YZ_plane = span_inboard_to_YZ_plane * wing_MAC

        xsec_quarter_chords = [
            wing._compute_xyz_of_WingXSec(
                index=i,
                x_nondim=0.25,
                z_nondim=0,
            )
            for i in range(len(wing.xsecs))
        ]

        if wing.symmetric:
            ### The two halves influence each other. This depends on the dihedral, and on whether the loads on both halves
            # are equal (e.g., lift) or opposite (e.g., due to sideslip or roll rate).
            section_ends = list(pairwise(xsec_quarter_chords))
            sectional_cos_dihedral, sectional_sin_dihedral = [
                [
                    (b[axis] - a[axis]) / (span + 1e-100)
                    for (a, b), span in zip(section_ends, sectional_spans)
                ]
                for axis in (1, 2)
            ]

            # A section that folds back over the wing, as in a box wing, adds height, but no width.
            y_min = y_max = xsec_quarter_chords[0][1]
            widths, unfolded_spans = [], []
            for a, b in section_ends:
                y_min_new, y_max_new = np.minimum(y_min, b[1]), np.maximum(y_max, b[1])
                widths.append((y_max_new - y_max) + (y_min - y_min_new))
                unfolded_spans.append(
                    (widths[-1] ** 2 + (b[2] - a[2]) ** 2 + 1e-100) ** 0.5
                )
                y_min, y_max = y_min_new, y_max_new
            half_span = sum(unfolded_spans)

            cos_squared_dihedral = (
                sum(width**2 / span for width, span in zip(widths, unfolded_spans))
                / half_span
            )
            relative_AR_equal, relative_AR_opposite = _relative_aspect_ratios_of_a_vee(
                cos_squared_dihedral=cos_squared_dihedral,
                gap=2 * span_inboard_to_YZ_plane / half_span,
            )

            # Half of a gap at the root counts as a part of the wing, as there is usually a fuselage that carries lift.
            # This fades out if the wing is vertical, as with twin fins.
            carryover = 0.5 * cos_squared_dihedral
            span = 2 * (half_span + span_inboard_to_YZ_plane * carryover)
            area = 2 * (half_area + area_inboard_to_YZ_plane * carryover)
            aspect_ratio = span**2 / area
            AR_equal = aspect_ratio * relative_AR_equal
            AR_opposite = aspect_ratio * relative_AR_opposite
            # The added number keeps the derivative finite if the wing is vertical.
            span_effective = (
                span * (relative_AR_equal * (cos_squared_dihedral + 1e-6)) ** 0.5
            )

        else:
            span_effective = (
                half_span * self._end_plate_factor_of_fuselages(wing) ** 0.5
            )
            aspect_ratio = AR_equal = span_effective**2 / half_area

        mach = op_point.mach()
        # mach_normal = mach * np.cosd(sweep)

        def get_AR_3D_factor(aspect_ratio):
            return aerolib.CL_over_Cl(
                aspect_ratio=aspect_ratio,
                mach=mach,
                sweep=wing_sweep,
                Cl_is_compressible=True,
            )

        AR_3D_factor = get_AR_3D_factor(AR_equal)
        # The inviscid span efficiency, since the profile drag already includes the viscous drag due to lift.
        oswalds_efficiency = _inviscid_span_efficiency(
            taper_ratio=wing_taper,
            aspect_ratio=aspect_ratio,
            sweep=wing_sweep,
        )
        areas = wing.area(_sectional=True)

        aerodynamic_centers = wing.aerodynamic_center(_sectional=True)

        ### Model for the neutral point movement due to lifting-line unsweep near centerline
        # See /studies/AeroBuildup_LL_unsweep_calibration
        a = aspect_ratio / (aspect_ratio + 2)
        s = np.radians(wing_sweep)
        t = np.exp(-wing_taper)
        neutral_point_deviation_due_to_unsweep = (
            -(
                (
                    (
                        (3.557726 ** (a**2.8443985))
                        * ((((s * a) + (t * 1.9149417)) + -1.4449639) * s)
                    )
                    + (a + -0.89228547)
                )
                * -0.16073418
            )
            * wing_MAC
        )
        aerodynamic_centers = [
            ac + np.array([neutral_point_deviation_due_to_unsweep, 0, 0])
            for ac in aerodynamic_centers
        ]

        def compute_section_flow(
            sect_id: int,
            mirror_across_XZ: bool = False,
            induced_velocity: list | None = None,
            alpha_zero_lift: float | np.ndarray | None = None,
        ):
            """
            Compute the flow that a given wing section sees, without the downwash of the wing on itself.

            Parameters
            ----------
            sect_id : int
                Wing section id. An int that can be from 0 to len(wing.xsecs) - 2.
            mirror_across_XZ : bool
                If true, computes the flow for the section that is mirrored across the XZ
                plane.
            induced_velocity : list | None
                The velocity that other wings induce on the section [m/s], as an [x, y, z] list
                in geometry axes.
            alpha_zero_lift : float | np.ndarray | None
                The zero-lift angle of attack of the airfoil [deg], if it is already known.

            Returns
            -------
            dict
                With the following keys.

                - "speed": the airspeed [m/s].
                - "alpha_lift": the lift of the airfoil, as the angle of attack with the same lift
                  in thin-airfoil theory [deg].
                - "compute_loads": the function that computes the forces and moments.
            """

            ##### Identify the wing cross sections adjacent to this wing section.
            xsec_a = wing.xsecs[sect_id]
            xsec_b = wing.xsecs[sect_id + 1]

            ##### When linearly interpolating, weight things by the relative chord.
            a_weight = xsec_a.chord / (xsec_a.chord + xsec_b.chord)
            b_weight = xsec_b.chord / (xsec_a.chord + xsec_b.chord)
            mean_chord = (xsec_a.chord + xsec_b.chord) / 2

            ##### Compute the local frame of this section.
            xg_local, yg_local, zg_local = wing._compute_frame_of_section(sect_id)
            xg_local = [xg_local[0], xg_local[1], xg_local[2]]  # convert it to a list
            yg_local = [yg_local[0], yg_local[1], yg_local[2]]  # convert it to a list
            zg_local = [zg_local[0], zg_local[1], zg_local[2]]  # convert it to a list
            if mirror_across_XZ:
                xg_local[1] *= -1
                yg_local[1] *= -1
                zg_local[
                    1
                ] *= (
                    -1
                )  # Note: if mirrored, this results in a left-handed coordinate system.

            ##### Compute the moment arm from the section AC
            sect_AC_raw = aerodynamic_centers[sect_id]
            if mirror_across_XZ:
                # Build a new object rather than mutating the (shared) array in `aerodynamic_centers` in-place,
                # so that repeated or reordered calls to this function remain correct.
                sect_AC_raw = [sect_AC_raw[0], -sect_AC_raw[1], sect_AC_raw[2]]

            sect_AC = [sect_AC_raw[i] - self.xyz_ref[i] for i in range(3)]

            ##### Compute the generalized angle of attack, which is the geometric alpha that the wing section "sees".
            vel_vector_g_from_freestream = (
                op_point.convert_axes(  # Points backwards (with relative wind)
                    x_from=-op_point.velocity,
                    y_from=0,
                    z_from=0,
                    from_axes="wind",
                    to_axes="geometry",
                )
            )
            vel_vector_g_from_rotation = np.cross(
                sect_AC,
                op_point.convert_axes(
                    op_point.p,
                    op_point.q,
                    op_point.r,
                    from_axes="body",
                    to_axes="geometry",
                ),
                manual=True,
            )
            vel_vector_g = [
                vel_vector_g_from_freestream[i] + vel_vector_g_from_rotation[i]
                for i in range(3)
            ]
            vel_mag_g = np.sqrt(sum(comp**2 for comp in vel_vector_g) + 1e-100)
            vel_dir_g = [vel_vector_g[i] / vel_mag_g for i in range(3)]
            vel_dot_x = np.dot(vel_dir_g, xg_local, manual=True)
            vel_dot_z = np.dot(vel_dir_g, zg_local, manual=True)

            # The velocities induced by other wings change the angle of attack. The forces keep their direction relative
            # to the freestream, since the induced drag is computed separately, from the flow in the Trefftz plane.
            alpha_vel_dir_g = vel_dir_g
            if induced_velocity is not None:
                alpha_vel_g = [vel_vector_g[i] + induced_velocity[i] for i in range(3)]
                alpha_vel_mag = np.sqrt(sum(comp**2 for comp in alpha_vel_g) + 1e-100)
                alpha_vel_dir_g = [comp / alpha_vel_mag for comp in alpha_vel_g]

            # The angle of attack is in the range (-90 to 90) if the flow comes from the front, and (90 to 270) otherwise.
            # This is the arcsine of the normal component, or 180 minus that, but with finite gradients at 90 degrees.
            def magnitude_normal_to(vector, axis):
                component = np.dot(vector, axis, manual=True)
                return (
                    sum((vector[i] - component * axis[i]) ** 2 for i in range(3))
                    + 1e-100
                ) ** 0.5

            alpha_generalized = np.arctan2d(
                np.dot(alpha_vel_dir_g, zg_local, manual=True),
                np.where(vel_dot_x > 0, 1, -1)
                * magnitude_normal_to(alpha_vel_dir_g, zg_local),
            )
            alpha_generalized = np.where(
                alpha_generalized < -90, alpha_generalized + 360, alpha_generalized
            )

            ##### Compute Reynolds numbers
            Re_a, Re_b = [
                # NeuralFoil takes the logarithm of this, which is 0 for a pointed wing tip.
                np.maximum(op_point.reynolds(xsec.chord), 1)
                for xsec in (xsec_a, xsec_b)
            ]

            ##### Mirror the control surface deflections, if needed
            symmetry_treated_control_surfaces: list[ControlSurface] = []

            for surf in xsec_a.control_surfaces:
                if mirror_across_XZ and not surf.symmetric:
                    surf = surf.copy()
                    surf.deflection = -surf.deflection
                symmetry_treated_control_surfaces.append(surf)

            ##### Estimate the zero-lift angle of attack of this section, by extrapolation from alpha = 0 with the
            # lift slope of thin-airfoil theory.
            if alpha_zero_lift is None:
                alpha_zero_lift = -np.degrees(
                    sum(
                        weight
                        * xsec.airfoil.get_aero_from_neuralfoil(
                            alpha=0,
                            Re=Re,
                            control_surfaces=symmetry_treated_control_surfaces,
                            model_size=self.model_size,
                        )["CL"]
                        for xsec, Re, weight in (
                            (xsec_a, Re_a, a_weight),
                            (xsec_b, Re_b, b_weight),
                        )
                    )
                    / (2 * np.pi)
                )

            ##### Compute sweep angle
            xsec_a_quarter_chord = xsec_quarter_chords[sect_id]
            xsec_b_quarter_chord = xsec_quarter_chords[sect_id + 1]
            quarter_chord_vector_g = xsec_b_quarter_chord - xsec_a_quarter_chord
            quarter_chord_dir_g = quarter_chord_vector_g / np.linalg.norm(
                quarter_chord_vector_g
            )
            quarter_chord_dir_g = [  # Convert to list
                quarter_chord_dir_g[i] for i in range(3)
            ]
            if mirror_across_XZ:
                quarter_chord_dir_g[1] *= -1

            # The lift of a swept wing depends on the flow normal to its quarter-chord line. In sideslip, it is larger
            # on the side with less effective sweep, by a factor cos(sweep - sideslip) / cos(sweep). If the flow comes
            # from behind, the other side is the one with less effective sweep. In between, at an angle of attack of 90
            # degrees, sweep has no such effect. So, it is proportional to the cosine of the angle of attack.
            sin_sideslip = -np.dot(vel_dir_g, yg_local, manual=True)
            cos_sideslip = magnitude_normal_to(vel_dir_g, yg_local)
            tan_geometric_sweep = np.dot(
                quarter_chord_dir_g, xg_local, manual=True
            ) / np.dot(quarter_chord_dir_g, yg_local, manual=True)
            sideslip_lift_factor = np.maximum(
                cos_sideslip
                + sin_sideslip * tan_geometric_sweep * vel_dot_x / cos_sideslip,
                0,
            )

            ##### Compute Mach numbers
            mach_normal = mach * magnitude_normal_to(vel_dir_g, quarter_chord_dir_g)

            def compute_loads(self_downwash):
                """
                Compute the forces and moments on the section.

                Parameters
                ----------
                self_downwash : float | np.ndarray
                    The angle by which the wake of this wing reduces the angle of attack [deg].

                Returns
                -------
                dict
                    With the following keys. All vectors are [x, y, z] lists in geometry axes (`_g`).

                    - "F_g": the force, without the induced drag [N].
                    - "M_g": its moment about `AeroBuildup.xyz_ref` [Nm].
                    - "xyz": the point where the force acts, relative to `AeroBuildup.xyz_ref` [m].
                    - "L": the lift, which is negative if it points down in the frame of the section [N].
                    - "L_direction_g": the direction of a positive lift [-].
                    - "circulation": the bound circulation [m^2/s].
                    - "alpha_zero_lift": the zero-lift angle of attack of the airfoil [deg].
                    - "D_wave": the wave drag [N].
                    - "analysis_confidence": the lowest confidence of NeuralFoil [-].
                """
                ##### Compute sectional lift at cross-sections using lookup functions. Merge them linearly to get section CL.
                kwargs = dict(
                    alpha=alpha_generalized - self_downwash,
                    mach=mach_normal if self.include_wave_drag else 0.0,
                    control_surfaces=symmetry_treated_control_surfaces,
                    model_size=self.model_size,
                )

                xsec_a_airfoil_aero = xsec_a.airfoil.get_aero_from_neuralfoil(
                    Re=Re_a, **kwargs
                )
                xsec_b_airfoil_aero = xsec_b.airfoil.get_aero_from_neuralfoil(
                    Re=Re_b, **kwargs
                )

                xsec_a_Cl = xsec_a_airfoil_aero["CL"]
                xsec_b_Cl = xsec_b_airfoil_aero["CL"]
                sect_CL = (
                    (xsec_a_Cl * a_weight + xsec_b_Cl * b_weight)
                    * CL_max_factor
                    * sideslip_lift_factor
                )

                ##### Compute sectional drag at cross-sections using lookup functions. Merge them linearly to get section CD.
                xsec_a_Cdp = xsec_a_airfoil_aero["CD"]
                xsec_b_Cdp = xsec_b_airfoil_aero["CD"]
                sect_CDp = xsec_a_Cdp * a_weight + xsec_b_Cdp * b_weight

                ##### Compute sectional moment at cross-sections using lookup functions. Merge them linearly to get section CM.
                xsec_a_Cm = xsec_a_airfoil_aero["CM"]
                xsec_b_Cm = xsec_b_airfoil_aero["CM"]
                sect_CM = xsec_a_Cm * a_weight + xsec_b_Cm * b_weight

                ##### Go to dimensional quantities using the area.
                area = areas[sect_id]
                span = sectional_spans[sect_id]
                q_local = 0.5 * op_point.atmosphere.density() * vel_mag_g**2
                sect_L = q_local * area * sect_CL
                sect_D = q_local * area * sect_CDp
                sect_M = q_local * area * sect_CM * mean_chord

                ##### Compute quantities that are only reported
                sect_D_wave = (
                    q_local
                    * area
                    * (
                        xsec_a_airfoil_aero["CD_wave"] * a_weight
                        + xsec_b_airfoil_aero["CD_wave"] * b_weight
                    )
                )
                sect_confidence = np.minimum(
                    xsec_a_airfoil_aero["analysis_confidence"],
                    xsec_b_airfoil_aero["analysis_confidence"],
                )

                ##### Compute the direction of the lift by projecting the section's normal vector into the plane orthogonal to the local freestream.
                L_direction_g_unnormalized = [
                    zg_local[i] - vel_dot_z * vel_dir_g[i] for i in range(3)
                ]
                L_direction_g_unnormalized = [  # Handles the 90 degree to 270 degree cases
                    np.where(
                        vel_dot_x > 0,
                        L_direction_g_unnormalized[i],
                        -1 * L_direction_g_unnormalized[i],
                    )
                    for i in range(3)
                ]
                L_direction_g_mag = np.sqrt(
                    sum(comp**2 for comp in L_direction_g_unnormalized)
                )
                L_direction_g = [
                    L_direction_g_unnormalized[i] / L_direction_g_mag for i in range(3)
                ]

                ##### Compute the direction of the drag by aligning the drag vector with the freestream vector.
                D_direction_g = vel_dir_g

                ##### Compute the force vector in geometry axes.
                sect_F_g = [
                    sect_L * L_direction_g[i] + sect_D * D_direction_g[i]
                    for i in range(3)
                ]

                ##### Compute the moment vector in geometry axes.
                M_g_lift = np.cross(sect_AC, sect_F_g, manual=True)
                M_direction_g = np.cross(L_direction_g, D_direction_g, manual=True)
                M_g_pitching_moment = [M_direction_g[i] * sect_M for i in range(3)]
                sect_M_g = [M_g_lift[i] + M_g_pitching_moment[i] for i in range(3)]

                sect_circulation = 0.5 * vel_mag_g * area / span * sect_CL

                return dict(
                    F_g=sect_F_g,
                    M_g=sect_M_g,
                    xyz=sect_AC,
                    L=sect_L,
                    L_direction_g=L_direction_g,
                    circulation=sect_circulation,
                    alpha_zero_lift=alpha_zero_lift,
                    D_wave=sect_D_wave,
                    analysis_confidence=sect_confidence,
                )

            return {
                "speed": vel_mag_g,
                # The sine makes this valid at any angle of attack.
                "alpha_lift": np.degrees(
                    np.sind(2 * (alpha_generalized - alpha_zero_lift)) / 2
                ),
                "compute_loads": compute_loads,
            }

        ##### Compute the flow at all sections. If the wing is symmetric, the right side of each comes before the left.
        flows = []
        for sect_id in range(len(wing.xsecs) - 1):
            if not wing._section_has_span(sect_id):
                continue

            for mirror_across_XZ in [False, True] if wing.symmetric else [False]:
                flows.append(
                    compute_section_flow(
                        sect_id=sect_id,
                        mirror_across_XZ=mirror_across_XZ,
                        **(
                            {}
                            if _section_kwargs is None
                            else _section_kwargs[len(flows)]
                        ),
                    )
                )

        ##### Compute the self-downwash, which makes the lift slope of a finite wing smaller than that of its airfoils, by
        # AR_3D_factor. Despite this being a tuned heuristic, it is surprisingly accurate! (<20% lift coefficient error
        # against wind tunnel experiment, even at as low as AR = 0.5.)
        # Most of this factor is a downwash, which increases alpha_{CL_max}. The rest is a slight decrease in CL_max.
        CL_max_factor = AR_3D_factor**0.2
        downwash_per_alpha_lift = 1 - AR_3D_factor / CL_max_factor

        if wing.symmetric:
            # The loads that are equal on both sides, and those that are opposite, shed different wakes.
            downwash_per_alpha_lift_opposite = (
                1 - get_AR_3D_factor(AR_opposite) / CL_max_factor
            )
            self_downwashes = []
            for right, left in zip(flows[::2], flows[1::2]):
                downwash_equal = (
                    downwash_per_alpha_lift
                    * (right["alpha_lift"] + left["alpha_lift"])
                    / 2
                )
                # The circulation is proportional to the normal component of the velocity. Sweep in sideslip does not change
                # that, but only the lift for a given circulation, so the sideslip factor is left out here.
                circulation_right, circulation_left = [
                    side["speed"] * (side["alpha_lift"] - downwash_equal)
                    for side in (right, left)
                ]
                downwash_opposite = (
                    downwash_per_alpha_lift_opposite
                    * (circulation_right - circulation_left)
                    / (right["speed"] + left["speed"])
                )
                self_downwashes.append(downwash_equal + downwash_opposite)
                self_downwashes.append(downwash_equal - downwash_opposite)
        else:
            self_downwashes = [
                downwash_per_alpha_lift * flow["alpha_lift"] for flow in flows
            ]

        sections = [
            flow["compute_loads"](self_downwash)
            for flow, self_downwash in zip(flows, self_downwashes)
        ]

        ##### Compute the induced drag of each section
        Q = op_point.dynamic_pressure() + 1e-100  # Avoids 0 / 0 at zero airspeed

        if wing.symmetric:
            # As for the self-downwash, there is no interaction between equal and opposite loads. The equal loads have a
            # vertical and a horizontal part. For halves that are straight, both follow from the load along the normal, and
            # any share of the two gives the same drag. In nonplanar wings, such as one with winglets, the vertical part
            # counts, except if the wing is almost vertical, as with twin fins. (Both have the same share at 67 degrees.)
            C, S = cos_squared_dihedral, 1 - cos_squared_dihedral
            vertical_share = C / (C**2 + 0.03 * S**2)
            horizontal_share = 0.03 * S / (C**2 + 0.03 * S**2)

            directions = [
                (sectional_cos_dihedral[i], sectional_sin_dihedral[i])
                for i in range(len(wing.xsecs) - 1)
                if wing._section_has_span(i)
            ]
            pairs = list(zip(sections[::2], sections[1::2], directions))
            loads_equal = [right["L"] + left["L"] for right, left, _ in pairs]
            vertical, horizontal = [
                sum(
                    load * direction[k]
                    for load, direction in zip(loads_equal, directions)
                )
                for k in range(2)
            ]
            opposite = sum(right["L"] - left["L"] for right, left, _ in pairs)
            angle_per_load = 1 / (Q * np.pi * oswalds_efficiency * span**2)

            sectional_D_induced = []
            for right, left, (cos, sin) in pairs:
                angle_equal = (
                    angle_per_load
                    / relative_AR_equal
                    * (
                        vertical_share * vertical * cos
                        + horizontal_share * horizontal * sin
                    )
                )
                angle_opposite = angle_per_load / relative_AR_opposite * opposite
                sectional_D_induced.append(right["L"] * (angle_equal + angle_opposite))
                sectional_D_induced.append(left["L"] * (angle_equal - angle_opposite))
        else:
            lifts_g = [
                [section["L"] * section["L_direction_g"][i] for i in range(3)]
                for section in sections
            ]
            lift_g = [sum(lift[i] for lift in lifts_g) for i in range(3)]
            sectional_D_induced = [
                np.dot(lift, lift_g, manual=True)
                / (Q * np.pi * oswalds_efficiency * span_effective**2)
                for lift in lifts_g
            ]

        ##### Add up all forces and moments
        F_g = [sum(section["F_g"][i] for section in sections) for i in range(3)]
        M_g = [sum(section["M_g"][i] for section in sections) for i in range(3)]

        if include_induced_drag:
            drag_direction_g = op_point.convert_axes(
                -1, 0, 0, from_axes="wind", to_axes="geometry"
            )
            for section, sect_D in zip(sections, sectional_D_induced):
                sect_M_g = np.cross(section["xyz"], drag_direction_g, manual=True)
                for i in range(3):
                    F_g[i] = F_g[i] + sect_D * drag_direction_g[i]
                    M_g[i] = M_g[i] + sect_D * sect_M_g[i]

        analysis_confidence = 1.0
        for section in sections:
            analysis_confidence = np.minimum(
                analysis_confidence, section["analysis_confidence"]
            )

        return self.AeroComponentResults(
            s_ref=self.airplane.s_ref,
            c_ref=self.airplane.c_ref,
            b_ref=self.airplane.b_ref,
            op_point=op_point,
            F_g=F_g,
            M_g=M_g,
            span_effective=span_effective,
            oswalds_efficiency=oswalds_efficiency,
            sectional_loads=[(section["F_g"], section["xyz"]) for section in sections],
            sectional_D_induced=sectional_D_induced,
            sectional_circulations=[section["circulation"] for section in sections],
            sectional_alphas_zero_lift=[
                section["alpha_zero_lift"] for section in sections
            ],
            D_wave=sum(section["D_wave"] for section in sections),
            analysis_confidence=analysis_confidence,
        )

    def fuselage_aerodynamics(
        self, fuselage: Fuselage, include_induced_drag: bool = True
    ) -> AeroComponentResults:
        """
        Estimate the aerodynamic forces, moments, and derivatives on a fuselage in isolation.

        Assumes:

        * The fuselage is a body of revolution aligned with the x_b axis.

        * The angle between the nose and the freestream is less than 90 degrees.

        Moments are computed about `AeroBuildup.xyz_ref`, the moment reference point of this
        analysis.

        The inviscid forces are from slender-body theory, corrected for the finite length of the
        fuselage (Munk) and for the flow separation on its tail (Hopkins, NACA RM A51C14, 1951).

        Uses methods from Jorgensen, Leland Howard. "Prediction of Static Aerodynamic
        Characteristics for Slender Bodies Alone and with Lifting Surfaces to Very High Angles of
        Attack". NASA TR R-474. 1977.

        Parameters
        ----------
        fuselage : Fuselage
            A Fuselage object that you wish to analyze.
        include_induced_drag : bool
            Whether to include induced drag in the computed forces.

        Returns
        -------
        AeroComponentResults
            The aerodynamic forces and moments on the fuselage.
        """
        ##### Alias a few things for convenience
        op_point = self.op_point
        length = fuselage.length()
        Re = op_point.reynolds(reference_length=length)
        mach = op_point.mach()
        fuse_options = self.get_options(fuselage)

        ##### Compute general fuselage properties
        q = op_point.dynamic_pressure()
        eta = jorgensen_eta(fuselage.fineness_ratio())

        span_effective = softmax_scalefree(
            [xsec.width for xsec in fuselage.xsecs]
            + [xsec.height for xsec in fuselage.xsecs],
        )

        ##### Initialize storage for total forces and moments, in geometry axes.
        F_g = [0.0, 0.0, 0.0]
        M_g = [0.0, 0.0, 0.0]

        ##### Compute the inviscid aerodynamics using slender body theory
        xsec_areas = [xsec.xsec_area() for xsec in fuselage.xsecs]

        sect_xyz_a = [xsec.xyz_c for xsec in fuselage.xsecs[:-1]]

        sect_xyz_b = [xsec.xyz_c for xsec in fuselage.xsecs[1:]]

        sect_xyz_midpoints = [
            [(xyz_a[i] + xyz_b[i]) / 2 for i in range(3)]
            for xyz_a, xyz_b in zip(sect_xyz_a, sect_xyz_b)
        ]

        sect_lengths = [
            (sum((xyz_a[i] - xyz_b[i]) ** 2 for i in range(3))) ** 0.5
            for xyz_a, xyz_b in zip(sect_xyz_a, sect_xyz_b)
        ]

        sect_directions = [
            [
                np.where(
                    sect_lengths[i] != 0,
                    (xyz_b[j] - xyz_a[j]) / (sect_lengths[i] + 1e-100),
                    1 if j == 0 else 0,  # Default to [1, 0, 0]
                )
                for j in range(3)
            ]
            for i, (xyz_a, xyz_b) in enumerate(zip(sect_xyz_a, sect_xyz_b))
        ]

        sect_areas = [
            (area_a + area_b + (area_a * area_b + 1e-100) ** 0.5) / 3
            for area_a, area_b in zip(xsec_areas[:-1], xsec_areas[1:])
        ]

        vel_direction_g = op_point.convert_axes(
            -1, 0, 0, from_axes="wind", to_axes="geometry"
        )

        sin_local_alpha_force_direction = [
            [
                np.dot(s, vel_direction_g, manual=True) * vel_direction_g[i] - s[i]
                for i in range(3)
            ]
            for s in sect_directions
        ]

        ### Find the part of the fuselage where the flow follows slender-body theory. Behind it, the flow separates from
        # the contracting tail, so that the tail does not make the down-force that this theory predicts. From: Hopkins, "A
        # Semiempirical Method for Calculating the Pitching Moment of Bodies of Revolution at Low Mach Numbers", NACA RM
        # A51C14, 1951, Eq. 4. The station of the steepest contraction is replaced here by the mean station of the
        # contraction, which is smooth. If the fuselage contracts only partly (an open base), the effect is in proportion.
        sect_starts = [sum(sect_lengths[:i]) for i in range(len(sect_lengths))]
        body_length = sum(sect_lengths)
        area_changes = [
            area_b - area_a for area_a, area_b in zip(xsec_areas[:-1], xsec_areas[1:])
        ]
        # The absolute values are smooth, so that an optimizer can pass through and end at a cylinder.
        absolute_area_changes = [
            (
                area_change**2
                + (0.01 * (area_a + area_b) / 2 * sect_length / body_length) ** 2
                + 1e-100
            )
            ** 0.5
            for area_change, area_a, area_b, sect_length in zip(
                area_changes, xsec_areas[:-1], xsec_areas[1:], sect_lengths
            )
        ]
        contractions = [
            (absolute - change) / 2
            for absolute, change in zip(absolute_area_changes, area_changes)
        ]
        expansions = [
            (absolute + change) / 2
            for absolute, change in zip(absolute_area_changes, area_changes)
        ]
        # This is written without a division by the contraction, which is zero for a cylinder.
        attached_length = body_length - (
            (1 - 0.378) * body_length * sum(contractions)
            - 0.527
            * sum(
                contraction * (start + sect_length / 2)
                for contraction, start, sect_length in zip(
                    contractions, sect_starts, sect_lengths
                )
            )
        ) / (xsec_areas[0] + sum(expansions) + 1e-100)
        attached_fractions = [  # The part of each section that is ahead of this station
            np.clip((attached_length - start) / (sect_length + 1e-100), 0, 1)
            for start, sect_length in zip(sect_starts, sect_lengths)
        ]

        def value_at_end_of_attached_flow(xsec_values):
            return xsec_values[0] + sum(
                fraction * (b - a)
                for fraction, a, b in zip(
                    attached_fractions, xsec_values[:-1], xsec_values[1:]
                )
            )

        ### Correction for the finite length of the fuselage
        rho_V_squared = op_point.atmosphere.density() * op_point.velocity**2
        potential_flow_factor = rho_V_squared * munk_apparent_mass_factor(
            # The fineness ratio of an ellipsoid of revolution with the same length and volume
            (np.pi / 6 * length**3 / (fuselage.volume() + 1e-100)) ** 0.5
        )

        sin_local_alpha_moment_direction = [
            np.cross(vel_direction_g, sect_direction, manual=True)
            for sect_direction in sect_directions
        ]

        def area_times_direction(sect_directions, i):  # At each cross-section
            neighbors = [sect_directions[0], *sect_directions, sect_directions[-1]]
            return [
                area * (before[i] + after[i]) / 2
                for area, before, after in zip(
                    xsec_areas, neighbors[:-1], neighbors[1:]
                )
            ]

        # Drela, Flight Vehicle Aerodynamics Eq. 6.77
        lift_force_at_nose = [
            potential_flow_factor
            * value_at_end_of_attached_flow(
                area_times_direction(sin_local_alpha_force_direction, i)
            )
            for i in range(3)
        ]

        # Drela, Flight Vehicle Aerodynamics Eq. 6.78
        moment_at_nose_due_to_open_tail = [
            -1
            * potential_flow_factor
            * attached_length
            * value_at_end_of_attached_flow(
                area_times_direction(sin_local_alpha_moment_direction, i)
            )
            for i in range(3)
        ]
        moment_at_nose_due_to_shape = [
            potential_flow_factor
            * sum(
                area * moment_direction[i] * sect_length * fraction
                for area, moment_direction, sect_length, fraction in zip(
                    sect_areas,
                    sin_local_alpha_moment_direction,
                    sect_lengths,
                    attached_fractions,
                )
            )
            for i in range(3)
        ]

        lift_moment_arm = [
            fuselage.xsecs[0].xyz_c[i] - self.xyz_ref[i] for i in range(3)
        ]
        moment_due_to_lift_force = np.cross(
            lift_moment_arm, lift_force_at_nose, manual=True
        )

        ### Total the invsicid forces and moments
        for i in range(3):
            F_g[i] += lift_force_at_nose[i]
            M_g[i] += (
                moment_at_nose_due_to_open_tail[i]
                + moment_at_nose_due_to_shape[i]
                + moment_due_to_lift_force[i]
            )

        ##### Now, need to add in viscous aerodynamics from profile drag sources
        ### Base Drag
        base_drag_coefficient = fuselage_base_drag_coefficient(mach=mach)
        drag_base = base_drag_coefficient * fuselage.area_base() * q

        ### Skin friction drag
        form_factor = fuselage_form_factor(
            fineness_ratio=fuselage.fineness_ratio(),
            ratio_of_corner_radius_to_body_width=0.5,
        )
        C_f_ideal = (
            # From the same study as the `fuselage_form_factor` function above. This is done on purpose
            # as the form factor in this particular paper is a fit that correlates best using this precise
            # definition of C_f_ideal.
            3.46 * np.log10(Re) - 5.6
        ) ** -2
        C_f = C_f_ideal * form_factor
        drag_skin = C_f * fuselage.area_wetted() * q

        ### Wave drag
        S_ref = 1  # Does not matter here, just for accounting.

        if self.include_wave_drag:
            sears_haack_drag_area = transonic.sears_haack_drag_from_volume(
                volume=fuselage.volume(), length=length
            )  # Units of area
            sears_haack_C_D_wave = sears_haack_drag_area / S_ref

            C_D_wave = transonic.approximate_CD_wave(
                mach=mach,
                mach_crit=critical_mach(
                    fineness_ratio_nose=fuse_options["nose_fineness_ratio"]
                ),
                CD_wave_at_fully_supersonic=fuse_options["E_wave_drag"]
                * sears_haack_C_D_wave,
            )
        else:
            C_D_wave = 0

        drag_wave = C_D_wave * q * S_ref

        ### Sum up the profile drag
        drag_profile = drag_base + drag_skin + drag_wave

        drag_profile_g = op_point.convert_axes(
            -drag_profile, 0, 0, from_axes="wind", to_axes="geometry"
        )

        drag_moment_arm = [
            (fuselage.xsecs[0].xyz_c[i] + fuselage.xsecs[-1].xyz_c[i]) / 2
            - self.xyz_ref[i]
            for i in range(3)
        ]

        moment_due_to_drag_profile = np.cross(
            drag_moment_arm, drag_profile_g, manual=True
        )

        for i in range(3):
            F_g[i] += drag_profile_g[i]
            M_g[i] += moment_due_to_drag_profile[i]

        ##### Now, we need to add in the viscous aerodynamics from crossflow sources
        sin_generalized_alphas = [
            sum(comp**2 for comp in s) ** 0.5 for s in sin_local_alpha_force_direction
        ]
        mean_aerodynamic_radii = [(area / np.pi + 1e-100) ** 0.5 for area in sect_areas]

        Re_n_sect = [
            s * op_point.reynolds(reference_length=2 * radius)
            for s, radius in zip(sin_generalized_alphas, mean_aerodynamic_radii)
        ]
        mach_n_sect = [s * mach for s in sin_generalized_alphas]

        C_d_n_sect = [
            np.where(
                Re_n_sect[i] != 0,
                aerolib.Cd_cylinder(
                    Re_D=Re_n_sect[i], mach=mach_n_sect[i]
                ),  # Replace with 1.20 from Jorgensen Table 1 if this isn't working well
                0,
            )
            for i in range(len(fuselage.xsecs) - 1)
        ]

        vel_dot_x = [
            np.dot(vel_direction_g, sect_directions[i], manual=True)
            for i in range(len(fuselage.xsecs) - 1)
        ]
        normal_directions_g_unnormalized = [
            [
                vel_direction_g[j] - vel_dot_x[i] * sect_directions[i][j]
                for j in range(3)
            ]
            for i in range(len(fuselage.xsecs) - 1)
        ]
        for i in range(len(fuselage.xsecs) - 1):
            normal_directions_g_unnormalized[i][2] += (
                1e-100  # Hack to avoid divide-by-zero in 0-AoA case
            )

        normal_directions_g_mag = [
            (sum(comp**2 for comp in n) + 1e-100) ** 0.5
            for n in normal_directions_g_unnormalized
        ]
        normal_directions_g = [
            [
                normal_directions_g_unnormalized[i][j] / normal_directions_g_mag[i]
                for j in range(3)
            ]
            for i in range(len(fuselage.xsecs) - 1)
        ]

        lift_viscous_crossflow = [
            [
                sect_lengths[i]
                * rho_V_squared
                * eta
                * C_d_n_sect[i]
                * normal_directions_g[i][j]
                * sum(c**2 for c in sin_local_alpha_force_direction[i])
                * mean_aerodynamic_radii[i]
                for j in range(3)
            ]
            for i in range(len(fuselage.xsecs) - 1)
        ]

        moment_viscous_crossflow = [
            np.cross(
                [sect_xyz_midpoints[i][j] - self.xyz_ref[j] for j in range(3)],
                lift_viscous_crossflow[i],
                manual=True,
            )
            for i in range(len(fuselage.xsecs) - 1)
        ]

        F_g_viscous_crossflow = [
            sum(lift_viscous_crossflow[i][j] for i in range(len(fuselage.xsecs) - 1))
            for j in range(3)
        ]

        M_g_viscous_crossflow = [
            sum(moment_viscous_crossflow[i][j] for i in range(len(fuselage.xsecs) - 1))
            for j in range(3)
        ]

        for i in range(3):
            F_g[i] += F_g_viscous_crossflow[i]
            M_g[i] += M_g_viscous_crossflow[i]

        ### Compute the induced drag, if relevant
        if include_induced_drag:
            _, sideforce, lift = op_point.convert_axes(
                F_g[0], F_g[1], F_g[2], from_axes="geometry", to_axes="wind"
            )

            D_induced = (lift**2 + sideforce**2) / (
                op_point.dynamic_pressure() * np.pi * span_effective**2
            )

            D_induced_g = op_point.convert_axes(
                -D_induced,
                0,
                0,
                from_axes="wind",
                to_axes="geometry",
            )

            for i in range(3):
                F_g[i] += D_induced_g[i]

        return self.AeroComponentResults(
            s_ref=self.airplane.s_ref,
            c_ref=self.airplane.c_ref,
            b_ref=self.airplane.b_ref,
            op_point=op_point,
            F_g=F_g,
            M_g=M_g,
            span_effective=span_effective,
            oswalds_efficiency=0.95,
            sectional_loads=[(F_g, drag_moment_arm)],
            D_wave=drag_wave,
        )


if __name__ == "__main__":
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.conventional import (
        airplane,
    )
    import matplotlib.pyplot as plt
    import aerosandbox.tools.pretty_plots as p

    aero = AeroBuildup(
        airplane=airplane,
        op_point=OperatingPoint(alpha=0, beta=1),
    ).run()

    fig, ax = plt.subplots(2, 2)
    alpha = np.linspace(-20, 20, 1000)
    aero = AeroBuildup(
        airplane=airplane,
        op_point=OperatingPoint(velocity=10, alpha=alpha, beta=0),
    ).run()

    plt.sca(ax[0, 0])
    plt.plot(alpha, aero["CL"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_L$")
    p.set_ticks(5, 1, 0.5, 0.1)

    plt.sca(ax[0, 1])
    plt.plot(alpha, aero["CD"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_D$")
    p.set_ticks(5, 1, 0.05, 0.01)
    plt.ylim(bottom=0)

    plt.sca(ax[1, 0])
    plt.plot(alpha, aero["Cm"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_m$")
    p.set_ticks(5, 1, 0.5, 0.1)

    plt.sca(ax[1, 1])
    plt.plot(alpha, aero["CL"] / aero["CD"])
    plt.xlabel(r"$\alpha$ [deg]")
    plt.ylabel(r"$C_L/C_D$")
    p.set_ticks(5, 1, 10, 2)

    p.show_plot("`asb.AeroBuildup` Aircraft Aerodynamics")

    Beta, Alpha = np.meshgrid(np.linspace(-90, 90, 200), np.linspace(-90, 90, 200))
    aero = AeroBuildup(
        airplane=airplane,
        op_point=OperatingPoint(
            velocity=10, alpha=Alpha.flatten(), beta=Beta.flatten()
        ),
    ).run()

    def show():
        p.set_ticks(15, 5, 15, 5)
        p.equal()
        p.show_plot(
            "`asb.AeroBuildup` Aircraft Aerodynamics",
            r"Sideslip angle $\beta$ [deg]",
            r"Angle of Attack $\alpha$ [deg]",
        )

    fig, ax = plt.subplots(figsize=(6, 5))
    p.contour(
        Beta,
        Alpha,
        aero["CL"].reshape(Alpha.shape),
        colorbar_label="Lift Coefficient $C_L$ [-]",
        linelabels_format=lambda x: f"{x:.2f}",
        linelabels_fontsize=7,
        cmap="RdBu",
        alpha=0.6,
    )
    plt.clim(*np.array([-1, 1]) * np.max(np.abs(aero["CL"])))
    show()

    fig, ax = plt.subplots(figsize=(6, 5))
    p.contour(
        Beta,
        Alpha,
        aero["CD"].reshape(Alpha.shape),
        colorbar_label="Drag Coefficient $C_D$ [-]",
        linelabels_format=lambda x: f"{x:.2f}",
        linelabels_fontsize=7,
        z_log_scale=True,
        cmap="YlOrRd",
        alpha=0.6,
    )
    show()

    fig, ax = plt.subplots(figsize=(6, 5))
    p.contour(
        Beta,
        Alpha,
        (aero["CL"] / aero["CD"]).reshape(Alpha.shape),
        levels=15,
        colorbar_label="$C_L / C_D$ [-]",
        linelabels_format=lambda x: f"{x:.0f}",
        linelabels_fontsize=7,
        cmap="RdBu",
        alpha=0.6,
    )
    plt.clim(*np.array([-1, 1]) * np.max(np.abs(aero["CL"] / aero["CD"])))
    show()
