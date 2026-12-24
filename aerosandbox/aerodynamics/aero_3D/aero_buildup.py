import copy

from aerosandbox import ExplicitAnalysis
from aerosandbox.common import AeroSandboxObject, _float_results
from aerosandbox.geometry import Airplane, ControlSurface, Wing, Fuselage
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
from aerosandbox.geometry.airfoil.airfoil import _as_vectors
from aerosandbox.library.aerodynamics import transonic
import aerosandbox.library.aerodynamics as aerolib
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.softmax_scalefree import (
    softmax_scalefree,
)
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_strips import (
    WingStrips,
)
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _stack_control_surfaces,
)
from dataclasses import dataclass, field
from typing import Literal


def _take_control_surfaces(control_surfaces: list[ControlSurface], indices):
    """Select from control surfaces whose deflections and hinge points are arrays, with one value for each analysis."""
    return [
        ControlSurface(
            deflection=surf.deflection[indices],
            hinge_point=surf.hinge_point[indices],
            trailing_edge=surf.trailing_edge,
        )
        for surf in control_surfaces
    ]


def _analyze_airfoils(
    airfoils: _AirfoilStack,
    indices: np.ndarray,
    alpha: np.ndarray,
    Re: np.ndarray,
    mach: np.ndarray,
    control_surfaces: list[ControlSurface],
    model_size: str,
) -> dict[str, np.ndarray]:
    """
    Analyze many airfoils with NeuralFoil, each at its own operating point. `indices` selects them from the stack.

    NeuralFoil needs about 10 kB for each analysis, most of it for outputs that are not used here. So for NumPy arrays,
    this takes blocks of analyses that fit into the cache of a processor. CasADi gets one block, for a small graph.
    """
    n = len(indices)
    is_symbolic = np.is_casadi_type(
        [
            alpha,
            Re,
            mach,
            airfoils._normalize_to_kulfan_airfoil(),
            airfoils._normalize_to_kulfan_airfoil()["airfoil"].kulfan_parameters,
            [surf.__dict__ for surf in control_surfaces],
        ]
    )
    block_size = n if is_symbolic else 2000

    results = []
    for start in range(0, n, block_size):
        block = slice(start, start + block_size)
        aero = airfoils.take(indices[block]).get_aero_from_neuralfoil(
            alpha=alpha[block],
            Re=Re[block],
            mach=mach[block],
            control_surfaces=_take_control_surfaces(control_surfaces, block),
            model_size=model_size,
        )
        keys = ("CL", "CD", "CM", "CD_wave", "analysis_confidence")
        results.append({key: aero[key] for key in keys})

    return {key: np.concatenate([r[key] for r in results]) for key in results[0]}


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

    # The geometry of the wings, if it is already known. Only set for the copies that compute the stability derivatives.
    _wing_strips: WingStrips | None = None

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
        model_size: Literal["xsmall", "small", "medium", "large", "xlarge"] = "xsmall",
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
        model_size : str
            The size of the NeuralFoil model to use for 2D airfoil aerodynamics: "xsmall", "small",
            "medium", "large", or "xlarge". Larger models are slower and closer to XFoil. This
            matters most at Reynolds numbers below about 200,000, where "medium" or larger is the
            better choice: at 50,000, the RMS difference from XFoil is 0.05 in the lift coefficient
            of an airfoil with "xsmall", 0.02 with "small" and 0.014 with "medium". In an
            optimization, "small" takes about 1.5 times as long as "xsmall", and "medium" 3 to 4
            times. Static margins with larger models follow XFoil's nonlinear lift of thin tails
            there, so they can be farther from those of AVL.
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
        # The force of each strip [N], and its point of application relative to `xyz_ref` [m], in geometry axes. A wing
        # has two strips per section, inner and outer, each on the right side and then on the left side if it is symmetric.
        sectional_circulations: list = field(default_factory=list)
        # For wings, the bound circulation of each strip [m^2/s], in the same order
        sectional_alphas_zero_lift: list = field(default_factory=list)
        # For wings, the zero-lift angle of attack of the airfoil of each strip [deg], in the same order
        D_wave: float | np.ndarray = 0.0  # The wave drag [N], which `D` includes
        analysis_confidence: float | np.ndarray = 1.0
        # For wings, the lowest confidence of NeuralFoil in any of the airfoil analyses [-]
        sectional_D_induced: list = field(default_factory=list)
        # For wings, the induced drag of each strip [N], in the order of `sectional_loads`. This includes the drag due to
        # the wakes of the other wings of the airplane.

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
        wing_aero_components = self._wings_aerodynamics(
            self.airplane.wings, strips=self._wing_strips
        )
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

        ### Find the induced drag of each strip, and its point of application
        sectional_D_induced = []

        # The wings, including the drag that they cause on each other
        for component in wing_aero_components:
            for sect_D, (_, sect_xyz) in zip(
                component.sectional_D_induced, component.sectional_loads
            ):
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
        analysis = self.copy()
        analysis._wing_strips = self._get_wing_strips(self.airplane.wings)
        run_base = analysis.run()

        # Note for the loops below: here, "derivative numerator" and "... denominator" refer to the quantity being
        # differentiated and the variable of differentiation, respectively. In other words, in the expression df/dx,
        # the "numerator" is f, and the "denominator" is x. I realize that this would make a mathematician cry (as a
        # partial derivative is not a fraction), but the reality is that there seems to be no commonly-accepted name
        # for these terms. (Curiously, this contrasts with integration, where there is an "integrand" and a "variable
        # of integration".)

        # Each run below analyzes the operating points once for each of its variables, all together. Those of the first run
        # keep the flow symmetric, so that one side of the airplane is enough.
        variables_of_runs = [("alpha", "q"), ("beta", "p", "r")]
        if type(self).run is not AeroBuildup.run or (
            not np.is_casadi_type(run_base["CL"]) and np.length(run_base["CL"]) > 1000
        ):
            # The `run()` of a subclass may not expect more operating points than the user gave. And for many points with
            # numbers, one run for all variables is not faster, but needs more memory.
            variables_of_runs = [(d,) for d in do_analysis]

        runs_incremented = {}
        for variables in variables_of_runs:
            variables = [d for d in variables if do_analysis[d]]
            if len(variables) == 0:
                continue
            results = analysis._run_with_increments(
                {d: finite_difference_amounts[d] for d in variables},
                base=run_base["CL"],
            )
            runs_incremented.update(zip(variables, results))

        for d in do_analysis.keys():
            if d not in runs_incremented:
                continue  # This speeds up the routine if you only need some of the derivatives
            run_incremented = runs_incremented[d]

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

    def _run_with_increments(
        self,
        increments: dict[str, Vectorizable],
        base: Vectorizable,
    ) -> list[dict[str, Vectorizable]]:
        """
        Compute the force and moment coefficients after changes of the operating point, in one run.

        Parameters
        ----------
        increments : dict[str, Vectorizable]
            For each attribute of the operating point to change, the amount to add.
        base : Vectorizable
            Any result without increments. The results here have the same shape.

        Returns
        -------
        list[dict[str, Vectorizable]]
            For each increment, the coefficients at all operating points.
        """

        n_points = np.length(base)
        is_scalar = not np.is_casadi_type(base) and np.ndim(base) == 0

        def repeat(values):
            if np.length(values) == 1:
                return values
            return np.concatenate([values] * len(increments))

        # `copy()` is shallow, so nothing here may change an attribute in-place.
        analysis = self.copy()
        analysis.xyz_ref = [repeat(self.xyz_ref[i]) for i in range(3)]
        analysis.op_point = self.op_point.copy()
        analysis.op_point.atmosphere = self.op_point.atmosphere.copy()
        for name in self.op_point.atmosphere._vectorized_attributes:
            setattr(
                analysis.op_point.atmosphere,
                name,
                repeat(getattr(self.op_point.atmosphere, name)),
            )
        for name in ("velocity", "alpha", "beta", "p", "q", "r"):
            value = getattr(self.op_point, name)
            if name in increments:
                value = np.concatenate(
                    [
                        (value + (increments[name] if d == name else 0))
                        * np.ones(n_points)
                        for d in increments
                    ]
                )
            else:
                value = repeat(value)
            setattr(analysis.op_point, name, value)

        if self._wing_strips is not None:
            analysis._wing_strips = copy.copy(self._wing_strips)
            analysis._wing_strips.control_surfaces = [
                [
                    ControlSurface(
                        deflection=repeat(surf.deflection),
                        hinge_point=repeat(surf.hinge_point),
                        trailing_edge=surf.trailing_edge,
                    )
                    for surf in surfs
                ]
                for surfs in self._wing_strips.control_surfaces
            ]

        aero = analysis.run()
        return [
            {
                key: (aero[key] * np.ones(n_points * len(increments)))[
                    i if is_scalar else slice(i * n_points, (i + 1) * n_points)
                ]
                for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn")
            }
            for i in range(len(increments))
        ]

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
        component = self._wings_aerodynamics([wing])[0]
        if include_induced_drag:
            drag_direction_g = self.op_point.convert_axes(
                -1, 0, 0, from_axes="wind", to_axes="geometry"
            )
            for sect_D, (_, sect_xyz) in zip(
                component.sectional_D_induced, component.sectional_loads
            ):
                sect_M_g = np.cross(sect_xyz, drag_direction_g, manual=True)
                for i in range(3):
                    component.F_g[i] = component.F_g[i] + sect_D * drag_direction_g[i]
                    component.M_g[i] = component.M_g[i] + sect_D * sect_M_g[i]
        return component

    def _get_wing_strips(self, wings: list[Wing]) -> WingStrips | None:
        """Compute the geometry that `_wings_aerodynamics()` needs."""
        if len(wings) == 0:
            return None
        return WingStrips(
            wings,
            end_plate_factors=[
                None if wing.symmetric else self._end_plate_factor_of_fuselages(wing)
                for wing in wings
            ],
        )

    def _wings_aerodynamics(
        self, wings: list[Wing], strips: WingStrips | None = None
    ) -> list[AeroComponentResults]:
        """
        Estimate the aerodynamic forces and moments on wings that influence each other, without the induced drag, which is
        given for each strip instead.

        This works on cases: one for each strip of the wings and each operating point, with all operating points of the
        first strip first. All of these are analyzed together, in one array, which keeps CasADi graphs small.
        """
        if len(wings) == 0:
            return []

        op_point = self.op_point
        if strips is None:
            strips = self._get_wing_strips(wings)
        density = op_point.atmosphere.density()
        velocity_g = op_point.convert_axes(  # Points backwards (with relative wind)
            x_from=-op_point.velocity,
            y_from=0,
            z_from=0,
            from_axes="wind",
            to_axes="geometry",
        )
        rotation_g = op_point.convert_axes(
            op_point.p, op_point.q, op_point.r, from_axes="body", to_axes="geometry"
        )
        dynamic_pressure = op_point.dynamic_pressure() + 1e-100  # Avoids 0 / 0

        ##### Set up the cases
        deflections = [
            value
            for surfs in strips.control_surfaces
            for surf in surfs
            for value in (surf.deflection, surf.hinge_point)
        ]
        n_deflections = max((np.length(x) for x in deflections), default=1)
        xyz_ref = [self.xyz_ref[i] for i in range(3)]
        inputs = [density, op_point.mach(), *velocity_g, *rotation_g, *xyz_ref]
        _as_vectors(*inputs, *deflections)  # Checks that these are not grids
        n_points = max(n_deflections, *(np.length(x) for x in inputs))
        is_scalar = not any(
            np.is_casadi_type(x) or np.ndim(x) > 0 for x in [*inputs, *deflections]
        )
        strip_of_case = np.repeat(np.arange(strips.n_strips), n_points)
        point_of_case = np.tile(np.arange(n_points), strips.n_strips)

        def of_strips(values):
            """Go from one value for each strip to one for each case."""
            if isinstance(values, list):
                return [of_strips(x) for x in values]
            return values[strip_of_case]

        def of_points(values):
            """Go from one value for each operating point to one for each case."""
            if isinstance(values, (list, tuple)):
                return [of_points(x) for x in values]
            if np.length(values) == 1:
                return values
            return values[point_of_case]

        def table(values):
            """Go from one value for each case to a matrix with the operating points as rows, and the strips as columns."""
            return np.reshape(
                values * np.ones(len(strip_of_case)),
                (n_points, strips.n_strips),
                order="F",
            )

        def influence(matrix, values):
            """Multiply the values of all strips at each operating point with a matrix."""
            return np.reshape(table(values) @ matrix.T, -1, order="F")

        ##### Find the airfoil analyses that are needed. In symmetric flow, both sides of the airplane are the same.
        is_symmetric_point = np.ones(n_points, dtype=bool) & strips.is_symmetric
        for x in (op_point.beta, op_point.p, op_point.r):
            is_symmetric_point = is_symmetric_point & (
                False if np.is_casadi_type(x) else np.equal(x, 0)
            )
        is_symmetric_case = is_symmetric_point[point_of_case]
        mirrored_cases = strips.mirror[strip_of_case] * n_points + point_of_case
        is_one_sided = mirrored_cases == np.arange(len(mirrored_cases))
        analyze = (strips.side[strip_of_case] == 1) | ~is_symmetric_case
        # A fin has no lift then, so the first pass below can skip it.
        analyze_in_first_pass = analyze & ~(is_one_sided & is_symmetric_case)

        control_surfaces = _stack_control_surfaces(strips.control_surfaces, n_points)

        ##### Compute the zero-lift angle of attack, by extrapolation from alpha = 0 with the lift slope of thin-airfoil
        # theory. This is done once for each group of strips with the same airfoil and flaps.
        Re = op_point.reynolds(1)
        # One point is enough if the Reynolds number and the deflections are the same at all points.
        n_zero_lift = n_points if np.length(Re) > 1 or n_deflections > 1 else 1
        CL_at_zero = np.zeros(n_zero_lift)  # For strips without camber
        n_groups = len(strips.zero_lift_strips)
        if n_groups > 0:
            group = np.repeat(np.arange(n_groups), n_zero_lift)
            if np.length(Re) > 1:
                Re = Re[np.tile(np.arange(n_zero_lift), n_groups)]
            airfoil_aero = _analyze_airfoils(
                strips.airfoils,
                indices=strips.zero_lift_strips[group],
                alpha=np.zeros(len(group)),
                # An index array turns a CasADi array of length 1 into a row, so this turns it back.
                Re=np.maximum(Re * np.reshape(strips.zero_lift_chord[group], -1), 1),
                mach=np.zeros(len(group)),
                control_surfaces=_stack_control_surfaces(
                    [strips.control_surfaces[i] for i in strips.zero_lift_strips],
                    n_zero_lift,
                ),
                model_size=self.model_size,
            )
            CL_at_zero = np.concatenate([airfoil_aero["CL"], CL_at_zero])
        alpha_zero_lift = -np.degrees(CL_at_zero / (2 * np.pi))[
            strips.zero_lift_group[strip_of_case] * n_zero_lift
            + point_of_case % n_zero_lift
        ]

        ##### Compute the velocity that each strip sees, without the influence of the wings.
        xg, yg, zg = [of_strips(x) for x in (strips.xg, strips.yg, strips.zg)]
        xyz = [
            of_strips(ac) - of_points(ref)
            for ac, ref in zip(strips.aerodynamic_center, xyz_ref)
        ]
        velocity_from_rotation_g = np.cross(xyz, of_points(rotation_g), manual=True)
        vel_vector_g = [
            a + b for a, b in zip(of_points(velocity_g), velocity_from_rotation_g)
        ]
        speed = np.sqrt(sum(comp**2 for comp in vel_vector_g) + 1e-100)
        vel_dir_g = [comp / speed for comp in vel_vector_g]
        vel_dot_x = np.dot(vel_dir_g, xg, manual=True)
        vel_dot_z = np.dot(vel_dir_g, zg, manual=True)

        def magnitude_normal_to(vector, axis):
            component = np.dot(vector, axis, manual=True)
            return (
                sum((vector[i] - component * axis[i]) ** 2 for i in range(3)) + 1e-100
            ) ** 0.5

        # The lift of a swept wing depends on the flow normal to its quarter-chord line. In sideslip, it is larger on the
        # side with less effective sweep, by a factor cos(sweep - sideslip) / cos(sweep). If the flow comes from behind,
        # the other side is the one with less effective sweep. In between, at an angle of attack of 90 degrees, sweep has
        # no such effect. So, it is proportional to the cosine of the angle of attack.
        sin_sideslip = -np.dot(vel_dir_g, yg, manual=True)
        cos_sideslip = magnitude_normal_to(vel_dir_g, yg)
        sideslip_lift_factor = np.maximum(
            cos_sideslip
            + sin_sideslip * of_strips(strips.tan_sweep) * vel_dot_x / cos_sideslip,
            0,
        )

        mach = of_points(op_point.mach())
        mach_normal = (
            mach
            * magnitude_normal_to(vel_dir_g, of_strips(strips.quarter_chord_direction))
            * np.ones(len(strip_of_case))
        )
        # NeuralFoil takes the logarithm of this, which is 0 at zero airspeed.
        Re = np.maximum(of_points(op_point.reynolds(1)) * of_strips(strips.chord), 1)

        ##### Find the self-downwash, which makes the lift slope of a finite wing smaller than that of its airfoils, by
        # AR_3D_factor. Despite this being a tuned heuristic, it is surprisingly accurate! (<20% lift coefficient error
        # against wind tunnel experiment, even at as low as AR = 0.5.)
        # Most of this factor is a downwash, which increases alpha_{CL_max}. The rest is a slight decrease in CL_max.
        # The loads that are equal on both sides of a symmetric wing, and those that are opposite, shed different wakes.
        AR_3D_factor, AR_3D_factor_opposite = [
            aerolib.CL_over_Cl(
                aspect_ratio=of_strips(aspect_ratio),
                mach=mach,
                sweep=of_strips(strips.sweep),
                Cl_is_compressible=True,
            )
            for aspect_ratio in (strips.AR_equal, strips.AR_opposite)
        ]
        CL_max_factor = AR_3D_factor**0.2
        downwash_per_alpha_lift = 1 - AR_3D_factor / CL_max_factor
        downwash_per_alpha_lift_opposite = 1 - AR_3D_factor_opposite / CL_max_factor

        def analyze_airfoils(velocity_from_wings_g: list, analyze: np.ndarray) -> dict:
            """
            Analyze the airfoil of each strip at its angle of attack.

            Parameters
            ----------
            velocity_from_wings_g : list
                The velocity that other wings induce on the strips [m/s], as an [x, y, z] list. It changes the angle of
                attack. The forces keep their direction relative to the freestream, since the induced drag is computed
                separately, from the flow in the Trefftz plane.
            analyze : np.ndarray
                For each case, whether to analyze it. The others get the results of the other side of the airplane, or
                zeros if that is not analyzed either.
            """
            alpha_vel_g = [a + b for a, b in zip(vel_vector_g, velocity_from_wings_g)]
            alpha_vel_mag = np.sqrt(sum(comp**2 for comp in alpha_vel_g) + 1e-100)
            alpha_vel_dir_g = [comp / alpha_vel_mag for comp in alpha_vel_g]

            # The angle of attack is in the range (-90 to 90) if the flow comes from the front, and (90 to 270) otherwise.
            # This is the arcsine of the normal component, or 180 minus that, but with finite gradients at 90 degrees.
            alpha = np.arctan2d(
                np.dot(alpha_vel_dir_g, zg, manual=True),
                np.where(vel_dot_x > 0, 1, -1)
                * magnitude_normal_to(alpha_vel_dir_g, zg),
            )
            alpha = np.where(alpha < -90, alpha + 360, alpha)

            # The lift of the airfoil, as the angle of attack with the same lift in thin-airfoil theory. The sine makes
            # this valid at any angle of attack.
            alpha_lift = np.degrees(np.sind(2 * (alpha - alpha_zero_lift)) / 2)

            downwash_equal = (
                downwash_per_alpha_lift * (alpha_lift + alpha_lift[mirrored_cases]) / 2
            )
            # The circulation is proportional to the normal component of the velocity. Sweep in sideslip does not change
            # that, but only the lift for a given circulation, so the sideslip factor is left out here.
            circulation = speed * (alpha_lift - downwash_equal)
            downwash_opposite = (
                downwash_per_alpha_lift_opposite
                * (circulation - circulation[mirrored_cases])
                / (speed + speed[mirrored_cases])
            )
            alpha = alpha - downwash_equal - downwash_opposite

            cases = np.flatnonzero(analyze)
            analysis_of_case = np.full(len(analyze), len(cases))  # The zero added below
            analysis_of_case[cases] = np.arange(len(cases))
            analysis_of_case = np.where(
                analyze, analysis_of_case, analysis_of_case[mirrored_cases]
            )
            airfoil_aero = _analyze_airfoils(
                strips.airfoils,
                indices=strip_of_case[cases],
                alpha=alpha[cases],
                Re=Re[cases],
                mach=mach_normal[cases] * self.include_wave_drag,
                control_surfaces=_take_control_surfaces(control_surfaces, cases),
                model_size=self.model_size,
            )
            airfoil_aero = {
                key: np.concatenate([values, np.zeros(1)])[analysis_of_case]
                for key, values in airfoil_aero.items()
            }
            airfoil_aero["CL"] = (
                airfoil_aero["CL"] * CL_max_factor * sideslip_lift_factor
            )
            return airfoil_aero

        def get_circulation(airfoil_aero):
            return (
                0.5 * speed * of_strips(strips.area / strips.span) * airfoil_aero["CL"]
            )

        ##### Analyze the airfoils. If there are several wings, first find the velocities that they induce on each other
        # (e.g., the downwash on the tail), which follow from the lift without these velocities.
        velocity_from_wings_g = [0.0, 0.0, 0.0]
        if len(wings) > 1 and np.any(analyze_in_first_pass):
            circulation = get_circulation(
                analyze_airfoils(velocity_from_wings_g, analyze_in_first_pass)
            )
            velocity_from_wings_g = [
                influence(matrix, circulation) for matrix in strips.velocity_influence
            ]
        airfoil_aero = analyze_airfoils(velocity_from_wings_g, analyze)

        ##### Go to dimensional quantities using the area.
        qS = 0.5 * of_points(density) * speed**2 * of_strips(strips.area)
        L = qS * airfoil_aero["CL"]
        D = qS * airfoil_aero["CD"]
        M = qS * airfoil_aero["CM"] * of_strips(strips.chord)
        circulation = get_circulation(airfoil_aero)

        ##### Compute the direction of the lift by projecting the section's normal vector into the plane orthogonal to the
        # local freestream. If the flow comes from behind, this is reversed.
        L_direction_g = [zg[i] - vel_dot_z * vel_dir_g[i] for i in range(3)]
        L_direction_g_scale = np.where(vel_dot_x > 0, 1, -1) / np.sqrt(
            sum(comp**2 for comp in L_direction_g)
        )
        L_direction_g = [comp * L_direction_g_scale for comp in L_direction_g]

        ##### Compute the force and moment vectors in geometry axes. The drag is aligned with the freestream.
        F_g = [L * L_direction_g[i] + D * vel_dir_g[i] for i in range(3)]
        M_direction_g = np.cross(L_direction_g, vel_dir_g, manual=True)
        M_g = [
            a + M * b for a, b in zip(np.cross(xyz, F_g, manual=True), M_direction_g)
        ]

        ##### Compute the induced drag of each strip
        q_infinity = of_points(dynamic_pressure)
        D_induced = L * influence(strips.self_drag, L) / q_infinity
        if not all(wing.symmetric for wing in wings):
            for direction in L_direction_g:
                D_induced = (
                    D_induced
                    + L
                    * direction
                    * influence(strips.self_drag_one_sided, L * direction)
                    / q_infinity
                )
        if len(wings) > 1:
            D_induced = D_induced + of_points(density) * circulation * influence(
                strips.drag_influence, circulation
            )

        ##### Split everything by wing
        F_g, M_g, xyz = [[table(x) for x in vector] for vector in (F_g, M_g, xyz)]
        circulation, D_induced, alpha_zero_lift, D_wave, confidence = [
            table(x)
            for x in (
                circulation,
                D_induced,
                alpha_zero_lift,
                qS * airfoil_aero["CD_wave"],
                airfoil_aero["analysis_confidence"],
            )
        ]

        def finish(values):
            """Give numbers for one operating point, unless it was given as an array."""
            return values[0] if is_scalar and not np.is_casadi_type(values) else values

        def by_strip(values, columns):
            return [finish(values[:, i]) for i in range(columns.start, columns.stop)]

        def total(values, columns):
            return finish(np.sum(values[:, columns], axis=1))

        components = []
        for columns, span_effective, oswalds_efficiency in zip(
            strips.slices, strips.spans_effective, strips.oswalds_efficiencies
        ):
            analysis_confidence = 1.0
            for x in by_strip(confidence, columns):
                analysis_confidence = np.minimum(analysis_confidence, x)
            components.append(
                self.AeroComponentResults(
                    s_ref=self.airplane.s_ref,
                    c_ref=self.airplane.c_ref,
                    b_ref=self.airplane.b_ref,
                    op_point=op_point,
                    F_g=[total(x, columns) for x in F_g],
                    M_g=[total(x, columns) for x in M_g],
                    span_effective=span_effective,
                    oswalds_efficiency=oswalds_efficiency,
                    sectional_loads=[
                        (list(force), list(position))
                        for force, position in zip(
                            zip(*[by_strip(x, columns) for x in F_g]),
                            zip(*[by_strip(x, columns) for x in xyz]),
                        )
                    ],
                    sectional_D_induced=by_strip(D_induced, columns),
                    sectional_circulations=by_strip(circulation, columns),
                    sectional_alphas_zero_lift=by_strip(alpha_zero_lift, columns),
                    D_wave=total(D_wave, columns),
                    analysis_confidence=analysis_confidence,
                )
            )
        return components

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
