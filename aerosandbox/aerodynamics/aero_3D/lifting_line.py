from aerosandbox._optional_packages import optional_package
from aerosandbox import AeroSandboxObject, ExplicitAnalysis
from aerosandbox.common import _float_results, _Results, _vector
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Scalar
from aerosandbox.geometry import Airplane
from aerosandbox.performance import OperatingPoint
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _get_airfoils_of_strips,
    _stack_control_surfaces,
)
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _compute_chordwise_leg_loads,
    _get_points_on_strip,
    _get_single_operating_point,
)
from aerosandbox.aerodynamics.aero_3D.spanwise_loads import _SpanwiseLoads
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _get_own_airfoil_method,
    _StabilityDerivatives,
)
from aerosandbox.aerodynamics.aero_3D.sweep_theory import (
    _compute_forward_directions,
    _get_positions_along_wings,
    _get_swept_section_aerodynamics,
)
from aerosandbox.aerodynamics.aero_3D.singularities.point_source import (
    calculate_induced_velocity_point_source,
)
import casadi as cas
import copy
import numpy as _onp
from aerosandbox.numpy import _dual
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
    if not isinstance(
        x, cas.MX
    ):  # Numbers, or numbers with derivatives (see `aerosandbox.numpy._dual`)
        return _dual.values(x)
    symbol = cas.MX.sym("x", *x.shape)
    return cas.Function("stop", [symbol], [cas.stop_diff(symbol, 1)])(x)


class LiftingLine(_SpanwiseLoads, _StabilityDerivatives, ExplicitAnalysis):
    """
    A lifting line analysis of wings, which gives their lift distribution and their induced and viscous drag, also in stall.

    Includes modifications for nonzero sweep and dihedral + multiple wings.

    Nonlinear, and includes viscous effects based on 2D data: each wing section has the lift, drag
    and moment of its airfoil at its own angle of attack, which includes the downwash of all wings. So
    it includes profile drag, wave drag, stall, control surfaces, and rotation rates. Fuselages have the
    same forces as in `AeroBuildup`. Propulsors are left out.

    In rotation, each section's force gets omega . C / |u| along its flow u (that of the freestream and the
    rotation), C being its pitching moment: a section in steady rotation gives the air no power through its moment
    (F . u = omega . C, by the Kirchhoff-Lamb theorem, Lamb's Hydrodynamics ch. VI; in thin-airfoil theory a drag of
    (q c / U) Cm). Without it, turns and loops would get power that no flow pays for. The profile drag includes this
    force, so in rotation it can be negative. At rates of q c / (2 V) above about 0.5, as near zero airspeed, the
    force grows without bound: such flows are outside the range of a strip model.

    It takes one operating point at a time: use `AeroBuildup` or `VortexLatticeMethod` for arrays.

    The maximum lift is thus about as accurate as that of NeuralFoil's 2D data, which is often too
    high, most of all for thick airfoils. Past stall, the results are rough estimates. To find the
    maximum lift, compare several angles of attack: one strip after the other stalls, so the lift has
    small jumps there, and an optimizer that maximizes it gets stuck. In an optimization, use
    `aerosandbox.library.aerodynamics.high_lift_wing()`.

    The sections of a swept wing follow simple sweep theory. At small angles of attack, the lift is usually
    a little higher than that of `VortexLatticeMethod`: by up to about 10% for aspect ratios of 6 or more,
    also with up to 60 degrees of sweep, strakes, or rounded tips. For unswept wings, it is up to 15% at an
    aspect ratio of 4 and up to 30% at 2. It is also 20% for biplanes with a gap of one chord. The lift of
    the vortices over a sharp, highly swept leading edge is not included.

    A wing may consist of several `Wing` objects that touch, such as a wing and its winglet. But if one of these
    has more than about 75 degrees of sweep, such as the short fin between the two halves of a box wing, draw them
    as one `Wing`. Otherwise, the drag is too high. For a wing with struts that begin ahead of its quarter chord,
    use a `spanwise_resolution` of 8 or more.

    If the lift of the sections does not converge, `run()` warns. It can't do so if the inputs are
    optimization variables, so run the analysis again with the numbers of the solution to check.

    Examples
    --------
    >>> analysis = asb.LiftingLine(
    >>>     airplane=my_airplane,
    >>>     op_point=asb.OperatingPoint(
    >>>         velocity=100, # m/s
    >>>         alpha_deg=5,
    >>>         beta_deg=4,
    >>>         p=0.01, # rad/sec
    >>>         q=0.02, # rad/sec
    >>>         r=0.03, # rad/sec
    >>>     )
    >>> )
    >>> outputs = analysis.run()
    """

    # The results of the run at the changes, at zero, can differ from those of `run()` in the last digit
    _results_at_changes = False

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: list[float] | None = None,
        model_size: Literal["xsmall", "small", "medium", "large", "xlarge"] = "small",
        run_symmetric_if_possible: bool = False,
        verbose: bool = False,
        spanwise_resolution: int = 4,
        spanwise_spacing_function: Callable[
            [float, float, int], np.ndarray
        ] = np.cosspace,
        vortex_core_radius: float = 1e-8,
        align_trailing_vortices_with_wind: bool = False,
        n_crit: Scalar = 9.0,
        xtr_upper: Scalar = 1.0,
        xtr_lower: Scalar = 1.0,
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
            The moment reference point, in geometry axes. Defaults to `airplane.xyz_ref`, which is
            the origin unless you set it.
        model_size : str
            The size of the NeuralFoil model to use for 2D airfoil aerodynamics. One of
            "xsmall", "small", "medium", "large", or "xlarge".
        run_symmetric_if_possible : bool
            If this flag is True and the problem formulation is XZ-symmetric, the solver will
            attempt to exploit the symmetry. This results in roughly half the number of governing
            equations.
        verbose : bool
            If True, prints progress messages during the analysis.
        spanwise_resolution : int
            The number of spanwise panels that each wing section is subdivided into. With the
            default of 4, the lift of most wings is within 1% of that on a fine mesh, and the induced
            drag within 3%. With 1 or 2, the induced drag of a swept wing can be far too low.
        spanwise_spacing_function : Callable[[float, float, int], np.ndarray]
            A function (e.g., `np.linspace` or `np.cosspace`) that determines how the spanwise
            panels are spaced within each wing section.
        vortex_core_radius : float
            The regularization radius of each vortex core [m].
        align_trailing_vortices_with_wind : bool
            If True, trailing vortex legs are aligned with the freestream direction; if False,
            they extend in the +x (geometry axes) direction.
        n_crit : Scalar
            The e^N criterion of transition of the boundary layer, for NeuralFoil. 9 is the default of XFoil and
            NeuralFoil. XFoil's manual suggests 12-14 for a sailplane, 9 for an average wind tunnel, and 4-8 for a
            dirty one. Lower values give earlier transition. This adds drag, except at low Reynolds numbers, where
            it can shorten laminar separation bubbles. Fitted to measured transition, smooth unswept wings above a
            Reynolds number of 1 million give about 7 to 8.5 on this scale; see `Airfoil.get_aero_from_neuralfoil()`.
        xtr_upper : Scalar
            Where transition is forced on the upper surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
        xtr_lower : Scalar
            Where transition is forced on the lower surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
            An airfoil with its own `get_aero_from_neuralfoil()` receives `n_crit`, `xtr_upper` and `xtr_lower`
            only where they differ from NeuralFoil's defaults, so that methods that set their own trip keep working.
        """
        super().__init__()

        ### Set defaults
        if xyz_ref is None:
            xyz_ref = airplane.xyz_ref

        ### Initialize
        self.airplane = airplane
        airplane._warn_if_references_changed()  # In AeroSandbox 5.0, they follow the geometry
        airplane._warn_of_upside_down_wings()  # Upright in AeroSandbox 5.0
        self.op_point = op_point
        self.xyz_ref = xyz_ref
        self.model_size = model_size
        self.verbose = verbose
        self.spanwise_resolution = spanwise_resolution
        self.spanwise_spacing_function = spanwise_spacing_function
        self.vortex_core_radius = vortex_core_radius
        self.align_trailing_vortices_with_wind = align_trailing_vortices_with_wind
        self.n_crit = n_crit
        self.xtr_upper = xtr_upper
        self.xtr_lower = xtr_lower

        ### Determine whether you should run the problem as symmetric
        self.run_symmetric = False
        if run_symmetric_if_possible:
            raise NotImplementedError(
                "LiftingLine with symmetry detection not yet implemented!"
            )
            # try:
            #     self.run_symmetric = (  # Satisfies assumptions
            #             self.op_point.beta_deg == 0 and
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
            return _vector(
                self.op_point.convert_axes(
                    *self.F_g, from_axes="geometry", to_axes="body"
                )
            )

        @property
        def F_w(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of forces in wind axes [N].
            """
            return _vector(
                self.op_point.convert_axes(
                    *self.F_g, from_axes="geometry", to_axes="wind"
                )
            )

        @property
        def M_b(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of moments about body axes [Nm].
            """
            return _vector(
                self.op_point.convert_axes(
                    *self.M_g, from_axes="geometry", to_axes="body"
                )
            )

        @property
        def M_w(self) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
            """
            An (x, y, z) tuple of moments about wind axes [Nm].
            """
            return _vector(
                self.op_point.convert_axes(
                    *self.M_g, from_axes="geometry", to_axes="wind"
                )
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
            - 'wing_aero_components' and 'fuselage_aero_components', lists with the forces and
              moments of each wing and fuselage. (Before AeroSandbox 4.6, 'wing_aero' had those of
              all wings together.)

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
        output["wing_aero_components"] = [
            self.AeroComponentResults(
                s_ref=self.airplane.s_ref,
                c_ref=self.airplane.c_ref,
                b_ref=self.airplane.b_ref,
                op_point=self.op_point,
                F_g=np.sum(self.forces_geometry[panels, :], axis=0),
                M_g=np.sum(self.moments_geometry[panels, :], axis=0),
            )
            for panels in (
                np.flatnonzero(self._wing_indices == i)
                for i in range(len(self.airplane.wings))
            )
        ]
        output["fuselage_aero_components"] = fuselage_aero_components

        # ##### Add the drag breakdown
        # output["D_profile"] = sum([
        #     comp.D for comp in aero_components
        # ])
        # output["D_induced"] = D_induced

        return _float_results(
            _Results(  # Before AeroSandbox 4.6, 'wing_aero' had all wings together
                output,
                renamed={"wing_aero": "wing_aero_components"},
                old_values={"wing_aero": wing_aero},
            )
        )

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
        self._start_lattice()

        for i, wing in enumerate(
            self.airplane.wings
        ):  # subdivide the wing in more spanwise sections
            if self.spanwise_resolution > 1:
                wing = wing.subdivide_sections(
                    ratio=self.spanwise_resolution,
                    spacing_function=self.spanwise_spacing_function,
                )

            points, faces = wing.mesh_thin_surface(
                method="quad",
                chordwise_resolution=1,
                add_camber=False,
            )
            self._add_strips(i, wing)

            front_left_vertices.append(points[faces[:, 0], :])
            back_left_vertices.append(points[faces[:, 1], :])
            back_right_vertices.append(points[faces[:, 2], :])
            front_right_vertices.append(points[faces[:, 3], :])
            wing_indices.append(np.full(len(faces), i))

            wing_airfoils = []
            wing_control_surfaces = []
            strip_airfoils = iter(
                _get_airfoils_of_strips(
                    self.airplane.wings[i],
                    self.spanwise_resolution,
                    self.spanwise_spacing_function,
                )
            )

            for j, (xsec_a, xsec_b) in enumerate(
                zip(wing.xsecs[:-1], wing.xsecs[1:])
            ):  # Do the right side
                if not wing._section_has_span(j):
                    continue  # As in `Wing.mesh_thin_surface()`

                wing_airfoils.append(next(strip_airfoils))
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
                        surf.deflection_deg *= -1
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
        edges = [  # Left and right
            (front_left_vertices, back_left_vertices),
            (front_right_vertices, back_right_vertices),
        ]
        left_vortex_vertices, right_vortex_vertices = [
            _get_points_on_strip(0.25, front, back, self._wake_direction)
            for front, back in edges
        ]
        left_wake_vertices, right_wake_vertices = [
            _get_points_on_strip(1, front, back, self._wake_direction)
            for front, back in edges
        ]
        vortex_centers = self._get_control_points(
            left_vortex_vertices, right_vortex_vertices
        )
        vortex_bound_leg = right_vortex_vertices - left_vortex_vertices
        chord_vectors = self._get_control_points(
            back_left_vertices - front_left_vertices,
            back_right_vertices - front_right_vertices,
        )
        chords = np.linalg.norm(chord_vectors, axis=1)
        positions_along_wings = _get_positions_along_wings(
            strips=self._strips,
            strip_centers=self._strip_centers,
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

        ### Save things to the instance for later access
        self._wing_indices = wing_indices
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
        steady_freestream_direction = (
            self.op_point.compute_freestream_direction_geometry_axes()
        )  # Direction the wind is GOING TO, in geometry axes coordinates
        steady_freestream_velocity = (
            steady_freestream_direction
            * self.op_point._get_airspeed(self.airplane.wings)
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
        V_aft = V_aft + 1e-30  # Not 0 in still air, where the angle has no gradient
        V_perpendicular = (V_normal**2 + V_aft**2) ** 0.5

        machs = V_perpendicular / self.op_point.atmosphere.speed_of_sound()
        Res = np.maximum(  # NeuralFoil takes the logarithm
            V_perpendicular * chords / self.op_point.atmosphere.kinematic_viscosity(), 1
        )

        airfoil_stack = _AirfoilStack(airfoils)
        stacked_control_surfaces = _stack_control_surfaces(control_surfaces)

        def get_section_aerodynamics(alphas, of=None):
            inputs = dict(
                cos_sweeps=cos_sweeps,
                Re=Res,
                mach=machs,
                n_crit=self.n_crit,
                xtr_upper=self.xtr_upper,
                xtr_lower=self.xtr_lower,
            )
            control_surfaces = stacked_control_surfaces
            if (
                of is _dual.values
            ):  # The values of the inputs, without their derivatives
                inputs = of(inputs)
                control_surfaces = [copy.copy(s) for s in control_surfaces]
                for surface in control_surfaces:
                    surface.deflection_deg = of(surface.deflection_deg)
                    surface.hinge_point = of(surface.hinge_point)
            return _get_swept_section_aerodynamics(
                airfoil_stack,
                alphas=alphas,
                control_surfaces=control_surfaces,
                model_size=self.model_size,
                **inputs,
            )

        def get_lift_slopes(alphas, CLs):
            """
            The slopes of the airfoils' lift coefficients by their angles of attack [1/deg], for Newton's method:
            exact in runs that carry derivatives (variables, or numbers with derivatives). Only their values count,
            not their derivatives.
            """
            if not isinstance(CLs, _onp.ndarray):  # The run carries derivatives
                try:
                    if np.is_symbolic(CLs):  # Each CL depends on its own alpha
                        a = cas.MX.sym("alphas", cas.MX(alphas).shape)
                        CL = get_section_aerodynamics(a)["CL"]
                        slopes = cas.jtimes(CL, a, cas.DM.ones(a.shape))
                        return cas.graph_substitute(slopes, [a], [cas.MX(alphas)])
                    a = _dual.make(
                        _dual.values(alphas), _onp.ones((1, *np.shape(CLs)))
                    )
                    CL = get_section_aerodynamics(a, of=_dual.values)["CL"]
                    return _dual.tangent_of(CL, 1)[0]
                except Exception as error:
                    if _get_own_airfoil_method(error) is None:
                        raise
                # An airfoil's own method that needs numbers is a black box
            # On plain numbers, the slopes only shape the steps of Newton's method: its solution is set by the
            # tolerance of the residuals. So a difference does, as in AeroSandbox 4.5.0, since exact slopes make each
            # run 2.4 times as long. The derivatives of a solution come from runs that carry them, with exact slopes.
            return (get_section_aerodynamics(alphas + 1e-5)["CL"] - CLs) / 1e-5

        ##### Setup Geometry
        ### Calculate AIC matrix
        if self.verbose:
            print("Calculating the collocation influence matrix...")

        u_centers_unit, v_centers_unit, w_centers_unit = (
            self._compute_lifting_line_influences(
                left_vortex_vertices=left_vortex_vertices,
                right_vortex_vertices=right_vortex_vertices,
                vortex_centers=vortex_centers,
                chord_vectors=chord_vectors,
                positions=positions_along_wings,
                wing_indices=wing_indices,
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
            CLas = get_lift_slopes(alphas, CLs)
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
        is_symbolic = np.is_symbolic(AIC @ vortex_strengths + V_normal)
        # Symbolic, or numbers with derivatives (see `aerosandbox.numpy._dual`)
        has_derivatives = not isinstance(
            AIC @ vortex_strengths + V_normal, _onp.ndarray
        )
        n_steps = 12 if is_symbolic else 80
        if has_derivatives and self._initial_vortex_strengths is not None:
            # A run with derivatives that starts from a solution starts from that at the values of its inputs, as for
            # the stability derivatives. Then, only the steps for the derivatives below are needed.
            n_steps = 0
        for step in range(n_steps):
            residuals, CLas, alpha_influences = get_residuals(vortex_strengths)
            largest_residual = (
                1 if is_symbolic else np.max(np.abs(_dual.values(residuals)))
            )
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

        if has_derivatives:
            # Don't differentiate through these steps, which would be slow, but take the derivatives from
            # the equations that they solve. For this, add Newton steps whose value is zero, but not
            # their derivatives, with the exact Jacobian: each step makes one more order of derivatives
            # right. Numbers with derivatives need the first; variables three, for the Hessians of
            # stability derivatives.
            vortex_strengths = _stop_derivatives(vortex_strengths)
            _, CLas, alpha_influences = get_residuals(vortex_strengths)
            jacobian = _stop_derivatives(get_jacobian(CLas, alpha_influences))
            for _ in range(3 if is_symbolic else 1):
                residuals, _, _ = get_residuals(vortex_strengths)
                vortex_strengths = vortex_strengths - np.linalg.solve(
                    jacobian, residuals - _stop_derivatives(residuals)
                )
        self.vortex_strengths = vortex_strengths

        ##### Evaluate the aerodynamics with induced effects
        self.alphas_deg, _ = get_alphas(vortex_strengths)
        section_aero = get_section_aerodynamics(self.alphas_deg)
        CDs = section_aero["CD"]
        CMs = section_aero["CM"]

        if not np.is_symbolic(vortex_strengths):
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

        velocity_magnitudes = (np.sum(velocities**2, axis=1) + 1e-100) ** 0.5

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
            left_trailing_edge_vertices=left_wake_vertices,
            right_trailing_edge_vertices=right_wake_vertices,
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
            print("Calculating profile forces and moments...")
        # Like the lift and moment coefficients, those of drag are based on the speed of the freestream.
        # (With the local speed, the drag would grow without limit next to a strong trailing vortex.)
        forces_profile_geometry = (
            0.5
            * self.op_point.atmosphere.density()
            * tall(np.sum(freestream_velocities**2, axis=1))
            * velocities
            / tall(velocity_magnitudes)
            * tall(CDs)
            * tall(areas)
        )
        # In rotation, the air does no work on a section's moment C (see the class's docstring), so its force has
        # omega . C / |u| along its flow u, that of the freestream and the rotation (none in still air).
        rotation_g = (-self.op_point.p, self.op_point.q, -self.op_point.r)
        couple_powers = sum(
            w * moments_pitching_geometry[:, i] for i, w in enumerate(rotation_g)
        )
        forces_profile_geometry = (
            forces_profile_geometry
            + freestream_velocities
            * tall(couple_powers / (np.sum(freestream_velocities**2, axis=1) + 1e-30))
        )

        moments_profile_geometry = np.cross(
            np.add(vortex_centers, -wide(np.array(self.xyz_ref))),
            forces_profile_geometry,
        )
        force_profile_geometry = np.sum(forces_profile_geometry, axis=0)
        moment_profile_geometry = np.sum(moments_profile_geometry, axis=0)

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
            trailing_vortex_direction=self._wake_direction,
            gamma=wide(vortex_strengths),
            vortex_core_radius=self.vortex_core_radius,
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
        centers, area_changes = [], []
        for fuselage in self.airplane.fuselages:
            xyz_c = np.stack([xsec.xyz_c for xsec in fuselage.xsecs], axis=0)
            radii = np.array([xsec.width / 2 for xsec in fuselage.xsecs])
            centers.append((xyz_c[1:, :] + xyz_c[:-1, :]) / 2)
            area_changes.append(np.diff(np.pi * radii**2))

        centers = np.concatenate(centers, axis=0)
        freestream_x_component = (
            self.op_point.compute_freestream_velocity_geometry_axes()[0]
        )  # TODO add in rotation corrections, add in doublets for alpha
        sigmas = freestream_x_component * np.concatenate(area_changes)

        u_induced_fuse, v_induced_fuse, w_induced_fuse = (
            calculate_induced_velocity_point_source(
                x_field=tall(points[:, 0]),
                y_field=tall(points[:, 1]),
                z_field=tall(points[:, 2]),
                x_source=wide(centers[:, 0]),
                y_source=wide(centers[:, 1]),
                z_source=wide(centers[:, 2]),
                sigma=wide(sigmas),
                viscous_radius=0.01,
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
            alpha_deg=5,
            beta_deg=0,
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
                alpha_deg=5,
                beta_deg=0,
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
