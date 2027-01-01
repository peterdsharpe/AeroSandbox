import contextlib
from aerosandbox._optional_packages import optional_package
from aerosandbox import ImplicitAnalysis, Opti
from aerosandbox._renamed import OldMember
from aerosandbox.common import (
    _Default,
    _is_captured,
    _runs_on_batches,
    _solve_at_reference,
    _find_in,
    _get_numbers,
    _map_arrays,
    _map_tensors,
)
from aerosandbox.optimization.opti import _get_opti
from aerosandbox.geometry import Airplane
from aerosandbox.geometry.airfoil.airfoil import ModelSize
from aerosandbox.performance import OperatingPoint
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _check_section_model,
    _refuse_held_tensors,
    _get_airfoils_of_strips,
    _stack_control_surfaces,
)
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _DrawBackend,
    _compute_chordwise_leg_loads,
    _get_points_on_strip,
)
from aerosandbox.aerodynamics.aero_3D.spanwise_loads import (
    _get_numbers_of_field,
    _SpanwiseLoads,
)
from aerosandbox.aerodynamics.aero_3D.lifting_line import LiftingLine
from aerosandbox.aerodynamics.aero_3D._results import get_loads
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _get_own_airfoil_method,
    _prepares_airplane,
    _StabilityDerivatives,
)
from aerosandbox.aerodynamics.aero_3D.sweep_theory import (
    _compute_forward_directions,
    _get_swept_section_aerodynamics,
)
import copy

import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import jacobian_of
from aerosandbox.numpy.calculus import _find_root_near
from aerosandbox.numpy._unsolved import NoValueYet
from aerosandbox.numpy.typing import Scalar
import warnings
from typing import Any, Callable, TYPE_CHECKING
import aerosandbox.geometry.mesh_utilities as mesh_utils

if TYPE_CHECKING:
    from aerosandbox.geometry import Airfoil, ControlSurface


### Define some helper functions that take a vector and make it a Nx1 or 1xN, respectively.
# Useful for broadcasting with matrices later.
def _as_column(array):
    """
    Reshape an array into a tall (Nx1) column vector.
    """
    return np.reshape(array, (-1, 1))


def _as_row(array):
    """
    Reshape an array into a wide (1xN) row vector.
    """
    return np.reshape(array, (1, -1))


class NonlinearLiftingLine(_SpanwiseLoads, _StabilityDerivatives, ImplicitAnalysis):
    """
    A lifting line analysis like `LiftingLine`, but solved by an optimizer, which is slower, and without fuselages.

    Includes modifications for nonzero sweep and dihedral + multiple wings.

    Nonlinear, and includes viscous effects based on 2D data: profile drag, wave drag, and stall, also
    with control surfaces and rotation rates. Fuselages and propulsors are left out.
    In rotation, each section's force gets omega . C / |u| along its flow, as in `LiftingLine`, so that the air does
    no work on its pitching moment C. 'D_profile' includes this force, so in rotation it can be negative. At rates
    of q c / (2 V) above about 0.5, as near zero airspeed, the force grows without bound, outside the range of a strip
    model.

    It takes a batch of operating points of any shape, and then each result has the shape of the batch. It solves one
    point after the other: `LiftingLine` solves a batch at once, which is much faster.

    The sections of a swept wing follow simple sweep theory. At small angles of attack, the lift is usually
    a little higher than that of `VortexLatticeMethod`: by up to about 10% for aspect ratios of 6 or more,
    also with up to 60 degrees of sweep or strakes, and more for low aspect ratios (see `LiftingLine`, which
    also has a hint for joints with strongly swept surfaces). The lift of the vortices over a sharp, highly
    swept leading edge is not included. At rounded wing tips that curve back, such as with a straight trailing
    edge, the solver may find no solution. Use `LiftingLine` there.

    Examples
    --------
    >>> analysis = asb.NonlinearLiftingLine(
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

    # A member of version 4 that is private since 5.0: the old name works until version 6, with a `DeprecationWarning`
    calculate_fuselage_influences = OldMember("_calculate_fuselage_influences")

    # What `run()` and `calculate_streamlines()` keep for later queries, such as `draw()`: not part of the model
    _results = (
        "CD", "CDs", "CL", "CL_over_CD", "CLs", "CMs", "CY", "Cl", "Cm", "Cn", "_halves", "_joints", "_strip_centers",
        "_strips", "_turned_over", "airfoils", "alphas_deg", "areas", "back_left_vertices", "back_right_vertices",
        "chord_vectors", "chords", "control_surfaces", "forces_geometry", "freestream_velocities",
        "front_left_vertices", "front_right_vertices", "left_vortex_vertices", "local_forward_direction",
        "moments_geometry", "n_panels", "normal_directions", "right_vortex_vertices", "sol", "solve",
        "steady_freestream_direction", "steady_freestream_velocity", "streamlines", "vortex_bound_leg",
        "vortex_centers", "vortex_strengths",
    )  # fmt: skip

    # The moment reference point, if given; see `__init__()`
    xyz_ref = _Default(lambda self: self.airplane.xyz_ref)
    # Of NeuralFoil; also for analyses that were saved before it was an argument
    model_size: ModelSize = "medium"

    @ImplicitAnalysis.initialize
    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: list[float] | None = None,
        *,
        run_symmetric_if_possible: bool = False,
        verbose: bool = False,
        spanwise_resolution: int = 8,
        spanwise_spacing_function: Callable[
            [float, float, int], np.ndarray
        ] = np.cosspace,
        vortex_core_radius: float = 1e-8,
        align_trailing_vortices_with_wind: bool = False,
        n_crit: Scalar = 9.0,
        xtr_upper: Scalar = 1.0,
        xtr_lower: Scalar = 1.0,
        added_velocity: Callable[[np.ndarray], np.ndarray] | None = None,
        section_model: Callable[..., dict] | None = None,
        model_size: ModelSize = "medium",
        opti: Opti | None = None,
    ):
        """
        Initialize and conduct a NonlinearLiftingLine analysis.

        Parameters
        ----------
        airplane : Airplane
            An Airplane object that you want to analyze.
        op_point : OperatingPoint
            The OperatingPoint that you want to analyze the Airplane at.
        xyz_ref : list[float] | None
            The moment reference point, in geometry axes. Defaults to `airplane.xyz_ref`, which is
            the origin unless you set it.
        run_symmetric_if_possible : bool
            If this flag is True and the problem formulation is XZ-symmetric, the solver will
            attempt to exploit the symmetry. This results in roughly half the number of governing
            equations.
        verbose : bool
            If True, prints progress messages during the analysis.
        spanwise_resolution : int
            The number of spanwise panels that each wing section is subdivided into. With 4,
            the lift of most wings is within 1% of that on a fine mesh, and the induced
            drag within 3%. With 1 or 2, the induced drag of a swept wing can be far too low.
        spanwise_spacing_function : Callable[[float, float, int], np.ndarray]
            A function (e.g., `np.linspace` or `np.cosspace`) that determines how the spanwise
            panels are spaced within each wing section.
        vortex_core_radius : float
            The regularization radius of each vortex core [m]. Keep it very small: the core of a trailing
            vortex widens downstream (to sqrt(2 * x * r) at a distance x behind the bound vortex), so even 1% of
            the chord gives wrong results, and induced velocities far downstream, as in a Trefftz plane, come out
            smeared: for a wing of 4 m half-span, the drag from velocities 1,000 half-spans behind it is 0.8% low
            with the default radius, and 8% low with 1e-6 m.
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
        added_velocity : Callable[[np.ndarray], np.ndarray] | None
            The velocity of the air relative to the airplane in addition to the freestream and the rotation, such as
            in the slipstream of a propeller, in a gust, or in the wake of another airplane: a function of points, as
            in `LiftingLine`. If it contains variables of an `Opti`, the equations go into that problem, as with `opti`.
        section_model : Callable[..., dict] | None
            Your own aerodynamics of the sections, in place of NeuralFoil's: a function
            `section_model(airfoil, *, alpha_deg, Re, mach, **inputs)`, as in `AeroBuildup`. It can hold variables of
            an `Opti`, but no tensors of PyTorch or JAX: hold NumPy arrays instead, or give the tensors in the airplane
            or the operating point. By default, the sections' airfoils give their aerodynamics by
            `get_aero_from_neuralfoil()`.
            Experimental: may change in any 5.x release.
        model_size : str
            The size of the NeuralFoil model to use for 2D airfoil aerodynamics. One of
            "xsmall", "small", "medium", "large", or "xlarge".
        opti
            An asb.Opti environment.

            If provided, adds the governing equations to that instance. Does not solve the
            equations (you need to call `sol = opti.solve()` to do that).

            If not provided, creates and solves the governing equations in a new instance.
        """
        super().__init__()

        ### Initialize

        self.airplane = airplane
        self.op_point = op_point
        self.xyz_ref = xyz_ref
        self.verbose = verbose
        self.spanwise_resolution = spanwise_resolution
        self.spanwise_spacing_function = spanwise_spacing_function
        self.added_velocity = added_velocity
        _check_section_model(section_model)
        self.section_model = section_model
        self.vortex_core_radius = vortex_core_radius
        self.align_trailing_vortices_with_wind = align_trailing_vortices_with_wind
        self.model_size = model_size
        self.n_crit = n_crit
        self.xtr_upper = xtr_upper
        self.xtr_lower = xtr_lower

        ### Determine whether you should run the problem as symmetric
        self.run_symmetric = False
        if run_symmetric_if_possible:
            raise NotImplementedError("LL with symmetry detection not yet implemented!")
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

    @_runs_on_batches(one_at_a_time=True)
    @_prepares_airplane
    def run(self, solve: bool = True) -> dict[str, Any]:
        """
        Compute the aerodynamic forces.

        Parameters
        ----------
        solve : bool
            If True (default), the governing equations are solved here, or added to the
            optimization environment that the analysis belongs to, if any. If False, the governing-equation residuals are
            returned, and are expected to be constrained to zero in an outer optimization
            problem.

        Returns
        -------
        dict[str, Any]
            A dictionary with keys:

            - 'residuals': a list of residuals for each horseshoe element
            - 'F_g' : an [x, y, z] list of forces in geometry axes [N]
            - 'F_b' : an [x, y, z] list of forces in body axes [N]
            - 'F_w' : an [x, y, z] list of forces in wind axes [N]
            - 'M_g' : an [x, y, z] list of moments about geometry axes [Nm]
            - 'M_b' : an [x, y, z] list of moments about body axes [Nm]
            - 'M_w' : an [x, y, z] list of moments about wind axes [Nm]
            - 'L' : the lift force [N]. Definitionally, this is in wind axes.
            - 'Y' : the side force [N]. This is in wind axes.
            - 'D' : the drag force [N]. Definitionally, this is in wind axes.
            - 'D_induced' and 'D_profile' : its two parts [N]. In rotation, 'D_profile' includes the drag on the
              sections' moments, and can be negative.
            - 'l_b', the rolling moment, in body axes [Nm]. Positive is roll-right.
            - 'm_b', the pitching moment, in body axes [Nm]. Positive is pitch-up.
            - 'n_b', the yawing moment, in body axes [Nm]. Positive is nose-right.
            - 'CL', the lift coefficient [-]. Definitionally, this is in wind axes.
            - 'CY', the sideforce coefficient [-]. This is in wind axes.
            - 'CD', the drag coefficient [-]. Definitionally, this is in wind axes.
            - 'CD_induced' the induced drag coefficient
            - 'CD_profile' the profile drag coefficient. ('CDp' is the derivative of 'CD' by the
              roll rate, in the results of `run_with_stability_derivatives()`.)
            - 'Cl', the rolling coefficient [-], in body axes
            - 'Cm', the pitching coefficient [-], in body axes
            - 'Cn', the yawing coefficient [-], in body axes

            Nondimensional values are nondimensionalized using reference values in the
            NonlinearLiftingLine.airplane object.

            For a batch of operating points, each result has the shape of the batch. The analysis
            runs once for each of them.
        """
        # The vortex strengths of a solution, with derivatives, see `_run_on_numbers_with_derivatives()`
        given_vortex_strengths = getattr(self, "_given_vortex_strengths", None)
        # The arrays of `added_velocity` are within the function: they show in its values, after the mesh.
        by_numbers = solve and given_vortex_strengths is None and not self.opti_provided
        if by_numbers and self.added_velocity is None:
            results = self._run_by_numbers()
            if results is not None:
                return results

        # If False, the outer optimization problem is expected to constrain the residuals to zero
        self.solve = solve and not self.opti_provided and given_vortex_strengths is None
        if self.solve:
            self.opti = Opti()  # Without the equations of earlier runs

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
        normal_directions = cross / _as_column(cross_norm)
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
        positions_along_wings, lifting_lines = self._get_positions_along_lifting_lines(
            chord_vectors=chord_vectors,
            vortex_centers=vortex_centers,
            vortex_bound_leg=vortex_bound_leg,
        )
        local_forward_direction, cos_sweeps = _compute_forward_directions(
            normal_directions=normal_directions,
            chord_vectors=chord_vectors,
            vortex_bound_leg=vortex_bound_leg,
            positions=positions_along_wings,
            wing_indices=lifting_lines,
        )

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
                np.add(vortex_centers, -_as_row(np.array(self.xyz_ref)))
            )
        )

        freestream_velocities = np.add(
            _as_row(steady_freestream_velocity), rotation_freestream_velocities
        )
        # Nx3, represents the freestream velocity at each panel collocation point (c)
        added_changes_along_half_chord = None
        if self.added_velocity is not None:
            added_velocities = self.added_velocity(vortex_centers)
            freestream_velocities = freestream_velocities + added_velocities
            added_changes_along_half_chord = (
                self.added_velocity(vortex_centers + chord_vectors / 2)
                - added_velocities
            )

        ### Save things to the instance for later access
        self.steady_freestream_velocity = steady_freestream_velocity
        self.steady_freestream_direction = steady_freestream_direction
        self.freestream_velocities = freestream_velocities
        if by_numbers and self.added_velocity is not None:
            results = self._run_by_numbers()
            if results is not None:
                return results
            opti = _find_in(freestream_velocities, _get_opti)
            if (
                opti is not None
            ):  # Variables of the user's problem in the field: its equations go there
                self.opti, self.opti_provided, self.solve = opti, True, False
        # Rotation rates curve the flow along the chord. By thin-airfoil theory, the lift is that of
        # the angle of attack at 3/4 of the chord. The same holds for `added_velocity`.
        velocity_changes_along_half_chord = (
            self.op_point.compute_rotation_velocity_geometry_axes(chord_vectors / 2)
        )
        if added_changes_along_half_chord is not None:
            velocity_changes_along_half_chord = (
                velocity_changes_along_half_chord + added_changes_along_half_chord
            )
        airfoil_stack = _AirfoilStack(airfoils, self.section_model, self._get_section_inputs())

        def get_sections(velocities):
            """Of the velocities at the control points: the angles of attack along the chord [degrees], the speeds in the
            plane perpendicular to the lifting line [m/s], and the aerodynamics of the sections."""
            V_normal = np.sum(
                (velocities + velocity_changes_along_half_chord) * normal_directions, axis=1
            )
            V_aft = np.sum(velocities * -local_forward_direction, axis=1)
            V_perpendicular = (V_normal**2 + V_aft**2) ** 0.5

            alphas = np.arctan2d(V_normal * cos_sweeps, V_aft)  # Along the chord
            machs = V_perpendicular / self.op_point.atmosphere.speed_of_sound()
            Res = V_perpendicular * chords / self.op_point.atmosphere.kinematic_viscosity()
            aero = _get_swept_section_aerodynamics(
                airfoil_stack,
                alphas=alphas,
                cos_sweeps=cos_sweeps,
                Re=Res,
                mach=machs,
                control_surfaces=_stack_control_surfaces(control_surfaces),
                model_size=self.model_size,
                n_crit=self.n_crit,
                xtr_upper=self.xtr_upper,
                xtr_lower=self.xtr_lower,
            )
            return alphas, V_perpendicular, aero

        if by_numbers and self.section_model is not None and _find_in(self, np.library_of) is None:
            # The arrays that the model holds, such as unknowns of an `Opti`, show only in its results: here at the
            # sections' angles in the freestream. Its equations then go into that problem.
            opti = _find_in(_refuse_held_tensors(self, get_sections(freestream_velocities)[2]), _get_opti)
            if opti is not None:
                self.opti, self.opti_provided, self.solve = opti, True, False

        ##### Calculate Vortex Strengths
        if self.verbose:
            print("Calculating vortex center strengths...")

        self.n_panels = areas.shape[0]

        # Set up implicit solve (explicit is not possible for general nonlinear problem)
        vortex_strengths = given_vortex_strengths
        if vortex_strengths is None:
            # For `OptiSol.explain()`, they are states only with their equations: with `solve=False`, the user's
            # constraints on the residuals are those, and `states=` names them
            with self.opti._adding_states() if solve else contextlib.nullcontext():
                vortex_strengths = self.opti.variable(init_guess=self._get_initial_guess(), name="vortex_strengths")
        # scale =self.op_point.velocity) )
        self.vortex_strengths = vortex_strengths

        # Find velocities
        influences = self._compute_lifting_line_influences(
            left_vortex_vertices=left_vortex_vertices,
            right_vortex_vertices=right_vortex_vertices,
            vortex_centers=vortex_centers,
            chord_vectors=chord_vectors,
            positions=positions_along_wings,
            wing_indices=wing_indices,
            lifting_lines=lifting_lines,
        )  # Velocity [m/s] at each control point (rows) per unit strength of each vortex (columns)

        def get_control_point_velocities(vortex_strengths):
            return freestream_velocities + np.concatenate(
                [influence @ _as_column(vortex_strengths) for influence in influences],
                axis=1,
            )

        velocities = get_control_point_velocities(vortex_strengths)

        ### Find the flow at each section, in the plane perpendicular to the lifting line
        try:
            alphas, V_perpendicular, aero = get_sections(velocities)
        except NoValueYet as error:
            method = _get_own_airfoil_method(error)
            if method is None:
                raise
            raise TypeError(
                f"{method} needs numbers, but NonlinearLiftingLine needs arrays from it: its solver finds all vortex "
                "strengths at once, so the airfoils' angles of attack are unknowns. Write the method with np.where() "
                "instead of `if` and float(), or use `LiftingLine`, which can take it."
            ) from error
        CLs = aero["CL"]
        CDs = aero["CD"]
        CMs = aero["CM"]

        self.CLs = CLs
        self.CDs = CDs
        self.CMs = CMs
        self.alphas_deg = alphas

        residuals = vortex_strengths * 2 / (V_perpendicular * chords * cos_sweeps) - CLs

        if solve and given_vortex_strengths is None:
            with self.opti._adding_states():
                self.opti.subject_to([residuals == 0])

        if self.solve:
            try:
                self.sol = self.opti.solve(
                    verbose=False,
                    max_iter=100,  # Solutions take 3 to 20 steps
                    # Second derivatives don't help to solve equations, and take most of the run time.
                    exact_hessian=False,
                )
            except NotImplementedError:  # Such as in `torch.vmap()`
                raise
            except RuntimeError as e:
                raise RuntimeError(
                    "NonlinearLiftingLine found no solution. This happens past stall, at zero airspeed, and at\n"
                    "rounded wing tips that curve back. `LiftingLine` finds a solution more often. `VortexLatticeMethod`\n"
                    "always has a solution, but does not include stall or profile drag."
                ) from e
            (self.vortex_strengths, self.CLs, self.CDs, self.CMs, self.alphas_deg, V_perpendicular, residuals) = self.sol(
                [vortex_strengths, CLs, CDs, CMs, alphas, V_perpendicular, residuals]
            )  # One evaluation for all of them
            CDs, CMs = self.CDs, self.CMs

        ##### Calculate forces
        ### Calculate Near-Field Forces and Moments
        # Governing Equation: The force on a straight, small vortex filament is F = rho * cross(V, l) * gamma,
        # where rho is density, V is the velocity vector, cross() is the cross product operator,
        # l is the vector of the filament itself, and gamma is the circulation.

        if self.verbose:
            print("Calculating induced forces on each panel...")
        # Calculate the induced velocity at the center of each bound leg

        velocities = get_control_point_velocities(self.vortex_strengths)

        velocity_magnitudes = np.linalg.norm(velocities, axis=1)

        # Calculate forces_inviscid_geometry, the force on the ith panel. Note that this is in GEOMETRY AXES,
        # not WIND AXES or BODY AXES.
        Vi_cross_li = np.cross(velocities, vortex_bound_leg, axis=1)

        forces_inviscid_geometry = (
            self.op_point.atmosphere.density()
            * Vi_cross_li
            * _as_column(self.vortex_strengths)
        )
        moments_inviscid_geometry = np.cross(
            np.add(vortex_centers, -_as_row(np.array(self.xyz_ref))),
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
            vortex_strengths=_as_column(self.vortex_strengths),
            added_velocity=self.added_velocity,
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
            (0.5 * self.op_point.atmosphere.density() * _as_column(V_perpendicular**2))
            * _as_column(CMs)
            * _as_column(chords**2)
            * bound_leg_YZ
        )
        moment_pitching_geometry = np.sum(moments_pitching_geometry, axis=0)

        if self.verbose:
            print("Calculating profile forces and moments...")
        forces_profile_geometry = (
            0.5
            * self.op_point.atmosphere.density()
            * velocities
            * _as_column(velocity_magnitudes)
            * _as_column(CDs)
            * _as_column(areas)
        )
        # In rotation, the air does no work on a section's moment C (see `LiftingLine`), so its force has
        # omega . C / |u| along its flow u, that of the freestream and the rotation (none in still air).
        rotation_g = (-self.op_point.p, self.op_point.q, -self.op_point.r)
        couple_powers = sum(
            w * moments_pitching_geometry[:, i] for i, w in enumerate(rotation_g)
        )
        forces_profile_geometry = (
            forces_profile_geometry
            + freestream_velocities
            * _as_column(couple_powers / (np.sum(freestream_velocities**2, axis=1) + 1e-30))
        )

        moments_profile_geometry = np.cross(
            np.add(vortex_centers, -_as_row(np.array(self.xyz_ref))),
            forces_profile_geometry,
        )
        force_profile_geometry = np.sum(forces_profile_geometry, axis=0)
        moment_profile_geometry = np.sum(moments_profile_geometry, axis=0)

        # # Inviscid force from geometry to body and wind axes
        force_inviscid_body = np.array(
            self.op_point.convert_axes(
                force_inviscid_geometry[0],
                force_inviscid_geometry[1],
                force_inviscid_geometry[2],
                from_axes="geometry",
                to_axes="body",
            )
        )
        force_inviscid_wind = np.array(
            self.op_point.convert_axes(
                force_inviscid_body[0],
                force_inviscid_body[1],
                force_inviscid_body[2],
                from_axes="body",
                to_axes="wind",
            )
        )

        # # Profile force from geometry to body and wind axes
        force_profile_body = np.array(
            self.op_point.convert_axes(
                force_profile_geometry[0],
                force_profile_geometry[1],
                force_profile_geometry[2],
                from_axes="geometry",
                to_axes="body",
            )
        )
        force_profile_wind = np.array(
            self.op_point.convert_axes(
                force_profile_body[0],
                force_profile_body[1],
                force_profile_body[2],
                from_axes="body",
                to_axes="wind",
            )
        )

        if self.verbose:
            print("Calculating total forces and moments...")
        force_total_geometry = np.add(force_inviscid_geometry, force_profile_geometry)

        force_total_body = np.array(
            self.op_point.convert_axes(
                force_total_geometry[0],
                force_total_geometry[1],
                force_total_geometry[2],
                from_axes="geometry",
                to_axes="body",
            )
        )
        force_total_wind = np.array(
            self.op_point.convert_axes(
                force_total_body[0],
                force_total_body[1],
                force_total_body[2],
                from_axes="body",
                to_axes="wind",
            )
        )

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

        moment_total_body = np.array(
            self.op_point.convert_axes(
                moment_total_geometry[0],
                moment_total_geometry[1],
                moment_total_geometry[2],
                from_axes="geometry",
                to_axes="body",
            )
        )
        moment_total_wind = np.array(
            self.op_point.convert_axes(
                moment_total_body[0],
                moment_total_body[1],
                moment_total_body[2],
                from_axes="body",
                to_axes="wind",
            )
        )

        ### Save things to the instance for later access
        L = -force_total_wind[2]
        D = -force_total_wind[0]
        Di = -force_inviscid_wind[0]
        Dp = -force_profile_wind[0]
        Y = force_total_wind[1]
        l_b = moment_total_body[0]
        m_b = moment_total_body[1]
        n_b = moment_total_body[2]

        # Calculate nondimensional forces
        q = self.op_point.dynamic_pressure()
        s_ref = self.airplane.s_ref
        b_ref = self.airplane.b_ref
        c_ref = self.airplane.c_ref
        self.CL = L / q / s_ref
        self.CD = D / q / s_ref
        self.CY = Y / q / s_ref
        self.Cl = l_b / q / s_ref / b_ref
        self.Cm = m_b / q / s_ref / c_ref
        self.Cn = n_b / q / s_ref / b_ref

        self.CL_over_CD = np.where(self.CD == 0, 0, np.array(self.CL / self.CD))

        return get_loads(
            self.op_point,
            force_total_geometry,
            moment_total_geometry,
            self.airplane,
            residuals=residuals,
            D_induced=Di,
            D_profile=Dp,
            CL_over_CD=self.CL_over_CD,
        )

    def _run_on_numbers_with_derivatives(self) -> dict[str, Any]:
        """
        `run()` for numbers with derivatives (see `aerosandbox.numpy._dual`): solve with plain numbers, and get the
        derivatives of the solution from its equations (the implicit function theorem). One more run, with derivatives by
        each vortex strength, too, gives those of the residuals and of the results.
        """
        from aerosandbox.numpy import _dual

        numbers = self._get_numbers()
        numbers.run()
        strengths = numbers.vortex_strengths
        m = np.size(strengths)
        k = len(
            _find_in(self, lambda x: x.tangent if np.library_of(x) == "dual" else None)
        )

        def add_directions(
            x,
        ):  # One for each vortex strength, along which the inputs do not change
            return _dual.make(
                x.value, np.concatenate([x.tangent, np.zeros((m,) + np.shape(x.value))])
            )

        analysis = _map_arrays(add_directions, self, ("dual",))
        analysis._given_vortex_strengths = _dual.make(
            strengths, np.concatenate([np.zeros((k, m)), np.eye(m)])
        )
        results = analysis.run()

        # The changes of the vortex strengths that keep the residuals at zero, along each direction
        residuals = _dual.tangent_of(results["residuals"], k + m)
        changes = -np.linalg.solve(
            residuals[k:].T, residuals[:k].T
        )  # [vortex, direction]

        def total(
            x,
        ):  # The derivatives along the directions, with the changes of the vortex strengths
            tangent = x.tangent[:k] + np.tensordot(changes.T, x.tangent[k:], axes=1)
            return _dual.Dual(x.value, tangent)

        # What `run()` sets, and the solver of the numbers
        attributes = _map_arrays(total, vars(analysis), ("dual",))
        attributes |= {
            k: v for k, v in vars(numbers).items() if k in ("_opti", "sol", "solve")
        }
        self.__dict__.update(
            {
                k: v
                for k, v in attributes.items()
                if k not in ("op_point", "airplane", "_given_vortex_strengths")
            }
        )
        return _map_arrays(total, results, ("dual",))

    def _run_by_numbers(self) -> dict[str, Any] | None:
        """`run()` for numbers with derivatives and for tensors whose values are known (not in `jax.jit()`), which solve with
        numbers, or at a reference, as for a CUDA graph; None otherwise."""
        library = _find_in(self, np.library_of)
        if library == "unsolved" and _find_in(self, _get_opti) is None:
            # Unknowns of no `Opti`, such as those of `np.gradient_of()`: the solver can't add its equations to a problem,
            # and its solution, of numbers, would have no derivatives by them
            raise TypeError(
                "NonlinearLiftingLine got unknowns of no `Opti`, as `np.gradient_of()` makes them: its solver can't give "
                "their derivatives. Give the inputs as tensors of PyTorch or JAX, and differentiate the results with "
                "`torch.autograd.grad()` or `jax.grad()`; or use `LiftingLine`, which `np.gradient_of()` goes through, "
                "also in an optimization. For the derivatives by the flight condition, use "
                "`run_with_stability_derivatives()`."
            )
        if library == "dual":
            return self._run_on_numbers_with_derivatives()
        if library in ("torch", "jax") and not _find_in(
            self, lambda x: np.is_symbolic(x) or None
        ):
            return self._run_on_tensors()
        if library == "torch" and _is_captured(self):
            return self._run_on_tensors()
        return None

    def _get_equations(self, results: dict) -> tuple | None:
        """With `opti=`, its residuals are equations of the user's problem, for the vortex strengths. See `_StabilityDerivatives`."""
        if not self.opti_provided:
            return None
        return results["residuals"], self.vortex_strengths

    def _run_on_tensors(self) -> dict[str, Any]:
        """
        `run()` for tensors of PyTorch or JAX: solve with numbers, and give the solution its derivatives by the tensors from
        its equations, with `np.differentiate_root()`: two Newton steps, in the library of the tensors, with the Jacobian
        by the vortex strengths in numbers (exact, in one run on numbers with derivatives). So the results have exact first
        and second derivatives, also in forward mode, as for the stability derivatives.
        """
        def get_residuals(analysis, vortex_strengths):
            analysis = copy.copy(analysis)
            analysis._given_vortex_strengths = vortex_strengths
            return analysis.run()["residuals"]

        def solve(numbers):
            numbers.added_velocity = _get_numbers_of_field(self.added_velocity)
            numbers.run()
            strengths = numbers.vortex_strengths
            return numbers, strengths, jacobian_of(lambda s: get_residuals(numbers, s), strengths)

        if _is_captured(self):  # In a CUDA graph: from the solution at the reference, in a fixed number of steps
            numbers, start, jacobian = _solve_at_reference(self, solve, "NonlinearLiftingLine")
            held = _map_tensors(np.stop_derivatives, self)  # The derivatives follow from the equations, below
            if self.added_velocity is not None:
                field = self.added_velocity
                held.added_velocity = lambda points: _map_tensors(np.stop_derivatives, field(points))
            speed = np.max(np.linalg.norm(numbers.freestream_velocities, axis=-1))
            strengths = _find_root_near(
                lambda s: get_residuals(held, s), start, np.linalg.inv(jacobian), scale=speed * np.max(numbers.chords)
            )
            jacobian = jacobian_of(lambda s: get_residuals(held, s), strengths)
        else:
            numbers, strengths, jacobian = solve(_get_numbers(self))
        self._given_vortex_strengths = np.differentiate_root(
            lambda s: get_residuals(self, s), strengths, jacobian=jacobian
        )
        try:
            results = self.run()
        finally:
            del self._given_vortex_strengths
        self.__dict__.update(
            {k: v for k, v in vars(numbers).items() if k in ("_opti", "sol", "solve")}
        )
        return results

    def _run_at(
        self, incremented_op_points: dict[tuple[str, int], OperatingPoint]
    ) -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
        """See `_StabilityDerivatives`."""
        if self.opti_provided:
            raise ValueError(
                "`NonlinearLiftingLine.run_with_stability_derivatives()` does not work within an optimization\n"
                "problem. Use `LiftingLine`, or do not pass `opti`."
            )
        return super()._run_at(incremented_op_points)

    def _get_initial_guess(self) -> np.ndarray:
        """
        Get an initial guess for the vortex strengths.

        This is the solution of `LiftingLine`, with numbers: in an optimization problem, at its initial guess (so it
        follows the guesses of the user's variables, also those in `section_model`, and `opti.set_initial()` of the
        vortex strengths overrides it). From there, the solver needs few steps, and also finds solutions near stall and
        on the steep parts of NeuralFoil's lift curves at low Reynolds numbers. Otherwise, as while JAX traces the
        inputs, it is zero.
        """
        if self._initial_vortex_strengths is not None:
            return self._initial_vortex_strengths
        inputs = (self.airplane, self.op_point, self.n_crit, self.xtr_upper, self.xtr_lower)
        added_velocity = _get_numbers_of_field(self.added_velocity)
        # Of what the `section_model` gives: as it is, with the derivatives by the sections' angles of attack that the steps
        # of `LiftingLine` take (here it holds no tensors, see `run()`)
        at_start = lambda aero: aero  # noqa: E731
        has_numbers = self.solve and not np.is_symbolic([self.areas, self.freestream_velocities])
        if self.opti_provided:  # Where the solver starts
            start = self.opti.initial()
            try:
                inputs, has_numbers = start(inputs), True
            except (RuntimeError, NotImplementedError, ValueError, TypeError):  # Such as of bare symbols of CasADi
                pass
            if self.added_velocity is not None:
                field = self.added_velocity
                added_velocity = lambda points: _get_numbers(start(field(points)))  # noqa: E731
            at_start = lambda aero: _get_numbers(start(aero))  # noqa: E731
        model = self.section_model
        section_model = None if model is None else lambda airfoil, **inputs: at_start(model(airfoil, **inputs))
        if has_numbers:
            airplane, op_point, n_crit, xtr_upper, xtr_lower = _get_numbers(inputs)
            lifting_line = LiftingLine(
                airplane=airplane,
                op_point=op_point,
                model_size=self.model_size,
                n_crit=n_crit,
                xtr_upper=xtr_upper,
                xtr_lower=xtr_lower,
                spanwise_resolution=self.spanwise_resolution,
                spanwise_spacing_function=self.spanwise_spacing_function,
                vortex_core_radius=self.vortex_core_radius,
                align_trailing_vortices_with_wind=self.align_trailing_vortices_with_wind,
                added_velocity=added_velocity,
                section_model=section_model,
            )
            lifting_line._section_model_gives_numbers = True
            with warnings.catch_warnings():  # It need not converge to be a good guess
                warnings.simplefilter("ignore")
                lifting_line._wing_aerodynamics()
            strengths = lifting_line.vortex_strengths
            # Not if an airfoil depends on unknowns, or on arrays that JAX traces, whose values are NaN
            if np.is_number(strengths) and np.all(np.isfinite(strengths)):
                return strengths

        return np.zeros(self.n_panels)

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
            The strength of each horseshoe vortex. If None, uses
            `NonlinearLiftingLine.vortex_strengths` (which requires that the analysis has already
            been run).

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
                    "`NonlinearLiftingLine.vortex_strengths` doesn't exist, so you need to pass in the `vortex_strengths` parameter."
                )

        u_induced, v_induced, w_induced = calculate_induced_velocity_horseshoe(
            x_field=_as_column(points[:, 0]),
            y_field=_as_column(points[:, 1]),
            z_field=_as_column(points[:, 2]),
            x_left=_as_row(self.left_vortex_vertices[:, 0]),
            y_left=_as_row(self.left_vortex_vertices[:, 1]),
            z_left=_as_row(self.left_vortex_vertices[:, 2]),
            x_right=_as_row(self.right_vortex_vertices[:, 0]),
            y_right=_as_row(self.right_vortex_vertices[:, 1]),
            z_right=_as_row(self.right_vortex_vertices[:, 2]),
            trailing_vortex_direction=self._wake_direction,
            gamma=_as_row(vortex_strengths),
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
            The strength of each horseshoe vortex. If None, uses
            `NonlinearLiftingLine.vortex_strengths` (which requires that the analysis has already
            been run).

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
                np.add(points, -_as_row(np.array(self.xyz_ref)))
            )
        )

        freestream_velocities = np.add(
            _as_row(self.steady_freestream_velocity), rotation_freestream_velocities
        )
        if self.added_velocity is not None:
            freestream_velocities = freestream_velocities + self.added_velocity(points)

        V = V_induced + freestream_velocities

        # if self.airplane.fuselages:
        #     V_induced_fuselage = self._calculate_fuselage_influences(
        #         points=points
        #     )
        #     V = V + V_induced_fuselage

        return V

    _calculate_fuselage_influences = LiftingLine._calculate_fuselage_influences

    def calculate_streamlines(
        self,
        seed_points: np.ndarray | None = None,
        n_steps: int = 300,
        length: float | None = None,
    ) -> np.ndarray:
        """
        Compute streamlines, starting at specific seed points.

        After running this function, a new instance variable `NonlinearLiftingLine.streamlines`
        is computed.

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

            Result is also saved as an instance variable, NonlinearLiftingLine.streamlines.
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
            ] + length / n_steps * V / _as_column(np.linalg.norm(V, axis=1))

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
        backend: _DrawBackend = "pyvista",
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
            plotter.title = "ASB NonlinearLiftingLine"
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
            faces = _as_column(range_N) + _as_row(np.array([0, 1, 2, 3]) * N)

            mesh = pv.PolyData(
                *mesh_utils.convert_mesh_to_polydata_format(points, faces)
            )
            plotter.add_mesh(
                mesh=mesh,
                scalars=c,
                show_edges=True,
                show_scalar_bar=c is not None,
                scalar_bar_args={"title": colorbar_label} if colorbar_label is not None else {},
                cmap=cmap,  # ty: ignore[invalid-argument-type]  # pyvista takes any name of a colormap of matplotlib, not only those in its Literal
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
