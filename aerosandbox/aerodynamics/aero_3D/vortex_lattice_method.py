from aerosandbox._optional_packages import optional_package
import aerosandbox.numpy as np
import casadi as cas
import functools
from aerosandbox.numpy.typing import Scalar
from aerosandbox import ExplicitAnalysis
from aerosandbox.common import _VECTORS, _vector
from aerosandbox.geometry import Airplane, Wing
from aerosandbox.performance import OperatingPoint
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _components,
    _compute_chordwise_leg_loads,
    _compute_filament_loads,
    _compute_freestream_velocities,
    _compute_wake_drag_influences,
    _cross,
    _get_points_on_strip,
    _get_single_operating_point,
    _is_vectorized,
    _wide,
)
from aerosandbox.aerodynamics.aero_3D.spanwise_loads import (
    _dot,
    _get_closeness,
    _get_sections,
    _SpanwiseLoads,
)
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _StabilityDerivatives,
    _differentiate,
)
from itertools import pairwise
from typing import Any, Callable
import warnings
import aerosandbox.geometry.mesh_utilities as mesh_utils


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


class VortexLatticeMethod(_SpanwiseLoads, _StabilityDerivatives, ExplicitAnalysis):
    """
    A vortex lattice method, which gives the lift distribution and the induced drag of wings.

    It gives the lift, induced drag and moments of all wings, with their influence on each other, such
    as the downwash of the wing on the tail. It also models control surfaces, rotation rates, ground
    effect, and, with `include_profile_drag=True`, profile drag. It takes arrays of operating points,
    and can be used inside an optimization.

    The loads come from the forces on the vortices, with one exception: the total of the induced drag
    that a wing causes by itself comes from its wake far downstream (the "Trefftz plane"), which is more
    accurate.

    A wing may consist of several `Wing` objects that touch, such as a wing and its winglet. If a fin stands on a
    wing or a tail, give this a cross-section there. Otherwise, the forces on the fin are too small. And don't let
    two wings overlap in the same plane, such as a wing and its flap. Draw them as one `Wing`, or move one of them
    up or down by a few percent of its chord. If two wings meet at an angle of less than about 25 degrees, as seen
    from the front, compare the results on two meshes.

    It leaves out stall (the lift keeps rising with the angle of attack), fuselages, propulsors and
    wave drag. `AeroBuildup` and `LiftingLine` include stall, fuselages and wave drag.

    Compressibility is included with the Prandtl-Glauert equation, as in AVL. This holds for thin
    wings without shock waves: above a Mach number of about 0.7 (more if the wing is swept), the
    results are too optimistic. Supersonic flow raises an error.

    Control surface deflections tilt the normal vectors of the affected panels about the hinge
    line, as in AVL; the vortex lattice itself stays undeflected.

    Examples
    --------
    >>> analysis = asb.VortexLatticeMethod(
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
    >>> aero_data = analysis.run()
    >>> loads = analysis.get_spanwise_loads(wing=my_airplane.wings[0])
    >>> analysis.draw()
    """

    # For analyses that were saved before AeroSandbox 4.3.0, which do not have these attributes
    ground_effect = False
    ground_effect_height = None
    free_surface_height = None
    include_profile_drag = False

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: list[float] | None = None,
        run_symmetric_if_possible: bool = False,
        verbose: bool = False,
        spanwise_resolution: int = 10,
        spanwise_spacing_function: Callable[
            [float, float, int], np.ndarray
        ] = np.cosspace,
        chordwise_resolution: int = 10,
        chordwise_spacing_function: Callable[
            [float, float, int], np.ndarray
        ] = np.cosspace,
        vortex_core_radius: float = 1e-8,
        align_trailing_vortices_with_wind: bool = False,
        ground_effect: bool = False,
        ground_effect_height: float | None = None,
        free_surface_height: float | None = None,
        include_profile_drag: bool = False,
        n_crit: Scalar = 9.0,
        xtr_upper: Scalar = 1.0,
        xtr_lower: Scalar = 1.0,
    ):
        """
        Initialize a VortexLatticeMethod analysis.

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
            The number of spanwise panels that each wing section is subdivided into. To optimize the
            shape of a wing, use 2, or more of equal width (`spanwise_spacing_function=np.linspace`).
            Otherwise, the optimizer can return a wing with a zigzag of chord or twist: with 1, the
            lattice does not see it, and with 3 or more of the default spacing, it gives such a wing too
            little drag, even less than is possible. And the pitching moment of a swept wing with a
            single strip per side can be 40% off.
        spanwise_spacing_function : Callable[[float, float, int], np.ndarray]
            A function (e.g., `np.linspace` or `np.cosspace`) that determines how the spanwise
            panels are spaced within each wing section.

            Where the sweep changes, such as at the center of a swept wing, strips that are much
            narrower than the chordwise panels get a wrong lift: too little with backward sweep, and
            too much with forward sweep. `np.cosspace` makes such strips, and the error grows with the
            resolution. For 35 degrees of sweep and an aspect ratio of 8.6, the lift of the center
            strip is right within 1% with 10 cosine-spaced strips, but 4% too low with 50. AVL does the
            same. This does no harm to the lift and the drag of the whole wing, nor to the stall margin of
            `get_spanwise_loads()`, which is an average.
        chordwise_resolution : int
            The number of chordwise panels that each wing is subdivided into. Use at least 4 for cambered
            airfoils. Deflected control surfaces need more: with a flap of 25% of the chord at 10 degrees, the
            lift is about 2% too low with 10 panels, and 5 to 7% with 4.
        chordwise_spacing_function : Callable[[float, float, int], np.ndarray]
            A function (e.g., `np.linspace` or `np.cosspace`) that determines how the chordwise
            panels are spaced.
        vortex_core_radius : float
            The regularization radius of each vortex core [m]. Keep it very small: the core of a trailing
            vortex widens downstream, so even 1% of the chord gives wrong results.
        align_trailing_vortices_with_wind : bool
            If True, trailing vortex legs are aligned with the freestream direction; if False,
            they extend in the +x (geometry axes) direction. The latter gives a more accurate lift: with
            aligned vortices, it is about 2% too high at an angle of attack of 10 degrees, and 5% at 15.
        ground_effect : bool
            If True, models ground effect, as `asb.AVL` does: with a mirror image of the airplane
            below the ground.
        ground_effect_height : float | None
            The z-location of the ground, in geometry axes [m]. For example, use -3 if the origin of
            the airplane's geometry is 3 meters above the ground. Needed if `ground_effect` is True.
            The ground is parallel to the x-y plane of the geometry axes at any angle of
            attack. So if the tail of a pitched airplane comes much closer to the ground, pitch the
            geometry instead of changing `alpha_deg`.
        free_surface_height : float | None
            The z-location of the water surface above a hydrofoil, in geometry axes [m]. By default,
            there is no surface. For the water, use `asb.UniformFluid` as the atmosphere of the
            `op_point`. The surface is modeled as a plane of constant pressure, with the opposite
            image of that of the ground. This leaves out the waves, as holds in the limit of high
            speed. In two dimensions, a vortex of strength Gamma makes waves with an amplitude of
            `2 * Gamma / velocity * exp(-9.81 * depth / velocity**2)`. Their downwash costs a foil at
            most a fraction of `pi * 9.81 * chord / velocity**2` of its lift: 3% for a chord of 0.1 m
            at 10 m/s.
        include_profile_drag : bool
            If True, adds the profile drag (friction and pressure drag) of the wings: that of the
            airfoil of each strip, from NeuralFoil, at the strip's own angle of attack. Stall raises
            this drag and gives a warning, but does not change the lift. (Nor does a low Reynolds number,
            where airfoils can have much less lift than in inviscid flow.) For highly cambered airfoils such
            as the S1223, this drag is up to about 30% too high at Reynolds numbers above 2e5, and much
            more below. By default, the drag is only the induced drag.
        n_crit : Scalar
            The e^N criterion of transition of the boundary layer, for NeuralFoil: for the profile drag, and for the
            maximum lift in `get_spanwise_loads()`. 9 is the default of XFoil and NeuralFoil. XFoil's manual
            suggests 12-14 for a sailplane, 9 for an average wind tunnel, and 4-8 for a dirty one. Lower values give
            earlier transition. This adds drag, except at low Reynolds numbers, where it can shorten laminar
            separation bubbles. Fitted to measured transition, smooth unswept wings above a Reynolds number of 1 million
            give about 7 to 8.5 on this scale; see `Airfoil.get_aero_from_neuralfoil()`.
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
        self.verbose = verbose
        self.spanwise_resolution = spanwise_resolution
        self.spanwise_spacing_function = spanwise_spacing_function
        self.chordwise_resolution = chordwise_resolution
        self.chordwise_spacing_function = chordwise_spacing_function
        self.vortex_core_radius = vortex_core_radius
        self.align_trailing_vortices_with_wind = align_trailing_vortices_with_wind
        self.ground_effect = ground_effect
        self.ground_effect_height = ground_effect_height
        self.free_surface_height = free_surface_height
        self.include_profile_drag = include_profile_drag
        self.n_crit = n_crit
        self.xtr_upper = xtr_upper
        self.xtr_lower = xtr_lower

        if ground_effect_height is not None and not ground_effect:
            raise ValueError("`ground_effect_height` needs `ground_effect=True`.")
        if ground_effect and ground_effect_height is None:
            raise ValueError(
                "With `ground_effect=True`, give the z-location of the ground, in geometry axes, as "
                "`ground_effect_height`."
            )
        if ground_effect and free_surface_height is not None:
            raise ValueError(
                "`ground_effect` and `free_surface_height` can't be used together."
            )

        ### Determine whether you should run the problem as symmetric
        self.run_symmetric = False
        if run_symmetric_if_possible:
            raise NotImplementedError(
                "VLM with symmetry detection not yet implemented!"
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

    def run(self) -> dict[str, Any]:
        """
        Compute the aerodynamic forces.

        Returns
        -------
        dict[str, Any]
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

            With `include_profile_drag=True`, also:

            - 'D_profile', the profile drag [N]
            - 'D_induced', the rest of the drag [N]

            Nondimensional values are nondimensionalized using reference values in the
            VortexLatticeMethod.airplane object.

            If the operating point is vectorized (e.g., `alpha_deg=np.linspace(-5, 10, 50)`), each
            quantity is an array, with one value for each operating point. This is much faster than a
            loop, since operating points with the same Mach number share one influence matrix.
        """
        if not self._has_lattice:
            self._make_lattice()
        [solution] = self._solve([self.op_point])
        return self._save_solution(solution)

    # Whether the vortex lattice is already made: for the stability derivatives, see `_changed_by()`
    _has_lattice = False

    # For symbolic stability derivatives: the changes of the operating point, and the solutions for them. See
    # `_solve_for_strengths()`.
    _changes_in_one_solve = None

    # The influences at the panels, while `run_with_stability_derivatives()` runs: see `_compute_influences_on_panels()`
    _influences = None

    @functools.wraps(_StabilityDerivatives.run_with_stability_derivatives)
    def run_with_stability_derivatives(
        self, alpha=True, beta=True, p=True, q=True, r=True
    ) -> dict[str, Any]:
        radians = self._get_radians(alpha, beta, p, q, r)
        self._influences = {}  # Shared with the copies at changed operating points
        if radians and not self.align_trailing_vortices_with_wind:
            self._changes_in_one_solve = dict(
                radians=radians,
                changes=cas.MX.sym("changes", len(radians)),
                op_point=self.op_point,
                solutions={},
            )
        try:
            return super().run_with_stability_derivatives(alpha, beta, p, q, r)
        finally:
            self.__dict__.pop("_changes_in_one_solve", None)
            self.__dict__.pop("_influences", None)

    def _solve_for_strengths(
        self, AIC, right_hand_sides, columns, get_freestream_influences: Callable
    ):
        """
        Solve for the vortex strengths. For symbolic stability derivatives, where the influence matrix A depends on the
        geometry only, this solves for the derivatives of the strengths x = A^-1 b by the changes of the operating
        point, A^-1 db, in the same solve: as more right-hand sides. The run at the changed operating point then has the
        strengths x + A^-1 db * changes, whose value and first derivatives by the changes, at zero, are exact.
        """
        plan = self._changes_in_one_solve
        key = tuple(columns)
        is_at_changes = plan is not None and key in plan["solutions"]
        is_at_point = plan is not None and self.op_point is plan["op_point"]
        if not (is_at_changes or is_at_point) or not np._is_symbolic(
            [AIC, right_hand_sides]
        ):
            return np.linalg.solve(AIC, right_hand_sides)
        changes, m = plan["changes"], right_hand_sides.shape[1]
        if is_at_point:  # The run at the operating point
            changed = self._changed_by(plan["radians"], changes).op_point
            b = cas.vec(-get_freestream_influences(changed)[:, columns])
            zeros = cas.DM.zeros(changes.shape)
            changes_of_b = [
                cas.reshape(
                    cas.graph_substitute(
                        cas.jtimes(b, changes, cas.DM(direction)), [changes], [zeros]
                    ),
                    AIC.shape[0],
                    m,
                )
                for direction in np.eye(len(plan["radians"]))
            ]
            solution = np.linalg.solve(
                AIC, cas.horzcat(right_hand_sides, *changes_of_b)
            )
            plan["solutions"][key] = solution
            return solution[:, :m]
        solution = plan["solutions"][key]  # The run at the changed operating point
        return solution[:, :m] + sum(
            solution[:, (i + 1) * m : (i + 2) * m] * changes[i]
            for i in range(changes.shape[0])
        )

    def _get_derivatives(
        self, coefficients: list[str], radians: dict
    ) -> dict[str, dict[str, Any]]:
        """See `_StabilityDerivatives`, and `_solve_for_strengths()`."""
        plan = self._changes_in_one_solve
        if plan is None or not plan["solutions"]:
            return super()._get_derivatives(coefficients, radians)
        results = self._changed_by(radians, plan["changes"]).run()
        return _differentiate(
            [results[key] for key in coefficients],
            coefficients,
            radians,
            plan["changes"],
            results,
        )

    def _dual_run_gives_results(self) -> bool:
        """See `_StabilityDerivatives`. This saves a run: the inputs of the solution are the lattice and the operating
        point."""
        if self.align_trailing_vortices_with_wind:
            return False
        self._make_lattice()
        inputs = [x for key, x in vars(self).items() if key != "_changes_in_one_solve"]
        return not np._is_symbolic(
            [inputs, list(vars(self.op_point).values())], recursive=True
        )

    def _changed_by(self, radians: dict, changes) -> "VortexLatticeMethod":
        """See `_StabilityDerivatives`. The copy keeps the lattice, unless the trailing vortices follow the wind."""
        analysis = super()._changed_by(radians, changes)
        analysis._has_lattice = not self.align_trailing_vortices_with_wind
        return analysis

    def _make_lattice(self) -> None:
        """
        Make the vortex lattice, and save it to the instance.
        """
        if self.verbose:
            print("Meshing...")

        ##### Check for steps that are drawn as a very short section
        # There, vortices come much closer to collocation points than the size of the panels. In a survey
        # of random wings, the results were wrong from a ratio of about 100 on.
        for wing in self.airplane.wings:
            for i, (a, b) in enumerate(pairwise(wing.xsecs)):
                shape = [
                    np.linalg.norm(b.xyz_le[1:] - a.xyz_le[1:]),
                    b.xyz_le[0] - a.xyz_le[0],
                    b.xyz_le[0] + b.chord - a.xyz_le[0] - a.chord,
                ]
                if np._is_symbolic(shape, recursive=True):
                    continue
                span, shift_of_LE, shift_of_TE = np.abs(shape)
                if wing._section_has_span(i) and (
                    max(shift_of_LE, shift_of_TE) > 50 * span
                ):
                    warnings.warn(
                        f"The leading or the trailing edge of the wing '{wing.name}' has a step within a very short span, "
                        "so the\nresults may be badly wrong. Put the two cross-sections at the same place along the "
                        "span instead.",
                        stacklevel=3,
                    )

        self._start_lattice()
        self._check_joints()

        ##### Make Panels
        front_left_vertices = []
        back_left_vertices = []
        back_right_vertices = []
        front_right_vertices = []
        middle_left_vertices = []
        middle_right_vertices = []
        is_trailing_edge = []
        control_surface_deflections = []
        leading_edge_vertices, trailing_edge_vertices = {}, {}  # Of the strips
        for edge in ("left", "right"):
            leading_edge_vertices[edge], trailing_edge_vertices[edge] = [], []
        self._panels_per_strip = self.chordwise_resolution

        for i, wing in enumerate(self.airplane.wings):
            if self.spanwise_resolution > 1:
                wing = wing.subdivide_sections(
                    ratio=self.spanwise_resolution,
                    spacing_function=self.spanwise_spacing_function,
                )

            # The edges of the strips, without camber
            points, faces = wing.mesh_thin_surface(
                method="quad", chordwise_resolution=1, add_camber=False
            )
            self._add_strips(i, wing)
            leading_edge_vertices["left"].append(points[faces[:, 0], :])
            trailing_edge_vertices["left"].append(points[faces[:, 1], :])
            trailing_edge_vertices["right"].append(points[faces[:, 2], :])
            leading_edge_vertices["right"].append(points[faces[:, 3], :])

            # Mesh the front and rear halves of each panel as separate faces
            points, faces = wing.mesh_thin_surface(
                method="quad",
                chordwise_resolution=2 * self.chordwise_resolution,
                chordwise_spacing_function=self._half_panel_spacing_function,
                add_camber=True,
            )
            front_halves, rear_halves = faces[::2, :], faces[1::2, :]
            front_left_vertices.append(points[front_halves[:, 0], :])
            middle_left_vertices.append(points[front_halves[:, 1], :])
            middle_right_vertices.append(points[front_halves[:, 2], :])
            front_right_vertices.append(points[front_halves[:, 3], :])
            back_left_vertices.append(points[rear_halves[:, 1], :])
            back_right_vertices.append(points[rear_halves[:, 2], :])
            is_trailing_edge.append(
                (np.arange(len(front_halves)) + 1) % self.chordwise_resolution == 0
            )
            control_surface_deflections.append(
                self._compute_control_surface_deflections(wing)
            )

        front_left_vertices = np.concatenate(front_left_vertices)
        back_left_vertices = np.concatenate(back_left_vertices)
        back_right_vertices = np.concatenate(back_right_vertices)
        front_right_vertices = np.concatenate(front_right_vertices)
        middle_left_vertices = np.concatenate(middle_left_vertices)
        middle_right_vertices = np.concatenate(middle_right_vertices)
        is_trailing_edge = np.concatenate(is_trailing_edge)
        control_surface_deflections = np.concatenate(control_surface_deflections)

        ### Compute panel statistics
        diag1 = front_right_vertices - back_left_vertices
        diag2 = front_left_vertices - back_right_vertices
        cross = np.cross(diag1, diag2)
        areas = np.linalg.norm(cross, axis=1) / 2

        ### Place the vortices and the collocation points
        # The twist, the camber and the control surfaces only turn the normal vectors of the lattice.
        x = self.chordwise_spacing_function(0, 1, self.chordwise_resolution + 1)
        n_strips = len(is_trailing_edge) // self.chordwise_resolution
        strip = np.repeat(np.arange(n_strips), self.chordwise_resolution)

        def get_points(x_over_c):
            """Get a point on the left and right edge of each panel, at a fraction of the whole chord."""
            return [
                _get_points_on_strip(
                    x_over_c,
                    np.concatenate(leading_edge_vertices[edge])[strip, :],
                    np.concatenate(trailing_edge_vertices[edge])[strip, :],
                    self._wake_direction,
                )
                for edge in ("left", "right")
            ]

        def get_x_over_c(panel_fraction):
            return tall(
                np.tile(
                    (1 - panel_fraction) * x[:-1] + panel_fraction * x[1:], n_strips
                )
            )

        left_vortex_vertices, right_vortex_vertices = get_points(get_x_over_c(0.25))
        vortex_centers = self._get_control_points(
            left_vortex_vertices, right_vortex_vertices
        )
        vortex_bound_leg = right_vortex_vertices - left_vortex_vertices

        left_collocation_points, right_collocation_points = get_points(
            get_x_over_c(0.75)
        )
        collocation_points = self._get_control_points(
            left_collocation_points, right_collocation_points
        )

        ### Compute the normal vectors
        # The flow is tangent to the camber line at the collocation point, at 3/4 of the panel's
        # chord. This is the middle of the rear half of the panel, so use the slope of that half.
        # (With the slope of the whole panel, N chordwise panels would lose 1/N of the camber lift.)
        aft_directions = self._get_control_points(
            back_left_vertices - middle_left_vertices,
            back_right_vertices - middle_right_vertices,
        )
        spanwise_directions = right_collocation_points - left_collocation_points
        cross = np.cross(aft_directions, spanwise_directions)
        normal_directions = cross / tall(np.linalg.norm(cross, axis=1))

        # Control surface deflections rotate the normal vectors of the affected panels about the hinge
        # line. Positive deflections move the trailing edge down.
        aft_directions = np.cross(spanwise_directions, normal_directions)
        aft_directions = aft_directions / tall(np.linalg.norm(aft_directions, axis=1))
        normal_directions = normal_directions * tall(
            np.cos(control_surface_deflections)
        ) + aft_directions * tall(np.sin(control_surface_deflections))

        ### Save things to the instance for later access
        self.front_left_vertices = front_left_vertices
        self.back_left_vertices = back_left_vertices
        self.back_right_vertices = back_right_vertices
        self.front_right_vertices = front_right_vertices
        self.is_trailing_edge = is_trailing_edge
        self.control_surface_deflections = control_surface_deflections
        self.normal_directions = normal_directions
        self.areas = areas
        self.left_vortex_vertices = left_vortex_vertices
        self.right_vortex_vertices = right_vortex_vertices
        self.vortex_centers = vortex_centers
        self.vortex_bound_leg = vortex_bound_leg
        self.collocation_points = collocation_points
        self._left_wake_vertices, self._right_wake_vertices = get_points(1)
        self._wing_indices = np.repeat(  # The wing that each panel belongs to
            [i for i, _ in self._strips],
            [
                (stop - start) * self.chordwise_resolution
                for start, stop in self._strips.values()
            ],
        )

        ### Check that the wings are on the right side of the ground or the water surface
        def is_any_above(z1, z2):
            difference = z1 - z2
            return not np.is_symbolic(difference) and np.any(difference >= 0)

        if self.ground_effect and is_any_above(
            self.ground_effect_height, collocation_points[:, 2]
        ):
            raise ValueError(
                f"Part of a wing is on or below the ground, which is at z = {self.ground_effect_height}. Set "
                "`ground_effect_height` to the z-location of the ground, in geometry axes."
            )
        if self.free_surface_height is not None and is_any_above(
            collocation_points[:, 2], self.free_surface_height
        ):
            raise ValueError(
                f"Part of a wing is on or above the water surface, which is at z = {self.free_surface_height}. Set "
                "`free_surface_height` to the z-location of the surface, in geometry axes."
            )

    def _check_joints(self) -> None:
        """Warn if the wings are drawn in a way that a lattice does not handle well."""
        wings = self.airplane.wings
        overlapping_wings, wings_with_gap = set(), set()
        for i, (wing, joints) in enumerate(zip(wings, self._joints)):
            for end, further, joined in joints:
                for j, other in enumerate(wings):
                    pair = (min(i, j), max(i, j))
                    sections = _get_sections(
                        other, (1, -1) if wing.symmetric or other.symmetric else (1,)
                    )
                    if i == j or np._is_symbolic(
                        [end, further, sections], recursive=True
                    ):
                        continue
                    if min(_get_closeness(x, sections) for x in (end, further)) > 0.5:
                        overlapping_wings.add(pair)
                    elif joined[j] > 0.5 and joined[i] < 0.5:
                        distance = min(  # To the nearest cross-section
                            np.hypot(section[k] - end[1], section[k + 1] - end[2])
                            for section in sections
                            for k in (1, 5)
                        )
                        if distance > 0.05 * end[3]:
                            warnings.warn(
                                f"The wing '{wing.name}' stands on the wing '{other.name}' where this has no "
                                f"cross-section, so the forces on '{wing.name}' may be up to 50% too small. "
                                f"Give '{other.name}' a cross-section there.",
                                stacklevel=4,
                            )
                        elif distance > 0.001 * end[3]:
                            wings_with_gap.add(pair)
        for i, j in sorted(wings_with_gap):
            warnings.warn(
                f"There is a small gap between the wings '{wings[i].name}' and '{wings[j].name}', so the forces on "
                "them may be too small. If they touch, put their cross-sections at the same place.",
                stacklevel=4,
            )
        for i, j in sorted(overlapping_wings):
            warnings.warn(
                f"The wings '{wings[i].name}' and '{wings[j].name}' overlap in the same plane, so the results may be "
                "badly wrong. Draw them as one wing, or move one of them up or down by a few percent of its chord.",
                stacklevel=4,
            )

    def _solve(
        self, op_points: list[OperatingPoint]
    ) -> list[tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]]:
        """
        Solve for the flow at some operating points, with one influence matrix for each Mach number.

        Parameters
        ----------
        op_points : list[OperatingPoint]
            Operating points, each of which may be vectorized. They may only differ in their angles
            and rates, and if the trailing vortices are aligned with the wind, only in their rates.

        Returns
        -------
        list[tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]]
            For each of `op_points`, the vortex strengths [m^2/s], and the force [N] on each panel and
            its moment about `xyz_ref` [Nm], both as a list of the components in geometry axes. Each
            is an N x K array, for N panels and an operating point of length K.
        """
        ##### Setup Operating Point
        if self.verbose:
            print("Calculating the freestream influence...")

        normals = _components(self.normal_directions)

        # The normal velocity of the freestream at each collocation point (rows), for all operating points
        def get_freestream_influences(op_point):
            return sum(
                np.multiply(velocity, normal)
                for velocity, normal in zip(
                    _compute_freestream_velocities(
                        op_point,
                        np.add(self.collocation_points, -wide(np.array(self.xyz_ref))),
                    ),
                    normals,
                )
            )

        freestream_influences = np.concatenate(
            [get_freestream_influences(op_point) for op_point in op_points], axis=1
        )

        ##### Calculate Vortex Strengths
        # Columns of `freestream_influences` with the same Mach number share one influence matrix.
        n_columns = freestream_influences.shape[1]
        n_points = n_columns // len(op_points)
        machs = op_points[0].mach()
        if np.length(machs) == 1:
            groups = [(np.reshape(machs, -1)[0], np.arange(n_columns))]
        elif np.is_symbolic(machs):
            groups = [
                (machs[i], np.arange(i, n_columns, n_points)) for i in range(n_points)
            ]
        else:
            distinct_machs, indices = np.unique(machs, return_inverse=True)
            groups = [
                (mach, np.flatnonzero(np.tile(indices == i, len(op_points))))
                for i, mach in enumerate(distinct_machs)
            ]

        joints = self._get_joints()
        joints_of_panels = joints[self._wing_indices, :][:, self._wing_indices]

        solutions = []
        for mach, columns in groups:
            if self.verbose:
                print("Calculating the collocation influence matrix...")
            AIC = sum(
                influence * normal
                for influence, normal in zip(
                    self._compute_influences_on_panels(self.collocation_points, mach),
                    normals,
                )
            )

            if self.verbose:
                print("Calculating vortex strengths...")
            strengths = self._solve_for_strengths(
                AIC,
                -freestream_influences[:, columns],
                columns,
                get_freestream_influences,
            )

            # Calculate the induced velocity at the center of each bound leg, and the part of it that
            # the same wing (or one that is joined to it) induces
            influences = self._compute_influences_on_panels(self.vortex_centers, mach)
            solutions.append(
                [
                    strengths,
                    *[influence @ strengths for influence in influences],
                    *[
                        (influence * joints_of_panels) @ strengths
                        for influence in influences
                    ],
                ]
            )

        # Put the columns back in order
        order = np.argsort(np.concatenate([columns for _, columns in groups]))
        vortex_strengths, *velocities = [
            np.concatenate(quantity, axis=1)[:, order] for quantity in zip(*solutions)
        ]
        induced_velocities, own_induced_velocities = velocities[:3], velocities[3:]

        ##### Calculate forces
        ### Calculate Near-Field Forces and Moments
        # Governing Equation: The force on a straight, small vortex filament is F = rho * cross(V, l) * gamma,
        # where rho is density, V is the velocity vector, cross() is the cross product operator,
        # l is the vector of the filament itself, and gamma is the circulation.

        if self.verbose:
            print("Calculating forces on each panel...")

        # For the drag from the wake, first sum over the panels of each strip, and then over the strips of
        # each wing.
        n_strips = len(self._wing_indices) // self.chordwise_resolution
        is_in_strip = np.kron(np.eye(n_strips), np.ones((1, self.chordwise_resolution)))
        is_in_wing = 1.0 * (
            tall(np.arange(len(self.airplane.wings))) == wide(self._wing_indices)
        )
        wake_drag_influences = self._compute_wake_drag_influences(joints)
        areas = tall(self.areas)
        areas_of_wings = joints @ (is_in_wing @ areas)

        solutions = []
        stop = 0
        for op_point in op_points:
            start, stop = stop, stop + len(op_point)
            strengths = vortex_strengths[:, start:stop]

            bound_forces, bound_moments = _compute_filament_loads(
                op_point=op_point,
                xyz_ref=self.xyz_ref,
                start=self.left_vortex_vertices,
                end=self.right_vortex_vertices,
                vortex_strengths=strengths,
                centers=self.vortex_centers,
                induced_velocities=[x[:, start:stop] for x in induced_velocities],
            )

            # The drag that each wing causes by itself is more accurate in its wake far downstream. But
            # this only holds for its sum: on a swept wing, the drag acts closer to the root than the
            # wake suggests. So spread the difference between the two sums evenly over the wing. (Where
            # wings are joined, each has a strong vortex, and only the sum of their drags is accurate.)
            strip_strengths = is_in_strip @ strengths
            wake_drag = np.multiply(
                strip_strengths, wake_drag_influences @ strip_strengths
            )
            near_field_drag_vectors = _cross(
                [x[:, start:stop] for x in own_induced_velocities],
                _components(self.vortex_bound_leg),
            )
            drag_direction = [
                _wide(x, op_point)
                for x in op_point.convert_axes(
                    -1, 0, 0, from_axes="wind", to_axes="geometry"
                )
            ]
            near_field_drag = np.multiply(
                strengths, _dot(near_field_drag_vectors, drag_direction)
            )
            differences = (
                is_in_wing[:, :: self.chordwise_resolution] @ wake_drag
                - is_in_wing @ near_field_drag
            )
            changes_per_area = joints @ np.multiply(differences, 1 / areas_of_wings)
            drag_change = np.multiply(
                areas @ _wide(op_point.atmosphere.density(), op_point),
                is_in_wing.T @ changes_per_area,
            )
            force_changes = [np.multiply(drag_change, x) for x in drag_direction]
            arms = np.add(self.vortex_centers, -wide(np.array(self.xyz_ref)))
            moment_changes = _cross(_components(arms), force_changes)

            # Add the loads on the chordwise legs, which run from the bound legs to the trailing edge
            leg_forces, leg_moments = _compute_chordwise_leg_loads(
                op_point=op_point,
                xyz_ref=self.xyz_ref,
                left_vortex_vertices=self.left_vortex_vertices,
                right_vortex_vertices=self.right_vortex_vertices,
                left_trailing_edge_vertices=self._left_wake_vertices,
                right_trailing_edge_vertices=self._right_wake_vertices,
                vortex_strengths=strengths,
            )

            solutions.append(
                (
                    strengths,
                    [sum(x) for x in zip(bound_forces, leg_forces, force_changes)],
                    [sum(x) for x in zip(bound_moments, leg_moments, moment_changes)],
                )
            )

        return solutions

    def _compute_wake_drag_influences(self, joints: np.ndarray) -> np.ndarray:
        """
        Compute the drag that the strips of a wing cause each other, from the wake far downstream.

        This is the matrix A of `_compute_wake_drag_influences()` in `horseshoe_loads.py`. The strips of other
        wings only count as far as the wings are joined, which is what `joints` says: see
        `_get_joints()`. The image of the wing on the other side of the ground or the water surface
        counts, too.
        """
        n = self.chordwise_resolution
        wing_indices = self._wing_indices[::n]
        left_vertices = self._left_wake_vertices[::n, :]
        right_vertices = self._right_wake_vertices[::n, :]
        centers = self._get_control_points(
            self._left_wake_vertices, self._right_wake_vertices
        )[::n, :]
        solid_core_radius = self._get_solid_core_radii(self.vortex_bound_leg)[::n, :]

        def compute(left_wake_vertices, right_wake_vertices):
            return _compute_wake_drag_influences(
                left_vertices=left_vertices,
                right_vertices=right_vertices,
                centers=centers,
                left_wake_vertices=left_wake_vertices,
                right_wake_vertices=right_wake_vertices,
                wake_direction=self._wake_direction,
                vortex_core_radius=self.vortex_core_radius,
                solid_core_radius=solid_core_radius,
            )

        def mirror(vertices, height):
            return np.stack(
                [vertices[:, 0], vertices[:, 1], 2 * height - vertices[:, 2]], axis=1
            )

        influences = compute(left_vertices, right_vertices)
        if self.ground_effect:
            influences = influences - compute(
                *[
                    mirror(vertices, self.ground_effect_height)
                    for vertices in (left_vertices, right_vertices)
                ]
            )
        if self.free_surface_height is not None:
            influences = influences + compute(
                *[
                    mirror(vertices, self.free_surface_height)
                    for vertices in (left_vertices, right_vertices)
                ]
            )

        return influences * joints[wing_indices, :][:, wing_indices]

    def _compute_influences_on_panels(
        self, points: np.ndarray, mach: float
    ) -> list[np.ndarray]:
        """
        The same as `_compute_influences()`, at one point of each panel. This includes the vortex cores from
        `_get_vortex_cores()`, and a solid core of the bound vortices.

        The bound vortices of two wings may cross, such as at the root of a fin. So a point next to a bound vortex of
        another wing should not feel a line vortex either. Here, the radius of the core is the distance from the
        collocation point of the panel to its own bound vortex or to that of the next panel, if this is closer, and at
        most that for the trailing vortices. So nothing changes for the bound vortices of the same wing.

        For a Mach number that is a number, the influences are kept while `run_with_stability_derivatives()` runs, for
        its runs at changed operating points.
        """
        key = (id(points), mach)
        kept = self._influences is not None and type(mach) in (float, int, np.float64)
        if kept and key in self._influences:
            return self._influences[key]
        distances = np.linalg.norm(
            np.cross(
                self.collocation_points - self.vortex_centers, self.vortex_bound_leg
            ),
            axis=1,
        ) / np.linalg.norm(self.vortex_bound_leg, axis=1)
        x = self.chordwise_spacing_function(0, 1, self.chordwise_resolution + 1)
        lengths = np.diff(x)  # Of the panels
        next_lengths = np.append(lengths[1:], lengths[-1])
        ratios = np.minimum((1 + next_lengths / lengths) / 2, 1)
        n_strips = len(self._wing_indices) // self.chordwise_resolution
        # On a tapered wing, bound vortices are not quite parallel, so take a little less.
        distances = 0.95 * distances * np.tile(ratios, n_strips)

        cores = self._get_vortex_cores(self._wing_indices, self.vortex_bound_leg)
        cores["bound_solid_core_radius"] = np.minimum(
            tall(distances), cores["solid_core_radius"]
        )
        influences = self._compute_influences(points, mach, cores)
        if kept:
            self._influences[key] = influences
        return influences

    def _compute_influences(
        self,
        points: np.ndarray,
        mach: float,
        vortex_cores: dict[str, float | np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        """
        Compute the velocities that each horseshoe vortex induces at some points, per unit strength.

        Parameters
        ----------
        points : np.ndarray
            A Mx3 array of points, in geometry axes [m].
        mach : float
            The Mach number of the freestream [-].
        vortex_cores : dict[str, float | np.ndarray] | None
            The arguments of `calculate_induced_velocity_horseshoe()` that set the vortex cores. By default, only the
            `vortex_core_radius` of the analysis.

        Returns
        -------
        list[np.ndarray]
            The components of the velocity, in geometry axes [m/s per m^2/s]. Each is an M x N array,
            for N vortices.
        """
        # The disturbance potential phi follows the Prandtl-Glauert equation, B^2 phi_xx + phi_yy +
        # phi_zz = 0, with B^2 = 1 - mach^2. In the coordinates (x / B, y, z), this is Laplace's
        # equation, whose solutions we know. So stretch the flow field in x, and then divide
        # u = phi_x by B. (See Drela, "Flight Vehicle Aerodynamics", 2014, Chapter 8. AVL does the
        # same.)
        if not np.is_symbolic(mach) and mach >= 1:
            raise ValueError(
                f"VortexLatticeMethod can't analyze supersonic flow, but the Mach number is {mach:.3g}."
            )
        B = np.sqrt(1 - mach**2)
        wake = self._wake_direction * np.array([1 / B, 1, 1])
        wake = wake / np.linalg.norm(wake)

        cores = vortex_cores or dict(vortex_core_radius=self.vortex_core_radius)

        def compute_rows(z, rows):
            u, v, w = calculate_induced_velocity_horseshoe(
                x_field=tall(points[rows, 0]) / B,
                y_field=tall(points[rows, 1]),
                z_field=tall(z[rows]),
                x_left=wide(self.left_vortex_vertices[:, 0]) / B,
                y_left=wide(self.left_vortex_vertices[:, 1]),
                z_left=wide(self.left_vortex_vertices[:, 2]),
                x_right=wide(self.right_vortex_vertices[:, 0]) / B,
                y_right=wide(self.right_vortex_vertices[:, 1]),
                z_right=wide(self.right_vortex_vertices[:, 2]),
                trailing_vortex_direction=wake,
                gamma=1.0,
                **{
                    name: radius[rows, :] if len(np.shape(radius)) == 2 else radius
                    for name, radius in cores.items()
                },
            )
            return u / B, v, w

        def compute(z):
            left, right = self.left_vortex_vertices, self.right_vortex_vertices
            inputs = [z, points, left, right, mach, *cores.values()]
            if np._is_symbolic(inputs, recursive=True):
                return compute_rows(z, slice(None))
            # In blocks that fit into the processor's cache, this takes about half the time
            n_rows = max(1, 20_000 // len(left))
            blocks = [
                compute_rows(z, slice(i, i + n_rows))
                for i in range(0, len(points), n_rows)
            ]
            return [np.concatenate(component) for component in zip(*blocks)]

        u, v, w = compute(points[:, 2])

        ### Add the image of the airplane on the other side of the ground or the water surface
        # The image induces the mirrored velocity of what the airplane induces at the mirrored point.
        if self.ground_effect:  # On the plane, w cancels: no flow through the ground
            u_image, v_image, w_image = compute(
                2 * self.ground_effect_height - points[:, 2]
            )
            return [u + u_image, v + v_image, w - w_image]
        if self.free_surface_height is not None:
            # On the plane, u cancels: by Bernoulli's equation for small disturbances, the pressure
            # is constant. (The image has the opposite sign of that of the ground.)
            u_image, v_image, w_image = compute(
                2 * self.free_surface_height - points[:, 2]
            )
            return [u - u_image, v - v_image, w + w_image]

        return [u, v, w]

    def _save_solution(
        self, solution: tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]
    ) -> dict[str, Any]:
        """
        Save the solution at `op_point` to the instance, and compute the total loads.

        Takes one element of the output of `_solve()`, and returns the output of `run()`.
        """
        vortex_strengths, forces, moments = solution

        if self.include_profile_drag:
            profile_forces, profile_moments = self._compute_profile_drag(forces)
            forces = [a + b for a, b in zip(forces, profile_forces)]
            moments = [a + b for a, b in zip(moments, profile_moments)]

        # Vectors are arrays of [x, y, z]. For a vectorized operating point, they are lists of the
        # three components, which are arrays.
        vectorized = _is_vectorized(self.op_point)

        def pack(vectors):
            return vectors if vectorized else np.concatenate(vectors, axis=1)

        self.vortex_strengths = (
            vortex_strengths if vectorized else vortex_strengths[:, 0]
        )
        self.steady_freestream_direction, self.steady_freestream_velocity = [
            (list if vectorized else np.array)(
                self.op_point.convert_axes(
                    -speed, 0, 0, from_axes="wind", to_axes="geometry"
                )
            )
            for speed in (1, self.op_point.velocity)
        ]  # Direction the wind is GOING TO, in geometry axes coordinates
        self.freestream_velocities = pack(
            _compute_freestream_velocities(
                self.op_point,
                np.add(self.collocation_points, -wide(np.array(self.xyz_ref))),
            )
        )  # The freestream velocity at each panel's collocation point
        self.forces_geometry = pack(forces)
        self.moments_geometry = pack(moments)

        # Calculate total forces and moments
        def total(vectors):
            if vectorized:
                return [np.reshape(np.sum(x, axis=0), -1) for x in vectors]
            return np.sum(vectors, axis=0)

        force_geometry = total(self.forces_geometry)
        moment_geometry = total(self.moments_geometry)

        force_body = self.op_point.convert_axes(
            force_geometry[0],
            force_geometry[1],
            force_geometry[2],
            from_axes="geometry",
            to_axes="body",
        )
        force_wind = self.op_point.convert_axes(
            force_body[0],
            force_body[1],
            force_body[2],
            from_axes="body",
            to_axes="wind",
        )
        moment_body = self.op_point.convert_axes(
            moment_geometry[0],
            moment_geometry[1],
            moment_geometry[2],
            from_axes="geometry",
            to_axes="body",
        )
        moment_wind = self.op_point.convert_axes(
            moment_body[0],
            moment_body[1],
            moment_body[2],
            from_axes="body",
            to_axes="wind",
        )

        ### Save things to the instance for later access
        self.force_geometry = force_geometry
        self.force_body = force_body
        self.force_wind = force_wind
        self.moment_geometry = moment_geometry
        self.moment_body = moment_body
        self.moment_wind = moment_wind

        # Calculate dimensional forces
        L = -force_wind[2]
        D = -force_wind[0]
        Y = force_wind[1]
        l_b = moment_body[0]
        m_b = moment_body[1]
        n_b = moment_body[2]

        # Calculate nondimensional forces
        q = self.op_point.dynamic_pressure()
        s_ref = self.airplane.s_ref
        b_ref = self.airplane.b_ref
        c_ref = self.airplane.c_ref
        CL = L / q / s_ref
        CD = D / q / s_ref
        CY = Y / q / s_ref
        Cl = l_b / q / s_ref / b_ref
        Cm = m_b / q / s_ref / c_ref
        Cn = n_b / q / s_ref / b_ref

        results = {
            "F_g": force_geometry,
            "F_b": force_body,
            "F_w": force_wind,
            "M_g": moment_geometry,
            "M_b": moment_body,
            "M_w": moment_wind,
            "L": L,
            "D": D,
            "Y": Y,
            "l_b": l_b,
            "m_b": m_b,
            "n_b": n_b,
            "CL": CL,
            "CD": CD,
            "CY": CY,
            "Cl": Cl,
            "Cm": Cm,
            "Cn": Cn,
        }
        if self.include_profile_drag:
            profile_force = total(pack(profile_forces))
            results["D_profile"] = -self.op_point.convert_axes(
                profile_force[0],
                profile_force[1],
                profile_force[2],
                from_axes="geometry",
                to_axes="wind",
            )[0]
            results["D_induced"] = D - results["D_profile"]
        for key in _VECTORS:  # Which warn where AeroSandbox 5.0 differs, see `_Vector`
            results[key] = _vector(results[key])
        return results

    def _half_panel_spacing_function(self, start: float, stop: float, num: int):
        """
        Space points as `chordwise_spacing_function` does, with one more in the middle of each panel.
        """
        x = self.chordwise_spacing_function(start, stop, (num + 1) // 2)
        middles = (x[1:] + x[:-1]) / 2
        return np.concatenate([np.stack([x[:-1], middles], axis=1).reshape(-1), x[-1:]])

    def _compute_control_surface_deflections(self, wing: Wing) -> np.ndarray:
        """
        Compute the control surface deflection of each panel of a wing.

        A panel that the hinge line crosses gets the deflection times the fraction of its chord
        that lies on the control surface (as in AVL), so results vary continuously with
        `ControlSurface.hinge_point`.

        Parameters
        ----------
        wing : Wing
            The wing, after any spanwise subdivision. As in the other analyses, a control surface
            extends from its cross-section to the next one outboard.

        Returns
        -------
        np.ndarray
            The deflection of each panel [radians], in the face order of
            `Wing.mesh_thin_surface()`.
        """
        x = self.chordwise_spacing_function(0, 1, self.chordwise_resolution + 1)

        deflections = []
        for side in [1, -1] if wing.symmetric else [1]:  # Right side, then left side
            for i, xsec in enumerate(wing.xsecs[:-1]):
                if not wing._section_has_span(i):
                    continue  # As in `Wing.mesh_thin_surface()`
                strip_deflections = np.zeros(self.chordwise_resolution)
                for surf in xsec.control_surfaces:
                    fraction_on_surface = np.clip(
                        (surf.hinge_point - x[:-1]) / np.diff(x), 0, 1
                    )  # The fraction of each panel that is forward of the hinge line
                    if surf.trailing_edge:
                        fraction_on_surface = 1 - fraction_on_surface
                    sign = 1 if surf.symmetric else side
                    strip_deflections = strip_deflections + (
                        sign * np.radians(surf.deflection_deg) * fraction_on_surface
                    )
                deflections.append(strip_deflections)

        return np.concatenate(deflections)

    def get_induced_velocity_at_points(
        self,
        points: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the induced velocity at a set of points in the flowfield.

        Parameters
        ----------
        points : np.ndarray
            A Nx3 array of points that you would like to know the induced velocities at. Given in
            geometry axes.

        Returns
        -------
        np.ndarray
            A Nx3 of the induced velocity at those points. Given in geometry axes.
        """
        op_point = _get_single_operating_point(
            self.op_point, "The velocity field of VortexLatticeMethod"
        )
        return np.concatenate(
            [
                influence @ tall(self.vortex_strengths)
                for influence in self._compute_influences(points, op_point.mach())
            ],
            axis=1,
        )

    def get_velocity_at_points(self, points: np.ndarray) -> np.ndarray:
        """
        Compute the velocity at a set of points in the flowfield.

        Parameters
        ----------
        points : np.ndarray
            A Nx3 array of points that you would like to know the velocities at. Given in
            geometry axes.

        Returns
        -------
        np.ndarray
            A Nx3 of the velocity at those points. Given in geometry axes.
        """
        V_induced = self.get_induced_velocity_at_points(points)

        freestream_velocities = np.concatenate(
            _compute_freestream_velocities(
                self.op_point, np.add(points, -wide(np.array(self.xyz_ref)))
            ),
            axis=1,
        )

        V = V_induced + freestream_velocities
        return V

    def calculate_streamlines(
        self,
        seed_points: np.ndarray | None = None,
        n_steps: int = 300,
        length: float | None = None,
    ) -> np.ndarray:
        """
        Compute streamlines, starting at specific seed points.

        After running this function, a new instance variable `VortexLatticeFilaments.streamlines`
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

            Result is also saved as an instance variable, VortexLatticeMethod.streamlines.
        """
        if self.verbose:
            print("Calculating streamlines...")
        if length is None:
            length = self.airplane.c_ref * 5
        if seed_points is None:
            left_TE_vertices = self.back_left_vertices[
                self.is_trailing_edge.astype(bool)
            ]
            right_TE_vertices = self.back_right_vertices[
                self.is_trailing_edge.astype(bool)
            ]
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
        _get_single_operating_point(self.op_point, "VortexLatticeMethod.draw()")

        if show_kwargs is None:
            show_kwargs = {}

        if c is None:
            c = np.reshape(self.vortex_strengths, -1)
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
            plotter.title = "ASB VortexLatticeMethod"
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


if __name__ == "__main__":
    ### Import Vanilla Airplane
    import aerosandbox as asb

    from pathlib import Path

    geometry_folder = Path(__file__).parent / "test_aero_3D" / "geometries"

    import sys

    sys.path.insert(0, str(geometry_folder))

    from vanilla import airplane as vanilla

    ### Do the AVL run
    vlm = VortexLatticeMethod(
        airplane=vanilla,
        op_point=asb.OperatingPoint(
            atmosphere=asb.Atmosphere(altitude=0),
            velocity=10,
            alpha_deg=0,
            beta_deg=0,
            p=0,
            q=0,
            r=0,
        ),
        spanwise_resolution=12,
        chordwise_resolution=12,
    )

    res = vlm.run()

    for k, v in res.items():
        print(f"{str(k).rjust(10)} : {v}")
