from aerosandbox._optional_packages import optional_package
import aerosandbox.numpy as np
from aerosandbox import ExplicitAnalysis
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
    _get_single_operating_point,
    _is_vectorized,
)
from aerosandbox.aerodynamics.aero_3D.spanwise_loads import _SpanwiseLoads
from itertools import pairwise
from typing import Any, Callable
import copy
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


class VortexLatticeMethod(_SpanwiseLoads, ExplicitAnalysis):
    """
    An explicit (linear) vortex-lattice-method aerodynamics analysis.

    It gives the lift, induced drag and moments of all wings, with their influence on each other, such
    as the downwash of the wing on the tail. It also models control surfaces, rotation rates, ground
    effect, and, with `include_profile_drag=True`, profile drag. It takes arrays of operating points,
    and can be used inside an optimization.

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
    >>>         alpha=5, # deg
    >>>         beta=4, # deg
    >>>         p=0.01, # rad/sec
    >>>         q=0.02, # rad/sec
    >>>         r=0.03, # rad/sec
    >>>     )
    >>> )
    >>> aero_data = analysis.run()
    >>> loads = analysis.get_spanwise_loads(wing=my_airplane.wings[0])
    >>> analysis.draw()
    """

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
            The moment reference point, in geometry axes. Defaults to `airplane.xyz_ref`.
        run_symmetric_if_possible : bool
            If this flag is True and the problem formulation is XZ-symmetric, the solver will
            attempt to exploit the symmetry. This results in roughly half the number of governing
            equations.
        verbose : bool
            If True, prints progress messages during the analysis.
        spanwise_resolution : int
            The number of spanwise panels that each wing section is subdivided into.
        spanwise_spacing_function : Callable[[float, float, int], np.ndarray]
            A function (e.g., `np.linspace` or `np.cosspace`) that determines how the spanwise
            panels are spaced within each wing section.

            If you use a `spanwise_resolution` of more than about 10 for a swept wing, use
            `np.linspace`. Where the sweep changes, such as at the center, strips that are much
            narrower than the chordwise panels get a wrong lift: too much with forward sweep, and
            too little with backward sweep. `np.cosspace` makes such strips, and the error grows
            with the resolution. For 35 degrees of sweep and an aspect ratio of 8.6, the lift
            of the center strip is right within 2% with 10 cosine-spaced strips, but 7% too low with
            50, and the induced drag of the whole wing is 5% too high. AVL does the same.
            (The stall margin of `get_spanwise_loads()` is an average, so narrow strips do no harm.)
        chordwise_resolution : int
            The number of chordwise panels that each wing is subdivided into.
        chordwise_spacing_function : Callable[[float, float, int], np.ndarray]
            A function (e.g., `np.linspace` or `np.cosspace`) that determines how the chordwise
            panels are spaced.
        vortex_core_radius : float
            The regularization radius of each vortex core [m].
        align_trailing_vortices_with_wind : bool
            If True, trailing vortex legs are aligned with the freestream direction; if False,
            they extend in the +x (geometry axes) direction.
        ground_effect : bool
            If True, models ground effect, as `asb.AVL` does: with a mirror image of the airplane
            below the ground.
        ground_effect_height : float | None
            The z-location of the ground, in geometry axes [m]. For example, use -3 if the origin of
            the airplane's geometry is 3 meters above the ground. Needed if `ground_effect` is True.
            The ground is parallel to the x-y plane of the geometry axes at any angle of
            attack. So if the tail of a pitched airplane comes much closer to the ground, pitch the
            geometry instead of changing `alpha`.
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
            as the S1223, this drag is off by up to about 35% at Reynolds numbers of 2e5 to 7e5, and by
            much more below. By default, the drag is only the induced drag.
        """
        super().__init__()

        ### Set defaults
        if xyz_ref is None:
            xyz_ref = airplane.xyz_ref

        ### Initialize
        self.airplane = airplane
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

            If the operating point is vectorized (e.g., `alpha=np.linspace(-5, 10, 50)`), each
            quantity is an array, with one value for each operating point. This is much faster than a
            loop, since operating points with the same Mach number share one influence matrix.
        """
        self._make_lattice()
        [solution] = self._solve([self.op_point])
        return self._save_solution(solution)

    def _make_lattice(self) -> None:
        """
        Make the vortex lattice, and save it to the instance.
        """
        if self.verbose:
            print("Meshing...")

        ##### Check for steps in chord or twist that are drawn as a very short section
        # There, vortices come much closer to collocation points than the size of the panels. For steps
        # within these limits, lift and drag agree with those of AVL, which has no trouble with steps,
        # within about 5%.
        for wing in self.airplane.wings:
            for i, (a, b) in enumerate(pairwise(wing.xsecs)):
                shape = [
                    np.linalg.norm(b.xyz_le[1:] - a.xyz_le[1:]),
                    b.xyz_le[0] - a.xyz_le[0],
                    b.xyz_le[0] + b.chord - a.xyz_le[0] - a.chord,
                    b.chord * np.sind(b.twist) - a.chord * np.sind(a.twist),
                ]
                if np.is_casadi_type(shape, recursive=True):
                    continue
                span, shift_of_LE, shift_of_TE, change_by_twist = np.abs(shape)
                if wing._section_has_span(i) and (
                    max(shift_of_LE, shift_of_TE) > 5 * span
                    or change_by_twist > 0.3 * span
                ):
                    warnings.warn(
                        f"The chord or the twist of the wing '{wing.name}' changes within a very short span, so the\n"
                        "results may be badly wrong, most of all the drag. If this is a step in the chord, put its two\n"
                        "cross-sections at the same place along the span. If the twist changes, too, make the\n"
                        "transition longer.",
                        stacklevel=3,
                    )

        ##### Make Panels
        front_left_vertices = []
        back_left_vertices = []
        back_right_vertices = []
        front_right_vertices = []
        middle_left_vertices = []
        middle_right_vertices = []
        is_trailing_edge = []
        control_surface_deflections = []
        self._strips = {}
        self._panels_per_strip = self.chordwise_resolution

        for i, wing in enumerate(self.airplane.wings):
            if self.spanwise_resolution > 1:
                wing = wing.subdivide_sections(
                    ratio=self.spanwise_resolution,
                    spacing_function=self.spanwise_spacing_function,
                )

            self._add_strips(i, wing)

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
        # As in AVL, the lattice lies on the flat surface between the leading and the trailing edge,
        # and the camber and the control surfaces only turn the normal vectors. This is the standard
        # linearization for thin wings. (On the camber line itself, vortices of neighboring strips lie
        # at different heights where the chord changes quickly, which gives wild results.)
        x = self.chordwise_spacing_function(0, 1, self.chordwise_resolution + 1)
        n_strips = len(is_trailing_edge) // self.chordwise_resolution
        strip = np.repeat(np.arange(n_strips), self.chordwise_resolution)
        first_panels = strip * self.chordwise_resolution
        last_panels = first_panels + self.chordwise_resolution - 1

        def get_points(panel_fraction, front_vertices, back_vertices):
            """Get a point on the left or right edge of each panel, at a fraction of its chord."""
            x_over_c = np.tile(
                (1 - panel_fraction) * x[:-1] + panel_fraction * x[1:], n_strips
            )
            leading_edge = front_vertices[first_panels, :]
            trailing_edge = back_vertices[last_panels, :]
            return leading_edge + tall(x_over_c) * (trailing_edge - leading_edge)

        left_vertices = (front_left_vertices, back_left_vertices)
        right_vertices = (front_right_vertices, back_right_vertices)

        left_vortex_vertices = get_points(0.25, *left_vertices)
        right_vortex_vertices = get_points(0.25, *right_vertices)
        vortex_centers = (left_vortex_vertices + right_vortex_vertices) / 2
        vortex_bound_leg = right_vortex_vertices - left_vortex_vertices

        left_collocation_points = get_points(0.75, *left_vertices)
        right_collocation_points = get_points(0.75, *right_vertices)
        collocation_points = (left_collocation_points + right_collocation_points) / 2

        spanwise_directions = right_collocation_points - left_collocation_points

        ### Compute the normal vectors
        # The flow is tangent to the camber line at the collocation point, at 3/4 of the panel's
        # chord. This is the middle of the rear half of the panel, so use the slope of that half.
        # (With the slope of the whole panel, N chordwise panels would lose 1/N of the camber lift.)
        aft_directions = (back_left_vertices + back_right_vertices) - (
            middle_left_vertices + middle_right_vertices
        )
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

        ### Check that the wings are on the right side of the ground or the water surface
        def is_any_above(z1, z2):
            difference = z1 - z2
            return not np.is_casadi_type(difference) and np.any(difference >= 0)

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
        freestream_influences = np.concatenate(
            [
                sum(
                    np.multiply(velocity, normal)
                    for velocity, normal in zip(
                        _compute_freestream_velocities(
                            op_point,
                            np.add(
                                self.collocation_points, -wide(np.array(self.xyz_ref))
                            ),
                        ),
                        normals,
                    )
                )
                for op_point in op_points
            ],
            axis=1,
        )

        ##### Calculate Vortex Strengths
        # Columns of `freestream_influences` with the same Mach number share one influence matrix.
        n_columns = freestream_influences.shape[1]
        n_points = n_columns // len(op_points)
        machs = op_points[0].mach()
        if np.length(machs) == 1:
            groups = [(np.reshape(machs, -1)[0], np.arange(n_columns))]
        elif np.is_casadi_type(machs):
            groups = [
                (machs[i], np.arange(i, n_columns, n_points)) for i in range(n_points)
            ]
        else:
            groups = [
                (mach, np.flatnonzero(np.tile(machs == mach, len(op_points))))
                for mach in np.unique(machs)
            ]

        solutions = []
        for mach, columns in groups:
            if self.verbose:
                print("Calculating the collocation influence matrix...")
            AIC = sum(
                influence * normal
                for influence, normal in zip(
                    self._compute_influences(
                        self.collocation_points, op_points[0], mach
                    ),
                    normals,
                )
            )

            if self.verbose:
                print("Calculating vortex strengths...")
            strengths = np.linalg.solve(AIC, -freestream_influences[:, columns])

            # Calculate the induced velocity at the center of each bound leg
            induced_velocities = [
                influence @ strengths
                for influence in self._compute_influences(
                    self.vortex_centers, op_points[0], mach
                )
            ]
            solutions.append([strengths, *induced_velocities])

        # Put the columns back in order
        order = np.argsort(np.concatenate([columns for _, columns in groups]))
        vortex_strengths, *induced_velocities = [
            np.concatenate(quantity, axis=1)[:, order] for quantity in zip(*solutions)
        ]

        ##### Calculate forces
        ### Calculate Near-Field Forces and Moments
        # Governing Equation: The force on a straight, small vortex filament is F = rho * cross(V, l) * gamma,
        # where rho is density, V is the velocity vector, cross() is the cross product operator,
        # l is the vector of the filament itself, and gamma is the circulation.

        if self.verbose:
            print("Calculating forces on each panel...")

        n_panels = len(self.is_trailing_edge)
        trailing_edge_panels = (  # For each panel, the last one of its chordwise strip
            np.arange(n_panels) // self.chordwise_resolution + 1
        ) * self.chordwise_resolution - 1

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
                velocities=[
                    freestream + induced[:, start:stop]
                    for freestream, induced in zip(
                        _compute_freestream_velocities(
                            op_point,
                            np.add(self.vortex_centers, -wide(np.array(self.xyz_ref))),
                        ),
                        induced_velocities,
                    )
                ],
            )

            # Add the loads on the chordwise legs, which run from the bound legs to the trailing edge
            leg_forces, leg_moments = _compute_chordwise_leg_loads(
                op_point=op_point,
                xyz_ref=self.xyz_ref,
                left_vortex_vertices=self.left_vortex_vertices,
                right_vortex_vertices=self.right_vortex_vertices,
                left_trailing_edge_vertices=self.back_left_vertices[
                    trailing_edge_panels, :
                ],
                right_trailing_edge_vertices=self.back_right_vertices[
                    trailing_edge_panels, :
                ],
                vortex_strengths=strengths,
            )

            solutions.append(
                (
                    strengths,
                    [bound + leg for bound, leg in zip(bound_forces, leg_forces)],
                    [bound + leg for bound, leg in zip(bound_moments, leg_moments)],
                )
            )

        return solutions

    def _compute_influences(
        self, points: np.ndarray, op_point: OperatingPoint, mach: float
    ) -> list[np.ndarray]:
        """
        Compute the velocities that each horseshoe vortex induces at some points, per unit strength.

        Parameters
        ----------
        points : np.ndarray
            A Mx3 array of points, in geometry axes [m].
        op_point : OperatingPoint
            The operating point. Only used if the trailing vortices are aligned with the wind.
        mach : float
            The Mach number of the freestream [-].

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
        if not np.is_casadi_type(mach) and mach >= 1:
            raise ValueError(
                f"VortexLatticeMethod can't analyze supersonic flow, but the Mach number is {mach:.3g}."
            )
        B = np.sqrt(1 - mach**2)

        if self.align_trailing_vortices_with_wind:
            op_point = _get_single_operating_point(
                op_point,
                "With `align_trailing_vortices_with_wind=True`, VortexLatticeMethod",
            )
            wake = op_point.compute_freestream_direction_geometry_axes()
            wake = np.array([wake[0] / B, wake[1], wake[2]])
            wake = wake / np.linalg.norm(wake)
        else:
            wake = np.array([1, 0, 0])

        def compute(z):
            u, v, w = calculate_induced_velocity_horseshoe(
                x_field=tall(points[:, 0]) / B,
                y_field=tall(points[:, 1]),
                z_field=tall(z),
                x_left=wide(self.left_vortex_vertices[:, 0]) / B,
                y_left=wide(self.left_vortex_vertices[:, 1]),
                z_left=wide(self.left_vortex_vertices[:, 2]),
                x_right=wide(self.right_vortex_vertices[:, 0]) / B,
                y_right=wide(self.right_vortex_vertices[:, 1]),
                z_right=wide(self.right_vortex_vertices[:, 2]),
                trailing_vortex_direction=wake,
                gamma=1.0,
                vortex_core_radius=self.vortex_core_radius,
            )
            return u / B, v, w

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
                        sign * np.radians(surf.deflection) * fraction_on_surface
                    )
                deflections.append(strip_deflections)

        return np.concatenate(deflections)

    def run_with_stability_derivatives(
        self,
        alpha=True,
        beta=True,
        p=True,
        q=True,
        r=True,
    ):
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

            Along with additional keys, depending on the value of the `alpha`, `beta`, `p`, `q`,
            and `r` arguments. For example, if `alpha=True`, then the following additional keys
            will be present:

                - 'CLa', the lift coefficient derivative with respect to alpha [1/rad]
                - 'CDa', the drag coefficient derivative with respect to alpha [1/rad]
                - 'CYa', the sideforce coefficient derivative with respect to alpha [1/rad]
                - 'Cla', the rolling moment coefficient derivative with respect to alpha [1/rad]
                - 'Cma', the pitching moment coefficient derivative with respect to alpha [1/rad]
                - 'Cna', the yawing moment coefficient derivative with respect to alpha [1/rad]
                - 'x_np', the neutral point location in the x direction [m]

            Nondimensional values are nondimensionalized using reference values in the
            VortexLatticeMethod.airplane object.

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

        abbreviations = {
            "alpha": "a",
            "beta": "b",
            "p": "p",
            "q": "q",
            "r": "r",
        }
        finite_difference_amounts = {
            "alpha": 0.001,
            "beta": 0.001,
            "p": 0.001 * (2 * self.op_point.velocity) / self.airplane.b_ref,
            "q": 0.001 * (2 * self.op_point.velocity) / self.airplane.c_ref,
            "r": 0.001 * (2 * self.op_point.velocity) / self.airplane.b_ref,
        }
        scaling_factors = {
            "alpha": np.degrees(1),
            "beta": np.degrees(1),
            "p": (2 * self.op_point.velocity) / self.airplane.b_ref,
            "q": (2 * self.op_point.velocity) / self.airplane.c_ref,
            "r": (2 * self.op_point.velocity) / self.airplane.b_ref,
        }

        # Make a copy of the operating point for each derivative, incremented by the finite difference
        # amount along the variable of differentiation.
        incremented_op_points = {}
        for name in abbreviations:
            if do_analysis[name]:
                op_point = copy.copy(self.op_point)
                setattr(
                    op_point,
                    name,
                    getattr(op_point, name) + finite_difference_amounts[name],
                )
                incremented_op_points[name] = op_point

        # Solve for all operating points together, since they share one influence matrix. (If the
        # trailing vortices follow the wind, they don't.)
        self._make_lattice()
        op_points = [self.op_point, *incremented_op_points.values()]
        if self.align_trailing_vortices_with_wind:
            solutions = [self._solve([op_point])[0] for op_point in op_points]
        else:
            solutions = self._solve(op_points)

        # Compute the point analysis, which returns a dictionary that we will later add key:value pairs to.
        run_base = self._save_solution(solutions[0])

        # Note for the loops below: here, "derivative numerator" and "... denominator" refer to the quantity being
        # differentiated and the variable of differentiation, respectively. In other words, in the expression df/dx,
        # the "numerator" is f, and the "denominator" is x. I realize that this would make a mathematician cry (as a
        # partial derivative is not a fraction), but the reality is that there seems to be no commonly-accepted name
        # for these terms. (Curiously, this contrasts with integration, where there is an "integrand" and a "variable
        # of integration".)

        for (derivative_denominator, incremented_op_point), solution in zip(
            incremented_op_points.items(), solutions[1:]
        ):
            vlm_incremented = copy.copy(self)
            vlm_incremented.op_point = incremented_op_point
            run_incremented = vlm_incremented._save_solution(solution)

            for derivative_numerator in [
                "CL",
                "CD",
                "CY",
                "Cl",
                "Cm",
                "Cn",
            ]:
                derivative_name = (
                    derivative_numerator + abbreviations[derivative_denominator]
                )  # Gives "CLa"
                run_base[derivative_name] = (
                    (  # Finite-difference out the derivatives
                        run_incremented[derivative_numerator]
                        - run_base[derivative_numerator]
                    )
                    / finite_difference_amounts[derivative_denominator]
                    * scaling_factors[derivative_denominator]
                )

            ### Try to compute and append neutral point, if possible
            if derivative_denominator == "alpha":
                CLa = np.where(  # Guard against divide-by-zero for degenerate configurations
                    run_base["CLa"] == 0,
                    np.nan,
                    run_base["CLa"],
                )
                run_base["x_np"] = self.xyz_ref[0] - (
                    run_base["Cma"] * (self.airplane.c_ref / CLa)
                )
            if derivative_denominator == "beta":
                CYb = np.where(  # Guard against divide-by-zero for degenerate configurations
                    run_base["CYb"] == 0,
                    np.nan,
                    run_base["CYb"],
                )
                run_base["x_np_lateral"] = self.xyz_ref[0] - (
                    run_base["Cnb"] * (self.airplane.b_ref / CYb)
                )

        return run_base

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
                for influence in self._compute_influences(
                    points, op_point, op_point.mach()
                )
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
            alpha=0,
            beta=0,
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
