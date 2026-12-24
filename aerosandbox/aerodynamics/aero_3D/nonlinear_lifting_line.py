from aerosandbox._optional_packages import optional_package
from aerosandbox import ImplicitAnalysis, Opti
from aerosandbox.common import _float_results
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
    _get_points_on_strip,
    _get_single_operating_point,
)
from aerosandbox.aerodynamics.aero_3D.spanwise_loads import _SpanwiseLoads
from aerosandbox.aerodynamics.aero_3D.lifting_line import LiftingLine
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _StabilityDerivatives,
)
from aerosandbox.aerodynamics.aero_3D.sweep_theory import (
    _compute_forward_directions,
    _get_positions_along_wings,
    _get_swept_section_aerodynamics,
    _straighten_lifting_line,
)
from aerosandbox.aerodynamics.aero_3D.singularities.point_source import (
    calculate_induced_velocity_point_source,
)
import aerosandbox.numpy as np
import warnings
from typing import Any, Callable, TYPE_CHECKING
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


class NonlinearLiftingLine(_SpanwiseLoads, _StabilityDerivatives, ImplicitAnalysis):
    """
    An implicit aerodynamics analysis based on lifting line theory.

    Includes modifications for nonzero sweep and dihedral + multiple wings.

    Nonlinear, and includes viscous effects based on 2D data: profile drag, wave drag, and stall, also
    with control surfaces and rotation rates. Fuselages and propulsors are left out.

    It takes one operating point at a time: use `AeroBuildup` or `VortexLatticeMethod` for arrays.

    The sections of a swept wing follow simple sweep theory. At small angles of attack, the lift is usually
    a little higher than that of `VortexLatticeMethod`: by up to about 10% for aspect ratios of 6 or more,
    also with up to 60 degrees of sweep or strakes, and more for low aspect ratios (see `LiftingLine`). The
    lift of the vortices over a sharp, highly swept leading edge is not included. At rounded wing tips that curve
    back, such as with a straight trailing edge, the solver may find no solution. Use `LiftingLine` there.

    Examples
    --------
    >>> analysis = asb.NonlinearLiftingLine(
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

    @ImplicitAnalysis.initialize
    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: list[float] | None = None,
        run_symmetric_if_possible: bool = False,
        verbose: bool = False,
        spanwise_resolution: int = 8,
        spanwise_spacing_function: Callable[
            [float, float, int], np.ndarray
        ] = np.cosspace,
        vortex_core_radius: float | None = None,
        align_trailing_vortices_with_wind: bool = False,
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
            The moment reference point, in geometry axes. Defaults to `airplane.xyz_ref`.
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
        opti
            An asb.Opti environment.

            If provided, adds the governing equations to that instance. Does not solve the
            equations (you need to call `sol = opti.solve()` to do that).

            If not provided, creates and solves the governing equations in a new instance.
        """
        super().__init__()

        ### Initialize

        if xyz_ref is None:
            xyz_ref = airplane.xyz_ref

        self.airplane = airplane
        self.op_point = op_point
        self.xyz_ref = xyz_ref
        self.verbose = verbose
        self.spanwise_resolution = spanwise_resolution
        self.spanwise_spacing_function = spanwise_spacing_function
        self.vortex_core_radius = vortex_core_radius
        self.align_trailing_vortices_with_wind = align_trailing_vortices_with_wind

        ### Determine whether you should run the problem as symmetric
        self.run_symmetric = False
        if run_symmetric_if_possible:
            raise NotImplementedError("LL with symmetry detection not yet implemented!")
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

    def run(self, solve: bool = True) -> dict[str, Any]:
        """
        Compute the aerodynamic forces.

        Parameters
        ----------
        solve : bool
            If True (default), NonlinearLiftingLine acts as a standalone solver, and the
            governing equations are solved here. If False, the governing-equation residuals are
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
            - 'l_b', the rolling moment, in body axes [Nm]. Positive is roll-right.
            - 'm_b', the pitching moment, in body axes [Nm]. Positive is pitch-up.
            - 'n_b', the yawing moment, in body axes [Nm]. Positive is nose-right.
            - 'CL', the lift coefficient [-]. Definitionally, this is in wind axes.
            - 'CY', the sideforce coefficient [-]. This is in wind axes.
            - 'CD', the drag coefficient [-]. Definitionally, this is in wind axes.
            - 'CDi' the induced drag coefficient
            - 'CDp' the profile drag coefficient
            - 'Cl', the rolling coefficient [-], in body axes
            - 'Cm', the pitching coefficient [-], in body axes
            - 'Cn', the yawing coefficient [-], in body axes

            Nondimensional values are nondimensionalized using reference values in the
            NonlinearLiftingLine.airplane object.
        """

        self.op_point = _get_single_operating_point(
            self.op_point, "NonlinearLiftingLine"
        )

        self.solve = solve  # is it is True (default), NL_lifting_line is a standalone solver. If False, it
        # is expected to constrain the residuals to zero in the outer optimization problem
        if self.solve and not self.opti_provided:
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
        self._clear_strips()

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
        self.wake_direction = (
            self.op_point.compute_freestream_direction_geometry_axes()
            if self.align_trailing_vortices_with_wind
            else np.array([1, 0, 0])
        )
        strip_centers = tall(self._get_strip_centers())

        def get_center(left_points, right_points):
            """Get the point between two others where the flow counts."""
            return left_points + strip_centers * (right_points - left_points)

        def get_points(x_over_c):
            """Get points on the left and right edges of the strips, at a fraction of the chord."""
            return [
                _get_points_on_strip(x_over_c, front, back, self.wake_direction)
                for front, back in (
                    (front_left_vertices, back_left_vertices),
                    (front_right_vertices, back_right_vertices),
                )
            ]

        left_vortex_vertices, right_vortex_vertices = get_points(0.25)
        left_wake_vertices, right_wake_vertices = get_points(1)
        vortex_centers = get_center(left_vortex_vertices, right_vortex_vertices)
        vortex_bound_leg = right_vortex_vertices - left_vortex_vertices
        vortex_bound_leg_norm = np.linalg.norm(vortex_bound_leg, axis=1)
        chord_vectors = get_center(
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

        ##### Setup Operating Point
        if self.verbose:
            print("Calculating the freestream influence...")
        steady_freestream_velocity = (
            self.op_point.compute_freestream_velocity_geometry_axes()
        )  # Direction the wind is GOING TO, in geometry axes coordinates
        steady_freestream_direction = steady_freestream_velocity / np.linalg.norm(
            steady_freestream_velocity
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

        ### Save things to the instance for later access
        self.steady_freestream_velocity = steady_freestream_velocity
        self.steady_freestream_direction = steady_freestream_direction
        self.freestream_velocities = freestream_velocities

        ##### Calculate Vortex Strengths
        if self.verbose:
            print("Calculating vortex center strengths...")

        self.n_panels = areas.shape[0]

        # Set up implicit solve (explicit is not possible for general nonlinear problem)
        vortex_strengths = self.opti.variable(init_guess=self._get_initial_guess())
        # scale =self.op_point.velocity) )
        self.vortex_strengths = vortex_strengths

        # Find velocities
        left_vertices_seen, right_vertices_seen = _straighten_lifting_line(
            left_vortex_vertices=left_vortex_vertices,
            right_vortex_vertices=right_vortex_vertices,
            chord_vectors=chord_vectors,
            vortex_centers=vortex_centers,
            positions=positions_along_wings,
            wing_indices=wing_indices,
        )
        influences = calculate_induced_velocity_horseshoe(
            x_field=tall(vortex_centers[:, 0]),
            y_field=tall(vortex_centers[:, 1]),
            z_field=tall(vortex_centers[:, 2]),
            x_left=left_vertices_seen[0],
            y_left=left_vertices_seen[1],
            z_left=left_vertices_seen[2],
            x_right=right_vertices_seen[0],
            y_right=right_vertices_seen[1],
            z_right=right_vertices_seen[2],
            trailing_vortex_direction=self.wake_direction,
            gamma=1.0,
            vortex_core_radius=vortex_core_radius,
            trailing_vortex_core_radius=trailing_vortex_core_radius,
        )  # Velocity [m/s] at each control point (rows) per unit strength of each vortex (columns)

        def get_control_point_velocities(vortex_strengths):
            return freestream_velocities + np.concatenate(
                [influence @ tall(vortex_strengths) for influence in influences],
                axis=1,
            )

        velocities = get_control_point_velocities(vortex_strengths)

        ### Find the flow at each section, in the plane perpendicular to the lifting line
        # Rotation rates curve the flow along the chord. By thin-airfoil theory, the lift is that of
        # the angle of attack at 3/4 of the chord.
        velocity_changes_along_half_chord = (
            self.op_point.compute_rotation_velocity_geometry_axes(chord_vectors / 2)
        )
        V_normal = np.sum(
            (velocities + velocity_changes_along_half_chord) * normal_directions, axis=1
        )
        V_aft = np.sum(velocities * -local_forward_direction, axis=1)
        V_perpendicular = (V_normal**2 + V_aft**2) ** 0.5

        alphas = np.arctan2d(V_normal * cos_sweeps, V_aft)  # Along the chord
        machs = V_perpendicular / self.op_point.atmosphere.speed_of_sound()
        Res = V_perpendicular * chords / self.op_point.atmosphere.kinematic_viscosity()

        aero = _get_swept_section_aerodynamics(
            _AirfoilStack(airfoils),
            alphas=alphas,
            cos_sweeps=cos_sweeps,
            Re=Res,
            mach=machs,
            control_surfaces=_stack_control_surfaces(control_surfaces),
        )
        CLs = aero["CL"]
        CDs = aero["CD"]
        CMs = aero["CM"]

        self.CLs = CLs
        self.CDs = CDs
        self.CMs = CMs
        self.alphas = alphas

        residuals = vortex_strengths * 2 / (V_perpendicular * chords * cos_sweeps) - CLs

        if self.solve:
            self.opti.subject_to([residuals == 0])

            try:
                self.sol = self.opti.solve(
                    verbose=False,
                    max_iter=100,  # Solutions take 3 to 20 steps
                    # Second derivatives don't help to solve equations, and take most of the run time.
                    options={"ipopt.hessian_approximation": "limited-memory"},
                )
            except RuntimeError as e:
                raise RuntimeError(
                    "NonlinearLiftingLine found no solution. This happens past stall, at zero airspeed, and at\n"
                    "rounded wing tips that curve back. `LiftingLine` finds a solution more often. `VortexLatticeMethod`\n"
                    "always has a solution, but does not include stall or profile drag."
                ) from e
            self.vortex_strengths = self.sol(vortex_strengths)
            self.CLs = self.sol(CLs)
            self.CDs = self.sol(CDs)
            self.CMs = self.sol(CMs)
            self.alphas = self.sol(alphas)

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

        if self.solve:
            CDs = self.sol(CDs)
            CMs = self.sol(CMs)
            V_perpendicular = self.sol(V_perpendicular)
            residuals = self.sol(residuals)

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
        CDi = Di / q / s_ref
        CDp = Dp / q / s_ref
        self.CY = Y / q / s_ref
        self.Cl = l_b / q / s_ref / b_ref
        self.Cm = m_b / q / s_ref / c_ref
        self.Cn = n_b / q / s_ref / b_ref

        self.CL_over_CD = np.where(self.CD == 0, 0, np.array(self.CL / self.CD))

        results = {
            "residuals": residuals,
            "F_g": force_total_geometry,
            "F_b": force_total_body,
            "F_w": force_total_wind,
            "M_g": moment_total_geometry,
            "M_b": moment_total_body,
            "M_w": moment_total_wind,
            "L": L,
            "D": D,
            "Y": Y,
            "l_b": l_b,
            "m_b": m_b,
            "n_b": n_b,
            "CL": self.CL,
            "CD": self.CD,
            "CDi": CDi,
            "CDp": CDp,
            "CY": self.CY,
            "CL_over_CD": self.CL_over_CD,
            "Cl": self.Cl,
            "Cm": self.Cm,
            "Cn": self.Cn,
        }
        return _float_results(results)

    def _run_at(
        self, incremented_op_points: dict[str, OperatingPoint]
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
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

        If everything is numeric, this is the solution of `LiftingLine`. From there, the solver needs
        few steps, and also finds solutions near stall. Otherwise, it is zero.
        """
        if self._initial_vortex_strengths is not None:
            return self._initial_vortex_strengths
        if self.solve:
            lifting_line = LiftingLine(
                airplane=self.airplane,
                op_point=self.op_point,
                xyz_ref=self.xyz_ref,
                model_size="medium",
                spanwise_resolution=self.spanwise_resolution,
                spanwise_spacing_function=self.spanwise_spacing_function,
                vortex_core_radius=self.vortex_core_radius,
                align_trailing_vortices_with_wind=self.align_trailing_vortices_with_wind,
            )
            with warnings.catch_warnings():  # It need not converge to be a good guess
                warnings.simplefilter("ignore")
                lifting_line.wing_aerodynamics()
            if not np.is_casadi_type(lifting_line.vortex_strengths):
                return lifting_line.vortex_strengths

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
            x_field=tall(points[:, 0]),
            y_field=tall(points[:, 1]),
            z_field=tall(points[:, 2]),
            x_left=wide(self.left_vortex_vertices[:, 0]),
            y_left=wide(self.left_vortex_vertices[:, 1]),
            z_left=wide(self.left_vortex_vertices[:, 2]),
            x_right=wide(self.right_vortex_vertices[:, 0]),
            y_right=wide(self.right_vortex_vertices[:, 1]),
            z_right=wide(self.right_vortex_vertices[:, 2]),
            trailing_vortex_direction=self.wake_direction,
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
    ### Import Vanilla Airplane
    import aerosandbox as asb

    from pathlib import Path

    geometry_folder = Path(__file__).parent / "test_aero_3D" / "geometries"

    import sys

    sys.path.insert(0, str(geometry_folder))

    from UniqueWing import airplane as vanilla

    ### Do the AVL run
    LL_aeros = NonlinearLiftingLine(
        airplane=vanilla,
        op_point=asb.OperatingPoint(
            atmosphere=asb.Atmosphere(altitude=0),
            velocity=10,
            alpha=5,  # m/s
        ),
        verbose=True,
        spanwise_resolution=5,
    )

    res = LL_aeros.run()

    for k, v in res.items():
        print(f"{str(k).rjust(10)} : {v}")

    # LL_aeros.draw(
    #     c=LL_aeros.CL
    # )
