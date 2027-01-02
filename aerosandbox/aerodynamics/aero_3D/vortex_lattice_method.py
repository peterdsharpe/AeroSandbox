from aerosandbox._optional_packages import optional_package
from aerosandbox._callers import _user_stacklevel
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import PointLike, Scalar
from aerosandbox import ExplicitAnalysis
from aerosandbox.common import _Default, _run_again_if_changed, _runs_on_batches
from aerosandbox.geometry import Airplane, Wing, WingXSec
from aerosandbox.numpy._dispatch import check_at_solution, convert_like, hold
from aerosandbox.geometry._common import stack_attribute
from aerosandbox.performance import OperatingPoint
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    _SheetCore,
    _calculate_induced_velocity_horseshoe,
    _get_reaches,
)
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _DrawBackend,
    _add_velocities,
    _add_velocity_field,
    _arms,
    _check_ground_effect,
    _check_run_symmetric,
    _components,
    _compute_chordwise_leg_loads,
    _compute_filament_loads,
    _compute_freestream_velocities,
    _compute_wake_drag_influences,
    _cross,
    _get_points_on_strip,
    _get_single_operating_point,
    _get_single_reference_point,
    _is_vectorized,
    _wide,
)
from aerosandbox.aerodynamics.aero_3D.spanwise_loads import (
    _EVERY,
    _dot,
    _BoundVortexCores,
    _compute_with_mirror_images,
    _get_closeness,
    _get_gaps,
    _get_sections,
    _SpanwiseLoads,
    _take,
)
from aerosandbox.aerodynamics.aero_3D._results import get_loads
from aerosandbox.aerodynamics.aero_3D._streamlines import _Streamlines
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import _check_sections
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _prepares_airplane,
    _StabilityDerivatives,
)
import functools
from itertools import pairwise
from typing import Any, Callable, Sequence
import warnings
import numpy as onp
import aerosandbox.geometry.mesh_utilities as mesh_utils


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


def _join_panels(values: list) -> np.ndarray:
    """
    Join quantities of panels, such as their deflections: vectors, or for a vector of K points of the batch, K x N
    arrays. If any is one of these, all are, with the vectors the same for each point.
    """
    rows = [x for x in values if np.ndim(x) == 2]
    if rows:
        ones = np.ones((np.shape(rows[0])[0], 1))
        values = [x if np.ndim(x) == 2 else ones * x for x in values]
    return np.concatenate(values, axis=-1)


def _flow_from_behind(analysis_name: str, *values: onp.ndarray) -> str | None:
    """
    For `np._dispatch.check_at_solution()` in `VortexLatticeMethod._solve()`: where the flow at the collocation points
    meets the trailing edge first, with the values of its components u, v and w, each N x K for N panels and K operating
    points, and of the front left, front right, back left and back right corners of the panels, each N x 3. Beyond 5
    degrees from the normal to the chord, as in `sweep_theory._check_flow_along_lifting_lines()`, so that a flow at right
    angles to it, as in a sideslip of 90 degrees, does not count.
    """
    velocities = onp.stack(onp.broadcast_arrays(*values[:3]), axis=-1)  # N x K x 3
    front_left, front_right, back_left, back_right = (onp.asarray(x) for x in values[3:])
    chords = onp.expand_dims(back_left + back_right - front_left - front_right, 1)  # N x 1 x 3
    along = onp.sum(velocities * chords, axis=-1)
    bound = onp.sin(onp.radians(5)) ** 2 * onp.sum(velocities**2, axis=-1) * onp.sum(chords**2, axis=-1)
    behind = (along < 0) & (along**2 > bound)
    if not onp.any(behind):
        return None
    where = f"at {onp.sum(onp.any(behind, axis=1))} of {behind.shape[0]} panels"
    if behind.shape[1] > 1:
        where += f" in {onp.sum(onp.any(behind, axis=0))} of {behind.shape[1]} operating points"
    return (
        f"{analysis_name}: {where}, the air meets the trailing edge first, as beyond 90 degrees of angle of attack or "
        "sideslip, or on the retreating side of a fast rotation. A vortex lattice gives the lift of forward flight there, "
        "of the wrong sign, so its results are wrong. `LiftingLine`, `NonlinearLiftingLine` and `AeroBuildup` model this "
        "flow."
    )


class VortexLatticeMethod(_SpanwiseLoads, _StabilityDerivatives, _Streamlines, ExplicitAnalysis):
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
    Nor does it model air that meets the trailing edges first, as beyond 90 degrees of angle of attack or sideslip, or on
    the retreating side of a fast rotation: there it gives the lift of forward flight, of the wrong sign, and warns.

    Compressibility is included with the Prandtl-Glauert equation, as in AVL. This holds for thin
    wings without shock waves: above a Mach number of about 0.7 (more if the wing is swept), the
    results are too optimistic. Supersonic flow raises an error.

    Control surface deflections tilt the normal vectors of the affected panels about the hinge
    line, as in AVL; the vortex lattice itself stays undeflected. One node of the chordwise spacing moves onto each hinge
    line, deflected or not, so that the results change smoothly as a hinge moves.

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

    # Counts and indices, which fix the layout of the model
    _decides_the_model = ("chordwise_resolution", "is_trailing_edge")
    # What `run()` and `calculate_streamlines()` keep for later queries, such as `draw()`: not part of the model
    # Deflections only turn the normals of the panels: a vector of them gives a set of normals for each point
    _takes_batches_of_deflections = True

    _results = (
        "_halves", "_joints", "_left_wake_vertices", "_panels_per_strip", "_right_wake_vertices", "_strip_centers",
        "_strip_nodes", "_strips", "_turned_over", "_wing_indices", "areas", "back_left_vertices", "back_right_vertices",
        "collocation_points", "control_surface_deflections", "force_body", "force_geometry", "force_wind",
        "forces_geometry", "freestream_velocities", "front_left_vertices", "front_right_vertices", "is_trailing_edge",
        "left_vortex_vertices", "moment_body", "moment_geometry", "moment_wind", "moments_geometry",
        "normal_directions", "right_vortex_vertices", "steady_freestream_direction", "steady_freestream_velocity",
        "streamlines", "vortex_bound_leg", "vortex_centers", "vortex_strengths",
    )  # fmt: skip

    # For analyses that were saved before AeroSandbox 4.3.0, which do not have these attributes
    ground_effect = False
    ground_effect_height: Scalar | None = None
    free_surface_height = None
    include_profile_drag = False

    # The moment reference point, if given; see `__init__()`
    xyz_ref = _Default(lambda self: self.airplane.xyz_ref)

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: PointLike | Sequence[Any] | None = None,
        *,
        run_symmetric_if_possible: bool | None = None,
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
        ground_effect: bool | None = None,
        ground_effect_height: Scalar | None = None,
        free_surface_height: float | None = None,
        include_profile_drag: bool = False,
        n_crit: Scalar = 9.0,
        xtr_upper: Scalar = 1.0,
        xtr_lower: Scalar = 1.0,
        added_velocity: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        """
        Initialize a VortexLatticeMethod analysis.

        Parameters
        ----------
        airplane : Airplane
            An Airplane object that you want to analyze.
        op_point : OperatingPoint
            The OperatingPoint that you want to analyze the Airplane at.
        xyz_ref : PointLike | Sequence[Any] | None
            The moment reference point, in geometry axes. Defaults to `airplane.xyz_ref`, which is
            the origin unless you set it.
            For several loading states, a batch that broadcasts with the operating point: points of shape
            (..., 3), such as (2, 1, 3), or [x, y, z] with arrays, as `mass_props.xyz_cg` gives them. (An array of
            shape (3, 3) is an error, as version 4 read it otherwise: give three points as `list(points.T)`.)
        run_symmetric_if_possible : bool | None
            Deprecated, and works until version 6 with False: leave it out. True was never implemented, and raises.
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
            The radius of each vortex core [m]. Within it, at a distance d from the line of a vortex, its velocity falls
            by d^2 / (d^2 + r^2), as in a Scully vortex, and the core is as wide all along the vortex. It only keeps the
            velocity finite where a point lies on a vortex: keep it much smaller than the narrowest strip. 0 works
            too, but for points on the line of a vortex.
        align_trailing_vortices_with_wind : bool
            If True, trailing vortex legs are aligned with the freestream direction; if False,
            they extend in the +x (geometry axes) direction. The latter gives a more accurate lift: with
            aligned vortices, it is about 2% too high at an angle of attack of 10 degrees, and 5% at 15.
        ground_effect : bool | None
            Deprecated, and works until version 6 with `ground_effect_height`: leave it out, as the height alone turns
            the ground on.
        ground_effect_height : Scalar | None
            The z-location of the ground, in geometry axes [m], which models ground effect, as `asb.AVL` does: with a
            mirror image of the airplane below the ground. For example, use -3 if the origin of the airplane's
            geometry is 3 meters above the ground. By default, there is no ground. The ground is parallel to the x-y plane of the geometry axes at any angle of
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
        added_velocity : Callable[[np.ndarray], np.ndarray] | None
            The velocity of the air relative to the airplane in addition to the freestream and the rotation, such as
            in the slipstream of a propeller, in a gust, or in the wake of another airplane: a function that takes
            points, an array of shape (..., 3) in geometry axes [m], and returns the added velocity there, in the same
            shape, in geometry axes [m/s]. (The freestream at a small angle of attack is about [velocity, 0, 0]; an
            upwash has a positive z.) It is the same for all operating points of a batch. It counts wherever the
            freestream does: in the boundary conditions at the collocation points, in the forces on the vortices, in
            the direction of the drag from the wake (that of the wind each panel meets), and in the profile drag and
            `get_spanwise_loads()`. So a uniform field gives the same loads as the same change of the freestream. The
            rotation of `op_point` acts like the field `lambda points: -np.cross([-p, q, -r], points - xyz_ref)`,
            except that its drag from the wake keeps the direction of the freestream. The trailing vortices keep
            their direction (see `align_trailing_vortices_with_wind`), and the Prandtl-Glauert factor follows the
            Mach number of `op_point`. The derivatives are exact, also by the variables of an `Opti` and the tensors
            of PyTorch or JAX that the function contains; write it with the functions of `aerosandbox.numpy`, such
            as `np.add()` and `np.multiply()`, since arrays of NumPy and tensors don't mix in `+` and `*`. By
            default, there is none.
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
        self.chordwise_resolution = chordwise_resolution
        self.chordwise_spacing_function = chordwise_spacing_function
        self.vortex_core_radius = vortex_core_radius
        self.align_trailing_vortices_with_wind = align_trailing_vortices_with_wind
        self.ground_effect = _check_ground_effect(type(self).__name__, ground_effect, ground_effect_height)
        self.ground_effect_height = ground_effect_height
        self.free_surface_height = free_surface_height
        self.include_profile_drag = include_profile_drag
        self.n_crit = n_crit
        self.xtr_upper = xtr_upper
        self.xtr_lower = xtr_lower

        if self.ground_effect and free_surface_height is not None:
            raise ValueError(
                "`ground_effect_height` and `free_surface_height` can't be used together."
            )
        _check_run_symmetric(type(self).__name__, run_symmetric_if_possible)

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

    @_runs_on_batches(one_at_a_time=lambda self: self.align_trailing_vortices_with_wind)  # Its wake follows each point
    @_prepares_airplane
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
            - 'D_profile', the profile drag [N]: 0 without `include_profile_drag=True`
            - 'D_induced', the rest of the drag [N]
            - 'CD_profile', 'CD_induced', their coefficients [-]
            With `added_velocity`, both parts of the drag are taken along the wind that each panel meets, of the
            freestream and the field, and 'D' along the wind axis of `op_point`, as in `LiftingLine`. So 'D' also holds
            the field's tilt of the forces, and differs from 'D_induced' + 'D_profile' by that.

            Nondimensional values are nondimensionalized using reference values in the
            VortexLatticeMethod.airplane object.

            If the operating point is vectorized (e.g., `alpha_deg=np.linspace(-5, 10, 50)`), each
            quantity is an array, with one value for each operating point. This is much faster than a
            loop, since operating points with the same Mach number share one influence matrix. With
            `align_trailing_vortices_with_wind=True`, whose wake follows each point, it runs once for each point.
        """
        _check_sections(self.airplane.wings, self.op_point)
        self._make_lattice()
        [solution] = self._solve([self.op_point])
        return self._save_solution(solution)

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
            chords = stack_attribute(wing.xsecs, "chord")
            for i, (a, b) in enumerate(pairwise(wing.xsecs)):
                shape = [
                    np.linalg.norm(b.xyz_le[1:] - a.xyz_le[1:]),
                    b.xyz_le[0] - a.xyz_le[0],
                    b.xyz_le[0] + chords[i + 1] - a.xyz_le[0] - chords[i],
                ]
                if np.is_symbolic(shape):
                    continue
                span, shift_of_LE, shift_of_TE = np.abs(shape)
                if wing._section_has_span(i) and (
                    max(shift_of_LE, shift_of_TE) > 50 * span
                ):
                    warnings.warn(
                        f"The leading or the trailing edge of the wing '{wing.name}' has a step within a very short span, "
                        "so the\nresults may be badly wrong. Put the two cross-sections at the same place along the "
                        "span instead.",
                        stacklevel=_user_stacklevel(),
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
        strip_nodes = []  # The chordwise nodes of each strip, as fractions of its chord
        leading_edge_vertices, trailing_edge_vertices = {}, {}  # Of the strips
        for edge in ("left", "right"):
            leading_edge_vertices[edge], trailing_edge_vertices[edge] = [], []
        self._panels_per_strip = self.chordwise_resolution
        x = self.chordwise_spacing_function(0, 1, self.chordwise_resolution + 1)

        for i, wing in enumerate(self.airplane.wings):
            if self.spanwise_resolution > 1:
                wing = wing._subdivided(  # Without the planes of its skin, which this does not read
                    self.spanwise_resolution, self.spanwise_spacing_function, planes=False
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

            # The chordwise nodes of the strip behind each cross-section, with nodes on the hinge lines
            nodes, on_surfaces = {}, {}
            for j, xsec in enumerate(wing.xsecs[:-1]):
                if wing._section_has_span(j):  # As in `Wing.mesh_thin_surface()`
                    nodes[j], on_surfaces[j] = self._place_chordwise_nodes(
                        xsec, x, wing.name
                    )
            n_sides = 2 if wing.symmetric else 1
            strip_nodes.extend(list(nodes.values()) * n_sides)

            # Mesh the front and rear halves of each panel
            for vertices, corners in zip(
                [
                    front_left_vertices,
                    middle_left_vertices,
                    back_left_vertices,
                    front_right_vertices,
                    middle_right_vertices,
                    back_right_vertices,
                ],
                self._mesh_camber_line(wing, x, nodes),
            ):
                vertices.append(corners)
            n_panels = len(nodes) * n_sides * self.chordwise_resolution
            is_trailing_edge.append(
                (np.arange(n_panels) + 1) % self.chordwise_resolution == 0
            )
            control_surface_deflections.append(
                self._compute_control_surface_deflections(wing, on_surfaces)
            )

        front_left_vertices = np.concatenate(front_left_vertices)
        back_left_vertices = np.concatenate(back_left_vertices)
        back_right_vertices = np.concatenate(back_right_vertices)
        front_right_vertices = np.concatenate(front_right_vertices)
        middle_left_vertices = np.concatenate(middle_left_vertices)
        middle_right_vertices = np.concatenate(middle_right_vertices)
        is_trailing_edge = np.concatenate(is_trailing_edge)
        control_surface_deflections = _join_panels(control_surface_deflections)

        ### Compute panel statistics
        diag1 = front_right_vertices - back_left_vertices
        diag2 = front_left_vertices - back_right_vertices
        cross = np.cross(diag1, diag2)
        areas = np.linalg.norm(cross, axis=1) / 2

        ### Place the vortices and the collocation points
        # The twist, the camber and the control surfaces only turn the normal vectors of the lattice.
        n_strips = len(is_trailing_edge) // self.chordwise_resolution
        strip = np.repeat(np.arange(n_strips), self.chordwise_resolution)
        strip_nodes = np.stack(strip_nodes)
        self._strip_nodes = strip_nodes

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
            return _as_column(
                np.reshape(
                    (1 - panel_fraction) * strip_nodes[:, :-1]
                    + panel_fraction * strip_nodes[:, 1:],
                    -1,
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
        normal_directions = cross / _as_column(np.linalg.norm(cross, axis=1))

        # Control surface deflections rotate the normal vectors of the affected panels about the hinge
        # line. Positive deflections move the trailing edge down.
        aft_directions = np.cross(spanwise_directions, normal_directions)
        aft_directions = aft_directions / _as_column(np.linalg.norm(aft_directions, axis=1))
        # (For a vector of deflections, K x N, one set of normals for each point: K x N x 3)
        normal_directions = normal_directions * np.expand_dims(
            np.cos(control_surface_deflections), -1
        ) + aft_directions * np.expand_dims(np.sin(control_surface_deflections), -1)

        ### Save things to the instance for later access
        self.front_left_vertices = front_left_vertices
        self.back_left_vertices = back_left_vertices
        self.back_right_vertices = back_right_vertices
        self.front_right_vertices = front_right_vertices
        self.is_trailing_edge = is_trailing_edge
        if np.library_of(normal_directions) in ("torch", "jax"):
            # Zeros of NumPy where nothing deflects: in the library of the geometry, as the other results
            control_surface_deflections = convert_like(
                control_surface_deflections, normal_directions
            )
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
        """
        Warn if the wings are drawn in a way that a lattice does not handle well.

        Where an end of a wing is joined to another wing, as `_start_lattice()` sees it (more than half), this measures
        two distances from the end, in the y-z plane: the gap to the nearest section of the other wing, as
        `_get_closeness()` does, and, from the nearest point of that section, the distance along the other wing's span
        to its nearest cross-section. A gap of more than 0.1% of the chord at the end is a gap. A cross-section further
        along the span than the gap at which the end is half joined, 7% of its chord, is missing. The same gap between the
        root of a symmetric wing and its own mirror image warns, too, in `_start_lattice()`.
        """
        wings = self.airplane.wings
        overlapping_wings, wings_with_gap = set(), {}
        for i, (wing, joints) in enumerate(zip(wings, self._joints)):
            sections_of = [  # Of each other wing, once for both ends
                []
                if i == j
                else _get_sections(other, (1, -1) if wing.symmetric or other.symmetric else (1,))
                for j, other in enumerate(wings)
            ]
            for end, further, joined in joints:
                for j, other in enumerate(wings):
                    pair = (min(i, j), max(i, j))
                    sections = sections_of[j]
                    if i == j or np.is_symbolic([end, further, sections, joined]):
                        continue
                    closeness = _get_closeness(end, sections)  # The further place only counts where the end is close
                    if closeness > 0.5 and min(closeness, _get_closeness(further, sections)) > 0.5:
                        overlapping_wings.add(pair)
                    elif joined[j] > 0.5 and joined[i] < 0.5:
                        gaps, ys, zs = _get_gaps(end, sections)
                        k = np.argmin(gaps)  # The nearest section
                        y_a, z_a, y_b, z_b = [
                            np.array([s[q] for s in sections]) for q in (1, 2, 5, 6)
                        ]
                        along = np.min(  # To the nearest cross-section
                            np.hypot(np.append(y_a, y_b) - ys[k], np.append(z_a, z_b) - zs[k])
                        )
                        # Half joined at a gap of 0.1 / sqrt(2) of the chord
                        if along > 0.1 * 0.5**0.5 * end[3]:
                            warnings.warn(
                                f"The wing '{wing.name}' stands on the wing '{other.name}' {along:.3g} m from the "
                                f"nearest cross-section of '{other.name}', so the forces on '{wing.name}' may be up "
                                f"to 50% too small. Give '{other.name}' a cross-section there.",
                                stacklevel=_user_stacklevel(),
                            )
                        if gaps[k] > 0.001 * end[3]:
                            wings_with_gap.setdefault(
                                pair, (wing.name, other.name, gaps[k], gaps[k] / end[3])
                            )
        for name, other_name, gap, ratio in wings_with_gap.values():
            warnings.warn(
                f"There is a gap of {gap:.3g} m ({ratio:.1%} of its chord) between the end of the wing '{name}' and "
                f"the wing '{other_name}', so the forces on them are smaller than if they touched. If they touch, "
                f"move the end of '{name}' onto '{other_name}'.",
                stacklevel=_user_stacklevel(),
            )
        for i, j in sorted(overlapping_wings):
            warnings.warn(
                f"The wings '{wings[i].name}' and '{wings[j].name}' overlap in the same plane, so the results may be "
                "badly wrong. Draw them as one wing, or move one of them up or down by a few percent of its chord.",
                stacklevel=_user_stacklevel(),
            )

    def _solve(
        self, op_points: list[OperatingPoint]
    ) -> list[tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray] | None]]:
        """
        Solve for the flow at some operating points, with one influence matrix for each Mach number.

        Parameters
        ----------
        op_points : list[OperatingPoint]
            Operating points, each of which may be vectorized. They may only differ in their angles
            and rates, and if the trailing vortices are aligned with the wind, only in their rates.

        Returns
        -------
        list[tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray] | None]]
            For each of `op_points`, the vortex strengths [m^2/s], the force [N] on each panel and its
            moment about `xyz_ref` [Nm], the freestream velocity at each collocation point, with
            `added_velocity` [m/s], and with `added_velocity` (else None), the direction of the wind that each panel
            meets, of the freestream and the field, the last four as lists of the components in geometry axes. Each
            is an N x K array, for N panels and an operating point of length K.
        """
        ##### Setup Operating Point
        if self.verbose:
            print("Calculating the freestream influence...")

        # Of a vector of K deflections of the batch, a set of normals for each point: each component N x K
        is_turned = np.ndim(self.normal_directions) == 3
        normals = (
            [np.transpose(self.normal_directions[..., i]) for i in range(3)]
            if is_turned
            else _components(self.normal_directions)
        )

        # The values of `added_velocity` at the collocation points and at the vortex centers, once for all uses
        added_at_collocation_points, added_at_vortex_centers = (
            None if self.added_velocity is None else self.added_velocity(points)
            for points in (self.collocation_points, self.vortex_centers)
        )

        # The freestream velocity, and its normal component, at each collocation point (rows), for all operating points
        freestream_velocities = [
            _add_velocities(
                _compute_freestream_velocities(
                    op_point,
                    _arms(self.collocation_points, self.xyz_ref),
                ),
                added_at_collocation_points,
            )
            for op_point in op_points
        ]
        freestream_influences = np.concatenate(
            [
                sum(
                    np.multiply(velocity, normal)
                    for velocity, normal in zip(velocities, normals)
                )
                for velocities in freestream_velocities
            ],
            axis=1,
        )

        # Where the air meets the trailing edge first, the lattice gives the lift of forward flight: see `_flow_from_behind()`
        corners = [self.front_left_vertices, self.front_right_vertices, self.back_left_vertices, self.back_right_vertices]
        for velocities in freestream_velocities:
            check_at_solution(functools.partial(_flow_from_behind, type(self).__name__), *velocities, *corners)

        ##### Calculate Vortex Strengths
        # Columns of `freestream_influences` with the same Mach number share one influence matrix.
        n_columns = freestream_influences.shape[1]
        n_points = n_columns // len(op_points)
        machs = op_points[0].mach()
        if np.length(machs) == 1:
            groups = [(np.reshape(machs, -1)[0], np.arange(n_columns))]
        elif not np.is_number(machs):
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
            influences_on_panels = self._compute_influences_on_panels(self.collocation_points, mach)
            # The deflections turn the normals: one matrix of these influences for each of their settings, which the
            # points of a setting share (each point its own, where the deflections aren't numbers)
            which = onp.zeros(len(columns), dtype=int)
            if is_turned:
                points = columns % n_points
                deflections = self.control_surface_deflections[points]
                which = (
                    onp.reshape(onp.unique(deflections, axis=0, return_inverse=True)[1], -1)
                    if np.is_number(deflections)
                    else onp.arange(len(columns))
                )
            parts, order = [], []
            for setting in range(int(onp.max(which)) + 1):
                these = onp.flatnonzero(which == setting)
                if is_turned:
                    k = points[these[0]]
                    setting_normals = [normal[:, k : k + 1] for normal in normals]
                else:
                    setting_normals = normals
                AIC = sum(influence * normal for influence, normal in zip(influences_on_panels, setting_normals))

                if self.verbose:
                    print("Calculating vortex strengths...")
                parts.append(np.linalg.solve(AIC, -freestream_influences[:, columns[these]]))
                order.append(these)
            strengths = (
                parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)[:, onp.argsort(onp.concatenate(order))]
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
            _as_column(np.arange(len(self.airplane.wings))) == _as_row(self._wing_indices)
        )
        wake_drag_influences = self._compute_wake_drag_influences(joints)
        areas = _as_column(self.areas)
        areas_of_wings = joints @ (is_in_wing @ areas)

        solutions = []
        stop = 0
        for op_point, freestream_velocities_of_point in zip(
            op_points, freestream_velocities
        ):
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
                added_at_centers=added_at_vortex_centers,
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
            if self.added_velocity is not None:
                # Along the wind that each panel meets. Its speed is a sum of squares, along the freestream and across
                # it, which can't round below zero where the field cancels the freestream. With a field of zero, this
                # is the freestream's direction, bit for bit above 1e-7 m/s, as the square root of a square is exact.
                # The added number keeps it smooth where the air stands still, as in a hover with a slipstream.
                field = _add_velocities(
                    [np.zeros((len(self.vortex_centers), 1))] * 3,
                    added_at_vortex_centers,
                )
                speed = _wide(op_point.velocity, op_point)
                along = _dot(field, drag_direction)
                across = [
                    y - np.multiply(along, x) for x, y in zip(drag_direction, field)
                ]
                onset_speed = np.sqrt(
                    (speed + along) ** 2 + _dot(across, across) + 1e-30
                )
                drag_direction = [
                    np.multiply(x, speed / onset_speed) + y / onset_speed
                    for x, y in zip(drag_direction, field)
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
            arms = _arms(self.vortex_centers, self.xyz_ref)
            moment_changes = _cross(arms, force_changes)

            # Add the loads on the chordwise legs, which run from the bound legs to the trailing edge
            leg_forces, leg_moments = _compute_chordwise_leg_loads(
                op_point=op_point,
                xyz_ref=self.xyz_ref,
                left_vortex_vertices=self.left_vortex_vertices,
                right_vortex_vertices=self.right_vortex_vertices,
                left_trailing_edge_vertices=self._left_wake_vertices,
                right_trailing_edge_vertices=self._right_wake_vertices,
                vortex_strengths=strengths,
                added_velocity=self.added_velocity,
            )

            solutions.append(
                (
                    strengths,
                    [a + b + c for a, b, c in zip(bound_forces, leg_forces, force_changes)],
                    [a + b + c for a, b, c in zip(bound_moments, leg_moments, moment_changes)],
                    freestream_velocities_of_point,
                    None if self.added_velocity is None else drag_direction,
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
        solid_core_radius = tuple(
            radii[::n, :] for radii in self._get_solid_core_radii(self.vortex_bound_leg)
        )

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
        another wing should not feel a line vortex either. Here, the core ends smoothly at the least of these radii: the
        distance from the collocation point of the panel to its own bound vortex, that to the bound vortex of the next
        panel (with the nodes of each strip, which move with the hinges), and those for the trailing vortices. So nothing
        changes for the bound vortices of the same wing, and the core has no kink where two of these distances cross, as
        a node moves.
        """
        distances = np.linalg.norm(
            np.cross(
                self.collocation_points - self.vortex_centers, self.vortex_bound_leg
            ),
            axis=1,
        ) / np.linalg.norm(self.vortex_bound_leg, axis=1)
        # On a tapered wing, bound vortices are not quite parallel, so take a little less.
        to_own = 0.95 * distances
        # The next bound vortex is (L + L_next) / 4 away, the own one L / 2; the last panel has none behind it.
        lengths = np.diff(self._strip_nodes, axis=1)
        ratios = np.concatenate(
            [(1 + lengths[:, 1:] / lengths[:, :-1]) / 2, np.ones((len(lengths), 1))],
            axis=1,
        )
        to_next = np.where(
            self.is_trailing_edge, np.inf, to_own * np.reshape(ratios, -1)
        )

        cores: _BoundVortexCores = {
            **self._get_vortex_cores(self._wing_indices, self.vortex_bound_leg),
            "bound_solid_core_radius": (
                _as_column(to_own),
                _as_column(to_next),
                *self._get_solid_core_radii(self.vortex_bound_leg),
            ),
        }
        return self._compute_influences(points, mach, cores, self._get_mirror_images())

    def _compute_influences(
        self,
        points: np.ndarray,
        mach: float,
        vortex_cores: _BoundVortexCores | None = None,
        mirror_images: tuple[onp.ndarray, onp.ndarray] | None = None,
    ) -> list[np.ndarray]:
        """
        Compute the velocities that each horseshoe vortex induces at some points, per unit strength.

        Parameters
        ----------
        points : np.ndarray
            A Mx3 array of points, in geometry axes [m].
        mach : float
            The Mach number of the freestream [-].
        vortex_cores : _BoundVortexCores | None
            The arguments of `_calculate_induced_velocity_horseshoe()` that set the vortex cores. By default, only the
            `vortex_core_radius` of the analysis.
        mirror_images : tuple[onp.ndarray, onp.ndarray] | None
            For one point of each panel, placed alike on both halves of a symmetric wing: from `_get_mirror_images()`.
            Then the influences on the left halves of symmetric wings are those on the right halves, mirrored, which
            takes about half the work.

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
        wake = self._wake_direction * np.array([1 / B, 1, 1])  # (Its direction only counts)

        cores: _BoundVortexCores = vortex_cores or {"vortex_core_radius": self.vortex_core_radius}

        left, right = self.left_vortex_vertices, self.right_vortex_vertices

        def with_sheet_core(z):
            """The cores for the points at the heights `z`: the sheet core's start of the wake in the coordinates
            (x / B, y, z) of the kernel below, and for numbers, the legs whose cores reach the points."""
            core = cores.get("sheet_core")
            if not isinstance(core, _SheetCore):
                return cores
            (x, y, z_start), (x_right, y_right, z_right) = core.left_start, core.right_start
            core = core._replace(left_start=(x / B, y, z_start), right_start=(x_right / B, y_right, z_right))
            field = (_as_column(points[:, 0]) / B, _as_column(points[:, 1]), _as_column(z))
            vertices = [(_as_row(v[:, 0]) / B, _as_row(v[:, 1]), _as_row(v[:, 2])) for v in (left, right)]
            return {**cores, "sheet_core": _get_reaches(core, field, *vertices, wake, self._wing_indices)}

        def compute_rows(z, rows, columns, cores_z):
            u, v, w = _calculate_induced_velocity_horseshoe(
                x_field=_as_column(points[rows, 0]) / B,
                y_field=_as_column(points[rows, 1]),
                z_field=_as_column(z[rows]),
                x_left=_as_row(left[columns, 0]) / B,
                y_left=_as_row(left[columns, 1]),
                z_left=_as_row(left[columns, 2]),
                x_right=_as_row(right[columns, 0]) / B,
                y_right=_as_row(right[columns, 1]),
                z_right=_as_row(right[columns, 2]),
                trailing_vortex_direction=wake,
                gamma=1.0,
                **{name: _take(radius, rows, columns) for name, radius in cores_z.items()},
            )
            return [u / B, v, w]

        def compute(z):
            inputs = [z, points, left, right, mach, *cores.values()]
            cores_z = with_sheet_core(z)

            def compute_block(rows, columns):
                if np.is_symbolic(inputs):
                    return compute_rows(z, rows, columns, cores_z)
                # In blocks that fit into the processor's cache, this takes about half the time
                n_columns = len(range(*columns.indices(len(left)))) if isinstance(columns, slice) else len(columns)
                n_rows = max(1, 20_000 // n_columns)
                if isinstance(rows, slice):
                    start, stop, _ = rows.indices(len(points))
                    chunks = [slice(i, min(i + n_rows, stop)) for i in range(start, stop, n_rows)]
                else:
                    chunks = [rows[i : i + n_rows] for i in range(0, len(rows), n_rows)]
                blocks = [compute_rows(z, chunk, columns, cores_z) for chunk in chunks]
                return [np.concatenate(component) for component in zip(*blocks)]

            gather = np.library_of(inputs) != "jax"
            return _compute_with_mirror_images(compute_block, len(points), len(left), mirror_images, gather=gather)

        u, v, w = compute(points[:, 2])

        ### Add the image of the airplane on the other side of the ground or the water surface
        # The image induces the mirrored velocity of what the airplane induces at the mirrored point.
        if self.ground_effect and self.ground_effect_height is not None:  # On the plane, w cancels: no flow through the ground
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
        self,
        solution: tuple[
            np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray] | None
        ],
    ) -> dict[str, Any]:
        """
        Save the solution at `op_point` to the instance, and compute the total loads.

        Takes one element of the output of `_solve()`, and returns the output of `run()`.
        """
        vortex_strengths, forces, moments, freestream_velocities, winds = solution
        inviscid_forces = forces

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
            freestream_velocities
        )  # The freestream velocity at each panel's collocation point, with `added_velocity`
        self.forces_geometry = pack(forces)
        self.moments_geometry = pack(moments)

        # Calculate total forces and moments
        def total(vectors):
            if vectorized:
                return [np.reshape(np.sum(x, axis=0), -1) for x in vectors]
            return np.sum(vectors, axis=0)

        force_geometry = total(self.forces_geometry)
        moment_geometry = total(self.moments_geometry)

        other_results = {}
        if winds is not None:
            # With `added_velocity`, each panel's drag along the wind that it meets, of the freestream and the field (not
            # the rotation), as in `LiftingLine`. So `D` also holds the field's tilt of the forces.
            def drag_along_winds(vectors):
                drag = np.reshape(np.sum(sum(np.multiply(f, d) for f, d in zip(vectors, winds)), axis=0), -1)
                return drag if vectorized else drag[0]

            other_results["D_induced"] = drag_along_winds(inviscid_forces)
            if self.include_profile_drag:
                other_results["D_profile"] = drag_along_winds(profile_forces)
        elif self.include_profile_drag:
            profile_force = total(pack(profile_forces))
            other_results["D_profile"] = -self.op_point.convert_axes(
                *profile_force, from_axes="geometry", to_axes="wind"
            )[0]
        results = get_loads(
            self.op_point,
            force_geometry,
            moment_geometry,
            self.airplane,
            **other_results,
        )
        if not self.include_profile_drag:  # All of the drag is induced
            results["D_profile"], results["CD_profile"] = 0 * results["D"], 0 * results["CD"]
        if winds is None:
            results["D_induced"] = results["D"] - results["D_profile"]
            results["CD_induced"] = results["CD"] - results["CD_profile"]

        ### Save things to the instance for later access
        self.force_geometry, self.force_body, self.force_wind = [
            results[key] for key in ("F_g", "F_b", "F_w")
        ]
        self.moment_geometry, self.moment_body, self.moment_wind = [
            results[key] for key in ("M_g", "M_b", "M_w")
        ]
        return results

    def _place_chordwise_nodes(
        self, xsec: WingXSec, x: np.ndarray, name: str
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """
        Place the chordwise nodes of the strip behind a cross-section on the hinge lines of its control surfaces.

        Each hinge line moves the node of `chordwise_spacing_function` that is nearest to it onto it, deflected or not,
        but not the leading or the trailing edge; the nodes between it and these (or the node of another hinge) move in
        proportion, linearly in the hinge's x. So a deflection acts on whole panels, and the results have no kink as a
        hinge moves (Peter Sharpe's ruling, 2026-12-27). Where a hinge is on a node, nothing moves. Which node moves is
        decided at the initial guess of an optimization, and held (`np._dispatch.hold()`), and for arrays that JAX traces, by the
        same formula, with the index traced. Without an `Opti`, it is decided anew at each run, so the results step
        where the nearest node changes, halfway between two nodes: with 10 panels, by up to about 0.7% in CL and 2% in
        Cm near the trailing edge, within the mesh's own error (80 panels differ from 10 by 3 to 5% in CL, up to 11% in
        Cm). The camber of an `Airfoil` given by coordinates is piecewise linear between them, so the results have small
        kinks where a node passes one (about 2% of the slope by the hinge's x on a NACA 4412 of 399 points); a
        `KulfanAirfoil` has none. A hinge nearer to the leading or the trailing edge, or to another hinge, than about
        `vortex_core_radius` (1e-8 m) makes a panel shorter than the vortex cores, and the results wrong.

        A hinge deflects the fraction of each panel behind it instead, as in AVL, with one panel per strip, at 0 or 1
        (or beyond), and where a hinge before it in `control_surfaces` has the same nearest node; unless that is at the
        same place, so that both deflect the same panels.

        Parameters
        ----------
        xsec : WingXSec
            The cross-section, whose control surfaces reach to the next one.
        x : np.ndarray
            The nodes of `chordwise_spacing_function`.
        name : str
            The name of the wing, for the held choice.

        Returns
        -------
        tuple[np.ndarray, list[np.ndarray]]
            The nodes (`x` itself if none moves), and for each control surface, the fraction of each panel on it.
        """
        n = len(x) - 1  # Panels
        hinges = [surf.hinge_point for surf in xsec.control_surfaces]
        if n < 2 or not hinges:
            k = [0] * len(hinges)
        else:

            def decide(*hinges):
                nearest = [np.clip(np.argmin(np.abs(x - h)), 1, n - 1) for h in hinges]
                return np.stack(
                    [np.where((h > 0) & (h < 1), i, 0) for h, i in zip(hinges, nearest)]
                )

            k = hold(
                decide,
                *hinges,
                message=f"which chordwise node of the wing '{name}' moves onto each hinge line",
            )
        moves, whole = [], []  # Of each hinge: whether it moves a node, and whether it deflects whole panels
        for m, h in enumerate(hinges):
            moves.append(k[m] > 0)
            same_place = False  # As a hinge before it that moves a node
            for i in range(m):
                moves[m] = moves[m] & (k[i] != k[m])
                difference = np.known_value(h - hinges[i])
                if difference is not None and difference == 0:
                    same_place = same_place | moves[i]
            whole.append(moves[m] | same_place)

        def is_false(a) -> bool:
            return np.library_of(a) is None and not a

        index = onp.arange(n + 1)

        def at(i):  # x[i], also for an index that JAX traces
            return np.sum(np.where(index == i, x, 0))

        nodes = x
        for m, h in enumerate(hinges):
            if is_false(moves[m]):
                continue
            start, end = 0, n  # The nodes on either side that stay or move with another hinge
            for i in range(len(hinges)):
                if i != m:
                    start = np.where(moves[i] & (k[i] < k[m]), np.maximum(start, k[i]), start)
                    end = np.where(moves[i] & (k[i] > k[m]), np.minimum(end, k[i]), end)
            x_start, x_hinge, x_end = at(start), at(k[m]), at(end)
            weights = np.where(
                index <= k[m],
                (x - x_start) / (x_hinge - x_start),
                (x_end - x) / (x_end - x_hinge),
            )
            weights = np.where(moves[m] & (index >= start) & (index <= end), weights, 0)
            nodes = nodes + weights * (h - x_hinge)

        on_surfaces = []
        for m, (surf, h) in enumerate(zip(xsec.control_surfaces, hinges)):
            forward = (index[:-1] < k[m]) * 1.0  # The fraction of each panel that is forward of the hinge line
            if is_false(whole[m]) or np.library_of(whole[m]) is not None:
                fraction = np.clip((h - nodes[:-1]) / np.diff(nodes), 0, 1)
                forward = np.where(whole[m], forward, fraction)
            on_surfaces.append(1 - forward if surf.trailing_edge else forward)
        return nodes, on_surfaces

    def _mesh_camber_line(
        self, wing: Wing, x: np.ndarray, nodes: dict[int, np.ndarray]
    ) -> list[np.ndarray]:
        """
        Mesh the camber line of a wing with the chordwise nodes of each strip, and a point in the middle of each panel, in
        the order of the faces of `Wing.mesh_thin_surface()` and their corners.

        Parameters
        ----------
        wing : Wing
            The wing, after any spanwise subdivision.
        x : np.ndarray
            The nodes of `chordwise_spacing_function`.
        nodes : dict[int, np.ndarray]
            For each section with a span, by the index of its first cross-section, the nodes of its strips, from
            `_place_chordwise_nodes()`.

        Returns
        -------
        list[np.ndarray]
            The front left, middle left, back left, front right, middle right and back right corners of each panel,
            whose middle points split it into a front and a rear half.
        """
        n, n_panels = len(wing.xsecs), len(x) - 1
        station = onp.arange(2 * n_panels + 1)

        def with_middles(x):  # The nodes, and the middle between each two
            return (x[station // 2] + x[(station + 1) // 2]) / 2

        stations = with_middles(x)
        camber = [xsec.airfoil.local_camber(stations) for xsec in wing.xsecs]
        # At the first and the last cross-section of each strip
        x_first, z_first, x_last, z_last = [stations] * n, camber[:], [stations] * n, camber[:]
        moved = [i for i, nodes_of_strip in nodes.items() if nodes_of_strip is not x]

        def moved_camber(j, x_moved):
            # The leading and the trailing edge stay, with the camber they have: there, that of a `KulfanAirfoil` has an
            # infinite slope, and their zero derivatives by the hinges times it would give NaN.
            middle = wing.xsecs[j].airfoil.local_camber(x_moved[1:-1])
            return np.concatenate([camber[j][:1], middle, camber[j][-1:]])

        for i in moved:
            x_first[i] = x_last[i + 1] = with_middles(nodes[i])
            z_first[i] = moved_camber(i, x_first[i])
            z_last[i + 1] = moved_camber(i + 1, x_first[i])

        def mesh(x_nondim, z_nondim):
            points = wing._compute_points(np.stack(x_nondim, axis=1), np.stack(z_nondim, axis=1))
            return np.reshape(points, (-1, 3))

        first = mesh(x_first, z_first)
        last = mesh(x_last, z_last) if moved else first

        sections = onp.array(list(nodes), dtype=int)
        panel = onp.arange(n_panels)

        def corners(points, xsecs):  # At the front, the middle and the back of each panel
            return [
                points[((2 * panel + i)[None, :] * n + xsecs[:, None]).reshape(-1), :]
                for i in range(3)
            ]

        sides = [(first, sections, last, sections + 1)]
        if wing.symmetric:
            mirror = np.array([[1, -1, 1]])
            sides.append((last * mirror, sections + 1, first * mirror, sections))
        vertices = [[] for _ in range(6)]
        for left, left_xsecs, right, right_xsecs in sides:
            if wing._is_turned_over():  # The faces of the mirror image, mirrored back
                left, left_xsecs, right, right_xsecs = right, right_xsecs, left, left_xsecs
            for v, corner in zip(vertices, corners(left, left_xsecs) + corners(right, right_xsecs)):
                v.append(corner)
        return [np.concatenate(v) for v in vertices]

    def _compute_control_surface_deflections(
        self, wing: Wing, on_surfaces: dict[int, list[np.ndarray]]
    ) -> np.ndarray:
        """
        Compute the control surface deflection of each panel of a wing.

        A panel gets the deflection times the fraction of its chord that lies on the control surface, which is 0 or 1
        where a node of the lattice is on the hinge line (see `_place_chordwise_nodes()`).

        Parameters
        ----------
        wing : Wing
            The wing, after any spanwise subdivision. As in the other analyses, a control surface
            extends from its cross-section to the next one outboard.
        on_surfaces : dict[int, list[np.ndarray]]
            For each section with a span, by the index of its first cross-section, the fraction of each panel on each
            control surface, from `_place_chordwise_nodes()`.

        Returns
        -------
        np.ndarray
            The deflection of each panel [radians], in the face order of
            `Wing.mesh_thin_surface()`. For deflections that are a vector of K points of the batch, K x N.
        """
        deflections = []
        for side in [1, -1] if wing.symmetric else [1]:  # Right side, then left side
            for i, fractions in on_surfaces.items():
                strip_deflections = np.zeros(self.chordwise_resolution)
                for surf, fraction_on_surface in zip(
                    wing.xsecs[i].control_surfaces, fractions
                ):
                    sign = 1 if surf.symmetric else side
                    angle = np.radians(surf.deflection_deg)
                    if np.ndim(angle) > 0:  # A vector of the batch: a row for each point
                        angle = _as_column(angle)
                    strip_deflections = strip_deflections + (
                        sign * angle * fraction_on_surface
                    )
                deflections.append(strip_deflections)

        return _join_panels(deflections)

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
        _run_again_if_changed(self, "vortex_strengths")
        return np.concatenate(
            [
                influence @ _as_column(self.vortex_strengths)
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
            _add_velocity_field(
                _compute_freestream_velocities(
                    self.op_point,
                    _arms(
                        points,
                        _get_single_reference_point(
                            self.xyz_ref, "The velocity field of VortexLatticeMethod"
                        ),
                    ),
                ),
                self.added_velocity,
                points,
            ),
            axis=1,
        )

        V = V_induced + freestream_velocities
        return V

    def _get_trailing_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the left and right ends of the trailing edges of the panels at the trailing edge, (n, 3) each."""
        is_trailing_edge = self.is_trailing_edge.astype(bool)
        return (
            self.back_left_vertices[is_trailing_edge],
            self.back_right_vertices[is_trailing_edge],
        )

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
        *,
        streamlines: np.ndarray | None = None,
    ):
        """
        Draw the solution.

        Note: Must be called on a SOLVED AeroProblem object. To solve an AeroProblem, use
        opti.solve(). To substitute a solved solution, use ap = sol(ap).


        Parameters
        ----------
        c : np.ndarray | None
            The value of each panel, which gives its color. By default, the vortex strengths.
        cmap : str | None
            The name of a colormap of Matplotlib, for `c`.
        colorbar_label : str | None
            The title of the color bar.
        show : bool
            Whether to show the figure.
        show_kwargs : dict | None
            The keyword arguments of the backend's `show()`.
        draw_streamlines : bool
            Whether to draw streamlines. If False, `streamlines` is ignored.
        recalculate_streamlines : bool
            Whether to calculate again, with their defaults, the streamlines that `calculate_streamlines()` keeps as
            `streamlines`, as in version 4. Without those, each `draw()` calculates new ones.
        backend : Literal["pyvista", "plotly"]
            The library that draws.
        streamlines : np.ndarray | None
            The points of the streamlines to draw, of shape (..., n_steps, 3), such as from `trace_streamlines()`. By
            default, those that `calculate_streamlines()` keeps, or else new ones from `trace_streamlines()`.

        Returns
        -------
        pyvista.Plotter | plotly.graph_objects.Figure
            The figure.
        """
        _get_single_operating_point(self.op_point, "VortexLatticeMethod.draw()")
        _run_again_if_changed(self, "vortex_strengths")

        if show_kwargs is None:
            show_kwargs = {}

        if c is None:
            c = np.reshape(self.vortex_strengths, -1)
            colorbar_label = "Vortex Strengths" if colorbar_label is None else colorbar_label

        lines = (
            self._get_streamlines_to_draw(streamlines, recalculate_streamlines)
            if draw_streamlines
            else []
        )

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
                for line in lines:
                    fig.add_streamline(line)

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
                import aerosandbox.tools._pretty_plots as p

                for line in lines:
                    plotter.add_mesh(
                        pv.Spline(line),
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
    from aerosandbox.aerodynamics.aero_3D.test_aero_3D.geometries.vanilla import (
        airplane as vanilla,
    )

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
