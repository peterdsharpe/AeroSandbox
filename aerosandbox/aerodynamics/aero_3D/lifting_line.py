from aerosandbox._optional_packages import optional_package
from aerosandbox._callers import _user_stacklevel
from aerosandbox import AeroSandboxObject, ExplicitAnalysis
from aerosandbox._renamed import OldMember
from aerosandbox.common import _Default, _runs_on_batches, _find_in, _is_captured, _solve_at_reference, _solve_cases_left, _solve_later
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import PointLike, Scalar
from aerosandbox.numpy._dispatch import call_later, convert_like, jacobian_of, untraced
from aerosandbox.numpy.calculus import _find_root_near
from aerosandbox.numpy import _unsolved
from aerosandbox.geometry import Airplane
from aerosandbox.geometry.airfoil.airfoil import ModelSize
from aerosandbox.performance import OperatingPoint
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _check_section_model,
    _check_sections,
    _refuse_held_tensors,
    _get_airfoils_of_strips,
    _stack_control_surfaces,
    _stack_control_surfaces_of_points,
)
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _DrawBackend,
    _compute_chordwise_leg_loads,
    _get_points_on_strip,
    _get_single_operating_point,
    _get_single_reference_point,
    _is_vectorized,
    _relative_to,
)
from aerosandbox.aerodynamics.aero_3D.spanwise_loads import _SpanwiseLoads, _get_numbers_of_field
from aerosandbox.aerodynamics.aero_3D._results import _ComponentLoads, get_loads
from aerosandbox.aerodynamics.aero_3D._streamlines import _Streamlines
from aerosandbox.aerodynamics.aero_3D.stability_derivatives import (
    _get_own_airfoil_method,
    _prepares_airplane,
    _StabilityDerivatives,
)
from aerosandbox.numpy._unsolved import NoValueYet
from aerosandbox.aerodynamics.aero_3D.sweep_theory import (
    _check_flow_along_lifting_lines,
    _compute_forward_directions,
    _get_moment_of_curvature,
    _get_swept_section_aerodynamics,
)
from aerosandbox.aerodynamics.aero_3D.singularities.point_source import (
    calculate_induced_velocity_point_source,
)
import copy
import functools
import warnings
from typing import Any, Callable, Literal, Sequence, TYPE_CHECKING
from aerosandbox.aerodynamics.aero_3D.aero_buildup import AeroBuildup
from dataclasses import dataclass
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


def _apply(matrix: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Multiply each vector of a batch, of shape (..., N), by a matrix (N, N), or by its own one (..., N, N)."""
    if np.ndim(vectors) == 1:
        return matrix @ vectors
    return (matrix @ np.expand_dims(vectors, -1))[..., 0]


def _solve(matrices: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Solve a system of equations for each vector of a batch, of shape (..., N), each with its own matrix (..., N, N)."""
    if np.ndim(vectors) == 1:
        return np.linalg.solve(matrices, vectors)
    return np.linalg.solve(matrices, np.expand_dims(vectors, -1))[..., 0]


class LiftingLine(_SpanwiseLoads, _StabilityDerivatives, _Streamlines, ExplicitAnalysis):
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
    (q c / U) Cm). Without it, turns and loops would get power that no flow pays for. The profile drag
    ('D_profile') includes this force, so in rotation it can be negative. At rates of q c / (2 V) above about 0.5, as near
    zero airspeed, the force grows without bound: such flows are outside the range of a strip model.
    In a flow within 5 degrees of a lifting line, as along the span of a wing in a sideslip of 90 degrees or of an
    unswept fin at an angle of attack of 90 degrees, the strips' airfoils see almost no flow and their drag is too high, far
    too high within about 1 degree: it warns there. `AeroBuildup` estimates it better.

    It takes a batch of operating points of any shape, such as `alpha_deg=np.linspace(-5, 15, 50)`, and then each
    result has the shape of the batch. It solves all points at once, each with its own Newton steps, which give the same
    numbers as one run for each point. (With `align_trailing_vortices_with_wind=True`, it runs once for each point.)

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

    After `run()`, `vortex_centers` are the points on the strips' bound legs where their wash is taken and their forces
    act. Where the widths of the strips change, as next to a tip or where short strips meet long ones, they are not the
    middles of the strips, but where the middle of the angle of cosine spacing would be, as in AVL: this gives the lift
    and the induced drag of many strips with few. The middles of the bound legs are `(left_vortex_vertices +
    right_vortex_vertices) / 2`. `VortexLatticeMethod` and `NonlinearLiftingLine` place theirs by the same rule.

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

    # Members of version 4 that are private since 5.0: the old names work until version 6, with a `DeprecationWarning`
    wing_aerodynamics = OldMember("_wing_aerodynamics")
    calculate_fuselage_influences = OldMember("_calculate_fuselage_influences")

    # What `run()` and `calculate_streamlines()` keep for later queries, such as `draw()`: not part of the model
    _results = (
        "_halves", "_joints", "_section_CL_slopes", "_strip_centers", "_strips", "_turned_over", "_wing_indices",
        "airfoils", "alphas_deg", "areas", "back_left_vertices", "back_right_vertices", "chord_vectors", "chords",
        "control_surfaces", "forces_geometry", "freestream_velocities", "front_left_vertices", "front_right_vertices",
        "left_vortex_vertices", "local_forward_direction", "moments_geometry", "n_panels", "normal_directions",
        "right_vortex_vertices", "steady_freestream_direction", "steady_freestream_velocity", "streamlines",
        "vortex_bound_leg", "vortex_centers", "vortex_strengths",
    )  # fmt: skip

    # The moment reference point, if given; see `__init__()`
    xyz_ref = _Default(lambda self: self.airplane.xyz_ref)

    # Whether the `section_model` is known to hold no arrays, as in the guess of `NonlinearLiftingLine`
    _section_model_gives_numbers = False

    # Deflections move no vortex, only the sections' lift: a vector of them goes to the sections, one for each point
    _takes_batches_of_deflections = True

    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        xyz_ref: PointLike | Sequence[Any] | None = None,
        *,
        model_size: ModelSize = "small",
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
        added_velocity: Callable[[np.ndarray], np.ndarray] | None = None,
        section_model: Callable[..., dict] | None = None,
    ):
        """
        Initialize and conduct a LiftingLine analysis.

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
            in the slipstream of a propeller, in a gust, or in the wake of another airplane: a function that takes
            points, an array of shape (..., 3) in geometry axes [m], and returns the added velocity there, in the same
            shape, in geometry axes [m/s]. (The freestream at a small angle of attack is about [velocity, 0, 0]; an
            upwash has a positive z.) It counts wherever the freestream does, as the rotation of `op_point` does: the
            angle of attack of each section is that at 3/4 of its chord, its change across the chord (perpendicular to the
            lifting line) adds a moment as a camber would, and its Reynolds number, Mach number and dynamic pressure follow the local velocity. So a uniform field gives the same loads as the
            same change of the freestream, and the rotation acts like the field
            `lambda points: -np.cross([-p, q, -r], points - xyz_ref)`, except for the force on the sections' moments,
            which only a rotation of the airplane gives, and the split of the drag into 'D_induced' and 'D_profile' (see
            `run()`). The trailing vortices keep their direction
            (see `align_trailing_vortices_with_wind`), and the fuselages, whose loads come from `AeroBuildup`, meet
            the mean of the field along their axes, as there. The derivatives are exact, also by the variables of an `Opti` and the tensors of PyTorch
            or JAX that the function contains; write it with the functions of `aerosandbox.numpy`, such as
            `np.add()` and `np.multiply()`, since arrays of NumPy and tensors don't mix in `+` and `*`. By default,
            there is none.
        section_model : Callable[..., dict] | None
            Your own aerodynamics of the sections, in place of NeuralFoil's: a function
            `section_model(airfoil, *, alpha_deg, Re, mach, **inputs)`, as in `AeroBuildup`. It can hold variables of an
            `Opti`, but no tensors of PyTorch or JAX: hold NumPy arrays instead, or give the tensors in the airplane or
            the operating point. By default, the sections' airfoils give their aerodynamics by
            `get_aero_from_neuralfoil()`.
            Experimental: may change in any 5.x release.
        """
        super().__init__()

        ### Initialize
        self.airplane = airplane
        self.op_point = op_point
        self.xyz_ref = xyz_ref
        self.model_size = model_size
        self.verbose = verbose
        self.spanwise_resolution = spanwise_resolution
        self.spanwise_spacing_function = spanwise_spacing_function
        self.added_velocity = added_velocity
        _check_section_model(section_model)
        self.section_model = section_model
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
    class AeroComponentResults(_ComponentLoads, AeroSandboxObject):
        """
        Hold the aerodynamic forces and moments computed on a single airplane component.
        """

        _private_data = ("_F_g_inviscid", "_D_along_winds")  # What files hold; see `AeroSandboxObject`

        s_ref: float  # Reference area [m^2]
        c_ref: float  # Reference chord [m]
        b_ref: float  # Reference span [m]
        op_point: OperatingPoint
        F_g: np.ndarray  # The force in geometry axes [N], of shape (..., 3)
        M_g: (
            np.ndarray
        )  # The moment about `xyz_ref` in geometry axes [Nm], of shape (..., 3)
        # Of all wings together: the force of the vortices alone [N], of shape (..., 3), whose drag is the induced drag
        _F_g_inviscid: np.ndarray | None = None
        # Of all wings together, with `added_velocity`: the drag of the vortices' forces and that of the rest [N], each
        # strip's along the wind that it meets (see `run()`)
        _D_along_winds: tuple | None = None

        def __repr__(self):
            F_w = self.F_w
            M_b = self.M_b
            return (
                self.__class__.__name__
                + "(\n\t"
                + "\n\t".join(
                    [
                        f"L={-F_w[..., 2]},",
                        f"Y={F_w[..., 1]},",
                        f"D={-F_w[..., 0]},",
                        f"l_b={M_b[..., 0]},",
                        f"m_b={M_b[..., 1]},",
                        f"n_b={M_b[..., 2]},",
                    ]
                )
                + "\n)"
            )

    @_runs_on_batches(one_at_a_time=lambda self: self.align_trailing_vortices_with_wind)
    @_prepares_airplane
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
            - 'D_induced', the induced drag [N], as in `NonlinearLiftingLine`: the drag of the vortices' forces, and
              that of the fuselages' lift
            - 'D_profile', the rest of the drag [N]: friction, pressure and waves. In rotation, it includes the drag
              on the sections' moments, and can be negative.
            - 'CD_induced', 'CD_profile', their coefficients [-]
            With `added_velocity`, the wings' parts of both are taken along the wind that each strip meets, of the
            freestream and the field, and 'D' along the airplane's wind axis: so 'D' also holds the field's tilt of the
            forces, and differs from 'D_induced' + 'D_profile' by that.

            Nondimensional values are nondimensionalized using reference values in the
            LiftingLine.airplane object.

            For a batch of operating points, each result has the shape of the batch.
        """

        _check_sections(self.airplane.wings, self.op_point)
        aerobuildup = AeroBuildup(
            airplane=self.airplane,
            op_point=self.op_point,
            xyz_ref=self.xyz_ref,
            added_velocity=self.added_velocity,
        )

        # Untraced by `torch.compile()`: it compiles in seconds, not a minute, and gives the same results and gradients
        wing_aero = untraced(self._wing_aerodynamics)
        wing_aero_components = [
            self.AeroComponentResults(
                s_ref=self.airplane.s_ref,
                c_ref=self.airplane.c_ref,
                b_ref=self.airplane.b_ref,
                op_point=self.op_point,
                F_g=np.sum(
                    self.forces_geometry[..., self._wing_indices == i, :], axis=-2
                ),
                M_g=np.sum(
                    self.moments_geometry[..., self._wing_indices == i, :], axis=-2
                ),
            )
            for i in range(len(self.airplane.wings))
        ]

        fuselage_aero_components = [
            aerobuildup._fuselage_aerodynamics(
                fuselage=fuse,
                include_induced_drag=True,
            )
            for fuse in self.airplane.fuselages
        ]

        aero_components = [wing_aero] + fuselage_aero_components

        ### Sum up the forces
        F_g_total = [
            sum([comp.F_g[..., i] for comp in aero_components]) for i in range(3)
        ]
        M_g_total = [
            sum([comp.M_g[..., i] for comp in aero_components]) for i in range(3)
        ]

        # The induced drag, as in `NonlinearLiftingLine`: the drag of the vortices' forces (near field), with the fuselages'
        other_results = {}
        F_inviscid = getattr(wing_aero, "_F_g_inviscid", None)  # (None from a subclass's own `_wing_aerodynamics()`)
        along_winds = getattr(wing_aero, "_D_along_winds", None)
        if F_inviscid is not None:
            F_w = self.op_point.convert_axes(*np.unstack(F_inviscid, axis=-1), from_axes="geometry", to_axes="wind")
            D_induced_of_wings = -F_w[0] if along_winds is None else along_winds[0]
            other_results["D_induced"] = D_induced_of_wings + sum(comp._D_induced for comp in fuselage_aero_components)
            if along_winds is not None:  # With `added_velocity`: so `D` also holds the field's tilt of the wings' forces
                other_results["D_profile"] = along_winds[1] + sum(
                    comp.D - comp._D_induced for comp in fuselage_aero_components
                )

        results = get_loads(
            self.op_point,
            F_g_total,
            M_g_total,
            self.airplane,
            **other_results,
            wing_aero_components=wing_aero_components,
            fuselage_aero_components=fuselage_aero_components,
        )
        if F_inviscid is not None and along_winds is None:  # The rest: friction, pressure and waves, of sections and fuselages
            results["D_profile"] = results["D"] - results["D_induced"]
            results["CD_profile"] = results["CD"] - results["CD_induced"]
        return results

    def _wing_aerodynamics(self) -> AeroComponentResults:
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
        self._wing_indices = wing_indices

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
        self.n_panels = areas.shape[0]

        ##### Setup Operating Point
        if self.verbose:
            print("Calculating the freestream influence...")
        # For a vector of K operating points, the quantities of the panels get a first axis, of length K
        is_batch = _is_vectorized(self.op_point)
        op_point = self.op_point
        if is_batch:  # Every input with the axis of the batch, also those that are the same for all points
            shape = op_point._batch_shape()
            op_point = op_point.copy()
            op_point.atmosphere = self.op_point.atmosphere.copy()
            for (old, name), (new, _) in zip(
                self.op_point._inputs(), op_point._inputs()
            ):
                setattr(new, name, np.broadcast_to(getattr(old, name), shape))

        def at_points(x, n_axes: int = 1):
            """A quantity of the operating point, with axes for the panels (and their x, y, z) after the batch's."""
            return np.reshape(x, np.shape(x) + (1,) * n_axes) if is_batch else x

        steady_freestream_direction = (
            op_point.compute_freestream_direction_geometry_axes()
        )  # Direction the wind is GOING TO, in geometry axes coordinates
        steady_freestream_velocity = steady_freestream_direction * at_points(
            op_point._get_airspeed(self.airplane.wings)
        )

        rotation_freestream_velocities = (
            op_point.compute_rotation_velocity_geometry_axes(
                _relative_to(vortex_centers, self.xyz_ref)
            )
        )

        freestream_velocities = np.add(
            np.expand_dims(steady_freestream_velocity, -2),
            rotation_freestream_velocities,
        )
        # Nx3 (K x N x 3), represents the freestream velocity at each panel collocation point (c)
        velocity_changes_along_half_chord = (
            op_point.compute_rotation_velocity_geometry_axes(chord_vectors / 2)
        )
        # And across the chord, perpendicular to the lifting line, for the moment of the flow's curvature
        half_chords_across = -local_forward_direction * _as_column(chords * cos_sweeps / 2)
        velocity_changes_across_half_chord = op_point.compute_rotation_velocity_geometry_axes(half_chords_across)
        if self.added_velocity is not None:
            added_velocities = self.added_velocity(vortex_centers)
            freestream_velocities = freestream_velocities + added_velocities
            velocity_changes_along_half_chord = velocity_changes_along_half_chord + (
                self.added_velocity(vortex_centers + chord_vectors / 2)
                - added_velocities
            )
            velocity_changes_across_half_chord = velocity_changes_across_half_chord + (
                self.added_velocity(vortex_centers + half_chords_across) - added_velocities
            )

        # freestream_influences = np.sum(freestream_velocities * normal_directions, axis=1)

        ### Save things to the instance for later access
        self.steady_freestream_velocity = steady_freestream_velocity
        self.steady_freestream_direction = steady_freestream_direction
        self.freestream_velocities = freestream_velocities
        if not self._is_guess:  # (`NonlinearLiftingLine` warns itself)
            _check_flow_along_lifting_lines("LiftingLine", freestream_velocities, normal_directions, local_forward_direction)

        ##### Compute the flow at each section, in the plane perpendicular to the lifting line
        # Rotation rates curve the flow along the chord. By thin-airfoil theory, the lift is that of
        # the angle of attack at 3/4 of the chord, and the curvature adds a moment (`_get_moment_of_curvature()`). The
        # same holds for `added_velocity`.
        V_normal = np.sum(
            (freestream_velocities + velocity_changes_along_half_chord) * normal_directions, axis=-1
        )
        V_normal_changes_across = np.sum(velocity_changes_across_half_chord * normal_directions, axis=-1)
        V_aft = np.sum(freestream_velocities * -local_forward_direction, axis=-1)
        V_aft = V_aft + 1e-30  # Not 0 in still air, where the angle has no gradient
        V_perpendicular = (V_normal**2 + V_aft**2) ** 0.5

        machs = V_perpendicular / at_points(op_point.atmosphere.speed_of_sound())
        Res = np.maximum(  # NeuralFoil takes the logarithm
            V_perpendicular
            * chords
            / at_points(op_point.atmosphere.kinematic_viscosity()),
            1,
        )

        airfoil_stack = _AirfoilStack(airfoils, self.section_model, self._get_section_inputs())
        stacked_control_surfaces = _stack_control_surfaces(control_surfaces)
        section_cos_sweeps = cos_sweeps
        n_points = len(op_point)
        if is_batch:  # One stack of the sections of all operating points, one point after the other
            airfoil_stack = airfoil_stack.take(
                np.tile(np.arange(len(airfoils)), n_points)
            )
            # A deflection can be a vector of the batch, too (`_takes_batches_of_deflections`)
            stacked_control_surfaces = _stack_control_surfaces_of_points(control_surfaces, n_points)
            section_cos_sweeps = np.reshape(np.ones((n_points, 1)) * cos_sweeps, -1)

        def flat(x):
            return np.reshape(x, -1) if is_batch else x

        def unflat(x):
            return np.reshape(x, (n_points, -1)) if is_batch else x

        # Not `self` in the functions of the residual: it stores the root, which would keep it alive through PyTorch's graph
        # (see `np.differentiate_root()`)
        settings = dict(model_size=self.model_size, n_crit=self.n_crit, xtr_upper=self.xtr_upper, xtr_lower=self.xtr_lower)

        def get_section_aerodynamics(alphas):
            aero = _get_swept_section_aerodynamics(
                airfoil_stack,
                alphas=flat(alphas),
                cos_sweeps=section_cos_sweeps,
                Re=flat(Res),
                mach=flat(machs),
                control_surfaces=stacked_control_surfaces,
                **settings,
            )
            return {key: unflat(value) for key, value in aero.items()}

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
                lifting_lines=lifting_lines,
            )
        )

        AIC = (
            u_centers_unit * _as_column(normal_directions[:, 0])
            + v_centers_unit * _as_column(normal_directions[:, 1])
            + w_centers_unit * _as_column(normal_directions[:, 2])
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
            V_normal_total = (V_normal + _apply(AIC, vortex_strengths)) * cos_sweeps
            V_squared = V_normal_total**2 + V_aft**2 + 1e-30  # Not 0 in still air
            return (
                np.arctan2d(V_normal_total, V_aft),
                AIC * np.expand_dims(np.degrees(cos_sweeps * V_aft / V_squared), -1),
            )

        def get_section_CLs(alphas):
            return get_section_aerodynamics(alphas)["CL"]

        # With numbers, the lift and its slopes come from one run, unless some airfoils have their own method
        lift_with_slopes = getattr(
            _get_swept_section_aerodynamics, "lift_with_slopes", lambda *_, **__: None
        )
        has_one_run = [True]
        # An airfoil's own method may need numbers. Then the slopes come from differences, as they only guide the steps.
        has_exact_slopes = [True]

        def get_residuals(vortex_strengths):
            """
            Compute by how much the lift coefficients differ, the slopes of the airfoils' ones, and the
            derivatives of the angles of attack by the vortex strengths.
            """
            alphas, alpha_influences = get_alphas(vortex_strengths)
            if has_one_run[0] and not (is_symbolic or has_tensors):
                lift = lift_with_slopes(
                    airfoil_stack,
                    alphas=flat(alphas),
                    cos_sweeps=section_cos_sweeps,
                    control_surfaces=stacked_control_surfaces,
                    Re=flat(Res),
                    mach=flat(machs),
                    model_size=self.model_size,
                    n_crit=self.n_crit,
                    xtr_upper=self.xtr_upper,
                    xtr_lower=self.xtr_lower,
                )
                if lift is not None:
                    CLs, CLas = map(unflat, lift)
                    return (
                        CL_per_vortex_strength * vortex_strengths - CLs,
                        CLas,
                        alpha_influences,
                    )
                has_one_run[0] = False
            CLs = get_section_CLs(alphas)
            if np.library_of(CLs) in ("torch", "jax"):
                CLas = np.stop_derivatives(
                    np.gradient_of(
                        lambda x: np.sum(get_section_CLs(x)), alphas, like=CLs
                    )
                )
            else:
                CLas = None
                if np.is_number(CLs) and has_exact_slopes[0]:
                    # Each lift depends on its own angle only, so one direction gives all slopes
                    try:
                        CLas = jacobian_of(lambda x: get_section_CLs(alphas + x), 0.0)
                    except NoValueYet as error:
                        if _get_own_airfoil_method(error) is None:
                            raise
                        has_exact_slopes[0] = False
                if CLas is None:
                    # Only for the steps, which converge with any slope close to this: with numbers that carry
                    # derivatives already, or with an airfoil's own method that needs numbers
                    CLas = (get_section_CLs(alphas + 1e-5) - CLs) / 1e-5
            return (
                CL_per_vortex_strength * vortex_strengths - CLs,
                CLas,
                alpha_influences,
            )

        def get_jacobian(CLas, alpha_influences, CL_per_vortex_strength=CL_per_vortex_strength):
            diagonal = (
                np.expand_dims(CL_per_vortex_strength, -1) * np.eye(len(chords))
                if is_batch
                else np.diag(CL_per_vortex_strength)
            )
            return diagonal - np.expand_dims(CLas, -1) * alpha_influences

        def take_steps(get_residuals, get_jacobian, thin_airfoil_CLas, vortex_strengths):
            """Solve with numbers from these strengths. Return the solution, its slopes, and whether it is solved."""
            for step in range(80):
                # Each operating point takes its own steps, as in a run of its own, until it is solved
                residuals, CLas, alpha_influences = get_residuals(vortex_strengths)
                largest_residual = np.max(np.abs(residuals), axis=-1, keepdims=True)
                is_solved = largest_residual < 1e-10
                if np.all(is_solved):
                    return vortex_strengths, CLas, True
                # Past stall, the slope is zero or negative. A small positive one keeps the steps
                # short. Close to a solution, the true slope is needed to stay there.
                CLas = np.where(
                    largest_residual > 1e-3,
                    np.maximum(CLas, 0.15 * thin_airfoil_CLas),
                    CLas,
                )
                change = _solve(get_jacobian(CLas, alpha_influences), residuals)
                # The few cases that are left after 50 steps jump back and forth across a solution, such as at
                # a kink in the lift curve of an airfoil at a low Reynolds number. Half steps end this.
                vortex_strengths = np.where(
                    is_solved,
                    vortex_strengths,
                    vortex_strengths - (change if step < 50 else change / 2),
                )
            return vortex_strengths, CLas, False

        def check_convergence(CL_errors, in_solve: bool = False) -> None:
            """
            Warn if the lift coefficients, by how much they are off at each operating point, are not solved: in a solve, raise.

            Steps that stop between their tolerance (1e-10) and 0.02, as where they jump back and forth across a kink of a
            lift curve at a low Reynolds number, count as solved, with numbers as in an optimization: that is within
            the accuracy of the sections' lift, and a point of an optimization so keeps its values, as a run with numbers
            does.
            """
            CL_error = np.max(CL_errors)
            if CL_error > 0.02:
                where = ""
                if is_batch:
                    points = np.flatnonzero(np.get_value(CL_errors) > 0.02)
                    where = f" at {len(points)} of {n_points} operating points (at {points[:10].tolist()} of the flat batch)"
                message = (
                    f"LiftingLine did not converge{where}: the lift coefficient of a wing section is off by {CL_error:.2g}.\n"
                    "This happens past stall, where lifting-line theory may have several solutions, or none."
                )
                if in_solve:  # This point of an optimization has no values, see `np.call_later()`
                    raise ValueError(message)
                warnings.warn(message + "\nTreat these results as rough estimates.", stacklevel=_user_stacklevel())

        thin_airfoil_CLas = 2 * np.pi * np.radians(1) / cos_sweeps
        vortex_strengths = self._initial_vortex_strengths
        # The airfoils can contain variables or tensors, too
        is_symbolic = bool(_find_in(self, lambda x: np.is_symbolic(x) or None))
        has_tensors = not is_symbolic and _find_in(self, np.library_of) is not None
        if self.section_model is not None and not (is_symbolic or has_tensors or self._section_model_gives_numbers):
            # The arrays that the model holds, such as unknowns of an `Opti`, show only in its results: here at the
            # sections' angles in the freestream
            held = _refuse_held_tensors(self, get_section_aerodynamics(get_alphas(0 * V_normal)[0]))
            is_symbolic = np.is_symbolic(held)
            has_tensors = not is_symbolic and np.library_of(held) is not None

        def run_with_numbers(numbers):
            """The strengths from a run of a copy with numbers, for traced arrays. (Its warnings could not show there.)"""
            numbers.verbose = False
            numbers.added_velocity = _get_numbers_of_field(self.added_velocity)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                numbers.run()
            return (np.asarray(numbers.vortex_strengths, float),)

        if is_symbolic and _find_in(self, lambda x: np.library_of(x) == "jax" or None):
            # Traced by `jax.jit()` or `jax.vmap()`: a run with numbers, when the traced function runs. (Of a copy, which
            # keeps the attributes that it has now: the arrays set below are no inputs)
            (vortex_strengths,) = _solve_later(copy.copy(self), run_with_numbers, (np.shape(V_normal),))
        elif is_symbolic and _find_in(self, lambda x: np.library_of(x) == "torch" or None):
            # Traced by `torch.vmap()`, or a CUDA graph is captured: always the same steps (see `_find_root_near()`), from
            # the solution at the reference of `np.hold_at()` if there is one, else from that of thin airfoils, and NaN
            # where they do not converge. Their unknowns are the lift coefficients, whose size is 1. In a batch, a case
            # where they did not converge then solves alone, with its numbers, as in a loop.
            if _is_captured(self):
                (start,) = _solve_at_reference(self, run_with_numbers, "LiftingLine")
            else:
                residuals, _, alpha_influences = get_residuals(0 * V_normal)
                start = -_solve(get_jacobian(thin_airfoil_CLas, alpha_influences), residuals)
            _, CLas, alpha_influences = get_residuals(start)
            lift = _find_root_near(
                lambda CLs: CLs - get_section_CLs(get_alphas(CLs / CL_per_vortex_strength)[0]),
                CL_per_vortex_strength * start,
                np.expand_dims(CL_per_vortex_strength, -1) * np.linalg.inv(get_jacobian(CLas, alpha_influences)),
                scale=1,
            )
            vortex_strengths = lift / CL_per_vortex_strength
            field = self.added_velocity

            def has_numbers() -> bool:  # Not with an `added_velocity` that holds tensors of the batch
                return field is None or not np.is_symbolic(field(convert_like(np.zeros((1, 3)), vortex_strengths)))

            if not _is_captured(self):
                vortex_strengths = _solve_cases_left(copy.copy(self), vortex_strengths, run_with_numbers, has_numbers)
        elif is_symbolic:
            # The strengths from the steps with numbers, at each point where the optimizer evaluates the problem (see
            # `np.call_later()`), on one function of the engine, made once: of the residuals, slopes and influences at
            # any strengths, and of all the unknowns that they depend on, also those that a function such as the
            # `section_model` holds. `np.differentiate_root()` below gives the strengths their exact derivatives.
            from aerosandbox.optimization._block import newest_runs
            from aerosandbox.optimization.opti import _get_engine

            strengths = _unsolved.make_input(np.zeros(np.shape(V_normal)), "vortex_strengths")
            alphas, alpha_influences = get_alphas(strengths)
            parts = [
                CL_per_vortex_strength * strengths - get_section_CLs(alphas),
                np.gradient_of(lambda x: np.sum(get_section_CLs(x)), alphas),
                alpha_influences,
                CL_per_vortex_strength,
                thin_airfoil_CLas,
            ]
            unknowns = [node for node in _unsolved.in_order(parts) if node.fn is None and node.library is None]
            unknowns.remove(strengths.node)
            kept = {}  # The function of the engine

            def solve(*values):
                at = dict(zip(unknowns, values))

                def get_parts(vortex_strengths):
                    return _get_engine().evaluate(parts, {**at, strengths.node: vortex_strengths}, kept)

                residuals, _, alpha_influences, CL_per_vortex_strength, thin_airfoil_CLas = get_parts(
                    np.zeros(np.shape(V_normal))
                )
                jacobian = functools.partial(get_jacobian, CL_per_vortex_strength=CL_per_vortex_strength)
                solution, _, is_solved = take_steps(
                    lambda x: get_parts(x)[:3],
                    jacobian,
                    thin_airfoil_CLas,
                    -_solve(jacobian(thin_airfoil_CLas, alpha_influences), residuals),
                )
                if not is_solved:
                    check_convergence(np.max(np.abs(get_parts(solution)[0]), axis=-1), newest_runs.calls is not None)
                return (solution,)

            (vortex_strengths,) = call_later(
                solve, (np.shape(V_normal),), [_unsolved.Unsolved(node) for node in unknowns]
            )
        elif has_tensors:  # Take the steps with numbers
            numbers = self._get_numbers()
            numbers.verbose = False
            numbers.run()
            vortex_strengths = numbers.vortex_strengths
        else:
            if vortex_strengths is None:
                residuals, _, alpha_influences = get_residuals(0 * V_normal)
                vortex_strengths = -_solve(
                    get_jacobian(thin_airfoil_CLas, alpha_influences), residuals
                )
            vortex_strengths, CLas, _ = take_steps(get_residuals, get_jacobian, thin_airfoil_CLas, vortex_strengths)
        # The slopes at the solution: exact with numbers, unless an airfoil's own method needs them
        self._section_CL_slopes = None if has_tensors or is_symbolic else CLas

        if has_tensors or is_symbolic:
            # Don't differentiate through the solve, which would be slow, but take the derivatives from the
            # equations that it solves, with `np.differentiate_root()`: its Jacobian must be exact for that.
            vortex_strengths = np.stop_derivatives(vortex_strengths)
            if is_symbolic:
                alphas, alpha_influences = get_alphas(vortex_strengths)
                CLas = np.gradient_of(lambda x: np.sum(get_section_CLs(x)), np.stop_derivatives(alphas))
            else:
                _, CLas, alpha_influences = get_residuals(vortex_strengths)
                if np.library_of(CLas) not in ("torch", "jax"):  # Numbers with derivatives
                    CLas = numbers._section_CL_slopes
            jacobian = get_jacobian(CLas, alpha_influences)
            if is_batch:  # One matrix of all, as CasADi has no arrays of 3 axes
                jacobian = np.reshape(
                    np.stop_derivatives(np.reshape(jacobian, (-1, len(chords)))),
                    np.shape(jacobian),
                )
            else:
                jacobian = np.stop_derivatives(jacobian)

            def get_residuals_only(vortex_strengths):  # Those of `get_residuals()`, without its slopes
                return CL_per_vortex_strength * vortex_strengths - get_section_CLs(get_alphas(vortex_strengths)[0])

            vortex_strengths = np.differentiate_root(get_residuals_only, vortex_strengths, jacobian=jacobian)
        self.vortex_strengths = vortex_strengths

        ##### Evaluate the aerodynamics with induced effects
        self.alphas_deg, _ = get_alphas(vortex_strengths)
        section_aero = get_section_aerodynamics(self.alphas_deg)
        CDs = section_aero["CD"]
        CMs = section_aero["CM"] + _get_moment_of_curvature(
            V_normal_changes_across, V_normal + _apply(AIC, vortex_strengths), V_aft, machs
        )

        if not np.is_symbolic(vortex_strengths) and not self._is_guess:
            check_convergence(
                np.max(
                    np.abs(CL_per_vortex_strength * vortex_strengths - section_aero["CL"]),
                    axis=-1,
                )
            )

        ##### Calculate forces
        ### Calculate Near-Field Forces and Moments
        # Governing Equation: The force on a straight, small vortex filament is F = rho * cross(V, l) * gamma,
        # where rho is density, V is the velocity vector, cross() is the cross product operator,
        # l is the vector of the filament itself, and gamma is the circulation.

        if self.verbose:
            print("Calculating induced forces on each panel...")
        # Calculate the induced velocity at the center of each bound leg

        velocities = freestream_velocities + np.stack(
            [
                _apply(influence, vortex_strengths)
                for influence in (u_centers_unit, v_centers_unit, w_centers_unit)
            ],
            axis=-1,
        )

        velocity_magnitudes = (np.sum(velocities**2, axis=-1) + 1e-30) ** 0.5

        # Calculate forces_inviscid_geometry, the force on the ith panel. Note that this is in GEOMETRY AXES,
        # not WIND AXES or BODY AXES.
        Vi_cross_li = np.cross(velocities, vortex_bound_leg, axis=-1)

        density = op_point.atmosphere.density()
        forces_inviscid_geometry = (
            at_points(density, 2)
            * Vi_cross_li
            * np.expand_dims(self.vortex_strengths, -1)
        )
        moments_inviscid_geometry = np.cross(
            _relative_to(vortex_centers, self.xyz_ref),
            forces_inviscid_geometry,
        )

        # Add the loads on the chordwise legs, which run from the bound legs to the trailing edge
        leg_forces_geometry, leg_moments_geometry = _compute_chordwise_leg_loads(
            op_point=op_point,
            xyz_ref=self.xyz_ref,
            left_vortex_vertices=left_vortex_vertices,
            right_vortex_vertices=right_vortex_vertices,
            left_trailing_edge_vertices=left_wake_vertices,
            right_trailing_edge_vertices=right_wake_vertices,
            vortex_strengths=np.transpose(
                np.reshape(self.vortex_strengths, (-1, len(chords)))
            ),
            added_velocity=self.added_velocity,
        )
        if is_batch:  # From N x K components to K x N x 3
            leg_forces_geometry, leg_moments_geometry = [
                [np.expand_dims(np.transpose(x), -1) for x in loads]
                for loads in (leg_forces_geometry, leg_moments_geometry)
            ]
        forces_inviscid_geometry = forces_inviscid_geometry + np.concatenate(
            leg_forces_geometry, axis=-1
        )
        moments_inviscid_geometry = moments_inviscid_geometry + np.concatenate(
            leg_moments_geometry, axis=-1
        )

        # Calculate total forces and moments
        force_inviscid_geometry = np.sum(forces_inviscid_geometry, axis=-2)
        moment_inviscid_geometry = np.sum(moments_inviscid_geometry, axis=-2)

        # Compute pitching moment

        bound_leg_YZ = np.concatenate(  # Same as vortex_bound_leg, but with x-components zeroed out.
            [
                np.zeros((self.n_panels, 1)),
                vortex_bound_leg[:, 1:],
            ],
            axis=1,
        )  # Note: a copy, so that we don't modify `self.vortex_bound_leg` in-place.
        moments_pitching_geometry = (
            np.expand_dims(0.5 * at_points(density) * V_perpendicular**2, -1)
            * np.expand_dims(CMs, -1)
            * _as_column(chords**2)
            * bound_leg_YZ
        )
        moment_pitching_geometry = np.sum(moments_pitching_geometry, axis=-2)

        if self.verbose:
            print("Calculating profile forces and moments...")
        # Like the lift and moment coefficients, those of drag are based on the speed of the freestream.
        # (With the local speed, the drag would grow without limit next to a strong trailing vortex.)
        forces_profile_geometry = (
            0.5
            * at_points(density, 2)
            * np.expand_dims(np.sum(freestream_velocities**2, axis=-1), -1)
            * velocities
            / np.expand_dims(velocity_magnitudes, -1)
            * np.expand_dims(CDs, -1)
            * _as_column(areas)
        )
        # In rotation, the air does no work on a section's moment C (see the class's docstring), so its force has
        # omega . C / |u| along its flow u, that of the freestream and the rotation (none in still air).
        rotation_g = (-op_point.p, op_point.q, -op_point.r)
        couple_powers = sum(
            at_points(w) * moments_pitching_geometry[..., i]
            for i, w in enumerate(rotation_g)
        )
        forces_profile_geometry = (
            forces_profile_geometry
            + freestream_velocities
            * np.expand_dims(
                couple_powers / (np.sum(freestream_velocities**2, axis=-1) + 1e-30), -1
            )
        )

        moments_profile_geometry = np.cross(
            _relative_to(vortex_centers, self.xyz_ref),
            forces_profile_geometry,
        )
        force_profile_geometry = np.sum(forces_profile_geometry, axis=-2)
        moment_profile_geometry = np.sum(moments_profile_geometry, axis=-2)

        if self.verbose:
            print("Calculating total forces and moments...")

        force_total_geometry = np.add(force_inviscid_geometry, force_profile_geometry)
        moment_total_geometry = (
            np.add(moment_inviscid_geometry, moment_profile_geometry)
            + moment_pitching_geometry
        )

        # With `added_velocity`, the drag of each strip's forces along the wind that it meets, of the freestream and the
        # field. (The rotation tilts these winds too, but its tilt of the lift stays in the induced drag, as it was.)
        drags_along_winds = None
        if self.added_velocity is not None:
            winds = freestream_velocities - rotation_freestream_velocities
            directions = winds / np.expand_dims((np.sum(winds**2, axis=-1) + 1e-30) ** 0.5, -1)
            drags_along_winds = tuple(
                np.sum(np.sum(forces * directions, axis=-1), axis=-1)
                for forces in (forces_inviscid_geometry, forces_profile_geometry)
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
            _F_g_inviscid=force_inviscid_geometry,
            _D_along_winds=drags_along_winds,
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
        _get_single_operating_point(self.op_point, "The velocity field of LiftingLine")
        if vortex_strengths is None:
            try:
                vortex_strengths = self.vortex_strengths
            except AttributeError:
                raise ValueError(
                    "`LiftingLine.vortex_strengths` doesn't exist, so you need to pass in the `vortex_strengths` parameter."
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
                _relative_to(
                    points,
                    _get_single_reference_point(self.xyz_ref, "The velocity field of LiftingLine"),
                )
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

    def _calculate_fuselage_influences(self, points: np.ndarray) -> np.ndarray:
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
            A Nx3 array of the fuselage-induced velocity at those points, after the batch axes of the operating point, if
            any. Given in geometry axes.
        """
        centers, area_changes = [], []
        for fuselage in self.airplane.fuselages:
            xyz_c = np.stack([xsec.xyz_c for xsec in fuselage.xsecs], axis=0)
            radii = np.array([xsec.width / 2 for xsec in fuselage.xsecs])
            centers.append((xyz_c[1:, :] + xyz_c[:-1, :]) / 2)
            area_changes.append(np.diff(np.pi * radii**2))

        centers = np.concatenate(centers, axis=0)
        freestream_x_component = (
            self.op_point.compute_freestream_velocity_geometry_axes()[..., 0]
        )  # TODO add in rotation corrections, add in doublets for alpha
        # (batch, source), with the sources a row: a vector would multiply a column of as many operating points as an
        # ambiguous pair, which arrays of an optimization refuse
        area_changes = np.concatenate(area_changes)
        sigmas = np.expand_dims(freestream_x_component, -1) * np.reshape(
            area_changes, (1,) * np.ndim(freestream_x_component) + (-1,)
        )

        u_induced_fuse, v_induced_fuse, w_induced_fuse = (
            calculate_induced_velocity_point_source(
                x_field=_as_column(points[:, 0]),
                y_field=_as_column(points[:, 1]),
                z_field=_as_column(points[:, 2]),
                x_source=_as_row(centers[:, 0]),
                y_source=_as_row(centers[:, 1]),
                z_source=_as_row(centers[:, 2]),
                sigma=np.expand_dims(sigmas, -2),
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

        fuselage_influences_x = np.sum(u_induced_fuse, axis=-1)
        fuselage_influences_y = np.sum(v_induced_fuse, axis=-1)
        fuselage_influences_z = np.sum(w_induced_fuse, axis=-1)

        fuselage_influences = np.stack(
            [fuselage_influences_x, fuselage_influences_y, fuselage_influences_z],
            axis=-1,
        )

        return fuselage_influences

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
        _get_single_operating_point(self.op_point, "LiftingLine.draw()")
        if show_kwargs is None:
            show_kwargs = {}

        if c is None:
            c = np.reshape(self.vortex_strengths, -1)  # Also of a batch of one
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
