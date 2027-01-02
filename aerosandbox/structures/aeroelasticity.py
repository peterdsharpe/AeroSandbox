import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import jacobian_of
from aerosandbox.numpy.calculus import _find_root_near
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _components,
    _get_single_operating_point,
)
from aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import VortexLatticeMethod
from aerosandbox.common import (
    AeroSandboxObject,
    ImplicitAnalysis,
    _Default,
    _runs_on_batches,
    _is_captured,
    _solve_at_reference,
    _solve_later,
    _find_in,
    _solve_with_numbers,
    _map_tensors,
    _Results,
)
from aerosandbox.geometry import Airplane, Wing
from aerosandbox.geometry.airplane import _index_of_wing
from aerosandbox.geometry._common import stack_attribute
from aerosandbox.numpy.typing import ArrayLike, PointLike, Scalar
from aerosandbox.optimization.opti import Opti
from aerosandbox.performance import OperatingPoint
from aerosandbox.weights import MassProperties


def _get_rotation_matrix(rotation_vector: np.ndarray) -> np.ndarray:
    """
    Get the rotation matrix for a small rotation, given by its axis times its angle [radians].

    This is Cayley's formula. It is always a pure rotation, by 2 * arctan(angle / 2), and it is smooth
    at zero, unlike Rodrigues' formula.
    """
    x, y, z = [rotation_vector[i] / 2 for i in range(3)]
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 / (1 + x**2 + y**2 + z**2) * (skew + skew @ skew)


# (Without `eq=False`, `==` would fail for arrays.)
@dataclass(eq=False)
class _Mass(AeroSandboxObject):
    """
    A mass on a wing, such as an engine, or the distributed mass of the wing itself.

    Each attribute has one value for each element of the beam: the mass [kg], the vector from the
    middle of the element to its center [m], and its inertia tensor about this center [kg m^2].
    """

    mass: np.ndarray
    offsets: Sequence[np.ndarray]
    inertias: Sequence[np.ndarray]


@dataclass(eq=False)
class _Beam(AeroSandboxObject):
    """
    The undeformed beam: its `n` elements, and its `n + 1` stations at their ends.

    Attributes
    ----------
    wings : list[Wing]
        The wings of the airplane, divided into strips. Those of the flexible wing are the elements.
    n : int
        The number of elements.
    xsecs : list[int]
        Which stations are at the cross-sections that the user gave.
    frames : list[tuple]
        For each station, the directions along the chord, along the span, and normal to these.
    points : np.ndarray
        The stations, on the elastic axis [m].
    vectors : np.ndarray
        The elements, from one station to the next [m].
    axes : np.ndarray
        For each element, a matrix whose columns are the axes about which it bends up, twists
        nose-up, and bends forward.
    chords : np.ndarray
        The chord at the middle of each element [m].
    span_directions : np.ndarray
        For each element, the axis about which its strip of the wing changes its angle of attack.
    flexibilities : list[np.ndarray]
        For each of the axes, how much each element turns per unit of moment [rad / (N m)].
    masses : list[_Mass]
        The mass of the wing itself, and then the point masses.
    """

    # Counts and indices, which fix the layout of the model
    _decides_the_model = (
        "n",
        "xsecs",
    )

    wings: list[Wing]
    n: int
    xsecs: list[int]
    frames: list[tuple]
    points: np.ndarray
    vectors: np.ndarray
    axes: np.ndarray
    chords: np.ndarray
    span_directions: np.ndarray
    flexibilities: list[np.ndarray]
    masses: list[_Mass]


@dataclass(eq=False)
class _Shape(AeroSandboxObject):
    """
    The shape of the deformed beam.

    Attributes
    ----------
    points : list[np.ndarray]
        The stations [m].
    turns, middle_turns : list[np.ndarray]
        The matrices that turn the undeformed wing to the deformed one, at the stations and at the
        middle of the elements.
    twist_deg : np.ndarray
        The change of the twist angle at each station [degrees].
    """

    points: list[np.ndarray]
    turns: list[np.ndarray]
    middle_turns: list[np.ndarray]
    twist_deg: np.ndarray


class AeroelasticAnalysis(ImplicitAnalysis):
    """
    Analyzes an airplane with a flexible wing: its shape in flight, its lift and drag, the loads inside
    the wing, and the speeds at which the wing diverges and flutters.

    The air loads come from `VortexLatticeMethod`, on the wing in its deformed shape. The wing is a
    beam along its elastic axis, the line of its sections' shear centers. For one tube spar, that is
    the spar; for a D-box it lies well ahead of the web: `WingStructure.sections()` gives it
    (`shear_center_x_over_c`, a fraction of the chord at each station, normal to the spar, per length along it).
    The beam is clamped at the wing's root: its first cross-section, or its last for a symmetric wing of which only
    that one lies on the plane of symmetry, as one drawn from its tip to y = 0. So a symmetric wing drawn from its tip
    with a gap at its root is clamped at its tip, with a warning: draw it from its root.
    It bends and twists under the air loads and its own weight. The wing may be swept: bending then
    also changes the angle of attack.

    The rotations of the beam may be large, as in Hodges, "Geometrically Exact, Intrinsic Theory for
    Dynamics of Curved and Twisted Anisotropic Beams", AIAA Journal 41(6), 2003, and the unknowns are its
    curvatures, as in Su and Cesnik, "Strain-Based Geometrically Nonlinear Beam Formulation for
    Modeling Very Flexible Aircraft", International Journal of Solids and Structures 48, 2011. Shear
    and stretch are left out, as are the restraint of warping at the root and any coupling of bending
    and torsion inside the material.

    Limitations:

    - Both halves of a symmetric wing deform like its right half. So don't use this for the effect of
      ailerons, sideslip or roll.
    - Only one wing is flexible.
    - "Up" is the upper side of the airfoils, and "nose-up" is about the span, as in `WingXSec`: so a wing
      that is not symmetric and runs from its root to the left has the loads of the mirror image of the
      right one, with the same signs.
    - The lift has no stall. See `VortexLatticeMethod.get_spanwise_loads(include_stall_margin=True)`.
    - The lift and the pitching moment are inviscid. At Reynolds numbers below about 100,000, the
      boundary layer takes away much of a cambered airfoil's pitching moment, so the twist comes out
      too large: for a 4.8% cambered airfoil at 30,000, by 2 to 2.5 times (NeuralFoil and XFoil agree
      on the airfoil's moment there).

    Examples
    --------
    >>> wing = airplane.wings[0]
    >>> spar = asb.structures.TubeSection(
    >>>     diameter=np.array([0.1 * xsec.chord for xsec in wing.xsecs]),
    >>>     wall_thickness=1e-3,
    >>>     material=asb.structures.laminate(0.6, 0.4, allowable_strain=0.004),
    >>> )
    >>> analysis = asb.AeroelasticAnalysis(
    >>>     airplane=airplane,
    >>>     op_point=asb.OperatingPoint(velocity=20, alpha_deg=4),
    >>>     EI=spar.EI,
    >>>     GJ=spar.GJ,
    >>>     axis_x_over_c=0.3,
    >>>     mass_per_length=spar.mass_per_length + 0.5,
    >>>     mass_x_over_c=0.4,
    >>> )
    >>> aero = analysis.run()
    >>> aero["CL"], aero["CD"], aero["heave"][-1], aero["twist_deg"][-1], aero["bending_moment"][0]
    >>> analysis.get_divergence_speed(), analysis.get_flutter_speed()

    To trim the airplane, with the wing in its deformed shape:

    >>> import functools
    >>> trim = asb.Trim(
    >>>     airplane=airplane,
    >>>     op_point=asb.OperatingPoint(velocity=20),
    >>>     mass_props=mass_props,
    >>>     controls=["Elevator"],
    >>>     analysis=functools.partial(
    >>>         asb.AeroelasticAnalysis, EI=spar.EI, GJ=spar.GJ, axis_x_over_c=0.3
    >>>     ),
    >>> )
    """

    # Counts and indices, which fix the layout of the model
    _decides_the_model = (
        "min_strips_per_wing",
        "chordwise_resolution",
        "wing",
    )

    _derived_in_old_versions = ("_beam", "_undeformed_vlm", "_rotations")
    # The name of 4.6, which works until version 6 (see `aerosandbox._renamed`); in the other analyses,
    # `spanwise_resolution` is that of each section
    _old_names = {"spanwise_resolution": "min_strips_per_wing"}

    # For analyses that were saved before AeroSandbox 5.0, which do not have these
    n_crit = 9.0
    xtr_upper = 1.0
    xtr_lower = 1.0

    # The moment reference point, if given; see `__init__()`
    xyz_ref = _Default(lambda self: self.airplane.xyz_ref)

    @ImplicitAnalysis.initialize
    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        EI: ArrayLike,
        GJ: ArrayLike,
        axis_x_over_c: Scalar,
        *,
        EI_chordwise: ArrayLike | None = None,
        mass_per_length: ArrayLike = 0.0,
        mass_x_over_c: Scalar | None = None,
        pitch_inertia_per_length: ArrayLike | None = None,
        point_masses: Sequence[MassProperties] = (),
        load_factor: Scalar = 1.0,
        wing: Wing | str | int = 0,
        xyz_ref: PointLike | Sequence[Any] | None = None,
        min_strips_per_wing: int = 16,
        chordwise_resolution: int = 8,
        include_profile_drag: bool = False,
        g: float = 9.81,
        n_crit: Scalar = 9.0,
        xtr_upper: Scalar = 1.0,
        xtr_lower: Scalar = 1.0,
        opti: Opti | None = None,
    ):
        """
        Initialize an AeroelasticAnalysis.

        Quantities along the wing are single values, or arrays with one value for each cross-section of
        the wing. They vary linearly in between. If the wing is tapered, its stiffness doesn't, so give
        the wing enough cross-sections first, with `Wing.subdivide_sections()`.

        Parameters
        ----------
        airplane : Airplane
            The airplane, in the shape that it has without loads (the jig shape).
        op_point : OperatingPoint
            The operating point. With arrays, `run()` takes a batch of operating points of any
            shape, one after the other, and each of its results has the shape of the batch,
            followed by its own axes (as `"heave"`, with one value for each cross-section). The
            other methods take a single operating point.
        EI : ArrayLike
            The stiffness of the wing in up-and-down bending [N m^2]. See, e.g.,
            `aerosandbox.structures.TubeSection`.
        GJ : ArrayLike
            The stiffness of the wing in torsion [N m^2].
        axis_x_over_c : Scalar
            Where along the chord the elastic axis is, as a fraction of the chord: the line where a
            force bends the wing without twisting it (the shear center). For a wing with one tube spar,
            this is the spar; for a built-up wing, `WingStructure.sections()` gives it. [-]
        EI_chordwise : ArrayLike | None
            The stiffness of the wing in fore-and-aft bending [N m^2]. By default, the wing does not
            bend this way.
        mass_per_length : ArrayLike
            The mass of the wing per meter of its length [kg/m]. Its weight relieves the lift.
        mass_x_over_c : Scalar | None
            Where along the chord the center of this mass is, as a fraction of the chord [-]. By
            default, `run()` takes it to be on the elastic axis. `get_flutter_speed()` needs the real
            value, often 0.4 to 0.45, since this matters most for flutter: farther aft is worse.
        pitch_inertia_per_length : ArrayLike | None
            The moment of inertia of this mass in pitch, about its own center, per meter of length
            [kg m]. Only used for flutter. By default, that of a mass that is spread evenly along the
            chord, `mass_per_length * chord**2 / 12`, which is an upper limit for most wings.
        point_masses : Sequence[MassProperties]
            Masses that hang on the wing, such as engines and batteries, with their centers of gravity
            in geometry axes. For a symmetric wing, give only those on the right half. Their moments of
            inertia are only used for flutter.
        load_factor : Scalar
            The load factor: 1 in level flight. It multiplies the weight of the masses. The lift
            follows from `op_point`, so choose the angle of attack to match, or use an `opti`. [-]
        wing : Wing | str | int
            Which wing of the airplane is flexible: the wing, its name, or its index in `airplane.wings`. The other
            wings are rigid. It is kept as `analysis.wing`, the index.
        xyz_ref : PointLike | Sequence[Any] | None
            The moment reference point, in geometry axes [m]. Defaults to `airplane.xyz_ref`.
        min_strips_per_wing : int
            The least number of strips along each wing (or half of it, if it is symmetric). Each
            section is divided evenly to reach it.
        chordwise_resolution : int
            The number of panels along the chord. With a cambered airfoil, few panels underestimate its
            nose-down moment: that of a DAE11 is off by 8% with 4 panels and by 3% with 8. In an
            `opti`, 4 panels save time.
        include_profile_drag : bool
            If True, adds the friction and pressure drag of the wings; see `VortexLatticeMethod`.
        g : float
            Gravitational acceleration [m/s^2].
        n_crit : Scalar
            The e^N criterion of transition of the boundary layer, for the profile drag; see
            `VortexLatticeMethod`.
        xtr_upper : Scalar
            Where transition is forced on the upper surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
        xtr_lower : Scalar
            Where transition is forced on the lower surface of the airfoils, as a fraction of the chord. 1 means
            free transition.
        opti
            An asb.Opti environment.

            If provided, `run()` adds the deformation as unknowns and the equations to that instance,
            and does not solve them. After `sol = opti.solve()`, use `sol(aero)`. This does not check
            whether the airplane flies faster than its wing diverges, so check the final design with
            `get_divergence_speed()`.

            If not provided, `run()` solves the equations.
        """
        super().__init__()

        self.airplane = airplane
        self.op_point = op_point
        self.EI = EI
        self.GJ = GJ
        self.axis_x_over_c = axis_x_over_c
        self.EI_chordwise = EI_chordwise
        self.mass_per_length = mass_per_length
        self.mass_x_over_c = mass_x_over_c
        self.pitch_inertia_per_length = pitch_inertia_per_length
        self.point_masses = point_masses
        self.load_factor = load_factor
        if isinstance(wing, (Wing, str)):
            wing = _index_of_wing(airplane.wings, wing, index=True)
        self.wing = range(len(airplane.wings))[wing]  # Checks the range
        self.xyz_ref = xyz_ref
        self.min_strips_per_wing = min_strips_per_wing
        self.chordwise_resolution = chordwise_resolution
        self.include_profile_drag = include_profile_drag
        self.g = g
        self.n_crit = n_crit
        self.xtr_upper = xtr_upper
        self.xtr_lower = xtr_lower

        self._make_beam()  # Checks the inputs; each method makes the beam again, from the inputs as they are then
        airplane.wings[self.wing]._warn_if_root_is_far("`AeroelasticAnalysis` clamps it there.")

    def _make_beam(self) -> _Beam:
        """
        Divide the wings into strips, and describe the undeformed beam: its stations at the edges of
        the N strips, and its N elements in between. Made from the inputs as they are, by each method that needs it.
        """
        wings = []
        is_reversed = False
        for i, wing in enumerate(self.airplane.wings):
            if i == self.wing and np.get_value(wing._root_is_last()) == 1:
                # Given from the tip: the same wing from its root, where it is clamped
                wing, is_reversed = wing._reversed(), True
            # A smooth wing (as placed, its straight pieces) is divided along its curve, by its own cross-sections
            n_sections = len((wing if wing._curve is None else wing._curve).xsecs) - 1
            ratio = -(-self.min_strips_per_wing // n_sections)  # Rounded up
            if ratio > 1:
                wing = wing.subdivide_sections(ratio)
            wings.append(wing)
            if i == self.wing:
                n_xsecs = n_sections + 1
                beam_ratio = (len(wing.xsecs) - 1) // n_sections  # Strips per cross-section given
        wing = wings[self.wing]
        n = len(wing.xsecs) - 1

        if not all(wing._section_has_span(i) for i in range(n)):
            raise ValueError(
                "The flexible wing has two cross-sections at the same place along the span (a step). "
                "Make the transition at least a 50th as long as the change in chord."
            )

        def at_elements(x, name):
            """Get the values at the middle of each element, from those at the cross-sections."""
            if np.length(x) not in (1, n_xsecs):
                raise ValueError(
                    f"`{name}` must be a single value, or have one value for each of the wing's "
                    f"{n_xsecs} cross-sections, but it has {np.length(x)}."
                )
            x = (np.array(x) if np.length(x) == n_xsecs else x) * np.ones(n_xsecs)
            if is_reversed:  # Given for the cross-sections from the tip
                x = x[np.arange(n_xsecs)[::-1]]
            s = (np.arange(n) + 0.5) / beam_ratio
            section = np.floor(s).astype(int)
            fraction = s - section
            return x[section] * (1 - fraction) + x[section + 1] * fraction

        xg, yg, zg = wing._compute_frames()
        points = wing._compute_points(self.axis_x_over_c)
        vectors = points[1:] - points[:-1]
        lengths = np.linalg.norm(vectors, axis=1)

        ### The axes of each element, about which it bends up, twists nose-up, and bends forward. Up and nose-up are as in
        # the frames, whose y-axes run from -y to +y whatever the order of the cross-sections; bending up turns the tip up.
        sign = wing._span_sign()
        along = vectors / lengths[:, None]
        normal = np.cross(xg[:-1] + xg[1:], sign * along)
        normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        axes = np.stack([np.cross(along, normal), sign * along, normal], axis=2)

        ### The curvature (times the length) of each element per unit of moment, about these axes
        flexibilities = [
            lengths / at_elements(stiffness, name)
            for name, stiffness in dict(
                EI=self.EI, GJ=self.GJ, EI_chordwise=self.EI_chordwise
            ).items()
            if stiffness is not None
        ]

        ### The masses: for each, its share in each element, and its offset from the element's middle
        middles = (points[:-1] + points[1:]) / 2
        xsec_chords = stack_attribute(wing.xsecs, "chord")
        chords = (xsec_chords[:-1] + xsec_chords[1:]) / 2
        mass_per_length = at_elements(self.mass_per_length, "mass_per_length")
        pitch_inertia_per_length = (
            mass_per_length * chords**2 / 12
            if self.pitch_inertia_per_length is None
            else at_elements(self.pitch_inertia_per_length, "pitch_inertia_per_length")
        )
        span_directions = (yg[:-1] + yg[1:]) / 2
        chord_vectors = xsec_chords[:, None] * xg
        mass_offset = (
            0 if self.mass_x_over_c is None else self.mass_x_over_c - self.axis_x_over_c
        )
        masses = [
            _Mass(
                mass=lengths * mass_per_length,
                offsets=mass_offset * (chord_vectors[:-1] + chord_vectors[1:]) / 2,
                inertias=(lengths * pitch_inertia_per_length)[:, None, None]
                * span_directions[:, :, None]
                * span_directions[:, None, :],
            )
        ]
        span_direction = points[-1] - points[0]
        span_direction = np.array([0, span_direction[1], span_direction[2]])

        def along_span(point):
            return np.dot(point - points[0], span_direction)

        for mass_props in self.point_masses:
            location = np.array(mass_props.xyz_cg)
            s = along_span(location)
            # It may hang below the root or stand above the tip, which with dihedral is a bit beyond them
            margin = np.linalg.norm(span_direction) * wing.xsecs[0].chord
            if not np.is_symbolic([s, margin]) and (
                not -margin <= s <= along_span(points[-1]) + margin
                or (wing.symmetric and location[1] < 0)
            ):
                raise ValueError(
                    f"The point mass at {location} m is not on the flexible wing. For a symmetric "
                    "wing, give only the masses on its right half."
                )
            # Share it between the two nearest elements, so that nothing jumps if it moves
            s_middles = along_span(middles)
            passed = np.clip((s - s_middles[:-1]) / np.diff(s_middles), 0, 1)
            passed = np.concatenate([np.ones(1), passed, np.zeros(1)])
            shares = passed[:-1] - passed[1:]
            foot = shares @ middles
            masses.append(
                _Mass(
                    mass=mass_props.mass * shares,
                    offsets=[location - foot] * n,
                    inertias=[
                        share * np.array(mass_props.inertia_tensor) for share in shares
                    ],
                )
            )

        return _Beam(
            wings=wings,
            n=n,
            xsecs=list(range(0, n + 1, beam_ratio)),
            frames=list(zip(xg, yg, zg)),
            points=points,
            vectors=vectors,
            axes=axes,
            chords=chords,
            span_directions=span_directions,
            flexibilities=flexibilities,
            masses=masses,
        )

    def _compute_shape(self, beam: _Beam, rotations: np.ndarray) -> _Shape:
        """
        Compute the shape of the deformed beam.

        Parameters
        ----------
        rotations : np.ndarray
            How much each element bends up, twists nose-up, and (optionally) bends forward: the
            curvature times the length [radians]. The bending of all elements comes first, etc.
        """
        n = beam.n
        points, turns, middle_turns = [beam.points[0]], [np.eye(3)], []
        for i in range(n):
            rotation_vector = sum(
                rotations[i + j * n] * beam.axes[i][:, j]
                for j in range(len(beam.flexibilities))
            )
            middle_turns.append(turns[-1] @ _get_rotation_matrix(rotation_vector / 2))
            points.append(points[-1] + middle_turns[-1] @ beam.vectors[i])
            turns.append(turns[-1] @ _get_rotation_matrix(rotation_vector))

        def get_twist_angle(chord_direction, span_direction):
            """Get the angle of the chord line with the x-axis, in the plane normal to the span."""
            y, z = span_direction[1], span_direction[2]
            down = (y * chord_direction[2] - z * chord_direction[1]) / np.sqrt(
                y**2 + z**2
            )
            return -np.degrees(np.arctan2(down, chord_direction[0]))

        twist = [
            get_twist_angle(turn @ x_axis, turn @ y_axis)
            - get_twist_angle(x_axis, y_axis)
            for turn, (x_axis, y_axis, _) in zip(turns, beam.frames)
        ]
        return _Shape(
            points=points,
            turns=turns,
            middle_turns=middle_turns,
            twist_deg=np.array(twist),
        )

    def _make_vlm(self, beam: _Beam, shape: _Shape | None = None) -> VortexLatticeMethod:
        """Make the aerodynamics analysis, for a deformed wing (by default, the undeformed one)."""
        wings = list(beam.wings)
        if shape is not None:
            displacements = [b - a for a, b in zip(beam.points, shape.points)]
            wings[self.wing] = wings[self.wing].deform(
                xyz_displacements=np.stack([np.array([d[i] for d in displacements]) for i in range(3)], axis=-1),
                twist_deg=shape.twist_deg,
                axis_x_over_c=self.axis_x_over_c,
            )
        # The coefficients keep the reference values of the shape without loads
        airplane = self.airplane._with_fixed_references()
        airplane.wings = wings
        return VortexLatticeMethod(
            airplane=airplane,
            op_point=self.op_point,
            xyz_ref=self.xyz_ref,
            spanwise_resolution=1,  # The strips are the elements of the beam
            chordwise_resolution=self.chordwise_resolution,
            include_profile_drag=self.include_profile_drag,
            n_crit=self.n_crit,
            xtr_upper=self.xtr_upper,
            xtr_lower=self.xtr_lower,
        )

    def _compute_internal_loads(
        self, beam: _Beam, shape: _Shape, vlm: VortexLatticeMethod
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Sum the loads outboard of each station of the deformed beam.

        Returns the forces [N] and the moments about the stations [Nm], as [x, y, z] in geometry axes.
        """
        n = beam.n

        ### The air loads on each element, with the moments about the origin
        strips = range(*vlm._strips[self.wing, "right"])
        forces, moments = [
            vlm._sum_over_strips(_components(loads), strips)
            for loads in (vlm.forces_geometry, vlm.moments_geometry)
        ]
        xyz_ref = np.array(self.xyz_ref)
        forces = [np.array([x[i, 0] for x in forces]) for i in range(n)]
        moments = [
            np.array([x[i, 0] for x in moments]) + np.cross(xyz_ref, forces[i])
            for i in range(n)
        ]

        ### The weights, along the direction opposite to the lift
        down = np.array(
            self.op_point.convert_axes(0, 0, 1, from_axes="wind", to_axes="geometry")
        )
        for i in range(n):
            middle = (shape.points[i] + shape.points[i + 1]) / 2
            for mass in beam.masses:
                weight = self.load_factor * self.g * mass.mass[i] * down
                arm = middle + shape.middle_turns[i] @ mass.offsets[i]
                forces[i] = forces[i] + weight
                moments[i] = moments[i] + np.cross(arm, weight)

        ### Sum from the tip to the root
        total_forces, total_moments = [np.zeros(3)], [np.zeros(3)]
        for force, moment in zip(reversed(forces), reversed(moments)):
            total_forces.insert(0, total_forces[0] + force)
            total_moments.insert(0, total_moments[0] + moment)
        return total_forces, [
            moment - np.cross(point, force)
            for moment, point, force in zip(total_moments, shape.points, total_forces)
        ]

    def _compute_rotations(
        self, beam: _Beam, shape: _Shape, moments: list[np.ndarray]
    ) -> np.ndarray:
        """Compute the `rotations` of the elements under the given moments at the stations [Nm]."""
        return np.concatenate(
            [
                flexibility
                * np.array(
                    [
                        np.dot(
                            shape.middle_turns[i] @ beam.axes[i][:, j],
                            (moments[i] + moments[i + 1]) / 2,
                        )
                        for i in range(beam.n)
                    ]
                )
                for j, flexibility in enumerate(beam.flexibilities)
            ]
        )

    def _make_undeformed_vlm(self, beam: _Beam) -> VortexLatticeMethod:
        """Make the aerodynamics analysis of the undeformed airplane, with its lattice."""
        vlm = self._make_vlm(beam)
        vlm._make_lattice()
        return vlm

    def _compute_strengths(
        self, beam: _Beam, vlm: VortexLatticeMethod, mach: float
    ) -> np.ndarray:
        """
        Compute the strengths of the vortices if the flow through each strip changes.

        `vlm` is that of `_make_undeformed_vlm()`. Returns an array with a row for each panel,
        and a column for each strip of the flexible wing (that of the right half; the left half changes
        in the same way): the vortex strength per unit of angle of attack of this strip [radians], and
        of airspeed [m].
        """
        AIC = sum(
            influence * normal
            for influence, normal in zip(
                vlm._compute_influences_on_panels(vlm.collocation_points, mach),
                _components(vlm.normal_directions),
            )
        )
        n = beam.n
        normal_velocities = np.zeros((len(vlm.collocation_points), n))  # A row for each panel, as in AIC
        for (wing, _), (start, stop) in vlm._strips.items():
            if wing == self.wing:
                normal_velocities[
                    start * self.chordwise_resolution : stop * self.chordwise_resolution
                ] = np.repeat(np.eye(n), self.chordwise_resolution, axis=0)
        return np.linalg.solve(AIC, -normal_velocities)

    def _compute_feedback(
        self, beam: _Beam, vlm: VortexLatticeMethod, mach: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Linearize the static aeroelastic feedback about the undeformed wing, at small angles of attack.

        Parameters
        ----------
        beam : _Beam
            That of `_make_beam()`.
        vlm : VortexLatticeMethod
            That of `_make_undeformed_vlm()`.
        mach : float
            The Mach number [-].

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            - The twist angle of each station [radians] per unit of each of the `rotations`.
            - The `rotations` per radian of twist of each station, and per Pa of dynamic pressure.
        """
        n = beam.n
        points = np.array(beam.points)
        axes = np.array(
            beam.axes
        )  # Indexed by the element, x/y/z, and the type of rotation

        ### Twist due to rotations of all elements inboard
        span_directions = np.array([frame[1] for frame in beam.frames])
        is_inboard = np.arange(n) < np.arange(n + 1)[:, None]
        twists = np.concatenate(
            [
                is_inboard * (span_directions @ axes[:, :, j].T)
                for j in range(len(beam.flexibilities))
            ],
            axis=1,
        )

        ### Lift due to twist
        strengths = self._compute_strengths(beam, vlm, mach)
        strengths = strengths @ (np.eye(n + 1)[:-1] + np.eye(n + 1)[1:]) / 2

        ### Rotations due to this lift: rho * V * strength * cross(V, bound leg)
        panels = np.arange(n * self.chordwise_resolution)
        element_of_panel = panels // self.chordwise_resolution
        forces = 2 * np.cross(np.array([1, 0, 0]), vlm.vortex_bound_leg[panels])
        rotations = []
        for j, flexibility in enumerate(beam.flexibilities):
            for i in range(n):
                # The mean of the moments at both stations of the element
                moments = sum(
                    (element_of_panel >= station)[:, None]
                    * np.cross(vlm.vortex_centers[panels] - points[station], forces)
                    for station in (i, i + 1)
                )
                rotations.append(
                    flexibility[i] * (moments / 2 @ axes[i, :, j]) @ strengths[panels]
                )
        return twists, np.array(rotations)

    def _compute_residuals(self, beam: _Beam, rotations: np.ndarray) -> np.ndarray:
        """Compute by how much the rotations of the beam's elements differ from those that the loads cause."""
        shape = self._compute_shape(beam, rotations)
        vlm = self._make_vlm(beam, shape)
        vlm.run()
        _, moments = self._compute_internal_loads(beam, shape, vlm)
        return rotations - self._compute_rotations(beam, shape, moments)

    def _compute(self, beam: _Beam, rotations: np.ndarray) -> tuple:
        """Compute the shape, the aerodynamics analysis, its results, and the forces and moments inside the wing."""
        shape = self._compute_shape(beam, rotations)
        vlm = self._make_vlm(beam, shape)
        aero = vlm.run()
        forces, moments = self._compute_internal_loads(beam, shape, vlm)
        return shape, vlm, aero, forces, moments

    def _solve(self, beam: _Beam) -> tuple[np.ndarray, tuple]:
        """Find the `rotations` with numbers, and return them with `_compute()` of them."""
        n_unknowns = beam.n * len(beam.flexibilities)
        twists, rotations_by_twist = self._compute_feedback(
            beam, self._make_undeformed_vlm(beam), self.op_point.mach()
        )
        gain = self.op_point.dynamic_pressure() * rotations_by_twist @ twists
        eigenvalues = np.linalg.eigvals(gain)
        if np.any((np.abs(eigenvalues.imag) < 1e-9) & (eigenvalues.real >= 1)):
            raise RuntimeError(
                f"The wing diverges: the airspeed, {self.op_point.velocity:.4g} m/s, is above its "
                f"divergence speed of {self.get_divergence_speed():.4g} m/s."
            )

        # Broyden's method. It starts from the linearized feedback, which is close for wings that do
        # not bend much, and so needs few steps.
        inverse_jacobian = np.linalg.inv(np.eye(n_unknowns) - gain)
        rotations = np.zeros(n_unknowns)
        residuals, step = None, None
        for _ in range(50):
            computed = self._compute(beam, rotations)
            shape, _, _, _, moments = computed
            new_residuals = rotations - self._compute_rotations(beam, shape, moments)
            if residuals is not None:
                change = inverse_jacobian @ (new_residuals - residuals)
                inverse_jacobian = inverse_jacobian + np.outer(
                    step - change, step @ inverse_jacobian
                ) / np.dot(step, change)
            residuals = new_residuals
            if not np.max(np.abs(residuals)) > 1e-10:
                break
            step = -inverse_jacobian @ residuals
            step = step * np.minimum(1, 0.5 / np.sum(np.abs(step)))
            rotations = rotations + step
        if not np.max(np.abs(residuals)) <= 1e-10:  # Also if it is NaN
            raise RuntimeError(
                "Found no shape of the wing that is in balance with the loads. The wing is probably "
                "too soft for them. Compare the airspeed with `get_divergence_speed()`, and check "
                "the units of `EI` and `GJ` [N m^2]."
            )
        return rotations, computed

    @_runs_on_batches(one_at_a_time=True)
    def run(self) -> dict[str, Any]:
        """
        Find the shape of the wing in flight, and the air loads on it, for each operating point of a batch.

        Raises a RuntimeError if the airplane flies faster than its wing diverges, or if no shape is
        found.

        Returns
        -------
        dict[str, Any]
            All results of `VortexLatticeMethod.run()` for the deformed airplane, such as 'CL' and
            'CD', and these, with one value for each cross-section of the wing, from its root to its tip
            (so for a symmetric wing given from the tip, in the opposite order):

            - 'x', 'y', 'z' : the points on the elastic axis, before the wing deforms, in geometry
              axes [m]
            - 'heave' : how far these move up (in the z direction) [m]
            - 'twist_deg' : the change of the twist angle, positive nose-up [degrees]
            - 'shear' : the shear force inside the wing, from all loads outboard [N]. Positive if they
              pull up.
            - 'bending_moment' : the moment in up-and-down bending [Nm]. Positive if it bends the tip
              up.
            - 'chordwise_bending_moment' : the moment in fore-and-aft bending [Nm]. Positive if it
              bends the tip aft.
            - 'torque' : the torque about the elastic axis [Nm]. Positive is nose-up.

            Also, 'deformed_airplane': the airplane in its shape in flight, as an `asb.Airplane`. For a
            batch, its numbers have the axes of the batch.

            The shear and the moments are along the axes of the deformed wing. Use them for
            `get_failure_indices()` of the spar.
        """

        beam = self._make_beam()

        if self.opti_provided:
            n_unknowns = beam.n * len(beam.flexibilities)
            with self.opti._adding_states():  # Unknowns of the analysis, which `analyze()` solves for
                rotations = self.opti.variable(
                    init_guess=np.zeros(n_unknowns), scale=0.1 / beam.n, name="rotations"
                )
            shape, vlm, aero, forces, moments = self._compute(beam, rotations)
            with self.opti._adding_states():  # And their equations
                self.opti.subject_to(
                    (self._compute_rotations(beam, shape, moments) - rotations) * beam.n == 0
                )
        elif (library := _find_in(self, np.library_of)) in ("torch", "jax", "dual", "unsolved"):
            # Solve with numbers, and then differentiate the equations, with their exact Jacobian. (Unknowns here are of an
            # outer problem, such as of `np.gradient_of()`: they have no `Opti` of their own.)
            def solve(numbers):
                numbers_beam = numbers._make_beam()
                root, _ = numbers._solve(numbers_beam)
                jacobian = jacobian_of(
                    lambda r: numbers._compute_residuals(numbers_beam, r), root
                )
                return root, jacobian

            if _is_captured(self):  # In a CUDA graph
                held = _map_tensors(np.stop_derivatives, self)  # The derivatives follow from the equations, below
                held_beam = held._make_beam()

                def get_residuals(rotations):
                    return held._compute_residuals(held_beam, rotations)

                start, jacobian = _solve_at_reference(self, solve, "The aeroelastic analysis")
                root = _find_root_near(get_residuals, start, np.linalg.inv(jacobian), scale=1)  # [rad]
                jacobian = jacobian_of(get_residuals, root)
            elif library == "unsolved" or _find_in(self, lambda x: np.is_symbolic(x) or None):
                # In `jax.jit()`: NaN without a solution. In `torch.vmap()`, a solve for each case. For unknowns, a solve
                # wherever they take values
                n = beam.n * len(beam.flexibilities)
                root, jacobian = _solve_later(self, solve, ((n,), (n, n)))
            else:
                root, jacobian = _solve_with_numbers(self, solve)
            rotations = np.differentiate_root(
                lambda r: self._compute_residuals(beam, r), root, jacobian=jacobian
            )
            shape, vlm, aero, forces, moments = self._compute(beam, rotations)
        else:
            _, (shape, vlm, aero, forces, moments) = self._solve(beam)

        def get_local(vectors, j):
            """Get a component of vectors at the stations, along the axes of the deformed beam."""
            return np.array(
                [
                    np.dot(
                        shape.turns[i] @ beam.axes[min(i, beam.n - 1)][:, j], vectors[i]
                    )
                    for i in beam.xsecs
                ]
            )

        x, y, z = [np.array([beam.points[i][j] for i in beam.xsecs]) for j in range(3)]
        return _Results(
            {
                **aero,
                "x": x,
                "y": y,
                "z": z,
                "heave": np.array([shape.points[i][2] for i in beam.xsecs]) - z,
                "twist_deg": shape.twist_deg[np.array(beam.xsecs)],
                "shear": get_local(forces, 2),
                "bending_moment": get_local(moments, 0),
                "chordwise_bending_moment": -get_local(moments, 2),
                "torque": get_local(moments, 1),
                "deformed_airplane": vlm.airplane,
            }
        )

    def get_divergence_speed(self) -> float:
        """
        Compute the airspeed at which the wing diverges: where the air loads that a small twist makes
        are as large as those that it takes to twist the wing that much, so that it breaks.

        This is the linear theory of static aeroelasticity (e.g., Bisplinghoff, Ashley and Halfman,
        "Aeroelasticity", 1955, Chapter 8), with the lift from the vortex lattice. It holds for the
        air at the altitude of `op_point`, and does not depend on its velocity, on the angle of attack,
        or on masses. It does not work with optimization variables.

        A wing often flutters at a lower speed than this; see `get_flutter_speed()`.

        To check a swept wing by hand, don't use the formulas of strip theory, which overstate how much
        sweep delays divergence: for a uniform wing swept back 15 degrees, about 3.5 times. An independent
        vortex lattice with a cantilever beam agrees with this method within 0.1%.

        Returns
        -------
        float
            The divergence speed, as true airspeed [m/s]. Infinite if the wing does not diverge below
            Mach 0.95, for example since it is swept back.
        """
        from scipy import optimize

        if self.op_point._batch_shape():
            analysis = self._at_single_point("get_divergence_speed()")
            return analysis.get_divergence_speed()
        speed_of_sound = self.op_point.atmosphere.speed_of_sound()
        density = self.op_point.atmosphere.density()

        beam = self._make_beam()
        vlm = self._make_undeformed_vlm(beam)

        def get_excess(mach):
            """Get the largest gain of the feedback, minus 1."""
            twists, rotations_by_twist = self._compute_feedback(beam, vlm, mach)
            eigenvalues = np.linalg.eigvals(rotations_by_twist @ twists)
            is_real = np.abs(eigenvalues.imag) < 1e-9 * np.max(np.abs(eigenvalues))
            dynamic_pressure = 0.5 * density * (mach * speed_of_sound) ** 2
            return dynamic_pressure * np.max(eigenvalues.real[is_real], initial=0) - 1

        if get_excess(0.95) < 0:
            return np.inf
        return speed_of_sound * optimize.brentq(get_excess, 0, 0.95, xtol=1e-6)

    def get_flutter_speed(self) -> float:
        """
        Estimate the airspeed at which the wing starts to flutter: where a vibration in bending and
        torsion draws energy from the air and grows, until the wing breaks.

        This is a first estimate, for unswept to moderately swept wings with a high aspect ratio. It
        needs the mass of the wing, and where it is: `mass_per_length`, `mass_x_over_c`,
        `pitch_inertia_per_length`, and `point_masses`. The structure has no damping. The wing vibrates
        about its undeformed shape, clamped at its root, so this leaves out:

        - The effect of large deflections, which can lower the flutter speed a lot. The Pazy wing, for
          example, flutters at lower speeds when it is bent.
        - Motions of the whole airplane, and flutter of control surfaces and tails.
        - Transonic flow.

        For the Goland wing, a common benchmark, this is 7% below published results with 3D
        aerodynamics, and for the Pazy wing, within 2% of those of the code SHARPy. Swept wings have not
        been compared with published results. So keep a large margin, and check a real airplane with
        other tools and with tests.

        Like `get_divergence_speed()`, this holds for the air at the altitude of `op_point`, and does not
        depend on its velocity. It does not work with optimization variables.

        Returns
        -------
        float
            The flutter speed, as true airspeed [m/s]. Infinite if the wing does not flutter below Mach
            0.95.
        """
        if self.mass_x_over_c is None:
            raise ValueError(
                "To find the flutter speed, give `mass_x_over_c`: where along the chord the center of "
                "the wing's mass is. Flutter depends on it more than on anything else."
            )
        if self.op_point._batch_shape():
            return self._at_single_point("get_flutter_speed()").get_flutter_speed()
        beam = self._make_beam()
        get_eigenvalues, frequencies = self._make_flutter_model(beam)

        def flutters(velocity):
            eigenvalues = get_eigenvalues(velocity)
            oscillates = np.abs(eigenvalues.imag) > 1e-6 * np.abs(eigenvalues)
            grows = eigenvalues.real > 1e-6 * np.abs(eigenvalues)
            return np.any(oscillates & grows)

        ### Raise the speed in small steps, and then bisect
        limit = 0.95 * self.op_point.atmosphere.speed_of_sound()
        semichord = np.mean(beam.chords) / 2
        start = min(0.3 * frequencies[0] * semichord, 0.1 * limit)
        if flutters(start):
            raise RuntimeError(
                f"The wing seems to flutter even at {start:.3g} m/s, the lowest airspeed tried. This is "
                "probably an error of the model. Check the masses and stiffnesses, and try another "
                "`min_strips_per_wing`."
            )
        speeds = np.geomspace(start, limit, 2 + int(np.log(limit / start) / 0.04))
        upper = next((speed for speed in speeds if flutters(speed)), np.inf)
        if upper == np.inf:
            return upper
        lower = speeds[np.argmax(speeds == upper) - 1]
        while upper - lower > 1e-4 * upper:
            middle = (lower + upper) / 2
            lower, upper = (lower, middle) if flutters(middle) else (middle, upper)
        return upper

    def _at_single_point(self, method: str) -> "AeroelasticAnalysis":
        """Return a copy at the single operating point of a batch of one, or raise an error for a larger batch."""
        analysis = copy.copy(self)
        analysis.op_point = _get_single_operating_point(
            self.op_point, f"AeroelasticAnalysis.{method}"
        )
        return analysis

    def _make_flutter_model(
        self, beam: _Beam | None = None
    ) -> tuple[Callable[..., np.ndarray], np.ndarray]:
        """
        Make a function that gives the eigenvalues of the wing's motion at an airspeed.

        The motion is a sum of the wing's natural modes in vacuum. The air loads on each strip are those
        of a thin airfoil that heaves and pitches (Theodorsen, "General Theory of Aerodynamic
        Instability and the Mechanism of Flutter", NACA Report 496, 1935). In the part that depends on the
        wake, the lift goes from half of that of the airfoil to that of the vortex lattice. It builds up as
        in R. T. Jones's approximations ("The Unsteady Lift of a Wing of Finite Aspect Ratio", NACA Report
        681, 1940), which take up to four states for each strip.

        Returns
        -------
        tuple[Callable[..., np.ndarray], np.ndarray]
            - A function of the airspeed [m/s] and of `is_2D`, which returns the eigenvalues [1/s]. If
              `is_2D` is True, each strip has the lift of an airfoil, as in most textbooks.
            - The natural frequencies in vacuum [rad/s], from the lowest.
        """
        from scipy import linalg

        if beam is None:
            beam = self._make_beam()
        n = beam.n
        axes = np.array(beam.axes)[
            :, :, :2
        ]  # Without fore-and-aft bending, which has no damping
        flexibilities = np.concatenate(beam.flexibilities[:2])

        ### Find how each element moves and turns, per unit of each of the `rotations`
        turn, displacement = np.zeros((3, 2 * n)), np.zeros((3, 2 * n))
        middle_turns, middle_displacements = [], []
        for i in range(n):
            own_turn = np.zeros((3, 2 * n))
            own_turn[:, [i, i + n]] = axes[i]
            middle_turns.append(turn + own_turn / 2)
            step = np.cross(middle_turns[-1].T, beam.vectors[i]).T
            middle_displacements.append(displacement + step / 2)
            turn, displacement = turn + own_turn, displacement + step

        ### Find the natural modes
        mass_matrix = np.zeros((2 * n, 2 * n))
        for j, mass in enumerate(beam.masses):
            motions = [
                displacement + np.cross(turn.T, offset).T
                for displacement, turn, offset in zip(
                    middle_displacements, middle_turns, mass.offsets
                )
            ]
            if j == 0:  # The mass of the wing itself: each element has its own
                bodies = zip(mass.mass, mass.inertias, motions, middle_turns)
            else:  # A point mass is one body, which moves with the mean of the elements that share it
                total_mass = np.sum(mass.mass)
                if total_mass == 0:
                    continue
                shares = mass.mass / total_mass
                bodies = [
                    (
                        total_mass,
                        sum(mass.inertias),
                        np.tensordot(shares, motions, axes=1),
                        np.tensordot(shares, middle_turns, axes=1),
                    )
                ]
            for m, inertia, motion, turn in bodies:
                mass_matrix += m * motion.T @ motion + turn.T @ inertia @ turn
        # With the inverse of the stiffness, the lowest modes are the largest eigenvalues
        scale = np.sqrt(flexibilities)
        eigenvalues, modes = linalg.eigh(scale[:, None] * mass_matrix * scale)
        # Keep all but those that have no mass, except for rounding errors
        is_kept = eigenvalues > 1e-12 * eigenvalues[-1]
        eigenvalues, modes = eigenvalues[is_kept][::-1], modes[:, is_kept][:, ::-1]
        n_modes = len(eigenvalues)
        if n_modes <= n:
            raise ValueError(
                "To find the flutter speed, the wing needs a mass, and a moment of inertia in pitch: give "
                "its `mass_per_length`, and a `pitch_inertia_per_length` [kg m] above zero."
            )
        modes = (
            scale[:, None] * modes / np.sqrt(eigenvalues)
        )  # Now each has a modal mass of 1
        stiffness = np.diag(1 / eigenvalues)

        ### Find the heave and the pitch of each strip in each mode
        span_directions = np.array(beam.span_directions)
        normals = np.cross(np.array([1.0, 0, 0]), span_directions)
        heave = np.einsum("ij,ijk->ik", normals, middle_displacements) @ modes
        pitch = np.einsum("ij,ijk->ik", span_directions, middle_turns) @ modes

        ### Set up the loads
        density = self.op_point.atmosphere.density()
        speed_of_sound = self.op_point.atmosphere.speed_of_sound()
        b = np.array(beam.chords)[:, None] / 2  # Semichord
        a = (
            2 * self.axis_x_over_c - 1
        )  # Of the elastic axis, from midchord, in semichords
        widths = np.array([np.linalg.norm(vector[1:]) for vector in beam.vectors])
        widths = widths[:, None]
        # On a swept wing, only the flow perpendicular to its axis counts for the 2D airfoil theory
        cos_sweeps = widths / np.linalg.norm(beam.vectors, axis=1)[:, None]
        points = np.array(beam.points)
        middles = (points[:-1] + points[1:]) / 2

        def get_lag(is_2D):
            """
            Get how the lift goes from its first to its final value after a sudden change of the flow, as
            two arrays, A and B: 1 - sum(A * exp(-B * s)), after the wing has moved by s semichords. Jones
            gives this for the aspect ratios of 3, 6, and infinity. In between, use the inverse of the
            aspect ratio, as in the formulas for the lift slope.
            """
            slenderness = 0 if is_2D else 1 / beam.wings[self.wing].aspect_ratio()
            weight_3 = np.clip(6 * slenderness - 1, 0, 1)
            weight_6 = np.clip(6 * slenderness, 0, 1) - weight_3
            weight_2D = 1 - weight_3 - weight_6
            A = [weight_3, weight_6, weight_2D * 0.165 / 0.5, weight_2D * 0.335 / 0.5]
            B = [0.540, 0.381, 0.0455, 0.300]
            return zip(*[(A_i, B_i) for A_i, B_i in zip(A, B) if A_i > 0])

        undeformed_vlms: list[VortexLatticeMethod] = []  # Made when first needed

        def get_lift_and_moment(mach, is_2D):
            """
            Get the lift [N] and moment about the elastic axis [Nm] of each strip (rows) per radian of
            angle of attack of each strip (columns) and Pa of dynamic pressure.
            """
            if is_2D:
                lift = np.diag((2 * np.pi * cos_sweeps * 2 * b * widths)[:, 0])
                return lift, b * (0.5 + a) * lift
            if not undeformed_vlms:
                undeformed_vlms.append(self._make_undeformed_vlm(beam))
            vlm = undeformed_vlms[0]
            strengths = self._compute_strengths(beam, vlm, mach)
            panels = np.arange(n * self.chordwise_resolution)
            strip = panels // self.chordwise_resolution
            forces = 2 * np.cross(np.array([1.0, 0, 0]), vlm.vortex_bound_leg[panels])
            moments = np.cross(vlm.vortex_centers[panels] - middles[strip], forces)
            return tuple(
                np.sum(
                    np.reshape(
                        np.sum(vectors * directions[strip], axis=1)[:, None]
                        * strengths[panels],
                        (n, self.chordwise_resolution, n),
                    ),
                    axis=1,
                )
                for vectors, directions in [
                    (forces, normals),
                    (moments, span_directions),
                ]
            )

        def get_eigenvalues(velocity, is_2D=False):
            # The generalized force on each mode per unit of flow normal to each strip at 3/4 chord [m/s].
            # At first, the lift is half of that of an airfoil at any aspect ratio, since there is no wake
            # yet. This is what balances the apparent mass, so with any other value, fast vibrations
            # could gain energy at any airspeed.
            final, first = [
                0.5 * density * velocity * (heave.T @ lift + pitch.T @ moment)
                for lift, moment in (
                    get_lift_and_moment(velocity / speed_of_sound, is_2D),
                    get_lift_and_moment(0, is_2D=True),
                )
            ]
            first = first / 2

            # Apparent mass: loads due to accelerations, and to the pitch rate
            air_mass = np.pi * density * b**2 * cos_sweeps * widths
            mass = (
                np.eye(n_modes)
                + heave.T @ (air_mass * (heave + b * a * pitch))
                + pitch.T @ (air_mass * (b * a * heave + b**2 * (1 / 8 + a**2) * pitch))
            )
            damping = -heave.T @ (air_mass * velocity * pitch) + pitch.T @ (
                air_mass * velocity * b * (0.5 - a) * pitch
            )

            # The flow normal to each strip at 3/4 chord. A part of it acts on the lift at once, and the
            # rest through the lag states z, which follow dz/dt = flow - B * velocity / b * z.
            flow = np.concatenate(
                [velocity * pitch, -heave + b * (0.5 - a) * pitch], axis=1
            )
            inverse_mass = np.linalg.inv(mass)
            A, B = get_lag(is_2D)
            rates = np.concatenate([B_i * velocity / b for B_i in B])[:, 0]
            return np.linalg.eigvals(
                np.block(
                    [
                        [
                            np.eye(n_modes, 2 * n_modes, n_modes),
                            np.zeros((n_modes, len(rates))),
                        ],
                        [
                            inverse_mass
                            @ (
                                first @ flow
                                - np.concatenate([stiffness, damping], axis=1)
                            ),
                            inverse_mass
                            @ np.tile(final - first, len(A))
                            * (np.repeat(A, n) * rates),
                        ],
                        [np.tile(flow, (len(A), 1)), -np.diag(rates)],
                    ]
                )
            )

        return get_eigenvalues, 1 / np.sqrt(eigenvalues)
