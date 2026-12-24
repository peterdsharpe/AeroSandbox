from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _components,
    _get_single_operating_point,
)
from aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import VortexLatticeMethod
from aerosandbox.common import ImplicitAnalysis
from aerosandbox.geometry import Airplane
from aerosandbox.numpy.typing import ArrayLike, Scalar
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


class AeroelasticAnalysis(ImplicitAnalysis):
    """
    Analyzes an airplane with a flexible wing: its shape in flight, its lift and drag, the loads inside
    the wing, and the speed at which the wing diverges.

    The air loads come from `VortexLatticeMethod`, on the wing in its deformed shape. The wing is a
    beam along its elastic axis (that of its spar) which is clamped at the wing's first cross-section.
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
    - The lift has no stall. See `VortexLatticeMethod.get_spanwise_loads(include_stall_margin=True)`.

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
    >>>     op_point=asb.OperatingPoint(velocity=20, alpha=4),
    >>>     EI=spar.EI,
    >>>     GJ=spar.GJ,
    >>>     axis_x_over_c=0.3,
    >>>     mass_per_length=spar.mass_per_length + 0.5,
    >>> )
    >>> aero = analysis.run()
    >>> aero["CL"], aero["CD"], aero["heave"][-1], aero["twist"][-1], aero["bending_moment"][0]
    >>> analysis.get_divergence_speed()

    To trim the airplane, with the wing in its deformed shape:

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

    @ImplicitAnalysis.initialize
    def __init__(
        self,
        airplane: Airplane,
        op_point: OperatingPoint,
        EI: ArrayLike,
        GJ: ArrayLike,
        axis_x_over_c: Scalar,
        EI_chordwise: ArrayLike | None = None,
        mass_per_length: ArrayLike = 0.0,
        mass_x_over_c: Scalar | None = None,
        point_masses: Sequence[MassProperties] = (),
        load_factor: Scalar = 1.0,
        wing: int = 0,
        xyz_ref: list[float] | None = None,
        spanwise_resolution: int = 16,
        chordwise_resolution: int = 8,
        include_profile_drag: bool = False,
        g: float = 9.81,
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
            The operating point: a single one, without arrays.
        EI : ArrayLike
            The stiffness of the wing in up-and-down bending [N m^2]. See, e.g.,
            `aerosandbox.structures.TubeSection`.
        GJ : ArrayLike
            The stiffness of the wing in torsion [N m^2].
        axis_x_over_c : Scalar
            Where along the chord the elastic axis is, as a fraction of the chord: the line where a
            force bends the wing without twisting it. For a wing with one tube spar, this is the
            spar. [-]
        EI_chordwise : ArrayLike | None
            The stiffness of the wing in fore-and-aft bending [N m^2]. By default, the wing does not
            bend this way.
        mass_per_length : ArrayLike
            The mass of the wing per meter of its length [kg/m]. Its weight relieves the lift.
        mass_x_over_c : Scalar | None
            Where along the chord the center of this mass is, as a fraction of the chord [-]. By
            default, on the elastic axis.
        point_masses : Sequence[MassProperties]
            Masses that hang on the wing, such as engines and batteries, with their centers of gravity
            in geometry axes. For a symmetric wing, give only those on the right half.
        load_factor : Scalar
            The load factor: 1 in level flight. It multiplies the weight of the masses. The lift
            follows from `op_point`, so choose the angle of attack to match, or use an `opti`. [-]
        wing : int
            Which of `airplane.wings` is flexible: its index. The other wings are rigid.
        xyz_ref : list[float] | None
            The moment reference point, in geometry axes [m]. Defaults to `airplane.xyz_ref`.
        spanwise_resolution : int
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
        opti
            An asb.Opti environment.

            If provided, `run()` adds the deformation as unknowns and the equations to that instance,
            and does not solve them. After `sol = opti.solve()`, use `sol(aero)`.

            If not provided, `run()` solves the equations.
        """
        super().__init__()

        self.airplane = airplane
        self.op_point = _get_single_operating_point(op_point, "AeroelasticAnalysis")
        self.EI = EI
        self.GJ = GJ
        self.axis_x_over_c = axis_x_over_c
        self.EI_chordwise = EI_chordwise
        self.mass_per_length = mass_per_length
        self.mass_x_over_c = axis_x_over_c if mass_x_over_c is None else mass_x_over_c
        self.point_masses = point_masses
        self.load_factor = load_factor
        self.wing = range(len(airplane.wings))[wing]  # Checks the range
        self.xyz_ref = airplane.xyz_ref if xyz_ref is None else xyz_ref
        self.spanwise_resolution = spanwise_resolution
        self.chordwise_resolution = chordwise_resolution
        self.include_profile_drag = include_profile_drag
        self.g = g

        self._beam = self._make_beam()

    def _make_beam(self) -> SimpleNamespace:
        """
        Divide the wings into strips, and describe the undeformed beam: its stations at the edges of
        the N strips, and its N elements in between.
        """
        wings = []
        for i, wing in enumerate(self.airplane.wings):
            n_sections = len(wing.xsecs) - 1
            ratio = -(-self.spanwise_resolution // n_sections)  # Rounded up
            if ratio > 1:
                wing = wing.subdivide_sections(ratio)
            wings.append(wing)
            if i == self.wing:
                n_xsecs = n_sections + 1
                beam_ratio = max(ratio, 1)
        wing = wings[self.wing]
        n = len(wing.xsecs) - 1

        if not all(wing._section_has_span(i) for i in range(n)):
            raise ValueError(
                "The flexible wing has two cross-sections at the same place along the span (a step). "
                "Move them apart by a few percent of the chord."
            )

        def at_elements(x, name):
            """Get the values at the middle of each element, from those at the cross-sections."""
            if np.length(x) not in (1, n_xsecs):
                raise ValueError(
                    f"`{name}` must be a single value, or have one value for each of the wing's "
                    f"{n_xsecs} cross-sections, but it has {np.length(x)}."
                )
            x = (np.array(x) if np.length(x) == n_xsecs else x) * np.ones(n_xsecs)
            s = (np.arange(n) + 0.5) / beam_ratio
            section = np.floor(s).astype(int)
            fraction = s - section
            return x[section] * (1 - fraction) + x[section + 1] * fraction

        frames = [wing._compute_frame_of_WingXSec(i) for i in range(n + 1)]
        points = [
            wing._compute_xyz_of_WingXSec(i, self.axis_x_over_c, 0)
            for i in range(n + 1)
        ]
        vectors = [b - a for a, b in zip(points[:-1], points[1:])]
        lengths = [np.linalg.norm(v) for v in vectors]

        ### The axes of each element, about which it bends up, twists nose-up, and bends forward
        axes = []
        for i in range(n):
            along = vectors[i] / lengths[i]
            normal = np.cross(frames[i][0] + frames[i + 1][0], along)
            normal = normal / np.linalg.norm(normal)
            axes.append(np.stack([np.cross(along, normal), along, normal], axis=1))

        ### The curvature (times the length) of each element per unit of moment, about these axes
        flexibilities = [
            np.array(lengths) / at_elements(stiffness, name)
            for name, stiffness in dict(
                EI=self.EI, GJ=self.GJ, EI_chordwise=self.EI_chordwise
            ).items()
            if stiffness is not None
        ]

        ### The masses: for each, its share in each element, and its offset from the element's middle
        middles = [(a + b) / 2 for a, b in zip(points[:-1], points[1:])]
        mass_offset = self.mass_x_over_c - self.axis_x_over_c
        masses = [
            SimpleNamespace(
                mass=np.array(lengths)
                * at_elements(self.mass_per_length, "mass_per_length"),
                offsets=[
                    mass_offset * (a.chord * frame_a[0] + b.chord * frame_b[0]) / 2
                    for a, b, frame_a, frame_b in zip(
                        wing.xsecs[:-1], wing.xsecs[1:], frames[:-1], frames[1:]
                    )
                ],
            )
        ]
        span_direction = points[-1] - points[0]
        span_direction = np.array([0, span_direction[1], span_direction[2]])

        def along_span(point):
            return np.dot(point - points[0], span_direction)

        for mass_props in self.point_masses:
            location = np.array(mass_props.xyz_cg)
            s = along_span(location)
            if not np.is_casadi_type([s, points[-1]], recursive=True) and not (
                -1e-9 <= s <= along_span(points[-1]) * (1 + 1e-9)
            ):
                raise ValueError(
                    f"The point mass at {location} m is not on the flexible wing. For a symmetric "
                    "wing, give only the masses on its right half."
                )
            # Share it between the two nearest elements, so that nothing jumps if it moves
            s_middles = np.array([along_span(middle) for middle in middles])
            passed = np.clip((s - s_middles[:-1]) / np.diff(s_middles), 0, 1)
            passed = np.concatenate([np.ones(1), passed, np.zeros(1)])
            shares = passed[:-1] - passed[1:]
            foot = sum(shares[i] * middles[i] for i in range(n))
            masses.append(
                SimpleNamespace(
                    mass=mass_props.mass * shares, offsets=[location - foot] * n
                )
            )

        return SimpleNamespace(
            wings=wings,
            n=n,
            frames=frames,
            points=points,
            vectors=vectors,
            axes=axes,
            flexibilities=flexibilities,
            masses=masses,
        )

    def _compute_shape(self, rotations: np.ndarray) -> SimpleNamespace:
        """
        Compute the shape of the deformed beam.

        Parameters
        ----------
        rotations : np.ndarray
            How much each element bends up, twists nose-up, and (optionally) bends forward: the
            curvature times the length [radians]. The bending of all elements comes first, etc.

        Returns
        -------
        SimpleNamespace
            - points : the position of each station [m]
            - turns, middle_turns : the rotation matrices that turn the undeformed wing to the deformed
              one, at each station and in the middle of each element
            - twist : the change of the twist angle of each cross-section [degrees]
        """
        beam = self._beam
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
        return SimpleNamespace(
            points=points,
            turns=turns,
            middle_turns=middle_turns,
            twist=np.array(twist),
        )

    def _make_vlm(self, shape: SimpleNamespace | None = None) -> VortexLatticeMethod:
        """Make the aerodynamics analysis, for a deformed wing (by default, the undeformed one)."""
        wings = list(self._beam.wings)
        if shape is not None:
            displacements = [b - a for a, b in zip(self._beam.points, shape.points)]
            wings[self.wing] = wings[self.wing].deform(
                [np.array([d[i] for d in displacements]) for i in range(3)],
                twist=shape.twist,
                axis_x_over_c=self.axis_x_over_c,
            )
        airplane = self.airplane.copy()
        airplane.wings = wings
        return VortexLatticeMethod(
            airplane=airplane,
            op_point=self.op_point,
            xyz_ref=self.xyz_ref,
            spanwise_resolution=1,  # The strips are the elements of the beam
            chordwise_resolution=self.chordwise_resolution,
            include_profile_drag=self.include_profile_drag,
        )

    def _compute_internal_loads(
        self, shape: SimpleNamespace, vlm: VortexLatticeMethod
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Sum the loads outboard of each station of the deformed beam.

        Returns the forces [N] and the moments about the stations [Nm], as [x, y, z] in geometry axes.
        """
        beam = self._beam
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
        self, shape: SimpleNamespace, moments: list[np.ndarray]
    ) -> np.ndarray:
        """Compute the `rotations` of the elements under the given moments at the stations [Nm]."""
        beam = self._beam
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

    def _compute_feedback(self, mach: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Linearize the static aeroelastic feedback about the undeformed wing, at small angles of attack.

        Parameters
        ----------
        mach : float
            The Mach number [-].

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            - The twist angle of each station [radians] per unit of each of the `rotations`.
            - The `rotations` per radian of twist of each station, and per Pa of dynamic pressure.
        """
        beam = self._beam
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

        ### Lift due to twist. A twist turns the normal vectors, and so changes the normal velocity.
        vlm = self._make_vlm()
        vlm._make_lattice()
        AIC = sum(
            influence * normal
            for influence, normal in zip(
                vlm._compute_influences(vlm.collocation_points, self.op_point, mach),
                _components(vlm.normal_directions),
            )
        )
        normal_velocities = np.zeros(
            (len(AIC), n + 1)
        )  # Per unit of freestream velocity
        strip_twists = (np.eye(n + 1)[:-1] + np.eye(n + 1)[1:]) / 2
        for (wing, _), (start, stop) in vlm._strips.items():
            if wing == self.wing:
                normal_velocities[
                    start * self.chordwise_resolution : stop * self.chordwise_resolution
                ] = np.repeat(strip_twists, self.chordwise_resolution, axis=0)
        strengths = np.linalg.solve(AIC, -normal_velocities)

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

    def _check_that_inputs_are_numeric(self) -> None:
        inputs = [
            *self.op_point.state.values(),
            *self._beam.points,
            *self._beam.flexibilities,
            *[mass.mass for mass in self._beam.masses],
            self.load_factor,
        ]
        if any(np.is_casadi_type(x, recursive=True) for x in inputs):
            raise ValueError(
                "The inputs contain optimization variables, so pass `opti` too: "
                "`asb.AeroelasticAnalysis(..., opti=opti)`."
            )

    def run(self) -> dict[str, Any]:
        """
        Find the shape of the wing in flight, and the air loads on it.

        Raises a RuntimeError if the airplane flies faster than its wing diverges, or if no shape is
        found.

        Returns
        -------
        dict[str, Any]
            All results of `VortexLatticeMethod.run()` for the deformed airplane, such as 'CL' and
            'CD', and these, with one value for each station along the wing, from its root to its tip:

            - 'x', 'y', 'z' : the points on the elastic axis, before the wing deforms, in geometry
              axes [m]
            - 'heave' : how far these move up [m]
            - 'displacements' : how far they move, as [x, y, z] components in geometry axes [m]
            - 'twist' : the change of the twist angle, positive nose-up [degrees]
            - 'shear' : the shear force inside the wing, from all loads outboard [N]. Positive if they
              pull up.
            - 'bending_moment' : the moment in up-and-down bending [Nm]. Positive if it bends the tip
              up.
            - 'chordwise_bending_moment' : the moment in fore-and-aft bending [Nm]. Positive if it
              bends the tip aft.
            - 'torque' : the torque about the elastic axis [Nm]. Positive is nose-up.

            Also, 'deformed_airplane': the airplane in its shape in flight, as an `asb.Airplane`.

            The last three moments and the shear are along the axes of the deformed wing. Use them for
            `get_failure_indices()` of the spar.
        """

        def compute(rotations):
            shape = self._compute_shape(rotations)
            vlm = self._make_vlm(shape)
            aero = vlm.run()
            forces, moments = self._compute_internal_loads(shape, vlm)
            return shape, vlm, aero, forces, moments

        beam = self._beam
        n_unknowns = beam.n * len(beam.flexibilities)

        if self.opti_provided:
            rotations = self.opti.variable(
                init_guess=np.zeros(n_unknowns), scale=0.1 / beam.n
            )
            shape, vlm, aero, forces, moments = compute(rotations)
            self.opti.subject_to(
                (self._compute_rotations(shape, moments) - rotations) * beam.n == 0
            )
        else:
            self._check_that_inputs_are_numeric()

            twists, rotations_by_twist = self._compute_feedback(self.op_point.mach())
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
                shape, vlm, aero, forces, moments = compute(rotations)
                new_residuals = rotations - self._compute_rotations(shape, moments)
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

        def get_local(vectors, j):
            """Get a component of vectors at the stations, along the axes of the deformed beam."""
            return np.array(
                [
                    np.dot(shape.turns[i] @ beam.axes[min(i, beam.n - 1)][:, j], vector)
                    for i, vector in enumerate(vectors)
                ]
            )

        x, y, z = [np.array([point[i] for point in beam.points]) for i in range(3)]
        displacements = [
            np.array([b[i] - a[i] for a, b in zip(beam.points, shape.points)])
            for i in range(3)
        ]
        return {
            **aero,
            "x": x,
            "y": y,
            "z": z,
            "heave": displacements[2],
            "displacements": displacements,
            "twist": shape.twist,
            "shear": get_local(forces, 2),
            "bending_moment": get_local(moments, 0),
            "chordwise_bending_moment": -get_local(moments, 2),
            "torque": get_local(moments, 1),
            "deformed_airplane": vlm.airplane,
        }

    def get_divergence_speed(self) -> float:
        """
        Compute the airspeed at which the wing diverges: where the air loads that a small twist makes
        are as large as those that it takes to twist the wing that much, so that it breaks.

        This is the linear theory of static aeroelasticity (e.g., Bisplinghoff, Ashley and Halfman,
        "Aeroelasticity", 1955, Chapter 8), with the lift from the vortex lattice. It holds for the
        air at the altitude of `op_point`, and does not depend on its velocity, on the angle of attack,
        or on masses. It does not work with optimization variables.

        A wing often flutters at a lower speed than this.

        Returns
        -------
        float
            The divergence speed, as true airspeed [m/s]. Infinite if the wing does not diverge below
            Mach 0.95, for example since it is swept back.
        """
        from scipy import optimize

        self._check_that_inputs_are_numeric()
        speed_of_sound = self.op_point.atmosphere.speed_of_sound()
        density = self.op_point.atmosphere.density()

        def get_excess(mach):
            """Get the largest gain of the feedback, minus 1."""
            twists, rotations_by_twist = self._compute_feedback(mach)
            eigenvalues = np.linalg.eigvals(rotations_by_twist @ twists)
            is_real = np.abs(eigenvalues.imag) < 1e-9 * np.max(np.abs(eigenvalues))
            dynamic_pressure = 0.5 * density * (mach * speed_of_sound) ** 2
            return dynamic_pressure * np.max(eigenvalues.real[is_real], initial=0) - 1

        if get_excess(0.95) < 0:
            return np.inf
        return speed_of_sound * optimize.brentq(get_excess, 0, 0.95, xtol=1e-6)
