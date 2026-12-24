import functools
import warnings
from collections.abc import Callable
from itertools import combinations, pairwise
from types import SimpleNamespace
from typing import Literal

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _get_airfoil_between,
    _stack_control_surfaces,
)
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _components,
    _compute_freestream_velocities,
    _cross,
    _get_single_operating_point,
    _is_vectorized,
    _wide,
)
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from aerosandbox.aerodynamics.aero_3D.sweep_theory import (
    _compute_forward_directions,
    _get_positions_along_wings,
    _straighten_lifting_line,
)
from aerosandbox.geometry import Airfoil, ControlSurface, Wing
from aerosandbox.library.aerodynamics.high_lift import _Cl_max_from_charts
from aerosandbox.numpy.typing import Vectorizable


def _dot(a: list[np.ndarray], b: list[np.ndarray]) -> np.ndarray:
    """Compute the dot product of two vectors, given as lists of components that broadcast."""
    return sum(np.multiply(a_i, b_i) for a_i, b_i in zip(a, b))


def _norm(a: list[np.ndarray]) -> np.ndarray:
    """Compute the length of a vector, given as a list of its components."""
    return np.sqrt(_dot(a, a) + 1e-100)  # Its gradient is finite, even in still air


def _get_places(wing: Wing, mirrored: bool = False) -> list[tuple[Vectorizable, ...]]:
    """
    Get where all cross-sections of a wing are (and with `mirrored`, those of its mirror image, too).

    Each is a tuple of the leading edge (x, y, z), the chord, and the directions (y, z) towards the
    previous and the next cross-section. Without such a neighbor, the direction is zero.
    """
    places = []
    for i, xsec in enumerate(wing.xsecs):
        x, y, z = [xsec.xyz_le[k] for k in range(3)]
        directions = []
        for neighbor in (wing.xsecs[:i][-1:], wing.xsecs[i + 1 :][:1]):
            dy, dz = [
                neighbor[0].xyz_le[k] - xsec.xyz_le[k] if neighbor else 0.0
                for k in (1, 2)
            ]
            length = (dy**2 + dz**2 + 1e-12) ** 0.5
            directions += [dy / length, dz / length]
        for side in (1, -1) if mirrored else (1,):
            dy_a, dz_a, dy_b, dz_b = directions
            places.append((x, side * y, z, xsec.chord, side * dy_a, dz_a, side * dy_b, dz_b))  # fmt: skip
    return places


def _get_contact(
    place: tuple[Vectorizable, ...], others: list[tuple[Vectorizable, ...]]
) -> Vectorizable:
    """
    Get how well one wing continues another at a cross-section, from 0 to 1. All cross-sections are from
    `_get_places()`.

    This is 1 if one of the others is at the same place along the span, and their chords overlap, unless
    both wings run in the same direction from there. (Then, they overlap, like a strake and a wing that both
    start at the root.) It has no jumps, which would mislead an optimizer: with a gap between the
    cross-sections, it falls to 0.37 if the gap is 5% of the smaller chord, and to 0.02 if it is 10%.
    """
    if not others:
        return 0.0
    x_a, y_a, z_a, chord_a, *directions_a = place
    x_b, y_b, z_b, chord_b, *directions_b = [np.array(list(v)) for v in zip(*others)]
    chord = np.minimum(chord_a, chord_b) + 1e-6  # [m]
    gap_squared = (y_a - y_b) ** 2 + (z_a - z_b) ** 2
    overlap = np.minimum(x_a + chord_a, x_b + chord_b) - np.maximum(x_a, x_b)
    largest_cosine = functools.reduce(
        np.maximum,
        [
            directions_a[i] * directions_b[j]
            + directions_a[i + 1] * directions_b[j + 1]
            for i in (0, 2)
            for j in (0, 2)
        ],
    )
    return np.max(
        np.exp(-gap_squared / (0.05 * chord) ** 2)
        * np.clip(10 * overlap / chord, 0, 1)
        * np.clip(10 * (1 - largest_cosine), 0, 1)
    )


def _compute_strip_centers(
    widths: np.ndarray, contacts: tuple[Vectorizable, Vectorizable]
) -> np.ndarray:
    """
    Compute where the control point of each strip of a wing should lie between its two edges.

    With control points in the middle of the strips, the error of a lifting line or a vortex lattice
    only falls with 1/N, for N strips: with 10 strips on each half of a wing, its lift is 2 to 4% too
    high, and its induced drag 4 to 5% too low. This comes from the wing tips, where the circulation falls
    to zero like a square root. With cosine spacing, there is a cure: put the control points in the
    middle of the angle, and not of the strip. Then, the error nearly vanishes. AVL does this (see
    `YCP` in its file `amake.f`), and so does C. E. Lan, "A Quasi-Vortex-Lattice Method in Thin Wing
    Theory", Journal of Aircraft, 1974.

    This function does the same for strips of any widths. It sees them as equal steps of a parameter,
    like the angle in cosine spacing. A monotone cubic interpolation between the edges of the strips
    then gives the place where the parameter is in the middle of its step. At a free wing tip, the
    place does not change with the parameter at first, as in cosine spacing.

    Parameters
    ----------
    widths : np.ndarray
        The widths of the N strips [m], in order from one end of the wing to the other.
    contacts : tuple[Vectorizable, Vectorizable]
        Whether the wing ends at the first and at the last edge (0), or goes on there with its mirror
        image or another wing (1); see `_get_contact()`.

    Returns
    -------
    np.ndarray
        The location of each control point: 0 is at the first edge of its strip, and 1 at the last. With
        even spacing, it is 0.5, except for 0.625 (or 0.375) next to a wing tip.
    """
    # How fast the location of each edge changes with the parameter. The limit keeps the interpolation
    # monotone: F. Fritsch and R. Carlson, SIAM Journal on Numerical Analysis, 1980.
    a, b = widths[:-1], widths[1:]
    slopes = np.concatenate(
        [
            np.array([contacts[0] * widths[0]]),
            np.minimum((a + b) / 2, 3 * np.minimum(a, b)),
            np.array([contacts[1] * widths[-1]]),
        ]
    )
    return 0.5 + (slopes[:-1] - slopes[1:]) / (8 * widths)


class _SpanwiseLoads:
    """
    Adds `get_spanwise_loads()` to an analysis that divides wings into strips.

    The panels must be ordered as in `Wing.mesh_thin_surface()`. `run()` must set these attributes:

    - `_strips`: the first and last strip (plus 1) of each half of each wing, from `_add_strips()`.
    - `_strip_centers`: where the control point of each strip lies, also from `_add_strips()`.
    - `_panels_per_strip`: the number of panels in each strip, if it is not 1.
    - `front_left_vertices`, `back_left_vertices`, `back_right_vertices`, `front_right_vertices`,
      `vortex_centers`, `forces_geometry` and `moments_geometry`, for all panels.

    It also has what these analyses share to place their vortices.
    """

    model_size = "small"  # Of NeuralFoil
    _panels_per_strip = 1

    def _add_strips(self, wing_index: int, wing: Wing) -> None:
        """
        Add the strips of a wing to `_strips` and `_strip_centers`, after `_clear_strips()`.

        Parameters
        ----------
        wing_index : int
            The index of the wing in `airplane.wings`.
        wing : Wing
            The wing, after any spanwise subdivision.
        """
        widths = np.array(
            [
                np.linalg.norm(b.xyz_le[1:] - a.xyz_le[1:])
                for i, (a, b) in enumerate(pairwise(wing.xsecs))
                if wing._section_has_span(i)
            ]
        )
        n = np.length(widths)
        others = [
            place
            for i, other in enumerate(self.airplane.wings)
            if i != wing_index
            for place in _get_places(other, wing.symmetric or other.symmetric)
        ]
        places = _get_places(wing, wing.symmetric)
        n_images = (
            2 if wing.symmetric else 1
        )  # Each place is followed by its mirror image
        contacts = [
            _get_contact(place, others + mirror_image)
            for place, *mirror_image in (places[:n_images], places[-n_images:])
        ]
        for side in ["right", "left"] if wing.symmetric else ["right"]:
            start = max((stop for _, stop in self._strips.values()), default=0)
            self._strips[wing_index, side] = (start, start + n)
            self._strip_centers[wing_index, side] = _compute_strip_centers(
                widths, contacts
            )

    def _clear_strips(self) -> None:
        """Start a new lattice."""
        self._strips = {}
        self._strip_centers = {}

    def _get_strip_centers(self) -> np.ndarray:
        """
        Get where the control point of each strip lies between its left and its right edge, from 0 to 1.
        """
        return np.concatenate(
            [
                centers if side == "right" else 1 - centers  # The left side is mirrored
                for (_, side), centers in self._strip_centers.items()
            ]
        )

    def _get_control_points(
        self, left_points: np.ndarray, right_points: np.ndarray
    ) -> np.ndarray:
        """
        Get the points where the flow counts, from two points on the left and right edges of all panels.
        Also works for vectors.
        """
        n_panels = left_points.shape[0]
        centers = self._get_strip_centers()[
            np.arange(n_panels) // self._panels_per_strip
        ]
        return left_points + np.reshape(centers, (-1, 1)) * (right_points - left_points)

    def _get_contacts_between_wings(self) -> np.ndarray:
        """
        Get how closely all wings touch each other, as a matrix; see `_get_contact()`. It is 1 on the diagonal.

        Where two wings touch, such as a wing and its winglet, each has a strong vortex at the joint, and
        the two nearly cancel. So they must be treated like one wing.
        """
        wings = self.airplane.wings
        contacts = [[1.0] * len(wings) for _ in wings]
        for i, j in combinations(range(len(wings)), 2):
            others = _get_places(wings[j], wings[i].symmetric or wings[j].symmetric)
            contacts[i][j] = contacts[j][i] = np.max(
                np.array([_get_contact(x, others) for x in _get_places(wings[i])])
            )
        return np.array(contacts)

    def _get_contacts_between_panels(self, wing_indices: np.ndarray) -> np.ndarray:
        """The same as `_get_contacts_between_wings()`, for panels that belong to the wings `wing_indices`."""
        return self._get_contacts_between_wings()[wing_indices, :][:, wing_indices]

    def _get_vortex_core_radii(
        self, wing_indices: np.ndarray, bound_leg_lengths: np.ndarray
    ) -> tuple[float, float | np.ndarray]:
        """
        Get the core radii of the bound vortices and of the trailing vortices [m], from the wing that each
        panel belongs to, and the length of its bound leg [m]. The second is a matrix: a row for each
        panel that feels the vortices, and a column for each vortex.
        """
        if self.vortex_core_radius is not None:
            return self.vortex_core_radius, self.vortex_core_radius
        # Widen the wake of each wing where it influences other wings. At each control point, the radius is
        # the same for all vortices of a wing, so that the adjacent trailing legs of neighboring vortices
        # still cancel.
        contacts = self._get_contacts_between_panels(wing_indices)
        return 1e-8, 1e-8 + (1 - contacts) * np.reshape(
            0.01 * bound_leg_lengths, (-1, 1)
        )

    @property
    def _wake_direction(self) -> np.ndarray:
        """The direction of the trailing vortices, as a unit vector in geometry axes."""
        if not self.align_trailing_vortices_with_wind:
            return np.array([1, 0, 0])
        return _get_single_operating_point(
            self.op_point,
            f"With `align_trailing_vortices_with_wind=True`, {type(self).__name__}",
        ).compute_freestream_direction_geometry_axes()

    def _compute_lifting_line_influences(
        self,
        left_vortex_vertices: np.ndarray,
        right_vortex_vertices: np.ndarray,
        vortex_centers: np.ndarray,
        chord_vectors: np.ndarray,
        positions: np.ndarray,
        wing_indices: np.ndarray,
    ) -> list[np.ndarray]:
        """
        Compute the velocities that the horseshoe vortices of lifting lines induce at the control points of
        all N strips, per unit strength.

        As in classical lifting-line theory, the bound vortices of a wing do not change the speed of the flow
        along this wing. (They only could if the wing is not flat. But at a sharp corner, such as the root of
        a wing with much dihedral, or a winglet, this change would grow without limit as the strips get
        narrower.)

        Parameters
        ----------
        left_vortex_vertices, right_vortex_vertices, vortex_centers, chord_vectors, positions, wing_indices
            As in `_straighten_lifting_line()`.

        Returns
        -------
        list[np.ndarray]
            The components of the velocity, in geometry axes [m/s per m^2/s]. Each is an N x N array, with a
            row for each control point, and a column for each vortex.
        """
        left_vertices, right_vertices = _straighten_lifting_line(
            left_vortex_vertices=left_vortex_vertices,
            right_vortex_vertices=right_vortex_vertices,
            chord_vectors=chord_vectors,
            vortex_centers=vortex_centers,
            positions=positions,
            wing_indices=wing_indices,
        )
        vortex_core_radius, trailing_vortex_core_radius = self._get_vortex_core_radii(
            wing_indices,
            np.linalg.norm(right_vortex_vertices - left_vortex_vertices, axis=1),
        )
        influences = calculate_induced_velocity_horseshoe(
            *[np.reshape(vortex_centers[:, i], (-1, 1)) for i in range(3)],
            *left_vertices,
            *right_vertices,
            gamma=1.0,
            trailing_vortex_direction=self._wake_direction,
            vortex_core_radius=vortex_core_radius,
            trailing_vortex_core_radius=trailing_vortex_core_radius,
        )
        own_influences_along_wake = self._get_contacts_between_panels(
            wing_indices
        ) * sum(
            influence * self._wake_direction[i]
            for i, influence in enumerate(influences)
        )
        return [
            influence - own_influences_along_wake * self._wake_direction[i]
            for i, influence in enumerate(influences)
        ]

    def get_spanwise_loads(
        self,
        wing: Wing | int = 0,
        side: Literal["right", "left"] = "right",
        axis_x_over_c: float = 0.25,
        include_stall_margin: bool = False,
    ) -> dict[str, Vectorizable | list[Vectorizable]]:
        """
        Compute the loads along the span of a wing: local lift coefficients, lift per meter of span,
        shear, bending moment, torque, and more.

        Runs the analysis first, if it has not been run yet. If you change the analysis afterwards,
        such as its `op_point`, call `run()` again before this.

        Parameters
        ----------
        wing : Wing | int
            The wing: one of `airplane.wings`, or its index in that list.
        side : str
            Which half of a symmetric wing, "right" or "left". If the wing is not symmetric, this has
            no effect, and the loads run from its first cross-section (here, the "root") to its last.
        axis_x_over_c : float
            Where along the chord the reference axis is, as a fraction of the chord. The torque and the
            moment coefficient are about this axis. For a structure, use the location of its spar (more
            precisely, its elastic axis).
        include_stall_margin : bool
            If True, adds two arrays that show where the wing stalls first: 'CL_max', the maximum
            lift coefficient of the airfoil at each strip, from NeuralFoil, and 'stall_margin', which
            is 'CL_max' minus 'CL', averaged over about half a chord along the span. The wing begins to
            stall where this margin first reaches zero.
            NeuralFoil's maximum lift is often 10 to 30% too high for NACA airfoils. `high_lift_wing()`
            in `aerosandbox.library.aerodynamics` has a better method for these.
            Only stall at positive lift is considered.

        Returns
        -------
        dict[str, Vectorizable | list[Vectorizable]]
            A dictionary of arrays with one value for each of the wing's N strips, from the root to the
            tip. If the operating point is vectorized, with length K, then all quantities that depend on
            it have the shape (N, K).

            At the control point of each strip, on the reference axis. (This point is close to the middle
            of the strip. Next to a wing tip, it is closer to the tip.)

            - 'x', 'y', 'z' : the position, in geometry axes [m]
            - 'distance_from_root' : the distance from the root, measured along the span, in the y-z
              plane [m]
            - 'width' : the width of the strip, measured in the same way [m]
            - 'chord' : the chord [m]
            - 'Re' : the Reynolds number, based on this chord and the local freestream velocity [-]
            - 'CL', 'CD' : the lift and drag coefficients of the strip [-], based on its area and the
              local freestream velocity. The lift is perpendicular to this velocity and to the span.
              The drag is all that the analysis has: in `VortexLatticeMethod`, only the induced drag,
              unless it has `include_profile_drag=True`.
            - 'CM' : the pitching moment coefficient about the reference axis [-]
            - 'lift_per_span', 'drag_per_span' : the same forces per span [N/m]
            - 'torque_per_span' : the pitching moment about the reference axis, per span [Nm/m].
              Positive is nose-up.
            - 'force_per_span' : the whole force per span, as [x, y, z] components in geometry axes [N/m]
            - 'shear' : the internal shear force, normal to the surface [N]. It is positive if the
              loads outboard pull towards the upper side of the airfoil.
            - 'bending_moment' : the internal bending moment, about an axis parallel to the x-axis
              [Nm]. It is positive if it bends the tip towards the upper side of the airfoil.
            - 'torque' : the internal torque [Nm], about a line through this point that runs along the
              span, perpendicular to the x-axis. Positive turns the nose of the outboard part up.
            - 'internal_force', 'internal_moment' : the whole internal force [N] and moment about this
              point [Nm], as [x, y, z] components in geometry axes. They are the sum of all loads
              outboard. For a swept spar, project the moment on the spar's direction to get its torque.

            And at the root, where the reference axis meets the first cross-section, scalars (or arrays
            of length K): 'root_shear', 'root_bending_moment', 'root_torque', 'root_force', and
            'root_moment', defined in the same way.

            These are the aerodynamic loads only. Subtract the wing's weight times the load factor to
            get the net loads on the structure.

        Examples
        --------
        >>> vlm = asb.VortexLatticeMethod(
        >>>     airplane=airplane,
        >>>     op_point=asb.OperatingPoint(velocity=20, alpha=5),
        >>> )
        >>> loads = vlm.get_spanwise_loads(wing=airplane.wings[0], axis_x_over_c=0.35)
        >>> plt.plot(loads["y"], loads["CL"])
        >>> loads["root_bending_moment"]
        """
        # An analysis that was run and saved before AeroSandbox 4.3.0 has no `_strip_centers`.
        if not (hasattr(self, "forces_geometry") and hasattr(self, "_strip_centers")):
            self.run()

        ### Find the strips
        wings = self.airplane.wings
        if isinstance(wing, Wing):
            matches = [i for i, w in enumerate(wings) if w is wing]
            if not matches:
                raise ValueError(
                    "This wing is not in `airplane.wings` of the analysis. Pass one of these, or its index."
                )
            wing = matches[0]
        wing = range(len(wings))[wing]  # Allows negative indices, and checks the range
        if side not in ("right", "left"):
            raise ValueError(f'`side` must be "right" or "left", but it is {side!r}.')
        if not wings[wing].symmetric:
            side = "right"
        strips = range(*self._strips[wing, side])
        n = len(strips)

        strip = self._describe_strips(strips, axis_x_over_c)
        middle, width, chord = strip.middle, strip.width, strip.chord
        inner, outer = (
            (strip.left, strip.right) if side == "right" else (strip.right, strip.left)
        )

        ### Sum the loads of the panels in each strip
        def sum_over_strips(vectors):
            if not _is_vectorized(self.op_point):
                vectors = _components(vectors)
            return self._sum_over_strips(vectors, strips)

        forces = sum_over_strips(self.forces_geometry)
        moments = sum_over_strips(self.moments_geometry)

        # Move the moments from the moment reference point to the control point of each strip
        moments = [m - dm for m, dm in zip(moments, _cross(strip.arms, forces))]

        def per_span(x):
            return np.multiply(x, 1 / width)

        lift_per_span = per_span(_dot(forces, strip.lift_direction))
        drag_per_span = per_span(_dot(forces, strip.drag_direction))
        torque_per_span = per_span(_dot(moments, strip.span_direction))
        force_unit = np.multiply(strip.dynamic_pressure, chord)  # Per unit of span

        ### Integrate from the tip to the root
        # A cut through the control point of a strip carries all strips outboard, and the outer part of
        # its own.
        outer_part = np.reshape(1 - self._strip_centers[wing, side], (-1, 1))

        def sum_outboard(x):
            return np.triu(np.ones((n, n)), 1) @ x + np.multiply(outer_part, x)

        moments_about_origin = [
            m + dm for m, dm in zip(moments, _cross(middle, forces))
        ]
        internal_force = [sum_outboard(f) for f in forces]
        internal_moment = [
            sum_outboard(m) - dm + own
            for m, dm, own in zip(
                moments_about_origin,
                _cross(middle, internal_force),
                # The center of the outer part lies halfway between the cut and the outer edge
                _cross(
                    [outer_part * (o - m) / 2 for o, m in zip(outer, middle)], forces
                ),
            )
        ]

        root = [x[:1, :] for x in inner]
        root_force = [np.sum(f, axis=0) for f in forces]
        root_moment = [np.sum(m, axis=0) for m in moments_about_origin]

        if _is_vectorized(self.op_point):

            def at_strips(x):
                return x

            def at_root(x):
                return np.reshape(x, -1)
        else:

            def at_strips(x):
                return np.reshape(x, -1)

            def at_root(x):
                return np.reshape(x, -1)[0]

        root_force = [np.reshape(f, (1, -1)) for f in root_force]
        root_moment = [
            np.reshape(m, (1, -1)) - dm
            for m, dm in zip(root_moment, _cross(root, root_force))
        ]

        sign = 1 if side == "right" else -1

        def get_components(force, moment, normal, span_direction):
            """Get the shear, bending moment and torque."""
            return _dot(force, normal), sign * moment[0], _dot(moment, span_direction)

        shear, bending_moment, torque = get_components(
            internal_force, internal_moment, strip.normal, strip.span_direction
        )
        root_shear, root_bending_moment, root_torque = get_components(
            root_force,
            root_moment,
            [x[:1, :] for x in strip.normal],
            [x[:1, :] for x in strip.span_direction],
        )

        loads = {
            "x": np.reshape(middle[0], -1),
            "y": np.reshape(middle[1], -1),
            "z": np.reshape(middle[2], -1),
            "distance_from_root": np.reshape(np.sum(width) - sum_outboard(width), -1),
            "width": np.reshape(width, -1),
            "chord": np.reshape(chord, -1),
            "Re": at_strips(strip.Re),
            "CL": at_strips(lift_per_span / force_unit),
            "CD": at_strips(drag_per_span / force_unit),
            "CM": at_strips(torque_per_span / np.multiply(force_unit, chord)),
            "lift_per_span": at_strips(lift_per_span),
            "drag_per_span": at_strips(drag_per_span),
            "torque_per_span": at_strips(torque_per_span),
            "force_per_span": [at_strips(per_span(f)) for f in forces],
            "shear": at_strips(shear),
            "bending_moment": at_strips(bending_moment),
            "torque": at_strips(torque),
            "internal_force": [at_strips(f) for f in internal_force],
            "internal_moment": [at_strips(m) for m in internal_moment],
            "root_shear": at_root(root_shear),
            "root_bending_moment": at_root(root_bending_moment),
            "root_torque": at_root(root_torque),
            "root_force": [at_root(f) for f in root_force],
            "root_moment": [at_root(m) for m in root_moment],
        }

        if include_stall_margin:
            CL_max = self._compute_CL_max(strips)
            loads["CL_max"] = at_strips(CL_max)
            loads["stall_margin"] = at_strips(
                self._average_over_half_a_chord(
                    CL_max - lift_per_span / force_unit,
                    strip,
                    symmetric=wings[wing].symmetric,
                )
            )

        return loads

    def _describe_strips(
        self, strips: range, axis_x_over_c: float = 0.25
    ) -> SimpleNamespace:
        """
        Compute the geometry of some strips, and the freestream that they see.

        Vectors are lists of the [x, y, z] components, in geometry axes, each of which is an n x 1 or
        n x K array, for n strips and an operating point of length K.
        """
        n = len(strips)
        first_panels = np.array(strips) * self._panels_per_strip
        last_panels = first_panels + self._panels_per_strip - 1

        def get_edge(front_vertices, back_vertices):
            leading_edge = front_vertices[first_panels, :]
            trailing_edge = back_vertices[last_panels, :]
            axis = leading_edge + axis_x_over_c * (trailing_edge - leading_edge)
            return _components(axis), _components(trailing_edge - leading_edge)

        left, left_chord = get_edge(self.front_left_vertices, self.back_left_vertices)
        right, right_chord = get_edge(
            self.front_right_vertices, self.back_right_vertices
        )
        center = np.reshape(
            self._get_strip_centers()[strips.start : strips.stop], (-1, 1)
        )
        middle = [a + center * (b - a) for a, b in zip(left, right)]
        chord_vector = [a + center * (b - a) for a, b in zip(left_chord, right_chord)]
        chord = _norm(chord_vector)

        # Directions along the span (to the right) and normal to the surface, both perpendicular to x
        span_vector = [np.zeros((n, 1)), right[1] - left[1], right[2] - left[2]]
        width = _norm(span_vector)
        span_direction = [x / width for x in span_vector]
        normal = [span_direction[0], -span_direction[2], span_direction[1]]

        arms = [middle[i] - self.xyz_ref[i] for i in range(3)]
        velocities = _compute_freestream_velocities(
            self.op_point, np.concatenate(arms, axis=1)
        )
        speed = _norm(velocities)
        drag_direction = [v / speed for v in velocities]
        lift_vector = _cross(drag_direction, span_direction)

        atmosphere = self.op_point.atmosphere
        density = _wide(atmosphere.density(), self.op_point)
        viscosity = _wide(atmosphere.dynamic_viscosity(), self.op_point)
        speed_of_sound = _wide(atmosphere.speed_of_sound(), self.op_point)

        return SimpleNamespace(
            left=left,  # The points on the reference axis at the left and right edges of each strip
            right=right,
            middle=middle,  # The control point between them
            arms=arms,  # The same, relative to `xyz_ref`
            chord_vector=chord_vector,  # From the leading to the trailing edge
            chord=chord,
            width=width,
            span_direction=span_direction,
            normal=normal,
            drag_direction=drag_direction,
            lift_direction=[x / _norm(lift_vector) for x in lift_vector],
            dynamic_pressure=0.5 * np.multiply(density, speed**2),
            Re=np.multiply(density / viscosity, np.multiply(speed, chord)),
            mach=np.multiply(1 / speed_of_sound, speed),
        )

    @staticmethod
    def _get_weights_of_neighbors(
        strip: SimpleNamespace, mirrored: bool = False
    ) -> np.ndarray:
        """
        Get how much each strip (or its mirror image; columns) counts in an average over about half a
        chord along the span around each strip (rows), per unit of its width.
        """
        _, y, z = strip.middle
        y_others = -y if mirrored else y
        distances = [
            np.multiply(np.add(a, -np.reshape(b, (1, -1))), 2 / strip.chord)
            for a, b in ((y, y_others), (z, z))
        ]
        return np.exp(-(distances[0] ** 2) - distances[1] ** 2)

    def _average_over_half_a_chord(
        self, values: np.ndarray, strip: SimpleNamespace, symmetric: bool
    ) -> np.ndarray:
        """
        Average a quantity along the span of one side of a wing: an n x K array, for n strips.

        In a vortex lattice, the lift of a narrow strip beside a bend of the wing, such as at the root of a
        swept wing, grows without limit as the strips get narrower. The flow can't follow such a
        change within much less than a chord.
        """
        weights = self._get_weights_of_neighbors(strip)
        if symmetric:
            weights = weights + self._get_weights_of_neighbors(strip, mirrored=True)
        weights = np.multiply(weights, np.reshape(strip.width, (1, -1)))
        return (weights @ values) / np.reshape(np.sum(weights, axis=1), (-1, 1))

    def _sum_over_strips(
        self, vectors: list[np.ndarray], strips: range
    ) -> list[np.ndarray]:
        """Sum the panels in each strip. Takes and returns vectors as lists of their components."""
        is_in_strip = np.kron(np.eye(len(strips)), np.ones((1, self._panels_per_strip)))
        start, stop = [i * self._panels_per_strip for i in (strips.start, strips.stop)]
        return [is_in_strip @ component[start:stop, :] for component in vectors]

    def _get_section_aerodynamics(
        self, strips: range, Re: np.ndarray, mach: np.ndarray
    ) -> tuple[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], np.ndarray]:
        """
        Get a function that looks up the 2D aerodynamics of the airfoils of some strips.

        By simple sweep theory, the lift of a swept wing's section is that of its airfoil times the
        cosine of the sweep angle, at the same angle of attack along the chord. The Mach number that
        matters is that perpendicular to the lifting line.

        Parameters
        ----------
        strips : range
            The n strips.
        Re, mach : np.ndarray
            The Reynolds number and the Mach number of the whole flow [-]. For M cases, each is an
            M x n array.

        Returns
        -------
        tuple[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], np.ndarray]
            - A function that takes the angles of attack along the chord [degrees], as an M x n array.
              It returns the lift and drag coefficients [-], based on the dynamic pressure of the
              whole flow, in the same shape.
            - The cosines of the sweep angles, also in this shape.
        """
        airfoils, control_surfaces, cos_sweeps = self._describe_sections()
        n_cases, n = Re.shape
        cos_sweeps = np.reshape(cos_sweeps[strips.start : strips.stop], (1, -1))
        cos_sweeps = np.reshape(np.ones((n_cases, 1)) @ cos_sweeps, -1)

        airfoil_stack = _AirfoilStack(airfoils[strips.start : strips.stop]).take(
            np.tile(np.arange(n), n_cases)
        )
        stacked_control_surfaces = _stack_control_surfaces(
            control_surfaces[strips.start : strips.stop] * n_cases
        )
        for (
            surf
        ) in stacked_control_surfaces:  # Along the chord, a deflection is smaller
            surf.deflection = surf.deflection * cos_sweeps

        def look_up(alphas):
            aero = airfoil_stack.get_aero_from_neuralfoil(
                alpha=np.reshape(alphas, -1),
                Re=np.maximum(np.reshape(Re, -1), 1),  # NeuralFoil takes the logarithm
                mach=np.reshape(mach, -1) * cos_sweeps,
                control_surfaces=stacked_control_surfaces,
                model_size=self.model_size,
            )
            return (
                np.reshape(aero["CL"] * cos_sweeps, (n_cases, n)),
                np.reshape(aero["CD"], (n_cases, n)),
            )

        return look_up, np.reshape(cos_sweeps, (n_cases, n))

    def _describe_sections(
        self,
    ) -> tuple[list[Airfoil], list[list[ControlSurface]], np.ndarray]:
        """
        Get the airfoil, the control surfaces, and the cosine of the sweep angle of each strip.
        """
        airfoils, control_surfaces = [], []

        for i, wing in enumerate(self.airplane.wings):
            if self.spanwise_resolution > 1:
                wing = wing.subdivide_sections(
                    ratio=self.spanwise_resolution,
                    spacing_function=self.spanwise_spacing_function,
                )
            sections = [
                (a, b)
                for j, (a, b) in enumerate(zip(wing.xsecs[:-1], wing.xsecs[1:]))
                if wing._section_has_span(j)
            ]
            for side in ["right", "left"] if wing.symmetric else ["right"]:
                for a, b in sections:
                    airfoils.append(_get_airfoil_between(a.airfoil, b.airfoil))
                    control_surfaces.append([])
                    for surf in a.control_surfaces:
                        if side == "left" and not surf.symmetric:
                            surf = surf.copy()
                            surf.deflection = -surf.deflection
                        control_surfaces[-1].append(surf)

        # The strips feel the same sweep as in the lifting-line solvers
        strip = self._describe_strips(range(len(airfoils)))
        chord_vectors = np.concatenate(strip.chord_vector, axis=1)
        vortex_bound_leg = np.concatenate(
            [b - a for a, b in zip(strip.left, strip.right)], axis=1
        )
        normals = np.cross(chord_vectors, vortex_bound_leg)
        _, cos_sweeps = _compute_forward_directions(
            normal_directions=normals
            / np.reshape(np.linalg.norm(normals, axis=1), (-1, 1)),
            chord_vectors=chord_vectors,
            vortex_bound_leg=vortex_bound_leg,
            positions=_get_positions_along_wings(
                strips=self._strips,
                strip_centers=self._strip_centers,
                chord_vectors=chord_vectors,
                vortex_centers=np.concatenate(strip.middle, axis=1),
                vortex_bound_leg=vortex_bound_leg,
            ),
            wing_indices=np.concatenate(
                [
                    np.full(stop - start, i)
                    for (i, _), (start, stop) in self._strips.items()
                ]
            ),
        )

        return airfoils, control_surfaces, cos_sweeps

    def _compute_CL_max(
        self, strips: range, method: Literal["neuralfoil", "datcom"] = "neuralfoil"
    ) -> np.ndarray:
        """
        Compute the maximum lift coefficient of the airfoil at each strip [-]: an n x K array.

        See `Cl_max_airfoil()` for the methods. "datcom" ignores control surfaces.
        """
        strip = self._describe_strips(strips)
        Re = np.multiply(strip.Re, np.ones((1, len(self.op_point)))).T
        mach = np.multiply(strip.mach, np.ones((1, len(self.op_point)))).T
        n_points = Re.shape[0]
        alphas = np.arange(26)

        def get_CL_max_from_neuralfoil(Re, mach):
            look_up, cos_sweeps = self._get_section_aerodynamics(
                strips,
                Re=np.concatenate([Re] * len(alphas)),
                mach=np.concatenate([mach] * len(alphas)),
            )
            CLs, _ = look_up(np.kron(np.reshape(alphas, (-1, 1)), np.ones(Re.shape)))
            CL_max = functools.reduce(
                np.fmax,
                [CLs[i * n_points : (i + 1) * n_points, :] for i in range(len(alphas))],
            )
            return CL_max, cos_sweeps[:n_points, :]

        CL_max, cos_sweeps = get_CL_max_from_neuralfoil(Re, mach)
        if method == "neuralfoil":
            return CL_max.T

        Re_charts = np.maximum(Re, 3e6)
        CL_max_at_Re_charts, _ = get_CL_max_from_neuralfoil(Re_charts, 0 * mach)
        airfoils, _, _ = self._describe_sections()
        Cl_max_from_charts = np.concatenate(
            [
                np.reshape(
                    _Cl_max_from_charts(
                        airfoils[strip_index], np.reshape(Re_charts[:, i], -1)
                    ),
                    (-1, 1),
                )
                for i, strip_index in enumerate(strips)
            ],
            axis=1,
        )
        return np.multiply(
            np.multiply(Cl_max_from_charts, cos_sweeps),
            np.minimum(CL_max / CL_max_at_Re_charts, 1),
        ).T

    def _compute_profile_drag(
        self, forces: list[np.ndarray]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        Compute the profile drag of the airfoil at each strip, at the strip's own angle of attack.

        In a vortex lattice, as in thin-airfoil theory, the lift coefficient of a strip is 2 pi times
        its angle of attack relative to its zero-lift line, with the downwash included. So the angle
        follows from the lift. This also holds past stall, and at low Reynolds numbers, where the airfoil has
        less lift than this.

        The drag acts along the local freestream. It is spread evenly over the panels of each strip,
        and applied at the control points of their bound vortices.

        Parameters
        ----------
        forces : list[np.ndarray]
            The inviscid force on each panel [N], as components in geometry axes.

        Returns
        -------
        tuple[list[np.ndarray], list[np.ndarray]]
            The force [N] on each panel and its moment about `xyz_ref` [Nm], in the same form.
        """
        n_strips = max(stop for _, stop in self._strips.values())
        strips = range(n_strips)
        strip = self._describe_strips(strips)
        force_unit = np.multiply(strip.dynamic_pressure, strip.chord * strip.width)
        CLs = _dot(self._sum_over_strips(forces, strips), strip.lift_direction)
        CLs = (CLs / force_unit).T

        Re = np.multiply(strip.Re, np.ones(CLs.T.shape)).T
        mach = np.multiply(strip.mach, np.ones(CLs.T.shape)).T
        look_up, cos_sweeps = self._get_section_aerodynamics(strips, Re, mach)

        # Find the angle of zero lift, with a fixed number of steps, which keeps the results smooth. The vortex
        # lattice has no boundary layer, so use a high Reynolds number: at a low one, this angle can be 2 degrees
        # higher.
        look_up_at_high_Re, _ = self._get_section_aerodynamics(
            strips, 1e7 * np.ones(Re.shape), mach
        )
        alphas_zero_lift = np.zeros(CLs.shape)
        for _ in range(5):
            alphas_zero_lift = alphas_zero_lift - np.degrees(
                look_up_at_high_Re(alphas_zero_lift)[0] / cos_sweeps / (2 * np.pi)
            )

        machs = np.reshape(_wide(self.op_point.mach(), self.op_point), (-1, 1))
        prandtl_glauert_factor = np.sqrt(1 - np.multiply(machs, cos_sweeps) ** 2)
        section_CLs, CDs = look_up(
            alphas_zero_lift
            + np.degrees(CLs / cos_sweeps * prandtl_glauert_factor / (2 * np.pi))
        )

        if not np.is_casadi_type(CLs):
            worst = np.argmax(np.abs(CLs - section_CLs))
            CL, section_CL = CLs.flat[worst], section_CLs.flat[worst]
            if np.abs(CL - section_CL) > 0.2:
                warnings.warn(
                    f"A wing section has a lift coefficient of {CL:.2f}, but its airfoil has {section_CL:.2f} at the "
                    f"same angle of attack and Reynolds number ({Re.flat[worst]:.2g}).\nEither this part of the wing is "
                    "stalled, or its Reynolds number is so low that the airfoil lifts less than in inviscid flow.\nThis "
                    "analysis can't model that, so the lift is off, and the profile drag is an estimate. Use "
                    "`asb.LiftingLine` instead.\nTo see where the wing stalls, use `get_spanwise_loads(wing, "
                    "include_stall_margin=True)`.",
                    stacklevel=4,
                )

        drag = np.multiply(CDs.T, force_unit) / self._panels_per_strip
        spread = np.kron(np.eye(n_strips), np.ones((self._panels_per_strip, 1)))
        panel_forces = [
            spread @ np.multiply(drag, direction) for direction in strip.drag_direction
        ]
        arms = np.add(self.vortex_centers, -np.reshape(np.array(self.xyz_ref), (1, -1)))
        return panel_forces, _cross(_components(arms), panel_forces)
