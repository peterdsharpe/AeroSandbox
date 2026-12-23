from typing import Literal

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _components,
    _compute_freestream_velocities,
    _cross,
    _is_vectorized,
    _wide,
)
from aerosandbox.geometry import Wing
from aerosandbox.numpy.typing import Vectorizable


def _dot(a: list[np.ndarray], b: list[np.ndarray]) -> np.ndarray:
    """Compute the dot product of two vectors, given as lists of components that broadcast."""
    return sum(np.multiply(a_i, b_i) for a_i, b_i in zip(a, b))


def _norm(a: list[np.ndarray]) -> np.ndarray:
    """Compute the length of a vector, given as a list of its components."""
    return np.sqrt(_dot(a, a) + 1e-100)  # Its gradient is finite, even in still air


class _SpanwiseLoads:
    """
    Adds `get_spanwise_loads()` to an analysis that divides wings into strips.

    The panels must be ordered as in `Wing.mesh_thin_surface()`. `run()` must set these attributes:

    - `_strips`: the range of strips of each half of each wing, which `_add_strips()` makes.
    - `_panels_per_strip`: the number of panels in each strip.
    - `front_left_vertices`, `back_left_vertices`, `back_right_vertices`, `front_right_vertices`,
      `forces_geometry` and `moments_geometry`, for all panels.
    """

    def _add_strips(self, wing_index: int, wing: Wing) -> None:
        """
        Add the strips of a wing to `_strips`, which must be an empty dictionary at first.

        Parameters
        ----------
        wing_index : int
            The index of the wing in `airplane.wings`.
        wing : Wing
            The wing, after any spanwise subdivision.
        """
        n = sum(wing._section_has_span(i) for i in range(len(wing.xsecs) - 1))
        for side in ["right", "left"] if wing.symmetric else ["right"]:
            start = sum(len(strips) for strips in self._strips.values())
            self._strips[wing_index, side] = range(start, start + n)

    def get_spanwise_loads(
        self,
        wing: Wing | int = 0,
        side: Literal["right", "left"] = "right",
        axis_x_over_c: float = 0.25,
    ) -> dict[str, Vectorizable | list[Vectorizable]]:
        """
        Compute the loads along the span of a wing: local lift coefficients, lift per meter of span,
        shear, bending moment, torque, and more.

        Runs the analysis first, if it has not been run yet.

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

        Returns
        -------
        dict[str, Vectorizable | list[Vectorizable]]
            A dictionary of arrays with one value for each of the wing's N strips, from the root to the
            tip. If the operating point is vectorized, with length K, then all quantities that depend on
            it have the shape (N, K).

            At the middle of each strip, on the reference axis:

            - 'x', 'y', 'z' : the position, in geometry axes [m]
            - 'distance_from_root' : the distance from the root, measured along the span, in the y-z
              plane [m]
            - 'width' : the width of the strip, measured in the same way [m]
            - 'chord' : the chord [m]
            - 'Re' : the Reynolds number, based on this chord and the local freestream velocity [-]
            - 'CL', 'CD' : the lift and drag coefficients of the strip [-], based on its area and the
              local freestream velocity. The lift is perpendicular to this velocity and to the span.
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
        if not hasattr(self, "forces_geometry"):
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
        strips = self._strips[wing, side]
        n = len(strips)

        ### Compute the geometry of each strip. All vectors are lists of the [x, y, z] components.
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
        inner, outer = (left, right) if side == "right" else (right, left)
        middle = [(a + b) / 2 for a, b in zip(left, right)]
        chord = _norm([(a + b) / 2 for a, b in zip(left_chord, right_chord)])

        # Directions along the span (to the right) and normal to the surface, both perpendicular to x
        span_vector = [np.zeros((n, 1)), right[1] - left[1], right[2] - left[2]]
        width = _norm(span_vector)
        span_direction = [x / width for x in span_vector]
        normal = [span_direction[0], -span_direction[2], span_direction[1]]

        ### Sum the loads of the panels in each strip
        def sum_over_strips(vectors):
            if not _is_vectorized(self.op_point):
                vectors = _components(vectors)
            is_in_strip = np.kron(np.eye(n), np.ones((1, self._panels_per_strip)))
            start, stop = first_panels[0], last_panels[-1] + 1
            return [is_in_strip @ component[start:stop, :] for component in vectors]

        forces = sum_over_strips(self.forces_geometry)
        moments = sum_over_strips(self.moments_geometry)

        # Move the moments from the moment reference point to the middle of each strip
        arms = [middle[i] - self.xyz_ref[i] for i in range(3)]
        moments = [m - dm for m, dm in zip(moments, _cross(arms, forces))]

        ### Compute the coefficients
        velocities = _compute_freestream_velocities(
            self.op_point, np.concatenate(arms, axis=1)
        )
        speed = _norm(velocities)
        drag_direction = [v / speed for v in velocities]
        lift_vector = _cross(drag_direction, span_direction)
        lift_direction = [x / _norm(lift_vector) for x in lift_vector]

        density = _wide(self.op_point.atmosphere.density(), self.op_point)
        viscosity = _wide(self.op_point.atmosphere.dynamic_viscosity(), self.op_point)
        dynamic_pressure = 0.5 * np.multiply(density, speed**2)

        def per_span(x):
            return np.multiply(x, 1 / width)

        lift_per_span = per_span(_dot(forces, lift_direction))
        drag_per_span = per_span(_dot(forces, drag_direction))
        torque_per_span = per_span(_dot(moments, span_direction))
        force_unit = np.multiply(dynamic_pressure, chord)  # Per unit of span

        ### Integrate from the tip to the root
        # A cut through the middle of a strip carries all strips outboard, and the outer half of its own.
        outboard = np.triu(np.ones((n, n)), 1) + 0.5 * np.eye(n)
        moments_about_origin = [
            m + dm for m, dm in zip(moments, _cross(middle, forces))
        ]
        internal_force = [outboard @ f for f in forces]
        internal_moment = [
            outboard @ m - dm + half
            for m, dm, half in zip(
                moments_about_origin,
                _cross(middle, internal_force),
                # The center of the outer half lies halfway between the cut and the outer edge
                _cross([(o - m) / 4 for o, m in zip(outer, middle)], forces),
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
            internal_force, internal_moment, normal, span_direction
        )
        root_shear, root_bending_moment, root_torque = get_components(
            root_force,
            root_moment,
            [x[:1, :] for x in normal],
            [x[:1, :] for x in span_direction],
        )

        return {
            "x": np.reshape(middle[0], -1),
            "y": np.reshape(middle[1], -1),
            "z": np.reshape(middle[2], -1),
            "distance_from_root": np.reshape(outboard.T @ width, -1),
            "width": np.reshape(width, -1),
            "chord": np.reshape(chord, -1),
            "Re": at_strips(
                np.multiply(density / viscosity, np.multiply(speed, chord))
            ),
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
