from itertools import accumulate

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from aerosandbox.geometry import Wing
from aerosandbox.geometry._common import fraction_between


def tall(array):
    return np.reshape(array, (-1, 1))


def wide(array):
    return np.reshape(array, (1, -1))


def velocity_influences(pairs: list[tuple["WingWake", "WingWake"]]) -> list[list]:
    """
    `a.velocity_influence(b)` for each pair (a, b) of wings, from one call of `calculate_induced_velocity_horseshoe()`
    with the points and vortices of all pairs, entry by entry: in an optimization, the cores of all are one block,
    which costs as much to call as one for each pair.
    """
    arguments = [a._horseshoe_arguments(b) for a, b in pairs]
    shapes = [(np.length(a.centers), np.length(b.left)) for a, b in pairs]
    joined = {
        key: np.concatenate([np.ravel(np.broadcast_to(args[key], shape)) for args, shape in zip(arguments, shapes)])
        for key in arguments[0]
    }
    velocities = calculate_induced_velocity_horseshoe(**joined, vortex_core_radius=1e-8)
    ends = list(accumulate(rows * columns for rows, columns in shapes))
    return [
        [a.averaging @ np.reshape(velocity[end - rows * columns : end], (rows, columns)) @ b.distribution
         for velocity in velocities]
        for (a, b), (rows, columns), end in zip(pairs, shapes, ends)
    ]


def interpolation_matrix(x, nodes):
    """
    Return the matrix M with which `M @ values` interpolates linearly between the values at the nodes, which are in
    ascending order. Beyond the first and the last node, the value is that of the nearest node.
    """
    fractions = fraction_between(tall(x), wide(nodes[:-1]), wide(nodes[1:]))
    edge = np.ones((np.length(x), 1))
    return np.concatenate([edge, fractions], axis=1) - np.concatenate(
        [fractions, 0 * edge], axis=1
    )


class WingWake:
    """
    The vortex wake of a wing, to find how this wing influences the other wings of an airplane.

    The wake is a row of horseshoe vortices, whose strengths follow from the circulation of each section of the wing:
    its lift per unit span (in the YZ plane), divided by the density and the airspeed. The influence of one wing on
    another is then a matrix that depends on the geometry only. Its rows and columns are the strips of the two wings, of
    which `AeroBuildup` has two per section, from root to tip, with the right side of each strip before the left side if
    the wing is symmetric. Here, both strips of a section have the same circulation (their mean) and the same velocity.

    AeroBuildup computes only one lift for each section, so the wake needs an assumption about the distribution of lift
    over the span. As in Schrenk's method, this is the mean of the distribution over the sections and an ellipse, with
    the same total lift. Any difference between the left and the right half of a wing (e.g., when it rolls) is left out:
    with one lift for each section, its position is too uncertain to improve the agreement with AVL.

    Reference: Schrenk, O. "A Simple Approximation Method for Obtaining the Spanwise Lift Distribution". NACA TM 948.
    1940.
    """

    def __init__(self, wing: Wing, properties: dict):
        """
        Find the vortices of a wing, and their strengths.

        Parameters
        ----------
        wing : Wing
            The wing.
        properties : dict
            What `WingStrips` knows about the geometry of the wing.
        """
        sections = properties["sections"]
        sides = np.array([1, -1] if wing.symmetric else [1])
        n_sides, n_sections = len(sides), len(sections)
        has_two_halves = properties["has_two_halves"]
        # Vortices per section and side
        n = int(np.ceil((8 if has_two_halves is False else 16) / n_sections))
        fractions = np.linspace(0, 1, n + 1)
        middles = (fractions[:-1] + fractions[1:]) / 2

        quarter_chords, chords = properties["quarter_chords"], properties["chords"]
        spans = properties["sectional_spans"][sections]
        total_span = np.sum(properties["sectional_spans"])

        ### Find the vertices of the vortices. The first axes are the sections, the sides, and the vortices.
        a, b = quarter_chords[sections], quarter_chords[sections + 1]
        vertices = a[:, None, None] + (b - a)[:, None, None] * fractions[:, None]
        mirror = np.stack([np.ones(n_sides), sides, np.ones(n_sides)], axis=1)
        vertices = vertices * mirror[:, None]
        side = np.arange(n_sides)[:, None]
        is_left_side = sides[:, None] == -1
        self.left, self.right = [  # The outer vertex is the left one on the left side
            np.reshape(vertices[:, side, np.arange(n) + is_outer], (-1, 3))
            for is_outer in (is_left_side, ~is_left_side)
        ]
        # Along the y-axes of the frames, so that the circulation is that of the wing as it lifts
        is_turned_over = wing._is_turned_over()
        if is_turned_over:
            self.left, self.right = self.right, self.left
        self.centers = (self.left + self.right) / 2

        a, b = chords[sections], chords[sections + 1]
        self.chords = a[:, None, None] + (b - a)[:, None, None] * middles
        self.chords = np.reshape(self.chords * np.ones((n_sides, 1)), -1)

        self.has_bridge = wing.symmetric
        # The root is the end nearer the plane of symmetry, decided from values and held (`Wing._nearer_end_is_last()`), so
        # that the wing gives the same results drawn on either side, from either end
        root_is_last = np.get_value(wing._nearer_end_is_last()) == 1
        if self.has_bridge:
            # Another vortex bridges the gap between the left and the right root, if there is one
            root = quarter_chords[-1:] if root_is_last else quarter_chords[:1]
            ends = [root * np.array([1, -1, 1]), root][:: -1 if np.get_value(wing._side()) < 0 else 1]
            self.left = np.concatenate([self.left, ends[0]])
            self.right = np.concatenate([self.right, ends[1]])
        self.mean_width = total_span / (n * n_sections)

        ### Find the strengths of the vortices, for a unit circulation of each section.
        # The positions of their centers along the span, from the wing's middle
        if wing.symmetric:
            inner = wing._centerline_gap()
            half_span = inner + total_span
        else:
            inner = -total_span / 2
            half_span = total_span / 2
        starts = inner + np.cumsum(spans) - spans
        position = starts[:, None, None] + spans[:, None, None] * middles
        if root_is_last:  # Given from the tip: from the root, as the other order
            position = 2 * inner + total_span - position
        position = np.reshape(position * sides[:, None], -1)
        width = np.repeat(spans / n, n_sides * n)
        ellipse = (1 - (position / half_span) ** 2) ** 0.5

        # The section that each vortex belongs to
        section_of_vortex = np.kron(np.eye(n_sections * n_sides), np.ones((n, 1)))
        # The same, but giving the mean of the left and the right side
        sections_mean = np.kron(
            np.eye(n_sections), np.ones((n_sides * n, n_sides)) / n_sides
        )
        if has_two_halves is not False:
            mirrored = interpolation_matrix(-position, position) @ section_of_vortex
            sections_mean = np.where(
                has_two_halves, (section_of_vortex + mirrored) / 2, section_of_vortex
            )
        # The mean over the vortices of each section
        self.averaging = section_of_vortex.T / n

        self.distribution = (
            sections_mean
            + tall(ellipse / np.sum(ellipse * width)) @ (wide(width) @ sections_mean)
        ) / 2
        if wing.symmetric:
            # The bridging vortex has half the circulation at the roots, since AeroBuildup counts half of the gap as a
            # part of the span. As there, this fades out if the wing is vertical, as with twin fins.
            if root_is_last:  # The roots are the last vortices of the last section, on both sides
                roots = (self.distribution[-n - 1 : -n] + self.distribution[-1:]) / 2
            else:
                roots = (self.distribution[:1] + self.distribution[n : n + 1]) / 2
            share = 0.5 * np.cosd(wing.mean_dihedral_angle_deg()) ** 2
            self.distribution = np.concatenate([self.distribution, share * roots])

        ### Go from sections to strips
        strips = np.kron(np.eye(n_sections), np.kron(np.ones((1, 2)), np.eye(n_sides)))
        self.averaging = strips.T @ self.averaging
        self.distribution = self.distribution @ (strips / 2)

    def velocity_influence(self, other: "WingWake"):
        """
        Compute the velocity that the other wing induces on this wing.

        The trailing vortices extend in the +x direction (in geometry axes), as in the default of
        `VortexLatticeMethod` and in AVL.

        Returns
        -------
        A list with a matrix M [1/m] for each of the x, y, and z components (in geometry axes), with the strips of
        this wing as rows, and those of the other wing as columns. The velocity, averaged over the quarter-chord line
        of each section, is `M @ circulation_other`. For several pairs of wings, see `velocity_influences()`.
        """
        return velocity_influences([(self, other)])[0]

    def _horseshoe_arguments(self, other: "WingWake") -> dict:
        """The arguments of `calculate_induced_velocity_horseshoe()` for `velocity_influence()`."""
        # In a real wing, the bound vorticity is spread over the chord. So, as in `LiftingLine`, another wing that passes
        # close to it sees a line vortex with a core of about a quarter of the chord.
        bound_core_radius = (
            0.25 * (np.add(tall(self.chords) ** 2, wide(other.chords) ** 2) / 2) ** 0.5
        )
        if other.has_bridge:
            # The vortex in the gap at the root says how much circulation goes on to the other side, but not where: in a
            # fuselage, it is spread over the length, and in another wing that fills the gap, it follows that wing. So,
            # only its trailing legs count, and the infinite core removes the bound one.
            bound_core_radius = np.concatenate(
                [bound_core_radius, np.inf * np.ones((np.length(self.chords), 1))],
                axis=1,
            )
        fields = dict(zip(["x_field", "y_field", "z_field"], [tall(self.centers[:, i]) for i in range(3)]))
        lefts = dict(zip(["x_left", "y_left", "z_left"], [wide(other.left[:, i]) for i in range(3)]))
        rights = dict(zip(["x_right", "y_right", "z_right"], [wide(other.right[:, i]) for i in range(3)]))
        return dict(
            **fields, **lefts, **rights,
            # As in `LiftingLine`, for trailing vortices that pass close to another wing
            trailing_vortex_core_radius=0.01 * other.mean_width,
            bound_solid_core_radius=bound_core_radius,
        )

    def drag_influence(self, other: "WingWake"):
        """
        Compute the mutual induced drag of two wings, from the flow in the Trefftz plane.

        Returns
        -------
        A matrix M [-], with the strips of this wing as rows, and those of the other wing as columns. The drag on this
        wing due to the other is `density * circulation @ M @ circulation_other`. The drag on the other wing due to this
        one is the same, so the sum of both does not depend on the distance along x (Munk's stagger theorem).
        """
        # The kinetic energy per unit length of a set of line vortices with zero total circulation is
        # -density / (4 pi) * sum_i(sum_j(circulation_i * circulation_j * ln(distance_ij))). See Lamb, "Hydrodynamics",
        # 6th Ed., 1932, Art. 157. The induced drag is equal to it.
        # The added radius gives the mean of ln(distance) over the width of a vortex at zero distance.
        radius_squared = (np.exp(-1) / 2) ** 2 * self.mean_width * other.mean_width

        def log_distance(a, b):
            return 0.5 * np.log(
                np.sum((a[:, None, 1:] - b[None, :, 1:]) ** 2, axis=2) + radius_squared
            )

        influence = (
            log_distance(self.left, other.left)
            + log_distance(self.right, other.right)
            - log_distance(self.left, other.right)
            - log_distance(self.right, other.left)
        )
        return self.distribution.T @ influence @ other.distribution / (-4 * np.pi)
