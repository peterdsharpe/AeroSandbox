import casadi as cas

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from aerosandbox.geometry import Wing


def tall(array):
    return np.reshape(array, (-1, 1))


def wide(array):
    return np.reshape(array, (1, -1))


def interpolation_matrix(x, nodes):
    """
    Return the matrix M with which `M @ values` interpolates linearly between the values at the nodes, which are in
    ascending order. Beyond the first and the last node, the value is that of the nearest node.
    """
    distances = np.add(tall(x), -wide(nodes[:-1]))
    widths = wide(nodes[1:] - nodes[:-1]) + 1e-100
    fractions = np.clip(np.multiply(distances, 1 / widths), 0, 1)
    edge = np.ones((np.length(x), 1))
    return np.concatenate([edge, fractions], axis=1) - np.concatenate(
        [fractions, 0 * edge], axis=1
    )


def with_variables_at_one(expressions: list) -> np.ndarray:
    """Return the values of numbers, or of expressions if all variables in them are 1, as a vector."""
    if not np.is_casadi_type(expressions):
        return np.array(expressions)
    expression = cas.vertcat(*expressions)
    symbols = cas.symvar(expression)
    function = cas.Function("f", symbols, [expression])
    return function.call([1] * len(symbols))[0].full()[:, 0]


def probably_has_two_halves(wing: Wing) -> bool:
    """
    Return whether a wing with `symmetric=False` runs from tip to tip, or guess it if this depends on variables.

    The number of strips and vortices has to be fixed before the values of the variables are known. So, this sets all of
    them to 1. (`asb.Opti` scales its variables, so that this is near the size of the initial guess.) A wrong guess, such
    as with an unusual `scale`, gives a wing the discretization of the other kind, but `np.where` still selects the right
    formulas.
    """
    has_two_halves = wing._has_two_halves()
    if isinstance(has_two_halves, bool):
        return has_two_halves
    return bool(with_variables_at_one([has_two_halves])[0])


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

    def __init__(self, wing: Wing):
        sides = [1, -1] if wing.symmetric else [1]
        section_ids = [  # The same sections as in `AeroBuildup.wing_aerodynamics()`
            i for i in range(len(wing.xsecs) - 1) if wing._section_has_span(i)
        ]
        n_sections = len(section_ids)
        has_two_halves = wing._has_two_halves()  # From tip to tip, with symmetric=False
        # Vortices per section and side
        n = int(np.ceil((16 if probably_has_two_halves(wing) else 8) / n_sections))
        fractions = np.linspace(0, 1, n + 1)

        quarter_chords = [
            wing._compute_xyz_of_WingXSec(i, x_nondim=0.25, z_nondim=0)
            for i in range(len(wing.xsecs))
        ]
        spans = wing.span(type="yz", _sectional=True)

        ### Find the vertices of the vortices, and the position of their centers along the span, from the wing's middle.
        if wing.symmetric:
            inner = np.abs(quarter_chords[0][1])
            half_span = inner + sum(spans)
        else:
            inner = -sum(spans) / 2
            half_span = sum(spans) / 2

        lefts, rights, positions, widths, chords = [], [], [], [], []

        for section_id in section_ids:
            a, b = quarter_chords[section_id], quarter_chords[section_id + 1]
            span = spans[section_id]
            chord_a, chord_b = [wing.xsecs[section_id + i].chord for i in (0, 1)]
            for side in sides:
                points = [a[i] + (b[i] - a[i]) * fractions for i in range(3)]
                points[1] = side * points[1]
                inboard = [p[:-1] for p in points]
                outboard = [p[1:] for p in points]
                lefts.append(inboard if side == 1 else outboard)
                rights.append(outboard if side == 1 else inboard)
                positions.append(
                    side * (inner + span * (fractions[:-1] + fractions[1:]) / 2)
                )
                widths.append(span / n * np.ones(n))
                chords.append(
                    chord_a + (chord_b - chord_a) * (fractions[:-1] + fractions[1:]) / 2
                )
            inner = inner + span

        self.centers = [
            np.concatenate([(a[i] + b[i]) / 2 for a, b in zip(lefts, rights)])
            for i in range(3)
        ]
        self.chords = np.concatenate(chords)

        self.has_bridge = wing.symmetric
        if self.has_bridge:
            # Another vortex bridges the gap between the left and the right root, if there is one
            root = [quarter_chords[0][i] * np.ones(1) for i in range(3)]
            mirrored_root = [root[0], -root[1], root[2]]
            lefts.append(mirrored_root)
            rights.append(root)

        self.left = [np.concatenate([p[i] for p in lefts]) for i in range(3)]
        self.right = [np.concatenate([p[i] for p in rights]) for i in range(3)]
        self.mean_width = sum(spans) / (n * n_sections)

        ### Find the strengths of the vortices, for a unit circulation of each section.
        position = np.concatenate(positions)
        width = np.concatenate(widths)
        ellipse = (1 - (position / half_span) ** 2) ** 0.5

        # The section that each vortex belongs to
        sections = np.kron(np.eye(n_sections * len(sides)), np.ones((n, 1)))
        # The same, but giving the mean of the left and the right side
        sections_mean = np.kron(
            np.eye(n_sections), np.ones((len(sides) * n, len(sides))) / len(sides)
        )
        if has_two_halves is not False:
            mirrored = interpolation_matrix(-position, position) @ sections
            sections_mean = np.where(
                has_two_halves, (sections + mirrored) / 2, sections
            )
        # The mean over the vortices of each section
        self.averaging = sections.T / n

        self.distribution = (
            sections_mean
            + tall(ellipse / np.sum(ellipse * width)) @ (wide(width) @ sections_mean)
        ) / 2
        if wing.symmetric:
            # The bridging vortex has half the circulation at the roots, since AeroBuildup counts half of the gap as a
            # part of the span. As there, this fades out if the wing is vertical, as with twin fins.
            roots = np.zeros((1, len(sections)))
            roots[0, 0] = roots[0, n] = 0.5
            self.distribution = (
                np.concatenate([np.eye(len(sections)), 0 * roots]) @ self.distribution
                + 0.5
                * np.cosd(wing.mean_dihedral_angle()) ** 2
                * np.concatenate([0 * np.eye(len(sections)), roots])
                @ self.distribution
            )

        ### Go from sections to strips
        strips = np.kron(
            np.eye(n_sections), np.kron(np.ones((1, 2)), np.eye(len(sides)))
        )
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
        of each section, is `M @ circulation_other`.
        """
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
        velocities = calculate_induced_velocity_horseshoe(
            *[tall(x) for x in self.centers],
            *[wide(x) for x in other.left],
            *[wide(x) for x in other.right],
            vortex_core_radius=1e-8,
            # As in `LiftingLine`, for trailing vortices that pass close to another wing
            trailing_vortex_core_radius=0.01 * other.mean_width,
            bound_solid_core_radius=bound_core_radius,
        )
        return [
            self.averaging @ velocity @ other.distribution for velocity in velocities
        ]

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
                np.add(tall(a[1]), -wide(b[1])) ** 2
                + np.add(tall(a[2]), -wide(b[2])) ** 2
                + radius_squared
            )

        influence = (
            log_distance(self.left, other.left)
            + log_distance(self.right, other.right)
            - log_distance(self.left, other.right)
            - log_distance(self.right, other.left)
        )
        return self.distribution.T @ influence @ other.distribution / (-4 * np.pi)
