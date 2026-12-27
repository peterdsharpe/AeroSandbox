"""
The wakes of all wings, from the circulations of their strips: induced drag in the Trefftz plane, and the velocities that
wings induce on each other. Prototype of the design studies `lanes2/wakes` and `lanes3/wakes2` (2026-12-26).

All matrices depend on the geometry only: they are computed once per call, shared by all operating points, and each
operating point costs a few products of small matrices. The lifting-line solve of a symmetric wing takes one side only.

1. Load shape. AeroBuildup's strip loads are strip theory times one 3D factor F per wing, so Gamma / F follows chord x
   local angle. Each wing gets panels (horseshoes on the quarter-chord line, cosine spacing, independent of how the wing
   is split into sections). A Weissinger (3/4-chord) solve on the true 3D geometry, over each group of touching wings
   (a fin on a tail carries its root circulation into the tail instead of shedding it), gives the load G (Gamma / F).
   The wake carries Gamma_w = G Gamma/F + U (P U)^-1 (Q Gamma - P G Gamma/F), where U are the loads for a uniform
   freestream angle upward and sideways (strip-theory loads chord x n_z and chord x n_y), and P, Q give their totals
   (lift and side force) for panels and strips: the totals are AeroBuildup's own, the shape is the lifting line's.
2. Induced drag in the Trefftz plane, on the true (y, z): within a group, point vortices at the panel edges and the wash
   at Multhopp's collocation points (exact for an elliptic load); between groups, the wash of vortex sheets averaged
   over each panel (finite where one wing's tip vortex meets another wing, so it needs no core).
3. Wash on the strips of other groups, normal to each strip: bound vorticity spread along the chord as on a flat plate
   and taken with thin-airfoil weights (Pistolesi's rule for a linear wash; it holds for close wings, as in biplanes);
   trailing vorticity as sheets (linear load between the panels' middles), its 2D wash averaged over each strip's width
   in closed form, times the fraction (1 + cos theta) / 2 of a semi-infinite vortex seen at the strip's 3/4 chord.
"""
from types import SimpleNamespace

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_wake import (
    interpolation_matrix,
)
from aerosandbox.common import are_known_to_be_equal
from aerosandbox.geometry import Wing
from aerosandbox.numpy.typing import Array, ArrayLike, Scalar

N_PER_SIDE = 8  # Panels per side of a wing
N_CHORD = 3  # Points along the chord, for the velocities on other wings


def tall(array: Array) -> Array:
    return array[:, None]


def wide(array: Array) -> Array:
    return array[None, :]


def _hat_weights(x: Array, nodes: Array) -> Array:
    """
    Matrix W with which W @ values interpolates linearly through (nodes, values), and beyond the first and last node,
    extends the first and last interval linearly. The nodes are in ascending order, at least two, and apart. Its rows add
    up to 1, and W @ nodes = x: so it also keeps the sum and the first moment of what it spreads with W.T.
    """
    m = np.length(nodes)
    t = (tall(x) - wide(nodes[:-1])) / wide(nodes[1:] - nodes[:-1])
    big = 1e30
    steps = np.eye(m)[1:] - np.eye(m)[:-1]
    t = np.maximum(t, wide(np.concatenate([-big * np.ones(1), np.zeros(m - 2)])))
    t = np.minimum(t, wide(np.concatenate([np.ones(m - 2), big * np.ones(1)])))
    return wide(np.eye(m)[0]) + t @ steps


def _placement(indices: onp.ndarray, n: int) -> onp.ndarray:
    """The n x len(indices) matrix that puts a vector at the given indices of a vector of length n."""
    P = onp.zeros((n, len(indices)))
    P[indices, onp.arange(len(indices))] = 1.0
    return P


class _WingPanels:
    """The panels of one wing's wake, from the left tip to the right tip (or from the first to the last cross-section)."""

    # Set by `AirplaneWake`: which panel is the bridge, and each panel's width and normal in the Trefftz plane
    is_bridge: Array
    width: Array
    normal: Array
    bridge_share_alone: Scalar  # Before a junction at its root took the bridge away

    def __init__(self, wing: Wing, p: dict, strips: dict, n_per_side: int):
        qc, chords, positions = p["quarter_chords"], p["chords"], p["positions"]
        # Whether a wing with `symmetric=False` runs from one side to the other: True, False, or unknown (it depends on
        # variables). If it may, the wake has the finer panels of two halves, and the strips of each half load its own.
        two_halves = p["has_two_halves"]
        # Where the root's quarter chord is in y: y_le + c x_y / 4, with c its chord (`_junctions`)
        self.root_leading_edge_y = wing.xsecs[0].xyz_le[1]
        self.root_chord_direction_y = p["frames"][0][0, 1]
        self.root_chord = chords[0]
        may_have_two_halves = two_halves is not False
        n_strips = len(strips["side"])
        # Cosine spacing over the span, with the collocation points at the middles in the angle (Multhopp, Lan): with
        # these, a discrete wake gives the downwash of an elliptic load exactly.
        if wing.symmetric:
            spacing = lambda u: np.sin(np.pi / 2 * u)  # Root to tip
            n = n_per_side
        else:
            spacing = lambda u: (1 - np.cos(np.pi * u)) / 2
            n = 2 * n_per_side if may_have_two_halves else n_per_side
        u = np.linspace(0, 1, n + 1)
        fractions, middle_fractions = spacing(u), spacing((u[1:] + u[:-1]) / 2)
        k = n
        edge_positions = positions[0] + (positions[-1] - positions[0]) * fractions
        middle_positions = positions[0] + (positions[-1] - positions[0]) * middle_fractions
        at_edges_and_middles = interpolation_matrix(np.concatenate([edge_positions, middle_positions]), positions)
        edges, at_middles = at_edges_and_middles[: n + 1] @ qc, at_edges_and_middles[n + 1 :]
        middles, chord = at_middles @ qc, at_middles @ chords

        # Which panels take g from which strips: each side (or half) apart
        if wing.symmetric:
            groups = [(np.arange(k), np.flatnonzero(strips["side"] == s)) for s in (1, -1)]
        else:
            groups = [(np.arange(k), np.arange(n_strips))]
            if may_have_two_halves:  # Strips are ordered by section, and the middle is a cross-section
                h = n_strips // 2
                halves = [(np.arange(k // 2), np.arange(h)), (np.arange(k // 2, k), np.arange(h, n_strips))]
        # The loads at the panels interpolate g / chord of the strips linearly. The strips take the drag of the panels
        # with the same weights, so the induced drag and its moments (as in roll, or in yaw) are where the panels are,
        # however many strips there are. (With the nearest two only, a panel near the tip gave its drag to the last strip:
        # yawing moments of the induced drag were 2% lower with one section than with six.) A strip can then take a
        # negative part of an outer panel's drag; the sum of each panel's parts is its drag.
        if wing.symmetric:  # Both sides have the same positions
            rows, columns = groups[0]
            hat = _hat_weights(middle_positions, strips["position"][columns])
            of_sides = [hat @ _placement(c, n_strips).T for _, c in groups]
        else:

            def weights_of(groups: list) -> Array:
                return sum(
                    _placement(rows, k) @ _hat_weights(middle_positions[rows], strips["position"][columns]) @ _placement(columns, n_strips).T
                    for rows, columns in groups
                )

            if two_halves is True:
                weights = weights_of(halves)
            elif two_halves is False:
                weights = weights_of(groups)
            else:
                weights = np.where(two_halves, weights_of(halves), weights_of(groups))

        if wing.symmetric:
            # Right side from root to tip, then the left side from root to tip (its outer vertex is the left one)
            mirrored = edges * np.array([1, -1, 1])
            middles = np.concatenate([middles, middles * np.array([1, -1, 1]), wide(qc[0] * np.array([1, 0, 1]))])
            left = np.concatenate([edges[:-1], mirrored[1:]])
            right = np.concatenate([edges[1:], mirrored[:-1]])
            chord = np.concatenate([chord, chord])
            weights = np.concatenate(of_sides)
            # A bridge across the gap at the root, with the mean circulation of both roots (fading out for vertical
            # surfaces such as twin fins). At zero gap, it has no effect.
            left = np.concatenate([left, wide(qc[0] * np.array([1, -1, 1]))])
            right = np.concatenate([right, wide(qc[0])])
            chord = np.concatenate([chord, np.reshape(chords[0], (1,))])
            weights = np.concatenate([weights, np.zeros((1, n_strips))])
            self.bridge_row = np.zeros(2 * k + 1)
            self.bridge_row[[0, k]] = -0.5 * float(1)
            # cos^2 of the dihedral of the line from the root to the tip
            dy, dz = qc[-1, 1] - qc[0, 1], qc[-1, 2] - qc[0, 2]
            self.bridge_share = dy**2 / (dy**2 + dz**2)
            self.chain = list(reversed(range(k, 2 * k))) + [2 * k] + list(range(k))
        else:
            left, right = edges[:-1], edges[1:]
            self.bridge_row = None
            self.chain = list(range(k))
        self.left, self.right, self.chord, self.weights, self.middles = left, right, chord, weights, middles
        # The vertices of the panels, each once, and D (vertices x panels): +1 at each panel's right vertex, -1 at its
        # left one. Trailing vortices are computed per vertex, and D sums them per panel.
        if wing.symmetric:  # Right side's edges from root to tip, then the left side's; the bridge joins both roots
            self.vertices = np.concatenate([edges, mirrored])
            D = onp.zeros((2 * k + 2, 2 * k + 1))
            for i in range(k):
                D[i + 1, i], D[i, i] = 1, -1
                D[k + 1 + i, k + i], D[k + 2 + i, k + i] = 1, -1
            D[0, 2 * k], D[k + 1, 2 * k] = 1, -1
        else:
            self.vertices = edges
            D = onp.zeros((k + 1, k))
            for i in range(k):
                D[i + 1, i], D[i, i] = 1, -1
        self.D = D
        # Each vertex's trailing vorticity, spread evenly between the middles of the panels on both sides of it (at an end,
        # between the last panel's middle and the vertex): the wake of a load that is linear between the panels' middles.
        # A vortex sheet has a finite mean wash over any strip, also where its end meets the strip's end.
        n_v, n_p = D.shape
        A_m, B_m, B_v = onp.zeros((n_v, n_p)), onp.zeros((n_v, n_p)), onp.zeros((n_v, n_v))
        for v in range(n_v):
            adjacent = onp.flatnonzero(D[v])
            A_m[v, adjacent[0]] = 1
            if len(adjacent) > 1:
                B_m[v, adjacent[1]] = 1
            else:
                B_v[v, v] = 1
        self.sheet_a = A_m @ middles
        self.sheet_b = B_m @ middles + B_v @ self.vertices
        self.owners = weights  # The strips take the drag of the panels with the weights of their loads
        self.n = len(self.chain)


def _differences(points: Array, vertices: Array) -> list[Array]:
    """The components of points (rows) - vertices (columns), as one matrix each, from one broadcast."""
    d = points[:, :, None] - vertices.T[None, :, :]
    return [d[:, i, :] for i in range(np.shape(points)[1])]


def _yz_width(left: Array, right: Array) -> Array:
    return ((right[:, 1] - left[:, 1]) ** 2 + (right[:, 2] - left[:, 2]) ** 2 + 1e-30) ** 0.5

def _mean_ln_distance(q: Array, a: Array, b: Array, floor2: Scalar) -> Array:
    """
    Mean over each sheet a -> b (columns) of ln of the distance from the points q (rows), in the y-z plane:
    (F(s) - F(s - L)) / L with F(u) = (u ln(u^2 + h^2) - 2 u + 2 h atan(u / h)) / 2, s and h the coordinates of q along
    and normal to the sheet, L its length. h^2 is floored at floor2, which keeps it smooth where q lies on the sheet.
    """
    ey, ez = b[:, 1] - a[:, 1], b[:, 2] - a[:, 2]
    length = (ey**2 + ez**2 + floor2) ** 0.5
    ey, ez = wide(ey / length), wide(ez / length)
    ry, rz = _differences(q[:, 1:], a[:, 1:])
    s = ry * ey + rz * ez
    h = (((rz * ey - ry * ez) ** 2) + floor2) ** 0.5

    def F(u: Array) -> Array:
        return (u * np.log(u**2 + h**2) - 2 * u + 2 * h * np.arctan(u / h)) / 2

    return (F(s) - F(s - wide(length))) / wide(length)


def _trailing_velocity(
    points: Array, vertices: Array, normals: Array, core: Scalar = 1e-8
) -> Array:
    """Velocity at the points (rows), along their normals, of semi-infinite vortices from the vertices (columns) to +x, of
    unit circulation along +x; the trailing legs of `calculate_induced_velocity_horseshoe`."""
    r = _differences(points, vertices)
    norm = (r[0] ** 2 + r[1] ** 2 + r[2] ** 2) ** 0.5
    x = norm - r[0]
    term = (norm / (norm**2 + core**2)) * (x / (x**2 + core**2)) / (4 * np.pi)
    return (r[1] * tall(normals[:, 2]) - r[2] * tall(normals[:, 1])) * term  # (x_hat cross r) . normal


def _bound_velocity(
    points: Array, left: Array, right: Array, core: Scalar, normals: Array
) -> Array:
    """Velocity at the points (rows), along their normals, of the bound legs (columns, unit circulation from left to
    right) of horseshoes."""
    a, b = _differences(points, left), _differences(points, right)
    axb = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    adb = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    na = (a[0] ** 2 + a[1] ** 2 + a[2] ** 2) ** 0.5
    nb = (b[0] ** 2 + b[1] ** 2 + b[2] ** 2) ** 0.5
    term = (na + nb) / (na * nb * (na * nb + adb) + core**2 * (na + nb) ** 2 + 1e-300)
    return sum(axb[c] * tall(normals[:, c]) for c in range(3)) * term / (4 * np.pi)


def _regularized(M: Array, N: Array) -> Array:
    """
    M plus 1e-9 times the diagonal of N (each panel's influence on itself). The equal or opposite loads of a symmetric wing
    whose halves lie on each other (a V at 90 degrees of dihedral) have no unique solution without it; it changes others
    by about 1e-9 of their size. Every solve has it, row by row, so that a wing drawn from tip to tip, solved whole, gives
    the same as drawn symmetric, and wings apart give the same in one solve as each alone.
    """
    return M + 1e-9 * N * np.eye(np.shape(N)[0])


def _smooth_step(t: Array) -> Array:
    """0 below 0, 1 above 1, and 3 t^2 - 2 t^3 between: C1, and flat at both ends."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _touching(end: Array, chord: Scalar, other: "_WingPanels", at_its_ends: bool = False) -> Scalar:
    """
    Whether a wing's end (a quarter-chord point, of a cross-section with this chord) lies on another wing's quarter-chord
    line: 1 within 1% of its chord of that line in the y-z plane and within the mean of both chords along x, 0 beyond
    twice that distance in y-z and 1.1 times that along x, and C1 between. From squared distances only, so that its
    derivatives are finite (and zero) where it is 0 or 1. The other wing's bridge is no part of its line. With
    `at_its_ends`, only the other wing's ends count (its first and last cross-sections, and their mirror images).
    """
    left, right, other_chord, not_bridge = other.left, other.right, other.chord, 1 - other.is_bridge
    if at_its_ends:
        k = (other.n - 1) // 2
        rows = [0, -1] if other.bridge_row is None else [0, k, k - 1, 2 * k - 1]  # Roots and tips
        firsts = [True, False] if other.bridge_row is None else [True, False, False, True]
        left = np.stack([(left if first else right)[r] for r, first in zip(rows, firsts)])
        right, other_chord, not_bridge = left, np.stack([other.chord[r] for r in rows]), 1.0
    d = right - left
    t = np.clip(
        ((end[1] - left[:, 1]) * d[:, 1] + (end[2] - left[:, 2]) * d[:, 2]) / (d[:, 1] ** 2 + d[:, 2] ** 2 + 1e-30), 0, 1
    )
    yz2 = (end[1] - left[:, 1] - t * d[:, 1]) ** 2 + (end[2] - left[:, 2] - t * d[:, 2]) ** 2
    dx2 = (end[0] - left[:, 0] - t * d[:, 0]) ** 2
    weight = (
        _smooth_step((4 - yz2 / (0.01 * chord) ** 2) / 3)
        * _smooth_step((1.21 - dx2 / (0.5 * (other_chord + chord)) ** 2) / 0.21)
        * not_bridge
    )
    return np.max(weight)


def _junctions(panels: list["_WingPanels"]) -> tuple[list[list[int]], list[list[Scalar]], list[Scalar]]:
    """
    Which wings touch each other (a fin on a tail, a wing drawn as several wings), from the geometry, without branches
    on its values. A wing touches another if one of its ends (the quarter-chord points of its first and last
    cross-sections; for a symmetric wing, its root on both sides, if there is a gap) lies on the other's quarter-chord line
    (`_touching`). The wakes of touching wings are one: the circulation at the end continues into the other wing instead
    of being shed.

    Returns the groups of wings that may touch, as lists of wing indices (pairs whose weight is known to be 0 are apart);
    the weight of each pair of wings, 1 on the diagonal, over chains of touching wings (so that a wing drawn in three
    pieces is one group); and, for each wing, whether its root touches another wing (a symmetric wing then has no
    bridge across its root).
    """
    n = len(panels)
    ends = []  # Of each wing: (point, chord, is_root)
    for pn in panels:
        if pn.bridge_row is not None:
            k = (pn.n - 1) // 2
            # Its root on both sides, where it meets another wing's end (a wing drawn in pieces); not its tips. A root or
            # tip that met another wing away from that wing's ends (canted fins on a wing, a fin across a wing's tip)
            # would put a point vortex on that wing's line in the Trefftz plane, where the sheets of wings apart are
            # finite, and the wing's load would spill into it.
            ends.append([(pn.left[0], pn.chord[0], True), (pn.right[k], pn.chord[k], True)])
        else:
            ends.append([(pn.left[0], pn.chord[0], False), (pn.right[-1], pn.chord[-1], False)])

    def union(values: list) -> Scalar:
        """1 - prod(1 - v): 1 if any is 1, 0 if all are 0. Plain numbers that are 0 are left out."""
        values = [v for v in values if not are_known_to_be_equal(v, 0.0)]
        if not values:
            return 0.0
        result = 1 - values[0]
        for v in values[1:]:
            result = result * (1 - v)
        return 1 - result

    # A symmetric wing's root is an end only where there is a gap between both sides (beyond 1 % of its chord, fully
    # beyond 2 %): otherwise its circulation goes on into the other side. The root's quarter chord is at y = y_le + c x_y / 4
    # (x the direction of its chord, c its chord), so this is 0 for any chord where y_le = 0 and |x_y| <= 0.04, as plain
    # numbers tell: the formula's value there, with its derivatives, also if the chord is a variable.
    def has_gap(pn: _WingPanels) -> Scalar:
        if pn.bridge_row is None:
            return 0.0
        y_le, x_y = pn.root_leading_edge_y, pn.root_chord_direction_y
        if np.is_number(y_le) and np.is_number(x_y) and y_le == 0 and abs(x_y) <= 0.04:
            return 0.0
        return _smooth_step((pn.left[0][1] ** 2 / (0.01 * pn.root_chord) ** 2 - 1) / 3)

    gaps = [has_gap(pn) for pn in panels]
    touch = [
        [
            [
                0.0
                if j == i or (is_root and are_known_to_be_equal(gaps[i], 0.0))
                else _touching(e, c, panels[j], at_its_ends=is_root) * (gaps[i] if is_root else 1.0)
                for e, c, is_root in ends[i]
            ]
            for j in range(n)
        ]
        for i in range(n)
    ]
    root_touch = [
        union([touch[i][j][m] for j in range(n) for m, (_, _, is_root) in enumerate(ends[i]) if is_root]) for i in range(n)
    ]
    weights = [[1.0 if i == j else union(touch[i][j] + touch[j][i]) for j in range(n)] for i in range(n)]
    # Over chains of touching wings: after n - 1 rounds, every chain is in
    for _ in range(n - 1):
        weights = [
            [
                1.0
                if i == j
                else union(
                    [weights[i][j]]
                    + [
                        weights[i][m] * weights[m][j]
                        for m in range(n)
                        if m not in (i, j) and not are_known_to_be_equal(weights[i][m], 0.0) and not are_known_to_be_equal(weights[m][j], 0.0)
                    ]
                )
                for j in range(n)
            ]
            for i in range(n)
        ]
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(n):
        for j in range(n):
            if not are_known_to_be_equal(weights[i][j], 0.0):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values()), weights, root_touch


class AirplaneWake:
    """
    Constant matrices of the wake model, over the strips of all wings (in `WingStrips`' order) and the panels.

    - `R` (panels x 2 strips): the load of the wake is `R @ [circulation, circulation / F]`.
    - `T` (panels x panels): the induced drag of each panel is `density / 2 * Gamma_w * (T @ Gamma_w)`; `TR = T @ R`.
    - `wash` (2 strips x strips): the velocity that the other wings induce on each strip, normal to it (along its z
      axis), is `[circulation, circulation / F] @ wash`. Only this component changes the angle of attack.

    Each kernel counts only for some pairs of wings: the lifting-line solve and the point vortices of the Trefftz plane
    within a group of touching wings, the averaged wash and the velocities between groups. The lifting-line solve is
    computed per group; every other kernel once, over all wings, and masked to its pairs: in an optimization, each
    operation costs about the same whatever the size of its matrices, so fewer and larger ones are cheaper.
    """

    def __init__(
        self,
        wings: list[Wing],
        wing_properties: list[dict],
        strips_list: list[dict],
        slices: list[slice],
        n_per_side: int = N_PER_SIDE,
    ):
        panels = [_WingPanels(w, p, s, n_per_side) for w, p, s in zip(wings, wing_properties, strips_list)]
        n_wings = len(panels)
        x_hat = np.array([1.0, 0.0, 0.0])

        ### Each wing's panels
        for pn in panels:
            is_bridge = np.arange(pn.n) == (pn.n - 1 if pn.bridge_row is not None else -1)
            pn.is_bridge = is_bridge * 1.0
            pn.width = _yz_width(pn.left, pn.right) * (1 - is_bridge)  # The bridge carries no lift of its own
            normal = np.cross(np.ones((pn.n, 1)) * x_hat, pn.right - pn.left)
            normal = normal / tall(np.sum(normal**2, axis=1) + 1e-30) ** 0.5
            pn.normal = normal * tall(1 - is_bridge) + tall(is_bridge) * np.array([0.0, 0.0, 1.0])
        self.groups, junction, root_touch = _junctions(panels)
        for pn, touches in zip(panels, root_touch):
            pn.bridge_share_alone = getattr(pn, "bridge_share", 0.0)  # Only symmetric wings have a bridge
            if pn.bridge_row is not None and not are_known_to_be_equal(touches, 0.0):
                # A root that joins another wing sheds its circulation into it: no bridge across the gap
                pn.bridge_share = pn.bridge_share * (1 - touches)
        n_panels = sum(pn.n for pn in panels)
        mean_width = sum(np.sum(pn.width) for pn in panels) / n_panels
        mean_chord = sum(np.sum(pn.width * pn.chord) for pn in panels) / sum(np.sum(pn.width) for pn in panels)
        floor2 = (1e-6 * mean_width) ** 2

        def joined(key, members):
            return np.concatenate([getattr(panels[i], key) for i in members])

        def assemble(blocks):
            """One matrix from blocks[i][j] (None for zeros) of wings i, j, with the sizes of `rows[i]`, `columns[j]`."""
            return np.concatenate([np.concatenate(row, axis=1) for row in blocks], axis=0)

        ### All panels and strips, for the kernels of sections 2 and 3: each is computed once, over all wings, and masked to
        # the pairs of wings where it counts.
        ap = SimpleNamespace(  # All panels
            **{key: joined(key, range(n_wings)) for key in ("left", "right", "chord", "middles", "width", "normal", "is_bridge", "vertices", "sheet_a", "sheet_b")},
            D=assemble([[panels[i].D if i == j else onp.zeros((panels[i].D.shape[0], panels[j].n)) for j in range(n_wings)] for i in range(n_wings)]),
            n=n_panels,
        )
        # Of each pair of wings (panels x panels, strips x panels): 1 where they touch, 0 where they are apart
        wing_of_panel = onp.concatenate([onp.full(pn.n, i) for i, pn in enumerate(panels)])
        wing_of_strip = onp.concatenate([onp.full(len(s["side"]), i) for i, s in enumerate(strips_list)])
        if all(np.is_number(w) for row in junction for w in row):
            pair = onp.array(junction, dtype=float)
        else:
            pair = np.stack([np.stack(row) for row in junction])
        to_panels = _placement(wing_of_panel, n_wings)
        same = _placement(wing_of_panel, n_wings).T @ pair @ to_panels
        same_strip = _placement(wing_of_strip, n_wings).T @ pair @ to_panels
        st = {key: np.concatenate([s[key] for s in strips_list]) for key in ("aerodynamic_center", "chord", "xg", "zg", "span", "quarter_chord_direction")}
        n_r = len(wing_of_strip)
        # The strips in the y-z plane (section 3): centered on their points, as wide as their span
        center = st["aerodynamic_center"]
        direction = st["quarter_chord_direction"] * onp.array([0.0, 1.0, 1.0])
        direction = direction / tall(np.sum(direction**2, axis=1) ** 0.5)
        q1 = center - tall(0.5 * st["span"]) * direction
        q2 = center + tall(0.5 * st["span"]) * direction
        # Mean ln distance from the sheets, of the panels' vertices (section 2) and the strips' ends (section 3)
        ln = _mean_ln_distance(np.concatenate([ap.vertices, q2, q1]), ap.sheet_a, ap.sheet_b, floor2)
        n_v = np.shape(ap.vertices)[0]

        ### 1. Load shape: Weissinger (normal wash at the 3/4-chord points) on each group of touching wings
        R: list[list[tuple[Array, Array] | None]] = [  # Blocks (panels of wing i) x (2 strips of wing j)
            [None] * n_wings for _ in range(n_wings)
        ]
        F_ratios: list[tuple[Scalar, Scalar]] = [(1.0, 1.0)] * n_wings
        for members in self.groups:
            left, right, chord = joined("left", members), joined("right", members), joined("chord", members)
            normal, width = joined("normal", members), joined("width", members)
            points = joined("middles", members) + tall(0.5 * chord) * x_hat
            # A group of symmetric wings: its loads that are equal on both sides and those that are opposite apart, from
            # the right side's collocation points only
            symmetric = all(panels[i].bridge_row is not None for i in members)
            n_p = sum(panels[i].n for i in members)
            offsets = onp.cumsum([0] + [panels[i].n for i in members])
            if symmetric:
                k_of = [(panels[i].n - 1) // 2 for i in members]
                on_right = onp.concatenate([o + onp.arange(k) for o, k in zip(offsets, k_of)])
                on_left = onp.concatenate([o + k + onp.arange(k) for o, k in zip(offsets, k_of)])
                on_bridge = onp.array([o + 2 * k for o, k in zip(offsets, k_of)])
                S_R, S_L, S_B = [_placement(rows, n_p).T for rows in (on_right, on_left, on_bridge)]
                points, receiving_normal = S_R @ points, S_R @ normal
                rows_of = onp.concatenate([onp.full(k, m) for m, k in enumerate(k_of)])
            else:
                receiving_normal = normal
                rows_of = onp.concatenate([onp.full(panels[i].n, m) for m, i in enumerate(members)])
            columns_of = onp.concatenate([onp.full(panels[i].n, m) for m, i in enumerate(members)])
            bound = _bound_velocity(points, left, right, 1e-8, receiving_normal)
            trailing = _trailing_velocity(points, joined("vertices", members), receiving_normal)
            D = assemble([[panels[i].D if i == j else onp.zeros((panels[i].D.shape[0], panels[j].n)) for j in members] for i in members])
            N = bound + trailing @ D
            # Each panel's influence on itself, for `_regularized` (not of the bridges, whose rows are replaced below)
            if not symmetric:
                self_influence = N * np.eye(n_p) * tall(1 - joined("is_bridge", members))
            # Each wing alone, for the 3D factors below (each with the bridge that it has alone)
            N_alone = N * (rows_of[:, None] == columns_of[None, :]) if len(members) > 1 else None
            # The weights of the pairs of wings in this group: 1 where they touch, 0 where they are apart
            pairs = [[junction[i][j] for j in members] for i in members]
            if all(np.is_number(w) for row in pairs for w in row):
                touching = onp.array(pairs, dtype=float)
            else:
                touching = np.stack([np.stack(row) for row in pairs])
            if not all(are_known_to_be_equal(w, 1.0) for row in pairs for w in row):
                # Wings see each other in this solve only as far as they touch
                N = N * (_placement(rows_of, len(members)).T @ touching @ _placement(columns_of, len(members)))
            n_s = sum(len(strips_list[i]["side"]) for i in members)
            E_rows, offset_p, offset_s = [], 0, 0
            for i in members:
                pn, s = panels[i], strips_list[i]
                k_i, m = pn.n, len(s["side"])
                # Rows: -g / pi for the panels, and for the bridge, its circulation as the mean of the roots
                E_rows.append(
                    np.concatenate(
                        [np.zeros((k_i, offset_s)), -pn.weights / np.pi / wide(s["chord"]), np.zeros((k_i, n_s - offset_s - m))],
                        axis=1,
                    )
                )
                if pn.bridge_row is not None and not symmetric:
                    b = offset_p + k_i - 1
                    row = np.concatenate(
                        [np.zeros(offset_p), pn.bridge_row * pn.bridge_share + np.eye(k_i)[-1], np.zeros(n_p - offset_p - k_i)]
                    )
                    selected = tall(np.eye(n_p)[b])
                    N = N * (1 - selected) + selected * wide(row)
                    if N_alone is not None:
                        row = np.concatenate(
                            [np.zeros(offset_p), pn.bridge_row * pn.bridge_share_alone + np.eye(k_i)[-1], np.zeros(n_p - offset_p - k_i)]
                        )
                        N_alone = N_alone * (1 - selected) + selected * wide(row)
                offset_p, offset_s = offset_p + k_i, offset_s + m
            E = np.concatenate(E_rows, axis=0)
            def solve(N: Array, alone: bool = False) -> Array:
                """The loads of the panels of this group per g of its strips."""
                if symmetric:
                    # Loads s + a on the right and s - a on the left; the bridge carries share * s at the root
                    if len(members) == 1:
                        k = k_of[0]
                        N_RR, N_RL, N_RB = N[:, :k], N[:, k : 2 * k], N[:, 2 * k :]
                        share = panels[members[0]].bridge_share
                        e_s, e_a = (E[:k] + E[k : 2 * k]) / 2, (E[:k] - E[k : 2 * k]) / 2
                        sym = np.linalg.solve(_regularized(N_RR + N_RL + share * N_RB @ wide(np.eye(k)[0]), N_RR), e_s)
                        anti = np.linalg.solve(_regularized(N_RR - N_RL, N_RR), e_a)
                        G = np.concatenate([sym + anti, sym - anti, share * sym[:1]], axis=0)
                    else:
                        roots = onp.cumsum([0] + k_of[:-1])  # Of each wing, among the rows
                        share = np.stack([(panels[i].bridge_share_alone if alone else panels[i].bridge_share) + 0.0 for i in members])
                        # The circulation of each bridge, from the loads s of the roots
                        of_roots = tall(share) * _placement(roots, len(on_right)).T
                        N_RR, N_RL, N_RB = N @ S_R.T, N @ S_L.T, N @ S_B.T
                        E_R, E_L = S_R @ E, S_L @ E
                        sym = np.linalg.solve(_regularized(N_RR + N_RL + N_RB @ of_roots, N_RR), (E_R + E_L) / 2)
                        anti = np.linalg.solve(_regularized(N_RR - N_RL, N_RR), (E_R - E_L) / 2)
                        G = S_R.T @ (sym + anti) + S_L.T @ (sym - anti) + S_B.T @ (of_roots @ sym)
                else:
                    G = np.linalg.solve(_regularized(N, self_influence), E)  # Panels x strips of this group
                return G

            G = solve(N)
            if len(members) > 1:  # The same wings, each alone: for the 3D factor of their strips below
                G_alone = solve(N_alone, alone=True)
            # The loads for a uniform freestream angle, upward and sideways (as in sideslip): strip-theory loads of
            # chord x the normal's z and y. Their totals (lift and side force) are AeroBuildup's own, the rest of the
            # shape is the lifting line's response.
            # The strips' normals as the panels': normal to the quarter-chord line in the y-z plane, oriented as each
            # strip's z axis. (The z axis itself also tilts with twist: on a twisted swept wing it has a y part that
            # the panels lack, and the side-force mode would then ask a planar wake for a side force.)
            zg = np.concatenate([strips_list[i]["zg"] for i in members])
            t = np.concatenate([strips_list[i]["quarter_chord_direction"] for i in members])
            t_y, t_z = t[:, 1], t[:, 2]
            along = (zg[:, 1] * t_y + zg[:, 2] * t_z) / (t_y**2 + t_z**2 + 1e-30)
            n_y, n_z = zg[:, 1] - along * t_y, zg[:, 2] - along * t_z
            n_norm = (n_y**2 + n_z**2 + 1e-30) ** 0.5
            n_y, n_z = n_y / n_norm, n_z / n_norm
            c = np.concatenate([strips_list[i]["chord"] for i in members])
            span = np.concatenate([strips_list[i]["span"] for i in members])
            if len(members) > 1:
                # AeroBuildup's 3D factor F of each strip is that of its own wing alone. Where wings touch (a wing drawn
                # in pieces, a fin on a tail), each gets the lifting line's ratio of its load in the group to its load
                # alone, for a uniform freestream angle along its own mean normal: for the loads equal on both sides,
                # its lift that way, and for the opposite ones (of a symmetric wing), its rolling moment. 1 for wings
                # apart, whose loads in the group are those alone.
                # The direction of each strip and panel on the left side of a symmetric wing is the mirror image of the
                # mean normal of its right side; the loads equal on both sides are mirror images.
                strip_side = onp.concatenate([strips_list[j]["side"] if wings[j].symmetric else onp.ones(len(strips_list[j]["side"])) for j in members])
                strip_opposite = onp.concatenate([strips_list[j]["side"] * wings[j].symmetric for j in members])
                panel_side = onp.concatenate(
                    [onp.concatenate([onp.ones(panels[j].n // 2), -onp.ones(panels[j].n // 2), onp.ones(1)]) if wings[j].symmetric else onp.ones(panels[j].n) for j in members]
                )
                distance = (joined("middles", members)[:, 1] ** 2 + 1e-30) ** 0.5  # From the plane of symmetry
                for a, i in enumerate(members):
                    on_wing = onp.concatenate([onp.full(len(strips_list[j]["side"]), j == i) for j in members]) * (strip_side > 0)
                    mean_y, mean_z = np.sum(on_wing * span * n_y), np.sum(on_wing * span * n_z)
                    size = (mean_y**2 + mean_z**2 + 1e-30) ** 0.5
                    mean_y, mean_z = mean_y / size, mean_z / size
                    v = c * (n_y * strip_side * mean_y + n_z * mean_z)  # Strip-theory loads of that angle
                    P_a = (columns_of == a) * width * (normal[:, 1] * panel_side * mean_y + normal[:, 2] * mean_z)
                    ratio = np.sum(P_a * (G @ v)) / np.sum(P_a * (G_alone @ v))
                    ratio_opposite = ratio
                    if panels[i].bridge_row is not None:  # Measured by the moment about the plane of symmetry
                        P_a = P_a * panel_side * distance
                        v = v * strip_opposite
                        ratio_opposite = np.sum(P_a * (G @ v)) / np.sum(P_a * (G_alone @ v))
                    F_ratios[i] = (ratio, ratio_opposite)
            # The modes and totals are those of each wing and the wings that it touches: so a group of touching wings
            # has those of the group (its m equal modes add up to the group's, whatever the regularization below), and
            # a group whose wings are apart (weight 0) gives the same as each wing alone.
            m = len(members)
            of_strip = _placement(onp.concatenate([onp.full(len(strips_list[i]["side"]), a) for a, i in enumerate(members)]), m).T
            of_panel = _placement(columns_of, m).T
            if m > 1:
                of_strip, of_panel = of_strip @ touching, of_panel @ touching
            U = G @ np.concatenate([of_strip * tall(c * n_z), of_strip * tall(c * n_y)], axis=1)
            P = np.concatenate([(of_panel * tall(width * normal[:, 2])).T, (of_panel * tall(width * normal[:, 1])).T], axis=0)
            Q = np.concatenate([(of_strip * tall(span * n_z)).T, (of_strip * tall(span * n_y)).T], axis=0)
            PU = P @ U
            # A wing in one plane has no sideways load: a tiny multiple of the identity keeps this invertible then, and
            # changes nothing else
            if m == 1:
                PU = PU + 1e-9 * (PU[0, 0] + PU[1, 1]) * np.eye(2)
                det = PU[0, 0] * PU[1, 1] - PU[0, 1] * PU[1, 0]
                inverse = np.stack([np.stack([PU[1, 1], -PU[0, 1]]), np.stack([-PU[1, 0], PU[0, 0]])]) / det
                A = U @ inverse
            else:
                diagonal = np.sum(PU * np.eye(2 * m), axis=1)
                trace = diagonal[:m] + diagonal[m:]
                PU = PU + np.eye(2 * m) * tall(1e-9 * np.concatenate([trace, trace]))
                A = np.linalg.solve(PU.T, U.T).T
            R_a, R_b = A @ Q, G - A @ (P @ G)
            offset_p = 0
            for i in members:
                k = panels[i].n
                offset_s = 0
                for j in members:
                    m = len(strips_list[j]["side"])
                    R[i][j] = (R_a[offset_p : offset_p + k, offset_s : offset_s + m], R_b[offset_p : offset_p + k, offset_s : offset_s + m])
                    offset_s += m
                offset_p += k
        n_s = [len(s["side"]) for s in strips_list]
        # Of each strip: the factors of its 3D factor for the loads equal and opposite on both sides (see above)
        self.F_ratio_equal, self.F_ratio_opposite = [
            np.concatenate([ratios[which] * np.ones(m) for ratios, m in zip(F_ratios, n_s)]) for which in (0, 1)
        ]

        def block(i: int, j: int, part: int) -> Array:
            pair = R[i][j]
            return pair[part] if pair is not None else np.zeros((panels[i].n, n_s[j]))

        self.R = np.concatenate(
            [
                assemble([[block(i, j, part) for j in range(n_wings)] for i in range(n_wings)])
                for part in (0, 1)
            ],
            axis=1,
        )
        self.owners = assemble(
            [[panels[i].owners if i == j else np.zeros((panels[i].n, n_s[j])) for j in range(n_wings)] for i in range(n_wings)]
        )

        ### 2. Trefftz plane. Within a group: point vortices at the panel edges (+Gamma along +x at the right vertex,
        # -Gamma at the left one), normal wash at the collocation points (Multhopp); D = -density / 2 sum(Gamma width w).
        # Between groups, whose vortices can pass close to the other's collocation points (a canard's tips in the plane
        # of the wing): the wash averaged over each panel's width, which is finite there and needs no core.
        between = -(ap.D.T @ ln[:n_v] @ ap.D) / (2 * np.pi) * tall(1 - ap.is_bridge)
        dy, dz = _differences(ap.middles[:, 1:], ap.vertices[:, 1:])
        r2 = dy**2 + dz**2 + (1e-6 * mean_width) ** 2
        # x_hat cross (dy, dz), of unit vortices along +x at the vertices, normal to the receiving panel
        wash = (tall(ap.normal[:, 2]) * dy - tall(ap.normal[:, 1]) * dz) / (2 * np.pi * r2)
        within = -tall(ap.width) * (wash @ ap.D)
        self.T = same * within + (1 - same) * between
        self.TR = self.T @ self.R  # The wash at the panels per load

        ### 3. Velocities on the strips of other groups. Bound legs: spread along the chord as on a flat plate, and the
        # normal wash taken with thin-airfoil weights (Pistolesi's rule for a linear wash; it holds where wings are close).
        # Trailing legs: the 2D wash averaged over the strip's width (as in the Trefftz plane), times the fraction
        # (1 + cos theta) / 2 of a semi-infinite vortex that a point at the strip's 3/4 chord sees.
        n_c = N_CHORD
        theta = (onp.arange(n_c) + 0.5) * onp.pi / n_c
        xi = (1 - onp.cos(theta)) / 2  # Along the chord, from the leading edge
        bound_share = (1 + onp.cos(theta)) / onp.sum(1 + onp.cos(theta))  # Of the bound vorticity
        wash_weight = (1 - onp.cos(theta)) / onp.sum(1 - onp.cos(theta))  # Of the normal wash
        leading_edge = st["aerodynamic_center"] - tall(0.25 * st["chord"]) * st["xg"]
        q = np.repeat(leading_edge, n_c, axis=0) + np.repeat(tall(st["chord"]) * st["xg"], n_c, axis=0) * tall(onp.tile(xi, n_r))
        shift = tall(np.repeat(ap.chord, n_c) * onp.tile(xi - 0.25, ap.n)) * x_hat
        bound = _bound_velocity(
            q, np.repeat(ap.left, n_c, axis=0) + shift, np.repeat(ap.right, n_c, axis=0) + shift, 0.02 * mean_chord, np.repeat(st["zg"], n_c, axis=0)
        )
        receive = onp.kron(onp.eye(n_r), wash_weight[None, :])  # strips x points
        induce = onp.kron(onp.eye(ap.n), bound_share[:, None])  # bound vortices x panels
        length = st["span"]
        # The normal of the strip's trace in the y-z plane, x_hat cross (q2 - q1), along the strip's z axis
        cosine = (st["zg"][:, 2] * (q2[:, 1] - q1[:, 1]) - st["zg"][:, 1] * (q2[:, 2] - q1[:, 2])) / length
        x_r = center[:, 0] + 0.5 * st["chord"] * st["xg"][:, 0]
        dx, dy, dz = _differences(np.concatenate([tall(x_r), center[:, 1:]], axis=1), ap.vertices)
        fraction = (1 + dx / (dx**2 + (dy**2 + dz**2) + tall(length**2) / 12) ** 0.5) / 2
        trailing = ((ln[n_v : n_v + n_r] - ln[n_v + n_r :]) * fraction) @ ap.D
        wash = receive @ bound @ induce + trailing * tall(cosine / (2 * np.pi * length))
        wash = wash * (1 - same_strip)
        self.wash = self.R.T @ wash.T  # 2 strips x strips

