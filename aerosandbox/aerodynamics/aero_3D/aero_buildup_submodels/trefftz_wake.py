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
import functools
import itertools
import math
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Literal

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_wake import (
    interpolation_matrix,
)
from aerosandbox.common import _are_known_to_be_equal
from aerosandbox.geometry._common import nonzero, square_root
from aerosandbox.geometry import Wing
from aerosandbox.numpy._dispatch import _precision, hold, is_at_reference
from aerosandbox.numpy.typing import Array, ArrayLike, Scalar

N_PER_SIDE = 8  # Panels per side of a wing (per section, for a wing that folds)
N_CHORD = 3  # Points along the chord, for the velocities on other wings


def tall(array: Array) -> Array:
    return array[:, None]


def wide(array: Array) -> Array:
    return array[None, :]


def _flat_step(t: ArrayLike) -> Array:
    """
    0 up to 0, 1 from 1 on, and e^(-1/t) / (e^(-1/t) + e^(-1/(1 - t))) between: C-infinity, since all its derivatives
    are 0 at both ends; and 1 - step(1 - t) = step(t). The inner `where`s keep the branch that is not taken finite, with
    its derivatives. Within 1e-3 of the ends, e^(-1/t) < e^(-1000) is 0 in floating point, so the step is exactly 0 (or
    1) there, and 1/t^2 in its derivative cannot overflow.
    """
    inside = (t > 1e-3) * (t < 1 - 1e-3)
    safe = np.where(inside, t, 0.5)
    a, b = np.exp(-1 / safe), np.exp(-1 / (1 - safe))
    return np.where(inside, a / (a + b), np.where(t > 0.5, 1.0, 0.0))


def _hinge(x: ArrayLike, width: ArrayLike) -> Array:
    """
    max(x, 0), rounded within +-width as x * step((x + width) / (2 width)) (`_flat_step`): C-infinity, exactly 0 at
    x = 0 and up to -width, exactly x from width on, and hinge(x) - hinge(-x) = x.

    The width must be > 0: at 0, the value is right, but automatic differentiation gives 0/0 (NaN in PyTorch and JAX).
    Callers skip by structure what has no width, such as a section without span (`wing_strips._get_widths`).
    """
    return x * _flat_step((x + width) / (2 * width))


def _soft_abs(x: ArrayLike, width: ArrayLike) -> Array:
    """|x| times step(|x| / width) (`_flat_step`): C-infinity, exactly 0 at 0 (with all its derivatives), and exactly
    |x| from width on. The width must be > 0, as in `_hinge`."""
    if np.is_number(x) and np.all(np.asarray(x) == 0):
        return 0 * width  # Exactly 0 for any width, with its derivatives (a root on the plane of symmetry)
    magnitude = np.abs(x)
    return magnitude * _flat_step(magnitude / width)


def _of_unit(f: Callable[[Array], Array]) -> Callable[[Array], Array]:
    """
    p -> f(clip(p, 0, 1)) for an inverse spacing f, whose slope is infinite at 0 and 1 (an arcsine or arccosine): the
    same values, with the derivative 0 where p is clipped. (Through `np.clip`, it was 0 times f's infinite slope at the
    end, NaN: PyTorch's and JAX's derivatives of two fins side by side in their junction's band, whose T lies at an end.)
    """

    def of_unit(p: Array) -> Array:
        inside = (p > 0) * (p < 1)
        return np.where(inside, f(np.where(inside, p, 0.5)), f(np.where(p >= 1, 1.0, 0.0)))

    return of_unit


def _node_widths(nodes: Array) -> Array:
    """
    For `_hat_weights`: the half-width of the rounding at each node, a quarter of the harmonic mean of the intervals on
    both sides of it (at an end, of the one interval). This is at most half of either interval, so the roundings at two
    nodes never meet, every node keeps its value, and the middle half of equal intervals stays linear; and it is smooth in
    the nodes.
    """
    inverse = 1 / (nodes[1:] - nodes[:-1])
    inverse = np.concatenate([inverse[:1], inverse, inverse[-1:]])
    return 0.5 / (inverse[:-1] + inverse[1:])


def _planform_widths(nodes: Array, edges: Array, middles: Array) -> Array:
    """
    For `_hat_weights` of a wing's geometry (its quarter-chord line and chord): the half-width of the rounding at each
    cross-section between the ends, from the planform alone, so that a cross-section on a straight part of the wing,
    which adds no kink, changes nothing (layout30 section 4: with `_node_widths`, it narrowed the rounding at the real
    kink beside it). It is `_node_widths`' quarter of the harmonic mean of the two intervals beside the node, with each
    interval replaced by the wake's local panel width there (of the panels' `edges`, interpolated between their
    `middles`), shortened (harmonically) by the distance to the wing's end on its side: so the rounding stays within
    half of that distance, and a short section at an end, however steep, has a bounded rounding beside it. The nodes
    run from 0 to 1.
    """
    inner = nodes[1:-1]
    local = _hat_weights(inner, middles, clamp=True) @ (edges[1:] - edges[:-1])
    return 0.5 / (2 / local + 1 / (inner - nodes[0]) + 1 / (nodes[-1] - inner))


def _hat_weights(x: Array, nodes: Array, clamp: bool = False, widths: Array | None = None) -> Array:
    """
    Matrix W with which W @ values interpolates through (nodes, values): linearly, with the kink at each node rounded
    within `_node_widths` by `_hinge` (or within `widths`, given for the nodes between the first and the last, without
    `clamp`), so that W is C-infinity in x and in the nodes (Peter, 2026-12-27: no kinks), and
    exact at the nodes and outside
    the roundings (the middle half of equal intervals). Inside a rounding a weight can be slightly below 0 (`_hinge`
    dips to -0.064 w at -0.27 w); sums and first moments stay exact. Beyond the first and last node, it extends the first and
    last interval linearly, or with `clamp`, keeps the value at the nearest node (rounded at the end nodes as well). The
    nodes are in ascending order, at least two, and apart. Its rows add up to 1, and without `clamp`, W @ nodes = x: so
    it also keeps the sum and the first moment of what it spreads with W.T.

    It is the sum of hinges: v_0 + s_0 (x - x_0) + sum_j (s_j - s_(j-1)) hinge(x - x_j), with s_j the slope of
    interval j, which is linear interpolation when the hinges are max(x - x_j, 0).
    """
    m = np.length(nodes)
    eye = np.eye(m)
    steps = (eye[1:] - eye[:-1]) / tall(nodes[1:] - nodes[:-1])  # The slope of each interval, of the values
    if clamp:
        changes = np.concatenate([steps, np.zeros((1, m))]) - np.concatenate([np.zeros((1, m)), steps])
        return wide(eye[0]) + _hinge(tall(x) - wide(nodes), wide(_node_widths(nodes))) @ changes
    W = wide(eye[0]) + (tall(x) - nodes[0]) @ steps[:1]
    if m > 2:
        widths = _node_widths(nodes)[1:-1] if widths is None else widths
        W = W + _hinge(tall(x) - wide(nodes[1:-1]), wide(widths)) @ (steps[1:] - steps[:-1])
    return W


def _section_shares(start: Array, end: Array, outer: Array, edges: Array, at: Array) -> tuple[Array, Array]:
    """
    Of strips that stand at the two Gauss points of their sections [start, end] (`outer` 1 or -1), and panels between
    the edges (0 to 1): the two maps between them that see each section's load as the line through its two strips,
    f = sum of f_s phi_s, phi_s = 1/2 + outer sqrt(3) (y - middle) / (end - start), and so do not depend on how a wing
    is split into sections where that load is straight (a collinear cross-section changes nothing).
    - shares (strips x panels): the integral of phi_s over the panel. So each section keeps the total and the first
      moment of the panels' loads over it, for any number of sections and panels.
    - forward (panels x strips): the mean of f over the panel, moved to the point `at` inside it by its slope from its
      first moment about the panel's middle (12 moment / width^3): exact for a load linear over the panel.
    Integrals over the part of a section beyond each edge e, of 1, (y - e) and (y - e)^2, from R(x) = max(x, 0),
    max(x, 0)^2 / 2 and max(x, 0)^3 / 3 at the section's ends, with R rounded at the edges between the ends of the wing
    as `_hat_weights` rounds its nodes (`_hinge`): C-infinity, exact where an end of a section is on an edge or in the
    middle half of a panel, and the shares of each section and of each panel still add up exactly. (No section's end
    lies beyond the ends of the wing, 0 and 1.)
    """
    middle, slope = tall((start + end) / 2), tall(outer * 3**0.5 / (end - start))
    inner, widths = wide(edges[1:-1]), wide(_node_widths(edges)[1:-1])
    I0 = I1 = I2 = 0
    for x, sign in ((tall(end), 1), (tall(start), -1)):
        hinge, d, zero = _hinge(x - inner, widths), x - edges[0], 0 * x
        I0 = I0 + sign * np.concatenate([d, hinge, zero], axis=1)
        I1 = I1 + sign * np.concatenate([d**2 / 2, (x - inner) * hinge / 2, zero], axis=1)
        I2 = I2 + sign * np.concatenate([d**3 / 3, (x - inner) ** 2 * hinge / 3, zero], axis=1)
    e = wide(edges)
    beyond = 0.5 * I0 + slope * (I1 + (e - middle) * I0)
    shares = beyond[:, :-1] - beyond[:, 1:]
    # Of (y - m) phi, about each panel's middle m, beyond its left and its right edge
    m, width = wide((edges[:-1] + edges[1:]) / 2), wide(edges[1:] - edges[:-1])

    def moment_beyond(e, I0, I1, I2):
        return 0.5 * (I1 + (e - m) * I0) + slope * (I2 + (2 * e - m - middle) * I1 + (e - m) * (e - middle) * I0)

    moments = moment_beyond(e[:, :-1], I0[:, :-1], I1[:, :-1], I2[:, :-1]) - moment_beyond(
        e[:, 1:], I0[:, 1:], I1[:, 1:], I2[:, 1:]
    )
    forward = (shares / width + (wide(at) - m) * 12 * moments / width**3).T
    return shares, forward


def _stack(values: list, like: Array) -> Array:
    """A vector of these values, of the library of `like` (numbers stay a NumPy array)."""
    if all(np.is_number(v) for v in values):
        return onp.array([float(v) for v in values])
    return np.concatenate([np.reshape(v + 0 * like, (1,)) for v in values])


def _stretched(u: onp.ndarray, moves: dict, fixed: list) -> Array:
    """
    The angles u (uniform, n + 1 of them) with the vertices `moves` (index -> angle) moved there, and the others between
    each two of these and of the vertices `fixed` (the ends) stretched linearly in their index between them: so the
    panels on both sides of a moved vertex change their widths by a factor 1 + O(1 / n), never one panel by up to half
    its width. (With one moved vertex alone, the panels next to it were up to 1.5 and 0.5 times their width, on the
    side that the vertex came from, and the induced drag and lift had an error of the first order in the panels'
    width, of opposite sign in the two layouts of a T: the blend of the layouts then gave a bump in the slope at
    every vertex the T crossed, of the same size at any n.)
    """
    like = next(iter(moves.values()))
    anchors = sorted(set(fixed) | set(moves))
    value = lambda a: moves[a] if a in moves else u[a]
    out = []
    for a, b in zip(anchors[:-1], anchors[1:]):
        out += [value(a) + (j - a) / (b - a) * (value(b) - value(a)) for j in range(a, b)]
    return _stack(out + [value(anchors[-1])], like=like)


def _is_zero_here(weight: ArrayLike, *, layout: bool = False) -> bool:
    """
    Whether a weight of structure (wings that join or fold, a trailing vortex near another wing's or side's panel) is 0
    at the values: known to be 0, or, of an optimization, 0 at the initial guess, as whether there is a T
    (`_tee_layouts`). Its terms are then left out: they are 0 with all their derivatives wherever the weight is, since
    every such weight is flat where it is 0 (`_smooth_step`). An optimization whose initial guess has none builds none,
    also where the optimizer then takes the weight above 0 (the model without them, smooth); the same airplane with
    numbers has them. The choice is held (`np._dispatch.hold()`): made at the initial guess as it is when the model is
    built, and the `Opti` warns before a solve if the initial guess or a parameter changed since, so that the choice
    would differ (build the problem again then), and after a solve if it differs at the solution: only where the weight
    was 0 and is not, since terms built and multiplied by a weight that is 0 at the solution are exact there. With
    `layout`, the choice sets a layout instead (which wings are solved together, a wing's spacing, a state of its own),
    which differs either way, so that a weight that is 0 only at the solution warns, too. In a batch of `vmap()`, it is 0
    if it is in all cases: with the terms of a wing of all that no case has, the gradients were NaN.
    Without values, only what is known (a bare symbol of CasADi), or what `np.hold_at()` decides at its reference; under
    `jax.jit()` without one, `hold()` raises an error (`AeroBuildup.run()`'s `np._dispatch.decides_by_values()`).
    """
    if _are_known_to_be_equal(weight, 0.0):
        return True
    library = np.library_of(weight)
    if library is None:  # Numbers: what `hold()` decides from them
        return bool(onp.all(onp.asarray(weight, dtype=float) == 0.0))
    if library == "unsolved" and not _has_values(weight):
        return False

    def decide(w: ArrayLike) -> bool:
        return np.library_of(w) is None and bool(onp.all(onp.asarray(w, dtype=float) == 0.0))

    return hold(
        decide,
        weight,
        same=None if layout else lambda held, new, w: not held or new,
        message="whether a weight of structure in AeroBuildup's wake (wings that join or fold, a trailing vortex near "
        "another wing's or side's panel) is 0" + (", for its layout" if layout else ""),
    )


def _between(weights: Array, varies: onp.ndarray) -> onp.ndarray:
    """
    Which of the weights (of the narrow panels' own equations, `_Wake`) may lie strictly between 0 and 1: of arrays that no
    solve or call moves (numbers, tensors), those that do; where one may (the unknowns of an `Opti`, a call of
    `jax.jit(np.hold_at(f, *reference))`), also all that `varies` marks (those that depend on the unknowns), wherever they
    lie at the initial guess or the reference, held as `_is_zero_here`'s choices are; all that `varies` marks, where
    nothing tells (a bare symbol of CasADi). (Held as "between at the initial guess", a panel outside the band there kept
    the blended row, which passed through a singular system as the solve moved it into the band: CD 2.5e9 at a height of
    1.8e-3 chords of the C-wing's top part, from an initial guess of 0.1, int42.)
    """
    w = weights * (1 - weights)
    moves = np.library_of(w) == "unsolved" or is_at_reference()

    def decide(v: ArrayLike) -> tuple[bool, ...]:
        if np.library_of(v) is not None:
            return tuple(bool(x) for x in varies)
        return tuple(bool(x) for x in (onp.asarray(v, dtype=float).reshape(-1) != 0.0) | (varies & moves))

    if np.library_of(w) is None:
        return onp.array(decide(w))
    if np.library_of(w) == "unsolved" and not _has_values(w):
        return onp.array(decide(w))
    return onp.array(hold(decide, w, message="which narrow panels of AeroBuildup's wake may lie between their own equation and its interpolation"))


def _has_values(weight: ArrayLike) -> bool:
    """
    Whether a weight of structure has values here: numbers, tensors, the unknowns of an `Opti` (at their initial guess);
    not arrays that JAX or PyTorch trace, nor CasADi's bare symbols, whose value is NaN, which a step may turn into a
    number.
    """
    if np.library_of(weight) == "unsolved":
        from aerosandbox.numpy import _unsolved

        return all(onp.all(onp.isfinite(onp.asarray(x.node.value, dtype=float))) for x in _unsolved.get_inputs([weight]))
    return not np.is_symbolic(weight)


def _states(choices: Sequence[Sequence[tuple[Scalar, object]]]) -> list[tuple[Scalar, list]]:
    """
    The states of structure of several choices made apart, which a model blends: each choice is a list of its options
    (weight, option), whose weights add up to 1 and are flat where they are 0 or 1 (`_smooth_step`). A state takes one
    option of each choice, by the product of their weights; options whose weight is 0 here (`_is_zero_here`, held) are
    left out, and a choice left with one option takes it by the weight 1. The model solves each state with its weights of
    structure exactly 0 or 1 and blends the solutions by the states' weights, never with a partial weight in its
    equations, where one end may be singular (the halves' bridge, the group's totals): so it is each state's own model in
    value and slope where every weight is 0 or 1, and C-infinity between.
    """
    states: list[tuple[Scalar, list]] = [(1.0, [])]
    for options in choices:
        options = [(w, option) for w, option in options if not _is_zero_here(w)]
        if len(options) == 1:
            options = [(1.0, options[0][1])]
        states = [(c * w, [*state, option]) for c, state in states for w, option in options]
    return states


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
    own_equation: Array | float  # Of each panel: the weight of its own equation against its neighbours' interpolation

    def __init__(
        self, wing: Wing, p: dict, strips: dict, n_per_side: int, split: bool, half: tuple | None = None, chained: Scalar = 0.0,
        snaps: list | None = None, tee: list | None = None,
    ):
        qc, chords, positions = _snapped(p["quarter_chords"], snaps), p["chords"], p["positions"]
        # Whether a wing with `symmetric=False` runs from one side to the other: True, False, or unknown (it depends on
        # variables). If it may, the wake has the finer panels of two halves.
        two_halves = p["has_two_halves"]
        # The root's signed gap (`wing_strips._root_gap`) and chord (`_junctions`)
        self.root_gap = p["root_gap"]
        self.root_chord = chords[0]
        may_have_two_halves = two_halves is not False
        n_strips = len(strips["side"])
        # Cosine spacing over the span, with the collocation points at the middles in the angle u (Multhopp, Lan): with
        # these, a discrete wake gives the downwash of an elliptic load exactly. u runs from 0 to 1 over the wing, and
        # the fraction of its length is spacing(u).
        if wing.symmetric:
            spacing = lambda u: np.sin(np.pi / 2 * u)  # Root to tip
            if not _are_known_to_be_equal(chained, 0.0):
                # A symmetric wing whose root lies on another's tip (a chain, `WingStrips._pair_halves`): by its weight w,
                # spaced as a section of the wing of both after a fold, at both of its ends
                spacing = lambda u: np.sin(np.pi / 2 * u) + chained * ((1 - np.cos(np.pi * u)) / 2 - np.sin(np.pi / 2 * u))
            n = n_per_side
        else:
            spacing = lambda u: (1 - np.cos(np.pi * u)) / 2
            n = 2 * n_per_side if may_have_two_halves else n_per_side
            if half is not None:
                # The half of a wing drawn as two (`WingStrips._pair_halves`), by the weights (w_first, w_last) of its
                # first or last cross-section being the root: the spacing of a symmetric wing's side, from that root
                w_first, w_last, _ = half
                spacing = lambda u: (
                    w_first * np.sin(np.pi / 2 * u)
                    + w_last * (1 - np.cos(np.pi / 2 * u))
                    + (1 - w_first - w_last) * (1 - np.cos(np.pi * u)) / 2
                )
        sections = [int(i) for i in p["sections"]]  # Those with a span
        n_xsecs = len(positions)
        # Interpolation weights, and the strips' shares of the panels' loads, depend only on where things are as fractions
        # of the wing's length. Those of its ends are 0 and 1 (numbers, also where the length depends on variables), so
        # a wing of one section has constant weights.
        length = positions[-1] - positions[0]
        positions = _stack(
            [0.0] + [(positions[i] - positions[0]) / length for i in range(1, n_xsecs - 1)] + [1.0], like=length
        )
        strip_xsecs, gauss = onp.asarray(strips["xsec"]), onp.asarray(strips["gauss_fraction"])
        strip_start, strip_end = positions[strip_xsecs], positions[strip_xsecs + 1]
        strip_positions = strip_start + gauss * (strip_end - strip_start)
        self.n_splits = n_xsecs - 2 if split else 0  # The cross-sections between the ends that are vertices
        self.angle_of = None
        sides = [1, -1] if wing.symmetric else [1]
        if not self.n_splits:  # Today's panels: cosine spacing over the whole wing, independent of its sections
            u = u_0 = onp.linspace(0, 1, n + 1)
            middle_u_0 = (u_0[1:] + u_0[:-1]) / 2
            if tee:  # Vertices at a T, at these angles u (`_tee_layouts`; formulas of the geometry, which may be variables)
                moves = {v: x for v, x in tee if not isinstance(v, tuple)}
                # Extra vertices ("extra", v, side, rank): the rank-th more next to vertex v, after it (side 1) or before
                # it (-1), for the other T's of a cluster close together. The indices then count them, and the angles
                # start where v is.
                extra = sorted(
                    [(key[1:], x) for key, x in tee if isinstance(key, tuple)], key=lambda entry: entry[0]
                )
                index = lambda i: i + sum(1 for (v, side, _), _ in extra if v < i or (v == i and side < 0))
                halves_middle = [index(n // 2)] if (not wing.symmetric and may_have_two_halves) else []
                if extra:
                    u = u_0 = onp.sort(onp.concatenate([u_0, [u_0[v] for (v, _, _), _ in extra]]))
                    middle_u_0 = (u_0[1:] + u_0[:-1]) / 2
                    moves = {index(v): x for v, x in moves.items()} | {index(v) + side * rank: x for (v, side, rank), x in extra}
                    n = n + len(extra)
                u = _stretched(u, moves, [0, n] + halves_middle)
            middle_u = (u[1:] + u[:-1]) / 2
            fractions, middle_fractions = spacing(u), spacing(middle_u)
            k = n
            all_spans = len(sections) == n_xsecs - 1
            # A wing that may have two halves, with a cross-section in its middle (`_split_middle_section`): each half is
            # spaced from its tip to that cross-section, its root, as a symmetric wing's side (for equal halves, the
            # same spacing as over the whole wing), so that the root is always the vertex in the middle, which no panel
            # crosses; and each half's points lie on its own part of the quarter-chord line, whose root is an end there
            mid = (n_xsecs - 1) // 2 if (not wing.symmetric and may_have_two_halves and half is None and n_xsecs % 2 == 1 and all_spans) else None
            if mid is not None:
                m = positions[mid]
                for name, v, v_0 in (("edges", u, u_0), ("middles", middle_u, middle_u_0)):
                    left = (v_0 <= 0.5) * 1.0  # (A moved vertex stays on its side: `_tee_layouts`)
                    f = left * m * (1 - np.cos(onp.pi * v)) + (1 - left) * (m - (1 - m) * np.cos(onp.pi * v))
                    fractions, middle_fractions = (f, middle_fractions) if name == "edges" else (fractions, f)
            edge_positions = positions[0] + (positions[-1] - positions[0]) * fractions
            middle_positions = positions[0] + (positions[-1] - positions[0]) * middle_fractions
            # On the quarter-chord line, through its corners rounded as `_hat_weights` has them (C-infinity in where the
            # cross-sections are), within widths of the planform (`_planform_widths`), so that collinear cross-sections
            # change nothing. A step in the chord (a section without a span) is a step of the line as well.
            rounded = lambda x, nodes: _hat_weights(
                x, nodes,
                widths=_planform_widths(nodes, edge_positions, middle_positions) if np.length(nodes) > 2 else None,
            )
            if mid is not None:
                parts = [onp.arange(mid + 1), onp.arange(mid, n_xsecs)]
                on_line = lambda x, v: np.concatenate(
                    [
                        rounded(x[rows], positions[nodes]) @ _placement(nodes, n_xsecs).T
                        for rows, nodes in zip((onp.flatnonzero(v <= 0.5), onp.flatnonzero(v > 0.5)), parts)
                    ],
                    axis=0,
                )
                at_edges, at_middles = on_line(edge_positions, u_0), on_line(middle_positions, middle_u_0)
            else:
                at = np.concatenate([edge_positions, middle_positions])
                at_edges_and_middles = rounded(at, positions) if all_spans else interpolation_matrix(at, positions)
                at_edges, at_middles = at_edges_and_middles[: k + 1], at_edges_and_middles[k + 1 :]
            edges = at_edges @ qc
            middles, chord = at_middles @ qc, at_middles @ chords
            # For a vertex at a T (`AirplaneWake`): the panels per side, the positions of the vertices, and the angle u of
            # a position (for the spacings of a symmetric wing and of one on one side only)
            self.per_side = n
            self.edge_positions = edge_positions
            if wing.symmetric and _are_known_to_be_equal(chained, 0.0):
                self.angle_of = _of_unit(lambda p: 2 / onp.pi * np.arcsin(p))
            elif not wing.symmetric and half is None and (two_halves is True or two_halves is False):
                self.angle_of = _of_unit(lambda p: np.arccos(1 - 2 * p) / onp.pi)
            elif half is not None and not wing.symmetric and all(_is_zero_here(w, layout=True) or _is_zero_here(1 - w, layout=True) for w in half[:2]):
                # A half of a wing drawn as two, whose root is its first or its last end (each pair's state, held): the
                # spacing of a symmetric wing's side from that root, so that a T on it has its vertex as on that side
                root_first, root_last = (not _is_zero_here(w, layout=True) for w in half[:2])
                if root_first != root_last:
                    self.angle_of = _of_unit((lambda p: 2 / onp.pi * np.arcsin(p)) if root_first else (lambda p: 2 / onp.pi * np.arccos(1 - p)))
                elif not root_first:
                    self.angle_of = _of_unit(lambda p: np.arccos(1 - 2 * p) / onp.pi)
            self.two_halves = two_halves is True and not wing.symmetric  # Drawn from tip to tip: mirrored vertices
        else:
            # Panels of a wing that folds: n_per_side in each section, cosine spaced at both of its ends (with the
            # collocation points at the middles of the angle), so that every cross-section is a vertex and no panel cuts
            # across a fold. A section without a span (a step in the chord) is one panel of zero width, along the step.
            # Each panel takes the loads of its own section's strips (two per section and side): the strip-theory load
            # of a section is linear in its strips' position, and it may jump at a fold.
            # The root of a symmetric wing, and the middle cross-section of one that may have two halves, are no
            # ends: a section that starts there is spaced as today's panels of a symmetric wing (dense at its outer end
            # only), and one that ends there likewise from its other end. So a wing without folds between its ends has
            # today's panels, also drawn from tip to tip.
            m = n_per_side
            middle = (n_xsecs - 1) // 2 if (not wing.symmetric and may_have_two_halves and n_xsecs % 2 == 1) else None
            angles, angles_middle = onp.linspace(0, 1, m + 1), (onp.arange(m) + 0.5) / m
            both_ends = lambda v: (1 - np.cos(onp.pi * v)) / 2
            from_start = lambda v: np.sin(onp.pi / 2 * v)
            from_end = lambda v: 1 - np.cos(onp.pi / 2 * v)
            # For a vertex at a T in a section (`_tee_layouts`): the angle of a fraction of each section that is spaced by
            # one of these alone, its vertices' (section, index), and the sections' ends as fractions of the wing
            inverse = {
                both_ends: _of_unit(lambda f: np.arccos(1 - 2 * f) / onp.pi),
                from_start: _of_unit(lambda f: 2 / onp.pi * np.arcsin(f)),
                from_end: _of_unit(lambda f: 2 / onp.pi * np.arccos(1 - f)),
            }
            closed = 0.0  # Of a symmetric wing: the weight of its last cross-section's lying on the plane of symmetry
            if wing.symmetric and n_xsecs > 2:
                from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_strips import _root_gap

                g = _root_gap(p["leading_edges"][:, 1], -1)  # (As `WingStrips._pair_halves`' ends on the plane)
                closed = _smooth_step((4 - g * np.abs(g) / (0.01 * chords[-1]) ** 2) / 3)
            moved = {}  # Of each section: its vertices at T's, at these angles (formulas of the geometry)
            for (section, v), u in tee or []:
                moved.setdefault(section, {})[v] = u
            self.section_angle_of, self.vertex_section, self.section_ends = {}, [(None, None)], positions
            vertex_rows, middle_rows, middle_pos, section_of_panel = [qc[0]], [], [], []
            vertex_pos = [positions[0]]
            middle_vertex = None
            chord_rows = []
            for i in range(n_xsecs - 1):
                if i == middle:
                    middle_vertex = len(vertex_rows) - 1
                a, b = qc[i], qc[i + 1]
                if (wing.symmetric and i == 0) or i == middle:
                    spacing_of = from_start
                elif middle is not None and i + 1 == middle:
                    spacing_of = from_end
                else:
                    spacing_of = both_ends
                plain_spacing = True
                if i in moved:
                    at = _stretched(angles, moved[i], [0, m])
                    t, t_middle = spacing_of(at), spacing_of((at[1:] + at[:-1]) / 2)
                else:
                    t, t_middle = spacing_of(angles), spacing_of(angles_middle)
                if wing.symmetric and i == 0 and not _are_known_to_be_equal(chained, 0.0):  # A chain's root (above)
                    plain_spacing = False
                    t = t + chained * (both_ends(angles) - from_start(angles))
                    t_middle = t_middle + chained * (both_ends(angles_middle) - from_start(angles_middle))
                if wing.symmetric and i == n_xsecs - 2 and i > 0 and not _are_known_to_be_equal(closed, 0.0):
                    # The last section of a symmetric wing whose last cross-section lies on the plane of symmetry too (a
                    # box, a diamond, a ring: the wing closes on its mirror image there, with no tip) is spaced as one
                    # that ends at the root, by the weight of that end being on the plane: so the parts that fold back
                    # over the first section have its vertices, and lie on it panel by panel (`_stacked`)
                    plain_spacing = False
                    t = t + closed * (from_end(angles) - both_ends(angles))
                    t_middle = t_middle + closed * (from_end(angles_middle) - both_ends(angles_middle))
                if half is not None and not wing.symmetric:
                    # A half of a wing drawn as two (`WingStrips._pair_halves`): its section at the root is spaced as a
                    # symmetric wing's root section, by the weights of its first or last cross-section being the root
                    for weight, at_end, root_spacing in ((half[0], i == 0, from_start), (half[1], i == n_xsecs - 2, from_end)):
                        if at_end and not _are_known_to_be_equal(weight, 0.0):
                            plain_spacing = False
                            t = t + weight * (root_spacing(angles) - both_ends(angles))
                            t_middle = t_middle + weight * (root_spacing(angles_middle) - both_ends(angles_middle))
                if i in sections:
                    if plain_spacing:
                        self.section_angle_of[i] = inverse[spacing_of]
                    self.vertex_section += [(i, v) for v in range(1, m + 1)]
                    t, t_middle = [t[v] for v in range(1, m + 1)], [t_middle[v] for v in range(m)]  # (Also of formulas)
                    vertex_rows += [a + f * (b - a) for f in t]
                    vertex_pos += [positions[i] + f * (positions[i + 1] - positions[i]) for f in t]
                    middle_rows += [a + f * (b - a) for f in t_middle]
                    chord_rows += [chords[i] + f * (chords[i + 1] - chords[i]) for f in t_middle]
                    middle_pos += [positions[i] + f * (positions[i + 1] - positions[i]) for f in t_middle]
                    section_of_panel += [sections.index(i)] * m
                else:
                    self.vertex_section.append((i, None))
                    vertex_rows.append(b)
                    vertex_pos.append(positions[i + 1])
                    middle_rows.append((a + b) / 2)
                    chord_rows.append((chords[i] + chords[i + 1]) / 2)
                    middle_pos.append(positions[i])
                    section_of_panel.append(None)
            edges, middles = np.stack(vertex_rows), np.stack(middle_rows)
            chord = _stack(chord_rows, like=chords[0])
            middle_positions = _stack(middle_pos, like=positions[0])
            edge_positions = _stack(vertex_pos, like=positions[0])
            k = len(middle_rows)
            self.per_side, self.edge_positions, self.two_halves = k, edge_positions, False  # (For `_tee_layouts`)
            # The width of a panel in the middle of its section, for telling the narrow ones (`AirplaneWake`)
            self.local_width = np.abs(length) / k * onp.ones(k)

            def weights_of(side: int) -> Array:
                W = []
                for r in range(k):
                    number = section_of_panel[r]
                    if number is None:
                        W.append(onp.zeros((1, n_strips)))
                        continue
                    columns = onp.array([(number * 2 + outer) * len(sides) + sides.index(side) for outer in (0, 1)])
                    W.append(_hat_weights(middle_positions[r : r + 1], strip_positions[columns]) @ _placement(columns, n_strips).T)
                return np.concatenate(W, axis=0)

        if not self.n_splits:  # Today's weights: each side (or half) apart, over all its strips
            # The panels' means of the sections' lines through their strips (`_section_shares`)
            shares, forward = _section_shares(
                strip_start, strip_end, onp.asarray(strips["outer"]), edge_positions, middle_positions
            )
            if wing.symmetric:
                of_sides = [forward * wide((onp.asarray(strips["side"]) == s) * 1.0) for s in (1, -1)]
            else:
                whole = [(onp.arange(k), onp.arange(n_strips))]
                if may_have_two_halves:  # Strips are ordered by section, and the middle is a cross-section
                    h = n_strips // 2
                    halves = [(onp.arange(k // 2), onp.arange(h)), (onp.arange(k // 2, k), onp.arange(h, n_strips))]

                def today_of(groups: list) -> Array:
                    mask = onp.zeros((k, n_strips))
                    for rows, columns in groups:
                        mask[onp.ix_(rows, columns)] = 1.0
                    return forward * mask

                if two_halves is True:
                    weights = today_of(halves)
                elif two_halves is False:
                    weights = today_of(whole)
                else:  # By the weight of having two halves (`wing_strips._two_halves`)
                    weights = two_halves * today_of(halves) + (1 - two_halves) * today_of(whole)
        elif wing.symmetric:
            of_sides = [weights_of(side) for side in sides]
        else:
            weights = weights_of(1)

        if wing.symmetric:
            # Right side from root to tip, then the left side from root to tip (its outer vertex is the left one)
            mirrored = edges * np.array([1, -1, 1])
            middles = np.concatenate([middles, middles * np.array([1, -1, 1]), wide(qc[0] * np.array([1, 0, 1]))])
            left = np.concatenate([edges[:-1], mirrored[1:]])
            right = np.concatenate([edges[1:], mirrored[:-1]])
            chord = np.concatenate([chord, chord])
            weights = np.concatenate(of_sides)
            # A bridge across the gap at the root, with the mean circulation of both roots (fading out for vertical
            # surfaces such as twin fins, where there is a gap: `_Wake`).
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
        # The bridges of a half whose first cross-section is the root of a wing drawn as two (`WingStrips._pair_halves`):
        # a panel from the other half's root to this one's, after this wing's own panels, which carries w times the mean
        # circulation of both roots, as the bridge of a symmetric wing does (`_Wake`). It has no lift and no strips; its
        # left vertex, at the other half's root, is a vertex of this wing after its own.
        self.n_real = len(self.chain)  # The panels of the wing itself
        # Of a half of a wing drawn as two: the weights of its first and last ends being the root (no tips there)
        self.root_weights = (half[0], half[1]) if half is not None and not wing.symmetric else (0.0, 0.0)
        entries = [] if half is None or wing.symmetric else half[2]
        self.junction_bridges = [(w, j) for w, j, _, _ in entries]
        bridge_points = [point for _, _, point, _ in entries]
        for _, _, point, other_chord in entries:
            left = np.concatenate([left, wide(point)])
            right = np.concatenate([right, wide(edges[0])])
            chord = np.concatenate([chord, np.reshape((chords[0] + other_chord) / 2, (1,))])
            middles = np.concatenate([middles, wide((point + edges[0]) / 2)])
            weights = np.concatenate([weights, np.zeros((1, n_strips))])
            self.chain = self.chain + [len(self.chain)]
            if self.n_splits:
                self.local_width = np.concatenate([self.local_width, onp.ones(1)])
        self.left, self.right, self.chord, self.weights, self.middles = left, right, chord, weights, middles
        # The loads of the panels that each strip takes (strips x panels). The two strips of a section stand at its Gauss
        # points: they take the section's share of each panel's load, and between them, its first moment about the
        # section's middle. So each section keeps the total and the first moment of the panels' loads over it, for any
        # number of sections and panels.
        start, end = strip_start, strip_end
        if self.n_splits:
            moment_factor = tall(strips["outer"] * 3**0.5 / (end - start))
            # The section's ends are vertices, and its other vertices lie between them: no end of a section ever crosses
            # an edge, so the maximum and minimum below never switch
            a = np.maximum(tall(start), wide(edge_positions[:-1]))
            b = np.maximum(np.minimum(tall(end), wide(edge_positions[1:])), a)
            # The length that the panel and the section share, and its moment about the section's middle (times 3^0.5 /
            # the section's length)
            overlap = (b - a) * (0.5 + (a + b - tall(start + end)) * moment_factor / 2)
        else:
            overlap = shares  # The same, as sums over the panels' edges (`_section_shares`, above)
        overlap = overlap * length
        if wing.symmetric:
            on_right = tall(onp.asarray(strips["side"]) == 1) * 1.0
            overlap = np.concatenate([overlap * on_right, overlap * (1 - on_right), np.zeros((n_strips, 1))], axis=1)
        n_b = len(self.junction_bridges)
        if n_b:
            overlap = np.concatenate([overlap, np.zeros((n_strips, n_b))], axis=1)
        self.strip_overlap = overlap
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
            self.vertices = edges if not n_b else np.concatenate([edges, np.stack(bridge_points)])
            D = onp.zeros((k + 1 + n_b, k + n_b))
            for i in range(k):
                D[i + 1, i], D[i, i] = 1, -1
            for b in range(n_b):  # From the other half's root to this one's first vertex
                D[0, k + b], D[k + 1 + b, k + b] = 1, -1
        self.D = D
        # Each vertex's trailing vorticity, spread evenly between the middles of the panels on both sides of it (at an end,
        # between the last panel's middle and the vertex): the wake of a load that is linear between the panels' middles.
        # A vortex sheet has a finite mean wash over any strip, also where its end meets the strip's end.
        n_v, n_p = D.shape
        # (A bridge between two halves joins its vertices' sheets by its weight only, in `_Wake`: here, it is no neighbour.)
        real = D * (onp.arange(n_p) < self.n_real)
        vertex_of, panel_of = onp.nonzero(onp.where(onp.any(real, axis=1, keepdims=True), real, D))  # By vertex, then panel
        counts = onp.bincount(vertex_of, minlength=n_v)
        first = onp.cumsum(counts) - counts
        self.sheet_a = middles[panel_of[first]]
        # The middle of the second panel, or the vertex itself (after the panels' middles)
        second = onp.where(counts > 1, panel_of[onp.minimum(first + 1, len(panel_of) - 1)], n_p + onp.arange(n_v))
        self.sheet_b = np.concatenate([middles, self.vertices])[second]
        # The sheet of the middle vertex of a wing that may have two halves follows the wing through that vertex, in two
        # pieces with the vorticity evenly along both, as the sheets of both roots of a symmetric wing do: in a V, a
        # straight sheet would cut across. `pieces` (pieces x vertices) puts the pieces' kernels together (None: one each).
        self.pieces = self.piece_vertices = None  # (And the vertex of each piece)
        if not wing.symmetric and may_have_two_halves:
            v = (k // 2 if not self.n_splits else middle_vertex) if (self.n_splits or k % 2 == 0) else None
            if v is not None and 0 < v < k:
                vertex = self.vertices[v : v + 1]
                first, second = [_yz_width(a, b) for a, b in ((self.sheet_a[v : v + 1], vertex), (vertex, self.sheet_b[v : v + 1]))]
                self.sheet_a = np.concatenate([self.sheet_a[: v + 1], vertex, self.sheet_a[v + 1 :]])
                self.sheet_b = np.concatenate([self.sheet_b[:v], vertex, self.sheet_b[v:]])
                n_v = k + 1
                rows = onp.concatenate([onp.arange(v + 1), [v], onp.arange(v + 1, n_v)])
                share = np.concatenate([onp.ones(v), first / (first + second), second / (first + second), onp.ones(n_v - v - 1)])
                self.pieces, self.piece_vertices = tall(share) * _placement(rows, n_v).T, rows
        self.owners = weights  # The strips take the drag of the panels with the weights of their loads
        self.n = len(self.chain)
        # For a narrow part of a split panel: its load interpolated linearly between the middles of its neighbours on the
        # same side (at an end, that of its one neighbour). Then the trailing sheets of its vertices, which spread
        # between the middles, are those without it. Rows of the identity minus these weights.
        if self.n_splits:
            n_side = k
            before, after = onp.zeros((self.n, self.n)), onp.zeros((self.n, self.n))
            t = []
            for r in range(n_side):
                a, b = max(r - 1, 0), min(r + 1, n_side - 1)
                if r == 0:
                    a = b
                if r == n_side - 1:
                    b = a
                for offset in ([0, n_side] if wing.symmetric else [0]):
                    before[offset + r, offset + a], after[offset + r, offset + b] = 1, 1
                t.append(0.0 if a == b else (middle_positions[r] - middle_positions[a]) / (middle_positions[b] - middle_positions[a]))
            t = _stack(t, like=middle_positions[0]) if not all(np.is_number(x) for x in t) else onp.array([float(x) for x in t])
            if self.junction_bridges:
                t = np.concatenate([t, onp.zeros(len(self.junction_bridges))])
            if wing.symmetric:
                t = np.concatenate([t, t, np.zeros(1)])
                before[2 * k, 2 * k] = after[2 * k, 2 * k] = 0.5  # The bridge: its own row stays
            self.from_neighbours = np.eye(self.n) - tall(1 - t) * before - tall(t) * after


def _snapped(edges: Array, snaps: list | None) -> Array:
    """
    The quarter chords of a wing in a chain (`WingStrips._pair_halves`) for its panels, with its end at the junction moved
    onto the other wing's end there by w (and its section there with it, linearly): where the cross-sections' frames differ (a twisted junction), the two ends' quarter-chord points are a
    little apart, and their two trailing vortices would make a strong pair at the collocation points nearby. (snaps:
    (w, the point, whether it is this wing's last vertex).)
    """
    for w, point, last in snaps or []:
        row = np.shape(edges)[0] - 1 if last else 0
        edges = edges + tall(np.eye(np.shape(edges)[0])[row]) * wide(w * (point - edges[row]))
    return edges


def _differences(points: Array, vertices: Array) -> list[Array]:
    """The components of points (rows) - vertices (columns), as one matrix each, from one broadcast."""
    d = points[:, :, None] - vertices.T[None, :, :]
    return [d[:, i, :] for i in range(np.shape(points)[1])]


def _yz_width(left: Array, right: Array) -> Array:
    return ((right[:, 1] - left[:, 1]) ** 2 + (right[:, 2] - left[:, 2]) ** 2 + 1e-30) ** 0.5

def _pairs(
    keep: onp.ndarray, mirror: tuple[onp.ndarray, onp.ndarray] | None = None
) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """
    The rows and columns of the elements of a matrix that `keep` (booleans) selects, and for each element of the matrix,
    its place among them (or the number of them, for the others): `np.concatenate([values, zeros(1)])[place]` puts
    values computed for these pairs only into the matrix, with zeros elsewhere.

    With `mirror` (the index of each row's and of each column's mirror image in the plane of symmetry, or -1), a pair whose
    row has a mirror image (given only for the rows of the left sides of symmetric wings) and whose column has one takes
    the value of the mirrored pair, for kernels that are the same for both (`_mirrors`).
    """
    mirrored = onp.zeros_like(keep)
    if mirror is not None:
        row_mirror, column_mirror = mirror
        mirrored = keep & (tall(row_mirror) >= 0) & (wide(column_mirror) >= 0)
    computed = keep & ~mirrored
    rows, columns = onp.nonzero(computed)
    place = onp.full(keep.shape, len(rows))
    place[rows, columns] = onp.arange(len(rows))
    if mirror is not None:
        r, c = onp.nonzero(mirrored)
        assert onp.all(computed[row_mirror[r], column_mirror[c]])
        place[r, c] = place[row_mirror[r], column_mirror[c]]
    return rows, columns, place


def _symmetric_pairs(keep: onp.ndarray, mirror: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """
    As `_pairs`, for a kernel of pairs of the same items (rows and columns) that is symmetric, k(i, j) = k(j, i), and the
    same for the mirror images (`mirror`, the index of each item's, or -1) of both: one pair of each such set of equal ones
    (the first of them), whose value all of them take.
    """
    n = keep.shape[0]
    r, c = onp.nonzero(keep)
    both = (mirror[r] >= 0) & (mirror[c] >= 0)
    mr, mc = onp.where(both, mirror[r], r), onp.where(both, mirror[c], c)
    first = onp.min([r * n + c, c * n + r, mr * n + mc, mc * n + mr], axis=0)
    computed, index = onp.unique(first, return_inverse=True)
    place = onp.full(keep.shape, len(computed))
    place[r, c] = index
    return computed // n, computed % n, place


def _mirrors(panels: list["_WingPanels"], strips_list: list[dict]) -> SimpleNamespace:
    """
    The mirror image in the plane of symmetry of each vertex, panel and strip of the symmetric wings, as an index among
    all of them (-1 for those of the other wings): `vertex` and `strip` only of those on the left side; `vertex_all`,
    `sheet` (among the sheets' pieces, `_WingPanels.pieces`) and `panel` of all (the bridge is its own). A symmetric wing's
    left side is its right side times (1, -1, 1), vertex by vertex (`_WingPanels`) and strip by strip (`WingStrips`), with
    each panel's ends swapped and its sheets in the same order. So the kernels that depend only on distances in the y-z plane (`_mean_ln_between_sheets`), and the bound vortices' wash
    along the strips' normals (`_plate_wash`: the plate's 2D coordinates and end factors stay), are the same, bit for bit, for a pair of
    these and for its mirror image: they are computed for one of both.
    """
    vertex, vertex_all, sheet, panel, strip = [], [], [], [], []
    for pn, s in zip(panels, strips_list):
        start_v, start_c, start_p, start_s = len(vertex), len(sheet), len(panel), len(strip)
        n_v, n_s = pn.D.shape[0], len(s["side"])
        if pn.bridge_row is None:
            vertex += [-1] * n_v
            vertex_all += [-1] * n_v
            sheet += [-1] * (n_v if pn.pieces is None else np.shape(pn.pieces)[0])
            panel += [-1] * pn.n
            strip += [-1] * n_s
            continue
        k = (pn.n - 1) // 2
        right, left = onp.arange(k + 1), k + 1 + onp.arange(k + 1)  # Edges, then their mirror images
        vertex += [-1] * (k + 1) + list(start_v + right)
        vertex_all += list(start_v + left) + list(start_v + right)
        sheet += list(start_c + left) + list(start_c + right)
        panel += [start_p + k + i for i in range(k)] + [start_p + i for i in range(k)] + [start_p + 2 * k]
        strip += [start_s + i - 1 if side == -1 else -1 for i, side in enumerate(s["side"])]  # Right before left
    lists = dict(vertex=vertex, vertex_all=vertex_all, sheet=sheet, panel=panel, strip=strip)
    return SimpleNamespace(**{key: onp.array(value, dtype=int) for key, value in lists.items()})


def _put_pairs(values: Array, place: onp.ndarray) -> Array:
    """The matrix of `_pairs()`' `place` with these values of its pairs, and zeros elsewhere."""
    if np.size(values) == 0:
        return onp.zeros(place.shape)
    return np.reshape(np.concatenate([values, onp.zeros(1)])[place.ravel()], place.shape)


def _mean_ln_between_sheets(a: Array, b: Array, floor2: Scalar, rows: onp.ndarray, columns: onp.ndarray, form: Literal["held", "series", "both"] = "held") -> Array:
    """
    Mean over both sheets a -> b of ln of the distance between their points, in the y-z plane, for the pairs of sheets
    `rows` and `columns`: the mutual potential of two uniform sheets, C1 also where one crosses the other (the mean from a
    point kinks where the point crosses the sheet).

    In the frame of the column's sheet (from a, along it, length L2), with z = u + i h the point p of the row's sheet
    (a1 + s e, length L1, e = er + i ei in that frame) less a: the mean from p is Re[z log z - (z - L2) log(z - L2)] / L2
    - 1 (principal logs), and along the row's sheet Re[z log z] has the antiderivative Re[(z^2 / 2)(log z - 1 / 2) / e].
    Where the row's sheet crosses the column's line (h from >= 0 to < 0 or back) at u_c, the principal log jumps on the
    line where it lies behind a (u_c < 0) or behind the column's end (u_c < L2): that adds
    -pi |ei| (u_c^2 [u_c < 0] - (u_c - L2)^2 [u_c < L2]), which is C1 in u_c. On the line (h = 0, both signs), arg is
    pi, as the crossing test takes it to lie on the side h > 0. |z|^2 is floored at floor2 (sheets that share an end).

    Pairs far apart take the series below alone (`form` "series"; "both" blends it with the closed form, as all pairs
    did before): a structure, held (`_far_sheets`), where the series is all of the value.
    """
    if form == "held":
        far = _far_sheets(a, b, floor2, rows, columns)
        if not onp.any(far):
            return _mean_ln_between_sheets(a, b, floor2, rows, columns, "both")
        if onp.all(far):
            return _mean_ln_between_sheets(a, b, floor2, rows, columns, "series")
        f, n = onp.flatnonzero(far), onp.flatnonzero(~far)
        values = [_mean_ln_between_sheets(a, b, floor2, rows[f], columns[f], "series"), _mean_ln_between_sheets(a, b, floor2, rows[n], columns[n], "both")]
        return np.concatenate(values)[onp.argsort(onp.concatenate([f, n]))]
    ey, ez = b[:, 1] - a[:, 1], b[:, 2] - a[:, 2]
    length = (ey**2 + ez**2 + floor2) ** 0.5
    ey, ez = ey / length, ez / length
    L1, L2 = length[rows], length[columns]
    ey2, ez2 = ey[columns], ez[columns]
    ry, rz = a[rows, 1] - a[columns, 1], a[rows, 2] - a[columns, 2]
    u0, h0 = ry * ey2 + rz * ez2, rz * ey2 - ry * ez2
    er, ei = ey[rows] * ey2 + ez[rows] * ez2, ez[rows] * ey2 - ey[rows] * ez2
    dr, di = L1 * er, L1 * ei  # The row's sheet, from its start to its end
    u1, h1 = u0 + dr, h0 + di
    Zr, Zi = 0.5 * (u0 + u1 - L2), 0.5 * (h0 + h1)  # The vector between the sheets' middles (below)
    if form == "series":
        return _ln_series(Zr, Zi, Zr**2 + Zi**2, dr, di, L2, len(rows))

    # The antiderivative at the four corners at once: the row's sheet's end and start, against the column's start and end
    n = len(rows)
    u, h = np.concatenate([u1, u0, u1 - L2, u0 - L2]), np.concatenate([h1, h0, h1, h0])
    er4, ei4 = np.concatenate([er, er, er, er]), np.concatenate([ei, ei, ei, ei])
    on_line = h == 0
    arg = np.arctan2(h, np.where(np.logical_and(on_line, u == 0), 1.0, u))
    arg = arg + np.where(np.logical_and(np.logical_and(on_line, u < 0), arg < 0), 2 * onp.pi, 0.0)
    w, uh = u**2 - h**2, 2 * u * h
    corners = ((w * er4 + uh * ei4) * (0.5 * np.log(u**2 + h**2 + floor2) - 0.5) - (uh * er4 - w * ei4) * arg) / 2
    total = onp.array([1.0, -1.0, -1.0, 1.0]) @ np.reshape(corners, (4, n))
    crosses = np.logical_xor(h0 >= 0, h1 >= 0)
    u_c = u0 + (u1 - u0) * h0 / np.where(crosses, h0 - h1, 1.0)
    behind = np.where(u_c < 0, u_c**2, 0.0) - np.where(u_c < L2, (u_c - L2) ** 2, 0.0)
    total = total - np.where(crosses, onp.pi * np.abs(ei) * behind, 0.0)
    exact = total / (L1 * L2) - 1

    # Sheets far apart against their lengths: the corners above are of size |Z|^2 ln|Z| and cancel down to L1 L2, so
    # they lose |Z|^2 / (L1 L2) of the precision (1e5 for a strip's end against a distant tip: percents in float32).
    # There, the same mean comes from the series of ln(Z + w) about Z, the vector between the sheets' middles, in
    # w = s L1 e - t L2 (in the frame above; s and t from -1/2 to 1/2) term by term: ln|Z| - sum over m >= 1 of
    # Re E[w^2m] / (2m Z^2m), where E[w^2m] / Z^2m = sum over j of C(2m, 2j) x1^j x2^(m - j) / ((2j + 1) (2m - 2j + 1)),
    # with x1 = (L1 e / 2Z)^2 and x2 = (L2 / 2Z)^2 (the odd moments are 0). Its terms after m = 7 are below 1e-17 for
    # rho = (L1 + L2) / (2 |Z|) <= 0.1. It is taken in full up to rho = 0.05 and blended into the closed form by
    # rho = 0.1, by a C-infinity step in 1 / rho^2 (`_flat_step`). The powers are products: the series is a polynomial in
    # the sheets' vectors, smooth also where one has no length.
    Z2, span2 = Zr**2 + Zi**2, (L1 + L2) ** 2
    q = Z2 / span2  # 1 / (2 rho)^2
    far = _flat_step((q - 0.25 / _FAR[1] ** 2) / (0.25 / _FAR[0] ** 2 - 0.25 / _FAR[1] ** 2))
    near = q <= 0.25 / _FAR[1] ** 2  # Where far is 0 with all its derivatives: finite stand-ins for the series' inputs
    Zr, Zi, Z2 = np.where(near, L1 + L2, Zr), np.where(near, 0.0, Zi), np.where(near, span2, Z2)
    return far * _ln_series(Zr, Zi, Z2, dr, di, L2, n) + (1 - far) * exact


def _far_sheets(a: Array, b: Array, floor2: Scalar, rows: onp.ndarray, columns: onp.ndarray) -> onp.ndarray:
    """
    Of the pairs of sheets of `_mean_ln_between_sheets`, those that take its series alone: a structure, held
    (`np._dispatch.hold()`), where the blend is all series, rho = (L1 + L2) / (2 |Z|) <= `_FAR`[0]. Its terms reach
    rounding up to `_FAR`[1], twice that, so a solve may bring such a pair twice as close. The `Opti` warns after a solve
    where the series of a pair would miss its value by more than the solver's tolerance (`_TOLERANCE` of `Opti.solve()`):
    its terms after the last, m >= 8, are each at most rho^2m / 2m, so they add up to at most rho^16 / (16 (1 - rho^2)).
    Below that, no result can show it. Without values (a bare symbol of CasADi): none.
    """

    def rho(a, b, floor2) -> onp.ndarray:
        length = onp.sqrt((b[:, 1] - a[:, 1]) ** 2 + (b[:, 2] - a[:, 2]) ** 2 + floor2)
        middle = (a + b) / 2
        Z = onp.hypot(middle[rows, 1] - middle[columns, 1], middle[rows, 2] - middle[columns, 2])
        with onp.errstate(divide="ignore"):
            return (length[rows] + length[columns]) / (2 * Z)

    def decide(a, b, floor2) -> onp.ndarray:
        if np.library_of(a) is not None or np.library_of(b) is not None or np.library_of(floor2) is not None:
            return onp.zeros(len(rows), dtype=bool)
        return rho(a, b, floor2) <= _FAR[0]

    def same(held: onp.ndarray, new: onp.ndarray, a, b, floor2) -> bool:
        from aerosandbox.optimization.opti import _TOLERANCE

        r2, m = onp.minimum(rho(a, b, floor2) ** 2, 1.0), int(onp.max(_SERIES_J + _SERIES_K)) + 1
        with onp.errstate(divide="ignore"):
            error = r2**m / (2 * m * (1 - r2))  # (Infinite where the series no longer converges)
        return bool(onp.all(~held | (error <= _TOLERANCE)))

    return hold(decide, a, b, floor2, same=same, message="which pairs of sheets in AeroBuildup's wake are far apart, for their series alone")


def _ln_series(Zr: Array, Zi: Array, Z2: Array, dr: Array, di: Array, L2: Array, n: int) -> Array:
    """`_mean_ln_between_sheets`' series in w about Z, the vector between the sheets' middles (Zr + i Zi, |Z|^2 = Z2), with
    the row's sheet dr + i di and the column's length L2 in the column's frame, of n pairs."""
    # 1 / (4 Z^2) = conj(Z)^2 / (4 |Z|^4); x1 and then x2, of all pairs
    wr, wi = (Zr**2 - Zi**2) / (4 * Z2**2), -Zr * Zi / (2 * Z2**2)
    sr, si = np.concatenate([dr**2 - di**2, L2**2]), np.concatenate([2 * dr * di, 0 * L2])
    wr, wi = np.concatenate([wr, wr]), np.concatenate([wi, wi])
    xr, xi = sr * wr - si * wi, sr * wi + si * wr
    powers_r, powers_i = [onp.ones(2 * n), xr], [onp.zeros(2 * n), xi]
    for _ in range(len(_SERIES_WEIGHTS) - 2):
        pr, pi = powers_r[-1], powers_i[-1]
        powers_r, powers_i = powers_r + [pr * xr - pi * xi], powers_i + [pr * xi + pi * xr]
    Pr, Pi = [np.reshape(np.concatenate(p), (len(p), 2 * n)) for p in (powers_r, powers_i)]
    # Re[x1^j x2^k] for all (j, k) at once, with their weights
    terms = Pr[:, :n][_SERIES_J] * Pr[:, n:][_SERIES_K] - Pi[:, :n][_SERIES_J] * Pi[:, n:][_SERIES_K]
    return 0.5 * np.log(Z2) + _SERIES_WEIGHTS[_SERIES_J, _SERIES_K] @ terms


_FAR = (0.05, 0.1)  # rho = (L1 + L2) / (2 |Z|) up to which `_mean_ln_between_sheets` takes its series in full, and in part
# The weights of Re[x1^j x2^k] in that series (m = j + k from 1 to 7), and the pairs (j, k) of its terms
_SERIES_WEIGHTS = onp.array(
    [[-math.comb(2 * (j + k), 2 * j) / (2 * (j + k) * (2 * j + 1) * (2 * k + 1)) if 0 < j + k <= 7 else 0.0 for k in range(8)] for j in range(8)]
)
_SERIES_J, _SERIES_K = onp.nonzero(_SERIES_WEIGHTS)


def _trailing_velocity(
    points: Array, vertices: Array, normals: Array, core: Scalar = 1e-8
) -> Array:
    """Velocity at the points (rows), along their normals, of semi-infinite vortices from the vertices (columns) to +x, of
    unit circulation along +x; the trailing legs of `calculate_induced_velocity_horseshoe`.

    Its factor 1 / (|r| (|r| - x)) is (|r| + x) / (|r| d^2), with d the distance from the vortex's line, and the core
    widens d^2 to d^2 + core^2. (It was x / (x^2 + core^2) of x = |r| - x_r, which is about d^2 / (2 x_r) behind the
    vortex's start: that cancelled, and its core was in effect about 1e-4 sqrt(x_r / 1 m) m wide, whatever the size of
    the wings, so that a tail of semispan 1e-6 m gave CL 1e38 and the coefficients depended on the size.)"""
    r = _differences(points, vertices)
    d2 = r[1] ** 2 + r[2] ** 2
    norm = (r[0] ** 2 + d2) ** 0.5
    # (|r| + x cancels ahead of the start, where the field is of the order of d / x^2: an error of rounding of that of a 2D
    # vortex, eps / d, as close as it is)
    term = (norm + r[0]) / (norm * (d2 + core**2) + core**3) / (4 * np.pi)  # (The core also for |r|: 0 at the start itself)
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
    # na nb + a.b, without the cancellation of its two terms near a long leg (a.b < 0), where it is |a x b|^2 / (na nb - a.b)
    # (the same value): a wing of aspect ratio 1e12 lost its bound leg's wash to rounding. (Both sides of the choice stay
    # finite, with their derivatives.)
    p = na * nb
    behind = adb < 0
    sum_ = np.where(behind, (axb[0] ** 2 + axb[1] ** 2 + axb[2] ** 2) / np.where(behind, p - adb, 1.0), p + adb)
    term = (na + nb) / nonzero(p * sum_ + core**2 * (na + nb) ** 2)  # (At a vertex of no core: 0, as axb is)
    return sum(axb[c] * tall(normals[:, c]) for c in range(3)) * term / (4 * np.pi)


def _plate_kernels(X: Array, Y: Array) -> tuple[tuple[Array, Array, Array], Array, Array, Array, Array]:
    """
    The 2D field of a flat plate from 0 to 1 (in chords) along the real axis, with Birnbaum's load g(x) =
    (2 / pi) sqrt((1 - x) / x), at zeta = X + i Y: I_0 = int g / (zeta - x) dx in closed form, as (re, u, v), its
    imaginary part Y u + Q v (below); and S = P + i Q (below), with Q^2 and Q Y. A unit circulation along the plate's span
    with the load g gives the velocity u - i v = -i I_0 / (2 pi c) (u along the chord, v normal to it).

    With S = sqrt((zeta - 1) / zeta) (the branch that is 1 at infinity, with its cut on the plate): I_0 = 2 / (zeta (1 + S))
    = 2 (1 - S), in the first form free of cancellation far away, where I_0 ~ 1 / zeta. S is P + i Q, from |zeta| = r1,
    |zeta - 1| = r2, N = r1 r2 + X (X - 1) + Y^2 and M = r1 r2 - X (X - 1) - Y^2 (both >= 0, N M = Y^2):
    P = sqrt(N / 2) / r1, Q = Y / (r1 sqrt(2 N)), so Q^2 = M / (2 r1^2) and Q Y = M P. Real parts are even in (Y, Q)
    together and imaginary parts odd, so products are reduced by those identities: the normal velocity (the real part)
    is then exact on the plate too, where it is the plate's own 2D wash (Re I_0 = 2: -1 / (pi c) per unit circulation),
    and only the chordwise velocity (Q, which jumps by the sheet's strength there) takes the mean of both sides on it.
    Finite and C-infinity off the plate. On it, the normal velocity is continuous, and its slope across the plate
    jumps, as for any vortex sheet (its chordwise velocity jumps): a sheet that passes through another has a kink there.
    """
    r1 = np.sqrt(X**2 + Y**2 + 1e-30)  # (1e-30: finite at the leading edge itself, where the field is singular)
    r2 = np.sqrt((X - 1) ** 2 + Y**2)
    # N and M, each from the other (N M = Y^2) where its own form cancels: near the plate (X (X - 1) + Y^2 < 0), N directly
    # lost all its digits below |Y| ~ 1e-8, where Q's jump across the plate then came at the wrong Y
    re = X * (X - 1) + Y**2
    ahead = re >= 0
    N = np.where(ahead, r1 * r2 + re, Y**2 / np.where(ahead, 1.0, r1 * r2 - re))
    M = np.where(ahead, Y**2 / np.where(ahead, r1 * r2 + re + 1e-30, 1.0), r1 * r2 - re)  # (1e-30: at the trailing edge itself)
    # sqrt(N), with finite derivatives where N is 0 (on the plate, also in float32): there the normal wash is even across
    # the plate, and its derivative across it is taken as the mean of both sides', 0
    off = N > 0
    root = np.where(off, np.sqrt(np.where(off, N, 1.0)), 0.0)
    P = root / (2**0.5 * r1)
    Q = Y / np.where(off, 2**0.5 * r1 * root, 1.0)  # (On the plate, Y = 0: 0, the mean of both sides)
    q2, yq = M / (2 * r1**2), M * P
    # 1 / (1 + S) = (c, 0, -k), with k = 1 / |1 + S|^2 and c = (1 + P) k; 1 / zeta = (X, -1, 0) / r1^2
    k = 1 / ((1 + P) ** 2 + q2)
    c = (1 + P) * k
    inv_r2 = 1 / r1**2
    # 2 / (zeta (1 + S)): 2 (X, -1, 0) / r1^2 times (c, 0, -k)
    return (2 * (X * c - yq * k) * inv_r2, -2 * c * inv_r2, -2 * X * k * inv_r2), P, Q, q2, yq


def _plate_frames(left: Array, right: Array, chord: Array) -> list[Array]:
    """
    Of each flat plate (its leg from `left` to `right`, at its quarter chord; its chord along +x), for `_plate_wash`: the
    leg's vector d and its direction s, the chord's direction normal to the leg (e1), the normal of the plane of both (e2
    = s x e1), each as 3 components, and the chord's length in that plane: 13 arrays, one value per plate.
    """
    d = [right[:, c] - left[:, c] for c in range(3)]
    length = (d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + 1e-30) ** 0.5  # (A bridge has no length: its F is 0)
    s = [c / length for c in d]
    e = [1 - s[0] * s[0], -s[0] * s[1], -s[0] * s[2]]
    size = (e[0] ** 2 + e[1] ** 2 + e[2] ** 2 + 1e-30) ** 0.5
    e1 = [c / size for c in e]
    e2 = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]]
    c_n = ((chord * size) ** 2 + 1e-30) ** 0.5  # (A bridge, of no chord: finite, and its F is 0)
    return d + s + e1 + e2 + [c_n]


_END_NODES = 8  # Lorentzians per end of a plate in `_plate_wash` (a resolution: against the dense plate, off the plate itself, median about 1e-4 and at most 4e-3 (unswept) and 1.3e-2 (swept 30-45 deg), the most within 0.02 c of a tip; within 1e-4 c of a tip's edge in its plane, up to 0.1)


def _plate_wash(
    points: list[Array], left: list[Array], chord: Array, frames: list[Array], normals: list[Array], ends: list[list[Array]] | None = None
) -> Array:
    """
    Velocity along the normals at the points of the bound vorticity of flat plates (unit circulation from left to right,
    the legs at the quarter chord, the chords along +x), for pairs of a point and a plate (x, y and z components for all
    pairs, with the plates' left ends, chords and `_plate_frames`): int g(x) L(x) F(x) dx, with g Birnbaum's load, L the
    2D field of a line in the plane normal to the leg (exact, `_plate_kernels`), and F the end factor (cos a - cos b) / 2
    of the finite leg at chord station x (whose velocity is the infinite line's times F). `ends`: of each point, the
    vectors from it to both ends of its strip, for the sheet's chordwise jump (below); None takes the point alone.

    The integral is exact along the chord. Each end's term of F is t = (u - kappa xi) / sqrt(Q(xi)), xi = x - X from the
    point's own station X (where the leg's line passes closest to the point, at the distance |Y| c), u the point's
    distance along the leg from the end of station X's line, kappa = chord s_x (a swept leg's ends move along it with x),
    and Q = chord^2 xi^2 - 2 u kappa xi + u^2 + B the squared distance from the end of station x's line (B = (c Y)^2).
    It is split as t(0) mu(xi) + t'(0) xi mu(xi) + the rest, with mu = 2 m(rho) - m(sqrt(2) rho), m(w) = w^2 / (xi^2 + w^2)
    (1 with slope 0 at X, and its tail 2 rho^4 / xi^4) and rho^2 = Q(0) / chord^2 the scale on which t changes at X: the
    first two are exact, and their fields are closed form, (w / 2 i) (D(X + i w) - D(X - i w)) for m(w) and (w^2 / 2)
    (D(X + i w) + D(X - i w)) for xi m(w) (D below). So a sheet's kink across its plane, the jump of the slope of its normal wash by the local
    d(g F) / dx, stays only where F_X is 1, within the span: beyond the plate's ends the field is smooth, as is that of
    the plate there (the line of each station x has F = 0 and dF / dx = 0 where it passes through the point). (With the
    slope's part over the whole chord, t'(0) xi, the rest carried -t'(0) xi too, whose size near a swept edge's line,
    t'(0) ~ chord s_x / sqrt(Q(0)), multiplied the rule's error below.) The rest comes from 1 / sqrt(Q) = (2 / pi)
    int dl / (Q + l^2), a superposition of Lorentzians in xi, each of whose fields is closed form: Q + l^2 =
    chord^2 (x - w)(x - conj(w)), with w = X + xi_0 + i sigma, and D(w) = int g / ((zeta - x)(x - w)) dx =
    -2 / (zeta w (S(zeta) + S(w))) (`_plate_kernels`' S; free of cancellation, also where w comes near zeta), the sum
    taken less its own value and slope at X times mu and xi mu, as the rest is. The integral in l is the midpoint rule in
    ln l, of `_END_NODES` nodes spaced h, from sqrt(m_c) e^(-T) to sqrt(M) e^T, m_c the least Q on the chord (the squared
    distance of the point from the end's side edge, the scale on which t changes near it, where the edge passes the
    point's station on the chord; more off it) and M the sum of Q at both edges and at X: its error is about
    e^(-pi^2 / h) (the poles of the integrand in ln l, pi / 2 off the real axis) plus e^(-3 T) / 3 from the tails, the one
    below the first node taken as a node at l = 0 and the one above the last as (2 / pi) / l. T = pi^2 / (3 h) balances
    both: one rule whatever the point's distance from the edge, C-infinity in it. Its weights are scaled to make it exact
    at Q_s = Q(0) + (m_c - min Q on the edge's whole line): at X itself where the edge passes the point's station on the
    chord, so that where the point lies on a swept side edge's line (u = 0), t'(0)'s part that grows as 1 / |Y| cancels
    exactly against the rule's: the field is then free of a jump across the plate's plane there (N5: a T-tail's fin on its
    tailplane's root). Off the chord, Q(0) may lie far below the rule's range (on the edge's line in the plane it is 0, while
    Q on the chord stays at least the squared distance from it): the rule's value and slope there are then wrong, but they
    enter only times mu's fields, whose part on the chord falls as (Q(0) / m_c)^2, so the error stays the rule's own,
    uniformly in the point's distance from the edge (a range down to the edge's line itself grew L = ln sqrt(M / m) without
    bound there, h with it, and the rule's error to about 0.1: a cusp of two coplanar surfaces' coefficients).

    Across the plate itself (0 < X < 1, Y through 0), the chordwise velocity jumps by the sheet's strength g F_X, as for
    any vortex sheet. A strip that the sheet crosses sees both sides, so with `ends` the jump is taken as the mean over
    the strip of the side it lies on: the jump of Q in F_X I_0, sign(Y) sqrt((1 - X) / X) (pi g / 2) within the chord, takes
    that mean instead of sign(Y) (Birnbaum's load sets its size, as it does the sheet's strength), the strip's fraction on
    each side by `_flat_step` (exact at both of its ends and its middle, and C-infinity where the sheet passes an end;
    the exact fraction, linear, kinks there). The jump's size is Q's at the height Y^2 / (the strip's length) above the
    plate: the jump itself where the point lies on the plate, and C-infinity in X off it (the jump itself goes as
    sqrt(1 - X) at the trailing edge, so a point that passed its station kinked). Elsewhere, and for strips that lie in
    the plate's plane, the point's own. All Lorentzians of both ends are taken at once, along two more axes of the arrays.
    Where F is 1 (a point within the span, near the plate) this is the continuous plate exactly, with no core: a plate
    that lies on another sees the other's 2D wash, -1 / (pi c) per unit circulation, as its own.
    """
    X, Y, n1, n2, length, along, B, kappa, chord2, e2, c_n = _plate_coordinates(points, left, chord, frames, normals)
    I0, P, Q, q2, yq = _plate_kernels(X, Y)
    inv_r2 = 1 / (X**2 + Y**2 + 1e-30)
    E = (-1 - Y**2 * I0[1] - yq * I0[2], Y * I0[0])  # int g (x - X) / (zeta - x) = -1 + i Y I_0

    def lorentz(wr: Array, wi: Array, wi2: Array) -> tuple[Array, Array, Array, Array]:
        # The parts of D(w) + D(conj(w)) and D(w) - D(conj(w)), each as (re, im), of
        # D(w) = int g / ((zeta - x)(x - w)) = -2 / (zeta w (S + S_w)) (wi > 0: off the cut), as
        # -2 conj(zeta) (S_w + P - i Q) / (|zeta|^2 w ((S_w + P)^2 + Q^2)): the mean of both sides on the plate, where Q
        # changes sign (the denominator is (S_w + S)(S_w + conj(S)), both of real part > 0). S_w = sqrt(q) / |w|, with
        # q = conj(w) (w - 1) = re_z + i wi: the root's larger part is sqrt((|q| + |re_z|) / 2), and the other is wi over
        # twice it, free of cancellation (both forms agree, with their derivatives, where re_z changes sign). Returns
        # Ar = Re S_w + P, Si = Im S_w and the denominator dr + i di. The numerator at w is (A + Bi) + i (C + Di), with
        # A, C = X Ar - yq, -X Q - Y Ar and Bi, Di = Y Si, X Si; so with U = Si dr - Ar di, V = Ar dr + Si di and
        # f = -4 / (|zeta|^2 (dr^2 + di^2)): D+ + D- = f (X V - yq dr, -Y V - X Q dr) and D+ - D- = f (Y U - X Q di,
        # X U + yq di), in which only U, V, dr and di depend on w. (wi2 = wi^2; wr may lack the nodes' axis, so that its
        # own terms are taken once for all nodes.)
        re_z = wr * (wr - 1) + wi2
        ahead = re_z >= 0
        big = np.sqrt((np.sqrt(re_z**2 + wi2) + np.where(ahead, re_z, -re_z)) / 2)
        other = wi / (2 * big)
        inv_w = 1 / np.sqrt(wr**2 + wi2)
        Sr, Si = np.where(ahead, big, other) * inv_w, np.where(ahead, other, big) * inv_w
        # At conj(w), S_w is conj(S_w): the numerator's parts odd in (wi, Si) (Bi, Di) change sign, and so does the
        # denominator's imaginary part, not its size
        Ar = Sr + P
        br, bi = Ar**2 - Si**2 + q2, 2 * Ar * Si
        return Ar, Si, wr * br - wi * bi, wr * bi + wi * br

    # Both ends at once (the first axis: the left end, then the right), and all their Lorentzians at once (an axis before
    # it: the node at l = 0, then the `_END_NODES` nodes; mu's parts at X on their own, with an axis of their two widths)
    n = _END_NODES
    half = onp.array([[0.5], [-0.5]])
    u = along - onp.array([[0.0], [1.0]]) * length
    Q0 = u**2 + B + 1e-30
    s0 = np.sqrt(Q0)
    F_X = np.sum(half * u / s0, axis=0)
    m = (u * c_n) ** 2 / chord2 + B + 1e-30  # min Q on the leg's line: the squared distance from the side edge's line
    # The least Q on the chord: m + chord^2 d^2, d the distance from the chord of the station x1 = X + xi0 where the
    # side edge's line passes closest, taken as d^2 e^(-sigma0^2 / d^2) (sigma0^2 = m / chord^2, the scale of Q there):
    # C-infinity, 0 on the chord, and at least 1 / 1.5 of the least Q
    x1 = X + u * kappa / chord2
    o = np.where(x1 < 0.5, -x1, x1 - 1)  # (Its kink at x1 = 1 / 2 lies where o < 0, on the chord: masked below)
    o2 = chord2 * np.where(o > 0, o, 1.0) ** 2
    off = np.where(o > 0, o2 * np.exp(-m / o2), 0.0)
    m_c = m + off
    M = (u + kappa * X) ** 2 + (c_n * X) ** 2 + (u - kappa * (1 - X)) ** 2 + (c_n * (1 - X)) ** 2 + 2 * B + Q0
    L = 0.5 * np.log(M / m_c)  # ln sqrt(M / m_c), > 0
    h = (L + np.sqrt(L**2 + 8 * onp.pi**2 * n / 3)) / (2 * n)  # n h = L + 2 T, with T = pi^2 / (3 h)
    l_lo = np.sqrt(m_c) * np.exp(-(onp.pi**2) / (3 * h))
    # The nodes l and their weights W: at l = 0 (weight l_lo), then midpoints in ln l, spaced h
    node = onp.concatenate([[0.0], onp.ones(n)])[:, None, None]
    l = node * l_lo * np.exp(onp.concatenate([[0.0], onp.arange(n) + 0.5])[:, None, None] * h)
    W = node * h * l + (1 - node) * l_lo
    tail = 1 / (l_lo * np.exp(n * h))  # int dl / (Q + l^2) beyond the last node, to its leading order
    l2 = l**2
    inv_q = 1 / (Q0 + l2)
    # The weights' scale, making the rule exact for 1 / sqrt(Q_s), Q_s = Q0 + off within [m_c, M]: Q0 itself where the
    # side edge's nearest station is on the chord (so that where the point lies on that edge's line, u = 0, t'(0)'s part
    # that grows as 1 / |Y| cancels exactly against the Lorentzians')
    Q_s = Q0 + off
    scale = (1 / np.sqrt(Q_s) - (2 / onp.pi) * tail) / np.sum(W / (Q_s + l2), axis=0)
    xi0, a = u * kappa / chord2, u * c_n**2 / chord2
    sigma2 = (m + l2) / chord2
    sigma = np.sqrt(sigma2)
    XQ = X * Q
    Ar, Si, dr, di = lorentz(X + xi0, sigma, sigma2)
    # (u - kappa xi) / (chord^2 (x - w)(x - conj(w))) in partial fractions: with a = u - kappa xi0,
    # (a / (2 i sigma)) (D+ - D-) - (kappa / 2) (D+ + D-), over chord^2; |a| / sigma <= c_n. Its factors that are the
    # same for all nodes (of f, of the numerator, a, kappa and the weights' scale) are taken after the sums over the nodes
    W_d = W / (dr**2 + di**2)
    W_s = W_d / sigma
    U, V = np.sum(W_s * (Si * dr - Ar * di), axis=0), np.sum(W_d * (Ar * dr + Si * di), axis=0)
    s_dr, s_di = np.sum(W_d * dr, axis=0), np.sum(W_s * di, axis=0)
    of_end = half * scale * (-4 * inv_r2) / chord2
    g, kh = a / 2, kappa / 2
    Kr = np.sum(of_end * (g * (X * U + yq * s_di) - kh * (X * V - yq * s_dr)), axis=0)
    Ki = np.sum(of_end * (kh * (Y * V + XQ * s_dr) - g * (Y * U - XQ * s_di)), axis=0)
    # The rule's t and slope at X (with the tail beyond the last node, (u - kappa xi) (2 / pi) / l), less the exact ones
    tl = (2 / onp.pi) * tail
    W_q = W * inv_q
    S0, S2 = np.sum(W_q, axis=0), np.sum(W_q * inv_q, axis=0)
    c0 = u / s0 - u * (scale * S0 + tl)
    c1 = -kappa * B / (Q0 * s0) - kappa * (scale * (2 * u**2 * S2 - S0) - tl)
    # ... times the fields of mu = 2 m(rho) - m(sqrt(2) rho) and of xi mu, with m(w) = w^2 / (xi^2 + w^2), rho^2 = Q0 /
    # chord^2 the scale of t at X: 1 and slope 0 at X (xi mu: 0 and slope 1), and their tails 2 rho^4 / xi^4 (2 rho^4 / xi^3),
    # so that where X lies off the chord and Q0 below the rule's range, their part on the chord falls as (Q0 / m_c)^2.
    # The fields of m(w) and xi m(w): (w / 2 i) (D(X + i w) - D(X - i w)) and (w^2 / 2) (D(X + i w) + D(X - i w))
    w2 = onp.array([1.0, 2.0])[:, None, None] * (Q0 / chord2)
    w = onp.array([1.0, 2**0.5])[:, None, None] * (s0 / np.sqrt(chord2))
    Ar, Si, dr, di = lorentz(X, w, w2)
    f = onp.array([2.0, -1.0])[:, None, None] * (-2 * inv_r2) / (dr**2 + di**2)  # (half of lorentz' f, by mu's sum)
    wf = w * f
    A1, A2 = np.sum(wf * (Si * dr - Ar * di), axis=0), np.sum(wf * di, axis=0)  # (Of U = Si dr - Ar di, V = Ar dr + Si di)
    B1, B2 = np.sum(w * wf * (Ar * dr + Si * di), axis=0), np.sum(w * wf * dr, axis=0)
    mu = [X * A1 + yq * A2, XQ * A2 - Y * A1]
    lam = [X * B1 - yq * B2, -(Y * B1 + XQ * B2)]
    Lr = np.sum(half * (c0 * mu[0] + c1 * lam[0] + tl * (u * I0[0] - kappa * E[0])), axis=0)
    Li = np.sum(half * (c0 * mu[1] + c1 * lam[1] + tl * (u * (Y * I0[1] + Q * I0[2]) - kappa * E[1])), axis=0)
    # The sheet's chordwise jump, by the strip's fraction on each side of the plate's plane
    Q_jump = Q if ends is None else _sheet_jump(X, Y, Q, e2, c_n, ends)
    # K = F_X I_0 + the slope's part + the Lorentzians' rest; u - i v = -i K / (2 pi c): u = Im K / (2 pi c),
    # v = Re K / (2 pi c)
    re = Lr + Kr
    im = F_X * (Q_jump - Q) * I0[2] + Li + Ki
    return (n2 * re + n1 * im) / (2 * onp.pi * c_n)


def _plate_coordinates(points: list[Array], left: list[Array], chord: Array, frames: list[Array], normals: list[Array]) -> tuple:
    """
    Of each pair of a point and a plate, for `_plate_wash` and `_plate_wash_far`: the point's station X and height Y in
    the plate's chords, the normal's components n1, n2 along the chord and normal to the plate, the leg's length, the
    point's distance along the leg from its left end at station X's line, B = (c Y)^2, kappa = chord s_x, chord^2, and
    the plate's normal e2 and chord c_n (`_plate_frames`).
    """
    d, s, e1, e2, c_n = frames[0:3], frames[3:6], frames[6:9], frames[9:12], frames[12]  # (`_plate_frames`, per pair)
    r = [p - l for p, l in zip(points, left)]  # From the leg's left end
    r_le = r[0] + 0.25 * chord  # (And along x from the leading edge)
    X = (r_le * e1[0] + r[1] * e1[1] + r[2] * e1[2]) / c_n
    Y = (r_le * e2[0] + r[1] * e2[1] + r[2] * e2[2]) / c_n
    n1 = normals[0] * e1[0] + normals[1] * e1[1] + normals[2] * e1[2]
    n2 = normals[0] * e2[0] + normals[1] * e2[1] + normals[2] * e2[2]
    length = d[0] * s[0] + d[1] * s[1] + d[2] * s[2]
    # Along the leg, from its left and right ends: of the point at the line of station X
    along = (r_le - chord * X) * s[0] + r[1] * s[1] + r[2] * s[2]
    B = (c_n * Y) ** 2  # The squared distance from the line of station X
    kappa = chord * s[0]
    chord2 = c_n**2 + kappa**2
    return X, Y, n1, n2, length, along, B, kappa, chord2, e2, c_n


def _sheet_jump(X: Array, Y: Array, Q: Array, e2: list[Array], c_n: Array, ends: list[list[Array]]) -> Array:
    """
    Q of `_plate_kernels` with the sheet's chordwise jump taken by the strip's fraction on each side of the plate's plane
    (`_plate_wash`), for points whose strips' ends are `ends` (the vectors from each point to them).
    """
    y1, y2 = [Y + (o[0] * e2[0] + o[1] * e2[1] + o[2] * e2[2]) / c_n for o in ends]
    across = y1 * y2 < 0
    dy = np.where(across, y2 - y1, 1.0)
    mean_side = dy / np.abs(dy) * (1 - 2 * _flat_step(-y1 / dy))
    # Q's jump at the plate is +-sqrt((1 - X) / X) (pi g / 2), within the chord only: it becomes the strip's mean side.
    # Its size is Q's from above at the height t = Y^2 / |dy| over the plate, the strip's own scale: the jump itself
    # where the point lies on the plate (so that its side's flip cancels Q's), with no slope across it (dt / dY = 0), and
    # C-infinity in X off it (the jump itself, as sqrt(1 - X) at the trailing edge, kinked where a point crossed its
    # station). Q from above as in `_plate_kernels`, each form where it is free of cancellation
    t = Y**2 / np.abs(dy)
    r1t = np.sqrt(X**2 + t**2 + 1e-30)
    r12t, re_t = r1t * np.sqrt((X - 1) ** 2 + t**2), X * (X - 1) + t**2
    ahead = re_t >= 0
    N_t, M_t = np.where(ahead, r12t + re_t, 1.0), np.where(ahead, 1.0, r12t - re_t)
    jump = np.where(ahead, t / (r1t * np.sqrt(2 * N_t + 1e-30)), np.sqrt(M_t / 2) / r1t)
    side = np.where(Y == 0, 0.0, Y / np.where(Y == 0, 1.0, np.abs(Y)))
    return np.where(across, Q + jump * (mean_side - side), Q)


def _gauss_rule(K: int) -> tuple[onp.ndarray, onp.ndarray]:
    """
    Nodes x and weights w (adding up to 1) of the K-point Gauss rule of Birnbaum's load g(x) = (2 / pi) sqrt((1 - x) / x)
    on the chord, 0 to 1: with t = 2 x - 1, the weight sqrt((1 - t) / (1 + t)) of Chebyshev's polynomials of the fourth
    kind, whose zeros are cos(2 j pi / (2 K + 1)). Exact for polynomials of degree 2 K - 1; K = 1 is the quarter chord.
    """
    theta = 2 * onp.arange(1, K + 1) * onp.pi / (2 * K + 1)
    return onp.cos(theta / 2) ** 2, 4 / (2 * K + 1) * onp.sin(theta / 2) ** 2


_FAR_NODES = 2 * (_END_NODES + 1)  # The most nodes of `_plate_wash_far`'s rule: as many as `_plate_wash`'s Lorentzians
_RHO_FAR = onp.finfo(float).eps ** (-1 / (2 * _FAR_NODES))  # The ellipse beyond which that rule reaches rounding


def _singularities(X: Array, Y: Array, along: Array, length: Array, B: Array, kappa: Array, chord2: Array, c_n: Array) -> list[tuple[Array, Array]]:
    """
    Of pairs of a point and a plate (`_plate_coordinates`), the singularities of `_plate_wash_far`'s integrand along the
    chord, as (real, imaginary) parts of x: the pole at X + i Y, and a branch point of each end's sqrt(Q) (Q, a quadratic
    in x, is 0 there; the other is its conjugate).
    """
    out = [(X, Y)]
    for e in (0.0, 1.0):
        u = along - e * length
        out.append((X + u * kappa / chord2, np.sqrt(c_n**2 * u**2 + chord2 * B + 1e-30) / chord2))
    return out


def _bernstein(sr: ArrayLike, si: ArrayLike, scale: float = 1.0) -> Array:
    """
    The parameter rho of the ellipse with foci 0 and 1 (the chord's ends) through sr + i si, moved to `scale` times its
    distance from the chord's middle: a + sqrt(a^2 - 1), a the sum of the distances from both foci (with floors, so that
    its derivatives stay finite on the chord). The K-point Gauss rule's error for a function analytic within it falls as
    rho^(-2 K).
    """
    sr, si = 0.5 + scale * (sr - 0.5), scale * si
    a = np.sqrt(sr**2 + si**2 + 1e-30) + np.sqrt((sr - 1) ** 2 + si**2 + 1e-30)
    return a + np.sqrt(a**2 - 1 + 1e-30)


def _far_weight(singularities: list[tuple[Array, Array]]) -> Array:
    """
    How far `_plate_wash_far` takes the field over from `_plate_wash`, from 0 to 1: 1 where every singularity lies beyond
    the ellipse `_RHO_FAR` (where the rule of `_FAR_NODES` reaches rounding), 0 where one lies within half of it, and
    C-infinity between (`_flat_step`, in ln rho, of each singularity, multiplied).
    """
    w = 1.0
    for sr, si in singularities:
        w = w * _flat_step(np.log(_bernstein(sr, si) / _RHO_FAR) / onp.log(2) + 1)
    return w


def _far_pairs(points: Array, left: Array, right: Array, chord: Array, rows: onp.ndarray, columns: onp.ndarray, n_c: int) -> onp.ndarray:
    """
    Of each pair of a strip (its n_c points, `rows` of `points`, in turn) and a plate (`columns` of the plates' `left`,
    `right` and `chord`), the form that its points take, a structure, held (`np._dispatch.hold()`): K >= 1, the K-point
    rule of `_plate_wash_far` alone, where `_far_weight` is 1 at every point with each singularity at half its distance,
    and K the least count whose rule reaches rounding there ((2 K) ln rho >= -ln(eps)); 0, `_plate_wash` alone, where
    that weight is 0 at every point with each singularity at twice its distance; -1 elsewhere, both, by `_far_weight`.
    So a solve may move each pair to half or twice its distance with the same result as the formula (the blend of both
    forms by `_far_weight`, which every library computes). So may a call of `jax.jit(np.hold_at(f, *reference))` at another
    design than its reference, where the structure is held as in an `Opti` at its initial guess. The `Opti` warns after a
    solve where the held form would miss the formula by more than the solver's tolerance (`_TOLERANCE` of
    `Opti.solve()`), with the rule's error taken as rho^(-2 K), as above: of a pair held far, by its own K; of one held
    near, the part `_far_weight` x rho^(-2 `_FAR_NODES`) that the formula has of the far form. Below that, no result can
    show it. Of arrays that no solve or call moves (numbers, tensors), at their own distance.
    Without values (a bare symbol of CasADi): the formula, -1.
    """
    moves = np.library_of((points, left, right, chord)) == "unsolved" or is_at_reference()
    near_scale, far_scale = (2.0, 0.5) if moves else (1.0, 1.0)

    def at(points, left, right, chord) -> list:
        frames = _plate_frames(left, right, chord)
        X, Y, _, _, length, along, B, kappa, chord2, _, c_n = _plate_coordinates(
            [points[rows, c] for c in range(3)], [left[columns, c] for c in range(3)], chord[columns], [x[columns] for x in frames], [0.0] * 3
        )
        return _singularities(X, Y, along, length, B, kappa, chord2, c_n)

    def per_pair(x: onp.ndarray) -> onp.ndarray:
        return onp.reshape(x, (-1, n_c))

    def ellipse(s: list, scale: float) -> onp.ndarray:  # Of the nearest singularity, per point
        return onp.min([onp.asarray(_bernstein(sr, si, scale), dtype=float) for sr, si in s], axis=0)

    def far(rho: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:  # Whether far, and the K, per pair
        K = onp.ceil(-onp.log(onp.finfo(float).eps) / (2 * onp.log(onp.fmax(rho, _RHO_FAR))))
        return onp.all(per_pair(rho >= _RHO_FAR), axis=1), onp.max(per_pair(K), axis=1).astype(int)

    def near(rho: onp.ndarray) -> onp.ndarray:
        return onp.all(per_pair(rho <= _RHO_FAR / 2), axis=1)

    def decide(*values) -> onp.ndarray:
        if any(np.library_of(v) is not None for v in values):
            return onp.full(len(rows) // n_c, -1)
        s = at(*values)
        rho = ellipse(s, far_scale)
        is_far, K = far(rho)
        return onp.where(is_far, K, onp.where(near(rho if near_scale == far_scale else ellipse(s, near_scale)), 0, -1))

    def same(held: onp.ndarray, new: onp.ndarray, *values) -> bool:
        from aerosandbox.optimization.opti import _TOLERANCE

        s = at(*values)
        rho, K = ellipse(s, 1.0), onp.repeat(held, n_c)  # Per point
        near_error = onp.asarray(_far_weight(s), dtype=float) * rho ** (-2.0 * _FAR_NODES)
        error = onp.where(K > 0, rho ** (-2.0 * onp.maximum(K, 1)), onp.where(K == 0, near_error, 0.0))
        return bool(onp.all(error <= _TOLERANCE))

    return hold(
        decide, points, left, right, chord, same=same,
        message="which pairs of a strip and another wing's plate in AeroBuildup's wake are far apart, for a Gauss rule exact to rounding",
    )


def _plate_wash_far(
    points: list[Array], left: list[Array], chord: Array, frames: list[Array], normals: list[Array], ends: list[list[Array]] | None, K: int,
    used: Array | None = None,
) -> Array:
    """
    `_plate_wash` of pairs far apart: the same integral, int g(x) F(x) / (zeta - x) dx along the chord (with the 2D line
    field 1 / (zeta - x) and the end factor F), by the K-point Gauss rule of g (`_gauss_rule`), with the sheet's chordwise
    jump as there. Its error falls as rho^(-2 K) with the ellipse rho of the integrand's nearest singularity
    (`_bernstein`), so it is exact to rounding where (2 K) ln rho >= -ln(eps) (`_far_pairs`), and C-infinity everywhere.
    Where `used` is False, a point far above the plate stands in for the pair (finite, with its derivatives), whose value
    a weight of 0 then takes away.
    """
    X, Y, n1, n2, length, along, B, kappa, _, e2, c_n = _plate_coordinates(points, left, chord, frames, normals)
    if used is not None:
        Y = np.where(used, Y, 1e3)
        B = (c_n * Y) ** 2
    x, w = _gauss_rule(K)
    # Along an axis of the nodes (and one of both ends before it, for F)
    xi = tall(x) - wide(X)
    u = onp.reshape([0.0, 1.0], (2, 1, 1)) * np.reshape(length, (1, 1, -1))
    u = np.reshape(along, (1, 1, -1)) - u
    a = u - kappa * xi
    t = a / np.sqrt(a**2 + (c_n * xi) ** 2 + B + 1e-30)  # Q = chord^2 xi^2 - 2 u kappa xi + u^2 + B, as a sum of squares
    F = np.sum(onp.reshape([0.5, -0.5], (2, 1, 1)) * t, axis=0)
    dx = -xi
    wF = tall(w) * F / (dx**2 + wide(Y) ** 2 + 1e-30)
    re = np.sum(wF * dx, axis=0)
    im = -Y * np.sum(wF, axis=0)
    if ends is not None:  # F_X (Q_jump - Q) times I_0's part in Q, as in `_plate_wash`
        I0, _, Q, _, _ = _plate_kernels(X, Y)
        u = along - onp.array([[0.0], [1.0]]) * length
        F_X = np.sum(onp.array([[0.5], [-0.5]]) * u / np.sqrt(u**2 + B + 1e-30), axis=0)
        im = im + F_X * (_sheet_jump(X, Y, Q, e2, c_n, ends) - Q) * I0[2]
    return (n2 * re + n1 * im) / (2 * onp.pi * c_n)


def _stacked(rows: tuple[Array, Array, Array, Array], columns: tuple[Array, Array, Array, Array], apart: onp.ndarray) -> Array:
    """
    How far the bound leg of panel j (columns) lies on that of panel or strip i (rows) as a second sheet in its chordwise
    near field, from 0 to 1: how far `_Wake` treats them as one plate, in which the 2D field of j's bound vortex at i
    (`_line_velocity`) is i's own 2D term. `rows` and `columns`: the legs' left and right ends, their middles and chords.

    Why: at i's 3/4-chord point, the bound vortex of a parallel sheet j a distance h off i's line, over the same span,
    gives its own bound vortex's 2D wash times 1 / (1 + 4 h^2 / c^2). As h goes to 0 (two fins side by side, the halves of
    a V near 90 degrees, stacked wings), j's sheet duplicates i's own 2D term: the lifting-line matrix then has a mode,
    the difference of both sheets' loads, whose eigenvalue goes as h^2, while the 3D factors of each wing force it at
    O(1), so the loads grew as c^2 / h^2 (to 1e26 N). Coincident thin plates are one plate: their total load is
    defined (Weissinger's, and a vortex lattice's), the split between them is not. `_Wake` keeps the total and sets the
    split by each sheet's own 2D term (as Prandtl's lifting line has it), which keeps the matrix regular.

    The weight is the product of:
    - along the span: j covers i. With q the sum of the squared distances, in the y-z plane, between the ends of j and
      the same ends of i (or the other ends, for a sheet drawn the other way, such as the left half of a V), in
      half-widths of i, `_flat_step(1 - q / 2)` is 1 where both ends lie on i's and 0 from q = 2 on: for panels side by
      side (q >= 4), a panel across another (a fin on a tail, whatever their sweeps), and two panels that share an end
      at an angle under 139 degrees (q = 16 sin^2 of half the angle between them; a V up to 69 degrees of dihedral).
    - across the span: `_flat_step(1 - d^2 / c^2)`, with d the distance of j's middle from i's line (in the y-z plane,
      and the stagger along x) and c the mean chord of both: 1 where the sheets coincide, flat there to all orders, and
      0 from one chord on. The chord is the scale of the near field of a bound vortex (the factor above is 1 / 5 at
      h = c, and falls as the far field that a lifting line resolves); a change that is exactly 0 for sheets apart, and
      not where they coincide, needs some such scale, since an analytic one that is 0 on an open set of geometries is 0
      everywhere.
    Pairs with `apart` = 0 (within one side of one wing, bridges) are 0.
    """
    left, right, middles, chord = rows
    left_j, right_j, middles_j, chord_j = columns
    s = right - left
    # Along the span in the y-z plane (where sheets lie on each other or cross; a fin across a swept tail projects to a
    # point there, whatever their sweeps)
    width2 = s[:, 1] ** 2 + s[:, 2] ** 2 + 1.0 * ~onp.any(apart, axis=1) + 1e-30  # (A bridge, with no width and no pairs, takes 1)
    # Squared distances in the y-z plane between the ends of j and those of i, in half-widths of i
    apart2 = lambda a, b: ((wide(a[:, 1]) - tall(b[:, 1])) ** 2 + (wide(a[:, 2]) - tall(b[:, 2])) ** 2) / tall(width2 / 4)
    same = _flat_step(1 - (apart2(left_j, left) + apart2(right_j, right)) / 2)
    swapped = _flat_step(1 - (apart2(left_j, right) + apart2(right_j, left)) / 2)
    covers = 1 - (1 - same) * (1 - swapped)
    d = [wide(middles_j[:, c]) - tall(middles[:, c]) for c in range(3)]
    d2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2  # (With the stagger along x)
    d_along = (d[1] * tall(s[:, 1]) + d[2] * tall(s[:, 2])) ** 2 / tall(width2)
    mean_chord = (tall(chord) + wide(chord_j)) / 2
    near = _flat_step(1 - (d2 - d_along) / mean_chord**2)
    return covers * near * apart


def _sections_of(pn: "_WingPanels") -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """
    Where a wing's panels and vertices lie along it, for `_near_trailing`: the section of each panel, and the first and last
    section that each vertex bounds, numbered along the wing by its sections with a span (a step in the chord belongs to
    the next). Of panels not split by sections (`_WingPanels.n_splits`) all are in one; a bridge's vertices bound all.
    """
    n_v = pn.D.shape[0]
    if not pn.n_splits:
        return onp.zeros(pn.n), onp.zeros(n_v), onp.zeros(n_v)
    of = onp.array([i for i, _ in pn.vertex_section[1:]], dtype=float)  # (The cross-section that starts its section)
    spanned = onp.unique(of[onp.array([v is not None for _, v in pn.vertex_section[1:]], dtype=bool)])
    rank = onp.sum(wide(spanned) < tall(of), axis=1) * 1.0
    first = onp.concatenate([rank[:1], rank])  # (The root starts the first section)
    last = onp.concatenate([first[1:], first[-1:]])
    sides = 1 if pn.bridge_row is None else 2
    rest = n_v - sides * len(first)
    panel = onp.concatenate([onp.tile(rank, sides), onp.full(pn.n - sides * len(rank), rank[0])])
    return panel, onp.concatenate([onp.tile(first, sides), onp.full(rest, first.min())]), onp.concatenate([onp.tile(last, sides), onp.full(rest, last.max())])


def _near_trailing(
    panels: list["_WingPanels"], members: list[int], S_R: onp.ndarray | None, rows_of: onp.ndarray, points: Array,
    normals: Array, spread: Scalar, floor2: Scalar, trailing: Array, trefftz: bool = False, among: onp.ndarray | None = None,
    chained: list[tuple[int, int, Scalar]] | tuple = (),
) -> Array | float:
    """
    For the Weissinger solve of a group (`_Wake`), the change of `trailing` (`_trailing_velocity` at the rows' 3/4-chord
    `points`, x the group's vertices) where a trailing vortex of another wing, of the other side, or of a section of the
    same side that does not touch the row's (a wing folded back over itself, `_sections_of`), lies nearer a row's
    point than the row's ends do, in the y-z plane, by the weight `_flat_step(1 - r^2 / r_left^2) _flat_step(1 - r^2 /
    r_right^2)` (r, r_left, r_right: the distances of the vertex and of the row's ends from the point): to the trailing
    sheets of a load linear between the panels' middles (`_WingPanels.sheet_a`, `sheet_b`), their 2D wash averaged over
    the row's width, its ends spread over `spread`, times the fraction of a semi-infinite vortex seen at the point, as
    section 3 takes them. The weight is 0, with all its derivatives, from the nearer of the row's ends on, where the
    vertices of an aligned lattice, or of a wing's other side, lie: those keep the line, and 0 is returned where no
    vortex is near.
    `S_R`: of a symmetric group, the rows of the right sides among its panels (None: all). With `trefftz`, of the wash in
    the Trefftz plane (section 2, `trailing` of infinite vortices at the vertices): the fraction is 1 there. `among`: the
    pairs of rows and vertices to take (None: all), besides those of sections apart.
    `chained`: (a, b, w) of the members a, b chained by w (`WingStrips._pair_halves`): by w, one wing, whose side's own
    vortices keep the line as within one wing (a wing folded back over itself, as a joined wing near its common tip or a
    winglet past vertical, then is the same drawn as one Wing or as two).
    """
    on_rows = (lambda x: S_R @ x) if S_R is not None else (lambda x: x)
    joined = lambda key: np.concatenate([getattr(panels[i], key) for i in members])
    left, right, is_bridge = on_rows(joined("left")), on_rows(joined("right")), on_rows(joined("is_bridge"))
    vertices = joined("vertices")
    side = lambda pn: onp.concatenate([onp.ones((pn.n + 1) // 2), -onp.ones((pn.n + 1) // 2)]) if pn.bridge_row is not None else onp.ones(pn.D.shape[0])
    vertex_sides = onp.concatenate([side(panels[i]) for i in members])
    vertex_of = onp.concatenate([onp.full(panels[i].D.shape[0], m) for m, i in enumerate(members)])
    row_sides = onp.ones(len(rows_of)) if S_R is not None else onp.concatenate([_panel_sides(panels[i]) for i in members])
    # Of the same wing and side, the vertices of sections that do not touch the row's: a wing that folds back over itself
    # (a C-wing's top part over its main wing), which takes them as a wing of its own (and as Wings chained, whose members
    # that touch keep the line, below)
    sections = [_sections_of(panels[i]) for i in members]
    row_section = on_rows(onp.concatenate([s[0] for s in sections]))
    first, last = (onp.concatenate([s[c] for s in sections]) for c in (1, 2))
    apart = (wide(first) - tall(row_section) >= 2) | (tall(row_section) - wide(last) >= 2)
    other = (tall(rows_of) != wide(vertex_of)) | (tall(row_sides) != wide(vertex_sides))
    apart = apart & ~other
    if among is not None:
        other = other & among
    other = other | apart
    if not onp.any(other):
        return 0.0
    yz = onp.array([0.0, 1.0, 1.0])
    span = (right - left) * yz
    width2 = np.sum(span**2, axis=1) + is_bridge  # (A bridge has no width: it takes 1, and no weight)
    r2 = (wide(vertices[:, 1]) - tall(points[:, 1])) ** 2 + (wide(vertices[:, 2]) - tall(points[:, 2])) ** 2
    ends2 = [tall((end[:, 1] - points[:, 1]) ** 2 + (end[:, 2] - points[:, 2]) ** 2 + is_bridge) for end in (left, right)]
    weight = _flat_step(1 - r2 / ends2[0]) * _flat_step(1 - r2 / ends2[1]) * other * tall(1 - is_bridge)
    same_side = tall(row_sides) == wide(vertex_sides)
    for a, b, w in chained:
        pair = ((tall(rows_of) == a) & (wide(vertex_of) == b)) | ((tall(rows_of) == b) & (wide(vertex_of) == a))
        weight = weight * (1 - w * (pair & same_side))
    if _is_zero_here(weight):
        return 0.0
    width = width2**0.5
    direction = span / tall(width)
    ramp = 0.5 * spread * direction
    # Of the pieces of the vertices' sheets (`_WingPanels.pieces`, only of wings on one side), then put together per vertex
    n_q, n_v = np.shape(left)[0], len(vertex_of)
    starts = onp.cumsum([0] + [panels[i].D.shape[0] for i in members])
    to_vertices = np.concatenate(
        [
            np.concatenate([onp.zeros((n, starts[m])), p, onp.zeros((n, n_v - starts[m + 1]))], axis=1)
            for m, (p, n) in enumerate((pn.pieces, np.shape(pn.pieces)[0]) if pn.pieces is not None else (onp.eye(pn.D.shape[0]), pn.D.shape[0]) for pn in (panels[i] for i in members))
        ],
        axis=0,
    )
    piece_of = onp.concatenate([onp.full(pn.D.shape[0] if pn.pieces is None else np.shape(pn.pieces)[0], m) for m, pn in enumerate(panels[i] for i in members)])
    piece_sides = onp.concatenate([side(pn) if pn.pieces is None else onp.ones(np.shape(pn.pieces)[0]) for pn in (panels[i] for i in members)])
    piece_vertex = onp.concatenate(
        [starts[m] + (onp.arange(pn.D.shape[0]) if pn.pieces is None else pn.piece_vertices) for m, pn in enumerate(panels[i] for i in members)]
    )
    pieces_near = (tall(rows_of) != wide(piece_of)) | (tall(row_sides) != wide(piece_sides)) | apart[:, piece_vertex]
    if np.library_of(weight) is None:  # Numbers: only the pairs of a row and a piece of a vertex it weighs (the rest is 0 times 0)
        pieces_near = pieces_near & ((weight != 0) @ (to_vertices != 0).T)
    rows, columns, place = _pairs(pieces_near)
    ln = _mean_ln_between_sheets(
        np.concatenate([right - ramp, left - ramp, joined("sheet_a")]),
        np.concatenate([right + ramp, left + ramp, joined("sheet_b")]),
        floor2,
        onp.concatenate([rows, n_q + rows]),
        2 * n_q + onp.concatenate([columns, columns]),
    )
    difference = _put_pairs(ln[: len(rows)] - ln[len(rows) :], place) @ to_vertices
    # The fraction of the semi-infinite vortex at the 3/4-chord point (twice it), with width / sqrt(12) as a fourth coordinate
    r = [tall(points[:, c]) - wide(vertices[:, c]) for c in range(3)]
    fraction = 2.0 if trefftz else 1 + r[0] * (r[0] ** 2 + r[1] ** 2 + r[2] ** 2 + tall(width2 / 12)) ** -0.5
    cosine = normals[:, 2] * direction[:, 1] - normals[:, 1] * direction[:, 2]
    sheets = difference * fraction * tall(cosine / width) / (4 * onp.pi)
    return weight * (sheets - trailing)


def _line_velocity(points: Array, left: Array, right: Array, normals: Array) -> Array:
    """
    Velocity at the points (rows), along their normals, of the infinite straight vortices (columns, unit circulation)
    through the bound legs of `_bound_velocity()`: (s x r) . n / (2 pi |r|^2), with r the distance of the point from the
    line, normal to it. The 2D field of a sheet's bound vortex, which `_Wake` moves where sheets lie on each other.
    """
    a = _differences(points, left)
    d = right - left
    s = d / tall(np.sum(d**2, axis=1) + 1e-30) ** 0.5  # (A bridge has no length: 0, also in float32)
    along = a[0] * wide(s[:, 0]) + a[1] * wide(s[:, 1]) + a[2] * wide(s[:, 2])
    r = [a[c] - along * wide(s[:, c]) for c in range(3)]
    sxr = [wide(s[:, 1]) * r[2] - wide(s[:, 2]) * r[1], wide(s[:, 2]) * r[0] - wide(s[:, 0]) * r[2], wide(s[:, 0]) * r[1] - wide(s[:, 1]) * r[0]]
    return sum(sxr[c] * tall(normals[:, c]) for c in range(3)) / (2 * np.pi * (r[0] ** 2 + r[1] ** 2 + r[2] ** 2 + 1e-16))


def _plate_potential(X: Array, Y: Array) -> tuple[Array, Array]:
    """
    L(zeta) = 2 / (1 + S) + ln(zeta (1 + S)^2), with S as in `_plate_kernels`, as (Re L, Im L), for Y > 0: an
    antiderivative of the plate's I_0 = 2 / (zeta (1 + S)) in zeta (dL / dzeta = I_0, from S^2 = 1 - 1 / zeta), so that
    the mean of the plate's field over a stretch of a line parallel to the plate is a difference of L. Off the plate
    (Y > 0), L is C-infinity; its arguments are taken by half angles, which are finite there.
    """
    r1 = (X**2 + Y**2) ** 0.5
    r2 = ((X - 1) ** 2 + Y**2) ** 0.5
    N = r1 * r2 + X * (X - 1) + Y**2
    P = (N / 2) ** 0.5 / r1
    Q = Y / (r1 * (2 * N) ** 0.5)
    m = (1 + P) ** 2 + Q**2  # |1 + S|^2
    re = 2 * (1 + P) / m + np.log(r1) + np.log(m)
    im = -2 * Q / m + 2 * np.arctan(Y / (r1 + X)) + 2 * np.arctan(Q / (1 + P))
    return re, im


def _near_bound(
    points: Array, normals: Array, columns: tuple[Array, Array, Array], rows: tuple[Array, Array, Array], pairs: onp.ndarray
) -> tuple[Array, Array, Array] | None:
    """
    For the Weissinger solve of a group (`_Wake`): where the bound leg of another panel j (`columns`: the legs' left and
    right ends and chords; of another wing or side, or of the same side folded back over the row) passes a row's
    3/4-chord point (`points`, with their `normals`; `rows`: the rows' own legs) nearer than the row's own bound leg does
    (c_i / 2, the distance of Weissinger's own 2D term), the concentrated vortex there is replaced, by the weight
    w = `_flat_step(1 - rho^2)`, by j's chordwise load as a flat plate (Birnbaum's, `_plate_kernels`). rho is the distance
    from the leg in units of c_i / 2: in the plane normal to it, and beyond its ends also along it (rounded within c_i / 2
    of them by `_hinge`), so that a point beyond a leg's end keeps the leg as it is (the chord's step of a wing).

    The plate is received over the row's rear half (the mean of its field over [c_i / 2, c_i], centred on the 3/4-chord
    point, by `_plate_potential`: for a linear wash it is the value at the point, as Weissinger's is), with the gap
    across j's plane widened to (Y^2 + e^2)^(1/2), e = (c_i / 2) (1 - rho^2) the depth inside. So the field is that of
    the sheet, bounded at any stagger and gap (the concentrated vortex's wash grows as 1 / rho, sheet27's N1a), and
    C-infinity also where the sheets pass through each other (the mutual wash of two thin sheets has a kink across them,
    |Y|, `_plate_kernels`; with e > 0 wherever w > 0 there is none). Where w = 0 (rho >= 1: the other panels of a
    straight wing, whose quarter-chord line is the row's own, aligned lattices, two sheets that coincide, a V at any
    angle) the line stays, bit for bit, and w is flat there with all its derivatives, which also covers e's going to 0
    (polynomially) at rho = 1.

    Returns, for (rows x columns), (w, the plate's 2D field along the normals, the end factor of j's leg at the point at
    the same widened distance), or None where no leg is that near.
    """
    left, right, chord = columns
    frames = _plate_frames(left, right, chord)
    s, e1, e2, c_n = frames[3:6], frames[6:9], frames[9:12], wide(frames[12])
    radius = tall(_plate_frames(*rows)[12] / 2)
    r = [tall(points[:, c]) - wide(left[:, c]) for c in range(3)]
    along_chord = sum(r[c] * wide(e1[c]) for c in range(3))  # From j's leg, along its chord and across its plane
    across = sum(r[c] * wide(e2[c]) for c in range(3))
    # The distance from j's leg (the segment: beyond its ends, also the distance along it, rounded within c_i / 2 of
    # them by `_hinge`), so that a point beyond the leg's end, off its line, keeps the leg as it is
    length = sum(wide((right[:, c] - left[:, c]) * s[c]) for c in range(3))
    along = sum(r[c] * wide(s[c]) for c in range(3))
    beyond = _hinge(-along, radius) ** 2 + _hinge(along - length, radius) ** 2
    rho2 = (along_chord**2 + across**2 + beyond) / radius**2
    weight = _flat_step(1 - rho2) * pairs
    if _is_zero_here(weight):
        return None
    inside = weight > 0
    depth2 = np.where(inside, radius**2 * (1 - rho2) ** 2, radius**2)  # (Elsewhere a stand-in, finite: w is 0 there)
    gap = (across**2 + depth2) ** 0.5
    # In chords of j (normal to its leg), from its leading edge; the row's rear half is X +- delta
    X, Y = along_chord / c_n + 0.25, gap / c_n
    delta = tall(rows[2]) / wide(chord) / 4
    upper, lower = _plate_potential(X + delta, Y), _plate_potential(X - delta, Y)
    K = [(upper[c] - lower[c]) / (2 * delta) for c in range(2)]
    n1 = sum(tall(normals[:, c]) * wide(e1[c]) for c in range(3))
    n2 = sum(tall(normals[:, c]) * wide(e2[c]) for c in range(3))
    # The chordwise velocity is odd across j's plane: of the side the point is on
    plate = (n2 * K[0] + n1 * K[1] * across / gap) / (2 * onp.pi * c_n)
    # The end factor (cos a - cos b) / 2 of j's leg at the point, at the widened distance
    B = along_chord**2 + gap**2
    F = (along / (along**2 + B) ** 0.5 - (along - length) / ((along - length) ** 2 + B) ** 0.5) / 2
    return weight, plate, F


def _regularized(M: Array, N: Array) -> Array:
    """
    M plus 1e-9 times the diagonal of N (each panel's influence on itself). The equal or opposite loads of a symmetric wing
    whose halves lie on each other (a V at 90 degrees of dihedral) have no unique solution without it; it changes others
    by about 1e-9 of their size. Every solve has it, row by row, so that a wing drawn from tip to tip, solved whole, gives
    the same as drawn symmetric, and wings apart give the same in one solve as each alone.
    """
    return M + 1e-9 * N * np.eye(np.shape(N)[0])


def _least_squares(M: Array, Q: Array, e: Array, e_Q: Array, between: onp.ndarray, own: Array, scale: Scalar) -> Array:
    """
    The loads x of a system M x = e with narrow panels between their own equation and the interpolation from their
    neighbours (`_Wake`): of each, M's row is the interpolation times 1 - own, and Q's (with e_Q) its own equation times
    own. Both rows of each such panel are solved in least squares, with the other rows exact: by the augmented system

        [[D, P], [P^T, 0]] [r; x] = [f; 0],  P = [M; Q], f = [e; e_Q],

    D diagonal, 0 at the exact rows, own s at the interpolations and (1 - own) s at the own equations (s: the scale of
    the interpolations' rows, 1 / the mean panel width). So each row weighs (its factor)^2 / D: its own equation (own^2
    / ((1 - own) s)) is exact at own = 1 and absent at own = 0, the interpolation the other way, and between, the matrix
    is regular wherever the rows of the panels interpolated and the other rows (the system at own = 0) are: those are
    rows of P, and D > 0 at all rows of the panels between (a convex blend of both rows into one is not: it passed
    through a singular system at some weights). Polynomial in own, so the loads are smooth in it up to own = 0 and 1,
    where they are those of M's square system.
    """
    n = np.shape(M)[0]
    on = _placement(onp.flatnonzero(between), n).T
    P, f = np.concatenate([M, Q], axis=0), np.concatenate([e, e_Q], axis=0)
    D = np.concatenate([on.T @ (own * scale), (1 - own) * scale], axis=0)
    m = np.shape(P)[0]
    K = np.concatenate([np.concatenate([tall(D) * np.eye(m), P], axis=1), np.concatenate([P.T, onp.zeros((n, n))], axis=1)], axis=0)
    return np.linalg.solve(K, np.concatenate([f, 0 * e], axis=0))[m:]


def _modes_and_totals(
    G: Array, of_strip: onp.ndarray, of_panel: onp.ndarray, strips: tuple, panels: tuple, T: Array | None = None, sizes: onp.ndarray | None = None
) -> tuple[Array, Array]:
    """
    `_Wake`'s R of a group of m wings (the parts for the strips' loads and their strip-theory loads, `R_a`, `R_b`): the
    lifting line's loads G given the totals of the loads of a uniform angle upward and sideways, of each wing and the
    wings that it touches by T (m x m; None for one wing). `of_strip`, `of_panel` put each strip and panel in its wing;
    `strips` are (c, n_y, n_z, span) of the strips, `panels` (width, normal) of the panels. With `sizes`, T is the m x k
    membership of the wings in k blocks of those sizes: the same as the blocks' ones (m x m) with the regularization
    below, in exact arithmetic (the m equal modes of a block are one mode with 1 / size of the regularization), but
    regular in any precision.
    """
    c, n_y, n_z, span = strips
    width, normal = panels
    m = onp.shape(of_strip)[1]
    if T is not None:
        of_strip, of_panel = of_strip @ T, of_panel @ T
    k = onp.shape(of_strip)[1]
    U = G @ np.concatenate([of_strip * tall(c * n_z), of_strip * tall(c * n_y)], axis=1)
    P = np.concatenate([(of_panel * tall(width * normal[:, 2])).T, (of_panel * tall(width * normal[:, 1])).T], axis=0)
    Q = np.concatenate([(of_strip * tall(span * n_z)).T, (of_strip * tall(span * n_y)).T], axis=0)
    PU = P @ U
    # A wing in one plane has no load across it (its modes up and sideways are one): a tiny multiple of the identity keeps
    # this invertible then, and changes nothing else. 1e-9 of the trace, or where the precision is too low for that
    # (float32), the bound of the rounding of PU's sums of n terms, n eps of their size: what rounding leaves of that
    # empty mode is below it
    small = max(1e-9, onp.shape(P)[1] * _precision(PU))
    if m == 1:
        PU = PU + small * (PU[0, 0] + PU[1, 1]) * np.eye(2)
        det = PU[0, 0] * PU[1, 1] - PU[0, 1] * PU[1, 0]
        inverse = np.stack([np.stack([PU[1, 1], -PU[0, 1]]), np.stack([-PU[1, 0], PU[0, 0]])]) / det
        A = U @ inverse
    else:
        diagonal = np.sum(PU * np.eye(2 * k), axis=1)
        trace = diagonal[:k] + diagonal[k:]
        if sizes is not None:
            trace = trace / sizes
        PU = PU + np.eye(2 * k) * tall(small * np.concatenate([trace, trace]))
        A = np.linalg.solve(PU.T, U.T).T
    return A @ Q, G - A @ (P @ G)


def _smooth_step(t: Array) -> Array:
    """0 below 0, 1 above 1, and `_flat_step` between: C-infinity, and flat at both ends (it was 3 t^2 - 2 t^3, C1)."""
    return _flat_step(t)


def _tee_weights(end: Array, pn: "_WingPanels") -> tuple[onp.ndarray, Array, Array]:
    """
    Where a wing's end meets this wing between its ends (a T: a fin on a tail), the weights (over this wing's vertices,
    given by their indices) of the vertices that take the end's trailing vortex (`_tees_at_vertices`): along the chain of
    its panels, panel p takes the end by t_p, the end's place along it in the y-z plane (clipped to [0, 1]), and gives
    1 - S(t_p) to its first vertex and S(t_p) to its next, with S the C-infinity `_flat_step`. So the weights add up to 1,
    are 1 at a vertex where the end is at that vertex, and are C-infinity in the end's position (the clip's corners are
    where S is flat to all orders). A symmetric wing's chain runs from its left tip to its right tip, as the same wing
    drawn from tip to tip. Also returns the weights by which the end's wing sees these vertices at the end: the same, but
    both roots of a symmetric wing by the weight of both (together they carry the jump across the root, with the bridge
    between them).
    """

    def along_chain(point: Array, starts: Array, ends: Array) -> Array:
        d = ends - starts
        t = ((point[1] - starts[:, 1]) * d[:, 1] + (point[2] - starts[:, 2]) * d[:, 2]) / (d[:, 1] ** 2 + d[:, 2] ** 2 + 1e-30)
        S = _flat_step(t)
        return np.concatenate([1 - S[:1], S[:-1] - S[1:], S[-1:]])  # Vertex 0, the ones between, the last

    if pn.bridge_row is None:
        n = pn.n_real
        weights = along_chain(end, pn.left[:n], pn.right[:n])
        return _taking(onp.arange(n + 1), weights, weights)
    # A symmetric wing: one chain from the left tip to the right tip, through the bridge between both roots (of zero length
    # where there is no gap: both roots are one place, and together they take what that place takes)
    k = (pn.n - 1) // 2
    order = onp.concatenate([onp.arange(2 * k + 1, k, -1), onp.arange(k + 1)])  # Vertices: left tip to root, root to tip
    chain = pn.vertices[order]
    weights = _placement(order, 2 * k + 2) @ along_chain(end, chain[:-1], chain[1:])
    root = weights[0] + weights[k + 1]
    at_roots = onp.zeros(2 * k + 2)
    at_roots[[0, k + 1]] = 1.0
    return _taking(onp.arange(2 * k + 2), weights, weights * (1 - at_roots) + root * at_roots)


def _vertex_directions(panels: list["_WingPanels"]) -> list[Array]:
    """
    Of each wing, the direction (y, z) of each vertex in the y-z plane: the mean of the directions of its panels, and
    across the junction of a wing drawn as two halves, of the other half's panel there too, by the pair's weight w (as
    one wing, `_WingPanels.junction_bridges`).
    """
    def unit(d: Array) -> Array:
        return d / tall((np.sum(d**2, axis=1) + 1e-30) ** 0.5)

    of_panels = [unit((pn.right - pn.left)[:, 1:]) * tall(1 - pn.is_bridge) for pn in panels]
    at_vertices = [onp.abs(pn.D) @ d for pn, d in zip(panels, of_panels)]
    for i, pn in enumerate(panels):
        for w, j in pn.junction_bridges:  # This half's root, its first vertex, at the other's last
            last = panels[j].n_real - 1
            at_vertices[i] = at_vertices[i] + tall(onp.eye(np.shape(at_vertices[i])[0])[0]) * wide(w * of_panels[j][last])
            at_vertices[j] = at_vertices[j] + tall(onp.eye(np.shape(at_vertices[j])[0])[last + 1]) * wide(w * of_panels[i][0])
    return [unit(d) for d in at_vertices]


def _direction_at_ends(pn: "_WingPanels", at_vertices: Array, pn_end: "_WingPanels", on_it: list) -> tuple[Scalar, Scalar]:
    """
    The direction (y, z) of a wing in the y-z plane where the ends of another wing (`pn_end`) meet it between its ends
    (a T), each by how far it lies on it (`on_it`, `_junctions`' T of each end): its vertices' directions
    (`_vertex_directions`), taken at each end by the C-infinity weights of `_tee_weights` (the roots of a symmetric wing
    by the weight of both). So a fin on a tail's root takes the mean of both halves (horizontal on a tail with dihedral,
    as the airplane is symmetric), and one on a half that half's own direction, in between C-infinity.
    """
    total = onp.zeros(2)
    for m, weight in enumerate(on_it):
        if _is_zero_here(weight):
            continue
        vertex = (0 if m == 0 else (pn_end.n - 1) // 2 + 1) if pn_end.bridge_row is not None else (0 if m == 0 else pn_end.n_real)
        indices, _, seen = _tee_weights(pn_end.vertices[vertex], pn)
        total = total + weight * (seen @ at_vertices[indices])
    size = (np.sum(total**2) + 1e-30) ** 0.5
    return total[0] / size, total[1] / size


def _taking(indices: onp.ndarray, weights: Array, seen: Array) -> tuple[onp.ndarray, Array, Array]:
    """Of `_tee_weights` in numbers, only the vertices with a weight (the columns of the others would change by 0)."""
    if not (np.is_number(weights) and np.is_number(seen)):
        return indices, weights, seen
    keep = onp.flatnonzero((onp.asarray(weights) != 0) | (onp.asarray(seen) != 0))
    return indices[keep], weights[keep], seen[keep]


def _tees_at_vertices(matrix: Array, rows: list, members: list, tee_moves: dict, vertices: Array | None = None, kernel=None) -> Array:
    """
    The kernel `matrix` (receiving points x vertices of the wings `members`, in their order), where an end of wing j is at
    a T on wing i (`tee_moves`: by its weight T): in i's rows, the end's column by (1 - T) times itself plus T times i's
    columns of the vertices that take it (weights b, `_tee_weights`); in j's rows, each of these columns of i by (1 - T b)
    times itself plus T b times the end's column. So both wings see the junction at one place: at i's vertices from i,
    and at the end from j. `rows`: of each member, its rows, the offset of its vertices, and the side of each of these
    rows (+1 right, -1 left, 0 the bridge) for a symmetric wing, whose end on each side is seen from that side's rows only
    (as by each of the same fins drawn as two wings). With `kernel` (of the points
    and some vertices, as `matrix` is of `vertices`), a moved vortex keeps its own x (where it starts), and moves in the
    y-z plane only. Of a T on a half of a wing drawn as two, a move may also have the other half's rows, which see the
    end at i's vertices as i's rows do, by the pair's weight w, and more columns (of either half) that j's rows see at
    the end, with their weights: the vortices at the junction off i's chain, which with i's root are that wing's root
    (as both roots of a symmetric wing are, `_tee_weights`).
    """
    n_rows, n_columns = np.shape(matrix)
    masks, sides = [], []
    for on_rows, _, side in rows:
        mask, of_rows = onp.zeros(n_rows), onp.zeros(n_rows)
        mask[on_rows], of_rows[on_rows] = 1.0, side
        masks.append(mask)
        sides.append(of_rows)
    # The changes of all moves, as columns, and the column of the matrix that each goes to: added at once
    changes, targets = [], []
    for a, i in enumerate(members):
        for b, j in enumerate(members):
            for vertex, weight, indices, weights, seen, side, *of_pair in tee_moves.get((i, j), []):
                also, extra = of_pair[0] if of_pair else ((), ())  # (Of a half of a wing drawn as two: the docstring)
                also = [(q, w) for q, w in also if q in members]
                extra = [(rows[members.index(q)][1] + v, s) for q, v, s in extra if q in members]
                column, columns = rows[b][1] + vertex, rows[a][1] + indices
                seen_columns = onp.concatenate([columns, [c for c, _ in extra]]).astype(int) if extra else columns
                if extra:
                    seen = np.concatenate([seen, np.stack([s + 0.0 for _, s in extra])])
                at_vertices, at_end = matrix[:, columns], matrix[:, column : column + 1]
                if kernel is not None:  # The end's vortex at i's vertices in y-z, and theirs at the end, each from its own x
                    assert vertices is not None  # (Given with `kernel`)
                    on_i, on_seen, end = vertices[columns], vertices[seen_columns], vertices[column]
                    at_vertices = kernel(np.concatenate([tall(end[0] + 0 * on_i[:, 0]), on_i[:, 1:]], axis=1))
                    at_end = kernel(np.concatenate([on_seen[:, :1], wide(end[1:]) + 0 * on_seen[:, 1:]], axis=1))
                mask = masks[a]
                for q, w in also:
                    mask = mask + w * masks[members.index(q)]
                changes.append(tall(mask * (weight * (at_vertices @ weights - matrix[:, column]))))
                targets.append([column])
                seen_by = masks[b] if side is None else masks[b] * (sides[b] == side)
                changes.append(tall(seen_by) * ((at_end - matrix[:, seen_columns]) * wide(weight * seen)))
                targets.append(list(seen_columns))
    if not changes:
        return matrix
    targets = onp.concatenate([onp.asarray(t, dtype=int) for t in targets])
    return matrix + np.concatenate(changes, axis=1) @ onp.eye(n_columns)[targets]


def _panel_sides(pn: "_WingPanels") -> onp.ndarray:
    """The side of each panel of a wing: +1 right, -1 left (of a symmetric wing), 0 its bridge; +1 for a wing on one side."""
    if pn.bridge_row is None:
        return onp.ones(pn.n)
    k = (pn.n - 1) // 2
    return onp.concatenate([onp.ones(k), -onp.ones(k), onp.zeros(pn.n - 2 * k)])


def _touching(end: Array, chord: Scalar, other: "_WingPanels | SimpleNamespace", at_its_ends: bool | Literal["roots", "tips", "first", "last"] = False) -> Scalar:
    """
    Whether a wing's end (a quarter-chord point, of a cross-section with this chord) lies on another wing's quarter-chord
    line: 1 within 1% of its chord of that line in the y-z plane and within the mean of both chords along x, 0 beyond
    twice that distance in y-z and 1.1 times that along x, and C1 between, over the panels by their union. From squared
    distances only, so that its derivatives are finite (and zero) where it is 0 or 1. (The squared distance to a segment
    is C1, also where the nearest point passes one of its ends: the clip below is the projection onto a convex set.) The other wing's bridge is no part of its line. With
    `at_its_ends`, only the other wing's ends count (its first and last cross-sections, and their mirror images); with
    "roots" or "tips", only those of a symmetric wing (all ends of a wing on one side are tips); with "first" or "last",
    only that end of a wing on one side. `other` is a wing's panels, or a line with their `left`, `right`, `chord`,
    `is_bridge` and `bridge_row` (`aero_buildup._quarter_chord_line`).
    """
    left, right, other_chord, not_bridge = other.left, other.right, other.chord, 1 - other.is_bridge
    if at_its_ends == "tips" and other.bridge_row is None and not all(_are_known_to_be_equal(w, 0.0) for w in other.root_weights):
        # The end of a half of a wing drawn as two at its junction is no tip, by w
        not_bridge = _stack([1 - other.root_weights[0], 1 - other.root_weights[1]], like=other.chord[0])
    if at_its_ends:
        k = (other.n - 1) // 2
        rows = [0, other.n_real - 1] if other.bridge_row is None else [0, k, k - 1, 2 * k - 1]  # Roots and tips
        firsts = [True, False] if other.bridge_row is None else [True, False, False, True]
        if at_its_ends in ("roots", "tips") and other.bridge_row is not None:
            part = slice(0, 2) if at_its_ends == "roots" else slice(2, 4)
            rows, firsts = rows[part], firsts[part]
        elif at_its_ends in ("first", "last") and other.bridge_row is None:  # One end of a wing on one side
            part = slice(0, 1) if at_its_ends == "first" else slice(1, 2)
            rows, firsts = rows[part], firsts[part]
        elif at_its_ends == "roots":
            return 0.0
        left = np.stack([(left if first else right)[r] for r, first in zip(rows, firsts)])
        right, other_chord = left, np.stack([other.chord[r] for r in rows])
        not_bridge = not_bridge if (at_its_ends == "tips" and other.bridge_row is None and np.length(not_bridge) == 2) else 1.0
    d = right - left
    t = np.clip(
        ((end[1] - left[:, 1]) * d[:, 1] + (end[2] - left[:, 2]) * d[:, 2]) / (d[:, 1] ** 2 + d[:, 2] ** 2 + 1e-30), 0, 1
    )
    yz2 = (end[1] - left[:, 1] - t * d[:, 1]) ** 2 + (end[2] - left[:, 2] - t * d[:, 2]) ** 2
    dx2 = (end[0] - left[:, 0] - t * d[:, 0]) ** 2
    # Both steps in one call: in the y-z plane, and along x
    steps = _smooth_step(
        np.stack([(4 - yz2 / (0.01 * chord) ** 2) / 3, (1.21 - dx2 / (0.5 * (other_chord + chord)) ** 2) / 0.21])
    )
    weight = steps[0] * steps[1] * not_bridge
    # Over the other wing's panels (or ends): 1 - prod(1 - w), the union, as `_junctions` joins weights. It is the
    # maximum wherever at most one is above 0, 1 where any is 1, and C1 (C-infinity in the weights) where two panels'
    # weights cross, which the maximum is not (Peter, 2026-12-27: no kinks)
    return 1 - np.prod(1 - weight)


def _has_gap(root_gap: Scalar, root_chord: Scalar) -> Scalar:
    """
    Of a symmetric wing, whether there is a gap between both sides at its root (beyond 1 % of its chord, fully beyond 2
    %): otherwise its circulation goes on into the other side. The gap g is signed, negative where the halves overlap
    (`wing_strips._root_gap`), and the weight takes g |g|, so overlaps are joined; its kink at 0 lies where the step is
    flat to all orders. Where the weight is 0 at the values (`_is_zero_here`, held), as for a root on the plane of
    symmetry, it is the number 0, in every library: the formula's value there, with its derivatives.
    """
    weight = _smooth_step((root_gap * np.abs(root_gap) / (0.01 * root_chord) ** 2 - 1) / 3)
    return 0.0 if _is_zero_here(weight) else weight

def _gap_cover(i: int, wings: list[Wing], wing_properties: list[dict]) -> Scalar:
    """
    How far other wings fill the root gap of symmetric wing i, from 0 to 1, times the weight of there being a gap
    (`_has_gap`): whether their quarter-chord lines run across the gap's middle, on the plane of symmetry, where a body
    would carry the lift across it. Each section of another wing counts by whether its ends lie on both sides of the
    middle along the gap (from the left root's quarter-chord point to the right one's, in the y-z plane; a step rounded
    within 1% of the root's chord, `_flat_step`, the band in which `_touching` joins an end to a line), times the cosine
    of the angle between them (a fin across the gap fills none of it), times how near it lies to the gap's line,
    `_flat_step(1 - d^2 / c^2)` with d the distance of its middle from that line (across it, and along x) and c the mean
    chord of both (`_stacked`'s scale of a bound vortex's near field); over the wings by their union, as `_junctions`
    joins weights. C-infinity in the geometry.

    The bridge across a root gap stands for lift that a body carries across it; where another surface runs across the
    gap, there is no such body, and the roots are ends, as for the same wing's halves drawn on one side each (`_Wake`).
    (By the middle, not by the fraction of the gap covered: an inner wing beyond whose tips the gap is open, as an outer
    panel drawn as its own wing, leaves no body in the gap either.)
    """
    wing, p = wings[i], wing_properties[i]
    if not wing.symmetric:
        return 0.0
    gap = _has_gap(p["root_gap"], p["chords"][0])
    if _is_zero_here(gap):
        return 0.0
    b = p["quarter_chords"][0]
    a = b * np.array([1.0, -1.0, 1.0])  # The gap's ends, the left root's and the right root's
    d_y, d_z = b[1] - a[1], b[2] - a[2]
    root_chord = p["chords"][0]
    length2 = d_y**2 + d_z**2 + (1e-6 * root_chord) ** 2  # (Finite where there is no gap, whose weight is 0 then)
    width = 0.01 * root_chord / length2**0.5  # 1% of the root's chord, in fractions of the gap's length
    beyond = lambda t: _flat_step((t - 0.5 + width) / (2 * width))  # Beyond the middle: 0, 1, and 1/2 on it
    covered = []
    for j, (other, q) in enumerate(zip(wings, wing_properties)):
        if j == i:
            continue
        qc, chords = q["quarter_chords"], q["chords"]
        sides = [qc] + ([qc * np.array([1.0, -1.0, 1.0])] if other.symmetric else [])
        value = 0.0
        for line in sides:  # Each side's sections, from one cross-section to the next
            left, right = line[:-1], line[1:]
            middles, chord = (left + right) / 2, (chords[:-1] + chords[1:]) / 2
            t_l, t_r = [((e[:, 1] - a[1]) * d_y + (e[:, 2] - a[2]) * d_z) / length2 for e in (left, right)]
            span2 = ((right[:, 1] - left[:, 1]) ** 2 + (right[:, 2] - left[:, 2]) ** 2) / length2
            cosine = (t_r - t_l) / (span2 + 1e-30) ** 0.5
            r = [middles[:, c] - (a[c] + b[c]) / 2 for c in range(3)]
            along2 = (r[1] * d_y + r[2] * d_z) ** 2 / length2
            near = _flat_step(1 - (r[0] ** 2 + r[1] ** 2 + r[2] ** 2 - along2) / ((chord + root_chord) / 2) ** 2)
            value = value + np.sum((beyond(t_r) - beyond(t_l)) * cosine * near)
        if not _is_zero_here(value):
            covered.append(value)
    if not covered:
        return 0.0
    result = 1 - covered[0]
    for value in covered[1:]:
        result = result * (1 - value)
    return gap * (1 - result)


def _junctions(
    panels: list["_WingPanels"], ends_outside: list | None = None, half_pairs: dict | None = None, chains: list | None = None,
    apart: list | None = None, tees: dict | None = None, chain_pairs: dict | None = None,
) -> tuple[list[list[int]], list[list[Scalar]], list[Scalar], list[Scalar], list[Scalar], list[list[Scalar]], list, list[list[Scalar]], list]:
    """
    Which wings touch each other (a fin on a tail, a wing drawn as several wings), from the geometry, without branches
    on its values. A wing touches another if one of its ends (the quarter-chord points of its first and last
    cross-sections; for a symmetric wing, its root on both sides, if there is a gap) lies on the other's quarter-chord line
    (`_touching`). The wakes of touching wings are one: the circulation at the end continues into the other wing instead
    of being shed.

    Returns the groups of wings that may touch, as lists of wing indices (pairs whose weight is known to be 0 are apart);
    the weight of each pair of wings, 1 on the diagonal, over chains of touching wings (so that a wing drawn in three
    pieces is one group); for each wing, whether its root touches another wing (a symmetric wing then has no
    bridge across its root); the `outside` of each wing (below); the gap at the root of each symmetric wing; and of each
    pair (i, j), how far an end of i lies on j between j's ends (a T: a fin on a tail); and the same for each end of i
    (`tee_ends[i][j][m]`, its first and last end; a symmetric wing's root on its right, then on its left side); and the
    weight of each pair before the chains (that the two touch, `edges`), of which `_Wake`'s modes and totals take their
    states (`_states`); and the T's partly on here, ((i, j, m), the weight that end m of i touches j).

    A T partly on, its end away from the other wing's ends, is a state of its own, at 0 and at 1 (`WingStrips`, which
    `tees` sets: (i, j, m) -> 0 or 1): with its
    weight in the equations, its layouts, loads and junction were each a mix of both models, and a fin lifting off a
    tail had CD 3.2 times the scan's ends' difference below them, CY and Cn beyond both states (bump32).

    `ends_outside` has, for each wing on one side, how far its first and last cross-sections lie outside of the fuselages
    (1 outside, 0 deep inside; None for none). Inside of a fuselage there is neither wing: the fuselage, not the other
    wing, takes the circulation of an end there (a fin drawn from the axis of a fuselage, through a tail that also lies
    inside of it), and the end plates are those of `AeroBuildup._fins_on_fuselages` (DATCOM's, for the fuselage with the
    tail on it). `outside`: of each wing, 1 - how far it has such an end (`_Wake` keeps its junction factors and loads
    by it where the wings meet at an angle).
    """
    n = len(panels)
    ends = []  # Of each wing: (point, chord, is_root)
    for pn in panels:
        if pn.bridge_row is not None:
            k = (pn.n - 1) // 2
            # Its root on both sides (where there is a gap): on another wing's end (a wing drawn in pieces), or between
            # its ends (twin fins drawn as one symmetric wing on a tail: a T, as for the same fins drawn as two wings, with
            # a vertex of the other wing there, `_tee_layouts`); not its tips.
            ends.append([(pn.left[0], pn.chord[0], True), (pn.right[k], pn.chord[k], True)])
        else:
            ends.append([(pn.left[0], pn.chord[0], False), (pn.right[pn.n_real - 1], pn.chord[pn.n_real - 1], False)])

    def union(values: list) -> Scalar:
        """1 - prod(1 - v): 1 if any is 1, 0 if all are 0. Plain numbers that are 0 are left out."""
        values = [v for v in values if not _is_zero_here(v)]
        if not values:
            return 0.0
        result = 1 - values[0]
        for v in values[1:]:
            result = result * (1 - v)
        return 1 - result

    # A symmetric wing's root is an end only where there is a gap between both sides (`_has_gap`)
    def has_gap(pn: _WingPanels) -> Scalar:
        if pn.bridge_row is None:
            return 0.0
        return _has_gap(pn.root_gap, pn.root_chord)

    gaps = [has_gap(pn) for pn in panels]
    touch = [
        [
            [
                0.0
                if j == i or (is_root and _is_zero_here(gaps[i]))
                else _touching(e, c, panels[j]) * (gaps[i] if is_root else 1.0)
                for e, c, is_root in ends[i]
            ]
            for j in range(n)
        ]
        for i in range(n)
    ]
    for i, j in apart or []:  # A chain's link off in this state (`WingStrips._pair_halves`): j's root is apart from i
        touch[j][i] = [0.0 if is_root else v for v, (_, _, is_root) in zip(touch[j][i], ends[j])]
    for (i, j, m), v in (tees or {}).items():  # A T on or off in this state
        touch[i][j][m] = v
    root_touch = [
        union([touch[i][j][m] for j in range(n) for m, (_, _, is_root) in enumerate(ends[i]) if is_root]) for i in range(n)
    ]
    # Of each pair (i, j): how far an end of i lies on j between j's ends (a fin on a tail): there its circulation splits
    # into both sides of j (`_Wake`'s loads that joined wings put on each other). An end on an end (a wing
    # in pieces, a winglet on a tip) goes on into the other as one wing, which the 3D factors hold.
    off_ends = set()  # (i, j, m) of the ends of i away from j's ends: only a T, no end on an end

    def between_ends(i: int, j: int) -> list:
        values = []
        for m, (e, c, _) in enumerate(ends[i]):
            if _is_zero_here(touch[i][j][m]):
                values.append(0.0)
                continue
            on_end = union([_touching(e, c, panels[j], at_its_ends="tips"), gaps[j] * _touching(e, c, panels[j], at_its_ends="roots")])
            if _is_zero_here(on_end, layout=True):
                off_ends.add((i, j, m))
            values.append(touch[i][j][m] * (1 - on_end))
        return values

    # Of each end of each wing i, on each wing j
    tee_ends = [[[0.0] * len(ends[i]) if i == j else between_ends(i, j) for j in range(n)] for i in range(n)]
    # The halves of a wing drawn as two (`half_pairs`, by w) are one wing, which has no T within itself
    for (i, j), w in (half_pairs or {}).items():
        tee_ends[i][j] = [v * (1 - w) for v in tee_ends[i][j]]
        tee_ends[j][i] = [v * (1 - w) for v in tee_ends[j][i]]
    # So are the members of a chain (`chain_pairs`, (i, j) -> the weight that both are in one wing of all): a C-wing's
    # top part, whose ends lie on the main part at a small height, as drawn as one Wing (cwing41)
    for (i, j), w in (chain_pairs or {}).items():
        tee_ends[i][j] = [v * (1 - w) for v in tee_ends[i][j]]
    tee = [[union(tee_ends[i][j]) for j in range(n)] for i in range(n)]
    tees_partial = [
        ((i, j, m), v)
        for i in range(n) for j in range(n) for m, v in enumerate(touch[i][j])
        if (i, j, m) in off_ends and _has_values(v) and not (_is_zero_here(v, layout=True) or _is_zero_here(1 - v, layout=True) or _is_zero_here(tee_ends[i][j][m], layout=True))
    ]
    # Of each wing, 1 - how far it has an end inside of a fuselage that joins another wing
    outside = []
    for i in range(n):
        value = 1.0
        if ends_outside is not None and ends_outside[i] is not None and panels[i].bridge_row is None:
            for m, out in enumerate(ends_outside[i]):
                joins = union([touch[i][j][m] for j in range(n)])
                if not (_are_known_to_be_equal(out, 1.0) or _are_known_to_be_equal(joins, 0.0)):
                    value = value * (1 - (1 - out) * joins)
        outside.append(value)
    weights = [[1.0 if i == j else union(touch[i][j] + touch[j][i]) for j in range(n)] for i in range(n)]
    for i, j, w, reverse in chains or []:  # Two symmetric wings tip to tip (`WingStrips._pair_halves`) also touch
        if reverse:
            weights[i][j] = weights[j][i] = union([weights[i][j], w])
    for (i, j), w in (half_pairs or {}).items():  # The halves of a wing drawn as two are joined where they meet, by w
        if panels[i].bridge_row is None and panels[j].bridge_row is None and not _are_known_to_be_equal(weights[i][j], 1.0):
            weights[i][j] = weights[j][i] = union([weights[i][j], w])
    edges = weights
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
                        if m not in (i, j) and not _is_zero_here(weights[i][m]) and not _is_zero_here(weights[m][j])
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
            if not _is_zero_here(weights[i][j], layout=True):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values()), weights, root_touch, outside, gaps, tee, tee_ends, edges, tees_partial


# Folds between two sections in the y-z plane up to the first angle keep today's panels (which give such wings as before);
# from the second, the panels are split at the cross-sections; between, both are blended.
FOLD_DEG = (10, 20)


def _fold_weight(wing: Wing, p: dict) -> Scalar:
    """
    How much a wing folds at its cross-sections, from 0 to 1: at each cross-section between two sections with a span,
    3 t^2 - 2 t^3 of t = (cos(FOLD_DEG[0]) - cos(angle)) / (cos(FOLD_DEG[0]) - cos(FOLD_DEG[1])), clipped to [0, 1], with the
    angle between both sections' quarter-chord lines in the y-z plane (C1, and exactly 0 below the first angle); over the
    cross-sections, 1 - prod(1 - w).
    A symmetric wing counts the cross-sections of both sides, as the same wing drawn from tip to tip does.
    """
    qc = p["quarter_chords"]
    sections = [int(i) for i in p["sections"]]
    directions = []
    for i in sections:
        dy, dz = qc[i + 1][1] - qc[i][1], qc[i + 1][2] - qc[i][2]
        size = nonzero(square_root(dy**2 + dz**2))  # (Of no length in y-z: no direction)
        directions.append((dy / size, dz / size))
    def unfolded(cosine: Scalar) -> Scalar:
        c0, c1 = onp.cos(onp.radians(FOLD_DEG))
        return 1 - _smooth_step((c0 - cosine) / (c0 - c1))

    # The root of a symmetric wing is left out: both panel layouts have a vertex there. So is the middle cross-section of
    # a wing that may have two halves, as far as it lies in the middle of the wing's length, where today's panels have a
    # vertex too: its fold counts by smooth_step(d / h), with d its distance from the middle and h half the width of
    # today's panels there (pi / 4 / n_per_side of the length). A wing drawn from tip to tip as the mirror image of a
    # symmetric one then has the latter's weight, and a winglet on one half of a wing counts.
    n_xsecs = len(qc)
    middle = (n_xsecs - 1) // 2 if (not wing.symmetric and p["has_two_halves"] is not False and n_xsecs % 2 == 1) else None
    positions = p["positions"]
    result = 1.0
    for (i, (ay, az)), (j, (by, bz)) in zip(list(zip(sections, directions))[:-1], list(zip(sections, directions))[1:]):
        weight = 1 - unfolded(ay * by + az * bz)
        if middle is not None and i < middle <= j:
            off_middle = np.abs(2 * positions[middle] - positions[0] - positions[-1]) / (positions[-1] - positions[0])
            weight = weight * _smooth_step(off_middle * 4 * N_PER_SIDE / onp.pi)
        result = result * (1 - weight) ** (2 if wing.symmetric else 1)  # Both sides of a symmetric wing
    return 1 - result


def _junction_fold(a: Array, b: Array, c: Array) -> Scalar:
    """
    The fold weight (`_fold_weight`) of the cross-section b between the quarter-chord points a and c of the two sections
    on both sides of it, as a symmetric wing counts it (both sides): from the cosine of the angle in the y-z plane.
    """
    (ay, az), (by, bz) = (b[1] - a[1], b[2] - a[2]), (c[1] - b[1], c[2] - b[2])
    cosine = (ay * by + az * bz) / nonzero((ay**2 + az**2) * (by**2 + bz**2)) ** 0.5
    c0, c1 = onp.cos(onp.radians(FOLD_DEG))
    weight = _smooth_step((c0 - cosine) / (c0 - c1))
    return 1 - (1 - weight) ** 2


def _yz_normals(s: dict, symmetric: bool, halves: bool | Scalar = 0.0) -> tuple[Array, Array]:
    """
    Each strip's unit normal (y, z) in the y-z plane (normal to its quarter-chord line, oriented as its z axis), mirrored
    to the right side: of a symmetric wing by the strips' sides; of a wing on one side by `halves`, its weight of
    being a wing of two halves drawn from tip to tip (`wing_strips._two_halves`), by the sign of each strip's y, smoothly
    (as `_Wake` takes a half's side); 0 for a fin, as drawn.
    """
    zg, t = s["zg"], s["quarter_chord_direction"]
    along = (zg[:, 1] * t[:, 1] + zg[:, 2] * t[:, 2]) / (t[:, 1] ** 2 + t[:, 2] ** 2 + 1e-30)
    n_y, n_z = zg[:, 1] - along * t[:, 1], zg[:, 2] - along * t[:, 2]
    size = (n_y**2 + n_z**2 + 1e-30) ** 0.5
    if symmetric:
        n_y = n_y * s["side"]
    elif not _are_known_to_be_equal(halves, 0.0):
        y = s["aerodynamic_center"][:, 1]
        n_y = n_y * (1 + halves * (y / (y**2 + (1e-6 * np.sum(s["span"])) ** 2) ** 0.5 - 1))
    return n_y / size, n_z / size


def _root_normal(wing: Wing, s: dict, halves: bool | Scalar = 0.0) -> tuple[Scalar, Scalar]:
    """
    `_yz_normals` of a wing's strips `s` at its root: of a symmetric wing at its root (`Wing._root_is_last()`, exactly 0
    or 1) on its right side; of a fin at its first cross-section; of a wing drawn from tip to tip, by `halves` (its
    weight of having two halves), where it crosses the plane of symmetry. That is the mean of its strips' normals,
    mirrored to the right side, over the sections whose ends lie on opposite sides of the plane and the sections next
    to a cross-section on it (half to each), as `wing_strips._two_halves` takes an end's side (by `_flat_step` between
    1% and 2% of the end chords). So a cross-section that passes through the plane hands the root on to the next section
    smoothly. (The middle cross-section is not the root where the halves differ: of a wing with a winglet on one tip, it
    is the winglet's root, whose normal made the wing's own incidence 0.17, stackB29.)
    """
    xsec = onp.asarray(s["xsec"])
    if wing.symmetric:
        n_y, n_z = _yz_normals(s, True)
        right = onp.flatnonzero(onp.asarray(s["side"]) > 0)
        first, last = right[onp.argmin(xsec[right])], right[onp.argmax(xsec[right])]
        is_last = wing._root_is_last()
        return (1 - is_last) * n_y[first] + is_last * n_y[last], (1 - is_last) * n_z[first] + is_last * n_z[last]
    n_y, n_z = _yz_normals(s, False)
    at = int(onp.flatnonzero(xsec == 0)[0])
    if _are_known_to_be_equal(halves, 0.0):
        return n_y[at], n_z[at]
    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_strips import _tolerance
    from aerosandbox.geometry._common import stack_attribute

    y = [x.xyz_le[1] for x in wing.xsecs]
    tolerance = _tolerance(stack_attribute(wing.xsecs, "chord"))
    beyond = lambda v: _flat_step(v / tolerance - 1)
    on = [1 - beyond(v) - beyond(-v) for v in y]
    crossing = [beyond(-a) * beyond(b) + beyond(a) * beyond(-b) + (o_a + o_b) / 2 for a, b, o_a, o_b in zip(y, y[1:], on, on[1:])]
    m_y, m_z = _yz_normals(s, False, 1.0)
    weight = np.stack([c + 0.0 for c in crossing])[xsec] * s["area"]
    r_y, r_z = np.sum(weight * m_y), np.sum(weight * m_z)
    size = (r_y**2 + r_z**2 + 1e-30) ** 0.5
    h = 1.0 if halves is True else halves
    return (1 - h) * n_y[at] + h * r_y / size, (1 - h) * n_z[at] + h * r_z / size


def _crossflow_mode(
    wing: Wing, s: dict, root: tuple[Scalar, Scalar] | None = None, halves: bool | Scalar = 0.0, side: float | None = None
) -> Array:
    """
    The uniform incidence of the strips `s` of a wing, for `_spread` and the 3D factor: that of a uniform flow along d,
    n . d / (r . d), with n the strips' normals (`_yz_normals`, mirrored) and r the root's (`_root_normal`, or `root`: a
    chain's first member's). d = r_z z + r_y^2 r is the freestream's upward direction z where the root is level, and the
    root's own normal where it is vertical (twin fins drawn as one wing), smoothly between, and never 0 (r . d = 1).
    So it is 1 on a straight or V wing (n = r, to rounding), as today, and -1 on a part folded back over a level root (the
    top of a box, of a diamond, of a C-wing), whose normals point down: the freestream's incidence there, where ones asked
    the parts of one wing that lie on each other for loads opposite on both, the nearly singular mode of stacked sheets
    (fold25 E2, sheet27 N1 (B); stackB28). It turns with each strip's axes, so a member whose frame turns over (a fin
    whose cant passes 90 degrees) keeps its flow. With `side` (a half of a wing drawn as two: 1 for the pair's first, -1
    for the other), the strips' normals are mirrored by which half it is, not by the sign of their y, which is no sign
    for halves 1e-8 off the plane (they gave 3.7 in place of 1, and a jump, stackB29).
    """
    if side is None:
        n_y, n_z = _yz_normals(s, bool(wing.symmetric), halves)
    else:
        n_y, n_z = _yz_normals(s, False)
        n_y = side * n_y
    r_y, r_z = _root_normal(wing, s, halves) if root is None else root
    size = (r_y**2 + r_z**2 + 1e-30) ** 0.5  # (A unit normal, so that d's direction is its own: r . d = 1)
    r_y, r_z = r_y / size, r_z / size
    d_y, d_z = r_y**3, r_z * (1 + r_y**2)
    return (n_y * d_y + n_z * d_z) / (r_y * d_y + r_z * d_z)


def _spread(K: Array, uniform: Array, weights: Array) -> Array:
    """
    The matrix that spreads an incidence over the strips of a wing by the lifting line's load shape K (strips x strips,
    alpha_eff = K alpha), but keeps a uniform one as it is: Lambda = u m^T + K (I - u m^T) / K_mean. The incidence is
    split into the uniform part m^T alpha whose lifting-line lift (`weights`: the strips' areas) is that of alpha, and
    the rest, whose lifting-line lift is zero. The first keeps the strips' own 3D factor; the rest gets the lifting
    line's shape, scaled from its lift slope (K_mean) to the strips'. So Lambda u = u, and where the strips' 3D factor is
    the same along the wing, any incidence has the lift of the uniform one with the same lifting-line lift. This is the
    split of a span load into its additional and basic parts (Anderson, NACA TR 572, 1936), with the strips' own load as
    the additional one. Further columns of K (the response to other inputs of the same strips) get the same map.
    """
    n = np.length(uniform)
    r = wide(weights) @ K  # The lifting line's lift per incidence of each strip
    total = r[:, :n] @ tall(uniform)
    ratio = np.sum(weights * uniform) / total  # 1 / K_mean
    return ratio * K + (tall(uniform) - ratio * (K[:, :n] @ tall(uniform))) @ r / total


def _spread_of_one_side(K: Array, uniform: Array, weights: Array, two_halves: bool | Array) -> Array:
    """
    `_spread` for a wing that may lie on one side of the plane of symmetry (`wing_strips._two_halves`: the weight of its
    being a wing of two halves). A wing of two halves splits its loads into those equal and opposite on both sides, and
    keeps the strips' own shape for a uniform incidence of the equal ones (`_spread`), as the opposite ones get the lifting
    line's whole response K (`AirplaneWake`). A wing on one side, such as a fin, has no mirror image: its load is all of
    one kind, so a uniform incidence takes K's shape as well, with the lift of the strips' own, K / K_mean. So a fin's load
    in sideslip has the lifting line's shape, with the end plate of a tail or wing at its root, as the opposite loads of
    twin fins drawn as one symmetric wing have it.
    """
    if two_halves is True:
        return _spread(K, uniform, weights)
    n = np.length(uniform)
    ratio = np.sum(weights * uniform) / (wide(weights) @ K[:, :n] @ tall(uniform))
    if two_halves is False:
        return ratio * K
    return two_halves * _spread(K, uniform, weights) + (1 - two_halves) * ratio * K


def _joined_plain(
    wings: list[Wing], wing_properties: list[dict], strips_list: list[dict], n_per_side: int, ends_outside: list | None,
    halves: list | None, pairs: dict | None, chains: tuple, plain: "_Wake", folds: list, split: bool = False,
    tees: dict | None = None, tee_vortices: tuple | None = None,
) -> SimpleNamespace | None:
    """
    The plain panels (today's, cosine spaced over the whole wing) of the wing of all members of each segment of a chain
    (`WingStrips._add_chains`: symmetric wings, each with its root on the tip of the one before), as the same wing drawn as
    one `Wing` has them, blended in by the segment's weight W in every term that reads the plain layout. Pieces cannot
    have those panels (theirs run to each junction), so without this, wherever the plain layout counts (a junction that
    folds by less than `FOLD_DEG[1]`, and the wings of other groups, whose fold weight is 0), the pieces and the one
    `Wing` differ.

    With `split`, the same of the split panels (a vertex at every cross-section), in place of the pieces' own (`plain`
    is then the pieces' split wake): a member's panels narrower than the wing of all's take the load interpolated from
    their neighbours across the junctions, as drawn as one `Wing` (cwing41: a C-wing's vertical part at a small height).
    With `tees` and `tee_vortices`, `plain`'s T layout (`_tee_blend`), which J takes on the wings outside the segment.

    Of each segment, one more `_Wake` (split=False, or `split`): the wings with the segment's members replaced by the
    wing of all, and without the links that reach them. A member that 5.0's rule gives from its tip (`flipped`) is in
    the wing of all the other way round: its strips in the opposite order, its circulations and incidences with -1 (its
    normals point the other way). Each term is the pieces' plus, of each segment, W times the difference of J's from the pieces':
    - the induced drag of the panels of the wings in the plain groups that hold the segment: the pieces' by 1 - sum W,
      J's by W (more rows); of the panels of the other wings, the part from the segment's panels (from `T`);
    - of the strips of those wings: the 3D factors, the spreads and the cross loads (rows), and of all strips the wash
      that they induce (of continuous flat plates, `_plate_wash`);
    - the spread over the wing of all (`WingStrips._pair_wake`) is J's.
    The weights of the segments that hold a wing add up to at most 1 (`_add_chains`), so a wing in one segment of weight 1
    has the terms of that segment's J exactly. Returns None without a segment.
    """
    from aerosandbox.aerodynamics.aero_3D.aero_buildup_submodels.wing_strips import WingStrips

    chain_list, chained, entries = chains[:3]
    n = len(wings)
    n_s = [len(s["side"]) for s in strips_list]
    start_s = onp.cumsum([0] + n_s)
    n_r = int(start_s[-1])
    start_p = onp.cumsum([0] + [pn.n for pn in plain.panels])
    panels_of = lambda m: onp.arange(start_p[m], start_p[m + 1])
    segments = [(tuple(m), W, set(flipped)) for m, W, flipped, junction_folds in entries if junction_folds]
    if not segments:
        return None
    of_wings = lambda values: np.concatenate([values[m] * np.ones(n_s[m]) for m in range(n)])
    extra_R, extra_TR, extra_owners, extra_folds, extra_other = [], [], [], [], []
    TR, wash = plain.TR, plain.wash
    F_equal, F_opposite, F_lifting_line = plain.F_ratio_equal, plain.F_ratio_opposite, plain.F_lifting_line
    spread_equal, spread_ruled, cross = plain.spread_equal, plain.spread_ruled, plain.cross
    pair_spread = list(plain.pair_spread)
    pair_response = list(plain.pair_response)
    kept = [1.0] * n  # Of each wing: the weight of the pieces' rows of its panels, 1 - sum W
    for members, W, flipped in segments:
        if _is_zero_here(W):
            continue
        # Where W is 0, the wing of all in this way may be degenerate (a way that the geometry does not take, such as
        # wings folded back on each other): its terms do not count there, also not as NaN. Not a switch between values:
        # each term is W times J's, and W reaches 0 with zero slope (`_add_chains`, as its own guard).
        guard = (lambda X: X) if np.is_number(W) else (lambda X: np.where(W > 0, X, 0.0))
        ### The wings, with the segment as one (first), and the links and pairs of the rest
        rest = [m for m in range(n) if m not in members]
        new_of = {m: 1 + x for x, m in enumerate(rest)} | {m: 0 for m in members}
        first = wings[members[0]]
        joined = Wing(
            name=first.name, symmetric=True,
            xsecs=list(first.xsecs) + [x for o in members[1:] for x in (wings[o]._reversed() if o in flipped else wings[o]).xsecs[1:]],
        )
        joined._x_axis, joined._span_sign_given = first._x_axis, first._span_sign_given
        p = WingStrips._get_wing_properties(joined, None)
        sJ = WingStrips._get_strips_of_wing(joined, p)
        if len(sJ["side"]) != sum(n_s[o] for o in members):
            # A way in which the wing of all has a section without a span (a member's tip and root both on the tip before:
            # a way that the geometry does not take) has no wing of all: structurally, its members keep the pieces'
            continue
        remap = lambda m: new_of[m]
        J = _Wake(
            [joined] + [wings[m] for m in rest], [p] + [wing_properties[m] for m in rest], [sJ] + [strips_list[m] for m in rest],
            n_per_side, split=split, ends_outside=None if ends_outside is None else [None] + [ends_outside[m] for m in rest],
            halves=[None] + [None if halves is None or halves[m] is None else (halves[m][0], halves[m][1], [(w, remap(j), point, chord) for w, j, point, chord in halves[m][2]]) for m in rest],
            # (`pairs` also has the chains' links, by w: those of the members are the wing of all's own)
            pairs={(remap(i), remap(j)): w for (i, j), w in (pairs or {}).items() if i not in members and j not in members},
            chains=(
                [(remap(i), remap(j), w, r) for i, j, w, r in chain_list if i not in members and j not in members],
                [0.0] + [chained[m] for m in rest],
                [(tuple(remap(m) for m in e[0]), e[1], frozenset(remap(m) for m in e[2]), e[3]) for e in entries if not set(e[0]) & set(members)],
                [(remap(i), remap(j)) for i, j in (chains[3] if len(chains) > 3 else []) if i not in members and j not in members],
                {(remap(i), 0 if j in members else remap(j), m): v for (i, j, m), v in (chains[4] if len(chains) > 4 else {}).items() if i not in members},
            ),
            # The T layout of `plain` (`_tee_blend`) on the other wings, as there (int41: else a tail's vertices at a fin
            # off them were unmoved in J alone)
            tees={remap(m): v for m, v in (tees or {}).items() if m not in members} or None,
            tee_vortices=tuple((remap(i), remap(j), m, s) for i, j, m, s in (tee_vortices or ()) if i not in members and j not in members) or None,
        )
        ### Where each strip and panel of the pieces is in J. A member's strips: by section (after the sections of the
        # members before it; a flipped member's in the opposite order), inner or outer (swapped if flipped), and side
        start_sJ = onp.cumsum([0] + [len(sJ["side"])] + [n_s[m] for m in rest])
        index = {(int(x), float(o), float(sd)): i for i, (x, o, sd) in enumerate(zip(sJ["xsec"], sJ["outer"], sJ["side"]))}
        perm = []
        for m in range(n):
            if m not in members:
                perm.append(start_sJ[new_of[m]] + onp.arange(n_s[m]))
                continue
            before = sum(len(wing_properties[o]["chords"]) - 1 for o in members[: members.index(m)])
            n_sections = len(wing_properties[m]["chords"]) - 1
            f = -1 if m in flipped else 1
            sm = strips_list[m]
            perm.append(onp.array([
                index[(before + (n_sections - 1 - int(x) if f < 0 else int(x)), f * float(o), float(sd))]
                for x, o, sd in zip(sm["xsec"], sm["outer"], sm["side"])
            ]))
        perm = onp.concatenate(perm)
        perm2 = onp.concatenate([perm, perm + n_r])
        sign = onp.concatenate([onp.full(n_s[m], -1.0 if m in flipped else 1.0) for m in range(n)])
        sign2 = onp.concatenate([sign, sign])
        both_ways = lambda M: tall(sign) * M[perm][:, perm] * wide(sign)  # Strips x strips, from J's
        start_pJ = onp.cumsum([0] + [pn.n for pn in J.panels])
        panels_ofJ = lambda q: onp.arange(start_pJ[q], start_pJ[q + 1])
        ### The wings of the plain groups that hold the segment, and the others
        blended = sorted({m for g in plain.groups if set(g) & set(members) for m in g})
        others = [m for m in range(n) if m not in blended]
        weight = [W if m in blended else 0.0 for m in range(n)]
        for m in blended:
            kept[m] = kept[m] - W
        rows_J = onp.concatenate([panels_ofJ(0)] + [panels_ofJ(new_of[m]) for m in blended if m not in members])
        extra_R.append(guard(J.R[rows_J][:, perm2] * wide(sign2)))
        extra_TR.append(guard(J.TR[rows_J][:, perm2] * wide(sign2)))
        extra_owners.append(guard(W * J.owners[rows_J][:, perm]))
        extra_other.append(J.other_groups[rows_J][:, perm2])
        extra_folds += [folds[members[0]] * np.ones(J.panels[0].n)] + [folds[m] * np.ones(J.panels[new_of[m]].n) for m in blended if m not in members]
        if others:
            outside = onp.concatenate([panels_of(m) for m in others])
            outside_J = onp.concatenate([panels_ofJ(new_of[m]) for m in others])
            cols = onp.concatenate([panels_of(m) for m in blended])
            change = J.T[outside_J][:, rows_J] @ (J.R[rows_J][:, perm2] * wide(sign2)) - plain.T[outside][:, cols] @ plain.R[cols]
            TR = TR + _placement(outside, int(start_p[-1])) @ guard(W * change)
        on_strips = of_wings(weight)
        wash = wash + guard(W * (tall(sign2) * J.wash[perm2][:, perm] * wide(sign) - plain.wash))
        F_equal = F_equal + guard(on_strips * (J.F_ratio_equal[perm] - plain.F_ratio_equal))
        F_opposite = F_opposite + guard(on_strips * (J.F_ratio_opposite[perm] - plain.F_ratio_opposite))
        F_lifting_line = F_lifting_line + guard(on_strips * (J.F_lifting_line[perm] - plain.F_lifting_line))
        spread_equal = spread_equal + guard(tall(on_strips) * (both_ways(J.spread_equal) - plain.spread_equal))
        spread_ruled = spread_ruled + guard(tall(on_strips) * (both_ways(J.spread_ruled) - plain.spread_ruled))
        if plain.cross is not None or J.cross is not None:
            # (Rows: loads on the strips; columns: the components of the flow at the others, which do not flip, and their
            # normal velocity in their own axes, which flips with a flipped member's strips)
            zeros = (onp.zeros((n_r, n_r)),) * 3
            columns = (1.0, 1.0, wide(sign))
            cross = tuple(
                c + guard(tall(on_strips) * (tall(sign) * b[perm][:, perm] * flip - a))
                for c, a, b, flip in zip(cross or zeros, plain.cross or zeros, J.cross or zeros, columns)
            )
        # The spread over the wing of all of this segment (`WingStrips._pair_wake`): J's
        for x, (chain, w, parts) in enumerate(pair_spread):
            if tuple(chain) == members and w is W:
                own = onp.concatenate([onp.arange(start_s[m], start_s[m + 1]) for m in members])
                pair_spread[x] = (chain, w, tuple(guard(both_ways(M)[own][:, own]) for M in (J.spread_equal, J.spread_ruled)))
        # and the lifting line's response over the wing of all, for the opposite loads (`AirplaneWake`): J's
        for x, (chain, w, K) in enumerate(pair_response):
            if tuple(chain) == members and w is W:
                own = onp.concatenate([onp.arange(start_s[m], start_s[m + 1]) for m in members])
                pair_response[x] = (chain, w, guard(both_ways(J.response)[own][:, own]))
    of_panels = np.concatenate([kept[m] * np.ones(pn.n) for m, pn in enumerate(plain.panels)])
    return SimpleNamespace(
        R=np.concatenate([plain.R] + extra_R, axis=0),
        TR=np.concatenate([TR] + extra_TR, axis=0),
        owners=np.concatenate([tall(of_panels) * plain.owners] + extra_owners, axis=0),
        other_groups=onp.concatenate([plain.other_groups] + extra_other, axis=0),
        panel_folds=np.concatenate([np.concatenate([f * np.ones(pn.n) for f, pn in zip(folds, plain.panels)])] + extra_folds),
        wash=wash, F_ratio_equal=F_equal, F_ratio_opposite=F_opposite, F_lifting_line=F_lifting_line, spread_equal=spread_equal, spread_ruled=spread_ruled,
        cross=cross, pair_spread=pair_spread, response=plain.response, pair_response=pair_response,
    )


def _tee_layouts(plain: "_Wake", n_per_side: int) -> list[list[tuple[dict, tuple, Array | Scalar]]]:
    """
    A vertex of a wing's panels at a T on it (an end of another wing between its ends: a fin on a tail), so that the
    other wing's trailing vortices there meet a vertex and none passes close by a collocation point (a near-singular load,
    which jumped with the number of panels). The panels of a wing come from N panels per side, uniform in an angle u; the
    end is at u_f, between the vertices k and k + 1 (x = N u_f - k in [0, 1)). Two layouts, each with one vertex moved to
    u_f and the vertices between it and the ends stretched linearly (`_stretched`), blended by w = S(x) with S the
    C-infinity `_flat_step`, or by w = S(3 x - 1) where vertex k or k + 1 is next to an end (vertex k moved for x <= 2/3,
    vertex k + 1 for x >= 1/3). At x = 0 and 1 a moved vertex is where it was, and the layout that has weight on both
    sides of that point is the same there (vertex k moved, from both intervals): so the results are C-infinity in where
    the end is. (The two layouts' results differ by the discretization: by O(1 / N^2) with the stretch, which the blend's
    slope, O(N), turns into a swing of the slope of O(1 / N) across each interval; with one vertex moved alone they
    differed by O(1 / N), and the swing, a false local minimum of the drag at every interval, did not shrink with N.)
    Next to an end of the wing (its tip, or one side's root of a symmetric wing),
    which stays, today's layout takes the place of a move, for x <= 1/6 next to the first end (w = S(6 x - 1)) and
    x >= 5/6 next to the last (w = S(6 x - 4)), with the end's trailing vortex at that end in the wing's own equations and
    the wing's at the end in the other's (`_tees_at_vertices`): a moved vertex would leave a narrow panel there, and a
    fin's lowest collocation points would see the root's vortex next to it.
    A wing drawn from tip to tip counts from its middle, as a symmetric wing does, with both sides' vertices moved: so
    both drawings have the same panels. So do the halves of a wing drawn as two (`half_pairs`): the one whose root is its
    first end takes the T's of both, and moves the mirror image of each of its vertices on the other. (A half had no
    angle u, so a T on it had no vertex: a fin standing on one half had 20% less CY than on the same tail drawn as one
    symmetric Wing, referee33 M2.)

    Where a T on a symmetric wing's root sits is decided by symmetry: an end on the plane of symmetry (its y known to be 0)
    is at the root exactly (u_f = 0), whatever the wing's twist, taper or dihedral, and its vortices are moved there as
    next to any end. (A twisted root's quarter chord is off the fin's root in z: the two vortices were a near-singular pair
    of about 5e-4 of the chord, and a central fin's side force on a tail of -1 degree of twist jumped by a factor of 3
    with the number of panels.) The same layout holds on both sides of the root, so the results are C-infinity there; for
    a flat tail the moves change nothing.

    The structure (which end, on which wing, on which of its panels, in which interval k) is decided from the values: in
    an optimization, from the initial guess, and it holds (as `Wing._span_sign`). The place u_f, x and w follow the
    geometry by formulas, so that a model with variables gives the same results as with their values. A moved vertex
    moves by T (1 - S(6 |d| / D - 5)) of the way to u_f, with T the T's weight (how far the end is on the wing,
    `_junctions`), d = N u_f - (its own index) and D the number of panels between it and the nearer end: all the way
    wherever its layout has weight (|d| <= 1, or 5/6 next to an end) and the end is on the wing, and not at all from D
    panels away, where an optimizer may take the end, or where the end leaves the wing (as its vortices move by T,
    `_tees_at_vertices`): so no layout ever has a panel narrower than a sixth of its width (but the narrow panel between
    two T's together, below), and the
    results are C-infinity where an end leaves the wing (T is C-infinity, and 0 with all its derivatives there). Whether
    there is a T is structure too, from T > 0 at the values: an optimization whose initial guess has an end off the wing
    (a fin above its tail) has no T layouts there, also where the optimizer then puts the end on it, which gives the
    model without the vertex at the T (smooth, as T's other terms are); the same airplane with numbers gives the T's
    model. (With every T whose weight is a formula, the ends of all wings near any other wing in the y-z plane got
    layouts, which made such an optimization's functions a third larger.)

    Returns, for each wing with a T, its layouts with their weights (adding up to 1), each as ({wing: [(vertex, u), ...]},
    ((wing, end's wing, end, scale), ...), weight) for moved vertices and moved vortices (each by its T weight, times
    `scale` unless None). Every T on a wing (of those with weight at the values, if any) gets its vertex, and T's within a
    panel or two of each other share one, at their mean by their T weights, with their vortices moved onto the wing's
    vertices (each by the others' weights, so that as one end leaves the wing, the layouts become the others' and nothing
    jumps where it is dropped), by C-infinity weights of how far apart they are (below): so the result is the same in any
    order of the wings (one T on each wing, the first in their order, got a vertex before, and the vortices of the others
    stayed near the collocation points, which gave the near-singular loads of a fin without a vertex: twin fins 0.62 and
    -0.58 off the middle of a tail moved Cn by 5.3% with the order, and CL turned negative at one
    place of one of them). Twin fins drawn as two wings on a symmetric tail are mirror images, at one place on its right side,
    and share its vertex exactly, as before. T's together on today's panels also have a vertex each (`pair` in
    `layouts_at`): one more vertex per T, so that the panel between two neighbours is narrow, by a weight that is 0 where
    their ends touch each other's wings by the T rule (within 2% of their chords) and 1 beyond 4%, and their shared vertex
    by the rest. With only the shared vertex, between both roots, the tail's
    jump there stayed next to each fin's lowest collocation points: twin fins at -0.6 and 0.6 + d lost 11% of CL from
    d = 0 to 0.12, where a converged vortex lattice gains 5% (the fin nearer the tip is more of an end plate); now +5%.
    Split panels keep the shared vertex. The split panels of a wing that folds (a vertex
    at every cross-section) get the same, in the section of the T, with the section's own spacing. Without values (a bare symbol of CasADi, or
    JAX's tracing), an end off the plane of symmetry keeps today's layout.
    """
    panels = plain.panels
    # The halves of a wing drawn as two (`half_pairs`, by w = 1: a pair partly on is a state of its own), one with its
    # root first and the other last, are the two sides of one wing: the first takes the T's of both, the other's
    # mirrored onto it (u -> 1 - u), and each vertex that it moves moves its mirror image on the other (n - v), as a
    # symmetric wing's sides do, so that both drawings have the same panels
    partner_of: dict = {}
    for pair, w in plain.half_pairs.items():
        if not _is_zero_here(1 - w, layout=True) or any(panels[x].angle_of is None or panels[x].n_splits for x in pair):
            continue
        roots = [tuple(not _is_zero_here(r, layout=True) for r in panels[x].root_weights) for x in pair]
        if roots in ([(True, False), (False, True)], [(False, True), (True, False)]) and panels[pair[0]].per_side == panels[pair[1]].per_side:
            first, last = pair if roots[0][0] else pair[::-1]
            partner_of[first], partner_of[last] = last, None
    tees = []
    for i, pn in enumerate(panels):
        split = bool(pn.n_splits)  # A vertex at every cross-section: a T moves a vertex of its section
        if (pn.angle_of is None and not (split and pn.section_angle_of)) or (i in partner_of and partner_of[i] is None):
            continue
        symmetric = pn.bridge_row is not None
        partner = partner_of.get(i)
        n = n_per_side if split else (pn.per_side // 2 if pn.two_halves else pn.per_side)  # Per side (or section)
        vertices = pn.vertices[: pn.per_side + 1]
        positions = pn.edge_positions
        # The structure from values, by `hold()` (of an optimization: at the initial guess; without values, as of a
        # bare symbol or in `jax.jit()`, only what is known)
        a, d = vertices[:-1, 1:], vertices[1:, 1:] - vertices[:-1, 1:]
        found = []  # The T's on this wing (and on its other half)
        lines = {i: (vertices, a, d, positions)}  # (Of each wing whose T's this one takes)
        if partner is not None:
            v_p = panels[partner].vertices[: pn.per_side + 1]
            lines[partner] = (v_p, v_p[:-1, 1:], v_p[1:, 1:] - v_p[:-1, 1:], panels[partner].edge_positions)
        for i_t, j in itertools.product(lines, range(len(panels))):
            other, mirrored = panels[j], i_t != i
            vertices_t, a_t, d_t, positions_t = lines[i_t]
            for m, weight in enumerate(plain.tee_ends[j][i_t]):
                if _are_known_to_be_equal(weight, 0.0):
                    continue
                if other.bridge_row is not None:
                    vertex = 0 if m == 0 else (other.n - 1) // 2 + 1
                    chord = other.chord[0 if m == 0 else (other.n - 1) // 2]  # (The end's chord, as `_junctions` has it)
                else:
                    vertex = 0 if m == 0 else other.n_real
                    chord = other.chord[0 if m == 0 else other.n_real - 1]
                end = other.vertices[vertex]
                y = np.known_value(end[1])
                section = pn.vertex_section[1][0] if split else None
                if symmetric and y is not None and float(y) == 0.0:
                    u_f = 0.0  # On the plane of symmetry: at the root (its moves are by the T's weight, whatever it is)
                else:
                    # Held from the values: no T where its weight is 0 there (the docstring); else its side, and the
                    # panel that it is on
                    place = hold(
                        functools.partial(_tee_place, symmetric=symmetric),
                        vertices_t,
                        end,
                        weight,
                        same=lambda held, new, *_: new is None or held == new,  # (A T built, its weight 0: exact)
                        message="where an end of a wing meets another wing in AeroBuildup's wake (a T)",
                    )
                    if place is None:
                        continue
                    sign, p = place
                    if symmetric:
                        end = end * onp.array([1.0, sign, 1.0])  # Onto the right side
                    # Along panel p's line, not clipped to the panel: where an optimizer takes the end past the panel's
                    # end (p holds), u_f goes on with it, and the guard of the moves (below) returns the vertex smoothly
                    t = ((end[1] - a_t[p, 0]) * d_t[p, 0] + (end[2] - a_t[p, 1]) * d_t[p, 1]) / nonzero(d_t[p, 0] ** 2 + d_t[p, 1] ** 2)
                    along = positions_t[p] + t * (positions_t[p + 1] - positions_t[p])
                    if split:  # In the section of panel p, as a fraction of it
                        section = pn.vertex_section[p + 1][0]
                        if section is None or section not in pn.section_angle_of:  # (A step in the chord)
                            continue
                        ends = pn.section_ends
                        u_f = pn.section_angle_of[section]((along - ends[section]) / (ends[section + 1] - ends[section]))
                    else:
                        angle_of = panels[i_t].angle_of
                        assert angle_of is not None  # (Else no T on it, above)
                        u_f = angle_of((along - positions_t[0]) / (positions_t[-1] - positions_t[0]))
                    if mirrored:  # (The other half, from its tip: its mirror image's angle on this one)
                        u_f = 1 - u_f
                    if pn.two_halves:  # From the middle, as for the side of a symmetric wing; both sides' vertices move
                        u_f = np.abs(2 * u_f - 1)
                has_weight = hold(
                    lambda w: np.library_of(w) is None and bool(float(w) > 0),
                    weight,
                    same=lambda held, new, w: held or not new,  # (Built with a weight that is 0 at the solution: exact)
                    message="whether a T in AeroBuildup's wake has weight",
                )
                # Of T's together (below): the place by its C-infinity |u| from the root of a symmetric wing (or the middle of
                # one drawn from tip to tip), exact from a sixth of a panel on, where a T's own layouts start to move a
                # vertex: u_f is |.| of the place there (mirrored onto the right side), and a T on the plane of symmetry
                # (a central fin) within three panels of another kinked in its y as it crossed it
                folded = _soft_abs(u_f, 1 / (6 * n)) if (symmetric or pn.two_halves or partner is not None) else u_f
                found.append(SimpleNamespace(end=(i_t, j, m), section=section, u=u_f, folded=folded, weight=weight, has_weight=has_weight, chord=chord))
        if not found:
            continue
        # Every T with weight at the values (in an optimization: at its initial guess), else all (each at a root)
        found = [t for t in found if t.has_weight] or found

        def layouts_at(
            u_f: Scalar, weight: Scalar, section, own: tuple, ends: tuple, spread: SimpleNamespace | None = None,
        ) -> list[tuple[tuple[dict, tuple], Array | Scalar]]:
            """The two layouts of one vertex at u_f (of a T, or of T's together: `own`, their ends), with their shares.
            The ends `ends` (of T's together) move their vortices onto the wing's vertices in both, `own` in the layout
            without a moved vertex (next to an end of the wing). With `spread` (of T's together, in the order of their
            places: `gaps`, how far apart each two neighbours' vertices are as of a pair, s, along the wing's line in
            metres, with `chords` their ends' chords; `places(cut)`, where
            the vertices of the groups that the open cuts between neighbours leave are; `centre` and `span`, the middle
            and the width of the vertices with every cut open), each layout with a moved vertex also has the versions
            with these vertices (`pair`), each cut open by its weight sigma and closed by 1 - sigma, all closed being the
            one vertex."""
            k = hold(
                lambda u, n=n: min(int(onp.floor(n * float(u))), n - 1),
                u_f,
                message="which interval of a wing's panels a T is in, in AeroBuildup's wake",
            )
            x = n * u_f - k

            def move(v: int) -> tuple[dict, tuple]:
                # (Of a side, from the root.) The guard: all the way within 5/6 of the panels between the vertex and
                # the nearer end, back from there to that end, where the panels next to the end would vanish
                u = v / n + weight * (1 - _flat_step(6 * np.abs(n * u_f - v) / min(v, n - v) - 5)) * (u_f - v / n)
                if split:
                    return {i: [((section, v), u)]}, ends
                if partner is not None:  # (And its mirror image on the other half)
                    return {i: [(v, u)], partner: [(n - v, 1 - u)]}, ends
                return {i: [(n + v, (1 + u) / 2), (n - v, (1 - u) / 2)] if pn.two_halves else [(v, u)]}, ends

            def pair(v: int, spread: SimpleNamespace) -> list[tuple[tuple[dict, tuple], Array | Scalar | None]]:
                # T's together (option (a) of order21 for two; twin26's option (b) for more): vertex v and the rank-th
                # more next to it ("extra") move to u + o, with o the offsets of the groups' places from their middle
                # times g: at the T's where the guard g, taken at the farther end of the vertices, is 1 (all then lie
                # within 5/6 of the panels between v and the nearer end, and the guard shrinks their distances before any
                # could pass it). The panel between two neighbours is narrow where their gap s (in metres along the
                # wing) is small: each cut is open, the narrow panel with its own equation, only where neither end is
                # within the T rule's reach of the other (`_touching`: on it within 1% of the end's chord c, off it beyond
                # 2%), and fully from twice that, by the T rule's own step: sigma = S(((g s)^2 / (0.02 c)^2 - 1) / 3) for
                # each of the two ends' chords, their product, independently of the other cuts. Within the T rule's band
                # both wings are partly joined at those ends (`_junctions`), and with the narrow panel's own equation the
                # group's matrix passed through singular at two gaps there (1.3% and 1.8% c, with fins 0.15 to 2.4 high
                # and chords of 0.25 to 1: the triple-fin jump), where with the cut closed it stays regular, as it does
                # with the cut open beyond 2% c. Where a cut is closed both sides are one group (all closed: `move`), so
                # that the results are C-infinity as the T's come together or mirror each other (s = 0, where
                # |u_a - u_b| kinks, sigma is 0 with all its derivatives). (By S((log10(g s) + 4) / 2) of s in the wing's
                # panels, the weight of a split panel's own equation, the cut was open from 1e-2 of a panel, 0.3% c for
                # twin fins of chord 0.5 at y = 0.55 on a tail of semi-span 1: open through the T rule's whole band.) A
                # group's vertex is no nearer to its neighbour's than the gap of the cut between them (`places`), so a
                # narrow panel has at least the width of its weight. Where sigma is 0 a layout keeps a distance of 1e-6
                # of a panel, only to stay finite (the guard's term is 0 wherever sigma is not).
                # Returns each layout with its factor of the cuts' weights (None: 1), the layout None being `move`.
                centre = spread.centre
                u = v / n + weight * (1 - _flat_step(6 * np.abs(n * centre - v) / min(v, n - v) - 5)) * (centre - v / n)
                # (|n u - v| as (|.|^2 + 1/36)^(1/2), C-infinity and an upper bound, rounded within a sixth of a panel as the
                # moves' own guard: the step need not be flat where u passes v, next to an end with s above 5/3)
                g = weight * (1 - _flat_step(6 * (((n * centre - v) ** 2 + 1 / 36) ** 0.5 + spread.span / 2) / min(v, n - v) - 5))
                # (Structure: whether each sigma is 0 or 1 at the values, held in an optimization: mirror-image twin fins,
                # or fins more than 4% of their chords apart, build only one state of that cut)
                states: list[list[tuple[bool, Array | Scalar | None]]] = []
                for apart, (c_a, c_b) in zip(spread.gaps, spread.chords):
                    sigma = _flat_step(((g * apart) ** 2 / (0.02 * c_a) ** 2 - 1) / 3) * _flat_step(((g * apart) ** 2 / (0.02 * c_b) ** 2 - 1) / 3)
                    if _is_zero_here(sigma):
                        states.append([(False, None)])
                    elif _is_zero_here(1 - sigma):
                        states.append([(True, None)])
                    else:
                        states.append([(False, 1 - sigma), (True, sigma)])
                out: list[tuple[tuple[dict, tuple], Array | Scalar | None]] = []
                for state in itertools.product(*states):
                    factor = None
                    for _, f in state:
                        if f is not None:
                            factor = f if factor is None else factor * f
                    cut = tuple(is_open for is_open, _ in state)
                    if not any(cut):
                        out.append((move(v), factor))
                        continue
                    places = spread.places(cut)
                    gaps = [g * (n * np.abs(b - a)) for a, b in zip(places[:-1], places[1:])]
                    gaps = [gap + 1e-6 * (1 - _flat_step(gap / 1e-4)) for gap in gaps]
                    offsets = [(sum(gaps[:r]) - sum(gaps[r:])) / (2 * n) for r in range(len(places))]
                    if not all(cut):  # (From the middle of these vertices to the centre, that of all cuts open)
                        shift = g * ((places[0] + places[-1]) / 2 - centre)
                        offsets = [shift + o for o in offsets]
                    if pn.two_halves:
                        moves = [(n + v, (1 + u + offsets[0]) / 2)] + [(("extra", n + v, 1, r), (1 + u + o) / 2) for r, o in enumerate(offsets) if r]
                        moves += [(n - v, (1 - u - offsets[0]) / 2)] + [(("extra", n - v, -1, r), (1 - u - o) / 2) for r, o in enumerate(offsets) if r]
                    else:
                        moves = [(v, u + offsets[0])] + [(("extra", v, 1, r), u + o) for r, o in enumerate(offsets) if r]
                    if partner is not None:  # (And their mirror images on the other half)
                        mirror = [(n - v, 1 - u - offsets[0])] + [(("extra", n - v, -1, r), 1 - u - o) for r, o in enumerate(offsets) if r]
                        out.append((({i: moves, partner: mirror}, ends), factor))
                        continue
                    out.append((({i: moves}, ends), factor))
                return out

            alone = ({}, own)
            if k == 0:
                A, B, w = None, 1, _flat_step(6 * x - 1)
            elif k == n - 1:
                A, B, w = n - 1, None, _flat_step(6 * x - 4)
            else:
                # Over the whole interval, where neither vertex is next to an end (its guard holds it for a panel)
                A, B, w = k, k + 1, _flat_step(x) if 2 <= k <= n - 3 else _flat_step(3 * x - 1)
            out: list[tuple[tuple[dict, tuple], Array | Scalar]] = []
            for v, share in ((A, 1 - w), (B, w)):
                if v is None:
                    out.append((alone, share))
                    continue
                if spread is None or split:
                    out.append((move(v), share))
                    continue
                out += [(layout, share if factor is None else share * factor) for layout, factor in pair(v, spread)]
            return out

        # The T's that lie within a panel or two of each other in the same part (today's panels, or one section of
        # split panels) share one vertex, at their mean (by their T weights): two moved vertices would leave a panel too
        # narrow between them.
        # A pair at s = N |u_a - u_b| panels apart is together for s <= 2 and apart for s >= 3, by the weight of being
        # apart c = S(s - 2) (C-infinity, `_flat_step`), each pair independently; the clusters are the connected
        # components of the pairs together, each set of pairs by the product of its weights (they add up to 1). Apart
        # (c > 0) means s > 2, so two clusters' vertices lie in intervals two or more apart and never move the same
        # vertex; and the clusters of a set never interleave (a T between two of another cluster would be within 1.5
        # panels of one of them). The ends of a cluster of two or more take the wing's vertices by their vortices
        # (`_tees_at_vertices`), as an end next to the wing's end does. All of this is symmetric in the T's and so in
        # the order of the wings; one T is today's layout, and so are mirrored twin fins (s = 0: their mean is where both
        # are). Which pairs are apart, together, or between is structure from the values, held in an optimization.
        apart, together = [], []
        for f in range(len(found)):
            for g in range(f + 1, len(found)):
                if found[f].section != found[g].section:
                    continue  # (Different sections of split panels: each section's ends are vertices)
                s_ab = n * np.abs(found[f].folded - found[g].folded)
                kind = hold(
                    lambda s: 0.5 if np.library_of(s) is not None else (0.0 if float(s) <= 2 else 1.0 if float(s) >= 3 else 0.5),
                    s_ab,
                    message="whether two T's on a wing in AeroBuildup's wake share a vertex",
                )
                if kind == 0.0:
                    together.append((f, g))
                elif kind == 0.5:
                    apart.append((f, g, _flat_step(s_ab - 2)))
        # A T with two or more others that it may share a vertex with (its mates: together or between) is present by
        # p = w / (w + (1 - w) M), with w its T weight and M the chance that two or more of its mates have theirs (as if
        # independent), and else left out of the clusters (its vortex still moved onto the wing's vertices, by its T
        # weight): p is 0 where w is (with weight in two or more mates), so that as its end leaves the wing, it neither
        # takes a vertex nor joins two others into one cluster (which by the pairs' weights alone it did: three fins
        # jumped where one lifted off), and 1 where w is, or where at most one mate has weight (two T's then become one
        # T's layout by their pull, below). A T with one mate or none is always present.
        mates: list[list[Scalar]] = [[] for _ in found]
        for f, g in together + [(a, b) for a, b, _ in apart]:
            mates[f].append(found[g].weight)
            mates[g].append(found[f].weight)
        presence = []
        for t, of_mates in zip(found, mates):
            if len(of_mates) < 2:
                presence.append([(True, None)])
                continue
            none, one = 1.0, 0.0
            for r, w in enumerate(of_mates):
                none, others = none * (1 - w), w
                for q, o in enumerate(of_mates):
                    others = others if q == r else others * (1 - o)
                one = one + others
            both = t.weight + (1 - t.weight) * (1 - none - one)
            p = t.weight / np.where(both > 0, both, 1.0)
            presence.append([(True, None)] if _is_zero_here(1 - p) else [(True, p), (False, 1 - p)])
        partitions: dict = {}
        for state in itertools.product(*presence):
            present = [is_present for is_present, _ in state]
            for bits in itertools.product((False, True), repeat=len(apart)):
                share, joined = 1.0, [(a, b) for a, b in together if present[a] and present[b]]
                for _, f in state:
                    share = share if f is None else share * f
                for is_apart, (a, b, c) in zip(bits, apart):
                    if not (present[a] and present[b]):
                        if is_apart:  # (A pair with a T left out: one state, by weight 1)
                            share = 0.0
                        continue
                    share = share * (c if is_apart else 1 - c)
                    if not is_apart:
                        joined.append((a, b))
                if _are_known_to_be_equal(share, 0.0):
                    continue
                root = list(range(len(found)))
                for a, b in joined:
                    while root[a] != a:
                        a = root[a]
                    while root[b] != b:
                        b = root[b]
                    root[max(a, b)] = min(a, b)
                components: dict = {}
                for a in range(len(found)):
                    r = a
                    while root[r] != r:
                        r = root[r]
                    if present[a]:
                        components.setdefault(r, []).append(a)
                key = (tuple(tuple(c) for c in components.values()), tuple(a for a in range(len(found)) if not present[a]))
                partitions[key] = share if key not in partitions else partitions[key] + share
        alternatives = []
        for (key, left_out), share in partitions.items():
            combined = [({}, tuple((*found[a].end, None) for a in left_out), share)]
            for members in key:
                ts = [found[a] for a in members]
                own = tuple((*t.end, None) for t in ts)
                spread = None
                if len(ts) == 1:  # (One T: today's layout, exactly)
                    u_c, weight_c, ends = ts[0].u, ts[0].weight, ()
                else:
                    # As a member's T weight goes to 0 (its end leaving the wing), the cluster's layouts become those of
                    # the others, value and slope. Each member has its own vertex (`layouts_at`), at its own root where
                    # its weight is 1, the cuts between neighbours in the order of their places each open by the weight
                    # of the narrow panel there, and the groups that closed cuts leave sharing one vertex at their mean by
                    # the T weights. A group's place is pulled to its neighbours' by 1 - its union of weights, by their
                    # shares of the weights; and the gap of a cut is that of its two members as a pair, so that as one
                    # member's weight falls it is pulled to the other's root, where the cut closes with all its
                    # derivatives (a member that has two or more mates is left out first, above). Each member's vortex
                    # moves onto the wing's vertices by the union of the others' weights (where they have none, the
                    # vertex is at its own place). Each is a C-infinity function of the weights that equals the others'
                    # layouts where one is 0, and a T's weight is flat to all orders there (`_touching`), so the results
                    # are as smooth as where that T is dropped, at weight 0 by structure. At weights 1 every member has
                    # its vertex at its root. (By the plain mean, the shared vertex of two stayed between both roots until
                    # it jumped to the other's root: CY by 0.5%, Cn 1.9%; three fins kept one shared vertex, and jumped
                    # by CL 1.2-3.9% and Cl 8-9% where one lifted off.)
                    # (Members known to be at one place, as mirror-image twin fins or fins at a root: that place, for
                    # any weights, also where they have no values, as in `torch.vmap()`)
                    def at_one_place(group: list) -> bool:
                        places = [np.known_value(t.folded) for t in group]
                        return all(p is not None and float(p) == float(places[0]) for p in places)

                    def mean_of(group: list) -> tuple[Scalar, Scalar]:  # (Its place and union of weights)
                        if len(group) == 1:
                            return group[0].folded, group[0].weight
                        total = sum(t.weight for t in group)
                        safe = np.where(total > 0, total, 1.0)  # (No weight: no move, whatever the mean)
                        rest = 1.0
                        for t in group:
                            rest = rest * (1 - t.weight)
                        return group[0].folded if at_one_place(group) else sum(t.weight * t.folded for t in group) / safe, 1 - rest

                    def pulled(f: Scalar, w: Scalar, neighbours: list) -> Scalar:
                        total = sum([w] + [w_n for _, w_n in neighbours])
                        safe = np.where(total > 0, total, 1.0)
                        return f + sum((1 - w) * (w_n / safe) * (f_n - f) for f_n, w_n in neighbours)

                    ends = []
                    for t in ts:
                        others = 1.0
                        for o in ts:
                            others = others if o is t else others * (1 - o.weight)
                        ends.append((*t.end, 1 - others))
                    ends = tuple(ends)
                    u_c, weight_c = mean_of(ts)
                    order = None if split else list(range(len(ts)))  # (Split panels: one shared vertex)
                    if len(ts) > 2 and not split:  # (The order of their places, held; without values, one shared vertex)
                        order = hold(
                            lambda *f: None if np.library_of(f) is not None else [int(r) for r in onp.argsort([float(x) for x in f], kind="stable")],
                            *[t.folded for t in ts],
                            message="the order of T's together on a wing in AeroBuildup's wake",
                        )
                    if order is not None:
                        group = [ts[r] for r in order]
                        one_place = at_one_place(group)
                        # (In metres along the wing's line, from the root of a side or the middle of a wing drawn from tip
                        # to tip, by its spacing of the angle u: `_WingPanels`)
                        length = (positions[-1] - positions[0]) / (2 if pn.two_halves else 1)
                        if symmetric or pn.two_halves:
                            metres = lambda f, length=length: length * np.sin(np.pi / 2 * f)
                        else:
                            metres = lambda f, length=length: length * (1 - np.cos(np.pi * f)) / 2
                        gaps, chords = [], []
                        for a, b in zip(group[:-1], group[1:]):
                            chords.append((a.chord, b.chord))
                            if one_place or at_one_place([a, b]):
                                gaps.append(np.abs(metres(b.folded) - metres(a.folded)))
                            else:
                                pulled_a, pulled_b = pulled(a.folded, a.weight, [(b.folded, b.weight)]), pulled(b.folded, b.weight, [(a.folded, a.weight)])
                                gaps.append(np.abs(metres(pulled_b) - metres(pulled_a)))

                        def places(cut: tuple, group=group, one_place=one_place) -> list:
                            parts, start = [], 0
                            for r, is_open in enumerate(cut):
                                if is_open:
                                    parts.append(mean_of(group[start : r + 1]))
                                    start = r + 1
                            parts.append(mean_of(group[start:]))
                            if one_place:
                                return [f for f, _ in parts]
                            return [pulled(f, w, parts[max(r - 1, 0) : r] + parts[r + 1 : r + 2]) for r, (f, w) in enumerate(parts)]

                        every = places((True,) * len(gaps))
                        centre = (every[0] + every[-1]) / 2  # (The middle of the vertices with every cut open)
                        spread = SimpleNamespace(gaps=gaps, chords=chords, places=places, centre=centre, span=n * np.abs(every[-1] - every[0]))
                combined = [
                    ({**moves, **{w: moves.get(w, []) + v for w, v in layout[0].items()}}, vortices + layout[1], weight * part)
                    for moves, vortices, weight in combined
                    for layout, part in layouts_at(u_c, weight_c, ts[0].section, own, ends, spread)
                    if not _are_known_to_be_equal(part, 0.0)
                ]
            alternatives += combined
        tees.append(alternatives)
    return tees


def _tee_place(vertices, end, weight, symmetric: bool) -> tuple[float, int] | None:
    """For `_tee_layouts`, from values (`hold()`): None if the T has no weight, or has no values (a bare symbol of
    CasADi, or JAX's tracing), else the side of the end (1 or -1: onto the right side of a symmetric wing) and the panel
    of the wing that it is nearest to, in the y-z plane."""
    if np.library_of([vertices, end, weight]) is not None:
        return None
    vertices, end = onp.asarray(vertices, dtype=float), onp.asarray(end, dtype=float).ravel()
    if not (float(weight) > 0 and onp.all(onp.isfinite(end)) and onp.all(onp.isfinite(vertices))):
        return None
    sign = float(onp.sign(end[1]) or 1.0) if symmetric else 1.0
    end = end * onp.array([1.0, sign, 1.0])
    a, d = vertices[:-1, 1:], vertices[1:, 1:] - vertices[:-1, 1:]
    t = onp.clip(onp.sum((end[1:] - a) * d, axis=1) / (onp.sum(d**2, axis=1) + 1e-300), 0, 1)
    return sign, int(onp.argmin(onp.sum((a + t[:, None] * d - end[1:]) ** 2, axis=1)))


def _tee_combinations(layouts: list[list[tuple[dict, tuple, Scalar]]]) -> list[tuple[dict, tuple, Scalar]]:
    """Every combination of the T's layouts (`_tee_layouts`: of each wing, its layouts with their shares) that has
    weight, with the product of their weights: (moved vertices, moved vortices, weight)."""
    combinations = [({}, (), 1.0)]
    for of_wing in layouts:
        combinations = [
            ({**moves, **layout}, vortices + more, weight * share)
            for moves, vortices, weight in combinations
            for layout, more, share in of_wing
        ]
    return combinations if layouts else []


def _tee_blend(
    wings: list[Wing], wing_properties: list[dict], strips_list: list[dict], n_per_side: int, ends_outside: list | None,
    halves: list | None, pairs: dict | None, chains: tuple | None, combinations: list, folds: list, split: bool = False,
) -> SimpleNamespace:
    """
    The plain wake of the layouts of the T's (`_tee_combinations`), blended by their weights as the fold blend does: the
    induced drag of each strip from the panels of all layouts, each by its weight (R, TR and owners concatenated), and
    everything else blended. With `panel_folds`, the fold weight of each of these panels, for `AirplaneWake`. With chains,
    each layout's wake with the wings of all of their segments blended in (`_joined_plain`; whose own panels have today's
    layout), so that where their weights are 0, as the values of variables may give, the results are those without.
    With `split`, the same of the split panels (a vertex at every cross-section), with their lifting line's responses,
    and the wings of all's split panels (int41: as `AirplaneWake` without T's, cwing41).
    """
    parts = []
    for moves, vortices, _ in combinations:
        x = _Wake(
            wings, wing_properties, strips_list, n_per_side, split=split, ends_outside=ends_outside, halves=halves, pairs=pairs,
            chains=chains, tees=moves or None, tee_vortices=vortices or None,
        )
        joined = None
        if chains is not None and chains[0]:
            joined = _joined_plain(
                wings, wing_properties, strips_list, n_per_side, ends_outside, halves, pairs, chains, x, folds, split=split,
                tees=moves or None, tee_vortices=vortices or None,
            )
        parts.append(joined or SimpleNamespace(
            R=x.R, TR=x.TR, owners=x.owners, wash=x.wash, F_ratio_equal=x.F_ratio_equal, F_ratio_opposite=x.F_ratio_opposite,
            F_lifting_line=x.F_lifting_line,
            spread_equal=x.spread_equal, spread_ruled=x.spread_ruled, cross=x.cross, pair_spread=x.pair_spread,
            panel_folds=np.concatenate([f * np.ones(pn.n) for f, pn in zip(folds, x.panels)]),
            response=x.response, pair_response=x.pair_response, other_groups=x.other_groups,
        ))
    if len(parts) == 1:  # (Its weight is 1)
        return parts[0]
    weights = [weight for _, _, weight in combinations]
    wakes = parts
    mix = lambda values: sum(weight * value for weight, value in zip(weights, values))
    cross = None
    if any(x.cross is not None for x in wakes):
        zeros = (onp.zeros(np.shape(wakes[0].wash)[1:] * 2),) * 3
        cross = tuple(mix(terms) for terms in zip(*[x.cross or zeros for x in wakes]))
    return SimpleNamespace(
        R=np.concatenate([x.R for x in wakes], axis=0),
        TR=np.concatenate([x.TR for x in wakes], axis=0),
        owners=np.concatenate([weight * x.owners for weight, x in zip(weights, wakes)], axis=0),
        other_groups=onp.concatenate([x.other_groups for x in wakes], axis=0),
        wash=mix([x.wash for x in wakes]),
        F_ratio_equal=mix([x.F_ratio_equal for x in wakes]),
        F_ratio_opposite=mix([x.F_ratio_opposite for x in wakes]),
        F_lifting_line=mix([x.F_lifting_line for x in wakes]),
        spread_equal=mix([x.spread_equal for x in wakes]),
        spread_ruled=mix([x.spread_ruled for x in wakes]),
        cross=cross,
        pair_spread=[
            (of_all[0][0], of_all[0][1], tuple(mix(terms) for terms in zip(*[entry[2] for entry in of_all])))
            for of_all in zip(*[x.pair_spread for x in wakes])
        ],
        panel_folds=np.concatenate([x.panel_folds for x in wakes]),
        response=mix([x.response for x in wakes]),
        pair_response=[
            (of_all[0][0], of_all[0][1], mix([entry[2] for entry in of_all])) for of_all in zip(*[x.pair_response for x in wakes])
        ],
    )


def _impossible_wakes(layouts: list[tuple[list[str], onp.ndarray]], *values: onp.ndarray) -> str | None:
    """
    Of the wakes of a run of `AeroBuildup`, what is impossible, or None. Of each state of the wings' structure, `layouts`
    has the names of its wings and the wing of each strip, and `values` the loads and its wake's R, TR and owners (see
    `_Wake`). Impossible is the induced drag of a group of wings from their own wake alone below zero, by more than the
    rounding of its terms, at some operating point: it is the kinetic energy that their wake leaves behind per unit of
    length, which no loads can make negative (that of one wing in another's wake, as in formation, can be). The groups
    are the wings whose strips share the load of a panel (a row of R) in any layout, each a closed system of vortices.
    Where wings fold back close to themselves, as a C-wing or a box wing with a small gap, the lifting line has poles,
    finite and absurd: at some of them, it says so.
    """
    found: list[tuple] = []  # The names of the wings of each group whose wake is impossible
    for k, (names, wing_of) in enumerate(layouts):
        loads, R, TR, owners = values[4 * k : 4 * k + 4]
        eps = _precision(loads, R, TR)
        loads, R, TR, owners = (onp.atleast_2d(onp.asarray(x, dtype=float)) for x in (loads, R, TR, owners))
        n_r = owners.shape[1]
        linked = (R[:, :n_r] != 0) | (R[:, n_r:] != 0)
        group = onp.arange(n_r)  # The least strip of each strip's group, by passes over the rows
        while True:
            of_rows = onp.where(linked, group, n_r).min(axis=1, initial=n_r)
            new = onp.minimum(group, onp.where(linked, tall(of_rows), n_r).min(axis=0, initial=n_r))
            if onp.array_equal(new, group):
                break
            group = new
        weight = owners.sum(axis=1)
        for g in onp.unique(group):
            own = onp.where(onp.tile(group == g, 2), loads, 0.0)
            with onp.errstate(invalid="ignore", over="ignore"):
                gamma, wash = own @ R.T, own @ TR.T
                drag = (gamma * wash) @ weight
                rounding = (R.shape[0] + 2 * n_r) * eps * ((onp.abs(gamma) * (onp.abs(own) @ onp.abs(TR).T)) @ onp.abs(weight))
            wings = tuple(sorted({names[i] for i in wing_of[onp.flatnonzero(group == g)]}, key=names.index))
            if onp.any(drag < -rounding):
                found.append(wings)
    if not found:
        return None
    wings = "; ".join(", ".join(names) for names in dict.fromkeys(found))
    return (
        f"AeroBuildup's wake is impossible: at the wings {wings}, their induced drag is below zero, which no flow can "
        "give. Its lifting line has a pole there, as where wings fold back close to themselves (a C-wing, or a box wing "
        "with a small gap), so all of their forces may be far off. Move these parts of the wings farther apart, or analyze "
        "this airplane with `asb.VortexLatticeMethod`."
    )


class AirplaneWake:
    """
    The wake of all wings (see `_Wake`). A wing with sections in a straight line has today's panels, independent of how
    it is split into sections; a wing that folds (a winglet, a C-wing, a box wing) has a panel vertex at every
    cross-section, so that no panel cuts across a fold, and the loads of each section from its own strips. Between, the
    results of both are blended by `_fold_weight` of each wing: the induced drag of its strips, the velocities that its
    loads induce, and its 3D factors. The split panels are computed only if some wing may fold.
    """

    def __init__(
        self,
        wings: list[Wing],
        wing_properties: list[dict],
        strips_list: list[dict],
        slices: list[slice],
        n_per_side: int = N_PER_SIDE,
        ends_outside: list | None = None,
        halves: list | None = None,
        pairs: dict | None = None,
        chains: tuple | None = None,
    ):
        self.response_opposite = None  # Set below
        # With several groups of touching wings, the blocks of R, TR (rows) and owners of each group, which are 0 elsewhere:
        # (its strips, R, TR, owners), for products with fewer zeros
        self.of_groups = None
        folds = [_fold_weight(w, p) if len(p["quarter_chords"]) > 2 else 0.0 for w, p in zip(wings, wing_properties)]
        # The halves of a wing drawn as two (`pairs`, by w) take the fold weight of the wing of both, which counts the
        # cross-sections of both halves, as that of a symmetric wing counts those of both sides
        own_folds = list(folds)
        # (A chain's has the fold at the junction too: `WingStrips._add_chain`.)
        for members, w, _, junction_folds in chains[2] if chains else []:
            rest = 1.0
            for m in members:
                rest = rest * (1 - own_folds[m])
            for f_x in junction_folds:
                rest = rest * (1 - f_x)
            both = 1 - rest
            if not (_is_zero_here(both) and all(_is_zero_here(own_folds[m]) for m in members)):
                for m in members:
                    folds[m] = folds[m] + w * (both - own_folds[m])
        no_folds = all(_is_zero_here(f) for f in folds)  # The split panels would have no weight
        # A vertex at each T: the wakes of its two layouts, blended (`_tee_layouts`), in place of the plain wake. The plain
        # wake stops where its T's are known, unless it has none or the T moves vortices only.
        plain = _Wake(
            wings, wing_properties, strips_list, n_per_side, split=False, ends_outside=ends_outside, halves=halves, pairs=pairs,
            chains=chains, find_tees=True,
        )
        self.tees_partial = plain.tees_partial  # For `WingStrips`, which makes each a state of its own
        if self.tees_partial:
            return
        joined = None
        if plain.layouts:
            joined = _tee_blend(wings, wing_properties, strips_list, n_per_side, ends_outside, halves, pairs, chains, plain.layouts, folds)
        elif chains is not None and chains[0]:  # The plain panels of the wing of all members of each chain (`_joined_plain`)
            joined = _joined_plain(wings, wing_properties, strips_list, n_per_side, ends_outside, halves, pairs, chains, plain, folds)
        P = plain if joined is None else joined
        self.R, self.TR, self.owners, self.wash = P.R, P.TR, P.owners, P.wash
        self.F_ratio_equal, self.F_ratio_opposite = P.F_ratio_equal, P.F_ratio_opposite
        self.F_lifting_line = P.F_lifting_line
        self.spread_equal, self.spread_ruled = P.spread_equal, P.spread_ruled
        self.cross, self.pair_spread = P.cross, P.pair_spread  # pair_spread: [((i, j), w, (spread, ruled))]
        n_s = [len(s["side"]) for s in strips_list]
        slices = [slice(a, b) for a, b in zip(onp.cumsum([0] + n_s)[:-1], onp.cumsum(n_s))]

        def with_pairs(response: Array, pair_response: list) -> Array:
            """The response of each wing's strips, with that of the wing of all of each pair or chain, by its weight w, in
            place of each member's own"""
            for members, w, K in pair_response:
                blocks = [[None] * len(wings) for _ in wings]
                o = onp.cumsum([0] + [n_s[m] for m in members])
                for x, a in enumerate(members):
                    for y, b in enumerate(members):
                        blocks[a][b] = w * (K[o[x] : o[x + 1], o[y] : o[y + 1]] - response[slices[a], slices[b]])
                response = response + np.concatenate(
                    [np.concatenate([np.zeros((n_s[a], n_s[b])) if blocks[a][b] is None else blocks[a][b] for b in range(len(wings))], axis=1) for a in range(len(wings))],
                    axis=0,
                )
            return response

        # The loads that are opposite on both sides take the lifting line's response K (strips x strips, `_spread`), as
        # the equal ones take its load shape: alpha_eff = (F / F_0) K alpha (`aero_buildup`), with alpha the opposite part
        # of the strips' circulation per unit of their speed, F the strips' own 3D factor for opposite loads and F_0 the
        # same at Mach 0, so that K keeps the strips' compressibility. The strips' own response (F alone) is local, so its
        # error follows the load's shape: a V in sideslip (a uniform opposite incidence) took the formula's 5% excess, a
        # rectangle in roll 17% too much damping, a taper of 0.3 4% too little, and a winglet's side force put none of its
        # end-plate load on the wing. A wing that folds takes the split panels' K, by its fold weight (below).
        self.response_opposite = with_pairs(P.response, P.pair_response)
        if no_folds:
            if joined is None and plain.blocks is not None:
                n_r = np.shape(plain.owners)[1]
                self.of_groups = [
                    (strips, plain.R[onp.ix_(rows, onp.concatenate([strips, strips + n_r]))], plain.TR[rows], plain.owners[onp.ix_(rows, strips)])
                    for rows, strips in plain.blocks
                ]
            return
        split = _Wake(
            wings, wing_properties, strips_list, n_per_side, split=True, ends_outside=ends_outside, halves=halves, pairs=pairs, chains=chains,
            find_tees=True,
        )
        of_split = None
        if split.layouts:  # A vertex at each T on the split panels too, as on the plain ones
            split = _tee_blend(wings, wing_properties, strips_list, n_per_side, ends_outside, halves, pairs, chains, split.layouts, folds, split=True)
            of_split = split.panel_folds
        elif chains is not None and chains[0]:
            # The split panels of the wing of all of each chain, as drawn as one `Wing` (cwing41: a member's panels narrower
            # than the wing of all's take the load interpolated from their neighbours across the junctions, as there)
            joined_split = _joined_plain(wings, wing_properties, strips_list, n_per_side, ends_outside, halves, pairs, chains, split, folds, split=True)
            if joined_split is not None:
                split, of_split = joined_split, joined_split.panel_folds
        # The spread over both halves of a pair, and their lifting line's response, blended as each wing's
        self.pair_spread = []
        for (members, w, a_parts), (_, _, b_parts) in zip(P.pair_spread, split.pair_spread):
            rows = np.concatenate([folds[m] * np.ones(n_s[m]) for m in members])
            self.pair_spread.append((members, w, tuple(tall(1 - rows) * a + tall(rows) * b for a, b in zip(a_parts, b_parts))))
        response = with_pairs(split.response, split.pair_response)
        of_strips = np.concatenate([f * np.ones(m) for f, m in zip(folds, n_s)])
        of_plain = np.concatenate([f * np.ones(pn.n) for f, pn in zip(folds, plain.panels)]) if joined is None else joined.panel_folds
        if of_split is None:
            of_split = np.concatenate([f * np.ones(pn.n) for f, pn in zip(folds, split.panels)])
        # The induced drag of each strip: (1 - w) of the plain panels' and w of the split ones'
        self.R = np.concatenate([P.R, split.R], axis=0)
        self.TR = np.concatenate([P.TR, split.TR], axis=0)
        self.owners = np.concatenate([tall(1 - of_plain) * P.owners, tall(of_split) * split.owners], axis=0)
        # The induced drag of a pair of wings in different groups takes the split panels where either folds: the plain ones
        # by (1 - f_a) (1 - f_b), with f_a the fold weight of the wing of the panel and f_b of the strip whose load induces
        # it. Else a wing that does not fold (a tail) took the loads of a folding wing's plain panels, which cut across
        # its folds (jump43: a C-wing's plain solve is singular at a height of 0.05 c, where its own terms take the split one)
        to_split = wide(np.concatenate([of_strips, of_strips]))
        if not _is_zero_here(split.other_groups * to_split):
            self.R = np.concatenate([self.R, split.R], axis=0)
            self.TR = np.concatenate([P.TR * (1 - P.other_groups * to_split), split.TR, split.TR * split.other_groups * to_split], axis=0)
            self.owners = np.concatenate([self.owners, tall(1 - of_split) * split.owners], axis=0)
        inducing = tall(np.concatenate([of_strips, of_strips]))
        self.wash = (1 - inducing) * P.wash + inducing * split.wash
        self.F_ratio_equal = (1 - of_strips) * P.F_ratio_equal + of_strips * split.F_ratio_equal
        self.F_ratio_opposite = (1 - of_strips) * P.F_ratio_opposite + of_strips * split.F_ratio_opposite
        self.F_lifting_line = (1 - of_strips) * P.F_lifting_line + of_strips * split.F_lifting_line
        self.spread_equal = tall(1 - of_strips) * P.spread_equal + tall(of_strips) * split.spread_equal
        self.spread_ruled = tall(1 - of_strips) * P.spread_ruled + tall(of_strips) * split.spread_ruled
        self.response_opposite = tall(1 - of_strips) * self.response_opposite + tall(of_strips) * response
        if P.cross is not None or split.cross is not None:  # By the fold weight of the wing that takes the load
            zeros = (onp.zeros((len(of_strips), len(of_strips))),) * 3
            self.cross = tuple(
                tall(1 - of_strips) * a + tall(of_strips) * b
                for a, b in zip(P.cross or zeros, split.cross or zeros)
            )


class _Wake:
    """
    Constant matrices of the wake model, over the strips of all wings (in `WingStrips`' order) and the panels (with
    `split`, a vertex at every cross-section).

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
        n_per_side: int,
        split: bool,
        ends_outside: list | None = None,
        halves: list | None = None,
        pairs: dict | None = None,
        chains: tuple | None = None,
        tees: dict | None = None,
        tee_vortices: tuple | None = None,
        find_tees: bool = False,
    ):
        halves = halves or [None] * len(wings)
        chain_list, chained = (chains[0], chains[1]) if chains else ([], [0.0] * len(wings))
        entries = chains[2] if chains else []  # `WingStrips._pair_halves`: ((i, j), w, the wing that counts with -1, fold)
        half_pairs = pairs or {}  # (i, j) -> w of wings drawn as the two halves of one (`WingStrips._pair_halves`)
        snaps = [[] for _ in wings]
        for i, j, w, reverse in chain_list:  # The chained wing's end at the junction, onto the other's tip
            snaps[j].append((w, wing_properties[i]["quarter_chords"][-1], reverse))
        panels = [
            _WingPanels(w, p, s, n_per_side, split, h, c, sn, (tees or {}).get(i))
            for i, (w, p, s, h, c, sn) in enumerate(zip(wings, wing_properties, strips_list, halves, chained, snaps))
        ]
        # Of each symmetric wing: how far other surfaces fill its root gap (`_gap_cover`), where its roots are ends
        covers = [_gap_cover(i, wings, wing_properties) for i in range(len(wings))]
        n_wings = len(panels)
        x_hat = np.array([1.0, 0.0, 0.0])

        ### Each wing's panels
        for pn in panels:
            is_bridge = (np.arange(pn.n) == (pn.n - 1 if pn.bridge_row is not None else -1)) | (np.arange(pn.n) >= pn.n_real)
            pn.is_bridge = is_bridge * 1.0
            width = _yz_width(pn.left, pn.right)
            # A panel of a wing that folds can be much narrower than the others (in a short section, or along a step in
            # the chord): its trailing vortices then lie closer to each other than their core reaches, and the wash at
            # its middle is that of its own two vortices. Its own equation then would not hold its load, and its drag
            # in the Trefftz plane would be wrong: it takes the load interpolated from its neighbours instead, and its
            # width (for its lift and drag) goes to 0. The weight goes smoothly from 1 above 1/100 of the wing's mean
            # panel width to 0 below 1/10,000, so all panels of regular sections keep their own equations exactly.
            pn.own_equation = 1.0
            if pn.n_splits:
                local = np.concatenate([pn.local_width, pn.local_width, np.ones(1)]) if pn.bridge_row is not None else pn.local_width
                pn.own_equation = _smooth_step((np.log10(np.fmax(width / local, 1e-4)) + 4) / 2) * (1 - is_bridge) + is_bridge
                width = width * pn.own_equation
            pn.width = width * (1 - is_bridge)  # The bridge carries no lift of its own
            d = pn.right - pn.left
            normal = np.stack([0 * d[:, 0], -d[:, 2], d[:, 1]], axis=1)  # x_hat cross d
            normal = normal / tall(np.sum(normal**2, axis=1) + 1e-30) ** 0.5
            pn.normal = normal * tall(1 - is_bridge) + tall(is_bridge) * np.array([0.0, 0.0, 1.0])
        # Across the junction of a wing drawn as two halves, the trailing vorticity of the other half's root vertex and of
        # the bridge's vertex there (both at that root) spreads between the middles of the panels on both sides of it,
        # that half's last and the bridge, as at any vertex within a wing (and as at the roots of a symmetric wing), by w
        for pn in panels:
            for b, (w, j) in enumerate(pn.junction_bridges):
                other = panels[j]
                last = other.n_real  # The other half's last vertex (at its root)
                own = pn.n_real + 1 + b  # The bridge's vertex there
                vertex, middle, middle_other = other.vertices[last], pn.middles[pn.n_real + b], other.middles[other.n_real - 1]
                # (Added to what other bridges at the same root moved: the weights of all pairs at one end add up to at most 1)
                moved = lambda a, i, change: a + tall(np.eye(np.shape(a)[0])[i]) * wide(change)
                other.sheet_b = moved(other.sheet_b, last, w * (middle - vertex))
                pn.sheet_b = moved(pn.sheet_b, own, w * (middle_other - vertex))
                pn.sheet_b = moved(pn.sheet_b, 0, w * (middle - pn.vertices[0]))  # This half's root, its first vertex
        # At the junction of a chain (a symmetric wing j whose root lies on the tip of the symmetric wing i), on both sides:
        # the trailing vorticity of i's tip and of j's root spreads between i's last panel's middle and j's first's, as at a
        # cross-section within a wing, by w (`WingStrips._pair_halves`)
        for i, j, w, reverse in chain_list:
            a, b = panels[i], panels[j]
            k_a, k_b = (a.n - 1) // 2, (b.n - 1) // 2
            moved = lambda array, row, change: array + tall(np.eye(np.shape(array)[0])[row]) * wide(change)
            for side in (0, 1):  # Right, then left
                tip, last = (k_a, k_a - 1) if side == 0 else (2 * k_a + 1, 2 * k_a - 1)
                if not reverse:  # j's root (between its first panel and its bridge) on i's tip
                    root, first = (0, 0) if side == 0 else (k_b + 1, k_b)
                    a.sheet_b = moved(a.sheet_b, tip, w * (b.middles[first] - a.vertices[tip]))
                    b.sheet_b = moved(b.sheet_b, root, w * (a.middles[last] - b.middles[2 * k_b]))
                else:  # j's tip on i's tip; j's root is the tip of the wing of both, with no bridge
                    tip_b, last_b = (k_b, k_b - 1) if side == 0 else (2 * k_b + 1, 2 * k_b - 1)
                    a.sheet_b = moved(a.sheet_b, tip, w * (b.middles[last_b] - a.vertices[tip]))
                    b.sheet_b = moved(b.sheet_b, tip_b, w * (a.middles[last] - b.vertices[tip_b]))
                    # (As far as j's root has a gap at the plane (`_has_gap`). On the plane, it goes on into its mirror
                    # image across its bridge, and the wing of all with its mirror image is a closed loop, as a diamond
                    # drawn as one Wing, whose last cross-section on the plane has no tip either: `closed` in `_WingPanels`)
                    root = 0 if side == 0 else k_b + 1
                    open_root = _has_gap(b.root_gap, b.root_chord)
                    if not _is_zero_here(open_root):
                        b.sheet_b = moved(b.sheet_b, root, w * open_root * (b.vertices[root] - b.middles[2 * k_b]))
        # A root that is an end by the cover of its gap (`_gap_cover`) sheds its vortex there: its sheet runs from the
        # first panel's middle to the root, not on across the gap to the bridge's middle, by the cover (as a chain's
        # root that is a tip, above), where no chain has moved it already
        for pn, cover, c in zip(panels, covers, chained):
            if not _is_zero_here(cover):
                k = (pn.n - 1) // 2
                for root in (0, k + 1):
                    change = cover * (1 - c) * (pn.vertices[root] - pn.middles[2 * k])
                    pn.sheet_b = pn.sheet_b + tall(np.eye(np.shape(pn.sheet_b)[0])[root]) * wide(change)
        self.panels = panels  # For `AirplaneWake`: the panels of each wing
        # Of each pair of members of a chain: the weight that both are in one wing of all, the sum of the weights of the
        # segments that hold both (`WingStrips._add_chains`; the halves' entries, which have no junction folds, are
        # `half_pairs`)
        chain_pairs: dict = {}
        for members, w, _, junction_folds in entries:
            for a in members if junction_folds else []:
                for b in members:
                    if a != b:
                        chain_pairs[(a, b)] = chain_pairs.get((a, b), 0.0) + w
        self.groups, junction, root_touch, outside, gaps, tee, tee_ends, edges, self.tees_partial = _junctions(
            panels, ends_outside, half_pairs, chain_list, chains[3] if chains and len(chains) > 3 else None,
            chains[4] if chains and len(chains) > 4 else None, chain_pairs=chain_pairs,
        )
        self.tee_ends, self.half_pairs = tee_ends, half_pairs  # For `AirplaneWake`'s vertices at T's
        # The layouts of the T's that have weight (`_tee_layouts`): with moved vertices, `AirplaneWake` builds their wakes
        # instead; with moved vortices only (an end next to a root, or a tip), this wake goes on with them
        self.layouts = _tee_combinations(_tee_layouts(self, n_per_side)) if find_tees else []
        if len(self.layouts) == 1 and not self.layouts[0][0]:
            tee_vortices, self.layouts = self.layouts[0][1], []
        if self.layouts:
            return
        # With `tee_vortices` (`_tee_layouts`, next to an end of the wing at the T): each end at a T, and the vertices of the
        # wing there that take it (`_tees_at_vertices`). (i, j) -> [(the end's vertex among j's, T, i's vertices, weights)]
        tee_moves = {}
        for i, j, m, scale in tee_vortices or ():
            weight = tee_ends[j][i][m] if scale is None else tee_ends[j][i][m] * scale  # (Of T's together: `_tee_layouts`)
            if _is_zero_here(weight):
                continue
            pn_j = panels[j]
            vertex = (0 if m == 0 else (pn_j.n - 1) // 2 + 1) if pn_j.bridge_row is not None else (0 if m == 0 else pn_j.n_real)
            side = None if pn_j.bridge_row is None else (1 if m == 0 else -1)  # Of a symmetric wing: its right or left root
            indices, weights, seen = _tee_weights(pn_j.vertices[vertex], panels[i])
            # On a half of a wing drawn as two (`half_pairs`, by w), the other half's rows see the end where this half's do,
            # and the end's wing sees the vortices of the junction off this half's chain (the other half's root, and the
            # bridges between both) at the end as this half's root, as a symmetric wing's sides and roots (`_tees_at_vertices`):
            # by w, and as far as the end is no T on the other half too (at the junction, where each half's own T holds).
            # A bridge's vertex lies at a root, and goes with that root: the other half's bridge to this half's root by w
            # with this T, also where the end is a T on both halves (as a symmetric wing's root carries the bridge's jump).
            # Else only the half with the bridge saw it there: at a central fin, the halves were no mirror images.
            of_pair = []
            for (x, y), w_pair in half_pairs.items():
                if i not in (x, y) or panels[x].bridge_row is not None or panels[y].bridge_row is not None:
                    continue
                q = y if x == i else x
                w = w_pair * (1 - tee_ends[j][q][m])
                root_of = lambda pn: 0 if not _is_zero_here(pn.root_weights[0]) else pn.n_real
                at_root = [weights[k] for k, v in enumerate(indices) if v == root_of(panels[i])]
                bridges_here = [
                    (q, panels[q].n_real + 1 + b, w_pair * at_root[0]) for b, (_, k) in enumerate(panels[q].junction_bridges) if k == i
                ] if at_root else []
                if _is_zero_here(w):
                    if bridges_here:
                        of_pair.append(([], bridges_here))
                    continue
                extra = []
                if at_root:
                    extra = [(q, root_of(panels[q]), w * at_root[0])] + [
                        (i, panels[i].n_real + 1 + b, w * at_root[0]) for b, (_, k) in enumerate(panels[i].junction_bridges) if k == q
                    ] + bridges_here
                of_pair.append(([(q, w)], extra))
            tee_moves.setdefault((i, j), []).append((vertex, weight, indices, weights, seen, side, *of_pair[:1]))
        for pn, touches, gap, cover in zip(panels, root_touch, gaps, covers):
            if pn.bridge_row is not None:
                # The fade with the dihedral is for a gap only. Without one, the root is no end, whatever the dihedral: the
                # bridge carries all of the roots' mean circulation, so that the trailing vorticity at the root is that of
                # the jump between both roots, spread along both sides, as for the same wing drawn from tip to tip (with
                # a part of it at each root, the sheets of both sides would carry opposite vorticity in a V).
                pn.bridge_share = 1.0 if _is_zero_here(gap) else 1 - gap * (1 - pn.bridge_share)
                # A gap that other surfaces fill (`_gap_cover`) has no body across it: there the root is an end, also
                # for the wing alone (whose load, with the group's ratio, is its 3D factor), so that the factor goes on
                # smoothly where the wings come apart
                if not _is_zero_here(cover):
                    pn.bridge_share = pn.bridge_share * (1 - cover)
            pn.bridge_share_alone = getattr(pn, "bridge_share", 0.0)  # Only symmetric wings have a bridge
            if pn.bridge_row is not None and not _is_zero_here(touches):
                # A root that joins another wing sheds its circulation into it: no bridge across the gap
                pn.bridge_share = pn.bridge_share * (1 - touches)
        for i, j, w, reverse in chain_list:
            pn = panels[j]
            if not reverse:
                # The root of a chain (`WingStrips._pair_halves`) joins the other wing also where both are alone together
                pn.bridge_share_alone = pn.bridge_share_alone + w * (pn.bridge_share - pn.bridge_share_alone)
            else:  # Its root is the tip of the wing of both, which has no bridge there (as far as it has a gap, above)
                open_root = w * _has_gap(pn.root_gap, pn.root_chord)
                pn.bridge_share, pn.bridge_share_alone = pn.bridge_share * (1 - open_root), pn.bridge_share_alone * (1 - open_root)
        n_panels = sum(pn.n for pn in panels)
        # (The bridges between halves count by their weights, as a symmetric wing's bridge counts 1.)
        # (So do the bridges at the roots of chains, by 1 - w: the wing of both has one bridge.)
        dead = [sum(w * (_has_gap(panels[j].root_gap, panels[j].root_chord) if r else 1.0) for _, j, w, r in chain_list if j == m) for m in range(len(panels))]
        mean_width = sum(np.sum(pn.width) for pn in panels) / sum(
            pn.n_real + sum(w for w, _ in pn.junction_bridges) - c for pn, c in zip(panels, dead)
        )
        mean_chord = sum(np.sum(pn.width * pn.chord) for pn in panels) / sum(np.sum(pn.width) for pn in panels)
        spread = 0.02 * mean_chord  # Over which the strips' ends spread, against the trailing sheets of other groups (section 3)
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
        st = {key: np.concatenate([s[key] for s in strips_list]) for key in ("aerodynamic_center", "chord", "xg", "zg", "span", "quarter_chord_direction", "gauss_fraction", "outer")}
        n_r = len(wing_of_strip)
        # The strips in the y-z plane (section 3): each is the half of its section that holds its Gauss point (the inner or
        # the outer half), as wide as its span, so that the two strips of a section tile it. (Centered on its point, a strip
        # reached past the section's ends by 0.077 of its span, and left a gap of 0.155 of it between the two: a wash
        # that changes over a short span, such as at another wing's tip vortex, counted twice or not at all.)
        center = st["aerodynamic_center"]
        direction = st["quarter_chord_direction"] * onp.array([0.0, 1.0, 1.0])
        direction = direction / tall(np.sum(direction**2, axis=1) ** 0.5)
        half_middle = center + tall((0.5 + 0.25 * st["outer"] - st["gauss_fraction"]) * 2 * st["span"]) * direction
        q1 = half_middle - tall(0.5 * st["span"]) * direction
        q2 = half_middle + tall(0.5 * st["span"]) * direction
        # Mean ln distance from the sheets: of the strips' ends (section 3), and of the panels' vertices' own sheets
        # (section 2), only for the pairs of wings that are not known to be joined (whose mask below is not known to be 0)
        is_one = onp.array([[_are_known_to_be_equal(w, 1.0) for w in row] for row in junction])
        is_zero = onp.array([[_is_zero_here(w) for w in row] for row in junction])
        wing_of_vertex = onp.concatenate([onp.full(pn.D.shape[0], i) for i, pn in enumerate(panels)])
        wing_of_end = onp.concatenate([wing_of_strip, wing_of_strip])
        # The sheets in pieces (`_WingPanels.pieces`): their kernels, then put together per vertex
        wing_of_piece = onp.concatenate(
            [onp.full(pn.D.shape[0] if pn.pieces is None else np.shape(pn.pieces)[0], i) for i, pn in enumerate(panels)]
        )
        to_vertices = None  # Pieces x vertices
        if any(pn.pieces is not None for pn in panels):
            to_vertices = assemble(
                [
                    [(onp.eye(pn.D.shape[0]) if pn.pieces is None else pn.pieces) if i == j else onp.zeros((len(onp.flatnonzero(wing_of_piece == i)), panels[j].D.shape[0])) for j in range(n_wings)]
                    for i, pn in enumerate(panels)
                ]
            )
        # Pairs of symmetric wings on the left side take the values of their mirror images on the right side (`_mirrors`)
        mirror = _mirrors(panels, strips_list)
        of_strip = lambda offset: onp.where(mirror.strip >= 0, offset + mirror.strip, -1)
        end_mirror = onp.concatenate([of_strip(0), of_strip(n_r)])
        rows, columns, place = _pairs(~is_one[wing_of_end[:, None], wing_of_piece[None, :]], (end_mirror, mirror.sheet))
        # The same of the sheets against the sheets (vertices x vertices): symmetric, and the same for mirror images
        rows_2, columns_2, place_2 = _symmetric_pairs(~is_one[wing_of_piece[:, None], wing_of_piece[None, :]], mirror.sheet)
        # Of the strips' ends, each spread over a sheet of width `spread` (section 3), centered on it, against the sheets;
        # and of the sheets against the sheets, in the same call
        n_e = 2 * n_r
        ramp = 0.5 * spread * direction
        of_pairs = _mean_ln_between_sheets(
            np.concatenate([q2 - ramp, q1 - ramp, ap.sheet_a]),
            np.concatenate([q2 + ramp, q1 + ramp, ap.sheet_b]),
            floor2,
            onp.concatenate([rows, n_e + rows_2]),
            n_e + onp.concatenate([columns, columns_2]),
        )
        ln_of_pairs, mean_of_pairs = of_pairs[: len(rows)], of_pairs[len(rows) :]
        # The elements of the matrix ln (ends x vertices) are read from `ln_source` at `ln_index`: the pairs' values and a zero
        ln_source, ln_index = np.concatenate([ln_of_pairs, onp.zeros(1)]), place
        if to_vertices is not None:
            ln = _put_pairs(ln_of_pairs, place) @ to_vertices
            ln_source, ln_index = np.concatenate([np.reshape(ln, -1), onp.zeros(1)]), onp.arange(np.size(ln)).reshape(np.shape(ln))
        mean_source, mean_index = np.concatenate([mean_of_pairs, onp.zeros(1)]), place_2
        if to_vertices is not None:
            mean = to_vertices.T @ _put_pairs(mean_of_pairs, place_2) @ to_vertices
            mean_source, mean_index = np.concatenate([np.reshape(mean, -1), onp.zeros(1)]), onp.arange(np.size(mean)).reshape(np.shape(mean))
        n_v = np.shape(ap.vertices)[0]
        # Each panel's right and left vertex (the +1 and -1 of its column of D): products with D are differences of these
        right_of, left_of = onp.argmax(ap.D, axis=0), onp.argmin(ap.D, axis=0)

        vertex_directions = _vertex_directions(panels)  # For the loads of fins on the wings they stand on (section 1)
        ### 1. Load shape: Weissinger (normal wash at the 3/4-chord points) on each group of touching wings
        R: list[list[tuple[Array, Array] | None]] = [  # Blocks (panels of wing i) x (2 strips of wing j)
            [None] * n_wings for _ in range(n_wings)
        ]
        F_ratios: list[tuple[Scalar, Scalar]] = [(1.0, 1.0)] * n_wings
        # Of each wing alone: the lifting line's own 3D factor of the loads equal on both sides
        F_lifting_line: list[Scalar] = [1.0] * n_wings
        spread_equal: list = [None] * n_wings
        self.pair_spread: list = []  # Of each pair or chain and way (`entries`): ((i, j), w, (spread, ruled)) over both
        self.pair_response: list = []  # The same, with the lifting line's K over both (`_spread`), for the linear input
        response: list = [None] * n_wings  # Of each wing: the lifting line's K for the linear input (`_spread`)
        # Blocks (strips of wing i) x (strips of wing j): the load on i per strip-theory load g of j, within a group
        cross: list[list[tuple[Array, Array, Array] | None]] = [[None] * n_wings for _ in range(n_wings)]
        R_of_groups = []  # Of each group: R's rows of its panels and columns of its strips (both parts), without the zeros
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
            # Pairs of panels on different wings or sides (not bridges)
            # (Also two panels of one side of one wing, which lie on each other where it folds back over itself: a box, a
            # diamond. Panels side by side, or meeting at an angle, are not stacked: `_stacked` is 0 for them)
            sides = onp.concatenate([_panel_sides(panels[i]) * (onp.asarray(panels[i].is_bridge) == 0) for i in members])
            apart = ~onp.eye(n_p, dtype=bool) * (sides[:, None] != 0) * (sides[None, :] != 0) * 1.0
            # Another wing's or side's bound leg nearer a row's 3/4-chord point than the row's own (`_near_bound`): as far as it
            # is, its 2D field is that of its chordwise load as a plate, and the end factor at the same widened distance
            # (Of every pair of panels but a panel and itself, also within one wing and side: a part of a wing folded over
            # it, as a winglet past vertical, then takes it as the same part drawn as its own wing)
            near = None
            others = (1 - onp.eye(n_p)) * (sides[:, None] != 0) * (sides[None, :] != 0)
            if onp.any(others):
                rows_apart = S_R @ others if symmetric else others
                rows_legs = (S_R @ left, S_R @ right, S_R @ chord) if symmetric else (left, right, chord)
                no_pairs = lambda pairs: 1.0 * ~onp.any(pairs, axis=0)  # (Bridges, of no chord: 1, and no weight)
                legs = (left, right, chord + no_pairs(rows_apart))
                near = _near_bound(points, receiving_normal, legs, rows_legs[:2] + (rows_legs[2] + no_pairs(rows_apart.T),), rows_apart)
            if near is not None:
                w_near, plate_near, F_near = near
                bound = (1 - w_near) * bound + w_near * F_near * plate_near
            # The weights of the pairs of wings in this group: 1 where they touch, 0 where they are apart; and of the pairs of
            # rows and panels (None where all are 1)
            of_pairs = [[junction[i][j] for j in members] for i in members]
            if all(np.is_number(w) for row in of_pairs for w in row):
                touching = onp.array(of_pairs, dtype=float)
            else:
                touching = np.stack([np.stack(row) for row in of_pairs])
            seen = None
            if not all(_are_known_to_be_equal(w, 1.0) for row in of_pairs for w in row):
                seen = _placement(rows_of, len(members)).T @ touching @ _placement(columns_of, len(members))
            # Sheets that lie on each other (`_stacked`, of each pair of panels on different wings or sides): half of
            # the 2D field of the other's bound vortex moves from the other's load to the panel's own (with the sign of
            # how both are drawn). Loads the same on both sheets (s_ij Gamma_i = Gamma_j) see no change, so their sum
            # is Weissinger's, that of one plate where they coincide; loads opposite on both see their own 2D term in
            # full, so the matrix stays regular however close they are.
            # (A bridge, of no width, has no pairs: a symmetric wing's has side 0, and so do the bridges of a half drawn
            # as its own wing, `junction_bridges`, which would otherwise divide by their width of 0 in `_stacked`)
            lying = None  # Of each pair of panels, how far they lie on each other (`_stacked`), for the 3D factors below
            if onp.any(apart):
                legs = (left, right, joined("middles", members), chord)
                stacked = lying = _stacked(legs, legs, apart)
                if not _is_zero_here(stacked):
                    span = (right - left) * onp.array([0.0, 1.0, 1.0])
                    span = span / tall(np.sum(span**2, axis=1) + 1e-30) ** 0.5
                    drawn = span @ span.T  # +1 for sheets drawn the same way, -1 for the other way
                    own = onp.eye(n_p)
                    if symmetric:
                        stacked, drawn, own = S_R @ stacked, S_R @ drawn, S_R
                    line_2d = _line_velocity(points, left, right, receiving_normal)
                    if near is not None:
                        line_2d = (1 - w_near) * line_2d + w_near * plate_near
                    moved = 0.5 * stacked * line_2d
                    # The own column takes it only as far as the wings touch, as the other's column does (`N * seen`
                    # below), so that equal loads see no change at any weight: where the junction's weight goes to 0, the
                    # wings fall into two groups, which see each other by section 3 alone (with the moved term kept on the
                    # panel's own column there, the other sheet counted twice: the fins side by side jumped from 9.131 to
                    # 9.658 N in D as their gap passed the junction's band, coinc22)
                    moved_own = moved if seen is None else moved * seen
                    bound = bound - moved + tall(np.sum(moved_own * drawn, axis=1)) * own
            trailing = _trailing_velocity(points, joined("vertices", members), receiving_normal)
            # Another wing's or side's trailing vortex nearer a panel's 3/4-chord point than the panel's ends, in the y-z
            # plane (an aligned lattice's vertices lie at its ends or beyond, where the weight is 0 with all its
            # derivatives): as far as it is there, the trailing sheets of a load linear between the panels' middles, their
            # 2D wash averaged over the panel's width, as in section 3. The line passed the point by much less than the
            # panel's width (a fin's root at a tail's tip, lattices of close fins not aligned: sheet27's N1b-d, g).
            chained_here = [(members.index(i), members.index(j), w) for i, j, w, _ in chain_list if i in members and j in members]
            trailing = trailing + _near_trailing(
                panels, members, S_R if symmetric else None, rows_of, points, receiving_normal, spread, floor2, trailing, chained=chained_here
            )
            if tee_moves:
                vertex_offsets = onp.cumsum([0] + [panels[i].D.shape[0] for i in members])
                row_sides = onp.ones(len(rows_of)) if symmetric else onp.concatenate([_panel_sides(panels[i]) for i in members])
                trailing = _tees_at_vertices(
                    trailing, [(onp.flatnonzero(rows_of == a), vertex_offsets[a], row_sides[rows_of == a]) for a in range(len(members))], members, tee_moves,
                    joined("vertices", members), lambda v: _trailing_velocity(points, v, receiving_normal),
                )
            D = assemble([[panels[i].D if i == j else onp.zeros((panels[i].D.shape[0], panels[j].n)) for j in members] for i in members])
            N = bound + trailing @ D
            Q = Q_alone = None  # The own equations of panels between their own and the interpolation (below)
            if any(panels[i].n_splits for i in members):  # Narrow parts take the load interpolated from their neighbours
                own = all_own = np.concatenate([panels[i].own_equation * np.ones(panels[i].n) for i in members])
                from_neighbours = assemble(
                    [[(panels[i].from_neighbours if panels[i].n_splits else np.eye(panels[i].n)) if i == j else onp.zeros((panels[i].n, panels[j].n)) for j in members] for i in members]
                )
                # Those whose weight may move (not a bridge, whose row is replaced below): of a wing whose weights depend on
                # the unknowns
                varies = onp.concatenate([onp.full(panels[i].n, np.library_of(panels[i].own_equation) is not None) for i in members])
                varies = varies & (onp.asarray(joined("is_bridge", members)) == 0)
                if symmetric:
                    own, from_neighbours, varies = S_R @ own, S_R @ from_neighbours, S_R @ varies > 0
                # A panel between both (0 < own < 1) keeps both equations as two rows, its own times own and the
                # interpolation times 1 - own, solved together in least squares, each row the more exactly the nearer its
                # weight is to 1 (`_least_squares`). Blended into one row, they passed through a singular system at some
                # weights, once per change of sign of the determinant's terms (the C-wing's CD had poles at heights of its
                # top part of 2e-4 to 2e-3 chords, spikes42). (Which panels may be between: held, `_between`.)
                partial = _between(own, varies)
                if onp.any(partial):
                    pick = _placement(onp.flatnonzero(partial), len(partial)).T
                    # (With the 1e-9 of its influence on itself that `_regularized` gives an own row in the square
                    # system, so that the result is that system's at a weight of exactly 1, held or not)
                    on_self = S_R if symmetric else onp.eye(n_p)
                    Q, own_between = pick @ (tall(own) * (N + 1e-9 * N * on_self)), pick @ own
                    full = onp.flatnonzero(partial) if not symmetric else onp.concatenate([on_right[partial], on_left[partial]])
                    pick_E, not_E = _placement(full, n_p).T, 1.0 - _placement(full, n_p) @ onp.ones(len(full))
                N = tall(own * (1.0 - partial)) * N + tall(1 - own) * from_neighbours / mean_width
            # Each panel's influence on itself, for `_regularized` (not of the bridges, whose rows are replaced below)
            if not symmetric:
                self_influence = N * np.eye(n_p) * tall(1 - joined("is_bridge", members))
            # Each wing alone, for the 3D factors below (each with the bridge that it has alone); the halves of a wing drawn
            # as two (`pairs`) are alone together, by their weight w: so their factors are those of the wing of both in
            # the group, against that wing alone, as a symmetric wing's are
            N_alone = None
            if len(members) > 1:
                alone = (rows_of[:, None] == columns_of[None, :]) * 1.0
                pairs_here = [(tuple(members.index(m) for m in chain), w, flipped) for chain, w, flipped, _ in entries if all(m in members for m in chain)]
                pairs_here_all = [((i, j), w) for (i, j), w in half_pairs.items() if i in members and j in members]
                strip_offsets_all = list(onp.cumsum([0] + [len(strips_list[m]["side"]) for m in members])[:-1])
                for (a, b), w in [((members.index(i), members.index(j)), w) for (i, j), w in half_pairs.items() if i in members and j in members]:
                    alone = alone + w * (((rows_of[:, None] == a) & (columns_of[None, :] == b)) | ((rows_of[:, None] == b) & (columns_of[None, :] == a)))
                N_alone = N * alone
                if Q is not None:
                    Q_alone = Q * (pick @ alone)
            if seen is not None:  # Wings see each other in this solve only as far as they touch
                N = N * seen
                if Q is not None:
                    Q = Q * (pick @ seen)
            n_s = sum(len(strips_list[i]["side"]) for i in members)
            E_rows, E_ruled_rows, offset_p, offset_s = [], [], 0, 0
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
                # The same for an incidence of the ruled surface (twist, camber, flaps): its load c alpha is linear along
                # each section (thin-airfoil theory, with the airfoils blended in proportion to their chords), so the
                # panel takes the interpolated load over the interpolated chord. Rows without strips (the bridge, a step
                # in the chord) stay 0.
                chord_at_panels = pn.weights @ s["chord"] + 1 - np.sum(pn.weights, axis=1)
                E_ruled_rows.append(
                    np.concatenate(
                        [np.zeros((k_i, offset_s)), -pn.weights / np.pi / tall(chord_at_panels), np.zeros((k_i, n_s - offset_s - m))],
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
            # The bridges between the halves of a wing drawn as two (`_WingPanels.junction_bridges`): each carries w times
            # the mean circulation of both roots (none for each wing alone)
            for a, i in enumerate(members):
                for b, (w, j) in enumerate(panels[i].junction_bridges):
                    selected = tall(np.eye(n_p)[offsets[a] + panels[i].n_real + b])
                    row = np.eye(n_p)[offsets[a] + panels[i].n_real + b] - 0.5 * w * np.eye(n_p)[offsets[a]]
                    if j in members:
                        row = row - 0.5 * w * np.eye(n_p)[offsets[members.index(j)] + panels[j].n_real - 1]
                    N = N * (1 - selected) + selected * wide(row)
                    if N_alone is not None:  # The halves alone together keep it
                        N_alone = N_alone * (1 - selected) + selected * wide(row)
            E = np.concatenate(E_rows, axis=0)
            E_ruled = np.concatenate(E_ruled_rows, axis=0)
            if any(panels[i].n_splits for i in members):
                E, E_ruled = E * tall(all_own), E_ruled * tall(all_own)
            E_Q = None
            if Q is not None:  # The own equations' right-hand sides, and none for the interpolations in their rows
                E_Q, E_Q_ruled = pick_E @ E, pick_E @ E_ruled
                E, E_ruled = E * tall(not_E), E_ruled * tall(not_E)
            E_group = E

            def solve(N: Array, alone: bool = False, E: Array = E_group, Q: Array | None = Q, E_Q: Array | None = E_Q) -> Array:
                """The loads of the panels of this group per g of its strips."""

                def lin(M: Array, columns: Callable[[Array], Array], e: Array, rows: Callable[[Array], Array]) -> Array:
                    # M x = e, or with the own equations Q of panels between (above), columns(Q) x = rows(E_Q) too
                    if Q is None:
                        return np.linalg.solve(M, e)
                    return _least_squares(M, columns(Q), e, rows(E_Q), partial, own_between, 1 / mean_width)

                if symmetric:
                    p = 0 if Q is None else np.shape(Q)[0]
                    sym_rows, anti_rows = (lambda X: (X[:p] + X[p:]) / 2), (lambda X: (X[:p] - X[p:]) / 2)
                    # Loads s + a on the right and s - a on the left; the bridge carries share * s at the root
                    if len(members) == 1:
                        k = k_of[0]
                        N_RR, N_RL, N_RB = N[:, :k], N[:, k : 2 * k], N[:, 2 * k :]
                        share = panels[members[0]].bridge_share
                        e_s, e_a = (E[:k] + E[k : 2 * k]) / 2, (E[:k] - E[k : 2 * k]) / 2
                        sym = lin(
                            _regularized(N_RR + N_RL + share * N_RB @ wide(np.eye(k)[0]), N_RR),
                            lambda X: X[:, :k] + X[:, k : 2 * k] + share * X[:, 2 * k :] @ wide(np.eye(k)[0]), e_s, sym_rows,
                        )
                        anti = lin(_regularized(N_RR - N_RL, N_RR), lambda X: X[:, :k] - X[:, k : 2 * k], e_a, anti_rows)
                        G = np.concatenate([sym + anti, sym - anti, share * sym[:1]], axis=0)
                    else:
                        roots = onp.cumsum([0] + k_of[:-1])  # Of each wing, among the rows
                        share = np.stack([(panels[i].bridge_share_alone if alone else panels[i].bridge_share) + 0.0 for i in members])
                        # The circulation of each bridge, from the loads s of the roots
                        of_roots = tall(share) * _placement(roots, len(on_right)).T
                        N_RR, N_RL, N_RB = N @ S_R.T, N @ S_L.T, N @ S_B.T
                        E_R, E_L = S_R @ E, S_L @ E
                        sym = lin(
                            _regularized(N_RR + N_RL + N_RB @ of_roots, N_RR),
                            lambda X: X @ S_R.T + X @ S_L.T + X @ S_B.T @ of_roots, (E_R + E_L) / 2, sym_rows,
                        )
                        anti = lin(_regularized(N_RR - N_RL, N_RR), lambda X: X @ S_R.T - X @ S_L.T, (E_R - E_L) / 2, anti_rows)
                        G = S_R.T @ (sym + anti) + S_L.T @ (sym - anti) + S_B.T @ (of_roots @ sym)
                else:
                    G = lin(_regularized(N, self_influence), lambda X: X, E, lambda X: X)  # Panels x strips of this group
                return G

            # One solve for both inputs: the strips' incidences interpolated linearly (as the wake takes them) and as
            # the ruled surface's
            G_both = solve(N, E=np.concatenate([E, E_ruled], axis=1), E_Q=None if Q is None else np.concatenate([E_Q, E_Q_ruled], axis=1))
            G = G_both[:, :n_s]
            # The lifting line's response of each wing's strips to an incidence of its own strips (`_spread`): strips x
            # strips, alpha_eff = K alpha, for both inputs side by side.
            strip_offsets = onp.cumsum([0] + [len(strips_list[i]["side"]) for i in members])
            u = {}  # Of each wing: its strips' uniform incidence (`_crossflow_mode`)

            def chain_mode(chain: tuple) -> Array:
                """The uniform incidence of the strips of a chain (symmetric wings) or of a pair of halves, in its
                members' own axes, by the first one's root normal (`_crossflow_mode`): as for the wing of all drawn as one.
                A half's root is its end on the plane of symmetry, by the weights of its ends (`halves`), as drawn; the
                other half's normals are mirrored, as that wing's left side is the mirror image of its right."""
                first = wings[chain[0]]
                if first.symmetric:
                    root = _root_normal(first, strips_list[chain[0]])
                else:
                    s0 = strips_list[chain[0]]
                    n_y, n_z = _yz_normals(s0, False)
                    xsec = onp.asarray(s0["xsec"])
                    a, b = int(onp.argmin(xsec)), int(onp.argmax(xsec))
                    w_last = 0.0 if halves[chain[0]] is None else halves[chain[0]][1]
                    root = (n_y[a] + w_last * (n_y[b] - n_y[a]), n_z[a] + w_last * (n_z[b] - n_z[a]))
                    return np.concatenate([_crossflow_mode(wings[q], strips_list[q], root, side=1.0 if q == chain[0] else -1.0) for q in chain])
                return np.concatenate([_crossflow_mode(wings[q], strips_list[q], root, halves=1.0) for q in chain])

            for a, i in enumerate(members):
                pn, s = panels[i], strips_list[i]
                columns = onp.arange(strip_offsets[a], strip_offsets[a + 1])
                G_i = G_both[offsets[a] : offsets[a + 1], onp.concatenate([columns, columns + n_s])]
                K = (pn.strip_overlap @ G_i) * wide(np.concatenate([s["chord"], s["chord"]])) / tall(s["area"])
                u[i] = _crossflow_mode(wings[i], s, halves=wing_properties[i]["has_two_halves"])
                both = _spread(K, u[i], s["area"] * u[i]) if wings[i].symmetric else _spread_of_one_side(
                    K, u[i], s["area"] * u[i], wing_properties[i]["has_two_halves"]
                )
                m = len(s["side"])
                spread_equal[i] = (both[:, :m], both[:, m:] - both[:, :m])
                response[i] = K[:, :m]
            # Of each pair of wings on one side each in this group, the spread over both, as for one wing drawn from tip to
            # tip: `WingStrips` blends it in by the weight of their being the halves of one wing. (i, j) -> blocks
            # [[ii, ij], [ji, jj]] of both parts.
            for chain, w_entry, flipped, _ in [e for e in entries if all(m in members for m in e[0])]:
                local = [members.index(m) for m in chain]
                columns = onp.concatenate([onp.arange(strip_offsets[c], strip_offsets[c + 1]) for c in local])
                rows = onp.concatenate([onp.arange(offsets[c], offsets[c + 1]) for c in local])
                G_ab = G_both[rows][:, onp.concatenate([columns, columns + n_s])]
                sizes_ab = [len(strips_list[m]["side"]) for m in chain]
                T_ab = np.concatenate(
                    [np.concatenate([panels[m].strip_overlap if m == q else np.zeros((sizes_ab[x], panels[q].n)) for q in chain], axis=1) for x, m in enumerate(chain)],
                    axis=0,
                )
                chords_ab = np.concatenate([strips_list[m]["chord"] for m in chain])
                areas_ab = np.concatenate([strips_list[m]["area"] for m in chain])
                K = (T_ab @ G_ab) * wide(np.concatenate([chords_ab, chords_ab])) / tall(areas_ab)
                m = sum(sizes_ab)
                # A wing that 5.0's rule gives from its tip, in a chain tip to tip (`flipped`): its strips' normals point the
                # other way than the wing of all has them there, so each member takes the flow of the wing of all in its
                # own axes (`chain_mode`), which counts with -1 where its axes are turned over
                u_ab = chain_mode(chain)
                both = _spread(K, u_ab, areas_ab * u_ab)
                self.pair_spread.append((chain, w_entry, (both[:, :m], both[:, m:] - both[:, :m])))
                self.pair_response.append((chain, w_entry, K[:, :m]))
            if len(members) > 1:  # The same wings, each alone: for the 3D factor of their strips below
                G_alone = solve(N_alone, alone=True, Q=Q_alone)
            # The lifting line's own 3D factor of each wing alone: the lift of a uniform incidence of its strips over that
            # of strip theory (the mean of K, `_spread`, for the wing alone; uniform as `_crossflow_mode` has it, -1 on a
            # part folded back over the root, and its lift that way); of the halves of a wing drawn as two and of chains
            # (`entries`), that of the wing of all, by their weight w, as their ratios below
            G_own = G_alone if len(members) > 1 else G
            own_F = {}
            for a, i in enumerate(members):
                pn, s = panels[i], strips_list[i]
                columns = onp.arange(strip_offsets[a], strip_offsets[a + 1])
                K_own = (pn.strip_overlap @ G_own[offsets[a] : offsets[a + 1], columns]) * wide(s["chord"]) / tall(s["area"])
                F_lifting_line[i] = own_F[i] = np.sum(s["area"] * u[i] * np.sum(K_own * wide(u[i]), axis=1)) / np.sum(s["area"] * u[i] ** 2)
            for chain, w_entry, flipped, _ in [e for e in entries if all(m in members for m in e[0])]:
                local = [members.index(m) for m in chain]
                columns = onp.concatenate([onp.arange(strip_offsets[c], strip_offsets[c + 1]) for c in local])
                rows = onp.concatenate([onp.arange(offsets[c], offsets[c + 1]) for c in local])
                sizes_ab = [len(strips_list[m]["side"]) for m in chain]
                T_ab = np.concatenate(
                    [np.concatenate([panels[m].strip_overlap if m == q else np.zeros((sizes_ab[x], panels[q].n)) for q in chain], axis=1) for x, m in enumerate(chain)],
                    axis=0,
                )
                areas_ab = np.concatenate([strips_list[m]["area"] for m in chain])
                K = (T_ab @ G_own[rows][:, columns]) * wide(np.concatenate([strips_list[m]["chord"] for m in chain])) / tall(areas_ab)
                # (Of the flow of the wing of all, `chain_mode`, which counts with -1 on a member whose axes are turned over
                # (`flipped`), and its lift that way)
                u_ab = chain_mode(chain)
                F_all = np.sum(areas_ab * u_ab * (K @ u_ab)) / np.sum(areas_ab * u_ab**2)
                for m in chain:  # (A way whose weight is 0 may be degenerate: it does not count, also not as NaN)
                    F_lifting_line[m] = F_lifting_line[m] + np.where(w_entry > 0, w_entry * (F_all - own_F[m]), 0.0)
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
                # A half of a wing drawn as two is, by its weight t, the right or the left side of that wing (by the sign
                # of its mean y, smoothly): s_t = 1 + t (sign - 1) takes the place of the side of a symmetric wing's strips
                totals = {m: sum(w for (i, j), w in pairs_here_all if m in (i, j)) for m in members}
                side_of = {}
                for m in members:
                    if _are_known_to_be_equal(totals[m], 0.0) or wings[m].symmetric:
                        continue
                    y = np.mean(strips_list[m]["aerodynamic_center"][:, 1])
                    scale = 1e-6 * np.sum(strips_list[m]["span"])
                    side_of[m] = 1 + totals[m] * (y / (y**2 + scale**2) ** 0.5 - 1)
                if side_of:
                    strip_side = np.concatenate([side_of[m] * np.ones(len(strips_list[m]["side"])) if m in side_of else strip_side[o : o + len(strips_list[m]["side"])] for m, o in zip(members, strip_offsets_all)])
                    strip_opposite = np.concatenate([(side_of[m] - 1 + totals[m]) * np.ones(len(strips_list[m]["side"])) if m in side_of else strip_opposite[o : o + len(strips_list[m]["side"])] for m, o in zip(members, strip_offsets_all)])
                    panel_side = np.concatenate([side_of[m] * np.ones(panels[m].n) if m in side_of else panel_side[o : o + panels[m].n] for m, o in zip(members, offsets)])
                # The flow of a ratio is along its wing's mean normal: uniform for a wing on one side; for a symmetric
                # wing (the loads equal on both sides), mirrored on the left side, where a wing on one side (a fin off
                # the plane of symmetry) takes the side that it is on, by its mean y, smoothly as `side_of`; for a half,
                # by its weight t, between both. (A fin on the left side took the right side's flow, so that the mirror
                # images of an airplane with a fin off the plane of symmetry on a tail with dihedral differed in lift.)
                mirrored = []
                for m in members:
                    if wings[m].symmetric:
                        mirrored.append(strips_list[m]["side"])
                        continue
                    y = np.mean(strips_list[m]["aerodynamic_center"][:, 1])
                    scale = 1e-6 * np.sum(strips_list[m]["span"])
                    mirrored.append(y / (y**2 + scale**2) ** 0.5 * onp.ones(len(strips_list[m]["side"])))
                mirrored = np.concatenate(mirrored)
                distance = (joined("middles", members)[:, 1] ** 2 + 1e-30) ** 0.5  # From the plane of symmetry
                means = []  # Of each wing: its mean normal (y, z), of its right side
                for a, i in enumerate(members):
                    on_wing = onp.concatenate([onp.full(len(strips_list[j]["side"]), j == i) for j in members])
                    if i in side_of:  # A half: mirrored to the right side, by its weight
                        mean_y, mean_z = np.sum(on_wing * span * n_y) * side_of[i], np.sum(on_wing * span * n_z)
                    else:
                        on_wing = on_wing * (onp.asarray(strip_side) > 0) if not side_of else on_wing * onp.concatenate(
                            [strips_list[j]["side"] > 0 if wings[j].symmetric else onp.ones(len(strips_list[j]["side"]), dtype=bool) for j in members])
                        mean_y, mean_z = np.sum(on_wing * span * n_y), np.sum(on_wing * span * n_z)
                    size = (mean_y**2 + mean_z**2 + 1e-30) ** 0.5
                    mean_y, mean_z = mean_y / size, mean_z / size
                    means.append((mean_y, mean_z))
                    if wings[i].symmetric:
                        field = mirrored
                    else:
                        field = 1.0 if _are_known_to_be_equal(totals[i], 0.0) else 1 + totals[i] * (mirrored - 1)
                    v = c * (n_y * field * mean_y + n_z * mean_z)  # Strip-theory loads of that angle
                    # Without the flow on a wing that an end of i stands on (a T, by its weight), unless that wing stands on
                    # i too (both overlap end to end, as one wing) or they lie on each other (`_stacked`, over their pairs
                    # of panels by their union: fins side by side): that wing's load going on into i is left out here, as in
                    # the cross matrices below. Through that wing's dihedral it put a load of order h on a fin of height h,
                    # whose load alone is of order h^2: the ratio went as 1 / h, with the sign of the dihedral, and a short
                    # fin's 3D factor below 0 (NaN).
                    if not all(_are_known_to_be_equal(tee[i][j], 0.0) for j in members if j != i):
                        stands_on = []
                        for b, j in enumerate(members):
                            block = None if lying is None else lying[offsets[a] : offsets[a + 1], offsets[b] : offsets[b + 1]]
                            not_on_each_other = 1.0 if block is None or _is_zero_here(block) else np.prod(1 - block)
                            stands_on.append(0.0 if b == a else tee[i][j] * (1 - tee[j][i]) * not_on_each_other)
                        v = v * np.concatenate([(1 - w) * np.ones(len(strips_list[j]["side"])) for w, j in zip(stands_on, members)])
                    P_a = (columns_of == a) * width * (normal[:, 1] * panel_side * mean_y + normal[:, 2] * mean_z)
                    ratio = np.sum(P_a * (G @ v)) / np.sum(P_a * (G_alone @ v))
                    ratio_opposite = ratio
                    if panels[i].bridge_row is not None:  # Measured by the moment about the plane of symmetry
                        P_a = P_a * panel_side * distance
                        v = v * strip_opposite
                        ratio_opposite = np.sum(P_a * (G @ v)) / np.sum(P_a * (G_alone @ v))
                    F_ratios[i] = (ratio, ratio_opposite)
                # The halves of a wing drawn as two: the ratios of the wing of both (measured as for a symmetric wing, each
                # half along its own mean normal; for the loads opposite on both halves, by the moment about the plane of
                # symmetry, with the halves' signs +1 and -1), by w
                own_ratios = list(F_ratios)
                for local, w, flipped in pairs_here:
                    chain = [members[x] for x in local]
                    half_of_strip = onp.concatenate([onp.full(len(strips_list[m]["side"]), members.index(m)) for m in members])
                    in_chain = onp.isin(half_of_strip, local)
                    # The mean normal of the right side of the wing of all
                    on_right = in_chain * onp.concatenate(
                        [strips_list[m]["side"] > 0 if wings[m].symmetric else onp.ones(len(strips_list[m]["side"]), dtype=bool) for m in members])
                    mirror_y = np.concatenate([side_of[m] * onp.ones(len(strips_list[m]["side"])) if m in side_of else onp.ones(len(strips_list[m]["side"])) for m in members])
                    flip = onp.concatenate([onp.full(len(strips_list[m]["side"]), -1.0 if m in flipped else 1.0) for m in members])
                    mean_y, mean_z = np.sum(on_right * span * n_y * mirror_y * flip), np.sum(on_right * span * n_z * flip)
                    if wings[chain[0]].symmetric:
                        # A chain of symmetric wings: along its first member's root normal, the uniform flow of the wing of
                        # all (`chain_mode`). The mean normal of a loop that folds back over itself (two Wings tip to tip,
                        # both rooted on the plane) is 0 where its parts are parallel: a biplane of gap below 2% of the
                        # chord, whose tips meet, gave 0 / 0
                        mean_y, mean_z = _root_normal(wings[chain[0]], strips_list[chain[0]])
                    size = (mean_y**2 + mean_z**2 + 1e-30) ** 0.5
                    mean_y, mean_z = mean_y / size, mean_z / size
                    v = c * (n_y * mirrored * mean_y + n_z * mean_z)
                    P = onp.isin(columns_of, local) * width * (normal[:, 1] * panel_side * mean_y + normal[:, 2] * mean_z)
                    ratio = np.sum(P * (G @ v)) / np.sum(P * (G_alone @ v))
                    P, v = P * panel_side * distance, v * strip_opposite * in_chain
                    ratio_opposite = np.sum(P * (G @ v)) / np.sum(P * (G_alone @ v))
                    for m in chain:  # (A way whose weight is 0 may be degenerate, with a mean normal of 0: it does not count, also not as NaN)
                        F_ratios[m] = tuple(
                            r + np.where(w > 0, w * (r_pair - r_own), 0.0) for r, r_own, r_pair in zip(F_ratios[m], own_ratios[m], (ratio, ratio_opposite))
                        )
                # Where an end of wing j meets wing i between i's ends (a T: a fin on a tail), the circulation of the end
                # splits into both sides of i: the load that j's strips put on i is i's part of G for j's strips (at i's
                # strips). A fin's side force loads the tail at its root, the end-plate reaction that rolls against the
                # fin's own moment. The factors above have the part of j's load that comes from a flow along i's mean
                # normal n_i, so the source is the rest: the strip-theory load pi c (n_j . t_i)(t_i . v) of the flow v
                # along i's mean direction t_i in the y-z plane, with n_j each strip's normal (exact for a uniform flow at
                # any angle between the wings). The cross matrices (strips x strips) take the y and z components of v at
                # j's strips. (The lifting line also has the reverse, the tail's antisymmetric load going on into the fin.
                # It is left out: against AVL it gets a fin and tail alone right in a roll, but behind a wing it takes
                # away all of the wing's effect on the fin's Cnb, -0.0079 in AVL, and a fifth of that on its CYp.)
                shares = [
                    [0.0 if a == b else 1 - (means[b][1] * means[a][1] + means[b][0] * means[a][0]) ** 2 for b in range(len(members))]
                    for a in range(len(members))
                ]
                # A junction inside of a fuselage (`_junctions`) where the wings meet at an angle, as an end plate (a fin
                # drawn from the axis through a tail), is the fuselage's: its effect is DATCOM's for the fuselage with the
                # tail on it (`AeroBuildup._fins_on_fuselages`), and the factors and loads of the junction count by
                # kept_i = prod_j (1 - inside_ij (n_j . t_i)^2 J_ij), inside_ij = 1 - outside_i outside_j, for both wings
                # (the tail's factor for opposite loads loses the fin there too). Wings in one plane that meet there (two
                # halves of a wing drawn from the axis) stay one wing, whose lift the fuselage carries over.
                kept = []
                for a, i in enumerate(members):
                    value = 1.0
                    for b, j in enumerate(members):
                        inside = 1 - outside[i] * outside[j]  # Of the junction, at the end of either
                        if a != b and not (_are_known_to_be_equal(inside, 0.0) or _are_known_to_be_equal(junction[i][j], 0.0)):
                            value = value * (1 - inside * shares[a][b] * junction[i][j])
                    kept.append(value)
                for a, i in enumerate(members):
                    if not _are_known_to_be_equal(kept[a], 1.0):
                        F_ratios[i] = tuple(1 + kept[a] * (r - 1) for r in F_ratios[i])
                strip_offsets = onp.cumsum([0] + [len(strips_list[i]["side"]) for i in members])
                for a, i in enumerate(members):
                    for b, j in enumerate(members):
                        # The halves of a wing drawn as two (`half_pairs`, by w) are one wing: a T on either loads both, as
                        # one on a symmetric wing loads both of its sides, along that wing's direction at the T (each
                        # half's by its weight there). (The other half took none of it: a fin standing on one half had
                        # 2.4% less CL and 31% less Cm than on the same tail drawn as one symmetric Wing, referee33 M2)
                        on = [(i, None)] + [(q, w) for (x, y), w in half_pairs.items() for q in [y if x == i else x] if i in (x, y) and q in members and panels[x].bridge_row is None and panels[y].bridge_row is None]
                        on = [(h, tee[j][h] if w is None else w * tee[j][h]) for h, w in on if not _are_known_to_be_equal(tee[j][h], 0.0)]
                        if a == b or _are_known_to_be_equal(shares[a][b], 0.0) or not on:
                            continue
                        directions = [_direction_at_ends(panels[h], vertex_directions[h], panels[j], tee_ends[j][h]) for h, _ in on]  # i's, at j's ends
                        (t_y, t_z), tee_ji = directions[0], on[0][1]
                        if len(on) > 1:
                            t_y, t_z = sum(t * d[0] for (_, t), d in zip(on, directions)), sum(t * d[1] for (_, t), d in zip(on, directions))
                            size = (t_y**2 + t_z**2 + 1e-30) ** 0.5
                            t_y, t_z, rest = t_y / size, t_z / size, 1.0
                            for _, t in on:
                                rest = rest * (1 - t)
                            tee_ji = 1 - rest
                        on_j = slice(strip_offsets[b], strip_offsets[b + 1])
                        along = np.pi * c[on_j] * (n_y[on_j] * strip_side[on_j] * t_y + n_z[on_j] * t_z)  # pi c (n_j . t_i)
                        # (i's strips take the panels' loads as its own load shape does, by the section's share and first moment
                        # of each panel, `strip_overlap`: so its total and rolling moment are the panels', however the
                        # strips sample a load with a jump at the end.)
                        block = tee_ji * kept[a] * kept[b] * (
                            (panels[i].strip_overlap @ G[offsets[a] : offsets[a + 1], on_j]) / tall(strips_list[i]["span"])
                        )
                        # The fin's own incidence (toe, twist, camber, a rudder) loads it without a flow along t_i: its
                        # strip-theory load pi c u, with u = |v| sin(alpha - alpha_0) the normal velocity that thin-airfoil
                        # theory gives it, less the part pi c (n_j . v) of the flow above, acts as a flow u n_j, whose
                        # part along t_i is u (n_j . t_i): its source is pi c (n_j . t_i)^2 (u - n_j . v). (`aero_buildup`
                        # gives u = v . z cos(alpha_0) - v . x sin(alpha_0), in the strip's axes: linear in v.)
                        incidence = along**2 / (np.pi * c[on_j])
                        cross[i][j] = (
                            block * wide(along * strip_side[on_j] * t_y - incidence * n_y[on_j]),
                            block * wide(along * t_z - incidence * n_z[on_j]),
                            block * wide(incidence),
                        )
            # The modes and totals are those of each wing and the wings that it touches: so a group of touching wings
            # has those of the group (its m equal modes add up to the group's, whatever the regularization in
            # `_modes_and_totals`), and a group whose wings are apart (weight 0) gives the same as each wing alone.
            m = len(members)
            own_strip = _placement(onp.concatenate([onp.full(len(strips_list[i]["side"]), a) for a, i in enumerate(members)]), m).T
            own_panel = _placement(columns_of, m).T
            of_group = (G, own_strip, own_panel, (c, n_y, n_z, span), (width, normal))
            # With T the weights that the wings touch, these are Tᵀ (M y - r) = 0 for the loads' modes y = T c: so M y = r,
            # each wing's own totals, for every invertible T, and the group's only where T is 1 throughout (singular, kept
            # invertible by the regularization). A weight in T would jump there, smoothed by the regularization
            # into a bell of 2e-4 m (sheet27 §1.4). So the totals are a blend of the states of the pairs' weights before
            # the chains (`_junctions`' edges, `_states`), each state's wings in blocks that keep each block's totals. (Under
            # `jax.jit()` or `torch.vmap()`, where no weight has a value, every state is built.)
            partitions: dict = {}  # Of each partition of the members into blocks (the first member of each's block): its weight
            if m > 1:
                edge_pairs = [(a, b) for a in range(m) for b in range(a + 1, m)]
                choices = [[(1 - edges[members[a]][members[b]], False), (edges[members[a]][members[b]], True)] for a, b in edge_pairs]
                for c_state, on_edges in _states(choices):
                    labels = list(range(m))
                    for (a, b), on_edge in zip(edge_pairs, on_edges):
                        if on_edge:
                            labels = [labels[a] if k == labels[b] else k for k in labels]
                    partition = tuple(labels.index(k) for k in labels)  # (The same partition, however its labels came)
                    partitions[partition] = c_state if partition not in partitions else partitions[partition] + c_state
            # Each block's wings are one mode of the solve (`sizes`), not m equal modes kept apart by the regularization alone,
            # which float32 loses (a fin on a tail was singular there): also where every weight is 0 or 1, one state
            of_states = []
            for partition, c_state in partitions.items():
                heads = sorted(set(partition))
                membership = onp.array([[1.0 if partition[a] == b else 0.0 for b in heads] for a in range(m)])
                of_states.append((c_state, _modes_and_totals(*of_group, T=membership, sizes=onp.sum(membership, axis=0))))
            if len(of_states) > 1:
                (c_0, (R_a, R_b)), *rest = of_states
                R_a, R_b = c_0 * R_a, c_0 * R_b
                for c_state, (a_s, b_s) in rest:
                    R_a, R_b = R_a + c_state * a_s, R_b + c_state * b_s
            elif of_states:  # Every weight is 0 or 1 here: the one state, by the weight 1
                R_a, R_b = of_states[0][1]
            else:  # One wing
                R_a, R_b = _modes_and_totals(*of_group)
            R_of_groups.append(np.concatenate([R_a, R_b], axis=1))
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
        # Of all strips (block diagonal, by wing): the lifting line's own response K, for the opposite loads (`AirplaneWake`)
        self.response = assemble(
            [[response[i] if i == j else np.zeros((n_s[i], n_s[j])) for j in range(n_wings)] for i in range(n_wings)]
        )
        # Of all strips (block diagonal, by wing): the spread of the incidences equal on both sides. (Spreading the
        # opposite ones as well, with the antisymmetric uniform load as the one kept, fixes the roll damping of
        # untapered wings, but then the strips' opposite 3D factor, which does not depend on taper, is up to 17% below the
        # lifting line's at taper 0.3 (AR 4) and decides the roll damping: lanes6/rates6.)
        # Of the ruled surface's part of the incidence: the difference of its spread by its load from that by linear
        # interpolation (`aero_buildup`)
        self.spread_equal, self.spread_ruled = [
            assemble(
                [[spread_equal[i][part] if i == j else np.zeros((n_s[i], n_s[j])) for j in range(n_wings)] for i in range(n_wings)]
            )
            for part in (0, 1)
        ]
        # Of each strip: the factors of its 3D factor for the loads equal and opposite on both sides (see above)
        self.F_ratio_equal, self.F_ratio_opposite = [
            np.concatenate([ratios[which] * np.ones(m) for ratios, m in zip(F_ratios, n_s)]) for which in (0, 1)
        ]
        self.F_lifting_line = np.concatenate([value * np.ones(m) for value, m in zip(F_lifting_line, n_s)])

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
        # The loads that the other wings of each group induce on the strips of each wing, per y and z component of the
        # flow at the strips of the others (two matrices); None if there are none
        self.cross = None
        if any(block is not None for row in cross for block in row):
            self.cross = tuple(
                assemble(
                    [[onp.zeros((n_s[i], n_s[j])) if (cross_ij := cross[i][j]) is None else cross_ij[part] for j in range(n_wings)] for i in range(n_wings)]
                )
                for part in (0, 1, 2)
            )
        self.owners = assemble(
            [[panels[i].owners if i == j else np.zeros((panels[i].n, n_s[j])) for j in range(n_wings)] for i in range(n_wings)]
        )

        ### 2. Trefftz plane. Within a group: point vortices at the panel edges (+Gamma along +x at the right vertex,
        # -Gamma at the left one), normal wash at the collocation points (Multhopp); D = -density / 2 sum(Gamma width w).
        # Between groups, whose vortices can pass close to the other's collocation points (a canard's tips in the plane
        # of the wing): sheets against sheets, the load of both linear between the panels' middles (the Galerkin form of
        # the wash averaged over each panel's width), which is finite there, needs no core, and is C1 where a sheet of one
        # crosses one of the other. -(D^T mean D) / (2 pi), from the elements of mean at the vertices of both panels.
        def ln_at(ends: onp.ndarray, vertices: onp.ndarray) -> Array:
            return np.reshape(mean_source[mean_index[onp.ix_(ends, vertices)].ravel()], (len(ends), len(vertices)))

        between = ((ln_at(right_of, left_of) - ln_at(left_of, left_of)) - (ln_at(right_of, right_of) - ln_at(left_of, right_of))) / (2 * np.pi)
        # On the receiving side too, a root's sheet runs from its first panel's middle to the root, and the bridge's
        # circulation (a sum of the roots' loads, as section 1 solves it) takes the root's load on across the root. The
        # bridges carry no drag of their own (`owners`), so each bridge's row goes to the panels of its circulation, by
        # their shares of it: sum_i G_i (between G)_i over all panels, the bridges included. (With points at the
        # vertices, both roots were one point, and the bridges' rows were 0.)
        panel_start = onp.cumsum([0] + [pn.n for pn in panels])
        group_of = {i: members for members in self.groups for i in members}
        folds = []  # (bridge, panel, share)
        for i, pn in enumerate(panels):
            if pn.bridge_row is not None:
                k = (pn.n - 1) // 2
                folds += [(panel_start[i] + 2 * k, panel_start[i] + p, 0.5 * pn.bridge_share) for p in (0, k)]
            for b, (w, j) in enumerate(pn.junction_bridges):
                folds.append((panel_start[i] + pn.n_real + b, panel_start[i], 0.5 * w))
                if j in group_of[i]:
                    folds.append((panel_start[i] + pn.n_real + b, panel_start[j] + panels[j].n_real - 1, 0.5 * w))
        if folds:
            bridge, panel, share = zip(*folds)
            fold = _stack(list(share), 0.0)
            between = between + _placement(onp.array(panel), ap.n) @ (tall(fold) * between[onp.array(bridge)])
            between = between * tall(1 - ap.is_bridge)
        # Within: only for the pairs of wings that are not known to be apart
        rows, columns, place = _pairs(~is_zero[wing_of_panel[:, None], wing_of_vertex[None, :]])
        dy = ap.middles[rows, 1] - ap.vertices[columns, 1]
        dz = ap.middles[rows, 2] - ap.vertices[columns, 2]
        r2 = dy**2 + dz**2 + (1e-6 * mean_width) ** 2
        # x_hat cross (dy, dz), of unit vortices along +x at the vertices, normal to the receiving panel
        wash = np.concatenate([(ap.normal[rows, 2] * dy - ap.normal[rows, 1] * dz) / (2 * np.pi * r2), onp.zeros(1)])
        # Another wing's vortex nearer a panel's point than the panel's ends: as sheets, as in section 1
        near = _near_trailing(
            panels, list(range(n_wings)), None, wing_of_panel, ap.middles, ap.normal, spread, floor2, np.reshape(wash[place.ravel()], place.shape), trefftz=True,
            among=~is_zero[wing_of_panel[:, None], wing_of_vertex[None, :]] & (wing_of_panel[:, None] != wing_of_vertex[None, :]),
            chained=[(i, j, w) for i, j, w, _ in chain_list],
        )
        # -width (wash @ D), from the wash of each panel's right and left vertices
        if tee_moves or not isinstance(near, float):  # The ends at T's, as in section 1
            W = np.reshape(wash[place.ravel()], place.shape) + near
            panel_start = onp.cumsum([0] + [pn.n for pn in panels])
            vertex_start = onp.cumsum([0] + [pn.D.shape[0] for pn in panels])
            W = _tees_at_vertices(
                W, [(onp.arange(panel_start[i], panel_start[i + 1]), vertex_start[i], _panel_sides(panels[i])) for i in range(n_wings)],
                list(range(n_wings)), tee_moves,
            )
            within = -tall(ap.width) * (W @ ap.D)
        else:
            within = tall(ap.width) * np.reshape(wash[place[:, left_of].ravel()] - wash[place[:, right_of].ravel()], (ap.n, ap.n))
        if onp.all(is_one | is_zero):  # Each kernel is 0 where the other counts
            self.T = within + between
        else:
            self.T = same * within + (1 - same) * between
        # The wash at the panels per load, T @ R: for each group, the columns of T of its panels times its block of R (the rest
        # of R is 0), then in R's order of columns
        self.blocks = None  # Of each group: its panels and its strips
        if len(self.groups) > 1:
            panel_start = onp.cumsum([0] + [pn.n for pn in panels])
            strip_start = onp.cumsum([0] + n_s)
            panels_of = [onp.concatenate([onp.arange(panel_start[i], panel_start[i + 1]) for i in g]) for g in self.groups]
            strips_of = [onp.concatenate([onp.arange(strip_start[i], strip_start[i + 1]) for i in g]) for g in self.groups]
            order = onp.concatenate([onp.concatenate([c, c + n_r]) for c in strips_of])
            products = [self.T[:, rows] @ block for rows, block in zip(panels_of, R_of_groups)]
            self.TR = np.concatenate(products, axis=1)[:, onp.argsort(order)]
            self.blocks = list(zip(panels_of, strips_of))
        else:
            self.TR = self.T @ self.R
        # (Of TR: 1 where the panel and the strip are in different groups, for `AirplaneWake`)
        group_of = onp.zeros(n_wings, dtype=int)
        for k, members in enumerate(self.groups):
            group_of[members] = k
        apart = (tall(onp.repeat(group_of, [pn.n for pn in panels])) != wide(onp.repeat(group_of, n_s))) * 1.0
        self.other_groups = onp.concatenate([apart, apart], axis=1)

        ### 3. Velocities on the strips of other groups. Bound legs: a continuous flat plate's (`_plate_wash`), and the
        # normal wash taken with thin-airfoil weights (Pistolesi's rule for a linear wash; it holds where wings are close).
        # Trailing legs: the 2D wash averaged over the strip's width (as in the Trefftz plane), its ends spread over
        # `spread`, times the fraction (1 + cos theta) / 2 of a semi-infinite vortex that a point at the
        # strip's 3/4 chord sees.
        n_c = N_CHORD
        theta = (onp.arange(n_c) + 0.5) * onp.pi / n_c
        xi = (1 - onp.cos(theta)) / 2  # Of the points of the wash along the chord, from the leading edge
        wash_weight = (1 - onp.cos(theta)) / onp.sum(1 - onp.cos(theta))  # Of the normal wash
        chord_vector = tall(st["chord"]) * st["xg"]
        leading_edge = st["aerodynamic_center"] - 0.25 * chord_vector
        q = np.repeat(leading_edge, n_c, axis=0) + np.repeat(chord_vector, n_c, axis=0) * tall(onp.tile(xi, n_r))
        # The bound vorticity's wash on the strips, as continuous flat plates (`_plate_wash`: exact in the plate's 2D near
        # field, so it needs no core, and two plates that lie on each other see each other's own 2D wash), only for the
        # pairs of a strip and a panel of wings that are not known to be joined (whose mask below is not known to be 0),
        # each with its n_c points
        # A bridge induces nothing here: it stands for lift carried across a root gap by a body, or by the surface that lies
        # in the gap, which induces its own (counted again, a surface in another wing's gap lost the bridge's 2D wash)
        not_bridge = wide(onp.asarray(ap.is_bridge) == 0)
        strips_of, panels_of, place = _pairs(~is_one[wing_of_strip[:, None], wing_of_panel[None, :]] & not_bridge, (mirror.strip, mirror.panel))
        rows = (n_c * strips_of[:, None] + onp.arange(n_c)).ravel()
        columns = onp.repeat(panels_of, n_c)
        if len(strips_of):
            frames = _plate_frames(ap.left, ap.right, ap.chord)
            # Pairs far apart take the Gauss rule (`_plate_wash_far`), near ones `_plate_wash`, and those between both, by
            # `_far_weight`: a structure, held (`_far_pairs`)
            K_of_pair = _far_pairs(q, ap.left, ap.right, ap.chord, rows, columns, n_c)

            def args_of(chosen: onp.ndarray) -> tuple:
                r = (n_c * strips_of[chosen, None] + onp.arange(n_c)).ravel()
                c_ = onp.repeat(panels_of[chosen], n_c)
                # (Each point with its strip's ends in the y-z plane, from the strip's point: where another plate's sheet
                # crosses the strip, its chordwise jump is taken by the strip's fraction on each side)
                return (
                    [q[r, c] for c in range(3)], [ap.left[c_, c] for c in range(3)], ap.chord[c_], [x[c_] for x in frames],
                    [st["zg"][r // n_c, c] for c in range(3)], [[(end - center)[r // n_c, c] for c in range(3)] for end in (q1, q2)],
                )

            # Each form in one call, for all the pairs that take it: the far form for the far pairs and those between, at
            # the most nodes that one of them takes (each pair's own K gives its field to rounding already, so more nodes
            # move it only below that), and the near form for the near pairs and those between
            far, between, near = (onp.flatnonzero(K_of_pair > 0), onp.flatnonzero(K_of_pair < 0), onp.flatnonzero(K_of_pair == 0))
            if len(between):
                co = _plate_coordinates(*args_of(between)[:5])  # (X, Y, n1, n2, length, along, B, kappa, chord2, e2, c_n)
                weight = _far_weight(_singularities(co[0], co[1], co[5], co[4], co[6], co[7], co[8], co[10]))
            if len(far) + len(between):
                used = np.concatenate([onp.ones(n_c * len(far)), weight]) > 0 if len(between) else None
                K = _FAR_NODES if len(between) else int(onp.max(K_of_pair))
                far_field = _plate_wash_far(*args_of(onp.concatenate([far, between])), K=K, used=used)
            if len(near) + len(between):
                near_field = _plate_wash(*args_of(onp.concatenate([near, between])))
            parts = []  # Of each kind of pair: the pairs, and the field at their points
            if len(far):
                parts.append((far, far_field[: n_c * len(far)] if len(between) else far_field))
            if len(near):
                parts.append((near, near_field[: n_c * len(near)] if len(between) else near_field))
            if len(between):
                parts.append((between, weight * far_field[n_c * len(far) :] + (1 - weight) * near_field[n_c * len(near) :]))
            # Thin-airfoil weights of the points, summed per pair of strip and panel
            values = [np.reshape(per_point, (-1, n_c)) @ wash_weight for _, per_point in parts]
            of_pairs = values[0] if len(values) == 1 else np.concatenate(values)[onp.argsort(onp.concatenate([p for p, _ in parts]))]
            # Put in place (or 0, the last element, for the others)
            of_pairs = np.concatenate([of_pairs, onp.zeros(1)])
            bound_wash = np.reshape(of_pairs[place.ravel()], (n_r, ap.n))
        else:
            bound_wash = onp.zeros((n_r, ap.n))
        length = st["span"]
        # The normal of the strip's trace in the y-z plane, x_hat cross its direction, along the strip's z axis
        cosine = st["zg"][:, 2] * direction[:, 1] - st["zg"][:, 1] * direction[:, 2]
        # For the pairs of a strip and a vertex of wings not known to be joined (the others' ln is 0), and of the left sides
        # of symmetric wings from their mirror images: from the 3/4-chord points to the vertices, with length / sqrt(12) as
        # a fourth coordinate
        three_quarters = center + chord_vector * onp.array([0.5, 0.0, 0.0])
        strips_of, vertices_of, place = _pairs(~is_one[wing_of_strip[:, None], wing_of_vertex[None, :]], (mirror.strip, mirror.vertex_all))
        r = [three_quarters[strips_of, c] - ap.vertices[vertices_of, c] for c in range(3)] + [(length / 12**0.5)[strips_of]]
        fraction = 1 + r[0] * (r[0] ** 2 + r[1] ** 2 + r[2] ** 2 + r[3] ** 2) ** -0.5  # Twice the fraction
        ln_ends = [ln_source[ln_index[offset + strips_of, vertices_of]] for offset in (0, n_r)]
        # The normal wash is the derivative of the mean ln distance along the strip. Its mean over the strip, with the
        # weight's steps at the ends spread linearly over the core a (the strip's uniform weight convolved with one over
        # a, so that strips that tile a span still sum to 1 there), is by parts (<ln> over q2 +- a / 2 - <ln> over
        # q1 +- a / 2) / length: C1 where a sheet crosses a strip's end, with the sheets' kernel. (From the points q1 and
        # q2 themselves, (ln(q2) - ln(q1)) / length, it kinked there, as the mean ln distance from a point does where the
        # point crosses the sheet.)
        trailing = np.concatenate([(ln_ends[0] - ln_ends[1]) * fraction, onp.zeros(1)])
        # Times D / (4 pi): the differences of each panel's right and left vertex
        trailing = np.reshape(trailing[place[:, right_of].ravel()] - trailing[place[:, left_of].ravel()], (n_r, ap.n)) / (4 * onp.pi)
        wash = bound_wash + trailing * tall(cosine / length)
        if not onp.all(is_one | is_zero):  # (Elsewhere, that of the pairs of joined wings is 0 already)
            wash = wash * (1 - same_strip)
        self.wash = self.R.T @ wash.T  # 2 strips x strips

