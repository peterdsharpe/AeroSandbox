import copy
import warnings
from collections.abc import Callable, Sequence
from itertools import accumulate, pairwise
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy._dispatch import hold, is_replaying, read_batch
from aerosandbox.aerodynamics.aero_3D._results import as_vectors
from aerosandbox.aerodynamics.aero_3D.airfoil_stack import (
    _AirfoilStack,
    _get_airfoils_of_strips,
    _has_own_aerodynamics,
    _stack_control_surfaces_of_points,
)
from aerosandbox.aerodynamics.aero_3D.horseshoe_loads import (
    _add_velocity_field,
    _arms,
    _components,
    _compute_freestream_velocities,
    _cross,
    _get_single_operating_point,
    _is_vectorized,
    _wide,
)
from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    _SheetCore,
    _calculate_induced_velocity_horseshoe,
    _get_reaches,
    _smooth_step,
)
from aerosandbox.aerodynamics.aero_3D.sweep_theory import (
    _combine,
    _compute_forward_directions,
    _find_nearby_parts_of_lifting_lines,
    _get_positions_along_wings,
    _straighten_lifting_line,
    _unite,
)
from aerosandbox.common import _Batch, _Results, _run_again_if_changed, _user_stacklevel, _get_numbers
from aerosandbox.geometry import Airfoil, ControlSurface, Wing
from aerosandbox.geometry.airfoil.airfoil import ModelSize
from aerosandbox.geometry.airplane import _index_of_wing
from aerosandbox.library.aerodynamics.high_lift import (
    _ALPHAS_FOR_CL_MAX,
    _ClMaxMethod,
    _Cl_max_from_charts,
    _by_elements,
    _cap_gain,
    _find_maximum_from_derivatives,
    _find_maximum_of_lift,
    _reference_Re,
)
from aerosandbox.numpy.typing import Array, Vectorizable

if TYPE_CHECKING:
    from aerosandbox.geometry import Airplane
    from aerosandbox.performance import OperatingPoint


class _VortexCores(TypedDict, total=False):
    """The vortex cores of `_calculate_induced_velocity_horseshoe()`, see `_SpanwiseLoads._get_vortex_cores()`."""

    vortex_core_radius: float
    solid_core_radius: tuple[np.ndarray, ...]
    sheet_core: _SheetCore


class _BoundVortexCores(_VortexCores, total=False):
    """`_VortexCores`, with a solid core of the bound vortices."""

    bound_solid_core_radius: tuple[np.ndarray, ...]


def _dot(a: list[np.ndarray], b: list[np.ndarray]) -> np.ndarray:
    """Compute the dot product of two vectors, given as lists of components that broadcast."""
    products = [np.multiply(a_i, b_i) for a_i, b_i in zip(a, b)]
    return sum(products[1:], start=products[0])


def _norm(a: list[np.ndarray]) -> np.ndarray:
    """Compute the length of a vector, given as a list of its components."""
    return np.sqrt(_dot(a, a) + 1e-30)  # Its gradient is finite, even in still air


_EVERY = slice(None)  # All rows or columns


def _take(x: Any, rows: onp.ndarray | slice, columns: onp.ndarray | slice) -> Any:
    """
    Take some rows and columns of a matrix with a row for each point and a column for each vortex, where it has more than
    one of these (one broadcasts). Tuples of these are taken one by one, and anything else is taken as it is.
    """
    if isinstance(x, tuple):
        taken = [_take(y, rows, columns) for y in x]
        return type(x)(*taken) if hasattr(x, "_fields") else tuple(taken)  # (A named tuple stays one)
    if len(np.shape(x)) != 2:
        return x
    if rows is not _EVERY and np.shape(x)[0] > 1:
        x = x[rows, :]
    return x if columns is _EVERY or np.shape(x)[1] == 1 else x[:, columns]


def _get_runs(is_in: onp.ndarray, images: onp.ndarray) -> list[slice]:
    """The longest runs of consecutive indices that are `is_in`, and whose images are consecutive, too."""
    runs, start = [], None
    for i in range(len(is_in)):
        if is_in[i] and start is not None and images[i] == images[i - 1] + 1:
            continue
        if start is not None:
            runs.append(slice(start, i))
        start = i if is_in[i] else None
    return runs if start is None else [*runs, slice(start, len(is_in))]


def _gather_mirror_images(
    compute: Callable[[Any, Any], list[np.ndarray]], n: int, m: int, is_left: onp.ndarray, images: onp.ndarray
) -> list[np.ndarray]:
    """`_compute_with_mirror_images()` with two computations, of the rows to compute and of the rest, and one gather."""
    rows, left_rows = onp.flatnonzero(~is_left), onp.flatnonzero(is_left)
    is_mirrored = images != onp.arange(len(images))
    mirrored_columns, others = onp.flatnonzero(is_mirrored), onp.flatnonzero(~is_mirrored)
    computed = compute(rows, _EVERY)
    rest = compute(left_rows, others) if len(others) else None
    # Where each element comes from, in the computed rows and then the rest, flattened
    position = onp.zeros(n, int)
    position[rows] = onp.arange(len(rows))
    index = onp.empty((n, m), int)
    index[rows, :] = position[rows, None] * m + onp.arange(m)
    index[onp.ix_(left_rows, others)] = len(rows) * m + onp.arange(len(left_rows) * len(others)).reshape(len(left_rows), -1)
    mirrored = onp.ix_(left_rows, mirrored_columns)
    index[mirrored] = position[images[left_rows], None] * m + images[mirrored_columns]
    v_index = index.copy()  # From -v, after those
    v_index[mirrored] += len(rows) * m + len(left_rows) * len(others)
    results = []
    for i, component in enumerate(computed):
        parts = [np.reshape(component, -1)]
        if rest is not None:
            parts.append(np.reshape(rest[i], -1))
        if i == 1:
            parts.append(-parts[0])
        results.append(np.reshape(np.concatenate(parts)[(v_index if i == 1 else index).ravel()], (n, m)))
    return results


def _compute_with_mirror_images(
    compute: Callable[[slice, slice], list[np.ndarray]],
    n_points: int,
    n_vortices: int,
    mirror_images: tuple[onp.ndarray, onp.ndarray] | None,
    gather: bool = False,
) -> list[np.ndarray]:
    """
    Compute the velocities [u, v, w] that N vortices of a lattice induce at one point of each (N x N matrices), from
    `compute(rows, columns)`, the velocities at some of the points (a slice of rows) that some of the vortices (a slice of
    columns) induce. With `mirror_images` from `_SpanwiseLoads._get_mirror_images()`, the rows of the left halves of
    symmetric wings are those of their mirror images in the columns of symmetric wings: the same u and w, and -v. This
    takes about half the work. With `gather`, `compute` also takes arrays of indices, and the matrices are gathered in one
    step, which takes the least time, but for JAX, whose compiled code computes the gathered elements one by one (5 times
    the time of a forward run): it gets them put together from slices.
    """
    if mirror_images is None:
        return compute(_EVERY, _EVERY)
    is_left, images = mirror_images
    if gather:
        return _gather_mirror_images(compute, n_points, n_vortices, is_left, images)
    is_mirrored = images != onp.arange(len(images))
    # The rows that are computed, and the columns, each with the run of its images, or None for vortices without one
    computed = {(run.start, run.stop): compute(run, _EVERY) for run in _get_runs(~is_left, onp.arange(n_points))}
    columns = sorted(
        [(run, slice(int(images[run.start]), int(images[run.stop - 1]) + 1)) for run in _get_runs(is_mirrored, images)]
        + [(run, None) for run in _get_runs(~is_mirrored, onp.arange(n_vortices))],
        key=lambda column: column[0].start,
    )
    blocks = []  # Of rows, in their order, each [u, v, w]
    for run in sorted(
        [slice(*rows) for rows in computed] + _get_runs(is_left, images), key=lambda run: run.start
    ):
        if not is_left[run.start]:
            blocks.append(computed[run.start, run.stop])
            continue
        # The images of these rows, in the run of computed rows that holds them
        first = int(images[run.start])
        (start, _), source = next((key, value) for key, value in computed.items() if key[0] <= first < key[1])
        rows = slice(first - start, first - start + run.stop - run.start)
        parts = [[], [], []]
        for columns_run, image in columns:
            if image is None:
                values = compute(run, columns_run)
            else:
                values = [component[rows, image] for component in source]
                values[1] = -values[1]
            for part, value in zip(parts, values):
                part.append(value)
        blocks.append([np.concatenate(part, axis=1) if len(part) > 1 else part[0] for part in parts])
    return [np.concatenate([block[i] for block in blocks], axis=0) for i in range(3)]


def _get_sections(wing: Wing, sides: tuple[int, ...]) -> list[tuple[Vectorizable, ...]]:
    """
    Get where the sections of a wing (1 in `sides`) and of its mirror image (-1) lie.

    Each is a tuple with the leading edge (x, y, z) and the chord at both cross-sections: 8 numbers [m]. As in
    `Wing.mesh_thin_surface()`, sections without span are left out, and so are the mirror images of sections that lie
    on the plane of symmetry, such as those of a fin, which are the sections themselves.
    """

    def is_on_plane(i: int) -> bool:
        return all(_coincide((xsec.xyz_le[1],), (0,)) for xsec in wing.xsecs[i : i + 2])

    return [
        tuple(
            quantity
            for xsec in wing.xsecs[i : i + 2]
            for quantity in (
                xsec.xyz_le[0],
                side * xsec.xyz_le[1],
                xsec.xyz_le[2],
                xsec.chord,
            )
        )
        for side in sides
        for i in range(len(wing.xsecs) - 1)
        if wing._section_has_span(i) and not (side == -1 and is_on_plane(i))
    ]


def _get_closeness(
    place: tuple[Vectorizable, ...],
    sections: list[tuple[Vectorizable, ...]] | list[list[tuple[Vectorizable, ...]]],
    compare_chords: bool = True,
) -> Vectorizable:
    """
    Get how close a place is to a wing, from 0 to 1.

    This is exactly 1 if the place is on the wing, and exactly 0 at a gap of 10% of the chord of the place or more; in
    between, it falls by the smooth step `_smooth_step()` of the squared gap. If the chords must overlap, too, the overlap
    rises by the same step, from 0 to 10% of their harmonic mean. It has no jumps or kinks, which would mislead an
    optimizer: the gap is the exact distance, whose square is smooth up to its first derivatives; the chord of the wing
    and its leading edge go on linearly beyond the ends of its sections, as they run along them; the ends of the two
    chords are compared smoothly (see below); and the sections combine smoothly, too.

    Parameters
    ----------
    place : tuple[Vectorizable, ...]
        A cross-section of another wing: the x, y and z of its leading edge, and its chord [m].
    sections : list[tuple[Vectorizable, ...]]
        The sections of the wing, from `_get_sections()`: the place is as close to the wing as to any of them, by
        `_unite()`, without a dip where it passes from one section to the next. Or a list of such lists, one for each
        side of a symmetric wing: these combine by `_combine()`, so that a place that both sides see alike, such as a
        fin at the root, counts once. (All sections are measured together, in one array.)
    compare_chords : bool
        If True, the two chords must overlap, too. If False, this looks along the x-axis, and only sees the gap in the
        y-z plane.
    """
    sizes = None  # Of the groups that are not empty
    if sections and isinstance(sections[0], list):  # Groups: the two sides of a symmetric wing, which see alike
        groups = [group for group in sections if isinstance(group, list) and group]
        sizes = [len(group) for group in groups]
        sections = [section for group in groups for section in group]
    if not sections:
        return 0.0
    x, y, z, chord = place
    x_a, y_a, z_a, chord_a, x_b, y_b, z_b, chord_b = [
        np.array(list(quantity)) for quantity in zip(*sections)
    ]
    # The closest point on each section, and how far along it this is from its first cross-section
    dy, dz = y_b - y_a, z_b - z_a
    along = ((y - y_a) * dy + (z - z_a) * dz) / (dy**2 + dz**2)
    t = np.clip(along, 0, 1)
    gap_squared = (y - y_a - t * dy) ** 2 + (z - z_a - t * dz) ** 2

    gap_ratio = gap_squared / (0.1 * chord + 1e-6) ** 2
    if not compare_chords:
        closeness = 1 - _smooth_step(gap_ratio)
    else:
        x_there = x_a + along * (x_b - x_a)
        chord_there = chord_a + along * (chord_b - chord_a)
        # About the smaller chord, but positive and smooth: the harmonic mean with the mean chord of the section
        scale = 2 * chord * (chord_a + chord_b) / (2 * chord + chord_a + chord_b + 1e-12) + 1e-6  # [m]
        smoothing = (0.1 * scale) ** 2

        def get_extreme(a, b, sign):  # The larger (1) or smaller (-1): smooth, within 5% of the scale where a = b
            return (a + b) / 2 + sign * ((a - b) ** 2 + smoothing) ** 0.5 / 2

        overlap = get_extreme(x + chord, x_there + chord_there, -1) - get_extreme(x, x_there, 1)
        # Both smooth steps at once: of the gap, and of the overlap
        steps = _smooth_step(np.stack(np.broadcast_arrays(gap_ratio, 10 * overlap / scale)))
        closeness = (1 - steps[0]) * steps[1]
    if sizes is None:
        return _unite(closeness[i] for i in range(len(sections)))
    starts = [0, *accumulate(sizes)]
    return _combine(_unite(closeness[i] for i in range(a, b)) for a, b in pairwise(starts))


def _get_joined(
    end: tuple[Vectorizable, ...],
    further: tuple[Vectorizable, ...],
    sections: list[list[tuple[Vectorizable, ...]]],
) -> Vectorizable:
    """
    Get how well an end of a wing, with a place further along it from `_get_ends()`, is joined to another wing, from its
    sections (see `_SpanwiseLoads._start_lattice()`). Where the end is not close at all, a number, this is 0 at once.
    """
    closeness = _get_closeness(end, sections)
    if np.is_number(closeness) and np.ndim(closeness) == 0 and closeness == 0:
        return closeness
    return closeness * (1 - _get_closeness(further, sections, False))


def _get_gaps(
    place: tuple[Vectorizable, ...], sections: list[tuple[Vectorizable, ...]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get the gap [m] from a place to each of some sections from `_get_sections()`, in the y-z plane, as in
    `_get_closeness()`, and the y and z of the nearest point of each section.
    """
    y_a, z_a, y_b, z_b = [np.array([s[k] for s in sections]) for k in (1, 2, 5, 6)]
    dy, dz = y_b - y_a, z_b - z_a
    t = (place[1] - y_a) * dy + (place[2] - z_a) * dz
    t = np.clip(t / (dy**2 + dz**2), 0, 1)
    y, z = y_a + t * dy, z_a + t * dz
    return np.hypot(place[1] - y, place[2] - z), y, z


def _get_ends(wing: Wing) -> list[tuple[tuple[Vectorizable, ...], ...]]:
    """
    Get the cross-sections at the two ends of a wing, each with a place further along the wing, by 20% of the chord.
    """
    sections = _get_sections(wing, sides=(1,))
    if not sections:
        return []
    ends = []
    for end, neighbor in [
        (sections[0][:4], sections[0][4:]),
        (sections[-1][4:], sections[-1][:4]),
    ]:
        x, y, z, chord = end
        dx, dy, dz = [neighbor[k] - end[k] for k in range(3)]
        step = 0.2 * chord / (dy**2 + dz**2) ** 0.5
        ends.append((end, (x + step * dx, y + step * dy, z + step * dz, chord)))
    return ends


def _get_known_value(x: Vectorizable) -> np.ndarray | None:
    """
    Get the value of `x` for a decision about the geometry: as `np.get_value()` gives it, or, where that is NaN (in a
    batch of `jax.vmap()` or `torch.vmap()`), from `np.known_value()`. None if it is not known.
    """
    value = np.get_value(x)
    return np.known_value(x) if np.any(np.isnan(value)) else value


def _coincide(a: tuple[Vectorizable, ...], b: tuple[Vectorizable, ...]) -> bool:
    """
    Return whether two places, such as cross-sections from `_get_ends()`, are the same for all values of the variables.

    As in `Wing._section_has_span()`, they are within 1e-8 m at the initial guess, and their difference is the same for
    all values of the variables (`np.known_value()`).
    """
    gap = sum(np.sum((p - q) ** 2) for p, q in zip(a, b))
    if np.sum(np.get_value(gap)) > 1e-16:  # Not NaN, as under `jax.vmap()`, where `np.known_value()` can tell
        return False
    known = np.known_value(gap)
    if known is None:  # In a batch, each airplane has a rounding error of its own
        return bool(np.known_value(gap <= 1e-16))
    return bool(np.sum(known) <= 1e-16)


def _find_halves(wings: Sequence[Wing], get_ends: Callable[[Wing], list] = _get_ends) -> tuple[int, ...]:
    """
    Find the wings that are the left half of another wing, as for wings drawn as a right and a left panel.

    Two wings that are not symmetric are the halves of one wing if an end of each lies at the same place (`_coincide()`)
    on the plane of symmetry, they leave it to opposite sides, and no other end there does. The lifting-line solvers
    then see one lifting line, which runs on through the joint, as for the halves of a symmetric wing, with the later
    of the two wings as its left half. So both give the same results. Wings that stay on the plane, such as a fin and a
    ventral fin, are not halves, and do not count as other ends. Where the two ends are at the same place only at the initial guess of an `Opti`, or under
    `jax.jit()`, where no value is known, the wings stay two that are joined, which gives nearly the same results.

    Returns
    -------
    tuple[int, ...]
        For each wing, the index of the wing whose left half it is, or its own index.
    """

    def get_side(y: Vectorizable) -> int:
        """The side to which a wing leaves the plane of symmetry, from a place on it: 1, -1, or 0 if not known."""
        if np.library_of(y) == "unsolved" or is_replaying():  # Where the solver starts, held (see `hold()`)
            message = "to which side a wing leaves the plane of symmetry, which decides the halves of a lifting line"
            sign = hold(np.sign, y, message=message)
            if np.is_symbolic(sign):  # A formula, of bare symbols of CasADi
                sign = np.known_value(sign)
        else:
            sign = _get_known_value(np.sign(y))  # Also in a batch of different sizes
        return 0 if sign is None else int(np.all(sign > 0)) - int(np.all(sign < 0))

    halves = list(range(len(wings)))
    if sum(not wing.symmetric for wing in wings) < 2:  # No two wings can be halves
        return tuple(halves)
    ends = [
        (i, wing.symmetric, (x, side * y, z, chord), side * further[1])
        for i, wing in enumerate(wings)
        for (x, y, z, chord), further in get_ends(wing)
        for side in ((1, -1) if wing.symmetric else (1,))
    ]
    ends = [(*end[:3], get_side(end[3])) for end in ends if _coincide(end[2][1:2], (0,))]
    ends = [end for end in ends if end[3] != 0]
    paired = set()
    for _, _, place, _ in ends:
        meeting = [(i, symmetric, side) for i, symmetric, there, side in ends if _coincide(place, there)]
        if len(meeting) == 2 and not any(symmetric for _, symmetric, _ in meeting):
            (a, _, side_a), (b, _, side_b) = meeting
            if a != b and side_a != side_b and not {a, b} & paired:  # A wing has only two halves
                halves[max(a, b)] = min(a, b)
                paired |= {a, b}
    return tuple(halves)


def _check_halves_in_batch(wings: Sequence[Wing], halves: tuple[int, ...]) -> None:
    """
    Raise an error for a batch of `vmap()` unless `halves` (`_find_halves()`) are those of each of its airplanes alone: a
    lifting line that runs on through the joint is one of another layout than two that end there.
    """
    if sum(not wing.symmetric for wing in wings) < 2:
        return
    ends = [(wing, end) for wing in wings for end in _get_ends(wing)]
    cases = read_batch(np.array([[*place, *further] for _, (place, further) in ends]))
    if cases is None:
        return
    # Airplanes with the same ends on the plane of symmetry, sides, and ends at the same place have the same halves
    gaps = onp.sum((cases[:, :, None, :4] - cases[:, None, :, :4]) ** 2, axis=-1)
    kinds = onp.concatenate([cases[:, :, 1] ** 2 <= 1e-16, onp.sign(cases[:, :, 5]), (gaps <= 1e-16).reshape(len(cases), -1)], axis=1)
    for case in cases[onp.unique(kinds, axis=0, return_index=True)[1]]:
        alone = _find_halves(wings, lambda wing: [(x[:4], x[4:]) for (w, _), x in zip(ends, case) if w is wing])
        if alone != halves:
            left = next(i for i in range(len(wings)) if alone[i] != halves[i])
            right = min(alone[left], halves[left])
            raise NotImplementedError(
                f"The wings '{wings[right].name}' and '{wings[left].name}' are the two halves of one wing in some airplanes "
                "of this batch, but not in others. Analyze these in separate batches, or in a loop."
            )


def _compute_strip_centers(
    widths: np.ndarray, joints: tuple[Vectorizable, Vectorizable]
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
    joints : tuple[Vectorizable, Vectorizable]
        Whether the wing ends at the first and at the last edge (0), or goes on there with its mirror
        image or another wing (1); see `_SpanwiseLoads._start_lattice()`.

    Returns
    -------
    np.ndarray
        The location of each control point: 0 is at the first edge of its strip, and 1 at the last. With
        even spacing, it is 0.5, except for 0.625 (or 0.375) next to a wing tip.
    """
    # How fast the location of each edge changes with the parameter: the mean of the widths on both sides. Below 3 times
    # the smaller width, which keeps the interpolation monotone (F. Fritsch and R. Carlson, SIAM Journal on Numerical
    # Analysis, 1980), it rises smoothly to that limit where one width is more than 3 times the other: 3 - 2 / (r - 1)
    # times the smaller one, for a ratio r, whose value and slope are those of the mean at r = 3.
    a, b = widths[:-1], widths[1:]
    smaller, larger = np.minimum(a, b), np.maximum(a, b)
    is_limited = larger > 3 * smaller
    difference = np.where(is_limited, larger - smaller, 1)
    slopes = np.concatenate(
        [
            np.array([joints[0] * widths[0]]),
            np.where(is_limited, 3 * smaller - 2 * smaller**2 / difference, (a + b) / 2),
            np.array([joints[1] * widths[-1]]),
        ]
    )
    return 0.5 + (slopes[:-1] - slopes[1:]) / (8 * widths)


def _get_numbers_of_field(
    field: Callable[[np.ndarray], np.ndarray] | None,
) -> Callable[[np.ndarray], np.ndarray] | None:
    """Return a velocity field (`added_velocity`) that gives the numbers of the arrays that `field` gives."""
    if field is None:
        return None
    return lambda points: _get_numbers(field(points))


class _Loads(_Results):
    """
    The loads along the span. Before version 5, its vectors were lists of their x, y, and z components, by other keys,
    which raise a `KeyError` that names the new ones: `loads["force_per_span"][2]` is not the third strip's force.
    """

    _old_keys = {
        old: f"{new!r}, an array whose last axis is xyz, after the strips' axis"
        for old, new in [
            ("force_per_span", "F_g_per_span"),
            ("internal_force", "internal_F_g"),
            ("internal_moment", "internal_M_g"),
        ]
    } | {
        old: f"{new!r}, an array whose last axis is xyz"
        for old, new in [("root_force", "root_F_g"), ("root_moment", "root_M_g")]
    }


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

    # Whether it is only the guess of `NonlinearLiftingLine`, which warns of the same geometry itself, and which need not
    # converge: then no warning of either
    _is_guess = False

    # What the analysis has
    airplane: "Airplane"
    op_point: "OperatingPoint"
    xyz_ref: Array  # The moment reference point, which follows the airplane's if not given
    spanwise_resolution: int
    spanwise_spacing_function: Callable[[float, float, int], np.ndarray]
    vortex_core_radius: float
    align_trailing_vortices_with_wind: bool
    run: Callable[..., dict[str, Any]]
    # What `run()` sets
    front_left_vertices: np.ndarray
    back_left_vertices: np.ndarray
    back_right_vertices: np.ndarray
    front_right_vertices: np.ndarray
    vortex_centers: np.ndarray
    forces_geometry: np.ndarray
    moments_geometry: np.ndarray
    chords: np.ndarray  # Of the strips, in the lifting lines, which take a `section_model`

    # Counts and indices, which fix the layout of the model
    _decides_the_model = (
        "spanwise_resolution",
        "n_panels",
        "_strips",
        "_joints",
        "_panels_per_strip",
        "_wing_indices",
        "_halves",
    )

    model_size: ModelSize = "small"  # Of NeuralFoil
    # The transition of NeuralFoil; also for analyses that were saved before AeroSandbox 5.0, which do not have these
    n_crit = 9.0
    xtr_upper = 1.0
    xtr_lower = 1.0
    section_model: Callable[..., dict] | None = None  # Instead of NeuralFoil, as in `AeroBuildup`
    _panels_per_strip = 1
    # The air's velocity in addition to the freestream, a function of points; also for analyses saved before AeroSandbox 5.0
    added_velocity: Callable[[np.ndarray], np.ndarray] | None = None

    def _get_numbers(self):
        """`_get_numbers()` of the analysis, whose `added_velocity` gives numbers, too: a solver works with these."""
        numbers = _get_numbers(self)
        numbers.added_velocity = _get_numbers_of_field(self.added_velocity)
        return numbers

    def _get_section_inputs(self) -> dict[str, Any] | None:
        """The inputs of the `section_model` with a value for each strip: the name of its wing, and its chord [m]. None
        without a model."""
        if self.section_model is None:
            return None
        names = [wing.name for wing in self.airplane.wings]
        return {
            "wing_name": onp.array([names[i] for (i, _), (start, stop) in self._strips.items() for _ in range(start, stop)]),
            "chord": self.chords,
        }

    def _start_lattice(self) -> None:
        """
        Forget the strips of the last lattice, and find out where the wings are joined.

        This sets `_joints`: for each wing, a list of its two ends. Each has the two places from `_get_ends()`, and an
        array that says how well the end is joined to each wing of the airplane, from 0 to 1. For the wing itself, this
        means its own mirror image.

        An end is joined to another wing if it lies on it, such as the root of a winglet, or of a fin that stands on the
        other wing. But it is not if the first wing also runs along the other one from there, such as a strake and a
        wing that both start at the root. These two only overlap.

        So how well it is joined is how close the end is to the other wing, times 1 minus how close the place further
        along it is (`_get_closeness()`): smooth, so that the results have no jumps or kinks as the geometry changes, and
        exactly 1 where the end lies on the other wing and the place further along does not, as for the two halves of a
        wing drawn as two wings.

        It warns where the root of a symmetric wing almost meets its mirror image, but does not (`_check_mirror_images()`).
        """
        self._strips = {}
        self._strip_centers = {}
        self._turned_over = ()  # The indices of the wings whose faces are turned (`_is_turned_over()`)
        self._joints = []
        wings = self.airplane.wings
        if not wings:
            raise ValueError(
                f"`{type(self).__name__}` models wings, but the airplane has none. For fuselages alone, use `asb.AeroBuildup`."
            )
        self._halves = _find_halves(wings)
        sections_of = {}  # Of each wing and side, found once (a plain dict, which `torch.compile` reads)
        for i, wing in enumerate(wings):
            others = []  # The sections of all wings that this one may be joined to
            for j, other in enumerate(wings):
                sides = (1, -1) if wing.symmetric or other.symmetric else (1,)
                for side in sides[1:] if i == j else sides:
                    if (j, side) not in sections_of:
                        sections_of[j, side] = _get_sections(other, (side,))
                others.append([sections_of[j, side] for side in (sides[1:] if i == j else sides)])
            self._joints.append(
                [
                    (
                        end,
                        further,
                        np.array([_get_joined(end, further, sections) for sections in others]),
                    )
                    for end, further in _get_ends(wing)
                ]
            )
        self._check_mirror_images(wings)

    def _check_mirror_images(self, wings: Sequence[Wing]) -> None:
        """
        Warn where the root of a symmetric wing almost meets its own mirror image, but does not, after `_start_lattice()`.

        This is the rule of `VortexLatticeMethod._check_joints()` for an end joined to another wing: where the root is
        joined to its mirror image, as `_start_lattice()` sees it (more than half: a gap of less than 0.1 / sqrt(2) of
        its chord, so a root less than 3.5% of its chord from the plane of symmetry), a gap of more than 0.1% of its
        chord is a gap. A root further from the plane, as for a wing on each side of a fuselage, gets no warning.
        """
        if self._is_guess:
            return
        for i, (wing, joints) in enumerate(zip(wings, self._joints)):
            sections = _get_sections(wing, (-1,)) if wing.symmetric else []
            for end, _, joined in joints:
                if not sections or np.is_symbolic([end, sections, joined]):
                    continue
                gap = np.min(_get_gaps(end, sections)[0])
                if joined[i] > 0.5 and gap > 0.001 * end[3]:
                    warnings.warn(
                        f"The root of the symmetric wing '{wing.name}' is {gap * 1000:.3g} mm ({gap / end[3]:.1%} of "
                        "its chord) from its mirror image, so the lattice has a gap between the halves that it can't "
                        "resolve: the lift may be several percent too small, more so on a finer mesh. Put the root "
                        "on y = 0.",
                        stacklevel=_user_stacklevel(),
                    )

    def _add_strips(self, wing_index: int, wing: Wing) -> None:
        """
        Add the strips of a wing to `_strips` and `_strip_centers`, after `_start_lattice()`.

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
        if wing._is_turned_over():  # Its faces have the first cross-section on their right edge
            self._turned_over = (*self._turned_over, wing_index)
        for side in ["right", "left"] if wing.symmetric else ["right"]:
            start = max((stop for _, stop in self._strips.values()), default=0)
            self._strips[wing_index, side] = (start, start + n)
            self._strip_centers[wing_index, side] = _compute_strip_centers(
                widths,
                tuple(  # At the first and the last end
                    _unite(joined[j] for j in range(np.length(joined)))
                    for *_, joined in self._joints[wing_index]
                ),
            )

    def _get_positions_along_lifting_lines(
        self,
        chord_vectors: np.ndarray,
        vortex_centers: np.ndarray,
        vortex_bound_leg: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Get where each strip lies along its lifting line [m], as in `_get_positions_along_wings()`, and which lifting
        line that is: the index of its wing, or of the wing whose left half it is (`_find_halves()`). A left half has
        negative positions, as the left side of a symmetric wing has.

        Parameters
        ----------
        chord_vectors, vortex_centers, vortex_bound_leg : np.ndarray
            Of each strip, as in `_get_positions_along_wings()`.
        """
        wings = np.concatenate(
            [np.full(stop - start, i) for (i, _), (start, stop) in self._strips.items()]
        )
        halves = getattr(self, "_halves", None)  # None in analyses saved before it
        if halves is not None:
            _check_halves_in_batch(self.airplane.wings, halves)
        lines = wings if halves is None else np.array(halves, dtype=int)[wings]
        positions = _get_positions_along_wings(
            strips=self._strips,
            strip_centers=self._strip_centers,
            chord_vectors=chord_vectors,
            vortex_centers=vortex_centers,
            vortex_bound_leg=vortex_bound_leg,
        )
        return positions * np.where(lines == wings, 1, -1), lines

    def _get_strip_centers(self) -> np.ndarray:
        """
        Get where the control point of each strip lies between its left and its right edge, from 0 to 1.
        """
        turned_over = getattr(self, "_turned_over", ())
        return np.concatenate(
            [  # The left side is mirrored
                centers if (side == "right") != (wing in turned_over) else 1 - centers
                for (wing, side), centers in self._strip_centers.items()
            ]
        )

    def _get_panel_centers(self) -> np.ndarray:
        """The same as `_get_strip_centers()`, with a value for each panel."""
        centers = self._get_strip_centers()
        return centers[np.repeat(np.arange(np.length(centers)), self._panels_per_strip)]

    def _get_control_points(
        self, left_points: np.ndarray, right_points: np.ndarray
    ) -> np.ndarray:
        """
        Get the points where the flow counts, from two points on the left and right edges of all panels.
        Also works for vectors.
        """
        centers = np.reshape(self._get_panel_centers(), (-1, 1))
        return left_points + centers * (right_points - left_points)

    def _get_joints(self) -> np.ndarray:
        """
        Get how well each two wings are joined, as a symmetric matrix of numbers from 0 to 1.

        Where two wings are joined, such as a wing and its winglet, each has a strong vortex, and the two nearly
        cancel. So they must be treated like one wing.
        """
        joints = np.array(
            [
                [
                    1.0 if i == j else _unite(x[j] for *_, x in ends)
                    for j in range(len(self._joints))
                ]
                for i, ends in enumerate(self._joints)
            ]
        )
        return _combine([joints, joints.T])  # Smooth where both are joined to each other

    def _get_solid_core_radii(self, spans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the radii of the solid core that each control point sees in all trailing vortices [m], as two Nx1 arrays.

        These are the distances from the control point to the two edges of its strip, as seen along the wake. The core
        ends at the nearer one, smoothly (`_get_solid_core_factor()`). The vortices of its own strip, of the neighbors,
        and of any wing that is joined to an edge of the strip are not closer than this, so nothing changes for them. But a trailing vortex of another wing may run across the
        strip, such as from a wing to a tail at the same height. It drives the flow on one side of the strip up, and
        on the other side down. The control point should feel the mean of the two, and not the velocity next to a line
        vortex, which has no limit. This core comes close to that.

        Parameters
        ----------
        spans : np.ndarray
            For each panel, a vector from a point on its left edge to one on its right edge [m]. Nx3.
        """
        widths = (np.sum(spans**2, axis=1) - (spans @ self._wake_direction) ** 2) ** 0.5
        centers = self._get_panel_centers()
        return tuple(np.reshape(widths * c, (-1, 1)) for c in (centers, 1 - centers))

    def _get_vortex_cores(
        self, wing_indices: np.ndarray, spans: np.ndarray
    ) -> _VortexCores:
        """
        Get the vortex cores for the influence of all vortices on all control points, as arguments of
        `_calculate_induced_velocity_horseshoe()`.

        Parameters
        ----------
        wing_indices : np.ndarray
            The wing that each of the N panels belongs to.
        spans : np.ndarray
            The vectors along their bound vortices [m]. Nx3.
        """
        # The wake of a wing is a smooth sheet of vorticity, which the lattice cuts into trailing legs one strip apart.
        # Where another wing meets it, as a tail does, its loads would still change in steps while a leg moves across
        # its strips, which misleads an optimizer. So there, each leg has a solid core of half the spacing of the legs
        # at its place, which meets those of its neighbors: then their sum is about a sheet again. Outside of it,
        # nothing changes, as the field of a sheet is that of its legs there; and it vanishes with the mesh. It sets in
        # behind the trailing edge, where the wake has left the wing, over a chord: where two lifting lines come near each
        # other, as a strut that meets a wing, the legs are resolved and must cancel. So must the strong vortices of two
        # wings that are joined.
        joints = self._get_joints()[wing_indices, :][:, wing_indices]
        cores = _VortexCores(
            vortex_core_radius=self.vortex_core_radius,
            solid_core_radius=self._get_solid_core_radii(spans),
        )
        if np.is_number(joints) and np.all(joints == 1):  # A single wing, or all joined: no sheet core at all
            return cores
        return _VortexCores(
            **cores,
            sheet_core=_SheetCore(
                # Half the spacing of the legs, as seen along the wake: the mean width of the strips on both sides
                *(np.reshape(spacing / 2, (1, -1)) for spacing in self._at_legs(
                    (np.sum(spans**2, axis=1) - (spans @ self._wake_direction) ** 2) ** 0.5
                )),  # fmt: skip
                weight=1 - joints,
                **self._get_wake_starts(),
            ),
        )

    def _get_wake_starts(self) -> dict[str, Any]:
        """
        Get where the wake of the strip of each panel leaves the wing, at its left and at its right edge: the trailing edge
        there, (x, y, z) [m], each a 1xN array, and a length over which a sheet core sets in behind it, the chord of the
        strip [m], 1xN (at the legs' places, see `_at_legs()`).
        """
        n = self._panels_per_strip
        first = onp.repeat(onp.arange(0, np.length(self.front_left_vertices), n), n)  # Of the strip of each panel
        last = first + n - 1
        fronts = (self.front_left_vertices[first, :] + self.front_right_vertices[first, :]) / 2
        backs = (self.back_left_vertices[last, :] + self.back_right_vertices[last, :]) / 2
        left_length, right_length = self._at_legs(np.linalg.norm(backs - fronts, axis=1))
        return dict(
            left_start=tuple(np.reshape(self.back_left_vertices[last, i], (1, -1)) for i in range(3)),
            right_start=tuple(np.reshape(self.back_right_vertices[last, i], (1, -1)) for i in range(3)),
            left_length=np.reshape(left_length, (1, -1)),
            right_length=np.reshape(right_length, (1, -1)),
        )

    def _at_legs(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Get a value of the strip of each panel at the places of its left and its right trailing legs: the mean of those of
        the two strips that the leg separates, or at an end of a wing, that of its own strip (at the root of a symmetric
        wing, of both). So the two horseshoes whose legs lie at the same place get the same.

        Parameters
        ----------
        values : np.ndarray
            The value of the strip of each of the N panels.
        """
        n = self._panels_per_strip
        inner, outer = onp.arange(np.length(values)), onp.arange(np.length(values))  # The neighbors' panels
        is_left_inner = onp.ones(np.length(values), bool)  # Whether the left edge is toward the first cross-section
        turned_over = getattr(self, "_turned_over", ())
        for (wing, side), (start, stop) in self._strips.items():
            panels = onp.arange(start * n, stop * n)
            inner[panels[n:]], outer[panels[:-n]] = panels[:-n], panels[n:]
            is_left_inner[panels] = (side == "right") != (wing in turned_over)
        toward_first, toward_last = (values + values[inner]) / 2, (values + values[outer]) / 2
        return (
            np.where(is_left_inner, toward_first, toward_last),
            np.where(is_left_inner, toward_last, toward_first),
        )

    def _get_mirror_images(self) -> tuple[onp.ndarray, onp.ndarray] | None:
        """
        Get, for each panel, whether it is on the left half of a symmetric wing, and the index of its mirror image across
        the plane y = 0: the same panel on the other half (or itself, on another wing). The left half of the lattice of a
        symmetric wing is the mirror image of its right half, with the left and right edges of each panel swapped, so a
        vortex on it induces the mirror image of the velocity of its image at the mirrored point: the same u and w, and
        -v (see `_compute_with_mirror_images()`). None if no wing is symmetric, or if the trailing vortices are not
        mirror images of each other, as with sideslip and `align_trailing_vortices_with_wind`.
        """
        if self.align_trailing_vortices_with_wind:
            beta = self.op_point.beta_deg
            if not (np.is_number(beta) and onp.all(onp.asarray(beta) == 0)):
                return None
        n = self._panels_per_strip
        images = onp.arange(max(stop for _, stop in self._strips.values()) * n)
        is_left = onp.zeros(len(images), bool)
        for (wing, side), (start, stop) in self._strips.items():
            if side == "left":
                first = self._strips[wing, "right"][0]
                left = onp.arange(start * n, stop * n)
                right = onp.arange(first * n, (first + stop - start) * n)
                images[left], images[right] = right, left
                is_left[left] = True
        return (is_left, images) if is_left.any() else None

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
        lifting_lines: np.ndarray,
    ) -> list[np.ndarray]:
        """
        Compute the velocities that the horseshoe vortices of lifting lines induce at the control points of
        all N strips, per unit strength.

        Each strip sees the part of the lifting line that is close to it as straight. So this part does not
        change the speed of the flow along the wake. Otherwise, at a sharp corner such as a winglet, or the root of
        a wing with much dihedral, this change would grow without limit as the strips get narrower.

        Parameters
        ----------
        left_vortex_vertices, right_vortex_vertices, vortex_centers, chord_vectors, positions, wing_indices
            As in `_straighten_lifting_line()`.
        lifting_lines : np.ndarray
            For each strip, the index of its lifting line, from `_get_positions_along_lifting_lines()`, as are the
            positions. The two halves of a wing (`_find_halves()`) are one lifting line, and not two wings with a joint.

        Returns
        -------
        list[np.ndarray]
            The components of the velocity, in geometry axes [m/s per m^2/s]. Each is an N x N array, with a
            row for each control point, and a column for each vortex.
        """
        weights, offsets = _find_nearby_parts_of_lifting_lines(
            left_vortex_vertices=left_vortex_vertices,
            right_vortex_vertices=right_vortex_vertices,
            chord_vectors=chord_vectors,
            positions=positions,
            wing_indices=wing_indices,
            lifting_lines=lifting_lines,
            joints=[
                (
                    i,
                    (side * end[1], end[2]),
                    (side * (further[1] - end[1]) / step, (further[2] - end[2]) / step),
                    end[3],
                    joined * (np.array(self._halves) != self._halves[i]),
                )
                for i, ends in enumerate(self._joints)
                for end, further, joined in ends
                for step in [0.2 * end[3] + 1e-12]
                for side in ((1, -1) if self.airplane.wings[i].symmetric else (1,))
            ],
            wake_direction=self._wake_direction,
        )
        left_vertices, right_vertices = _straighten_lifting_line(
            left_vortex_vertices=left_vortex_vertices,
            right_vortex_vertices=right_vortex_vertices,
            vortex_centers=vortex_centers,
            weights=weights,
            offsets=offsets,
            wake_direction=self._wake_direction,
        )
        spans = right_vortex_vertices - left_vortex_vertices
        # In a real wing, the vorticity is spread over the chord. So for the wings around it, it acts like a line
        # vortex with a core of about a quarter of the chord. This matters where two lifting lines cross. The bound
        # vortices of the same wing are not closer than the edges of the strip, so there, nothing changes.
        chords_squared = np.sum(chord_vectors**2, axis=1)
        mean_chords = (
            np.add(
                np.reshape(chords_squared, (-1, 1)), np.reshape(chords_squared, (1, -1))
            )
            / 2
        ) ** 0.5
        is_same_wing = np.reshape(lifting_lines, (-1, 1)) == np.reshape(lifting_lines, (1, -1))
        # For the same wing, the core ends at the nearer edge of the strip; for others, at the core of the chord.
        bound_core_radii = tuple(
            np.where(is_same_wing, radii, other)
            for radii, other in zip(
                self._get_solid_core_radii(spans), (0.25 * mean_chords, np.inf)
            )
        )

        cores: _BoundVortexCores = {
            **self._get_vortex_cores(wing_indices, spans),
            "bound_solid_core_radius": bound_core_radii,
        }
        if "sheet_core" in cores:
            field = tuple(np.reshape(vortex_centers[:, i], (-1, 1)) for i in range(3))
            cores["sheet_core"] = _get_reaches(
                cores["sheet_core"], field, tuple(left_vertices), tuple(right_vertices), self._wake_direction,
                wing_indices,
            )

        def compute(rows, columns):
            return list(
                _calculate_induced_velocity_horseshoe(
                    *[np.reshape(vortex_centers[rows, i], (-1, 1)) for i in range(3)],
                    *_take(tuple(left_vertices), rows, columns),
                    *_take(tuple(right_vertices), rows, columns),
                    gamma=1.0,
                    trailing_vortex_direction=self._wake_direction,
                    **{name: _take(value, rows, columns) for name, value in cores.items()},
                )
            )

        n = np.length(vortex_centers)
        gather = np.library_of([vortex_centers, *left_vertices, *right_vertices]) != "jax"
        influences = _compute_with_mirror_images(compute, n, n, self._get_mirror_images(), gather=gather)
        influences_along_wake = sum(
            influence * self._wake_direction[i]
            for i, influence in enumerate(influences)
        )
        return [
            influence - weights * influences_along_wake * self._wake_direction[i]
            for i, influence in enumerate(influences)
        ]

    def get_spanwise_loads(
        self,
        wing: Wing | str | int = 0,
        side: Literal["right", "left"] = "right",
        axis_x_over_c: float = 0.25,
        include_stall_margin: bool = False,
    ) -> dict[str, Vectorizable]:
        """
        Compute the loads along the span of a wing: local lift coefficients, lift per meter of span,
        shear, bending moment, torque, and more.

        Uses the results of the last `run()`, and runs the analysis first if it has not run since its inputs were set,
        such as by `analysis.op_point = ...`, `analysis.op_point.alpha_deg = 8`, or an optimizer's step on a tensor of PyTorch.
        Not seen, so call `run()` then: an element of an array changed in place, such as `op_point.alpha_deg[0] = 8`, and a
        value that a function such as `added_velocity` captures. A copy, a solution (`sol(analysis)`), a pickle or a file
        answers from the results that it holds. In an `Opti`, where a run of `NonlinearLiftingLine` adds unknowns and
        equations, a changed input raises an error that says to call `run()`.

        Parameters
        ----------
        wing : Wing | str | int
            The wing: one of `airplane.wings` (or the wing as given), its name, or its index in that list.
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
            stall where this margin first reaches zero, and is negative beyond the stall. (In the lifting
            lines, whose lift falls again beyond the stall, the 'CL' here is that of the airfoil at the
            strip's angle of attack, so that the margin is zero at the stall angle, where its sign flips.)
            NeuralFoil's maximum lift is often 10 to 30% too high for NACA airfoils. `high_lift_wing()`
            in `aerosandbox.library.aerodynamics` has a better method for these.
            Only stall at positive lift is considered.

        Returns
        -------
        dict[str, Vectorizable]
            A dictionary of arrays with one value for each of the wing's N strips, from the root to the
            tip, along their last axis, and vectors with one more axis, of length 3, for x, y, and z. For a
            batch of operating points, all quantities that depend on it have the shape of the batch first:
            (..., N), and (..., N, 3) for vectors. The positions, widths, and chords along the span are
            (N,), the same for all points. A batch of more axes than `run()` takes itself runs again here:
            as one vector in `VortexLatticeMethod` and `LiftingLine`, and once for each point in
            `NonlinearLiftingLine`.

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
            - 'F_g_per_span' : the whole force per span, in geometry axes [N/m], (..., N, 3)
            - 'shear' : the internal shear force, normal to the surface [N]. It is positive if the
              loads outboard pull towards the upper side of the airfoil.
            - 'bending_moment' : the internal bending moment, about an axis parallel to the x-axis
              [Nm]. It is positive if it bends the tip towards the upper side of the airfoil.
            - 'torque' : the internal torque [Nm], about a line through this point that runs along the
              span, perpendicular to the x-axis. Positive turns the nose of the outboard part up.
            - 'internal_F_g', 'internal_M_g' : the whole internal force [N] and moment about this
              point [Nm], in geometry axes, (..., N, 3). They are the sum of all loads
              outboard. A swept spar's torque and bending moment are this moment's components along the
              spar and normal to it in the wing's plane, not 'torque' and 'bending_moment' (at 30 degrees
              of sweep, 'bending_moment' is 14% below the spar's, and 'torque' is -7.39 N m where the
              spar's is -0.12): see the example.

            And at the root, where the reference axis meets the first cross-section, of the shape of the
            batch, (...): 'root_shear', 'root_bending_moment', 'root_torque', and the vectors 'root_F_g'
            and 'root_M_g', (..., 3), defined in the same way.

            These are the aerodynamic loads only. Subtract the wing's weight times the load factor to
            get the net loads on the structure.

        Examples
        --------
        >>> vlm = asb.VortexLatticeMethod(
        >>>     airplane=airplane,
        >>>     op_point=asb.OperatingPoint(velocity=20, alpha_deg=5),
        >>> )
        >>> loads = vlm.get_spanwise_loads(wing=airplane.wings[0], axis_x_over_c=0.35)
        >>> plt.plot(loads["y"], loads["CL"])
        >>> loads["root_bending_moment"]

        The loads about a spar along the reference axis, swept or not, as `WingStructure.sections()` takes them (of
        the right half, the default; on the left half, the torque and the bending moment are the negatives of these):

        >>> xyz = np.stack([loads["x"], loads["y"], loads["z"]], axis=-1)  # Along the spar
        >>> line = np.gradient(xyz, axis=0)
        >>> line = line / np.linalg.norm(line, axis=-1, keepdims=True)  # Its direction, outboard
        >>> normal = np.array([1.0, 0.0, 0.0]) - line[:, :1] * line
        >>> normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)  # Normal to it, in the wing's plane
        >>> torque = np.sum(loads["internal_M_g"] * line, axis=-1)  # About the spar, nose up [N m]
        >>> bending_moment = np.sum(loads["internal_M_g"] * normal, axis=-1)  # About the normal, tip up [N m]
        >>> cos_sweep = np.linalg.norm(line[:, 1:], axis=-1)
        >>> along_spar = loads["distance_from_root"][0] / cos_sweep[0] + np.cumulative_trapezoid(
        >>>     1 / cos_sweep, loads["distance_from_root"], initial=0)  # The length along it [m]
        """
        # A batch that `run()` itself doesn't take, as `_runs_on_batches()` splits it: of operating points, reference
        # points and deflections. A batch of one runs at its single point; others run here, on copies: as vectors (one for
        # each setting of the deflections), or one point at a time.
        batch = _Batch(self)
        batch_axes = getattr(type(self).run, "_batch_axes", lambda _: 1)(self)  # As in `_StabilityDerivatives`
        if not batch.is_as_given(batch_axes):
            shape, n = batch.shape, batch.n

            def get_loads(analysis) -> dict:
                analysis.run()
                return analysis.get_spanwise_loads(
                    wing, side, axis_x_over_c, include_stall_margin
                )

            if n == 1:
                _run_again_if_changed(self, "forces_geometry", "_strip_centers")  # Then its copy at the point has its results
                of_points = [
                    (
                        0,
                        batch.run_at_its_point(
                            lambda a: a.get_spanwise_loads(wing, side, axis_x_over_c, include_stall_margin)
                        ),
                    )
                ]
            elif batch_axes == 0:
                of_points = [(i, get_loads(batch.part(i))) for i in range(n)]
            else:
                groups = batch.groups() if batch.deflections else [np.arange(n)]
                of_points = [(g, get_loads(batch.part(g, g[0]))) for g in groups]
            geometry = ("x", "y", "z", "distance_from_root", "width", "chord")
            # Where each point went: an index, for a single point, or indices, for a vector
            order = np.argsort(np.concatenate([np.reshape(i, -1) for i, _ in of_points]))

            def of_batch(key: str):
                values = [loads[key] if np.ndim(i) else np.expand_dims(loads[key], 0) for i, loads in of_points]
                value = np.concatenate(values, axis=0)[order]
                return np.reshape(value, shape + np.shape(value)[1:])

            return _Loads(
                {
                    key: value if key in geometry else of_batch(key)
                    for key, value in of_points[0][1].items()
                }
            )

        _run_again_if_changed(self, "forces_geometry", "_strip_centers")

        ### Find the strips
        wings = self.airplane.wings
        if isinstance(wing, (Wing, str)):  # Also a wing as given, or another copy of it, such as from `airplane.wings`
            wing = _index_of_wing(wings, wing, index=True)
        wing = range(len(wings))[wing]  # Allows negative indices, and checks the range
        if side not in ("right", "left"):
            raise ValueError(f'`side` must be "right" or "left", but it is {side!r}.')
        if not wings[wing].symmetric:
            side = "right"
        elif np.get_value(wings[wing]._side()) < 0:  # Its strips of the "right" side are those of the half given
            side = {"right": "left", "left": "right"}[side]
        strips = range(*self._strips[wing, side])
        n = len(strips)

        strip = self._describe_strips(strips, axis_x_over_c)
        middle, width, chord = strip.middle, strip.width, strip.chord
        # The edges of the faces toward the root and the tip. The root is the first cross-section, but the last one of a
        # symmetric wing whose last one is nearer the plane of symmetry (`Wing._root_is_last()`), whose loads are summed
        # the other way, and then put in order from the root.
        is_turned_over = wing in getattr(self, "_turned_over", ())
        from_last = bool(np.get_value(wings[wing]._root_is_last()) == 1)
        is_inner_left = (side == "right") ^ is_turned_over ^ from_last
        inner, outer = (
            (strip.left, strip.right) if is_inner_left else (strip.right, strip.left)
        )

        ### Sum the loads of the panels in each strip
        def sum_over_strips(vectors):
            if not _is_vectorized(self.op_point):
                vectors = _components(vectors)
            elif not isinstance(vectors, list):  # Of shape (K, N, 3), as in `LiftingLine`
                vectors = [np.transpose(vectors[..., i]) for i in range(3)]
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
        centers = self._strip_centers[wing, side]  # From the edge toward the first cross-section
        outer_part = np.reshape(centers if from_last else 1 - centers, (-1, 1))
        outboard = np.tril(np.ones((n, n)), -1) if from_last else np.triu(np.ones((n, n)), 1)

        def sum_outboard(x):
            return outboard @ x + np.multiply(outer_part, x)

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

        at_root_strip = slice(n - 1, n) if from_last else slice(0, 1)
        root = [x[at_root_strip, :] for x in inner]
        root_force = [np.sum(f, axis=0) for f in forces]
        root_moment = [np.sum(m, axis=0) for m in moments_about_origin]

        # From the root to the tip: of shape (N,), or (K, N) for a batch of K points. Vectors have one more axis, xyz.
        rows = np.arange(n)[::-1] if from_last else slice(None)

        def along_span(x):
            return np.reshape(x, -1)[rows]

        if _is_vectorized(self.op_point):

            def at_strips(x):
                return np.transpose(x[rows])

            def at_root(x):
                return np.reshape(x, -1)
        else:

            def at_strips(x):
                return along_span(x)

            def at_root(x):
                return np.reshape(x, -1)[0]

        root_force = [np.reshape(f, (1, -1)) for f in root_force]
        root_moment = [
            np.reshape(m, (1, -1)) - dm
            for m, dm in zip(root_moment, _cross(root, root_force))
        ]

        sign = 1 if is_inner_left else -1  # Of the direction from the root to the tip

        def get_components(force, moment, normal, span_direction):
            """Get the shear, bending moment and torque."""
            return _dot(force, normal), sign * moment[0], _dot(moment, span_direction)

        shear, bending_moment, torque = get_components(
            internal_force, internal_moment, strip.normal, strip.span_direction
        )
        root_shear, root_bending_moment, root_torque = get_components(
            root_force,
            root_moment,
            [x[at_root_strip, :] for x in strip.normal],
            [x[at_root_strip, :] for x in strip.span_direction],
        )

        loads = {
            "x": along_span(middle[0]),
            "y": along_span(middle[1]),
            "z": along_span(middle[2]),
            "distance_from_root": along_span(np.sum(width) - sum_outboard(width)),
            "width": along_span(width),
            "chord": along_span(chord),
            "Re": at_strips(strip.Re),
            "CL": at_strips(lift_per_span / force_unit),
            "CD": at_strips(drag_per_span / force_unit),
            "CM": at_strips(torque_per_span / np.multiply(force_unit, chord)),
            "lift_per_span": at_strips(lift_per_span),
            "drag_per_span": at_strips(drag_per_span),
            "torque_per_span": at_strips(torque_per_span),
            "F_g_per_span": as_vectors([at_strips(per_span(f)) for f in forces]),
            "shear": at_strips(shear),
            "bending_moment": at_strips(bending_moment),
            "torque": at_strips(torque),
            "internal_F_g": as_vectors([at_strips(f) for f in internal_force]),
            "internal_M_g": as_vectors([at_strips(m) for m in internal_moment]),
            "root_shear": at_root(root_shear),
            "root_bending_moment": at_root(root_bending_moment),
            "root_torque": at_root(root_torque),
            "root_F_g": as_vectors([at_root(f) for f in root_force]),
            "root_M_g": as_vectors([at_root(m) for m in root_moment]),
        }

        if include_stall_margin:
            CL_max, stall_alpha = self._compute_CL_max(strips)
            margin = CL_max - lift_per_span / force_unit
            alphas = getattr(self, "alphas_deg", None)
            if alphas is not None:
                # In the lifting lines, the lift falls again beyond the stall. In a vortex lattice, it grows on. The
                # margin is then that of the section's own lift, from the look-up that gives CL_max and stall_alpha:
                # zero at the stall, with a slope of zero, so that its sign flips there with a continuous slope.
                alpha = np.transpose(
                    np.reshape(alphas[..., strips.start : strips.stop], (-1, n))
                )
                look_up, _ = self._get_section_aerodynamics(
                    strips,
                    Re=np.multiply(strip.Re, np.ones((1, len(self.op_point)))).T,
                    mach=np.multiply(strip.mach, np.ones((1, len(self.op_point)))).T,
                )
                margin = CL_max - look_up(alpha.T)[0].T
                margin = np.where(alpha > stall_alpha, -margin, margin)
            loads["CL_max"] = at_strips(CL_max)
            halves = getattr(self, "_halves", range(len(wings)))
            loads["stall_margin"] = at_strips(
                self._average_over_half_a_chord(  # Also over the other half of the wing (`_find_halves()`)
                    margin,
                    strip,
                    symmetric=wings[wing].symmetric or halves.count(halves[wing]) > 1,
                )
            )

        return _Loads(loads)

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

        arms = _arms(np.concatenate(middle, axis=1), self.xyz_ref)
        velocities = _add_velocity_field(
            _compute_freestream_velocities(self.op_point, arms),
            self.added_velocity,
            np.concatenate(middle, axis=1),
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

        inputs = self._get_section_inputs()
        airfoil_stack = _AirfoilStack(
            airfoils[strips.start : strips.stop],
            self.section_model,
            inputs and {key: value[strips.start : strips.stop] for key, value in inputs.items()},
        ).take(
            np.tile(np.arange(n), n_cases)
        )
        stacked_control_surfaces = _stack_control_surfaces_of_points(control_surfaces[strips.start : strips.stop], n_cases)
        for (
            surf
        ) in stacked_control_surfaces:  # Along the chord, a deflection is smaller
            surf.deflection_deg = surf.deflection_deg * cos_sweeps

        def look_up(alphas):
            aero = airfoil_stack.get_aero_from_neuralfoil(
                alpha_deg=np.reshape(alphas, -1),
                Re=np.maximum(np.reshape(Re, -1), 1),  # NeuralFoil takes the logarithm
                mach=np.reshape(mach, -1) * cos_sweeps,
                control_surfaces=stacked_control_surfaces,
                model_size=self.model_size,
                n_crit=self.n_crit,
                xtr_upper=self.xtr_upper,
                xtr_lower=self.xtr_lower,
            )
            return (
                np.reshape(aero["CL"] * cos_sweeps, (n_cases, n)),
                np.reshape(aero["CD"], (n_cases, n)),
            )

        def look_up_with_derivatives(alphas, order=2):  # For numbers: the lift and its derivatives by the angle, in one run
            results = airfoil_stack._get_lift_with_derivatives(
                np.reshape(alphas, -1),
                Re=np.maximum(np.reshape(Re, -1), 1),
                mach=np.reshape(mach, -1) * cos_sweeps,
                model_size=self.model_size,
                n_crit=self.n_crit,
                xtr_upper=self.xtr_upper,
                xtr_lower=self.xtr_lower,
                control_surfaces=stacked_control_surfaces,
                order=order,
            )
            if results is None:  # Some airfoils have their own aerodynamics
                return None
            return tuple(np.reshape(r * cos_sweeps, (n_cases, n)) for r in results)

        setattr(look_up, "with_derivatives", look_up_with_derivatives)  # noqa: B010 (a function has no such attribute)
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
            strip_airfoils = _get_airfoils_of_strips(
                self.airplane.wings[i],
                self.spanwise_resolution,
                self.spanwise_spacing_function,
            )
            for side in ["right", "left"] if wing.symmetric else ["right"]:
                for (a, b), airfoil in zip(sections, strip_airfoils, strict=True):
                    airfoils.append(airfoil)
                    control_surfaces.append([])
                    for surf in a.control_surfaces:
                        if side == "left" and not surf.symmetric:
                            surf = surf.copy()
                            surf.deflection_deg = -surf.deflection_deg
                        control_surfaces[-1].append(surf)

        # The strips feel the same sweep as in the lifting-line solvers
        strip = self._describe_strips(range(len(airfoils)))
        chord_vectors = np.concatenate(strip.chord_vector, axis=1)
        vortex_bound_leg = np.concatenate(
            [b - a for a, b in zip(strip.left, strip.right)], axis=1
        )
        normals = np.cross(chord_vectors, vortex_bound_leg)
        positions, lifting_lines = self._get_positions_along_lifting_lines(
            chord_vectors=chord_vectors,
            vortex_centers=np.concatenate(strip.middle, axis=1),
            vortex_bound_leg=vortex_bound_leg,
        )
        _, cos_sweeps = _compute_forward_directions(
            normal_directions=normals
            / np.reshape(np.linalg.norm(normals, axis=1), (-1, 1)),
            chord_vectors=chord_vectors,
            vortex_bound_leg=vortex_bound_leg,
            positions=positions,
            wing_indices=lifting_lines,
        )

        return airfoils, control_surfaces, cos_sweeps

    def _compute_CL_max(
        self, strips: range, method: _ClMaxMethod = "neuralfoil"
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the maximum lift coefficient of the airfoil at each strip [-], and the angle of attack along the chord
        where NeuralFoil has it [degrees]: two n x K arrays. Both are smooth, as in `_find_maximum_of_lift()`.

        See `Cl_max_airfoil()` for the methods. "datcom" ignores control surfaces.
        """
        strip = self._describe_strips(strips)
        Re = np.multiply(strip.Re, np.ones((1, len(self.op_point)))).T
        mach = np.multiply(strip.mach, np.ones((1, len(self.op_point)))).T
        n_points = Re.shape[0]
        alphas = _ALPHAS_FOR_CL_MAX

        def get_CL_max_from_neuralfoil(Re, mach):
            sections = self._describe_sections()
            if np.library_of([Re, mach, sections]) is None and self.section_model is None and not any(
                _has_own_aerodynamics(af) for af in sections[0][strips.start : strips.stop]
            ):  # For numbers, from the lift with its derivatives along the angle
                look_ups = {}

                def get_lift(angles, order):  # Angles [k, n_points, n], in one run
                    k = angles.shape[0]
                    if k not in look_ups:
                        look_ups[k] = self._get_section_aerodynamics(
                            strips, Re=np.concatenate([Re] * k), mach=np.concatenate([mach] * k)
                        )
                    return tuple(
                        np.reshape(r, angles.shape)
                        for r in look_ups[k][0].with_derivatives(np.reshape(angles, (-1, Re.shape[1])), order)
                    )

                stall_alpha, CL_max, _ = _find_maximum_from_derivatives(
                    _by_elements(get_lift, Re.shape), int(np.prod(Re.shape))
                )
                stall_alpha, CL_max = np.reshape(stall_alpha, Re.shape), np.reshape(CL_max, Re.shape)
                cos_sweeps = look_ups[len(alphas)][1]
                return CL_max, stall_alpha, cos_sweeps[:n_points, :]
            look_up_samples, cos_sweeps = self._get_section_aerodynamics(
                strips,
                Re=np.concatenate([Re] * len(alphas)),
                mach=np.concatenate([mach] * len(alphas)),
            )
            CLs, _ = look_up_samples(
                np.kron(np.reshape(alphas, (-1, 1)), np.ones(Re.shape))
            )
            look_ups = {}

            def get_CLs(angles):  # For a list of arrays of angles, in one pass
                m = len(angles)
                if m not in look_ups:
                    look_ups[m], _ = self._get_section_aerodynamics(
                        strips, Re=np.concatenate([Re] * m), mach=np.concatenate([mach] * m)
                    )
                CLs, _ = look_ups[m](np.concatenate(angles))
                return [CLs[i * n_points : (i + 1) * n_points, :] for i in range(m)]

            stall_alpha, CL_max = _find_maximum_of_lift(
                get_CLs,
                [CLs[i * n_points : (i + 1) * n_points, :] for i in range(len(alphas))],
            )
            return CL_max, stall_alpha, cos_sweeps[:n_points, :]

        # The sections stay the same here, and describing them takes long: once for all the runs
        sections = self._describe_sections()
        self._describe_sections = lambda: sections
        try:
            CL_max, stall_alpha, cos_sweeps = get_CL_max_from_neuralfoil(Re, mach)
        finally:
            del self._describe_sections
        if method == "neuralfoil":
            return CL_max.T, stall_alpha.T

        Re_reference = _reference_Re(Re)
        CL_max_at_Re_reference, _, _ = get_CL_max_from_neuralfoil(Re_reference, 0 * mach)
        airfoils, _, _ = self._describe_sections()
        Cl_max_from_charts = np.concatenate(
            [
                np.reshape(
                    _Cl_max_from_charts(
                        airfoils[strip_index], np.reshape(Re_reference[:, i], -1)
                    ),
                    (-1, 1),
                )
                for i, strip_index in enumerate(strips)
            ],
            axis=1,
        )
        CL_max = np.multiply(
            np.multiply(Cl_max_from_charts, cos_sweeps),
            _cap_gain(CL_max / CL_max_at_Re_reference),
        )
        return CL_max.T, stall_alpha.T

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

        if not np.is_symbolic([CLs, section_CLs]):
            CLs_now, section_CLs_now, Re_now = _get_numbers((CLs, section_CLs, Re))
            worst = np.argmax(np.abs(CLs_now - section_CLs_now))
            CL, section_CL = CLs_now.flat[worst], section_CLs_now.flat[worst]
            if np.abs(CL - section_CL) > 0.2:
                warnings.warn(
                    f"A wing section has a lift coefficient of {CL:.2f}, but its airfoil has {section_CL:.2f} at the "
                    f"same angle of attack and Reynolds number ({Re_now.flat[worst]:.2g}).\nEither this part of the wing is "
                    "stalled, or its Reynolds number is so low that the airfoil lifts less than in inviscid flow.\nThis "
                    "analysis can't model that, so the lift is off, and the profile drag is an estimate. Use "
                    "`asb.LiftingLine` instead.\nTo see where the wing stalls, use `get_spanwise_loads(wing, "
                    "include_stall_margin=True)`.",
                    stacklevel=_user_stacklevel(),
                )

        drag = np.multiply(CDs.T, force_unit) / self._panels_per_strip
        spread = np.kron(np.eye(n_strips), np.ones((self._panels_per_strip, 1)))
        panel_forces = [
            spread @ np.multiply(drag, direction) for direction in strip.drag_direction
        ]
        return panel_forces, _cross(_arms(self.vortex_centers, self.xyz_ref), panel_forces)
