import functools
import math
import operator
from typing import TYPE_CHECKING, Callable, Literal, NamedTuple

import aerosandbox.numpy as np
import numpy as onp
from aerosandbox.numpy._dispatch import _precision, put_item
from aerosandbox.numpy._unsolved import Operation
from aerosandbox.numpy.typing import Vector, Vectorizable

if TYPE_CHECKING:
    import casadi as cas


# Within this distance of an end of the core, `_smooth_step()` is that end's value
_EDGE = 1 / 750


def _smooth_step(q: Vectorizable) -> Vectorizable:
    """
    Return the smooth step S(q) = 1 / (1 + exp(1 / q - 1 / (1 - q))): 0 up to q = 0, 1 from q = 1 on, and in between, a
    rise whose value and derivatives all meet those of the two sides, so that it has no kink (it is infinitely
    differentiable, though not analytic). S(q) + S(1 - q) = 1, so its mean between 0 and 1 is 1/2, as for a straight
    ramp.
    """
    # Within 1/750 of an end, S is that end's value exactly, in double precision: exp(-750) is 0. Taking that for it keeps
    # 1 / q^2 in the derivatives finite, which overflowed where q was tiny but not 0, and gave NaN.
    inside = (q > _EDGE) & (q < 1 - _EDGE)
    q_inside = np.where(inside, q, 0.5)  # So that the derivatives of the other sides are finite, too
    # In a form whose exponentials can underflow, but not overflow
    lower = np.exp(-1 / q_inside)
    return np.where(
        inside, lower / (lower + np.exp(-1 / (1 - q_inside))), np.where(q > 0.5, 1, 0)
    )


def _log_smooth_step(q: Vectorizable) -> Vectorizable:
    """
    Return the logarithm of `_smooth_step()`, -inf where that is 0: -1 / q - log(exp(-1 / q) + exp(-1 / (1 - q))). The
    sum in the logarithm is at least 2 / e^2, so its derivatives stay finite where the step is tiny, and its square
    underflows.
    """
    inside = (q > _EDGE) & (q < 1 - _EDGE)
    q_inside = np.where(inside, q, 0.5)
    lower, upper = -1 / q_inside, -1 / (1 - q_inside)
    return np.where(
        inside, lower - np.log(np.exp(lower) + np.exp(upper)), np.where(q > 0.5, 0, -np.inf)
    )


def _get_solid_core_factor(
    distance_squared: Vectorizable,
    radius: Vectorizable | tuple[Vectorizable, ...],
) -> Vectorizable:
    """
    Compute by what factor a core reduces the velocity that a vortex induces, at some distance from the vortex.

    With q = distance^2 / radius^2, the factor is the smooth step S(q) = 1 / (1 + exp(1 / q - 1 / (1 - q))) within the
    core (0 < q < 1, see `_smooth_step()`), 0 on its axis, and exactly 1 outside of it, so that nothing changes there: outside of the core,
    all is as with a core that rotates like a solid body (a Rankine vortex), whose factor is min(q, 1). That one has a
    kink at the edge of the core, where the slope of the velocity jumps, which misleads an optimizer as a vortex of
    another wing passes a control point. S has no kink: at both ends, all of its derivatives vanish, so the factor is
    smooth everywhere (infinitely differentiable, though not analytic). As S(q) + S(1 - q) = 1, its mean over the core
    is 1/2, as Rankine's is, so that a control point feels about as much of a vortex that runs across its strip. An
    infinite radius gives 0.

    Several radii give a core whose edge is at the least of them: 1 minus the factor is the product of those of each
    radius. This is smooth where two of them cross, as their minimum is not.

    For NumPy arrays, the factor is computed only where a point can be in all cores, which is rare, and is exactly 1
    elsewhere, as the formula gives it there. Where no point can be, it is `_NO_CORE`, the number 1 (see
    `_times_solid_core_factor()`). In an optimization, it is one block with exact derivatives, see `_SolidCore`.
    """
    radii = radius if isinstance(radius, tuple) else (radius,)
    scales = [_get_scale(r) for r in radii]
    if not np.is_number([distance_squared, *scales]):
        if np.library_of([distance_squared, *scales]) == "unsolved":
            return _get_factor_of_unknowns(distance_squared, scales)
        return _get_groups_formula(_of_radii(len(scales)), distance_squared, *scales)
    # Where the least radius has q >= 1 - 1/750, its S(q) is exactly 1 (see `_smooth_step()`), so the product is 0. As
    # fl(d^2 * c) does not fall as c grows, that q is the largest one. NaN goes to the formula.
    largest = scales[0]
    for c in scales[1:]:
        largest = onp.maximum(largest, c)
    q = onp.multiply(distance_squared, largest)
    is_beyond = q >= 1 - _EDGE
    if onp.all(is_beyond):  # Also False if some q is NaN
        return _NO_CORE
    # In the formula's precision: its last step is a `where` with the integers of `_smooth_step()`
    factor = onp.ones(onp.shape(q), onp.result_type(distance_squared, *scales, onp.int64))
    # The indices of the points inside, found once (a mask for a single number). (`flatnonzero()` is several times faster
    # than `nonzero()` on a matrix.)
    inside = onp.unravel_index(onp.flatnonzero(~is_beyond), factor.shape) if factor.ndim else ~is_beyond
    d2 = onp.broadcast_to(distance_squared, factor.shape)[inside]
    q = onp.stack(  # [radius, point], with one smooth step for all
        [onp.multiply(d2, c if onp.ndim(c) == 0 else onp.broadcast_to(c, factor.shape)[inside]) for c in scales]
    )
    product = 1
    for step in _smooth_step(q):
        product = product * (1 - step)
    factor[inside] = 1 - product
    return factor


_NO_CORE = 1.0


def _get_scale(radius: Vectorizable) -> Vectorizable:
    """
    Return 1 / radius^2, which is 0 for an infinite radius. With derivatives, the radius is swapped for 1 there first,
    as the derivatives of the square, 2 * radius, would be infinite, and times those of 1 / x, 0, give NaN.
    """
    if np.is_number(radius):
        return 1 / radius**2
    is_finite = radius < np.inf
    return np.where(is_finite, 1 / np.where(is_finite, radius, 1) ** 2, 0)


# The form of an argument q of a smooth step of a factor of `_get_jets()`: q = x_a * x_b + x_c, of the inputs x, for
# (a, b, c); b None for x_a alone, c None for nothing added.
_Form = tuple[int, int | None, int | None]


def _of_radii(n_radii: int) -> tuple[tuple[_Form, ...], ...]:
    """The groups of `_get_jets()` for `_get_solid_core_factor()`: q_i = distance_squared * c_i, of the scales c_i."""
    return (tuple((0, i + 1, None) for i in range(n_radii)),)


def _get_groups_formula(groups: tuple[tuple[_Form, ...], ...], *inputs: Vectorizable) -> Vectorizable:
    """The factor of `_get_jets()` as a formula. For `_of_radii()`, that of `_get_solid_core_factor()`, from the scales 1 / radius^2."""
    result = None
    for group in groups:
        product = 1
        for a, b, c in group:
            q = inputs[a] if b is None else np.multiply(inputs[a], inputs[b])
            product = product * (1 - _smooth_step(q if c is None else np.add(q, inputs[c])))
        result = 1 - product if result is None else result * (1 - product)
    return result


# The geometries of `_get_geometry()`: how many of the inputs are coordinates, and how many inputs they give
_Geometry = Literal["trailing", "sheet", "bound"]
_SIZES: dict[str, tuple[int, int]] = {"trailing": (9, 1), "sheet": (12, 2), "bound": (9, 1)}


def _get_geometry(geometry: _Geometry, x: list) -> list:
    """
    The inputs of the forms that the coordinates x give, of arrays that broadcast (of NumPy, or of `aerosandbox.numpy`):
    - "trailing": x = (point, vertex, unit direction of the leg), each as (x, y, z): the squared distance of the point from
      the line of the leg, |(point - vertex) x direction|^2, as `_calculate_induced_velocity_horseshoe()` has it;
    - "sheet": the same, then the start of the sheet core (x, y, z): also how far the point is behind the start along the
      wake, (point - start) . direction;
    - "bound": x = (point, left vertex, right vertex): the squared distance of the point from the bound leg.
    """
    if geometry == "bound":
        a = [x[i] - x[3 + i] for i in range(3)]
        leg = [a[i] - (x[i] - x[6 + i]) for i in range(3)]
        a_dot_leg = a[0] * leg[0] + a[1] * leg[1] + a[2] * leg[2]
        leg_squared = leg[0] ** 2 + leg[1] ** 2 + leg[2] ** 2
        library = np if np.library_of([*a, *leg]) is not None else onp
        t = library.clip(a_dot_leg / library.where(leg_squared > 0, leg_squared, 1), 0, 1)
        return [library.maximum(a[0] ** 2 + a[1] ** 2 + a[2] ** 2 - 2 * t * a_dot_leg + t**2 * leg_squared, 0)]
    # (point - vertex) x u as point x u - vertex x u, and the distance behind the start likewise, so that of a point [m, 1]
    # and a vertex [1, n], only their difference takes the work of a matrix [m, n]
    u = x[6:9]

    def cross(p: list) -> list:
        return [p[1] * u[2] - p[2] * u[1], p[2] * u[0] - p[0] * u[2], p[0] * u[1] - p[1] * u[0]]

    c = [a - b for a, b in zip(cross(x[0:3]), cross(x[3:6]))]
    distance_squared = c[0] * c[0] + c[1] * c[1] + c[2] * c[2]
    if geometry == "trailing":
        return [distance_squared]
    along, start_along = (x[i] * u[0] + x[i + 1] * u[1] + x[i + 2] * u[2] for i in (0, 9))
    return [distance_squared, along - start_along]


def _with_geometry(geometry: _Geometry | None, inputs: list) -> list:
    """The inputs of the forms: those that the coordinates give (see `_get_geometry()`), then the others."""
    if geometry is None:
        return list(inputs)
    return [*_get_geometry(geometry, list(inputs[: _SIZES[geometry][0]])), *inputs[_SIZES[geometry][0] :]]


def _jet_product(x: list, y: list) -> list:
    """The product of two jets [value, d1, ...], each part [..., input, ...], by Leibniz's rule."""
    v, w = x[0], y[0]
    result = [v * w]
    if len(x) > 1:
        result.append(x[1] * w[..., None] + v[..., None] * y[1])
    if len(x) > 2:
        outer = x[1][..., :, None] * y[1][..., None, :]
        result.append(x[2] * w[..., None, None] + v[..., None, None] * y[2] + outer + onp.swapaxes(outer, -1, -2))
    if len(x) > 3:
        result.append(
            x[3] * w[..., None, None, None] + v[..., None, None, None] * y[3] + _three(x[2], y[1]) + _three(y[2], x[1])
        )
    return result


def _three(a: onp.ndarray, b: onp.ndarray) -> onp.ndarray:
    """a_ij b_k + a_ik b_j + a_jk b_i, over the last axes of a [..., i, j] and b [..., i]."""
    return (
        a[..., :, :, None] * b[..., None, None, :]
        + a[..., :, None, :] * b[..., None, :, None]
        + a[..., None, :, :] * b[..., :, None, None]
    )


def _jet_of(x: list, f: list) -> list:
    """The jet of f(x), from the value and the derivatives f [f, f', f'', f'''] of f at x, by the chain rule."""
    result = [f[0]]
    if len(x) > 1:
        result.append(f[1][..., None] * x[1])
    if len(x) > 2:
        result.append(f[1][..., None, None] * x[2] + f[2][..., None, None] * x[1][..., :, None] * x[1][..., None, :])
    if len(x) > 3:
        cube = x[1][..., :, None, None] * x[1][..., None, :, None] * x[1][..., None, None, :]
        result.append(f[1][..., None, None, None] * x[3] + f[2][..., None, None, None] * _three(x[2], x[1]) + f[3][..., None, None, None] * cube)
    return result


def _jet_where(mask: onp.ndarray, x: list, value: onp.ndarray | float) -> list:
    """The jet x where `mask`, else the constant `value`."""
    return [onp.where(mask, x[0], value), *(p * mask.reshape(mask.shape + (1,) * (p.ndim - mask.ndim)) for p in x[1:])]


def _jet_sum(x: list) -> list:
    """The sum of a jet's components, along the axis after the rows."""
    return [p.sum(axis=1) for p in x]


def _jet_minus(x: list, y: list) -> list:
    return [p - q for p, q in zip(x, y)]


def _get_geometry_jets(geometry: _Geometry, x: list[onp.ndarray], seeds: onp.ndarray, order: int) -> list[list]:
    """
    The jets [value [row], d1 [row, active input], ...] up to `order` of the inputs of `_get_geometry()`, from the
    coordinates x [row] at some rows, along the active inputs, of which `seeds` [input, active input] says which each is.
    """
    n_rows, n_active = len(x[0]), seeds.shape[1]
    zeros = [onp.zeros((n_rows, 3, *[n_active] * k)) for k in range(2, order + 1)]

    def vector(start: int, minus: int | None = None) -> list:
        """The jet of the coordinates (x, y, z) from `start` on, minus those from `minus` on: [row, component, ...]."""
        value = onp.stack([x[start + i] for i in range(3)], axis=1)
        d1 = seeds[start : start + 3]
        if minus is not None:
            value, d1 = value - onp.stack([x[minus + i] for i in range(3)], axis=1), d1 - seeds[minus : minus + 3]
        return [value, onp.broadcast_to(d1, (n_rows, 3, n_active)), *zeros]

    if geometry == "bound":
        a = vector(0, 3)
        leg = _jet_minus(a, vector(0, 6))
        a_dot_leg, leg_squared = _jet_sum(_jet_product(a, leg)), _jet_sum(_jet_product(leg, leg))
        length = _jet_where(leg_squared[0] > 0, leg_squared, 1.0)
        inverse = 1 / length[0]
        t = _jet_product(a_dot_leg, _jet_of(length, [inverse, -inverse**2, 2 * inverse**3, -6 * inverse**4]))
        t = _jet_where((t[0] > 0) & (t[0] < 1), t, onp.clip(t[0], 0, 1))
        along = _jet_product(t, a_dot_leg)
        distance_squared = _jet_minus(
            _jet_sum(_jet_product(a, a)), _jet_minus([2 * p for p in along], _jet_product(_jet_product(t, t), leg_squared))
        )
        return [_jet_where(distance_squared[0] > 0, distance_squared, 0.0)]
    w, u = vector(0, 3), vector(6)
    first, second = [1, 2, 0], [2, 0, 1]
    cross = _jet_minus(
        _jet_product([p[:, first] for p in w], [p[:, second] for p in u]),
        _jet_product([p[:, second] for p in w], [p[:, first] for p in u]),
    )
    jets = [_jet_sum(_jet_product(cross, cross))]
    if geometry == "sheet":
        jets.append(_jet_sum(_jet_product(vector(0, 9), u)))
    return jets


def _get_trailing_slopes(geometry: _Geometry, x: list[onp.ndarray], seeds: onp.ndarray) -> tuple:
    """
    The first and second derivatives [row, input of the forms, active input, ...] of the inputs of `_get_geometry()` of a
    "trailing" or "sheet" core, as `_get_geometry_jets()` gives them, in closed forms, with fewer steps: with w = point -
    vertex and c = w x u, |c|^2 has the slopes 2 u x c by w and 2 c x w by the direction u, and the second derivatives
    2 (|u|^2 I - u u^T), 2 (|w|^2 I - w w^T), and 2 (u^ w^ - c^) by w and u (with a^ b = a x b); the distance behind the
    start, e . u with e = point - start, has the slopes u and e, and the second derivatives I by e and u.
    """
    def of(start: int) -> onp.ndarray:
        return onp.stack([x[start + i] for i in range(3)], axis=1)

    w, u, eye = of(0) - of(3), of(6), onp.eye(3)
    c = onp.cross(w, u)
    Z = seeds[0:3] - seeds[3:6]  # w along the active inputs
    if not seeds[6:9].any():  # A direction of numbers (as usual)
        D1 = [(2 * onp.cross(u, c)) @ Z]
        D2 = [Z.T @ (2 * (onp.einsum("ri,ri->r", u, u)[:, None, None] * eye - u[:, :, None] * u[:, None, :])) @ Z]
    else:
        Z = onp.vstack([Z, seeds[6:9]])  # (w, u)
        H = onp.empty((len(w), 6, 6))
        H[:, :3, :3] = 2 * (onp.einsum("ri,ri->r", u, u)[:, None, None] * eye - u[:, :, None] * u[:, None, :])
        H[:, 3:, 3:] = 2 * (onp.einsum("ri,ri->r", w, w)[:, None, None] * eye - w[:, :, None] * w[:, None, :])
        # 2 (u^ w^ - c^) = 2 (2 w u^T - u w^T - (u . w) I)
        H[:, :3, 3:] = 2 * (
            2 * w[:, :, None] * u[:, None, :] - u[:, :, None] * w[:, None, :]
            - onp.einsum("ri,ri->r", u, w)[:, None, None] * eye
        )  # fmt: skip
        H[:, 3:, :3] = onp.swapaxes(H[:, :3, 3:], 1, 2)
        D1 = [(2 * onp.concatenate([onp.cross(u, c), onp.cross(c, w)], axis=1)) @ Z]
        D2 = [Z.T @ H @ Z]
    if geometry == "sheet":
        Z = onp.vstack([seeds[0:3] - seeds[9:12], seeds[6:9]])  # (e, u)
        D1.append(onp.concatenate([u, of(0) - of(9)], axis=1) @ Z)
        D2.append(onp.broadcast_to(Z.T @ onp.block([[0 * eye, eye], [eye, 0 * eye]]) @ Z, D2[0].shape))
    return onp.stack(D1, axis=1), onp.stack(D2, axis=1)


def _get_jets_of(
    inputs: list[onp.ndarray],
    shape: tuple[int, ...],
    groups: tuple[tuple[_Form, ...], ...],
    geometry: _Geometry | None,
    active: tuple,
    order: int,
) -> tuple:
    """
    `_get_jets()` of inputs whose first ones are coordinates of a `geometry` (see `_get_geometry()`), else of the inputs
    themselves: its derivatives are along the `active` ones of these, by the chain rule through `_get_geometry_jets()`, at
    the rows only.
    """
    if geometry is None:
        return _get_jets(inputs, shape, groups, active, order)
    n_coordinates, n_given = _SIZES[geometry]
    # The inputs of the forms that depend on the active ones
    is_active = onp.asarray(active, int)[None, :] == onp.arange(len(inputs))[:, None]  # [input, active input]
    seeds = onp.vstack([onp.zeros((n_given, len(active))), is_active[n_coordinates:]])  # Of the inputs of the forms
    given = tuple(range(n_given)) if is_active[:n_coordinates].any() else ()
    forms_active = (*given, *(n_given + i - n_coordinates for i in active if i >= n_coordinates))
    Y, derivatives, rows = _get_jets(_with_geometry(geometry, inputs), shape, groups, forms_active, order)
    if order == 0:
        return Y, derivatives, rows
    if len(rows) == 0:
        return Y, [onp.zeros((0, *[len(active)] * k, 1)) for k in range(1, order + 1)], rows
    index = onp.unravel_index(rows, shape)
    x = [
        onp.broadcast_to(c[tuple(j if size > 1 else 0 for j, size in zip(index, c.shape))], rows.shape)
        for c in inputs[:n_coordinates]
    ]
    # The jets of the inputs of the forms along the active inputs: [row, active input of the forms, active input, ...]
    J: list = [None] * order
    if given and order <= 2 and geometry != "bound":  # (In fewer steps)
        J = list(_get_trailing_slopes(geometry, x, is_active[:n_coordinates].astype(float)))
    elif given:
        jets = _get_geometry_jets(geometry, x, is_active[:n_coordinates].astype(float), order)
        J = [onp.stack([jet[k] for jet in jets], axis=1) for k in range(1, order + 1)]
    rest = seeds[[i for i in forms_active if i >= n_given]]
    J[0] = onp.concatenate([*([J[0]] if given else []), onp.broadcast_to(rest, (len(rows), *rest.shape))], axis=1)
    for k in range(1, order):
        tail = onp.zeros((len(rows), len(rest), *[len(active)] * (k + 1)))
        J[k] = onp.concatenate([*([J[k]] if given else []), tail], axis=1)
    D = [d[..., 0] for d in derivatives]  # By the inputs of the forms
    results = [onp.einsum("ry,rya->ra", D[0], J[0])]
    if order > 1:
        results.append(
            onp.swapaxes(J[0], 1, 2) @ D[1] @ J[0] + onp.einsum("ry,ryab->rab", D[0], J[1])
        )
    if order > 2:
        T = onp.einsum("ryz,ryab,rzc->rabc", D[1], J[1], J[0])
        results.append(
            onp.einsum("ryzw,rya,rzb,rwc->rabc", D[2], J[0], J[0], J[0], optimize=True)
            + T + onp.swapaxes(T, 2, 3) + onp.transpose(T, (0, 3, 1, 2))
            + onp.einsum("ry,ryabc->rabc", D[0], J[2])
        )
    return Y, [d[..., None] for d in results], rows


def _takes_coordinates(points: tuple, vertices: tuple, others: list) -> bool:
    """
    Whether the cores of unknowns take the coordinates of the points and the vertices (see `_get_geometry()`): where the
    vertices have fewer entries than the pairs of points and vertices, as the lattice's vectors. Vertices of a matrix, as
    those of the lifting lines, which shift along the wake for each point, would take more entries than the distances.
    """
    if np.library_of([*points, *vertices, others]) != "unsolved":
        return False
    pairs = math.prod(onp.broadcast_shapes(*map(np.shape, (*points, *vertices))))
    return all(np.size(v) < pairs for v in vertices)


def _get_factor_of_unknowns(distance_squared: Vectorizable, scales: list[Vectorizable]) -> Vectorizable:
    """The factor of `_get_solid_core_factor()` for unknowns, see `_get_cores_of_unknowns()`."""
    return _get_cores_of_unknowns(_of_radii(len(scales)), [distance_squared, *scales])


def _get_cores_of_unknowns(
    groups: tuple[tuple[_Form, ...], ...], inputs: list[Vectorizable], geometry: _Geometry | None = None
) -> Vectorizable:
    """
    The factor of `_get_jets()` for unknowns: one step for all entries. For a matrix, as of the points and the vortices of a
    vortex method, each input keeps the entries of its own shape (see `_block.apply_on_grid()`), so that a radius for each
    point takes one number, not one for each vortex. Else each entry has inputs of its own. With a `geometry`, the first
    inputs are coordinates, from which the step takes the distances itself (see `_get_geometry()`): so a point and a
    vertex take their own numbers, and no matrix of distances is differentiated in the graph.
    """
    inputs = [np.adopt(x) for x in inputs]  # (Matrices of CasADi, too)
    shape = onp.broadcast_shapes(*map(np.shape, inputs))
    if len(shape) == 2:
        return _get_operation(groups, True, geometry)(
            *[np.reshape(x, (1,) * (2 - np.ndim(x)) + tuple(np.shape(x))) for x in inputs]
        )

    def entries(x: Vectorizable) -> Vectorizable:
        """One input for each entry, in NumPy's order. A single number stays one."""
        if np.ndim(x) == 0:
            return x
        return np.ravel(x if np.shape(x) == shape else np.broadcast_to(x, shape))

    factor = _get_operation(groups, False, geometry)(*map(entries, inputs))
    return np.reshape(factor, shape)


def _get_jets(
    inputs: list[onp.ndarray], shape: tuple[int, ...], groups: tuple[tuple[_Form, ...], ...], active: tuple, order: int
) -> tuple:
    """
    Return factors [point, 1] at the points of `shape`, in NumPy's order, for inputs that broadcast to it (each with as many
    dimensions): the product over the `groups` of 1 - prod(1 - S(q)), over the forms of the group (see `_Form`), with the
    smooth step S of `_smooth_step()`. Also their derivatives along the `active` inputs up to `order` (each [row, active
    input, ..., active input, 1]), and the points (rows) that these are for. At all others, they are 0.
    `_get_solid_core_factor()` is a single group, with the inputs distance_squared and the scales 1 / radius^2 of the radii
    (`_of_radii()`).

    The values are those of the formula, to the last bit. A q whose S(q) is exactly 1 makes its group's factor exactly 1,
    and one whose S(q) is exactly 0 leaves it to the others (see `_smooth_step()`). So only points where no group's factor
    is 0, and some group has a q inside a core and none beyond it, have derivatives: the few next to a vortex.
    """

    def on(points: onp.ndarray) -> Callable[[int], onp.ndarray]:
        """The inputs at some points (their numbers in NumPy's order), each taken once: input i is `on(points)(i)`."""
        index, taken = onp.unravel_index(points, shape), {}

        def get(i: int) -> onp.ndarray:
            if i not in taken:
                x = inputs[i]
                x = x[tuple(j if size > 1 else 0 for j, size in zip(index, x.shape))]
                taken[i] = x if onp.ndim(x) else onp.full(points.shape, x)  # (A number of one entry, as of a constant)
            return taken[i]

        return get

    def form(a: int, b: int | None, c: int | None, get: Callable[[int], onp.ndarray] | None = None) -> onp.ndarray:
        """q of a form at the points of `get = on(points)`, or at all."""
        x = inputs.__getitem__ if get is None else get
        q = x(a) if b is None else x(a) * x(b)
        q = q if c is None else q + x(c)
        if get is not None:
            return q
        return (q if onp.shape(q) == shape else onp.broadcast_to(q, shape)).reshape(-1)

    # Where a group's first form is beyond its core, as at most points, the group's factor is 1: its other forms are taken
    # only at the other points. Where all groups are 1, the factor is.
    candidates = []
    for group in groups:
        points = onp.flatnonzero(~(form(*group[0]) >= 1 - _EDGE))  # (NaN, too)
        for f in group[1:] if len(points) else ():
            points = points[~(form(*f, get=on(points)) >= 1 - _EDGE)]
        candidates.append(points)
    no_slopes = [onp.zeros((0, *[len(active)] * k, 1)) for k in range(1, order + 1)]
    points = functools.reduce(onp.union1d, candidates)
    if len(points) == 0:  # (As most often: each point is beyond some core.)
        return onp.broadcast_to(1.0, (math.prod(shape), 1)), no_slopes, onp.arange(0)  # Ones that take no memory
    get = on(points)
    qs = [[form(*f, get=get) for f in group] for group in groups]  # [group][form] -> [point]
    is_beyond = [functools.reduce(operator.or_, [q >= 1 - _EDGE for q in group]) for group in qs]
    is_within = [functools.reduce(operator.or_, [(q > _EDGE) & (q < 1 - _EDGE) for q in group]) for group in qs]
    is_nonzero = functools.reduce(operator.and_, [b | w for b, w in zip(is_beyond, is_within)])
    rows = onp.flatnonzero(is_nonzero & functools.reduce(operator.or_, [w & ~b for b, w in zip(is_beyond, is_within)]))
    Y = onp.ones(math.prod(shape))
    Y[points] = onp.where(is_nonzero, 1.0, 0.0)
    qs = [[q[rows] for q in group] for group in qs]
    local, taken = rows, {}

    def get_at_rows(i: int) -> onp.ndarray:
        if i not in taken:
            taken[i] = get(i)[local]
        return taken[i]

    rows = points[rows]
    q = onp.stack([q for group_qs in qs for q in group_qs])  # [form, row]
    factors = 1 - _smooth_step(q)  # Each 1 - S(q), for all forms at once
    value, k = None, 0
    for group in groups:
        product = 1
        for _ in group:
            product = product * factors[k]
            k += 1
        value = 1 - product if value is None else value * (1 - product)
    Y[rows] = value
    if order == 0 or len(rows) == 0:
        return Y[:, None], no_slopes, rows

    is_active = onp.asarray(active, int)[None, :] == onp.arange(len(inputs))[:, None]  # [input, active input]
    ### The derivatives of 1 - S(q) by q, where q is inside the core, for all forms at once: with S = 1 / (1 + exp(-u)),
    # u = 1 / (1 - q) - 1 / q, those of S by u are S(1 - S), S(1 - S)(1 - 2S) and S(1 - S)(1 - 6S(1 - S)).
    inside = (q > _EDGE) & (q < 1 - _EDGE)
    q = onp.where(inside, q, 0.5)
    lower, upper = onp.exp(-1 / q), onp.exp(-1 / (1 - q))
    S, one_minus_S = lower / (lower + upper), upper / (lower + upper)
    s1 = S * one_minus_S
    s2, s3 = s1 * (one_minus_S - S), s1 * (1 - 6 * s1)
    p, r = 1 / q, 1 / (1 - q)
    u1, u2 = r**2 + p**2, 2 * (r**3 - p**3)
    t1s = onp.where(inside, -s1 * u1, 0.0)
    t2s = onp.where(inside, -(s2 * u1**2 + s1 * u2), 0.0)
    t3s = onp.where(inside, -(s3 * u1**3 + 3 * s2 * u1 * u2 + s1 * (6 * (r**4 + p**4))), 0.0) if order == 3 else t2s
    if order < 3:
        slopes = _get_slopes(groups, len(inputs), active, factors, t1s, t2s, get_at_rows)
        return Y[:, None], [D[..., None] for D in slopes], rows
    group_jets, k = [], 0
    for group in groups:
        jets = []
        for a, b, c in group:
            factor, t1, t2, t3 = factors[k], t1s[k, :, None], t2s[k, :, None, None], t3s[k, :, None, None, None]
            k += 1

            ### q = x_a x_b + x_c along the active inputs, then 1 - S(q). Its second derivative is 1, by x_a and x_b.
            dq = onp.zeros((len(rows), len(active)))
            ddq = onp.zeros((len(active), len(active)))
            if b is None:
                dq = dq + is_active[a]
            else:
                dq = dq + is_active[a] * get_at_rows(b)[:, None] + is_active[b] * get_at_rows(a)[:, None]
                ddq = onp.outer(is_active[a], is_active[b]).astype(float)
                ddq = ddq + ddq.T
            if c is not None:
                dq = dq + is_active[c]
            d1 = t1 * dq
            d2 = t2 * _outer(dq, dq) + t1[:, :, None] * ddq
            d3 = None
            if order == 3:
                d3 = t3 * _outer(_outer(dq, dq), dq) + t2[..., None] * _three_products(ddq, dq)
            jets.append((factor, d1, d2, d3))
        product, *derivatives = functools.reduce(_times, jets)
        group_jets.append((1 - product, *(None if D is None else -D for D in derivatives)))
    _, *derivatives = functools.reduce(_times, group_jets)
    return Y[:, None], [D[..., None] for D in derivatives[:order] if D is not None], rows  # (d3 is None below order 3)


class _Structure(NamedTuple):
    """What `_get_slopes()` needs of some groups of forms and active inputs, which stays the same for their blocks."""

    group_of: onp.ndarray  # The group of each form [form]
    member: onp.ndarray  # [group, form]: whether a form is in a group
    others: onp.ndarray  # [form, form]: the other forms of its group
    cross: onp.ndarray  # [form, form]: two forms of different groups
    third: onp.ndarray  # [form, form, form]: for two forms of a group, its other forms
    other_groups: onp.ndarray  # [group, group]
    third_groups: onp.ndarray  # [group, group, group]: the groups but these two
    a: onp.ndarray  # The inputs of each form, the number of inputs for none (a row of ones)
    b: onp.ndarray
    e_a: onp.ndarray  # [form, active input]: whether x_a is that input (and x_b, x_c)
    e_b: onp.ndarray
    e_c: onp.ndarray
    ddq: onp.ndarray  # [form, active input, active input]: the second derivatives of each q
    used: tuple[int, ...]  # The inputs that a form multiplies


@functools.lru_cache(maxsize=64)
def _get_structure(groups: tuple[tuple[_Form, ...], ...], n_inputs: int, active: tuple) -> _Structure:
    forms = [f for group in groups for f in group]
    group_of = onp.repeat(onp.arange(len(groups)), [len(group) for group in groups])
    same_group, eye = group_of[:, None] == group_of[None, :], onp.eye(len(forms), dtype=bool)
    third = same_group[:, :, None] & same_group[:, None, :] & ~eye[:, :, None] & ~eye[:, None, :] & ~eye[None, :, :]
    eye_groups = onp.eye(len(groups), dtype=bool)
    # One row for each input, and a last one of zeros, for a form without one
    is_active = onp.vstack([onp.asarray(active, int)[None, :] == onp.arange(n_inputs)[:, None], onp.zeros((1, len(active)))])
    is_active = is_active.astype(float)
    a = onp.array([f[0] for f in forms])
    b, c = (onp.array([n_inputs if f[i] is None else f[i] for f in forms]) for i in (1, 2))
    e_a, e_b, e_c = is_active[a], is_active[b], is_active[c]
    ddq = e_a[:, :, None] * e_b[:, None, :]
    return _Structure(
        group_of=group_of,
        member=group_of[None, :] == onp.arange(len(groups))[:, None],
        others=same_group & ~eye,
        cross=~same_group,
        third=third,
        other_groups=~eye_groups,
        third_groups=~eye_groups[:, None, :] & ~eye_groups[None, :, :],
        a=a,
        b=b,
        e_a=e_a,
        e_b=e_b,
        e_c=e_c,
        ddq=ddq + onp.swapaxes(ddq, 1, 2),
        used=tuple(sorted({int(i) for i in (*a, *b) if i < n_inputs})),
    )


def _get_slopes(
    groups: tuple[tuple[_Form, ...], ...],
    n_inputs: int,
    active: tuple,
    h: onp.ndarray,
    t1: onp.ndarray,
    t2: onp.ndarray,
    get: Callable[[int], onp.ndarray],
) -> tuple[onp.ndarray, onp.ndarray]:
    """
    The first and second derivatives [row, active input, ...] of the factors of `_get_jets()` at its rows, from those of
    each h = 1 - S(q) by its q (t1, t2), all [form, row], for all forms at once: by the chain rule through the factor
    Y = prod_g (1 - prod_{f in g} h_f), whose derivatives by the h are products of the other h and groups (it is linear in
    each h), then through the q of each form, x_a * x_b + x_c of the inputs `get(i)` at the rows.
    """
    s = _get_structure(groups, n_inputs, active)

    def product(mask: onp.ndarray, x: onp.ndarray) -> onp.ndarray:
        """The products of x [..., row] over its entries where `mask` [..., entry] is True, along its last axis."""
        return onp.where(mask[..., None], x, 1.0).prod(axis=-2)

    G = 1 - product(s.member, h)  # [group, row]
    without = product(s.others, h)  # [form, row]: of the others of its group
    C = product(s.other_groups, G)[s.group_of]  # [form, row]: of the other groups
    Yh = -C * without
    C2 = product(s.third_groups, G)[s.group_of][:, s.group_of]  # [form, form, row]
    Yhh = onp.where(s.others[:, :, None], -C[:, None] * product(s.third, h), 0.0)  # Of two forms of one group
    Yhh = Yhh + onp.where(s.cross[:, :, None], C2 * (without[:, None] * without[None, :]), 0.0)  # Of two groups
    Yq = Yh * t1
    Yqq = Yhh * (t1[:, None] * t1[None, :])
    Yqq[onp.arange(len(h)), onp.arange(len(h))] += Yh * t2

    ### The q = x_a x_b + x_c along the active inputs: their first derivatives [row, form, active input], and the second
    X = onp.ones((n_inputs + 1, h.shape[1]))
    for i in s.used:
        X[i] = get(i)
    dQ = s.e_a[None] * X[s.b].T[:, :, None] + s.e_b[None] * X[s.a].T[:, :, None] + s.e_c[None]
    D1 = onp.einsum("fr,rfa->ra", Yq, dQ)
    # (In two steps, each a product over one axis)
    D2 = onp.swapaxes(onp.einsum("fgr,rfa->rga", Yqq, dQ), 1, 2) @ dQ + onp.einsum("fr,fab->rab", Yq, s.ddq)
    return D1, D2


def _outer(a: onp.ndarray, b: onp.ndarray) -> onp.ndarray:
    """The outer product of a [row, ...] and b [row, i] for each row: [row, ..., i]."""
    return a[..., None] * b.reshape(len(b), *[1] * (a.ndim - 1), b.shape[-1])


def _three_products(a: onp.ndarray, b: onp.ndarray) -> onp.ndarray:
    """a_ij b_k + a_ik b_j + a_jk b_i for each row of b [row, i] (and of a [row, i, j], or one a [i, j] for all)."""
    a = onp.broadcast_to(a, (len(b), *a.shape[-2:]))
    return (
        a[:, :, :, None] * b[:, None, None, :]
        + a[:, :, None, :] * b[:, None, :, None]
        + a[:, None] * b[:, :, None, None]
    )


def _times(x: tuple, y: tuple) -> tuple:
    """The product of two jets (value, d1, d2, d3) [row, input, ...], d3 None if unknown, by Leibniz's rule."""
    v, x1, x2, x3 = x
    w, y1, y2, y3 = y
    d2 = x2 * w[:, None, None] + _outer(x1, y1) + _outer(y1, x1) + v[:, None, None] * y2
    d3 = None
    if x3 is not None:
        d3 = x3 * w[:, None, None, None] + v[:, None, None, None] * y3
        d3 = d3 + _three_products(x2, y1) + _three_products(y2, x1)
    return v * w, x1 * w[:, None] + v[:, None] * y1, d2, d3


class _Curvatures(NamedTuple):
    """The second derivatives D2 [row, active input, active input, 1] of `_SolidCore.run()`, at its rows."""

    D2: onp.ndarray

    def hessian(self, g: onp.ndarray) -> onp.ndarray:
        """The Hessian [row, active input, active input] of the sum of g [row, 1] times the factors."""
        return self.D2[..., 0] * g[:, 0, None, None]


class _SolidCore(NamedTuple):
    """
    The factors of `_get_jets()` for some groups of forms, as a model for `aerosandbox.optimization._block`: each point is
    one entry, with its inputs, and the factor as its output. On a grid, the inputs keep their own shapes
    (`run_on_grid()`). `_get_solid_core_factor()` is a single group (`_of_radii()`), the sheet core another one
    (`_times_sheet_core_factor()`). With a `geometry`, the first inputs are coordinates, which give the first inputs of
    the forms (see `_get_geometry()`).

    As a formula, its derivatives in an optimization cost more than the rest of a vortex method: several smooth steps
    for every pair of a point and a vortex, though almost all of them are outside of all cores. Here, those are exactly
    1, with no derivatives to compute, and the few inside get theirs, up to the third order, from closed forms (see
    `_get_jets()`).
    """

    groups: tuple[tuple[_Form, ...], ...]
    geometry: _Geometry | None = None
    name = "solid_core_factor"
    n_outputs = 1
    max_points = None  # (A point has a few numbers only.)
    sparse = True  # Derivatives at the rows of `_get_jets()` only

    @property
    def n_inputs(self) -> int:
        n_coordinates, n_given = _SIZES[self.geometry] if self.geometry else (0, 0)
        return 1 + max(i for group in self.groups for form in group for i in form if i is not None) + n_coordinates - n_given

    def run(self, X: bytes, n: int, active: tuple) -> tuple:
        inputs = list(onp.frombuffer(X).reshape(-1, n))
        Y, (D1, D2), rows = _get_jets_of(inputs, (n,), self.groups, self.geometry, active, order=2)
        return (Y, D1, rows), _Curvatures(D2)

    def run_on_grid(self, inputs: list[onp.ndarray], grid: tuple[int, ...], active: tuple) -> tuple:
        """`run()`, for inputs [m, n] that broadcast to the grid, and rows that are the numbers of its points."""
        Y, (D1, D2), rows = _get_jets_of(inputs, grid, self.groups, self.geometry, active, order=2)
        return (Y, D1, rows), _Curvatures(D2)

    def tensors(self, X: bytes, n: int, active: tuple) -> tuple:
        """
        The factors [point, 1], their derivatives [row, active input, ..., active input, 1] of order 1 to 3, and the
        rows.
        """
        inputs = list(onp.frombuffer(X).reshape(-1, n))
        Y, derivatives, rows = _get_jets_of(inputs, (n,), self.groups, self.geometry, active, order=3)
        return Y, *derivatives, rows

    def formula(self, *inputs: Vectorizable) -> Vectorizable:
        """The factors as a formula of `aerosandbox.numpy`."""
        return _get_groups_formula(self.groups, *_with_geometry(self.geometry, list(inputs)))

    def formulas(self, columns: list["cas.MX"]) -> "cas.MX":
        import casadi as cas

        return cas.MX(self.formula(*map(np.adopt, columns)))


def _compute_factor(model: _SolidCore, *inputs: Vectorizable) -> onp.ndarray:
    """The factors for numbers, of inputs that broadcast to one shape (see `_get_cores_of_unknowns()`)."""
    shape = onp.broadcast_shapes(*map(onp.shape, inputs))
    grid = shape or (1,)
    arrays = [onp.asarray(x, float).reshape((1,) * (len(grid) - onp.ndim(x)) + onp.shape(x)) for x in inputs]
    factor = _get_jets_of(arrays, grid, model.groups, model.geometry, (), order=0)[0]
    return onp.array(factor.reshape(shape))  # (Its own memory, writable)


def _to_casadi(model: _SolidCore, on_grid: bool, *inputs: "cas.MX | cas.DM | onp.ndarray | float") -> "cas.MX":
    """
    The factors as one block, in an optimization: on a grid, of the inputs' own entries (see `_block.apply_on_grid()`).
    Other graphs of CasADi get the formula, so that users can still expand their own functions to SX, generate C code from
    them, and save them.
    """
    import casadi as cas

    from aerosandbox.optimization import _block

    if not _block.is_in_optimization(list(inputs)):
        # (A matrix of CasADi of one row or column becomes a vector, which would not broadcast on a grid)
        arrays = [np.reshape(np.adopt(x), x.shape) if on_grid and hasattr(x, "shape") else np.adopt(x) for x in inputs]
        return cas.MX(model.formula(*arrays))
    apply = _block.apply_on_grid if on_grid else _block.apply
    return apply(model, list(inputs))


@functools.cache
def _get_operation(groups: tuple[tuple[_Form, ...], ...], on_grid: bool, geometry: _Geometry | None = None) -> Operation:
    """The step of the factors of `_get_jets()` for these groups, on a grid or for each entry (see `_to_casadi()`)."""
    model = _SolidCore(groups, geometry)
    return Operation(
        "solid_core_factor",
        functools.partial(_compute_factor, model),
        functools.partial(_to_casadi, model, on_grid),
        model.formula,
    )


def _times_solid_core_factor(
    values: Vectorizable,
    distance_squared: Vectorizable,
    radius: Vectorizable | tuple[Vectorizable, ...],
) -> Vectorizable:
    """`values * _get_solid_core_factor(distance_squared, radius)`, without the multiplication where no point is in a core.
    The shape of `values` must be that of the result."""
    factor = _get_solid_core_factor(distance_squared, radius)
    if factor is not _NO_CORE:
        return values * factor
    # The values as they are, in the precision of the product with the formula's factor (as its last step has the
    # integers of `_smooth_step()`, float32 inputs give float64, as everywhere else)
    radii = radius if isinstance(radius, tuple) else (radius,)
    dtype = onp.result_type(values, distance_squared, *radii, onp.int64)
    return values if getattr(values, "dtype", None) == dtype else onp.asarray(values, dtype)


def _times_sheet_core_factor(
    values: Vectorizable,
    distance_squared: Vectorizable,
    radius: Vectorizable,
    weight: Vectorizable,
    field: tuple[Vectorizable, Vectorizable, Vectorizable],
    vertex: tuple[Vectorizable, Vectorizable, Vectorizable],
    start: tuple[Vectorizable, Vectorizable, Vectorizable],
    length: Vectorizable,
    direction: tuple[Vectorizable, Vectorizable, Vectorizable],
    reaches: onp.ndarray | None,
    reached: onp.ndarray | None,
    solid_core_radius: Vectorizable | tuple[Vectorizable, ...] | None = None,
) -> Vectorizable:
    """
    `values` times the factor of a sheet core (see `_SheetCore`), and that of a solid core of `solid_core_radius` if given
    (`_times_solid_core_factor()`; for unknowns, both in one step), for trailing legs from `vertex` along the unit
    `direction`, at the points `field`: 1 - (1 - S(distance_squared / radius^2)) (1 - S(1 - behind / length)) (1 - S(1 - weight)), with the
    smooth step S of `_smooth_step()` and `behind` the distance of the point behind `start` along the wake. It is 1
    outside of the core, ahead of `start`, and where the weight is 0; its value at a weight of 1 and from `length` behind
    `start` on is that of the core alone, as `_get_solid_core_factor()`. For numbers, it is computed only for the legs
    that `reaches`, at the points `reached` (see `_get_reaches()`), and there only where a point is within the core.
    """
    if reaches is not None and onp.ndim(values) == 2:  # Numbers and tensors with values, see `_get_reaches()`
        if solid_core_radius is not None:
            values = _times_solid_core_factor(values, distance_squared, solid_core_radius)
        return _times_sheet_core_factor_of_numbers(
            values if np.library_of(values) else onp.asarray(values), distance_squared, radius, weight, field, start, length, direction, reaches, reached
        )
    inputs = [values, distance_squared, radius, weight, *field, *vertex, *start, length, *direction]
    is_unsolved = np.library_of(inputs) == "unsolved"
    if is_unsolved and _takes_coordinates(field, vertex, inputs):
        # One step, which takes the squared distance and the distance behind the start itself, from the coordinates (see
        # `_get_geometry()`), so that of its inputs, only the weight is a matrix. The distance behind the start comes in
        # as behind * (-1 / length) + 1, and 1 - weight as weight * -1 + 1. The solid core's group comes first, as its
        # step came before.
        radii = () if solid_core_radius is None else solid_core_radius
        radii = radii if isinstance(radii, tuple) else (radii,)
        k = 2 + len(radii)
        solid = (tuple((0, 2 + i, None) for i in range(len(radii))),) if radii else ()
        groups = (*solid, ((0, k, None), (1, k + 1, k + 4), (k + 2, k + 3, k + 4)))
        sheet = [1 / np.multiply(radius, radius), -1 / length, weight, -1.0, 1.0]
        coordinates = [*field, *vertex, *direction, *start]
        return values * _get_cores_of_unknowns(groups, [*coordinates, *map(_get_scale, radii), *sheet], "sheet")
    if solid_core_radius is not None and not is_unsolved:
        values = _times_solid_core_factor(values, distance_squared, solid_core_radius)
    # How far behind the start the point is, from the distances of the points (rows) and of the starts (columns) along
    # the wake, of which only their difference takes the work of a matrix
    along, start_along = (functools.reduce(_add, [np.multiply(x, u_i) for x, u_i in zip(xyz, direction)]) for xyz in (field, start))
    if is_unsolved:  # Vertices of a matrix: one step of the squared distance, whose other inputs keep their own shapes
        radii = () if solid_core_radius is None else solid_core_radius
        radii = radii if isinstance(radii, tuple) else (radii,)
        k = 1 + len(radii)
        groups = (*(_of_radii(len(radii)) if radii else ()), ((0, k, None), (k + 1, k + 2, k + 3), (k + 4, k + 5, k + 6)))
        sheet = [1 / np.multiply(radius, radius), along, -1 / length, 1 + start_along / length, weight, -1.0, 1.0]
        return values * _get_cores_of_unknowns(groups, [distance_squared, *map(_get_scale, radii), *sheet])
    q = [
        np.multiply(distance_squared, 1 / np.multiply(radius, radius)),
        np.add(1 + start_along / length, -along * (1 / length)),
        1 - weight,
    ]
    return values * _get_groups_formula((((0, None, None), (1, None, None), (2, None, None)),), *q)


def _times_sheet_core_factor_of_numbers(
    values: onp.ndarray,
    distance_squared: onp.ndarray,
    radius: onp.ndarray,
    weight: onp.ndarray,
    field: tuple[onp.ndarray, onp.ndarray, onp.ndarray],
    start: tuple[onp.ndarray, onp.ndarray, onp.ndarray],
    length: onp.ndarray,
    direction: tuple[Vectorizable, Vectorizable, Vectorizable],
    reaches: onp.ndarray,
    reached: onp.ndarray | None,
) -> onp.ndarray:
    """
    `_times_sheet_core_factor()` for NumPy arrays [point, leg]: `values`, changed in place, at the legs that reach, and at
    the points that they reach. For tensors with values (of PyTorch or JAX, not traced), the same pairs are found from
    their values, and only their entries change, in a copy, with their derivatives: at all others, the factor is exactly
    1, with derivatives of 0.
    """
    is_numbers = np.is_number([values, distance_squared, radius, weight, *field, *start, length, *direction])
    value = (lambda x: x) if is_numbers else np.get_value
    columns = onp.flatnonzero(reaches)
    rows = onp.arange(len(values)) if reached is None else onp.flatnonzero(reached)
    if len(columns) == 0 or len(rows) == 0:  # (As most often)
        return values
    r = onp.asarray(value(radius))
    r = r[:, columns] if r.ndim == 2 and r.shape[1] > 1 else r
    d2 = onp.asarray(value(distance_squared))
    i, j = onp.nonzero(d2[onp.ix_(rows, columns)] < (1 - _EDGE) * r * r)  # Elsewhere, it is 1
    i = rows[i]

    def at(x):
        """The entries of `x`, which broadcasts to [point, leg], at the points (i) and legs (j of `columns`) in a core."""
        if not is_numbers:  # Of a tensor, with its derivatives (or of its values)
            if np.ndim(x) < 2:
                return np.broadcast_to(x, np.shape(values))[i, columns[j]] if np.ndim(x) else x
            return x[i if len(x) > 1 else 0, columns[j] if np.shape(x)[1] > 1 else 0]
        x = onp.asarray(x)
        if x.ndim < 2:
            return onp.broadcast_to(x, values.shape)[i, columns[j]] if x.ndim else x
        return x[i if len(x) > 1 else 0, columns[j] if x.shape[1] > 1 else 0]

    u = [value(u_i) for u_i in direction]
    along, start_along = (
        functools.reduce(operator.add, [onp.multiply(value(x), u_i) for x, u_i in zip(xyz, u)]) for xyz in (field, start)
    )
    keep = (at(value(weight)) > 0) & (at(along) - at(start_along) > 0)  # Elsewhere, too
    if not onp.any(keep):
        return values
    i, j = i[keep], j[keep]
    if is_numbers:
        values = values if values.flags.writeable else values.copy()  # (Not so of pandas)
        q = [at(distance_squared) / at(radius) ** 2, 1 - (at(along) - at(start_along)) / at(length), 1 - at(weight)]
        steps = _smooth_step(onp.stack(onp.broadcast_arrays(*q)))
        values[i, columns[j]] *= 1 - (1 - steps[0]) * (1 - steps[1]) * (1 - steps[2])
        return values
    behind = functools.reduce(operator.add, [(at(x) - at(s)) * u_i for x, s, u_i in zip(field, start, direction)])
    q = [at(distance_squared) / at(radius) ** 2, 1 - behind / at(length), 1 - at(weight)]
    product = functools.reduce(operator.mul, [1 - _smooth_step(x) for x in q])
    return put_item(values, at(values) * (1 - product), (i, columns[j]))


def _get_reaches(
    sheet_core: "_SheetCore",
    field: tuple[Vectorizable, ...],
    left: tuple[Vectorizable, ...],
    right: tuple[Vectorizable, ...],
    direction: Vectorizable,
    wings: onp.ndarray,
) -> "_SheetCore":
    """
    Return `sheet_core` with the legs (at the left vertices `left`, and at the right ones) whose cores can reach a point
    of another wing among all of the points `field` [point, 1] (of the wings `wings` [point]), as it is for these points.
    A leg can't where the box around a wing's points across the wake is further from it than its radius, where they all
    lie ahead of its start, or where its weight for them is 0. For numbers, this takes work of the order of the points and
    legs only, once for all of their blocks; else, it is `sheet_core` as it is.
    """
    s = sheet_core
    inputs = [*field, *left, *right, direction, s.weight, s.left_radius, s.right_radius, *s.left_start, *s.right_start]
    if np.is_symbolic(inputs):
        return s
    # For tensors, from their values: beyond the legs that reach, the factor is exactly 1, with derivatives of 0
    field, left, right = (tuple(map(np.get_value, xyz)) for xyz in (field, left, right))
    value = np.get_value
    s_values = s._replace(
        weight=value(s.weight), left_radius=value(s.left_radius), right_radius=value(s.right_radius),
        left_start=tuple(map(value, s.left_start)), right_start=tuple(map(value, s.right_start)),
    )  # fmt: skip
    u = onp.asarray(value(direction), float)
    u = u / onp.linalg.norm(u)
    n_points = max(onp.size(x) for x in field)
    points = onp.stack([onp.broadcast_to(onp.ravel(x), (n_points,)) for x in field], axis=1)
    along = points @ u
    # The boxes across the wake around the points of each run of points of one wing, and how far behind they reach
    wings = onp.ravel(wings)
    runs = onp.flatnonzero(onp.concatenate([[True], wings[1:] != wings[:-1]]))
    across = points - onp.outer(along, u)
    lowest, highest = onp.minimum.reduceat(across, runs)[:, None], onp.maximum.reduceat(across, runs)[:, None]
    furthest = onp.maximum.reduceat(along, runs)[:, None]
    weights = onp.asarray(s_values.weight)
    weights = weights[runs] if weights.ndim == 2 and len(weights) > 1 else weights  # [run, leg] (0 for a wing's own)

    def of_legs(xyz):
        """[leg, 3], from arrays of one row, or from the first row, where all rows are alike across the wake (as the
        vertices of lifting lines, which only shift along it)."""
        return onp.stack([onp.ravel(onp.asarray(x)[:1] if onp.ndim(x) == 2 else x) for x in xyz], axis=1)

    def reach(vertices, radius, start):
        legs = of_legs(vertices)
        legs_across = (legs - onp.outer(legs @ u, u))[None]
        outside = onp.maximum(lowest - legs_across, 0) + onp.maximum(legs_across - highest, 0)  # [run, leg, 3]
        limit = (1 - _EDGE) * onp.ravel(radius) ** 2  # (Beyond it, the factor is 1)
        return (onp.sum(outside**2, axis=2) < limit) & (of_legs(start) @ u < furthest) & (weights > 0)  # [run, leg]

    left_reaches = reach(left, s_values.left_radius, s_values.left_start)
    right_reaches = reach(right, s_values.right_radius, s_values.right_start)
    reached = onp.repeat(left_reaches.any(axis=1) | right_reaches.any(axis=1), onp.diff([*runs, len(wings)]))
    return s._replace(
        left_reaches=left_reaches.any(axis=0)[None, :],
        right_reaches=right_reaches.any(axis=0)[None, :],
        reached=reached[:, None],
    )


def _is_real(x: Vectorizable) -> bool:
    """Whether `x` is not complex: of NumPy, PyTorch or JAX, or a variable of an `Opti`, which is real."""
    if np.is_number(x):
        return not onp.iscomplexobj(x)
    dtype = getattr(x, "dtype", None)
    return not (getattr(dtype, "is_complex", False) or getattr(dtype, "kind", "") == "c")


def _is_zero(x: Vectorizable) -> bool:
    """Whether `x` is the integer 0, which `_dot_and_cross()` gives for a component that is 0 for all entries."""
    return isinstance(x, int) and x == 0


def _add(p: Vectorizable, q: Vectorizable, sign: int = 1) -> Vectorizable:
    """p + sign * q, without the work where one of them is the integer 0 (see `_is_zero()`)."""
    if _is_zero(q):
        return p
    if _is_zero(p):
        return q if sign > 0 else -q
    return p + q if sign > 0 else p - q


class _SheetCore(NamedTuple):
    """
    A solid core (`_get_solid_core_factor()`) of the trailing legs, for the vortex methods, where the wake of a wing
    reaches another surface downstream (see `_SpanwiseLoads._get_vortex_cores()`). It multiplies the factor of
    `solid_core_radius`, so that the core ends at the larger of the two. It counts by `weight` (0: not at all), times a
    smooth step along the wake, from 0 at `left_start` or `right_start` (x, y, z), where the wake of the leg's strip leaves
    the wing, to 1 at `left_length` or `right_length` behind it. For numbers, `_get_reaches()` finds the legs whose cores
    can reach the points (`left_reaches`, `right_reaches`, [1, leg]), and the points that they reach (`reached`, [point,
    1]).
    """

    left_radius: Vectorizable  # Of the legs at the left vertices
    right_radius: Vectorizable  # And at the right ones
    weight: Vectorizable
    left_start: tuple[Vectorizable, Vectorizable, Vectorizable]
    right_start: tuple[Vectorizable, Vectorizable, Vectorizable]
    left_length: Vectorizable
    right_length: Vectorizable
    left_reaches: onp.ndarray | None = None
    right_reaches: onp.ndarray | None = None
    reached: onp.ndarray | None = None


def _inverse_or_zero(x: Vectorizable) -> Vectorizable:
    """
    1 / x, and 0 where x is 0, for the legs of a vortex without a core: on the line of a leg, at its vertex, or on the
    bound leg itself, the velocity has no limit, and by symmetry it is 0 there, as it is with a core of any radius.
    """
    if np.is_number(x):
        x = onp.asarray(x)
        inverse = onp.divide(1, x, out=onp.zeros(x.shape, onp.result_type(x, 1.0)), where=x != 0)
        return inverse[()]
    is_zero = x == 0
    return np.where(is_zero, 0, 1 / np.where(is_zero, 1, x))


def _dot_and_cross(
    r: tuple[Vectorizable, Vectorizable, Vectorizable], u: tuple[Vectorizable, Vectorizable, Vectorizable], skip: bool
) -> tuple[Vectorizable, tuple[Vectorizable, Vectorizable, Vectorizable]]:
    """
    The dot product r.u and the cross product r x u of the vectors r and u, given by their components. With `skip`, for
    numbers, the components of u that are 0 and 1, as of an axis (the usual direction of the trailing legs), take no
    work: their terms are left out, or taken as they are, which gives the same. A component that is then 0 for all
    entries is the integer 0. (Graphs of CasADi leave these out by themselves.)
    """

    def times(i: int, j: int) -> Vectorizable:
        """r_i u_j."""
        if skip and u[j] == 0:
            return 0
        return r[i] if skip and u[j] == 1 else r[i] * u[j]

    cross = tuple(_add(times(i, j), times(j, i), -1) for i, j in ((1, 2), (2, 0), (0, 1)))
    return functools.reduce(_add, [times(i, i) for i in range(3)]), cross


def _sum_of_squares(components: tuple[Vectorizable, ...]) -> Vectorizable:
    """The sum of the squares of the components, without those that are the integer 0 (see `_dot_and_cross()`)."""
    return functools.reduce(_add, [c**2 for c in components if not _is_zero(c)], 0)


def calculate_induced_velocity_horseshoe(
    x_field: Vectorizable,
    y_field: Vectorizable,
    z_field: Vectorizable,
    x_left: Vectorizable,
    y_left: Vectorizable,
    z_left: Vectorizable,
    x_right: Vectorizable,
    y_right: Vectorizable,
    z_right: Vectorizable,
    gamma: Vectorizable = 1,
    trailing_vortex_direction: Vector | None = None,
    vortex_core_radius: float = 0,
    trailing_vortex_core_radius: Vectorizable | None = None,
    solid_core_radius: Vectorizable | tuple[Vectorizable, ...] | None = None,
    bound_solid_core_radius: Vectorizable | tuple[Vectorizable, ...] | None = None,
) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
    """
    Calculate the induced velocity due to a horseshoe vortex in a 3D potential-flow flowfield.

    The velocity is evaluated at the field point [x_field, y_field, z_field].

    In this flowfield, the following singularity elements are assumed:

    * A single horseshoe vortex consisting of a bound leg and two trailing legs

    This function is vectorized, with the following shape requirements:

    * The field-point coordinates (`x_field`, `y_field`, `z_field`) must all have the same shape
      as each other (e.g., all scalars, or all arrays of the same shape). Mixing scalars and
      arrays within this group raises a ValueError.

    * Likewise, the vortex-vertex coordinates (`x_left` ... `z_right`) must all have the same
      shape as each other.

    * The field-point group and the vortex-vertex group are then combined following standard
      NumPy broadcasting rules. For example, to compute the velocity induced by M horseshoe
      vortices at each of N field points, pass field coordinates with shape (N, 1) and vertex
      coordinates with shape (M,), yielding outputs of shape (N, M).

    Parameters
    ----------
    x_field : Vectorizable
        x-coordinate of the field point.
    y_field : Vectorizable
        y-coordinate of the field point.
    z_field : Vectorizable
        z-coordinate of the field point.
    x_left : Vectorizable
        x-coordinate of the left vertex of the bound vortex.
    y_left : Vectorizable
        y-coordinate of the left vertex of the bound vortex.
    z_left : Vectorizable
        z-coordinate of the left vertex of the bound vortex.
    x_right : Vectorizable
        x-coordinate of the right vertex of the bound vortex.
    y_right : Vectorizable
        y-coordinate of the right vertex of the bound vortex.
    z_right : Vectorizable
        z-coordinate of the right vertex of the bound vortex.
    gamma : Vectorizable
        The strength of the horseshoe vortex filament.
    trailing_vortex_direction : Vector | None
        The direction that the trailing legs of the horseshoe vortex extend. Given as a single
        3-element vector, shared by all horseshoe vortices. Usually, this is modeled as the
        direction of the freestream. Only its direction counts: it is scaled to unit length. A
        vector of zeros raises a ValueError (or gives NaN, if it is a tensor or unknown), and so
        does any other shape than that of one vector, (3,).
    vortex_core_radius : float
        To prevent a vortex singularity, here we use a Kaufmann vortex model. This parameter
        governs the radius of this vortex model. It should be significantly smaller (e.g., at
        least an order of magnitude smaller) than the smallest bound leg in the analysis in
        question.
    trailing_vortex_core_radius : Vectorizable | None
        The same, for the trailing legs only. Defaults to `vortex_core_radius`. To set it
        separately for each field point and vortex, pass an array with the shape of the outputs. The
        core is as wide all along a leg: within it, at a distance d from the line that the leg
        lies on, the velocity falls by the factor d^2 / (d^2 + radius^2), as in a Scully vortex.
        Experimental: may change in any 5.x release.
    solid_core_radius : Vectorizable | tuple[Vectorizable, ...] | None
        The radius of a second core of the trailing legs, which takes the place of one that rotates like a
        solid body (a Rankine vortex). Within this distance from the line that a leg lies on, the velocity
        that the leg induces falls smoothly to zero (see `_get_solid_core_factor()`). This
        core can be wide, because it changes nothing outside of it. To set it separately for each field
        point, pass an array that broadcasts to the shape of the outputs. A tuple of radii gives a core
        whose edge is at the least of them, smoothly. By default, there is no such core.
        Experimental: may change in any 5.x release.
    bound_solid_core_radius : Vectorizable | tuple[Vectorizable, ...] | None
        The same, for the bound leg: within this distance from the leg.
        Experimental: may change in any 5.x release.

    Returns
    -------
    u, v, w : tuple[Vectorizable, Vectorizable, Vectorizable]
        The x-, y-, and z-direction induced velocities.
    """
    return _calculate_induced_velocity_horseshoe(
        x_field, y_field, z_field, x_left, y_left, z_left, x_right, y_right, z_right, gamma, trailing_vortex_direction,
        vortex_core_radius, trailing_vortex_core_radius, solid_core_radius, bound_solid_core_radius,
    )  # fmt: skip


def _calculate_induced_velocity_horseshoe(
    x_field: Vectorizable,
    y_field: Vectorizable,
    z_field: Vectorizable,
    x_left: Vectorizable,
    y_left: Vectorizable,
    z_left: Vectorizable,
    x_right: Vectorizable,
    y_right: Vectorizable,
    z_right: Vectorizable,
    gamma: Vectorizable = 1,
    trailing_vortex_direction: Vector | None = None,
    vortex_core_radius: float = 0,
    trailing_vortex_core_radius: Vectorizable | None = None,
    solid_core_radius: Vectorizable | tuple[Vectorizable, ...] | None = None,
    bound_solid_core_radius: Vectorizable | tuple[Vectorizable, ...] | None = None,
    sheet_core: _SheetCore | None = None,
) -> tuple[Vectorizable, Vectorizable, Vectorizable]:
    """
    `calculate_induced_velocity_horseshoe()`, with a third core of the trailing legs for the vortex methods, `sheet_core`
    (see `_SheetCore`).
    """
    if trailing_vortex_direction is None:
        trailing_vortex_direction = np.array([1, 0, 0])
    if trailing_vortex_core_radius is None:
        trailing_vortex_core_radius = vortex_core_radius

    np.assert_equal_shape(
        {
            "x_field": x_field,
            "y_field": y_field,
            "z_field": z_field,
        }
    )
    np.assert_equal_shape(
        {
            "x_left": x_left,
            "y_left": y_left,
            "z_left": z_left,
            "x_right": x_right,
            "y_right": y_right,
            "z_right": z_right,
        }
    )

    a_x = np.add(x_field, -x_left)
    a_y = np.add(y_field, -y_left)
    a_z = np.add(z_field, -z_left)

    b_x = np.add(x_field, -x_right)
    b_y = np.add(y_field, -y_right)
    b_z = np.add(z_field, -z_right)

    if np.shape(trailing_vortex_direction) != (3,):
        raise ValueError(
            "`trailing_vortex_direction` must be one vector of 3 components, shared by all horseshoe vortices, but its "
            f"shape is {tuple(np.shape(trailing_vortex_direction))}."
        )
    u_x = trailing_vortex_direction[0]
    u_y = trailing_vortex_direction[1]
    u_z = trailing_vortex_direction[2]
    # Only its direction counts, as a unit vector (for which the trailing legs' formulas below hold). Numbers of unit
    # length, such as an axis, stay as they are.
    length_squared = u_x**2 + u_y**2 + u_z**2
    if not np.is_number(length_squared) or np.any(length_squared != 1):
        if np.is_number(length_squared) and np.any(length_squared == 0):
            raise ValueError("`trailing_vortex_direction` is zero, so it has no direction.")
        length = length_squared**0.5
        u_x, u_y, u_z = u_x / length, u_y / length, u_z / length

    # Handle the special case where the field point is on one of the legs (either bound or trailing)
    def smoothed_inv(x, radius=vortex_core_radius, x_squared=None):
        """Approximate 1/x with a function that sharply goes to 0 in the x -> 0 limit."""
        if not np.is_number(radius) or np.any(radius != 0):
            return x / ((x**2 if x_squared is None else x_squared) + radius**2)
        else:
            return _inverse_or_zero(x)

    ### Do some useful arithmetic

    a_cross_b_x = a_y * b_z - a_z * b_y
    a_cross_b_y = a_z * b_x - a_x * b_z
    a_cross_b_z = a_x * b_y - a_y * b_x
    a_dot_b = a_x * b_x + a_y * b_y + a_z * b_z

    u = (u_x, u_y, u_z)
    # For a direction of numbers, where leaving out the products by 0 and 1 keeps the precision of the arrays (as NumPy's
    # rules give it for NumPy's, and always for the others)
    is_known = np.is_number(list(u))
    skip = is_known and (not np.is_number([a_x, b_x]) or onp.result_type(a_x, b_x, *u) == onp.result_type(a_x, b_x))
    a_dot_u, (a_cross_u_x, a_cross_u_y, a_cross_u_z) = _dot_and_cross((a_x, a_y, a_z), u, skip)
    b_dot_u, (b_cross_u_x, b_cross_u_y, b_cross_u_z) = _dot_and_cross((b_x, b_y, b_z), u, skip)

    # The squared distances from the lines of the trailing legs, |a x u|^2, and |a|^2 = (a.u)^2 + |a x u|^2, for the unit u:
    # sums of squares, as of the components of a, which then take no more work. For a direction with derivatives, |a|^2 is
    # that of the components of a, which does not depend on u: at a vertex, where |a| = 0, the derivative of the square
    # root is infinite, and times those of (a.u)^2 + |a x u|^2 by u, 0 there, it gave NaN.
    squares_a = _sum_of_squares((a_cross_u_x, a_cross_u_y, a_cross_u_z))
    squares_b = _sum_of_squares((b_cross_u_x, b_cross_u_y, b_cross_u_z))
    if is_known:
        norm_a_squared, norm_b_squared = a_dot_u**2 + squares_a, b_dot_u**2 + squares_b
    else:
        norm_a_squared, norm_b_squared = a_x**2 + a_y**2 + a_z**2, b_x**2 + b_y**2 + b_z**2
    norm_a = norm_a_squared**0.5
    norm_b = norm_b_squared**0.5
    norm_a_inv = smoothed_inv(norm_a, x_squared=norm_a_squared)
    norm_b_inv = smoothed_inv(norm_b, x_squared=norm_b_squared)

    ### Calculate Vij

    # |a||b| + a.b is about 2 d^2 at a distance d from the middle of the bound leg: an area, so its core is the square.
    # Where a and b point opposite ways, as on the leg, |a||b| + a.b cancels; there, it is computed as the same function
    # |a x b|^2 / (|a||b| - a.b), whose terms don't.
    norm_a_norm_b = norm_a * norm_b
    # Complex inputs (as for a complex step) have no order: they take the sums as they are, as before, since the
    # cancellations concern real geometry. (a.u is complex also for a complex direction.)
    real = _is_real(a_dot_b) and _is_real(a_dot_u)
    if not real:
        bound = norm_a_norm_b + a_dot_b
    elif np.is_number(norm_a_norm_b):
        # For numbers, only where the sum has lost more than one bit (the switch point moves only rounding)
        bound = onp.asarray(norm_a_norm_b + a_dot_b)
        lost = 2 * bound < norm_a_norm_b
        if onp.any(lost):
            bound = bound.copy()
            bound[lost] = (
                onp.asarray(a_cross_b_x)[lost] ** 2
                + onp.asarray(a_cross_b_y)[lost] ** 2
                + onp.asarray(a_cross_b_z)[lost] ** 2
            ) / (onp.asarray(norm_a_norm_b)[lost] - onp.asarray(a_dot_b)[lost])
    else:
        # (|a||b| + |a.b| is |a||b| - a.b where that is taken, and finite elsewhere, as in `get_gap()` below)
        bound = np.where(
            a_dot_b < 0,
            (a_cross_b_x**2 + a_cross_b_y**2 + a_cross_b_z**2) / (norm_a_norm_b + np.abs(a_dot_b)),
            norm_a_norm_b + a_dot_b,
        )
    core = vortex_core_radius**2
    if np.is_number(core) and np.all(core == 0):
        bound_inv = _inverse_or_zero(bound)
    elif real and _precision(bound) > onp.finfo(float).eps:
        # smoothed_inv(bound, core), in two forms of the same function, so that in single precision, no step overflows
        # or underflows, nor do its first and second derivatives, the core being tiny: near the leg, in t = bound / core;
        # farther, where bound > vortex_core_radius (1e8 cores, if 1e-8 m), as 1 / (bound + core^2 / bound). Each gets
        # inputs that are safe for it.
        inside = bound < vortex_core_radius
        t = np.where(inside, bound, 0) / core
        outside = np.where(inside, 1, bound)
        bound_inv = np.where(
            inside, t / (1 + t**2) / core, 1 / (outside + core * (core / outside))
        )
    else:
        # In double precision (CasADi always), and for complex inputs, the one form of smoothed_inv() keeps its steps
        # within range. It is the same function as the two above.
        bound_inv = bound / (bound**2 + core**2)
    term1 = (norm_a_inv + norm_b_inv) * bound_inv

    def get_difference(norm, dot, squares, upstream=False):
        """
        |a| - a.u, or with `upstream`, |a| + a.u. Close to the leg's line, the first cancels downstream of the vertex
        (1e6 semispans behind a horseshoe, to 4 of its 16 digits, and in single precision to none), and the second
        upstream. There, it is the same function |a x u|^2 / (|a| + a.u), or |a x u|^2 / (|a| - a.u), whose terms don't
        cancel. (Elsewhere, its denominator is 1, so that the quotient is finite on both sides, with its derivatives, also
        at the vertex, where the numbers are 0.)
        """
        difference, other = (norm + dot, norm - dot) if upstream else (norm - dot, norm + dot)
        if not real:
            return difference
        cancels = dot < 0 if upstream else dot > 0
        if numbers:  # The quotient only where it is taken, in place
            difference = onp.asarray(difference)
            difference = difference if difference.flags.writeable else difference.copy()  # (Not so of pandas)
            onp.divide(squares, other, out=difference, where=cancels)
            return difference
        return np.where(cancels, squares / np.where(cancels, other, 1), difference)

    numbers = np.is_number([norm_a, norm_b, a_dot_u, b_dot_u, squares_a, squares_b])

    def get_trailing_term(norm, dot, squares, radius):
        """The factor of the velocity of a trailing leg, times its a x u (or b x u), with a core of `radius`."""
        if np.is_number(radius) and np.all(radius == 0):
            return _inverse_or_zero(get_difference(norm, dot, squares))
        # A trailing leg's 1 / (|a| - a.u) is (|a| + a.u) / d^2, with d^2 = |a x u|^2 the squared distance from its line.
        # Its core is on d^2: d^2 + radius^2, so that it is as wide all along the leg. (It was on |a| - a.u, which is
        # about d^2 / (2 x) at x behind the vertex, so that the core widened to sqrt(2 x radius): 7e-5 m one chord of
        # 0.25 m behind a wing, for 1e-8 m, wider than fine strips at a tip, whose loads then came out wrong.)
        return get_difference(norm, dot, squares, upstream=True) / (squares + radius**2)

    term2 = norm_a_inv * get_trailing_term(norm_a, a_dot_u, squares_a, trailing_vortex_core_radius)
    term3 = norm_b_inv * get_trailing_term(norm_b, b_dot_u, squares_b, trailing_vortex_core_radius)
    field, left, right = (x_field, y_field, z_field), (x_left, y_left, z_left), (x_right, y_right, z_right)
    # For unknowns, the cores are steps that take the distances themselves from the coordinates (see `_get_geometry()`),
    # where the vertices are vectors
    takes_coordinates = _takes_coordinates(field, (*left, *right), [u, solid_core_radius, bound_solid_core_radius])
    if bound_solid_core_radius is not None and takes_coordinates:
        radii = bound_solid_core_radius if isinstance(bound_solid_core_radius, tuple) else (bound_solid_core_radius,)
        inputs = [*field, *left, *right, *map(_get_scale, radii)]
        term1 = term1 * _get_cores_of_unknowns(_of_radii(len(radii)), inputs, "bound")
    elif bound_solid_core_radius is not None:
        # Find the distance to the closest point of the bound leg. This is a fraction t of the leg away from its left
        # end.
        # From the leg itself, its squared length cancels nothing. |a|^2 - 2 a.b + |b|^2 cancels to noise, 0 or below,
        # where the leg is shorter than sqrt(eps) times the distance to it: 3e-4 in single precision, as a short strip
        # seen from the other end of a wing.
        leg_x, leg_y, leg_z = a_x - b_x, a_y - b_y, a_z - b_z
        a_dot_leg = a_x * leg_x + a_y * leg_y + a_z * leg_z
        leg_squared = leg_x**2 + leg_y**2 + leg_z**2
        # The leg can be a point, as a wing's bridge across a gap of zero at its root: there, any t is right. A tiny
        # number in place of its squared length made second derivatives NaN in single precision (1 / tiny^3).
        t = np.clip(a_dot_leg / np.where(leg_squared > 0, leg_squared, 1), 0, 1)
        term1 = _times_solid_core_factor(
            term1,
            np.maximum(norm_a_squared - 2 * t * a_dot_leg + t**2 * leg_squared, 0),
            bound_solid_core_radius,
        )
    if sheet_core is not None:  # With the solid core
        s = sheet_core
        term2 = _times_sheet_core_factor(
            term2, squares_a, s.left_radius, s.weight, field, left, s.left_start, s.left_length, u, s.left_reaches,
            s.reached, solid_core_radius,
        )
        term3 = _times_sheet_core_factor(
            term3, squares_b, s.right_radius, s.weight, field, right, s.right_start, s.right_length, u, s.right_reaches,
            s.reached, solid_core_radius,
        )  # fmt: skip
    elif solid_core_radius is not None and takes_coordinates:
        radii = solid_core_radius if isinstance(solid_core_radius, tuple) else (solid_core_radius,)
        groups, scales = _of_radii(len(radii)), list(map(_get_scale, radii))
        term2 = term2 * _get_cores_of_unknowns(groups, [*field, *left, *u, *scales], "trailing")
        term3 = term3 * _get_cores_of_unknowns(groups, [*field, *right, *u, *scales], "trailing")
    elif solid_core_radius is not None:
        term2 = _times_solid_core_factor(term2, squares_a, solid_core_radius)
        term3 = _times_solid_core_factor(term3, squares_b, solid_core_radius)

    constant = gamma / (4 * np.pi)

    u = np.multiply(
        constant, (a_cross_b_x * term1 + a_cross_u_x * term2 - b_cross_u_x * term3)
    )
    v = np.multiply(
        constant, (a_cross_b_y * term1 + a_cross_u_y * term2 - b_cross_u_y * term3)
    )
    w = np.multiply(
        constant, (a_cross_b_z * term1 + a_cross_u_z * term2 - b_cross_u_z * term3)
    )

    return u, v, w


if __name__ == "__main__":
    ##### Check single vortex
    u, v, w = calculate_induced_velocity_horseshoe(
        x_field=0,
        y_field=0,
        z_field=0,
        x_left=-1,
        y_left=-1,
        z_left=0,
        x_right=-1,
        y_right=1,
        z_right=0,
        gamma=1,
    )
    print(u, v, w)

    ##### Plot grid of single vortex
    args = (-2, 2, 30)
    x = np.linspace(*args)
    y = np.linspace(*args)
    z = np.linspace(*args)
    X, Y, Z = np.meshgrid(x, y, z)

    Xf = X.flatten()
    Yf = Y.flatten()
    Zf = Z.flatten()

    left = [0, -1, 0]
    right = [0, 1, 0]

    Uf, Vf, Wf = calculate_induced_velocity_horseshoe(
        x_field=Xf,
        y_field=Yf,
        z_field=Zf,
        x_left=left[0],
        y_left=left[1],
        z_left=left[2],
        x_right=right[0],
        y_right=right[1],
        z_right=right[2],
        gamma=1,
    )

    pos = np.stack((Xf, Yf, Zf)).T
    dir = np.stack((Uf, Vf, Wf)).T

    dir_norm = np.reshape(np.linalg.norm(dir, axis=1), (-1, 1))

    dir = dir / dir_norm * dir_norm**0.2

    import pyvista as pv

    pv.set_plot_theme("dark")
    plotter = pv.Plotter()
    plotter.add_arrows(cent=pos, direction=dir, mag=0.15)
    plotter.add_lines(
        lines=np.array(
            [[Xf.max(), left[1], left[2]], left, right, [Xf.max(), right[1], right[2]]]
        )
    )
    plotter.show_grid()
    plotter.show()

    ##### Check multiple vortices
    args = (-2, 2, 30)
    x = np.linspace(*args)
    y = np.linspace(*args)
    z = np.linspace(*args)
    X, Y, Z = np.meshgrid(x, y, z)

    Xf = X.flatten()
    Yf = Y.flatten()
    Zf = Z.flatten()

    left = [0, -1, 0]
    center = [0, 0, 0]
    right = [0, 1, 0]

    lefts = np.array([left, center])
    rights = np.array([center, right])
    strengths = np.array([2, 1])

    def wide(array):
        return np.reshape(array, (1, -1))

    def tall(array):
        return np.reshape(array, (-1, 1))

    Uf_each, Vf_each, Wf_each = calculate_induced_velocity_horseshoe(
        x_field=wide(Xf),
        y_field=wide(Yf),
        z_field=wide(Zf),
        x_left=tall(lefts[:, 0]),
        y_left=tall(lefts[:, 1]),
        z_left=tall(lefts[:, 2]),
        x_right=tall(rights[:, 0]),
        y_right=tall(rights[:, 1]),
        z_right=tall(rights[:, 2]),
        gamma=tall(strengths),
    )

    Uf = np.sum(Uf_each, axis=0)
    Vf = np.sum(Vf_each, axis=0)
    Wf = np.sum(Wf_each, axis=0)

    pos = np.stack((Xf, Yf, Zf)).T
    dir = np.stack((Uf, Vf, Wf)).T

    dir_norm = np.reshape(np.linalg.norm(dir, axis=1), (-1, 1))

    dir = dir / dir_norm * dir_norm**0.2

    import pyvista as pv

    pv.set_plot_theme("dark")
    plotter = pv.Plotter()
    plotter.add_arrows(cent=pos, direction=dir, mag=0.15)
    plotter.add_lines(
        lines=np.array(
            [
                [Xf.max(), left[1], left[2]],
                left,
                center,
                [Xf.max(), center[1], center[2]],
                center,
                right,
                [Xf.max(), right[1], right[2]],
            ]
        )
    )
    plotter.show_grid()
    plotter.show()
