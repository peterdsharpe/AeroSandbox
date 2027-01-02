import functools
import operator
from typing import TYPE_CHECKING, NamedTuple

import aerosandbox.numpy as np
import numpy as onp
from aerosandbox.numpy._dispatch import _precision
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
        return _get_factor_formula(distance_squared, *scales)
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


def _get_factor_formula(distance_squared: Vectorizable, *scales: Vectorizable) -> Vectorizable:
    """The factor of `_get_solid_core_factor()` as a formula, from the scales 1 / radius^2."""
    product = 1
    for c in scales:
        product = product * (1 - _smooth_step(np.multiply(distance_squared, c)))
    return 1 - product


def _get_factor_of_unknowns(distance_squared: Vectorizable, scales: list[Vectorizable]) -> Vectorizable:
    """The factor of `_get_solid_core_factor()` for unknowns: one step for all entries, each with inputs of its own."""
    return _of_entries(_solid_core_factor, [distance_squared, *scales])


def _of_entries(operation: Operation, inputs: list[Vectorizable]) -> Vectorizable:
    """`operation` (of the factors) of unknowns, broadcast together: one step for all entries, each with inputs of its own."""
    inputs = [np.adopt(x) for x in inputs]  # (Matrices of CasADi, too)
    shape = onp.broadcast_shapes(*map(np.shape, inputs))

    def entries(x: Vectorizable) -> Vectorizable:
        """One input for each entry, in NumPy's order. A single number stays one."""
        if np.ndim(x) == 0:
            return x
        return np.ravel(x if np.shape(x) == shape else np.broadcast_to(x, shape))

    return np.reshape(operation(*map(entries, inputs)), shape)


def _get_jets(data: bytes, n: int, active: tuple, order: int, n_sheet: int = 0) -> tuple:
    """
    Return the factors of `_get_solid_core_factor()` [point, 1] for inputs X [input, point] (distance_squared, then
    the scale 1 / radius^2 of each radius), their derivatives along the `active` inputs up to `order` (each
    [row, active input, ..., active input, 1]), and the points (rows) that these are for. At all others, they are 0. With
    `n_sheet` = 3, the last three inputs are those of a sheet core, whose factor multiplies: its scale, and the arguments
    q of its two other smooth steps (see `_times_sheet_core_factor()`).

    The values are those of the formula, to the last bit. A radius whose S(q) is exactly 1 makes the factor of its core
    exactly 1, and one whose S(q) is exactly 0 leaves it to the others (see `_smooth_step()`). So only points with some q
    inside a core and none beyond it have derivatives: the few next to a vortex.
    """
    X = onp.frombuffer(data).reshape(-1, n)
    distance_squared, n_radii = X[0], len(X) - 1 - n_sheet
    # The smooth steps, each of the input i: q_i = distance_squared * X[i] (a scale), or X[i] itself; and those of each core
    steps = [(i, True) for i in range(1, 1 + n_radii)]
    cores = [list(range(n_radii))]
    if n_sheet:
        steps += [(1 + n_radii, True), (2 + n_radii, False), (3 + n_radii, False)]
        cores.append([n_radii, n_radii + 1, n_radii + 2])
    q = onp.stack([distance_squared * X[i] if is_scale else X[i] for i, is_scale in steps])  # [step, point]
    inside = (q > _EDGE) & (q < 1 - _EDGE)
    is_beyond = [(q[core] >= 1 - _EDGE).any(axis=0) for core in cores]
    no_slopes = [onp.zeros((0, *[len(active)] * k, 1)) for k in range(1, order + 1)]
    if all(beyond.all() for beyond in is_beyond):  # (As most often: each point is beyond some core.) Ones that take no memory
        return onp.broadcast_to(1.0, (n, 1)), no_slopes, onp.arange(0)
    is_within = [inside[core].any(axis=0) for core in cores]
    rows = onp.flatnonzero(functools.reduce(operator.or_, [w & ~b for w, b in zip(is_within, is_beyond)]))
    Y = functools.reduce(operator.mul, [onp.where(b | w, 1.0, 0.0) for w, b in zip(is_within, is_beyond)])
    q, inside = q[:, rows], inside[:, rows]
    factors = [1 - _smooth_step(q_i) for q_i in q]  # Each 1 - S(q_i)

    def of_cores(jets, times=_times, one_minus=_one_minus):
        """The factor of each core, 1 minus the product of the jets of its steps, and the product of these."""
        return functools.reduce(times, [one_minus(functools.reduce(times, [jets[i] for i in core])) for core in cores])

    if order == 0 or len(rows) == 0:
        Y[rows] = of_cores(factors, operator.mul, lambda x: 1 - x)
        return Y[:, None], no_slopes, rows

    ### The derivatives of each 1 - S(q_i) by q_i, where q_i is inside the core: with S = 1 / (1 + exp(-u)),
    # u = 1 / (1 - q) - 1 / q, those of S by u are S(1 - S), S(1 - S)(1 - 2S) and S(1 - S)(1 - 6S(1 - S)).
    q = onp.where(inside, q, 0.5)
    lower, upper = onp.exp(-1 / q), onp.exp(-1 / (1 - q))
    S, one_minus_S = lower / (lower + upper), upper / (lower + upper)
    s1 = S * one_minus_S
    s2, s3 = s1 * (one_minus_S - S), s1 * (1 - 6 * s1)
    p, r = 1 / q, 1 / (1 - q)
    u1, u2, u3 = r**2 + p**2, 2 * (r**3 - p**3), 6 * (r**4 + p**4)
    t1 = onp.where(inside, -s1 * u1, 0.0)
    t2 = onp.where(inside, -(s2 * u1**2 + s1 * u2), 0.0)
    t3 = onp.where(inside, -(s3 * u1**3 + 3 * s2 * u1 * u2 + s1 * u3), 0.0)

    ### Each q_i along the active inputs, then 1 - S(q_i), and the products of these
    is_active = onp.asarray(active, int)[None, :] == onp.arange(len(X))[:, None]  # [input, active input]
    jets = []
    for k, (factor, (i, is_scale)) in enumerate(zip(factors, steps)):
        if is_scale:  # Its second derivative is 1, by distance_squared and the scale
            dq = is_active[0] * X[i, rows, None] + is_active[i] * distance_squared[rows, None]  # [row, input]
            ddq = onp.outer(is_active[0], is_active[i]).astype(float)
            ddq = ddq + ddq.T
        else:
            dq = onp.broadcast_to(is_active[i].astype(float), (len(rows), len(active)))
            ddq = onp.zeros((len(active), len(active)))
        t1_i, t2_i, t3_i = t1[k, :, None], t2[k, :, None, None], t3[k, :, None, None, None]
        d1 = t1_i * dq
        d2 = t2_i * _outer(dq, dq) + t1_i[:, :, None] * ddq
        d3 = None
        if order == 3:
            d3 = t3_i * _outer(_outer(dq, dq), dq) + t2_i[..., None] * _three_products(ddq, dq)
        jets.append((factor, d1, d2, d3))
    Y[rows], *derivatives = of_cores(jets)
    return Y[:, None], [D[..., None] for D in derivatives[:order] if D is not None], rows  # (d3 is None below order 3)


def _one_minus(jet: tuple) -> tuple:
    """1 minus a jet (value, d1, d2, d3), d3 None if unknown."""
    return (1 - jet[0], *(None if D is None else -D for D in jet[1:]))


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
    `_get_solid_core_factor()` for some radii, as a model for `aerosandbox.optimization._block`: each point is one
    entry, with the inputs distance_squared and the scale 1 / radius^2 of each radius, and the factor as its output.

    As a formula, its derivatives in an optimization cost more than the rest of a vortex method: several smooth steps
    for every pair of a point and a vortex, though almost all of them are outside of all cores. Here, those are exactly
    1, with no derivatives to compute, and the few inside get theirs, up to the third order, from closed forms (see
    `_get_jets()`).
    """

    n_radii: int
    n_sheet: int = 0  # 3 with a sheet core, see `_get_jets()`
    name = "solid_core_factor"
    n_outputs = 1
    max_points = None  # (A point has a few numbers only.)
    sparse = True  # Derivatives at the rows of `_get_jets()` only

    @property
    def n_inputs(self) -> int:
        return 1 + self.n_radii + self.n_sheet

    def run(self, X: bytes, n: int, active: tuple) -> tuple:
        Y, (D1, D2), rows = _get_jets(X, n, active, order=2, n_sheet=self.n_sheet)
        return (Y, D1, rows), _Curvatures(D2)

    def tensors(self, X: bytes, n: int, active: tuple) -> tuple:
        """
        The factors [point, 1], their derivatives [row, active input, ..., active input, 1] of order 1 to 3, and the
        rows.
        """
        Y, derivatives, rows = _get_jets(X, n, active, order=3, n_sheet=self.n_sheet)
        return Y, *derivatives, rows

    def formulas(self, columns: list["cas.MX"]) -> "cas.MX":
        import casadi as cas

        formula = _get_factor_with_sheet_formula if self.n_sheet else _get_factor_formula
        return cas.MX(formula(*map(np.adopt, columns)))


def _get_factor_with_sheet_formula(distance_squared: Vectorizable, *inputs: Vectorizable) -> Vectorizable:
    """
    The factor of `_get_jets()` with a sheet core as a formula: that of the solid core's scales (all inputs but the last
    three), times that of the sheet core's scale and its two other arguments q.
    """
    *scales, scale, q_behind, q_weight = inputs
    solid = _get_factor_formula(distance_squared, *scales)
    return solid * _get_factor_formula(1, np.multiply(distance_squared, scale), q_behind, q_weight)


def _compute_factor(*inputs: Vectorizable, n_sheet: int = 0) -> onp.ndarray:
    """The factors for numbers: one input for each entry (see `_get_factor_of_unknowns()`)."""
    X = onp.stack(onp.broadcast_arrays(*map(onp.ravel, inputs))).astype(float)
    return onp.array(_get_jets(X.tobytes(), X.shape[1], (), order=0, n_sheet=n_sheet)[0][:, 0])  # (Its own memory, writable)


def _to_casadi(*inputs: "cas.MX | cas.DM | onp.ndarray | float", n_sheet: int = 0) -> "cas.MX":
    """
    The factors as one block, in an optimization. Other graphs of CasADi get the formula, so that users can still expand
    their own functions to SX, generate C code from them, and save them.
    """
    import casadi as cas

    from aerosandbox.optimization import _block

    if not _block.is_in_optimization(list(inputs)):
        formula = _get_factor_with_sheet_formula if n_sheet else _get_factor_formula
        return cas.MX(formula(*map(np.adopt, inputs)))
    return _block.apply(_SolidCore(len(inputs) - 1 - n_sheet, n_sheet), list(inputs))


_solid_core_factor = Operation("solid_core_factor", _compute_factor, _to_casadi, _get_factor_formula)
_solid_and_sheet_core_factor = Operation(
    "solid_and_sheet_core_factor",
    functools.partial(_compute_factor, n_sheet=3),
    functools.partial(_to_casadi, n_sheet=3),
    _get_factor_with_sheet_formula,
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
    start: tuple[Vectorizable, Vectorizable, Vectorizable],
    length: Vectorizable,
    direction: tuple[Vectorizable, Vectorizable, Vectorizable],
    reaches: onp.ndarray | None,
    solid_core_radius: Vectorizable | tuple[Vectorizable, ...] | None = None,
) -> Vectorizable:
    """
    `values` times the factor of a sheet core (see `_SheetCore`), for trailing legs along the unit `direction`, at the
    points `field`: 1 - (1 - S(distance_squared / radius^2)) (1 - S(1 - behind / length)) (1 - S(1 - weight)), with the
    smooth step S of `_smooth_step()` and `behind` the distance of the point behind `start` along the wake. It is 1
    outside of the core, ahead of `start`, and where the weight is 0; its value at a weight of 1 and from `length` behind
    `start` on is that of the core alone, as `_get_solid_core_factor()`. Also times that of a `solid_core_radius`, if given:
    in an optimization, both in one block. For numbers, it is computed only for the legs that `reaches` (see
    `_get_reaches()`), and there only where a point is within the core.
    """
    inputs = [values, distance_squared, radius, weight, *field, *start, length, *direction]
    is_unsolved = np.library_of([*inputs, solid_core_radius]) == "unsolved"
    if solid_core_radius is not None and not is_unsolved:
        values = _times_solid_core_factor(values, distance_squared, solid_core_radius)
    if reaches is not None and np.is_number([values, *inputs]) and onp.ndim(values) == 2:
        return _times_sheet_core_factor_of_numbers(
            onp.asarray(values), distance_squared, radius, weight, field, start, length, direction, reaches
        )
    # How far behind the start the point is, from the distances of the points (rows) and of the starts (columns) along
    # the wake, of which only their difference takes the work of a matrix
    along, start_along = (functools.reduce(_add, [np.multiply(x, u_i) for x, u_i in zip(xyz, direction)]) for xyz in (field, start))
    scale = 1 / np.multiply(radius, radius)
    q = [np.add(1 + start_along / length, -along * (1 / length)), 1 - weight]
    if not is_unsolved:
        return values * _get_factor_formula(1, np.multiply(distance_squared, scale), *q)
    if solid_core_radius is None:
        return values * _get_factor_of_unknowns(1, [np.multiply(distance_squared, scale), *q])
    radii = solid_core_radius if isinstance(solid_core_radius, tuple) else (solid_core_radius,)
    scales = [_get_scale(r) for r in radii]
    return values * _of_entries(_solid_and_sheet_core_factor, [distance_squared, *scales, scale, *q])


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
) -> onp.ndarray:
    """`_times_sheet_core_factor()` for the NumPy arrays [point, leg] of `values`, changed in place, at the legs that reach."""
    columns = onp.flatnonzero(reaches)
    if len(columns) == 0:  # (As most often)
        return values
    shape = values.shape

    def take(x):
        """The entries of `x`, which broadcasts to the shape of `values`, at these columns."""
        x = onp.asarray(x)
        return x if x.ndim == 0 else onp.broadcast_to(x, shape)[:, columns]

    along, start_along = (functools.reduce(operator.add, [onp.multiply(x, u_i) for x, u_i in zip(xyz, direction)]) for xyz in (field, start))
    d2, w, behind = take(distance_squared), take(weight), onp.broadcast_to(along, (shape[0], 1)) - take(start_along)
    r, length = take(radius), take(length)
    i, j = onp.nonzero((d2 < (1 - _EDGE) * r * r) & (w > 0) & (behind > 0))  # Elsewhere, the factor is 1
    if len(i) == 0:
        return values
    values = values if values.flags.writeable else values.copy()  # (Not so of pandas)

    def at(x):
        """The entries of `x`, of these columns, at the points within the core."""
        return x if x.ndim == 0 else onp.broadcast_to(x, d2.shape)[i, j]

    q = onp.stack([d2[i, j] / at(r) ** 2, 1 - behind[i, j] / at(length), 1 - at(w)])
    steps = _smooth_step(q)
    values[i, columns[j]] *= 1 - (1 - steps[0]) * (1 - steps[1]) * (1 - steps[2])
    return values


def _get_reaches(
    sheet_core: "_SheetCore",
    field: tuple[Vectorizable, Vectorizable, Vectorizable],
    left: tuple[Vectorizable, Vectorizable, Vectorizable],
    right: tuple[Vectorizable, Vectorizable, Vectorizable],
    direction: Vectorizable,
) -> "_SheetCore":
    """
    Return `sheet_core` with the legs (at the left vertices `left`, and at the right ones) whose cores can reach a point
    of another wing among all of the points `field` [point, 1], as it is for these points. A leg can't where the box
    around a wing's points across the wake is further from it than its radius, or where they all lie ahead of its start.
    For numbers, this takes work of the order of the points and legs only, once for all of their blocks; else, it is
    `sheet_core` as it is.
    """
    s = sheet_core
    if not np.is_number([*field, *left, *right, direction, s.left_radius, s.right_radius, *s.left_start, *s.right_start]):
        return s
    u = onp.asarray(direction, float)
    u = u / onp.linalg.norm(u)
    n_points = max(onp.size(x) for x in field)
    points = onp.stack([onp.broadcast_to(onp.ravel(x), (n_points,)) for x in field], axis=1)
    along, points_across = points @ u, points - onp.outer(points @ u, u)
    row_wings, column_wings = onp.ravel(s.row_wings), onp.ravel(s.column_wings)
    boxes = []  # Of the points of each wing, across the wake, and how far behind they reach
    for wing in onp.unique(row_wings):
        rows = row_wings == wing
        boxes.append((wing, points_across[rows].min(axis=0), points_across[rows].max(axis=0), along[rows].max()))

    def of_legs(xyz):
        """[leg, 3], from arrays of one row, or from the first row, where all rows are alike across the wake (as the
        vertices of lifting lines, which only shift along it)."""
        return onp.stack([onp.ravel(onp.asarray(x)[:1] if onp.ndim(x) == 2 else x) for x in xyz], axis=1)

    def reach(vertices, radius, start):
        legs = of_legs(vertices)
        legs_across, start_along = legs - onp.outer(legs @ u, u), of_legs(start) @ u
        limit = (1 - _EDGE) * onp.ravel(radius) ** 2  # (Beyond it, the factor is 1)
        reaches = onp.zeros(len(legs), bool)
        for wing, lowest, highest, furthest in boxes:
            outside = onp.maximum(lowest - legs_across, 0) + onp.maximum(legs_across - highest, 0)
            reaches |= (column_wings != wing) & (onp.sum(outside**2, axis=1) < limit) & (start_along < furthest)
        return reaches[None, :]

    return s._replace(left_reaches=reach(left, s.left_radius, s.left_start), right_reaches=reach(right, s.right_radius, s.right_start))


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
    the wing, to 1 at `left_length` or `right_length` behind it. The weight is 0 for a wing's own points and legs, which
    `row_wings` and `column_wings` tell apart: the index of the wing of each point [point, 1] and of each leg [1, leg]. For
    numbers, `_get_reaches()` finds the legs whose cores can reach the points (`left_reaches`, `right_reaches`, [1, leg]).
    """

    left_radius: Vectorizable  # Of the legs at the left vertices
    right_radius: Vectorizable  # And at the right ones
    weight: Vectorizable
    left_start: tuple[Vectorizable, Vectorizable, Vectorizable]
    right_start: tuple[Vectorizable, Vectorizable, Vectorizable]
    left_length: Vectorizable
    right_length: Vectorizable
    row_wings: onp.ndarray
    column_wings: onp.ndarray
    left_reaches: onp.ndarray | None = None
    right_reaches: onp.ndarray | None = None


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
    if bound_solid_core_radius is not None:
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
    if solid_core_radius is not None and sheet_core is None:
        term2 = _times_solid_core_factor(term2, squares_a, solid_core_radius)
        term3 = _times_solid_core_factor(term3, squares_b, solid_core_radius)
    if sheet_core is not None:  # With the solid core
        field, s = (x_field, y_field, z_field), sheet_core
        term2 = _times_sheet_core_factor(
            term2, squares_a, s.left_radius, s.weight, field, s.left_start, s.left_length, u, s.left_reaches, solid_core_radius
        )
        term3 = _times_sheet_core_factor(
            term3, squares_b, s.right_radius, s.weight, field, s.right_start, s.right_length, u, s.right_reaches,
            solid_core_radius,
        )  # fmt: skip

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
