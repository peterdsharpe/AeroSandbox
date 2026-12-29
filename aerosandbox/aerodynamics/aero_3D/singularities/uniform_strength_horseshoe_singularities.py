import functools
import math
from typing import TYPE_CHECKING, NamedTuple

import aerosandbox.numpy as np
import numpy as onp
from aerosandbox.numpy._dispatch import _precision
from aerosandbox.numpy._unsolved import Operation
from aerosandbox.numpy.typing import Vectorizable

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
    scales = [1 / r**2 for r in radii]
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


def _get_factor_formula(distance_squared: Vectorizable, *scales: Vectorizable) -> Vectorizable:
    """The factor of `_get_solid_core_factor()` as a formula, from the scales 1 / radius^2."""
    product = 1
    for c in scales:
        product = product * (1 - _smooth_step(np.multiply(distance_squared, c)))
    return 1 - product


def _get_factor_of_unknowns(distance_squared: Vectorizable, scales: list[Vectorizable]) -> Vectorizable:
    """
    The factor of `_get_solid_core_factor()` for unknowns: one step for the entries that the edge of a core passes at
    the initial guess, each with inputs of its own, and the others exactly 1 (beyond a core) or 0 (on its axis, or a
    core of infinite radius); `_NO_CORE` if all are 1. Which entries are which is held (`hold()`), which warns if one
    of the others is in the edge of a core at the solution.
    """
    from aerosandbox.numpy._dispatch import hold

    distance_squared, scales = np.adopt(distance_squared), [np.adopt(c) for c in scales]  # (Matrices of CasADi, too)
    shape = onp.broadcast_shapes(*map(np.shape, [distance_squared, *scales]))

    def entries(x: Vectorizable) -> Vectorizable:
        """One input for each entry, in NumPy's order. A single number stays one."""
        if np.ndim(x) == 0:
            return x
        return np.ravel(x if np.shape(x) == shape else np.broadcast_to(x, shape))

    inputs = [entries(distance_squared), *map(entries, scales)]
    n = math.prod(shape)
    kinds = hold(
        functools.partial(_kinds_of_entries, n),
        *inputs,
        message="which entries lie in the edge of the solid core of a vortex",
        same=lambda held, new, *_: bool(onp.all((held == 2) | (held == new))),
    )
    edge = onp.flatnonzero(kinds == 2)
    if len(edge) == n:
        return np.reshape(_solid_core_factor(*inputs), shape)
    known = onp.where(kinds == 1, 1.0, 0.0)
    if len(edge) == 0:
        return _NO_CORE if known.all() else known.reshape(shape)
    part = _solid_core_factor(*[x if np.ndim(x) == 0 else x[edge] for x in inputs])
    others = onp.flatnonzero(kinds != 2)
    order = onp.argsort(onp.concatenate([edge, others]))  # Back to each entry's place
    return np.reshape(np.concatenate([part, known[others]])[order], shape)


def _kinds_of_entries(n: int, distance_squared: Vectorizable, *scales: Vectorizable) -> onp.ndarray:
    """
    For each of the n entries of `_get_factor_of_unknowns()`, with q = distance_squared * scale of each radius, as in
    `_get_jets()`: 1 if some q is beyond its core (>= 1 - `_EDGE`), where the factor is exactly 1; 0 if every q is on
    the axis of its core (<= `_EDGE`), where it is exactly 0; else 2, in the edge of a core, also for NaN, and for
    all entries of arrays without values (JAX traces).
    """
    if not np.is_number([distance_squared, *scales]):
        return onp.full(n, 2)
    q = onp.stack([onp.broadcast_to(onp.multiply(distance_squared, c), (n,)) for c in scales])
    is_beyond, on_axis = (q >= 1 - _EDGE).any(axis=0), (q <= _EDGE).all(axis=0)
    return onp.where(is_beyond, 1, onp.where(on_axis & onp.isfinite(q).all(axis=0), 0, 2))


def _get_jets(data: bytes, n: int, active: tuple, order: int) -> tuple:
    """
    Return the factors of `_get_solid_core_factor()` [point, 1] for inputs X [input, point] (distance_squared, then
    the scale 1 / radius^2 of each radius), their derivatives along the `active` inputs up to `order` (each
    [row, active input, ..., active input, 1]), and the points (rows) that these are for. At all others, they are 0.

    The values are those of the formula, to the last bit. A radius whose S(q) is exactly 1 makes the factor exactly 1,
    and one whose S(q) is exactly 0 leaves it to the others (see `_smooth_step()`). So only points with some q inside a
    core and none beyond it have derivatives: the few next to a vortex.
    """
    X = onp.frombuffer(data).reshape(-1, n)
    distance_squared, scales = X[0], X[1:]
    q = distance_squared * scales  # [radius, point]
    inside = (q > _EDGE) & (q < 1 - _EDGE)
    is_beyond = (q >= 1 - _EDGE).any(axis=0)
    no_slopes = [onp.zeros((0, *[len(active)] * k, 1)) for k in range(1, order + 1)]
    if is_beyond.all():  # (As most often: each point is beyond some core.) Ones that take no memory
        return onp.broadcast_to(1.0, (n, 1)), no_slopes, onp.arange(0)
    is_within = inside.any(axis=0)
    rows = onp.flatnonzero(is_within & ~is_beyond)
    Y = onp.where(is_beyond | is_within, 1.0, 0.0)
    q, inside = q[:, rows], inside[:, rows]
    factors = [1 - _smooth_step(q_i) for q_i in q]  # Each 1 - S(q_i)
    product = 1
    for factor in factors:
        product = product * factor
    Y[rows] = 1 - product
    if order == 0 or len(rows) == 0:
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

    ### Each q_i = distance_squared * c_i along the active inputs, then 1 - S(q_i), and the product of these
    is_active = onp.asarray(active, int)[None, :] == onp.arange(len(X))[:, None]  # [input, active input]
    jets = []
    for i, factor in enumerate(factors):
        dq = is_active[0] * scales[i, rows, None] + is_active[i + 1] * distance_squared[rows, None]  # [row, input]
        # Its second derivative is 1, by distance_squared and c_i
        ddq = onp.outer(is_active[0], is_active[i + 1]).astype(float)
        ddq = ddq + ddq.T
        t1_i, t2_i, t3_i = t1[i, :, None], t2[i, :, None, None], t3[i, :, None, None, None]
        d1 = t1_i * dq
        d2 = t2_i * _outer(dq, dq) + t1_i[:, :, None] * ddq
        d3 = None
        if order == 3:
            d3 = t3_i * _outer(_outer(dq, dq), dq) + t2_i[..., None] * _three_products(ddq, dq)
        jets.append((factor, d1, d2, d3))
    _, *derivatives = functools.reduce(_times, jets)
    return Y[:, None], [-D[..., None] for D in derivatives[:order] if D is not None], rows  # (d3 is None below order 3)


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
    name = "solid_core_factor"
    n_outputs = 1
    max_points = None  # (A point has a few numbers only.)
    sparse = True  # Derivatives at the rows of `_get_jets()` only

    @property
    def n_inputs(self) -> int:
        return 1 + self.n_radii

    def run(self, X: bytes, n: int, active: tuple) -> tuple:
        Y, (D1, D2), rows = _get_jets(X, n, active, order=2)
        return (Y, D1, rows), _Curvatures(D2)

    def tensors(self, X: bytes, n: int, active: tuple) -> tuple:
        """
        The factors [point, 1], their derivatives [row, active input, ..., active input, 1] of order 1 to 3, and the
        rows.
        """
        Y, derivatives, rows = _get_jets(X, n, active, order=3)
        return Y, *derivatives, rows

    def formulas(self, columns: list["cas.MX"]) -> "cas.MX":
        import casadi as cas

        return cas.MX(_get_factor_formula(*map(np.adopt, columns)))


def _compute_factor(*inputs: Vectorizable) -> onp.ndarray:
    """The factors for numbers: one input for each entry (see `_get_factor_of_unknowns()`)."""
    X = onp.stack(onp.broadcast_arrays(*map(onp.ravel, inputs))).astype(float)
    return onp.array(_get_jets(X.tobytes(), X.shape[1], (), order=0)[0][:, 0])  # (Its own memory, writable)


def _to_casadi(*inputs: "cas.MX | cas.DM | onp.ndarray | float") -> "cas.MX":
    """
    The factors as one block, in an optimization. Other graphs of CasADi get the formula, so that users can still expand
    their own functions to SX, generate C code from them, and save them.
    """
    import casadi as cas

    from aerosandbox.optimization import _block

    if not _block.is_in_optimization(list(inputs)):
        return cas.MX(_get_factor_formula(*map(np.adopt, inputs)))
    return _block.apply(_SolidCore(len(inputs) - 1), list(inputs))


_solid_core_factor = Operation("solid_core_factor", _compute_factor, _to_casadi, _get_factor_formula)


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
    if np.library_of([values]) == "unsolved":  # (Held outside all cores, see `_get_factor_of_unknowns()`)
        return values
    # The values as they are, in the precision of the product with the formula's factor (as its last step has the
    # integers of `_smooth_step()`, float32 inputs give float64, as everywhere else)
    radii = radius if isinstance(radius, tuple) else (radius,)
    dtype = onp.result_type(values, distance_squared, *radii, onp.int64)
    return values if getattr(values, "dtype", None) == dtype else onp.asarray(values, dtype)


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
    trailing_vortex_direction: np.ndarray | None = None,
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
    trailing_vortex_direction : np.ndarray | None
        The direction that the trailing legs of the horseshoe vortex extend. Given as a single
        3-element vector, shared by all horseshoe vortices. Usually, this is modeled as the
        direction of the freestream.
    vortex_core_radius : float
        To prevent a vortex singularity, here we use a Kaufmann vortex model. This parameter
        governs the radius of this vortex model. It should be significantly smaller (e.g., at
        least an order of magnitude smaller) than the smallest bound leg in the analysis in
        question.
    trailing_vortex_core_radius : Vectorizable | None
        The same, for the trailing legs only. Defaults to `vortex_core_radius`. To set it
        separately for each field point and vortex, pass an array with the shape of the outputs.
        The core of a trailing leg widens downstream: at a distance x from the vertex, its
        effective radius is about sqrt(2 * x * trailing_vortex_core_radius).
    solid_core_radius : Vectorizable | tuple[Vectorizable, ...] | None
        The radius of a second core of the trailing legs, which takes the place of one that rotates like a
        solid body (a Rankine vortex). Within this distance from the line that a leg lies on, the velocity
        that the leg induces falls smoothly to zero (see `_get_solid_core_factor()`). This
        core can be wide, because it changes nothing outside of it. To set it separately for each field
        point, pass an array that broadcasts to the shape of the outputs. A tuple of radii gives a core
        whose edge is at the least of them, smoothly. By default, there is no such core.
    bound_solid_core_radius : Vectorizable | tuple[Vectorizable, ...] | None
        The same, for the bound leg: within this distance from the leg.

    Returns
    -------
    u, v, w : tuple[Vectorizable, Vectorizable, Vectorizable]
        The x-, y-, and z-direction induced velocities.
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

    u_x = trailing_vortex_direction[0]
    u_y = trailing_vortex_direction[1]
    u_z = trailing_vortex_direction[2]

    # Handle the special case where the field point is on one of the legs (either bound or trailing)
    def smoothed_inv(x, radius=vortex_core_radius):
        """Approximate 1/x with a function that sharply goes to 0 in the x -> 0 limit."""
        if not np.is_number(radius) or np.any(radius != 0):
            return x / (x**2 + radius**2)
        else:
            return 1 / x

    ### Do some useful arithmetic

    a_cross_b_x = a_y * b_z - a_z * b_y
    a_cross_b_y = a_z * b_x - a_x * b_z
    a_cross_b_z = a_x * b_y - a_y * b_x
    a_dot_b = a_x * b_x + a_y * b_y + a_z * b_z

    a_cross_u_x = a_y * u_z - a_z * u_y
    a_cross_u_y = a_z * u_x - a_x * u_z
    a_cross_u_z = a_x * u_y - a_y * u_x
    a_dot_u = a_x * u_x + a_y * u_y + a_z * u_z

    b_cross_u_x = b_y * u_z - b_z * u_y
    b_cross_u_y = b_z * u_x - b_x * u_z
    b_cross_u_z = b_x * u_y - b_y * u_x
    b_dot_u = b_x * u_x + b_y * u_y + b_z * u_z

    norm_a = (a_x**2 + a_y**2 + a_z**2) ** 0.5
    norm_b = (b_x**2 + b_y**2 + b_z**2) ** 0.5
    norm_a_inv = smoothed_inv(norm_a)
    norm_b_inv = smoothed_inv(norm_b)

    ### Calculate Vij

    # |a||b| + a.b is about 2 d^2 at a distance d from the middle of the bound leg: an area, so its core is the square.
    # Where a and b point opposite ways, as on the leg, |a||b| + a.b cancels; there, it is computed as the same function
    # |a x b|^2 / (|a||b| - a.b), whose terms don't.
    norm_a_norm_b = norm_a * norm_b
    # Complex inputs (as for a complex step) have no order: they take the sum as it is, as before, since the cancellation
    # concerns real geometry.
    dtype = getattr(a_dot_b, "dtype", None)
    if np.is_number(a_dot_b):
        real = not onp.iscomplexobj(a_dot_b)
    else:  # Of PyTorch, or JAX
        real = not (getattr(dtype, "is_complex", False) or getattr(dtype, "kind", "") == "c")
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
        opposite = a_dot_b < 0
        bound = np.where(
            opposite,
            (a_cross_b_x**2 + a_cross_b_y**2 + a_cross_b_z**2)
            / np.where(opposite, norm_a_norm_b - a_dot_b, 1),
            norm_a_norm_b + a_dot_b,
        )
    core = vortex_core_radius**2
    if np.is_number(core) and np.all(core == 0):
        bound_inv = 1 / bound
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
    term2 = norm_a_inv * smoothed_inv(norm_a - a_dot_u, trailing_vortex_core_radius)
    term3 = norm_b_inv * smoothed_inv(norm_b - b_dot_u, trailing_vortex_core_radius)
    if bound_solid_core_radius is not None:
        # Find the distance to the closest point of the bound leg. This is a fraction t of the leg away from its left
        # end.
        a_dot_leg = norm_a**2 - a_dot_b
        leg_squared = a_dot_leg + norm_b**2 - a_dot_b
        # The leg can be a point. A smaller number would give infinite derivatives in single precision
        t = np.clip(a_dot_leg / (leg_squared + 1e-18), 0, 1)
        term1 = _times_solid_core_factor(
            term1,
            np.maximum(norm_a**2 - 2 * t * a_dot_leg + t**2 * leg_squared, 0),
            bound_solid_core_radius,
        )
    if solid_core_radius is not None:
        term2 = _times_solid_core_factor(
            term2, a_cross_u_x**2 + a_cross_u_y**2 + a_cross_u_z**2, solid_core_radius
        )
        term3 = _times_solid_core_factor(
            term3, b_cross_u_x**2 + b_cross_u_y**2 + b_cross_u_z**2, solid_core_radius
        )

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
