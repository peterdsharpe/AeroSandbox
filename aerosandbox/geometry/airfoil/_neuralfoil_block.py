"""
NeuralFoil as one block in the graph of an optimization, for speed.

CasADi evaluates large matrix products slowly, and most of the time of an optimization with NeuralFoil goes into these. So
`evaluate_neuralfoil_fast()` adds a single node to the graph: a `casadi.Callback`, which computes values, Jacobians and
Hessians with NumPy. They equal those of the graph that NeuralFoil itself builds from CasADi variables.
"""

import functools
import re
import threading
from types import SimpleNamespace
from typing import NamedTuple

import casadi as cas
import numpy as np

# The inputs and outputs of `aerosandbox.geometry.airfoil.kulfan_airfoil._evaluate_neuralfoil()`
N_INPUTS = 32
# The block has one more input column: a fraction f that adds f * D to the inputs, with constant directions D. A blend of
# two airfoils by a variable fraction is then one input, not 18, which makes its derivatives much faster.
N_COLUMNS = N_INPUTS + 1
OUTPUTS = [
    "analysis_confidence",
    "CL",
    "CD",
    "CM",
    "Top_Xtr",
    "Bot_Xtr",
    "Cpmin",
    "Cp_crest",
]
N_OUTPUTS = len(OUTPUTS)
# The most points in one block. With more, arrays can exceed 32 MB. Then, Linux provides new memory for each of them, which
# takes longer than the computation.
N_POINTS = 300


def _multiply(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Return x @ W along the last axis of x. If this is several times as long as W, multiply each part of it with W.

    This takes small blocks of rows and columns, for which OpenBLAS does not start threads (up to 2^18 multiplications). In
    these short products, threads would mostly wait for each other. That costs processor time, which IPOPT limits.
    """
    n_in, n_out = W.shape
    rows = x.reshape(-1, n_in)
    result = np.empty((len(rows), n_out))
    n_columns = 64
    n_rows = max(1, 2**18 // (n_in * n_columns))
    n = len(rows) // n_rows * n_rows  # The rows in full blocks
    for i in range(0, n_out, n_columns):
        columns = slice(i, i + n_columns)
        np.matmul(
            rows[:n].reshape(-1, n_rows, n_in),
            W[:, columns],
            out=result[:n].reshape(-1, n_rows, n_out)[:, :, columns],
        )
        np.matmul(rows[n:], W[:, columns], out=result[n:, columns])
    return result.reshape(*x.shape[:-1], x.shape[-1] // n_in * n_out)


def _times(g: np.ndarray, a) -> np.ndarray:
    """
    Return g * a, but 0 where the sensitivity g is 0, as in CasADi's graph, where an output that nothing reads has no part
    in the derivatives. So an output that overflows, such as a CD of inf, does not make NaN of those of the others.
    """
    return np.where(g == 0, 0.0, g * a)


class _Variable(NamedTuple):
    """Values [point, entry] in a `_Sweep`, with their slopes [point, input, entry]."""

    value: np.ndarray
    slopes: np.ndarray
    index: int


class _Sweep:
    """
    A computation in NumPy that is recorded, to get its second derivatives.

    Each method takes variables and returns a new one, with its value and slopes. Then `hessian()` goes backwards through
    these steps and sums up their curvatures.
    """

    def __init__(self):
        self.steps = []
        self.nbytes = 0
        self.variables = []  # For `_TangentSweep`, which repeats these

    def _add(self, value, slopes, pull_back=None, curvatures=()) -> _Variable:
        """
        Record a step. `pull_back` turns sensitivities to its value into those to earlier variables, as pairs (index,
        sensitivity). Each curvature (c, dx, dy) stands for a term c * dx * dy of the second-order change of its value.
        """
        self.steps.append((pull_back, curvatures))
        self.nbytes += slopes.nbytes
        variable = _Variable(value, slopes, len(self.steps) - 1)
        self.variables.append(variable)
        return variable

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _Variable:
        return self._add(value, slopes, lambda g, times: [])

    def linear(self, x: _Variable, W: np.ndarray, b=0.0) -> _Variable:
        """Return x @ W + b, or this for each part of x, see `_multiply()`."""
        i = x.index
        return self._add(
            _multiply(x.value, W) + b,
            _multiply(x.slopes, W),
            lambda g, times: [(i, _multiply(g, W.T))],
        )

    def elementwise(self, x: _Variable, y, dy, ddy, dddy=None) -> _Variable:
        """Return y, an elementwise function of x with the derivatives dy, ddy (and dddy, which `_Jet` needs)."""
        i = x.index
        return self._add(
            y,
            x.slopes * dy[:, None],
            lambda g, times: [(i, times(g, dy))],
            [(ddy, x.slopes, x.slopes)],
        )

    def column(self, x: _Variable, i: int) -> _Variable:
        """Return the entry i of x, as a column: unlike a product with a column of ones and zeros, an entry of inf elsewhere
        does not make it NaN."""
        row = np.eye(x.value.shape[1])[i : i + 1]
        return self._add(
            x.value[:, i : i + 1],
            x.slopes[:, :, i : i + 1],
            lambda g, times: [(x.index, g * row)],
        )

    def exp(self, x: _Variable) -> _Variable:
        y = np.exp(x.value)
        return self.elementwise(x, y, y, y, y)

    def square(self, x: _Variable) -> _Variable:
        return self.elementwise(x, x.value**2, 2 * x.value, 2.0, 0.0)

    def squareplus(self, x: _Variable) -> _Variable:
        """Return NeuralFoil's activation function, (x + sqrt(x^2 + 1)) / 2."""
        r = np.sqrt(x.value * x.value + 1)
        y = 0.5 * (x.value + r)
        r3 = r * r * r
        return self.elementwise(x, y, y / r, 0.5 / r3, -1.5 * x.value / (r3 * r * r))

    def log_sum_exp(self, x: _Variable, n: int) -> _Variable:
        """Return log(sum(exp(x))) of each n entries of x."""
        top = x.value.reshape(len(x.value), -1, n).max(axis=2)
        p = np.exp(x.value - np.repeat(top, n, axis=1))
        total = self.linear(self.elementwise(x, p, p, p, p), np.ones((n, 1)))
        t = total.value
        return self.elementwise(total, top + np.log(t), 1 / t, -1 / t**2, 2 / t**3)

    def multiply(self, x: _Variable, y: _Variable) -> _Variable:
        return self._add(
            x.value * y.value,
            x.slopes * y.value[:, None] + y.slopes * x.value[:, None],
            lambda g, times: [
                (x.index, times(g, y.value)),
                (y.index, times(g, x.value)),
            ],
            [(1.0, x.slopes, y.slopes), (1.0, y.slopes, x.slopes)],
        )

    def add(self, *terms: _Variable) -> _Variable:
        indices = [x.index for x in terms]
        return self._add(
            sum(x.value for x in terms),
            sum(x.slopes for x in terms),
            lambda g, times: [(i, g) for i in indices],
        )

    def hessian(self, g: np.ndarray) -> np.ndarray:
        """
        Return the Hessian [point, input, input] of the sum of g times the last variable.

        Where an output that nothing reads overflows, its sensitivity of 0 times its infinite slopes gives NaN. Then this
        computes it again with `_times()`, so that other points take no longer and give the same results to the last bit.
        """
        H = self._hessian(g, np.multiply)
        if np.isnan(H).any():
            H = self._hessian(g, _times)
        return H

    def _hessian(self, g: np.ndarray, times) -> np.ndarray:
        """`hessian()`, with this function for the products of the sensitivities."""
        sensitivities = [0.0] * (len(self.steps) - 1) + [g]
        H = 0.0
        for pull_back, curvatures in reversed(self.steps):
            g = sensitivities.pop()
            for i, g_i in pull_back(g, times):
                sensitivities[i] = sensitivities[i] + g_i
            for c, dx, dy in curvatures:
                H = H + np.vecdot((times(g, c)[:, None] * dx)[:, :, None], dy[:, None])
        return H


class _JetVariable(NamedTuple):
    """
    Values [point, entry] in a `_Jet`, with their derivatives of order 1 to 3 along the active inputs: [point, input, entry],
    and then [point, combination, entry], for each combination of inputs in `_combinations()` (the others are the same).
    """

    value: np.ndarray
    d1: np.ndarray
    d2: np.ndarray
    d3: np.ndarray


@functools.cache
def _combinations(a: int) -> SimpleNamespace:
    """
    Return the pairs i <= j and the triples i <= j <= k of a inputs, as arrays of their inputs, and for each triple the
    pairs (j, k), (i, k) and (i, j). `pair` and `triple` give the number of each combination, in any order of its inputs.
    """
    c = SimpleNamespace()
    pairs = [(i, j) for i in range(a) for j in range(i, a)]
    triples = [(i, j, k) for i in range(a) for j in range(i, a) for k in range(j, a)]
    c.pair, c.triple = np.zeros((a, a), int), np.zeros((a, a, a), int)
    for number, (i, j) in enumerate(pairs):
        c.pair[i, j] = c.pair[j, i] = number
    for number, (i, j, k) in enumerate(triples):
        for order in ((i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)):
            c.triple[order] = number
    c.I, c.J = np.array(pairs, int).reshape(-1, 2).T
    c.i, c.j, c.k = np.array(triples, int).reshape(-1, 3).T
    c.jk, c.ik, c.ij = c.pair[c.j, c.k], c.pair[c.i, c.k], c.pair[c.i, c.j]
    return c


class _Jet(_Sweep):
    """
    The computation of `_Sweep`, but with all derivatives up to the third order along the active inputs, which CasADi needs
    for problems that constrain a derivative, such as a stability derivative. Each variable carries them, see `_JetVariable`.
    """

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _JetVariable:
        n, a, e = slopes.shape
        c = self.c = _combinations(a)
        return _JetVariable(
            value, slopes, np.zeros((n, len(c.I), e)), np.zeros((n, len(c.i), e))
        )

    def linear(self, x: _JetVariable, W: np.ndarray, b=0.0) -> _JetVariable:
        # The derivatives of all orders in one product
        sizes = np.cumsum([d.shape[1] for d in x[1:]])[:-1]
        d = _multiply(np.concatenate(x[1:], axis=1), W)
        return _JetVariable(_multiply(x.value, W) + b, *np.split(d, sizes, axis=1))

    def elementwise(self, x: _JetVariable, y, dy, ddy, dddy=0.0) -> _JetVariable:
        _, d1, d2, d3 = x
        c = self.c
        dy, ddy, dddy = (
            np.asarray(f)[:, None] if np.ndim(f) else f for f in (dy, ddy, dddy)
        )
        a_i, a_j, a_k = d1[:, c.i], d1[:, c.j], d1[:, c.k]
        # In place, since these arrays are large
        new_d2 = dy * d2
        new_d3 = dy * d3
        if np.any(ddy):
            pairs = d1[:, c.I] * d1[:, c.J]
            pairs *= ddy
            new_d2 += pairs
            terms = a_i * d2[:, c.jk]
            terms += a_j * d2[:, c.ik]
            terms += a_k * d2[:, c.ij]
            terms *= ddy
            new_d3 += terms
        if np.any(dddy):
            terms = a_i * a_j
            terms *= a_k
            terms *= dddy
            new_d3 += terms
        return _JetVariable(y, dy * d1, new_d2, new_d3)

    def column(self, x: _JetVariable, i: int) -> _JetVariable:
        return _JetVariable(*(d[..., i : i + 1] for d in x))

    def multiply(self, x: _JetVariable, y: _JetVariable) -> _JetVariable:
        c = self.c
        v, w = x.value[:, None], y.value[:, None]
        triple_terms = sum(
            p[:, single] * q[:, pair]
            for single, pair in ((c.i, c.jk), (c.j, c.ik), (c.k, c.ij))
            for p, q in ((x.d1, y.d2), (y.d1, x.d2))
        )
        return _JetVariable(
            x.value * y.value,
            x.d1 * w + y.d1 * v,
            x.d2 * w
            + y.d2 * v
            + x.d1[:, c.I] * y.d1[:, c.J]
            + y.d1[:, c.I] * x.d1[:, c.J],
            x.d3 * w + y.d3 * v + triple_terms,
        )

    def add(self, *terms: _JetVariable) -> _JetVariable:
        return _JetVariable(*[sum(parts) for parts in zip(*terms)])


class _Pair(NamedTuple):
    """
    A variable of `_TangentSweep`: its value p and slopes by the active inputs X, and its change t along a direction V,
    with the slopes of t by X. (Those of t by V are the slopes of p, since t = J(X) V.)
    """

    value: np.ndarray
    slopes: np.ndarray
    index: int
    t: np.ndarray
    t_slopes: np.ndarray
    t_index: int


class _Slopes(_Sweep):
    """The computation of `_Sweep`, without recording its steps: for values and slopes only, which is faster."""

    def _add(self, value, slopes, pull_back=None, curvatures=()) -> _Variable:
        return _Variable(value, slopes, -1)


class _TangentSweep(_Sweep):
    """
    The computation of `_Sweep`, with a twin of each step for its change along a direction V of the inputs. So its result
    is J(X) V, the derivatives of the outputs along V, with its slopes by X and V, and the Hessian of its sum with weights:
    from the third derivatives of the outputs, but only along V. This is what the derivatives of a block with directions
    need, such as in the Hessian of a problem that constrains a stability derivative.

    The curvatures of its steps are terms c * (dx * dy + dy * dx), where dx and dy are pairs of slopes by X and by V (or
    None, for zero). The slopes of p by V are zero, and those of t by V are the slopes of p by X. So t, the derivative of
    p along V, is these slopes times V: this saves t's own products with the weights.
    """

    def __init__(self, direction: np.ndarray, plain_variables: list | None = None):
        super().__init__()
        self.direction = direction  # V along the active inputs [point, active]
        # The variables of the same computation by `_Sweep`, which are the values p and their slopes, in order
        self._plain = None if plain_variables is None else iter(plain_variables)

    def _p(self, compute):
        """Return the value and the slopes of the next p: those of `_Sweep`, if given, or else computed."""
        if self._plain is None:
            return compute()
        variable = next(self._plain)
        return variable.value, variable.slopes

    def _pair(
        self,
        p,
        p_slopes,
        p_pull_back,
        p_curvatures,
        t_slopes,
        t_pull_back,
        t_curvatures,
    ):
        p_var = self._add(p, p_slopes, p_pull_back, p_curvatures)
        t = sum(
            v[:, None] * slopes
            for v, slopes in zip(self.direction.T, p_slopes.transpose(1, 0, 2))
        )
        t_var = self._add(
            t, t_slopes, t_pull_back, t_curvatures
        )  # The change comes last
        return _Pair(p, p_slopes, p_var.index, t, t_slopes, t_var.index)

    @staticmethod
    def _of_p(x: _Pair):
        return x.slopes, None

    @staticmethod
    def _of_t(x: _Pair):
        return x.t_slopes, x.slopes

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _Pair:
        none = lambda g, times: []
        value, slopes = self._p(lambda: (value, slopes))
        return self._pair(value, slopes, none, (), np.zeros_like(slopes), none, ())

    def linear(self, x: _Pair, W: np.ndarray, b=0.0) -> _Pair:
        i, ti = x.index, x.t_index
        p, p_slopes = self._p(
            lambda: (_multiply(x.value, W) + b, _multiply(x.slopes, W))
        )
        return self._pair(
            p,
            p_slopes,
            lambda g, times: [(i, _multiply(g, W.T))],
            (),
            _multiply(x.t_slopes, W),
            lambda g, times: [(ti, _multiply(g, W.T))],
            (),
        )

    def elementwise(self, x: _Pair, y, dy, ddy, dddy=0.0) -> _Pair:
        shape = np.shape(x.value)
        dy, ddy, dddy = (np.broadcast_to(f, shape) for f in (dy, ddy, dddy))
        i, ti, t = x.index, x.t_index, x.t
        P, T = self._of_p(x), self._of_t(x)
        # t' = f'(p) t, so dt' = f'' t dp + f' dt
        p, p_slopes = self._p(lambda: (y, x.slopes * dy[:, None]))
        return self._pair(
            p,
            p_slopes,
            lambda g, times: [(i, times(g, dy))],
            [(0.5 * ddy, P, P)],
            dy[:, None] * x.t_slopes + (ddy * t)[:, None] * x.slopes,
            lambda g, times: [(i, times(times(g, ddy), t)), (ti, times(g, dy))],
            [(0.5 * dddy * t, P, P), (ddy, T, P)],
        )

    def column(self, x: _Pair, i: int) -> _Pair:
        row = np.eye(x.value.shape[1])[i : i + 1]
        p, p_slopes = self._p(
            lambda: (x.value[:, i : i + 1], x.slopes[:, :, i : i + 1])
        )
        return self._pair(
            p,
            p_slopes,
            lambda g, times: [(x.index, g * row)],
            (),
            x.t_slopes[:, :, i : i + 1],
            lambda g, times: [(x.t_index, g * row)],
            (),
        )

    def multiply(self, x: _Pair, y: _Pair) -> _Pair:
        xv, yv, xt, yt = x.value, y.value, x.t, y.t
        Px, Py, Tx, Ty = self._of_p(x), self._of_p(y), self._of_t(x), self._of_t(y)
        p, p_slopes = self._p(
            lambda: (xv * yv, x.slopes * yv[:, None] + y.slopes * xv[:, None])
        )
        return self._pair(
            p,
            p_slopes,
            lambda g, times: [(x.index, times(g, yv)), (y.index, times(g, xv))],
            [(1.0, Px, Py)],
            x.t_slopes * yv[:, None]
            + y.slopes * xt[:, None]
            + x.slopes * yt[:, None]
            + y.t_slopes * xv[:, None],
            lambda g, times: [
                (x.t_index, times(g, yv)),
                (y.index, times(g, xt)),
                (x.index, times(g, yt)),
                (y.t_index, times(g, xv)),
            ],
            [(1.0, Tx, Py), (1.0, Px, Ty)],
        )

    def add(self, *terms: _Pair) -> _Pair:
        indices, t_indices = [x.index for x in terms], [x.t_index for x in terms]
        p, p_slopes = self._p(
            lambda: (sum(x.value for x in terms), sum(x.slopes for x in terms))
        )
        return self._pair(
            p,
            p_slopes,
            lambda g, times: [(i, g) for i in indices],
            (),
            sum(x.t_slopes for x in terms),
            lambda g, times: [(i, g) for i in t_indices],
            (),
        )

    def _hessian(self, g: np.ndarray, times) -> np.ndarray:
        """
        Return the Hessian [point, input, input] of the sum of g times the last variable, by X and then by V. It is linear
        in V, so its part by V and V is zero, and that by V and X is the transpose of that by X and V.
        """
        sensitivities = [0.0] * (len(self.steps) - 1) + [g]
        by_X = by_X_and_V = 0.0
        for pull_back, curvatures in reversed(self.steps):
            g = sensitivities.pop()
            if type(g) is float:  # Nothing depends on this step
                continue
            for i, g_i in pull_back(g, times):
                sensitivities[i] = sensitivities[i] + g_i
            for c, (dx, dx_V), (dy, dy_V) in curvatures:
                w = times(g, c)[:, None]
                wdx = w * dx
                term = np.vecdot(wdx[:, :, None], dy[:, None])
                by_X = by_X + term + term.transpose(0, 2, 1)
                if dy_V is not None:
                    by_X_and_V = by_X_and_V + np.vecdot(wdx[:, :, None], dy_V[:, None])
                if dx_V is not None:
                    wdy = w * dy
                    by_X_and_V = by_X_and_V + np.vecdot(wdy[:, :, None], dx_V[:, None])
        n, a = by_X.shape[:2]
        H = np.zeros((n, 2 * a, 2 * a))
        H[:, :a, :a] = by_X
        H[:, :a, a:] = by_X_and_V
        H[:, a:, :a] = np.transpose(by_X_and_V, (0, 2, 1))
        return H


def _run_tangent(
    Z: bytes, n: int, model_size: str, active: tuple, D: bytes
) -> tuple[_Variable, _Sweep]:
    """
    `_run()` of J(X) V, for inputs Z = [X, V] [point, 2 * N_COLUMNS]: its value, its slopes along the `active` columns of Z
    (those of X, and then the same ones of V), and the sweep of `_TangentSweep`.
    """
    m = _load_matrices(model_size)
    Z = np.frombuffer(Z).reshape(2 * N_COLUMNS, n)
    X, active_of_X = np.ascontiguousarray(Z[:N_COLUMNS]), active[: len(active) // 2]
    V = Z[N_COLUMNS:].T[
        :, list(active_of_X)
    ]  # Only along the active inputs, as the block's changes
    # The values and slopes are those of NeuralFoil's own run at X, which the block usually has already
    _, plain = newest_runs.get(
        X.tobytes(), n, model_size, active_of_X, D, needs_sweep=True
    )
    recorder = functools.partial(_TangentSweep, V, plain.variables)
    outputs, sweep = _run(X.tobytes(), n, model_size, active_of_X, D, recorder)
    slopes = np.concatenate([outputs.t_slopes, outputs.slopes], axis=1)
    return _Variable(outputs.t, slopes, outputs.t_index), sweep


def _n_columns(model_size) -> int:
    """The columns of the inputs of a block: of NeuralFoil, or of `_run_tangent()`, whose `model_size` is a tuple."""
    return 2 * N_COLUMNS if isinstance(model_size, tuple) else N_COLUMNS


@functools.cache
def _load_matrices(model_size: str) -> SimpleNamespace:
    """Return the matrices of `_run()`, for `_Sweep.linear()`."""
    from neuralfoil import _core, _spec
    from neuralfoil.main import _load_model

    from aerosandbox.geometry.airfoil.kulfan_airfoil import _kulfan_mode_shapes

    m = SimpleNamespace()
    model = _load_model(model_size)
    n_latent, offset = _spec.N_INPUTS, model.distribution["confidence_distance_offset"]

    ### From the inputs to those of NeuralFoil, before taking functions of the angle of attack and the Reynolds number.
    # Of the angle of attack, there is one more function, the sine. NeuralFoil's own Mach number stays zero.
    m.select = np.zeros((N_INPUTS, n_latent + 1))
    m.select[range(18), range(18)] = 1
    m.select[18, [18, 19, 20, 26]] = np.pi / 180
    m.select[[19, 20, 21, 22], [21, 23, 24, 25]] = 1
    m.select[range(23, 31), range(8)] = m.select[range(23, 31), range(8, 16)] = 1
    m.select[31, 16] = 1

    ### From there to the scaled inputs of NeuralFoil
    scale, shift = np.eye(n_latent + 1, n_latent), np.zeros(n_latent)
    scale[17, 17] = _spec.TE_THICKNESS_SCALE
    scale[21, 21], shift[21] = 1 / _spec.LN_RE_SCALE, -_spec.LN_RE_CENTER
    scale[23, 23], shift[23] = 1 / _spec.N_CRIT_SCALE, -_spec.N_CRIT_CENTER
    shift = shift @ scale[:-1]
    # The limits of the trailing-edge thickness, `n_crit` and the forced transitions, in these scaled units, as in
    # `neuralfoil._core.encode_inputs()`
    m.limited = [17, 23, 24, 25]
    m.limit_scale, m.limit_shift = scale[m.limited, m.limited], shift[m.limited]
    xtr_lower, xtr_upper = _core.XTR_LIMITS
    m.limits = np.array(
        [
            [0.0, _core.N_CRIT_LIMIT, xtr_lower, xtr_lower],
            [np.inf, np.inf, xtr_upper, xtr_upper],
        ]
    )
    m.limit_width = _core.LIMIT_WIDTH

    ### The network. Its first half takes the airfoil, and its second half the same airfoil upside down.
    layers = [(W.T.astype(float), np.tile(b, 2)) for W, b in model.layers]
    (W, b), *m.hidden, (W_out, b_out) = layers
    flip = _spec.INPUT_FLIP
    W = np.hstack([W, W[flip.indices] * flip.signs[:, None]])
    m.first = scale @ W, shift @ W + b
    flip, b_out = _spec.OUTPUT_FLIP, b_out[: _spec.N_OUTPUTS].astype(float)
    W_out = np.vstack([W_out, W_out[:, flip.indices] * flip.signs]) / 2
    b_out = (b_out + b_out[flip.indices] * flip.signs) / 2

    ### Its outputs: velocities at the stations, and scalars, which this scales as in `neuralfoil._core.decode_outputs()`
    ue = np.r_[
        _spec.OUTPUT_SLICES["boundary_layer", "upper", "ue_over_vinf"],
        _spec.OUTPUT_SLICES["boundary_layer", "lower", "ue_over_vinf"],
    ]
    m.ue = W_out[:, ue], b_out[ue]
    scales = [0.5, 1 / _spec.CL_SCALE, _spec.LN_CD_SCALE, 1 / _spec.CM_SCALE, 1, 1]
    decode = np.diag(scales) @ np.eye(6, N_OUTPUTS)
    b_out = b_out[:6] - [offset / (2 * n_latent), 0, _spec.LN_CD_SHIFT, 0, 0, 0]
    m.scalars = W_out[:, :6] @ decode, b_out @ decode

    ### The confidence is lower for inputs that are far from the training data
    W = model.distribution["confidence_input_whitener_scaled"].T
    mean = model.distribution["confidence_mean_inputs_scaled"]
    m.whitener = scale @ W, (shift - mean) @ W
    m.distance = np.ones((n_latent, 1)) * decode[:1] / (-2 * n_latent)

    ### And for airfoils whose sides cross, see `neuralfoil._core.crossing_factor()`: the local thicknesses at the points
    # NeuralFoil checks, one per column of its matrix, plus a tolerance, and the sum of the terms of those below zero
    m.thickness = scale @ _core.THICKNESS_MATRIX, shift @ _core.THICKNESS_MATRIX
    m.crossing_tolerance = _core.CROSSING_TOLERANCE
    m.crossing_onset, m.crossing_scale = _core.CROSSING_ONSET, _core.CROSSING_SCALE
    m.crossing = np.ones((_core.THICKNESS_MATRIX.shape[1], 1))

    ### Heights of the stations of the upper side and of those of the lower side across the freestream, from the chord line
    # to the outside: shape * cos(alpha) -+ x_c * sin(alpha). All are divided by the softness of the maximum.
    x_c, modes = _spec.BL_X_POINTS, _kulfan_mode_shapes(_spec.BL_X_POINTS).T
    m.shape, m.cos, m.sin = np.zeros((3, n_latent + 1, 64))
    m.shape[:8, :32], m.shape[8:16, 32:] = modes[:8], -modes[:8]
    m.shape[16] = np.r_[modes[8], -modes[8]]
    m.shape[17] = np.r_[x_c, x_c] / 2
    m.cos[19] = 1 / 0.0005
    m.sin[26] = np.r_[-x_c, x_c] / 0.0005

    m.confidence = np.eye(N_OUTPUTS, 1)
    m.Cpmin, m.Cp_crest = -0.01 * np.eye(N_OUTPUTS)[6:, None]
    return m


def _limits(z: np.ndarray, limits: np.ndarray, width: float, inside: bool) -> tuple:
    """
    Return each column of z limited by `neuralfoil._core.limit()` between the `limits` [lower or upper, column] (inf for
    none), where it is unchanged, and the first three derivatives of the result. With u = z - lower, or upper - z, a cubic p(u) joins
    the limit to z within `width`: outside the limit, p = u (u + width)^2 / width^2 for -width <= u < 0, which keeps valid
    values exact, or inside it, p = u^2 (2 / width - u / width^2) for 0 <= u < width. NaN counts as in the cubic, as
    in CasADi's graph. The two limits of a column are far apart, so at most one of them acts. The limited values are
    taken from the limits themselves, so that values far beyond one don't lose their digits.
    """
    w, sign = width, np.array([1.0, -1.0])[:, None, None]
    u = sign * (z - limits[:, None])
    if inside:
        is_unchanged, is_limit = u >= w, u < 0
        v = np.clip(u, 0.0, w)
        p, d1, d2, d3 = (
            v**2 * (2 / w - v / w**2),
            v * (4 / w - 3 * v / w**2),
            4 / w - 6 * v / w**2,
            -6 / w**2,
        )
    else:
        is_unchanged, is_limit = u >= 0, u < -w
        v = np.clip(u, -w, 0.0)
        p, d1, d2, d3 = (
            v * (v + w) ** 2 / w**2,
            (v + w) * (3 * v + w) / w**2,
            (6 * v + 4 * w) / w**2,
            6 / w**2,
        )
    is_cubic = ~(is_unchanged | is_limit)
    limited = limits[:, None] + sign * p
    value = np.where(is_unchanged[0], limited[1], limited[0])
    d1 = np.where(is_unchanged, 1.0, d1)
    d2, d3 = np.where(is_cubic, sign * d2, 0.0), np.where(is_cubic, d3, 0.0)
    unchanged = is_unchanged[0] & is_unchanged[1]
    return value, unchanged, d1[0] + d1[1] - 1, d2.sum(axis=0), d3.sum(axis=0)


def _run(
    X: bytes, n: int, model_size: str, active: tuple, D: bytes, recorder: type = _Sweep
) -> tuple[_Variable, _Sweep]:
    """
    Evaluate NeuralFoil for n points, with the slopes along the `active` ones of the input columns. See `N_COLUMNS`. With
    `recorder=_Jet`, the result has all derivatives up to the third order along these.
    """
    if isinstance(model_size, tuple):  # J(X) V, see `_run_tangent()`
        return _run_tangent(X, n, model_size[0], active, D)
    m = _load_matrices(model_size)
    X = np.frombuffer(X).reshape(N_COLUMNS, n).T
    D = np.frombuffer(D).reshape(n, N_INPUTS) if D else np.zeros((n, N_INPUTS))
    s = recorder()

    ### Encode the inputs, as in `neuralfoil._core.encode_inputs()`
    x = _multiply(X[:, :N_INPUTS] + X[:, N_INPUTS:] * D, m.select)
    y, dy, ddy, dddy = x.copy(), np.ones_like(x), np.zeros_like(x), np.zeros_like(x)
    a, Re = x[:, 18], x[:, 21]
    sin, cos, sin_2a, cos_2a = np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)
    y[:, 18], dy[:, 18], ddy[:, 18], dddy[:, 18] = (
        sin_2a,
        2 * cos_2a,
        -4 * sin_2a,
        -8 * cos_2a,
    )
    y[:, 19], dy[:, 19], ddy[:, 19], dddy[:, 19] = cos, -sin, -cos, sin
    y[:, 20], dy[:, 20], ddy[:, 20], dddy[:, 20] = (
        sin**2,
        sin_2a,
        2 * cos_2a,
        -4 * sin_2a,
    )
    y[:, 21], dy[:, 21], ddy[:, 21], dddy[:, 21] = (
        np.log(Re),
        1 / Re,
        -1 / Re**2,
        2 / Re**3,
    )
    y[:, 26], dy[:, 26], ddy[:, 26], dddy[:, 26] = sin, cos, -sin, -cos
    # Beyond the limits of the trailing-edge thickness, `n_crit` and the forced transitions, NeuralFoil takes the limit,
    # joined to the valid values by a cubic with continuous slopes, see `neuralfoil._core.limit()`. Valid values stay exact.
    a, columns = m.limit_scale, m.limited
    value, unchanged, d1, d2, d3 = _limits(
        a * x[:, columns] + m.limit_shift, m.limits, m.limit_width, inside=False
    )
    y[:, columns] = np.where(unchanged, x[:, columns], (value - m.limit_shift) / a)
    dy[:, columns], ddy[:, columns], dddy[:, columns] = d1, a * d2, a**2 * d3
    directions = np.concatenate(
        [np.repeat(np.eye(N_INPUTS)[None], n, axis=0), D[:, None]], axis=1
    )
    slopes = directions[:, list(active)] @ m.select
    unlimited = s.input(x, slopes)
    x = s.elementwise(unlimited, y, dy, ddy, dddy)

    ### The network, as in `neuralfoil._core.hidden_layers()`
    h = branch = s.squareplus(s.linear(x, *m.first))
    for i in range(0, len(m.hidden), 2):
        if i > 0:
            branch = s.squareplus(h)
        branch = s.squareplus(s.linear(branch, *m.hidden[i]))
        h = s.add(h, s.linear(branch, *m.hidden[i + 1]))

    ### The factor of the confidence where the sides of the airfoil cross. Where no point has a local thickness below zero,
    # the factor is exactly 1, and all its derivatives up to the third are exactly 0, so this leaves it out: the results
    # are the same to the last bit, but take less time. The tangent sweeps repeat this run at the same inputs, so they
    # make the same choice.
    W, b = m.thickness
    is_crossing = np.any(_multiply(x.value, W) + b < 0)
    if is_crossing:
        # The crossings u beyond the tolerance count as u^2 exp(-a / u), whose derivatives by the thickness are those by
        # u, with the sign of their order. Below a / 600, these terms are under exp(-600), and 0 here.
        thickness = s.linear(x, W, b + m.crossing_tolerance)
        a, u = m.crossing_onset, -thickness.value
        counts = u > a / 600
        u = np.where(counts, u, 1.0)  # A safe value where unused
        exp, v = np.where(counts, np.exp(-a / u), 0.0), a / u
        terms = s.elementwise(
            thickness,
            exp * u**2,
            -exp * (2 * u + a),
            exp * (2 + 2 * v + v**2),
            -exp * v**3 / u,
        )
        # The factor is 1 / (1 + E / scale^2), for their sum E
        e = s.linear(terms, m.crossing)
        s2 = m.crossing_scale**2
        f = 1 / (1 + e.value / s2)
        factor_minus_one = s.elementwise(
            e, f - 1, -(f**2) / s2, 2 * f**3 / s2**2, -6 * f**4 / s2**3
        )

    ### Pressure coefficients at the stations, and their mean at the crest of each side, see `_get_Cp_at_crest()`.
    # That takes the trailing-edge thickness as it is given.
    Cp = s.linear(s.square(s.linear(h, *m.ue)), -np.eye(64), 1.0)
    height = s.add(
        s.multiply(s.linear(unlimited, m.shape), s.linear(x, m.cos)),
        s.linear(x, m.sin),
    )
    crest = s.linear(s.log_sum_exp(height, 32), -np.ones((1, 32)))
    weight = s.exp(s.add(height, crest))
    Cp_crests = s.linear(s.multiply(weight, Cp), np.ones((32, 1)))

    ### Collect the outputs, with soft minima of the pressures
    outputs = s.add(
        s.linear(h, *m.scalars),
        s.linear(s.square(s.linear(x, *m.whitener)), m.distance),
        s.linear(s.log_sum_exp(s.linear(Cp, np.eye(64) / -0.01), 64), m.Cpmin),
        s.linear(s.log_sum_exp(s.linear(Cp_crests, np.eye(2) / -0.01), 2), m.Cp_crest),
    )
    x = outputs.value
    y, dy, ddy, dddy = x.copy(), np.ones_like(x), np.zeros_like(x), np.zeros_like(x)
    tanh = np.tanh(x[:, 0])
    y[:, 0], dy[:, 0] = (1 + tanh) / 2, (1 - tanh**2) / 2
    ddy[:, 0] = -tanh * (1 - tanh**2)
    dddy[:, 0] = -(1 - tanh**2) * (1 - 3 * tanh**2)
    y[:, 2] = dy[:, 2] = ddy[:, 2] = dddy[:, 2] = np.exp(x[:, 2])
    # The transitions, within 0 and 1
    value, unchanged, dy[:, 4:6], ddy[:, 4:6], dddy[:, 4:6] = _limits(
        x[:, 4:6], np.array([[0.0], [1.0]]), m.limit_width, inside=True
    )
    y[:, 4:6] = np.where(unchanged, x[:, 4:6], value)
    outputs = s.elementwise(outputs, y, dy, ddy, dddy)
    if (
        is_crossing
    ):  # The confidence times the factor, as the change of the confidence by it
        confidence = s.column(outputs, 0)
        change = s.multiply(confidence, factor_minus_one)
        outputs = s.add(outputs, s.linear(change, m.confidence.T))
    return outputs, s


def _tensors(X: bytes, n: int, model_size: str, active: tuple, D: bytes) -> tuple:
    """The outputs [point, output] and their derivatives [point, input, ..., input, output] up to the third order."""
    (Y, D1, D2, D3), s = _run(X, n, model_size, active, D, recorder=_Jet)
    return Y, D1, D2[:, s.c.pair], D3[:, s.c.triple]


class _NewestRuns(threading.local):
    """Results of `_run()` for its arguments, from the oldest to the newest. Each thread has its own."""

    def __init__(self):
        self.results = {}
        self.tensors = {}  # Of `_tensors()`, for their arguments. Only the last few.

    def get(self, *key, needs_sweep=False) -> tuple[_Variable, _Sweep | None]:
        """
        Run, or reuse results: the optimizer asks for values, Jacobian and Hessian at the same inputs, one by one.

        A run that is repeated for its sweep keeps its place among the older ones, so it loses the sweep first.
        """
        results = self.results
        if key not in results or (needs_sweep and results[key][1] is None):
            self._free_memory()
            results[key] = _run(*key)
        return results[key]

    def _free_memory(self):
        """Keep the newest sweeps, up to 500 MB. Older runs keep only their small values and slopes, up to 400 runs."""
        results = self.results
        if len(results) >= 400:
            del results[next(iter(results))]
        nbytes = 0
        for key, (outputs, sweep) in reversed(list(results.items())):
            nbytes += sweep.nbytes if sweep else 0
            if nbytes > 5e8:
                results[key] = outputs, None


newest_runs = _NewestRuns()
_blocks = {}


def _get_block(*args) -> "_Block":
    """Return a block, a new one if necessary. CasADi needs these to stay alive, so all problems share them."""
    if args not in _blocks:
        _blocks.setdefault(args, _Block(*args))
    return _blocks[args]


class _Block(cas.Callback):
    """
    NeuralFoil for n points as a function of CasADi: the outputs Y for the inputs X, both [point, entry].

    Or, for weights g [point, output], the gradient by X of the sum of g * Y. Or, for either of these, its changes along
    some directions dX (and dg). From these, CasADi gets the Jacobian and the Hessian of an optimization problem.
    """

    def __init__(
        self, name, is_gradient: bool, n_directions: int, n, model_size, active, D
    ):
        super().__init__()
        self.is_gradient, self.n_directions = is_gradient, n_directions
        self.key = n, model_size, active, D
        self.n_columns = _n_columns(model_size)

        # CasADi also passes the result to its derivatives. They don't need it, so its sparsity is empty there.
        X = cas.Sparsity.dense(n, self.n_columns)
        Y = cas.Sparsity.dense(n, N_OUTPUTS)
        no_X, no_Y = cas.Sparsity(*X.shape), cas.Sparsity(*Y.shape)
        inputs, output, no_output = [X], Y, no_Y
        if is_gradient:
            inputs, output, no_output = [X, no_Y, Y], X, no_X
        if n_directions > 0:
            changes = [cas.repmat(s, 1, n_directions) for s in inputs]
            inputs = [*inputs, no_output, *changes]
            output = cas.repmat(output, 1, n_directions)
        self._inputs, self._output = inputs, output
        self.construct(name)

    has_forward = has_jac_sparsity = has_eval_buffer = lambda self, *args: True

    def has_reverse(self, nadj):
        return nadj == 1 or self.is_gradient or self.n_directions > 0

    def get_n_in(self):
        return len(self._inputs)

    def get_sparsity_in(self, i):
        return self._inputs[i]

    def get_sparsity_out(self, i):
        return self._output

    def get_jac_sparsity(self, oind, iind, symmetric):
        """Return which outputs depend on which inputs. The points do not depend on each other."""
        if self.n_directions > 0:
            return self._graph.jac_sparsity(oind, iind)
        n, _, active, _ = self.key
        X, Y = cas.DM(1, self.n_columns), cas.DM.ones(1, N_OUTPUTS)
        X[0, list(active)] = 1
        output, input = X if self.is_gradient else Y, (X, 0 * X, Y)[iind]
        return cas.kron(cas.sparsify(output.T @ input), cas.DM.eye(n)).sparsity()

    def get_forward(self, nfwd, name, inames, onames, opts):
        if self.n_directions > 0:
            return self._graph.forward(nfwd)
        return _get_block(name, self.is_gradient, nfwd, *self.key)

    def get_reverse(self, nadj, name, inames, onames, opts):
        if self.n_directions > 0:
            return self._graph.reverse(nadj)
        if not self.is_gradient:
            return _get_block(name, True, 0, *self.key)

        # Second derivatives are symmetric, so these are changes along directions again: of the gradient and of the values
        forward = self.forward(nadj)
        inputs = [cas.MX.sym("x", forward.sparsity_in(i)) for i in range(5)]
        X, _, g, _, dX = inputs
        values = _get_block("neuralfoil", False, 0, *self.key)
        dY = values.forward(nadj)(X, 0, dX)
        results = [forward(X, 0, g, 0, dX, 0, 0), cas.MX(*dY.shape), dY]
        return cas.Function(name, inputs, results)

    @functools.cached_property
    def _graph(self) -> cas.Function:
        """
        The same function as a graph of CasADi, for the still higher derivatives.

        These are rare: they occur if the objective or a constraint contains a derivative, such as a stability derivative.
        Up to the third, the tensors of `_Tensor` give them, or else, for many active inputs, NeuralFoil's own graph.
        """
        from aerosandbox.geometry.airfoil.kulfan_airfoil import _evaluate_neuralfoil

        n, model_size, active, D = self.key
        inputs = [cas.MX.sym("x", s) for s in self._inputs]
        if not self.is_gradient and not isinstance(model_size, tuple):
            # Changes along directions: J(X) dX for each, whose derivatives `_run_tangent()` gives
            X, _, dX = inputs
            tangent = _get_block(
                "neuralfoil_tangent",
                False,
                0,
                n,
                (model_size, "tangent"),
                active + tuple(N_COLUMNS + i for i in active),
                D,
            )
            result = cas.horzcat(
                *[
                    tangent(cas.horzcat(X, dX[:, i * N_COLUMNS : (i + 1) * N_COLUMNS]))
                    for i in range(self.n_directions)
                ]
            )
            return cas.Function(self.name(), inputs, [cas.densify(result)])
        if isinstance(
            model_size, tuple
        ):  # J(X) V, from the block of NeuralFoil with one direction
            values = _get_block(
                "neuralfoil", False, 1, n, model_size[0], active[: len(active) // 2], D
            )
            Z = inputs[0]
            f = cas.Function(
                "values",
                inputs[:1],
                [values(Z[:, :N_COLUMNS], 0, Z[:, N_COLUMNS:])],
            )
        elif len(active) <= _MAX_ACTIVE_FOR_TENSORS:
            f = cas.Function(
                "values", inputs[:1], [_get_tensor(0, *self.key)(inputs[0])]
            )
        else:
            columns = [cas.MX.sym("x", n) for _ in range(N_COLUMNS)]
            D = np.frombuffer(D).reshape(n, N_INPUTS) if D else np.zeros((n, N_INPUTS))
            aero = _evaluate_neuralfoil(
                [columns[i] + columns[-1] * D[:, i] for i in range(N_INPUTS)],
                model_size,
            )
            Y = cas.horzcat(*[aero[key] for key in OUTPUTS])
            is_active = [i in active for i in range(N_COLUMNS)]
            f = cas.Function("values", columns, [Y], {"is_diff_in": is_active})
            f = cas.Function("values", inputs[:1], [f(*cas.horzsplit(inputs[0]))])
        f = f.reverse(1) if self.is_gradient else f
        result = f.forward(self.n_directions)(*inputs)
        return cas.Function(self.name(), inputs, [cas.densify(result)])

    def eval_buffer(self, arg, res):
        """Read the inputs and write the result in the memory of CasADi, where matrices are stored column by column."""
        n, _, active, _ = self.key
        active, N_COLUMNS = list(active), self.n_columns

        def read(i, n_columns):
            return np.frombuffer(arg[i]).reshape(-1, n_columns, n)

        with np.errstate(all="ignore"):  # The optimizer may try inputs that give NaN
            needs_sweep = self.is_gradient and self.n_directions > 0
            (Y, J, _), sweep = newest_runs.get(
                bytes(arg[0]), *self.key, needs_sweep=needs_sweep
            )
            if self.is_gradient:
                g = read(2, N_OUTPUTS)
                result = np.zeros((max(self.n_directions, 1), N_COLUMNS, n))
                if self.n_directions > 0:
                    H, dX = sweep.hessian(g[0].T), read(4, N_COLUMNS)[:, active]
                    result[:, active] = np.einsum("nij,djn->din", H, dX)
                    g = read(6, N_OUTPUTS)  # From here on, the changes of g
                Jg = np.einsum("nio,don->din", J, g)
                # If NaN, then without the outputs whose sensitivity is 0, see `_Sweep.hessian()`
                if np.isnan(Jg).any():
                    J = np.where(g.transpose(0, 2, 1)[:, :, None] == 0, 0.0, J)
                    Jg = np.einsum("dnio,don->din", J, g)
                result[:, active] += Jg
            elif self.n_directions > 0:
                dX = read(2, N_COLUMNS)[:, active]
                result = np.einsum("nio,din->don", J, dX)
                # If NaN, then without the inputs whose change is 0, as for the outputs in the gradient
                if np.isnan(result).any():
                    J = np.where(dX.transpose(0, 2, 1)[:, :, :, None] == 0, 0.0, J)
                    result = np.einsum("dnio,din->don", J, dX)
            else:
                result = Y.T
        np.frombuffer(res[0])[:] = result.ravel()
        return 0


# With more active inputs, the tensors of third derivatives grow large, and NeuralFoil's own graph does better
_MAX_ACTIVE_FOR_TENSORS = 6
_tensor_blocks = {}


def _get_tensor(order: int, n, model_size, active, D) -> "_Tensor":
    """Return a `_Tensor`, a new one if necessary. Like the blocks, they stay alive."""
    key = order, n, model_size, active, D
    if key not in _tensor_blocks:
        _tensor_blocks[key] = _Tensor(f"neuralfoil_d{order}", *key)
    return _tensor_blocks[key]


class _Tensor(cas.Callback):
    """
    The derivatives of order k of NeuralFoil, along its active inputs: [point, active input, ..., active input, output], for
    inputs X [point, input], as a matrix [point, entry] of CasADi. Their own derivatives are those of order k + 1, multiplied
    with the changes of the inputs (forward) or with the sensitivities to the derivatives (reverse), so that CasADi gets
    third derivatives from NumPy, too.
    """

    def __init__(self, name, order: int, n, model_size, active, D):
        super().__init__()
        self.order, self.key = order, (n, model_size, active, D)
        self.width = len(active) ** order * N_OUTPUTS
        self.construct(name)

    has_eval_buffer = has_jac_sparsity = lambda self, *args: True

    def has_forward(self, nfwd):
        return self.order < 3

    def has_reverse(self, nadj):
        return self.order < 3

    def get_sparsity_in(self, i):
        return cas.Sparsity.dense(self.key[0], N_COLUMNS)

    def get_sparsity_out(self, i):
        return cas.Sparsity.dense(self.key[0], self.width)

    def get_jac_sparsity(self, oind, iind, symmetric):
        n, _, active, _ = self.key
        X = cas.DM(1, N_COLUMNS)
        X[0, list(active)] = 1
        return cas.kron(
            cas.sparsify(cas.DM.ones(self.width, 1) @ X), cas.DM.eye(n)
        ).sparsity()

    def _parts(self, X):
        """Return the next order at X, as one matrix [point, entry] for each active input along its first axis."""
        higher = _get_tensor(self.order + 1, *self.key)(X)
        return [
            higher[:, i * self.width : (i + 1) * self.width]
            for i in range(len(self.key[2]))
        ]

    def get_forward(self, nfwd, name, inames, onames, opts):
        n, _, active, _ = self.key
        X, dX = cas.MX.sym("x", n, N_COLUMNS), cas.MX.sym("dx", n, N_COLUMNS * nfwd)
        parts, changes = self._parts(X), []
        for j in range(nfwd):
            dX_j = dX[:, j * N_COLUMNS : (j + 1) * N_COLUMNS]
            changes.append(
                sum(
                    part * cas.repmat(dX_j[:, i], 1, self.width)
                    for part, i in zip(parts, active)
                )
            )
        Y = cas.MX.sym("y", cas.Sparsity(n, self.width))
        return cas.Function(name, [X, Y, dX], [cas.densify(cas.horzcat(*changes))])

    def get_reverse(self, nadj, name, inames, onames, opts):
        n, _, active, _ = self.key
        X = cas.MX.sym("x", n, N_COLUMNS)
        adjoint = cas.MX.sym("g", n, self.width * nadj)
        parts, sensitivities = self._parts(X), []
        for j in range(nadj):
            g = adjoint[:, j * self.width : (j + 1) * self.width]
            columns = dict(zip(active, (cas.sum2(part * g) for part in parts)))
            zero = cas.MX(n, 1)
            sensitivities += [columns.get(i, zero) for i in range(N_COLUMNS)]
        Y = cas.MX.sym("y", cas.Sparsity(n, self.width))
        return cas.Function(
            name, [X, Y, adjoint], [cas.densify(cas.horzcat(*sensitivities))]
        )

    def eval_buffer(self, arg, res):
        n, model_size, active, D = self.key
        key = bytes(arg[0]), n, model_size, active, D
        tensors = newest_runs.tensors
        if key not in tensors:
            if len(tensors) >= 8:
                del tensors[next(iter(tensors))]
            with np.errstate(all="ignore"):
                tensors[key] = _tensors(*key)
        np.frombuffer(res[0])[:] = np.reshape(
            tensors[key][self.order], (n, self.width)
        ).T.ravel()
        return 0


def is_in_optimization(inputs: list) -> bool:
    """
    Return whether these depend on variables or parameters of a `casadi.Opti`.

    Other graphs of CasADi do not get a block. So, users can still expand their own functions to SX, generate C code from
    them, and save them, all of which CasADi cannot do with a `casadi.Callback`.
    """
    return any(isinstance(x, cas.MX) for x in inputs) and any(
        re.match(r"opti\d+_", symbol.name())
        for symbol in cas.symvar(cas.veccat(*inputs))
    )


@functools.cache
def agrees_with_neuralfoil(model_size: str) -> bool:
    """
    Return whether the block gives the results of NeuralFoil, at a point where all inputs matter, at one beyond the
    limits of the inputs, at one within the smooth joins at the limits, and for an airfoil whose sides cross.

    The block copies parts of NeuralFoil that a later version can change. Then, optimizations use NeuralFoil's own graph.
    """
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _evaluate_neuralfoil

    weights, camber_weights = np.linspace(0.1, 0.3, 8), np.linspace(-0.02, 0.05, 9)
    inputs = [*weights, *(-0.4 * weights), 0.1, 0.005, 4, 3e5, 7, 0.4, 0.6]
    inputs = np.array([*inputs, *camber_weights])
    beyond, near_limits, crossing = inputs.copy(), inputs.copy(), inputs.copy()
    beyond[[17, 20, 21, 22]] = -0.001, -1, -0.1, 1.1
    # Within 0.01 of the limits, in NeuralFoil's scaled units: a trailing-edge thickness just below zero, and, for each
    # model size, an upper transition just behind the leading edge
    near_limits[[17, 18, 21, 22]] = -0.0001, 1, 0.008, 0.99
    # The lower side lies above the upper one from x/c 0.5 to 0.85, by up to 2.8% of the chord (from NeuralFoil's tests)
    crossing[:18] = [
        *(0.1518, 0.3294, -0.2472, 0.4964, -0.2469, 0.2826, -0.1394, 0.4847),
        *(-0.0271, 0.2600, -0.3761, 0.4851, -0.2461, 0.3181, 0.4988, -0.1359),
        *(-0.3709, 0.00087),
    ]
    inputs = np.stack([inputs, beyond, near_limits, crossing], axis=1)
    try:
        X = np.concatenate([inputs, np.zeros((1, 4))])  # No blend, see `N_COLUMNS`
        (Y, *_), _ = _run(X.tobytes(), 4, model_size, active=(), D=b"")
        aero = _evaluate_neuralfoil(list(inputs), model_size)
        return np.allclose(Y.T, [aero[key] for key in OUTPUTS], rtol=1e-9, atol=1e-9)
    except Exception:  # noqa: BLE001 - whatever a later version changes
        return False


def is_in_graph(expression: cas.MX) -> bool:
    """Return whether this contains NeuralFoil as a block."""
    f = cas.Function("f", cas.symvar(expression), [expression])
    return any("neuralfoil" in function.name() for function in f.find_functions())


def evaluate_neuralfoil_fast(
    inputs: list, model_size: str, fraction=0.0, directions: list | None = None
) -> dict[str, cas.MX]:
    """
    See `aerosandbox.geometry.airfoil.kulfan_airfoil._evaluate_neuralfoil()`. This gives only the `OUTPUTS`.

    The inputs of NeuralFoil are `inputs[i] + fraction * directions[i]`, where `directions` are numbers, for the first
    ones of the inputs.
    """
    inputs = [*inputs, fraction]
    n = max(cas.MX(x).numel() for x in inputs)
    X = cas.horzcat(*[cas.vec(x) * cas.DM.ones(n) for x in inputs])
    active = tuple(i for i, x in enumerate(inputs) if isinstance(x, cas.MX))
    D = np.zeros((n, N_INPUTS))
    for i, d in enumerate(directions or []):
        D[:, i] = d
    rows = range(0, n, N_POINTS)
    Y = cas.vertcat(
        *[
            _get_block(
                "neuralfoil",
                False,
                0,
                x.shape[0],
                model_size,
                active,
                D[i : i + N_POINTS].tobytes() if directions else b"",
            )(x)
            for i, x in zip(rows, cas.vertsplit(X, N_POINTS))
        ]
    )
    return dict(zip(OUTPUTS, cas.horzsplit(Y)))


def evaluate_neuralfoil_dual(inputs: list, model_size: str) -> dict:
    """
    `evaluate_neuralfoil_fast()` for arrays with derivatives (see `aerosandbox.numpy._dual`): the slopes of the block give
    those of its outputs.
    """
    from aerosandbox.numpy import _dual

    shape = np.broadcast_shapes(*(np.shape(_dual.values(x)) for x in inputs))
    n = max(int(np.prod(shape)), 1)
    k = _dual._n_directions(inputs)
    X = np.stack(
        [np.broadcast_to(_dual.values(x), shape).ravel() for x in inputs]
        + [np.zeros(n)]  # No blend, see `N_COLUMNS`
    )
    active = tuple(i for i, x in enumerate(inputs) if type(x) is _dual.Dual)
    tangents = np.stack(  # [direction, point, active input]
        [np.broadcast_to(inputs[i].tangent, (k, *shape)).reshape(k, n) for i in active],
        axis=-1,
    )
    Y, tangent = np.empty((n, N_OUTPUTS)), np.empty((k, n, N_OUTPUTS))
    for start in range(0, n, N_POINTS):
        rows = slice(start, start + N_POINTS)
        x = np.ascontiguousarray(X[:, rows])
        outputs, _ = _run(x.tobytes(), x.shape[1], model_size, active, b"", _Slopes)
        Y[rows] = outputs.value
        tangent[:, rows] = np.einsum("kpa,pao->kpo", tangents[:, rows], outputs.slopes)
    return {
        key: _dual.Dual(Y[:, i].reshape(shape), tangent[:, :, i].reshape(k, *shape))
        for i, key in enumerate(OUTPUTS)
    }
