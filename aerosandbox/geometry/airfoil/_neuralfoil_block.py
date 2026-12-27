"""
NeuralFoil as one block in the graph of an optimization, for speed.

CasADi evaluates large matrix products slowly, and most of the time of an optimization with NeuralFoil goes into these. So
`evaluate_neuralfoil_fast()` adds a single node to the graph (see `aerosandbox.optimization._block`), which computes values,
Jacobians and Hessians with NumPy. They equal those of the graph that NeuralFoil itself builds from CasADi variables.
"""

import functools
import re
from types import SimpleNamespace
from typing import NamedTuple

import casadi as cas
import numpy as np

import aerosandbox.numpy as anp
from aerosandbox.numpy._unsolved import Operation
from aerosandbox.optimization import _block

# The inputs and outputs of `aerosandbox.geometry.airfoil.kulfan_airfoil._evaluate_neuralfoil()`
N_INPUTS = 32
# The block has more input columns: a fraction f, and then directions D, numbers that f multiplies and adds to the inputs.
# A blend of two airfoils by a variable fraction is then one input, not 18, which makes its derivatives much faster.
N_COLUMNS = 2 * N_INPUTS + 1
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

    def _add(self, value, slopes, pull_back=None, curvatures=()) -> _Variable:
        """
        Record a step. `pull_back` turns sensitivities to its value into those to earlier variables, as pairs (index,
        sensitivity). Each curvature (c, dx, dy) stands for a term c * dx * dy of the second-order change of its value.
        """
        self.steps.append((pull_back, curvatures))
        self.nbytes += slopes.nbytes
        return _Variable(value, slopes, len(self.steps) - 1)

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _Variable:
        return self._add(value, slopes, lambda g: [])

    def linear(self, x: _Variable, W: np.ndarray, b=0.0) -> _Variable:
        """Return x @ W + b, or this for each part of x, see `_multiply()`."""
        i = x.index
        return self._add(
            _multiply(x.value, W) + b,
            _multiply(x.slopes, W),
            lambda g: [(i, _multiply(g, W.T))],
        )

    def elementwise(self, x: _Variable, y, dy, ddy, dddy=None) -> _Variable:
        """Return y, an elementwise function of x with the derivatives dy, ddy (and dddy, which `_Jet` needs)."""
        i = x.index
        return self._add(
            y,
            x.slopes * dy[:, None],
            lambda g: [(i, g * dy)],
            [(ddy, x.slopes, x.slopes)],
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
            lambda g: [(x.index, g * y.value), (y.index, g * x.value)],
            [(1.0, x.slopes, y.slopes), (1.0, y.slopes, x.slopes)],
        )

    def add(self, *terms: _Variable) -> _Variable:
        indices = [x.index for x in terms]
        return self._add(
            sum(x.value for x in terms),
            sum(x.slopes for x in terms),
            lambda g: [(i, g) for i in indices],
        )

    def hessian(self, g: np.ndarray) -> np.ndarray:
        """Return the Hessian [point, input, input] of the sum of g times the last variable."""
        sensitivities = [0.0] * (len(self.steps) - 1) + [g]
        H = 0.0
        for pull_back, curvatures in reversed(self.steps):
            g = sensitivities.pop()
            for i, g_i in pull_back(g):
                sensitivities[i] = sensitivities[i] + g_i
            for c, dx, dy in curvatures:
                H = H + np.vecdot(((g * c)[:, None] * dx)[:, :, None], dy[:, None])
        return H


class _JetVariable(NamedTuple):
    """
    Values [point, entry] in a `_Jet`, with their derivatives of order 1 to 3 along the active inputs: [input, point, entry],
    and then [combination, point, entry], for each combination of inputs in `_combinations()` (the others are the same).
    The derivatives lead, so that each one is a contiguous block of memory.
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
    # For each triple, how often it takes the product of each first derivative with each second one, [triple, input * pair],
    # and of each pair of first ones with a third, [triple, pair * input]
    P = len(pairs)
    c.singles_and_pairs, c.pairs_and_singles = np.zeros((2, len(triples), a * P))
    for t, (i, j, k) in enumerate(triples):
        for single, pair in ((i, c.jk[t]), (j, c.ik[t]), (k, c.ij[t])):
            c.singles_and_pairs[t, single * P + pair] += 1
        c.pairs_and_singles[t, c.ij[t] * a + k] = 1
    return c


class _Jet(_Sweep):
    """
    The computation of `_Sweep`, but with all derivatives up to the third order along the active inputs, which CasADi needs
    for problems that constrain a derivative, such as a stability derivative. Each variable carries them, see `_JetVariable`.
    """

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _JetVariable:
        n, a, e = slopes.shape
        c = self.c = _combinations(a)
        d1 = np.ascontiguousarray(slopes.transpose(1, 0, 2))
        return _JetVariable(
            value, d1, np.zeros((len(c.I), n, e)), np.zeros((len(c.i), n, e))
        )

    def linear(self, x: _JetVariable, W: np.ndarray, b=0.0) -> _JetVariable:
        return _JetVariable(
            _multiply(x.value, W) + b, *[_multiply(d, W) for d in x[1:]]
        )

    def elementwise(self, x: _JetVariable, y, dy, ddy, dddy=0.0) -> _JetVariable:
        _, d1, d2, d3 = x
        c = self.c
        outer = d1[c.I] * d1[c.J]  # The products of pairs of first derivatives
        new_d2, new_d3 = d2 * dy, d3 * dy
        # The terms of the third derivatives, from all products of two or three derivatives at once: sums of them, with the
        # counts in `c.singles_and_pairs` and `c.pairs_and_singles`
        if np.ndim(ddy) or ddy != 0:
            new_d2 += outer * ddy
            products = (d1[:, None] * d2).reshape(-1, d2[0].size)
            terms = (c.singles_and_pairs @ products).reshape(new_d3.shape)
            terms *= ddy
            new_d3 += terms
        if np.ndim(dddy) or dddy != 0:
            products = (outer[:, None] * d1).reshape(-1, d1[0].size)
            terms = (c.pairs_and_singles @ products).reshape(new_d3.shape)
            terms *= dddy
            new_d3 += terms
        return _JetVariable(y, d1 * dy, new_d2, new_d3)

    def multiply(self, x: _JetVariable, y: _JetVariable) -> _JetVariable:
        c = self.c
        v, w = x.value, y.value
        d2 = x.d2 * w + y.d2 * v
        d2 += x.d1[c.I] * y.d1[c.J]
        d2 += y.d1[c.I] * x.d1[c.J]
        d3 = x.d3 * w + y.d3 * v
        for single, pair in ((c.i, c.jk), (c.j, c.ik), (c.k, c.ij)):
            d3 += x.d1[single] * y.d2[pair]
            d3 += y.d1[single] * x.d2[pair]
        return _JetVariable(x.value * y.value, x.d1 * w + y.d1 * v, d2, d3)

    def add(self, *terms: _JetVariable) -> _JetVariable:
        return _JetVariable(*[sum(parts) for parts in zip(*terms)])


@functools.cache
def _load_matrices(model_size: str) -> SimpleNamespace:
    """Return the matrices of `_run()`, for `_Sweep.linear()`."""
    from neuralfoil import _spec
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

    ### Heights of the stations of the upper side and of those of the lower side across the freestream, from the chord line
    # to the outside: shape * cos(alpha) -+ x_c * sin(alpha). All are divided by the softness of the maximum.
    x_c, modes = _spec.BL_X_POINTS, _kulfan_mode_shapes(_spec.BL_X_POINTS).T
    m.shape, m.cos, m.sin = np.zeros((3, n_latent + 1, 64))
    m.shape[:8, :32], m.shape[8:16, 32:] = modes[:8], -modes[:8]
    m.shape[16] = np.r_[modes[8], -modes[8]]
    m.shape[17] = np.r_[x_c, x_c] / 2
    m.cos[19] = 1 / 0.0005
    m.sin[26] = np.r_[-x_c, x_c] / 0.0005

    m.Cpmin, m.Cp_crest = -0.01 * np.eye(N_OUTPUTS)[6:, None]
    return m


def _run(
    X: bytes,
    n: int,
    model_size: str,
    active: tuple,
    recorder: type = _Sweep,
) -> tuple[_Variable, _Sweep]:
    """
    Evaluate NeuralFoil for n points, with the slopes along the `active` ones of the input columns. See `N_COLUMNS`. With
    `recorder=_Jet`, the result has all derivatives up to the third order along these.
    """
    m = _load_matrices(model_size)
    X = np.frombuffer(X).reshape(N_COLUMNS, n).T
    D = X[:, N_INPUTS + 1 :]
    s = recorder()

    ### Encode the inputs, as in `neuralfoil._core.encode_inputs()`
    x = _multiply(X[:, :N_INPUTS] + X[:, N_INPUTS : N_INPUTS + 1] * D, m.select)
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
    # Beyond the limits of the trailing-edge thickness, `n_crit` and the forced transitions, NeuralFoil takes the limit
    limited = [17, 23, 24, 25]
    y[:, limited] = np.clip(x[:, limited], 0, [np.inf, np.inf, 1, 1])
    dy[:, limited] = y[:, limited] == x[:, limited]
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
    y[:, 4:6] = np.clip(x[:, 4:6], 0, 1)
    dy[:, 4:6] = y[:, 4:6] == x[:, 4:6]
    return s.elementwise(outputs, y, dy, ddy, dddy), s


class _NeuralFoil(NamedTuple):
    """NeuralFoil of one model size, as a model for `aerosandbox.optimization._block`."""

    model_size: str
    name = "neuralfoil"
    n_inputs, n_outputs = N_COLUMNS, N_OUTPUTS
    # With more active inputs, its tensors of third derivatives grow large, and NeuralFoil's own graph does better
    max_active = 6

    @property
    def max_points(self):
        return N_POINTS

    def run(self, X: bytes, n: int, active: tuple) -> tuple[_Variable, _Sweep]:
        return _run(X, n, self.model_size, active)

    def formulas(self, columns: list) -> cas.MX:
        return _get_formulas(columns, self.model_size)

    def tensors(self, X: bytes, n: int, active: tuple) -> tuple:
        """The outputs [point, output] and their derivatives [point, input, ..., input, output] up to the third order."""
        (Y, D1, D2, D3), _ = _run(X, n, self.model_size, active, recorder=_Jet)
        c = _combinations(len(active))
        D2, D3 = D2[c.pair], D3[c.triple]  # [input, ..., point, output]
        return Y, *(np.moveaxis(D, -2, 0) for D in (D1, D2, D3))


@functools.cache
def agrees_with_neuralfoil(model_size: str) -> bool:
    """
    Return whether the block gives the results of NeuralFoil, at a point where all inputs matter, and at one beyond
    the limits of the inputs.

    The block copies parts of NeuralFoil that a later version can change. Then, optimizations use NeuralFoil's own graph.
    """
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _evaluate_neuralfoil

    weights, camber_weights = np.linspace(0.1, 0.3, 8), np.linspace(-0.02, 0.05, 9)
    inputs = [*weights, *(-0.4 * weights), 0.1, 0.005, 4, 3e5, 7, 0.4, 0.6]
    inputs = np.array([*inputs, *camber_weights])
    beyond = inputs.copy()
    beyond[[17, 20, 21, 22]] = -0.001, -1, -0.1, 1.1
    inputs = np.stack([inputs, beyond], axis=1)
    try:
        X = np.concatenate([inputs, np.zeros((N_INPUTS + 1, 2))])  # No blend
        (Y, *_), _ = _run(X.tobytes(), 2, model_size, active=())
        aero = _evaluate_neuralfoil(list(inputs), model_size)
        return np.allclose(Y.T, [aero[key] for key in OUTPUTS], rtol=1e-9, atol=1e-9)
    except Exception:  # noqa: BLE001 - whatever a later version changes
        return False


def is_in_graph(expression: cas.MX) -> bool:
    """Return whether this contains NeuralFoil as a block."""
    f = cas.Function("f", cas.symvar(expression), [expression])
    return any("neuralfoil" in function.name() for function in f.find_functions())


def is_in_optimization(inputs: list) -> bool:
    """
    Return whether these depend on variables or parameters of an `Opti`, or of a `casadi.Opti`.

    Other graphs of CasADi do not get a block. So, users can still expand their own functions to SX, generate C code from
    them, and save them, all of which CasADi cannot do with a `casadi.Callback`.
    """
    expressions = [x for x in inputs if type(x) is cas.MX]  # (Only these have symbols.)
    return bool(expressions) and any(
        re.match(r"opti\d*_", symbol.name())
        for symbol in cas.symvar(cas.veccat(*expressions))
    )


def _blend(columns: list) -> list:
    """Return the inputs of NeuralFoil from the input columns of the block. See `N_COLUMNS`."""
    fraction, directions = columns[N_INPUTS], columns[N_INPUTS + 1 :]
    return [x + fraction * d for x, d in zip(columns[:N_INPUTS], directions)]


def _get_formulas(inputs: list, model_size: str) -> cas.MX:
    """Return the outputs [point, output] as a graph of NeuralFoil's own formulas."""
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _evaluate_neuralfoil

    aero = _evaluate_neuralfoil(_blend([anp.adopt(x) for x in inputs]), model_size)
    return cas.horzcat(*[cas.vec(aero[key]) for key in OUTPUTS])


def _to_graph(inputs: list, model_size: str) -> cas.MX:
    if not is_in_optimization(inputs):
        return _get_formulas(inputs, model_size)
    return _block.apply(_NeuralFoil(model_size), inputs)


def _to_numbers(inputs: list, model_size: str) -> np.ndarray:
    X = np.stack(np.broadcast_arrays(*[np.ravel(x) for x in inputs])).astype(float)
    (Y, *_), _ = _run(X.tobytes(), X.shape[1], model_size, active=())
    return Y


def _to_formula(inputs: list, model_size: str) -> np.ndarray:
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _evaluate_neuralfoil

    aero = _evaluate_neuralfoil(_blend(inputs), model_size)
    return anp.stack([anp.reshape(aero[key], -1) for key in OUTPUTS], axis=1)


def _forward(inputs: list, model_size: str):
    """The outputs for numbers with derivatives (see `aerosandbox.numpy._dual`): the slopes of the block along them."""
    from aerosandbox.numpy._dual import Dual, values

    X = np.stack(np.broadcast_arrays(*[np.ravel(values(x)) for x in inputs]))
    X, n = X.astype(float), X.shape[1]
    active = tuple(i for i, x in enumerate(inputs) if type(x) is Dual)
    k = len(inputs[active[0]].tangent)
    T = np.stack(
        [np.broadcast_to(inputs[i].tangent.reshape(k, -1), (k, n)) for i in active],
        axis=1,
    )  # [direction, active input, point]
    Y, dY = np.empty((n, N_OUTPUTS)), np.empty((k, n, N_OUTPUTS))
    for i in range(0, n, N_POINTS):  # In parts, as in an optimization, for less memory
        part = slice(i, i + N_POINTS)
        X_part = np.ascontiguousarray(X[:, part])
        (Y[part], J, *_), _ = _run(
            X_part.tobytes(), X_part.shape[1], model_size, active
        )
        dY[:, part] = np.einsum("pao,kap->kpo", J, T[:, :, part])
    return Dual(Y, dY)


_neuralfoil = Operation("neuralfoil", _to_numbers, _to_graph, _to_formula, _forward)


def evaluate_neuralfoil_fast(
    inputs: list, model_size: str, fraction=0.0, directions: list | None = None
) -> dict:
    """
    See `aerosandbox.geometry.airfoil.kulfan_airfoil._evaluate_neuralfoil()`. This gives only the `OUTPUTS`.

    The inputs of NeuralFoil are `inputs[i] + fraction * directions[i]`, where `directions` are numbers, for the first
    ones of the inputs.
    """
    directions = [*(directions or []), *[0.0] * (N_INPUTS - len(directions or []))]
    inputs = [*inputs, fraction, *directions]
    Y = _neuralfoil(inputs, model_size)
    is_scalar = all(np.ndim(x) == 0 for x in inputs)
    return {key: Y[0, i] if is_scalar else Y[:, i] for i, key in enumerate(OUTPUTS)}
