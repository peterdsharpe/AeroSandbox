"""
NeuralFoil as one block in the graph of an optimization, for speed.

CasADi evaluates large matrix products slowly, and most of the time of an optimization with NeuralFoil goes into these. So
`evaluate_neuralfoil_fast()` adds a single node to the graph (see `aerosandbox.optimization._block`), which computes values,
Jacobians and Hessians with NumPy. They equal those of the graph that NeuralFoil itself builds from CasADi variables.

NeuralFoil's steps (`neuralfoil._casadi_block`) compute its outputs and their derivatives, on the recorders here. This adds
the inputs of a blend, and the pressures.
"""

import contextvars
import functools
import math
import operator
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple

import casadi as cas
import numpy as np

import aerosandbox.numpy as anp
from aerosandbox.geometry.airfoil.airfoil import ModelSize
from aerosandbox.numpy._unsolved import Operation
from aerosandbox.optimization import _block

try:
    from neuralfoil._casadi_block import (
        INPUT_NAMES,
        OUTPUT_FIELDS,
        decode_outputs,
        encode_inputs,
        network,
    )
except ImportError as error:  # See `kulfan_airfoil._runs_block_steps()`
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _OLD_NEURALFOIL

    raise ImportError(_OLD_NEURALFOIL) from error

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
# Or the block has NeuralFoil's own inputs and outputs, as its `__neuralfoil__()` specifies them for 0.4.x: see
# `evaluate_for_neuralfoil()`. The block computes these from NeuralFoil's steps, and only if NeuralFoil has them.
OWN_INPUT_NAMES = (
    *(f"upper_weights_{i}" for i in range(8)),
    *(f"lower_weights_{i}" for i in range(8)),
    *("leading_edge_weight", "TE_thickness", "alpha", "Re", "mach", "n_crit", "xtr_upper", "xtr_lower"),
)
OWN_OUTPUTS = (  # The key of each, and its shape
    *(((key,), ()) for key in ("analysis_confidence", "CL", "CD", "CM")),
    *((("transition", side), ()) for side in ("upper", "lower")),
    *((("boundary_layer", side, key), (32,)) for side in ("upper", "lower") for key in ("theta", "H", "ue_over_vinf")),
)
N_OWN_INPUTS = len(OWN_INPUT_NAMES)
HAS_OWN_LAYOUT = INPUT_NAMES == OWN_INPUT_NAMES and tuple((f.key_path, f.shape) for f in OUTPUT_FIELDS) == OWN_OUTPUTS
# The most points in one block. With more, arrays can exceed 32 MB. Then, Linux provides new memory for each of them, which
# takes longer than the computation.
N_POINTS = 300


def _any(x) -> bool:
    """
    `np.any(x)`, also true for NaN, for the curvatures of a step: at once if the first entry is not 0, as in most arrays of
    them, and from all entries only otherwise.
    """
    if type(x) is float:
        return x != 0
    if isinstance(x, np.ndarray) and x.size:
        return bool(x.flat[0]) or bool(x.any())
    return bool(np.any(x))


def _multiply(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Return x @ W along the last axis of x. If this is several times as long as W, multiply each part of it with W.

    This takes small blocks of rows and columns, for which OpenBLAS does not start threads (up to 2^18 multiplications). In
    these short products, threads would mostly wait for each other. That costs processor time, which IPOPT limits. A product
    with fewer multiplications is one block.
    """
    n_in, n_out = W.shape
    rows = x.reshape(-1, n_in)
    shape = (*x.shape[:-1], x.shape[-1] // n_in * n_out)
    if rows.size * n_out <= 2**18:
        return (rows @ W).reshape(shape)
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
    return result.reshape(shape)


def _multiply_nonfinite(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    `_multiply()` where x has inf or NaN, and a zero of W times anything is 0, as in NeuralFoil's own block: the finite
    entries of x as usual, and an infinite or NaN entry only through the non-zeros of W, by their signs.
    """

    def reaches(entries, weights):
        return _multiply(entries.astype(float), weights.astype(float)) > 0

    up = reaches(x == np.inf, W > 0) | reaches(x == -np.inf, W < 0)
    down = reaches(x == np.inf, W < 0) | reaches(x == -np.inf, W > 0)
    is_nan = reaches(np.isnan(x), W != 0) | (up & down)
    y = _multiply(np.where(np.isfinite(x), x, 0.0), W)
    return np.where(is_nan, np.nan, np.where(up, np.inf, np.where(down, -np.inf, y)))


def _times(a, b):
    """a * b, where a zero times anything is 0."""
    return np.where((a == 0) | (b == 0), 0.0, a * b)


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

    has_third_derivatives = False  # Whether `elementwise()` takes dddy

    def __init__(self, zero_rule=False):
        self.steps = []
        self.nbytes = 0
        # Whether a zero times anything is 0, as in NeuralFoil's own block. This costs time, so `_run()` and `hessian()`
        # take it only where a result has inf or NaN.
        self.zero_rule = zero_rule

    def _times(self, a, b):
        return _times(a, b) if self.zero_rule else a * b

    def _multiply(self, x: np.ndarray, W: np.ndarray) -> np.ndarray:
        if self.zero_rule and not np.isfinite(x).all():
            return _multiply_nonfinite(x, W)
        return _multiply(x, W)

    def _add(self, value, slopes, pull_back=None, curvatures=()) -> _Variable:
        """
        Record a step. `pull_back(recorder, g)` turns sensitivities g to its value into those to earlier variables, as
        pairs (index, sensitivity). Each curvature (c, dx, dy) stands for a term c * dx * dy of the second-order change of
        its value.
        """
        self.steps.append((pull_back, curvatures))
        self.nbytes += slopes.nbytes
        return _Variable(value, slopes, len(self.steps) - 1)

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _Variable:
        return self._add(value, slopes, lambda s, g: [])

    def linear(self, x: _Variable, W: np.ndarray, b=0.0) -> _Variable:
        """Return x @ W + b, or this for each part of x, see `_multiply()`."""
        return self._linear(x, W, self._multiply(x.value, W) + b)

    def _linear(self, x: _Variable, W: np.ndarray, value: np.ndarray) -> _Variable:
        """`linear()`, whose value is known."""
        i = x.index
        return self._add(value, self._multiply(x.slopes, W), lambda s, g: [(i, s._multiply(g, W.T))])

    def elementwise(self, x: _Variable, y, dy, ddy, dddy=None) -> _Variable:
        """Return y, an elementwise function of x with the derivatives dy, ddy (and dddy, which `_Jet` needs)."""
        i = x.index
        return self._add(
            y,
            self._times(x.slopes, dy[:, None]),
            lambda s, g: [(i, s._times(g, dy))],
            [(ddy, x.slopes, x.slopes)] if _any(ddy) else [],  # (Also for NaN)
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
        dddy = -1.5 * x.value / (r3 * r * r) if self.has_third_derivatives else None
        return self.elementwise(x, y, y / r, 0.5 / r3, dddy)

    def log_sum_exp(self, x: _Variable, n: int) -> _Variable:
        """Return log(sum(exp(x))) of each n entries of x."""
        parts = x.value.reshape(len(x.value), -1, n)
        top = parts.max(axis=2)
        p = np.exp(parts - top[:, :, None]).reshape(x.value.shape)
        total = self.linear(self.elementwise(x, p, p, p, p), np.ones((n, 1)))
        t = total.value
        return self.elementwise(total, top + np.log(t), 1 / t, -1 / t**2, 2 / t**3)

    def multiply(self, x: _Variable, y: _Variable) -> _Variable:
        return self._add(
            self._times(x.value, y.value),
            self._times(x.slopes, y.value[:, None])
            + self._times(y.slopes, x.value[:, None]),
            lambda s, g: [
                (x.index, s._times(g, y.value)),
                (y.index, s._times(g, x.value)),
            ],
            [(1.0, x.slopes, y.slopes), (1.0, y.slopes, x.slopes)],
        )

    def add(self, *terms: _Variable) -> _Variable:
        indices = [x.index for x in terms]
        return self._add(
            sum(x.value for x in terms),
            sum(x.slopes for x in terms),
            lambda s, g: [(i, g) for i in indices],
        )

    def hessian(self, g: np.ndarray) -> np.ndarray:
        """Return the Hessian [point, input, input] of the sum of g times the last variable."""
        H = self._hessian(g)
        if not self.zero_rule and not np.isfinite(H).all():
            self.zero_rule = True
            H = self._hessian(g)
        return H

    def _hessian(self, g: np.ndarray) -> np.ndarray:
        sensitivities: list[np.ndarray | float] = [0.0] * (len(self.steps) - 1) + [g]
        H: np.ndarray | float = 0.0
        for pull_back, curvatures in reversed(self.steps):
            g_step = sensitivities.pop()
            for i, g_i in pull_back(self, g_step):
                sensitivities[i] = sensitivities[i] + g_i
            for c, dx, dy in curvatures:
                w = self._times(g_step, c)
                if self.zero_rule:
                    is_used = (w != 0)[:, None]  # A zero times anything is 0
                    dx, dy = np.where(is_used, dx, 0.0), np.where(is_used, dy, 0.0)
                H = H + _outer_products(w[:, None] * dx, dy)
        return np.asarray(H)  # An array, since NeuralFoil has curvatures


class _Value(NamedTuple):
    """Values [point, entry] in `_Values`, with no slopes, and the number of their step."""

    value: np.ndarray
    index: int


class _Values(_Sweep):
    """The computation of `_Sweep` with values only, for runs with no active inputs. It keeps no steps."""

    def _step(self, value: np.ndarray, function=None, variables=(), *arguments) -> Any:
        """The value of a step of `_Sweep`: `function(recorder, *variables, *arguments)`, for the numbers of variables."""
        return _Value(value, 0)

    def input(self, value: np.ndarray, slopes: np.ndarray) -> Any:
        return self._step(value, None, (), value)  # (Its slopes are those of the active inputs, see `_Tape`.)

    def linear(self, x: Any, W: np.ndarray, b=0.0) -> Any:
        value = self._multiply(x.value, W) + b
        return self._step(value, _Sweep._linear, (x.index,), W, value)

    def elementwise(self, x: Any, y, dy, ddy, dddy=None) -> Any:
        return self._step(y, _Sweep.elementwise, (x.index,), y, dy, ddy)

    def multiply(self, x: Any, y: Any) -> Any:
        return self._step(self._times(x.value, y.value), _Sweep.multiply, (x.index, y.index))

    def add(self, *terms: Any) -> Any:
        return self._step(sum(x.value for x in terms), _Sweep.add, tuple(x.index for x in terms))


class _Tape(_Values):
    """
    `_Values` for the X of n points that keeps its steps, with the results of the elementwise functions and their
    derivatives, so that `with_slopes()` adds the slopes later without NeuralFoil's steps: for a Jacobian after the values.
    """

    def __init__(self, X: bytes, n: int, zero_rule=False):
        super().__init__(zero_rule)
        self.X, self.n = X, n

    def _step(self, value: np.ndarray, function=None, variables=(), *arguments) -> Any:
        self.steps.append((function, variables, arguments))
        return _Value(value, len(self.steps) - 1)

    def with_slopes(self, active: tuple) -> tuple[Any, Any]:
        """What `_run()` gives with the slopes along the `active` input columns: these steps, again with a `_Sweep`."""
        outputs, s = self._replay(active, _Sweep(self.zero_rule))
        if not all(np.isfinite(part).all() for part in outputs):
            outputs, s = self._replay(active, _Sweep(zero_rule=True))
        return outputs, s

    def _replay(self, active: tuple, s: _Sweep) -> tuple[Any, _Sweep]:
        """
        These steps again with `s`, which gives the last variable its slopes. Each variable goes after its last use, as in
        a run, whose memory then serves the next ones: that takes less time than new memory.
        """
        last_use = {i: k for k, (_, numbers, _) in enumerate(self.steps) for i in numbers}
        variables: list = []
        for k, (function, numbers, arguments) in enumerate(self.steps):
            if function is None:  # The input
                variables.append(s.input(*arguments, _input_slopes(self.X, self.n, active, s)))
            else:
                variables.append(function(s, *[variables[i] for i in numbers], *arguments))
            for i in numbers:
                if last_use[i] == k:
                    variables[i] = None
        return variables[-1], s


def _outer_products(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Return x @ y.T for each point, [point, input, input]. With more of these products than terms in each, a matrix product
    takes less time than one dot product for each.
    """
    _, a, e = x.shape
    if e <= a * a:
        return x @ y.transpose(0, 2, 1)
    return np.vecdot(x[:, :, None], y[:, None])


class _DualVariable(NamedTuple):
    """
    Values [point, entry] in a `_DualSweep`, with their slopes [point, input, entry] as in `_Sweep`, and the changes of
    both along some directions of the inputs: [direction, point, entry] and [direction, point, input, entry].
    """

    value: np.ndarray
    slopes: np.ndarray
    index: int
    change: np.ndarray
    slope_changes: np.ndarray


class _DualSweep:
    """
    The computation of `_Sweep` in dual numbers: each number has its change along each of some `directions`
    [direction, point, active input]. The slopes of the result then change by the second derivatives along the
    directions, and `hessians()` gives the Hessian with its changes, the third derivatives along the directions: what
    CasADi needs for a problem that constrains a derivative (such as a stability derivative), without the tensors of
    `_Jet`, which grow with the cube of the number of active inputs.
    """

    has_third_derivatives = True
    # The steps that `_Sweep` makes of the others
    exp, square, squareplus, log_sum_exp = _Sweep.exp, _Sweep.square, _Sweep.squareplus, _Sweep.log_sum_exp

    def __init__(self, directions: np.ndarray, zero_rule=False):
        self.directions = directions
        self.steps: list = []
        self.zero_rule = zero_rule  # As in `_Sweep`
        self.only = slice(None)  # The directions that `_hessians()` carries back

    def _times(self, a, b):
        return _times(a, b) if self.zero_rule else a * b

    def _multiply(self, x: np.ndarray, W: np.ndarray) -> np.ndarray:
        if self.zero_rule and not np.isfinite(x).all():
            return _multiply_nonfinite(x, W)
        return _multiply(x, W)

    def _add(self, value, slopes, change, slope_changes, pull_back, curvatures=()) -> _DualVariable:
        """
        As in `_Sweep`, but `pull_back(recorder, g, dg)` also turns the changes dg of the sensitivities, and each
        curvature (c, dc, dx, ddx, dy, ddy) has the changes of c, dx and dy, too.
        """
        self.steps.append((pull_back, curvatures))
        return _DualVariable(value, slopes, len(self.steps) - 1, change, slope_changes)

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _DualVariable:
        # The inputs are linear in the active inputs: their slopes do not change
        change = (self.directions[:, :, None] @ slopes[None])[:, :, 0]
        return self._add(value, slopes, change, np.zeros((len(change), *slopes.shape)), lambda s, g, dg: [])

    def linear(self, x: _DualVariable, W: np.ndarray, b=0.0) -> _DualVariable:
        m, i = self._multiply, x.index
        return self._add(
            m(x.value, W) + b,
            m(x.slopes, W),
            m(x.change, W),
            m(x.slope_changes, W),
            lambda s, g, dg: [(i, s._multiply(g, W.T), s._multiply(dg, W.T))],
        )

    def elementwise(self, x: _DualVariable, y, dy, ddy, dddy=None) -> _DualVariable:
        t, i = self._times, x.index
        ddy_dx = t(ddy, x.change)  # The changes of dy
        slope_changes = t(x.slope_changes, dy[:, None]) + t(x.slopes[None], ddy_dx[:, :, None])
        curvatures = []
        if _any(ddy) or _any(dddy):
            curvatures = [(ddy, t(dddy, x.change), x.slopes, x.slope_changes, x.slopes, x.slope_changes)]
        return self._add(
            y,
            t(x.slopes, dy[:, None]),
            t(x.change, dy),
            slope_changes,
            lambda s, g, dg: [(i, s._times(g, dy), s._times(dg, dy) + s._times(g, ddy_dx[s.only]))],
            curvatures,
        )

    def multiply(self, x: _DualVariable, y: _DualVariable) -> _DualVariable:
        t, v, w = self._times, x.value, y.value
        slope_changes = t(x.slope_changes, w[:, None]) + t(x.slopes[None], y.change[:, :, None])
        slope_changes += t(y.slope_changes, v[:, None]) + t(y.slopes[None], x.change[:, :, None])
        return self._add(
            t(v, w),
            t(x.slopes, w[:, None]) + t(y.slopes, v[:, None]),
            t(x.change, w) + t(v, y.change),
            slope_changes,
            lambda s, g, dg: [
                (x.index, s._times(g, w), s._times(dg, w) + s._times(g, y.change[s.only])),
                (y.index, s._times(g, v), s._times(dg, v) + s._times(g, x.change[s.only])),
            ],
            [
                (1.0, 0.0, x.slopes, x.slope_changes, y.slopes, y.slope_changes),
                (1.0, 0.0, y.slopes, y.slope_changes, x.slopes, x.slope_changes),
            ],
        )

    def add(self, *terms: _DualVariable) -> _DualVariable:
        indices = [x.index for x in terms]
        return self._add(
            sum(x.value for x in terms),
            sum(x.slopes for x in terms),
            sum(x.change for x in terms),
            sum(x.slope_changes for x in terms),
            lambda s, g, dg: [(i, g, dg) for i in indices],
        )

    def hessians(self, weights: list) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        For each pair (g, j) of weights g [point, output] and a direction j: the Hessian [point, input, input] of the sum of
        g times the last variable, and its change along direction j. Each goes back through the steps once, with the
        changes along that direction only.
        """
        return [self._hessian(g, j) for g, j in weights]

    def _hessian(self, g: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
        H = self._hessians(g, j)
        if not self.zero_rule and not all(np.isfinite(h).all() for h in H):
            self.zero_rule = True
            H = self._hessians(g, j)
        return H

    def _hessians(self, g: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
        t, only = self._times, slice(j, j + 1)
        self.only = only
        outer = _outer_products
        if self.zero_rule:
            outer = lambda x, y: _block._matmul(x, np.swapaxes(y, 1, 2))  # noqa: E731
        sensitivities: list[Any] = [(0.0, 0.0)] * (len(self.steps) - 1) + [(g, np.zeros((1, *g.shape)))]
        H: Any = 0.0
        dH: Any = 0.0
        for pull_back, curvatures in reversed(self.steps):
            g, dg = sensitivities.pop()
            for i, g_i, dg_i in pull_back(self, g, dg):
                sensitivities[i] = (sensitivities[i][0] + g_i, sensitivities[i][1] + dg_i)
            for c, dc, dx, ddx, dy, ddy in curvatures:
                dc, ddx, ddy = (x[only] if np.ndim(x) else x for x in (dc, ddx, ddy))
                w, dw = t(g, c), t(dg, c) + t(g, dc)  # [point, entry], [1, point, entry]
                w_dx = t(w[:, None], dx)
                H = H + outer(w_dx, dy)
                # The change of w * dx * dy, as one product: [d(w * dx), w * dx] times [dy, ddy]
                n, a, e = dx.shape
                left = np.concatenate([t(dw[:, :, None], dx) + t(w[:, None], ddx), w_dx[None]], axis=-1)
                right = np.concatenate([dy[None], ddy], axis=-1)
                dH = dH + outer(left.reshape(n, a, 2 * e), right.reshape(n, a, 2 * e))
        self.only = slice(None)
        return H, dH


class _PartedSweep:
    """
    The jets of a block whose `_DualSweep` would keep more than `JETS_BYTES`, run in parts of points that keep no sweep:
    `hessians()` runs each part again, the same steps for the same points, and frees it after its Hessians.
    """

    def __init__(
        self, X: bytes, n: int, model_size: ModelSize, active: tuple, directions: np.ndarray, size: int, pressures: bool
    ):
        columns = np.frombuffer(X).reshape(-1, n)
        self.parts = [slice(i, min(i + size, n)) for i in range(0, n, size)]
        self.inputs = [np.ascontiguousarray(columns[:, part]).tobytes() for part in self.parts]
        self.model_size, self.active, self.directions, self.pressures = model_size, active, directions, pressures
        Y, J, dJ = zip(*(self._run(i)[0] for i in range(len(self.parts))))
        self.outputs = np.concatenate(Y), np.concatenate(J), np.concatenate(dJ, axis=1)

    def _run(self, i: int) -> tuple:
        part = self.parts[i]
        directions = np.ascontiguousarray(self.directions[:, part])
        recorder = functools.partial(_DualSweep, directions)
        outputs, sweep = _run(
            self.inputs[i],
            part.stop - part.start,
            self.model_size,
            self.active,
            recorder=recorder,
            pressures=self.pressures,
        )
        return (outputs.value, outputs.slopes, outputs.slope_changes), sweep

    def hessians(self, weights: list) -> list[tuple[np.ndarray, np.ndarray]]:
        """As `_DualSweep.hessians()`."""
        results: list[list] = [[] for _ in weights]
        for i, part in enumerate(self.parts):
            _, sweep = self._run(i)
            for result, H in zip(results, sweep.hessians([(g[part], j) for g, j in weights])):
                result.append(H)
        return [(np.concatenate([H for H, _ in r]), np.concatenate([dH for _, dH in r])) for r in results]


# The most memory that the sweep of one block's jets keeps, about a laptop's share: above it, `_PartedSweep`
JETS_BYTES = 2**28


@functools.cache
def _one_point(model_size: ModelSize, pressures: bool, own: bool = False) -> tuple[int, int]:
    """
    The memory of the slopes that a `_Sweep` keeps, for one point and one active input, and the number of outputs: from a
    run of one point, of the input columns of a blend or of NeuralFoil's own (`own`).
    """
    X = np.zeros((N_OWN_INPUTS if own else N_COLUMNS, 1))
    usual = [0.1, 0.002, 3.0, 1e6, *([0.0] if own else []), 9.0, 1.0, 1.0]  # (A leading-edge weight, ..., Re, ...)
    X[16 : 16 + len(usual), 0] = usual
    with np.errstate(all="ignore"):
        outputs, sweep = _run(X.tobytes(), 1, model_size, (18,), pressures=pressures)
    return sweep.nbytes, outputs.value.shape[1]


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


class _Jet:
    """
    The computation of `_Sweep`, but with all derivatives up to the third order along the active inputs, which CasADi needs
    for problems that constrain a derivative, such as a stability derivative. Each variable carries them, see `_JetVariable`.
    """

    has_third_derivatives = True
    # The steps that `_Sweep` makes of the others
    exp, square, squareplus, log_sum_exp = _Sweep.exp, _Sweep.square, _Sweep.squareplus, _Sweep.log_sum_exp

    def __init__(self, zero_rule=False):
        self.zero_rule = zero_rule  # As in `_Sweep`

    def _times(self, a, b):
        return _times(a, b) if self.zero_rule else a * b

    def _multiply(self, x: np.ndarray, W: np.ndarray) -> np.ndarray:
        if self.zero_rule and not np.isfinite(x).all():
            return _multiply_nonfinite(x, W)
        return _multiply(x, W)

    def _left_multiply(self, M: np.ndarray, x: np.ndarray) -> np.ndarray:
        """M @ x, see `_Sweep._multiply()`."""
        return self._multiply(x.T, M.T).T if self.zero_rule else M @ x

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _JetVariable:
        n, a, e = slopes.shape
        c = self.c = _combinations(a)
        d1 = np.ascontiguousarray(slopes.transpose(1, 0, 2))
        return _JetVariable(
            value, d1, np.zeros((len(c.I), n, e)), np.zeros((len(c.i), n, e))
        )

    def linear(self, x: _JetVariable, W: np.ndarray, b=0.0) -> _JetVariable:
        return _JetVariable(
            self._multiply(x.value, W) + b, *[self._multiply(d, W) for d in x[1:]]
        )

    def elementwise(self, x: _JetVariable, y, dy, ddy, dddy=0.0) -> _JetVariable:
        _, d1, d2, d3 = x
        c = self.c
        outer = self._times(
            d1[c.I], d1[c.J]
        )  # The products of pairs of first derivatives
        new_d2, new_d3 = self._times(d2, dy), self._times(d3, dy)
        # The terms of the third derivatives, from all products of two or three derivatives at once: sums of them, with the
        # counts in `c.singles_and_pairs` and `c.pairs_and_singles`
        if _any(ddy):
            new_d2 += self._times(outer, ddy)
            products = self._times(d1[:, None], d2).reshape(-1, d2[0].size)
            terms = self._left_multiply(c.singles_and_pairs, products)
            new_d3 += self._times(terms.reshape(new_d3.shape), ddy)
        if _any(dddy):
            products = self._times(outer[:, None], d1).reshape(-1, d1[0].size)
            terms = self._left_multiply(c.pairs_and_singles, products)
            new_d3 += self._times(terms.reshape(new_d3.shape), dddy)
        return _JetVariable(y, self._times(d1, dy), new_d2, new_d3)

    def multiply(self, x: _JetVariable, y: _JetVariable) -> _JetVariable:
        c = self.c
        v, w = x.value, y.value
        d2 = self._times(x.d2, w) + self._times(y.d2, v)
        d2 += self._times(x.d1[c.I], y.d1[c.J])
        d2 += self._times(y.d1[c.I], x.d1[c.J])
        d3 = self._times(x.d3, w) + self._times(y.d3, v)
        for single, pair in ((c.i, c.jk), (c.j, c.ik), (c.k, c.ij)):
            d3 += self._times(x.d1[single], y.d2[pair])
            d3 += self._times(y.d1[single], x.d2[pair])
        return _JetVariable(
            self._times(v, w), self._times(x.d1, w) + self._times(y.d1, v), d2, d3
        )

    def add(self, *terms: _JetVariable) -> _JetVariable:
        return _JetVariable(*[sum(parts) for parts in zip(*terms)])


class _TaylorVariable(NamedTuple):
    """
    Values [point, entry] in a `_Taylor`, with their first, second and third derivatives along one input, each
    [point, entry]; each is 0 above the order.
    """

    value: np.ndarray
    d1: np.ndarray
    d2: np.ndarray | float
    d3: np.ndarray | float


class _Taylor:
    """
    The computation of `_Sweep`, with the derivatives along one input only, up to the second order (or the first or the
    third, with `order`), carried forward: for the lift and its slope and curvature along the angle of attack, at many points, at
    little more than the cost of the values.
    """

    # The steps that `_Sweep` makes of the others
    exp, square, squareplus, log_sum_exp = _Sweep.exp, _Sweep.square, _Sweep.squareplus, _Sweep.log_sum_exp

    def __init__(self, zero_rule=False, order=2):
        self.zero_rule = zero_rule  # As in `_Sweep`
        self.order = order
        self.has_third_derivatives = order >= 3

    def _times(self, a, b):
        return _times(a, b) if self.zero_rule else a * b

    def _multiply(self, x: np.ndarray, W: np.ndarray) -> np.ndarray:
        if self.zero_rule and not np.isfinite(x).all():
            return _multiply_nonfinite(x, W)
        return _multiply(x, W)

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _TaylorVariable:
        zero = np.zeros_like(value)
        return _TaylorVariable(value, slopes[:, 0], zero if self.order >= 2 else 0.0, zero if self.order >= 3 else 0.0)

    def linear(self, x: _TaylorVariable, W: np.ndarray, b=0.0) -> _TaylorVariable:
        # In one product, which takes less time than several small ones
        n, k = len(x.value), self.order + 1
        y = self._multiply(np.concatenate(x[:k]), W)
        return _TaylorVariable(
            y[:n] + b, y[n : 2 * n], y[2 * n : 3 * n] if k > 2 else 0.0, y[3 * n :] if k > 3 else 0.0
        )

    def elementwise(self, x: _TaylorVariable, y, dy, ddy, dddy=None) -> _TaylorVariable:
        t = self._times
        d2 = d3 = 0.0
        if self.order >= 2:
            d2 = t(x.d2, dy) + t(t(x.d1, x.d1), ddy)
        if self.order >= 3:
            d3 = t(x.d3, dy) + 3 * t(t(x.d1, x.d2), ddy) + (t(t(t(x.d1, x.d1), x.d1), dddy) if dddy is not None else 0.0)
        return _TaylorVariable(y, t(x.d1, dy), d2, d3)

    def multiply(self, x: _TaylorVariable, y: _TaylorVariable) -> _TaylorVariable:
        v, w, t = x.value, y.value, self._times
        d2 = d3 = 0.0
        if self.order >= 2:
            d2 = t(x.d2, w) + 2 * t(x.d1, y.d1) + t(y.d2, v)
        if self.order >= 3:
            d3 = t(x.d3, w) + 3 * t(x.d2, y.d1) + 3 * t(x.d1, y.d2) + t(y.d3, v)
        return _TaylorVariable(t(v, w), t(x.d1, w) + t(y.d1, v), d2, d3)

    def add(self, *terms: _TaylorVariable) -> _TaylorVariable:
        return _TaylorVariable(*[sum(parts) for parts in zip(*terms)])


def _neuralfoil_inputs(x: list) -> list:
    """Return NeuralFoil's inputs, in the order of `INPUT_NAMES`, from the 32 inputs. Its Mach number stays zero."""
    camber = x[23:]
    return [
        *(x[i] + camber[i] for i in range(8)),
        *(x[8 + i] + camber[i] for i in range(8)),
        x[16] + camber[8],
        *x[17:20],
        0.0,
        *x[20:23],
    ]


@functools.cache
def _load_matrices() -> SimpleNamespace:
    """Return the matrices of `_run()` that are not NeuralFoil's, for `_Sweep.linear()`."""
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _crest_mode_shapes

    m = SimpleNamespace()
    # The fraction of the blend has its own slopes, see `_run()`
    m.select = np.stack(
        np.broadcast_arrays(*_neuralfoil_inputs(list(np.eye(N_INPUTS + 1)))), axis=1
    )

    ### Heights of the stations of the upper side and of those of the lower side across the freestream, from the chord line
    # to the outside: shape * cos(alpha) -+ x_c * sin(alpha). All are divided by the softness of the maximum.
    x_c, modes = _crest_mode_shapes()
    modes, alpha = modes.T, INPUT_NAMES.index("alpha")
    m.shape = np.zeros((len(INPUT_NAMES), 64))
    m.shape[:8, :32], m.shape[8:16, 32:] = modes[:8], -modes[:8]
    m.shape[16] = np.r_[modes[8], -modes[8]]
    m.shape[17] = np.r_[x_c, x_c] / 2
    m.alpha = np.zeros((len(INPUT_NAMES), 2))
    m.alpha[alpha] = np.pi / 180
    m.cos, m.sin = np.zeros((2, 2, 64))
    m.cos[0], m.sin[1] = 1 / 0.0005, np.r_[-x_c, x_c] / 0.0005

    m.scalars = np.eye(6, N_OUTPUTS)  # NeuralFoil's outputs are the first ones
    m.Cpmin, m.Cp_crest = -0.01 * np.eye(N_OUTPUTS)[6:, None]
    return m


def _run(
    X: bytes,
    n: int,
    model_size: ModelSize,
    active: tuple,
    recorder: Callable[..., Any] | None = None,
    pressures: bool = True,
) -> tuple[Any, Any]:
    """
    Evaluate NeuralFoil for n points, with the slopes along the `active` ones of the input columns. See `N_COLUMNS`. By
    default the recorder is `_Sweep`, or `_Tape` with no `active` ones, whose result has the values only. With
    `recorder=_Jet`, the result has all derivatives up to the third order along these; with `_Taylor`, those up to its order
    (1 to 3) along one; with `_DualSweep`, the changes of the slopes along its directions. Without `pressures`, "Cpmin" and "Cp_crest" are zero, which saves time. Where a result has inf or NaN,
    this runs again with the rule that a zero times anything is 0 (see `_Sweep`).

    With NeuralFoil's own input columns (`N_OWN_INPUTS`), the outputs are NeuralFoil's own, and `pressures` adds its
    boundary layer: see `evaluate_for_neuralfoil()`.
    """
    recorder = recorder or (_Sweep if active else functools.partial(_Tape, X, n))
    outputs, s = _record(X, n, model_size, active, recorder(), pressures)
    if not all(np.isfinite(part).all() for part in outputs):
        outputs, s = _record(X, n, model_size, active, recorder(zero_rule=True), pressures)
    return outputs, s


@functools.cache
def _selected(active: tuple) -> np.ndarray:
    """The rows of `_load_matrices().select` of the `active` input columns."""
    return _load_matrices().select[list(active)]


def _input_slopes(data: bytes, n: int, active: tuple, s) -> np.ndarray:
    """The slopes [point, active input column, input] of NeuralFoil's inputs, of a blend, see `N_COLUMNS`, or its own."""
    if len(data) == 8 * N_OWN_INPUTS * n:
        return np.broadcast_to(np.eye(N_OWN_INPUTS)[list(active)], (n, len(active), N_OWN_INPUTS))
    selected = _selected(active)
    slopes = np.empty((n, *selected.shape))
    slopes[:] = selected  # Faster than np.repeat() for few points
    if N_INPUTS in active:
        D = np.frombuffer(data).reshape(N_COLUMNS, n).T[:, N_INPUTS + 1 :]
        slopes[:, active.index(N_INPUTS)] = s._multiply(D, _load_matrices().select[:N_INPUTS])
    return slopes


def _record(data: bytes, n: int, model_size: ModelSize, active: tuple, s, pressures: bool = True):
    X = np.frombuffer(data).reshape(-1, n).T
    if X.shape[1] == N_OWN_INPUTS:  # NeuralFoil's own steps alone, see `_run()`
        inputs = s.input(X, _input_slopes(data, n, active, s))
        latent = network(s, encode_inputs(s, inputs), model_size, include_boundary_layer=pressures)
        return decode_outputs(s, latent, inputs, model_size).outputs, s
    m = _load_matrices()
    D = X[:, N_INPUTS + 1 :]

    ### NeuralFoil's own steps, after the inputs of the blend
    inputs = s.input(
        s._multiply(X[:, :N_INPUTS] + X[:, N_INPUTS : N_INPUTS + 1] * D, m.select[:N_INPUTS]),
        _input_slopes(data, n, active, s),
    )
    latent = network(s, encode_inputs(s, inputs), model_size, include_ue_over_vinf=pressures)
    outputs, ue_over_vinf = decode_outputs(s, latent, inputs, model_size)
    if not pressures:
        return s.linear(outputs, m.scalars), s

    ### Pressure coefficients at the stations, and their mean at the crest of each side, see `_get_Cp_at_crest()`.
    # That takes the trailing-edge thickness as it is given.
    Cp = s.linear(s.square(ue_over_vinf), -np.eye(64), 1.0)
    a = s.linear(inputs, m.alpha)  # Twice
    cos, sin = np.cos(a.value), np.sin(a.value)
    y, dy = cos.copy(), -sin
    y[:, 1], dy[:, 1] = sin[:, 1], cos[:, 1]
    trigonometry = s.elementwise(a, y, dy, -y, -dy)  # cos(alpha), sin(alpha)
    height = s.add(
        s.multiply(s.linear(inputs, m.shape), s.linear(trigonometry, m.cos)),
        s.linear(trigonometry, m.sin),
    )
    crest = s.linear(s.log_sum_exp(height, 32), -np.ones((1, 32)))
    weight = s.exp(s.add(height, crest))
    Cp_crests = s.linear(s.multiply(weight, Cp), np.ones((32, 1)))

    ### Collect the outputs, with soft minima of the pressures
    outputs = s.add(
        s.linear(outputs, m.scalars),
        s.linear(s.log_sum_exp(s.linear(Cp, np.eye(64) / -0.01), 64), m.Cpmin),
        s.linear(s.log_sum_exp(s.linear(Cp_crests, np.eye(2) / -0.01), 2), m.Cp_crest),
    )
    return outputs, s


class _NeuralFoil(NamedTuple):
    """NeuralFoil of one model size, as a model for `aerosandbox.optimization._block`."""

    model_size: ModelSize
    # Whether "Cpmin" and "Cp_crest" are computed (else they are 0): only the transonic model reads them
    pressures: bool = True
    # Whether it has NeuralFoil's own inputs and outputs (`N_OWN_INPUTS`, see `evaluate_for_neuralfoil()`); then
    # `pressures` adds its boundary layer
    own: bool = False
    name = "neuralfoil"
    # With more active inputs, its tensors of third derivatives grow large, and NeuralFoil's own graph does better. The
    # jets (`jets()`) take less time than both, except for few active inputs and many directions: see
    # `aerosandbox.optimization._block._uses_jets()`.
    max_active = 6
    values_alone = True  # See `_Tape`

    @property
    def n_inputs(self) -> int:
        return N_OWN_INPUTS if self.own else N_COLUMNS

    @property
    def n_outputs(self) -> int:
        return _one_point(self.model_size, self.pressures, own=True)[1] if self.own else N_OUTPUTS

    @property
    def max_points(self):
        return N_POINTS

    def run(self, X: bytes, n: int, active: tuple) -> tuple[Any, Any]:
        """The outputs and their slopes, with a `_Sweep`; with no active inputs, the values and a `_Tape`."""
        return _run(X, n, self.model_size, active, pressures=self.pressures)

    def formulas(self, columns: list) -> cas.MX:
        if self.own:
            return _get_own_formulas(columns, self.model_size, self.pressures)
        return _get_formulas(columns, self.model_size, self.pressures)

    def tensors(self, X: bytes, n: int, active: tuple) -> tuple:
        """The outputs [point, output] and their derivatives [point, input, ..., input, output] up to the third order."""
        (Y, D1, D2, D3), _ = _run(X, n, self.model_size, active, recorder=_Jet, pressures=self.pressures)
        c = _combinations(len(active))
        D2, D3 = D2[c.pair], D3[c.triple]  # [input, ..., point, output]
        return Y, *(np.moveaxis(D, -2, 0) for D in (D1, D2, D3))

    def jets(self, X: bytes, n: int, active: tuple, directions: np.ndarray) -> tuple:
        """
        The outputs [point, output], their slopes [point, input, output] and the changes of these along the `directions`
        [direction, point, active input], [direction, point, input, output], with the sweep for `hessians()`.
        """
        size = JETS_BYTES // ((len(directions) + 1) * len(active) * _one_point(self.model_size, self.pressures, self.own)[0])
        if size < n:
            sweep = _PartedSweep(X, n, self.model_size, active, directions, max(size, 1), self.pressures)
            return sweep.outputs, sweep
        recorder = functools.partial(_DualSweep, directions)
        outputs, sweep = _run(X, n, self.model_size, active, recorder=recorder, pressures=self.pressures)
        return (outputs.value, outputs.slopes, outputs.slope_changes), sweep


def is_in_graph(expression: cas.MX) -> bool:
    """Return whether this contains NeuralFoil as a block."""
    f = cas.Function("f", cas.symvar(expression), [expression])
    return any("neuralfoil" in function.name() for function in f.find_functions())


is_in_optimization = _block.is_in_optimization  # The rule for when models become blocks


def _blend(columns: list) -> list:
    """Return the inputs of NeuralFoil from the input columns of the block. See `N_COLUMNS`."""
    fraction, directions = columns[N_INPUTS], columns[N_INPUTS + 1 :]
    return [x + fraction * d for x, d in zip(columns[:N_INPUTS], directions)]


def _get_formulas(inputs: list, model_size: ModelSize, pressures: bool = True) -> cas.MX:
    """Return the outputs [point, output] as a graph of NeuralFoil's own formulas. Without `pressures`, as `_run()`."""
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _evaluate_neuralfoil

    aero = _evaluate_neuralfoil(_blend([anp.adopt(x) for x in inputs]), model_size, pressures)
    zero = cas.MX(cas.vec(aero["CL"]).shape[0], 1)
    return cas.horzcat(*[cas.vec(aero[key]) if key in aero else zero for key in OUTPUTS])


def _to_graph(inputs: list, model_size: ModelSize, pressures: bool = True) -> cas.MX:
    if not is_in_optimization(inputs):
        return _get_formulas(inputs, model_size, pressures)
    return _block.apply(_NeuralFoil(model_size, pressures), inputs)


def _to_numbers(inputs: list, model_size: ModelSize, pressures: bool = True) -> np.ndarray:
    X = np.stack(np.broadcast_arrays(*[np.ravel(x) for x in inputs])).astype(float)
    (Y, *_), _ = _run(X.tobytes(), X.shape[1], model_size, active=(), recorder=_Values, pressures=pressures)
    return Y


def _to_formula(inputs: list, model_size: ModelSize, pressures: bool = True) -> np.ndarray:
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _evaluate_neuralfoil

    aero = _evaluate_neuralfoil(_blend(inputs), model_size, pressures)
    zero = 0 * anp.reshape(aero["CL"], -1)
    return anp.stack([anp.reshape(aero[key], -1) if key in aero else zero for key in OUTPUTS], axis=1)


def _forward(inputs: list, model_size: ModelSize, pressures: bool = True):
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
    Y, dY = [], []
    for i in range(0, n, N_POINTS):  # In parts, as in an optimization, for less memory
        part = slice(i, i + N_POINTS)
        X_part = np.ascontiguousarray(X[:, part])
        (Y_part, J, *_), _ = _run(
            X_part.tobytes(), X_part.shape[1], model_size, active, pressures=pressures
        )
        Y.append(Y_part)
        dY.append(np.einsum("pao,kap->kpo", J, T[:, :, part]))
    return Dual(np.concatenate(Y), np.concatenate(dY, axis=1))


_neuralfoil = Operation("neuralfoil", _to_numbers, _to_graph, _to_formula, _forward)


def evaluate_neuralfoil_fast(
    inputs: list, model_size: ModelSize, fraction=0.0, directions: list | None = None, pressures: bool = True
) -> dict:
    """
    See `aerosandbox.geometry.airfoil.kulfan_airfoil._evaluate_neuralfoil()`. This gives only the `OUTPUTS`.

    The inputs of NeuralFoil are `inputs[i] + fraction * directions[i]`, where `directions` are numbers, for the first
    ones of the inputs. Without `pressures`, "Cpmin" and "Cp_crest" are 0, which saves time.
    """
    directions = [*(directions or []), *[0.0] * (N_INPUTS - len(directions or []))]
    inputs = [*inputs, fraction, *directions]
    Y = _neuralfoil(inputs, model_size, pressures)
    is_scalar = all(np.ndim(x) == 0 for x in inputs)
    return {key: Y[0, i] if is_scalar else Y[:, i] for i, key in enumerate(OUTPUTS)}


def _get_own_formulas(inputs: list, model_size: ModelSize, boundary_layer: bool) -> cas.MX:
    """The outputs [point, output] of `evaluate_for_neuralfoil()` as a graph of NeuralFoil's own formulas."""
    return cas.horzcat(_own_to_formula([anp.adopt(x) for x in inputs], model_size, boundary_layer))


def _own_to_graph(inputs: list, model_size: ModelSize, boundary_layer: bool) -> cas.MX:
    if not is_in_optimization(inputs):
        return _get_own_formulas(inputs, model_size, boundary_layer)
    return _block.apply(_NeuralFoil(model_size, boundary_layer, own=True), inputs)


def _own_to_formula(inputs: list, model_size: ModelSize, boundary_layer: bool):
    """
    The outputs [point, output] of `evaluate_for_neuralfoil()` from NeuralFoil's public function, which then computes them
    in its own steps: for PyTorch and JAX, and for the graph of its formulas.
    """
    import neuralfoil as nf

    computes_itself = _neuralfoil_computes.set(True)
    try:
        aero = nf.get_aero_from_kulfan_parameters(
            dict(
                upper_weights=inputs[:8],
                lower_weights=inputs[8:16],
                leading_edge_weight=inputs[16],
                TE_thickness=inputs[17],
            ),
            *inputs[18:20],
            **dict(zip(("mach", "n_crit", "xtr_upper", "xtr_lower"), inputs[20:])),
            model_size=model_size,
            include_boundary_layer=boundary_layer,
        )
    finally:
        _neuralfoil_computes.reset(computes_itself)
    columns = []
    for field in OUTPUT_FIELDS:
        try:
            leaf: Any = functools.reduce(operator.getitem, field.key_path, aero)
        except KeyError:  # The boundary layer, which it leaves out
            continue
        columns.append(anp.reshape(leaf, (-1, math.prod(field.shape))))
    return anp.concatenate(columns, axis=1)


# Whether NeuralFoil's public functions compute in their own steps here, see `_own_to_formula()`
_neuralfoil_computes = contextvars.ContextVar("neuralfoil_computes", default=False)
# Its inputs are NeuralFoil's own, and its outputs, too: `_to_numbers()` and `_forward()` find that from their number
_own_neuralfoil = Operation("neuralfoil", _to_numbers, _own_to_graph, _own_to_formula, _forward)


def evaluate_for_neuralfoil(inputs: list, model_size: ModelSize, include_boundary_layer: bool, **options) -> Any:
    """
    NeuralFoil's outputs [..., output] in the order of `OUTPUT_FIELDS`, for its inputs in the order of `INPUT_NAMES`: one
    step of an optimization, which is a block there, with exact derivatives. NeuralFoil's public functions ask for this
    through `aerosandbox.numpy._unsolved.Unsolved.__neuralfoil__()`, instead of computing in many steps. For inputs of
    more than one axis, which NeuralFoil refuses, this returns NotImplemented, and NeuralFoil raises its error; so it does
    where NeuralFoil's own formulas are wanted (see `_own_to_formula()`), for `options` of a later NeuralFoil, and for a
    NeuralFoil whose inputs or outputs differ from those this was written for (`HAS_OWN_LAYOUT`).
    """
    declines = options or not HAS_OWN_LAYOUT or _neuralfoil_computes.get() or len(inputs) != N_OWN_INPUTS
    if declines or any(np.ndim(x) > 1 for x in inputs):
        return NotImplemented
    Y = _own_neuralfoil(list(inputs), model_size, include_boundary_layer)
    return Y[0] if all(np.ndim(x) == 0 for x in inputs) else Y
