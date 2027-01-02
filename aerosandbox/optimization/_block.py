"""
An outside function as one block in the graph of an optimization, with exact first and second derivatives.

A model computes outputs Y [point, output] from inputs X [point, input], each point on its own, with its own code (NumPy,
PyTorch, JAX). `apply()` adds it to a graph of CasADi as a single node: a `casadi.Callback`, which gets values, Jacobians
and Hessians from the model. Since the points do not depend on each other, the Jacobian and the Hessian that CasADi sees
are block-diagonal, one block per point.

A model is hashable, and has:
- `name`, `n_inputs`, `n_outputs`, and `max_points`, the most points in one block (or None for any number);
- `run(X: bytes, n: int, active: tuple) -> ((Y, J, ...), sweep)`: for n points, Y [point, output] and its slopes J [point,
  active input, output] along the `active` inputs; `sweep.hessian(g)` [point, active input, active input] is the Hessian of
  the sum of g * Y, for g [point, output];
- `values_alone = True`, optionally: then a run with no `active` inputs gives the values only, for the optimizer's values
  alone, and its sweep has `with_slopes(active)`, which gives what `run(X, n, active)` would, from what the run kept;
- `tensors(X: bytes, n: int, active: tuple) -> (Y, D1, D2, D3)`, optionally: the outputs, and their derivatives
  [point, active input, ..., active input, output] of order 1 to 3, for the third derivatives. These occur if the objective or a constraint contains a derivative, such as a stability derivative;
- `jets(X: bytes, n: int, active: tuple, directions) -> ((Y, J, dJ), sweep)`, optionally, and used instead of the tensors:
  Y and J with the changes dJ [direction, point, active input, output] of J along `directions` [direction, point, active
  input], and `sweep.hessians(weights)`, for each pair (g, j) in `weights` the Hessian of the sum of g * Y and its change
  along direction j, [point, active input, active input]: the third derivatives along only the directions that CasADi
  asks for;
- `formulas(columns: list[cas.MX]) -> cas.MX`: else, or for more active inputs than its `max_active`, if it has one, the
  outputs as a graph of CasADi, from one column per input. It may raise an error instead;
- `sparse = True`, optionally, if its derivatives are 0 at all points but some `rows`, distinct indices of points [row],
  which depend on X: then `run` returns ((Y, J, rows), sweep) and `tensors` (Y, D1, D2, D3, rows), with J and D1 to D3
  at the rows only, [row, ...], and `sweep.hessian(g)` takes g [row, output] and gives [row, active input, active input].
  The derivatives of the block are computed at the rows only. Such a model has no `jets` (its block raises an error).

`apply_on_grid()` adds a model at the points of a grid M x N, as of the points and the vortices of a vortex method, whose
inputs broadcast to it: each has the entries of its own shape only, (M, N), (M, 1), (1, N) or (1, 1), so that a vector costs
the work and the memory of its own entries in the graph and its derivatives, not of the grid's. Such a model has
`run_on_grid(inputs, grid, active)`, which takes these arrays [m, n] and returns what `run()` does, with the rows as indices of
the grid's points in NumPy's order (see `_GridBlock`).
"""

import contextvars
import functools
import itertools
import math
import re
import threading
import weakref
from typing import Any, NamedTuple, cast

import casadi as cas
import numpy as np


def _zero_rule(product, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    `product(a, b)`, sums of products of the entries of a and b (as `np.matmul()`), where a zero times anything is 0,
    as in the models: a slope of an output that the optimizer does not ask for may be infinite or NaN. Only if the plain
    result has inf or NaN does this cost more: then the finite entries as usual, and the others only where the other
    factor is not 0, by their signs, in products of the same size.
    """
    result = product(a, b)
    if np.isfinite(result).all():
        return result

    def reaches(x, y):
        return product(x.astype(float), y.astype(float)) > 0

    a_up, a_down, b_up, b_down = a == np.inf, a == -np.inf, b == np.inf, b == -np.inf
    up = reaches(a_up, b > 0) | reaches(a_down, b < 0) | reaches(a > 0, b_up) | reaches(a < 0, b_down)
    down = reaches(a_up, b < 0) | reaches(a_down, b > 0) | reaches(a > 0, b_down) | reaches(a < 0, b_up)
    is_nan = reaches(np.isnan(a), b != 0) | reaches(a != 0, np.isnan(b)) | (up & down)
    result = product(np.where(np.isfinite(a), a, 0.0), np.where(np.isfinite(b), b, 0.0))
    return np.where(is_nan, np.nan, np.where(up, np.inf, np.where(down, -np.inf, result)))


def _einsum(subscripts: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`np.einsum()` of two factors, where a zero times anything is 0, see `_zero_rule()`."""
    return _zero_rule(functools.partial(np.einsum, subscripts), a, b)


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`a @ b`, where a zero times anything is 0, see `_zero_rule()`."""
    return _zero_rule(np.matmul, a, b)


class _NewestRuns(threading.local):
    """
    The results of the models at the inputs of the current point. The optimizer asks for values, Jacobian and Hessian at
    one point, one by one. A value call computes what the solve will ask for next, guessed from the last points: while
    `eager`, it runs with slopes, else it takes the values alone (of a model with `values_alone`), which a Jacobian
    continues with slopes. A value call marks its new results "unused". A derivative call at marked results clears their
    mark and sets `eager`: a Jacobian, a Hessian, or a block with directions, also one inside the constraints (as for a
    stability derivative). Results that leave the newest `calls` inputs (below) still marked clear `eager`. Where a
    problem has as many calls as distinct inputs at a point, as the solar seaplane, accepted steps take no split run but
    the first after a rejected trial, and only a line search's first rejected trial runs with slopes. With more calls
    (Feather: 180 for 149 inputs), a trial after a rejected one runs with slopes until the first trial's results leave
    (31 inputs), and marks of a rejected trial that leave during the next accepted point split the rest of its runs.
    (Clearing all marks at each derivative call would avoid that, but the blocks with directions inside Feather's
    constraints then keep `eager` on: 8.6 s per L-BFGS iteration instead of 4.2.) Sweeps stay for the Hessian with the
    exact one only (`exact_hessian`, which a solve sets).

    One evaluation at a point asks for at most as many inputs as it has calls of blocks (`calls`, which a solve sets). A
    solve keeps the runs of two points, the current one and the one before, to which IPOPT goes back after a rejected
    trial: the `calls` most recently used inputs (`inputs`), and the `calls` before them (`before`), the least recently
    used going first. So inputs that do not move with the variables stay, which a new point's inputs would push out of
    one point's worth. Sweeps (and continuations) are only for the Hessian at the current point: those of `before` go.
    Each thread has its own.
    """

    def __init__(self):
        # For each input (X, n, model, active, type(model)), its results: "values", "run", "tensors" (of the model's
        # methods), and the jets for each directions.tobytes(). The least recently used first; see above.
        self.inputs, self.before = {}, {}
        self.with_tensors = set()  # The blocks (n, model, active) whose tensors were needed since the last `forget_runs()`
        # Set by a solve, see above: the most inputs kept (None for all, until `forget_runs()`), and its Hessian
        self.calls, self.exact_hessian = None, True
        self.eager = True  # Whether a Jacobian followed the last value call, see above

    def takes_values_alone(self, model) -> bool:
        """Whether a value call takes the values alone, see above."""
        return not self.eager and getattr(model, "values_alone", False)

    def at(self, X, n, model, active, call: str | None = None) -> dict:
        """
        The results at these inputs, now the most recently used. The `call` that asks for them, "values" or "derivatives",
        tells whether a Jacobian followed a value call (see above): a value call's new results are "unused" until one does.
        """
        key = (X, n, model, active, type(model))  # (Models of two classes may be equal tuples)
        results = self.inputs.pop(key, None)
        if results is None:
            results = self.before.pop(key, {})
            if self.calls is not None and self.inputs and len(self.inputs) >= self.calls:
                oldest = next(iter(self.inputs))
                self.before[oldest] = _without_sweeps(self.inputs.pop(oldest))
                if self.before[oldest].pop("unused", False):  # No Jacobian followed the values at its point
                    self.eager = False
                if len(self.before) > self.calls:
                    del self.before[next(iter(self.before))]
        if call == "values" and not results:
            results["unused"] = True
        elif call == "derivatives" and results.pop("unused", False):
            self.eager = True
        self.inputs[key] = results
        return results

    def get_values(self, X, n, model, active) -> np.ndarray:
        """
        Return the outputs Y, for a value call that takes the values alone: from a run or tensors at these inputs if there
        is one, else from a run without slopes.
        """
        results = self.at(X, n, model, active)
        if "run" in results:
            return results["run"][0][0]
        if "tensors" in results:
            return results["tensors"][0]
        if "values" not in results:
            (Y, *_), sweep = model.run(X, n, ())
            results["values"] = Y, sweep.with_slopes
        return results["values"][0]

    def get(self, X, n, model, active, needs_sweep=False) -> tuple:
        """Run, or reuse the run at these inputs, or continue the run of their values. Its sweep stays for a Hessian."""
        results = self.at(X, n, model, active)
        if "run" not in results or (needs_sweep and results["run"][1] is None):
            _, with_slopes = results.pop("values", (None, None))
            outputs, sweep = with_slopes(active) if with_slopes else model.run(X, n, active)
            results["run"] = tuple(outputs), sweep if self.exact_hessian or needs_sweep else None
        return results["run"]

    def get_tensors(self, X, n, model, active, call: str | None = "derivatives") -> tuple:
        """Return `model.tensors()`, the values and the derivatives up to the third order, computed once for each X."""
        results = self.at(X, n, model, active, call)
        if "tensors" not in results:
            with np.errstate(all="ignore"):
                results["tensors"] = model.tensors(X, n, active)
            self.with_tensors.add((n, model, active))
        return results["tensors"]

    def get_jets(self, X, directions: np.ndarray, n, model, active) -> tuple:
        """Return `model.jets()` along the directions [direction, point, active input], computed once for each X and these."""
        results, key = self.at(X, n, model, active, "derivatives"), directions.tobytes()
        if key not in results:
            with np.errstate(all="ignore"):
                results[key] = model.jets(X, n, active, directions)
        return results[key]


def keep_for_next_probe(previous: dict) -> None:
    """
    Keep the blocks that can evaluate values alone (NeuralFoil, not user black boxes). Only this point's inputs, and
    no sweeps. The next probe looks up the same key as a solve: input bytes, point count, model and active inputs.
    """
    for key, results in newest_runs.inputs.items():
        if getattr(key[2], "values_alone", False):
            previous[key] = _without_sweeps(results)


def _without_sweeps(results: dict) -> dict:
    """The results without sweeps and continuations, which only a Hessian or Jacobian at the current point needs."""
    for name in ("run", "values"):
        if name in results:
            results[name] = results[name][0], None
    for key in [key for key in results if type(key) is bytes]:  # Jets, whose sweep goes with them
        del results[key]
    return results


newest_runs = _NewestRuns()
_blocks = {}
_live = weakref.WeakValueDictionary()  # All blocks, by the hash of their function of CasADi
_kept = set()  # Blocks in expressions that users got, which do not keep them alive


def keep_blocks(expression: cas.MX) -> None:
    """Keep the blocks of an expression for good: it goes to the user, and CasADi takes no reference to them."""
    if _live:
        f = cas.Function("f", cas.symvar(expression), [expression])
        _kept.update(filter(None, map(_live.get, map(hash, f.find_functions()))))


def forget_runs():
    """Free the memory of the results of the last evaluations."""
    newest_runs.inputs.clear()
    newest_runs.before.clear()
    newest_runs.with_tensors.clear()
    newest_runs.eager = True


def function_of(expressions: list[cas.MX]) -> cas.Function | None:
    """
    Return expressions as one function, for `count_calls()` and `contain_derivatives()`, which then need not make it each:
    that takes long for a large problem. None if there are no blocks.
    """
    if not _live or not expressions:
        return None
    return cas.Function("f", cas.symvar(cas.veccat(*expressions)), expressions)


def _calls(f: cas.Function) -> list[tuple[int, int]]:
    """Return the calls of blocks (and of their derivatives) among a function's steps, as their numbers and the hashes of
    their functions. The function keeps them, since `count_calls()` and `contain_derivatives()` look at the same one."""
    calls = getattr(f, "_block_calls", None)
    if calls is None:
        ours = {hash(g) for g in f.find_functions() if hash(g) in _live}
        calls = [
            (k, key)
            for k in range(f.n_instructions() if ours else 0)
            if f.instruction_id(k) == cas.OP_CALL and (key := hash(f.instruction_MX(k).which_function())) in ours
        ]
        setattr(f, "_block_calls", calls)
    return calls


def count_calls(expression: cas.MX | cas.Function | None) -> int:
    """
    Return how many calls of blocks (and of their derivatives) an expression has: one evaluation needs as many runs. It may
    be given as its `function_of()`.
    """
    f = expression if expression is None or isinstance(expression, cas.Function) else function_of([expression])
    if f is None:  # No blocks
        return 0
    return len(_calls(f))


def has_callbacks(expression: cas.MX) -> bool:
    """Return whether an expression contains functions of Python, such as blocks, which CasADi cannot compile."""
    f = cas.Function("f", cas.symvar(expression), [expression])
    return any(g.class_name() == "CallbackInternal" for g in f.find_functions())


# While the engine translates a step of an array (a model), of each of its inputs as CasADi gets it, by `id()`, whether it
# depends on an input of an `Opti`: known from the array's graph, so that `is_in_optimization()` need not search CasADi's
# graph, which takes some milliseconds for the inputs of a model at the end of a long computation.
known_inputs: contextvars.ContextVar[dict[int, bool] | None] = contextvars.ContextVar("known_inputs", default=None)


def is_in_optimization(inputs: list) -> bool:
    """
    Return whether these depend on variables or parameters of an `Opti`, or of a `casadi.Opti`: only then do models
    become blocks. Other graphs of CasADi keep the models' formulas, so that users can still expand their own functions
    to SX, generate C code from them, and save them, all of which CasADi cannot do with a `casadi.Callback`.
    """
    expressions = [x for x in inputs if type(x) is cas.MX]  # (Only these have symbols.)
    known = known_inputs.get()
    if known is not None and all(id(x) in known for x in expressions):
        return any(known[id(x)] for x in expressions)
    return bool(expressions) and any(
        re.match(r"opti\d*_", symbol.name()) for symbol in cas.symvar(cas.veccat(*expressions))
    )


def contain_derivatives(columns: list[cas.MX], steps: cas.Function | None = None) -> list[bool]:
    """
    Return for each column whether it contains a derivative of a block, such as a stability derivative. `steps`, if given,
    is a `function_of()` the columns and possibly more expressions after them.
    """
    f = function_of(columns) if steps is None or not columns else steps
    if f is None:  # No blocks, or no columns
        return [False] * len(columns)
    is_derivative = set()
    for g in f.find_functions():
        block = _live.get(hash(g))
        if block is not None and not (isinstance(block, _Block) and block.n_directions == 0 and not block.is_gradient):
            is_derivative.add(hash(g))
    calls = [k for k, key in _calls(f) if key in is_derivative]
    if not calls:
        return [False] * len(columns)
    # A column contains one if it is built on the results of such a call: with a symbol in place of each, if it contains one
    results, symbols = [], []
    for k in calls:
        call = f.instruction_MX(k)
        for i in range(call.n_out()):
            results.append(call.get_output(i))
            symbols.append(cas.MX.sym(f"call_{k}_{i}", results[-1].sparsity()))
    marks = {hash(symbol) for symbol in symbols}
    return [any(hash(s) in marks for s in cas.symvar(c)) for c in cas.graph_substitute(columns, results, symbols)]


def _get_block(*args, kind: type | None = None) -> "_Block":
    """
    Return a block, a new one if necessary. CasADi needs these to stay alive, so all problems share them. A model with a
    dictionary `blocks` keeps its own there, so they go when the model goes. Others are kept for good.
    """
    kind = kind or _Block
    blocks = getattr(args[4], "blocks", _blocks)
    key = kind, *args
    if key not in blocks:
        blocks.setdefault(key, kind(*args))
    return blocks[key]


def apply(model, inputs: list) -> cas.MX:
    """
    Return the outputs [point, output] of a model for inputs given as one column (or number) each. Only the inputs that are
    `cas.MX` have derivatives.
    """
    n = max(
        x.numel() if isinstance(x, (cas.MX, cas.DM)) else np.size(x) for x in inputs
    )

    def column(x):
        """Return an input for each point. Constants are made with NumPy."""
        if type(x) is cas.MX:
            # (Repeated, not multiplied by ones: see `_casadi_engine._spread()`)
            x = cas.vec(x) if x.size2() > 1 else x
            return cas.vec(cas.repmat(x, 1, n)) if x.numel() == 1 < n else x
        if isinstance(x, cas.DM):
            return cas.vec(x) * cas.DM.ones(n)
        if type(x) in (float, int, np.float64):  # (The same, in less time)
            return cas.DM([float(x)] * n)
        return cas.DM(np.broadcast_to(np.ravel(x, "F"), n).astype(float).tolist())

    X = cas.horzcat(*map(column, inputs))
    active = tuple(i for i, x in enumerate(inputs) if type(x) is cas.MX)
    return cas.vertcat(
        *[
            _get_block(model.name, False, 0, x.shape[0], model, active)(x)
            for x in cas.vertsplit(X, model.max_points or max(n, 1))
        ]
    )


class _Block(cas.Callback):
    """
    A model for n points as a function of CasADi: the outputs Y for the inputs X, both [point, entry].

    Or, for weights g [point, output], the gradient by X of the sum of g * Y. Or, for either of these, its changes along
    some directions dX (and dg). From these, CasADi gets the Jacobian and the Hessian of an optimization problem.
    """

    def __init__(self, name, is_gradient: bool, n_directions: int, n, model, active):
        super().__init__()
        self.is_gradient, self.n_directions = is_gradient, n_directions
        self.key = n, model, active
        if getattr(model, "sparse", False) and hasattr(model, "jets"):
            raise TypeError(f"{model.name} is sparse and has jets, which `_block` does not take at its rows only.")

        # CasADi also passes the result to its derivatives. They don't need it, so its sparsity is empty there.
        X = cas.Sparsity.dense(*self._input_shape(n, model))
        Y = cas.Sparsity.dense(n, model.n_outputs)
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
        _live[hash(self)] = self

    has_forward = has_jac_sparsity = has_eval_buffer = lambda self, *args: True

    @staticmethod
    def _input_shape(n, model) -> tuple[int, int]:
        """The shape of the inputs X."""
        return n, model.n_inputs

    def _of_directions(self, name, n_directions, kind) -> cas.Function:
        """A derivative of a block with directions, "forward" or "reverse" (see `_Contraction`)."""
        return _Contraction.of(name, self, n_directions, self, kind)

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
        n, model, active = self.key
        X, Y = cas.DM(1, model.n_inputs), cas.DM.ones(1, model.n_outputs)
        X[0, list(active)] = 1
        output, input = X if self.is_gradient else Y, (X, 0 * X, Y)[iind]
        return cas.kron(cas.sparsify(output.T @ input), cas.DM.eye(n)).sparsity()

    def get_forward(self, nfwd, name, inames, onames, opts):
        if self.n_directions > 0:
            return self._of_directions(name, nfwd, "forward")
        return _get_block(name, self.is_gradient, nfwd, *self.key, kind=type(self))

    def get_reverse(self, nadj, name, inames, onames, opts):
        if self.n_directions > 0:
            return self._of_directions(name, nadj, "reverse")
        if not self.is_gradient:
            return _get_block(name, True, 0, *self.key, kind=type(self))

        # Second derivatives are symmetric, so these are changes along directions again: of the gradient and of the values
        forward = self.forward(nadj)
        inputs = [cas.MX.sym("x", forward.sparsity_in(i)) for i in range(5)]
        X, _, g, _, dX = inputs
        values = _get_block(self.key[1].name, False, 0, *self.key, kind=type(self))
        dY = values.forward(nadj)(X, 0, dX)
        results = [forward(X, 0, g, 0, dX, 0, 0), cas.MX(*dY.shape), dY]
        return cas.Function(name, inputs, results)

    @functools.cached_property
    def _graph(self) -> cas.Function:
        """
        The same function as a graph of CasADi, for the still higher derivatives.

        These are rare: they occur if the objective or a constraint contains a derivative. Up to the third, the model's
        tensors give them (see `_Tensor`), or else its own formulas.
        """
        n, model, active = self.key
        inputs = [cas.MX.sym("x", s) for s in self._inputs]
        limit = getattr(model, "max_active", None)
        if hasattr(model, "tensors") and (limit is None or len(active) <= limit):
            f = cas.Function("values", inputs[:1], [_get_tensor(0, n, model, active)(inputs[0])])
        else:
            columns = [cas.MX.sym("x", n) for _ in range(model.n_inputs)]
            Y = model.formulas(columns)
            is_active = [i in active for i in range(model.n_inputs)]
            f = cas.Function("values", columns, [Y], {"is_diff_in": is_active})
            f = cas.Function("values", inputs[:1], [f(*cas.horzsplit(inputs[0]))])
        f = f.reverse(1) if self.is_gradient else f
        result = f.forward(self.n_directions)(*inputs)
        return cas.Function(self.name(), inputs, [cas.densify(result)])

    def eval_buffer(self, arg, res):
        """Read the inputs and write the result in the memory of CasADi, where matrices are stored column by column."""
        n, model, active = self.key
        n_inputs, n_outputs, active = model.n_inputs, model.n_outputs, list(active)
        sparse = getattr(model, "sparse", False)

        def read(i, n_columns):
            """Input i as [..., column, row]."""
            return np.frombuffer(arg[i]).reshape(-1, n_columns, n)[..., rows]

        def at_points(x):
            """x [..., row] at all points, 0 at the others."""
            if not sparse:
                return x
            result = np.zeros((*x.shape[:-1], n))
            result[..., rows] = x
            return result

        with np.errstate(all="ignore"):  # The optimizer may try inputs that give NaN
            needs_sweep = self.is_gradient and self.n_directions > 0
            # If the third derivatives were needed here, the second ones are known already. If they were needed at other
            # inputs, they will be at these, too: then the tensors give the values and the Jacobian, instead of a run. Values
            # alone (see `_NewestRuns`) take neither, unless they are known.
            # (The inputs as bytes once: each copy of them would be hashed again, which costs as much as a small run.)
            X = bytes(arg[0])
            is_values = not self.is_gradient and self.n_directions == 0
            tensors = newest_runs.at(X, *self.key, "values" if is_values else "derivatives").get("tensors")
            values_alone = is_values and newest_runs.takes_values_alone(model)
            if tensors is None and self.key in newest_runs.with_tensors and not values_alone:
                tensors = newest_runs.get_tensors(X, *self.key, call=None)
            rows = []
            if tensors is not None:
                Y, J, D2, _, *rows = tensors
            elif values_alone:
                Y = newest_runs.get_values(X, *self.key)
            else:
                (Y, J, *rows), sweep = newest_runs.get(X, *self.key, needs_sweep=needs_sweep)
            rows = rows[-1] if sparse and rows else slice(None)  # The points with derivatives
            if not is_values and type(rows) is np.ndarray and rows.size == 0:  # None: all derivatives are 0
                np.frombuffer(res[0])[:] = 0
                return 0
            if self.is_gradient:
                g = read(2, n_outputs)
                result = np.zeros((max(self.n_directions, 1), n_inputs, n))
                changes = 0
                if self.n_directions > 0:
                    if tensors is not None:
                        H = _einsum("pijo,op->pij", D2, g[0])
                    else:
                        H = sweep.hessian(g[0].T)
                    dX = read(4, n_inputs)[:, active]
                    changes = _einsum("nij,djn->din", H, dX)
                    g = read(6, n_outputs)  # From here on, the changes of g
                result[:, active] = at_points(changes + _einsum("nio,don->din", J, g))
            elif self.n_directions > 0:
                result = at_points(_einsum("nio,din->don", J, read(2, n_inputs)[:, active]))
            else:
                result = Y.T
        np.frombuffer(res[0])[:] = result.ravel()
        return 0


def apply_on_grid(model, inputs: list) -> cas.MX:
    """
    Return the outputs [point, output] of a model at the points of a grid M x N, in NumPy's order (row by row), for inputs
    that broadcast to it: matrices of CasADi, arrays or numbers of the shapes (M, N), (M, 1), (1, N) or (1, 1). Each takes
    its own entries only (see `_GridBlock`). Only the inputs that are `cas.MX` have derivatives.
    """
    shapes = tuple(
        (1,) * (2 - len(shape)) + tuple(shape)
        for shape in (x.shape if isinstance(x, (cas.MX, cas.DM)) else np.shape(x) for x in inputs)
    )
    grid = max(shape[0] for shape in shapes), max(shape[1] for shape in shapes)
    if any(shape[i] not in (1, grid[i]) for shape in shapes for i in range(2)):
        raise ValueError(f"The inputs of {model.name} have the shapes {shapes}, which do not broadcast to one grid.")

    def column(x, shape):
        """The entries of an input, row by row, as one column."""
        if type(x) is cas.MX:
            return x if shape[1] == 1 else cas.vec(x if shape[0] == 1 else x.T)
        return cas.DM(np.ravel(x.full() if isinstance(x, cas.DM) else np.asarray(x, float)).tolist())

    X = cas.vertcat(*map(column, inputs, shapes))
    active = tuple(i for i, x in enumerate(inputs) if type(x) is cas.MX)
    return _get_block(model.name, False, 0, grid[0] * grid[1], _Grid(model, grid, shapes, hash((model, grid, shapes))), active, kind=_GridBlock)(X)


class _Grid(NamedTuple):
    """
    A model at the points of a grid, as `apply_on_grid()` gives it to a block: the inputs X are the entries of each input of
    the model, of its shape in `shapes`, row by row, one input after the other. Its `run()` is the model's `run_on_grid()`.
    """

    model: Any
    grid: tuple[int, int]
    shapes: tuple[tuple[int, ...], ...]
    digest: int  # The hash of the others, found once: each call of a block looks its results up by it
    max_points = None

    def __hash__(self) -> int:
        return self.digest

    @property
    def name(self) -> str:
        return self.model.name

    @property
    def n_inputs(self) -> int:
        return self.model.n_inputs

    @property
    def n_outputs(self) -> int:
        return self.model.n_outputs

    @property
    def sparse(self) -> bool:
        return getattr(self.model, "sparse", False)

    @property
    def size(self) -> int:
        """The number of entries of X."""
        return _starts_of(self.shapes)[-1]

    def run(self, X: bytes, n: int, active: tuple) -> tuple:
        entries, starts = np.frombuffer(X), _starts_of(self.shapes)
        inputs = [entries[start:end].reshape(shape) for start, end, shape in zip(starts, starts[1:], self.shapes)]
        return self.model.run_on_grid(inputs, self.grid, active)

    def indices(self, points: np.ndarray, inputs) -> np.ndarray:
        """The places in X of some inputs at some points of the grid (their numbers in NumPy's order): [point, input]."""
        rows, columns = np.divmod(points, self.grid[1])
        starts = _starts_of(self.shapes)
        places = [
            np.full(points.shape, starts[i]) + (rows * n if m > 1 else 0) + (columns if n > 1 else 0)
            for i in inputs
            for m, n in [self.shapes[i]]
        ]
        return np.stack(places, axis=-1) if places else np.zeros((*points.shape, 0), int)


@functools.lru_cache(maxsize=64)
def _starts_of(shapes: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
    """Where the entries of each input start in X, and where the last one ends."""
    return tuple(itertools.accumulate((math.prod(shape) for shape in shapes), initial=0))


@functools.lru_cache(maxsize=64)
def _places_of(model: _Grid, active: tuple) -> np.ndarray:
    """`model.indices()` of the active inputs at all points, [point, active input], found once for the blocks of a model."""
    return model.indices(np.arange(model.grid[0] * model.grid[1]), active)


@functools.lru_cache(maxsize=64)
def _spreads_of(model: _Grid) -> tuple[cas.Sparsity, ...]:
    """
    For each input, which of its entries each point takes, [point, entry], from the grid's structure: the point (r, c) of
    a grid M x N takes the entry (r or 0, c or 0) of an input of shape (m, n), so the pattern is the Kronecker product of
    an identity M x M (or a column of M ones, if m is 1) with an identity N x N (or a column of N ones, if n is 1).
    """
    (M, N), spreads = model.grid, []
    for m, n in model.shapes:
        along_rows = cas.Sparsity.diag(M) if m > 1 else cas.Sparsity.dense(M, 1)
        along_columns = cas.Sparsity.diag(N) if n > 1 else cas.Sparsity.dense(N, 1)
        spreads.append(cas.kron(along_rows, along_columns))
    return tuple(spreads)


class _GridBlock(_Block):
    """
    A block of a model at the points of a grid (`_Grid`, see `apply_on_grid()`). Its input X is one column of the entries of
    all inputs, each of its own shape, so that a vector takes the work of its own entries only, in the graph and in its
    derivatives. The derivatives at a point go to the entries of the inputs there; a gradient sums them over the points
    that share an entry, with the rows of a sparse model only. Only the outputs have an entry for each point. Its
    derivatives with directions, as a stability derivative needs them, are those of the block at all points, with the
    inputs broadcast to them (see `_graph`).
    """

    @staticmethod
    def _input_shape(n, model) -> tuple[int, int]:
        return model.size, 1

    def _of_directions(self, name, n_directions, kind) -> cas.Function:
        return _derivative_graph(self, n_directions, kind == "forward")

    def get_jac_sparsity(self, oind, iind, symmetric):
        if self.n_directions > 0:
            return self._graph.jac_sparsity(oind, iind)
        n, model, active = self.key
        if self.is_gradient and iind == 1:
            return cas.Sparsity(model.size, n * model.n_outputs)
        # Which entries of X each point takes, [point, entry], from the grid's structure, not from a list of the pairs
        takes = cas.horzcat(
            *[s if i in active else cas.Sparsity(*s.shape) for i, s in enumerate(_spreads_of(model))]
        )
        if not self.is_gradient:  # Each output at a point, as CasADi stores them, by the entries there
            return cas.repmat(takes, model.n_outputs, 1)
        if iind == 0:  # The entries at the same point
            return cas.mtimes(takes.T, takes)
        return cas.repmat(takes.T, 1, model.n_outputs)

    @functools.cached_property
    def _graph(self) -> cas.Function:
        """
        The same function as a graph of CasADi: the block of the model at all points, with the inputs broadcast to them by a
        sparse matrix, for the higher derivatives.
        """
        n, model, active = self.key
        inputs = [cas.MX.sym("x", s) for s in self._inputs]
        spread = cas.DM(cas.diagcat(*_spreads_of(model)), 1.0)  # [(input, point), entry]
        X = cas.MX.sym("x", model.size)
        block = _get_block(model.name, False, 0, n, model.model, active)
        f = cas.Function("values", [X], [block(cas.reshape(cas.mtimes(spread, X), n, model.n_inputs))])
        f = f.reverse(1) if self.is_gradient else f
        result = f.forward(self.n_directions)(*inputs)
        return cas.Function(self.name(), inputs, [cas.densify(result)])

    def eval_buffer(self, arg, res):
        """Read the inputs and write the result in the memory of CasADi, where matrices are stored column by column."""
        n, model, active = self.key
        n_outputs, size, k = model.n_outputs, model.size, max(self.n_directions, 1)
        with np.errstate(all="ignore"):  # The optimizer may try inputs that give NaN
            X = bytes(arg[0])
            is_values = not self.is_gradient and self.n_directions == 0
            newest_runs.at(X, *self.key, "values" if is_values else "derivatives")
            needs_sweep = self.is_gradient and self.n_directions > 0
            (Y, J, *rows), sweep = newest_runs.get(X, *self.key, needs_sweep=needs_sweep)
            if is_values:
                np.frombuffer(res[0]).reshape(n_outputs, n)[:] = Y.T  # (Without a copy of ones that take no memory)
                return 0
            rows = rows[-1] if model.sparse else np.arange(n)  # The points with derivatives
            if rows.size == 0:  # All derivatives are 0
                np.frombuffer(res[0])[:] = 0
                return 0
            entries = _places_of(model, active)[rows]  # [row, active input]

            def read(i):
                """Weights of the outputs, at the rows: [direction, output, row]."""
                return np.frombuffer(arg[i]).reshape(-1, n_outputs, n)[..., rows]

            if self.is_gradient:
                g, changes = read(2), 0
                if self.n_directions > 0:
                    dX = np.frombuffer(arg[4]).reshape(k, size)[:, entries]  # [direction, row, active input]
                    changes = _einsum("rij,drj->dri", sweep.hessian(g[0].T), dX)
                    g = read(6)  # From here on, the changes of g
                weights = changes + _einsum("rio,dor->dri", J, g)  # [direction, row, active input]
                # The sum over the points that share an entry, for each direction
                places = entries + size * np.arange(k)[:, None, None]
                result = np.bincount(places.ravel(), np.ravel(weights), minlength=k * size)
            else:
                dX = np.frombuffer(arg[2]).reshape(k, size)[:, entries]
                result = np.zeros((k, n_outputs, n))
                result[..., rows] = _einsum("rio,dri->dor", J, dX)
        np.frombuffer(res[0])[:] = result.ravel()
        return 0


class _Contraction(cas.Callback):
    """
    A derivative of a block with directions, which constraints on derivatives (such as stability derivatives) contain: the
    function `reference`, CasADi's graph of it from the model's tensors or formulas, but computed with NumPy from the
    model's jets along the directions dX, or else from its tensors. The graph copies its inputs through several levels of
    functions, and NeuralFoil's formulas are large products of matrices, which made the Hessians of such problems slow.
    Its own derivatives are those of the graph, except the changes of a reverse derivative, which the Hessian needs. The
    graph is made only when CasADi asks for them or for its sparsity, since making it takes long (seconds for NeuralFoil's
    formulas): a Jacobian alone needs neither.

    `kind` is "forward" or "reverse" (of a block with directions), or "forward of reverse" (of a reverse contraction): the
    derivative along `n_directions` directions of `parent`.
    """

    @staticmethod
    def of(name, parent: "_Block | _Contraction", n_directions: int, block: "_Block", kind: str) -> cas.Function:
        """Return the faster function if the block has tensors or jets and its outputs are dense or empty, else the graph."""
        _, model, active = block.key
        limit = getattr(model, "max_active", None)
        has_tensors = hasattr(model, "tensors") and (limit is None or len(active) <= limit)
        _, outputs = _derivative_sparsities(parent, n_directions, kind != "reverse")
        if block.is_gradient or not (has_tensors or hasattr(model, "jets")) or not all(s.is_dense() or s.nnz() == 0 for s in outputs):
            return _derivative_graph(parent, n_directions, kind != "reverse")
        contractions = block.__dict__.setdefault("_contractions", {})  # They stay alive with the block, as CasADi needs
        if (name, kind) not in contractions:
            contractions[name, kind] = _Contraction(name, parent, n_directions, block, kind)
        return contractions[name, kind]

    def __init__(self, name, parent: "_Block | _Contraction", n_directions: int, block: "_Block", kind: str):
        super().__init__()
        self.parent, self.n_derivatives, self.block, self.kind = parent, n_directions, block, kind
        self._inputs, self._outputs = _derivative_sparsities(parent, n_directions, kind != "reverse")
        self.uses_jets = _uses_jets(block)
        self.construct(name)
        _live[hash(self)] = self

    @functools.cached_property
    def reference(self) -> cas.Function:
        """The same function as a graph of CasADi."""
        return _derivative_graph(self.parent, self.n_derivatives, self.kind != "reverse")

    has_eval_buffer = has_jac_sparsity = lambda self, *args: True

    def get_n_in(self):
        return len(self._inputs)

    def get_n_out(self):
        return len(self._outputs)

    def get_sparsity_in(self, i):
        return self._inputs[i]

    def get_sparsity_out(self, i):
        return self._outputs[i]

    def get_jac_sparsity(self, oind, iind, symmetric):
        return self.reference.jac_sparsity(oind, iind)

    def has_forward(self, nfwd):
        return True

    def has_reverse(self, nadj):
        return True

    def get_forward(self, nfwd, name, inames, onames, opts):
        if self.kind == "reverse":
            return _Contraction.of(name, self, nfwd, self.block, "forward of reverse")
        return self.reference.forward(nfwd)

    def get_reverse(self, nadj, name, inames, onames, opts):
        return self.reference.reverse(nadj)

    def eval_buffer(self, arg, res):
        n, model, active = self.block.key
        n_in, n_out, k, a = model.n_inputs, model.n_outputs, self.block.n_directions, list(active)
        # The points with derivatives: all, or the rows of a sparse model (whose results are 0 at the others)
        tensors, rows, n_rows = None, slice(None), n
        if not self.uses_jets:
            tensors = newest_runs.get_tensors(bytes(arg[0]), n, model, active)
            if getattr(model, "sparse", False):
                rows = tensors[4]
                n_rows = len(rows)
        if n_rows == 0:  # Then all results are 0
            for buffer in res:
                if buffer is not None:
                    np.frombuffer(buffer)[:] = 0
            return 0

        def read(i, *shape, size=n_in):
            """Input i as [row, *shape, size]. For changes of the inputs, only the active ones. CasADi gives no zeros."""
            if arg[i] is None:
                return np.zeros((n_rows, *shape, len(a) if size == n_in else size))
            x = np.frombuffer(arg[i]).reshape(-1, n).T[rows].reshape(n_rows, *shape, size)
            return x[..., a] if size == n_in else x

        def read_weights(i, *shape):
            """Input i as [point, *shape, output]: weights of the outputs."""
            return read(i, *shape, size=n_out)

        def place(x):
            """The active inputs of the last axis into all inputs."""
            result = np.zeros((*x.shape[:-1], n_in))
            result[..., a] = x
            return result

        dX = read(2, k)  # [point, direction, active input]
        with np.errstate(all="ignore"):
            if self.uses_jets:
                results = self._from_jets(arg, read, read_weights, place, dX)
            else:
                results = self._from_tensors(tensors, read, read_weights, place, dX)
        for buffer, result in zip(res, results):
            if buffer is not None and result is not None:  # (CasADi asks for some outputs only.)
                out = np.frombuffer(buffer).reshape(-1, n)
                if n_rows < n:
                    out[:] = 0
                out[:, rows] = result.reshape(n_rows, -1).T
        return 0

    def _from_jets(self, arg, read, read_weights, place, dX) -> list:
        """
        The results from the model's jets: its slopes J [point, input, output], their changes dJ along the directions dX
        [direction, point, input, output], and the Hessians of weighted sums of the outputs with their changes along dX,
        the third derivatives, which only the forward of a reverse needs.
        """
        n, model, active = self.block.key
        n_in, n_out, k = model.n_inputs, model.n_outputs, self.block.n_directions
        directions = np.ascontiguousarray(np.swapaxes(dX, 0, 1))
        (_, J, dJ), sweep = newest_runs.get_jets(bytes(arg[0]), directions, n, model, active)
        if self.kind == "forward":  # Inputs: X, -, dX, the output, and their changes fX, -, fdX
            m = self._inputs[4].size2() // n_in
            fX, fdX = read(4, m), read(6, m, k)
            changes = _matmul(fdX.reshape(n, m * k, -1), J).reshape(n, m, k, -1)
            return [_einsum("nma,knao->nmko", fX, dJ) + changes]
        v = self._inputs[4].size2() // (k * n_out)
        g = read_weights(4, v, k)  # [point, weight, direction, output]
        if self.kind == "reverse":  # Inputs: X, -, dX, the output, and the weights of the output
            return [place(_einsum("nvko,knao->nva", g, dJ)), None, place(_against(g, J))]
        # Inputs: those of the reverse, its outputs, and the changes of its inputs
        m = self._inputs[8].size2() // n_in
        fX, fdX, fg = read(8, m), read(10, m, k), read_weights(12, m, v, k)
        H = np.empty((n, v, k, len(active), len(active)))  # Of the weights g, and their changes along dX
        dH = np.zeros((n, v, len(active), len(active)))
        pairs = list(itertools.product(range(v), range(k)))
        hessians = sweep.hessians([(np.ascontiguousarray(g[:, i, j]), j) for i, j in pairs])
        for (i, j), (H_ij, dH_ij) in zip(pairs, hessians):
            H[:, i, j] = H_ij
            dH[:, i] += dH_ij
        faX = _einsum("nmvko,knao->nmva", fg, dJ) + _einsum("nvkab,nmkb->nmva", H, fdX)
        faX += _einsum("nvab,nmb->nmva", dH, fX)
        fadX = _against(fg, J) + _einsum("nvkab,nmb->nmvka", H, fX)
        return [place(faX), None, place(fadX)]

    def _from_tensors(self, tensors, read, read_weights, place, dX) -> list:
        """The results from the model's tensors D1, D2, D3 [point (or row), input, ..., input, output]."""
        _, model, active = self.block.key
        n_in, n_out, k = model.n_inputs, model.n_outputs, self.block.n_directions
        _, D1, D2, D3, *_ = tensors
        n = len(D1)
        if self.kind == "forward":  # Inputs: X, -, dX, the output, and their changes fX, -, fdX
            m = self._inputs[4].size2() // n_in
            fX, fdX = read(4, m), read(6, m, k)
            D2_fX = _by(D2, fX)  # [point, change, input, output]
            results = [
                _matmul(dX[:, None], D2_fX) + _matmul(fdX.reshape(n, m * k, -1), D1).reshape(n, m, k, -1)
            ]
        elif self.kind == "reverse":  # Inputs: X, -, dX, the output, and the weights of the output
            v = self._inputs[4].size2() // (k * n_out)
            g = read_weights(4, v, k)
            g_dX = np.swapaxes(dX, 1, 2)[:, None] @ g  # [point, weight, input, output]
            results = [
                place(_against(g_dX, D2)),
                None,
                place(_against(g, D1)),
            ]
        else:  # Inputs: those of the reverse, its outputs, and the changes of its inputs
            v = self._inputs[4].size2() // (k * n_out)
            m = self._inputs[8].size2() // n_in
            g, fX = read_weights(4, v, k), read(8, m)
            fdX, fg = read(10, m, k), read_weights(12, m, v, k)
            # As products of matrices for each point, the small axes first
            g_dX = np.swapaxes(dX, 1, 2)[:, None] @ g  # [point, weight, input, output]
            changes = np.swapaxes(dX, 1, 2)[:, None, None] @ fg
            changes += np.swapaxes(fdX, 2, 3)[:, :, None] @ g[:, None]
            faX = _against(changes, D2)
            n_active = len(active)
            D3_g_dX = _against(g_dX, D3.reshape(n, n_active**2, *D3.shape[3:]))
            D3_g_dX = D3_g_dX.reshape(n, v, n_active, n_active)  # [point, weight, input, input]
            faX += np.transpose(_matmul(D3_g_dX, np.swapaxes(fX, 1, 2)[:, None]), (0, 3, 1, 2))
            D2_fX = _by(D2, fX)
            fadX = _against(fg, D1)
            fadX += _matmul(g.reshape(n, 1, v * k, -1), np.swapaxes(D2_fX, 2, 3)).reshape(fadX.shape)
            results = [place(faX), None, place(fadX)]
        return results


def _derivative_sparsities(parent: cas.Function, n: int, forward: bool) -> tuple[list, list]:
    """
    The sparsities of the inputs and outputs of `parent.forward(n)` (or `parent.reverse(n)`), as CasADi makes them for a
    graph: the inputs are those of `parent`, its outputs (empty, since the derivatives do not need them), and n changes of
    its inputs (or weights of its outputs), side by side; the outputs are n changes of its outputs (or sensitivities to its
    inputs).
    """
    inputs = [parent.sparsity_in(i) for i in range(parent.n_in())]
    outputs = [parent.sparsity_out(i) for i in range(parent.n_out())]
    seeds, results = (inputs, outputs) if forward else (outputs, inputs)
    no_outputs = [cas.Sparsity(*s.shape) for s in outputs]
    return [*inputs, *no_outputs, *(cas.repmat(s, 1, n) for s in seeds)], [cas.repmat(s, 1, n) for s in results]


def _derivative_graph(parent: "_Block | _Contraction", n: int, forward: bool) -> cas.Function:
    """`parent.forward(n)` (or `parent.reverse(n)`) as a graph of CasADi, from that of the block or of the contraction."""
    graph = parent._graph if isinstance(parent, _Block) else parent.reference
    return graph.forward(n) if forward else graph.reverse(n)


def _uses_jets(block: _Block) -> bool:
    """
    Whether the contractions of a block take the model's jets, rather than its tensors. For k directions, the jets cost
    about k + 1 runs; the tensors one run with all C(a + 3, 3) derivatives up to the third of a active inputs. With
    NeuralFoil's "xsmall" model (10 to 300 points, 1 to 6 active inputs, 1 to 5 directions), the jets took less time
    where C(a + 3, 3) > 6 (k + 1), and the tensors elsewhere. Larger models favor the jets more (on "medium", the jets
    were up to 1.5 times as fast where this picks the tensors), so the rule never picks the slower of the two by more
    than that, and the tensors are the path from before the jets.
    Not measured on "small", the default of the 3D analyses.
    """
    _, model, active = block.key
    if not hasattr(model, "jets"):
        return False
    limit = getattr(model, "max_active", None)
    if not hasattr(model, "tensors") or (limit is not None and len(active) > limit):
        return True
    return math.comb(len(active) + 3, 3) > 6 * (block.n_directions + 1)


def _by(D: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Derivatives D [point, input, ..., output] along changes x [point, change, input]: [point, change, ..., output]. (D is
    symmetric in its inputs, so which of them is contracted does not matter.)
    """
    n, a = D.shape[:2]
    return _matmul(x, D.reshape(n, a, -1)).reshape(n, x.shape[1], *D.shape[2:])


def _against(w: np.ndarray, D: np.ndarray) -> np.ndarray:
    """
    The sums of weights w [point, ..., *rest] times derivatives D [point, input, *rest], over the axes `rest`:
    [point, ..., input].
    """
    n, a = D.shape[:2]
    rest = D[0, 0].size
    product = _matmul(w.reshape(n, -1, rest), D.reshape(n, a, rest).swapaxes(1, 2))
    return product.reshape(*w.shape[: w.ndim - (D.ndim - 2)], a)


def _get_tensor(order: int, n: int, model, active: tuple) -> "_Tensor":
    """Return a `_Tensor`, a new one if necessary. Like the blocks, they stay alive."""
    return cast("_Tensor", _get_block(f"{model.name}_d{order}", order, -1, n, model, active, kind=_Tensor))


FOURTH_DERIVATIVES = (
    "This problem needs fourth derivatives of {}, which has no formulas for them: the optimizer takes second\n"
    "derivatives of the constraints and the objective, and these contain second derivatives of it, such as a\n"
    "`gradient_of()` of a stability derivative, or of a `gradient_of()`. Constrain first derivatives only, such as the\n"
    "stability derivatives themselves, or solve with `opti.solve(exact_hessian=False)`."
)


class _Tensor(cas.Callback):
    """
    The derivatives of order k of a model, along its active inputs: [point, active input, ..., active input, output], for
    inputs X [point, input], as a matrix [point, entry] of CasADi. Their own derivatives are those of order k + 1, multiplied
    with the changes of the inputs (forward) or with the sensitivities to the derivatives (reverse), so that CasADi gets
    third derivatives from the model, too.
    """

    def __init__(self, name, order: int, _, n, model, active):
        super().__init__()
        self.order, self.key = order, (n, model, active)
        self.width = len(active) ** order * model.n_outputs
        self.construct(name)
        _live[hash(self)] = self

    has_eval_buffer = has_jac_sparsity = lambda self, *args: True

    # CasADi asks for the derivatives of the third ones only if the problem needs fourth derivatives: then, from the
    # model's own formulas
    has_forward = has_reverse = lambda self, *args: True

    def get_sparsity_in(self, i):
        n, model, _ = self.key
        return cas.Sparsity.dense(n, model.n_inputs)

    def get_sparsity_out(self, i):
        return cas.Sparsity.dense(self.key[0], self.width)

    def get_jac_sparsity(self, oind, iind, symmetric):
        n, model, active = self.key
        X = cas.DM(1, model.n_inputs)
        X[0, list(active)] = 1
        return cas.kron(cas.sparsify(cas.DM.ones(self.width, 1) @ X), cas.DM.eye(n)).sparsity()

    def _parts(self, X):
        """Return the next order at X, as one matrix [point, entry] for each active input along its first axis."""
        n, model, active = self.key
        higher = _get_tensor(self.order + 1, n, model, active)(X)
        return [higher[:, i * self.width : (i + 1) * self.width] for i in range(len(active))]

    @functools.cached_property
    def _graph(self) -> cas.Function:
        """The same function as a graph of CasADi, from the model's formulas, for the still higher derivatives."""
        n, model, active = self.key
        columns = [cas.MX.sym("x", n) for _ in range(model.n_inputs)]
        try:
            derivatives: dict[tuple[int, ...], cas.MX] = {(): model.formulas(columns)}
        except Exception as error:  # noqa: BLE001 - a model may have no formulas
            raise NotImplementedError(FOURTH_DERIVATIVES.format(model.name)) from error
        ones = cas.DM.ones(n)
        for indices in itertools.product(range(len(active)), repeat=self.order):
            key = tuple(sorted(indices))  # (The others are the same.)
            for length in range(1, len(key) + 1):
                if key[:length] not in derivatives:
                    lower = derivatives[key[: length - 1]]
                    changes = cas.jtimes(lower, columns[active[key[length - 1]]], ones)
                    derivatives[key[:length]] = cas.reshape(changes, lower.shape)
        D = cas.horzcat(
            *[
                derivatives[tuple(sorted(indices))]
                for indices in itertools.product(range(len(active)), repeat=self.order)
            ]
        )
        f = cas.Function("values", columns, [D])
        X = cas.MX.sym("x", n, model.n_inputs)
        return cas.Function(self.name(), [X], [cas.densify(f(*cas.horzsplit(X)))])

    def get_forward(self, nfwd, name, inames, onames, opts):
        n, model, active = self.key
        if self.order == 3:
            return self._graph.forward(nfwd)
        X, dX = cas.MX.sym("x", n, model.n_inputs), cas.MX.sym("dx", n, model.n_inputs * nfwd)
        parts, changes = self._parts(X), []
        for j in range(nfwd):
            dX_j = dX[:, j * model.n_inputs : (j + 1) * model.n_inputs]
            changes.append(
                sum(part * cas.repmat(dX_j[:, i], 1, self.width) for part, i in zip(parts, active))
            )
        Y = cas.MX.sym("y", cas.Sparsity(n, self.width))
        return cas.Function(name, [X, Y, dX], [cas.densify(cas.horzcat(*changes))])

    def get_reverse(self, nadj, name, inames, onames, opts):
        n, model, active = self.key
        if self.order == 3:
            return self._graph.reverse(nadj)
        X, adjoint = cas.MX.sym("x", n, model.n_inputs), cas.MX.sym("g", n, self.width * nadj)
        parts, sensitivities = self._parts(X), []
        for j in range(nadj):
            g = adjoint[:, j * self.width : (j + 1) * self.width]
            columns = dict(zip(active, (cas.sum2(part * g) for part in parts)))
            zero = cas.MX(n, 1)
            sensitivities += [columns.get(i, zero) for i in range(model.n_inputs)]
        Y = cas.MX.sym("y", cas.Sparsity(n, self.width))
        return cas.Function(name, [X, Y, adjoint], [cas.densify(cas.horzcat(*sensitivities))])

    def eval_buffer(self, arg, res):
        n, model, active = self.key
        tensors = newest_runs.get_tensors(bytes(arg[0]), n, model, active)
        D, rows = tensors[self.order], slice(None)
        out = np.frombuffer(res[0]).reshape(self.width, n)
        if self.order > 0 and getattr(model, "sparse", False):  # (Then at its rows only)
            out[:], rows = 0, tensors[4]
        out[:, rows] = np.reshape(D, (len(D), self.width)).T
        return 0
