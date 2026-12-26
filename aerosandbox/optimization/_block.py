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
  the sum of g * Y, for g [point, output], and `sweep.nbytes` the memory that the sweep keeps;
- `formulas(columns: list[cas.MX]) -> cas.MX`: the outputs as a graph of CasADi, from one column per input, for the rare
  third derivatives. It may raise an error instead.
"""

import functools
import threading
import weakref

import casadi as cas
import numpy as np


class _NewestRuns(threading.local):
    """Results of `model.run()` for its arguments, from the oldest to the newest. Each thread has its own."""

    def __init__(self):
        self.results = {}

    def get(self, X, n, model, active, needs_sweep=False) -> tuple:
        """
        Run, or reuse results: the optimizer asks for values, Jacobian and Hessian at the same inputs, one by one.

        A run that is repeated for its sweep keeps its place among the older ones, so it loses the sweep first.
        """
        results, key = self.results, (X, n, model, active)
        if key not in results or (needs_sweep and results[key][1] is None):
            self._free_memory()
            results[key] = model.run(X, n, active)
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
_live = weakref.WeakValueDictionary()  # All blocks, by the hash of their function of CasADi
_kept = set()  # Blocks in expressions that users got, which do not keep them alive


def keep_blocks(expression: cas.MX) -> None:
    """Keep the blocks of an expression for good: it goes to the user, and CasADi takes no reference to them."""
    if _live:
        f = cas.Function("f", cas.symvar(expression), [expression])
        _kept.update(filter(None, map(_live.get, map(hash, f.find_functions()))))


def forget_runs():
    """Free the memory of the results of the last evaluations."""
    newest_runs.results.clear()


def has_callbacks(expression: cas.MX) -> bool:
    """Return whether an expression contains functions of Python, such as blocks, which CasADi cannot compile."""
    f = cas.Function("f", cas.symvar(expression), [expression])
    return any(g.class_name() == "CallbackInternal" for g in f.find_functions())


def _get_block(*args) -> "_Block":
    """
    Return a block, a new one if necessary. CasADi needs these to stay alive, so all problems share them. A model with a
    dictionary `blocks` keeps its own there, so they go when the model goes. Others are kept for good.
    """
    blocks = getattr(args[4], "blocks", _blocks)
    if args not in blocks:
        blocks.setdefault(args, _Block(*args))
    return blocks[args]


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
            # The step of `*`, without the time that CasADi needs to find its version for `MX`
            return cas.MX.binary(
                cas.OP_MUL, cas.vec(x) if x.size2() > 1 else x, cas.DM.ones(n)
            )
        if isinstance(x, cas.DM):
            return cas.vec(x) * cas.DM.ones(n)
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

        # CasADi also passes the result to its derivatives. They don't need it, so its sparsity is empty there.
        X = cas.Sparsity.dense(n, model.n_inputs)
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
        values = _get_block(self.key[1].name, False, 0, *self.key)
        dY = values.forward(nadj)(X, 0, dX)
        results = [forward(X, 0, g, 0, dX, 0, 0), cas.MX(*dY.shape), dY]
        return cas.Function(name, inputs, results)

    @functools.cached_property
    def _graph(self) -> cas.Function:
        """
        The same function as a graph of CasADi, for the still higher derivatives.

        These are rare: they occur if the objective or a constraint contains a derivative.
        """
        n, model, active = self.key
        inputs = [cas.MX.sym("x", s) for s in self._inputs]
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

        def read(i, n_columns):
            return np.frombuffer(arg[i]).reshape(-1, n_columns, n)

        with np.errstate(all="ignore"):  # The optimizer may try inputs that give NaN
            needs_sweep = self.is_gradient and self.n_directions > 0
            (Y, J, *_), sweep = newest_runs.get(
                bytes(arg[0]), *self.key, needs_sweep=needs_sweep
            )
            if self.is_gradient:
                g = read(2, n_outputs)
                result = np.zeros((max(self.n_directions, 1), n_inputs, n))
                if self.n_directions > 0:
                    H, dX = sweep.hessian(g[0].T), read(4, n_inputs)[:, active]
                    result[:, active] = np.einsum("nij,djn->din", H, dX)
                    g = read(6, n_outputs)  # From here on, the changes of g
                result[:, active] += np.einsum("nio,don->din", J, g)
            elif self.n_directions > 0:
                result = np.einsum("nio,din->don", J, read(2, n_inputs)[:, active])
            else:
                result = Y.T
        np.frombuffer(res[0])[:] = result.ravel()
        return 0
