"""
Solve an `Opti` problem with derivatives from PyTorch instead of CasADi: `opti.solve(engine="torch")`.

This turns the same record of formulas as the CasADi engine (see `aerosandbox.numpy._unsolved`) into a function of PyTorch.
CasADi only passes this function on to IPOPT. The matrices of derivatives are dense, so this is for up to some hundred
variables.
"""

import operator
from typing import Any

import casadi as cas
import numpy as np
import torch

from aerosandbox.numpy import _torch, _unsolved as u
from aerosandbox.numpy._dispatch import library_of

_NAMES = {"_interp_plain": "interp", "amax": "max", "amin": "min"}
_BOUNDS = {  # Of the difference of both sides
    np.less: (-np.inf, 0),
    np.less_equal: (-np.inf, 0),
    np.greater: (0, np.inf),
    np.greater_equal: (0, np.inf),
    np.equal: (0, 0),
}


def _put(x, index, new) -> torch.Tensor:
    """Return a copy of `x` with `x[index] = new`. NumPy moves the numbers of the elements, and PyTorch reads them there."""
    x, new = torch.as_tensor(x), torch.as_tensor(new)
    numbers = np.arange(x.numel()).reshape(tuple(x.shape))
    new_numbers = np.arange(new.numel()).reshape(tuple(new.shape)) + x.numel()
    numbers = u.put(numbers, index, new_numbers).astype(int)
    return torch.cat([x.reshape(-1), new.reshape(-1)])[torch.as_tensor(numbers)]


def _apply(fn, args: tuple, kwargs: dict) -> Any:
    """Return `fn(*args, **kwargs)`, where `fn` is a step of the record, and its arguments may contain tensors."""
    if library_of([args, kwargs]) is None:
        return fn(*args, **kwargs)
    if isinstance(fn, u.Operation):
        return fn.formula(*args, **kwargs)
    if fn is u.put:
        return _torch.adopt(_put(*args))
    if fn is operator.getitem:
        x, index = args
        return x[index] if library_of(x) else torch.as_tensor(x)[index]
    module = "linalg." if "linalg" in (getattr(fn, "__module__", None) or "") else ""
    name = _NAMES.get(fn.__name__, fn.__name__)
    return _torch.call(module + name, *args, **kwargs)


class _Problem:
    """The objective and the constraints of an `Opti`, as functions of the numbers that the solver changes."""

    def __init__(self, opti):
        record, self.n = opti._record, opti.nx
        n_rows = sum(c.size for c in record["constraints"]) + record["n_bounds"]
        if record["objective"] is None or n_rows != opti.ng:
            raise NotImplementedError(
                'With `engine="torch"`, the objective and all constraints must be formulas with arrays, not matrices of CasADi.'
            )

        ### Find the numbers that belong to each variable. A variable is a multiple of them, or the exponential of one.
        starts, start = {}, 0
        for symbol in cas.symvar(opti.x):
            starts[symbol.name()] = start
            start += symbol.numel()
        self.variables = {}
        self.lower, self.upper = np.full(self.n, -np.inf), np.full(self.n, np.inf)
        for x, lower_bound, upper_bound in record["variables"]:
            (symbol,) = cas.symvar(x.node.translation)
            if symbol.name() not in starts:
                continue  # Neither the objective nor a constraint depends on it
            elements = slice(starts[symbol.name()], starts[symbol.name()] + x.size)
            f = cas.Function("f", [symbol], [cas.densify(x.node.translation)])
            is_log = bool(np.all(f(0).full() == 1))
            scale = np.log(f(1).full()[:, 0]) if is_log else f(1).full()[:, 0]
            self.variables[x.node] = elements, scale, is_log
            for bound, limits in ((lower_bound, self.lower), (upper_bound, self.upper)):
                if bound is not None:
                    bound = np.broadcast_to(opti.value(bound), x.shape).ravel("F")
                    with np.errstate(divide="ignore"):
                        limits[elements] = (np.log(bound) if is_log else bound) / scale

        ### Write each constraint as limits for the difference of its two sides
        self.outputs, lower, upper = [record["objective"]], [], []
        for constraint in record["constraints"]:
            node = constraint.node
            if node.fn not in _BOUNDS:
                raise NotImplementedError(f"This is no constraint: {constraint!r}")
            left, right = (u.Unsolved(i) if type(i) is u.Node else i for i in node.args)
            self.outputs.append(left - right)
            lower += [_BOUNDS[node.fn][0]] * constraint.size
            upper += [_BOUNDS[node.fn][1]] * constraint.size
        self.limits = np.array(lower), np.array(upper)
        self.parameters = {
            x.node: opti.value(x)
            for x in u.get_inputs(self.outputs)
            if x.node not in self.variables
        }

    def evaluate(self, z: torch.Tensor) -> torch.Tensor:
        """Return the objective, followed by all constraints."""

        def get_input(node):
            if node not in self.variables:
                return self.parameters[node]
            elements, scale, is_log = self.variables[node]
            x = z[elements] * torch.as_tensor(scale)
            x = _torch.adopt(torch.exp(x) if is_log else x)
            return _torch.call("reshape", x, np.shape(node.value), order="F")

        results = u.evaluate(self.outputs, get_input, _apply)
        return torch.cat([torch.as_tensor(x).reshape(-1) for x in results])

    def get_jacobian(self, z: torch.Tensor) -> torch.Tensor:
        return torch.func.jacfwd(self.evaluate)(z)

    def get_hessian(self, z: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Return the Hessian of the weighted sum of the objective and the constraints."""

        def get_sum(z):
            return torch.dot(weights, self.evaluate(z))

        return torch.func.jacfwd(torch.func.grad(get_sum))(z)


class _Function(cas.Callback):
    """A function for CasADi, whose results come from Python. Its inputs and outputs are given by their sparsity."""

    def __init__(self, name: str, inputs: list, outputs: list, function):
        super().__init__()
        self.inputs, self.outputs = inputs, outputs
        self.function = function
        self.construct(name, {})

    def get_n_in(self):
        return len(self.inputs)

    def get_n_out(self):
        return len(self.outputs)

    def get_sparsity_in(self, i):
        return self.inputs[i]

    def get_sparsity_out(self, i):
        return self.outputs[i]

    def eval(self, args):
        results = self.function(*(torch.as_tensor(x.full()[:, 0]) for x in args))
        return [
            cas.project(cas.DM(x.detach().numpy()), sparsity)
            for x, sparsity in zip(results, self.outputs)
        ]


class _Solution:
    """The parts of a `casadi.OptiSol` that `aerosandbox.OptiSol` uses."""

    def __init__(self, advanced: cas.OptiAdvanced, stats: dict):
        self.opti, self.value, self._stats = advanced, advanced.value, stats

    def stats(self) -> dict:
        return self._stats


def solve(opti, options: dict) -> _Solution:
    """Solve the problem with IPOPT, and return the solution for `aerosandbox.OptiSol`."""
    problem = _Problem(opti)
    n, m = problem.n, len(problem.limits[0])
    x, p, one, g = (cas.Sparsity.dense(k, 1) for k in (n, 0, 1, m))

    newest = {"z": None}  # IPOPT asks for the gradient and the Jacobian one by one

    def get_values(z, _):
        values = problem.evaluate(z)
        return values[:1], values[1:]

    def get_values_and_jacobian(z):
        if newest["z"] is None or not torch.equal(newest["z"], z):
            newest.update(z=z, results=(problem.evaluate(z), problem.get_jacobian(z)))
        return newest["results"]

    def get_gradient(z, _):
        values, jacobian = get_values_and_jacobian(z)
        return values[:1], jacobian[0]

    def get_jacobian(z, _):
        values, jacobian = get_values_and_jacobian(z)
        return values[1:], jacobian[1:]

    def get_hessian(z, _, weight, multipliers):
        return [problem.get_hessian(z, torch.cat([weight, multipliers]))]

    z0 = opti.debug.value(opti.x, opti.initial())
    problem.evaluate(torch.as_tensor(z0))  # IPOPT would hide errors
    values = _Function("values", [x, p], [one, g], get_values)
    functions = {
        "grad_f": _Function("gradient", [x, p], [one, x], get_gradient),
        "jac_g": _Function(
            "jacobian", [x, p], [g, cas.Sparsity.dense(m, n)], get_jacobian
        ),
        "hess_lag": _Function(
            "hessian", [x, p, one, g], [cas.Sparsity.upper(n)], get_hessian
        ),
    }
    z, no_parameters = cas.MX.sym("z", n), cas.MX.sym("p", 0)
    f, constraints = values(z, no_parameters)
    solver = cas.nlpsol(
        "solver",
        "ipopt",
        {"x": z, "p": no_parameters, "f": f, "g": constraints},
        {**options, **functions, "no_nlp_grad": True, "calc_lam_p": False},
    )
    result = solver(
        x0=z0,
        lbx=problem.lower,
        ubx=problem.upper,
        lbg=problem.limits[0],
        ubg=problem.limits[1],
    )

    ### Tell CasADi's `Opti` about the solution. The dual variables would need its order and signs of the constraints.
    advanced = opti.advanced
    advanced.bake()
    advanced.res(
        {
            "x": result["x"],
            "f": result["f"],
            "g": cas.DM.nan(opti.ng),
            "lam_x": cas.DM.nan(n),
            "lam_g": cas.DM.nan(opti.ng),
            "lam_p": cas.DM.nan(opti.np),
        }
    )
    return _Solution(advanced, solver.stats())
