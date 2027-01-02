"""
Turn unsolved arrays into a graph of CasADi, and solve problems with CasADi and IPOPT.

Each array becomes one column, with its elements in the order of NumPy: the last axis changes fastest. So an array can have
any number of dimensions, and its shape is only known here, not to CasADi. NumPy itself says which element goes where when
an array is reshaped or indexed: it moves the numbers of the elements.

A list of such numbers takes as much memory as the array, again in each derivative by each group of variables. So steps along
whole axes use matrices of CasADi instead, which store one column after the other: `cas.reshape(column, n, -1)` has the last
`n` elements of the array next to each other. An axis is an exception if it is short, such as the one with x, y and z. The
matrix would then have many columns, and CasADi needs memory for each of them in each derivative that contains zeros.

The zeros of constants in an array of variables and numbers, such as `np.array([x, 0, 0])`, are followed through the steps
that CasADi computes there as NumPy does, as structural zeros of a second column (`_zeros`). A result that is all zeros, such
as the side force of a fuselage in symmetric flight, is the constant zero, and a sum leaves out the parts that are zero, so
that what they multiply drops out of the graph and its derivatives. Everything else is translated as before.

This follows CasADi's rule for a single zero: zero times a variable, or over one, is zero, also where the variable is infinite
or NaN, or a denominator is zero, where NumPy gives NaN. With constants, the numbers are NumPy's: zero times an infinite or
NaN constant, and zero over a zero, is NaN, and 0 ** 0 is 1. Such zeros are +0, as CasADi's are: `np.arctan2(z, v * 0)` with
`v < 0` gives 0 instead of pi, `c / (v * 0)` gives inf instead of -inf for c > 0 and v < 0, and `v / w` with `w` all such zeros
gives NaN instead of inf.
"""

import collections
import ctypes
import functools
import hashlib
import importlib
import itertools
import math
import operator
import os
from pathlib import Path
import re
import sys
import threading
import time
import warnings
import weakref
from typing import Any, Callable, Sequence

import casadi as cas
import numpy as np

from aerosandbox.common import _user_stacklevel
from aerosandbox.numpy import _unsolved as u
from aerosandbox.optimization import _block
from aerosandbox.optimization._engine import Engine, Problem, Values, plan_scaling

# Users can use NumPy's functions on expressions of CasADi. By default, CasADi 3.8 warns about that.
if hasattr(cas.GlobalOptions, "getNumpyMode") and cas.GlobalOptions.getNumpyMode() == 0:
    cas.GlobalOptions.setNumpyMode(-1)


# Steps whose derivatives by an argument are constant. If it is a single number and the other one a vector, CasADi up to 3.8.2
# gets them wrong in reverse mode with several directions (see `_spread()`).
WRONG_WITH_ONE_NUMBER = {getattr(cas, f"OP_{name}") for name in "ADD SUB FMOD REMAINDER IF_ELSE_ZERO".split()}
# The elementwise functions whose translations have such steps between their arguments, or whose derivatives have: those of
# `arctan2(y, x)` add `x * x` and `y * y`, so that its second derivatives are wrong. (Those of the other steps are
# right with a single number up to the third order in every mode, in CasADi 3.8.1 and 3.8.2.)
WITH_STEPS_WRONG_WITH_ONE_NUMBER = {"add", "subtract", "fmod", "remainder", "where", "maximum", "minimum", "arctan2"}


def _has_steps_with_one_number(expression: cas.MX) -> bool:
    """Return whether an expression has such steps: not from the translation, but from a graph of CasADi of the user."""
    f = cas.Function("f", cas.symvar(expression), [expression])
    for k in range(f.n_instructions()):
        if f.instruction_id(k) in WRONG_WITH_ONE_NUMBER:
            step = f.instruction_MX(k)
            x, y = step.dep(0), step.dep(1)
            n_x, n_y = x.numel(), y.numel()
            if n_x != n_y and not (x if n_x == 1 else y).is_constant():
                return True
    return False


def _expand_but_opaque_steps(outputs: list[cas.MX], inputs: list[cas.MX]) -> list[cas.MX] | None:
    """
    `outputs`, as a graph of `inputs` in which all is in CasADi's scalar form (SX) but the steps that have none: linear
    solves (as of `np.linalg.solve()`), functions of Python (`black_box()`, NeuralFoil, solvers), `stop_derivatives()`, and
    functions that contain them. (CasADi can write a Python function of one number and a `stop_derivatives()` as scalar steps,
    but those have second derivatives of NaN.) These stay as they are, and what comes before, between and after them is
    expanded (the option `expand` of `opti.solve()`), with the same values and derivatives. None if there are no such steps:
    CasADi expands all.
    """
    f = cas.Function("f", inputs, outputs)
    opaque: dict[int, bool] = {}  # For each function that a step calls: whether it can't be expanded

    def is_opaque(step: cas.MX, op: int) -> bool:
        if op == cas.OP_SOLVE:
            return True
        function = step.which_function()
        if hash(function) not in opaque:
            inner = [function, *function.find_functions()]
            try:
                function.expand()
                opaque[hash(function)] = any(g.name() == STOP or g.class_name() == "CallbackInternal" for g in inner)
            except RuntimeError:
                opaque[hash(function)] = True
        return opaque[hash(function)]

    olds: list[cas.MX] = []  # The outputs of the opaque steps, in the order of evaluation
    symbols: list[cas.MX] = []  # A symbol for each
    steps = []  # Each opaque step, its inputs, and these as an expanded function of `inputs` and the symbols before it
    for k in range(f.n_instructions()):
        op = f.instruction_id(k)
        if op not in (cas.OP_SOLVE, cas.OP_CALL) or not is_opaque(step := f.instruction_MX(k), op):
            continue
        deps = [step.dep(i) for i in range(step.n_dep())]
        of_symbols = cas.graph_substitute(deps, olds, symbols) if olds else deps
        steps.append((k, step, deps, cas.Function("inputs", [*inputs, *symbols], of_symbols).expand()))
        outs = [step.get_output(i) for i in range(step.n_out())]
        olds += outs
        symbols += [cas.MX.sym(f"step_{k}_{i}", out.sparsity()) for i, out in enumerate(outs)]
    if not steps:
        return None
    rest = cas.Function("rest", [*inputs, *symbols], cas.graph_substitute(outputs, olds, symbols)).expand()

    values: list[cas.MX] = []
    for k, step, deps, get_deps in steps:
        new_deps = get_deps.call([*inputs, *values])
        if f.instruction_id(k) == cas.OP_CALL:
            values += step.which_function().call(new_deps)
        else:
            values += cas.graph_substitute([step], deps, new_deps)
    return rest.call([*inputs, *values])


def _get_jacobian(columns: list[cas.MX], x: cas.MX) -> cas.MX:
    """
    Return the Jacobian of some columns, one below the other, by x: in one mode, or with the rows with the most entries in
    reverse mode and the others in forward mode.

    CasADi takes one mode for all rows, with one direction for each group of columns that share no row (forward), or of rows
    that share no column (reverse). If a few rows depend on all variables, such as a mean over the points of a trajectory,
    and each of the others on a few, both modes need about as many directions as there are points. Split, they need few.

    One mode is chosen as before: forward, unless the fullest row has more than twice as many entries as the fullest
    column, since a direction costs twice as much in reverse mode, as in CasADi. A split pays for a second Jacobian, so it
    is taken only if it needs at most half as many directions, counted so. Each direction through rows that contain
    derivatives of a block, such as stability derivatives from NeuralFoil, counts 10 times: it needs second derivatives of
    the block there, which cost far more than the other steps.

    Reverse mode takes several directions at once, unless the user's own graph has a step that CasADi gets wrong then.
    Remove that once we require a CasADi with https://github.com/casadi/casadi/pull/4542, planned for 3.8.3.
    """
    is_reverse, n_directions = _choose_modes(columns, x)
    return _make_jacobian(columns, x, is_reverse, n_directions)


def _choose_modes(
    columns: list[cas.MX], x: cas.MX, steps: cas.Function | None = None
) -> tuple[np.ndarray, Callable[[np.ndarray, bool], int]]:
    """
    Return which rows `_get_jacobian()` takes in reverse mode, and a function that counts the directions of some rows.
    `steps`, if given, is `_block.function_of()` the columns and possibly more expressions after them.
    """
    g = cas.vertcat(*columns)
    pattern = cas.jacobian_sparsity(g, x)
    has_derivatives = np.repeat(np.array(_block.contain_derivatives(columns, steps), bool), [c.numel() for c in columns])
    rows, entry_columns = (np.array(i, int) for i in pattern.get_triplet())
    n_entries = np.bincount(rows, minlength=g.numel())
    every_column = range(pattern.size2())

    @functools.lru_cache
    def count(selected: bytes, reverse: bool) -> int:
        is_selected = np.frombuffer(selected, bool)
        part = pattern if is_selected.all() else pattern.sub(np.flatnonzero(is_selected).tolist(), every_column)[0]
        return (part.T if reverse else part).uni_coloring().size2() if part.nnz() else 0

    def n_directions(selected, reverse) -> int:
        return count(np.asarray(selected, bool).tobytes(), reverse)

    def fewest_directions(selected, reverse) -> int:
        """At least this many: the entries of the fullest row (forward) or column (reverse)."""
        counts = np.bincount(entry_columns[selected[rows]]) if reverse else n_entries[selected]
        return int(np.max(counts, initial=0))

    def cost(is_reverse) -> int:
        total = 0
        for weight, reverse in ((1, False), (2, True)):
            selected = is_reverse == reverse
            total += weight * n_directions(selected, reverse)
            if np.any(selected & has_derivatives):
                total += weight * 9 * n_directions(selected & has_derivatives, reverse)
        return total

    every_row = np.ones(g.numel(), bool)
    is_reverse = np.full(g.numel(), fewest_directions(every_row, False) > 2 * fewest_directions(every_row, True))
    best = None
    for n in 2 ** np.arange(int(np.max(n_entries, initial=0)).bit_length())[::-1]:  # From few rows in reverse mode to many
        if not np.any((n < n_entries) & (n_entries <= 2 * n)):  # The same split as for 2 n
            continue
        split = n_entries > n
        lower_bound = fewest_directions(~split, False) + 2 * fewest_directions(split, True)
        if best is None:  # Only now, since few problems get this far
            best = cost(is_reverse) / 2
        if 2 * fewest_directions(split, True) > best:  # (It only grows with more rows.)
            break
        if lower_bound <= best and cost(split) <= best:
            is_reverse, best = split, cost(split)
    return is_reverse, n_directions


def _make_jacobian(columns: list[cas.MX], x: cas.MX, is_reverse: np.ndarray, n_directions) -> cas.MX:
    """Return the Jacobian of `_get_jacobian()`, with these rows in reverse mode."""
    # Each part takes the rows of each column, so that the other columns are not in its graph
    starts = np.cumsum([0, *[c.numel() for c in columns]])
    parts, order = [], []
    for is_selected, mode in ((~is_reverse, 0), (is_reverse, 1)):
        chosen = [np.flatnonzero(is_selected[i:j]) for i, j in zip(starts, starts[1:])]
        part = cas.vertcat(*[c if len(r) == c.numel() else c[r.tolist()] for c, r in zip(columns, chosen) if len(r)])
        if part.numel():
            is_safe = not mode or n_directions(is_selected, True) <= 1 or not _has_steps_with_one_number(part)
            options = {"ad_weight": mode, **({} if is_safe else {"max_num_dir": 1})}
            parts.append(cas.jacobian(part, x, {"helper_options": options}))
            order += [i + r for i, r in zip(starts, chosen)]
    if len(parts) <= 1:  # (Then with all rows in their order)
        return parts[0] if parts else cas.MX(0, x.numel())
    return cas.vertcat(*parts)[np.argsort(np.concatenate(order)).tolist(), :]


def _get_hessian_options(f: cas.MX, g: cas.MX, x: cas.MX, p: cas.MX) -> dict:
    """
    Return the option with our own function for IPOPT's second derivatives, if CasADi would need too long to prepare its own.

    CasADi first looks for directions that each give several columns of the matrix. Its `star_coloring()` takes one step, of
    about 0.3 ns, for each entry of the pattern's third power. If an objective such as `np.max(x)` or `np.linalg.norm(x)`
    makes the matrix dense, that is a minute for 600 variables, and hours for some thousand.
    """
    limit, n = 1e9, x.numel()
    if n**4 <= limit:  # The steps for a full matrix
        return {}
    factors = cas.MX.sym("lam_f"), cas.MX.sym("lam_g", g.numel())
    gradient = cas.gradient(factors[0] * f + cas.dot(factors[1], g), x)
    pattern = cas.jacobian_sparsity(gradient, x)
    pattern = pattern + pattern.T
    rows, columns = (np.array(i, int) for i in pattern.get_triplet())
    n_steps = np.ones(n)
    for _ in range(3):
        n_steps = np.bincount(rows, n_steps[columns], minlength=n)
    if np.sum(n_steps) <= limit:
        return {}

    directions = _get_directions(pattern, rows, columns)
    m = max(directions) + 1
    seeds = cas.DM(cas.Sparsity.triplet(n, m, range(n), directions), 1)
    products = [  # (With all at once, the function would need far more memory.)
        cas.densify(cas.jtimes(gradient, x, seeds[:, i : min(i + 64, m)]))
        for i in range(0, m, 64)
    ]
    # Row i of a product is the sum of the entries of row i, over the columns of this direction. It is one entry of the matrix if
    # it is the only one there. Otherwise, its mirror image is.
    places = rows + n * np.array(directions)[columns]
    is_alone = np.bincount(places)[places] == 1
    mirror = np.lexsort((columns, rows))
    places = np.where(is_alone, places, places[mirror])[rows <= columns]
    hessian = cas.MX(cas.triu(pattern), cas.horzcat(*products)[places.tolist()])
    return {"hess_lag": cas.Function("hess_lag", [x, p, *factors], [hessian])}


def _get_directions(pattern: cas.Sparsity, rows, columns) -> list[int]:
    """
    Return the number of a direction for each column of a symmetric matrix, so that few directions give all entries.

    The fullest columns get one each. Others share one if they have no row in common, apart from the rows of those columns.
    """
    n_entries = np.bincount(columns, minlength=pattern.size2())

    def count(limit):
        is_full = n_entries > limit
        rest = columns[~is_full[rows] & ~is_full[columns]]
        return np.sum(is_full) + np.max(np.bincount(rest), initial=0)

    is_full = n_entries > min([0, *2 ** np.arange(len(n_entries).bit_length())], key=count)  # fmt: skip
    directions = np.cumsum(is_full) - 1
    others = np.flatnonzero(~is_full).tolist()
    if others:
        shared = pattern.sub(others, others)[0].uni_coloring()
        places, numbers = shared.get_triplet()
        directions[np.array(others)[places]] = np.sum(is_full) + np.array(numbers)
    return directions.tolist()


MOVES = u._dispatch.MOVES
MOVES_AND_JOINS = MOVES | u._dispatch.JOINS


# CasADi's functions first find their version for the types of the arguments. With an `MX`, that takes about ten times as long
# as making the step itself, so the translation calls the steps of `MX` directly. They make the same graph.
_binary, _unary = cas.MX.binary, cas.MX.unary


def _step(name, n_args=2, swap=False):
    """Return a step of `MX`, such as `OP_ADD`."""
    op = getattr(cas, f"OP_{name}")
    if n_args == 1:
        return functools.partial(_unary, op)
    return (lambda x, y: _binary(op, y, x)) if swap else functools.partial(_binary, op)


def _if_else(condition, x, y):
    if type(condition) is not cas.MX:
        return cas.if_else(condition, x, y)
    # As `cas.if_else()` makes it
    true = _binary(cas.OP_IF_ELSE_ZERO, condition, x)
    false = _binary(cas.OP_IF_ELSE_ZERO, _unary(cas.OP_NOT, condition), y)
    return _binary(cas.OP_ADD, true, false)


def _add(x, y):
    return _binary(cas.OP_ADD, x, y) if cas.MX in (type(x), type(y)) else x + y


def _maximum(x, y):  # `cas.fmax()` would ignore NaN.
    if type(x) is cas.MX or type(y) is cas.MX:
        return _if_else(_binary(cas.OP_LE, y, x), x, _if_else(_binary(cas.OP_LT, x, y), y, _binary(cas.OP_ADD, x, y)))  # fmt: skip
    return cas.if_else(x >= y, x, cas.if_else(y > x, y, x + y))


def _minimum(x, y):
    if type(x) is cas.MX or type(y) is cas.MX:
        return _if_else(_binary(cas.OP_LE, x, y), x, _if_else(_binary(cas.OP_LT, y, x), y, _binary(cas.OP_ADD, x, y)))  # fmt: skip
    return cas.if_else(x <= y, x, cas.if_else(y < x, y, x + y))


def _divide(x, y):
    """
    `x / y`. CasADi makes a division by a constant that is all zero a constant itself, whatever `x` is: infinity for one
    number and NaN for a vector. So that is `x` times an infinity, as in NumPy (NaN for 0 / 0, the sign of `x` else).
    """
    if type(y) in (float, int) and y == 0:
        return _binary(cas.OP_MUL, x, math.copysign(np.inf, y))
    if type(y) is cas.DM and y.is_zero():
        return _binary(cas.OP_MUL, x, cas.DM(np.full(y.shape, np.inf)))
    return _binary(cas.OP_DIV, x, y)


def _mod(x, y):
    out = cas.fmod(x, y)
    return cas.if_else(out * cas.sign(y) < 0, out + y, out)


ELEMENTWISE = {
    **{n: getattr(operator, o) for n, o in dict(add="add", subtract="sub", multiply="mul", divide="truediv", less="lt", less_equal="le", greater="gt", greater_equal="ge", equal="eq", not_equal="ne", negative="neg").items()},
    **{n: getattr(cas, n) for n in "sin cos tan sinh cosh tanh arcsinh arccosh arctanh exp log log10 log1p expm1 sqrt floor ceil sign fmin fmax hypot erf".split()},
    "power": lambda x, y: x**y, "float_power": lambda x, y: x**y, "square": lambda x: x**2,
    "reciprocal": lambda x: 1 / x, "absolute": cas.fabs, "fabs": cas.fabs, "positive": lambda x: x,
    "arcsin": cas.asin, "arccos": cas.acos, "arctan": cas.atan, "arctan2": cas.atan2,
    "maximum": _maximum, "minimum": _minimum, "where": cas.if_else, "remainder": _mod, "fmod": cas.fmod,
    "floor_divide": lambda x, y: cas.floor(x / y), "cbrt": lambda x: cas.sign(x) * cas.fabs(x) ** (1 / 3),
    "logical_and": cas.logic_and, "logical_or": cas.logic_or, "logical_not": cas.logic_not, "invert": cas.logic_not,
    "bitwise_and": cas.logic_and, "bitwise_or": cas.logic_or,
    "deg2rad": lambda x: x * (np.pi / 180), "radians": lambda x: x * (np.pi / 180),
    "rad2deg": lambda x: x * (180 / np.pi), "degrees": lambda x: x * (180 / np.pi),
    # (CasADi simplifies `x != x` to 0.)
    "isnan": lambda x: cas.logic_not(cas.fabs(x) <= np.inf), "isfinite": lambda x: cas.fabs(x) < np.inf,
    "sinc": lambda x: cas.if_else(x == 0, 1, cas.sin(np.pi * x) / (np.pi * x)),
}  # fmt: skip

# The same functions, for arguments of which one at least is an `MX`
MX_ELEMENTWISE = {
    **{n: _step(o) for n, o in dict(add="ADD", subtract="SUB", multiply="MUL", less="LT", less_equal="LE", equal="EQ", not_equal="NE", fmin="FMIN", fmax="FMAX", hypot="HYPOT", arctan2="ATAN2", fmod="FMOD", power="POW", float_power="POW", logical_and="AND", logical_or="OR", bitwise_and="AND", bitwise_or="OR").items()},
    "greater": _step("LT", swap=True), "greater_equal": _step("LE", swap=True),
    "divide": _divide,
    **{n: _step(n.upper(), 1) for n in "sin cos tan sinh cosh tanh exp log log1p expm1 sqrt floor ceil sign erf".split()},
    **{n: _step(o, 1) for n, o in dict(negative="NEG", arcsinh="ASINH", arccosh="ACOSH", arctanh="ATANH", absolute="FABS", fabs="FABS", arcsin="ASIN", arccos="ACOS", arctan="ATAN", logical_not="NOT", invert="NOT").items()},
    "square": lambda x: _binary(cas.OP_POW, x, 2), "reciprocal": lambda x: _binary(cas.OP_DIV, 1, x),
    "where": _if_else,
    "deg2rad": lambda x: _binary(cas.OP_MUL, x, np.pi / 180), "radians": lambda x: _binary(cas.OP_MUL, x, np.pi / 180),
    "rad2deg": lambda x: _binary(cas.OP_MUL, x, 180 / np.pi), "degrees": lambda x: _binary(cas.OP_MUL, x, 180 / np.pi),
}  # fmt: skip


def _constant(x):
    x = np.asarray(x)
    return float(x.item()) if x.size == 1 else cas.DM(np.asarray(x, float).ravel())


def _shape(x):
    x = x.value if type(x) is u.Node else x
    return x.shape if isinstance(x, (np.ndarray, np.generic)) else np.shape(x)


# For the steps whose results have zeros from those of constants: the result with these as CasADi's structural zeros
_zeros = weakref.WeakKeyDictionary()


def _column(x):
    """Return an array as a column with all its elements stored."""
    if type(x) is not u.Node:
        return _constant(x)
    # (Moves, joins and elementwise steps of dense columns are dense. Inputs, `Operation`s and the others, such as
    # `np.cumsum()`, may have structural zeros.)
    fn = x.fn
    is_dense = fn is not None and fn.__name__ not in OTHERS and not isinstance(fn, u.Operation)
    return x.translation if is_dense else _dense(x.translation)


def _known_zeros(x):
    """Return an array as a column, with its zeros from those of constants as structural zeros."""
    return _zeros.get(x, x.translation)


def _all(x) -> bool:
    """`np.all(x)`, in less time for a number, which most arguments of steps are."""
    return bool(x) if type(x) in (float, int, bool, np.float64, np.bool_) else bool(np.all(x))


def _has_known_zeros(node) -> bool:
    """Return whether the result of a step can have zeros from those of constants: from its arrays, or from numbers."""
    if _zeros and any(n in _zeros for n in (u.nodes_of(node.args) if node.kwargs else node.inputs)):
        return True
    name, args = node.fn.__name__, node.args
    if name not in WITH_NUMBERS_ZEROS:
        return False
    numbers = args[0] if name in u._dispatch.JOINS else args[2:] if node.fn is u.put else args
    return any(type(x) is not u.Node and not _all(x) for x in numbers)


def _matrix(x):
    """Return a matrix of CasADi. (An array with one dimension is a column.)"""
    if type(x) is not u.Node:
        return cas.DM(np.asarray(x, float)) if np.ndim(x) else float(x)
    shape = _shape(x)
    if len(shape) > 2:
        raise ValueError(
            f"CasADi has no arrays with {len(shape)} dimensions, such as {shape}. Pass it `x.reshape({shape[0]}, -1)`, "
            "or one matrix after the other."
        )
    return cas.reshape(_column(x), *shape[::-1]).T if len(shape) == 2 else _column(x)


def flatten(x):
    """Return a matrix of CasADi as a column, in the order of NumPy."""
    return _vec(x if x.size1() == 1 or x.size2() == 1 else x.T)


# Each call of CasADi's functions with an `MX` takes some ten microseconds, mostly to find out which of its versions to take.
# So the translation calls them only to change something.
def _vec(x):
    """Return a matrix of CasADi as a column: the same one if it is one already."""
    return x if x.size2() == 1 else cas.vec(x)


def _dense(x):
    """Return a matrix of CasADi with all its elements stored: the same one if it has them already."""
    return cas.densify(x) if _is_sparse(x) else x


def _is_sparse(x):
    """Return whether a matrix of CasADi has structural zeros."""
    return isinstance(x, (cas.MX, cas.DM, cas.SX)) and not x.is_dense()


def _is_short(n, before):
    """Return whether an axis with `n` elements is so short that a matrix with `before` columns needs too much memory."""
    return n * n < before


def _get_slices(column, before, sizes, after):
    """
    Cut an array of shape (before, sum(sizes), after) along its second axis.

    CasADi finds out itself that each list of numbers is a regular slice, and then keeps only its start, step and end.
    """
    places = np.arange(column.numel()).reshape(before, -1, after)
    ends = np.cumsum([0, *sizes])
    return [_take(column, places[:, i:j].ravel()) for i, j in zip(ends, ends[1:])]


def _product(f, *factors, keep=False):
    """
    Return the product `f` of factors, each given as its input and its column. The zeros of a constant become zeros of
    CasADi's structure, so that the product leaves what they multiply out of its derivatives, as CasADi does for a single
    zero, and as `np.array([0, y, z])` did in 4.x. The product is then made dense again, as every translation is, unless it
    is that of known zeros (see `_zeros`).
    """
    columns = [c for _, c in factors]
    sparse = [cas.sparsify(c) if type(x) is not u.Node and isinstance(c, cas.DM) and not _all(x) else c for x, c in factors]  # fmt: skip
    product = f(*sparse)
    return product if keep or all(map(operator.is_, sparse, columns)) else cas.densify(product)


# Elementwise steps that CasADi computes where an argument has structural zeros as NumPy does with zeros there, apart from the
# sign of zero, which CasADi does not keep for a single zero either: a structural zero if the result is zero, and a stored
# number otherwise. Products and quotients only with some arguments (see `_keeps_zeros()`).
KEEP_ZEROS = set(
    "add subtract negative positive multiply divide where maximum minimum fmax fmin less greater absolute fabs sqrt square "
    "power float_power hypot arctan2 sin tan sinh tanh arcsin arctan arcsinh arctanh floor ceil sign deg2rad radians rad2deg "
    "degrees".split()
)


QUOTIENTS = {"divide", "fmod", "remainder", "floor_divide"}
# The steps whose results can have known zeros from the zeros of numbers among their arguments (see `_has_known_zeros()`), and
# all steps whose translations can keep known zeros (see `_translate()`)
WITH_NUMBERS_ZEROS = u._dispatch.JOINS | {"put", "multiply", "divide", "where", "matmul"}
SPARSE_STEPS = MOVES_AND_JOINS | KEEP_ZEROS | {"sum", "broadcast_to", "matmul"}


def _keeps_zeros(name, args) -> bool:
    """Return whether an elementwise step keeps the structural zeros of its arguments."""
    if name not in KEEP_ZEROS:
        return False
    # Zero times infinity or NaN, as from constants, is NaN. (The values of unsolved arrays are those of the first guess.)
    values = [x.value if type(x) is u.Node else x for x in args]
    if name == "multiply":
        return all(_all(np.isfinite(v)) for v in values)
    if name == "divide":  # The same for zero over zero or NaN
        x, y = args
        return not (type(y) is u.Node and _is_sparse(_known_zeros(y))) and bool(np.all(np.abs(values[1]) > 0))
    if name in ("power", "float_power"):  # 0 ** y is 0 only for y > 0. (CasADi gives an empty pattern for MX(2, 1) ** MX(2, 1).)
        return type(args[1]) is not u.Node and bool(np.all(np.asarray(args[1]) > 0))
    return True


def _spread(x, shape, sparse=False, repeat=True):
    """
    Broadcast an array, except for a constant number: CasADi's formulas do that themselves. For `sparse`, see `_broadcast()`.

    A single number that depends on variables is repeated, too, for a step with `repeat`. With a vector, CasADi up to 3.8.2
    gets the derivatives of the steps `WRONG_WITH_ONE_NUMBER` wrong in reverse mode with several directions, such as those
    of `vector + number`: only the first row has the derivatives by the number (https://github.com/casadi/casadi/pull/4542).
    So it gets those of steps wrong whose derivatives have such steps, one order later (`WITH_STEPS_WRONG_WITH_ONE_NUMBER`).
    Its other steps broadcast the number themselves, in less time.
    """
    own = _shape(x)
    if type(x) is u.Node and own == shape:  # (As `_broadcast()` does, in less time)
        return _known_zeros(x) if sparse else _column(x)
    if type(x) is u.Node and math.prod(own) == 1:
        column = _known_zeros(x) if sparse else _column(x)
        return _repeat(column, math.prod(shape)) if repeat else column
    if math.prod(own) == 1:
        return cas.DM(1, 1) if sparse and not _all(x) else _constant(x)
    return _broadcast(x, shape, sparse)


def _repeat(column, n):
    """Return a column of one element that depends on variables as n elements (see `_spread()`). Others stay."""
    # (`cas.repmat(column, n, 1)` would be a step with n arguments.)
    return cas.vec(cas.repmat(column, 1, n)) if type(column) is cas.MX and column.numel() == 1 < n else column


# The constants that `to_casadi()` has repeated, by their numbers and the two shapes. CasADi takes a list or an array element
# by element, so a large one takes long, and the same small array is often repeated again, such as in each step of a loop.
_constants = {}


def _broadcast(x, shape=None, sparse=False):
    """
    Return an array as a column with all elements of its own, or of another shape. With `sparse`, its structural zeros stay,
    and the zeros of a constant become such.
    """
    own = _shape(x)
    if type(x) is not u.Node:
        x = np.asarray(x, float)
        key = x.tobytes(), own, shape
        column = _constants.get(key)  # (Another thread may empty the table at any time)
        if column is None:
            x = np.broadcast_to(x, own if shape is None else shape)
            column = _constants[key] = cas.DM(
                x.ravel().tolist()
            )  # (Twice as fast as from the array)
        return cas.sparsify(column) if sparse else column
    column = _known_zeros(x) if sparse else _column(x)
    if shape is None or own == shape:
        return column
    own = (1,) * (len(shape) - len(own)) + own
    for is_new, axes in itertools.groupby(range(len(shape)), lambda a: own[a] != shape[a]):  # fmt: skip
        if is_new:  # Repeat each block of the elements that follow
            axes = list(axes)
            after = math.prod(own[axes[-1] + 1 :])
            before = column.numel() // after
            times = math.prod(shape[a] for a in axes)
            if before == 1:
                column = cas.vec(cas.repmat(column, 1, times))
            elif _is_short(times, before):
                places = np.arange(before * after).reshape(before, 1, after)
                column = _take(column, np.repeat(places, times, axis=1).ravel())
            else:
                blocks = cas.reshape(column, after, before)
                column = cas.vec(cas.repmat(blocks.T, 1, times).T)
    return column


def _take(column, numbers):
    """Return some elements of a column."""
    if len(numbers) == 1:  # (As below, in less time)
        return _vec(column[int(numbers[0]) : int(numbers[0]) + 1 : 1])
    n = column.numel()
    step = int(numbers[1]) if len(numbers) == n > 1 else 0
    if step > 1 and n % step == 0 and not _is_short(*sorted([step, n // step])):
        columns = np.arange(n).reshape(-1, step)
        if np.array_equal(numbers, columns.ravel("F")):  # The transpose of a matrix
            return cas.vec(cas.reshape(column, step, -1).T)
    step = int(numbers[1] - numbers[0]) if len(numbers) > 1 else len(numbers)
    if step > 0 and np.all(np.diff(numbers) == step):
        # The same step as from the list, which CasADi takes element by element, and then finds to be a slice
        return _vec(column[int(numbers[0]) : int(numbers[-1]) + 1 : step])
    return _vec(column[numbers.tolist()])  # (A row if the column has one element.)


def _numbers(shape, start=0):
    return np.arange(start, start + math.prod(shape)).reshape(shape)


def _lookup(table, index):
    """Read a table at an index that depends on variables."""
    index = index if isinstance(index, tuple) else (index,)
    shape = _shape(table)
    kinds = [type(i) is u.Node or np.asarray(i).dtype.kind == "i" for i in index]
    if len(index) != len(shape) or not all(kinds):
        raise NotImplementedError(
            f"To read an array of shape {shape} at an index that depends on variables, give one number for each axis, such "
            "as `x[i, j]`. Slices, `None` and `...` do not work there."
        )
    out = np.broadcast_shapes(*map(_shape, index))
    number = 0
    for i, n in zip(index, shape):
        i = _spread(i, out)
        i = cas.if_else(i < 0, i + n, i)
        # CasADi gives NaN for a number outside of the table
        number = cas.if_else((i >= 0) * (i < n), number * n + i, -1)
    return _vec(cas.MX(_broadcast(table))[number])


def _put(x, index, new, sparse=False):
    x_shape, n = _shape(x), math.prod(_shape(x))
    numbers = u.put(_numbers(x_shape), index, _numbers(_shape(new), n)).astype(int)
    changed = np.flatnonzero(numbers.ravel() >= n)
    column, values = _broadcast(x, sparse=sparse), _broadcast(new, sparse=sparse)
    column = type(values if type(column) is cas.DM else column)(column)  # A copy
    if len(changed):
        column[changed.tolist()] = _take(values, numbers.ravel()[changed] - n)
    return column


def _move(fn, args, kwargs, sparse=False):
    name = fn.__name__
    if name == "getitem" and u.nodes_of(args[1]):  # The index is computed, too
        return _lookup(*args)
    if fn is u.put:
        return _put(*args, sparse)
    columns, start = [], [1]

    def number(x):
        """Number the elements of all arrays, from 1. Zero stands for zeros that functions such as `np.diag` add."""
        columns.append(_broadcast(x, sparse=sparse))
        shape = _shape(x)
        start.append(start[-1] + math.prod(shape))
        return _numbers(shape, start[-2])

    if name in u._dispatch.JOINS:
        index = fn([number(x) for x in args[0]], *args[1:], **kwargs)
    elif name.startswith("atleast"):
        index = fn(*map(number, args))
    elif name == "insert":
        index = fn(number(args[0]), args[1], number(args[2]), *args[3:], **kwargs)
    else:
        index = fn(number(args[0]), *args[1:], **kwargs)
    everything = columns[0] if len(columns) == 1 else cas.vertcat(*columns)

    def read(numbers):
        numbers = np.ravel(numbers).astype(int)
        if len(numbers) == start[-1] - 1 and np.all(numbers == np.arange(1, start[-1])):
            return everything  # Only the shape changes
        if numbers.size and numbers.min() == 0:
            return _take(cas.vertcat(cas.DM(1, 1) if sparse else 0, everything), numbers)
        return _take(everything, numbers - 1)

    return [read(i) for i in index] if isinstance(index, (list, tuple)) else read(index)


# A call of a function of Python, as a `_Product`, takes some 3 microseconds (2026). With a layer of a neural network before
# it, a `_Product` and its derivatives take less time than CasADi's own from about 1,000 numbers of the matrix for a vector,
# and 250 for 30 columns; with 8 rows or columns, from 1,000 to 4,000 numbers. By the matrix alone, so that whether a product
# is a `_Product` does not depend on the number of points in an array, nor does the size of the graph.
PYTHON_CALL = 3_000


class _Product(cas.Callback):
    """
    K @ M, for a constant matrix K [r, n] and a dense M [n, p], computed by NumPy with the processor's own routines (BLAS),
    several times as fast as CasADi's loops over the elements for large K. Its derivatives are such products, too: by K along
    directions of M, which are more columns of M, and by K.T in reverse mode.
    """

    def __init__(self, KT: np.ndarray, p: int):
        super().__init__()
        self.KT, self.p = KT, p  # (CasADi stores a matrix column by column, so the memory of M holds M.T: K @ M is M.T @ K.T)
        n, r = KT.shape
        self._in, self._out = cas.Sparsity.dense(n, p), cas.Sparsity.dense(r, p)
        self.kept: list[_Product] = []  # Its derivatives, which live as long as it does
        self.construct(f"product_{r}x{n}x{p}", {"enable_fd": False})

    has_eval_buffer = has_jac_sparsity = has_forward = has_reverse = lambda self, *_: True
    get_n_in = get_n_out = lambda self: 1
    get_sparsity_in = lambda self, i: self._in
    get_sparsity_out = lambda self, i: self._out

    def get_jac_sparsity(self, oind, iind, symmetric):
        return cas.kron(cas.Sparsity.diag(self.p), cas.Sparsity.dense(self._out.size1(), self._in.size1()))

    def eval_buffer(self, arg, res):
        n, r = self.KT.shape
        np.matmul(np.frombuffer(arg[0]).reshape(self.p, n), self.KT, out=np.frombuffer(res[0]).reshape(self.p, r))
        return 0

    def _derivative(self, KT: np.ndarray, n_directions: int, name, inames, onames) -> cas.Function:
        M, seeds = cas.MX.sym("M", self._in), cas.MX.sym("seeds", KT.shape[0], self.p * n_directions)
        result = cas.MX.sym("result", cas.Sparsity(*self._out.shape))  # CasADi passes it, but it is not needed
        self.kept.append(_get_product(KT, self.p * n_directions))
        return cas.Function(name, [M, result, seeds], [self.kept[-1](seeds)], inames, onames)

    def get_forward(self, nfwd, name, inames, onames, opts):
        return self._derivative(self.KT, nfwd, name, inames, onames)

    def get_reverse(self, nadj, name, inames, onames, opts):
        if not hasattr(self, "KT_T"):
            self.KT_T = np.ascontiguousarray(self.KT.T)
        return self._derivative(self.KT_T, nadj, name, inames, onames)


# The matrices K.T of `_Product`s by their numbers, and the products by their matrix and columns, while they live. CasADi
# needs a product to stay alive while a graph calls it: each unknown factor keeps its products (`_users`), so they live as
# long as what depends on it, such as its `Opti`, a solver or a solution. (A product's matrix stays as long as it does, so
# that the id of the matrix in the key is not taken by another one.)
_matrices: "weakref.WeakValueDictionary[tuple, np.ndarray]" = weakref.WeakValueDictionary()
_products: "weakref.WeakValueDictionary[tuple[int, int], _Product]" = weakref.WeakValueDictionary()
_users: "weakref.WeakKeyDictionary[u.Node, list[_Product]]" = weakref.WeakKeyDictionary()


def _get_product(KT: np.ndarray, p: int) -> _Product:
    product = _products.get((id(KT), p))  # (A reference, before the table may lose it)
    return _products.setdefault((id(KT), p), _Product(KT, p)) if product is None else product


# Steps whose results are affine in their arrays, if at most one factor of a product is an array, and only the numerator of a
# quotient, and the steps whose elements each depend on one element of each array (see `_derivatives()`)
AFFINE = MOVES_AND_JOINS | {"add", "subtract", "negative", "positive", "multiply", "divide", "matmul", "sum", "broadcast_to"}
OF_ONE_ELEMENT = ELEMENTWISE.keys() | MOVES_AND_JOINS | {"broadcast_to"}
_kinds: "weakref.WeakKeyDictionary[u.Node, tuple[bool, bool]]" = weakref.WeakKeyDictionary()


def _derivatives(node) -> tuple[bool, bool]:
    """
    Return whether the derivatives of a node by the inputs are constant (it is affine in them), and whether they can be dense
    (its elements depend on several elements of an input), by the steps of its graph, as `_is_of_opti()`, each walked once.
    """
    for n in u.in_order([node], is_done=lambda n: n in _kinds):
        name = n.fn.__name__ if n.fn is not None else None
        arrays = [type(x) is u.Node for x in n.args]
        kinds = [_kinds[i] for i in n.inputs]
        _kinds[n] = (
            n.fn is None
            or (
                name in AFFINE
                and all(affine for affine, _ in kinds)
                and not (name in ("multiply", "matmul") and sum(arrays) > 1)
                and not (name == "divide" and arrays[1])
            ),
            n.fn is not None and (name not in OF_ONE_ELEMENT or any(dense for _, dense in kinds)),
        )
    return _kinds[node]


def _by_blas(a, b):
    """
    Return a @ b as a `_Product` if one factor is a matrix of at least `PYTHON_CALL` numbers, none of which is 0 (which would
    be zeros of CasADi's structure, see `_product()`), or infinite or NaN, so that the result is the same, and the other one
    depends on variables of an `Opti`, with derivatives that are not constant and can be dense, as after a layer of a neural
    network (`_derivatives()`). Else None:
    - CasADi computes the derivatives of its own product by constant ones once, as a constant, such as the Jacobian of a
      constraint `K @ x`, and by sparse ones, such as those of `sin(x)`, in a time of their entries: those of a `_Product`
      would take the time of dense ones in each evaluation.
    - Other graphs of CasADi keep its own products, so that users can still save them and expand them to SX, which CasADi
      cannot do with a `casadi.Callback` (as `_block.is_in_optimization()`).
    """
    if (type(a) is u.Node) is (type(b) is u.Node):
        return None
    K = np.asarray(b if type(a) is u.Node else a)
    x = a if type(a) is u.Node else b
    if not x.is_variable or K.dtype.kind not in "iuf" or K.ndim not in (1, 2) or (x is b and len(_shape(b)) > 2):
        return None
    n = _shape(x)[-1] if x is a else _shape(x)[0]
    p = math.prod(_shape(x)) // n  # The columns of M
    if K.size < PYTHON_CALL or not (np.isfinite(K).all() and K.all()) or _derivatives(x) != (False, True):
        return None
    # K @ M for a constant b: (a @ b).T = b.T @ a.T, so K is b.T, of which NumPy's copy is b, and M is a.T. For a constant
    # a: K is a, and M is b, whose rows CasADi stores one after the other, so that it is transposed, before and after.
    K = np.reshape(K, (n, -1)) if x is a else np.reshape(K, (-1, n)).T
    key = K.shape, hashlib.blake2b(np.ascontiguousarray(K, dtype=float).tobytes()).digest()
    KT = _matrices.get(key)
    KT = _matrices.setdefault(key, np.ascontiguousarray(K, dtype=float)) if KT is None else KT
    product = _get_product(KT, p)
    _users.setdefault(x, []).append(product)
    column = _column(x)
    M = cas.reshape(column, n, -1) if x is a or len(_shape(b)) == 1 else cas.reshape(column, -1, n).T
    result = product(M)
    return _vec(result if x is a or len(_shape(b)) == 1 else result.T)


def _without_products(expressions: list[cas.MX]) -> list[cas.MX]:
    """Return expressions with CasADi's own products for the `_Product`s, which CasADi cannot compile (`jit=True`)."""
    products = {hash(product): product for product in _products.values()}
    while True:  # (The products in those put in their place come next)
        steps = cas.Function("steps", cas.symvar(cas.veccat(*expressions)), expressions)
        calls = [steps.instruction_MX(k) for k in range(steps.n_instructions()) if steps.instruction_id(k) == cas.OP_CALL]
        calls = [call for call in calls if hash(call.which_function()) in products]
        if not calls:
            return expressions
        plain = [cas.mtimes(cas.DM(products[hash(call.which_function())].KT.T), call.dep(0)) for call in calls]
        expressions = cas.graph_substitute(expressions, [call.get_output(0) for call in calls], plain)


def _matmul(a, b, sparse=False):
    (*_, n), (m, *_) = _shape(a), _shape(b)
    product = None if sparse else _by_blas(a, b)
    if product is not None:
        return product

    def transposed(b, a):
        # Return the transpose of the product, as CasADi stores columns. CasADi's loops run down the columns of the first
        # factor, so its derivatives take up to 70 times as long if that has few rows, as a row times a matrix.
        a = a if a.size1() == n else cas.reshape(a, n, -1)
        if b.numel() == m and a.size2() > 1:  # A vector: the same graph as below, in fewer calls, since CasADi joins reshapes
            return a.T @ b
        b = cas.reshape(b, -1, m)
        return b @ a if b.size1() >= a.size2() else (a.T @ b.T).T

    keep = sparse and _keeps_zeros("multiply", (a, b))  # As for the products of elements
    if sparse and not keep:
        return None
    return _vec(_product(transposed, (b, _broadcast(b, sparse=keep)), (a, _broadcast(a, sparse=keep)), keep=keep))


def _each_matrix(f):
    """Apply a function of matrices of CasADi to each matrix of a stack."""

    def apply(*args):
        shapes = [_shape(x) if len(_shape(x)) > 1 else (*_shape(x), 1) for x in args]
        stack = np.broadcast_shapes(*[shape[:-2] for shape in shapes])
        if math.prod(stack) == 1:
            return flatten(cas.densify(f(*[cas.reshape(cas.MX(_broadcast(x)), *s[:-3:-1]).T for x, s in zip(args, shapes)])))  # fmt: skip
        symbols = [cas.MX.sym("x", *shape[:-3:-1]) for shape in shapes]
        result = cas.densify(f(*[x.T for x in symbols])).T
        columns = [
            _broadcast(x, stack + shape[-2:])
            if len(_shape(x)) > 1
            else cas.repmat(_broadcast(x), math.prod(stack), 1)
            for x, shape in zip(args, shapes)
        ]
        each = cas.Function("each", symbols, [result]).map(math.prod(stack))
        return cas.vec(
            each(*[cas.reshape(c, shape[-1], -1) for c, shape in zip(columns, shapes)])
        )

    return apply


def _by_elements(f):
    """Write a function of a matrix as formulas for its elements."""

    def apply(A):
        symbol = cas.SX.sym("A", *A.shape)
        return cas.Function("f", [symbol], [cas.densify(f(cas.SX(symbol)))])(A)

    return _each_matrix(apply)


def _det(A):
    """
    Eliminate one row after the other until three are left. CasADi's own formula has as many terms as a matrix with n rows
    has permutations: with 10 rows, it needs gigabytes.
    """
    factor = 1
    for n in range(A.shape[0], 3, -1):
        for i in range(1, n):  # Bring the largest number of the first column to the top
            top, row = A[0, :], A[i, :]
            swap = cas.fabs(row[0]) > cas.fabs(top[0])
            A[0, :], A[i, :] = cas.if_else(swap, row, top), cas.if_else(swap, top, row)
            factor *= cas.if_else(swap, -1, 1)
        factor *= A[0, 0]
        A = A[1:, 1:] - A[1:, 0] @ A[0, 1:] / A[0, 0]
    return factor * cas.det(A)


def _reduce(x, axis, fold, sparse=False):
    """
    Reduce an array along some axes with `fold`, which does this along one of the three axes of an array. A sum leaves out
    the parts that are known to be zero, and keeps known zeros with `sparse`.
    """
    shape = _shape(x) or (1,)
    column = _known_zeros(x) if sparse else _column(x)
    zeros = _zeros.get(x) if fold is _sum and type(x) is u.Node and not sparse else None
    if axis is None:  # (The same as below, with one group of all axes.)
        return _vec(fold(column, math.prod(shape), 1, zeros) if zeros is not None else fold(column, math.prod(shape), 1))
    axes = [a % len(shape) for a in (axis if isinstance(axis, tuple) else (axis,))]
    if not axes:  # Of `axis=()`: each element alone, which `np.any()` still turns into a boolean
        return _vec(fold(column, 1, column.numel()))
    after = 1
    for is_reduced, group in itertools.groupby(reversed(range(len(shape))), axes.__contains__):  # fmt: skip
        n = math.prod(shape[a] for a in group)
        if is_reduced:
            column = _vec(fold(column, n, after, zeros) if zeros is not None else fold(column, n, after))
            zeros = None
        else:
            after *= n
    return column


def _sum(column, n, after, zeros=None):
    before = column.numel() // (n * after)
    if zeros is not None and zeros.nnz() == 0:  # Known to be zero
        return cas.DM.zeros(before * after)
    if _is_short(n, before):
        parts = _get_slices(column, before, [1] * n, after)
        if zeros is not None:  # Leave out those that are known to be zero
            parts = [p for p, z in zip(parts, _get_slices(zeros, before, [1] * n, after)) if z.nnz()]
        return functools.reduce(_add, parts, 0)
    if after == 1 == before:
        return cas.sum1(column)
    if after == 1:
        return cas.sum1(cas.reshape(column, n, -1)).T
    # Few long parts, as the coordinates of an airfoil, one part for each Kulfan weight: the sum of the parts. Its derivatives
    # keep the zeros of each part's derivatives in both modes, while those of `cas.repsum()` store all parts in forward mode,
    # and those of a product with ones in reverse mode.
    if n <= after and before == 1:
        return functools.reduce(_add, cas.vertsplit(column, after))
    if n <= after:  # Parts that are not next to each other: a product, which adds them without moving them first
        return cas.mtimes(cas.reshape(column, after, -1), cas.kron(cas.DM.eye(before), cas.DM.ones(n, 1)))
    return cas.repsum(cas.reshape(column, n * after, -1).T, 1, n).T


def _halve(operate, of_column=None):
    """Combine the first half of an array with the second one, until one element is left."""

    def fold(column, n, after):
        if of_column and column.numel() == n:
            return of_column(column)
        before, rest = column.numel() // (n * after), []
        while n > 1:
            n, odd = divmod(n, 2)
            first, second, *last = _get_slices(
                column, before, [n, n] + [1] * odd, after
            )
            column = operate(first, second)
            rest += last
        return functools.reduce(operate, rest, column)

    return fold


def _keeping_nan(extreme, sign: int):
    """
    `cas.mmax()` (`sign` 1) or `cas.mmin()` (-1) of a column, but NaN if an element is NaN, as in NumPy, where CasADi's
    skip it. (Its own step: halving the column with `_maximum()` makes twice as many steps, for 1.2 to 2 times the time
    of each evaluation.) The sum of the column tells: it is NaN if an element is, or if both infinities are in it,
    which a maximum below infinity (a minimum above minus infinity) rules out. So a maximum with infinity and NaN in
    its column is infinity: not a number that passes a limit either. (One pass over the column, where a test of each
    element took three.)
    """

    def of_column(column):
        if type(column) is not cas.MX:
            return cas.DM.nan() if np.isnan(column.full()).any() else extreme(column)
        result = extreme(column)
        # (`x != x` is False for CasADi)
        is_nan = _unary(cas.OP_NOT, _binary(cas.OP_LE, _unary(cas.OP_FABS, cas.sum1(column)), cas.MX(np.inf)))
        is_finite_side = _binary(cas.OP_LT, *((result, cas.MX(np.inf)) if sign > 0 else (cas.MX(-np.inf), result)))
        # (NaN added where it is, which leaves the derivatives of `result` as they are)
        is_lost = _binary(cas.OP_AND, is_nan, is_finite_side)
        return _binary(cas.OP_ADD, result, _binary(cas.OP_IF_ELSE_ZERO, is_lost, cas.MX(np.nan)))

    return of_column


REDUCTIONS = {
    "sum": _sum, "prod": _halve(operator.mul),
    "max": _halve(_maximum, _keeping_nan(cas.mmax, 1)), "amax": _halve(_maximum, _keeping_nan(cas.mmax, 1)),
    "min": _halve(_minimum, _keeping_nan(cas.mmin, -1)), "amin": _halve(_minimum, _keeping_nan(cas.mmin, -1)),
    "any": lambda x, *n: _sum(x != 0, *n) > 0, "all": lambda x, *n: _sum(x == 0, *n) == 0,
}  # fmt: skip


def _accumulate(operate):
    def apply(x, axis=None):
        shape = (axis is not None and _shape(x)) or (math.prod(_shape(x)),)
        axis = (axis or 0) % len(shape)
        n, before = shape[axis], math.prod(shape[:axis])
        # One column for each place along the axis
        rows = cas.reshape(_column(x), -1, before).T
        so_far, new = [cas.MX.sym(name, rows.numel() // n) for name in ("a", "b")]
        total = operate(so_far, new)
        steps = cas.reshape(rows, -1, n)
        if n > 1:
            run = cas.Function("add", [so_far, new], [total, total]).mapaccum(n - 1)
            steps = cas.horzcat(steps[:, 0], run(steps[:, 0], steps[:, 1:])[1])
        return cas.vec(cas.reshape(steps, before, -1).T)

    return apply


def _interp(x, xp, fp):
    if type(x) is u.Node or type(xp) is u.Node:
        table = cas.interpolant(
            "cs_interp", "linear", [int(np.prod(_shape(xp)))], 1, {"inline": True}
        )
        xp, n = cas.MX(_column(xp)), math.prod(_shape(x))
        x = _column(x)
        first, last = (_repeat(xp[i], n) for i in (0, -1))  # (See `_spread()`.)
        x = cas.if_else(x < first, first, cas.if_else(x > last, last, x))
        return table(cas.MX(x).T, xp, _column(fp)).T
    # The result is linear in `fp`, with weights for the two data points around each `x`. NumPy finds these: it
    # interpolates the index of the data points.
    import scipy.sparse

    index = np.interp(np.ravel(x), xp, np.arange(len(xp)))
    weight = index - np.floor(index)  # Stays NaN if `x` is NaN
    index = np.nan_to_num(index)
    rows = np.tile(np.arange(len(index)), 2)
    columns = np.concatenate([np.floor(index), np.ceil(index)]).astype(int)
    weights = scipy.sparse.csc_matrix(
        (np.concatenate([1 - weight, weight]), (rows, columns)),
        shape=(len(index), len(xp)),
    )
    return cas.DM(weights) @ _column(fp)


def _solve(A, b):
    # If no solver is named, CasADi up to 3.8.2 takes special ones for triangular matrices, whose derivatives are wrong, and
    # `cas.inv()` has the same fault for a single element: https://github.com/casadi/casadi/pull/4553
    return cas.solve(cas.MX(A), cas.MX(b), "qr")


def _pinv(A):
    if A.shape[0] >= A.shape[1]:
        return _solve(A.T @ A, A.T)
    return _solve(A @ A.T, A).T


OTHERS = {
    "matmul": _matmul,
    "solve": _each_matrix(_solve),
    "inv": _each_matrix(lambda A: _solve(A, np.eye(A.shape[0]))),
    "pinv": _each_matrix(_pinv),
    "det": _by_elements(_det),
    "cholesky": lambda A, upper=False: _by_elements(lambda a: cas.chol(a) if upper else cas.chol(a).T)(A),
    "cumsum": _accumulate(operator.add),
    "cumprod": _accumulate(operator.mul),
    "accumulate_max": _accumulate(_maximum),
    "accumulate_min": _accumulate(_minimum),
    "_interp_plain": _interp,
}


# Constant numbers that elementwise steps take as they are (see `_translate()`)
PLAIN_NUMBERS = (float, int, np.float64)


def _translate(node, sparse=False):
    """
    Return the column of a step. With `sparse`, that of its known zeros instead (see `_zeros`), or None if the step does not
    keep them.
    """
    fn, args, kwargs = node.fn, node.args, node.kwargs
    name = fn.__name__
    if sparse and name not in SPARSE_STEPS:
        return None
    if isinstance(fn, u.Operation):
        known = {}  # See `_block.known_inputs`

        def matrix(x):
            if type(x) is not u.Node:
                return x
            m = _matrix(x)
            known[id(m)] = _is_of_opti(x)
            return m

        get = functools.partial(u.tree, matrix)
        args, kwargs = get(args), get(kwargs)
        token = _block.known_inputs.set(known)
        try:
            return flatten(fn.to_casadi(*args, **kwargs))
        finally:
            _block.known_inputs.reset(token)
    if not sparse and name in MX_ELEMENTWISE and not kwargs and len(args) <= 3:
        # Most steps: arrays of the result's shape and constant numbers, with variables. The step of `MX`, as below, at once.
        shape = _shape(node)
        if 0 not in shape and not (name == "add" and np.asarray(node.value).dtype == bool):
            columns, is_mx = [], False
            for x in args:
                if type(x) is u.Node and not (name in QUOTIENTS and x in _zeros) and (
                    _shape(x) == shape or math.prod(_shape(x)) == 1 and name not in WITH_STEPS_WRONG_WITH_ONE_NUMBER
                ):  # (See `_spread()`.)
                    column = _column(x)
                    is_mx = is_mx or type(column) is cas.MX
                elif type(x) in PLAIN_NUMBERS:
                    column = float(x)
                else:
                    break
                columns.append(column)
            else:
                if is_mx:
                    return MX_ELEMENTWISE[name](*columns)
    if (
        name == "getitem"
        and type(args[0]) is u.Node
        and isinstance(args[0].value, (list, tuple))
    ):
        return (_known_zeros(args[0]) if sparse else args[0].translation)[args[1]]
    unknown = kwargs.keys() - {"axis", "keepdims", "dtype"} if kwargs else ()
    if (unknown or len(args) > 3) and name in ELEMENTWISE | REDUCTIONS:
        raise NotImplementedError(
            f"`{u.path_of(fn)}()` does not work with these arguments in an optimization yet: {sorted(unknown)}."
        )
    if isinstance(node.value, (list, tuple)) and name in MOVES:  # As from `np.split()`
        return _move(fn, args, kwargs, sparse)
    shape = () if isinstance(node.value, (list, tuple)) else _shape(node)
    if 0 in shape:
        return None if sparse else cas.DM(0, 1)
    if name in ELEMENTWISE:  # (Its result has no elements if an argument has none.)
        if name == "add" and np.asarray(node.value).dtype == bool:
            name = "logical_or"  # In NumPy, True + True is True
        if sparse and not _keeps_zeros(name, args):
            return None
        x, y = (*args, None)[:2]
        if name in QUOTIENTS and type(x) is type(y) is u.Node and x in _zeros and _zeros[x].nnz() == 0:
            # CasADi takes zero over anything for zero, but where the denominator is known to be zero, too, it is NaN. (Not where
            # its value is NaN: that of an unsolved array is unknown, or holds only at the initial guess.)
            stored = _to_numpy(cas.DM(_spread(y, shape, sparse=True).sparsity(), 1)).ravel() > 0
            stored = np.broadcast_to(stored, math.prod(shape))
            return cas.DM(np.where(stored, 0, np.nan))  # (NaN, as from constants, too)
        columns = [_spread(x, shape, sparse, name in WITH_STEPS_WRONG_WITH_ONE_NUMBER) for x in args]
        f = ELEMENTWISE[name]
        if cas.MX in map(type, columns):
            f = MX_ELEMENTWISE.get(name, f)
        if name == "multiply":
            return _product(f, *zip(args, columns), keep=sparse)
        return f(*columns)
    if all(0 in _shape(n) for n in (u.nodes_of(args) if kwargs else node.inputs)):  # Such as the sum of no elements
        return None if sparse else _broadcast(node.value)
    if name == "broadcast_to":
        return _broadcast(args[0], shape, sparse)
    if name in MOVES_AND_JOINS:
        return _move(fn, args, kwargs, sparse)
    if name in REDUCTIONS:
        return _reduce(
            args[0],
            kwargs.get("axis", args[1] if len(args) > 1 else None),
            REDUCTIONS[name],
            sparse,
        )
    if name == "matmul":
        return _matmul(*args, sparse=sparse)
    if name in OTHERS:
        return OTHERS[name](*args, **kwargs)
    raise NotImplementedError(
        f"`{u.path_of(fn)}()` does not work with CasADi yet, so the optimizer cannot use it."
    )


# The input that each symbol stands for, by the hash of the symbol
_inputs = weakref.WeakValueDictionary()

# Of translated nodes: whether they depend on an input of an `Opti` (see `_is_of_opti()`)
_of_opti = weakref.WeakKeyDictionary()


def _is_of_opti(node) -> bool:
    """
    `_block.is_in_optimization()` of a translated node, from the symbols of the inputs of its graph: those of an `Opti`, or
    those that the user made (adopted). This walks each node once, not CasADi's whole graph at each model.
    """
    for n in u.in_order([node], is_done=lambda n: n in _of_opti):
        inputs = n.inputs
        _of_opti[n] = any(_of_opti[i] for i in inputs) if inputs else _block.is_in_optimization([n.translation])
    return _of_opti[node]


def _translate_input(node):
    symbol = cas.MX.sym(f"opti_{node.name}", int(np.size(node.value)))
    _inputs[hash(symbol)] = node
    return symbol


def _get_symbols(arrays: list[u.Unsolved]) -> cas.MX:
    """Return the symbols of some inputs as one column."""
    symbols = [to_casadi(x, flat=True) for x in arrays]
    return cas.vertcat(*symbols) if symbols else cas.MX.sym("nothing", 0)


def export(x):
    """Return an array as a matrix of CasADi for the user, with its blocks kept for good: CasADi takes no reference to them."""
    matrix = to_casadi(x)
    if isinstance(matrix, cas.MX) and len(_products):  # So that users can generate code from it
        [matrix] = _without_products([matrix])
    if isinstance(matrix, cas.MX):  # (Numbers stay as they are)
        _block.keep_blocks(matrix)
    return matrix


def to_casadi(x, flat=False):
    """Return an unsolved array, or a list that contains some, as a matrix of CasADi. Anything else stays."""
    x = u.as_array(x)
    if type(x) is not u.Unsolved:
        return x
    try:
        for node in u.in_order(x, is_done=lambda n: n.translation is not None):
            column = _translate_input(node) if node.fn is None else _translate(node)
            # CasADi simplifies `(vector + number) - vector` to the number: https://github.com/casadi/casadi/issues/4568
            value = node.value
            if isinstance(value, np.ndarray) and value.size > 1 and type(column) is cas.MX and column.numel() == 1:
                column = _repeat(column, value.size)
            zeros = _translate(node, sparse=True) if node.fn is not None and _has_known_zeros(node) else None
            if isinstance(zeros, list) and any(map(_is_sparse, zeros)):  # As from `np.split()`
                _zeros[node] = zeros
            elif zeros is not None and _is_sparse(zeros):
                _zeros[node] = zeros
                if zeros.nnz() == 0:  # All zeros: the constant
                    column = cas.DM.zeros(zeros.numel())
            node.translation = column
    finally:
        _constants.clear()
    if type(x.node.translation) is not cas.MX:
        x.node.translation = cas.MX(x.node.translation)
    return x.node.translation if flat else _matrix(x.node)


# What an expression with constant derivatives may contain, so that it is a sum of multiples of its variables. (The
# derivatives of `floor(x)` or `x > 1` are constant, too.)
ARITHMETIC = {
    getattr(cas, f"OP_{name}")
    for name in "INPUT OUTPUT CONST ASSIGN ADD SUB MUL DIV NEG TWICE SQ INV".split()
}


def known_value(x: u.Unsolved, n_steps: int = 200) -> np.ndarray | None:
    """
    Return the value of an array if its formula shows that it does not depend on unknowns, and None otherwise.

    This looks at the last steps of the formula only, so that it takes no longer for the result of a long calculation.
    """
    ### Find these steps. Everything before them, such as the variables, can have any value.
    steps, queue = set(), collections.deque(u.nodes_of(x))
    while queue and len(steps) < n_steps:
        node = queue.popleft()
        if node not in steps and _is_simple(node):
            steps.add(node)
            queue.extend(node.inputs)

    depth = cas.SX.get_max_depth()
    cas.SX.set_max_depth(5)  # Also if the same formula was written twice
    try:
        ### Repeat them with a symbol for each number that comes before them. CasADi simplifies scalar formulas.
        symbols, copies = [], {}

        def make_symbol(value):
            symbols.append(cas.SX.sym("x", int(np.prod(np.shape(value)))))
            return symbols[-1]

        def copy(node):
            if node not in copies:
                if isinstance(node.value, (list, tuple)):  # As from `np.split()`
                    translation = [make_symbol(part) for part in node.value]
                else:
                    translation = make_symbol(node.value)
                copies[node] = u.Node(node.value, translation=translation)
            return copies[node]

        def copy_nodes(x):
            return u.tree(lambda i: copy(i) if type(i) is u.Node else i, x)

        for node in u.in_order(x, is_done=lambda n: n not in steps):
            step = u.Node(
                node.value, node.fn, copy_nodes(node.args), copy_nodes(node.kwargs)
            )
            step.translation = _translate(step)
            copies[node] = step
        column = cas.SX(copy(x.node).translation)

        ### In sums, such as `0.7 * x - 0.5 * x - 0.2 * x`, only the derivatives simplify to numbers
        f = cas.Function("f", symbols, [column])
        operations = [f.instruction_id(i) for i in range(f.n_instructions())]
        if not column.is_constant() and ARITHMETIC.issuperset(operations):
            slopes = cas.jacobian(column, cas.veccat(*symbols))
            constants = [
                abs(f.instruction_constant(i))
                for i, operation in enumerate(operations)
                if operation == cas.OP_CONST
            ]
            limit = 1e-12 * min([1, *(min(c, 1 / c) for c in constants if c)])
            if slopes.is_constant() and np.all(np.abs(cas.DM(slopes)) <= limit):
                column = cas.substitute(column, cas.veccat(*symbols), 0)
    finally:
        cas.SX.set_max_depth(depth)
        _constants.clear()
    if not column.is_constant():
        return None
    return _to_numpy(cas.DM(column)).reshape(x.shape).astype(x.dtype)[()]


def _is_simple(node: u.Node) -> bool:
    """Return whether CasADi has a scalar formula for a step."""
    if node.fn is None or node.name or isinstance(node.fn, u.Operation):
        return False  # (A variable has a name. What is inside it, such as its scale, does not matter.)
    name = node.fn.__name__
    if name in MOVES_AND_JOINS:
        return not (name == "getitem" and u.nodes_of(node.args[1]))
    others = ELEMENTWISE.keys() | REDUCTIONS.keys()
    others |= {"matmul", "cumsum", "broadcast_to"}
    return name in others and node.kwargs.keys() <= {"axis", "keepdims"}


COMPARISONS = {cas.OP_LE: np.less_equal, cas.OP_LT: np.less, cas.OP_EQ: np.equal}

_symbols = weakref.WeakValueDictionary()  # The input that stands for each symbol that the user made, by its hash


def _formula_of_derivatives(y: u.Unsolved, by: list[u.Unsolved], pick: Callable) -> Callable:
    """
    For `adopt()` of the derivatives of `y` by the inputs `by`: their formula for arrays of PyTorch and JAX, which
    differentiates the steps of `y` in that library, as exactly as those steps allow, at every order. `pick(matrix)` takes
    the entries from the matrix of derivatives, with one row for each element of `y` and one column for each of `by`.
    """
    import aerosandbox.numpy as anp
    from aerosandbox.numpy import _dispatch

    shapes = [np.shape(b.node.value) for b in by]
    ends = np.cumsum([0, *map(math.prod, shapes)])

    def formula_of(inputs: list[u.Node], shape: tuple) -> Callable:
        def formula(*values):
            # The inputs that the derivatives do not depend on, at any value (found here: a walk of the graph of `y`)
            point = {i.node: i.node.value for i in u.get_inputs([y]) if i.node.library is None}  # (Tensors stand for themselves)
            point.update({node: anp.reshape(v, np.shape(node.value)) for node, v in zip(inputs, values)})  # (Raveled)
            like = next((v for v in values if _dispatch.library_of(v) in ("torch", "jax")), None)

            def f(v):
                parts = {b.node: anp.reshape(v[a:e], s) for b, a, e, s in zip(by, ends[:-1], ends[1:], shapes)}
                return anp.reshape(u.evaluate(y, {**point, **parts}), -1)

            at = [point.get(b.node, b.node.value) for b in by]
            if any(_dispatch.library_of(x) is not None for x in at):  # With derivatives of their own
                start = anp.concatenate([anp.reshape(x, -1) for x in at])
            else:
                start = np.concatenate([np.ravel(np.asarray(x, float)) for x in at])
            if _dispatch.library_of(like) == "torch":
                # In reverse mode, a row at a time, with values for solvers inside: PyTorch's forward mode, and the backward
                # pass through it, give NaN where `where()` leaves out a branch that is not finite
                import torch

                adopt = _dispatch._module("torch").adopt
                matrix = torch.func.jacrev(lambda v: f(adopt(v)).as_subclass(torch.Tensor), chunk_size=1)(_dispatch.convert_like(start, like))
            elif _dispatch.library_of(like) == "jax":  # A column at a time, without `vmap()`, so that `hold()` has values
                import jax

                start = _dispatch.convert_like(start, like)
                columns = [jax.jvp(f, (start,), (e,))[1] for e in jax.numpy.eye(start.size, dtype=start.dtype)]
                matrix = jax.numpy.stack(columns, axis=-1)
            else:
                matrix = _dispatch.jacobian_of(f, start, like=like)
            return anp.reshape(pick(matrix), shape)

        return formula

    return formula_of


def _adopt_symbol(symbol: cas.MX) -> u.Node:
    """Return the input that stands for a symbol that the user made, as itself."""
    node = _symbols.get(hash(symbol))
    if node is None:
        n = symbol.numel()
        node = from_casadi(symbol, np.full(n if n != 1 else (), np.nan), name=f"symbol {symbol.name()} of CasADi").node
        _symbols[hash(symbol)] = node
    return node


def _unflatten(column, shape: tuple[int, int]):
    """Undo `flatten()`."""
    return column if column.shape == shape else cas.reshape(column, shape[::-1]).T


def adopt(x: cas.MX | cas.DM, formula_of: Callable | None = None) -> u.Unsolved | np.ndarray:
    """
    Turn a matrix of CasADi into an array. A column gets one dimension, and a single number none. `formula_of(inputs, shape)`, if
    given, gives the same for arrays of PyTorch and JAX, of the values of these input nodes (as for derivatives, see
    `_formula_of_derivatives()`); else an expression of CasADi refuses them.
    """
    if isinstance(x, cas.SX) and x.is_constant():
        x = cas.DM(x)
    if isinstance(x, cas.SX):
        raise TypeError(
            "`aerosandbox.numpy` takes variables of CasADi's type `MX`, but not `SX`."
        )
    rows, columns = x.shape
    shape = (
        (rows, columns)
        if columns > 1 and rows > 1
        else (rows * columns,)
        if rows * columns != 1
        else ()
    )
    if isinstance(x, cas.DM):
        return _to_numpy(x).reshape(shape)[()]
    for operation, compare in COMPARISONS.items():  # A constraint stays one
        if x.is_op(operation):
            # A number, such as the 1 of `f(x) == 1` for a `casadi.Function` f, becomes one
            left, right = [side if cas.symvar(side) else cas.evalf(side) for side in (x.dep(0), x.dep(1))]
            return compare(adopt(left), adopt(right))
    symbols = cas.symvar(x)
    if not symbols:  # A constant that CasADi has not computed, such as a Jacobian of `vector + number`
        return adopt(cas.evalf(x))
    inputs = [_inputs.get(hash(symbol)) for symbol in symbols]
    if all(node is None for node in inputs):  # Only symbols that the user made
        return from_casadi(x, np.full(shape, np.nan), name="expression of CasADi")
    # With those of inputs, too, such as from `np.gradient_of()`: the user's symbols are inputs that stay free
    inputs = [node or _adopt_symbol(symbol) for node, symbol in zip(inputs, symbols)]
    shapes = [symbol.shape for symbol in symbols]
    function = cas.Function("f", symbols, [cas.densify(x)])

    def compute(*values):
        [result] = function.call([_unflatten(cas.DM(v), s) for v, s in zip(values, shapes)])
        return _to_numpy(result).reshape(shape)[()]

    def make_graph(*columns):
        if all(map(cas.is_equal, columns, symbols)):
            return x
        return function.call([_unflatten(c, s) for c, s in zip(columns, shapes)], True, False)[0]  # Other inputs, inlined

    def refuse(*_):
        raise NotImplementedError(
            "Derivatives by tensors of PyTorch or arrays of JAX do not go through expressions of CasADi."
        )

    formula = refuse if formula_of is None else formula_of(inputs, shape)
    step = u.Operation("expression of CasADi", compute, make_graph, formula)
    setattr(step, "laters", _laters_in(x))  # They live as long as it (see `_laters`), as in derivatives by `np.gradient_of()`
    inputs = [u.Unsolved(node) for node in inputs if node is not None]  # (All of them)
    return u.record(step, *[np.ravel(i) if i.ndim > 1 else i for i in inputs])


class _Direction(u.Operation):
    """The derivatives along one direction of a `_ColumnSweep`."""

    sweep: "_ColumnSweep"
    direction: int


class _ColumnSweep:
    """
    The derivatives of a column of CasADi by the elements of an input, as one array for each element, whose graphs are made
    only when an optimization uses them: then those that it uses, in one forward sweep. A constraint on Cnb alone so
    differentiates only along beta, and one on all five stability derivatives along all five at once.
    """

    def __init__(self, column: cas.MX, symbol: cas.MX):
        self.column, self.symbol, self.n = column, symbol, symbol.numel()
        self.wanted: set[int] = set()  # The directions that the problem being translated uses (see `_plan_sweeps()`)
        self.made: dict[int, cas.MX] = {}
        self.all = cas.densify(cas.jtimes(column, symbol, cas.DM.eye(self.n)))  # For the values, and if all are used
        self.symbols = cas.symvar(column)
        self.function = cas.Function("f", self.symbols, [self.all])
        self.laters = _laters_in(column)  # They live as long as this (see `_laters`)
        self.last: tuple = (None, None)

    def values(self, *values) -> np.ndarray:
        key = tuple(np.asarray(v, float).tobytes() for v in values)
        if self.last[0] != key:
            [result] = self.function.call([cas.DM(value) for value in values])
            self.last = key, _to_numpy(result)
        return self.last[1]

    def graph(self, i: int) -> cas.MX:
        if i not in self.made:
            directions = sorted((self.wanted - self.made.keys()) | {i})
            if len(directions) == self.n:
                sweep = self.all
            else:
                sweep = cas.densify(cas.jtimes(self.column, self.symbol, cas.DM.eye(self.n)[:, directions]))
            self.made.update({d: sweep[:, k] for k, d in enumerate(directions)})
            self.wanted.clear()
            if len(self.made) == self.n:
                _sweeps.discard(self)
        return self.made[i]

    def array(self, i: int, formula_of: Callable | None = None) -> u.Unsolved:
        """
        The derivatives by element i, as an array that depends on the same inputs as the column; for tensors, by
        `formula_of` (see `adopt()`).
        """

        def make_graph(*columns):
            if all(map(cas.is_equal, columns, self.symbols)):
                return self.graph(i)
            alone = cas.Function("f", self.symbols, [cas.densify(cas.jtimes(self.column, self.symbol, cas.DM.eye(self.n)[:, i]))])
            return alone.call(columns, True, False)[0]  # Other inputs, inlined

        def refuse(*_):
            raise NotImplementedError(
                "Derivatives by tensors of PyTorch or arrays of JAX do not go through expressions of CasADi."
            )

        nodes = [_inputs[hash(symbol)] for symbol in self.symbols]
        formula = refuse if formula_of is None else formula_of(nodes, (self.column.numel(),))
        step = _Direction("derivatives in CasADi", lambda *values: self.values(*values)[:, i], make_graph, formula)
        step.sweep, step.direction = self, i
        inputs = [u.Unsolved(node) for node in nodes]
        return u.record(step, *[np.ravel(x) if x.ndim > 1 else x for x in inputs])


_sweeps: "weakref.WeakSet[_ColumnSweep]" = weakref.WeakSet()  # Those with derivatives whose graphs are not made yet


def _plan_sweeps(arrays: Sequence) -> None:
    """Note the directions of `_ColumnSweep`s that these arrays use, so that their graphs come from one sweep for each."""
    if _sweeps:
        for node in u.in_order(list(arrays), is_done=lambda n: n.translation is not None):
            if isinstance(node.fn, _Direction):
                node.fn.sweep.wanted.add(node.fn.direction)


def from_casadi(expression, value, name=None) -> u.Unsolved:
    """Return an unsolved array with the elements of a CasADi expression, and the shape of `value`, its initial guess."""
    translation = flatten(cas.MX(expression))
    node = u.Node(np.array(value, float)[()], name=name, translation=translation)
    if laters := _laters_in(translation):  # They live as long as it (a weak key: freed one garbage collection later)
        _kept[node] = laters
    return u.Unsolved(node)


_kept: "weakref.WeakKeyDictionary[u.Node, list]" = weakref.WeakKeyDictionary()  # See `_laters`


##### Graphs for functions of `aerosandbox.numpy`


STOP = "stop_derivatives"  # The name of the function below


def stop_derivatives(x: cas.MX) -> cas.MX:
    """Return the same values, but with zero derivatives."""
    # `cas.stop_diff(x, 1)` alone would evaluate everything that `x` depends on once more
    symbol = cas.MX.sym("x", *x.shape)
    return cas.Function(STOP, [symbol], [cas.stop_diff(symbol, 1)])(x)


class _Later(cas.Callback):
    """
    A function of Python whose results have no derivatives, for `u.call_later()`: it gets the inputs as one column, and
    gives its results as one column. It keeps its last results, since an optimizer evaluates the values, the Jacobian and
    the Hessian at the same point, each with the values.
    """

    def __init__(self, compute: Callable, sizes: list[int], n_out: int):
        super().__init__()
        self._compute, self.sizes, self._width_out = compute, sizes, n_out
        self._width_in = sum(sizes)
        self.last: tuple = (None, None)
        name = f"call_later_{next(_later_numbers)}"
        self.construct(name)
        _laters[name] = self

    def get_sparsity_in(self, i):
        return cas.Sparsity.dense(self._width_in, 1)

    def get_sparsity_out(self, i):
        return cas.Sparsity.dense(self._width_out, 1)

    has_jac_sparsity = has_forward = has_reverse = lambda self, *args: True

    def get_jac_sparsity(self, oind, iind, symmetric):
        return cas.Sparsity(self._width_out, self._width_in)  # No derivatives

    def _zeros(self, name: str, n: int, n_seeds: int, n_results: int) -> cas.Function:
        inputs = [cas.MX.sym("x", self._width_in), cas.MX.sym("y", cas.Sparsity(self._width_out, 1)), cas.MX.sym("s", n_seeds, n)]
        return cas.Function(name, inputs, [cas.MX(n_results, n)])

    def get_forward(self, nfwd, name, inames, onames, opts):
        return self._zeros(name, nfwd, self._width_in, self._width_out)

    def get_reverse(self, nadj, name, inames, onames, opts):
        return self._zeros(name, nadj, self._width_out, self._width_in)

    def eval(self, arg):
        x = _to_numpy(arg[0]).ravel()
        key = x.tobytes()
        if self.last[0] != key:
            parts = np.split(x, np.cumsum(self.sizes)[:-1])
            try:
                result = self._compute(*parts)
            except Exception as error:
                if _block.newest_runs.calls is None:  # Not in a solve: the error goes to the user
                    raise
                u.failures.errors[:] = [*u.failures.errors[-9:], repr(error)]  # In a solve: NaN, where the optimizer steps back
                u.failures.count += 1
                result = np.full(self._width_out, np.nan)
            self.last = key, result
        return [cas.DM(self.last[1])]


# CasADi keeps no reference to a `_Later`: its graphs call it by a raw pointer. So what calls it holds it. Its step does,
# through `compute.later`, and so each node downstream of that step, whose inputs hold it, and whatever an engine makes
# from these nodes while they live (solvers, functions, derivatives). A graph of CasADi that becomes an array again,
# such as derivatives by `np.gradient_of()`, holds them too: in `from_casadi()`, `adopt()` and `_ColumnSweep`, the only ways
# from a graph back to arrays. By the name of its function
_laters: "weakref.WeakValueDictionary[str, _Later]" = weakref.WeakValueDictionary()
_later_numbers = itertools.count()


def _laters_in(expression: cas.MX) -> list[_Later]:
    """The `_Later`s that a graph calls, if there are any now."""
    if not _laters:
        return []
    names = [f.name() for f in cas.Function("f", cas.symvar(expression), [expression]).find_functions()]
    return [_laters[name] for name in names if name in _laters]


def call_later(compute: Callable, columns: Sequence, n_out: int) -> cas.MX:
    """The results of `compute` for the values of `columns`, as one column without derivatives (see `u.call_later()`)."""
    columns = [cas.vec(cas.MX(c)) for c in columns]  # (Vectors and numbers: see `u.call_later()`)
    sizes = [c.numel() for c in columns]
    later = getattr(compute, "later", None)
    if later is None or later.sizes != sizes:
        later = _Later(compute, sizes, n_out)
        setattr(compute, "later", later)  # Its step holds it
    return later(cas.vertcat(*columns))


def solve_sparse(rows: np.ndarray, columns: np.ndarray, entries: cas.MX, b: cas.MX) -> cas.MX:
    """`x` for `A @ x = b`, with a sparse matrix `A` of these entries, which have no derivatives (see `u.solve_sparse()`)."""
    n = cas.MX(b).numel()
    pattern, places = cas.Sparsity.triplet(n, n, list(map(int, rows)), list(map(int, columns)), True)
    # The entries at the same place add up, as in SciPy
    adding = cas.DM(cas.Sparsity.triplet(pattern.nnz(), len(places), list(places), list(range(len(places)))), 1)
    matrix = cas.MX(pattern, adding @ cas.vec(cas.MX(entries)))
    return cas.solve(matrix, cas.MX(b), "qr")


@functools.lru_cache(maxsize=16)
def make_interpolant(
    axes: tuple[bytes, ...], values: bytes, degree: int, outputs: int = 1
) -> cas.Function:
    """Return a function that interpolates in a table, see `aerosandbox.numpy.interpolate`. With several outputs, CasADi
    takes those of each point together, the first axis of its order."""
    if degree == 1:
        grid = [np.frombuffer(axis) for axis in axes]
        table = np.frombuffer(values).reshape([len(axis) for axis in grid] + [outputs], order="F")
        return cas.interpolant("interpolant", "linear", grid, np.moveaxis(table, -1, 0).ravel("F"))
    from aerosandbox.numpy.interpolate import _get_spline

    knots, coefficients = _get_spline(axes, values, degree, outputs)
    coefficients = coefficients if outputs == 1 else np.moveaxis(coefficients, -1, 0)
    return cas.Function.bspline(
        "interpolant", knots, coefficients.ravel("F"), [degree] * len(knots), outputs
    )


def solve_ode(
    rates, t: u.Unsolved, y: u.Unsolved, y0, t0, tf, fractions: np.ndarray
) -> cas.MX:
    """Integrate `rates`, which depend on `t` and `y`, and return `y` at some fractions of the time from `t0` to `tf`."""
    fraction, state = cas.MX.sym("fraction"), cas.MX.sym("state", y.size)
    t.node.translation, y.node.translation = t0 + (tf - t0) * fraction, state
    ode = cas.MX(to_casadi(rates) * (tf - t0))
    parameters = cas.vertcat(
        *[
            x
            for x in cas.symvar(ode)
            if not cas.is_equal(x, fraction) and not cas.is_equal(x, state)
        ]
    )
    # If no state or no parameter has an influence on `ode`, CasADi reads memory that nobody has set, or crashes. So the first
    # state and the last parameter get one, too small to change a result.
    inputs = cas.veccat(state, parameters)
    ode[0] += 1e-100 * (inputs[0] + inputs[-1])
    problem = {"x": state, "p": parameters, "t": fraction, "ode": ode}
    options = {
        "abstol": 1e-8,
        "reltol": 1e-6,
        # The derivatives by the parameters are quadratures. By default, CVODES does not control their error, and they are
        # wrong if `ode` depends on time.
        "quad_err_con": True,
    }
    integrator = cas.integrator("integrator", "cvodes", problem, 0, fractions, options)
    return integrator(x0=y0, p=parameters)["xf"]


##### The engine

# During a solve, the function of the arrays last evaluated together, by the node of the first (and those of all of them and
# of their inputs, as weak references): asked for again, as in a callback in each iteration, they need no new graph. A solve
# forgets them when it ends.
_evaluators = weakref.WeakKeyDictionary()


def _get_columns(arrays: Sequence) -> list[cas.MX]:
    _plan_sweeps([x for x in arrays if type(x) is u.Unsolved])
    return [
        _dense(to_casadi(x, flat=True))
        if type(x) is u.Unsolved
        else cas.MX(_broadcast(x))
        for x in arrays
    ]


def _join(columns: list[cas.MX]) -> cas.MX:
    return cas.vertcat(*columns) if columns else cas.MX(0, 1)


def _without_moves(column: cas.MX) -> tuple[cas.MX, np.ndarray]:
    """
    Return a column without its last steps if these only put its elements in another order, such as `np.stack(..., axis=-1)`,
    and the place of each of its elements in what is left. As rows of a problem, they need no copy: IPOPT ignores their order.
    """
    steps = []
    while column.n_dep() == 1 and column.dep(0).numel() == column.numel() and column.dep(0).is_dense():
        if not (column.is_op(cas.OP_RESHAPE) or column.is_op(cas.OP_TRANSPOSE) or column.is_op(cas.OP_GETNONZEROS)):
            break
        steps.append(column)
        column = column.dep(0)
    places = np.arange(column.numel())  # Of the elements of each step, in the order in which CasADi stores them
    for step in reversed(steps):
        if step.is_op(cas.OP_TRANSPOSE):
            rows, columns = step.dep(0).size()
            places = places.reshape(columns, rows).T.ravel()
        elif step.is_op(cas.OP_GETNONZEROS):
            numbers = step.info().get("nz")
            # Each element of the step before once: its places are 0 to n - 1, whatever moves came before it
            if numbers is None or not np.array_equal(np.sort(numbers), np.arange(places.size)):
                return steps[0], np.arange(steps[0].numel())
            places = places[numbers]
    return _vec(column), places


# Steps through which a column is still a sum of multiples of the variables and numbers
LINEAR = {getattr(cas, f"OP_{name}") for name in "ADD SUB NEG TWICE GETNONZEROS RESHAPE TRANSPOSE HORZCAT VERTCAT PROJECT".split()}


def _is_linear(column: cas.MX, variables: set[int], n_steps: int = 100) -> bool:
    """Return whether a column is a sum of multiples of the variables (by the hashes of their symbols) and numbers, as its
    last `n_steps` steps show. Parameters are not numbers here."""
    kinds: dict[int, int | None] = {}  # 0 for a number, 1 for a sum of multiples of the variables, None for neither

    def kind(e: cas.MX) -> int | None:
        key = hash(e)
        if key not in kinds:
            if e.is_constant():
                kinds[key] = 0
            elif e.is_symbolic():
                kinds[key] = 1 if key in variables else None
            elif len(kinds) >= n_steps or not (e.op() in LINEAR or e.op() in (cas.OP_MUL, cas.OP_DIV)):
                kinds[key] = None
            else:
                parts = [kind(e.dep(i)) for i in range(e.n_dep())]
                if None in parts or (e.op() == cas.OP_MUL and 0 not in parts) or (e.op() == cas.OP_DIV and parts[1] != 0):
                    kinds[key] = None
                else:
                    kinds[key] = int(1 in parts)
        return kinds[key]

    return kind(column) == 1


class _SimpleBounds:
    """
    The elements of `opti.g` that are a positive multiple `a` of one element of the variables, `lower <= a x <= upper` with
    limits that are numbers, and not an equality: IPOPT gets them as `lower / a <= x <= upper / a`, its bounds of `x`. (So they
    hold within one rounding; with `a = 1`, as for `variable(lower=)`, also of a log-transformed variable, exactly.)
    Several bounds of one element give the tightest. If they meet or cross, the element's constraints stay rows of `g`.
    """

    def __init__(self, constraints: Sequence, columns: list[cas.MX], rows: np.ndarray, x: cas.MX):
        n = len(rows)
        sizes = [int(np.size(c.lower)) for c in constraints]
        is_number = [isinstance(c.lower, np.ndarray) and isinstance(c.upper, np.ndarray) and c.lower is not c.upper for c in constraints]  # fmt: skip
        lower, upper = (
            np.concatenate([np.zeros(0), *(np.ravel(getattr(c, side)) if ok else np.full(size, np.nan) for c, ok, size in zip(constraints, is_number, sizes))])  # fmt: skip
            for side in ("lower", "upper")
        )
        ### The variable and the factor of each row of the columns that is a multiple of one
        variables = {hash(s) for s in cas.symvar(x)}
        starts = np.cumsum([0, *(c.numel() for c in columns)])
        linear = [i for i, (column, ok) in enumerate(zip(columns, is_number)) if ok and _is_linear(column, variables)]
        variable, factor = np.full(starts[-1], -1), np.zeros(starts[-1])
        if linear:
            g = cas.vertcat(*(columns[i] for i in linear))
            values, slopes = cas.Function("simple", [x], [g, cas.jacobian(g, x)])(np.zeros(x.numel()))
            slopes = cas.DM(slopes)
            at, columns_of = (np.array(i, int) for i in slopes.sparsity().get_triplet())
            entries = np.array(slopes.nonzeros(), float)
            places = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in linear])
            is_alone = (np.bincount(at, minlength=g.numel()) == 1)[at] & (entries > 0)
            is_alone &= _to_numpy(values).ravel()[at] == 0
            variable[places[at[is_alone]]], factor[places[at[is_alone]]] = columns_of[is_alone], entries[is_alone]
        variable, factor = variable[rows], factor[rows]  # Of each element
        is_bound = (variable >= 0) & ~np.isnan(lower) & ~np.isnan(upper)
        for _ in range(2):  # Again without the elements whose bounds meet or cross
            k = np.flatnonzero(is_bound)
            lbx, ubx = np.full(x.numel(), -np.inf), np.full(x.numel(), np.inf)
            np.fmax.at(lbx, variable[k], lower[k] / factor[k])
            np.fmin.at(ubx, variable[k], upper[k] / factor[k])
            is_bound &= ~(lbx >= ubx)[variable]
        self.lbx, self.ubx = lbx, ubx
        self.is_bound = is_bound
        ### The element whose dual is the multiplier of each bound of x: the first one with the tightest bound
        self.owners = []
        for limits, bounds in ((lower, lbx), (upper, ubx)):
            k = np.flatnonzero(is_bound & np.isfinite(limits))
            k = k[limits[k] / factor[k] == bounds[variable[k]]]
            _, first = np.unique(variable[k], return_index=True)
            self.owners.append(k[first])
        self.variable, self.factor, self.n = variable, factor, n

    def duals(self, lam_x: np.ndarray) -> np.ndarray:
        """The dual of each element of `opti.g` from IPOPT's multipliers of the bounds, which are negative at a lower one."""
        duals = np.zeros(self.n)
        for k, sign in zip(self.owners, (np.minimum, np.maximum)):
            duals[k] += sign(lam_x[self.variable[k]], 0) / self.factor[k]
        return duals

    def lam_x(self, duals: np.ndarray) -> np.ndarray:
        """The multipliers of the bounds for IPOPT from the duals of the elements of `opti.g`, as for a warm start."""
        lam_x = np.zeros(len(self.lbx))
        for k, sign in zip(self.owners, (np.minimum, np.maximum)):
            np.add.at(lam_x, self.variable[k], sign(duals[k], 0) * self.factor[k])
        return lam_x


def _to_vector(arrays: list[u.Unsolved], values: Values) -> np.ndarray:
    parts = [np.ravel(_get_value(x.node, values)) for x in arrays]
    return np.concatenate([np.zeros(0), *parts])


def _get_value(node: u.Node, values: Values) -> np.ndarray:
    if node.library and node not in values:
        return u.value_of_tensor(node.args[0])
    if u.is_fixed(node) and node not in values:
        return node.value
    return values[node]


def _to_numpy(x: cas.DM | np.ndarray) -> np.ndarray:
    """The numbers of a matrix of CasADi, as a 2-D array. (Not `x.full()`: it calls `x.toarray()`, and gives None if Ctrl-C stops that.)"""
    return x if isinstance(x, np.ndarray) else np.asarray(x.toarray())  # (`_AutoScale.from_solver()` gives arrays.)


def _to_values(arrays: list[u.Unsolved], vector: cas.DM) -> Values:
    numbers, end, values = _to_numpy(vector).ravel(), 0, {}
    for x in arrays:
        start, end = end, end + x.size
        values[x.node] = numbers[start:end].reshape(x.shape).copy()
    return values


class _Callback(cas.Callback):
    """What CasADi calls after each iteration."""

    def __init__(self, n_x: int, n_g: int, n_p: int):
        super().__init__()
        self.function = None  # Of the iteration and IPOPT's iterate (`x`, `f`, `g`, `lam_g`, `lam_x`), during a solve
        self._sizes = {"x": n_x, "lam_x": n_x, "g": n_g, "lam_g": n_g, "lam_p": n_p}
        self.iteration = 0
        self.error = None
        self.construct("callback", {})

    def get_n_in(self):
        return cas.nlpsol_n_out()

    def get_n_out(self):
        return 1

    def get_name_in(self, i):
        return cas.nlpsol_out(i)

    def get_sparsity_in(self, i):
        return cas.Sparsity.dense(self._sizes.get(cas.nlpsol_out(i), 1), 1)

    def eval(self, results):
        results = dict(zip(cas.nlpsol_out(), results))
        try:
            if self.function is not None:
                self.function(self.iteration, results)
        except BaseException as error:  # CasADi does not pass it on
            self.error = error
            return [1]  # Stop
        self.iteration += 1
        return [0]


class _Best:
    """Of IPOPT's iterates, the one of least objective whose largest violation is at most `tolerance` (`keep_best`)."""

    def __init__(self, tolerance: float, lbg: np.ndarray, ubg: np.ndarray, bounds: "_SimpleBounds | None"):
        self.tolerance, self.lbg, self.ubg = tolerance, lbg, ubg
        self.lbx, self.ubx = (None, None) if bounds is None else (bounds.lbx, bounds.ubx)
        self.f, self.iteration, self.point = np.inf, None, None

    def violation(self, g: np.ndarray, x: np.ndarray) -> float:
        """The largest violation of a limit of `g`, or of a bound of `x` (NaN if a value is)."""
        parts = [np.zeros(1), self.lbg - g, g - self.ubg]
        if self.lbx is not None:
            parts += [self.lbx - x, x - self.ubx]
        with np.errstate(invalid="ignore"):
            return float(np.max(np.concatenate(parts)))

    def see(self, iteration: int, results: dict) -> None:
        f = float(results["f"])
        x = _to_numpy(results["x"]).ravel()
        if f < self.f and self.violation(_to_numpy(results["g"]).ravel(), x) <= self.tolerance:
            self.f, self.iteration = f, iteration
            self.point = [x, *(_to_numpy(results[k]).ravel() for k in ("lam_g", "lam_x"))]


def _flat(x: cas.DM | np.ndarray) -> np.ndarray:
    return _to_numpy(x).ravel() if isinstance(x, cas.DM) else np.ravel(x)


class _AutoScale:
    """
    `auto_scale`: IPOPT solves for `x / units`, with each row of `g` divided by its size, both from the Jacobian at the start of
    each solve (see `plan_scaling()`). They are parameters of the problem, appended to `p`, so that a solve doesn't build it
    again. Units are only for the elements of free variables; if there are none, `x` stays IPOPT's own.
    """

    def __init__(self, variables: list[u.Unsolved], is_free: Sequence[bool], x: cas.MX, f: cas.MX, columns: list[cas.MX]):
        sizes = [v.size for v in variables]
        self.variable_of = np.repeat(np.arange(len(sizes), dtype=int), sizes)
        self.is_free = np.asarray(is_free, bool)[self.variable_of]
        ends = np.cumsum([0, *(c.numel() for c in columns)])
        self.units, self.factors = np.ones(x.numel()), np.ones(ends[-1])  # Of the solve
        factors = cas.MX.sym("row_factors", int(ends[-1]))
        symbols = [factors]
        if self.is_free.any():
            units, self.x = cas.MX.sym("units", x.numel()), cas.MX.sym("x", x.numel())
            [f, *columns] = cas.substitute([f, *columns], [x], [units * self.x])
            symbols.insert(0, units)
        else:
            self.x = x
        self.f, self.parameters = f, cas.vertcat(*symbols)
        self.pattern: list[np.ndarray] = []  # The entries of the Jacobian: rows, columns (`prepare()`)
        self.evaluate: Any = None  # A function of x and p: g and those entries, made with the pattern
        self.columns = [c * factors[int(i) : int(j)] for c, i, j in zip(columns, ends, ends[1:])]

    def prepare(self, jacobian: cas.Function) -> None:
        """Once, with the solver's own Jacobian (`nlp_jac_g`), whose g and entries `start()` takes, in one call."""
        self.pattern = [np.array(i, int) for i in jacobian.sparsity_out(1).get_triplet()]
        self.evaluate = jacobian  # (As it is: wrapped in a function, it cost up to 3 s more per start with NeuralFoil.)

    def start(self, x0: np.ndarray, p: np.ndarray, lower, upper, bounds: "_SimpleBounds | None") -> None:
        """Choose the units and the factors at the start of a solve, where `x0` and `p` are the problem's own."""
        self.units, self.factors = np.ones(len(self.units)), np.ones(len(self.factors))
        rows, columns = self.pattern
        values, slopes = self.evaluate(x0, self.with_factors(_flat(p)))
        values, entries = _to_numpy(values).ravel(), np.array(cas.DM(slopes).nonzeros(), float)
        lower, upper = _flat(lower), _flat(upper)
        limits = np.zeros(len(self.factors))
        for side in (lower, upper):
            limits = np.maximum(limits, np.where(np.isfinite(side), np.abs(side), 0))
        largest_bounds = None
        if bounds is not None:
            largest_bounds = np.zeros(len(self.units))
            for side in (np.abs(bounds.lbx), np.abs(bounds.ubx)):
                largest_bounds = np.maximum(largest_bounds, np.where(np.isfinite(side), side, 0))
        is_equality = lower == upper
        units, sizes = plan_scaling(
            rows, columns, entries, limits, self.is_free, self.variable_of, largest_bounds, np.where(is_equality, np.abs(values), 0)
        )
        self.units, self.factors = units, 1 / sizes

    def with_factors(self, p: np.ndarray) -> np.ndarray:
        """The parameters of the scaled problem."""
        return np.concatenate([p, *([self.units] if self.is_free.any() else []), self.factors])

    def to_solver(self, arguments: dict) -> dict:
        """IPOPT's arguments from the problem's own."""
        k, d = self.units, self.factors
        changes = {"x0": 1 / k, "lbx": 1 / k, "ubx": 1 / k, "lam_x0": k, "lbg": d, "ubg": d, "lam_g0": 1 / d}
        scaled = {key: _flat(value) * changes[key] if key in changes else value for key, value in arguments.items()}
        return {**scaled, "p": self.with_factors(_flat(arguments["p"]))}

    def from_solver(self, results: dict) -> dict:
        """IPOPT's results or iterate in the problem's own units."""
        k, d = self.units, self.factors
        return {
            **results,  # (`f` and `lam_p`, unchanged)
            "x": _to_numpy(results["x"]).ravel() * self.units,
            "lam_x": _to_numpy(results["lam_x"]).ravel() / self.units,
            "g": _to_numpy(results["g"]).ravel() / self.factors,
            "lam_g": _to_numpy(results["lam_g"]).ravel() * self.factors,
        }


_CPUINFO = Path("/proc/cpuinfo")


def _can_load_smf(library: str) -> bool:
    """The manylinux2014 x86-64 wheel of smf-solver 0.3.8 can raise SIGILL on loading or on first use.
    This kills Python, so the trial solve below can't check this. The newer wheel dispatches at run time.
    """
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        return True
    if _has_instructions():  # First, as `importlib.metadata` is slow to load
        return True

    from importlib.metadata import distribution

    # Check the library IPOPT will open, since SMF_MA97_LIB and SMF_LIB_DIR can point outside the wheel.
    path = Path(library)
    try:
        dist = distribution("smf-solver")
        plugin = dist.locate_file("smf_solver/_libs/libsmf_ma97.so.1")
        if (
            path.is_absolute()
            and path.samefile(str(plugin))  # uv can symlink installed files to its cache.
            and "Tag: py3-none-manylinux_2_28_x86_64" in (dist.read_text("WHEEL") or "").splitlines()
        ):
            return True
    except (ImportError, OSError, RuntimeError, ValueError):
        pass  # Unknown build: it needs the instructions.
    return False


def _has_instructions() -> bool:
    """Whether all processors have the instructions that the manylinux2014 wheel of smf-solver needs."""
    # Linux calls LZCNT "abm". Check every processor: a thread can move between them.
    required = {"avx", "avx2", "bmi1", "bmi2", "fma", "f16c", "movbe", "abm"}
    try:
        processors = _CPUINFO.read_text(encoding="ascii", errors="replace").strip().split("\n\n")
    except OSError:
        return False
    for processor in processors:
        flags = next((line.partition(":")[2] for line in processor.splitlines() if line.startswith("flags")), "")
        if not required.issubset(flags.split()):
            return False
    return True


def _load_smf() -> dict:
    """IPOPT's options for smf-solver, or none if it isn't installed or can't be used."""
    try:
        smf_solver = importlib.import_module("smf_solver")
    except ImportError:
        return {}
    # A try, since IPOPT may not load the library, or may have HSL built in, without the option `hsllib`. (Without an options
    # file `ipopt.opt` of the working directory, which the problems' own solves don't read either.)
    x = cas.MX.sym("x")
    quiet = {"ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.option_file_name": "", "print_time": False}
    try:
        options = {f"ipopt.{k}": v for k, v in smf_solver.ipopt_options(native=False).items()}  # (On Windows, it loads DLLs.)
        if not _can_load_smf(options.get("ipopt.hsllib", "")):
            warnings.warn(
                "Can't confirm that this Linux processor supports the instructions of this smf-solver library "
                "(including AVX2). IPOPT uses MUMPS instead.",
                stacklevel=_user_stacklevel(),
            )
            return {}
        trial = cas.nlpsol("smf_trial", "ipopt", {"x": x, "f": (x - 1) ** 2}, {**options, **quiet})
    except (OSError, RuntimeError) as error:
        reason = str(error).strip().rpartition("\n")[2] or type(error).__name__
        warnings.warn(f"IPOPT can't use smf-solver, so it uses MUMPS: {reason}", stacklevel=_user_stacklevel())
        return {}
    trial(x0=0)
    status = trial.stats()["return_status"]
    if status != "Solve_Succeeded":
        # If the library didn't load ("Invalid_Option"), Python crashes when this solver is deleted, even at its exit: it stays.
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(trial))
        warnings.warn(f"smf-solver is installed, but IPOPT can't use it ({status}), so it uses MUMPS.", stacklevel=_user_stacklevel())
        return {}
    return options


_smf_options: dict | None = None  # Until the first problem
_smf_lock = threading.Lock()


def _get_smf_options() -> dict:
    """`_load_smf()`, once per process."""
    global _smf_options
    with _smf_lock:
        if _smf_options is None:
            # smf reads these once, when it first factors a matrix: in the trial of `_load_smf()`. Then the user's environment,
            # which subprocesses inherit, is as it was. With more threads, the number of iterations changes from run to run.
            # Its cache of analyses can make a result depend on what the process solved before; in 4,000 solves, it changed
            # none, and saved no time.
            settings = {"SMF_NUM_THREADS": "1", "SMF_ANALYSIS_CACHE": "0"}
            before = {name: os.environ.get(name) for name in settings}
            try:
                for name, value in settings.items():
                    os.environ.setdefault(name, value)
                _smf_options = _load_smf()
            finally:
                for name, value in before.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
        return _smf_options


# Where MUMPS solves again after smf: where IPOPT's steps failed (MUMPS solved 4 of 112 such solves, in 1,727 recorded
# problems from up to 5 starts each). Not where IPOPT finds the problem infeasible or reaches a limit that the user set, which
# would take twice as long: MUMPS solved 4 of 326 such solves, and smf 6 of 316 where MUMPS failed so.
_FOR_MUMPS = {"Restoration_Failed", "Error_In_Step_Computation", "Invalid_Number_Detected"}


def _raise_if_interrupted(error: Exception) -> None:
    """Raise a `KeyboardInterrupt` if Ctrl-C caused this error of CasADi."""
    # CasADi makes this of Ctrl-C, sometimes several times, or puts it into the message if it stops a function of Python
    cause: BaseException = error
    while cause.__cause__ is not None:
        cause = cause.__cause__
    if isinstance(cause, KeyboardInterrupt) or str(error).rstrip().endswith("KeyboardInterrupt"):
        raise KeyboardInterrupt from None


def _error_text(error: Exception) -> str:
    """Show a model error on one line, without CasADi's traceback around a Python error."""
    text = str(error).strip()
    if not text.startswith("Error in Function::"):
        return f"{type(error).__name__}: {(text.splitlines() or [''])[0]}"
    # CasADi passes on only the message, after where its wrapper of Python caught it
    found = re.search(r"\.cxx:\d+:\s*", text)
    return " ".join((text[found.end() :] if found else text.splitlines()[-1]).split()) or "an error without a message"


class CasadiEngine(Engine):
    """Solves problems with IPOPT, with derivatives from CasADi."""

    def __init__(
        self,
        problem: Problem,
        max_iter: int = 1000,
        max_runtime: float = 1e20,
        tolerance: float = 1e-8,
        exact_hessian: bool = True,
        callback: bool = False,
        verbose: bool = False,
        warm_start_duals: bool = False,
        jit: bool = False,
        detect_simple_bounds: bool = False,
        expand: bool = False,
        options: dict | None = None,
        keep_best: float | None = None,
        auto_scale: Sequence[bool] | None = None,
    ):
        """`auto_scale`: for each variable, whether it is free (see `plan_scaling()`), or None for no scaling of our own."""
        self.problem, constraints = problem, problem.constraints
        self._keep_best = keep_best  # The largest violation of an iterate that a failed solve may return
        self._duals = [c.dual for c in constraints]
        x, p = _get_symbols(problem.variables), _get_symbols(problem.parameters)
        _plan_sweeps([x for x in [problem.f, *[a for c in constraints for a in (c.g, c.lower, c.upper)]] if type(x) is u.Unsolved])  # fmt: skip
        parts = [_without_moves(column) for column in _get_columns([c.g for c in constraints])]
        columns = [column for column, _ in parts]
        # The row of each element of `opti.g` among those of the columns
        starts = np.cumsum([0, *(c.numel() for c in columns)])
        rows = np.concatenate([np.zeros(0, int), *(places + start for (_, places), start in zip(parts, starts))])
        self._bounds = _SimpleBounds(constraints, columns, rows, x) if detect_simple_bounds else None
        if self._bounds is not None and self._bounds.is_bound.any():  # Only the other rows stay
            is_kept = np.ones(len(rows), bool)
            is_kept[rows[self._bounds.is_bound]] = False
            kept = [np.flatnonzero(is_kept[i:j]) for i, j in zip(starts, starts[1:])]
            columns = [c if len(k) == c.numel() else c[k.tolist()] for c, k in zip(columns, kept) if len(k)]
            rows = (np.cumsum(is_kept) - 1)[rows[~self._bounds.is_bound]]
        else:
            self._bounds = None
        g = _join(columns)
        # The element of `opti.g` in each row of `g`
        self._order = (np.arange(len(rows)) if self._bounds is None else np.flatnonzero(~self._bounds.is_bound))[np.argsort(rows)]  # fmt: skip
        if self._bounds is None and np.array_equal(rows, np.arange(len(rows))):
            self._order = None
        lower = _join(_get_columns([c.lower for c in constraints]))
        upper = _join(_get_columns([c.upper for c in constraints]))
        self._get_bounds = cas.Function("bounds", [p], [lower, upper])
        [f] = _get_columns([problem.f])
        # What depends on the parameters alone, such as the wake of a fixed geometry, is computed once for each solve, not at
        # each evaluation: the solver gets it as more parameters, after the problem's own (and before `auto_scale`'s). The
        # steps are the same, and so are values and derivatives.
        self._parametric: cas.Function | None = None
        if p.numel():
            [f, *columns], symbols, parametric = cas.extract_parametric([f, *columns], p)
            if symbols:
                self._parametric = cas.Function("parametric", [p], parametric)
                p = cas.veccat(p, *symbols)
            g = _join(columns)
        self._scaling = None
        if auto_scale is not None:
            self._scaling = _AutoScale(problem.variables, auto_scale, x, f, columns)
            x, f, columns = self._scaling.x, self._scaling.f, self._scaling.columns
            g, p = _join(columns), cas.vertcat(p, self._scaling.parameters)

        options = options or {}
        self._users_derivatives = bool({"grad_f", "jac_g"} & options.keys())  # Then `own_jacobian_at()` would give those
        all_options = {
            "ipopt.sb": "yes",  # Hide the IPOPT banner.
            "ipopt.max_iter": max_iter,
            "ipopt.max_wall_time": max_runtime,
            "ipopt.tol": tolerance,
            "ipopt.mu_strategy": "adaptive",
            "ipopt.fast_step_computation": "yes",
            # Scale each matrix anew. By default, MUMPS keeps the scaling of the first one.
            "ipopt.mumps_permuting_scaling": 0,
            "expand": expand,
            # Warnings about invalid numbers, such as at a step too far, from which IPOPT recovers.
            "show_eval_warnings": verbose,
        }
        if auto_scale is not None:  # The objective only shrunk, to the rows' slopes. (IPOPT multiplies `obj_scaling_factor` with its own.)
            all_options["ipopt.nlp_scaling_max_gradient"] = 1.0
        if not exact_hessian:
            all_options["ipopt.hessian_approximation"] = "limited-memory"
        if warm_start_duals:  # Otherwise, IPOPT ignores their initial values.
            all_options["ipopt.warm_start_init_point"] = "yes"
        if jit:
            f, g = _without_products([f, g])
        if jit and _block.has_callbacks(cas.veccat(f, g)):
            warnings.warn(
                "`jit=True` has no effect: the problem contains a function of Python, such as a black box or NeuralFoil, "
                "which cannot be compiled.",
                stacklevel=_user_stacklevel(),
            )
        elif jit:
            all_options["jit"] = True
            # options["compiler"] = "shell"  # Recommended by CasADi devs, but doesn't work on my machine
            all_options["jit_options"] = {"flags": ["-O3"]}
        if verbose:
            all_options["ipopt.print_level"] = 5  # Verbose, per-iteration printing.
        else:
            all_options["print_time"] = False  # No time printing
            all_options["ipopt.print_level"] = 0  # No printing from IPOPT

        approximation = {**all_options, **options}.get("ipopt.hessian_approximation")
        # (With CasADi's own simple bounds, its function would get fewer multipliers.)
        if approximation != "limited-memory" and not options.get("detect_simple_bounds"):
            all_options.update(_get_hessian_options(f, g, x, p))

        self._callback = None
        if callback or keep_best is not None:
            self._callback = _Callback(x.numel(), g.numel(), p.numel())
            all_options["iteration_callback"] = self._callback

        # Try smf-solver unless the user chose a linear solver or a library for one. See _FOR_MUMPS for retries.
        ipopt = {**{k[6:]: v for k, v in options.items() if k.startswith("ipopt.")}, **options.get("ipopt", {})}
        chosen = ipopt.get("linear_solver")
        smf = {} if chosen or "hsllib" in ipopt else _get_smf_options()
        self.linear_solver = chosen or ("smf" if smf else "mumps")

        # These are expressions, since CasADi ignores its option `detect_simple_bounds` if it gets a `Function`. With that
        # option, the `g` that it returns is wrong for simple bounds, so nothing here uses it.
        nlp_f, nlp_g = f, g
        # CasADi can't expand linear solves and functions of Python, such as NeuralFoil: then all else is expanded here
        if expand and "expand" not in options and (expanded := _expand_but_opaque_steps([f, g], [x, p])) is not None:
            nlp_f, nlp_g = expanded
            all_options["expand"] = False
        self._nlp = {"x": x, "p": p, "f": nlp_f, "g": nlp_g}
        # The runs of blocks that one point needs, and whether the solve takes the exact Hessian, see `_block`
        steps = _block.function_of([*columns, f])  # (Once for both uses: making it takes long for a large problem.)
        self._runs = _block.count_calls(steps), approximation != "limited-memory"
        try:
            # Our own Jacobian (see `_get_jacobian()`), unless the user gives one or its options, or CasADi changes the
            # problem or compiles it. Then CasADi's own, with one direction at a time in reverse mode if the graph has a step
            # that CasADi gets wrong with several. In forward mode for all rows, CasADi's own, too, which it prepares faster.
            given: dict[str, Any] = {**all_options, **options}
            specific = given.get("specific_options", {})
            if "jac_g" in given or "nlp_jac_g" in specific:
                pass
            elif expand or any(map(given.get, ("detect_simple_bounds", "expand", "jit"))):
                if _has_steps_with_one_number(g):
                    options = {**options, "specific_options": {**specific, "nlp_jac_g": {"helper_options": {"max_num_dir": 1}}}}  # fmt: skip
            elif not columns:  # No constraints: no Jacobian to choose
                pass
            else:
                is_reverse, n_directions = _choose_modes(columns, x, steps)
                if is_reverse.any():
                    jacobian = _make_jacobian(columns, x, is_reverse, n_directions)
                    all_options["jac_g"] = cas.Function("nlp_jac_g", [x, p], [g, jacobian], ["x", "p"], ["g", "jac_g_x"])
                else:
                    options = {**options, "specific_options": {**specific, "nlp_jac_g": {"helper_options": {"ad_weight": 0}}}}  # fmt: skip
            self._options: dict[str, Any] = {**all_options, **options}
            self._solver = cas.nlpsol("solver", "ipopt", self._nlp, {**all_options, **smf, **options})
            if self._scaling is not None:
                self._scaling.prepare(self._solver.get_function("nlp_jac_g"))
        except (
            RuntimeError
        ) as error:  # CasADi puts the error of a block into its own message
            message = str(error)
            if "This problem needs fourth derivatives" in message:
                start = message.index("This problem needs fourth derivatives")
                raise NotImplementedError(message[start:]) from None
            raise

    def _with_parametric(self, p: np.ndarray, for_solver: bool = False) -> np.ndarray:
        """
        The solver's parameters (but `auto_scale`'s) from the problem's own: they, and what depends on them alone. If that
        fails `for_solver`, NaN for those, so that IPOPT stops as where it computes them itself, with the error printed.
        """
        if self._parametric is None:
            return p
        try:
            parts = self._parametric.call([cas.DM(p)])
        except (SystemError, RuntimeError) as error:
            _raise_if_interrupted(error)
            if not for_solver:
                raise
            import traceback  # Slow to load, so only when used

            traceback.print_exception(error)
            n = sum(self._parametric.numel_out(i) for i in range(self._parametric.n_out()))
            return np.concatenate([p, np.full(n, np.nan)])
        finally:
            _block.forget_runs()
        return np.concatenate([p, *(_to_numpy(part).ravel(order="F") for part in parts)])

    def solve(self, start: Values, callback=None) -> tuple[Values, dict]:
        p = _to_vector(self.problem.parameters, start)
        lower, upper = self._get_bounds(p)
        duals = _to_vector(self._duals, start)
        lam_g0 = duals
        if self._order is not None:
            lower, upper = (_to_numpy(x).ravel()[self._order] for x in (lower, upper))
            lam_g0 = lam_g0[self._order]
        best = None
        limits = [x if isinstance(x, np.ndarray) else _to_numpy(x).ravel() for x in (lower, upper)]
        if self._keep_best is not None:
            best = _Best(self._keep_best, *limits, self._bounds)
        if self._callback is not None:
            self._callback.iteration, self._callback.error = 0, None
            limit_check, objectives = _Best(0, *limits, self._bounds), []

            def on_iteration(iteration: int, results: dict) -> None:
                if self._scaling is not None:
                    results = self._scaling.from_solver(results)
                if best is not None:
                    best.see(iteration, results)
                if callback is not None:
                    objectives.append(float(results["f"]))
                    g, x = (_to_numpy(results[k]).ravel() for k in ("g", "x"))
                    stats: dict[str, Any] = {"success": False, "return_status": "Running", "iter_count": iteration}
                    stats |= {"iterations": {"obj": list(objectives)}, "violation": limit_check.violation(g, x)}
                    callback(iteration, self._get_values(results["x"], results["lam_g"], results["lam_x"]), stats)

            self._callback.function = on_iteration
        p = self._with_parametric(p, for_solver=True)
        arguments = {
            "x0": _to_vector(self.problem.variables, start),
            "lam_g0": lam_g0,
            "p": p,
            "lbg": lower,
            "ubg": upper,
        }
        if self._bounds is not None:
            arguments.update(lbx=self._bounds.lbx, ubx=self._bounds.ubx, lam_x0=self._bounds.lam_x(duals))
        linear_solver, solver = self.linear_solver, self._solver
        runs = _block.newest_runs
        kept, (runs.calls, runs.exact_hessian) = (runs.calls, runs.exact_hessian), self._runs
        try:
            start_time = time.perf_counter()  # (CasADi's stats() have the time only with `print_time`.)
            if self._scaling is not None:
                self._scaling.start(arguments["x0"], p, lower, upper, self._bounds)
                arguments = self._scaling.to_solver(arguments)
            result = solver(**arguments)
            stats = solver.stats()
            if linear_solver == "smf" and stats["return_status"] in _FOR_MUMPS:
                limits = {  # Again with MUMPS, within what is left
                    "ipopt.max_iter": self._options["ipopt.max_iter"] - stats["iter_count"],
                    "ipopt.max_wall_time": self._options["ipopt.max_wall_time"] - (time.perf_counter() - start_time),
                }
                if min(limits.values()) > 0:
                    linear_solver = "mumps"
                    solver = cas.nlpsol("solver", "ipopt", self._nlp, {**self._options, **limits})
                    result = solver(**arguments)
                    stats = solver.stats()
        except (SystemError, RuntimeError) as error:
            _raise_if_interrupted(error)
            raise
        finally:
            _block.forget_runs()
            _evaluators.clear()
            runs.calls, runs.exact_hessian = kept
            if self._callback is not None:
                # It may refer to the `Opti`, which refers to this engine.
                self._callback.function = None
        if self._callback is not None and self._callback.error is not None:
            error, self._callback.error = self._callback.error, None
            raise error
        stats = {**stats, "linear_solver": linear_solver}
        if stats["return_status"] == "NonIpopt_Exception_Thrown":
            raise KeyboardInterrupt  # Ctrl-C while Python computed a part of the model
        if self._scaling is not None:
            result = self._scaling.from_solver(result)
        point = [result["x"], result["lam_g"], result["lam_x"]]
        if best is not None and not stats["success"] and best.point is not None:
            # The best iterate, unless the last one is as good: feasible, and of an objective at most as large
            last = best.violation(_to_numpy(result["g"]).ravel(), _to_numpy(result["x"]).ravel())
            if not (last <= best.tolerance and float(result["f"]) <= best.f):
                point = [cas.DM(x) for x in best.point]
                stats["best_iteration"] = best.iteration
        # What was minimized at the point returned, and its largest violation: only where IPOPT evaluated that point, as at an
        # optimum, or an acceptable one (after a failed evaluation, its numbers are not of the point)
        if stats["success"] and "best_iteration" not in stats:
            limits = [x if isinstance(x, np.ndarray) else _to_numpy(x).ravel() for x in (lower, upper)]
            g, x = (_to_numpy(result[k]).ravel() for k in ("g", "x"))
            stats["f"], stats["violation"] = float(result["f"]), _Best(0, *limits, self._bounds).violation(g, x)
        return self._get_values(*point), stats

    def _get_values(self, x: cas.DM, lam_g: cas.DM, lam_x: cas.DM) -> Values:
        """The values of the variables and the duals of the constraints, from IPOPT's."""
        duals = _to_numpy(lam_g).ravel()
        if self._order is not None:
            duals = np.zeros(len(self._order)) if self._bounds is None else self._bounds.duals(_to_numpy(lam_x).ravel())
            duals[self._order] = _to_numpy(lam_g).ravel()
        return {**_to_values(self.problem.variables, x), **_to_values(self._duals, cas.DM(duals))}

    @staticmethod
    def evaluate(
        arrays: Sequence[u.Unsolved | np.ndarray],
        values: Values,
        kept: dict | None = None,
        *,
        previous: dict | None = None,
    ) -> list[np.ndarray]:
        nodes = [x.node if type(x) is u.Unsolved else None for x in arrays]
        in_solve = _block.newest_runs.calls is not None  # Whose runs at the current point a callback reuses
        store = _evaluators if in_solve else kept
        key = nodes[0] if store is not None and nodes and None not in nodes else None
        kept = store.get(key) if store is not None and key is not None else None
        if kept is not None and [ref() for ref in kept[0]] == nodes:
            _, columns, symbols, refs, function = kept
            inputs = [ref() for ref in refs]
        else:
            columns = _get_columns(arrays)
            symbols = cas.symvar(_join(columns))
            inputs = [_inputs.get(hash(symbol)) for symbol in symbols]
            function = None
        for symbol, node in zip(symbols, inputs):
            if node is None or not (node in values or node.library or u.is_fixed(node)):
                name = symbol.name() if node is None else node.name
                raise u.NoValueYet(u.NO_VALUE_HERE.format(name))
        if function is None:
            function = cas.Function("evaluate", symbols, columns)
            if store is not None and key is not None:
                refs = [weakref.ref(n) for n in inputs]
                store[key] = [weakref.ref(n) for n in nodes], columns, symbols, refs, function
        points = [cas.DM(np.ravel(_get_value(node, values))) for node in inputs if node is not None]  # (All, see above)
        # A check inside a solver callback already has the solver's runs. Don't change their lifetime or settings.
        if in_solve:
            results = function.call(points)
        else:
            try:
                if previous is not None:
                    _block.newest_runs.before.update(previous)
                    previous.clear()
                    _block.newest_runs.eager = False  # Values only, no Jacobian follows a bound probe.
                results = function.call(points)
                if previous is not None:
                    _block.keep_for_next_probe(previous)
            finally:
                _block.forget_runs()
        return [
            _to_numpy(result).reshape(_shape(x if node is None else node)).copy()
            for result, x, node in zip(results, arrays, nodes)
        ]

    @staticmethod
    def jacobian(y: u.Unsolved | np.ndarray, x: list[u.Unsolved]) -> tuple:
        [column] = _get_columns([y])
        symbols = _get_symbols(x)
        derivatives = _get_jacobian([column], symbols)
        rows, columns = derivatives.sparsity().get_triplet()
        # With a formula for tensors, too: that of the steps of `y`, differentiated by their library
        places = np.array(rows, dtype=int) * symbols.numel() + np.array(columns, dtype=int)
        formula_of = _formula_of_derivatives(y, x, lambda matrix: matrix.reshape(-1)[places]) if type(y) is u.Unsolved else None
        entries = np.reshape(adopt(derivatives.nz[:], formula_of), -1)
        return np.array(rows, dtype=int), np.array(columns, dtype=int), entries


    @staticmethod
    def jacobian_at(y: u.Unsolved | np.ndarray, x: list[u.Unsolved]) -> tuple:
        [column] = _get_columns([y])
        derivatives = _get_jacobian([column], _get_symbols(x))
        rows, columns = (np.array(i, dtype=int) for i in derivatives.sparsity().get_triplet())
        symbols = cas.symvar(column)  # (Those of the derivatives are among them, and far slower to find.)
        nodes = [_inputs.get(hash(symbol)) for symbol in symbols]
        function = cas.Function("jacobian_at", symbols, [column, derivatives.nz[:]])

        def at(values: Values) -> list[np.ndarray]:
            for symbol, node in zip(symbols, nodes):
                if node is None or not (node in values or node.library or u.is_fixed(node)):
                    raise u.NoValueYet(u.NO_VALUE_HERE.format(symbol.name() if node is None else node.name))
            try:
                results = function.call([cas.DM(np.ravel(_get_value(node, values))) for node in nodes if node is not None])
            finally:
                _block.forget_runs()
            return [_to_numpy(result).ravel() for result in results]

        return rows, columns, at

    def own_jacobian_at(self) -> tuple | None:
        """
        `jacobian_at()` of the objective and the constraints, one below the other, by the variables, from the solver's own
        gradient and Jacobian, so that nothing is built; None if its `g` lacks rows of `opti.g` (simple bounds, ours or
        CasADi's), or if the user gave the solver derivatives of their own.
        """
        if self._bounds is not None or not self.problem.constraints or self._users_derivatives:
            return None
        gradient, jacobian = (self._solver.get_function(name) for name in ("nlp_grad_f", "nlp_jac_g"))
        if jacobian.size1_out(1) != sum(c.g.size for c in self.problem.constraints):
            return None
        order = np.arange(jacobian.size1_out(0)) if self._order is None else self._order  # The element of `opti.g` in each row
        g_rows, g_columns = (np.array(i, int) for i in jacobian.sparsity_out(1).get_triplet())
        f_columns = np.array(gradient.jac_sparsity(0, 0).get_triplet()[1], int)  # (Its gradient is stored dense.)
        rows = np.concatenate([np.zeros(len(f_columns), int), order[g_rows] + 1])
        columns = np.concatenate([f_columns, g_columns])
        sort = np.lexsort((rows, columns))  # As `jacobian_at()`'s, by column
        n_scaling = 0 if self._scaling is None else self._scaling.parameters.numel()

        def at(values: Values) -> list[np.ndarray]:
            for x in [*self.problem.variables, *self.problem.parameters]:
                if not (x.node in values or x.node.library or u.is_fixed(x.node)):
                    raise u.NoValueYet(u.NO_VALUE_HERE.format(x.node.name))
            x, p = (_to_vector(arrays, values) for arrays in (self.problem.variables, self.problem.parameters))
            p = np.concatenate([self._with_parametric(p), np.ones(n_scaling)])  # Units and row factors of 1: the problem's own
            point = [cas.DM(x), cas.DM(p)]
            try:
                (f, f_entries), (g, g_entries) = gradient.call(point), jacobian.call(point)
            finally:
                _block.forget_runs()
            y = np.empty(len(order) + 1)
            y[0], y[1 + order] = float(f), _to_numpy(g).ravel()
            entries = [_to_numpy(cas.densify(f_entries)).ravel()[f_columns], np.array(g_entries.nonzeros(), float)]
            return [y, np.concatenate(entries)[sort]]

        return rows[sort], columns[sort], at

    @staticmethod
    def jacobian_columns(y: u.Unsolved, x: u.Unsolved) -> list:
        """The derivatives of y by each element of the input x, as arrays (see `_ColumnSweep`)."""
        [column] = _get_columns([y])
        symbol = _get_symbols([x])
        if any(hash(s) not in _inputs for s in cas.symvar(column)):  # It has symbols that the user made
            derivatives = adopt(cas.densify(cas.jtimes(column, symbol, cas.DM.eye(symbol.numel()))))
            return [np.reshape(derivatives, (column.numel(), -1))[:, i] for i in range(symbol.numel())]
        sweep = _ColumnSweep(column, symbol)
        _sweeps.add(sweep)
        return [sweep.array(i, _formula_of_derivatives(y, [x], lambda matrix, i=i: matrix[:, i])) for i in range(symbol.numel())]


jacobian = CasadiEngine.jacobian  # For the gradients of `aerosandbox.numpy`
jacobian_columns = CasadiEngine.jacobian_columns  # And the stability derivatives
