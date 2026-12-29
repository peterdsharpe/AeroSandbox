"""
What `Opti.check()` finds by walking the recorded graph of a problem: where a NaN or an infinity starts, the steps that
can kink or jump, and constraints that repeat others or that others imply. The numbers come from the engine, as in
`check()`; the source lines from `_unsolved.sources`, which keeps them only for these steps.
"""

import functools
import operator
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy import _dispatch, _unsolved
from aerosandbox.numpy._unsolved import Node, Source, Unsolved

_COMPARISONS = {onp.less, onp.less_equal, onp.greater, onp.greater_equal}
_LOGICAL = {onp.logical_and, onp.logical_or, onp.logical_not, onp.logical_xor, onp.bitwise_and, onp.bitwise_or}
_LOGICAL |= {onp.bitwise_xor, onp.invert}
_JUMPS = {onp.floor, onp.ceil, onp.sign, onp.mod, onp.fmod, onp.floor_divide}

# The library's own kinks that are known and kept (its piecewise-linear geometry, `np.sort()`, the solar flux), by the
# file and function that call NumPy, and the functions of NumPy there (None: all). `check()` lists them apart.
_KNOWN_KINKS: dict[tuple[str, str], set | None] = {
    (os.path.join("geometry", "common.py"), "fraction_between"): None,
    (os.path.join("library", "power_solar.py"), "*"): {onp.fmax, onp.fmin},
}


def _name(fn) -> str:
    """The name of a step's function, as a user writes it, such as "np.maximum"."""
    name = getattr(fn, "__name__", str(fn))
    if fn is _unsolved._interp_plain:
        return "np.interp"
    if isinstance(fn, _unsolved.Operation):
        return name.replace("_", " ")
    return f"np.{ {'absolute': 'abs', 'amax': 'max', 'amin': 'min'}.get(name, name) }"


def _short(file: str, line: int) -> str:
    return f"{os.path.basename(file)}:{line}"


def describe_source(fn, source: Source | None) -> str:
    """Describe a step and where it is, such as "`np.maximum` (wing.py:41)", or, in AeroSandbox, with the user's line."""
    name = _name(source.within if source is not None and source.within is not None else fn)
    if source is None:
        return f"`{name}`"
    if not source.is_library or isinstance(fn, _unsolved.Operation):  # (The line of an `Operation` is where it is used)
        return f"`{name}` ({_short(source.user_file, source.user_line)})"
    where = _short(source.file, source.line)
    return f"`{name}` in `{source.function}()` ({where}), from {_short(source.user_file, source.user_line)}"


def _is_known(fn, source: Source) -> bool:
    if source.within is onp.sort:
        return True
    file = source.file[len(_unsolved._PACKAGE_FOLDER) :]
    for (known_file, function), functions in _KNOWN_KINKS.items():
        if file == known_file and function in ("*", source.function) and (functions is None or fn in functions):
            return True
    return False


##### Where a NaN or an infinity starts


def _is_finite(value) -> bool:
    if isinstance(value, (list, tuple)):
        return all(map(_is_finite, value))
    try:
        return bool(onp.all(onp.isfinite(onp.asarray(_dispatch.get_value(value), dtype=float))))
    except (TypeError, ValueError):
        return True


def find_origins(outputs: list, values: dict) -> list[Node]:
    """
    Return the steps where the NaN and infinite numbers of `outputs` start, at these values of the inputs: those whose
    inputs are all finite and whose result is not, and from which numbers that are not finite reach `outputs`. In the
    order in which they are computed.
    """
    done = dict(values)
    try:
        _unsolved.evaluate(outputs, done, keep=True)
    except (TypeError, ValueError, RuntimeError, ArithmeticError):  # Such as an input without a value here: it cannot say
        return []
    is_finite = {}

    def finite(node: Node) -> bool:
        if node not in is_finite:
            is_finite[node] = _is_finite(done.get(node, node.value))
        return is_finite[node]

    origins, seen = set(), set()
    stack = [n for n in _unsolved.nodes_of(outputs) if not finite(n)]
    while stack:
        node = stack.pop()
        if node in seen or node.fn is None:
            continue
        seen.add(node)
        bad = [i for i in node.inputs if not finite(i)]
        if bad:
            stack += bad
        else:
            origins.add(node)
    order = {n: i for i, n in enumerate(_unsolved.in_order(outputs)) if n in origins}
    return sorted(origins, key=order.__getitem__)


def _why(node: Node, done: dict) -> str:
    """Say why a step gives a NaN or an infinite number from finite ones, such as "of a negative number"."""
    fn = node.fn
    args = [done.get(a, a.value) if type(a) is Node else a for a in node.args]
    try:
        x = onp.asarray(_dispatch.get_value(args[0]), dtype=float) if args else onp.zeros(0)
    except (TypeError, ValueError):
        x = onp.zeros(0)
    if fn is onp.sqrt:
        return "of a negative number"
    if fn in (onp.log, onp.log10, onp.log2, onp.log1p):
        limit = -1 if fn is onp.log1p else 0
        return "of a negative number" if onp.any(x < limit) else "of zero" if limit == 0 else "of -1"
    if fn in (onp.divide, onp.true_divide, onp.reciprocal, onp.floor_divide, onp.mod, onp.fmod):
        return "by zero"
    if fn is onp.power:
        y = onp.asarray(_dispatch.get_value(args[1]), dtype=float)
        if onp.any((x < 0) & (y != onp.round(y))):
            return "of a negative number to a fractional power"
        if onp.any((x == 0) & (y < 0)):
            return "of zero to a negative power"
    if fn in (onp.arcsin, onp.arccos):
        return "of a number beyond -1 or 1"
    if fn is onp.arccosh:
        return "of a number below 1"
    if fn is onp.arctanh:
        return "of a number at or beyond -1 or 1"
    if fn in (onp.exp, onp.multiply, onp.add, onp.subtract, onp.power, onp.cosh, onp.sinh, onp.expm1):
        return "too large for a float"
    if isinstance(fn, _unsolved.Operation):
        return "from finite inputs"
    return "from finite numbers"


def describe_origins(outputs: list, values: dict) -> str:
    """Say where the NaN and infinite numbers of `outputs` start, for `check()`'s message, or "" if it cannot."""
    origins = find_origins(outputs, values)
    if not origins:
        return ""
    done = dict(values)
    _unsolved.evaluate([Unsolved(n) for n in origins], done, keep=True)
    first = origins[0]
    text = f"It starts at {describe_source(first.fn, _unsolved.sources.get(first))}, {_why(first, done)}"
    if len(origins) > 1:
        text += f" (and {len(origins) - 1} more {'step' if len(origins) == 2 else 'steps'})"
    return text


##### Steps that can kink or jump


@dataclass(eq=False)
class Switch:
    """
    A step that can kink or jump where a variable moves it: where the switch function `switch` changes its sign (for
    "jump"s of `np.floor()` and the like, where it crosses an integer, and for `np.interp()`, where it is zero for any of
    its columns). For `np.where()`, `comparison` is the one in its condition that switches it.
    """

    node: Node
    source: Source
    kind: str  # "kink", "jump", or "where"
    switch: Any = None  # A vector, or None if this cannot say how far it is (`np.max()` of an array)
    comparison: Node | None = None
    rule: str = "sign"  # "sign", "integer" (the nearest integer), or "columns" (the closest of the last axis)
    columns: int = 1
    rows: list = field(default_factory=list)  # Where `switch` is among the engine's rows

    @property
    def is_known(self) -> bool:
        return self.source.is_library and _is_known(self.node.fn, self.source)

    def describe(self) -> str:
        return describe_source(self.node.fn, self.source)


def _array(x, shape=None):
    x = Unsolved(x) if type(x) is Node else x
    return x if shape is None else np.broadcast_to(x, shape)


def find_switches(outputs: list) -> list[Switch]:
    """
    Return the steps of `outputs` that can kink or jump where a variable moves them, in the order of the record. Those of
    AeroSandbox itself only if known (see `_KNOWN_KINKS`): it does not test them.
    """
    sources = _unsolved.sources
    order = _unsolved.in_order(outputs)
    booleans, values_of = set(), set()  # Comparisons of variables (and logical steps of them), and those used as values
    for node in order:
        fn = node.fn
        if (fn in _COMPARISONS and node.is_variable) or (fn in _LOGICAL and any(i in booleans for i in node.inputs)):
            booleans.add(node)
        if fn is onp.where:
            values_of.update(i for i in node.args[1:] if type(i) is Node and i in booleans)
        elif fn not in _LOGICAL:
            values_of.update(i for i in node.inputs if i in booleans)

    def comparisons_in(node) -> list[Node]:
        if node.fn in _COMPARISONS:
            return [node]
        return [c for i in node.inputs if i in booleans for c in comparisons_in(i)]

    def difference(comparison: Node, shape: tuple) -> Any:
        p, q = comparison.args
        return np.ravel(_array(_array(p) - _array(q), shape))

    switches = []
    for node in order:
        fn, source = node.fn, sources.get(node)
        if source is None or not node.is_variable or fn not in _unsolved.SWITCHES:
            continue
        if source.is_library and not _is_known(fn, source):
            continue
        shape = onp.shape(node.value)
        add = functools.partial(_add, switches, node, source)
        if fn is onp.where:
            condition, a, b = node.args
            if type(condition) is Node and condition in booleans:
                for comparison in comparisons_in(condition):
                    add("where", difference(comparison, shape), comparison=comparison)
        elif fn in _COMPARISONS:
            if node in values_of:
                add("jump", difference(node, shape))
        elif fn is onp.absolute or fn is onp.sign:
            add("kink" if fn is onp.absolute else "jump", np.ravel(_array(node.args[0])))
        elif fn in (onp.maximum, onp.minimum, onp.fmax, onp.fmin):
            a, b = node.args[:2]
            add("kink", np.ravel(_array(_array(a) - _array(b), shape)))
        elif fn in (onp.floor, onp.ceil):
            add("jump", np.ravel(_array(node.args[0])), rule="integer")
        elif fn in (onp.mod, onp.fmod, onp.floor_divide):
            a, b = node.args[:2]
            add("jump", np.ravel(_array(_array(a) / _array(b), shape)), rule="integer")
        elif fn is _unsolved._interp_plain:
            x, xp = (_array(i) for i in node.args[:2])
            n = onp.size(_unsolved.value_of(xp))
            add("kink", np.ravel(np.expand_dims(x, -1) - np.reshape(xp, (1,) * np.ndim(x) + (-1,))), rule="columns", columns=n)
        else:  # `np.max()` and `np.min()` of an array
            add("kink")
    return switches


def _add(switches: list, node: Node, source: Source, kind: str, switch: Any = None, **kwargs) -> None:
    switches.append(Switch(node, source, kind, switch, **kwargs))


def _rows_of(switches: list[Switch]) -> list:
    """Give each switch its rows, and return the arrays of all of them, one after the other."""
    arrays, start = [], 0
    for s in switches:
        s.rows = []
        for x in [s.switch] if s.switch is not None else []:
            n = int(onp.size(_unsolved.value_of(x)))
            s.rows.append(onp.arange(start, start + n))
            arrays.append(x)
            start += n
    return arrays


@dataclass(eq=False)
class _Evaluator:
    """The values of the rows of all switches and their derivatives by the variables, at any point."""

    rows_at: Callable
    entry_rows: onp.ndarray
    entry_columns: onp.ndarray
    n_rows: int
    variables: list

    def __call__(self, values: dict) -> tuple[onp.ndarray, Any]:
        from scipy import sparse

        numbers, entries = self.rows_at(values)
        n_columns = sum(int(onp.size(v.node.value)) for v in self.variables)
        jacobian = sparse.csr_array((entries, (self.entry_rows, self.entry_columns)), shape=(self.n_rows, n_columns))
        return numbers, jacobian

    def moved(self, values: dict, step: onp.ndarray) -> dict:
        """The values with the variables moved by a step, in the solver's units."""
        moved, start = dict(values), 0
        for v in self.variables:
            size = int(onp.size(v.node.value))
            moved[v.node] = onp.reshape(onp.ravel(values[v.node]) + step[start : start + size], onp.shape(v.node.value))
            start += size
        return moved


def make_evaluator(switches: list[Switch], variables: list, engine) -> _Evaluator | None:
    arrays = _rows_of(switches)
    if not arrays:
        return None
    rows = np.concatenate([np.zeros(0), *arrays])
    entry_rows, entry_columns, rows_at = engine.jacobian_at(rows, variables)
    return _Evaluator(rows_at, entry_rows, entry_columns, int(onp.size(_unsolved.value_of(rows))), variables)


def _distances(s: Switch, numbers: onp.ndarray, jacobian) -> onp.ndarray:
    """How far the point is from each element's switch, in the solver's units (to first order), by element."""
    if s.switch is None:
        return onp.full(1, onp.nan)
    rows = s.rows[0]
    values = numbers[rows]
    if s.rule == "integer":
        values = values - onp.round(values)
    slopes = onp.sqrt(onp.asarray(jacobian[rows].multiply(jacobian[rows]).sum(axis=1))).ravel()
    with onp.errstate(divide="ignore", invalid="ignore"):
        distances = onp.where(values == 0, 0.0, onp.abs(values) / slopes)
    if s.rule == "columns":
        distances = onp.min(onp.reshape(distances, (-1, s.columns)), axis=-1)
    return distances


def _join_of(s: Switch, element: int, values: dict, evaluator: _Evaluator, tolerance: float, engine) -> str | None:
    """
    How the two sides of a `np.where()` meet where its switch is, near this element's point: "smooth" with the same value
    and slope, else "kink" or "jump". Newton steps along the switch function's gradient move there, as long as each at
    least halves it. There, it compares the where's result (or that of the function of NumPy that it is in, such as
    `np.logaddexp()`) with this element of the comparison True and False, by the values and the exact derivatives. They
    agree if they differ by at most the solver's tolerance, relative to their sizes. None if it cannot reach the switch.
    """
    [row] = (r[element] for r in s.rows)
    best = None
    for _ in range(64):  # (Each step at least halves the switch function: far more steps than a float has digits.)
        numbers, jacobian = evaluator(values)
        slope = jacobian[[row]].toarray().ravel()
        size = slope @ slope
        if not onp.isfinite(numbers[row]) or not onp.isfinite(size) or size == 0:
            break
        if best is not None and abs(numbers[row]) > abs(best[0]) / 2:
            break
        best = numbers[row], size, values
        if numbers[row] == 0:
            break
        values = evaluator.moved(values, -numbers[row] * slope / size)
    if best is None or abs(best[0]) / onp.sqrt(best[1]) > tolerance:
        return None
    values = best[2]

    ### The result with this element of the comparison True, and False, and the other ones as they are
    comparison = s.comparison
    assert comparison is not None
    output = composite_output(s.node)
    shape = onp.shape(comparison.value)
    [now] = _unsolved.evaluate([Unsolved(comparison)], values)
    place = onp.broadcast_to(onp.arange(onp.size(now)).reshape(shape), onp.shape(s.node.value)).ravel()[element]
    inputs = {i.node: i for i in _unsolved.get_inputs([Unsolved(output)])}
    sides = []
    for side in (True, False):
        forced = onp.array(now, dtype=bool).copy()
        forced.flat[place] = side
        [result] = _unsolved.evaluate([Unsolved(output)], {**inputs, comparison: forced.reshape(shape)})
        sides.append(np.ravel(result * 1.0))
    rows, columns, at = engine.jacobian_at(np.concatenate(sides), evaluator.variables)
    numbers, entries = at(values)
    n = len(numbers) // 2
    from scipy import sparse

    jacobian = sparse.csr_array((entries, (rows, columns)), shape=(2 * n, int(sum(onp.size(v.node.value) for v in evaluator.variables))))
    jacobian = jacobian.toarray()
    gaps = onp.abs(numbers[:n] - numbers[n:])
    slope_gaps = onp.sqrt(onp.sum((jacobian[:n] - jacobian[n:]) ** 2, axis=1))
    lengths = onp.sqrt(onp.sum(jacobian**2, axis=1))
    lengths = onp.fmax(lengths[:n], lengths[n:])
    if not onp.all(onp.isfinite(numbers)):
        return "jump"
    if not onp.all(onp.isfinite(lengths)):
        return "kink"
    if onp.any(gaps > tolerance * onp.fmax(onp.fmax(onp.abs(numbers[:n]), onp.abs(numbers[n:])), lengths)):
        return "jump"
    if onp.any(slope_gaps > tolerance * lengths):
        return "kink"
    return "smooth"


def composite_output(node: Node) -> Node:
    """The result of the function of NumPy that a step is in, such as `np.logaddexp()`, or else the step itself."""
    reference = _unsolved.composite_outputs.get(node)
    output = None if reference is None else reference()
    return node if output is None else output


def judge(
    switches: list[Switch], evaluator: _Evaluator | None, values: dict, tolerance: float, everywhere: bool, engine
) -> dict[Switch, tuple[float, str | None]]:
    """
    Return the distance from the point to each switch (that of its nearest element, NaN if it cannot say), and how a
    `np.where()` joins there (see `_join_of()`; None for the others). With `everywhere=False`, only for the user's
    `np.where()`s.
    """
    if evaluator is None:
        return {s: (onp.nan, None) for s in switches}
    numbers, jacobian = evaluator(values)
    judged = {}
    for s in switches:
        if not everywhere and (s.kind != "where" or s.source.is_library):
            continue
        distances = _distances(s, numbers, jacobian)
        finite = onp.flatnonzero(onp.isfinite(distances))
        if not len(finite):
            judged[s] = (onp.nan, None)
            continue
        element = int(finite[onp.argmin(distances[finite])])
        smooth = _join_of(s, element, values, evaluator, tolerance, engine) if s.kind == "where" else None
        judged[s] = (float(distances[element]), smooth)
    return judged


@dataclass(eq=False)
class _Found:
    """What `report_switches()` keeps until the problem changes."""

    switches: list[Switch]
    evaluator: _Evaluator | None = None
    has_evaluator: bool = False


def report_switches(
    cache: dict, outputs: list, variables: list, engine, initial: dict, at: dict | None, tolerance: float
) -> tuple[list[str], list[str], list[dict] | None]:
    """
    Return, for `check()`, the user's steps that kink or jump (each described, with "a kink" or "a jump"), the library's
    known kinks, and, at the point `at` if given, up to 5 steps that kink or jump, the nearest first. `cache` keeps the
    switches and their function until the problem changes.
    """
    found = cache.get("check switches")
    if not isinstance(found, _Found):
        found = cache["check switches"] = _Found(find_switches(outputs))
    switches = found.switches
    is_tested = any(s.kind == "where" and not s.source.is_library for s in switches)
    if not found.has_evaluator and (is_tested or (at is not None and switches)):
        found.evaluator, found.has_evaluator = make_evaluator(switches, variables, engine), True
    judged = judge(switches, found.evaluator, initial, tolerance, False, engine)
    kinks = [
        f"{s.describe()}, a {judged[s][1] if s.kind == 'where' else s.kind}"
        for s in switches
        if not s.source.is_library and (s.kind != "where" or judged[s][1] in ("kink", "jump"))
    ]
    known = list(dict.fromkeys(s.describe() for s in switches if s.is_known))
    if at is None:
        return kinks, known, None
    judged = judge(switches, found.evaluator, at, tolerance, True, engine)
    ranked = sorted(
        (distance, i, s, join)
        for i, (s, (distance, join)) in enumerate(judged.items())
        if onp.isfinite(distance) and (s.kind != "where" or join in ("kink", "jump"))
    )
    nearest: list[dict] = []
    for distance, _, s, join in ranked:
        if s.describe() not in [e["name"] for e in nearest]:
            nearest.append({"name": s.describe(), "distance": distance, "kind": join or s.kind, "is_on": distance <= tolerance})
    return kinks, known, nearest[:5]


##### Constraints that repeat others, or that others imply


def _affine(node: Node) -> tuple[Any, Any, Any]:
    """Write a step as `factor * base + offset`, with numbers for factor and offset, as far as it goes: (key, f, o)."""
    factor, offset = 1.0, 0.0
    while True:
        fn, args = node.fn, node.args
        numbers = [not (type(a) is Node) and isinstance(a, (int, float, onp.ndarray, onp.generic)) for a in args]
        if fn is onp.negative:
            factor, offset, node = -factor, -offset, args[0]
            continue
        if fn in (onp.multiply, onp.divide, onp.add, onp.subtract) and len(args) == 2 and sum(numbers) == 1:
            k = onp.asarray(args[numbers.index(True)], dtype=float)
            inner = args[numbers.index(False)]
            if fn is onp.multiply:
                factor, offset = factor * k, offset * k  # g = f * (k * inner) + o
            elif fn is onp.divide and numbers[1]:
                factor = factor / k
            elif fn is onp.add:
                offset = offset + factor * k
            elif fn is onp.subtract:
                offset, factor = (offset - factor * k, factor) if numbers[1] else (offset + factor * k, -factor)
            else:
                break
            node = inner
            continue
        break
    if node.fn is onp.subtract and len(node.args) == 2 and all(type(a) is Node for a in node.args):
        a, b = node.args
        if id(a) > id(b):
            return ("difference", b, a), -factor, offset
        return ("difference", a, b), factor, offset
    return node, factor, offset


def find_repeated(constraints: Sequence, lower: onp.ndarray, upper: onp.ndarray) -> list[tuple[int, int, str]]:
    """
    Return the constraints that others imply everywhere, with the one that implies it: those of the same expression (up
    to a factor and an offset that are numbers), whose limits, which are numbers, are no tighter. "repeats" for an
    equality of the same value, "conflicts" for one of another, "implied" for an inequality. Bounds of variables come first.
    """
    groups: dict[Any, list] = {}
    start = 0
    for i, c in enumerate(constraints):
        n = int(onp.size(c.g.node.value))
        rows = slice(start, start + n)
        start += n
        if type(c.g) is not Unsolved or type(c.lower) is not onp.ndarray or type(c.upper) is not onp.ndarray:
            continue
        key, factor, offset = _affine(c.g.node)
        factor = onp.broadcast_to(factor, (n,)) if onp.size(factor) in (1, n) else None
        if factor is None or onp.any(factor == 0) or onp.size(offset) not in (1, n):
            continue
        offset = onp.broadcast_to(offset, (n,))
        low, high = (lower[rows] - offset) / factor, (upper[rows] - offset) / factor
        low, high = onp.where(factor > 0, low, high), onp.where(factor > 0, high, low)
        groups.setdefault((key, n), []).append((getattr(c, "role", None) is None, i, low, high, c.lower is c.upper))

    found = []
    for members in groups.values():
        members.sort(key=operator.itemgetter(0, 1))  # Bounds first, then in their order
        for k, (_, j, low, high, is_equality) in enumerate(members):
            for _, i, other_low, other_high, other_is_equality in members[:k]:
                if is_equality and other_is_equality:
                    kind = "repeats" if onp.array_equal(low, other_low) else "conflicts"
                elif not is_equality and onp.all(low <= other_low) and onp.all(other_high <= high):
                    kind = "implied"
                else:
                    continue
                found.append((j, i, kind))
                break
    return sorted(found)


def find_dependent(
    rows: onp.ndarray, columns: onp.ndarray, entries: onp.ndarray, shape: tuple[int, int]
) -> list[tuple[int, list[int]]]:
    """
    Return the rows of a Jacobian (each of equality constraints) that are combinations of others, with those others, by
    a QR factorization with column pivoting of its transpose in each connected block, with rows of unit length. The rank
    is to machine precision, as in `numpy.linalg.matrix_rank()`.
    """
    import scipy.linalg
    from scipy import sparse

    if not shape[0]:
        return []
    matrix = sparse.csr_array((entries, (rows, columns)), shape=shape)
    lengths = onp.sqrt(onp.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    n_blocks, block_of = sparse.csgraph.connected_components(matrix @ matrix.T, directed=False)
    found = []
    for block in range(n_blocks):
        members = onp.flatnonzero(block_of == block)
        if len(members) == 1 and lengths[members[0]] > 0:
            continue
        part = matrix[members]
        used = onp.unique(part.indices)
        if not len(used):  # Derivatives of zero
            found += [(int(row), []) for row in members]
            continue
        dense = (part[:, used].toarray() / onp.where(lengths[members] > 0, lengths[members], 1)[:, None]).T
        _, r, pivots = scipy.linalg.qr(dense, mode="economic", pivoting=True)
        diagonal = onp.abs(onp.diagonal(r))
        tolerance = (diagonal[0] if len(diagonal) else 0) * max(dense.shape) * onp.finfo(float).eps
        rank = int(onp.sum(diagonal > tolerance))
        if rank == len(members):
            continue
        independent, dependent = pivots[:rank], pivots[rank:]
        weights = scipy.linalg.lstsq(r[:rank, :rank], r[:rank, rank:])[0] if rank else onp.zeros((0, len(dependent)))
        for k, column in enumerate(dependent):
            others = independent[onp.abs(weights[:, k]) > tolerance] if rank else []
            found.append((int(members[column]), [int(members[i]) for i in others]))
    return sorted(found)
