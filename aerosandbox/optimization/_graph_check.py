"""
What `Opti.check()` finds by walking the recorded graph of a problem: where a NaN or an infinity starts, the steps that
can kink or jump, and constraints that repeat others or that others imply. The numbers come from the engine, as in
`check()`. Nothing is kept while a problem is built, but the results of the functions that `_unsolved.mark()` notes: a
step is named by the constraint (or the objective) that it is in, with that one's line.
"""

import functools
import hashlib
import operator
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.numpy import _dispatch, _unsolved
from aerosandbox.numpy._unsolved import Node, Unsolved

_COMPARISONS = {onp.less, onp.less_equal, onp.greater, onp.greater_equal}
_LOGICAL = {onp.logical_and, onp.logical_or, onp.logical_not, onp.logical_xor, onp.bitwise_and, onp.bitwise_or}
_LOGICAL |= {onp.bitwise_xor, onp.invert}


def _name(fn) -> str:
    """The name of a step's function, as a user writes it, such as "np.maximum"."""
    name = getattr(fn, "__name__", str(fn))
    if fn is _unsolved._interp_plain:
        return "np.interp"
    if isinstance(fn, _unsolved.Operation):
        return name.replace("_", " ")
    return f"np.{ {'absolute': 'abs', 'amax': 'max', 'amin': 'min'}.get(name, name) }"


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
    text = f"It starts at `{_name(first.fn)}`, {_why(first, done)}"
    if len(origins) > 1:
        text += f" (and {len(origins) - 1} more {'step' if len(origins) == 2 else 'steps'})"
    return text


##### Steps that can kink or jump


@dataclass(eq=False)
class Switch:
    """
    A step that can kink or jump where a variable moves it: where the switch function `switch` changes its sign (for
    "jump"s of `np.floor()` and the like, where it crosses an integer, and for `np.interp()`, where it is zero for any of
    its columns).

    It is tested where it switches if it is a `np.where()` (on `comparison`), or in a function that `_unsolved.mark()`
    noted (`unit`, whose result `output` is a function of `input_nodes`, flattened as `inputs`). For a where on its own,
    `inputs` are its two choices (swapped by `logical_not` if `is_negated`); in a function, `sides` are what the step
    gives on its two sides, such as `a` and `b` for `np.maximum(a, b)`.
    """

    node: Node
    kind: str  # "kink", "jump", or "where"
    owner: int  # The first of the `outputs` of `find_switches()` that depends on it
    switch: Any = None  # A vector, or None if this cannot say how far it is (`np.max()` of an array)
    rule: str = "sign"  # "sign", "integer" (the nearest integer), or "columns" (the closest of the last axis)
    columns: int = 1
    comparison: Node | None = None
    inputs: list = field(default_factory=list)
    input_nodes: list = field(default_factory=list)
    output: Node | None = None
    sides: tuple = ()
    is_negated: bool = False
    unit: str | None = None
    is_known: bool = False
    rows: list = field(default_factory=list)  # Where `switch` and the `inputs` are among the engine's rows

    @property
    def is_tested(self) -> bool:
        return bool(self.inputs) and (self.kind == "where" or self.output is not None)

    def name(self) -> str:
        return f"`{self.unit or _name(self.node.fn)}`"

    def signature(self) -> tuple:
        """What tells two steps of one formula apart (such as one line that many calls run), to test it once."""
        node = self.node
        shapes = tuple(onp.shape(a.value) if type(a) is Node else onp.shape(a) for a in node.args)
        kinds = tuple(getattr(a.fn, "__name__", None) if type(a) is Node else "number" for a in node.args)
        return self.unit, getattr(node.fn, "__name__", None), shapes, kinds, self.output is not None


def _array(x, shape=None):
    x = Unsolved(x) if type(x) is Node else x
    return x if shape is None else np.broadcast_to(x, shape)


def _owners(outputs: list) -> dict:
    """The first of the outputs that each step is in, by one walk over the graph."""
    owner: dict = {}
    for k, output in enumerate(outputs):
        for node in _unsolved.in_order([output], is_done=owner.__contains__):
            owner[node] = k
    return owner


def _units_of(order: list) -> dict:
    """For each step in a function that `_unsolved.mark()` noted, the outermost such function: (result, name, inputs, known)."""
    units, sizes = {}, {}
    for output in order:
        if output not in _unsolved.units:
            continue
        name, inputs, is_known = _unsolved.units[output]
        stop = set(inputs)
        inside = [n for n in _unsolved.in_order([output], is_done=stop.__contains__) if n not in stop]
        for node in inside:
            if len(inside) > sizes.get(node, 0):
                units[node], sizes[node] = (output, name, inputs, is_known), len(inside)
    return units


def find_switches(outputs: list) -> list[Switch]:
    """Return the steps of `outputs` that can kink or jump where a variable moves them, in the order of the record."""
    order = _unsolved.in_order(outputs)
    owner = _owners(outputs)
    units = _units_of(order)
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
        fn = node.fn
        if not node.is_variable or fn not in _unsolved.SWITCHES:
            continue
        shape = onp.shape(node.value)
        output, unit, unit_inputs, is_known = units.get(node, (None, None, (), False))
        in_unit = {} if output is None or is_known else {
            "output": output, "input_nodes": list(unit_inputs), "inputs": [np.ravel(Unsolved(i)) for i in unit_inputs]
        }  # fmt: skip
        add = functools.partial(_add, switches, node, owner.get(node, 0), unit=unit, is_known=is_known)
        if fn is onp.where:
            condition, a, b = node.args
            if type(condition) is Node and condition in booleans:
                for comparison in comparisons_in(condition):
                    if in_unit:
                        add("where", difference(comparison, shape), comparison=comparison, **in_unit)
                    elif condition is comparison or (condition.fn in (onp.logical_not, onp.invert) and condition.args[0] is comparison):
                        branches = [np.ravel(_array(np.asarray(x) * 1.0 if type(x) is not Node else x, shape)) for x in (a, b)]
                        add("where", difference(comparison, shape), comparison=comparison, inputs=branches,
                            is_negated=condition is not comparison)  # fmt: skip
                    else:
                        add("where", difference(comparison, shape), comparison=comparison)
        elif fn in _COMPARISONS:
            if node in values_of:
                add("jump", difference(node, shape))
        elif fn is onp.absolute:
            u = _array(node.args[0])
            add("kink", np.ravel(u), sides=(u, -u) if in_unit else (), **in_unit)
        elif fn is onp.sign:
            add("jump", np.ravel(_array(node.args[0])))
        elif fn in (onp.maximum, onp.minimum, onp.fmax, onp.fmin):
            a, b = (_array(x) for x in node.args[:2])
            add("kink", np.ravel(_array(a - b, shape)), sides=(a, b) if in_unit else (), **in_unit)
        elif fn in (onp.floor, onp.ceil):
            add("jump", np.ravel(_array(node.args[0])), rule="integer")
        elif fn in (onp.mod, onp.fmod, onp.floor_divide):
            a, b = node.args[:2]
            add("jump", np.ravel(_array(_array(a) / _array(b), shape)), rule="integer")
        elif fn is _unsolved._interp_plain:
            x, xp = (_array(i) for i in node.args[:2])
            if _unsolved.is_unsolved([x, xp]) and any(type(i) is Unsolved and i.node.is_variable for i in (x, xp)):
                n = onp.size(_unsolved.value_of(xp))
                add("kink", np.ravel(np.expand_dims(x, -1) - np.reshape(xp, (1,) * np.ndim(x) + (-1,))), rule="columns",
                    columns=n)  # fmt: skip
        else:  # `np.max()` and `np.min()` of an array
            add("kink")
    return switches


def _add(switches: list, node: Node, owner: int, kind: str, switch: Any = None, **kwargs) -> None:
    switches.append(Switch(node, kind, owner, switch, **kwargs))


def _rows_of(switches: list[Switch]) -> list:
    """Give each switch its rows, and return the arrays of all of them, one after the other."""
    arrays, start = [], 0
    for s in switches:
        s.rows = []
        for x in ([s.switch] if s.switch is not None else []) + s.inputs:
            n = int(onp.size(_unsolved.value_of(x)))
            s.rows.append(onp.arange(start, start + n))
            arrays.append(x)
            start += n
    return arrays


@dataclass(eq=False)
class _Evaluator:
    """The values of the rows of some switches and their derivatives by the variables, at any point."""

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
    """
    How far the point is from each element's switch, in the solver's units (to first order), by element. Infinite where
    the switch function's slope is zero, since no variable moves the point onto it (or off it) there.
    """
    if s.switch is None:
        return onp.full(1, onp.nan)
    rows = s.rows[0]
    values = numbers[rows]
    if s.rule == "integer":
        values = values - onp.round(values)
    slopes = onp.sqrt(onp.asarray(jacobian[rows].multiply(jacobian[rows]).sum(axis=1))).ravel()
    with onp.errstate(divide="ignore", invalid="ignore"):
        distances = onp.where(slopes == 0, onp.inf, onp.abs(values) / slopes)
    if s.rule == "columns":
        distances = onp.min(onp.reshape(distances, (-1, s.columns)), axis=-1)
    return distances


def _join_of(s: Switch, element: int, values: dict, evaluator: _Evaluator, tolerance: float, engine) -> str | None:
    """
    How the two sides of a step meet where its switch is, near this element's point: "smooth" with the same value and
    slope, else "kink" or "jump"; None if it cannot be tested (see `Switch`), or cannot reach the switch. Newton steps
    along the switch function's gradient move there, as long as each at least halves it. There, it compares the where's
    two choices, or the result of the function that the step is in (such as `np.logaddexp()` or `np.softmax()`) with this
    element on either side, by their values and exact derivatives by the variables. They agree if they differ by at most
    the solver's tolerance, relative to their sizes.
    """
    if not s.is_tested:
        return None
    row = s.rows[0][element]
    best = None
    for _ in range(64):  # (Each step at least halves the switch function: far more steps than a float has digits.)
        numbers, jacobian = evaluator(values)
        slope = jacobian[[row]].toarray().ravel()
        size = slope @ slope
        if not onp.isfinite(numbers[row]) or not onp.isfinite(size) or size == 0:
            break
        if best is not None and abs(numbers[row]) > abs(best[0]) / 2:
            break
        best = numbers[row], size, numbers, jacobian
        if numbers[row] == 0:
            break
        values = evaluator.moved(values, -numbers[row] * slope / size)
    if best is None or abs(best[0]) / onp.sqrt(best[1]) > tolerance:
        return None
    _, _, numbers, jacobian = best

    sides = [r[element] for r in s.rows[1:]][:: -1 if s.is_negated else 1]  # The two choices of the where
    return _compare(numbers[sides], jacobian[sides].toarray(), tolerance)


def _join_in_unit(s: Switch, element: int, values: dict, tolerance: float, engine) -> str | None:
    """
    `_join_of()` for a step in a function that `_unsolved.mark()` noted, as a function of that one's inputs alone (so
    that nothing before it is evaluated again): Newton steps move its inputs onto the switch, where its result on the
    two sides is compared, by the derivatives by its inputs.
    """
    from scipy import sparse

    nodes, output = s.input_nodes, s.output
    assert output is not None
    numbers = _unsolved.evaluate([Unsolved(n) for n in nodes], values, keep=True)
    known = {n: onp.asarray(_dispatch.get_value(v), dtype=float).reshape(onp.shape(n.value)) for n, v in zip(nodes, numbers)}
    stand_ins = [_unsolved.make_input(known[n], "input") for n in nodes]
    given = dict(zip(nodes, stand_ins))
    [switch] = _unsolved.evaluate([s.switch], dict(given))
    rows, columns, at = engine.jacobian_at(np.reshape(switch, -1)[element : element + 1], stand_ins)
    point = {x.node: known[n] for x, n in zip(stand_ins, nodes)}
    sizes = [int(onp.size(x.node.value)) for x in stand_ins]
    best = None
    for _ in range(64):  # (Each step at least halves the switch function: far more steps than a float has digits.)
        [value], entries = at(point)
        slope = onp.zeros(sum(sizes))
        slope[columns] = entries
        size = slope @ slope
        if not onp.isfinite(value) or not onp.isfinite(size) or size == 0:
            break
        if best is not None and abs(value) > abs(best[0]) / 2:
            break
        best = value, size, dict(point)
        if value == 0:
            break
        step = onp.split(-value * slope / size, onp.cumsum(sizes)[:-1])
        point = {k: onp.reshape(onp.ravel(v) + d, onp.shape(v)) for (k, v), d in zip(point.items(), step)}
    if best is None or abs(best[0]) / onp.sqrt(best[1]) > tolerance:
        return None
    point = best[2]
    known = {n: point[x.node] for x, n in zip(stand_ins, nodes)}
    shape = onp.shape(s.node.value)
    is_element = onp.zeros(shape, bool)
    is_element.flat[element] = True
    results = []
    for side in (0, 1):
        if s.comparison is not None:  # This element of the comparison True, and then False
            comparison = s.comparison
            [now] = _unsolved.evaluate([Unsolved(comparison)], dict(known))
            place = onp.broadcast_to(onp.arange(onp.size(now)).reshape(onp.shape(now)), shape).ravel()[element]
            forced = onp.array(now, dtype=bool).copy()
            forced.flat[place] = side == 0
            replaced = {comparison: forced.reshape(onp.shape(now))}
        else:  # This element of the step as on one side, such as `a` or `b` for `np.maximum(a, b)`
            this, own = _unsolved.evaluate([_array(s.sides[side], shape), Unsolved(s.node)], dict(given))
            replaced = {s.node: np.where(is_element, this, own)}
        [result] = _unsolved.evaluate([Unsolved(output)], {**given, **replaced})
        results.append(np.ravel(result * 1.0))
    local_rows, local_columns, at = engine.jacobian_at(np.concatenate(results), stand_ins)
    side_values, entries = at(point)
    slopes = sparse.csr_array((entries, (local_rows, local_columns)), shape=(len(side_values), sum(sizes))).toarray()
    return _compare(side_values, slopes, tolerance)


def _compare(side_values: onp.ndarray, slopes: onp.ndarray, tolerance: float) -> str:
    """Compare the two halves of values and slopes, see `_join_of()`."""
    n = len(side_values) // 2
    gaps = onp.abs(side_values[:n] - side_values[n:])
    slope_gaps = onp.sqrt(onp.sum((slopes[:n] - slopes[n:]) ** 2, axis=1))
    lengths = onp.sqrt(onp.sum(slopes**2, axis=1))
    lengths = onp.fmax(lengths[:n], lengths[n:])
    if not onp.all(onp.isfinite(side_values)):
        return "jump"
    if not onp.all(onp.isfinite(lengths)):
        return "kink"
    sizes = onp.fmax(onp.fmax(onp.abs(side_values[:n]), onp.abs(side_values[n:])), lengths)
    if onp.any(gaps > tolerance * sizes):
        return "jump"
    if onp.any(slope_gaps > tolerance * lengths):
        return "kink"
    return "smooth"


def judge(switches: list[Switch], evaluator: _Evaluator, values: dict) -> dict[Switch, tuple[float, int]]:
    """Return how far the point is from each switch, and from which element (by `_distances()`; NaN if it cannot say)."""
    numbers, jacobian = evaluator(values)
    judged = {}
    for s in switches:
        distances = _distances(s, numbers, jacobian)
        finite = onp.flatnonzero(onp.isfinite(distances))
        element = int(finite[onp.argmin(distances[finite])]) if len(finite) else 0
        judged[s] = (float(distances[element]) if len(finite) else onp.nan, element)
    return judged


def _join_once(
    s: Switch, values: dict, variables: list, tolerance: float, engine, cache: dict, element: int | None = None
) -> str | None:
    """
    `_join_of()` once for each formula (`Switch.signature()`, as `cache` keeps it): at the element nearest to its switch
    at these values, unless `element` is given. Only this step's rows are evaluated.
    """
    key = s.signature()
    if cache.get(key) is None:  # (Not yet, or not for another step of the same formula: then this one may say)
        if s.output is not None:  # In a function: by its inputs alone, at the element nearest to its switch
            [switch] = _unsolved.evaluate([s.switch], values, keep=True)
            sizes = onp.abs(onp.ravel(onp.asarray(_dispatch.get_value(switch), dtype=float)))
            if element is None:
                element = int(onp.argmin(onp.where(onp.isfinite(sizes), sizes, onp.inf)))
            cache[key] = _join_in_unit(s, element, values, tolerance, engine)
            return cache[key]
        own = Switch(**{f.name: getattr(s, f.name) for f in s.__dataclass_fields__.values()})
        evaluator = make_evaluator([own], variables, engine) if own.is_tested else None
        if evaluator is not None and element is None:
            distance, element = judge([own], evaluator, values)[own]
            evaluator = evaluator if onp.isfinite(distance) else None
        cache[key] = None if evaluator is None else _join_of(own, int(element or 0), values, evaluator, tolerance, engine)
    return cache[key]


def _join_formula(steps: list[Switch], values: dict, variables: list, tolerance: float, engine) -> str | None:
    """
    `_join_of()` for one formula (the steps of one `Switch.signature()`), at the first of its steps that it can test, each
    at its element nearest to its switch at these values.
    """
    if steps[0].output is not None:  # In a function: by its inputs alone
        for s in steps:
            [switch] = _unsolved.evaluate([s.switch], values, keep=True)
            sizes = onp.abs(onp.ravel(onp.asarray(_dispatch.get_value(switch), dtype=float)))
            element = int(onp.argmin(onp.where(onp.isfinite(sizes), sizes, onp.inf)))
            join = _join_in_unit(s, element, values, tolerance, engine)
            if join is not None:
                return join
        return None
    for step in steps:  # Each with a function of its own rows (one of many rows takes far longer to build and to run)
        s = Switch(**{f.name: getattr(step, f.name) for f in step.__dataclass_fields__.values()})
        evaluator = make_evaluator([s], variables, engine)
        if evaluator is None:
            continue
        distance, element = judge([s], evaluator, values)[s]
        if onp.isfinite(distance):
            join = _join_of(s, element, values, evaluator, tolerance, engine)
            if join is not None:
                return join
    return None


def _key_of(values: dict) -> bytes:
    """What tells two points apart, by all their values."""
    digest = hashlib.blake2b()
    for value in values.values():
        digest.update(onp.ascontiguousarray(_dispatch.get_value(value), dtype=float).tobytes())
    return digest.digest()


@dataclass(eq=False)
class _Found:
    """What `report_switches()` keeps until the problem changes."""

    switches: list[Switch]
    evaluator: _Evaluator | None = None
    joins: dict = field(default_factory=dict)  # By formula, at the initial guess whose `_key_of()` is `joins_at`
    joins_at: bytes = b""


def _verdict(s: Switch, join: str | None) -> str | None:
    """What to report of a step: "a kink", "a jump", "not tested ...", or None if it is smooth."""
    if s.kind == "where" or s.is_tested:
        if join == "smooth":
            return None
        if join is None:
            return "not tested: it could not reach its switch, or its condition joins several comparisons"
        return f"a {join}"
    return f"a {s.kind}"


def report_switches(
    cache: dict, outputs: list, describe: Callable[[int], str], variables: list, engine, initial: dict,
    at: dict | None, tolerance: float, test: bool = True,
) -> tuple[list[str], list[str], list[dict] | None, list[str]]:  # fmt: skip
    """
    Return, for `check()`, the steps that kink or jump (each named by its function and the output that it is in, by
    `describe()`, with "a kink", "a jump" or why it is not tested), the library's known kinks, and, at the point `at` if
    given, up to 5 steps that kink or jump, the nearest first. `cache` keeps the switches, and what it found at the initial
    guess, until the problem changes.

    Without `test`, it tests nothing, and the first list is empty: the last one then gives the steps that can switch, by
    function and output, with their numbers, the most first.
    """
    found = cache.get("check switches")
    if not isinstance(found, _Found):
        found = cache["check switches"] = _Found(find_switches(outputs))
    switches = found.switches
    known: dict = {}  # Once for each function, with the first output that it is in
    for s in switches:
        if s.is_known:
            known.setdefault(s.name(), f"{s.name()}, first in {describe(s.owner)}")
    if not test:  # (Also with `at`: the distances need the same functions)
        groups: dict = {}
        for s in switches:
            if not s.is_known:
                where = f"{s.name()} in {describe(s.owner)}"  # (Several outputs can have one line)
                groups[where] = groups.get(where, 0) + 1
        ranked = sorted(groups.items(), key=lambda item: -item[1])
        untested = [f"{where}: {_count(n, 'step')}" for where, n in ranked]
        return [], list(known.values()), None, untested
    if found.joins_at != (key := _key_of(initial)):  # A new initial guess
        formulas: dict = {}
        for s in switches:
            if not s.is_known and s.is_tested:
                formulas.setdefault(s.signature(), []).append(s)
        numbers = dict(initial)  # The values of the steps at the initial guess, as far as needed
        found.joins = {k: _join_formula(steps, numbers, variables, tolerance, engine) for k, steps in formulas.items()}
        found.joins_at = key
    kinks = []
    for s in switches:
        if s.is_known:
            continue
        verdict = _verdict(s, found.joins.get(s.signature()) if s.is_tested else None)
        if verdict is not None:
            kinks.append(f"{s.name()} in {describe(s.owner)}, {verdict}")
    if at is None or not switches:
        return kinks, list(known.values()), None if at is None else [], []
    if found.evaluator is None:
        found.evaluator = make_evaluator(switches, variables, engine)
    assert found.evaluator is not None
    judged = judge(switches, found.evaluator, at)
    nearest: list[dict] = []
    there: dict = {}  # How each formula joins near this point
    numbers = dict(at)
    for distance, _, s in sorted((d, i, s) for i, (s, (d, _)) in enumerate(judged.items()) if onp.isfinite(d)):
        name = f"{s.name()} in {describe(s.owner)}"
        if len(nearest) == 5 or name in [e["name"] for e in nearest]:
            continue
        join = _join_once(s, numbers, variables, tolerance, engine, there, judged[s][1]) if s.is_tested else None
        verdict = _verdict(s, join)
        if verdict is None:
            continue
        kind = verdict[2:] if verdict.startswith("a ") else "not tested"
        nearest.append({"name": name, "distance": distance, "kind": kind, "is_on": distance <= tolerance})
    return kinks, list(known.values()), nearest, []


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


##### Constraints that repeat others, or that others imply


def _affine(node: Node) -> tuple[Any, Any, Any]:
    """Write a step as `factor * base + offset`, with numbers for factor and offset, as far as it goes: (key, f, o)."""
    factor, offset = 1.0, 0.0
    while True:
        fn, args = node.fn, node.args
        numbers = [not (type(a) is Node) and isinstance(a, (int, float, onp.ndarray, onp.generic)) for a in args]
        if fn is onp.negative:  # g = f * (-inner) + o
            factor, node = -factor, args[0]
            continue
        if fn in (onp.multiply, onp.divide, onp.add, onp.subtract) and len(args) == 2 and sum(numbers) == 1:
            k = onp.asarray(args[numbers.index(True)], dtype=float)
            inner = args[numbers.index(False)]
            if fn is onp.multiply:
                factor = factor * k  # g = f * (k * inner) + o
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
        shape = onp.shape(c.g.node.value)
        try:  # Of the constraint's shape, such as (2, 1) of two loadings, flattened as its limits are
            factor, offset = (onp.ravel(onp.broadcast_to(x, shape)) for x in (factor, offset))
        except ValueError:  # Of more elements than the constraint
            continue
        if onp.any(factor == 0):
            continue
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
