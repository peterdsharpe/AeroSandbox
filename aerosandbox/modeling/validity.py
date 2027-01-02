"""
Where models hold: a model declares the domain that its source gives, once, and `OptiSol.validity_report()` lists the
models that a solution uses outside of theirs.

This fits nothing and changes no result: the solver sees nothing of it.
"""

import contextlib
import contextvars
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator

import numpy as _onp

from aerosandbox.common import _between_user_and_aerosandbox, _is_own_module
from aerosandbox.numpy._unsolved import Node, Operation, Unsolved
from aerosandbox.optimization.opti import _CHECK, OptiSol, _format_table, _Report, _warn_if_held


@dataclass(eq=False)
class _Domain:
    """The range of one input of a model, as its source gives it."""

    model: str
    name: str
    x: Any  # The input: a number or an unsolved array; None if it is the unknown that the record is kept by
    lower: float
    upper: float
    source: str
    location: tuple[str, int]  # The line that called the model, or that of the constraint it feeds: (filename, lineno)
    via: str | None = None  # That constraint, if the model was called inside AeroSandbox


@dataclass(eq=False)
class _Confidence:
    """NeuralFoil's confidence in its analysis of some airfoils, at their operating points."""

    confidence: Any
    airfoils: Any  # The name of the airfoil, or an array of names, one for each element
    operating_point: dict[str, Any]
    location: tuple[str, int]
    via: str | None = None
    asked_for: str | None = None  # What an analysis asks NeuralFoil for, besides its states: see `_asking_for()`


# A declaration is kept on the node of the unknown that it is of (`Node._domains`, unset on all others, so that it costs
# nothing there): (model, input, number or None, lower, upper, source, the caller's code, its line). A number given with
# unknowns is kept on the node of the first. Where the model's result is at hand (`_declare()`), it is kept on the node of
# that instead, with the input's node or number in place of None: the problem then uses it only if it uses the result.
# `validity_report()` finds them by its walk through the problem's graph, and NeuralFoil's steps there too, with no
# declaration at all.

_ROOT = Path(__file__).parent.parent  # AeroSandbox's own folder
_INF = float("inf")


def _called_by_user() -> bool:
    """Return whether the caller of the function that asks was called from outside of AeroSandbox's own modules."""
    return not _is_own_module(sys._getframe(2).f_globals.get("__name__", ""))


def declare_domain(
    model: str,
    inputs: dict[str, tuple[Any, float, float]],
    source: str,
) -> None:
    """
    Declare the domain that a model was made for: the range of each of its inputs, as its source gives it.

    Call it in the model, with the model's inputs. With numbers, this does nothing. With the variables or parameters of an
    `Opti`, the problem keeps the declaration, with the line that called the model, and after a solve,
    `OptiSol.validity_report()` says how far outside of these ranges the solution uses the model. This changes no result,
    and adds nothing to what the solver sees. The problem keeps the declaration with the inputs, so the report lists the
    model wherever the problem uses these inputs, also where it does not use the model's result.

    Parameters
    ----------
    model : str
        The name of the model, as the report shows it, such as "mass_wing_spar".
    inputs : dict[str, tuple[Any, float, float]]
        For each input of the model, by its name: (its value, the lower end of its range, the upper end). Both ends are
        finite numbers.
    source : str
        Where the ranges come from: a citation, or the data that the model was fitted to.

    Examples
    --------
    >>> def skin_friction(Re):
    ...     declare_domain("skin_friction", {"Re": (Re, 1e3, 5e5)}, source="Blasius, for laminar flat plates")
    ...     return 1.328 / Re ** 0.5
    >>> opti = asb.Opti()
    >>> Re = opti.variable(init_guess=1e5, log_transform=True)
    >>> opti.minimize(skin_friction(Re))
    >>> opti.subject_to(Re <= 1e6)
    >>> sol = opti.solve(verbose=False)
    >>> round(sol.validity_report()["domains"][0]["distance"], 2)  # 1e6 is about one width of the range above 5e5
    1.0
    """
    _declare(model, inputs, source, sys._getframe(2))  # (This function, the model, its caller)


def _declare(
    model: str,
    inputs: dict[str, tuple[Any, float, float]],
    source: str,
    caller: Any,
    output: Any = None,
) -> None:
    """
    `declare_domain()`, with the frame that called the model, and the model's result if it is at hand: then the record
    is kept on the result's node, so that `validity_report()` lists the model only where the problem uses its result.
    """
    for x, _, _ in inputs.values():
        if type(x) is Unsolved:
            break
    else:
        return  # Numbers: nothing to do
    if output is not None and type(output) is not Unsolved:
        return  # A result that does not depend on the unknowns: no problem can use the model through it
    filename, line = caller.f_code.co_filename, caller.f_lineno  # (Strings and numbers: a node still pickles)
    first = x.node if output is None else output.node  # Where the records are kept
    for name, (x, lower, upper) in inputs.items():  # (One pass: this is all that a declaration costs)
        if not -_INF < lower < upper < _INF:
            raise ValueError(
                f"The range of {name!r} of {model!r} is from {lower} to {upper}, but it must be from a finite number to a "
                "larger one."
            )
        if output is not None:  # (The input's node, not the array: a node compares by identity, below)
            node, record = first, (model, name, x.node if type(x) is Unsolved else x, lower, upper, source, filename, line)
        elif type(x) is Unsolved:
            node, record = x.node, (model, name, None, lower, upper, source, filename, line)
        else:
            node, record = first, (model, name, x, lower, upper, source, filename, line)
        records = getattr(node, "_domains", None)  # (Without raising, which takes longer)
        if records is None:
            node._domains = (record,)  # (Of numbers and strings, and the input's node with `_declare(output=)`)
        elif records[-1] != record:  # (The same call again, as of a loop, adds nothing)
            node._domains = (*records, record)


# The first entry of the record of a call of NeuralFoil (see `_declare_neuralfoil()`)
_NEURALFOIL = "NeuralFoil"

# What `Airfoil.get_aero_from_neuralfoil()` was given, for the call of its normalized airfoil: (airfoil, alpha, Re, mach)
_given: contextvars.ContextVar[tuple | None] = contextvars.ContextVar("_given", default=None)
# What an analysis asks NeuralFoil for, where it is not the states of the design as flown: see `_asking_for()`
_asked_for: contextvars.ContextVar[str | None] = contextvars.ContextVar("_asked_for", default=None)


@contextlib.contextmanager
def _asking_for(what: str) -> Generator[None, None, None]:
    """
    Within it, the calls of NeuralFoil are an analysis's own, not of the states of the design as flown, such as the
    lift slope that `AeroBuildup` takes from angles of +-5 deg: `validity_report()` lists their confidence apart, with
    `what`, what follows "for", such as "the lift slope of AeroBuildup's sections (a secant over +-5 deg) and their zero lift".
    """
    token = _asked_for.set(what)
    try:
        yield
    finally:
        _asked_for.reset(token)


def _declare_neuralfoil(aero: dict[str, Any], airfoil: Any, alpha_deg: Any, Re: Any, mach: Any) -> None:
    """
    For `OptiSol.validity_report()`: on the node of NeuralFoil's block step that gave `aero` (its results), keep the
    airfoil (or stack of airfoils) and the operating point as you gave them, and your line that called it. Without the
    block, on the node of each result, together with the confidence, since a problem may use the others alone. This is for
    calls made in an `Opti`, where one takes hundreds of µs anyway: names are found only in the report.
    """
    results = {key: x.node for key, x in aero.items() if type(x) is Unsolved}
    if "CL" not in results:
        return
    given = _given.get()
    if given is not None:
        airfoil, alpha_deg, Re, mach = given
    frame = sys._getframe(1)
    while frame.f_back is not None and _between_user_and_aerosandbox(frame.f_globals.get("__name__", "")):
        frame = frame.f_back
    record = (_NEURALFOIL, airfoil, alpha_deg, Re, mach, frame.f_code.co_filename, frame.f_lineno, _asked_for.get())
    if (inputs := results["CL"].inputs) and _is_neuralfoil(inputs[0]):
        results = {"analysis_confidence": inputs[0]}
    for key, node in results.items():
        # (None on the node that gives the confidence: a reference to itself would stay until the garbage collector runs)
        confidence = None if key == "analysis_confidence" else aero["analysis_confidence"]
        node._domains = (*getattr(node, "_domains", ()), (*record, confidence))


def _names_of(airfoil: Any) -> Any:
    """The name of an airfoil, or of each airfoil of a stack (`_AirfoilStack`), one for each of its elements."""
    airfoils, indices = getattr(airfoil, "_airfoils", None), getattr(airfoil, "_indices", None)
    if airfoils is None or indices is None:
        return airfoil.name
    return [airfoils[i].name for i in _onp.ravel(indices)]


# What evaluating at a point raises for an array that has no value there, such as of a variable declared after the solve
_ERRORS = (RuntimeError, NotImplementedError, ValueError, TypeError)


def _where(location: tuple[str, int]) -> str:
    return f"{Path(location[0]).name}:{location[1]}" if location[0] else ""


def _place(row: dict) -> str:
    """Where a row comes from: the line that called the model, or the constraint (or objective) that its input feeds."""
    return row["location"] if row["via"] is None else " ".join(filter(None, ["via", row["via"], row["location"]]))


def _percent(x: float) -> str:
    return f"{100 * x:.3g}%"


def _is_own_file(filename: str) -> bool:
    """Whether a file is one of AeroSandbox's own modules, and none of its tests."""
    try:
        parts = Path(filename).relative_to(_ROOT).parts
    except ValueError:
        return False
    return not any(p.startswith("test_") for p in parts)


def _is_neuralfoil(node: Node) -> bool:
    """Whether this is a step of NeuralFoil's block (`aerosandbox.geometry.airfoil._neuralfoil_block`)."""
    return type(node.fn) is Operation and node.fn.__name__ == "neuralfoil"


def _of_problem(sol: OptiSol) -> list[tuple[Node, "_Domain | _Confidence"]]:
    """
    The declarations of models whose results the constraints or the objective of `sol`'s problem use, and NeuralFoil's
    steps there, found by one walk from these, which also gives each the first of them that it feeds. A model called from
    your code is located by your line; one called inside AeroSandbox, and NeuralFoil, by the constraint or objective it
    feeds.
    """
    opti = sol.opti
    roots = [c.g for c in opti._constraints] + [opti._objective]
    feeds: dict[Node, int] = {}  # The first root that uses each node
    for k, root in enumerate(roots):
        stack = [root.node] if type(root) is Unsolved else []
        while stack:
            node = stack.pop()
            if node not in feeds:
                feeds[node] = k
                stack.extend(node.inputs)

    def via(node: Node) -> tuple[tuple[str, int], str]:
        k = feeds[node]
        if k == len(opti._constraints):
            return ("", 0), "the objective"
        description, location = opti._describe_constraint(opti._constraints[k])
        file, _, number = location.rpartition(":")
        return (file, int(number) if number.isdigit() else 0), f"`{description}`"

    found: list[tuple[Node, _Domain | _Confidence]] = []
    for node in feeds:
        for record in getattr(node, "_domains", ()):
            if record[0] == _NEURALFOIL:  # (See `_declare_neuralfoil()`)
                continue
            model, name, x, lower, upper, source, filename, line = record
            if type(x) is Node:  # (See `_declare()`)
                x = Unsolved(x)
            if _is_own_file(filename):
                location, through = via(node)
            else:
                location, through = (filename, line), None
            found.append((node, _Domain(model, name, x, float(lower), float(upper), source, location, through)))
        given = [r for r in getattr(node, "_domains", ()) if r[0] == _NEURALFOIL]
        if given or _is_neuralfoil(node):
            # The block's first output, or what a result of NeuralFoil's own formulas keeps (None: it is the confidence)
            confidence = Unsolved(node)[:, 0] if _is_neuralfoil(node) else given[-1][-1]
            if confidence is None:
                confidence = Unsolved(node)
            if given:  # The airfoil, the operating point as given, and the user's line
                _, airfoil, alpha, Re, mach, filename, line, asked_for, _ = given[-1]
                point = {"alpha_deg": alpha, "Re": Re, "mach": mach}
                found.append((node, _Confidence(confidence, _names_of(airfoil), point, (filename, line), None, asked_for)))
            else:  # Its inputs: 18 Kulfan parameters, then the angle and the Reynolds number of the normalized airfoil
                inputs = [Unsolved(i) if type(i) is Node else i for i in node.args[0]]
                location, through = via(node)
                point = {"alpha_deg": inputs[18], "Re": inputs[19]}
                found.append((node, _Confidence(confidence, None, point, location, through)))
    return found


def _validity_report(sol: OptiSol) -> _Report:
    """See `OptiSol.validity_report()`."""
    found = _of_problem(sol)
    point = OptiSol(sol.opti, _values=sol._values)  # Numbers, without derivatives by tensors

    def values_of(arrays: list) -> list:
        try:
            return point.value(arrays)
        except _ERRORS:  # One by one, to leave out those that have no value here, such as of newer variables
            values = []
            for x in arrays:
                try:
                    values.append(point.value(x))
                except _ERRORS:
                    values.append(None)
            return values

    domains = [(k, r) for k, r in found if isinstance(r, _Domain)]
    confidences = [r for _, r in found if isinstance(r, _Confidence)]

    ### The ranges: how far outside each input is, in units of the width of its range, at its worst element
    rows: dict[tuple, dict[str, Any]] = {}
    arrays = [Unsolved(k) if r.x is None else r.x for k, r in domains]
    for (_, r), value in zip(domains, values_of(arrays)):
        if value is None:
            continue
        value = _onp.asarray(value, dtype=float)
        with _onp.errstate(invalid="ignore"):
            distance = _onp.fmax(r.lower - value, value - r.upper) / (
                r.upper - r.lower
            )
        flat = _onp.ravel(distance)
        if flat.size == 0:
            continue
        is_nan = _onp.isnan(flat)
        i = int(_onp.argmax(is_nan)) if _onp.any(is_nan) else int(_onp.argmax(flat))
        row = {
            "model": r.model,
            "input": r.name,
            "value": float(_onp.ravel(value)[i]),
            "element": (
                [int(j) for j in _onp.unravel_index(i, value.shape)]
                if value.ndim > 1
                else (i if value.ndim == 1 else None)
            ),
            "lower": r.lower,
            "upper": r.upper,
            "distance": float(flat[i]),
            "source": r.source,
            "location": _where(r.location),
            "via": r.via,
        }
        # One row for each input of a model and line of code, such as of a loop: the worst
        key = (r.model, r.name, row["location"], row["via"])
        if key not in rows or not _ranks_below(row, rows[key]):
            rows[key] = row
    ranked = sorted(rows.values(), key=_badness, reverse=True)

    ### NeuralFoil's confidence, at the lowest element of each call
    lows: dict[tuple, dict[str, Any]] = {}
    arrays = [[r.confidence, *r.operating_point.values()] for r in confidences]
    for r, values in zip(confidences, values_of(arrays)):
        if values is None:
            continue
        confidence, *point_values = (_onp.asarray(v, dtype=float) for v in values)
        shape = _onp.broadcast_shapes(
            confidence.shape, *(v.shape for v in point_values)
        )
        flat = _onp.ravel(_onp.broadcast_to(confidence, shape))
        if flat.size == 0:
            continue
        i = int(_onp.nanargmin(flat)) if not _onp.all(_onp.isnan(flat)) else 0
        names = None if r.airfoils is None else _onp.broadcast_to(_onp.asarray(r.airfoils, dtype=object), shape)
        row = {
            "confidence": float(flat[i]),
            "airfoil": None if names is None else str(_onp.ravel(names)[i]),
            **{
                name: float(_onp.ravel(_onp.broadcast_to(v, shape))[i])
                for name, v in zip(r.operating_point, point_values)
            },
            "location": _where(r.location),
            "via": r.via,
            "asked_for": r.asked_for,
        }
        key = (row["location"], row["via"], row["asked_for"])
        if key not in lows or not row["confidence"] >= lows[key]["confidence"]:
            lows[key] = row
    lowest = sorted(  # Those of the states as flown first
        lows.values(),
        key=lambda row: (row["asked_for"] is not None, -_onp.inf if _onp.isnan(row["confidence"]) else row["confidence"]),
    )
    flown = [row for row in lowest if row["asked_for"] is None]
    least = min((row["confidence"] for row in flown), default=_onp.inf)
    # What analyses ask besides, where it is less sure than of all states flown: their results rest on it, too
    besides = [row for row in lowest if row["asked_for"] is not None and not row["confidence"] >= least]

    ### What the checks of models (`np._dispatch.check_at_solution()`) find wrong here, also where the solve failed
    checks = [item for item in sol.opti._held.items() if item[1][2] is _CHECK]
    if checks and sol._held_unused is not None:  # A check reads its arrays, which may be built on such a choice
        _warn_if_held(sol._held_unused, [list(item[1][1]) for item in checks])
    wrong = list(dict.fromkeys(sol.opti._changed_held(checks, point)[1].values())) if checks else []

    ### The text
    max_rows = 20
    lines = ["Results that their models know to be wrong here:", *(f"  {message}" for message in wrong), ""] if wrong else []

    def describe(row: dict) -> tuple[str, ...]:
        distance = row["distance"]
        if _onp.isnan(distance):
            how = "not a number"
        elif distance > 0:
            how = _percent(distance) + (" above" if row["value"] > row["upper"] else " below")
        else:
            nearer = "upper" if row["upper"] - row["value"] < row["value"] - row["lower"] else "lower"
            how = f"{_percent(-distance)} from the {nearer} end"
        return (
            f"  {row['model']}",
            f"{row['input']} = {row['value']:.4g}",
            how,
            f"range {row['lower']:.4g} to {row['upper']:.4g}",
            _place(row),
        )

    outside = [row for row in ranked if not row["distance"] <= 0]
    inside = [row for row in ranked if row["distance"] <= 0]
    for title, group in (
        ("Models used outside of their ranges, the worst first:", outside),
        ("Models used inside of their ranges, those nearest to an end first:", inside),
    ):
        if group:
            table = [describe(row) for row in group[:max_rows]]
            lines += [title, *_format_table(table, "<<<<<"), *_more(group, max_rows), ""]
    if ranked:
        lines += ["Distances are in percent of the width of the range.", ""]

    def at(row: dict) -> str:
        return (f"alpha {row['alpha_deg']:.3g} deg, Re {row['Re']:.3g}"
                + (f", Mach {row['mach']:.3g}" if "mach" in row else ""))  # fmt: skip

    if flown:
        lines.append("NeuralFoil's analysis confidence, the lowest first:")
        table = [(f"  {row['confidence']:.3f}", row["airfoil"] or "a NeuralFoil analysis", at(row), _place(row))
                 for row in flown[:max_rows]]  # fmt: skip
        lines += [*_format_table(table, "<<<<"), *_more(flown, max_rows), ""]
    if besides:
        lines.append("NeuralFoil's confidence where analyses also ask it for more than the states flown, lower there:")
        lines += [f"  {row['confidence']:.3f} for {row['asked_for']}: {row['airfoil'] or 'an airfoil'}, {at(row)}"
                  + (f"  {_place(row)}" if _place(row) else "") for row in besides[:max_rows]]  # fmt: skip
        lines += [*_more(besides, max_rows), ""]
    if ranked:
        sources = {row["model"]: row["source"] for row in [*outside, *inside][: 2 * max_rows]}
        lines += ["Sources of the ranges:", *(f"  {model}: {source}" for model, source in sources.items())]
    if not lines:
        lines = ["No model of this problem declared its domain."]
    return _Report("\n".join(lines).rstrip(), wrong=wrong, domains=ranked, neuralfoil=lowest)


def _badness(row: dict) -> float:
    """For ranking: NaN is the worst."""
    return _onp.inf if _onp.isnan(row["distance"]) else row["distance"]


def _ranks_below(row: dict, other: dict) -> bool:
    return _badness(row) < _badness(other)


def _more(rows: list, max_rows: int) -> list[str]:
    return [f"  ... and {len(rows) - max_rows} more"] if len(rows) > max_rows else []
