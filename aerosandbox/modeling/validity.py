"""
Where models hold: a model declares the domain that its source gives, once, and `OptiSol.validity_report()` lists the
models that a solution uses outside of theirs.

This fits nothing and changes no result: the solver sees nothing of it.
"""

import contextvars
import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as _onp

from aerosandbox.common import _is_own_module
from aerosandbox.numpy._unsolved import Node, Unsolved
from aerosandbox.optimization.opti import OptiSol, _format_table, _Report


@dataclass(eq=False)
class _Domain:
    """The range of one input of a model, as its source gives it."""

    model: str
    name: str
    x: Any  # The input, if it is a number; None if it is the unknown that the record is kept by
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


# The declarations, as little as each needs: a weak reference to the node of the unknown that it is of, so that it goes
# with it, the numbers that the model was given, and where the model was called (its caller's module, file and line,
# from one frame at a fixed depth). All else, such as which `Opti` it belongs to, `validity_report()` finds, by one
# walk through the problem's graph. Dead ones are dropped whenever the list has doubled.
# Ranges: (reference, model, input, number or None, lower, upper, source, module, file, line)
_domains: list[tuple] = []
# NeuralFoil: (references to its CL, CD and CM, confidence, airfoil, name of `Airfoil`, operating point, module, file, line)
_confidences: list[tuple] = []
_sizes_to_prune_at = [1, 1]

# The name of the airfoil that `Airfoil.get_aero_from_neuralfoil()` analyzes now, whose normalized form has none
_airfoil_name: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_airfoil_name", default=None
)


def _prune(records: list, i: int, is_alive: Callable[[tuple], bool]) -> None:
    """Drop the declarations whose arrays are gone, once the list has doubled since the last time: O(1) per declaration."""
    if len(records) >= _sizes_to_prune_at[i]:
        records[:] = filter(is_alive, records)
        _sizes_to_prune_at[i] = 2 * len(records) + 1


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
    and adds nothing to what the solver sees.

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
    for x, _, _ in inputs.values():
        if type(x) is Unsolved:
            break
    else:
        return  # Numbers: nothing to do
    for name, (_, lower, upper) in inputs.items():
        if not -_onp.inf < lower < upper < _onp.inf:
            raise ValueError(
                f"The range of {name!r} of {model!r} is from {lower} to {upper}, but it must be from a finite number to a "
                "larger one."
            )
    caller = sys._getframe(2)  # (This function, the model, its caller)
    where = caller.f_globals.get("__name__"), caller.f_code.co_filename, caller.f_lineno
    first = weakref.ref(x.node)  # The first unknown, which also keeps the numbers
    for name, (x, lower, upper) in inputs.items():
        if type(x) is Unsolved:
            _domains.append((weakref.ref(x.node), model, name, None, lower, upper, source, *where))
        else:
            _domains.append((first, model, name, x, lower, upper, source, *where))
    _prune(_domains, 0, _domain_is_alive)


def _declare_confidence(
    confidence: Any, results: list, airfoil: Any, operating_point: dict[str, Any]
) -> None:
    """
    For `OptiSol.validity_report()`: keep NeuralFoil's `analysis_confidence` of an airfoil (a `KulfanAirfoil`, or a
    stack with a name for each element), and the operating point.

    It is kept by NeuralFoil's other `results` (CL, CD, CM), which the problem uses, but which the confidence does not
    depend on. (By the confidence itself, it would go if you keep only the forces.)
    """
    if type(confidence) is not Unsolved:
        return
    caller = sys._getframe(4)  # (This, `KulfanAirfoil.get_aero_from_neuralfoil()`, its two decorators, its caller)
    references = tuple(weakref.ref(x.node) for x in results if type(x) is Unsolved)
    _confidences.append(
        (references, confidence, airfoil, _airfoil_name.get(), operating_point,
         caller.f_globals.get("__name__"), caller.f_code.co_filename, caller.f_lineno)  # fmt: skip
    )
    _prune(_confidences, 1, _confidence_is_alive)


def _domain_is_alive(record: tuple) -> bool:
    return record[0]() is not None


def _confidence_is_alive(record: tuple) -> bool:
    return any(reference() is not None for reference in record[0])


# What evaluating at a point raises for an array that has no value there, such as of a variable declared after the solve
_ERRORS = (RuntimeError, NotImplementedError, ValueError, TypeError)


def _where(location: tuple[str, int]) -> str:
    return f"{Path(location[0]).name}:{location[1]}" if location[0] else ""


def _place(row: dict) -> str:
    """Where a row comes from: the line that called the model, or the constraint (or objective) that its input feeds."""
    return row["location"] if row["via"] is None else " ".join(filter(None, ["via", row["via"], row["location"]]))


def _percent(x: float) -> str:
    return f"{100 * x:.3g}%"


def _of_problem(sol: OptiSol) -> list[tuple[Node, _Domain | _Confidence]]:
    """
    The declarations of models whose results the constraints or the objective of `sol`'s problem use, found by one walk
    from these, which also gives each the first of them that it feeds. A model called from your code is located by your
    line; one called inside AeroSandbox (as NeuralFoil by `AeroBuildup`), by the constraint or objective it feeds.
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

    def locate(node: Node, module: str | None, filename: str, line: int) -> tuple[tuple[str, int], str | None]:
        if not _is_own_module(module or ""):
            return (filename, line), None
        k = feeds[node]
        if k == len(opti._constraints):
            return ("", 0), "the objective"
        description, location = opti._describe_constraint(opti._constraints[k])
        file, _, number = location.rpartition(":")
        return (file, int(number) if number.isdigit() else 0), f"`{description}`"

    found: list[tuple[Node, _Domain | _Confidence]] = []
    for reference, model, name, x, lower, upper, source, *where in list(_domains):
        node = reference()
        if node is not None and node in feeds:
            location, via = locate(node, *where)
            found.append((node, _Domain(model, name, x, float(lower), float(upper), source, location, via)))
    for references, confidence, airfoil, airfoil_name, operating_point, *where in list(_confidences):
        node = next((n for n in (ref() for ref in references) if n is not None and n in feeds), None)
        if node is not None:
            names = getattr(airfoil, "_names", None)
            names = (airfoil_name or airfoil.name) if names is None else names
            location, via = locate(node, *where)
            found.append((node, _Confidence(confidence, names, operating_point, location, via)))
    return found


def validity_report(sol: OptiSol) -> _Report:
    """See `OptiSol.validity_report()`."""
    found = _of_problem(sol)
    point = OptiSol(sol.opti, sol.values)  # Numbers, without derivatives by tensors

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
        names = _onp.asarray(r.airfoils, dtype=object)
        row = {
            "confidence": float(flat[i]),
            "airfoil": str(_onp.ravel(_onp.broadcast_to(names, shape))[i])
            if names.ndim
            else str(r.airfoils),
            **{
                name: float(_onp.ravel(_onp.broadcast_to(v, shape))[i])
                for name, v in zip(r.operating_point, point_values)
            },
            "location": _where(r.location),
            "via": r.via,
        }
        key = (row["location"], row["via"])
        if key not in lows or not row["confidence"] >= lows[key]["confidence"]:
            lows[key] = row
    lowest = sorted(
        lows.values(),
        key=lambda row: -_onp.inf if _onp.isnan(row["confidence"]) else row["confidence"],
    )

    ### The text
    max_rows = 20
    lines = []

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
    if lowest:
        lines.append("NeuralFoil's analysis confidence, the lowest first:")
        table = []
        for row in lowest[:max_rows]:
            table.append(
                (
                    f"  {row['confidence']:.3f}",
                    row["airfoil"],
                    f"alpha {row['alpha_deg']:.3g} deg, Re {row['Re']:.3g}, Mach {row['mach']:.3g}",
                    _place(row),
                )
            )
        lines += [*_format_table(table, "<<<<"), *_more(lowest, max_rows), ""]
    if ranked:
        sources = {row["model"]: row["source"] for row in [*outside, *inside][: 2 * max_rows]}
        lines += ["Sources of the ranges:", *(f"  {model}: {source}" for model, source in sources.items())]
    if not lines:
        lines = ["No model of this problem declared its domain."]
    return _Report("\n".join(lines).rstrip(), domains=ranked, neuralfoil=lowest)


def _badness(row: dict) -> float:
    """For ranking: NaN is the worst."""
    return _onp.inf if _onp.isnan(row["distance"]) else row["distance"]


def _ranks_below(row: dict, other: dict) -> bool:
    return _badness(row) < _badness(other)


def _more(rows: list, max_rows: int) -> list[str]:
    return [f"  ... and {len(rows) - max_rows} more"] if len(rows) > max_rows else []
