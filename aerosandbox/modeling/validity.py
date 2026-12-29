"""
Where models hold: a model declares the domain that its source gives, once, and `OptiSol.validity_report()` lists the
models that a solution uses outside of theirs.

This fits nothing and changes no result: the solver sees nothing of it.
"""

import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as _onp

from aerosandbox.common import _is_own_module
from aerosandbox.numpy._unsolved import Unsolved, _key
from aerosandbox.optimization.opti import (
    Opti,
    OptiSol,
    _format_table,
    _Report,
    get_opti,
)


@dataclass(eq=False)
class _Domain:
    """The range of one input of a model, as its source gives it."""

    model: str
    name: str
    x: Any  # The input, as the model got it
    lower: float
    upper: float
    source: str
    location: tuple[str, int]  # The user's line that called the model: (filename, lineno)


@dataclass(eq=False)
class _Confidence:
    """NeuralFoil's confidence in its analysis of some airfoils, at their operating points."""

    confidence: Any
    airfoils: Any  # The name of the airfoil, or an array of names, one for each element
    operating_point: dict[str, Any]
    location: tuple[str, int]


# The declarations of each problem, by what they are of: a model built again replaces its own
_records: "weakref.WeakKeyDictionary[Opti, dict[tuple, _Domain | _Confidence]]" = (
    weakref.WeakKeyDictionary()
)


def _user_line() -> tuple[str, int]:
    """
    Return the line that called the model which declares something: the first line outside of AeroSandbox's own modules
    from the model's caller on. (A frame and its line number are all it takes, so this costs next to nothing.)
    """
    frame = sys._getframe(2)  # The model
    if frame.f_back is not None:
        frame = frame.f_back
    while frame.f_back is not None and _is_own_module(
        frame.f_globals.get("__name__", "")
    ):
        frame = frame.f_back
    return frame.f_code.co_filename, frame.f_lineno


def declare_domain(
    model: str,
    inputs: dict[str, tuple[Any, float, float]],
    source: str,
) -> None:
    """
    Declare the domain that a model was made for: the range of each of its inputs, as its source gives it.

    Call it in the model, with the model's inputs. With numbers, this does nothing. With the variables or parameters of an
    `Opti`, the problem keeps the declaration, with the line of your code that called the model, and after a solve,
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
    for name, (_, lower, upper) in inputs.items():
        if not -_onp.inf < lower < upper < _onp.inf:
            raise ValueError(
                f"The range of {name!r} of {model!r} is from {lower} to {upper}, but it must be from a finite number to a "
                "larger one."
            )
    values = [x for x, _, _ in inputs.values()]
    if not any(type(x) is Unsolved for x in values):
        return
    opti = get_opti(values)
    if opti is None:
        return
    location = _user_line()
    records = _records.setdefault(opti, {})
    for name, (x, lower, upper) in inputs.items():
        records[(model, name, _key(x), location)] = _Domain(
            model, name, x, float(lower), float(upper), source, location
        )


def _declare_confidence(
    confidence: Any, airfoils: Any, operating_point: dict[str, Any]
) -> None:
    """
    For `OptiSol.validity_report()`: keep NeuralFoil's `analysis_confidence` of some airfoils in the problem of its
    `Opti`, if any, with their names (one, or an array with one for each element) and the operating point.
    """
    if type(confidence) is not Unsolved:
        return
    opti = get_opti(confidence)
    if opti is None:
        return
    location = _user_line()
    _records.setdefault(opti, {})[("NeuralFoil", _key(confidence), location)] = (
        _Confidence(confidence, airfoils, operating_point, location)
    )


# What evaluating at a point raises for an array that has no value there, such as of a variable declared after the solve
_ERRORS = (RuntimeError, NotImplementedError, ValueError, TypeError)


def _where(location: tuple[str, int]) -> str:
    return f"{Path(location[0]).name}:{location[1]}"


def _percent(x: float) -> str:
    return f"{100 * x:.3g}%"


def validity_report(sol: OptiSol) -> _Report:
    """See `OptiSol.validity_report()`."""
    records = list(_records.get(sol.opti, {}).values())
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

    domains = [r for r in records if isinstance(r, _Domain)]
    confidences = [r for r in records if isinstance(r, _Confidence)]

    ### The ranges: how far outside each input is, in units of the width of its range, at its worst element
    rows: dict[tuple, dict[str, Any]] = {}
    for r, value in zip(domains, values_of([r.x for r in domains])):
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
        }
        # One row for each input of a model and line of code, such as of a loop: the worst
        key = (r.model, r.name, row["location"])
        if key not in rows or not _ranks_below(row, rows[key]):
            rows[key] = row
    ranked = sorted(rows.values(), key=_badness, reverse=True)

    ### NeuralFoil's confidence, at the lowest element of each call
    lows: dict[str, dict[str, Any]] = {}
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
        }
        key = row["location"]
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
            row["location"],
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
                    row["location"],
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
