"""
The report of `OptiSol.requirements()`: each requirement of `Opti.require()`, met or missed, and the binding constraints.
"""

from typing import Any, Iterator

import numpy as _onp

from aerosandbox.numpy._unsolved import is_unsolved

_COLUMNS = (
    "name",
    "kind",
    "met",
    "known",
    "margin",
    "worst_point",
    "worst_index",
    "multiplier",
    "reason",
    "location",
    "sensitivity_per_step",
    "step",
    "source",
    "why",
)


def point_inputs(points: Any, name: str) -> dict[str, Any]:
    """
    Return the arrays in some points by name: the attributes of an object, such as "velocity" and
    "atmosphere.altitude" of an `OperatingPoint`, or the keys of a dictionary. An array itself is `name`.
    """
    found: dict[str, Any] = {}
    seen: set[int] = set()

    def walk(x: Any, path: str) -> None:
        if id(x) in seen:
            return
        seen.add(id(x))
        if is_unsolved(x) or isinstance(x, (_onp.ndarray, list, tuple)):
            if not is_unsolved(x):
                try:
                    x = _onp.asarray(x, dtype=float)
                except (TypeError, ValueError):
                    return
            found[path or name] = x
        elif isinstance(x, dict):
            for key, value in x.items():
                walk(value, f"{path}.{key}" if path else str(key))
        elif hasattr(x, "__dict__") and not callable(x):
            for key, value in vars(x).items():
                if not key.startswith("_"):
                    walk(value, f"{path}.{key}" if path else key)

    walk(points, "")
    return found


def _is_batch(x: Any) -> bool:
    return isinstance(x, (_onp.ndarray, list, tuple)) and _onp.ndim(x) > 0


def points_count(points: Any) -> int | None:
    """
    Return how many points there are along the first axis: the length of an array or an `OperatingPoint`, or of the
    first array of a dictionary. None if this is one point.
    """
    if isinstance(points, dict):
        return next((len(v) for v in points.values() if _is_batch(v)), None)
    if isinstance(points, _onp.ndarray):
        return len(points) if points.ndim else None
    try:
        return len(points)
    except TypeError:
        return None


def point_at(points: Any, i: int, n: int) -> Any:
    """
    Return the point `i` of `n`, as a batch of one, so that a function written for batches takes it: `points[i:i+1]`;
    for a dictionary, its arrays of that length so, and the rest as it is.
    """
    if isinstance(points, dict):
        return {k: v[i : i + 1] if _is_batch(v) and len(v) == n else v for k, v in points.items()}
    return points[i : i + 1]


def inputs_of_each(points: Any, name: str) -> list[dict[str, _onp.ndarray]]:
    """The inputs of each point (see `point_inputs()`), as flat arrays of numbers; one dictionary for one point."""
    n = points_count(points)
    each = [points] if n is None else [point_at(points, i, n) for i in range(n)]
    return [{k: _onp.ravel(_onp.asarray(v, dtype=float)) for k, v in point_inputs(p, name).items()} for p in each]


def is_among_points(inputs: dict[str, _onp.ndarray], others: list[dict[str, _onp.ndarray]]) -> bool:
    """Whether a point, by its inputs (see `inputs_of_each()`), is one of `others`."""
    return any(
        inputs.keys() == other.keys() and all(_onp.array_equal(inputs[k], other[k]) for k in inputs) for other in others
    )


def join_points(first: Any, second: Any) -> Any:
    """
    Return the points of `first` and then those of `second`, of the same kind, as one batch along the first axis, so that
    a function runs once at both: arrays, dictionaries of arrays, or objects with `_inputs()`, as an `OperatingPoint`.
    An input that is one value for all points of both stays one. None where they don't join, as of other kinds, or
    with an input that is not a vector of its points.
    """
    n, m = points_count(first), points_count(second)
    if n is None or m is None or type(first) is not type(second):
        return None

    def join(x: Any, y: Any) -> Any:
        if not (_is_batch(x) or _is_batch(y)):
            try:
                if x is y or bool(_onp.all(x == y)):
                    return x
            except (TypeError, ValueError):
                pass
        try:
            x, y = _onp.asarray(x, dtype=float), _onp.asarray(y, dtype=float)
        except (TypeError, ValueError):
            raise _DoNotJoin from None
        x, y = (v if v.ndim else _onp.full(k, float(v)) for v, k in ((x, n), (y, m)))
        if x.shape[1:] != y.shape[1:] or len(x) != n or len(y) != m:
            raise _DoNotJoin
        return _onp.concatenate([x, y])

    try:
        if isinstance(first, dict):
            if first.keys() != second.keys():
                return None
            return {k: join(first[k], second[k]) for k in first}
        if isinstance(first, _onp.ndarray):
            return join(first, second)
        if hasattr(first, "_inputs") and hasattr(first, "_map_inputs"):
            if [name for _, name in first._inputs()] != [name for _, name in second._inputs()]:
                return None
            joined = first._map_inputs(lambda x: x, scalars=True)  # A copy, with its own atmosphere
            for (a, name), (b, _), (new, _) in zip(first._inputs(), second._inputs(), joined._inputs()):
                setattr(new, name, join(getattr(a, name), getattr(b, name)))
            return joined
    except _DoNotJoin:
        return None
    return None


class _DoNotJoin(Exception):
    """An input of two batches of points that `join_points()` can't join."""


def _text(x: Any) -> str:
    """A number, or the largest of an array of them and its index, in a few characters."""
    if x is None:
        return "-"
    x = _onp.asarray(x, dtype=float)
    if x.ndim == 0:
        return f"{float(x) + 0.0:.4g}"  # (+ 0.0: no "-0")
    i = int(_onp.nanargmax(_onp.abs(x))) if _onp.any(_onp.isfinite(x)) else 0
    index = [int(j) for j in _onp.unravel_index(i, x.shape)]
    return f"{float(x.flat[i]) + 0.0:.4g} at {index}"


class RequirementsReport:
    """
    The report of `OptiSol.requirements()`: a row for each requirement of `Opti.require()`, then one for each binding
    inequality and each bound of a variable that is hit, with the columns:

    * "name": the requirement's name, or the constraint's `name`, or its code; for a bound, the variable and
      "(lower bound)" or "(upper bound)".
    * "kind": "requirement", "constraint" or "bound".
    * "met": whether it holds at every point, to the solver's feasibility tolerance (see `OptiSol.requirements()`); False
      also where that is not known.
    * "known": False where the check can't tell whether it is met (printed "NOT KNOWN"; "reason" says why and what to
      do), else True.
    * "margin": how far the worst point is inside the limit, in the units of the quantity (of the constraint as
      written): negative if it is missed, by that much; NaN where the quantity is missing. For `equal_to`, minus the
      largest distance.
    * "worst_point": for a requirement, the inputs of the worst point checked that differ from point to point, such
      as `{"velocity": 11.9}`; otherwise None.
    * "worst_index": the index of the worst point among those checked (of the worst element, for a constraint), or
      None if there is only one.
    * "reason": why the quantity is missing at some points (NaN there, and missed), such as a `TrimError` where
      there is no trim: the first point's error; a note if the numbers could not be cross-checked with the
      solve's values at `at`, at a point whose equations don't hold; and, where the solve's values are built on
      choices that the model held from the initial guess and that differ at this point, which, and what to do (it
      begins "checked with the choices made here", or "not known" where the check can't tell them from something
      else that changed: then "known" is False). Also "not known" where the function fails with the numbers at a
      point of `at`, where the solve holds it: then "known" is False, unless it is missed at a point where the
      function gives a value. Otherwise None.
    * "multiplier": what tightening the limit by one of its units costs the objective, at the solution, for each
      point where it is enforced (an array for several): the dual variable, without `scale` and `auto_scale`. Zero
      where it isn't binding. For a requirement, d(objective) / d(lower) and -d(objective) / d(upper), which are
      positive where they bind (also with both bounds); for `equal_to`, it is
      -d(objective) / d(equal_to). None for a requirement without variables.
    * "location": where it was declared.
    * "sensitivity_per_step": what the objective improves by, in its units, if the limit is eased by "step", summed over
      the points where it is enforced (NaN where there is no step): see `OptiSol.sensitivity_report()`.
    * "step": the constraint's `scale`, else 1% of its limit, in the units of the quantity (an array where it differs).
    * "source" and "why": those of `require()` or `subject_to()`, or None.

    "sensitivity_per_step", "step", "source" and "why" are experimental, as `require()` is.

    Its rows are dictionaries (`report.rows`, or `for row in report`), `report["margin"]` is a column, `print(report)`
    is a table, and `report.to_pandas()` is a pandas DataFrame (pandas is needed only for that).
    """

    def __init__(self, rows: list[dict[str, Any]], tolerance: float, objective: float = _onp.nan):
        self.rows = rows
        self.tolerance = tolerance
        self.objective = objective  # Its size, for sensitivities in percent of it

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows)

    def __getitem__(self, column: str) -> list:
        return [row[column] for row in self.rows]

    @property
    def missed(self) -> list[str]:
        """
        The names of the requirements and constraints that are not met: those missed, and those that the check can't
        tell ("known" False), so that `if not report.missed:` passes only where all are known to be met.
        """
        return [row["name"] for row in self.rows if not row["met"]]

    def to_pandas(self):
        """Return the table as a pandas DataFrame, one row per requirement or constraint."""
        import pandas as pd

        return pd.DataFrame(self.rows, columns=list(_COLUMNS))

    def __repr__(self) -> str:
        from aerosandbox.optimization.opti import _format_table

        requirements = [row for row in self.rows if row["kind"] == "requirement"]
        binding = [row for row in self.rows if row["kind"] != "requirement"]
        unknown = sum(not row["known"] for row in requirements)
        missed = sum(not row["met"] for row in requirements) - unknown
        if not requirements:
            lines = ["No requirements."]
        elif missed or unknown:
            lines = [f"Requirements: {missed} of {len(requirements)} missed" + (f", {unknown} not known" if unknown else "")]
        else:
            lines = [f"Requirements: all {len(requirements)} met"]

        def worst(row: dict) -> str:
            if not row["worst_point"]:
                return "" if row["worst_index"] is None else f"at {row['worst_index']}"
            return "at " + ", ".join(f"{k}={v:.4g}" for k, v in row["worst_point"].items())

        def sensitivity(row: dict) -> str:
            value = row.get("sensitivity_per_step", _onp.nan)
            if _onp.isnan(value):
                return "-"
            return f"{value:.3g}" + (f" ({100 * value / self.objective:.2g}%)" if self.objective > 0 else "")

        has_source = any(row.get("source") for row in self.rows)  # Else no column of them
        source = ["source"] * has_source
        if requirements:
            rows = [("", "", "margin", "worst point", "multiplier", "sensitivity", *source, "")]
            for row in requirements:
                status = "NOT KNOWN" if not row["known"] else "met" if row["met"] else "MISSED"
                rows.append(
                    (f"  {row['name']}", status, _text(row["margin"]), worst(row), _text(row["multiplier"]), sensitivity(row),
                     *[row.get("source") or ""] * has_source, row["location"])
                )  # fmt: skip
            lines += _format_table(rows, "<<><>>" + "<" * has_source + "<")
            lines += [f"  {row['name']}: {row['reason']}" for row in requirements if row["reason"]]
        if binding:
            rows = [("Binding constraints and bounds hit:", "margin", "multiplier", "sensitivity", *source, "")]
            for row in binding:
                name = row["name"] if row["met"] else f"{row['name']} (MISSED)"
                rows.append((f"  {name}", _text(row["margin"]), _text(row["multiplier"]), sensitivity(row),
                             *[row.get("source") or ""] * has_source, row["location"]))  # fmt: skip
            lines += ["", *_format_table(rows, "<>>>" + "<" * has_source + "<")]
        reasons = [row for row in self.rows if row.get("why")]
        if reasons:
            lines += ["", "Why they are there:", *[f"  {row['name']}: {row['why']}" for row in reasons]]
        lines += [
            "",
            '"margin": how far the worst point is inside the limit, in its units; below 0: missed.',
            '"multiplier": what tightening the limit by one of its units costs the objective.',
            '"sensitivity": what the objective improves by, in its units and in %, if you ease the limit by a step:',
            "its `scale`, else 1% of the limit.",
        ]
        return "\n".join(lines)
