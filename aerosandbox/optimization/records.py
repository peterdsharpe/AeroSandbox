"""A table of the records of runs that `OptiSol.save()` wrote."""

import glob
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from aerosandbox._files import _npz, _path
from typing import TYPE_CHECKING, Any

import numpy as onp

if TYPE_CHECKING:
    import pandas as pd


def load_records(paths: str | Path | Iterable[str | Path]) -> "pd.DataFrame":
    """
    Read records that `sol.save()` wrote into one table, with a row for each record, in the order of the paths (and of
    their names, for a pattern).

    The columns have two levels, the group and the name, such as `table["outputs", "span"]`, and `table["stats"]` is the
    table of one group:

    * "run": "path" (of the file), "time", "aerosandbox", "aerosandbox_commit", "commit", "uncommitted_changes";
    * "inputs": the `inputs` of `sol.save()`, with those of a dictionary in it named as in `"settings.climb_rate"`;
    * "stats": "status", "return_status", "success", "iterations", "best_iteration", "wall_time", "cpu_time", "objective",
      "violation", "violated_constraint";
    * "outputs": the `outputs` of `sol.save()`, by their names;
    * "variables": the variables, by their labels, such as `"span (design.py:12)"`, as in checkpoints;
    * "objective": the value of each term of the objective, by its name, if `minimize()` was given them;
    * "binding" and "sensitivity_per_step": for each constraint, by its name, else its code and location, as variables are
      (`"x <= 2 (design.py:12)"`), whether it binds, and what easing it by a step improves the objective by (see
      `sol.sensitivity_report()`). So which limits changed from binding to not between two runs is
      `table["binding"].loc[:, table["binding"].nunique() > 1]`. A record has more of each limit, such as its `why`
      and its bounds, under `"limits"` in its JSON (see `OptiSol.save()`);
    * "reports", of a record saved with `reports=True`: "requirements", "sensitivity" and "validity", each a report
      that prints as the call did (with its data, as a dictionary), and "explain", a dictionary of these by the
      variable's label.

    A value that is an array is one cell; where a record has no value, as of an output that another record has, the
    cell is missing (NaN or None, as pandas has it: `isna()` finds it). A row is a start, by its variables:
    `opti.set_initial(table.loc[i])`, or with the duals too, from its file:
    `opti.set_initial(table.loc[i, ("run", "path")], initialize_duals=True)`. A record of a failed run, as of a sweep's
    `sweep[i]` kept by `on_failure="last"` or `"best"`, holds the point where that solve ended, so that it is a start too,
    where `sweep(x)` gives NaN: `table[table["stats", "success"].eq(True)]` leaves these out.

    Experimental: its names, arguments and results may change in any 5.x release.

    Parameters
    ----------
    paths : str | Path | Iterable[str | Path]
        The files, as paths or patterns of `glob` (such as `"runs/**/*.npz"`), or a list of these. A pattern that
        matches no file is an error, as is a file that is not a record.

    Returns
    -------
    pandas.DataFrame
        The table.

    Examples
    --------
    >>> import tempfile
    >>> folder = tempfile.mkdtemp()  # Or a folder of your own, such as "runs"
    >>> for weight in [10, 20, 40]:
    ...     opti = asb.Opti()
    ...     span = opti.variable(init_guess=10, lower=1)
    ...     opti.minimize(span + weight**2 / span)
    ...     sol = opti.solve(verbose=False)
    ...     sol.save(f"{folder}/weight_{weight}.npz", inputs={"weight": weight}, outputs={"span": span})
    >>> table = asb.load_records(f"{folder}/*.npz")
    >>> table[table["stats", "success"].eq(True)].sort_values(("stats", "objective"))  # The best runs first
    """
    import pandas as pd

    if isinstance(paths, (str, Path)):
        paths = [paths]
    files = []
    for pattern in paths:
        pattern = _path(pattern)  # "~" is the home folder, as in `sol.save()`
        found = [pattern] if pattern.is_file() else sorted(glob.glob(str(pattern), recursive=True))
        if not found and pattern.suffix != ".npz":  # A name as given to `sol.save()`, which adds ".npz"
            found = sorted(glob.glob(str(_npz(pattern)), recursive=True))
        if not found:
            raise FileNotFoundError(f"No file is or matches `{pattern}`.")
        files.extend(Path(file) for file in found)

    rows = []
    for file in files:
        with onp.load(file) as saved:
            if "record" not in saved.files:
                raise ValueError(f"{file} is not a record of `sol.save()`: it has no array `record`.")
            record = json.loads(str(saved["record"]))
            limits = record.get("limits", [])
            rows.append(
                {
                    ("run", "path"): str(file),
                    **{("run", key): value for key, value in record["run"].items()},
                    **{("inputs", key): value for key, value in _flatten(record["inputs"])},
                    **{("stats", key): value for key, value in record["stats"].items()},
                    **{("outputs", name): _cell(saved[f"{name} [output]"]) for name in record["outputs"]},
                    **{("variables", str(label)): _cell(saved[str(label)]) for label in saved["variables"]},
                    **{("objective", name): value for name, value in record.get("terms", {}).items()},
                    **{("binding", limit["name"]): limit["binding"] for limit in limits},
                    **{("sensitivity_per_step", limit["name"]): limit.get("sensitivity_per_step") for limit in limits},
                    **{("reports", kind): report for kind, report in _reports(record.get("reports", {})).items()},
                }
            )
    groups = ["run", "inputs", "stats", "outputs", "variables", "objective", "binding", "sensitivity_per_step", "reports"]
    columns = sorted(dict.fromkeys(column for row in rows for column in row), key=lambda column: groups.index(column[0]))
    table = pd.DataFrame({column: _column([row.get(column) for row in rows]) for column in columns})
    if columns:
        table.columns.names = ["group", "name"]
    return table


def _reports(saved: dict[str, Any]) -> dict[str, Any]:
    """The reports of a record, as `sol.save(reports=True)` stored them, as objects that print as they did."""
    from aerosandbox.optimization._requirements import RequirementsReport
    from aerosandbox.optimization.opti import _Explanation, _Report

    def report(data: dict[str, Any], kind: type = _Report) -> Any:
        data = dict(data)
        if "error" in data:
            return _Report(f"Not saved: {data['error']}", **data)
        if kind is RequirementsReport:
            return RequirementsReport(data["rows"], data["tolerance"], data["objective"])
        return kind(data.pop("text"), **data)

    reports: dict[str, Any] = {}
    for kind in ("requirements", "sensitivity", "validity"):
        if kind in saved:
            reports[kind] = report(saved[kind], RequirementsReport if kind == "requirements" else _Report)
    if "explain" in saved:
        reports["explain"] = {name: report(data, _Explanation) for name, data in saved["explain"].items()}
    return reports


def _flatten(inputs: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """The items of a dictionary, and those of the dictionaries in it, as `("settings.climb_rate", 1.5)`."""
    for key, value in inputs.items():
        if isinstance(value, dict) and value:
            yield from _flatten(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


def _column(values: list) -> "pd.Series":
    """A column: of objects if a value is an array, a list, a dictionary or a report, which is then one cell."""
    import pandas as pd

    if all(value is None or isinstance(value, (str, int, float, onp.generic)) for value in values):
        return pd.Series(values)
    cells = onp.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        cells[i] = value
    return pd.Series(cells)


def _cell(value: onp.ndarray) -> float | onp.ndarray:
    """A number, or an array."""
    return float(value) if value.ndim == 0 else value
