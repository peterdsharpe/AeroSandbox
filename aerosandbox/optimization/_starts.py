"""
Starts that carry across changed problems: the labels of checkpoints by name and coordinates, and how a saved start
fits the variables of another problem (see `Opti.named()` and `Opti.set_initial()`).
"""

import ast
import collections
import dataclasses
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

_LOCATION = re.compile(r" \([^()]*:\d+\)(?=(?: #\d+)?$)")  # " (design.py:12)", before a " #2"
_COORDINATES = re.compile(r"\[([^\[\]/]*)\]/")  # "[speed_ratio=1.7, case='turn']/", of a scope
_COUNT = re.compile(r" #\d+$")  # Of a label made again, as by a helper or a loop: "... #2"
_CELL = re.compile(r"\d+\.py")  # A cell of a notebook, in the folder of its kernel (`_KERNEL`)
_KERNEL = re.compile(r"ipykernel_\d+")
_INPUT = re.compile(r"<ipython-input-\d+-[0-9a-f]+>")  # A cell of an older IPython


@dataclasses.dataclass
class _PendingStart:
    """
    A whole start given to an `Opti` before the variables that it has values for are made (see `Opti.set_initial()`):
    each such variable takes its guess from it when it is made, and the next solve gives the duals.
    """

    where: str  # What it is, for messages: a path, "the solution" or "this dictionary"
    saved: dict[str, np.ndarray]  # As in a checkpoint, by label
    primals: bool
    duals: bool
    n_constraints: int  # How many constraints had their duals from it when it was given
    fitted: int  # How many variables took their guess from it
    counts: collections.Counter = dataclasses.field(default_factory=collections.Counter)  # Labels made so far
    loose_counts: collections.Counter = dataclasses.field(default_factory=collections.Counter)  # Of `loose_label()`
    names: dict[str, None] = dataclasses.field(init=False)  # The labels of its variables, in order
    variables: dict[str, np.ndarray] = dataclasses.field(init=False)  # Their values, by label
    axes: dict[str, dict[str, list]] = dataclasses.field(init=False)  # Their named axes, by label
    loose: dict[str, list[str]] = dataclasses.field(init=False)  # Their labels by `loose_label()`
    by_name: dict[str, list[tuple[dict[str, Any], str]]] = dataclasses.field(init=False)  # For `remap()`

    def __post_init__(self) -> None:
        self.names = dict.fromkeys(str(name) for name in self.saved["variables"])
        self.variables = {name: self.saved[name] for name in self.names}
        self.axes = json.loads(str(self.saved["axes"])) if "axes" in self.saved else {}
        self.loose = loose_index(self.names)
        self.by_name = name_index(self.names)


def is_cell(filename: str | Path) -> bool:
    """Is this the file of a cell of a notebook (IPython's), which is another one each time that the cell runs?"""
    path = Path(filename)
    return _INPUT.fullmatch(path.name) is not None or (
        _KERNEL.fullmatch(path.parent.name) is not None and _CELL.fullmatch(path.name) is not None
    )


def _code_and_file(label: str) -> tuple[str, str] | None:
    """The label of something without a name without its location, and the file of that; None for a label of a name."""
    found = _LOCATION.search(label)
    return None if found is None else (label[: found.start()], found.group(0)[2:-1].rsplit(":", 1)[0])


def loose_label(label: str, cell: bool = False) -> str | None:
    """
    The label of something without a name, without its line and count: "weight (design.py)"; of a cell of a notebook
    (`cell`, see `is_cell()`), by its code alone: "weight (a cell)". None for a label of a name.
    """
    parts = _code_and_file(label)
    return None if parts is None else f"{parts[0]} ({'a cell' if cell else parts[1]})"


def loose_index(labels: Iterable[str]) -> dict[str, list[str]]:
    """The labels by `loose_label()`, in order, those that may be of a cell also by their code alone."""
    index: dict[str, list[str]] = {}
    for label in labels:
        if (parts := _code_and_file(label)) is None:
            continue
        index.setdefault(f"{parts[0]} ({parts[1]})", []).append(label)
        if _CELL.fullmatch(parts[1]) or _INPUT.fullmatch(parts[1]):
            index.setdefault(f"{parts[0]} (a cell)", []).append(label)
    return index


def format_scope(name: str, coordinates: dict[str, Any]) -> str:
    """The beginning of the labels within a scope, such as "envelope[speed_ratio=1.7, case='turn']/"."""
    texts = [name] + [value for value in coordinates.values() if isinstance(value, str)]
    if not isinstance(name, str) or not name or any(c in text for text in texts for c in "/[]"):
        raise ValueError(f"The name and the texts of a scope have no '/', '[' or ']', and it has a name: {texts}.")
    parts = []
    for key, value in coordinates.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, float, np.integer, np.floating)):
            raise TypeError(f"A coordinate of a scope is a number or a text, not {type(value).__name__} ({key}).")
        # Exactly, so that the label gives the number back
        text = repr(value) if isinstance(value, str) else str(int(value)) if isinstance(value, (int, np.integer)) else repr(float(value))
        parts.append(f"{key}={text}")
    return f"{name}[{', '.join(parts)}]/" if parts else f"{name}/"


def has_location(label: str) -> bool:
    """Does the label say where it was declared, as for something without a `name`?"""
    return _LOCATION.search(label) is not None


def parse_label(label: str) -> tuple[str, dict[str, Any]]:
    """The name in a label, without the coordinates of its scopes, and these coordinates."""
    coordinates: dict[str, Any] = {}

    def take(match: re.Match) -> str:
        try:
            call = ast.parse(f"f({match.group(1)})", mode="eval").body
            keywords = call.keywords if isinstance(call, ast.Call) else []
            found = {k.arg: ast.literal_eval(k.value) for k in keywords if k.arg is not None}
        except (SyntaxError, ValueError):
            return match.group(0)
        if not isinstance(call, ast.Call) or call.args or not found or len(found) < len(keywords):
            return match.group(0)  # Not a scope's, such as "x[i]/"
        coordinates.update(found)
        return "/"

    return _COORDINATES.sub(take, label), coordinates


def _along_axes(
    values: np.ndarray, old: dict[str, list] | None, new: dict[str, list] | None, shape: tuple
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """
    The values of a variable on the coordinates of its named axes here, linear between those saved and held at the ends,
    and texts by label; with where they are known (not of a text that is new), and what changed. None if it can't.
    """
    if values.ndim != len(shape):
        return None
    known, notes = np.isfinite(values), []
    old_axes, new_axes = list((old or {}).items()), list((new or {}).items())
    for i, n in enumerate(shape):
        o = old_axes[i] if i < len(old_axes) else None
        w = new_axes[i] if i < len(new_axes) else None
        if o is None or w is None or o[0] != w[0] or o[1] == w[1]:
            if values.shape[i] != n:
                return None
            continue
        (axis, before), (_, after) = o, w
        if all(isinstance(c, (int, float)) for c in before + after):
            order = np.argsort(before, kind="stable")
            points = np.asarray(before, dtype=float)[order]

            def interpolate(v: np.ndarray) -> np.ndarray:
                return np.interp(after, points, v)

            values = np.apply_along_axis(interpolate, i, np.take(values, order, axis=i))
            # Known where both neighbours are (exactly: an average of ones is one)
            known = np.apply_along_axis(interpolate, i, np.take(known, order, axis=i).astype(float)) == 1
            notes.append(f"along {axis} ({len(before)} -> {len(after)} points)")
        else:
            index = [before.index(c) if c in before else -1 for c in after]
            values = np.take(values, np.clip(index, 0, None), axis=i)
            known = np.take(known, np.clip(index, 0, None), axis=i)
            np.moveaxis(known, i, 0)[np.asarray(index) < 0] = False
            notes.append(f"along {axis} by label")
    return values, known, notes


def unique_names(labels: list[str]) -> set[str]:
    """The labels whose name, with its coordinates, is given once: not made again ("... #2") by a helper or a loop."""
    def name_of(label: str) -> tuple:
        name, coordinates = parse_label(_COUNT.sub("", label))
        return name, tuple(coordinates.items())

    counts = collections.Counter(map(name_of, labels))
    return {label for label in labels if counts[name_of(label)] == 1}


def name_index(labels: Iterable[str]) -> dict[str, list[tuple[dict[str, Any], str]]]:
    """The labels whose name is given once, by that name without coordinates: (their coordinates, the label)."""
    by_name: dict[str, list[tuple[dict[str, Any], str]]] = {}
    for label in unique_names(list(labels)):
        name, coordinates = parse_label(label)
        by_name.setdefault(name, []).append((coordinates, label))
    return by_name


def remap(
    own: list[tuple[str, tuple, dict[str, list] | None, bool, bool]],
    saved: dict[str, np.ndarray],
    saved_axes: dict[str, dict[str, list]],
    by_name: dict[str, list[tuple[dict[str, Any], str]]] | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray, str | None, str] | None], set[str]]:
    """
    Fit a saved start to the variables here, each (label, shape, axes, is it log-transformed, has it a name or a
    scope): only those with a name, by that name and the text coordinates of its scopes, then linearly along one number
    of its scopes, and along its named axes (in the logarithm, for a log-transformed variable), held at the ends. A
    name given more than once, here or there, fits nothing: that would be by a count.

    Returns, for each variable, None (no start for it), or its values (in your units), where they are known, how they
    were interpolated (None if copied) and from which label; and the saved labels that are used. `by_name` is
    `name_index(saved)`, if made before.
    """
    by_name = name_index(saved) if by_name is None else by_name
    results: list[tuple[np.ndarray, np.ndarray, str | None, str] | None] = []
    used: set[str] = set()
    unique = unique_names([entry[0] for entry in own])
    for label, shape, axes, is_log, is_named in own:
        if not is_named or label not in unique:
            results.append(None)
            continue
        name, here = parse_label(label)

        def same(there: dict[str, Any], but: str | None = None) -> bool:
            return there.keys() == here.keys() and all(there[k] == here[k] for k in here if k != but)

        candidates = by_name.get(name, [])
        sources, along = [c for t, c in candidates if same(t)], None
        if not sources:  # Along a number of the scopes, the first one with any start
            for along, x in here.items():
                group = [c for t, c in candidates if same(t, along) and not isinstance(t[along], str)]
                if group and not isinstance(x, str):
                    sources = group
                    break
        coordinates = [parse_label(c)[1][along] if along else 0 for c in sources]
        if not sources or len(set(coordinates)) != len(coordinates):  # None, or not one at each coordinate
            results.append(None)
            continue
        order = np.argsort(coordinates, kind="stable")
        points = np.asarray(coordinates, dtype=float)[order]
        with np.errstate(divide="ignore", invalid="ignore"):  # A value of 0 or less is no start for a logarithm
            fits = [_along_axes(np.log(saved[c]) if is_log else saved[c], saved_axes.get(c), axes, shape) for c in sources]
        fitted = [fit for k in order if (fit := fits[k]) is not None]
        if len(fitted) < len(fits):
            results.append(None)
            continue
        target = here[along] if along is not None else 0.0
        j = int(np.searchsorted(points, target))
        if j in (0, len(points)):  # Held at the ends
            values, known, notes = fitted[min(j, len(points) - 1)]
        else:
            (low, known_low, notes), (high, known_high, _) = fitted[j - 1], fitted[j]
            weight = (target - points[j - 1]) / (points[j] - points[j - 1])
            with np.errstate(invalid="ignore"):  # Of values that are not known
                values, known = (1 - weight) * low + weight * high, known_low & known_high
        if along:
            notes = [*notes, f"along {along}"]
        results.append((np.exp(values) if is_log else values, known, ", ".join(notes) or None, sources[0]))
        used.update(sources)
    return results, used
