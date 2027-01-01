"""
What `Opti` needs from an engine, which solves its problems.

`Opti` itself only knows arrays (see `aerosandbox.numpy._unsolved`). It says which ones are the variables and parameters, and
brings each constraint into one form. An engine gets a finished `Problem`. `_casadi_engine.py` has the only one so far.
"""

from dataclasses import dataclass, field
from typing import Callable, Generic, Sequence, TypeVar
import types

import numpy as np

from aerosandbox.numpy import _unsolved
from aerosandbox.numpy._unsolved import Node, Unsolved


def load_casadi_engine() -> types.ModuleType:
    """Return `_casadi_engine`, which loads CasADi, so only when something needs it."""
    from aerosandbox.optimization import _casadi_engine

    return _casadi_engine


_unsolved.load_engine = load_casadi_engine  # How the numerics reach the engine

Values = dict[Node, np.ndarray]
"""A point: the value of each variable, parameter, and dual variable, by the node of its array, and in its shape."""


@dataclass(eq=False)
class Constraint:
    """`lower <= g <= upper`, for each element. All three have the same shape."""

    g: Unsolved
    # Numbers, or a formula of the parameters. Infinite where there is no limit
    lower: Unsolved | np.ndarray
    upper: Unsolved | np.ndarray  # The same array as `lower` for an equality
    dual: Unsolved  # An input. In a solution: d(optimal `f`) / d(limit), times -1. So it is positive at an upper limit


_C = TypeVar("_C", bound=Constraint)


@dataclass(eq=False)
class Problem(Generic[_C]):
    """Minimize the number `f`, so that all constraints hold. (`Opti`'s constraints are of a subclass of `Constraint`.)"""

    # Inputs that `f` and the constraints depend on, already scaled to be of order 1
    variables: list[Unsolved]
    # All other inputs that they depend on. Arrays of PyTorch and JAX are among them (those with `x.node.library`). For the
    # engine, they are numbers: those in the `Values`, or else the present ones, from `_unsolved.value_of_tensor()`.
    parameters: list[Unsolved]
    f: Unsolved | float
    constraints: list[_C] = field(default_factory=list)


def _positive(sizes: np.ndarray) -> np.ndarray:
    return np.where((sizes > 0) & np.isfinite(sizes), sizes, 1.0)


def plan_scaling(
    rows: np.ndarray,
    columns: np.ndarray,
    slopes: np.ndarray,
    limits: np.ndarray,
    is_free: np.ndarray,
    variable_of: np.ndarray,
    bounds: np.ndarray | None = None,
    values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    The rule of `Opti.solve(auto_scale=True)`: return the unit of each element of the variables, and the size of each
    constraint (row), from the derivatives of the rows by the elements at the start (`rows`, `columns`, `slopes`: the
    entries of the Jacobian), the largest finite |limit| of each row (0 if none), and of each element whether it is free
    (its variable has no `scale`, a guess of 0 and no log transform, so nothing says its size), its variable, and the
    largest finite |bound| of each element that is a bound of the solver's own (0 if none), and of each row |g| at the start
    if it is an equality (0 otherwise).

    * A free element's unit is the largest |limit| / |slope| of the rows of it alone, and its bound; else the smallest row
      size / |slope| of the other rows (by slopes and limits alone): the change that moves some row by its size. A free
      variable takes the largest unit of its elements. Every other element keeps its unit of 1.
    * A row's size is the largest of its steepest slope, per unit of the elements, its |limit|, and for an equality its
      |g| at the start: an equality must change from that value to its limit, so its numbers are at least that large,
      however flat it is at the start (as `x**2 == 4` at x = 1e-12 is). A row with no slope at the start says nothing
      about the size of its changes, so it stays as it is: its size is 1.
    """
    slopes = np.abs(slopes)
    floor = limits if values is None else np.maximum(limits, values)

    def get_sizes(units: np.ndarray, floor: np.ndarray) -> np.ndarray:
        steepest = np.zeros(len(limits))
        np.maximum.at(steepest, rows, slopes * units[columns])
        return np.where(steepest > 0, _positive(np.maximum(steepest, floor)), 1.0)

    units = np.ones(len(is_free))
    sizes = get_sizes(units, limits)  # (Units come from these: from the slopes and limits alone)
    if np.any(is_free):
        is_used = (slopes > 0) & np.isfinite(slopes) & is_free[columns]
        is_alone = (np.bincount(rows[slopes > 0], minlength=len(limits)) == 1)[rows]
        from_bounds = np.zeros(len(is_free)) if bounds is None else np.array(bounds, float)
        k = is_used & is_alone
        np.maximum.at(from_bounds, columns[k], limits[rows[k]] / slopes[k])
        from_rows = np.full(len(is_free), np.inf)
        k = is_used & ~is_alone
        np.minimum.at(from_rows, columns[k], sizes[rows[k]] / slopes[k])
        each = np.where(
            (from_bounds > 0) & np.isfinite(from_bounds), from_bounds, np.where(np.isfinite(from_rows), from_rows, 1.0)
        )
        largest = np.zeros(np.max(variable_of, initial=-1) + 1)
        np.maximum.at(largest, variable_of[is_free], each[is_free])
        units[is_free] = _positive(largest[variable_of[is_free]])
    return units, get_sizes(units, floor)


class Engine:
    """
    Solves one `Problem`, as often as needed, for other parameters or from other initial guesses.

    The elements of the variables, and those of the constraints, count one after the other, each array in NumPy's order. If
    an engine prints the number of an element, then `Opti._find_variable_declaration()` can say what it is.
    """

    def __init__(self, problem: Problem, **settings):
        """Do all work that does not depend on `Values`, such as derivatives. `settings` are those of `Opti.solve()`."""
        raise NotImplementedError

    def solve(self, start: Values, callback=None) -> tuple[Values, dict]:
        """
        Return the values of the variables and of the dual variables where the solver stopped, and its statistics.

        The statistics have at least the keys "success", "return_status", and "iter_count". To fail to find a solution is
        not an error. If the settings have `callback=True`, call `callback(iteration, values, stats)` in each iteration, if
        given, with the statistics of the solve so far: "success" False, "return_status" "Running", "iter_count", the
        objective of each iteration as minimized, `stats["iterations"]["obj"]`, and "violation" (see below). The engine keeps no reference to it afterwards. With the setting `keep_best` (a largest violation), a failed solve
        returns its iterate of least objective that is that feasible, unless the last one is as good, and its number as
        the statistic "best_iteration". After a success, it may give "f", the objective at the point returned, and
        "violation", the largest violation of a limit there (in the units of the constraints `g`).
        """
        raise NotImplementedError

    @staticmethod
    def evaluate(
        arrays: Sequence[Unsolved | np.ndarray],
        values: Values,
        kept: dict | None = None,
        *,
        previous: dict | None = None,
    ) -> list[np.ndarray]:
        """
        Return the values of some arrays at a point. An engine may keep what it prepared for these arrays in `kept`, if
        given, for the next call with them. For successive checks of bounds, `previous` holds results of parts of the
        model at the last point, to reuse only for identical inputs.
        """
        raise NotImplementedError

    @staticmethod
    def jacobian(
        y: Unsolved | np.ndarray, x: list[Unsolved]
    ) -> tuple[np.ndarray, np.ndarray, Unsolved]:
        """
        Return the derivatives of a vector by some inputs: the row and the column of each entry that is not always zero, and
        all these entries as one vector, which is again a formula.
        """
        raise NotImplementedError

    @staticmethod
    def jacobian_at(
        y: Unsolved | np.ndarray, x: list[Unsolved]
    ) -> tuple[np.ndarray, np.ndarray, Callable[[Values], list[np.ndarray]]]:
        """
        As `jacobian()`, but as numbers: the rows and columns of the entries, and a function of a point that gives the
        values of the vector and of these entries there. It is made once, so that each point costs one evaluation.
        """
        raise NotImplementedError

    def own_jacobian_at(self) -> tuple | None:
        """
        `jacobian_at()` of the objective and the constraints, one below the other, by the variables, from what this engine
        already has, if it can, without building anything; otherwise None.
        """
        return None
