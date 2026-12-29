"""
What `Opti` needs from an engine, which solves its problems.

`Opti` itself only knows arrays (see `aerosandbox.numpy._unsolved`). It says which ones are the variables and parameters, and
brings each constraint into one form. An engine gets a finished `Problem`. `_casadi_engine.py` has the only one so far.
"""

from dataclasses import dataclass, field
from typing import Generic, Sequence, TypeVar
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


class Engine:
    """
    Solves one `Problem`, as often as needed, for other parameters or from other initial guesses.

    The elements of the variables, and those of the constraints, count one after the other, each array in NumPy's order. If
    an engine prints the number of an element, then `Opti.find_variable_declaration()` can say what it is.
    """

    def __init__(self, problem: Problem, **settings):
        """Do all work that does not depend on `Values`, such as derivatives. `settings` are those of `Opti.solve()`."""
        raise NotImplementedError

    def solve(self, start: Values, callback=None) -> tuple[Values, dict]:
        """
        Return the values of the variables and of the dual variables where the solver stopped, and its statistics.

        The statistics have at least the keys "success", "return_status", and "iter_count". To fail to find a solution is
        not an error. If the settings have `callback=True`, call `callback(iteration, values)` in each iteration, if given.
        The engine keeps no reference to it afterwards. With the setting `keep_best` (a largest violation), a failed solve
        returns its iterate of least objective that is that feasible, unless the last one is as good, and its number as
        the statistic "best_iteration".
        """
        raise NotImplementedError

    @staticmethod
    def evaluate(
        arrays: Sequence[Unsolved | np.ndarray], values: Values, kept: dict | None = None
    ) -> list[np.ndarray]:
        """
        Return the values of some arrays at a point. An engine may keep what it prepared for these arrays in `kept`, if
        given, for the next call with them.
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
