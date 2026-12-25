import casadi as cas
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


@pytest.fixture
def new_solvers(monkeypatch):
    """The names of the solvers that CasADi set up, one entry for each time."""
    names, solver = [], cas.Opti.solver

    def count(self, name, *args):
        names.append(name)
        return solver(self, name, *args)

    monkeypatch.setattr(cas.Opti, "solver", count)
    return names


def test_solver_is_kept_between_solves(new_solvers):
    opti = asb.Opti()
    p = opti.parameter(1.0)
    x = opti.variable(init_guess=3.0)
    opti.subject_to(x >= p)
    opti.minimize(np.exp(x) + (x - 2) ** 2)

    solutions = [
        opti.solve(parameter_mapping={p: value}, verbose=False)
        for value in (1.5, 4.0, 5.0)
    ]
    assert len(new_solvers) == 1
    assert [sol(x) for sol in solutions] == pytest.approx([1.5, 4.0, 5.0])

    opti.solve(verbose=False, max_iter=50)  # Another setting needs another solver.
    assert len(new_solvers) == 2


def test_changes_take_effect_with_a_kept_solver():
    opti = asb.Opti()
    x = opti.variable(init_guess=3.0)
    opti.minimize((x - 2) ** 2)

    iterations = []
    assert opti.solve(verbose=False, callback=iterations.append)(x) == pytest.approx(2)
    n = len(iterations)
    assert n > 0

    opti.subject_to(x >= 5)
    assert opti.solve(verbose=False)(x) == pytest.approx(5)
    assert len(iterations) == n  # The callback was for the first solve only.

    opti.minimize((x - 7) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(7)
