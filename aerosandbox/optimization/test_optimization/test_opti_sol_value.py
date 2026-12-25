import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


@pytest.fixture(scope="module")
def solved():
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.arange(1.0, 5.0))
    y = opti.variable(init_guess=2.0)
    opti.subject_to(x >= onp.arange(4))
    opti.minimize(np.sum(x**2) + (y - 3) ** 2)
    return opti.solve(verbose=False), x, y


def test_values_in_a_structure_are_the_same_as_one_by_one(solved):
    sol, x, y = solved
    expressions = {
        "scalar": y,
        "vector": x,
        "row": x.T,
        "one element": x[0:1],
        "matrix": cas.reshape(cas.vertcat(x, 2 * x), 4, 2),
        "sparse": cas.diag(x),
        "empty": cas.MX(0, 1),
        "constant": cas.MX(5),
    }
    for name, value in sol(expressions).items():
        expected = sol._value_scalar(expressions[name])
        assert type(value) is type(expected), name
        if name == "sparse":
            value, expected = value.toarray(), expected.toarray()
        assert np.shape(value) == np.shape(expected), name
        assert onp.array_equal(value, expected), name


def test_a_solved_airplane_needs_one_evaluation(solved, monkeypatch):
    sol, x, y = solved
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec(xyz_le=[0, i * y, 0], chord=1 + x[i], twist=x[i] * y)
                    for i in range(4)
                ]
            )
        ]
    )
    evaluated = []
    evaluate = type(sol)._value_scalar

    def count(self, expression):
        if isinstance(expression, cas.MX):
            evaluated.append(expression)
        return evaluate(self, expression)

    monkeypatch.setattr(type(sol), "_value_scalar", count)
    solved_airplane = sol(airplane)

    assert len(evaluated) == 1
    for i, xsec in enumerate(solved_airplane.wings[0].xsecs):
        assert xsec.xyz_le == pytest.approx([0, i * sol(y), 0])
        assert xsec.chord == pytest.approx(1 + sol(x)[i])
        assert xsec.twist == pytest.approx(sol(x)[i] * sol(y))
