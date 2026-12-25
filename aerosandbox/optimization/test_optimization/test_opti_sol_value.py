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
        "matrix of unknowns": x[:, None] * onp.arange(3.0),
        "stacked matrices": np.stack([x[:, None] * onp.arange(3.0)] * 2),
        "vector with one element": 2 * x[:1],
        "zeros on the diagonal": np.diag(x),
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


def test_a_solved_airplane_needs_one_pass_through_the_model(solved, monkeypatch):
    sol, x, y = solved
    airplane = asb.Airplane(
        wings=[
            asb.Wing(
                xsecs=[
                    asb.WingXSec(
                        xyz_le=[0, i * y, 0],
                        chord=1 + x[i],
                        twist=x[i] * y,
                        airfoil=asb.Airfoil("naca0012"),
                    )
                    for i in range(4)
                ]
            )
        ]
    )
    one_by_one = []
    evaluate = asb.OptiSol._value_scalar

    def count(self, expression):
        if isinstance(expression, cas.MX):
            one_by_one.append(expression)
        return evaluate(self, expression)

    monkeypatch.setattr(asb.OptiSol, "_value_scalar", count)
    solved_airplane = sol(airplane)

    # CasADi keeps every expression that it evaluates one by one, so these may only be the variables themselves.
    assert all(expression.is_symbolic() for expression in one_by_one)
    for i, xsec in enumerate(solved_airplane.wings[0].xsecs):
        assert xsec.xyz_le == pytest.approx([0, i * sol(y), 0])
        assert xsec.chord == pytest.approx(1 + sol(x)[i])
        assert xsec.twist == pytest.approx(sol(x)[i] * sol(y))


def test_each_value_belongs_to_its_expression(solved):
    """Also if an object holds what cannot be converted, such as a vector as a dictionary key."""
    sol, x, y = solved

    class Model:
        def __init__(self):
            self.scales = {x: 1000}
            self.mass = 100 * y

    result = sol({"model": Model(), "speed": 20 * y, "mass": 100 * y})
    assert result["speed"] == pytest.approx(20 * sol(y))
    assert result["mass"] == pytest.approx(100 * sol(y))


def test_a_subclass_can_intercept_each_expression(solved):
    sol, x, y = solved

    class Rounded(asb.OptiSol):
        def _value_scalar(self, x):
            return np.round(super()._value_scalar(x))

    rounded = Rounded(sol.opti, sol._sol)
    assert rounded([1.2 * y, 1.3 * y]) == [
        np.round(1.2 * sol(y)),
        np.round(1.3 * sol(y)),
    ]
