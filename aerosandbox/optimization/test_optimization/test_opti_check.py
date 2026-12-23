import casadi as cas
import numpy as onp
import pytest
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import structural_rank

import aerosandbox as asb
import aerosandbox.numpy as np


def get_problems(opti) -> list[tuple[str, str]]:
    return [(p["kind"], p["message"]) for p in opti.check()["problems"]]


def make_brachistochrone(cartesian: bool) -> asb.Opti:
    """
    The brachistochrone problem of https://github.com/peterdsharpe/AeroSandbox/issues/154, which starts at zero speed.
    """
    N = 100
    opti = asb.Opti()
    time_final = opti.variable(init_guess=5.0, lower_bound=0.01)
    time = np.linspace(0, time_final, N)
    shared_kwargs = {
        "mass_props": asb.MassProperties(mass=1.0),
        "x_e": opti.variable(init_guess=np.linspace(0, 10, N), lower_bound=0.0),
        "z_e": opti.variable(init_guess=np.linspace(0, 5, N), lower_bound=0.0),
        "alpha": 0.0,
    }
    if cartesian:
        dyn = asb.DynamicsPointMass2DCartesian(
            **shared_kwargs,
            u_e=opti.variable(init_guess=1, n_vars=N, lower_bound=0.0),
            w_e=opti.variable(init_guess=1, n_vars=N),
        )
        opti.subject_to([dyn.u_e[0] == 0, dyn.w_e[0] == 0])
    else:
        dyn = asb.DynamicsPointMass2DSpeedGamma(
            **shared_kwargs,
            speed=opti.variable(init_guess=1, n_vars=N),
            gamma=opti.variable(init_guess=0, n_vars=N),
        )
        opti.subject_to(dyn.speed[0] == 0)
    opti.subject_to(
        [dyn.x_e[0] == 0, dyn.x_e[-1] == 10, dyn.z_e[0] == 0, dyn.z_e[-1] == 5]
    )
    normal_force = opti.variable(init_guess=1, n_vars=N, lower_bound=0.0)
    dyn.add_gravity_force(g=9.81)
    dyn.add_force(Fz=-normal_force, axes="body")
    if cartesian:
        opti.subject_to(9.81 * np.sin(dyn.gamma) == -normal_force)
    dyn.constrain_derivatives(opti, time)
    opti.minimize(time_final)
    return opti


def test_check_zero_speed():
    ((kind, message),) = get_problems(make_brachistochrone(cartesian=False))
    assert kind == "not finite"
    assert "`dyn.constrain_derivatives(opti, time)` (element 0 of 99, " in message
    assert "`speed` (element 0 of 100, " in message
    assert "time_final" not in message


def test_check_too_many_equations():
    opti = make_brachistochrone(cartesian=True)
    ((kind, message),) = get_problems(opti)
    assert kind == "overdetermined"
    assert "502 equations for 501 variables" in message
    assert "`9.81 * np.sin(dyn.gamma) == -normal_force` (all 100 elements, " in message

    with pytest.raises(RuntimeError) as error:
        opti.solve(verbose=False)
    assert "opti.check()" in error.value.__notes__[0]


def test_check_too_many_equations_for_some_variables():
    """
    There are enough variables in total here, but not for three of the equations.
    """
    opti = asb.Opti()
    a = opti.variable(init_guess=1)
    b = opti.variable(init_guess=1)
    c = opti.variable(init_guess=1, n_vars=5)
    opti.subject_to([a + b == 3, a - b == 1, a * b == 2, c[0] == a, c[1:] >= b])
    opti.minimize(np.sum(c))
    ((kind, message),) = get_problems(opti)
    assert kind == "overdetermined"
    assert "3 equations for 2 variables" in message
    assert "`a * b == 2`" in message
    assert "c[0]" not in message


def test_overdetermined_block_from_casadi():
    """
    `Opti.check()` uses the Dulmage-Mendelsohn decomposition from CasADi, whose block order is not documented. Compare
    with the structural rank from SciPy.
    """
    rng = onp.random.default_rng(0)
    for _ in range(100):
        matrix = rng.random(rng.integers(1, 9, size=2)) < rng.uniform(0.1, 0.6)
        sparsity = cas.sparsify(cas.DM(matrix.astype(float))).sparsity()
        _, rows, columns, _, _, coarse_rows, coarse_columns = sparsity.btf()
        n_rows, n_columns = coarse_rows[2], coarse_columns[1]
        assert n_rows - n_columns == len(matrix) - structural_rank(csc_matrix(matrix))
        assert not onp.any(matrix[rows[:n_rows]][:, columns[n_columns:]])


@pytest.mark.parametrize(
    "function, init_guess, what",
    [
        (np.sqrt, -1, "is NaN or infinite"),
        (np.log, 0, "is NaN or infinite"),
        (np.sqrt, 0, "has a derivative that is NaN"),
        (lambda x: x**1.5, 0, "has a second derivative that is NaN"),
    ],
)
def test_check_not_finite(function, init_guess, what):
    for in_objective in (True, False):
        opti = asb.Opti()
        unused = opti.variable(init_guess=1)  # Shifts the indices of the others.  # noqa: F841
        fine = opti.variable(init_guess=1, n_vars=3)
        culprit = opti.variable(init_guess=np.array([1, init_guess, 1]))
        opti.subject_to(np.sum(fine) >= 1)
        if in_objective:
            opti.minimize(np.sum(function(culprit)) + np.sum(fine**2))
        else:
            opti.subject_to(function(culprit) >= 0)
            opti.minimize(np.sum(fine**2 + culprit))

        (kind, message), (kind_unused, message_unused) = get_problems(opti)
        assert kind == "not finite"
        assert what in message
        assert "`culprit` (element 1 of 3, test_opti_check.py:" in message
        assert "`fine`" not in message
        if in_objective:
            assert message.startswith("The objective")
        else:
            assert message.startswith("`function(culprit) >= 0` (element 1 of 3, ")

        assert kind_unused == "no effect"
        assert "`unused` (test_opti_check.py:" in message_unused


def test_check_variables_without_effect():
    opti = asb.Opti()
    x = opti.variable(init_guess=1, n_vars=4)  # Only the last element has no effect.
    only_bounded = opti.variable(init_guess=1, n_vars=2, lower_bound=0)  # noqa: F841
    set_directly = opti.variable(init_guess=1)
    opti.subject_to(set_directly == 3)
    opti.minimize(np.sum(x[:3] ** 2))

    ((kind, message),) = get_problems(opti)
    assert kind == "no effect"
    assert "`only_bounded` (all 2 elements, " in message
    assert "`x`" not in message
    assert "`set_directly`" not in message


def test_bound_of_frozen_variable_by_other_variable():
    """
    This is a constraint on the other variable, and should not fail because the bounded one is frozen.
    """
    opti = asb.Opti()
    other = opti.variable(init_guess=5)
    frozen = opti.variable(
        init_guess=3, log_transform=True, freeze=True, upper_bound=other
    )
    opti.minimize(other**2)
    sol = opti.solve(verbose=False)
    assert sol(other) == pytest.approx(3)
    assert sol.sensitivity(frozen) == pytest.approx(6)
    assert opti.check()["problems"] == []


def test_check_repeated_equations():
    """
    Problem 55 of Hock and Schittkowski, "Test Examples for Nonlinear Programming Codes", 1981. It has 6 variables and
    6 equations, but the sums of the first and last three are the same. The optimum is 19 / 3.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=np.array([1, 2, 0, 0, 0, 2]), lower_bound=0)
    opti.subject_to([x[0] <= 1, x[3] <= 1])
    opti.subject_to(x[0] + 2 * x[1] + 5 * x[4] == 6)
    opti.subject_to(
        [
            x[0] + x[1] + x[2] == 3,
            x[3] + x[4] + x[5] == 2,
            x[0] + x[3] == 1,
            x[1] + x[4] == 2,
            x[2] + x[5] == 2,
        ]
    )
    opti.minimize(x[0] + 2 * x[1] + 4 * x[4] + np.exp(x[0] * x[3]))

    # Success, but not at the optimum
    assert opti.solve(verbose=False)(opti.f) > 19 / 3 + 0.1

    ((kind, message),) = get_problems(opti)
    assert kind == "repeated equations"
    assert message.count(" == ") == 5
    assert "5 * x[4] == 6" not in message


def test_check_finds_no_repeated_equations_in_simulations():
    """Problems with as many equations as variables are fine if no equation repeats another."""
    opti = asb.Opti()
    time = np.linspace(0, 10, 51)
    x = opti.variable(init_guess=0, n_vars=51)
    v = opti.derivative_of(x, time, derivative_init_guess=0)
    opti.subject_to([x[0] == 1, v[0] == 0])
    opti.constrain_derivative(-(x**3) * 1e6, v, time)
    opti.minimize(x[-1] ** 2)
    assert opti.check()["problems"] == []


def test_check_finds_nothing_in_good_problems():
    ### With all types of constraints, and with parameters
    opti = asb.Opti()
    p = opti.parameter(3)
    x = opti.variable(init_guess=1, lower_bound=p)
    y = opti.variable(init_guess=2, log_transform=True, upper_bound=p, n_vars=3)
    opti.subject_to([x * y[0] >= 1, y[1] == p / 2, asb.Opti.bounded(0, x, 2 * p)])
    opti.minimize(x + np.sum(1 / y))
    report = opti.check()
    assert report["problems"] == []
    assert "No problems found" in str(report)
    opti.solve(verbose=False)

    ### Without an objective, a constraint on a single variable matters.
    opti = asb.Opti()
    x = opti.variable(init_guess=3)
    opti.subject_to([x**2 == 4, x >= 0])
    assert opti.check()["problems"] == []
    assert opti.solve(verbose=False)(x) == pytest.approx(2)


if __name__ == "__main__":
    pytest.main([__file__])
