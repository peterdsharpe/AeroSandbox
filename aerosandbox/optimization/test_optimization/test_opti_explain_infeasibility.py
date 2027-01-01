from typing import Any

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def test_explain_infeasibility_wing():
    """
    The infeasible wing of docs/guides/troubleshooting.qmd.

    By hand: the stall speed needs a wing area of at least 10.25 m^2, so that an aspect ratio of 15 needs a span of
    12.40 m. Relaxing the span limit (by 3.3%) is a smaller change than relaxing either of the others (by 6.3%).
    """
    opti = asb.Opti()
    S = opti.variable(init_guess=12, scale=10)
    b = opti.variable(init_guess=10, scale=10)
    V_stall = opti.parameter(value=25)
    not_involved = opti.variable(init_guess=1, lower=0)
    opti.subject_to(0.5 * 1.225 * V_stall**2 * S * 1.5 >= 600 * 9.81)
    opti.subject_to([b <= 12, b**2 / S >= 15, not_involved <= S])
    opti.minimize(S)
    with pytest.raises(RuntimeError):
        opti.solve(verbose=False)

    report = opti.explain_infeasibility()
    assert not report["feasible"]
    assert len(report["conflict"]) == 3
    assert "V_stall" in report["conflict"][0]
    assert report["conflict"][1].startswith("`b <= 12` (")
    assert report["conflict"][2].startswith("`b ** 2 / S >= 15` (")

    S_min = 600 * 9.81 / (0.5 * 1.225 * 25**2 * 1.5)
    span_change = np.sqrt(15 * S_min) - 12
    (change,) = report["changes"]
    assert change["constraint"].startswith("`b <= 12` (")
    assert change["absolute"] == pytest.approx(span_change, abs=1e-4)
    assert change["relative"] == pytest.approx(span_change / 12, abs=1e-5)
    assert "`b <= 12`" in str(report)

    ### The change should indeed make the problem feasible.
    opti = asb.Opti()
    S = opti.variable(init_guess=12, scale=10)
    b = opti.variable(init_guess=10, scale=10)
    opti.subject_to([S >= S_min, b <= 12 + 1.001 * span_change, b**2 / S >= 15])
    opti.minimize(S)
    opti.solve(verbose=False)


def test_explain_infeasibility_block_move():
    """
    Moving a block by a distance of 1 in a time of 1, from rest to rest, needs an acceleration of 4, but only 3 is
    allowed. The limit of a vector constraint should change for all elements together.
    """
    N = 101
    time = np.linspace(0, 1, N)
    opti = asb.Opti()
    x = opti.variable(init_guess=time)
    v = opti.derivative_of(x, time, derivative_init_guess=1)
    a = opti.variable(init_guess=0, shape=N, lower=-3, upper=3)
    opti.constrain_derivative(a, v, with_respect_to=time)
    opti.subject_to([x[0] == 0, x[-1] == 1, v[0] == 0, v[-1] == 0])
    opti.minimize(np.sum(a**2))

    report = opti.explain_infeasibility()
    assert [
        change["constraint"].split(" (test")[0] for change in report["changes"]
    ] == [
        "`a (lower bound)`",
        "`a (upper bound)`",
    ]
    for change in report["changes"]:
        assert change["relative"] == pytest.approx(1 / 3, abs=2e-3)
        assert change["absolute"] == pytest.approx(1, abs=6e-3)
    assert "`x[-1] == 1`" in str(report)
    assert (
        "`v (definition as a derivative)` (all 100 elements, " in report["conflict"][2]
    )


@pytest.mark.parametrize("log_transform", [False, True])
@pytest.mark.parametrize("scale", [None, 20])
def test_explain_infeasibility_changes_of_bounds(log_transform, scale):
    """
    The changes of the bounds of variables should be in the variables' own units, also if the variables are scaled or
    log-transformed.
    """

    def get_change(constraint_value, **bounds):
        opti = asb.Opti()
        x = opti.variable(
            init_guess=5, scale=scale, log_transform=log_transform, **bounds
        )
        opti.subject_to(x == constraint_value)
        (change,) = opti.explain_infeasibility()["changes"]
        return change["relative"], change["absolute"]

    assert get_change(1, lower=10) == pytest.approx((0.9, 9), rel=1e-5)
    assert get_change(3, upper=1) == pytest.approx((2, 2), rel=1e-5)

    # Relaxing the other constraint is almost as good here if log-transformed, so a tiny change of it can be listed, too.
    opti = asb.Opti()
    x = opti.variable(
        init_guess=5, scale=scale, log_transform=log_transform, lower=10
    )
    opti.subject_to(x <= 1)
    changes = opti.explain_infeasibility()["changes"]
    change = max(changes, key=lambda change: change["absolute"])
    assert change["relative"] == pytest.approx(0.9, rel=1e-3)
    assert change["absolute"] == pytest.approx(9, rel=1e-3)

    # An element without a bound has no change.
    opti = asb.Opti()
    x = opti.variable(
        init_guess=np.array([5, 5]),
        scale=scale,
        log_transform=log_transform,
        upper=np.array([np.inf, 1]),
    )
    opti.subject_to(x == 3)
    (change,) = opti.explain_infeasibility()["changes"]
    assert change["relative"] == pytest.approx(2, rel=1e-5)
    assert change["absolute"] == pytest.approx(2, rel=1e-5)


def test_explain_infeasibility_of_bounds_that_are_variables():
    for bound, tip_chord, root_chord in (
        ("lower", 10, 4),
        ("upper", 4, 10),
    ):
        opti = asb.Opti()
        tip = opti.variable(init_guess=5)
        bounds: dict[str, Any] = {bound: tip}
        root = opti.variable(init_guess=5, log_transform=True, **bounds)
        opti.subject_to([tip == tip_chord, root == root_chord])
        (change,) = opti.explain_infeasibility()["changes"]
        assert change["relative"] == pytest.approx(6 / tip_chord, rel=1e-4)
        assert change["absolute"] == pytest.approx(6, rel=1e-4)


def test_explain_infeasibility_of_two_independent_conflicts():
    """All changes that are needed must be listed, also if one is in newtons, and the other is a fraction."""
    opti = asb.Opti()
    thrust, drag, span = (opti.variable(init_guess=10) for _ in range(3))
    opti.subject_to([drag == 3000, thrust == 1000, thrust - drag >= 0])
    opti.subject_to([span <= 12, span == 15])
    report = opti.explain_infeasibility()

    changes = {
        c["constraint"].split("` (")[0]: c["absolute"] for c in report["changes"]
    }
    assert changes == {
        "`thrust - drag >= 0": pytest.approx(2000, rel=1e-4),
        "`span <= 12": pytest.approx(3, rel=1e-4),
    }


def test_explain_infeasibility_changes_of_zero_limits():
    opti = asb.Opti()
    fuel = opti.variable(init_guess=5, scale=100, lower=0)
    opti.subject_to(fuel == -30)
    report = opti.explain_infeasibility()
    (change,) = report["changes"]
    assert np.isnan(change["relative"])
    assert change["absolute"] == pytest.approx(30, rel=1e-5)
    assert ") by 30\n" in str(report)

    # If only some elements have a limit of zero, the others still have a relative change.
    opti = asb.Opti()
    x = opti.variable(init_guess=np.ones(3))
    opti.subject_to(x >= np.array([0, 1, 100]))
    opti.subject_to(x == np.array([0, 1, 50]))
    (change,) = opti.explain_infeasibility()["changes"]
    assert change["relative"] == pytest.approx(0.5, rel=1e-5)
    assert change["absolute"] == pytest.approx(50, rel=1e-5)


def test_explain_infeasibility_of_equalities():
    opti = asb.Opti()
    x = opti.variable(init_guess=1, log_transform=True, upper=5)
    opti.subject_to([x == 2, 2 * x == 6])
    report = opti.explain_infeasibility()

    assert len(report["conflict"]) == 2
    (change,) = report["changes"]
    assert change["constraint"].startswith("`2 * x == 6`")
    assert change["absolute"] == pytest.approx(2, abs=1e-6)


def test_explain_infeasibility_says_that_it_is_local():
    """This constraint holds at x = 3, but the solver stays at the local maximum at x = -1."""
    opti = asb.Opti()
    x = opti.variable(init_guess=-1.2)
    opti.subject_to(x**3 - 3 * x >= 5)
    report = opti.explain_infeasibility()
    assert report["changes"][0]["absolute"] == pytest.approx(3, abs=1e-4)
    assert str(report).startswith("Near the initial guess, these constraints conflict:")
    assert "solve_multistart" in str(report)


def test_explain_infeasibility_of_feasible_problem():
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.subject_to(x >= 1)
    opti.minimize(x**3)
    report = opti.explain_infeasibility()
    assert report["feasible"]
    assert report["conflict"] == report["changes"] == []


def test_explain_infeasibility_fails_loudly():
    opti = asb.Opti()
    x = opti.variable(init_guess=-1)
    opti.subject_to(np.sqrt(x) >= 1)
    with pytest.raises(RuntimeError, match="Could not explain this"):
        opti.explain_infeasibility()

    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.minimize(x**2)
    with pytest.raises(ValueError, match="no constraints"):
        opti.explain_infeasibility()


def test_explain_infeasibility_prints_nothing(capfd):
    """CasADi used to print a warning each time that the solver tried a point where the model is NaN."""
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.subject_to([np.sqrt(x - 1) >= 0.1, np.log(x - 1) <= -5])
    opti.minimize(x)
    report = opti.explain_infeasibility()
    assert not report["feasible"]
    assert capfd.readouterr() == ("", "")


def test_explain_infeasibility_says_why_each_limit_is_there():
    """The changes name where each limit comes from and why, so that a wish can give before a rule."""
    opti = asb.Opti()
    climb = opti.variable(init_guess=1)
    opti.subject_to(climb >= 2, name="climb rate", why="CS 22.65", source="rule")
    opti.subject_to(climb <= 1, name="motor", source="stock")
    report = opti.explain_infeasibility()
    assert report["changes"]
    for change in report["changes"]:
        reason = {"climb rate": "rule: CS 22.65", "motor": "stock"}[change["constraint"].split("`")[1]]
        assert change["source"] == reason.split(":")[0]
        assert f"({reason})\n" in str(report) + "\n"
    (violated,) = opti.initial()._infeasibilities(1e-3)  # What `show_infeasibilities()` prints
    assert violated["text"].endswith("; rule: CS 22.65)")

    # A limit on parameters alone, which a solve finds violated
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.minimize(x**2)
    reserve = opti.parameter(3)
    opti.subject_to(reserve >= 2, why="for the landing", source="wish")
    with pytest.raises(RuntimeError, match=r"\(test_opti_explain_infeasibility.py:\d+\): wish: for the landing"):
        opti.solve({reserve: 1}, verbose=False)
