import re

import numpy as onp
import pytest
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import structural_rank

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.optimization.opti import _find_overdetermined_part


def get_problems(opti, **settings) -> list[tuple[str, str]]:
    return [(p["kind"], p["message"]) for p in opti.check(**settings)["problems"]]


def make_brachistochrone(cartesian: bool) -> asb.Opti:
    """
    The brachistochrone problem of https://github.com/peterdsharpe/AeroSandbox/issues/154, which starts at zero speed.
    """
    N = 100
    opti = asb.Opti()
    time_final = opti.variable(init_guess=5.0, lower=0.01)
    time = np.linspace(0, time_final, N)
    shared_kwargs = {
        "mass_props": asb.MassProperties(mass=1.0),
        "x_e": opti.variable(init_guess=np.linspace(0, 10, N), lower=0.0),
        "z_e": opti.variable(init_guess=np.linspace(0, 5, N), lower=0.0),
        "alpha_deg": 0.0,
    }
    if cartesian:
        dyn = asb.DynamicsPointMass2DCartesian(
            **shared_kwargs,
            u_e=opti.variable(init_guess=1, shape=N, lower=0.0),
            w_e=opti.variable(init_guess=1, shape=N),
        )
        opti.subject_to([dyn.u_e[0] == 0, dyn.w_e[0] == 0])
    else:
        dyn = asb.DynamicsPointMass2DSpeedGamma(
            **shared_kwargs,
            speed=opti.variable(init_guess=1, shape=N),
            gamma=opti.variable(init_guess=0, shape=N),
        )
        opti.subject_to(dyn.speed[0] == 0)
    opti.subject_to(
        [dyn.x_e[0] == 0, dyn.x_e[-1] == 10, dyn.z_e[0] == 0, dyn.z_e[-1] == 5]
    )
    normal_force = opti.variable(init_guess=1, shape=N, lower=0.0)
    dyn.add_gravity_force(g=9.81)
    dyn.add_force(Fz=-normal_force, axes="body")
    if cartesian:
        opti.subject_to(9.81 * np.sin(dyn.gamma) == -normal_force)
    dyn.constrain_derivatives(opti, time)
    opti.minimize(time_final)
    return opti


def test_check_zero_speed(monkeypatch):
    solve = asb.Opti.solve  # Someone may wrap it, as `compare.py` of the guide to version 5 does
    monkeypatch.setattr(asb.Opti, "solve", lambda opti, *args, **kwargs: solve(opti, *args, **kwargs))
    ((kind, message),) = get_problems(make_brachistochrone(cartesian=False))
    assert kind == "not finite"
    assert "`dyn.constrain_derivatives(opti, time)` (element 0 of 99, " in message
    assert "`speed` (element 0 of 100, " in message
    assert "time_final" not in message


def test_check_names_the_constraints_that_the_start_violates_most():
    """The five worst, in the solver's units, by name and amount, as `show_infeasibilities()` prints them all."""
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.zeros(3), scale=1)
    for i in range(7):
        with opti.named("envelope", speed_ratio=i):
            opti.subject_to(x >= i, name="Cm")
    opti.subject_to(1e3 * x[0] >= 2.5e3, scale=1e3, name="thrust")  # 2.5e3 as written, 2.5 for the solver
    opti.subject_to(x[1] <= 1)  # Holds
    report = opti.check()
    assert [entry["constraint"] for entry in report["violated"]] == [f"envelope[speed_ratio={i}]/Cm" for i in (6, 5, 4, 3)] + ["thrust"]  # fmt: skip
    assert [entry["violation"] for entry in report["violated"]] == [6, 5, 4, 3, 2.5e3]
    assert [entry["scaled"] for entry in report["violated"]] == [6, 5, 4, 3, 2.5]
    text = " ".join(str(report).split())
    assert "The initial guess violates 7 constraints; the worst, as the solver scales them" in text
    assert "`envelope[speed_ratio=6]/Cm` (element 0 of 3, test_opti_check.py:" in text
    assert "`thrust` (test_opti_check.py:" in text and "2500 < 0 (violation: 2500; 2.5 in units of its scale)" in text
    assert re.search(r"speed_ratio=2\]/Cm` \(element 0 of 3, test_opti_check.py:\d+\): ", text) is None  # Five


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
    c = opti.variable(init_guess=1, shape=5)
    opti.subject_to([a + b == 3, a - b == 1, a * b == 2, c[0] == a, c[1:] >= b])
    opti.minimize(np.sum(c))
    ((kind, message),) = get_problems(opti)
    assert kind == "overdetermined"
    assert "3 equations for 2 variables" in message
    assert "`a * b == 2`" in message
    assert "c[0]" not in message


def test_overdetermined_part():
    """
    `Opti.check()` uses a part of the Dulmage-Mendelsohn decomposition. Compare with the structural rank from SciPy.
    """
    rng = onp.random.default_rng(0)
    for _ in range(100):
        matrix = rng.random(rng.integers(1, 9, size=2)) < rng.uniform(0.1, 0.6)
        rows, n_columns = _find_overdetermined_part(*onp.nonzero(matrix), matrix.shape)
        assert len(rows) - n_columns == len(matrix) - structural_rank(
            csc_matrix(matrix)
        )
        assert onp.sum(onp.any(matrix[rows], axis=0)) == n_columns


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
        fine = opti.variable(init_guess=1, shape=3)
        culprit = opti.variable(init_guess=np.array([1, init_guess, 1]))
        opti.subject_to(np.sum(fine) >= 1)
        if in_objective:
            opti.minimize(np.sum(function(culprit)) + np.sum(fine**2))
        else:
            opti.subject_to(function(culprit) >= 0)
            opti.minimize(np.sum(fine**2 + culprit))

        is_second = "second" in what  # Only if asked for: it differentiates the whole Jacobian again
        if is_second:
            assert [kind for kind, _ in get_problems(opti)] == ["no effect"]
        (kind, message), (kind_unused, message_unused) = get_problems(opti, second_derivatives=is_second)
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
    x = opti.variable(init_guess=1, shape=4)  # Only the last element has no effect.
    only_bounded = opti.variable(init_guess=1, shape=2, lower=0)  # noqa: F841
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
        init_guess=3, log_transform=True, freeze=True, upper=other
    )
    opti.minimize(other**2)
    sol = opti.solve(verbose=False)
    assert sol(other) == pytest.approx(3)
    assert sol.sensitivity(frozen) == pytest.approx(6)
    assert opti.check()["problems"] == []


def test_check_ranks_scales():
    """
    By the largest derivative of each, as IPOPT sees it: it divides the row of `1e6 * z` by 1e4, which makes its
    derivative by `x` 1e-4. The bound of `y` has no effect on its own size. Up to 5 of each kind, and then those with
    derivatives of zero (of `w` and of `w**2 <= 1`), which are not worse, but say nothing.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    y = opti.variable(
        init_guess=0, lower=-1
    )  # Its scale is 1, but it has an effect of 1e-6.
    z = opti.variable(init_guess=1)
    w = opti.variable(init_guess=0)
    opti.subject_to(
        [1e-3 * x <= 1, x + 1e6 * z >= 2, 1e-6 * y + x == 1, x <= 10, w**2 <= 1]
    )
    opti.minimize(x**2 + z + w**2)
    scales = opti.check()["scales"]
    sizes = [[entry["size"] for entry in scales[kind]] for kind in scales]
    assert sizes == [
        pytest.approx([1e-6, 100, 2, 0]),
        pytest.approx([1e-3, 100, 2, 1, 1, 0]),
    ]
    names = [entry["name"].split(" (")[0] for entry in scales["variables"]]
    assert names == ["`y`", "`z`", "`x`", "`w`"]
    assert scales["constraints"][2]["name"] == "the objective"
    assert scales["constraints"][-1]["name"].startswith("`w ** 2 <= 1`")
    assert "constraints  1e-03  `0.001 * x <= 1`" in str(opti.check())


def test_check_shows_what_auto_scale_does():
    """
    The constraints whose sizes are furthest from 1, the widest first, and the units of free variables. Of `1e-9 * x**2 <=
    1e-9`, the size is its limit, larger than its slope of 5e-10; thrust, free, takes its unit from its bound. Divided by its
    size, the first one holds: x is 1, where without it the solve stopped at 3.3, as in the scaling guide.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=0.5)
    thrust = opti.variable()
    spare = opti.variable()  # Nothing gives it a unit: only the objective has it
    opti.subject_to([1e-9 * x**2 <= 1e-9, thrust >= 5e5, x <= 10])
    opti.minimize(-x + thrust / 1e6 + spare**2)
    report = opti.check()
    sizes = [(entry["name"].split(" (")[0], entry["size"]) for entry in report["auto_scale"]["constraints"]]
    assert sizes == [
        ("`1e-09 * x ** 2 <= 1e-09`", pytest.approx(1e-9)),
        ("`thrust >= 500000.0`", pytest.approx(5e5)),
        ("`x <= 10`", pytest.approx(10)),
    ]
    units = [(entry["name"].split(" (")[0], entry["size"]) for entry in report["auto_scale"]["variables"]]
    assert units == [("`thrust`", pytest.approx(5e5)), ("`spare`", 1)]
    assert "no scale  `spare`" in str(report)
    assert "auto_scale=True" in str(report)
    sol = opti.solve(verbose=False, auto_scale=True)
    assert sol([x, thrust, spare]) == pytest.approx([1, 5e5, 0])


def test_check_finds_nothing_in_good_problems():
    ### With all types of constraints, and with parameters
    opti = asb.Opti()
    p = opti.parameter(3)
    x = opti.variable(init_guess=1, lower=p)
    y = opti.variable(init_guess=2, log_transform=True, upper=p, shape=3)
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


def make_with_parameters() -> asb.Opti:
    """With parameters, log-transformed variables, and constraints that an engine puts into another order."""
    opti = asb.Opti()
    p = opti.parameter(3)
    x = opti.variable(init_guess=1, lower=p)
    y = opti.variable(init_guess=2, log_transform=True, upper=p, shape=3)
    opti.subject_to([x * y[0] >= 1, y[1] == p / 2, np.stack([x * y, y**2], axis=-1) <= 20])
    opti.minimize(x + np.sum(1 / y))
    return opti


@pytest.mark.parametrize("make", [lambda: make_brachistochrone(cartesian=True), make_with_parameters])
@pytest.mark.parametrize(
    "settings", [{}, {"auto_scale": True}, {"detect_simple_bounds": True}, {"options": {"detect_simple_bounds": True}}]
)
def test_check_builds_nothing_again(monkeypatch, make, settings):
    """
    A second check() reuses its Jacobian. After a solve, it takes the solver's own, with the same numbers, bit for bit, unless
    simple bounds (ours, or CasADi's in `options`) leave that one without their rows. A new constraint builds again.
    """
    from aerosandbox.optimization._casadi_engine import CasadiEngine as engine
    built, jacobian_at = [], engine.jacobian_at
    monkeypatch.setattr(engine, "jacobian_at", staticmethod(lambda *args: built.append(1) or jacobian_at(*args)))
    opti = make()
    first = opti.check()
    assert opti.check() == first and len(built) == 1

    opti.solve(verbose=False, max_iter=1, on_failure="last", **settings)
    kept, own = opti._evaluators["check"], opti._engine.own_jacobian_at()
    # CasADi's simple bounds leave rows out. (Ours find none in `make_with_parameters()`: its bounds are parameters.)
    assert own is None or "options" not in settings
    if own is not None:
        for a, b in zip(kept[:2], own[:2]):
            onp.testing.assert_array_equal(a, b)
        for a, b in zip(kept[2](opti.initial()._values), own[2](opti.initial()._values)):
            onp.testing.assert_array_equal(a, b)
    assert opti.check() == first and str(opti.check()) == str(first) and len(built) == 1

    opti.subject_to(opti._variables[0].symbol <= 1e3)
    opti.check()
    assert len(built) == 2


@pytest.mark.parametrize(
    "function, init_guess, name, why",
    [
        (np.sqrt, -1.0, "sqrt", "of a negative number"),
        (np.log, 0.0, "log", "of zero"),
        (lambda x: 1 / x, 0.0, "divide", "by zero"),
    ],
)
def test_check_names_where_a_nan_starts(function, init_guess, name, why):
    """The first step with finite inputs and a result that is not, with its line, and not the steps after it."""
    opti = asb.Opti()
    span = opti.variable(init_guess=init_guess)
    chord = opti.variable(init_guess=1)
    area = function(span) * chord
    opti.subject_to(3 * area + chord >= 1)
    opti.minimize(chord**2)
    ((kind, message),) = get_problems(opti)
    assert kind == "not finite"
    start = message.index("It starts at `np.")
    assert message[start:].startswith(f"It starts at `np.{name}`, {why}")
    assert "`span` (test_opti_check.py:" in message


def test_check_names_a_kink_at_the_optimum():
    """The optimum of this `np.where()` is on its switch, where the slope jumps from -2 to 0: IPOPT stops on it."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    opti.minimize(np.where(x < 1, (x - 1) ** 2 + 2 * (1 - x), 0.5 * (x - 1) ** 2))
    sol = opti.solve(verbose=False)
    ((kind, message),) = get_problems(opti, kinks=True)
    assert kind == "kink"
    assert "`np.where` in the objective, a kink" in message
    report = opti.check(at=sol, kinks=True)
    [nearest] = report["switches"]
    assert nearest["is_on"] and nearest["kind"] == "kink" and nearest["distance"] <= 1e-8
    assert "on it" in str(report)

    ### Of `np.maximum()` and `np.clip()`, by the user's lines; the point need not be a solution
    opti = asb.Opti()
    y = opti.variable(init_guess=np.array([0.5, 3.0]))
    opti.minimize(np.sum(np.maximum(y, 3 - y)) + np.sum(np.clip(y, 0, 1) ** 2))
    ((kind, message),) = get_problems(opti, kinks=True)
    assert "`np.maximum` in the objective, a kink" in message and "`np.clip` in the objective, a kink" in message
    names = [entry["name"].split(" in ")[0] for entry in opti.check(at=opti.initial(), kinks=True)["switches"]]
    assert names == ["`np.clip`", "`np.maximum`"]  # 0.5 from 0 and 1, then 2 from 1.5, in units of y


def test_check_passes_a_smooth_where():
    """
    Both branches have the value 1 and the slope 2 at the switch. `np.logaddexp()` and `np.softmax()`, smooth, are tested
    as a whole, though steps in them kink.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=3)
    opti.minimize(np.where(x < 0, (x + 1) ** 2, 2 * x + 1) + np.logaddexp(x, 0) + np.softmax(x, 2 * x, softness=1))
    sol = opti.solve(verbose=False)
    report = opti.check(at=sol, kinks=True)
    assert report["problems"] == [] and report["switches"] == [] and report["known_kinks"] == []


def test_check_lists_known_kinks_of_the_library_apart():
    from aerosandbox.geometry._common import fraction_between

    opti = asb.Opti()
    x = opti.variable(init_guess=0.3)
    opti.minimize((fraction_between(x, 0.0, 1.0) - 0.5) ** 2)
    report = opti.check()
    assert report["problems"] == []
    assert report["known_kinks"] == ["`fraction_between()`, first in the objective"]
    assert "known kinks" in str(report)


def test_check_finds_repeated_and_implied_constraints():
    opti = asb.Opti()
    lift = opti.variable(init_guess=1)
    weight = opti.variable(init_guess=2, lower=1)
    other = opti.variable(init_guess=2)
    opti.subject_to(
        [
            lift == weight,
            2 * (weight - lift) == 0,  # The same, up to a factor
            weight >= 0.5,  # Implied by its bound
            other - 1 <= 3,
            other <= 5,  # The same as the last one
            lift + other == 4,
        ]
    )
    opti.minimize(lift**2 + other)
    problems = dict(get_problems(opti))
    assert set(problems) == {"repeated", "implied"}
    assert "`2 * (weight - lift) == 0` (test_opti_check.py:" in problems["repeated"]
    assert ", by `lift == weight` (test_opti_check.py:" in problems["repeated"]
    implied = [line.strip() for line in problems["implied"].split("\n")[1:]]
    assert implied[0].startswith("`weight >= 0.5` (") and "`weight (lower bound)` (" in implied[0]
    assert implied[1].startswith("`other <= 5` (") and "`other - 1 <= 3` (" in implied[1]
    opti.solve(verbose=False)  # Reported, but kept

    ### Offsets outside a factor, and a variable with a scale, whose bound is a product, too
    opti = asb.Opti()
    x = opti.variable(init_guess=2, lower=1)
    y = opti.variable(init_guess=5, scale=10, lower=1)
    z = opti.variable(init_guess=1)
    opti.subject_to([2 * x + 1 >= 3.5, y + 1 >= 5, z == 1.5, 2 * z + 3 == 6, 3 * (z + 1) == 7.5, -z + 1 == -0.5])
    opti.minimize(x + y + z**2)
    problems = dict(get_problems(opti))
    assert set(problems) == {"overdetermined", "repeated"}  # (Four equations for z)
    message = problems["repeated"]
    assert "conflict" not in message
    assert all(f"`{c}` (" in message for c in ("2 * z + 3 == 6", "3 * (z + 1) == 7.5", "-z + 1 == -0.5"))

    ### Of a column, as of two loadings (2, 1): factors of its shape, element by element
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.ones((2, 1)))
    factor = onp.array([[2.0], [-3.0]])
    opti.subject_to([factor * x >= 1, factor * x >= 0.5])  # The second is implied by the first
    opti.minimize(np.sum(x**2))
    problems = dict(get_problems(opti))
    assert set(problems) == {"implied"} and "`factor * x >= 0.5` (" in problems["implied"]


def test_check_finds_dependent_equality_constraints():
    """At the guess (1, 1), the derivatives of the circle's constraint are twice those of the line's."""
    opti = asb.Opti()
    a = opti.variable(init_guess=1)
    b = opti.variable(init_guess=1)
    c = opti.variable(init_guess=0)
    opti.subject_to([a + b == 2, a**2 + b**2 == 2, c**2 == 1])
    opti.minimize(a + b + c)
    ((kind, message),) = get_problems(opti)
    assert kind == "dependent"
    assert "`a ** 2 + b ** 2 == 2` (test_opti_check.py:" in message and ", from `a + b == 2` (" in message
    assert "`c ** 2 == 1` (test_opti_check.py:" in message and "none: its derivatives are zero" in message
    opti.set_initial(a, 0)
    assert [kind for kind, _ in get_problems(opti)] == ["dependent"]  # Only c's, for now


def test_check_names_a_black_box_where_a_nan_starts():
    torch = pytest.importorskip("torch")
    block = asb.black_box(lambda x: torch.sqrt(x[..., :1] - 2) * x[..., 1:], n_in=[2], library="torch")
    opti = asb.Opti()
    a = opti.variable(init_guess=1.0)
    b = opti.variable(init_guess=1.0)
    opti.minimize(np.sum(block(np.stack([a, b]))) + a**2)
    ((kind, message),) = get_problems(opti)
    assert kind == "not finite" and "It starts at `black box`, from finite inputs" in message


def test_check_names_wheres_that_it_cannot_test():
    """Only a where shown smooth passes: one whose switch has no slope at the guess, and one on two comparisons."""
    for where in (lambda x: np.where(x**2 > 1, 3 * x, x), lambda x: np.where((x > 0) & (x < 1), x, 2 * x)):
        opti = asb.Opti()
        x = opti.variable(init_guess=0)
        opti.minimize(where(x) + x**2)
        ((kind, message),) = get_problems(opti, kinks=True)
        assert kind == "kink" and "`np.where` in the objective, not tested" in message


def test_check_gives_no_distance_without_a_slope():
    """`np.round()` holds its inner `np.floor(up / 2)` still: the nearest switch is that of `np.floor(x + 0.5)`, at 0.5."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0.3, scale=1)
    opti.minimize(np.round(x) + x**2)
    [nearest] = opti.check(at=opti.initial(), kinks=True)["switches"]
    assert nearest["name"] == "`np.round` in the objective" and nearest["kind"] == "jump"
    assert nearest["distance"] == pytest.approx(0.2) and not nearest["is_on"]


def test_check_tests_again_at_a_new_guess():
    """What it found at one initial guess is kept for the next call, but not for another guess."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0, scale=1)
    opti.minimize(np.where(x**2 > 1, 3 * x, x) + x**2)
    assert "`np.where` in the objective, not tested" in get_problems(opti, kinks=True)[0][1]
    opti.set_initial(x, 2)
    ((kind, message),) = get_problems(opti, kinks=True)
    assert "`np.where` in the objective, a jump" in message


def test_check_lists_kinks_untested_by_default():
    """Without `kinks=True`, the steps that can switch are listed by function and output, with their numbers, untested."""
    opti = asb.Opti()
    x = opti.variable(init_guess=np.array([0.5, 3.0]))
    opti.subject_to(np.sum(np.abs(x)) <= 10)
    opti.minimize(np.sum(np.maximum(x, 3 - x)) + np.sum(np.where(x < 0, (x + 1) ** 2, 2 * x + 1)))
    report = opti.check()
    assert report["problems"] == []
    assert len(report["untested"]) == 3
    assert "`np.maximum` in the objective: 1 step" in report["untested"]
    assert "`np.where` in the objective: 1 step" in report["untested"]
    assert any(u.startswith("`np.abs` in `np.sum(np.abs(x)) <= 10` (test_opti_check.py:") for u in report["untested"])
    assert "not tested. `opti.check(kinks=True)` tests" in " ".join(str(report).split())
    assert [p["kind"] for p in opti.check(kinks=True)["problems"]] == ["kink"]
    at = opti.check(at=opti.initial())  # The point needs `kinks=True` as well
    assert "switches" not in at and at["untested"] == report["untested"]


def test_check_finds_nan_just_beyond_a_bound():
    """
    As Feather's V-tail: a root chord 32 um above its bound of 0, in units of 0.05 m, and a model that is NaN for a
    negative chord. Each element alone, the nearest first, named once for its variable and side; a nonlinear constraint
    is no bound, and the start stays.
    """
    opti = asb.Opti()
    guess = onp.array([3.2e-5, 0.05, 0.04, 0.03])
    chords = opti.variable(init_guess=guess, scale=0.05, lower=0, upper=0.1)  # m
    span = opti.variable(init_guess=1.0, lower=0.5)  # m, finite beyond its bound
    area = np.sum(chords**0.8) * span / 4  # NaN for a negative chord
    opti.subject_to([area >= 0.01, span**2 <= 4])
    opti.minimize(area + 1e-3 / span)
    report = opti.check(bounds=True)
    ((kind, message),) = [(p["kind"], p["message"]) for p in report["problems"]]
    assert kind == "beyond bound"
    text = " ".join(message.split())
    assert "`chords` (all 4 elements, test_opti_check.py:" in text and "; element 0 starts at 3.2e-05 (6.4e-04" in text
    assert "lower bound, 0); at -5e-10, just below it: the objective, `area >= 0.01` (test_opti_check.py:" in text
    assert "span" not in text and "upper" not in text
    entries = report["bounds"]
    assert [e["side"] for e in entries] == ["lower"] * 4 and not any(e["inside"] or e["error"] for e in entries)
    assert entries[0]["variable"].startswith("`chords` (element 0 of 4, ")
    assert entries[0]["bound"] == 0 and entries[0]["at"] == pytest.approx(-5e-10) and entries[0]["start"] == 3.2e-5
    assert entries[0]["distance"] == pytest.approx(6.4e-4) and len(entries[0]["outputs"]) == 2
    onp.testing.assert_array_equal(opti.initial()(chords), guess)

    # Not without `bounds=True`, and not where the model is finite beyond the bound
    assert "bounds" not in opti.check() and not opti.check()["problems"]
    opti = asb.Opti()
    chords = opti.variable(init_guess=guess, scale=0.05, lower=0)
    opti.minimize(np.sum(np.softmax(chords, 1e-3, softness=1e-4) ** 0.8))
    assert opti.check(bounds=True)["bounds"] == []


@pytest.mark.parametrize(
    "form", ["upper", "reversed", "range", "log", "parameter", "scale", "element", "nonlinear", "equality", "frozen"]
)
def test_check_finds_the_bounds_of_each_form(form):
    """Bounds as `upper`, as constraints on a whole variable in any order, of the logarithm, and from parameters, exactly."""
    opti = asb.Opti()
    p = opti.parameter(1.0)
    upper = p if form == "parameter" else 1 if form in ("upper", "log", "frozen", "scale") else None
    guess = [0.5, 0.5] if form == "element" else 0.5
    scale = p if form == "scale" else None
    x = opti.variable(init_guess=guess, scale=scale, log_transform=form == "log", freeze=form == "frozen", upper=upper)
    if form == "reversed":
        opti.subject_to(-2 * x >= -2)
    elif form == "range":
        opti.subject_to(opti.bounded(-1, x, 1))
    elif form == "element":
        opti.subject_to(x[0] <= 1)  # Not a whole variable: not found
    elif form == "nonlinear":
        opti.subject_to(x**3 <= 1)  # Its tangent is no bound
    elif form == "equality":
        opti.subject_to(x == 1)
    y = x if form != "element" else x[0]
    z = opti.variable(init_guess=1.0)
    opti.minimize(np.sqrt((p if form == "parameter" else 1) - y) - y + (z - np.sum(x)) ** 2)
    entries = opti.check(bounds=True)["bounds"]
    if form in ("element", "nonlinear", "equality", "frozen"):
        assert entries == []
    else:
        [entry] = entries
        assert entry["side"] == "upper" and entry["bound"] == pytest.approx(1, rel=1e-15) and entry["outputs"] == ["the objective"]
        assert 1 < entry["at"] < 1 + 3e-8
    if form == "parameter":
        [entry] = opti.check({p: 0.9}, bounds=True)["bounds"]
        assert entry["bound"] == pytest.approx(0.9) and not entry["inside"]
    if form == "scale":  # The bound stays, and the step is in the units of the scale
        [entry] = opti.check({p: 2.0}, bounds=True)["bounds"]
        assert entry["bound"] == pytest.approx(1, rel=1e-15) and entry["at"] - 1 == pytest.approx(2e-8, rel=1e-6)


def test_check_takes_no_limit_that_depends_on_a_variable_for_a_bound():
    """`upper=u` of another variable bounds neither variable alone (`u` is NaN for 0 < u < 1e-6)."""
    opti = asb.Opti()
    u = opti.variable(init_guess=1.0)
    x = opti.variable(init_guess=0.5, upper=u)
    opti.minimize(np.sqrt(u - 1e-6) + np.sqrt(1 - x))
    assert opti.check(bounds=True)["bounds"] == []


def test_check_tells_a_bound_where_the_model_fails_inside_too():
    """NaN at the bound already, inside it: another problem, of the kind "inside bound", not that of the start."""
    opti = asb.Opti()
    x = opti.variable(init_guess=2, lower=0)
    opti.minimize(np.sqrt(x - 1))
    report = opti.check(bounds=True)
    assert [p["kind"] for p in report["problems"]] == ["inside bound"]
    assert "Already just inside these bounds" in report["problems"][0]["message"]
    [entry] = report["bounds"]
    assert entry["inside"] and entry["start"] == 2 and entry["distance"] == 1  # In units of its scale, 2

    # One output fails just inside, another only beyond: each is told, as its own kind
    opti = asb.Opti()
    x = opti.variable(init_guess=2, lower=0)
    opti.subject_to(np.sqrt(x - 4e-8) >= 1)  # NaN just inside: 2e-8, in units of its scale, 2
    opti.minimize(np.sqrt(x))
    report = opti.check(bounds=True)
    assert [p["kind"] for p in report["problems"]] == ["beyond bound", "inside bound"]
    beyond, inside = (" ".join(p["message"].split()) for p in report["problems"])
    assert "just below it: the objective" in beyond and "sqrt" not in beyond
    assert "at 2e-08, just inside it: `np.sqrt(x - 4e-08) >= 1`" in inside and "objective" not in inside
    assert [e["at"] for e in report["bounds"]] == pytest.approx([2e-8, -2e-8], abs=1e-20)
    assert [(e["inside"], e["outputs"][0][:12]) for e in report["bounds"]] == [
        (True, "`np.sqrt(x -"),
        (False, "the objectiv"),
    ]


@pytest.mark.parametrize("raised", ["error", "empty", "Ctrl-C"])
def test_check_reports_an_error_beyond_a_bound_but_not_ctrl_c(raised):
    """A black box that raises an error for a negative input: its own message, colons included; Ctrl-C stops."""

    from aerosandbox.optimization import _block

    def code(x):
        if x < 0:
            if raised == "Ctrl-C":
                raise KeyboardInterrupt
            if raised == "empty":
                raise ValueError()
            raise ValueError("outside the domain: x < 0: see 2:3")
        return x**2

    opti = asb.Opti()
    x = opti.variable(init_guess=0.5, lower=0)
    opti.minimize(asb.black_box(code, n_in=1)(x) + (x - 1) ** 2)
    if raised == "Ctrl-C":
        with pytest.raises(KeyboardInterrupt):
            opti.check(bounds=True)
        assert _block.newest_runs.eager and not _block.newest_runs.inputs
        return
    report = opti.check(bounds=True)
    assert _block.newest_runs.eager and not _block.newest_runs.inputs
    [entry] = report["bounds"]
    message = "an error without a message" if raised == "empty" else "outside the domain: x < 0: see 2:3"
    assert entry["error"] == message and not entry["inside"]
    assert f"just below it: {message}" in " ".join(str(report).split())
