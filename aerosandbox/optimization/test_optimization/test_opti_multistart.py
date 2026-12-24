import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


def test_multistart_six_hump_camel():
    """
    The six-hump camel function has six local minima, two of which are global: -1.0316 at (0.0898, -0.7126) and
    (-0.0898, 0.7126).

    Source: https://www.sfu.ca/~ssurjano/camel6.html
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    y = opti.variable(init_guess=0.5)
    opti.minimize((4 - 2.1 * x**2 + x**4 / 3) * x**2 + x * y + (-4 + 4 * y**2) * y**2)
    sols = opti.solve_multistart(spread=3, verbose=False)
    objectives = [sol(opti.f) for sol in sols]
    assert len(sols) == 6
    assert objectives == sorted(objectives)
    assert objectives[:2] == pytest.approx([-1.0316, -1.0316], abs=1e-4)
    assert sorted(sol(x) for sol in sols[:2]) == pytest.approx(
        [-0.0898, 0.0898], abs=1e-4
    )

    # The initial guess should not change, and the starts should be reproducible.
    assert opti.debug.value(opti.x, opti.initial()) == pytest.approx([1, 1])
    sols_again = opti.solve_multistart(spread=3, verbose=False)
    assert [sol(x) for sol in sols_again] == [sol(x) for sol in sols]


def test_multistart_hock_schittkowski():
    """
    Two problems with worse local optima.

    Source: W. Hock and K. Schittkowski, "Test Examples for Nonlinear Programming Codes", 1981, problems 16 and 33.
    """
    opti = asb.Opti()
    x1 = opti.variable(init_guess=-2, lower_bound=-0.5, upper_bound=0.5)
    x2 = opti.variable(init_guess=1, upper_bound=1)
    opti.subject_to([x1 + x2**2 >= 0, x1**2 + x2 >= 0])
    opti.minimize(100 * (x2 - x1**2) ** 2 + (1 - x1) ** 2)
    assert opti.solve(verbose=False)(opti.f) > 20
    best = opti.solve_multistart(spread=3, verbose=False)[0]
    assert best(opti.f) == pytest.approx(0.25, rel=1e-6)

    opti = asb.Opti()
    x1, x2, x3 = (opti.variable(init_guess=v, lower_bound=0) for v in (0, 0, 3))
    opti.subject_to([x3**2 >= x2**2 + x1**2, x1**2 + x2**2 + x3**2 >= 4, x3 <= 5])
    opti.minimize((x1 - 1) * (x1 - 2) * (x1 - 3) + x3)
    best = opti.solve_multistart(verbose=False)[0]
    assert best(opti.f) == pytest.approx(np.sqrt(2) - 6, rel=1e-6)


def test_multistart_log_transform_maximize_and_failures(capsys, tmp_path):
    """
    Maximizes a function of x / 1e4 with peaks near 0.5 and 2, that is NaN beyond 3, in terms of a vector variable.
    """
    opti = asb.Opti(cache_filename=tmp_path / "cache.json", save_to_cache_on_solve=True)
    x = opti.variable(init_guess=1e4 * np.array([1, 1.1]), log_transform=True)
    z = x / 1e4
    opti.maximize(
        np.sum(-10 * (z - 0.5) ** 2 * (z - 2) ** 2 + z / 10 + 1e-6 * np.log(3 - z))
        - 10 * (z[0] - z[1]) ** 2
    )
    sols = opti.solve_multistart(spread=3, verbose=True)

    assert sols[0](x) / 1e4 == pytest.approx([2, 2], abs=0.01)
    assert sols[1](x) / 1e4 == pytest.approx([0.5, 0.5], abs=0.01)
    assert not (tmp_path / "cache.json").exists()
    assert opti.save_to_cache_on_solve

    output = capsys.readouterr().out
    n_converged = int(output.split(" of 20 solves converged, to 2 local optima")[0])
    assert 2 <= n_converged < 20
    assert "Objective: 0.4" in output  # As the user gave it, i.e., not negated


@pytest.mark.parametrize("log_transform", [False, True])
@pytest.mark.parametrize("size", [1e-6, 5e-4, 1, 1e4])
def test_multistart_separates_optima_of_any_size(size, log_transform):
    """
    The number of optima should not depend on the size of the variable, such as a thickness in meters.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=size, log_transform=log_transform)
    z = x / size
    opti.minimize(10 * (z - 0.4) ** 2 * (z - 2.5) ** 2 + 0.1 * z)
    sols = opti.solve_multistart(spread=1.5, verbose=False)
    assert [sol(x) / size for sol in sols] == pytest.approx([0.4, 2.5], abs=0.01)


def test_multistart_counts_an_optimum_at_zero_once():
    """The logarithm of a log-transformed variable can stop anywhere on its way to minus infinity."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1, log_transform=True)
    opti.minimize((x - 1) ** 2 * (x + 0.1))
    sols = opti.solve_multistart(spread=4, verbose=False)
    assert [sol(x) for sol in sols] == pytest.approx([1, 0], abs=1e-4)


def test_multistart_separates_small_optima():
    """Two optima of a log-transformed variable that are both far below its initial guess."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1, log_transform=True)
    distances = [np.log(x) - np.log(optimum) for optimum in (1e-4, 5e-4)]
    opti.minimize((distances[0] * distances[1]) ** 2 + 0.3 * np.log(x) + 5)
    sols = opti.solve_multistart(spread=10, verbose=False)
    assert [sol(x) for sol in sols] == pytest.approx([9.5e-5, 4.7e-4], rel=0.01)


def test_multistart_raises_if_all_solves_fail():
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.subject_to([x >= 2, x <= 1])
    with pytest.raises(RuntimeError, match="failed from each of the 3"):
        opti.solve_multistart(n_starts=3)
    with (
        pytest.warns(UserWarning),
        pytest.raises(RuntimeError, match="failed from each of the 3"),
    ):
        opti.solve_multistart(
            n_starts=3, solve_kwargs={"behavior_on_failure": "return_last"}
        )
    assert opti.debug.value(x, opti.initial()) == 1


def test_multistart_prints_nothing(capfd):
    """CasADi used to print a warning each time that the solver tried a point where the model is NaN."""
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.subject_to(np.sqrt(x - 1) >= 0.1)
    opti.minimize(x + np.log(x - 1) ** 2)
    assert opti.solve_multistart(n_starts=5, spread=2, verbose=False)
    assert capfd.readouterr() == ("", "")


if __name__ == "__main__":
    pytest.main([__file__])
