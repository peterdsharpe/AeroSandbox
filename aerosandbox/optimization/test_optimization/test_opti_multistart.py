import sys
import warnings

import numpy as onp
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
    assert opti.value(opti.x, opti.initial()) == pytest.approx([1, 1])
    sols_again = opti.solve_multistart(spread=3, verbose=False)
    assert [sol(x) for sol in sols_again] == [sol(x) for sol in sols]

    # The result can be called, as a sweep's, and takes the keywords of `solve()`, also in the old way, with a warning
    assert onp.array_equal(sols(x), [sol(x) for sol in sols])
    by_name = sols({"x": x, "xy": (x, y)})  # As `sol()` gives them, with an array for each
    assert onp.array_equal(by_name["xy"][1], [sol(y) for sol in sols]) and onp.array_equal(by_name["x"], sols(x))
    with pytest.warns(DeprecationWarning, match="solve_kwargs") as caught:
        old = opti.solve_multistart(spread=3, verbose=False, solve_kwargs={"max_iter": 100})
    assert caught[0].filename == __file__
    assert onp.array_equal(old(x), opti.solve_multistart(spread=3, verbose=False, max_iter=100)(x))
    with pytest.raises(TypeError, match="`max_iter` given both"), pytest.warns(DeprecationWarning):
        opti.solve_multistart(verbose=False, max_iter=100, solve_kwargs={"max_iter": 100})


def test_multistart_hock_schittkowski():
    """
    Two problems with worse local optima.

    Source: W. Hock and K. Schittkowski, "Test Examples for Nonlinear Programming Codes", 1981, problems 16 and 33.
    """
    opti = asb.Opti()
    x1 = opti.variable(init_guess=-2, lower=-0.5, upper=0.5)
    x2 = opti.variable(init_guess=1, upper=1)
    opti.subject_to([x1 + x2**2 >= 0, x1**2 + x2 >= 0])
    opti.minimize(100 * (x2 - x1**2) ** 2 + (1 - x1) ** 2)
    assert opti.solve(verbose=False)(opti.f) > 20
    best = opti.solve_multistart(spread=3, verbose=False)[0]
    assert best(opti.f) == pytest.approx(0.25, rel=1e-6)

    opti = asb.Opti()
    x1, x2, x3 = (opti.variable(init_guess=v, lower=0) for v in (0, 0, 3))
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
@pytest.mark.parametrize("size", [1e-6, 1e4])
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
    with pytest.raises(RuntimeError, match="failed from each of the 3"):
        opti.solve_multistart(n_starts=3, on_failure="last")  # Where they ended is infeasible: nothing to return
    assert opti.value(x, opti.initial()) == 1


def test_multistart_returns_feasible_points_if_no_solve_converged():
    """
    With `on_failure="best"`, solves that all stop short, as Feather's L-BFGS runs, still give where they ended, flagged
    as no optimum, as `solve()` and `solve_sweep()` do, with one warning in all. It raised, though each had a point.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=-1.2)
    y = opti.variable(init_guess=1.0)
    opti.subject_to(x**2 + y**2 <= 10)  # Loose
    opti.minimize((1 - x) ** 2 + 100 * (y - x**2) ** 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sols = opti.solve_multistart(n_starts=3, max_iter=3, on_failure="best", verbose=False)
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert len(messages) == 1 and messages[0].startswith("The solve failed from each of the 3 initial guesses")
    assert [run["status"] for run in sols.runs] == ["iteration_limit"] * 3
    assert sols and not any(sol.success for sol in sols)
    assert all(run["violation"] <= 1e-4 for run in sols.runs)
    objectives = [sol.objective for sol in sols]
    assert objectives == sorted(objectives) and objectives[0] == min(run["objective"] for run in sols.runs)
    assert opti.value(x) == sols[0](x) and sols(x).shape == (len(sols),)
    assert str(sols).startswith("None of 3 solves converged.")

    with pytest.raises(RuntimeError, match="failed from each of the 3"):  # As by default
        opti.solve_multistart(n_starts=3, max_iter=3, verbose=False)


def test_multistart_prints_nothing(capfd):
    """CasADi used to print a warning each time that the solver tried a point where the model is NaN."""
    opti = asb.Opti()
    x = opti.variable(init_guess=5)
    opti.subject_to(np.sqrt(x - 1) >= 0.1)
    opti.minimize(x + np.log(x - 1) ** 2)
    assert opti.solve_multistart(n_starts=5, spread=2, verbose=False)
    assert capfd.readouterr() == ("", "")


def two_basins():
    """Minima at x = -2.03 (the best) and 1.97, with a hump between them at x = 0.03."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.minimize((x**2 - 4) ** 2 + x)
    return opti, x


def test_multistart_from_given_starts(tmp_path):
    """Starts of one's own: a solution, a checkpoint and initial guesses by variable. The result says what each did."""
    opti, x = two_basins()
    worse = opti.solve(verbose=False)
    assert worse(x) == pytest.approx(1.97, abs=0.01)
    opti.set_initial(x, -3)
    opti.solve(verbose=False, checkpoint=tmp_path / "start.npz")  # Where it ends: the best optimum
    opti.set_initial(x, 1)

    label = str(onp.load(tmp_path / "start.npz")["variables"][0])  # As in a record: "x (test_opti_multistart.py:142)"
    result = opti.solve_multistart(
        n_starts=0, starts=[worse, tmp_path / "start.npz", {x: -1.5}, {label: 3}], verbose=False
    )
    assert [sol(x) for sol in result] == pytest.approx([-2.03, 1.97], abs=0.01)
    assert result.counts == [2, 2]
    assert [run["start"] for run in result.runs] == ["given 1", "given 2", "given 3", "given 4"]
    assert [run["optimum"] for run in result.runs] == [1, 0, 0, 1]
    assert all(run["status"] == "converged" and run["success"] and run["error"] is None for run in result.runs)
    assert [run["objective"] for run in result.runs] == pytest.approx([result[i](opti.f) for i in (1, 0, 0, 1)])
    assert result.runs[0]["iterations"] == 0  # It starts at that optimum
    assert all(run["violation"] == 0 for run in result.runs)
    text = str(result)
    assert "4 of 4 solves converged, to 2 local optima" in text
    assert f"best {result[0](opti.f):.6g}, median " in text and f"worst {result[1](opti.f):.6g}." in text
    assert "given 2  converged" in text
    assert opti.initial()(x) == 1

    # The generated ones come after the initial guess and the given ones
    result = opti.solve_multistart(n_starts=3, starts=[{x: -2}], verbose=False)
    assert [run["start"] for run in result.runs] == ["initial guess", "given 1", "Sobol' 1", "Sobol' 2"]
    with pytest.raises(TypeError, match="A start is"):
        opti.solve_multistart(starts=[-2.0])
    with pytest.raises(ValueError, match="not a variable here"):
        opti.solve_multistart(starts=[{"y (nowhere.py:1)": 3}])
    with pytest.raises(ValueError, match="some start"):
        opti.solve_multistart(n_starts=0)


def test_multistart_starts_within_the_bounds():
    """
    By default, Sobol' points shift each variable by up to `spread` times its scale, its elements together. With
    `within_bounds`, they fill the box of a variable with both bounds, also in the logarithm of a log-transformed one,
    and keep a variable with one bound within it.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=0, lower=-1, upper=3, scale=1)
    y = opti.variable(init_guess=1, log_transform=True, lower=0.01, upper=100)
    z = opti.variable(init_guess=np.array([1, 2]), upper=2.5)
    opti.minimize(x**2 + np.log(y) ** 2 + np.sum((z - 1) ** 2))

    def get_starts(**kwargs):
        starts = []
        opti.solve_multistart(
            n_starts=64,
            spread=1,
            verbose=False,
            callback=lambda i: i == 0 and starts.append(opti.value([x, y, z])),
            **kwargs,
        )
        assert len(starts) == 64
        return (np.array([start[k] for start in starts]) for k in range(3))

    xs, ys, zs = get_starts()
    assert np.all(np.abs(xs) <= 1) and xs.min() < -0.9 and xs.max() > 0.9
    assert np.all(np.abs(np.log(ys)) <= 1) and np.log(ys).max() > 0.9
    assert zs[:, 1] - zs[:, 0] == pytest.approx(np.ones(64)) and zs[:, 1].max() > 3.4  # Not kept below 2.5

    xs, ys, zs = get_starts(within_bounds=True)
    assert np.all((-1 <= xs) & (xs <= 3)) and xs.min() < -0.9 and xs.max() > 2.9
    assert np.all((0.01 <= ys) & (ys <= 100)) and ys.min() < 0.02 and ys.max() > 50
    assert np.mean(np.log10(ys) < 0) == pytest.approx(0.5, abs=0.05)  # Uniform in the logarithm
    # Shifted by up to the scale, 1.5, both elements together, and not above the upper bound
    assert np.all(zs <= 2.5) and np.any(zs[:, 1] == 2.5) and zs[:, 0].min() < -0.4
    is_inside = zs[:, 1] < 2.5
    assert zs[is_inside, 1] - zs[is_inside, 0] == pytest.approx(np.ones(np.sum(is_inside)))


def test_multistart_tells_close_optima_apart():
    """
    Two optima 0.15% apart, both at a sharp minimum: the solver's tolerance tells them apart, which a fixed 0.1% of the
    value did not.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1, scale=1)
    opti.minimize(((x - 1) * (x - 1.0015)) ** 2 / 0.0015**4 + 0.1 * x)
    sols = opti.solve_multistart(spread=0.01, verbose=False)
    assert [sol(x) for sol in sols] == pytest.approx([1, 1.0015], abs=1e-4)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Without `build=`, processes are copies of this one (fork) on Linux only"
)
def test_multistart_in_processes():
    """Processes, each of which builds the solver once, give the solutions of one process."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    y = opti.variable(init_guess=0.5)
    opti.minimize((4 - 2.1 * x**2 + x**4 / 3) * x**2 + x * y + (-4 + 4 * y**2) * y**2)
    serial = opti.solve_multistart(spread=3, verbose=False)
    assert opti.value([x, y]) == serial[0]([x, y]) and opti.stats() is serial[0].stats()  # The point is the best
    parallel = opti.solve_multistart(spread=3, verbose=False, processes=3)
    assert opti.value([x, y]) == parallel[0]([x, y]) and opti.stats() is parallel[0].stats()
    assert len(parallel) == len(serial) == 6
    assert parallel.counts == serial.counts
    for one, other in zip(parallel, serial):
        assert one([x, y]) == pytest.approx(other([x, y]), abs=1e-10)
        assert one.iterations == other.iterations
        assert one(opti.f) == pytest.approx(other(opti.f), abs=1e-12)
    assert [run["iterations"] for run in parallel.runs] == [run["iterations"] for run in serial.runs]
    assert opti.initial()([x, y]) == [1, 0.5]


def test_multistart_counts_one_optimum_once_far_from_its_scale():
    """
    An optimum at x = 1000 of a variable of scale 1: IPOPT stops within a relative 1e-4 of it, and these copies are one
    optimum, which an absolute radius in units of the scale counted five times. (So flat is it that one more start
    stops at 999.75, 2.5e-4 away, with an objective 3e-8 higher, which counts as another.)
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1, lower=1e-3)
    opti.minimize(x / 1000 + 1000 / x)
    result = opti.solve_multistart(spread=3, verbose=False)
    at_1000 = [k for k, sol in enumerate(result) if sol(x) == pytest.approx(1000, rel=1e-4)]
    assert at_1000 == [0] and result.counts[0] >= 5


def make_camel() -> asb.Opti:
    """The six-hump camel function (see above), built anew in each process of `solve_multistart(build=...)`."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    y = opti.variable(init_guess=0.5)
    opti.minimize((4 - 2.1 * x**2 + x**4 / 3) * x**2 + x * y + (-4 + 4 * y**2) * y**2)
    return opti


def test_multistart_in_new_processes(monkeypatch):
    """With `build`, processes start anew (spawn, as on macOS and Windows), and give the solutions of one process."""
    opti = make_camel()
    serial = opti.solve_multistart(spread=3, verbose=False)
    spawned = opti.solve_multistart(spread=3, verbose=False, processes=2, build=make_camel)
    assert spawned.counts == serial.counts and len(spawned) == 6
    for one, other in zip(spawned, serial):
        assert one(opti.x) == pytest.approx(other(opti.x), abs=1e-10)
    # Elsewhere than on Linux, `fork` is not taken
    monkeypatch.setattr("sys.platform", "darwin")
    with pytest.raises(ValueError, match="Give `build=`"):
        opti.solve_multistart(spread=3, verbose=False, processes=2)


def test_multistart_from_rows_of_records(tmp_path):
    """A row of `asb.load_records()` is a start, as its record file is."""
    opti, x = two_basins()
    opti.set_initial(x, -3)
    opti.solve(verbose=False).save(tmp_path / "best.npz")
    opti.set_initial(x, 3)
    opti.solve(verbose=False).save(tmp_path / "worse.npz")
    opti.set_initial(x, 1)
    table = asb.load_records(tmp_path / "*.npz")
    result = opti.solve_multistart(n_starts=0, starts=[table.loc[0], table.loc[1], table.loc[0, "variables"]], verbose=False)
    assert [run["optimum"] for run in result.runs] == [0, 1, 0]
    assert all(run["iterations"] <= 1 for run in result.runs)  # Each at its optimum
    with pytest.raises(TypeError, match="Start 1 is of the type DataFrame"):
        opti.solve_multistart(n_starts=0, starts=[table])


def test_multistart_reports_a_start_where_the_model_is_nan():
    """IPOPT can't evaluate the model at this start: the run is failed, with the objective and violation of that point."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1)
    opti.subject_to(np.sqrt(x) >= 0.5)
    opti.minimize((x - 2) ** 2)
    result = opti.solve_multistart(n_starts=1, starts=[{x: -1}], verbose=False)
    good, bad = result.runs
    assert good["success"] and good["optimum"] == 0 and good["violation"] == 0
    assert (bad["status"], bad["return_status"]) == ("failed", "Invalid_Number_Detected") and not bad["success"] and bad["optimum"] is None
    assert bad["objective"] == pytest.approx(9) and bad["violation"] == np.inf
    assert "failed" in str(result)
