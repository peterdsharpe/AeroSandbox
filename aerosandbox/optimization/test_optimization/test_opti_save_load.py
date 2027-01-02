"""Saves solutions, and freezes variables of a later problem at their saved values."""

import datetime
import json
import subprocess

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


@pytest.fixture
def cache_filename(tmp_path):
    """The solution of a problem with a wing (a scalar and a vector), a tail, and a variable without a category"""
    filename = tmp_path / "cache.json"
    opti = asb.Opti(cache_filename=filename, save_to_cache_on_solve=True)
    span = opti.variable(init_guess=1, category="Wing")
    chord = opti.variable(init_guess=0, shape=3, category="Wing")
    tail = opti.variable(init_guess=1, category="Tail")
    other = opti.variable(init_guess=1)
    opti.minimize(
        (span - 1) ** 2
        + np.sum((chord - np.array([1, 2, 3])) ** 2)
        + (tail - 4) ** 2
        + (other - 5) ** 2
    )
    opti.solve(verbose=False)
    return filename


def test_saved_file(cache_filename):
    """A JSON file, with a list of values for each category, in the order of declaration"""
    expected = {"Wing": [1, [1, 2, 3]], "Tail": [4], "Uncategorized": [5]}
    saved = json.loads(cache_filename.read_text())
    assert list(saved) == list(expected)
    solution = asb.Opti(cache_filename=cache_filename)._get_solution_dict_from_cache()
    for category, values in expected.items():
        for value, saved_value, loaded_value in zip(
            values, saved[category], solution[category], strict=True
        ):
            assert saved_value == pytest.approx(value)
            assert loaded_value == pytest.approx(np.array(value))


def test_save_solution(tmp_path):
    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    opti.minimize((x - 1) ** 2)
    opti.solve(verbose=False)
    for method in (opti._save_solution, opti._get_solution_dict_from_cache):
        with pytest.raises(ValueError, match="cache_filename"):
            method()
    opti.cache_filename = tmp_path / "cache.json"
    assert opti._save_solution() == {"Uncategorized": [pytest.approx(1)]}
    assert opti.cache_filename.exists()
    # Its name in 4.6, from the class too
    with pytest.warns(DeprecationWarning, match=r"`Opti.get_solution_dict_from_cache` is now `Opti._get_solution_dict_from_cache`, which is not part of the API"):
        assert opti.get_solution_dict_from_cache() == {"Uncategorized": [pytest.approx(1)]}
    with pytest.warns(DeprecationWarning, match="`Opti.save_solution` is now"):
        assert asb.Opti.save_solution is asb.Opti._save_solution
    # A subclass that defines it: `solve()` calls the new name, so it would never run
    with pytest.raises(TypeError, match="Define `_save_solution` instead"):

        class MyOpti(asb.Opti):
            def save_solution(self):
                pass


@pytest.mark.parametrize(
    "categories, frozen",
    [
        (["Wing"], {"Wing"}),
        ("Wing", {"Wing"}),  # It used to look for the categories "W", "i", ...
        ("Wing Tail", set()),  # One category alone: it used to freeze those whose names are part of it, too
        (["Tail", "Uncategorized"], {"Tail", "Uncategorized"}),
        ("all", {"Wing", "Tail", "Uncategorized"}),
        ([], set()),
    ],
)
def test_frozen_variables_from_cache(cache_filename, categories, frozen):
    """These have their saved values, and the others are free: here, 9 is the best value for all."""
    opti = asb.Opti(
        cache_filename=cache_filename,
        freeze=categories,
        load_frozen_variables_from_cache=True,
    )
    span = opti.variable(init_guess=7, category="Wing")
    chord = opti.variable(init_guess=7, shape=3, category="Wing")
    tail = opti.variable(init_guess=7, category="Tail")
    other = opti.variable(init_guess=7)
    variables = [span, chord, tail, other]
    opti.minimize(sum(np.sum((v - 9) ** 2) for v in variables))
    sol = opti.solve(verbose=False)
    saved = [1, np.array([1, 2, 3]), 4, 5]
    for variable, category, value in zip(
        variables, ["Wing", "Wing", "Tail", "Uncategorized"], saved
    ):
        expected = value if category in frozen else 9 * np.ones(np.length(value))
        assert np.atleast_1d(sol(variable)) == pytest.approx(np.atleast_1d(expected))


def test_manually_frozen_variables_keep_their_value(cache_filename):
    """So does a value given to a solve, over the cache's (which used to win without a word)."""
    opti = asb.Opti(
        cache_filename=cache_filename,
        freeze=["Tail"],
        load_frozen_variables_from_cache=True,
    )
    tail = opti.variable(init_guess=3, category="Tail", freeze=True)
    x = opti.variable(init_guess=0)
    opti.minimize((x - tail) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(3)

    opti = asb.Opti(cache_filename=cache_filename, freeze=["Tail"], load_frozen_variables_from_cache=True)
    tail = opti.variable(init_guess=3, category="Tail")
    x = opti.variable(init_guess=0)
    opti.minimize((x - tail) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(4)  # The cache's
    assert opti.solve({tail: 6}, verbose=False)(x) == pytest.approx(6)


@pytest.mark.parametrize(
    "category, lengths, message",
    [
        ("Wing", [1], "new variables have been"),
        ("Wing", [1, 4], "length .* has changed"),
        ("Rudder", [1], 'no variables of the category "Rudder"'),
    ],
)
def test_problem_that_does_not_fit_the_cache(
    cache_filename, category, lengths, message
):
    opti = asb.Opti(
        cache_filename=cache_filename,
        freeze=[category],
        load_frozen_variables_from_cache=True,
    )
    for n in lengths:
        opti.variable(init_guess=1, shape=n, category=category)
    opti.minimize(opti.variable(init_guess=1) ** 2)
    with pytest.raises(RuntimeError, match=message):
        opti.solve(verbose=False)


def test_freeze_style_float_cannot_load(cache_filename):
    """This used to raise an unclear AttributeError."""
    opti = asb.Opti(
        cache_filename=cache_filename,
        freeze=["Tail"],
        load_frozen_variables_from_cache=True,
        freeze_style="float",
    )
    tail = opti.variable(init_guess=0, category="Tail")
    opti.minimize((opti.variable(init_guess=0) - tail) ** 2)
    with pytest.raises(RuntimeError, match="freeze_style"):
        opti.solve(verbose=False)


def test_bounds_of_variables_from_cache(tmp_path):
    """Bounds should be checked for the values from the cache, not for the initial guess that these replace."""

    def solve(cache_filename, init_guess, upper=None, **kwargs):
        opti = asb.Opti(cache_filename=cache_filename, **kwargs)
        x = opti.variable(init_guess=init_guess, category="A", upper=upper)
        y = opti.variable(init_guess=1)
        opti.minimize((x - 2) ** 2 + (y - x) ** 2)
        return opti.solve(verbose=False)(y)

    cache_filename = tmp_path / "cache.json"
    solve(cache_filename, init_guess=1, save_to_cache_on_solve=True)

    load = {
        "freeze": ["A"],
        "load_frozen_variables_from_cache": True,
    }
    assert solve(cache_filename, 9, upper=5, **load) == pytest.approx(2)
    with pytest.raises(RuntimeError, match="upper bound"):
        solve(cache_filename, 1, upper=1.5, **load)


def test_cache_only_has_solutions(tmp_path):
    """The last point of a failed solve should not overwrite the cache."""
    opti = asb.Opti(cache_filename=tmp_path / "cache.json", save_to_cache_on_solve=True)
    x = opti.variable(init_guess=1)
    x_min = opti.parameter(2)
    opti.subject_to([x >= x_min, x <= 3])
    opti.minimize(x)
    opti.solve(verbose=False)
    with pytest.warns(UserWarning, match="Optimization failed"):
        opti.solve({x_min: 4}, verbose=False, on_failure="last")
    ((cached_x,),) = opti._get_solution_dict_from_cache().values()
    assert cached_x == pytest.approx(2)


def test_cache_with_unused_variable(tmp_path):
    """This used to raise an error after the solve, so that the solution was lost."""
    opti = asb.Opti(cache_filename=tmp_path / "cache.json", save_to_cache_on_solve=True)
    x = opti.variable(init_guess=1)
    opti.variable(init_guess=7)
    opti.minimize((x - 3) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(3)
    assert opti._get_solution_dict_from_cache()["Uncategorized"] == pytest.approx([3, 7])


@pytest.mark.parametrize("size", [1e-3, 1, 1e4])
def test_active_constraints_of_vectors_from_cache(tmp_path, size):
    """
    The solver leaves constraints violated by about 1e-8 at their limits. A solution from the cache should pass, also if
    only some elements of a constraint are at their limits.
    """

    def solve(**kwargs):
        opti = asb.Opti(cache_filename=tmp_path / "cache.json", **kwargs)
        chord = opti.variable(
            init_guess=size * np.array([3, 2, 1]),
            lower=0.5 * size,
            category="wing",
        )
        x = opti.variable(init_guess=1)
        opti.subject_to(
            [
                np.diff(chord) <= 0,
                (size / chord) ** 2 <= np.array([4, 2, 4]),
                chord[0] <= 2 * size,
            ]
        )
        opti.minimize(
            np.sum((chord / size - np.array([1, 5, 0])) ** 2) + (x - chord[1]) ** 2
        )
        return opti.solve(verbose=False)([chord, x])

    chord, x = solve(save_to_cache_on_solve=True)
    assert chord / size == pytest.approx([2, 2, 0.5], abs=1e-3)
    loaded_chord, loaded_x = solve(
        freeze=["wing"], load_frozen_variables_from_cache=True
    )
    assert np.all(loaded_chord == chord)
    assert loaded_x == pytest.approx(x)


def test_active_constraints_of_large_numbers_from_cache(tmp_path):
    """
    A constraint between large numbers, such as weights in newtons, is violated by more than 1e-8 in a solution, since
    the solver scales it down.
    """

    def solve(weight, **kwargs):
        opti = asb.Opti(cache_filename=tmp_path / "cache.json", **kwargs)
        eta = np.linspace(0, 1, 15)

        def get_lift(radius):
            return weight * (radius**2 + 0.1 * np.sin(6 * eta) * np.exp(radius))

        radius = opti.variable(init_guess=np.ones(15), category="wing")
        lift = opti.variable(init_guess=get_lift(np.ones(15)), category="wing")
        x = opti.variable(init_guess=1)
        opti.subject_to([lift - get_lift(radius) == 0, radius >= 0.2])
        opti.minimize(
            np.sum((lift / weight - np.linspace(3, 1, 15)) ** 2) + (x - radius[0]) ** 2
        )
        sol = opti.solve(verbose=False)
        return sol(x), np.max(np.abs(sol(lift - get_lift(radius))))

    violations = []
    for weight in 10 ** np.linspace(6, 8, 5):
        x, violation = solve(weight, save_to_cache_on_solve=True)
        violations.append(violation)
        x_loaded, _ = solve(
            weight,
            freeze=["wing"],
            load_frozen_variables_from_cache=True,
        )
        assert x_loaded == pytest.approx(x)
    assert np.max(violations) > 2e-6  # Otherwise, this tests nothing


def make_record_problem(climb=3.0):
    """span = max(climb, 2), chord = [1, 2, 3], so the objective is (climb - 2)², for climb >= 2"""
    opti = asb.Opti()
    span = opti.variable(init_guess=1.0, category="Wing")
    chord = opti.variable(init_guess=np.ones(3))
    opti.subject_to(span >= climb)
    opti.minimize((span - 2) ** 2 + np.sum((chord - np.array([1.0, 2.0, 3.0])) ** 2))
    return opti, span, chord


def test_records(tmp_path):
    """A record of each run, read into one table, a row each: run, inputs, solver's stats, outputs and variables."""
    line = make_record_problem.__code__.co_firstlineno
    span_key = f"span (test_opti_save_load.py:{line + 3})"
    chord_key = f"chord (test_opti_save_load.py:{line + 4})"
    paths, sols = [], []
    for climb in (3.0, 4.0):
        opti, span, chord = make_record_problem(climb)
        sols.append(opti.solve(verbose=False))
        paths.append(tmp_path / f"climb_{climb}.npz")
        sols[-1].save(
            paths[-1],
            inputs={"climb": onp.float64(climb), "start": tmp_path / "base.npz", "settings": {"tolerance": 1e-8, "seeds": [1, 2]}},  # fmt: skip
            outputs={"area": span * np.mean(chord), "chord": chord},
        )
    assert sorted(tmp_path.iterdir()) == paths  # No temporary file is left

    with onp.load(paths[0]) as file:  # A checkpoint, and the record
        assert file["variables"].tolist() == [span_key, chord_key]
        assert int(file["iteration"]) == sols[0].iterations
        record = json.loads(str(file["record"]))
    assert record["categories"] == {span_key: "Wing"}
    assert record["outputs"] == ["area", "chord"]

    table = asb.load_records(str(tmp_path / "climb_*.npz"))
    assert table.columns.names == ["group", "name"]
    assert list(dict.fromkeys(table.columns.get_level_values(0))) == ["run", "inputs", "stats", "outputs", "variables", "binding", "sensitivity_per_step"]
    assert table["run", "path"].tolist() == [str(path) for path in paths]
    assert table["run", "aerosandbox"].tolist() == [asb.__version__] * 2
    for time in table["run", "time"]:
        assert abs(datetime.datetime.now(datetime.UTC) - datetime.datetime.fromisoformat(time)).total_seconds() < 600
    assert table["inputs", "climb"].tolist() == [3.0, 4.0]
    assert table["inputs", "start"].tolist() == [str(tmp_path / "base.npz")] * 2
    assert table["inputs", "settings.tolerance"].tolist() == [1e-8] * 2
    assert table.loc[0, ("inputs", "settings.seeds")] == [1, 2]
    stats = table["stats"]
    assert stats["success"].tolist() == [True, True]
    assert stats["status"].tolist() == ["converged"] * 2 and stats["return_status"].tolist() == ["Solve_Succeeded"] * 2
    assert stats["iterations"].tolist() == [sol.iterations for sol in sols]
    assert stats["best_iteration"].isna().all()
    assert (stats["wall_time"] > 0).all() and (stats["cpu_time"] >= 0).all()  # Windows counts it in 15.6 ms steps
    assert stats["wall_time"].tolist() == [sol.stats()["wall_time"] for sol in sols]
    assert stats["objective"].tolist() == pytest.approx([1, 4], rel=1e-7)
    assert (stats["violation"] < 1e-7).all()
    assert table["outputs", "area"].tolist() == pytest.approx([3 * 2, 4 * 2], rel=1e-7)
    assert onp.allclose(table.loc[1, ("outputs", "chord")], [1, 2, 3])
    assert list(table["variables"].columns) == [span_key, chord_key]
    assert table["variables", span_key].tolist() == pytest.approx([3, 4], rel=1e-7)


def test_a_record_is_a_start(tmp_path):
    """As its file, with the duals, bit for bit, or by label: a row of the table as it is, or a dictionary.
    Its file is "run.npz", also by the name "run", as `numpy.savez()` adds ".npz" (else `load_records("*.npz")` misses it)."""
    opti, span, chord = make_record_problem()
    sol = opti.solve(verbose=False)
    path = tmp_path / "run"
    sol.save(path)
    assert [file.name for file in tmp_path.iterdir()] == ["run.npz"]
    another = asb.Opti()  # Of another problem, so that the table has a variable that this record has not
    z = another.variable(init_guess=2.0)
    another.minimize(z**2)
    another.solve(verbose=False).save(tmp_path / "another.npz")
    table = asb.load_records([path, tmp_path / "another.npz"])
    assert table["variables"].isna().values.tolist() == [[False, False, True], [True, True, False]]
    row = table.loc[0, "variables"].dropna().to_dict()
    other, *_ = make_record_problem()
    other.set_initial(table.loc[0])  # The row as it is
    assert other.initial()(other.x) == pytest.approx(sol(opti.x), rel=1e-15)
    (tmp_path / "run").write_bytes((tmp_path / "another.npz").read_bytes())  # A file by the name, as saved before
    other, *_ = make_record_problem()  # ".npz" was added: the one saved with it is read
    other.set_initial(path, initialize_duals=True)
    assert onp.array_equal(other.initial()(other.x), sol(opti.x))
    assert onp.array_equal(other.initial()(other.lam_g), sol(opti.lam_g))
    other, *_ = make_record_problem()
    other.set_initial(row)
    assert other.initial()(other.x) == pytest.approx(sol(opti.x), rel=1e-15)
    with pytest.raises(ValueError, match="no duals"):
        other.set_initial(row, initialize_duals=True)
    with pytest.raises(ValueError, match="does not fit"):
        other.set_initial({"span (design.py:1)": 1.0})


def test_a_start_before_the_build_is_for_the_variables_made_after_it(tmp_path):
    """
    `set_initial(start)` before the variables are made raised an error. The variables that exist take theirs as after
    the build, duals included; each one made later takes its guess as it is made, by its label (by its count for one
    made again), in the solver's very numbers, a scope fitted as from a record; the duals of the constraints made since
    come at the solve. A frozen variable keeps its value, a value of 0 or less of a log-transformed one is not known, a
    guess that you set stands, and where nothing fits, each solve raises.
    """

    def build(opti, speed=1.0):
        span = opti.variable(init_guess=1.0)
        with opti.named("case", speed=speed):
            chord = opti.variable(init_guess=np.ones(3), log_transform=True, name="chord")
        opti.subject_to(span >= 3 * chord[0])
        opti.minimize((span - 2) ** 2 + np.sum((chord - np.array([1.0, 2.0, 3.0])) ** 2))
        return span, chord

    opti = asb.Opti()
    span, chord = build(opti)
    sol = opti.solve(verbose=False)
    path = tmp_path / "run.npz"
    sol.save(path)

    new = asb.Opti()
    new.set_initial(sol, initialize_duals=True)
    build(new)
    assert new.initial()(new.x) == pytest.approx(sol(opti.x), rel=1e-12)  # So the same scales, too
    new.solve(verbose=False)
    assert new.initial()(new.lam_g) == pytest.approx(sol(opti.lam_g), rel=1e-12)

    new = asb.Opti()
    new.set_initial(path)
    with new.named("case", speed=1.0):  # Of the label of one in the start
        frozen = new.variable(init_guess=5.0, shape=3, freeze=True, name="chord")
    new_span, new_chord = build(new, speed=1.5)
    start = new.initial()
    assert onp.all(start(frozen) == 5.0) and start(new_span) == pytest.approx(sol(span), rel=1e-12)
    assert start(new_chord) == pytest.approx(sol(chord), rel=1e-12)
    new = asb.Opti()
    new.set_initial({"case[speed=1.0]/chord": [-1.0, 2.5, 3.5]})
    _, logged = build(new)
    assert new.initial()(logged) == pytest.approx([1.0, 2.5, 3.5])
    with pytest.raises(ValueError, match=r"log-transformed variable case\[speed=1.0\]/chord \(.*\) must be positive, not -1"):
        new.set_initial(logged, [-1.0, 2.5, 3.5])  # (It gave a guess of NaN)

    ### Two without a name, of the same code in one file, after their lines moved: by their count
    def pair(opti):
        x = opti.variable(init_guess=0.0)
        opti.subject_to(x == 1)
        first = x
        x = opti.variable(init_guess=0.0)
        opti.subject_to(x == 2)
        opti.minimize((first - x) ** 2)
        return first, x

    def pair_edited(opti):  # The same, on other lines
        x = opti.variable(init_guess=0.0)
        opti.subject_to(x == 1)
        first = x
        x = opti.variable(init_guess=0.0)
        opti.subject_to(x == 2)
        opti.minimize((first - x) ** 2)
        return first, x

    one = asb.Opti()
    pair_variables = pair(one)
    pair_sol = one.solve(verbose=False)
    edited = asb.Opti()
    edited.set_initial(pair_sol, initialize_duals=True)
    assert [edited.initial()(x) for x in pair_edited(edited)] == pytest.approx([pair_sol(x) for x in pair_variables], rel=1e-12)
    edited.solve(verbose=False)
    assert edited.initial()(edited.lam_g) == pytest.approx(pair_sol(one.lam_g), rel=1e-12)

    ### In the middle of a build: as after it for what exists, then for the rest
    def build_in_two(opti, start=None):
        x = opti.variable(init_guess=0.5, name="x")
        opti.subject_to(x >= 1, name="c1")
        if start is not None:
            opti.set_initial(start, initialize_duals=True)
        y = opti.variable(init_guess=0.5, name="y")
        opti.subject_to(y >= 2 * x, name="c2")
        opti.minimize(x**2 + y**2)
        return y

    first = asb.Opti()
    y = build_in_two(first)
    first_sol = first.solve(verbose=False)
    first_sol.save(tmp_path / "two.npz")
    for start in (first_sol, tmp_path / "two.npz"):
        second = asb.Opti()
        y_again = build_in_two(second, start)
        assert second.initial()(y_again) == pytest.approx(first_sol(y), rel=1e-12)
        second.solve(verbose=False)
        assert second.initial()(second.lam_g) == pytest.approx(first_sol(first.lam_g), rel=1e-12)

    ### A label made once more here: the first takes its start by its count; what you set stands
    def build_alphas(opti, n):
        design = opti.variable(init_guess=0.0, name="design")
        opti.subject_to(design == 3)
        alphas = [opti.variable(init_guess=0.0, name="alpha") for _ in range(n)]  # As of unscoped trims
        opti.subject_to([alpha == design + i for i, alpha in enumerate(alphas)])
        opti.minimize(sum(alpha**2 for alpha in alphas))
        return alphas

    one = asb.Opti()
    build_alphas(one, 1)
    one_sol = one.solve(verbose=False)
    two = asb.Opti()
    two.set_initial(one_sol)
    alphas = build_alphas(two, 2)
    assert [two.initial()(alpha) for alpha in alphas] == pytest.approx([3.0, 0.0])
    two.set_initial(alphas[1], 2.5)
    two.solve(verbose=False)
    assert [two.initial()(alpha) for alpha in alphas] == pytest.approx([3.0, 2.5])

    ### After the build, a label made more than once here fits nothing, as before; nor does a start of another problem
    twice = asb.Opti()
    with twice.named("case", speed=1.5):
        chords = [twice.variable(init_guess=np.ones(3), name="chord") for _ in range(2)]
    twice.minimize(np.sum((chords[0] - chords[1]) ** 2))
    with pytest.raises(ValueError, match="does not fit"):
        twice.set_initial(path)
    new = asb.Opti()
    new.set_initial(sol)
    z = new.variable(init_guess=1.0)
    new.minimize(z**2)
    for _ in range(2):  # The start stays after the error
        with pytest.raises(ValueError, match="does not fit"):
            new.solve(verbose=False)
    with pytest.raises(ValueError, match="does not fit"):
        new.set_initial(sol)


def test_a_record_that_cannot_replace_its_file(tmp_path, monkeypatch):
    """As on Windows, while another program has the file open: the error, the old file, and no temporary one"""
    import os

    opti, *_ = make_record_problem()
    sol = opti.solve(verbose=False)
    path = tmp_path / "run.npz"
    opti.initial().save(path)

    def locked(*args, **kwargs):
        raise PermissionError("[WinError 5] Access is denied")

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(PermissionError, match="Access is denied"):
        sol.save(path)
    assert list(tmp_path.iterdir()) == [path]
    assert asb.load_records(path)["stats", "objective"].tolist() == [6]  # The initial guess's


def test_records_of_failures_and_of_other_outputs(tmp_path):
    """A failed run has a record too; a value that a record has not is missing; what is no record is an error"""
    opti, span, chord = make_record_problem()
    with pytest.warns(UserWarning, match="Optimization failed"):
        failed = opti.solve(verbose=False, max_iter=1, on_failure="last")
    failed.save(tmp_path / "a.npz", outputs={"area": span * np.mean(chord)})
    opti.initial().save(tmp_path / "b.npz", outputs={"chord": chord})  # No solve, no solver's stats
    table = asb.load_records([tmp_path / "a.npz", tmp_path / "b.npz"])
    groups = list(table.columns.get_level_values(0))  # Together, also where records have other names
    assert groups == sorted(groups, key=["run", "stats", "outputs", "variables", "binding", "sensitivity_per_step"].index)
    assert not table["stats", "success"][0] and table["stats"].loc[1, ["success", "status", "iterations"]].isna().all()
    assert table["stats", "iterations"].tolist()[0] == 1
    assert table["stats", "status"][0] == "iteration_limit" and table["stats", "return_status"][0] == "Maximum_Iterations_Exceeded"
    assert table["stats", "objective"].tolist() == pytest.approx([failed(opti.f), 1 + 1 + 0 + 4])
    assert table["stats", "violation"][1] == pytest.approx(2)  # span = 1 against 3
    assert table["outputs"].isna().values.tolist() == [[False, True], [True, False]]
    assert onp.allclose(table["outputs", "chord"][1], [1, 1, 1])

    with pytest.raises(TypeError, match="JSON"):
        failed.save(tmp_path / "c.npz", inputs={"model": object()})
    assert not (tmp_path / "c.npz").exists()
    with pytest.raises(FileNotFoundError, match="No file"):
        asb.load_records(tmp_path / "*.json")
    opti.solve(verbose=False, checkpoint=tmp_path / "checkpoint.npz")
    with pytest.raises(ValueError, match="not a record"):
        asb.load_records(tmp_path / "checkpoint.npz")
    opti.subject_to(chord >= 0)
    with pytest.raises(ValueError, match="save each solution before"):
        failed.save(tmp_path / "d.npz")


def test_a_record_names_the_commit(tmp_path, monkeypatch):
    """Of the repository of the script (whose path may have spaces), with whether its files changed; None outside one"""
    from aerosandbox.optimization import opti as opti_module

    repository = tmp_path / "my study"  # A space in the path
    repository.mkdir()
    (repository / "design.py").write_text("span = 3\n")

    def git(*arguments):
        command = ["git", "-c", "user.name=A", "-c", "user.email=a@example.com", *arguments]
        return subprocess.run(command, cwd=repository, check=True, capture_output=True, text=True).stdout.strip()

    git("init")
    git("add", "design.py")
    git("commit", "-m", "A study")
    opti, *_ = make_record_problem()
    sol = opti.solve(verbose=False)
    monkeypatch.setattr(opti_module, "_script_folder", lambda: repository)
    sol.save(tmp_path / "1.npz")
    (repository / "design.py").write_text("span = 4\n")
    sol.save(tmp_path / "2.npz")
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.setattr(opti_module, "_script_folder", lambda: tmp_path / "elsewhere")
    sol.save(tmp_path / "3.npz")
    table = asb.load_records(str(tmp_path / "*.npz"))
    commit = git("rev-parse", "HEAD")
    assert table["run", "commit"][:2].tolist() == [commit, commit]
    assert table["run", "uncommitted_changes"][:2].tolist() == [False, True]
    assert table["run"].loc[2, ["commit", "uncommitted_changes"]].isna().all()


def test_records_keep_their_reports(tmp_path):
    """
    A record has each limit's sensitivity and whether it binds, and the objective's terms; with `reports=True`, the reports,
    which `load_records()` gives back as they printed, without the model. Two runs show which limits changed.
    """
    sols = []
    for width_max in (1.5, 3.0):
        opti = asb.Opti()
        w = opti.variable(init_guess=1, lower=0.1, name="width")
        h = opti.variable(init_guess=1, lower=0.1)
        opti.minimize({"width": w, "height": h})
        opti.subject_to(w * h >= 4, name="area", source="physics")
        opti.subject_to(w <= width_max, name="widest sheet", scale=0.1, why="sold up to it", source="stock")
        opti.subject_to(h <= 10 * w, name="height")  # Loose
        # Log-transformed, with a bound on one side and on two (loose)
        thickness = opti.variable(init_guess=1, upper=5, log_transform=True, name="thickness")
        depth = opti.variable(init_guess=1, lower=0.2, upper=50, log_transform=True, name="depth")
        opti.subject_to([thickness == w, depth == h])
        sols.append((opti.solve(verbose=False), w))
        sols[-1][0].save(tmp_path / f"{width_max}.npz", reports=width_max == 1.5)

    with onp.load(tmp_path / "1.5.npz") as file:
        record = json.loads(str(file["record"]))
    sheet = next(limit for limit in record["limits"] if limit["name"] == "widest sheet")
    assert (sheet["source"], sheet["why"], sheet["kind"], sheet["binding"]) == ("stock", "sold up to it", "constraint", True)
    assert sheet["sensitivity_per_step"] == pytest.approx((4 / 1.5**2 - 1) * 0.1, rel=1e-6) and sheet["step"] == pytest.approx(0.1)
    # Each limit's bounds as written, in numbers (none where both sides have variables), and its scale as given
    limits = {limit["name"]: limit for limit in record["limits"]}
    assert [sheet[key] for key in ("lower", "upper", "scale")] == [None, 1.5, 0.1]  # Exactly, not 1.5 / 0.1 * 0.1
    assert [limits["area"][key] for key in ("lower", "upper", "scale")] == [4, None, None]
    assert [limits["height"][key] for key in ("lower", "upper")] == [None, None]  # `h <= 10 * w`

    def bounds(name):
        limit = next(limit for key, limit in limits.items() if key.startswith(name))
        return [limit["lower"], limit["upper"]]

    assert bounds("width (lower bound)") == [0.1, None]
    # As written, not exp(log(5)), and none on the other side, where the solver's is exp(-inf) = 0
    assert bounds("thickness (upper bound)") == [None, 5]
    assert [bounds("depth (lower bound)"), bounds("depth (upper bound)")] == [[0.2, None], [None, 50]]
    assert record["terms"] == pytest.approx({"width": 1.5, "height": 8 / 3})

    table = asb.load_records(str(tmp_path / "*.npz"))
    assert list(dict.fromkeys(table.columns.get_level_values(0)))[-4:] == ["objective", "binding", "sensitivity_per_step", "reports"]
    binding = table["binding"]
    assert list(binding.loc[:, binding.nunique() > 1].columns) == ["widest sheet"]  # The area binds in both
    assert binding["widest sheet"].tolist() == [True, False]
    assert table["sensitivity_per_step", "widest sheet"].tolist() == pytest.approx([sheet["sensitivity_per_step"], 0], abs=1e-6)
    assert table.loc[1, ("objective", "width")] == pytest.approx(2)

    reports, (live, w) = table.loc[0, "reports"], sols[0]
    assert str(reports["requirements"]) == str(live.requirements())
    assert str(reports["sensitivity"]) == str(live.sensitivity_report())
    assert str(reports["validity"]) == str(live.validity_report())
    assert str(reports["explain"]["width"]) == str(live.explain(w))
    assert reports["sensitivity"]["constraints"][0]["constraint"] == "widest sheet"
    assert {row["name"]: row["why"] for row in reports["requirements"]}["widest sheet"] == "sold up to it"
    assert table["reports"].loc[1].isna().all()  # Saved without them


def test_reports_are_kept_with_their_solution(tmp_path, monkeypatch):
    """The last report of each method is kept, with its arguments, so that `save(reports=True)` makes none of them again."""
    opti = asb.Opti()
    w = opti.variable(init_guess=1, lower=0.1, name="width")
    h = opti.variable(init_guess=1, lower=0.1)
    opti.minimize(w + h)
    opti.subject_to(w * h >= 4, name="area")
    sol = opti.solve(verbose=False)
    # Of other arguments, another report, which replaces it: a loop over `of=` keeps one
    first = sol.sensitivity_report()
    results = [w * 1.0, w * 2.0]
    of = [sol.sensitivity_report(of=[r]) for r in results]
    assert first is not of[0] and "of" in of[0] and sol.sensitivity_report(of=[results[1]]) is of[1]
    assert sol.sensitivity_report() is not first and len(sol._kept_reports) == 1
    assert sol.requirements(feasibility_tolerance=1e-2) is not sol.requirements() and sol.explain(h) is not sol.explain(w)
    reports = [sol.requirements(), sol.sensitivity_report(), sol.validity_report(), sol.explain(w)]
    asked = [sol.requirements(), sol.sensitivity_report(), sol.validity_report(), sol.explain(w)]
    assert all(a is b for a, b in zip(asked, reports))
    # What the reports need of the point, the constraints there and their Jacobian, is computed once for all of them
    computed, at_this_point = [], asb.OptiSol._at_this_point
    monkeypatch.setattr(asb.OptiSol, "_at_this_point",
                        lambda self, name, get: at_this_point(self, name, lambda: computed.append(name) or get()))  # fmt: skip
    fresh = opti.solve(verbose=False)
    computed.clear()
    assert repr(fresh.explain(h)) == repr(sol.explain(h)) and repr(fresh.explain(w)) == repr(reports[3])
    fresh.requirements()
    assert computed.count("jacobian") == 1 and computed.count("constraints") <= 1

    def again(*args, **kwargs):
        raise AssertionError("made again")

    limits, calls = asb.OptiSol._limits, []
    monkeypatch.setattr(asb.OptiSol, "_limits", lambda self, problem: calls.append(1) or limits(self, problem))
    monkeypatch.setattr(asb.OptiSol, "_requirement_rows", again)
    monkeypatch.setattr("aerosandbox.modeling.validity._validity_report", again)
    sol.save(tmp_path / "run.npz", reports=True)
    assert len(calls) == 1  # The record's own limits; the sensitivity report's were kept
    with onp.load(tmp_path / "run.npz") as file:
        saved = json.loads(str(file["record"]))["reports"]
    assert saved["requirements"]["text"] == repr(reports[0]) and saved["validity"]["text"] == repr(reports[2])
    assert saved["explain"]["width"]["text"] == repr(reports[3]) and "error" not in saved["sensitivity"]


def test_records_key_each_unnamed_limit_by_its_code_and_location(tmp_path):
    """Two limits of the same code on two lines, of which one binds, are two columns, as variables are; a named one is its name."""
    opti = asb.Opti()
    x = opti.variable(init_guess=onp.zeros(3))
    opti.minimize(-x[2] + onp.sum(x[:2] ** 2))
    lim = 0.2
    opti.subject_to(x[2] <= lim)
    lim = 0.5
    opti.subject_to(x[2] <= lim)
    opti.subject_to(x[0] >= 1, name="floor")
    opti.solve(verbose=False).save(tmp_path / "a.npz")
    binding = asb.load_records(tmp_path / "a.npz")["binding"]
    same_code = sorted((c for c in binding.columns if c.startswith("x[2] <= lim (test_opti_save_load.py:")), key=lambda c: int(c.rsplit(":", 1)[1].rstrip(")")))
    assert [binding.loc[0, c] for c in same_code] == [True, False]
    assert binding.loc[0, "floor"]


def test_files_go_into_folders_that_are_made_where_missing(tmp_path, monkeypatch):
    """
    `sol.save("runs/v3.npz")` on a first run makes "runs", and so do checkpoints and the other files by a path. A path
    with "~" is in the home folder, for what writes and what reads AeroSandbox's files, and makes no folder "~".
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)
    opti.minimize((x - 2) ** 2)
    sol = opti.solve(verbose=False, checkpoint=tmp_path / "checkpoints" / "run.npz")
    sol.save(tmp_path / "runs" / "v3.npz")
    assert (tmp_path / "runs" / "v3.npz").is_file() and (tmp_path / "checkpoints" / "run.npz").is_file()
    asb.Airfoil("naca2412").write_dat(tmp_path / "airfoils" / "naca2412.dat")
    asb.MassProperties(mass=1.0).export_AVL_mass_file(tmp_path / "avl" / "plane.mass")
    assert (tmp_path / "airfoils" / "naca2412.dat").is_file() and (tmp_path / "avl" / "plane.mass").is_file()

    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # (On Windows)
    monkeypatch.chdir(tmp_path)
    sol.save("~/runs/v4.npz")
    opti.solve(verbose=False, checkpoint="~/checkpoints/run.npz")
    assert (home / "runs" / "v4.npz").is_file() and (home / "checkpoints" / "run.npz").is_file()
    assert asb.load_records("~/runs/*.npz")["run", "path"].tolist() == [str(home / "runs" / "v4.npz")]
    opti.set_initial("~/checkpoints/run.npz")
    asb.Airfoil("naca2412").write_dat("~/airfoils/naca2412.dat")
    assert asb.Airfoil("mine", coordinates="~/airfoils/naca2412.dat").coordinates.shape[0] > 10
    asb.MassProperties(mass=2.0).export_AVL_mass_file("~/avl/plane.mass")
    assert asb.MassProperties.from_AVL("~/avl/plane.mass").mass == pytest.approx(2.0)
    asb.MassProperties(mass=3.0).save("~/designs/mass.asb")
    assert asb.load("~/designs/mass.asb", verbose=False).mass == 3.0
    assert not (tmp_path / "~").exists()
