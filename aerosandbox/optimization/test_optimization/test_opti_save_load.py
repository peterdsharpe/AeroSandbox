"""Saves solutions, and freezes variables of a later problem at their saved values."""

import json

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


@pytest.fixture
def cache_filename(tmp_path):
    """The solution of a problem with a wing (a scalar and a vector), a tail, and a variable without a category"""
    filename = tmp_path / "cache.json"
    opti = asb.Opti(cache_filename=filename, save_to_cache_on_solve=True)
    span = opti.variable(init_guess=1, category="Wing")
    chord = opti.variable(init_guess=0, n_vars=3, category="Wing")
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
    solution = asb.Opti(cache_filename=cache_filename).get_solution_dict_from_cache()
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
    for method in (opti.save_solution, opti.get_solution_dict_from_cache):
        with pytest.raises(ValueError, match="cache_filename"):
            method()
    opti.cache_filename = tmp_path / "cache.json"
    assert opti.save_solution() == {"Uncategorized": [pytest.approx(1)]}
    assert opti.cache_filename.exists()


@pytest.mark.parametrize(
    "categories, frozen",
    [
        (["Wing"], {"Wing"}),
        ("Wing", {"Wing"}),  # It used to look for the categories "W", "i", ...
        (["Tail", "Uncategorized"], {"Tail", "Uncategorized"}),
        ("all", {"Wing", "Tail", "Uncategorized"}),
        ([], set()),
    ],
)
def test_frozen_variables_from_cache(cache_filename, categories, frozen):
    """These have their saved values, and the others are free: here, 9 is the best value for all."""
    opti = asb.Opti(
        cache_filename=cache_filename,
        variable_categories_to_freeze=categories,
        load_frozen_variables_from_cache=True,
    )
    span = opti.variable(init_guess=7, category="Wing")
    chord = opti.variable(init_guess=7, n_vars=3, category="Wing")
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
    opti = asb.Opti(
        cache_filename=cache_filename,
        variable_categories_to_freeze=["Tail"],
        load_frozen_variables_from_cache=True,
    )
    tail = opti.variable(init_guess=3, category="Tail", freeze=True)
    x = opti.variable(init_guess=0)
    opti.minimize((x - tail) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(3)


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
        variable_categories_to_freeze=[category],
        load_frozen_variables_from_cache=True,
    )
    for n in lengths:
        opti.variable(init_guess=1, n_vars=n, category=category)
    opti.minimize(opti.variable(init_guess=1) ** 2)
    with pytest.raises(RuntimeError, match=message):
        opti.solve(verbose=False)


def test_freeze_style_float_cannot_load(cache_filename):
    """This used to raise an unclear AttributeError."""
    opti = asb.Opti(
        cache_filename=cache_filename,
        variable_categories_to_freeze=["Tail"],
        load_frozen_variables_from_cache=True,
        freeze_style="float",
    )
    tail = opti.variable(init_guess=0, category="Tail")
    opti.minimize((opti.variable(init_guess=0) - tail) ** 2)
    with pytest.raises(RuntimeError, match="freeze_style"):
        opti.solve(verbose=False)


def test_bounds_of_variables_from_cache(tmp_path):
    """Bounds should be checked for the values from the cache, not for the initial guess that these replace."""

    def solve(cache_filename, init_guess, upper_bound=None, **kwargs):
        opti = asb.Opti(cache_filename=cache_filename, **kwargs)
        x = opti.variable(init_guess=init_guess, category="A", upper_bound=upper_bound)
        y = opti.variable(init_guess=1)
        opti.minimize((x - 2) ** 2 + (y - x) ** 2)
        return opti.solve(verbose=False)(y)

    cache_filename = tmp_path / "cache.json"
    solve(cache_filename, init_guess=1, save_to_cache_on_solve=True)

    load = {
        "variable_categories_to_freeze": ["A"],
        "load_frozen_variables_from_cache": True,
    }
    assert solve(cache_filename, 9, upper_bound=5, **load) == pytest.approx(2)
    with pytest.raises(RuntimeError, match="upper bound"):
        solve(cache_filename, 1, upper_bound=1.5, **load)


def test_cache_only_has_solutions(tmp_path):
    """The last point of a failed solve should not overwrite the cache."""
    opti = asb.Opti(cache_filename=tmp_path / "cache.json", save_to_cache_on_solve=True)
    x = opti.variable(init_guess=1)
    x_min = opti.parameter(2)
    opti.subject_to([x >= x_min, x <= 3])
    opti.minimize(x)
    opti.solve(verbose=False)
    with pytest.warns(UserWarning, match="Optimization failed"):
        opti.solve({x_min: 4}, verbose=False, behavior_on_failure="return_last")
    ((cached_x,),) = opti.get_solution_dict_from_cache().values()
    assert cached_x == pytest.approx(2)


def test_cache_with_unused_variable(tmp_path):
    """This used to raise an error after the solve, so that the solution was lost."""
    opti = asb.Opti(cache_filename=tmp_path / "cache.json", save_to_cache_on_solve=True)
    x = opti.variable(init_guess=1)
    opti.variable(init_guess=7)
    opti.minimize((x - 3) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(3)
    assert opti.get_solution_dict_from_cache()["Uncategorized"] == pytest.approx([3, 7])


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
            lower_bound=0.5 * size,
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
        variable_categories_to_freeze=["wing"], load_frozen_variables_from_cache=True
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
            variable_categories_to_freeze=["wing"],
            load_frozen_variables_from_cache=True,
        )
        assert x_loaded == pytest.approx(x)
    assert np.max(violations) > 2e-6  # Otherwise, this tests nothing
