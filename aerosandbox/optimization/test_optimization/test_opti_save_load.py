import aerosandbox as asb
import aerosandbox.numpy as np
import pytest

"""
Minimization over a simple unimodal function is used here:
    Minimize (x-1) ** 2 + (y-1) ** 2
"""


def sumsqr(x):
    return np.sum(x**2)


def test_opti():
    opti = asb.Opti()  # set up an optimization environment

    # Define optimization variables
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)

    # Define objective
    f = (x - 1) ** 2 + (y - 1) ** 2
    opti.minimize(f)

    # Optimize
    sol = opti.solve()

    for i in [x, y]:
        assert sol(i) == pytest.approx(1, abs=1e-4)


def test_save_opti(tmp_path):
    temp_filename = tmp_path / "temp.json"

    opti = asb.Opti(cache_filename=temp_filename)  # set up an optimization environment

    # Define optimization variables
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)

    # Define objective
    f = (x - 1) ** 2 + (y - 1) ** 2
    opti.minimize(f)

    # Optimize
    opti.solve()

    opti.save_solution()


def test_save_and_load_opti(tmp_path):
    temp_filename = tmp_path / "temp.json"

    ### Round 1 optimization: free optimization

    opti = asb.Opti(
        cache_filename=temp_filename,
        save_to_cache_on_solve=True,
    )
    x = opti.variable(init_guess=0, category="Cat 1")
    y = opti.variable(init_guess=0, category="Cat 2")
    f = (x - 1) ** 2 + (y - 1) ** 2
    opti.minimize(f)

    # Optimize, save to cache, print
    sol = opti.solve()
    opti.save_solution()
    for i in ["x", "y", "f"]:
        print(f"{i}: {sol(eval(i))}")

    # Test
    assert sol(x) == pytest.approx(1)
    assert sol(y) == pytest.approx(1)
    assert sol(f) == pytest.approx(0)

    ### Round 2 optimization: Cat 1 is fixed from before; slightly different objective now
    opti = asb.Opti(
        cache_filename=temp_filename,
        variable_categories_to_freeze=["Cat 1"],
        load_frozen_variables_from_cache=True,
    )
    x = opti.variable(init_guess=0, category="Cat 1")
    y = opti.variable(init_guess=0, category="Cat 2")
    f = (x - 2) ** 2 + (y - 2) ** 2
    opti.minimize(f)

    # Optimize, save to cache, print
    sol = opti.solve()
    for i in ["x", "y", "f"]:
        print(f"{i}: {sol(eval(i))}")

    # Test
    assert sol(x) == pytest.approx(1)
    assert sol(y) == pytest.approx(2)
    assert sol(f) == pytest.approx(1)


def test_save_and_load_opti_uncategorized(tmp_path):
    temp_filename = tmp_path / "temp.json"

    ### Round 1 optimization: free optimization

    opti = asb.Opti(
        cache_filename=temp_filename,
        save_to_cache_on_solve=True,
    )
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)
    f = (x - 1) ** 2 + (y - 1) ** 2
    opti.minimize(f)

    # Optimize, save to cache, print
    sol = opti.solve()
    opti.save_solution()
    for i in ["x", "y", "f"]:
        print(f"{i}: {sol(eval(i))}")

    # Test
    assert sol(x) == pytest.approx(1)
    assert sol(y) == pytest.approx(1)
    assert sol(f) == pytest.approx(0)

    ### Round 2 optimization: Cat 1 is fixed from before; slightly different objective now
    opti = asb.Opti(
        cache_filename=temp_filename,
        variable_categories_to_freeze=["Uncategorized"],
        load_frozen_variables_from_cache=True,
    )
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)
    f = (x - 2) ** 2 + (y - 2) ** 2
    opti.minimize(f)

    # Optimize, save to cache, print
    sol = opti.solve()
    for i in ["x", "y", "f"]:
        print(f"{i}: {sol(eval(i))}")

    # Test
    assert sol(x) == pytest.approx(1)
    assert sol(y) == pytest.approx(1)
    assert sol(f) == pytest.approx(2)


def test_save_and_load_opti_vectorized(tmp_path):
    temp_filename = tmp_path / "temp.json"

    ### Round 1 optimization: free optimization

    opti = asb.Opti(
        cache_filename=temp_filename,
        variable_categories_to_freeze=[],
        save_to_cache_on_solve=True,
    )
    x = opti.variable(init_guess=0, n_vars=3, category="Cat 1")
    y = opti.variable(init_guess=0, n_vars=3, category="Cat 2")
    f = sumsqr(x - 1) + sumsqr(y - 2)
    opti.minimize(f)

    # Optimize, save to cache, print
    sol = opti.solve()
    opti.save_solution()
    for i in ["x", "y", "f"]:
        print(f"{i}: {sol(eval(i))}")

    # Test
    assert sol(x) == pytest.approx(1)
    assert sol(y) == pytest.approx(2)
    assert sol(f) == pytest.approx(0)

    ### Round 2 optimization: Cat 1 is fixed from before; slightly different objective now
    opti = asb.Opti(
        cache_filename=temp_filename,
        variable_categories_to_freeze=["Cat 1"],
        load_frozen_variables_from_cache=True,
    )
    x = opti.variable(init_guess=0, n_vars=3, category="Cat 1")
    y = opti.variable(init_guess=0, n_vars=3, category="Cat 2")
    f = sumsqr(x - 3) + sumsqr(y - 4)
    opti.minimize(f)

    # Optimize, save to cache, print
    sol = opti.solve()
    for i in ["x", "y", "f"]:
        print(f"{i}: {sol(eval(i))}")

    # Test
    assert sol(x) == pytest.approx(1)
    assert sol(y) == pytest.approx(4)
    assert sol(f) == pytest.approx(12)


def test_save_and_load_opti_categories_as_str(tmp_path):
    ### `variable_categories_to_freeze` may be given as a bare string; the cache-loading path used
    ### to iterate over its characters (raising KeyError) instead of treating it as one category.
    temp_filename = tmp_path / "temp.json"

    ### Round 1 optimization: free optimization
    opti = asb.Opti(
        cache_filename=temp_filename,
        save_to_cache_on_solve=True,
    )
    x = opti.variable(init_guess=0, category="Cat 1")
    y = opti.variable(init_guess=0, category="Cat 2")
    opti.minimize((x - 1) ** 2 + (y - 1) ** 2)
    opti.solve()

    ### Round 2 optimization: Cat 1 is fixed from before, specified as a bare string
    opti = asb.Opti(
        cache_filename=temp_filename,
        variable_categories_to_freeze="Cat 1",  # Note: str, not list
        load_frozen_variables_from_cache=True,
    )
    x = opti.variable(init_guess=0, category="Cat 1")
    y = opti.variable(init_guess=0, category="Cat 2")
    opti.minimize((x - 2) ** 2 + (y - 2) ** 2)
    sol = opti.solve()

    assert sol(x) == pytest.approx(1)
    assert sol(y) == pytest.approx(2)


def test_save_and_load_opti_categories_all(tmp_path):
    ### The "all" sentinel should freeze every category and load all of them from cache.
    temp_filename = tmp_path / "temp.json"

    ### Round 1 optimization: free optimization
    opti = asb.Opti(
        cache_filename=temp_filename,
        save_to_cache_on_solve=True,
    )
    x = opti.variable(init_guess=0, category="Cat 1")
    y = opti.variable(init_guess=0, category="Cat 2")
    opti.minimize((x - 1) ** 2 + (y - 1) ** 2)
    opti.solve()

    ### Round 2 optimization: everything is frozen at cached values
    opti = asb.Opti(
        cache_filename=temp_filename,
        variable_categories_to_freeze="all",
        load_frozen_variables_from_cache=True,
    )
    x = opti.variable(init_guess=0, category="Cat 1")
    y = opti.variable(init_guess=0, category="Cat 2")
    opti.minimize((x - 2) ** 2 + (y - 2) ** 2)
    sol = opti.solve()

    assert sol(x) == pytest.approx(1)
    assert sol(y) == pytest.approx(1)


def test_load_opti_freeze_style_float_raises_clear_error(tmp_path):
    ### `freeze_style="float"` freezes variables as literal constants, so their values cannot be
    ### replaced with cached ones in solve(). This used to crash with an opaque AttributeError
    ### ('float' object has no attribute 'is_manually_frozen'); it should be a clear error instead.
    temp_filename = tmp_path / "temp.json"

    ### Round 1 optimization: free optimization
    opti = asb.Opti(
        cache_filename=temp_filename,
        save_to_cache_on_solve=True,
    )
    x = opti.variable(init_guess=0, category="Cat 1")
    opti.minimize((x - 1) ** 2)
    opti.solve()

    ### Round 2 optimization: attempt to load the frozen category with freeze_style="float"
    opti = asb.Opti(
        cache_filename=temp_filename,
        variable_categories_to_freeze=["Cat 1"],
        load_frozen_variables_from_cache=True,
        freeze_style="float",
    )
    x = opti.variable(init_guess=0, category="Cat 1")
    y = opti.variable(init_guess=0, category="Cat 2")
    opti.minimize((x - 2) ** 2 + (y - 2) ** 2)

    with pytest.raises(RuntimeError, match="freeze_style"):
        opti.solve()


def test_save_and_load_opti_freeze_override(tmp_path):
    temp_filename = tmp_path / "temp.json"

    ### Round 1 optimization: free optimization

    opti = asb.Opti(
        cache_filename=temp_filename,
        variable_categories_to_freeze=[],
        save_to_cache_on_solve=True,
    )
    x = opti.variable(init_guess=0, category="Cat 1")
    y = opti.variable(init_guess=0, category="Cat 2")
    f = (x - 1) ** 2 + (y - 1) ** 2
    opti.minimize(f)

    # Optimize, save to cache, print
    sol = opti.solve()
    opti.save_solution()
    for i in ["x", "y", "f"]:
        print(f"{i}: {sol(eval(i))}")

    # Test
    assert sol(x) == pytest.approx(1)
    assert sol(y) == pytest.approx(1)
    assert sol(f) == pytest.approx(0)

    ### Round 2 optimization: Cat 1 is fixed from before but then overridden; slightly different objective now
    opti = asb.Opti(
        cache_filename=temp_filename,
        variable_categories_to_freeze=["Cat 1"],
        load_frozen_variables_from_cache=True,
    )
    x = opti.variable(init_guess=3, category="Cat 1", freeze=True)
    y = opti.variable(init_guess=0, category="Cat 2")
    f = (x - 2) ** 2 + (y - 2) ** 2
    opti.minimize(f)

    # Optimize, save to cache, print
    sol = opti.solve()
    for i in ["x", "y", "f"]:
        print(f"{i}: {sol(eval(i))}")

    # Test
    assert sol(x) == pytest.approx(3)
    assert sol(y) == pytest.approx(2)
    assert sol(f) == pytest.approx(1)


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


def test_cache_without_the_category_to_freeze(tmp_path):
    cache_filename = tmp_path / "cache.json"
    opti = asb.Opti(cache_filename=cache_filename, save_to_cache_on_solve=True)
    x = opti.variable(init_guess=1, category="Wing")
    opti.minimize((x - 3) ** 2)
    opti.solve(verbose=False)

    opti = asb.Opti(
        cache_filename=cache_filename,
        variable_categories_to_freeze=["Tail"],
        load_frozen_variables_from_cache=True,
    )
    x = opti.variable(init_guess=1, category="Tail")
    y = opti.variable(init_guess=1)
    opti.minimize((y - x) ** 2)
    with pytest.raises(RuntimeError, match='no variables of the category "Tail"'):
        opti.solve(verbose=False)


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
    for weight in 10 ** np.linspace(6, 8, 9):
        x, violation = solve(weight, save_to_cache_on_solve=True)
        violations.append(violation)
        x_loaded, _ = solve(
            weight,
            variable_categories_to_freeze=["wing"],
            load_frozen_variables_from_cache=True,
        )
        assert x_loaded == pytest.approx(x)
    assert np.max(violations) > 2e-6  # Otherwise, this tests nothing


if __name__ == "__main__":
    # from pathlib import Path
    # tmp_path = Path.home() / "Downloads" / "test"
    # test_save_and_load_opti(tmp_path)
    pytest.main()
