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


if __name__ == "__main__":
    # from pathlib import Path
    # tmp_path = Path.home() / "Downloads" / "test"
    # test_save_and_load_opti(tmp_path)
    pytest.main()
