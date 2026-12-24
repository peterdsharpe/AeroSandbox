import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def test_bounds():
    opti = asb.Opti()
    x = opti.variable(init_guess=3, log_transform=True, lower_bound=7)
    opti.minimize(x)
    sol = opti.solve()

    assert sol(x) == pytest.approx(7)


def test_negative_lower_bound_raises():
    ### A negative lower bound on a log-transformed variable would silently create
    ### a NaN constraint (and an opaque solver crash); should raise a clear error instead.
    opti = asb.Opti()
    with pytest.raises(ValueError, match="log-transformed"):
        opti.variable(init_guess=1, log_transform=True, lower_bound=-1)


def test_nonpositive_upper_bound_raises():
    ### An upper bound <= 0 on a log-transformed (hence, always-positive) variable can
    ### never be satisfied; should raise a clear error instead of crashing in the solver.
    opti = asb.Opti()
    with pytest.raises(ValueError, match="log-transformed"):
        opti.variable(init_guess=1, log_transform=True, upper_bound=-1)

    with pytest.raises(ValueError, match="log-transformed"):
        opti.variable(init_guess=1, log_transform=True, upper_bound=0)


def test_zero_lower_bound_still_works():
    ### A lower bound of exactly 0 is trivially satisfiable and worked historically;
    ### make sure it stays that way.
    import warnings

    opti = asb.Opti()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # np.log(0) raises a (harmless) RuntimeWarning
        x = opti.variable(init_guess=1, log_transform=True, lower_bound=0)
    opti.minimize((x - 2) ** 2)
    sol = opti.solve(verbose=False)

    assert sol(x) == pytest.approx(2)


@pytest.mark.parametrize("size", [1e-9, 1e-3, 1, 1e4, 1.8e8, 1e12])
def test_optimum_does_not_depend_on_units(size):
    """
    `size / x + x / size` has its minimum at x == size. With the scale of 1 that used to be the default, the solver
    stopped at the initial guess for large sizes, and reported success.
    """
    opti = asb.Opti()
    x = opti.variable(init_guess=3 * size, log_transform=True)
    opti.minimize(size / x + x / size)
    assert opti.solve(verbose=False)(x) == pytest.approx(size, rel=1e-3)


def test_vector_with_elements_of_different_sizes():
    sizes = np.array([1e-6, 1, 1e9])

    opti = asb.Opti()
    x = opti.variable(
        init_guess=sizes * np.array([10, 3, 0.1]),
        log_transform=True,
        lower_bound=sizes * np.array([1e-3, 2, 1e-3]),
    )
    opti.minimize(np.sum(sizes / x + x / sizes))
    assert opti.solve(verbose=False)(x) / sizes == pytest.approx([1, 2, 1], rel=1e-3)


if __name__ == "__main__":
    pytest.main()
