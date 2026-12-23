import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def test_bounds():
    opti = asb.Opti()

    x = opti.variable(init_guess=5, lower_bound=3)
    opti.minimize(x**2)

    sol = opti.solve()

    assert sol(x) == pytest.approx(3)


def test_default_initial_guess_is_within_bounds():
    """It used to be 0 (or 1), even outside of the bounds, where the model may not be defined."""

    def get_default(**kwargs):
        opti = asb.Opti()
        with pytest.warns(UserWarning, match="No initial guess"):
            x = opti.variable(**kwargs)
        return opti.debug.value(x, opti.initial())

    assert get_default() == 0
    assert get_default(lower_bound=-1, upper_bound=1) == 0
    assert get_default(lower_bound=5, upper_bound=60) == 5
    assert get_default(upper_bound=-2) == -2
    assert get_default(log_transform=True) == 1
    assert get_default(log_transform=True, lower_bound=20) == pytest.approx(20)
    assert get_default(n_vars=3, lower_bound=np.array([-1, 0, 2])) == pytest.approx(
        [0, 0, 2]
    )

    # A bound that is a parameter
    opti = asb.Opti()
    with pytest.warns(UserWarning, match="Defaulting to 7"):
        x = opti.variable(lower_bound=opti.parameter(7))
    opti.minimize((np.log(x - 6) - 1) ** 2)
    assert opti.solve(verbose=False)(x) == pytest.approx(6 + np.exp(1))


if __name__ == "__main__":
    pytest.main()
