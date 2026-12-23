import aerosandbox.numpy as np
import casadi as cas
import pytest


def test_where_numpy():
    a = np.ones(4)
    b = 2 * np.ones(4)

    c = np.where(np.array([True, False, True, False]), a, b)

    assert np.all(c == np.array([1, 2, 1, 2]))


def test_where_casadi():
    a = cas.DM(np.ones(4))
    b = 2 * cas.DM(np.ones(4))

    c = np.where(cas.DM([1, 0, 1, 0]), a, b)

    assert np.all(c == cas.DM([1, 2, 1, 2]))


# def test_if_else_mixed(): # TODO write this


def test_maximum_minimum_keep_nan():
    """CasADi's result used to depend on the order of the arguments."""
    for function in (np.maximum, np.minimum):
        for args in [(np.nan, 1.0), (1.0, np.nan)]:
            assert np.isnan(function(*args))
            assert np.isnan(float(function(cas.DM(args[0]), args[1])))


if __name__ == "__main__":
    pytest.main()
