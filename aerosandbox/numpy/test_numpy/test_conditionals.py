import aerosandbox.numpy as np
import casadi as cas


def test_maximum_minimum_keep_nan():
    """CasADi's result used to depend on the order of the arguments."""
    for function in (np.maximum, np.minimum):
        for args in [(np.nan, 1.0), (1.0, np.nan)]:
            assert np.isnan(function(*args))
            assert np.isnan(float(function(cas.DM(args[0]), args[1])))
