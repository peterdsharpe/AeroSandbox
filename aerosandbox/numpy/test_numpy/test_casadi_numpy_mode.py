import warnings

import aerosandbox as asb
import aerosandbox.numpy as np


def test_numpy_functions_on_casadi_types_give_no_warning():
    """CasADi 3.8 and later warn about this in their default mode; see `aerosandbox/optimization/_casadi_engine.py`."""
    opti = asb.Opti()
    x = opti.variable(init_guess=1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = np.exp(x) + np.sind(x)

    assert np.is_symbolic(y)
