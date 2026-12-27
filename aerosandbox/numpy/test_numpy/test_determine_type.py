import casadi as cas
import numpy as np
import pytest

import aerosandbox.numpy as asb_np
from aerosandbox._version5 import AeroSandboxFutureWarning
from aerosandbox.numpy._determine_type import _is_symbolic, is_symbolic, is_iterable


@pytest.mark.parametrize(
    "x, is_one, contains_one",
    [
        (5, False, False),
        (5.0, False, False),
        ("MX", False, False),
        (None, False, False),
        (np.array([1, 2, 3]), False, False),
        ([np.array(5), {"a": (1, 2)}], False, False),
        # An array of objects, all of which are floats:
        ([[1], [np.array(cas.DM(1), dtype="O")]], False, False),
        (cas.MX(1), True, True),
        (cas.DM(1), True, True),
        (cas.SX(1), True, True),
        ([np.array(5), cas.MX(1)], False, True),
        ([[1, 2], [3, (4, cas.MX(1))]], False, True),
        ({"a": [cas.MX(1)]}, False, True),
        (np.array([cas.MX(1), 2], dtype="O"), False, True),
    ],
    ids=str,
)
def test_is_symbolic(x, is_one, contains_one):
    assert _is_symbolic(x, recursive=False) is is_one
    assert is_symbolic(x) is contains_one


def test_is_casadi_type_is_the_old_name_of_is_symbolic():
    x = [1, cas.MX(1)]
    with pytest.warns(
        AeroSandboxFutureWarning, match=r"`np\.is_symbolic\(x\)` in AeroSandbox 5\.0"
    ):
        assert asb_np.is_casadi_type(x) and not asb_np.is_casadi_type(
            x, recursive=False
        )
    assert asb_np.is_symbolic(x) and not asb_np._is_symbolic(x, recursive=False)
    with pytest.raises(TypeError):  # As in AeroSandbox 5.0
        asb_np.is_symbolic(x, recursive=False)


def test_is_iterable():
    assert is_iterable([1]) and is_iterable("text") and is_iterable(np.array([1]))
    assert not is_iterable(5) and not is_iterable(np.array(5))
