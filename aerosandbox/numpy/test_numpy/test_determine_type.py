import casadi as cas
import numpy as np
import pytest

from aerosandbox.numpy.determine_type import is_casadi_type, is_iterable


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
def test_is_casadi_type(x, is_one, contains_one):
    assert is_casadi_type(x, recursive=False) is is_one
    assert is_casadi_type(x) is contains_one


def test_is_iterable():
    assert is_iterable([1]) and is_iterable("text") and is_iterable(np.array([1]))
    assert not is_iterable(5) and not is_iterable(np.array(5))
