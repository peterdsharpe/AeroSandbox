import aerosandbox.numpy as np
import casadi as cas
import numpy as onp
import pytest


def test_truth_tables():
    a, b = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
    for x, y in [(a, b), (cas.DM(a), cas.DM(b)), (a, cas.DM(b)), (cas.DM(a), b)]:
        assert onp.ravel(np.logical_and(x, y)) == pytest.approx([1, 0, 0, 0])
        assert onp.ravel(np.logical_or(x, y)) == pytest.approx([1, 1, 1, 0])
        assert onp.ravel(np.logical_not(x)) == pytest.approx([0, 0, 1, 1])


def test_symbolic_logic():
    x, y = cas.MX.sym("x"), cas.MX.sym("y")
    both = np.logical_and(x > 0, y > 0)
    result = np.where(
        both, 1, np.where(np.logical_not(np.logical_or(x > 0, y > 0)), 2, 3)
    )
    f = cas.Function("f", [x, y], [result])
    assert [float(f(*xy)) for xy in [(1, 1), (-1, -1), (1, -1)]] == [1, 2, 3]


@pytest.mark.parametrize("to_array", [np.array, cas.DM])
def test_all_any(to_array):
    """These used to be False for CasADi numbers other than 0 and 1."""
    for values, expected_all, expected_any in [
        ([2, 3], True, True),
        ([2, 0], False, True),
        ([0, 0], False, False),
    ]:
        assert bool(np.all(to_array(values))) is expected_all
        assert bool(np.any(to_array(values))) is expected_any


def test_clip_keeps_nan():
    """clip() used to turn a NaN into the lower limit, which hid failures."""
    assert np.isnan(np.clip(np.nan, 0, 1))
    assert np.isnan(float(np.clip(cas.DM(np.nan), 0, 1)))
