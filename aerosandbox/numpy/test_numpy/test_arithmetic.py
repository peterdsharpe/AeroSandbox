import aerosandbox.numpy as np
import casadi as cas
import pytest


def test_mod_matches_numpy_for_casadi_types():
    """np.mod() should agree with NumPy for CasADi inputs, including negative
    dividends/divisors and exact multiples (regression test: mod(DM(-4), 2)
    used to return 2 instead of 0)."""
    dividends = np.arange(-4, 4.5, 0.5)
    for divisor in [2, -2, 3.7, -3.7, 0.5]:
        expected = np.mod(dividends, divisor)

        # Scalar CasADi inputs
        for dividend, expect in zip(dividends, expected):
            assert float(np.mod(cas.DM(dividend), divisor)) == pytest.approx(expect), (
                f"mod({dividend}, {divisor})"
            )

        # Vector CasADi inputs
        result = cas.DM(np.mod(cas.DM(dividends), divisor)).full().flatten()
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("period", [360, -360])
def test_centered_mod_at_ties(period):
    """Half a period is positive in both backends, and the sign of the period has no effect."""
    x = np.array([-180.0, 180.0, 190.0, -190.0, 540.0, 0.0])
    expected = [180, 180, -170, 170, 180, 0]
    assert np.centered_mod(x, period) == pytest.approx(expected)
    assert np.centered_mod(cas.DM(x), period).full().flatten() == pytest.approx(
        expected
    )


def test_prod_gradient_with_zeros():
    """The gradient of np.prod() used to be NaN if any element was zero."""
    x = cas.MX.sym("x", 3)
    gradient = cas.Function("gradient", [x], [cas.gradient(np.prod(x), x)])
    assert gradient([0, 2, 3]).full().flatten() == pytest.approx([6, 0, 0])
    assert gradient([0, 0, 3]).full().flatten() == pytest.approx([0, 0, 0])
    assert gradient([-1, 2, 3]).full().flatten() == pytest.approx([6, -3, -2])
