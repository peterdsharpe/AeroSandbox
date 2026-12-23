import pytest

import aerosandbox.tools.units as u


def test_units_of_force():
    """Exact by definition: 1 lbf = 0.45359237 kg * 9.80665 m/s^2 (NIST SP 811, Appendix B.8)."""
    assert u.lbf == pytest.approx(4.4482216152605, rel=1e-14)
    assert u.slug == pytest.approx(14.593902937206, rel=1e-13)
    assert u.psi == pytest.approx(6894.757293168, rel=1e-12)
    assert u.horsepower == pytest.approx(745.69987158227, rel=1e-13)


if __name__ == "__main__":
    pytest.main([__file__])
