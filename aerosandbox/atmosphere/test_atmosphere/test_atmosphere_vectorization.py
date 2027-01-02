import casadi
import pytest

import aerosandbox.numpy as np
from aerosandbox import Atmosphere


def test_len():
    altitudes = np.array([1e3, 2e3, 3e3])
    assert len(Atmosphere(altitude=1000.0)) == 1
    assert len(Atmosphere(altitude=np.array([1e3]))) == 1
    assert len(Atmosphere(altitude=altitudes)) == 3
    assert len(Atmosphere(altitude=casadi.DM(altitudes))) == 3
    assert len(Atmosphere(altitude=casadi.MX.sym("altitude", 3, 1))) == 3

    # An array of length 1 used to reset the length to 1 if it came last
    one, three = np.array([5.0]), np.array([1.0, 2.0, 3.0])
    assert len(Atmosphere(altitude=altitudes, temperature_deviation=one)) == 3
    assert len(Atmosphere(altitude=one, temperature_deviation=three)) == 3

    with pytest.raises(ValueError, match="don.t broadcast together"):
        len(Atmosphere(altitude=altitudes, temperature_deviation=np.ones(2)))


def test_indexing():
    atmo = Atmosphere(
        altitude=np.array([1e3, 2e3, 3e3]),
        temperature_deviation=np.array([5.0]),
        method="isa",
    )
    assert atmo[1].altitude == 2e3
    assert atmo[1].temperature_deviation == 5
    assert atmo[1].method == "isa"
    assert atmo[1:].pressure() == pytest.approx(atmo.pressure()[1:])
    assert "altitude: 2000 m (6562 ft)" in repr(atmo[1])
    assert "isa" in repr(atmo)
