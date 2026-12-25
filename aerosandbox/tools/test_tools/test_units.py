import pytest

import aerosandbox.tools.units as u


@pytest.mark.parametrize(
    "unit, value",
    {
        # Exact by definition (NIST SP 811, Appendix B.8)
        "foot": 0.3048,
        "yard": 0.9144,
        "mile": 1609.344,
        "naut_mile": 1852,
        "lbm": 0.45359237,
        "oz": 0.028349523125,
        "short_ton": 907.18474,
        "long_ton": 1016.0469088,
        "lbf": 4.4482216152605,
        "mph": 0.44704,
        "fps": 0.3048,
        "gallon_us": 3.785411784e-3,
        "quart": 9.46352946e-4,
        "gallon_imperial": 4.54609e-3,
        "atm": 101325,
        "btu": 1055.05585262,
        "kcal": 4184,
        "watt_hour": 3600,
        "year": 365.2425 * 86400,
        "month": 365.2425 * 86400 / 12,
        # Rounded there
        "slug": 14.593902937206,
        "knot": 0.514444444444,
        "psi": 6894.757293168,
        "psf": 47.88025898034,
        "torr": 133.322368421,
        "horsepower": 745.69987158227,
        "rpm": 0.104719755120,
    }.items(),
)
def test_units(unit, value):
    assert getattr(u, unit) == pytest.approx(value, rel=1e-11)
