import warnings
from pathlib import Path

import casadi as cas
import pandas as pd
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox import Atmosphere


def test_isa_against_table():
    """
    The International Standard Atmosphere up to 30 km, from the Engineering Toolbox; see `isa_data/CITATION.md`. Its
    altitudes are geometric ones, and ours are geopotential ones: h = r * z / (r + z), with r = 6356.766 km. (Without
    this, the pressure at 30 km would be off by 2%.)
    """
    table = pd.read_csv(Path(__file__).parent / "../isa_data/isa_sample_values.csv")
    z = table["Altitude [m]"].values
    atmo = Atmosphere(altitude=6356766 * z / (6356766 + z), method="isa")
    for column, values, tolerance in [
        ("Temperature [K]", atmo.temperature(), 3e-4),
        ("Pressure [Pa]", atmo.pressure(), 5e-4),
        ("Density [kg/m^3]", atmo.density(), 5e-4),
        # (At 10 km, the table says 299.8, where sqrt(1.4 * R * 223.25) is 299.5)
        ("Speed of Sound [m/s]", atmo.speed_of_sound(), 1e-3),
        ("Kinematic Viscosity [m^2/s]", atmo.kinematic_viscosity(), 1e-3),
    ]:
        assert values == pytest.approx(table[column].values, rel=tolerance), column


def test_isa_against_ussa1976_layer_bases():
    """
    Regression test: the ISA implementation should reproduce the official U.S. Standard Atmosphere 1976
    (NASA-TM-X-74335) at the base of each layer essentially exactly. (These are geopotential altitudes. The ISA is the
    same below 32 km, per ISO 2533.) This requires the standard's g_0 = 9.80665 m/s^2 in the hydrostatic relation; a
    previous version used g = 9.81, which gave pressures up to ~0.4% low at high altitudes.
    """
    altitude, pressure, temperature = np.array(
        [
            [0, 101325.0, 288.15],
            [11000, 22632.06, 216.65],
            [20000, 5474.889, 216.65],
            [32000, 868.0187, 228.65],
            [47000, 110.9063, 270.65],
            [51000, 66.93887, 270.65],
            [71000, 3.956420, 214.65],
        ]
    ).T
    atmo = Atmosphere(altitude=altitude, method="isa")
    assert atmo.pressure() == pytest.approx(pressure, rel=1e-5)
    assert atmo.temperature() == pytest.approx(temperature)
    # Below sea level, the temperature goes on to rise
    assert Atmosphere(altitude=-2000, method="isa").temperature() == 301.15


def test_other_properties():
    """
    At sea level, from the U.S. Standard Atmosphere 1976: a viscosity of 1.7894e-5 kg/(m s), and a mean free path of
    6.6332e-8 m. (Ours follows from the viscosity instead of the collision diameter, which gives 4% less.) A deviation of
    the temperature changes the density, but not the pressure.
    """
    atmo = Atmosphere(altitude=0, method="isa")
    assert atmo.dynamic_viscosity() == pytest.approx(1.7894e-5, rel=1e-4)
    assert atmo.mean_free_path() == pytest.approx(6.6332e-8, rel=0.05)
    assert atmo.knudsen(1e-6) == pytest.approx(atmo.mean_free_path() / 1e-6)
    assert atmo.ratio_of_specific_heats() == 1.4

    hot = Atmosphere(altitude=0, method="isa", temperature_deviation=20)
    assert hot.temperature() == pytest.approx(308.15)
    assert hot.pressure() == pytest.approx(101325)
    assert hot.density() == pytest.approx(1.225 * 288.15 / 308.15, rel=1e-5)
    assert hot.speed_of_sound() == pytest.approx(340.294 * (308.15 / 288.15) ** 0.5)


def test_default_model_agrees_with_isa():
    """The errors of the default model that the docstring of `Atmosphere` quotes, relative to the ISA."""
    for max_altitude, max_dT, max_drho, max_dp in [
        (18e3, 1.05, 0.005, 1e-4),
        (80e3, 1.75, 0.0065, 1e-3),
    ]:
        altitudes = np.linspace(0, max_altitude, 2001)
        isa = Atmosphere(altitude=altitudes, method="isa")
        atmo = Atmosphere(altitude=altitudes)
        assert np.max(np.abs(atmo.temperature() - isa.temperature())) < max_dT
        assert np.max(np.abs(atmo.density() / isa.density() - 1)) < max_drho
        assert np.max(np.abs(atmo.pressure() / isa.pressure() - 1)) < max_dp


@pytest.mark.filterwarnings("ignore:The atmosphere model is only valid")
def test_default_model_outside_of_its_range():
    """Down to -5 km and up to 150 km, it stays within 1% (pressure) and 2.5% (temperature) of the extrapolated ISA."""
    altitudes = np.linspace(-5e3, 150e3, 1000)
    isa = Atmosphere(altitude=altitudes, method="isa")
    atmo = Atmosphere(altitude=altitudes)
    assert atmo.temperature() == pytest.approx(isa.temperature(), rel=0.025)
    assert atmo.pressure() == pytest.approx(isa.pressure(), rel=0.01)


def test_default_model_is_smooth():
    """
    The derivatives from CasADi agree with finite differences, and the slope of the temperature has no jump. In the ISA,
    it jumps at 11 km, from -6.5 K/km to zero, which stops an optimizer.
    """
    x = cas.MX.sym("x")
    atmo = Atmosphere(altitude=x)
    f = cas.Function(
        "f", [x], [cas.gradient(atmo.temperature(), x), cas.gradient(atmo.density(), x)]
    )
    altitude = np.linspace(8e3, 14e3, 601)
    slope, density_slope = [y.full().flatten() for y in f(altitude.reshape(1, -1))]
    above, below = [Atmosphere(altitude=altitude + step) for step in (0.1, -0.1)]
    assert slope == pytest.approx(
        (above.temperature() - below.temperature()) / 0.2, abs=1e-8
    )
    assert density_slope == pytest.approx(
        (above.density() - below.density()) / 0.2, rel=1e-6
    )
    assert slope[[0, -1]] == pytest.approx([-6.5e-3, 0], abs=2e-4)
    assert np.max(np.abs(np.diff(slope))) < 0.05 * 6.5e-3  # For steps of 10 m


def test_isa_atmosphere_in_an_optimization():
    """
    Within an optimization, the ISA functions should give the same numbers.
    """
    from aerosandbox.atmosphere._isa_atmo_functions import (
        pressure_isa,
        temperature_isa,
    )

    altitudes_test = np.array([-1e3, 0.0, 5e3, 11e3, 15e3, 32e3, 71e3])

    pressure_numpy = pressure_isa(altitudes_test)
    temperature_numpy = temperature_isa(altitudes_test)

    opti = asb.Opti()
    altitudes = opti.parameter(altitudes_test)
    pressure_in_opti = opti.value(pressure_isa(altitudes))
    temperature_in_opti = opti.value(temperature_isa(altitudes))

    assert pressure_in_opti == pytest.approx(pressure_numpy, rel=1e-12)
    assert temperature_in_opti == pytest.approx(temperature_numpy, rel=1e-12)


def test_default_model_at_altitudes_of_any_shape():
    """The default model used to refuse 2D altitudes, which the ISA model accepted."""
    altitudes = np.linspace(0, 20e3, 12).reshape(3, 4)
    unknown = Atmosphere(altitude=asb.Opti().parameter(altitudes))
    atmo = Atmosphere(altitude=altitudes)
    for a in (unknown, atmo):
        for f in (a.temperature, a.pressure, a.density):
            assert np.shape(f()) == (3, 4)
    assert atmo.temperature()[1, 2] == pytest.approx(
        Atmosphere(altitude=altitudes[1, 2]).temperature()
    )


@pytest.mark.parametrize("method", ["approximate", "exact"])
def test_density_altitude_on_a_standard_day(method):
    """This used to give 12,212 m at 12,000 m, and 15,591 m at 15,000 m."""
    altitudes = np.array([-1e3, 0, 5e3, 11e3, 12e3, 15e3, 25e3, 40e3, 49e3, 60e3, 75e3])
    atmo = Atmosphere(altitude=altitudes, method="isa")
    assert atmo.density_altitude(method=method) == pytest.approx(altitudes, abs=0.01)

    atmo = Atmosphere(altitude=12e3)
    assert atmo.density_altitude(method=method) == pytest.approx(12e3, abs=10)
    assert isinstance(atmo.density_altitude(method=method), float)


def test_density_altitude_on_a_hot_day():
    """
    Sea level, ISA + 20 K: the density is 1.225 * 288.15 / 308.15 = 1.1455 kg/m^3, and the standard
    atmosphere has this density at 288.15 / 0.0065 * (1 - (288.15 / 308.15) ** (1 / 4.25588)) = 694 m.
    """
    atmo = Atmosphere(altitude=0, temperature_deviation=20)
    assert atmo.density_altitude() == pytest.approx(694, abs=1)


def test_density_altitude_casadi():
    x = cas.MX.sym("x")
    y = Atmosphere(altitude=x, temperature_deviation=10).density_altitude()
    f = cas.Function("f", [x], [y, cas.jacobian(y, x)])
    for altitude in [3e3, 15e3, 25e3]:

        def reference(altitude):
            return Atmosphere(
                altitude=altitude, temperature_deviation=10
            ).density_altitude()

        value, gradient = f(altitude)
        assert float(value) == pytest.approx(reference(altitude))
        assert float(gradient) == pytest.approx(
            (reference(altitude + 1) - reference(altitude - 1)) / 2, rel=1e-4
        )


def test_warns_outside_of_valid_range():
    for altitude in [150e3, np.array([0, 90e3]), -6e3]:
        with pytest.warns(UserWarning, match="only valid from -5 to 80 km"):
            Atmosphere(altitude=altitude)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Atmosphere(altitude=np.array([-400, 80e3]))
        Atmosphere(altitude=cas.MX.sym("altitude"))


def test_method_is_case_insensitive():
    upper_case = Atmosphere(altitude=0, method="ISA")  # ty: ignore[invalid-argument-type]  # On purpose
    assert upper_case.pressure() == pytest.approx(101325, abs=1)


def test_bad_method_raises_at_construction():
    with pytest.raises(ValueError, match="method"):
        Atmosphere(altitude=0, method="nonsense")  # ty: ignore[invalid-argument-type]  # Not a method, on purpose


def test_bad_method_raises_lazily_if_mutated_after_construction():
    atmo = Atmosphere(altitude=0)
    atmo.method = "nonsense"  # ty: ignore[invalid-assignment]  # Not a method, on purpose
    with pytest.raises(ValueError, match="method"):
        atmo.pressure()
    with pytest.raises(ValueError, match="method"):
        atmo.temperature()
