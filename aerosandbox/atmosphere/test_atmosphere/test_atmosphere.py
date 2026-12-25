from aerosandbox import Atmosphere
import pytest
import aerosandbox.numpy as np
import pandas as pd
from pathlib import Path

"""
Validates the Atmosphere class against data from the International Standard Atmosphere (ISA).

Some deviation is allowed, as the ISA model is not C1-continuous, but we want our to be C1-continuous for optimization. 
"""

isa_data = pd.read_csv(str(Path(__file__).parent / "../isa_data/isa_sample_values.csv"))
altitudes = isa_data["Altitude [m]"].values
pressures = isa_data["Pressure [Pa]"].values
temperatures = isa_data["Temperature [K]"].values
densities = isa_data["Density [kg/m^3]"].values
speeds_of_sound = isa_data["Speed of Sound [m/s]"].values


def test_isa_atmosphere():
    for altitude, pressure, temperature, density, speed_of_sound in zip(
        altitudes, pressures, temperatures, densities, speeds_of_sound
    ):
        atmo = Atmosphere(altitude=altitude, method="isa")

        if (
            altitude >= atmo._valid_altitude_range[0]
            and altitude <= atmo._valid_altitude_range[1]
        ):
            fail_message = f"FAILED @ {altitude} m"

            assert atmo.pressure() == pytest.approx(pressure, abs=100), fail_message
            assert atmo.temperature() == pytest.approx(temperature, abs=1), fail_message
            assert atmo.density() == pytest.approx(density, abs=0.01), fail_message
            assert atmo.speed_of_sound() == pytest.approx(speed_of_sound, abs=1), (
                fail_message
            )


def test_isa_atmosphere_against_ussa1976_layer_bases():
    """
    Regression test: the ISA implementation should reproduce the official
    U.S. Standard Atmosphere 1976 (NASA-TM-X-74335) pressures at the layer
    base altitudes essentially exactly. This requires using the standard's
    g_0 = 9.80665 m/s^2 in the hydrostatic relation; a previous version used
    g = 9.81, which gave pressures up to ~0.4% low at high altitudes.

    Reference values are geopotential altitudes and pressures from the
    USSA1976 tables (which the ISA shares below 32 km, per ISO 2533).
    """
    ussa1976_pressures = {  # Geopotential altitude [m] -> Pressure [Pa]
        0: 101325.0,
        11000: 22632.06,
        20000: 5474.889,
        32000: 868.0187,
        47000: 110.9063,
        51000: 66.93887,
        71000: 3.956420,
    }
    for altitude, pressure in ussa1976_pressures.items():
        atmo = Atmosphere(altitude=altitude, method="isa")
        assert atmo.pressure() == pytest.approx(pressure, rel=1e-5), (
            f"FAILED @ {altitude} m"
        )


def test_isa_atmosphere_casadi_matches_numpy():
    """
    Within an optimization, the ISA functions should give the same numbers.
    """
    import aerosandbox as asb
    from aerosandbox.atmosphere._isa_atmo_functions import (
        pressure_isa,
        temperature_isa,
    )

    altitudes_test = np.array([0.0, 5e3, 11e3, 32e3, 71e3])

    pressure_numpy = pressure_isa(altitudes_test)
    temperature_numpy = temperature_isa(altitudes_test)

    opti = asb.Opti()
    altitudes = opti.parameter(altitudes_test)
    pressure_casadi = opti.value(pressure_isa(altitudes))
    temperature_casadi = opti.value(temperature_isa(altitudes))

    assert pressure_casadi == pytest.approx(pressure_numpy, rel=1e-12)
    assert temperature_casadi == pytest.approx(temperature_numpy, rel=1e-12)


@pytest.mark.filterwarnings("ignore:The atmosphere model is only valid")
def test_diff_atmosphere():
    altitudes = np.linspace(-50e2, 150e3, 1000)
    atmo_isa = Atmosphere(altitude=altitudes, method="isa")
    atmo_diff = Atmosphere(altitude=altitudes)
    temp_isa = atmo_isa.temperature()
    pressure_isa = atmo_isa.pressure()
    temp_diff = atmo_diff.temperature()
    pressure_diff = atmo_diff.pressure()
    assert max(abs((temp_isa - temp_diff) / temp_isa)) < 0.025, (
        "temperature failed for differentiable model"
    )
    assert max(abs((pressure_isa - pressure_diff) / pressure_isa)) < 0.01, (
        "pressure failed for differentiable model"
    )


def test_diff_atmosphere_errors_in_docstring():
    """The errors of the default model that the docstring of Atmosphere quotes, relative to the ISA."""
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


def test_diff_atmosphere_at_altitudes_of_any_shape():
    """The default model used to refuse 2D altitudes, which the ISA model accepted."""
    altitudes = np.linspace(0, 20e3, 12).reshape(3, 4)
    atmo = Atmosphere(altitude=altitudes)
    for f in [atmo.temperature, atmo.pressure, atmo.density]:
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
    import casadi as cas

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
    import warnings

    import casadi as cas

    for altitude in [150e3, np.array([0, 90e3]), -6e3]:
        with pytest.warns(UserWarning, match="only valid from -5 to 80 km"):
            Atmosphere(altitude=altitude)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Atmosphere(altitude=np.array([-400, 80e3]))
        Atmosphere(altitude=cas.MX.sym("altitude"))


def test_method_is_case_insensitive():
    assert Atmosphere(altitude=0, method="ISA").pressure() == pytest.approx(
        101325, abs=1
    )


def test_bad_method_raises_at_construction():
    with pytest.raises(ValueError, match="method"):
        Atmosphere(altitude=0, method="nonsense")


def test_bad_method_raises_lazily_if_mutated_after_construction():
    atmo = Atmosphere(altitude=0)
    atmo.method = "nonsense"
    with pytest.raises(ValueError, match="method"):
        atmo.pressure()
    with pytest.raises(ValueError, match="method"):
        atmo.temperature()


def plot_isa_residuals():
    atmo = Atmosphere(altitude=altitudes, method="isa")

    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set(palette=sns.color_palette("husl"))

    fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.8), dpi=200)
    plt.plot(altitudes, atmo.pressure() - pressures)
    plt.xlabel(r"Altitude [m]")
    plt.ylabel(r"Pressure Difference [Pa]")
    plt.title(r"Pressure Difference between ASB ISA Model and ISA Table")
    plt.tight_layout()
    plt.legend()
    plt.show()

    fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.8), dpi=200)
    plt.plot(altitudes, atmo.temperature() - temperatures)
    plt.xlabel(r"Altitude [m]")
    plt.ylabel(r"Temperature Difference [K]")
    plt.title(r"Temperature Difference between ASB ISA Model and ISA Table")
    plt.tight_layout()
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # plot_isa_residuals()
    pytest.main()
