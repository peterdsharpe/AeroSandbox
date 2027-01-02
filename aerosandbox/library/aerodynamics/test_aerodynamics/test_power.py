import pytest

import aerosandbox as asb
import aerosandbox.tools.units as u
from aerosandbox.library.power_gas import mass_gas_engine, piston_engine_performance
from aerosandbox.library.power_human import power_human
from aerosandbox.library.power_nuclear_rtg import po210_specific_power
from aerosandbox.library.power_turboshaft import (
    overall_pressure_ratio_turboshaft_technology_limit,
    power_turboshaft,
    thermal_efficiency_turboshaft,
    turboshaft_performance,
)


@pytest.mark.parametrize(
    "weight_lb, power_shp, OPR, sfc",
    [
        (158, 400, 7.2, 0.650),  # Allison 250-C20
        (380, 940, 10.8, 0.550),  # Honeywell TPE331-10A
        (437, 1622, 17.0, 0.465),  # GE T700-GE-700
        (1848, 4591, 9.6, 0.540),  # Allison T56-A-15
    ],
)
def test_turboshaft_against_real_engines(weight_lb, power_shp, OPR, sfc):
    """
    Engines from the dataset of the regression, `library/datasets/turbine_engines/data.xlsx`; the
    specific fuel consumption is in lb/(shp hr). Thermal efficiency is relative to a lower heating
    value of 43.02 MJ/kg.
    """
    mass = weight_lb * u.lbm
    assert power_turboshaft(mass, OPR) == pytest.approx(power_shp * u.hp, rel=0.5)
    efficiency = 1 / (43.02e6 * sfc * u.lbm / u.hp / u.hour)
    assert thermal_efficiency_turboshaft(mass, OPR) == pytest.approx(
        efficiency, rel=0.2
    )
    assert OPR < overall_pressure_ratio_turboshaft_technology_limit(mass)

    # At part throttle, the efficiency is lower, and the loss grows.
    half = thermal_efficiency_turboshaft(mass, OPR, throttle=0.5)
    quarter = thermal_efficiency_turboshaft(mass, OPR, throttle=0.25)
    full = thermal_efficiency_turboshaft(mass, OPR)
    assert 0 < quarter < half < full
    with pytest.warns(DeprecationWarning, match="`throttle_setting` is now `throttle`"):  # Its name before version 5
        assert thermal_efficiency_turboshaft(mass, OPR, throttle_setting=0.5) == half  # ty: ignore[unknown-argument]
    # The polynomial of Geiss (his thesis, p. 18), at half throttle
    assert half / full == pytest.approx(0.81, abs=0.01)


def test_turboshaft_regressions():
    """
    Values of version 4.3 for 200 kg, near the middle of the data. Without a pressure ratio, it is
    70% of the highest that the technology allows.
    """
    limit = overall_pressure_ratio_turboshaft_technology_limit(200)
    assert limit == pytest.approx(18.621412, rel=1e-6)
    assert power_turboshaft(200, 10) == pytest.approx(794906.21, rel=1e-6)
    assert thermal_efficiency_turboshaft(200, 10) == pytest.approx(0.24948146, rel=1e-6)
    for function in [power_turboshaft, thermal_efficiency_turboshaft]:
        assert function(200) == pytest.approx(function(200, 0.7 * limit))


@pytest.mark.parametrize(
    "dataset, tolerance, data",
    [
        ("Healthy Men", 0.09, {0.102: 732, 1.14: 352, 7.74: 294, 73.7: 176, 604: 70.9}),
        (
            "First-Class Athletes",
            0.09,
            {0.101: 1011, 1.36: 483, 15.9: 375, 208: 312, 1106: 237},
        ),
        (
            "World-Class Athletes",
            0.04,
            {0.113: 1653, 0.964: 896, 16.8: 527, 443: 403, 3477: 316},
        ),
    ],
)
def test_power_human(dataset, tolerance, data):
    """
    Minutes and watts, read from Wilson, "Bicycling Science", 2004, Fig. 2.4 (`studies/HumanPower`),
    up to the longest duration there.
    """
    for minutes, power in data.items():
        assert power_human(minutes * 60, dataset) == pytest.approx(power, rel=tolerance)


def test_power_human_bad_dataset_raises():
    with pytest.raises(ValueError, match="dataset"):
        power_human(60, "Cyclists")  # ty: ignore[invalid-argument-type]  # On purpose


def test_mass_gas_engine():
    """
    6.12 lb at 1 hp, with an exponent of 0.588. (The fit is for small engines without gearboxes or
    accessories; the source is the spreadsheet in the docstring.)
    """
    assert mass_gas_engine(1 * u.hp) == pytest.approx(6.12 * u.lbm, rel=1e-3)
    assert mass_gas_engine(10 * u.hp) == pytest.approx(
        6.12 * 10**0.588 * u.lbm, rel=1e-3
    )


def test_po210_specific_power():
    """Pure Polonium-210 gives 144 W/g, and half of this after its half-life."""
    assert po210_specific_power() == pytest.approx(144e3, rel=0.01)
    assert po210_specific_power(138.376) == pytest.approx(po210_specific_power() / 2)


psfc_unit = u.lbm / u.hp / u.hour


@pytest.mark.parametrize(
    "total_pressure, total_temperature, mach, power",
    [
        (1264, 476, 0.302, 1755),  # Run 67, 15,000 ft
        (823, 437, 0.297, 1116),  # Run 100, 25,000 ft
        (518, 434, 0.308, 675),  # Run 130, 35,000 ft
        (607, 442, 0.576, 885),  # Run 220, 35,000 ft
    ],
)
def test_turboshaft_performance_against_wind_tunnel(
    total_pressure, total_temperature, mach, power
):
    """
    Allison XT38 in NACA's altitude wind tunnel: NACA RM E53L18a, 1954, Table I, at about the rated
    turbine inlet temperature (2010 to 2083 deg R; rated: 2060) and 14,000 to 14,310 rpm [lb/ft^2,
    deg R, hp]. The rated static power at sea level is 2520 hp. The temperature of the air in the
    tunnel was not that of the standard atmosphere, which is taken into account.
    """
    ram = 1 + 0.2 * mach**2
    pressure = total_pressure * u.lbf / u.foot**2 / ram**3.5
    altitude = 44330.8 * (1 - (pressure / 101325) ** (1 / 5.25588))
    atmosphere = asb.Atmosphere(
        altitude,
        temperature_deviation=total_temperature / 1.8 / ram
        - asb.Atmosphere(altitude).temperature(),
    )
    op_point = asb.OperatingPoint(atmosphere, mach * atmosphere.speed_of_sound())
    engine = turboshaft_performance(op_point, power_static=2520 * u.hp)
    assert engine["power"] / u.hp == pytest.approx(power, rel=0.11)


@pytest.mark.parametrize(
    "mach, altitude, power, fuel_flow, power_part, fuel_flow_part",
    [
        (0.4, 25000, 3046.2, 1533.6, 1393.4, 841.9),
        (0.6, 25000, 3365.9, 1653.4, 1542.9, 899.0),
        (0.5, 35000, 2318.7, 1136.5, 1064.5, 605.9),
    ],
)
def test_turboshaft_performance_against_engine_deck(
    mach, altitude, power, fuel_flow, power_part, fuel_flow_part
):
    """
    The engine deck `turboshaft_4465hp.csv` of NASA's Aviary [hp, lb/hr, ft], converted from
    corrected to actual values. The engine is flat-rated, with a thermodynamic power of about 1.43 *
    4465 hp. At its flat rating, its fuel consumption is 0.577 lb/(hp hr). At half throttle, the model
    burns up to 9% more than the deck.
    """
    atmosphere = asb.Atmosphere(altitude * u.foot)
    op_point = asb.OperatingPoint(atmosphere, mach * atmosphere.speed_of_sound())
    inputs = {
        "power_static": 1.43 * 4465 * u.hp,
        "power_specific_fuel_consumption_static": 0.577 * psfc_unit,
    }
    full = turboshaft_performance(op_point, **inputs)
    assert full["power"] == full["power_available"]
    assert full["power"] / u.hp == pytest.approx(power, rel=0.05)
    assert full["fuel_flow"] / full["power"] / psfc_unit == pytest.approx(
        fuel_flow / power, rel=0.05
    )
    part = turboshaft_performance(op_point, throttle=power_part / power, **inputs)
    assert part["fuel_flow"] / full["fuel_flow"] == pytest.approx(
        fuel_flow_part / fuel_flow, rel=0.1
    )


@pytest.mark.parametrize(
    "power_shp, psfc",
    [
        (940, 0.550),  # Honeywell TPE331-10A
        (3200, 0.459),  # Pratt & Whitney Canada PW127, thermodynamic power
        (750, 0.595),  # Pratt & Whitney Canada PT6A-25C
    ],
)
def test_turboshaft_performance_static_fuel_flow(power_shp, psfc):
    engine = turboshaft_performance(asb.OperatingPoint(velocity=0), power_shp * u.hp)
    assert engine["power"] == pytest.approx(power_shp * u.hp, rel=1e-3)
    assert engine["fuel_flow"] / engine["power"] / psfc_unit == pytest.approx(
        psfc, rel=0.1
    )


@pytest.mark.parametrize(
    "altitude, lowest, highest",
    [(4000, 0.865, 0.875), (8000, 0.745, 0.76), (12000, 0.625, 0.66)],
)
def test_piston_engine_performance_against_flight_tests(altitude, lowest, highest):
    """
    Three Liberty 12 engines, whose power was measured in flight: NACA TR 295, 1928, Fig. 2. Lowest
    and highest of the three curves [ft, fraction of the power at sea level].
    """
    engine = piston_engine_performance(
        asb.OperatingPoint(asb.Atmosphere(altitude * u.foot), velocity=40),
        power_static=1,
    )
    assert lowest - 0.01 < engine["power"] < highest + 0.01


@pytest.mark.parametrize(
    "power_static, power, fuel_flow, tolerance",
    [
        # Lycoming O-235, economy cruise: 5.8 gal/hr at 77 hp (Lycoming Operator's Manual 60297-9)
        (118 * u.hp, 77 * u.hp, 5.8 * 6 * u.lbm / u.hour, 0.05),
        # Rotax 912 UL: 15 L/hr at 75% power
        (59.6e3, 0.75 * 59.6e3, 15 * 0.72 / u.hour, 0.15),
    ],
)
def test_piston_engine_performance_fuel_flow(power_static, power, fuel_flow, tolerance):
    def analyze(**options):
        return piston_engine_performance(
            op_point=asb.OperatingPoint(velocity=50),
            power_static=power_static,
            throttle=power / power_static,
            **options,
        )

    engine = analyze()
    assert engine["power"] == pytest.approx(power, rel=1e-3)
    assert engine["fuel_flow"] == pytest.approx(fuel_flow, rel=tolerance)
    rich = analyze(power_specific_fuel_consumption_static=0.55 * psfc_unit)
    assert rich["fuel_flow"] / engine["fuel_flow"] == pytest.approx(0.55 / 0.43, 1e-3)


def test_piston_engine_performance_turbocharged():
    """A turbocharger holds the rated power up to its critical altitude."""
    power = {
        altitude: piston_engine_performance(
            asb.OperatingPoint(asb.Atmosphere(altitude), velocity=70),
            power_static=1,
            critical_altitude=5000,
        )["power_available"]
        for altitude in (0, 4000, 5000, 7000)
    }
    assert power[0] == pytest.approx(1, abs=1e-3)
    assert power[4000] == pytest.approx(1, abs=1e-3)
    assert power[5000] == pytest.approx(1, abs=0.01)
    density_ratio = asb.Atmosphere(7000).density() / asb.Atmosphere(5000).density()
    assert power[7000] == pytest.approx(
        density_ratio - (1 - density_ratio) / 7.55, abs=1e-3
    )


if __name__ == "__main__":
    pytest.main([__file__])
