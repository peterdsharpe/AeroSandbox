import pytest

import aerosandbox.tools.units as u
from aerosandbox.library.power_gas import mass_gas_engine
from aerosandbox.library.power_human import power_human
from aerosandbox.library.power_nuclear_rtg import po210_specific_power
from aerosandbox.library.power_turboshaft import (
    overall_pressure_ratio_turboshaft_technology_limit,
    power_turboshaft,
    thermal_efficiency_turboshaft,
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
    half = thermal_efficiency_turboshaft(mass, OPR, throttle_setting=0.5)
    quarter = thermal_efficiency_turboshaft(mass, OPR, throttle_setting=0.25)
    assert 0 < quarter < half < thermal_efficiency_turboshaft(mass, OPR)


@pytest.mark.parametrize(
    "dataset, one_minute, one_hour",
    [
        ("Healthy Men", 361, 189),
        ("First-Class Athletes", 507, 378),
        ("World-Class Athletes", 896, 476),
    ],
)
def test_power_human(dataset, one_minute, one_hour):
    """Watts, read from Wilson, "Bicycling Science", 2004, Fig. 2.4 (`studies/HumanPower`)."""
    assert power_human(60, dataset) == pytest.approx(one_minute, rel=0.07)
    assert power_human(3600, dataset) == pytest.approx(one_hour, rel=0.07)


def test_mass_gas_engine():
    """
    6.12 lb at 1 hp, with an exponent of 0.588. (The fit is for small engines without gearboxes or
    accessories; the source is the spreadsheet in the docstring.)
    """
    assert mass_gas_engine(1 * u.hp) == pytest.approx(6.12 * u.lbm, rel=1e-3)
    assert mass_gas_engine(10 * u.hp) == pytest.approx(
        6.12 * 10**0.588 * u.lbm, rel=1e-3
    )


def test_po210_specific_power_is_not_implemented():
    with pytest.raises(NotImplementedError):
        po210_specific_power()


if __name__ == "__main__":
    pytest.main([__file__])
