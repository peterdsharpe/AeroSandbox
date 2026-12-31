import pytest

import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox.library.costs import (
    electric_aircraft_direct_operating_cost_analysis,
    jet_transport_direct_operating_cost_analysis,
    modified_DAPCA_IV_production_cost_analysis,
)


def test_modified_DAPCA_IV_by_hand():
    """
    Raymer, "Aircraft Design: A Conceptual Approach", 5th Ed., Eqs. 18.1 to 18.9, in kg, km/h, and
    dollars of 2012, for 500 regional jets with an empty mass of 20 t and a top speed of 800 km/h.
    """
    W, V, Q = 20000, 800, 500
    costs = modified_DAPCA_IV_production_cost_analysis(
        design_empty_weight=W,
        design_maximum_airspeed=V * u.kph,
        n_airplanes_produced=Q,
        n_engines_per_aircraft=2,
        cost_per_engine=4e6,
        cost_avionics_per_airplane=2e6,
        n_pax=70,
        cpi_relative_to_2012_dollars=1,
        per_passenger_cost_model="regional_transport",
    )
    manufacturing_hours = 10.5 * W**0.82 * V**0.484 * Q**0.641
    expected = {
        "engineering_labor": 115 * 5.18 * W**0.777 * V**0.894 * Q**0.163,
        "tooling_labor": 118 * 7.22 * W**0.777 * V**0.696 * Q**0.263,
        "manufacturing_labor": 98 * manufacturing_hours,
        "quality_control_labor": 108 * 0.133 * manufacturing_hours,
        "development_support": 67.4 * W**0.630 * V**1.3,
        "flight_test": 1947 * W**0.325 * V**0.822 * 4**1.21,
        "manufacturing_materials": 31.2 * W**0.921 * V**0.621 * Q**0.799,
        "aircraft_interiors": 1700 * 70 * Q,
        "engines": 4e6 * 2 * Q,
        "avionics": 2e6 * Q,
    }
    expected["total"] = sum(expected.values())
    assert costs == pytest.approx(expected)


def test_modified_DAPCA_IV_options():
    """
    Raymer, same source: factors for the labor hours in other materials (the middle of his ranges,
    such as 1.5 to 2.0 for steel), the smaller share of quality control for cargo airplanes, and
    interiors for 850, 1700 or 3500 dollars for each passenger. Inflation applies to all of these,
    but not to the engines and avionics, whose costs the user gives.
    """

    def analyze(cpi_relative_to_2012_dollars=1, **kwargs):
        return modified_DAPCA_IV_production_cost_analysis(
            design_empty_weight=1000,
            design_maximum_airspeed=80,
            n_airplanes_produced=100,
            n_engines_per_aircraft=1,
            cost_per_engine=50e3,
            cost_avionics_per_airplane=20e3,
            n_pax=4,
            cpi_relative_to_2012_dollars=cpi_relative_to_2012_dollars,
            **kwargs,
        )

    base = analyze()
    for material, factor in {
        "aluminum": 1,
        "carbon_fiber": 1.45,
        "fiberglass": 1.15,
        "steel": 1.75,
        "titanium": 1.45,
    }.items():
        costs = analyze(primary_structure_material=material)
        for key in base.keys() - {"total"}:
            assert costs[key] / base[key] == pytest.approx(
                factor if key.endswith("_labor") else 1
            ), (material, key)

    cargo = analyze(is_cargo_airplane=True)
    assert cargo["quality_control_labor"] / cargo[
        "manufacturing_labor"
    ] == pytest.approx(0.076 * 108 / 98)

    for model, cost in {
        "general_aviation": 850,
        "regional_transport": 1700,
        "jet_transport": 3500,
    }.items():
        assert analyze(per_passenger_cost_model=model)[
            "aircraft_interiors"
        ] == pytest.approx(cost * 4 * 100)
    assert base["aircraft_interiors"] == pytest.approx(850 * 4 * 100)

    inflated = analyze(cpi_relative_to_2012_dollars=1.5)
    for key in base.keys() - {"total"}:
        assert inflated[key] / base[key] == pytest.approx(
            1 if key in ("engines", "avionics") else 1.5
        ), key

    rates = analyze(
        engineering_wrap_rate_2012_dollars=2 * 115,
        tooling_wrap_rate_2012_dollars=3 * 118,
        quality_control_wrap_rate_2012_dollars=4 * 108,
        manufacturing_wrap_rate_2012_dollars=5 * 98,
        n_flight_test_aircraft=2,
    )
    for key, factor in {
        "engineering_labor": 2,
        "tooling_labor": 3,
        "quality_control_labor": 4,
        "manufacturing_labor": 5,
        "flight_test": (2 / 4) ** 1.21,
    }.items():
        assert rates[key] / base[key] == pytest.approx(factor), key

    with pytest.raises(ValueError, match="primary_structure_material"):
        analyze(primary_structure_material="wood")
    with pytest.raises(ValueError, match="per_passenger_cost_model"):
        analyze(per_passenger_cost_model="airline")


def test_modified_DAPCA_IV_unit_cost_of_boeing_737_800():
    """
    Airlines pay roughly half of the list price of a 737-800 (106 million dollars in 2019), so
    about 50 million dollars.
    """
    n = 5000
    costs = modified_DAPCA_IV_production_cost_analysis(
        design_empty_weight=41413,
        design_maximum_airspeed=876 * u.kph,
        n_airplanes_produced=n,
        n_engines_per_aircraft=2,
        cost_per_engine=10e6,
        cost_avionics_per_airplane=3e6,
        n_pax=162,
        per_passenger_cost_model="jet_transport",
    )
    assert costs["total"] / n == pytest.approx(50e6, rel=0.3)


def test_electric_aircraft_direct_operating_cost():
    """
    By hand, for 9 seats and 315 mi at 200 mph: 0.5 h of climb and descent at 75% of the cruise
    airspeed, and 1.2 h of cruise. The result is per passenger-mile.
    """
    price, hours, battery_kWh = 5e6, 1.7, 800
    flights_per_year = 900 / hours
    costs = electric_aircraft_direct_operating_cost_analysis(
        production_cost_per_airframe=price,
        nominal_cruise_airspeed=200 * u.mile / u.hour,
        nominal_mission_range=315 * u.mile,
        battery_capacity=battery_kWh * 1e3 * u.watt_hour,
        num_passengers_nominal=9,
        num_crew=2,
        flight_hours_per_year=900,
        battery_fraction_used_on_nominal_mission=0.7,
        typical_passenger_utilization=0.75,
        airframe_lifetime_years=15,
        airframe_eol_resale_value_fraction=0.3,
        battery_cost_per_kWh_capacity=400,
        battery_cycle_life=2000,
        real_interest_rate=0.05,
        electricity_cost_per_kWh=0.20,
        annual_expenses_per_crew=120e3,
        ascent_time=0.35 * u.hour,
        descent_time=0.15 * u.hour,
    )
    expected_per_flight = {
        "airframe_depreciation": 0.7 * price / (flights_per_year * 15),
        "airframe_financing": (np.exp(0.05 * 15) - 1) * price / (flights_per_year * 15),
        # 2.5% per year, for 11 people on board (here 12) and 1200 hours
        "insurance": 0.025 * price * (12 / 11 * 900 / 1200) ** 0.5 / flights_per_year,
        # Per hour and per flight, for an airplane of 3 million dollars
        "airframe_maintenance": price / 3e6 * (65 * hours + 65),
        "propulsion_maintenance": price / 3e6 * (58 * hours + 50),
        "battery_replacement": battery_kWh * 400 / 2000,
        "energy": 0.7 * battery_kWh * 0.20,
        "crew": 2 * 120e3 / flights_per_year,
        "airport_landing_fees": 1.20 * 1.2 * (price / 266) / 453.6,  # Per 1000 lb
        "airport_terminal_fees": 50,
        "airport_parking_fees": 35,
        "airport_passenger_facility_charge": 4.50 * 9,
    }
    expected_per_flight["indirect"] = 0.2 * sum(expected_per_flight.values())
    expected_per_flight["total"] = sum(expected_per_flight.values())
    passenger_miles = 0.75 * 9 * 315
    assert {k: v * passenger_miles for k, v in costs.items()} == pytest.approx(
        expected_per_flight, rel=1e-3
    )


def test_jet_transport_direct_operating_cost_domestic():
    """
    The airplane with 150 seats of Liebeck et al., NASA CR-195443, 1995, Table 12, in dollars of
    1993. The source uses maintenance data of the engine's maker, instead of the general formula. It
    rounds the prices to 0.1 million dollars.
    """
    def analyze(**changes):
        return jet_transport_direct_operating_cost_analysis(
            mass_takeoff_max=158000 * u.lbm,
            mass_landing_max=146448 * u.lbm,
            mass_airframe=76587 * u.lbm,
            price_airframe=33.7e6,
            n_engines=2,
            thrust_static_per_engine=26610 * u.lbf,
            price_per_engine=4.10e6,
            n_seats=150,
            flight_time=(1.622 - 0.22) * u.hour,
            fuel_mass=7061 * u.lbm,
            flights_per_year=2100,
            fuel_price=0.65 / (6.7 * u.lbm),
            cpi_relative_to_1993_dollars=1,
            **changes,
        )

    costs = analyze()
    expected = {
        "cockpit_crew": (850, 0.002),
        "cabin_crew": (417, 0.002),
        "landing_fees": (220, 0.002),
        "navigation_fees": (0, 0),
        "airframe_maintenance": (573, 0.002),
        "engine_maintenance": (308, 0.06),
        "fuel": (685, 0.002),
        "depreciation": (1296, 0.015),
        "interest": (893, 0.015),
        "insurance": (69, 0.015),
        "total": (5311, 0.01),
    }
    assert costs.keys() == expected.keys()
    for key, (value, tolerance) in expected.items():
        assert costs[key] == pytest.approx(value, rel=tolerance), key

    # Crews are also paid while the airplane taxis; loans cost in proportion to their interest rate.
    changed = analyze(taxi_time=0.5 * u.hour, interest_rate=0.04)
    factors = {"cockpit_crew": 1.902 / 1.622, "cabin_crew": 1.902 / 1.622}
    factors["interest"] = 0.5
    for key in costs.keys() - {"total"}:
        assert changed[key] == pytest.approx(factors.get(key, 1) * costs[key]), key


def test_jet_transport_direct_operating_cost_international():
    """
    The airplane with 275 seats of the same source, on flights of 3000 nautical miles. Crew and fees
    differ from those for domestic flights. (The landing mass is not given, and not used.)
    """
    costs = jet_transport_direct_operating_cost_analysis(
        mass_takeoff_max=456589 * u.lbm,
        mass_landing_max=380000 * u.lbm,
        mass_airframe=196215 * u.lbm,
        price_airframe=84.5e6,
        n_engines=2,
        thrust_static_per_engine=64300 * u.lbf,
        price_per_engine=7.9e6,
        n_seats=275,
        flight_time=(6.799 - 0.22) * u.hour,
        fuel_mass=69248 * u.lbm,
        flights_per_year=625,
        international=True,
        cpi_relative_to_1993_dollars=2,
    )
    for key, value in {
        "cockpit_crew": 5109,
        "cabin_crew": 4861,
        "landing_fees": 1941,
        "navigation_fees": 1474,
    }.items():
        assert costs[key] / 2 == pytest.approx(value, rel=0.02), key


if __name__ == "__main__":
    pytest.main([__file__])
