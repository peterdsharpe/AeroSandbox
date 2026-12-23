import pytest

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
    By hand, for a mission of one hour (9 seats, 200 mi): 0.4 h of climb and descent at 75% of the
    cruise airspeed of 222.2 mph, and 0.6 h of cruise.
    """
    battery_kWh, passenger_miles = 800, 0.8 * 9 * 200
    costs = electric_aircraft_direct_operating_cost_analysis(
        production_cost_per_airframe=3e6,
        nominal_cruise_airspeed=200 / 0.9 * u.mile / u.hour,
        nominal_mission_range=200 * u.mile,
        battery_capacity=battery_kWh * 1e3 * u.watt_hour,
        num_passengers_nominal=9,
    )
    expected_per_flight = {
        "airframe_depreciation": 0.6 * 3e6 / (1200 * 20),
        "airframe_maintenance": 65 + 65,
        "propulsion_maintenance": 58 + 50,
        "battery_replacement": battery_kWh * 500 / 1500,
        "energy": 0.8 * battery_kWh * 0.145,
        "crew": 150e3 / 1200,
        "airport_passenger_facility_charge": 4.50 * 9,
    }
    for key, value in expected_per_flight.items():
        assert costs[key] * passenger_miles == pytest.approx(value, rel=0.01), key
    assert costs["total"] == pytest.approx(
        sum(value for key, value in costs.items() if key != "total")
    )


def test_jet_transport_direct_operating_cost_domestic():
    """
    The airplane with 150 seats of Liebeck et al., NASA CR-195443, 1995, Table 12, in dollars of
    1993. The source uses maintenance data of the engine's maker, instead of the general formula. It
    rounds the prices to 0.1 million dollars.
    """
    costs = jet_transport_direct_operating_cost_analysis(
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
    )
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
