import pytest

import aerosandbox.tools.units as u
from aerosandbox.library.costs import (
    electric_aircraft_direct_operating_cost_analysis,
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


if __name__ == "__main__":
    pytest.main([__file__])
