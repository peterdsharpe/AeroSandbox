"""
Checks that functions of the library give the same values with NumPy and CasADi inputs, and that
their automatic gradients agree with finite differences.
"""

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library import (
    costs,
    field_lengths,
    landing_gear,
    mass_structural,
    power_gas,
    power_human,
    power_solar,
    power_turboshaft,
    propulsion_electric,
    propulsion_propeller,
    propulsion_small_solid_rocket,
    propulsion_turbofan,
    winds,
)
from aerosandbox.library.aerodynamics.viscous import Cd_cylinder, Cf_flat_plate
from aerosandbox.library.power_gas import piston_engine_performance
from aerosandbox.library.power_solar import airmass, solar_flux
from aerosandbox.library.power_turboshaft import turboshaft_performance
from aerosandbox.library.propulsion_electric import (
    mass_motor_electric,
    motor_electric_constants,
    motor_electric_performance,
)
from aerosandbox.library.propulsion_propeller import propeller_shaft_power_from_thrust
from aerosandbox.library.propulsion_turbofan import turbofan_performance
from aerosandbox.library.regulations import far_part_25
from aerosandbox.library.weights import (
    nicolai_weights_light_metal_utility,
    raymer_cargo_transport_weights,
    raymer_general_aviation_weights,
    torenbeek_weights,
)


def op_point(altitude, velocity, temperature_deviation=0):
    return asb.OperatingPoint(
        asb.Atmosphere(altitude, temperature_deviation=temperature_deviation), velocity
    )


airfoil = asb.Airfoil("naca2412")


def make_wing(span, root_chord, tip_x):
    return asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                [0, 0, 0],
                root_chord,
                airfoil=airfoil,
                control_surfaces=[asb.ControlSurface("flap", hinge_point=0.75)],
            ),
            asb.WingXSec([tip_x, span / 2, 0], 0.4 * root_chord, airfoil=airfoil),
        ],
    )


def make_fuselage(length, width):
    return asb.Fuselage(
        xsecs=[
            asb.FuselageXSec([x * length, 0, 0], width=w * width, height=w * width)
            for x, w in [(0, 0.1), (0.3, 1), (0.6, 1), (1, 0.2)]
        ]
    )


def raymer_transport_masses(mass, span, chord, tip_x, length):
    """All that depend on the size of the airplane."""
    raymer = raymer_cargo_transport_weights
    wing, fuselage = make_wing(span, chord, tip_x), make_fuselage(length, 4.0)
    airplane = asb.Airplane(wings=[wing], fuselages=[fuselage])
    loads = (mass, 3.75)  # The design mass and the ultimate load factor
    return [
        raymer.mass_wing(wing, *loads),
        raymer.mass_hstab(
            wing,
            *loads,
            wing_to_hstab_distance=length / 2,
            fuselage_width_at_hstab_intersection=1.0,
        ),
        raymer.mass_vstab(wing, *loads, wing_to_vstab_distance=length / 2),
        raymer.mass_fuselage(fuselage, *loads, L_over_D=length / 2, main_wing=wing),
        raymer.mass_main_landing_gear(length / 15, 60 + span / 10, mass),
        raymer.mass_nose_landing_gear(length / 20, mass),
        raymer.mass_nacelles(chord, chord / 3, chord / 3, 3.75, mass / 30, 2),
        raymer.mass_engine_controls(2, length / 2),
        raymer.mass_starter(2, mass / 30),
        raymer.mass_fuel_system(mass / 4000, 3),
        raymer.mass_flight_controls(airplane, mass * length**2 / 40),
        raymer.mass_instruments(fuselage, wing, 2, 2),
        raymer.mass_hydraulics(airplane, fuselage, wing),
        raymer.mass_electrical(mass, length, 2),
        raymer.mass_avionics(mass / 100),
        raymer.mass_furnishings(5, mass / 5, fuselage),
        raymer.mass_air_conditioning(5, 160, length * 8, mass / 100),
    ]


def raymer_general_aviation_masses(mass, span, chord, tip_x, length, velocity):
    raymer = raymer_general_aviation_weights
    wing, fuselage = make_wing(span, chord, tip_x), make_fuselage(length, 1.2)
    cruise = op_point(2e3, velocity)
    loads = (mass, 5.7)  # The design mass and the ultimate load factor
    return [
        raymer.mass_wing(
            wing, *loads, mass_fuel_in_wing=mass / 6, cruise_op_point=cruise
        ),
        raymer.mass_hstab(wing, *loads, cruise_op_point=cruise),
        raymer.mass_vstab(wing, *loads, cruise_op_point=cruise),
        raymer.mass_fuselage(
            fuselage,
            *loads,
            L_over_D=span,
            wing_to_tail_distance=length / 2,
            pressure_differential=30 * mass,
            cruise_op_point=cruise,
        ),
        raymer.mass_main_landing_gear(length / 12, mass),
        raymer.mass_nose_landing_gear(length / 15, mass),
        raymer.mass_engines_installed(1, mass / 8),
        raymer.mass_fuel_system(mass / 5000, 2, 1),
        raymer.mass_flight_controls(
            asb.Airplane(wings=[wing], fuselages=[fuselage]), *loads
        ),
        raymer.mass_hydraulics(1.2, design_mass_TOGW=mass, cruise_op_point=cruise),
        raymer.mass_avionics(mass / 50),
        raymer.mass_electrical(mass / 40, mass / 50),
        raymer.mass_air_conditioning_and_anti_ice(
            mass, 1, 3, mass / 50, cruise_op_point=cruise
        ),
        raymer.mass_furnishings(mass),
    ]


def torenbeek_masses(mass, span, chord, tip_x, length, velocity):
    wing = make_wing(span, chord, tip_x)
    # The design mass, the ultimate load factor and the suspended mass
    loads = (mass, 3.75, 0.85 * mass)
    return [
        torenbeek_weights.mass_wing_simple(wing, *loads),
        torenbeek_weights.mass_wing(
            wing,
            *loads,
            never_exceed_airspeed=velocity,
            max_airspeed_for_flaps=velocity / 2,
            strut_y_location=span / 5,
        ),
        torenbeek_weights.mass_fuselage_simple(
            make_fuselage(length, 4.0), velocity, length / 2
        ),
        torenbeek_weights.mass_propeller(chord, mass * 100, 4),
    ]


def electric_airplane(thrust, diameter, velocity, kv):
    result = propulsion_electric.electric_propeller_propulsion_analysis(
        total_thrust=thrust,
        n_engines=2,
        propeller_diameter=diameter,
        op_point=op_point(2e3, velocity),
        motor_kv=kv,
        motor_no_load_current=1,
        motor_resistance=0.05,
        wire_resistance=0.01,
        battery_voltage=400,
    )
    return [result["battery_power"], result["overall_efficiency"]]


# From the inputs, which become optimization variables, to one result or several
cases = {
    "field_length_analysis_torenbeek": (
        lambda m, T, LD, S: field_lengths.field_length_analysis_torenbeek(
            m, T, LD, s_ref=S, CL_max=2.0, n_engines=2
        ),
        (20e3, 60e3, 12.0, 60.0),
    ),
    "field_length_analysis": (
        lambda m, T, LD, S, V: field_lengths.field_length_analysis(
            m,
            T,
            LD,
            s_ref=S,
            V_engine_failure_balanced_field_length=V,
            CL_max=2.0,
            n_engines=2,
        ),
        (20e3, 60e3, 12.0, 60.0, 50.0),
    ),
    "modified_DAPCA_IV_production_cost_analysis": (
        lambda W, V, Q: costs.modified_DAPCA_IV_production_cost_analysis(
            W, V, Q, 2, 100 * W, 10 * W, 9
        ),
        (3e3, 120.0, 500.0),
    ),
    "electric_aircraft_direct_operating_cost_analysis": (
        lambda price, V, R, E: costs.electric_aircraft_direct_operating_cost_analysis(
            price, V, R, E, 9
        ),
        (3e6, 100.0, 300e3, 3e9),
    ),
    "raymer_cargo_transport_weights": (
        raymer_transport_masses,
        (68e3, 34.0, 6.0, 5.0, 36.0),
    ),
    "raymer_general_aviation_weights": (
        raymer_general_aviation_masses,
        (1100.0, 11.0, 1.8, 0.4, 8.0, 60.0),
    ),
    "torenbeek_weights": (torenbeek_masses, (68e3, 34.0, 6.0, 5.0, 36.0, 180.0)),
    "nicolai_weights": (
        nicolai_weights_light_metal_utility.mass_landing_gear,
        (0.7, 1100.0, 5.7),
    ),
    "human-powered airplane": (
        lambda b, c, n_ribs, m, q: [
            mass_structural.mass_hpa_wing(b, c, m, n_ribs),
            mass_structural.mass_hpa_stabilizer(b / 8, c / 2, q, n_ribs / 5),
            mass_structural.mass_hpa_tail_boom(b / 5, q, c),
            mass_structural.mass_wing_spar(b, m),
            propulsion_propeller.mass_hpa_propeller(b / 10, 10 * m),
        ],
        (34.0, 0.9, 98.0, 104.0, 30.0),
    ),
    "power_human": (
        lambda t: [
            power_human.power_human(t, dataset)
            for dataset in [
                "Healthy Men",
                "First-Class Athletes",
                "World-Class Athletes",
            ]
        ],
        (3e3,),
    ),
    "limit_load_factors, transport": (
        lambda m: far_part_25.limit_load_factors(m)[0],
        (20e3,),
    ),
    "tire_size": (landing_gear.tire_size, (500.0,)),
    "winds": (
        lambda altitude, latitude, day: [
            winds.wind_speed_conus_summer_99(altitude, latitude_deg=latitude),
            winds.wind_speed_world_95(altitude, latitude_deg=latitude, day_of_year=day),
            winds.tropopause_altitude(latitude_deg=latitude, day_of_year=day),
        ],
        (13e3, 41.0, 100.0),
    ),
    "sun position": (
        lambda latitude, day, time: [
            power_solar.solar_elevation_angle_deg(
                latitude_deg=latitude, day_of_year=day, time=time
            ),
            power_solar.solar_azimuth_angle_deg(
                latitude_deg=latitude, day_of_year=day, time=time
            ),
            power_solar.length_day(latitude_deg=latitude, day_of_year=day),
        ],
        (40.0, 100.0, 7e3),
    ),
    "masses of solar panels' electronics and of engines": (
        lambda P, rpm: [
            power_solar.mass_MPPT(P),
            power_gas.mass_gas_engine(P),
            propulsion_electric.mass_ESC(P),
            propulsion_electric.mass_battery_pack(P),
            mass_motor_electric(P),
            mass_motor_electric(P, rpm / 20, 20, method="astroflight"),
            propulsion_propeller.mass_gearbox(P, rpm, 600),
        ],
        (3e3, 6e3),
    ),
    "mass_wires": (propulsion_electric.mass_wires, (10.0, 100.0, 1.0)),
    "electric_propeller_propulsion_analysis": (
        electric_airplane,
        (1000.0, 2.0, 50.0, 10.0),
    ),
    "turboshaft regressions": (
        lambda m, throttle: [
            power_turboshaft.power_turboshaft(m),
            power_turboshaft.thermal_efficiency_turboshaft(m, None, throttle),
        ],
        (200.0, 0.7),
    ),
    "turbofan regressions": (
        lambda m_dot, OPR, BPR, d: [
            propulsion_turbofan.mass_turbofan(m_dot, OPR, BPR, d),
            propulsion_turbofan.thrust_turbofan(20 * m_dot),
            propulsion_turbofan.thrust_specific_fuel_consumption_turbofan(
                20 * m_dot, BPR
            ),
        ],
        (52.0, 31.0, 6.0, 1.7),
    ),
    "solid rocket": (
        lambda p_c, p_e, w: [
            propulsion_small_solid_rocket.expansion_ratio_from_pressure(
                p_c, p_e, propulsion_small_solid_rocket.gamma(w), w
            ),
            propulsion_small_solid_rocket.thrust_coefficient(
                p_c, p_e, propulsion_small_solid_rocket.gamma(w), p_a=9e4, er=4
            ),
            propulsion_small_solid_rocket.burn_rate_coefficient(w) * 1e6,
            propulsion_small_solid_rocket.c_star(w),
        ],
        (1.5e6, 1e5, 0.1),
    ),
    "solar_flux, sun high": (
        lambda t, h: solar_flux(
            latitude_deg=40,
            day_of_year=100,
            time=t,
            altitude=h,
            panel_azimuth_angle_deg=200,
            panel_tilt_angle_deg=30,
        ),
        (3e3, 5e3),
    ),
    "solar_flux, sun low": (
        lambda t, h: solar_flux(
            latitude_deg=0,
            day_of_year=100,
            time=t,
            altitude=h,
            panel_azimuth_angle_deg=270,
            panel_tilt_angle_deg=80,
        ),
        (21e3, 18e3),
    ),
    "solar_flux, sun below the horizontal": (
        lambda t, h: solar_flux(
            latitude_deg=0,
            day_of_year=100,
            time=t,
            altitude=h,
            panel_azimuth_angle_deg=270,
            panel_tilt_angle_deg=80,
        ),
        (22e3, 18e3),
    ),
    "solar_flux, night": (
        lambda t, h: solar_flux(latitude_deg=0, day_of_year=100, time=t, altitude=h),
        (40e3, 18e3),
    ),
    "airmass, sun below the horizontal": (
        lambda e, h: airmass(solar_elevation_angle_deg=e, altitude=h),
        (-2.0, 18e3),
    ),
    "Cd_cylinder, transonic": (Cd_cylinder, (6e5, 0.65)),
    "Cd_cylinder, supersonic": (Cd_cylinder, (6e5, 2.0)),
    "Cf_flat_plate, transitional": (Cf_flat_plate, (5e4,)),
    "Cf_flat_plate, turbulent": (Cf_flat_plate, (1e9,)),
    "mass_motor_electric": (
        lambda P, kv: mass_motor_electric(P, kv, 24, method="ndarc"),
        (600.0, 200.0),
    ),
    "motor_electric_constants": (
        lambda kv, Q: motor_electric_constants(kv, Q)["resistance"],
        (200.0, 2.0),
    ),
    "propeller_shaft_power_from_thrust, hover": (
        lambda T, V: propeller_shaft_power_from_thrust(T, 0.5, V, 1.2),
        (30.0, 0.0),
    ),
    "turbofan_performance, cruise: thrust": (
        lambda h, V, BPR: turbofan_performance(op_point(h, V), 1e5, BPR)["thrust"],
        (11e3, 230.0, 5.0),
    ),
    "turbofan_performance, cruise: fuel flow": (
        lambda h, V, F, throttle: turbofan_performance(op_point(h, V), F, 5, throttle)[
            "fuel_flow"
        ],
        (11e3, 230.0, 1e5, 0.7),
    ),
    "turbofan_performance, static on a hot day": (
        lambda h, V, dT: turbofan_performance(op_point(h, V, dT), 1e5, 5)["fuel_flow"],
        (500.0, 0.0, 17.0),
    ),
    "turboshaft_performance": (
        lambda h, V, P, throttle: turboshaft_performance(op_point(h, V), P, throttle)[
            "fuel_flow"
        ],
        (7e3, 140.0, 2e6, 0.7),
    ),
    "piston_engine_performance": (
        lambda h, V, P, throttle: piston_engine_performance(
            op_point(h, V), P, throttle
        )["fuel_flow"],
        (3e3, 60.0, 1e5, 0.7),
    ),
    "piston_engine_performance, turbocharged": (
        lambda h, h_crit: piston_engine_performance(
            op_point(h, 60.0), 1e5, critical_altitude=h_crit
        )["power"],
        (5.1e3, 5e3),
    ),
    "jet_transport_direct_operating_cost_analysis": (
        lambda m, F, t, fuel: costs.jet_transport_direct_operating_cost_analysis(
            mass_takeoff_max=m,
            mass_landing_max=0.85 * m,
            mass_airframe=0.45 * m,
            price_airframe=500 * m,
            n_engines=2,
            thrust_static_per_engine=F,
            price_per_engine=70 * F,
            n_seats=160,
            flight_time=t,
            fuel_mass=fuel,
            flights_per_year=1e7 / t,
        )["total"],
        (79e3, 120e3, 9e3, 6e3),
    ),
}


@pytest.mark.parametrize("name", cases)
def test_gradient(name):
    function, inputs = cases[name]

    def results(*x):
        y = function(*x)
        if isinstance(y, dict):
            return list(y.values())
        return y if isinstance(y, (tuple, list)) else [y]

    x = cas.MX.sym("x", len(inputs))
    y = cas.vertcat(*results(*[x[i] for i in range(len(inputs))]))
    values, jacobian = cas.Function("f", [x], [y, cas.jacobian(y, x)])(inputs)
    values = values.full().flatten()

    expected = onp.array(results(*inputs), dtype=float)
    assert values == pytest.approx(expected, rel=1e-9, abs=1e-12)

    for i, x_i in enumerate(inputs):
        step = 1e-5 * max(abs(x_i), 1)
        low, high = [
            onp.array(
                results(
                    *[x_j + sign * step * (i == j) for j, x_j in enumerate(inputs)]
                ),
                dtype=float,
            )
            for sign in (-1, 1)
        ]
        # Compare the changes over the step, since the size of a slope depends on the unit of the input.
        change = (high - low) / 2
        error = onp.abs(jacobian.full()[:, i] * step - change)
        tolerance = 1e-4 * onp.abs(change) + 1e-12 * onp.abs(values)
        assert onp.all(error <= tolerance + 1e-15), (i, error, tolerance)


def test_optimizer_does_not_get_slow_motors_for_free():
    """
    Choose the kv and the size of a motor that turns a propeller shaft at 100 W and 5000 rpm or
    less, so that the battery for one hour and the motor weigh the least.
    """
    opti = asb.Opti()
    rpm = opti.variable(init_guess=3000, lower=300, upper=5000)
    kv = opti.variable(init_guess=300, log_transform=True)
    max_torque = opti.variable(init_guess=0.5, log_transform=True)

    torque = 100 / (rpm * np.pi / 30)
    motor = motor_electric_performance(
        rpm=rpm, torque=torque, kv=kv, **motor_electric_constants(kv, max_torque)
    )
    max_power = 24 * max_torque * kv * np.pi / 30
    mass = (
        mass_motor_electric(max_power, kv, 24, method="ndarc")
        + motor["electrical power"] / 200
    )
    opti.subject_to([motor["voltage"] <= 24, max_torque >= 1.5 * torque])
    opti.minimize(mass)
    sol = opti.solve(verbose=False)

    assert sol(rpm) == pytest.approx(5000, rel=1e-3)
    assert 0.7 < sol(motor["efficiency"]) < 0.95
    assert 0.03 < sol(mass) - sol(motor["electrical power"]) / 200 < 0.3


if __name__ == "__main__":
    pytest.main([__file__])
