import numpy as np
import pytest

import aerosandbox as asb
import aerosandbox.tools.units as u
from aerosandbox.library.propulsion_turbofan import (
    m_dot_corrected_over_m_dot,
    mass_turbofan,
    thrust_specific_fuel_consumption_turbofan,
    thrust_turbofan,
    turbofan_performance,
)


def mass_turbofan_reference(
    m_dot_core_corrected,
    overall_pressure_ratio,
    bypass_ratio,
    diameter_fan,
):
    """
    Independent reimplementation of the turbofan weight model, transcribed directly from
    the source document:

        Drela, M., "Turbofan Weight Model from Historical Data", 11 Nov 2016.
        (Also summarized in the TASOPT documentation, Section "Engine System Weight".)

    Bare weight: Eq. (1) with the frozen-exponent fit constants of Table 2:
        b_m = 1.0, b_pi = 1.0, b_alpha = 1.2,
        W_0 = 1684.5 lb, W_pi = 17.7 lb, W_alpha = 1662.2 lb

    Nacelle weight: Eqs. (21)-(30), with unit weights
        W_inlet = A_inlet (2.5 + 0.0238 d_fan)   [Eq. 22]
        W_fan   = A_fan   1.9                    [Eq. 23]
        W_exit  = A_exit  (2.5 + 0.0363 d_fan)   [Eq. 24]
        W_core  = A_core  1.9                    [Eq. 25]
    where areas are in ft^2, d_fan is in inches, and weights are in lb.

    Accessory / pylon weights: Eqs. (31)-(33) with f_add = f_pylon = 0.10.
    """
    kg_to_lbm = 2.20462262
    m_to_ft = 1 / 0.3048

    ### Bare weight, Eq. (1) + Table 2
    m_dot_lbm_per_sec = m_dot_core_corrected * kg_to_lbm
    W_bare_lbm = (m_dot_lbm_per_sec / 100) ** 1.0 * (
        1684.5
        + 17.7 * (overall_pressure_ratio / 30) ** 1.0
        + 1662.2 * (bypass_ratio / 5) ** 1.2
    )

    ### Nacelle weight, Eqs. (21)-(30)
    d_fan_ft = diameter_fan * m_to_ft
    d_fan_in = d_fan_ft * 12
    d_LPC_ft = d_fan_ft * bypass_ratio**-0.5

    S_nace_sqft = 12 * np.pi * (d_fan_ft / 2) ** 2
    A_inlet_sqft = 0.4 * S_nace_sqft
    A_fan_sqft = 0.2 * S_nace_sqft
    A_exit_sqft = 0.4 * S_nace_sqft
    A_core_sqft = 12 * np.pi * (d_LPC_ft / 2) ** 2

    W_nace_lbm = (
        A_inlet_sqft * (2.5 + 0.0238 * d_fan_in)
        + A_fan_sqft * 1.9
        + A_exit_sqft * (2.5 + 0.0363 * d_fan_in)
        + A_core_sqft * 1.9
    )

    ### Accessory + pylon weights, Eqs. (31)-(33)
    W_bare = W_bare_lbm / kg_to_lbm
    W_nace = W_nace_lbm / kg_to_lbm
    W_add = 0.10 * W_bare
    W_pylon = 0.10 * (W_bare + W_add + W_nace)

    return W_bare + W_add + W_nace + W_pylon


def test_mass_turbofan_matches_drela_source_equations():
    """
    Regression test for the nacelle exit-cowl unit weight: Drela's Eq. (24) is
    `W_exit = A_exit * (2.5 + 0.0363 * d_fan)` [d_fan in inches]. The code previously used
    `2.5 * 0.0363 * d_fan`, overweighting the exit cowl for fan diameters above ~46 in.
    """
    test_points = [
        # (m_dot_core_corrected [kg/s], OPR [-], BPR [-], d_fan [m])
        (364 / (5.95 + 1), 31.2, 5.95, 1.73),  # CFM56-2 class
        (20.0, 25.0, 4.0, 1.0),  # Smaller-engine point; pins diameter scaling
    ]
    for m_dot, opr, bpr, d_fan in test_points:
        assert mass_turbofan(
            m_dot_core_corrected=m_dot,
            overall_pressure_ratio=opr,
            bypass_ratio=bpr,
            diameter_fan=d_fan,
        ) == pytest.approx(
            mass_turbofan_reference(
                m_dot_core_corrected=m_dot,
                overall_pressure_ratio=opr,
                bypass_ratio=bpr,
                diameter_fan=d_fan,
            ),
            rel=1e-12,
        )


def test_mass_turbofan_pinned_value_cfm56_2():
    """
    Pins the model output for the CFM56-2-class example from the module's __main__ block.
    (Actual CFM56-2: ~2200 kg bare, ~3400 kg installed; the model gives ~3034 kg.)
    """
    mass = mass_turbofan(
        m_dot_core_corrected=364 / (5.95 + 1),
        overall_pressure_ratio=31.2,
        bypass_ratio=5.95,
        diameter_fan=1.73,
    )
    assert mass == pytest.approx(3034.05742523422, rel=1e-9)


@pytest.mark.parametrize(
    "weight_lb, thrust_lbf",
    [
        (670, 3621),  # Williams FJ44-4A
        (3835, 11870),  # GE J79-GE-17
        (4584, 18820),  # GE CF34-10E5
        (5216, 26300),  # CFM56-7B26
        (19316, 115540),  # GE90-115B
    ],
)
def test_thrust_turbofan_against_real_engines(weight_lb, thrust_lbf):
    """
    Engines from the dataset of the regression, `library/datasets/turbine_engines/data.xlsx`.
    Its residuals have a standard deviation of a factor of 1.4. The thrust used to be 168 times
    too high, because the study took pounds of force for horsepower.
    """
    ratio = thrust_turbofan(weight_lb * u.lbm) / (thrust_lbf * u.lbf)
    assert 1 / 1.5 < ratio < 1.5


def test_thrust_specific_fuel_consumption_turbofan():
    """
    CFM56-7B26 at sea-level static: 0.38 lb/(lbf hr), at a bypass ratio of 5.1 (from the
    dataset of the regression, as above). Units are kg/(N s).
    """
    assert thrust_specific_fuel_consumption_turbofan(
        mass_turbofan=5216 * u.lbm, bypass_ratio=5.1
    ) == pytest.approx(0.38 * u.lbm / u.lbf / u.hour, rel=0.1)


def test_m_dot_corrected_over_m_dot():
    """
    Corrected mass flow is m_dot * sqrt(T / T_ref) / (p / p_ref). At reference conditions, the ratio
    is 1; at 4 times the pressure and temperature, it is 1/2.
    """
    assert m_dot_corrected_over_m_dot(
        temperature_total_2=273.15 + 15, pressure_total_2=101325
    ) == pytest.approx(1)
    assert m_dot_corrected_over_m_dot(
        temperature_total_2=4 * (273.15 + 15), pressure_total_2=4 * 101325
    ) == pytest.approx(0.5)


def op_point_at(mach, altitude_ft, temperature_deviation=0.0):
    atmosphere = asb.Atmosphere(
        altitude=altitude_ft * u.foot, temperature_deviation=temperature_deviation
    )
    return asb.OperatingPoint(atmosphere, velocity=mach * atmosphere.speed_of_sound())


tsfc_unit = u.lbm / u.lbf / u.hour


@pytest.mark.parametrize(
    "thrust_static, bypass_ratio, tsfc_static, mach, altitude, thrust, tsfc",
    [
        (26300, 5.1, 0.38, 0.80, 35000, 5480, None),  # CFM56-7B26
        (24200, 5.3, 0.37, 0.80, 35000, 5480, 0.627),  # CFM56-7B24
        (34000, 6.4, 0.33, 0.80, 35000, 7100, 0.545),  # CFM56-5C4
        (57860, 5.15, 0.334, 0.80, 35000, 11810, 0.576),  # CF6-80C2A1
        (88870, 8.4, None, 0.83, 35000, 17500, None),  # GE90-85B
        (20850, 1.72, 0.50, 0.80, 35000, 5240, 0.736),  # JT8D-217C
        (15500, 1.04, 0.59, 0.80, 30000, 4920, 0.810),  # JT8D-15A
        (54750, 4.8, 0.36, 0.85, 35000, 12250, 0.639),  # JT9D-7R4G2
    ],
)
def test_turbofan_performance_in_cruise(
    thrust_static, bypass_ratio, tsfc_static, mach, altitude, thrust, tsfc
):
    """
    Published cruise ratings [lbf, lb/(lbf hr), ft], from the dataset
    `library/datasets/turbine_engines/data.xlsx`. Engines whose takeoff rating is far from that of
    their family are up to 50% off; see `studies/EngineLapseStudies`.
    """
    engine = turbofan_performance(
        op_point_at(mach, altitude),
        thrust_static=thrust_static * u.lbf,
        bypass_ratio=bypass_ratio,
        thrust_specific_fuel_consumption_static=(
            tsfc_static * tsfc_unit if tsfc_static is not None else None
        ),
    )
    assert engine["thrust"] / u.lbf == pytest.approx(thrust, rel=0.08)
    if tsfc is not None:
        assert engine["fuel_flow"] / engine["thrust"] / tsfc_unit == pytest.approx(
            tsfc, rel=0.08
        )


@pytest.mark.parametrize(
    "mach, altitude, thrust, fuel_flow_full, thrust_part, fuel_flow_part",
    [
        (0.0, 0, 28928.1, 8662.3, 13499.8, 3673.3),
        (0.2, 0, 26469.0, 10231.7, 12352.2, 4564.4),
        (0.4, 10000, 15976.3, 7221.2, 7455.7, 3391.4),
        (0.8, 35000, 5409.2, 3020.9, 2524.3, 1549.7),
    ],
)
def test_turbofan_performance_from_takeoff_to_cruise(
    mach, altitude, thrust, fuel_flow_full, thrust_part, fuel_flow_part
):
    """
    The engine deck `turbofan_28k.csv` of NASA's Aviary [lbf, lb/hr, ft]. Its bypass ratio is
    estimated from its thrust per unit airflow.
    """
    op_point = op_point_at(mach, altitude)
    inputs = dict(
        thrust_static=28928.1 * u.lbf,
        bypass_ratio=9.2,
        thrust_specific_fuel_consumption_static=8662.3 / 28928.1 * tsfc_unit,
    )
    full = turbofan_performance(op_point, **inputs)
    assert full["thrust"] == full["thrust_available"]
    assert full["thrust"] / u.lbf == pytest.approx(thrust, rel=0.14)
    assert full["fuel_flow"] / full["thrust"] / tsfc_unit == pytest.approx(
        fuel_flow_full / thrust, rel=0.03
    )

    part = turbofan_performance(op_point, throttle=thrust_part / thrust, **inputs)
    assert part["fuel_flow"] / full["fuel_flow"] == pytest.approx(
        fuel_flow_part / fuel_flow_full, rel=0.05
    )


def test_turbofan_performance_static_and_on_hot_days():
    """
    Static at sea level, the rating is met exactly. It holds up to about ISA + 15 K, and then falls
    by about 1% per Kelvin, also in cruise.
    """
    for mach, altitude in [(0.0, 0), (0.8, 35000)]:
        thrust, warm, hot = [
            turbofan_performance(op_point_at(mach, altitude, dT), 1e5, 5)["thrust"]
            / turbofan_performance(op_point_at(mach, altitude), 1e5, 5)["thrust"]
            for dT in (0, 5, 35)
        ]
        assert warm == pytest.approx(1, abs=0.005)
        assert 0.75 < hot < 0.87

    static = turbofan_performance(op_point_at(0, 0), 1e5, 5)
    assert static["thrust"] == pytest.approx(1e5, rel=1e-3)
    assert static["fuel_flow"] / 1e5 / tsfc_unit == pytest.approx(0.36, abs=0.02)

    idle = turbofan_performance(op_point_at(0, 0), 1e5, 5, throttle=0)
    assert idle["thrust"] == 0
    assert 0 < idle["fuel_flow"] < 0.1 * static["fuel_flow"]


def test_turbofan_performance_in_optimization():
    """
    The best altitude and speed for the range of a small airliner, with a drag polar that rises
    steeply above Mach 0.78. It must agree with a search over a grid.
    """

    def fuel_per_distance(altitude, mach, np):
        atmosphere = asb.Atmosphere(altitude=altitude)
        op_point = asb.OperatingPoint(
            atmosphere, velocity=mach * atmosphere.speed_of_sound()
        )
        qS = op_point.dynamic_pressure() * 125
        CD = 0.022 + 0.04 * (65e3 * 9.81 / qS) ** 2 + 0.002 * np.exp(40 * (mach - 0.8))
        available = turbofan_performance(op_point, 2 * 121e3, 5.1)["thrust_available"]
        throttle = qS * CD / available
        engine = turbofan_performance(op_point, 2 * 121e3, 5.1, throttle=throttle)
        return engine["fuel_flow"] / op_point.velocity, throttle

    opti = asb.Opti()
    altitude = opti.variable(init_guess=8000, lower_bound=0, upper_bound=14000)
    mach = opti.variable(init_guess=0.6, lower_bound=0.3, upper_bound=0.9)
    fuel, throttle = fuel_per_distance(altitude, mach, asb.numpy)
    opti.subject_to(throttle < 0.95)
    opti.minimize(fuel * 1e3)
    sol = opti.solve(verbose=False)

    fuel_grid, throttle_grid = fuel_per_distance(
        *np.meshgrid(np.linspace(6000, 13000, 141), np.linspace(0.6, 0.85, 101)), np
    )
    best = np.min(fuel_grid[throttle_grid < 0.95])
    assert sol(fuel) == pytest.approx(best, rel=1e-3)
    assert 0.7 < sol(mach) < 0.8
    assert 9000 < sol(altitude) < 13000


if __name__ == "__main__":
    pytest.main([__file__])
