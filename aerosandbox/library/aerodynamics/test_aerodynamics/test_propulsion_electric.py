import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox.library.propulsion_electric import (
    electric_propeller_propulsion_analysis,
    mass_motor_electric,
    motor_propeller_battery_performance,
)


def test_mass_motor_electric_known_methods():
    assert mass_motor_electric(1000, method="burton") == pytest.approx(
        0.24224806201550386
    )
    assert mass_motor_electric(1000, method="hobbyking") == pytest.approx(
        0.2025349606824973
    )
    assert mass_motor_electric(
        1000, kv_rpm_volt=1000, voltage=20, method="astroflight"
    ) == pytest.approx(0.49119999999999997)


def test_mass_motor_electric_bad_method_raises():
    """
    Regression test: an unrecognized `method` used to fall off the end of the
    if/elif chain and silently return None.
    """
    with pytest.raises(ValueError, match="method"):
        mass_motor_electric(1000, method="hobby_king")  # [sic]: typo'd method


def test_electric_propeller_propulsion_analysis_documented_keys():
    """
    The function returns locals(); check that the keys called out in the
    docstring are actually present.
    """
    result = electric_propeller_propulsion_analysis(
        total_thrust=1000,
        n_engines=2,
        propeller_diameter=2.0,
        op_point=asb.OperatingPoint(velocity=50),
        motor_kv=100,
        motor_no_load_current=1,
        motor_resistance=0.05,
        wire_resistance=0.01,
        battery_voltage=400,
    )
    for key in [
        "air_power",
        "shaft_power",
        "motor_electrical_power",
        "esc_electrical_power",
        "battery_power",
        "battery_current",
        "propeller_efficiency",
        "motor_efficiency",
        "wire_efficiency",
        "overall_efficiency",
    ]:
        assert key in result
        assert result[key] > 0


motor_and_battery = {
    "battery_voltage": 11.1,
    "kv": 920,
    "resistance": 0.142,
    "no_load_current": 0.5,
    "battery_resistance": 0.05,
}


@pytest.mark.parametrize(
    "diameter, pitch, kv, resistance, no_load_current, measurements",
    [
        (
            *(14, 4.8, 360, 0.188, 0.4),
            [(280, 2600, 1.2), (870, 4600, 5.7)],
        ),
        (
            *(13, 4.4, 630, 0.065, 0.5),
            [(540, 4500, 3.4), (1500, 7300, 14)],
        ),
    ],
)
def test_motor_propeller_battery_against_motor_test(
    diameter, pitch, kv, resistance, no_load_current, measurements
):
    """
    Compares with the maker's test of the T-Motor MN3510, KV360 and KV630, at 14.8 V, with propellers of which only the
    size is known: https://store.tmotor.com/goods.php?id=337 (as of December 2026). Columns: thrust [grams], rpm,
    current [amps].

    For a given thrust, the rpm is within 10%, and the current within 21%.
    """
    thrust, rpm, current = np.array(measurements).T
    performance = motor_propeller_battery_performance(
        propeller=asb.Propeller.from_diameter_and_pitch(
            diameter * u.inch, pitch * u.inch, airfoil=asb.KulfanAirfoil("naca4412")
        ),
        op_point=asb.OperatingPoint(velocity=0),
        battery_voltage=14.8,
        kv=kv,
        resistance=resistance,
        no_load_current=no_load_current,
        thrust=thrust * 9.81e-3,
    )
    np.testing.assert_allclose(performance["rpm"], rpm, rtol=0.10)
    np.testing.assert_allclose(performance["battery current"], current, rtol=0.21)


def test_motor_propeller_battery_consistency():
    """
    Throttle and thrust give the same operating point, and the energy balance closes.
    """
    inputs = {
        "propeller": asb.Propeller.from_diameter_and_pitch(
            9 * u.inch, 6 * u.inch, airfoil=asb.KulfanAirfoil("naca4412")
        ),
        "op_point": asb.OperatingPoint(velocity=np.array([0, 15])),
        **motor_and_battery,
    }
    a = motor_propeller_battery_performance(throttle=0.7, **inputs)
    b = motor_propeller_battery_performance(thrust=a["thrust"], **inputs)
    np.testing.assert_allclose(b["throttle"], 0.7, rtol=1e-6)
    np.testing.assert_allclose(b["rpm"], a["rpm"], rtol=1e-6)
    np.testing.assert_allclose(b["battery power"], a["battery power"], rtol=1e-6)

    np.testing.assert_allclose(a["motor voltage"], 0.7 * a["battery voltage"])
    np.testing.assert_allclose(
        a["battery power"],
        a["shaft power"] / a["motor efficiency"] / 0.98 / a["battery efficiency"],
    )
    np.testing.assert_allclose(
        a["overall efficiency"][1:],
        (a["thrust"] * np.array([0, 15]) / a["battery power"])[1:],
    )


def test_motor_propeller_battery_in_opti():
    """
    Finds the propeller for a drone's cruise that takes the least battery power.
    """
    op_point = asb.OperatingPoint(velocity=15)

    opti = asb.Opti()
    diameter = opti.variable(
        init_guess=10 * u.inch, lower_bound=5 * u.inch, upper_bound=12 * u.inch
    )
    pitch = opti.variable(init_guess=6 * u.inch, lower_bound=2 * u.inch)
    throttle = opti.variable(init_guess=0.5, lower_bound=0, upper_bound=1)
    propeller = asb.Propeller.from_diameter_and_pitch(
        diameter, pitch, airfoil=asb.KulfanAirfoil("naca4412")
    )
    performance = motor_propeller_battery_performance(
        propeller, op_point, throttle=throttle, opti=opti, **motor_and_battery
    )
    opti.subject_to([performance["thrust"] == 2, pitch < diameter])
    opti.minimize(performance["battery power"] / 50)
    sol = opti.solve(verbose=False)

    def analyze(diameter, pitch):
        return motor_propeller_battery_performance(
            asb.Propeller.from_diameter_and_pitch(
                diameter, pitch, airfoil=asb.KulfanAirfoil("naca4412")
            ),
            op_point,
            thrust=2,
            **motor_and_battery,
        )

    # The station next to the hub has two solutions here, with different stall, so the results differ by 0.1%
    check = analyze(sol(diameter), sol(pitch))
    assert check["throttle"] == pytest.approx(sol(throttle), rel=2e-3)
    assert check["battery power"] == pytest.approx(
        sol(performance["battery power"]), rel=2e-3
    )


def test_motor_propeller_battery_bad_inputs():
    propeller = asb.Propeller.from_diameter_and_pitch(
        9 * u.inch, 6 * u.inch, airfoil=asb.KulfanAirfoil("naca4412")
    )
    op_point = asb.OperatingPoint(velocity=0)

    def analyze(**kwargs):
        return motor_propeller_battery_performance(
            propeller, op_point, **{**motor_and_battery, **kwargs}
        )

    with pytest.raises(ValueError, match="exactly one"):
        analyze()
    with pytest.raises(ValueError, match="exactly one"):
        analyze(throttle=0.5, thrust=1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        analyze(throttle=50)
    with pytest.raises(
        ValueError,
        match="thrust = 1e\\+04. This thrust is out of the propeller's reach",
    ):
        analyze(thrust=1e4)
    with pytest.raises(ValueError, match="throttle = 0, 0.001. Either the motor's"):
        analyze(throttle=[0, 0.001, 0.5])
    with pytest.raises(ValueError, match="battery can't give the power"):
        analyze(thrust=5, battery_resistance=1)
    with pytest.warns(UserWarning, match="throttle of more than 1"):
        assert analyze(thrust=7, battery_voltage=7.4)["throttle"] > 1


if __name__ == "__main__":
    pytest.main([__file__])
