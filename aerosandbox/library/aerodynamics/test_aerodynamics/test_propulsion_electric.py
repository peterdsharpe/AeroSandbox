import warnings

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u
from aerosandbox.library.propulsion_electric import (
    electric_propeller_propulsion_analysis,
    mass_battery_pack,
    mass_ESC,
    mass_motor_electric,
    mass_wires,
    motor_electric_constants,
    motor_electric_performance,
    motor_propeller_battery_performance,
    motor_resistance_from_no_load_current,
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


def test_motor_propeller_battery_against_motor_test():
    """
    Compares with the maker's test of the T-Motor MN3510 KV360 at 14.8 V, with a 14x4.8 propeller of which only the
    size is known: https://store.tmotor.com/goods.php?id=337 (as of December 2026).

    For a given thrust, the rpm is within 10%, and the current within 21%. This also holds for three other pairs of
    motor and propeller there: MN3510 KV360 with 15x5, MN3510 KV630 with 13x4.4, and MN2212 KV920 with 9.5x4.5.
    """
    thrust = np.array([280, 870]) * 9.81e-3  # At 50% and 100% throttle, from grams
    performance = motor_propeller_battery_performance(
        propeller=asb.Propeller.from_diameter_and_pitch(14 * u.inch, 4.8 * u.inch),
        op_point=asb.OperatingPoint(velocity=0),
        battery_voltage=14.8,
        kv=360,
        resistance=0.188,
        no_load_current=0.4,
        thrust=thrust,
    )
    np.testing.assert_allclose(performance["rpm"], [2600, 4600], rtol=0.10)
    np.testing.assert_allclose(performance["battery current"], [1.2, 5.7], rtol=0.21)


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
        analyze(throttle=[0, 0.001])
    with pytest.raises(ValueError, match="battery can't give the power"):
        analyze(thrust=5, battery_resistance=1)
    with pytest.warns(UserWarning, match="throttle of more than 1"):
        assert analyze(thrust=7, battery_voltage=7.4)["throttle"] > 1


def test_gearbox_ratio_is_a_reduction():
    """
    The propeller turns `gearbox_ratio` times slower than the motor, so the motor delivers
    the same shaft power at `gearbox_ratio` times less torque.
    """
    kwargs = {
        "total_thrust": 1000,
        "n_engines": 2,
        "propeller_diameter": 2.0,
        "op_point": asb.OperatingPoint(velocity=50),
        "motor_kv": 100,
        "motor_no_load_current": 1,
        "motor_resistance": 0.05,
        "wire_resistance": 0.01,
        "battery_voltage": 400,
    }
    direct = electric_propeller_propulsion_analysis(**kwargs)
    geared = electric_propeller_propulsion_analysis(**kwargs, gearbox_ratio=5)

    assert geared["propeller_rpm"] == pytest.approx(direct["propeller_rpm"])
    assert geared["motor_rpm"] == pytest.approx(5 * geared["propeller_rpm"])
    assert geared["motor_torque_per_motor"] == pytest.approx(
        direct["motor_torque_per_motor"] / 5
    )


def test_electric_propeller_propulsion_analysis_in_hover():
    """At zero airspeed, this used to raise a ZeroDivisionError."""
    result = electric_propeller_propulsion_analysis(
        total_thrust=100.0,
        n_engines=4,
        propeller_diameter=0.6,
        op_point=asb.OperatingPoint(velocity=0.0),
        motor_kv=200,
        motor_no_load_current=1,
        motor_resistance=0.05,
        wire_resistance=0.01,
        battery_voltage=40,
    )
    disc_area = 4 * np.pi / 4 * 0.6**2
    ideal_power = 100**1.5 / (2 * 1.225 * disc_area) ** 0.5
    assert result["shaft_power"] == pytest.approx(ideal_power / 0.90, rel=1e-3)
    assert result["battery_power"] > result["shaft_power"]


@pytest.mark.parametrize(
    "name, mass, torque, kv, resistance",
    [
        ("T-Motor MN2806 KV400", 0.046, 0.220, 400, 0.645),
        ("KDE 3510XF-715", 0.175, 0.594, 715, 0.054),
        ("T-Motor MN8014 KV100", 0.392, 4.83, 100, 0.065),
        ("T-Motor U15II KV80", 1.74, 16.6, 80, 0.017),
        ("EMRAX 228", 12.9, 220, 10.14, 0.0322),
        ("EMRAX 348", 43.1, 1000, 3.18, 0.0604),
    ],
)
def test_motor_sizing_from_torque_against_real_motors(
    name, mass, torque, kv, resistance
):
    """
    Data of the makers; see `studies/MotorMassFits`, which used 151 motors. Over
    this range of torques, the mass law of NDARC scatters by about 30%, and the resistance by a
    factor of 1.5.
    """
    voltage = 50.0
    max_power = torque * kv * np.pi / 30 * voltage
    mass_ratio = (
        mass_motor_electric(max_power, kv_rpm_volt=kv, voltage=voltage, method="ndarc")
        / mass
    )
    assert 1 / 1.8 < mass_ratio < 1.8

    resistance_ratio = motor_electric_constants(kv, torque)["resistance"] / resistance
    assert 1 / 2 < resistance_ratio < 2


def test_mass_motor_electric_ndarc():
    """
    Johnson, "NDARC: NASA Design and Analysis of Rotorcraft", NASA/TP-2015-218751, Section 22-4:
    W = 0.5382 Q^0.8129, in pounds and foot-pounds. At 100 ft-lb, this is 22.7 lb.
    """
    omega = 300.0  # rad/s
    kwargs = {"kv_rpm_volt": 10, "voltage": omega * 30 / np.pi / 10, "method": "ndarc"}
    mass = mass_motor_electric(100 * u.foot * u.lbf * omega, **kwargs)
    assert mass == pytest.approx(0.5382 * 100**0.8129 * u.lbm)
    assert mass / u.lbm == pytest.approx(22.7, abs=0.1)

    # A motor that turns at half the speed needs twice the torque for the same power.
    kwargs["kv_rpm_volt"] /= 2
    slow = mass_motor_electric(100 * u.foot * u.lbf * omega, **kwargs)
    assert slow == pytest.approx(2**0.8129 * mass)


def test_mass_motor_electric_ignored_inputs():
    """The methods that only use the power used to ignore `kv_rpm_volt` without a word."""
    for method in ["hobbyking", "burton"]:
        with pytest.warns(UserWarning, match="ndarc"):
            mass_motor_electric(600, kv_rpm_volt=25, method=method)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mass_motor_electric(600)
        mass_motor_electric(600, method="astroflight")

    with pytest.raises(ValueError, match="voltage"):
        mass_motor_electric(600, kv_rpm_volt=25, method="ndarc")


def test_motor_electric_performance():
    """
    Drela, "First-Order DC Electric Motor Model": speed = kv (V - I R), torque = (I - I0) / kv. By
    hand, for 10 V, 20 A, 1000 rpm/V, 0.05 ohm and 0.5 A: 9000 rpm, and 19.5 A * 9.549e-3 N m/A.
    """
    kwargs = {"kv": 1000, "resistance": 0.05, "no_load_current": 0.5}
    result = motor_electric_performance(voltage=10, current=20, **kwargs)
    assert result["rpm"] == pytest.approx(9000)
    assert result["torque"] == pytest.approx(0.18621, rel=1e-4)
    assert result["efficiency"] == pytest.approx(0.9 * 19.5 / 20)
    assert result["waste heat"] == pytest.approx(200 * (1 - 0.8775))

    # Any two inputs give the same operating point.
    for inputs in [("voltage", "rpm"), ("voltage", "torque"), ("rpm", "torque")]:
        same = motor_electric_performance(**{k: result[k] for k in inputs}, **kwargs)
        assert same == pytest.approx(result)


def test_motor_resistance_from_no_load_current():
    """The formula of Gates et al., at 1 A and at 2 A."""
    assert motor_resistance_from_no_load_current(1) == pytest.approx(0.0467)
    assert motor_resistance_from_no_load_current(2) == pytest.approx(0.01258, rel=1e-3)


def test_mass_ESC():
    """
    Against the data of the fit: ESCs of T-Motor (AT, Alpha, V and Thunder series), from the pages of the
    products at https://store.tmotor.com. (Before, `mass_ESC()` gave 0.3 to 0.5 of the mass of ESCs up to
    1.3 kW.)
    """
    data = [  # Peak current [A], highest number of cells in series, mass with cables [g]
        *[(25, 3, 19), (40, 3, 37), (40, 6, 54.5), (60, 6, 62.8), (80, 12, 73)],
        *[(100, 12, 110), (120, 12, 359.5), (60, 24, 360), (40, 14, 69), (60, 14, 85)],
        *[(80, 14, 110), (130, 14, 170), (160, 14, 295), (200, 14, 470)],
        *[(65, 24, 283.5), (135, 24, 460.5), (200, 24, 748), (220, 24, 620)],
        (300, 24, 870),
    ]
    current, n_cells, mass = np.array(data).T
    ratio = mass_ESC(current * 3.7 * n_cells) / (mass / 1000)
    assert np.mean(np.log(ratio)) == pytest.approx(0, abs=0.03)
    assert np.sqrt(np.mean(np.log(ratio) ** 2)) < 0.34


def test_mass_battery_pack():
    """1 kWh, at 240 Wh/kg of the cells, which are 70% of the pack: 5.95 kg."""
    assert mass_battery_pack(1000) == pytest.approx(5.952, abs=1e-3)


def test_mass_wires():
    """
    10 m of bare copper with a drop of 1 V at 100 A: area = rho L I / V = 16.78 mm^2 (AWG 5),
    and so 1.503 kg. Insulation adds to that.
    """
    kwargs = {
        "wire_length": 10,
        "max_current": 100,
        "allowable_voltage_drop": 1,
        "material": "copper",
    }
    bare = mass_wires(**kwargs, insulated=False)
    assert bare == pytest.approx(10 * 16.78e-6 * 8960)

    # A layer of silicone rubber of 0.2 mm around a conductor with a diameter of 4.62 mm
    insulation = np.pi * 4.82e-3 * 0.2e-3 * 10 * 1700
    assert mass_wires(**kwargs) == pytest.approx(bare + insulation, rel=0.02)


if __name__ == "__main__":
    pytest.main([__file__])
