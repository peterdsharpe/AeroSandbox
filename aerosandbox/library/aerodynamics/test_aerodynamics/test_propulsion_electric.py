import warnings
from typing import Any, TypedDict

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


def test_mass_motor_electric_fits():
    """
    Burton (4128 W/kg), and Gates et al. (2.464 kg for each A/(rpm/V), plus 0.368 kg), by hand, for 1
    kW; the fit to Hobbyking's motors, against version 4.3. The defaults of Gates' method are 1000
    rpm/V and 20 V.
    """
    assert mass_motor_electric(1000, method="burton") == pytest.approx(1000 / 4128)
    assert mass_motor_electric(1000) == pytest.approx(0.20253496, rel=1e-6)
    assert mass_motor_electric(1000, method="hobbyking") == mass_motor_electric(1000)
    assert mass_motor_electric(
        1000, kv=200, voltage=40, method="astroflight"
    ) == pytest.approx(2.464 * 25 / 200 + 0.368)
    assert mass_motor_electric(1000, method="astroflight") == pytest.approx(
        2.464 * 50 / 1000 + 0.368
    )


def test_mass_motor_electric_bad_method_raises():
    """
    Regression test: an unrecognized `method` used to fall off the end of the
    if/elif chain and silently return None.
    """
    with pytest.raises(ValueError, match="method"):
        mass_motor_electric(1000, method="hobby_king")  # ty: ignore[invalid-argument-type]  # [sic]: typo'd method, on purpose


def test_electric_propeller_propulsion_analysis_by_hand():
    """
    From thrust to battery: momentum theory with 90% of its efficiency, a propeller tip at 60% of
    the speed of sound, the motor (as in `test_motor_electric_performance`), an ESC with 95%, wires
    with I^2 R, and a battery with 97%.
    """
    thrust, V, diameter, battery_voltage = 1000, 50, 2.0, 400
    atmosphere = asb.Atmosphere(altitude=2000)
    result = electric_propeller_propulsion_analysis(
        total_thrust=thrust,
        n_engines=2,
        propeller_diameter=diameter,
        op_point=asb.OperatingPoint(atmosphere, velocity=V),
        kv=100,
        no_load_current=1,
        resistance=0.05,
        wire_resistance=0.4,
        battery_voltage=battery_voltage,
        gearbox_ratio=3,
        gearbox_efficiency=0.96,
        propeller_tip_mach=0.6,
        esc_efficiency=0.95,
        battery_discharge_efficiency=0.97,
    )
    ### Propellers
    area = 2 * np.pi / 4 * diameter**2
    V_wake = (V**2 + 2 * thrust / (atmosphere.density() * area)) ** 0.5
    shaft_power = thrust * (V + V_wake) / 2 / 0.90
    rpm = 0.6 * atmosphere.speed_of_sound() / (np.pi * diameter) * 60

    ### Motors, of which each drives a propeller
    omega = 3 * rpm * np.pi / 30
    kv = 100 * np.pi / 30
    torque = shaft_power / 2 / 0.96 / omega
    current = torque * kv + 1
    motor_power = 2 * current * (omega / kv + current * 0.05)

    ### Wires and battery
    esc_power = motor_power / 0.95
    wire_loss = (esc_power / battery_voltage) ** 2 * 0.4
    battery_power = (esc_power + wire_loss) / 0.97
    expected = {
        "air_power": thrust * V,
        "propeller_wake_velocity": V_wake,
        "propeller_wake_dynamic_pressure": atmosphere.density() * V_wake**2 / 2,
        "shaft_power": shaft_power,
        "propeller_rpm": rpm,
        "J": V / (rpm / 60 * diameter),  # As in `BladeElementMomentum`
        "motor_rpm": 3 * rpm,
        "motor_torque_per_motor": torque,
        "motor_electrical_power": motor_power,
        "esc_electrical_power": esc_power,
        "wire_power_loss": wire_loss,
        "battery_power": battery_power,
        "battery_current": battery_power / battery_voltage,
        "propeller_efficiency": thrust * V / shaft_power,
        "motor_efficiency": shaft_power / motor_power,
        "wire_efficiency": 1 - wire_loss / (esc_power + wire_loss),
        "overall_efficiency": thrust * V / battery_power,
    }
    assert {key: result[key] for key in expected} == pytest.approx(expected)

    # Keys of 4.x that are gone say what to use: 4.x's advance ratio was V / (omega R), pi times less
    with pytest.raises(KeyError, match="'J'.* pi times"):
        result["propeller_advance_ratio"]
    with pytest.raises(KeyError, match="input"):
        result.get("op_point")


class MotorAndBattery(TypedDict):
    battery_voltage: float
    kv: float
    resistance: float
    no_load_current: float
    battery_resistance: float


motor_and_battery = MotorAndBattery(
    battery_voltage=11.1,
    kv=920,
    resistance=0.142,
    no_load_current=0.5,
    battery_resistance=0.05,
)


class SimpleAirfoil(asb.Airfoil):
    """
    An airfoil with a polar in closed form, which is much faster than NeuralFoil. For tests of how
    motor, propeller, and battery match, for which any polar will do.
    """

    def get_aero_from_neuralfoil(self, *, alpha_deg, **kwargs):
        return {
            "CL": 2 * np.sind(2 * (alpha_deg + 4)),
            "CD": 0.02 + 2 * np.sind(alpha_deg) ** 2,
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
    np.testing.assert_allclose(performance["battery_current"], [1.2, 5.7], rtol=0.21)


def test_motor_propeller_battery_consistency():
    """
    Throttle and thrust give the same operating point, and the energy balance closes.
    """
    propeller = asb.Propeller.from_diameter_and_pitch(
        9 * u.inch, 6 * u.inch, airfoil=SimpleAirfoil("naca4412")
    )
    op_point = asb.OperatingPoint(velocity=np.array([0, 15]))

    a = motor_propeller_battery_performance(
        propeller, op_point, throttle=0.7, esc_efficiency=0.9, **motor_and_battery
    )
    b = motor_propeller_battery_performance(
        propeller, op_point, thrust=a["thrust"], esc_efficiency=0.9, **motor_and_battery
    )
    np.testing.assert_allclose(b["throttle"], 0.7, rtol=1e-6)
    np.testing.assert_allclose(b["rpm"], a["rpm"], rtol=1e-6)
    np.testing.assert_allclose(b["battery_power"], a["battery_power"], rtol=1e-6)
    with pytest.raises(KeyError, match="'battery power' is now 'battery_power'"):  # Its key before version 5
        a.get("battery power")

    np.testing.assert_allclose(a["motor_voltage"], 0.7 * a["battery_voltage"])
    np.testing.assert_allclose(
        a["battery_power"],
        a["shaft_power"] / a["motor_efficiency"] / 0.9 / a["battery_efficiency"],
    )
    np.testing.assert_allclose(
        a["overall_efficiency"][1:],
        (a["thrust"] * np.array([0, 15]) / a["battery_power"])[1:],
    )


def test_motor_propeller_battery_in_opti():
    """
    Finds the propeller for a drone's cruise that takes the least battery power.
    """
    op_point = asb.OperatingPoint(velocity=15)

    opti = asb.Opti()
    diameter = opti.variable(
        init_guess=10 * u.inch, lower=5 * u.inch, upper=12 * u.inch
    )
    pitch = opti.variable(init_guess=6 * u.inch, lower=2 * u.inch)
    throttle = opti.variable(init_guess=0.5, lower=0, upper=1)
    propeller = asb.Propeller.from_diameter_and_pitch(
        diameter, pitch, airfoil=SimpleAirfoil("naca4412")
    )
    performance = motor_propeller_battery_performance(
        propeller, op_point, throttle=throttle, **motor_and_battery
    )
    opti.subject_to([performance["thrust"] == 2, pitch < diameter])
    opti.minimize(performance["battery_power"] / 50)
    sol = opti.solve(verbose=False)

    def analyze(diameter, pitch):
        return motor_propeller_battery_performance(
            asb.Propeller.from_diameter_and_pitch(
                diameter, pitch, airfoil=SimpleAirfoil("naca4412")
            ),
            op_point,
            thrust=2,
            **motor_and_battery,
        )

    check = analyze(sol(diameter), sol(pitch))
    assert check["throttle"] == pytest.approx(sol(throttle), rel=1e-5)
    assert check["battery_power"] == pytest.approx(
        sol(performance["battery_power"]), rel=1e-5
    )
    # Propellers of a slightly different size, at the same thrust, take more power.
    for a, b in [(1, 0.95), (1, 1.05), (0.95, 1), (1.05, 1)]:
        neighbor = analyze(a * sol(diameter), b * sol(pitch))
        assert neighbor["battery_power"] > check["battery_power"]


def test_motor_propeller_battery_bad_inputs():
    propeller = asb.Propeller.from_diameter_and_pitch(
        9 * u.inch, 6 * u.inch, airfoil=SimpleAirfoil("naca4412")
    )
    op_point = asb.OperatingPoint(velocity=0)

    def analyze(
        battery_voltage=motor_and_battery["battery_voltage"],
        battery_resistance=motor_and_battery["battery_resistance"],
        **throttle_or_thrust,
    ):
        return motor_propeller_battery_performance(
            propeller,
            op_point,
            battery_voltage=battery_voltage,
            kv=motor_and_battery["kv"],
            resistance=motor_and_battery["resistance"],
            no_load_current=motor_and_battery["no_load_current"],
            battery_resistance=battery_resistance,
            **throttle_or_thrust,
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
    def analyze(**gearbox_ratio):
        return electric_propeller_propulsion_analysis(
            total_thrust=1000,
            n_engines=2,
            propeller_diameter=2.0,
            op_point=asb.OperatingPoint(velocity=50),
            kv=100,
            no_load_current=1,
            resistance=0.05,
            wire_resistance=0.01,
            battery_voltage=400,
            **gearbox_ratio,
        )

    direct = analyze()
    geared = analyze(gearbox_ratio=5)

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
        kv=200,
        no_load_current=1,
        resistance=0.05,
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
        mass_motor_electric(max_power, kv=kv, voltage=voltage, method="ndarc")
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
    kwargs = {"kv": 10, "voltage": omega * 30 / np.pi / 10, "method": "ndarc"}
    mass = mass_motor_electric(100 * u.foot * u.lbf * omega, **kwargs)
    assert mass == pytest.approx(0.5382 * 100**0.8129 * u.lbm)
    assert mass / u.lbm == pytest.approx(22.7, abs=0.1)

    # A motor that turns at half the speed needs twice the torque for the same power.
    kwargs["kv"] /= 2
    slow = mass_motor_electric(100 * u.foot * u.lbf * omega, **kwargs)
    assert slow == pytest.approx(2**0.8129 * mass)


def test_mass_motor_electric_ignored_inputs():
    """The methods that only use the power used to ignore `kv` without a word."""
    for method in ["hobbyking", "burton"]:
        with pytest.warns(UserWarning, match="ndarc"):
            mass_motor_electric(600, kv=25, method=method)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mass_motor_electric(600)
        mass_motor_electric(600, method="astroflight")

    with pytest.raises(ValueError, match="voltage"):
        mass_motor_electric(600, kv=25, method="ndarc")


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
    assert result["waste_heat"] == pytest.approx(200 * (1 - 0.8775))

    # Names before version 5: a key with spaces raises an error that names the new one, and the old names of the
    # motor's constants work, with a warning
    with pytest.raises(KeyError, match="'waste heat' is now 'waste_heat'"):
        result["waste heat"]
    with pytest.raises(KeyError, match="'shaft_power'"):
        "shaft power" in result
    with pytest.warns(DeprecationWarning, match="`kv_rpm_volt` is now `kv`"):
        constants = motor_electric_constants(kv_rpm_volt=300, max_torque=1.5)  # ty: ignore[missing-argument, unknown-argument]
    assert constants == motor_electric_constants(300, 1.5)
    with pytest.warns(DeprecationWarning, match="`kv_rpm_volt` is now `kv`"):
        mass = mass_motor_electric(1000, kv_rpm_volt=200, voltage=40, method="astroflight")  # ty: ignore[unknown-argument]
    assert mass == pytest.approx(2.464 * 25 / 200 + 0.368)
    op_point = asb.OperatingPoint(velocity=10.0)
    new = electric_propeller_propulsion_analysis(100.0, 2, 0.6, op_point, 200, 1, 0.05, 0.01, 40)
    with pytest.warns(DeprecationWarning, match="`motor_kv` is now `kv`"):
        old = electric_propeller_propulsion_analysis(  # ty: ignore[missing-argument]
            100.0, 2, 0.6, op_point, motor_kv=200, motor_no_load_current=1, motor_resistance=0.05,  # ty: ignore[unknown-argument]
            wire_resistance=0.01, battery_voltage=40,
        )  # fmt: skip
    assert old["battery_power"] == new["battery_power"]
    with pytest.raises(KeyError, match="'electrical_power'"):
        new["motor_parameters_per_motor"]["electrical power"]

    # Any two inputs give the same operating point.
    for inputs in [
        ("voltage", "rpm"),
        ("voltage", "torque"),
        ("rpm", "torque"),
        ("rpm", "current"),
    ]:
        same = motor_electric_performance(**{k: result[k] for k in inputs}, **kwargs)
        assert same == pytest.approx(result)

    with pytest.raises(ValueError, match="exactly two"):
        motor_electric_performance(voltage=10)
    with pytest.raises(ValueError, match="current and torque"):
        motor_electric_performance(current=20, torque=0.2)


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
    assert mass_battery_pack(1000, 200, 0.5) == pytest.approx(10)


def test_mass_wires():
    """
    The mass of a bare wire is (density * resistivity) * length^2 * current / voltage drop. This
    product decides which metal is best; it is, in g mOhm/m^2, from Wikipedia, "Electrical
    resistivity and conductivity", section "Resistivity-density product".
    """
    kwargs: dict[str, Any] = {"wire_length": 10, "max_current": 100, "allowable_voltage_drop": 1}
    for material, product in {
        "sodium": 46,
        "lithium": 49,
        "calcium": 52,
        "potassium": 64,
        "beryllium": 66,
        "aluminum": 72,
        "magnesium": 76.3,
        "copper": 150,
        "silver": 166,
        "gold": 427,
        "iron": 757,
    }.items():
        mass = mass_wires(**kwargs, material=material, insulated=False)
        assert mass == pytest.approx(product * 1e-6 * 10**2 * 100, rel=0.01), material
    with pytest.raises(ValueError, match="material"):
        mass_wires(**kwargs, material="wood")  # ty: ignore[invalid-argument-type]  # On purpose

    # Copper: 16.78 mm^2 (AWG 5), and so 1.503 kg. A layer of silicone rubber of 0.2 mm around this
    # conductor of 4.62 mm in diameter adds to that.
    bare = mass_wires(**kwargs, material="copper", insulated=False)
    assert bare == pytest.approx(10 * 16.78e-6 * 8960)
    insulation = np.pi * 4.82e-3 * 0.2e-3 * 10 * 1700
    insulated = mass_wires(**kwargs, material="copper", return_dict=True)
    assert insulated["mass_total"] == pytest.approx(bare + insulation, rel=0.02)
    # The same keys without insulation, with none of it; the inputs, keys before version 5, say what to use
    parts = mass_wires(**kwargs, material="copper", insulated=False, return_dict=True)
    assert list(parts) == list(insulated) and "material" not in dict(parts)
    assert (parts["mass_total"], parts["mass_insulator"], parts["area_insulator"]) == (bare, 0, 0)
    assert parts["radius_insulator"] == parts["radius_conductor"] == insulated["radius_conductor"]
    with pytest.raises(KeyError, match="input"):
        parts["material"]

    # At 6 kV, it has to be 2 mm thick, for a safety factor of 4 on the dielectric strength.
    insulated = mass_wires(
        **kwargs, material="copper", max_voltage=6000, return_dict=True
    )
    assert insulated["insulator_thickness"] == pytest.approx(2e-3, rel=1e-3)
    assert insulated["mass_insulator"] == pytest.approx(
        np.pi * 6.62e-3 * 2e-3 * 10 * 1700, rel=2e-3
    )

    # A stranded wire that is half air is 2^0.5 times as thick. Its insulator, 1 mm of a better
    # material, is a ring around that: the gaps between the strands are air (4.6 counted them as insulator).
    stranded = mass_wires(
        **kwargs,
        material="copper",
        max_voltage=6000,
        wire_packing_factor=0.5,
        insulator_density=1000,
        insulator_dielectric_strength=24e6,
        return_dict=True,
    )
    assert stranded["insulator_thickness"] == pytest.approx(1e-3, rel=1e-2)
    inner = (2 * 16.78e-6 / np.pi) ** 0.5
    outer = inner + stranded["insulator_thickness"]
    assert stranded["mass_insulator"] == pytest.approx(
        np.pi * (outer**2 - inner**2) * 10 * 1000
    )
    # At a low voltage, its strength does not matter, but it cannot be made thinner than this.
    thick = mass_wires(
        **kwargs, max_voltage=10, insulator_min_thickness=3e-3, return_dict=True
    )
    assert thick["insulator_thickness"] == pytest.approx(3e-3, rel=1e-3)


if __name__ == "__main__":
    pytest.main([__file__])
