import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.power_battery import (
    GAS_CONSTANT,
    LG_M50,
    BatteryCell,
    open_circuit_voltage_LG_M50,
)

# A cell with a reversible heat, two RC pairs and round numbers, for the identities
cell = BatteryCell(
    capacity=5 * 3600,
    open_circuit_voltage=open_circuit_voltage_LG_M50,
    series_resistance=0.02,
    rc_resistances=[0.01, 0.005],
    rc_capacitances=[3000, 200],
    activation_energy=3e4,
    reference_temperature=298.15,
    heat_capacity=70,
    entropic_coefficient=lambda s: -1e-4 * (1 - s),
)
environment = dict(ambient_temperature=293.15, thermal_conductance=0.1)


def test_identities():
    """
    At rest, the voltage is the open-circuit one, and the heat is that of the relaxing RC pairs; R(T_ref) = R_ref; and
    the energy balance.
    """
    s = onp.linspace(0, 1, 5)
    rest = cell.performance(0, s, 310.0, [0, 0], **environment)
    assert rest["voltage"] == pytest.approx(
        open_circuit_voltage_LG_M50(s) + (310 - 298.15) * -1e-4 * (1 - s), abs=1e-15
    )
    assert rest["heat"] == pytest.approx(0, abs=1e-15)
    assert rest["state_of_charge_rate"] == 0
    assert rest["rc_voltage_rates"] == [0, 0]
    assert rest["temperature_rate"] == pytest.approx(-0.1 * (310 - 293.15) / 70, rel=1e-14)

    at_reference = cell.performance(5, 0.5, 298.15, [0, 0], **environment)
    assert at_reference["series_resistance"] == pytest.approx(0.02, rel=1e-15)
    assert at_reference["rc_voltage_rates"] == pytest.approx(
        [5 / 3000, 5 / 200], rel=1e-15
    )
    colder = cell.performance(5, 0.5, 273.15, [0, 0], **environment)
    assert colder["series_resistance"] == pytest.approx(
        0.02 * onp.exp(3e4 / GAS_CONSTANT * (1 / 273.15 - 1 / 298.15)), rel=1e-14
    )

    relaxing = cell.performance(0, 0.5, 310.0, [0.03, -0.01], **environment)
    resistances = relaxing["rc_resistances"]
    assert relaxing["heat"] == pytest.approx(
        0.03**2 / resistances[0] + 0.01**2 / resistances[1], rel=1e-14
    )

    # The power from the cell's chemistry, I U, goes to the terminals, to the dissipation (the heat without its
    # reversible part, never negative), and to the energy of the capacitors.
    current, s, temperature = onp.meshgrid([-8.0, 3.0, 20.0], [0.1, 0.9], [270, 330])
    v = [0.03, -0.01]
    p = cell.performance(current, s, temperature, v, **environment)
    reversible = -current * temperature * -1e-4 * (1 - s)
    stored = sum(c * v_k * rate for c, v_k, rate in zip([3000, 200], v, p["rc_voltage_rates"]))
    assert current * p["open_circuit_voltage"] == pytest.approx(
        p["power"] + p["heat"] - reversible + stored, rel=1e-14
    )
    assert onp.all(p["heat"] - reversible > 0)

    # The slope of the heat by the current, at zero current, is that of the reversible heat
    from aerosandbox.numpy._dispatch import gradient_of

    assert gradient_of(
        lambda i: cell.performance(i, 0.5, 300.0, v, **environment)["heat"],
        onp.array(0.0),
    ) == pytest.approx(300 * 1e-4 * 0.5, rel=1e-14)

    with pytest.raises(ValueError, match="2 RC pairs"):
        cell.performance(5, 0.5, 300, [0.01], **environment)


def test_open_circuit_voltage_LG_M50():
    """The fits of Chen et al. (2020), as in PyBaMM's `Chen2020.py`, between the stoichiometries of their Table VII."""
    assert open_circuit_voltage_LG_M50(onp.linspace(0, 1, 5)) == pytest.approx(
        [
            2.497664204913834,
            3.4941971496343576,
            3.707762670673357,
            3.9712854091451253,
            4.192911496766219,
        ],
        rel=1e-12,
    )


@pytest.mark.parametrize("library", ["numbers", "opti", "torch", "jax"])
def test_exact_derivatives(library, request):
    """The same values in each library, and derivatives that equal their closed forms and central differences."""
    from aerosandbox.numpy._dispatch import gradient_of

    x = onp.array([12.0, 0.4, 285.0, 0.03, -0.01])  # Current, state of charge, temperature, RC voltages
    if library == "torch":
        x = pytest.importorskip("torch").tensor(x)
    elif library == "jax":
        jax = pytest.importorskip("jax")
        before = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)
        request.addfinalizer(lambda: jax.config.update("jax_enable_x64", before))
        x = jax.numpy.asarray(x)
    like = asb.Opti().variable(onp.zeros(5)) if library == "opti" else None

    def get(key):
        return lambda x: cell.performance(x[0], x[1], x[2], [x[3], x[4]], **environment)[
            key
        ]

    numbers = onp.asarray(x, dtype=float)
    p = cell.performance(*numbers[:3], list(numbers[3:]), **environment)
    for key in ("voltage", "heat", "temperature_rate"):
        gradient = np.get_value(gradient_of(get(key), x, like=like))
        steps = 1e-6 * onp.maximum(onp.abs(numbers), 1)
        differences = [
            (get(key)(numbers + step) - get(key)(numbers - step)) / (2 * step[i])
            for i, step in enumerate(onp.diag(steps))
        ]
        assert gradient == pytest.approx(differences, rel=1e-7, abs=1e-12), key
        if key == "voltage":
            ### dV/dI = -R_0(T), dV/dv_k = -1, and dV/dT = I R_0 E_a / (R_gas T^2) + dU/dT
            assert gradient[0] == pytest.approx(-p["series_resistance"], rel=1e-14)
            assert gradient[3:] == pytest.approx([-1, -1], rel=1e-14)
            assert gradient[2] == pytest.approx(
                12 * p["series_resistance"] * 3e4 / GAS_CONSTANT / 285**2 - 1e-4 * 0.6,
                rel=1e-13,
            )
    assert np.get_value(get("voltage")(x)) == pytest.approx(p["voltage"], rel=1e-15)


def test_trajectories_converge_to_closed_forms():
    """
    At a constant current, `opti.constrain_derivative()` gives the closed-form state of charge, RC voltage and
    temperature, with errors of the second order in the time step (trapezoidal rule).

    With no activation energy, the resistances are constant, and the heat is I^2 (R_0 + R_1 (1 - exp(-t / tau))^2).
    """
    current, R_0, R_1, C_1 = 10.0, 0.02, 0.01, 3000.0
    tau, k = R_1 * C_1, 0.1 / 70  # [s], [1/s]
    simple = BatteryCell(
        capacity=5 * 3600,
        open_circuit_voltage=open_circuit_voltage_LG_M50,
        series_resistance=R_0,
        rc_resistances=[R_1],
        rc_capacitances=[C_1],
        activation_energy=0,
        reference_temperature=298.15,
        heat_capacity=70,
    )
    end = 3 * tau
    # dT/dt + k (T - T_ambient) = a + sum_j b_j exp(-rate_j t), from T_ambient
    a = current**2 * (R_0 + R_1) / 70
    terms = [(-2 * current**2 * R_1 / 70, 1 / tau), (current**2 * R_1 / 70, 2 / tau)]
    exact = {
        "state_of_charge": 0.9 - current * end / (5 * 3600),
        "rc_voltage": current * R_1 * (1 - onp.exp(-end / tau)),
        "temperature": 293.15
        + a / k * (1 - onp.exp(-k * end))
        + sum(
            b * (onp.exp(-rate * end) - onp.exp(-k * end)) / (k - rate)
            for b, rate in terms
        ),
    }
    errors = []
    for n in (11, 21, 41):
        opti = asb.Opti()
        time = onp.linspace(0, end, n)
        states = {
            "state_of_charge": opti.variable(init_guess=0.9 * onp.ones(n)),
            "rc_voltage": opti.variable(init_guess=onp.zeros(n), scale=0.05),
            "temperature": opti.variable(init_guess=293.15 * onp.ones(n), scale=300),
        }
        p = simple.performance(
            current,
            states["state_of_charge"],
            states["temperature"],
            [states["rc_voltage"]],
            **environment,
        )
        rates = [
            p["state_of_charge_rate"],
            p["rc_voltage_rates"][0],
            p["temperature_rate"],
        ]
        for state, rate, start in zip(states.values(), rates, [0.9, 0, 293.15]):
            opti.constrain_derivative(rate, state, time)
            opti.subject_to(state[0] == start)
        sol = opti.solve(verbose=False, max_runtime=60)
        errors.append({key: sol(states[key])[-1] - exact[key] for key in exact})

    assert errors[0]["state_of_charge"] == pytest.approx(0, abs=1e-12)  # Linear in time
    for key, start in (("rc_voltage", 0), ("temperature", 293.15)):
        ratios = [errors[i][key] / errors[i + 1][key] for i in (0, 1)]
        assert ratios == pytest.approx([4, 4], rel=0.05), key
        assert abs(errors[-1][key]) < 1e-3 * abs(exact[key] - start), key


def test_hover_and_climb_until_the_voltage_limit():
    """
    A quadcopter of 2 kg on a pack of 4s2p LG M50 cells hovers, then climbs as high as it can in a minute. The climb is
    limited by the voltage of the cells, at 3 V, so that constraint is active.
    """
    n_series, n_parallel, mass, disk_area, efficiency = 4, 2, 2.0, 4 * 0.05, 0.7
    n = 61
    opti = asb.Opti()
    time = onp.linspace(0, 60, n)
    climb_rate = opti.variable(init_guess=onp.ones(n), scale=1)
    current = opti.variable(init_guess=20 * onp.ones(n), scale=20)
    state_of_charge = opti.variable(init_guess=0.3 * onp.ones(n))
    temperature = opti.variable(init_guess=300 * onp.ones(n), scale=300)
    rc_voltage = opti.variable(init_guess=0.05 * onp.ones(n), scale=0.05)
    cell = LG_M50.performance(
        current,
        state_of_charge,
        temperature,
        [rc_voltage],
        ambient_temperature=298.15,
        thermal_conductance=0.1,
    )
    # Actuator-disk power of a climb at the hover thrust
    thrust, density = mass * 9.81, 1.225
    induced = -climb_rate / 2 + np.sqrt(climb_rate**2 / 4 + thrust / (2 * density * disk_area))
    opti.subject_to(
        n_series * n_parallel * cell["power"] == thrust * (climb_rate + induced) / efficiency
    )
    for state, rate, start in [
        (state_of_charge, cell["state_of_charge_rate"], 0.3),
        (temperature, cell["temperature_rate"], 298.15),
        (rc_voltage, cell["rc_voltage_rates"][0], 0),
    ]:
        opti.constrain_derivative(rate, state, time)
        opti.subject_to(state[0] == start)
    opti.subject_to(
        [
            climb_rate[:10] == 0,  # Hover first
            climb_rate >= 0,
            cell["voltage"] >= 3,
            temperature <= 273.15 + 60,
        ]
    )
    altitude = np.sum((climb_rate[1:] + climb_rate[:-1]) / 2 * onp.diff(time))
    opti.maximize(altitude)
    sol = opti.solve(verbose=False, max_runtime=60)

    voltage = sol(cell["voltage"])
    assert onp.min(voltage) == pytest.approx(3, abs=1e-6)
    assert onp.min(voltage[:10]) > 3.05  # The hover alone stays above the limit
    assert sol(altitude) > 0
    assert onp.all(sol(temperature) < 273.15 + 60 - 1)


def test_pack_in_motor_propeller_battery_performance():
    """A pack of 3s2p cells for four motors, as in the docstring of `BatteryCell`: the voltages agree."""
    from aerosandbox.library.propulsion_electric import (
        motor_propeller_battery_performance,
    )

    n_series, n_parallel, n_motors = 3, 2, 4
    states = (0.3, 290.0, [0.04])  # State of charge, temperature, RC voltages
    at_rest = LG_M50.performance(0, *states, **environment)
    motor = motor_propeller_battery_performance(
        propeller=asb.Propeller.from_diameter_and_pitch(diameter=0.254, pitch=0.114),
        op_point=asb.OperatingPoint(velocity=0),
        kv=920,
        resistance=0.12,
        no_load_current=0.5,
        thrust=1.2 * 9.81 / n_motors,
        battery_voltage=n_series * (at_rest["open_circuit_voltage"] - 0.04),
        battery_resistance=n_motors * n_series / n_parallel * at_rest["series_resistance"],
    )
    pack_current = n_motors * motor["battery current"]
    cell = LG_M50.performance(pack_current / n_parallel, *states, **environment)
    assert n_series * cell["voltage"] == pytest.approx(
        motor["battery voltage"], rel=1e-12
    )
    assert n_series * n_parallel * cell["power"] == pytest.approx(
        n_motors * motor["battery voltage"] * motor["battery current"], rel=1e-12
    )
