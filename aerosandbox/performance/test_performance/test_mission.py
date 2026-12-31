import casadi as cas
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
import aerosandbox.tools.units as u

g = 9.81


### An example: the Boeing 737-800, as published by Poll and Schumann

wing_area = 124.6  # m^2


def drag_737(op_point, lift, wing_area=wing_area):
    """
    Drag of the 737-800, without winglets, from its published polar with a drag rise.

    Poll, D. I. A., and Schumann, U., "An estimation method for the fuel burn and other performance characteristics of
    civil transport aircraft in the cruise. Part 1", The Aeronautical Journal 125, 2021, and Part 2; with the constants
    for the B738 in the file `ps-aircraft-params-20250328.csv` of the package `pycontrails`.
    """
    cos_sweep, aspect_ratio = 0.9063, 9.442
    qS = op_point.dynamic_pressure() * wing_area
    CL = lift / qS
    CD0 = 8.1815 * 0.0269 / op_point.reynolds(wing_area**0.5) ** 0.14
    K = 1.0540 / (np.pi * aspect_ratio) + 0.8 * (1 - 0.53 * cos_sweep) * CD0
    x = op_point.mach() * cos_sweep / (0.7537 - 0.1 * CL / cos_sweep**2)
    CD_wave = (
        cos_sweep**3 * 0.07377 * np.fmax(x - 0.8695, 0) ** 2
        + 70 * np.fmax(x - 1.0052, 0) ** 4
    )
    return qS * (CD0 + K * CL**2 + CD_wave)


def fuel_flow_737(op_point, thrust):
    """Fuel flow of the 737-800, from the same source. The idle fuel flow is a rough addition: 5% of that at takeoff."""
    mach = op_point.mach()
    CT = thrust / (op_point.dynamic_pressure() * wing_area)
    CT_best = 0.03346 * (1 + 0.55 * mach) / (1 + 0.55 * 0.7575) * (0.7575 / mach) ** 2
    x = CT / CT_best
    efficiency = (0.3327 * mach**0.5334) * np.where(
        x < 0.3,
        x * (6.56 - 19.43 * x + 21.11 * x**2),
        0.57 + 0.86 * x - 0.43 * x**2,
    )
    idle = 0.12 * op_point.atmosphere.pressure() / 101325
    return np.fmax(thrust * op_point.velocity / np.fmax(efficiency, 0.01) / 43e6, idle)


def thrust_available_737(op_point):
    """Thrust of two CFM56-7B26, at 117 kN each."""
    from aerosandbox.library.propulsion_turbofan import turbofan_performance

    return 2 * turbofan_performance(op_point, 117e3, 5.1)["thrust_available"]


def get_trip_737(flight_level, distance=None, altitude=0):
    """A usual flight: 250 knots below 10,000 ft, and Mach 0.78 in cruise."""
    trip = asb.Mission(
        drag=drag_737,
        fuel_flow=fuel_flow_737,
        thrust_available=thrust_available_737,
        altitude=altitude,
    )
    trip.climb(10000 * u.foot, equivalent_airspeed=250 * u.knot)
    trip.climb(28000 * u.foot, equivalent_airspeed=(250 * u.knot, 290 * u.knot))
    trip.climb(flight_level * 100 * u.foot, mach=0.78)
    trip.cruise(distance, mach=0.78)
    trip.descend(10000 * u.foot, equivalent_airspeed=(260 * u.knot, 250 * u.knot))
    trip.descend(altitude, equivalent_airspeed=(250 * u.knot, 170 * u.knot))
    return trip


def get_reserves_737():
    """A diversion of about 200 nautical miles, and 30 minutes of holding."""
    reserves = asb.Mission(
        drag=drag_737, fuel_flow=fuel_flow_737, thrust_available=thrust_available_737
    )
    reserves.climb(25000 * u.foot, equivalent_airspeed=260 * u.knot)
    reserves.cruise(100 * u.naut_mile, equivalent_airspeed=270 * u.knot)
    reserves.descend(1500 * u.foot, equivalent_airspeed=250 * u.knot)
    reserves.loiter(30 * u.minute, equivalent_airspeed=220 * u.knot)
    return reserves


### Closed forms


def test_breguet_jet():
    """Range and endurance of a jet with constant L/D and fuel consumption: Breguet's equations, to rounding."""
    mission = asb.Mission(
        drag=lambda op_point, lift: lift / 17,
        fuel_flow=lambda op_point, thrust: 1.6e-5 * thrust,
        altitude=10000,
    )
    mission.cruise(velocity=230)
    result = mission.run(mass_initial=79e3, mass_final=60e3)
    endurance = 17 / (g * 1.6e-5) * np.log(79 / 60)
    assert result["distance"] == pytest.approx(230 * endurance, rel=1e-12)
    assert result["time"] == pytest.approx(endurance, rel=1e-12)
    assert result["fuel"] == pytest.approx(19e3)

    mission.segments.clear()
    mission.loiter(velocity=100)
    result = mission.run(mass_initial=79e3, mass_final=60e3)
    assert result["time"] == pytest.approx(endurance, rel=1e-12)
    assert result["distance"] == 0


def test_breguet_propeller():
    """Range of a propeller airplane with constant L/D, efficiency, and fuel consumption, in both directions."""
    mission = asb.Mission(
        drag=lambda op_point, lift: lift / 12,
        fuel_flow=lambda op_point, thrust: 8e-8 * thrust * op_point.velocity / 0.8,
    )
    mission.cruise(500e3, velocity=60)
    mass_ratio = np.exp(500e3 * g * 8e-8 / 0.8 / 12)
    forward = mission.run(mass_initial=1200)
    assert forward["mass_final"] == pytest.approx(1200 / mass_ratio, rel=1e-12)
    backward = mission.run(mass_final=1000)
    assert backward["mass_initial"] == pytest.approx(1000 * mass_ratio, rel=1e-12)


def test_cruise_with_parabolic_polar():
    """
    Cruise at a constant altitude and speed, with a drag of `a + b * weight ** 2`.

    Then, d(weight)/dx = -c * (a + b * weight ** 2), which has a closed form with arctangents.
    """
    a, b, thrust_specific_fuel_consumption = 13e3, 3.5e-8, 1.7e-5
    velocity = 230

    mission = asb.Mission(
        drag=lambda op_point, lift: a + b * lift**2,
        fuel_flow=lambda op_point, thrust: thrust_specific_fuel_consumption * thrust,
    )
    mission.cruise(velocity=velocity)
    distance = mission.run(mass_initial=79e3, mass_final=55e3)["distance"]

    c = thrust_specific_fuel_consumption * g / velocity
    angles = np.arctan((b / a) ** 0.5 * g * np.array([79e3, 55e3]))
    expected = (angles[0] - angles[1]) / (c * (a * b) ** 0.5)
    assert distance == pytest.approx(expected, rel=1e-7)

    # The same cruise, with a given distance, in both directions
    mission.segments.clear()
    mission.cruise(expected, velocity=velocity)
    assert mission.run(mass_initial=79e3)["mass_final"] == pytest.approx(55e3, rel=1e-7)
    assert mission.run(mass_final=55e3)["mass_initial"] == pytest.approx(79e3, rel=1e-7)


def test_glide():
    """A glide at a constant speed: the sine of the glide angle is one over L/D."""
    mission = asb.Mission(
        drag=lambda op_point, lift: lift / 20,
        electric_power=lambda op_point, thrust: thrust * op_point.velocity,
        altitude=1000,
    )
    mission.descend(0, velocity=30)
    result = mission.run(mass_initial=400)
    assert result["energy"] == 0
    assert result["time"] == pytest.approx(1000 * 20 / 30)
    assert result["distance"] == pytest.approx(1000 * (20**2 - 1) ** 0.5)


def test_airbrakes():
    """In a descent that is steeper than a glide, the thrust is zero, not negative."""
    mission = asb.Mission(
        drag=lambda op_point, lift: lift / 20,
        electric_power=lambda op_point, thrust: thrust * op_point.velocity,
        altitude=1000,
    )
    mission.descend(500, descent_rate=1, velocity=30)
    mission.descend(0, descent_rate=5, velocity=30)
    shallow, steep = mission.run(mass_initial=400)["segments"]
    assert shallow["time"] == pytest.approx(500)
    assert shallow["energy"] == pytest.approx(400 * g * (30 / 20 - 1) * 500)
    assert steep["time"] == pytest.approx(100)
    assert steep["energy"] == 0


def test_energy_conservation_in_climb_and_descent():
    """Work of the thrust = change in potential and kinetic energy + work against the drag."""
    mission = asb.Mission(
        drag=lambda op_point, lift: 150 + 0.02 * op_point.dynamic_pressure() * 10,
        electric_power=lambda op_point, thrust: thrust * op_point.velocity,
        thrust_available=lambda op_point: (
            2500 * op_point.atmosphere.density() / (30 + op_point.velocity) * 30
        ),
    )
    mission.climb(2000, climb_rate=(4, 1), equivalent_airspeed=(30, 40))
    mission.climb(3000, mach=0.13)
    mission.descend(1000, equivalent_airspeed=(45, 30))
    mission.descend(0, descent_rate=0.5, velocity=(40, 20))

    result = mission.run(mass_initial=600)
    history = result["history"]
    for i, segment in enumerate(result["segments"]):
        points = slice(21 * i, 21 * (i + 1))
        altitude = history["altitude"][points]
        velocity = history["velocity"][points]
        change_in_energy = 600 * (
            g * (altitude[-1] - altitude[0]) + (velocity[-1] ** 2 - velocity[0] ** 2) / 2
        )  # fmt: skip
        work_of_drag = np.sum(
            np.integrate_discrete_intervals(
                history["drag"][points] * velocity,
                history["time"][points],
                method="hermite_simpson",
            )
        )
        assert segment["energy"] == pytest.approx(
            change_in_energy + work_of_drag, abs=1e-6 * abs(change_in_energy)
        )


### Published data


def test_payload_range_of_737():
    """
    Range of the 737-800 at the three corners of its payload-range diagram, within 5% (it is +3%, +4%, and 0%).

    Boeing, "737NG Airplane Characteristics for Airport Planning", D6-58325-7, Rev. C, 2025: masses from Section 2.1.3,
    and ranges read off the diagram in Section 3.2.4 (CFM56-7B, without winglets, long-range cruise). It does not say
    what the "typical mission rules" are, so the reserves are read off it too: at a range of zero, the takeoff mass is
    2720 kg above the zero-fuel mass if that is 47.2 t, and 3310 kg if it is 62.5 t.

    The rest is assumed: a cruise at Mach 0.78 and 35,000 ft. (From 33,000 to 37,000 ft, the errors are -4% to +4%.)
    """
    trip = get_trip_737(flight_level=350)
    mass_empty, payload_max, fuel_max, mass_takeoff_max = 41412, 21318, 20897, 79015

    for mass_takeoff, mass_zero_fuel, range_nmi in [
        (mass_takeoff_max, mass_empty + payload_max, 2022),
        (mass_takeoff_max, mass_takeoff_max - fuel_max, 2840),
        (mass_empty + fuel_max, mass_empty, 3698),
    ]:
        reserves = 2720 + (3310 - 2720) * (mass_zero_fuel - 47.2e3) / (62.5e3 - 47.2e3)
        result = trip.run(mass_takeoff, mass_zero_fuel + reserves)
        assert result["distance"] / u.naut_mile == pytest.approx(range_nmi, rel=0.05)


@pytest.mark.parametrize(
    "stage_length, flight_level, fuel, time",
    [(500, 320, 3130, 4306), (1000, 380, 5546, 8356), (2000, 380, 10843, 16419)],
)
def test_trip_fuel_of_737(stage_length, flight_level, fuel, time):
    """
    Fuel and time of the 737-800 for climb, cruise, and descent above 3000 ft, within 8% (-7%, -3%, +1%) and 4%.

    EMEP/EEA air pollutant emission inventory guidebook 2019, 1.A.3.a Aviation, Annex 5 (spreadsheet), values of
    EUROCONTROL, with their most frequent flight levels: hidden sheet "database + table pivot", rows 1013, 1015, and
    1017, columns 3 to 5. Archived at https://web.archive.org/web/20211205125534/https://www.eea.europa.eu/publications/
    emep-eea-guidebook-2019/part-b-sectoral-guidance-chapters/1-energy/1-a-combustion/1-a-3-a-aviation-1/download

    The masses are not given; this assumes 65% of the maximum payload (with 50%, the errors are -9%, -7%, -3%), and
    reserves for a diversion and 30 minutes of holding.
    """
    mass_final = get_reserves_737().run(mass_final=41412 + 0.65 * 21318)["mass_initial"]

    trip = get_trip_737(flight_level, altitude=3000 * u.foot)
    distance = stage_length * u.naut_mile
    result = trip.run(mass_final=mass_final, distance=distance)

    assert result["distance"] == pytest.approx(distance)
    assert result["fuel"] == pytest.approx(fuel, rel=0.08)
    assert result["time"] == pytest.approx(time, rel=0.04)


def test_battery_airplane():
    """
    The Pipistrel Velis Electro, from its maker's data (pipistrel-aircraft.com, 2024): 600 kg, best glide of 15:1 at 64
    knots, 35 kW at 90 knots, and a battery of 24.8 kWh.

    The first three give the polar, and an overall efficiency of 64%. Checked with this:

        * The best climb, 3.3 m/s at 75 knots: 55 kW, for a motor of 57.6 kW.
        * The endurance, 50 minutes and a reserve of 10 minutes. With all of the battery, flights at 64 to 90 knots
          take 73 to 43 minutes, and 60 minutes at 75 knots. The maker does not give the speed, nor a range.
    """
    q_glide = 0.5 * 1.225 * (64 * u.knot) ** 2
    weight = 600 * g

    def drag(op_point, lift):
        q_ratio = op_point.dynamic_pressure() / q_glide
        return weight / 15 * (q_ratio + (lift / weight) ** 2 / q_ratio) / 2

    cruise = asb.OperatingPoint(velocity=90 * u.knot)
    efficiency = drag(cruise, weight) * cruise.velocity / 35e3
    assert efficiency == pytest.approx(0.64, abs=0.01)

    def fly(speed):
        mission = asb.Mission(
            drag,
            electric_power=lambda op_point, thrust: (
                thrust * op_point.velocity / efficiency
            ),
        )
        mission.climb(300, climb_rate=3.3, equivalent_airspeed=75 * u.knot)
        mission.cruise(equivalent_airspeed=speed * u.knot)
        mission.descend(0, equivalent_airspeed=64 * u.knot)
        return mission.run(mass_initial=600, energy=24.8e3 * u.watt_hour)

    result = fly(speed=75)
    assert result["energy"] == pytest.approx(24.8e3 * u.watt_hour)
    assert result["fuel"] == 0
    assert np.max(result["history"]["electric_power"]) == pytest.approx(
        57.6e3, rel=0.05
    )
    assert result["time"] / u.minute == pytest.approx(60, rel=0.05)
    assert fly(speed=64)["time"] > result["time"] > fly(speed=90)["time"]


### Optimization


def get_fuel_of_design(wing_area, mach, altitude, cruise=2000e3, **kwargs):
    """Trip fuel of a 737 with another wing, whose mass changes too."""
    mission = asb.Mission(
        drag=lambda op_point, lift: drag_737(op_point, lift, wing_area),
        fuel_flow=fuel_flow_737,
        thrust_available=thrust_available_737,
    )
    mission.climb(altitude, mach=(0.4, mach))
    mission.cruise(cruise, mach=mach)
    mission.descend(0, mach=(mach, 0.4))
    mass_final = 55e3 + 60 * (wing_area - 124.6)
    return mission.run(mass_final=mass_final, points_per_segment=7, **kwargs)["fuel"]


@pytest.mark.parametrize("kwargs", [{}, dict(cruise=None, distance=2500e3)])
def test_gradients(kwargs):
    """The fuel, and its gradient, are the same with CasADi as with numbers (by finite differences)."""
    x = np.array([125.0, 0.76, 10500.0])

    variables = cas.MX.sym("x", 3)
    result = get_fuel_of_design(*[variables[i] for i in range(3)], **kwargs)
    function = cas.Function("f", [variables], [result, cas.jacobian(result, variables)])
    fuel, gradient = [output.full().flatten() for output in function(x)]

    assert fuel == pytest.approx(get_fuel_of_design(*x, **kwargs), rel=1e-6)
    # Along one direction in which all three matter about as much
    change = np.array([1e-2, 5e-5, -1.0])
    finite_difference = (
        get_fuel_of_design(*(x + change), **kwargs)
        - get_fuel_of_design(*(x - change), **kwargs)
    ) / 2
    assert gradient @ change == pytest.approx(finite_difference, rel=1e-3)


def test_optimization():
    """The wing area, Mach number, and altitude for the least fuel: better than their neighbors, with numbers."""
    opti = asb.Opti()
    wing_area = opti.variable(init_guess=125, lower=60, upper=250)
    mach = opti.variable(init_guess=0.7, lower=0.5, upper=0.85)
    altitude = opti.variable(init_guess=9000, lower=5000, upper=12500)
    fuel = get_fuel_of_design(wing_area, mach, altitude)
    opti.minimize(fuel / 1e4)
    sol = opti.solve(verbose=False)

    x = np.array([sol(wing_area), sol(mach), sol(altitude)])
    assert np.all(x > [60, 0.5, 5000]) and np.all(x < [250, 0.85, 12500])
    fuel_with_numbers = get_fuel_of_design(*x)
    assert sol(fuel) == pytest.approx(fuel_with_numbers, rel=1e-6)
    for change in np.diag([5, 0.02, 300]):
        assert get_fuel_of_design(*(x + change)) > fuel_with_numbers
        assert get_fuel_of_design(*(x - change)) > fuel_with_numbers


def test_drag_from_fitted_polar():
    """The example in the docstring, with a polar from `np.polyfit()`, works with numbers and with CasADi."""
    CL = np.linspace(-0.2, 1.4, 17)
    polar = np.polyfit(CL, 0.02 + 0.04 * (CL - 0.2) ** 2, 4)

    def drag(op_point, lift):
        qS = op_point.dynamic_pressure() * 10
        CL = lift / qS
        return qS * np.polyval(polar, CL)

    def get_energy(mass, velocity):
        mission = asb.Mission(
            drag, electric_power=lambda op_point, thrust: thrust * op_point.velocity
        )
        mission.climb(1000, climb_rate=2, velocity=velocity)
        mission.cruise(50e3, velocity=velocity)
        return mission.run(mass_initial=mass)["energy"]

    mass, velocity = cas.MX.sym("mass"), cas.MX.sym("velocity")
    function = cas.Function("f", [mass, velocity], [get_energy(mass, velocity)])
    assert float(function(400, 40)) == pytest.approx(get_energy(400, 40))

    # In the cruise, the polar is the one that was fitted
    qS = 0.5 * asb.Atmosphere(altitude=1000).density() * 40**2 * 10
    expected = qS * (0.02 + 0.04 * (400 * g / qS - 0.2) ** 2)
    op_point = asb.OperatingPoint(asb.Atmosphere(altitude=1000), velocity=40)
    assert drag(op_point, 400 * g) == pytest.approx(expected)


def test_drag_from_aerodynamics_analysis():
    """The drag can come from `asb.AeroBuildup`, in trim at each point, in an `asb.Opti` problem or not."""

    def get_energy(chord, velocity, **kwargs):
        xsecs = [
            asb.WingXSec([0, y, 0], chord=chord, airfoil=asb.Airfoil("naca2412"))
            for y in [0, 5]
        ]
        airplane = asb.Airplane(wings=[asb.Wing(xsecs=xsecs, symmetric=True)])
        mission = asb.Mission(
            drag=lambda op_point, lift: (
                asb.Trim(
                    airplane,
                    op_point,
                    asb.MassProperties(mass=lift / g),
                    controls=[],
                    **kwargs,
                ).thrust
            ),
            electric_power=lambda op_point, thrust: thrust * op_point.velocity / 0.7,
        )
        mission.cruise(50e3, velocity=velocity)
        return mission.run(mass_initial=400, points_per_segment=3)["energy"]

    opti = asb.Opti()
    chord = opti.variable(init_guess=1, lower=0.7, upper=2)
    velocity = opti.variable(init_guess=40, lower=25, upper=60)
    energy = get_energy(chord, velocity, opti=opti)
    opti.minimize(energy / 1e7)
    sol = opti.solve(verbose=False)
    assert sol(energy) < get_energy(1, 40)
    assert sol(energy) == pytest.approx(get_energy(sol(chord), sol(velocity)), rel=1e-5)


### Interface


def test_results_add_up():
    """The segments, the history, and the totals agree, and forward and backward are the same flight."""
    trip = get_trip_737(flight_level=350, distance=2000e3)
    backward = trip.run(mass_final=60e3)
    forward = trip.run(mass_initial=backward["mass_initial"])
    assert forward["mass_final"] == pytest.approx(60e3, rel=1e-8)

    segments, history = forward["segments"], forward["history"]
    assert [segment["type"] for segment in segments] == (
        ["climb"] * 3 + ["cruise"] + ["descend"] * 2
    )
    for key in ["fuel", "energy", "time", "distance"]:
        assert forward[key] == pytest.approx(sum(segment[key] for segment in segments))
    for key in ["time", "distance"]:
        assert history[key][0] == 0
        assert history[key][-1] == pytest.approx(forward[key])
        assert np.all(np.diff(history[key]) >= 0)
    assert history["mass"][[0, -1]] == pytest.approx(
        [forward["mass_initial"], forward["mass_final"]]
    )
    assert history["op_point"].mach()[70] == pytest.approx(0.78)

    # Without the distance of the cruise, the flight follows from both masses, or from the total distance.
    trip = get_trip_737(flight_level=350)
    for result in [
        trip.run(mass_initial=forward["mass_initial"], mass_final=60e3),
        trip.run(mass_initial=forward["mass_initial"], distance=forward["distance"]),
        trip.run(mass_final=60e3, distance=forward["distance"]),
    ]:
        assert result["segments"][3]["distance"] == pytest.approx(2000e3, rel=1e-6)
        assert result["fuel"] == pytest.approx(forward["fuel"], rel=1e-6)


def test_payload_range():
    """The corners of the diagram are the missions they should be, also if the tanks are too small or too large."""
    def make_mission():
        return asb.Mission(
            drag=lambda op_point, lift: lift / 17,
            fuel_flow=lambda op_point, thrust: 1.6e-5 * thrust,
        )

    trip = make_mission()
    trip.cruise(velocity=230)
    reserves = make_mission()
    reserves.loiter(30 * u.minute, velocity=100)
    reserve_ratio = np.exp(g * 1.6e-5 / 17 * 30 * u.minute)

    for fuel_max, payload_corners, mass_takeoff_corners in [
        (20e3, [20e3, 15e3, 0], [75e3, 75e3, 60e3]),
        (10e3, [20e3, 20e3, 0], [70e3, 70e3, 50e3]),
        (50e3, [20e3, 0, 0], [75e3, 75e3, 75e3]),
    ]:
        diagram = trip.payload_range(
            mass_empty=40e3,
            payload_max=20e3,
            fuel_max=fuel_max,
            mass_takeoff_max=75e3,
            reserves=reserves,
        )
        corners = [0, 5, 10]
        payload = np.array(payload_corners)
        mass_takeoff = np.array(mass_takeoff_corners)
        assert diagram["payload"][corners] == pytest.approx(payload)
        assert diagram["mass_takeoff"][corners] == pytest.approx(mass_takeoff)
        assert diagram["fuel"][corners] == pytest.approx(mass_takeoff - 40e3 - payload)
        assert diagram["range"][corners] == pytest.approx(
            230 * 17 / (g * 1.6e-5)
            * np.log(mass_takeoff / (40e3 + payload) / reserve_ratio)
        )  # fmt: skip


def test_errors():
    """Missions that make no sense, or that the airplane cannot fly, raise an error that says why."""
    model = (drag_737, fuel_flow_737)  # The drag and the fuel flow

    with pytest.raises(ValueError, match="fuel_flow"):
        asb.Mission(drag=drag_737)

    mission = asb.Mission(*model)
    with pytest.raises(ValueError, match="no segments"):
        mission.run(mass_initial=60e3)
    with pytest.raises(ValueError, match="thrust_available"):
        mission.climb(5000, velocity=200)
    with pytest.raises(ValueError, match="exactly one"):
        mission.cruise(1000e3)
    with pytest.raises(ValueError, match="exactly one"):
        mission.cruise(1000e3, velocity=200, mach=0.7)
    with pytest.raises(ValueError, match="one number"):
        mission.cruise(1000e3, velocity=(200, 210))  # ty: ignore[invalid-argument-type]  # Two numbers, on purpose

    mission.cruise(1000e3, velocity=200)
    for run in [
        lambda: mission.run(),
        lambda: mission.run(mass_initial=7e4, mass_final=6e4),
        lambda: mission.run(energy=1.0),
    ]:
        with pytest.raises(ValueError, match="All segments have"):
            run()

    mission.loiter(velocity=150)
    with pytest.raises(ValueError, match="mass_initial, mass_final"):
        mission.run(mass_initial=70e3)
    with pytest.raises(ValueError, match="more fuel"):
        mission.run(mass_initial=70e3, mass_final=69e3)
    mission.cruise(velocity=200)
    with pytest.raises(ValueError, match="Only one segment"):
        mission.run(mass_initial=70e3, mass_final=60e3)

    electric = asb.Mission(drag_737, electric_power=lambda op_point, thrust: 1e6)
    electric.loiter(60, velocity=150)
    electric.cruise(velocity=200)
    with pytest.raises(ValueError, match="mass_initial, energy"):
        electric.run(mass_initial=60e3)
    with pytest.raises(ValueError, match="longer than the distance"):
        climbing = asb.Mission(drag_737, fuel_flow_737)
        climbing.climb(5000, climb_rate=5, velocity=150)
        climbing.cruise(velocity=150)
        climbing.run(mass_initial=60e3, distance=100e3)
    with pytest.raises(ValueError, match="more energy"):
        electric.run(mass_initial=60e3, energy=1e6)

    # `payload_range()` needs fuel, and an open cruise: not an open loiter, and not none.
    loiter = asb.Mission(*model)
    loiter.loiter(velocity=150)
    closed = asb.Mission(*model)
    closed.cruise(1000e3, velocity=200)
    for mission in [electric, loiter, closed]:
        with pytest.raises(ValueError, match="payload_range"):
            mission.payload_range(40e3, 20e3, 20e3, 75e3)


def test_distance_near_the_ceiling():
    """At the top of climb, this 737 still climbs at 76 ft/min. A first guess with a longer cruise is too heavy for that."""
    result = get_trip_737(410).run(mass_final=52500, distance=5000e3)
    assert result["distance"] == pytest.approx(5000e3)
    same_flight = get_trip_737(410, distance=result["segments"][3]["distance"])
    assert same_flight.run(mass_final=52500)["fuel"] == pytest.approx(result["fuel"])


def test_distance_of_zero():
    mission = asb.Mission(drag_737, fuel_flow_737)
    mission.cruise(velocity=200)
    assert mission.run(mass_initial=60e3, distance=0)["fuel"] == 0


@pytest.mark.parametrize(
    "add_segment, message",
    [
        (lambda m: m.climb(15000, mach=0.78), "climb rate"),
        (lambda m: m.climb(8000, climb_rate=40, mach=0.7), "needs a thrust"),
        (lambda m: m.cruise(1e6, velocity=50), "needs a thrust"),
        (lambda m: m.cruise(1e9, velocity=200), "did not converge"),
        (lambda m: m.cruise(-1e6, velocity=200), "negative"),
        (lambda m: m.climb(5000, climb_rate=5, mach=0.5), "altitude goes from"),
        (lambda m: m.descend(8000, mach=0.5), "altitude goes from"),
    ],
)
def test_impossible_segments(add_segment, message):
    mission = asb.Mission(
        drag_737, fuel_flow_737, thrust_available=thrust_available_737, altitude=7000
    )
    add_segment(mission)
    with pytest.raises(ValueError, match=message):
        mission.run(mass_initial=60e3)
