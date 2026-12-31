from typing import TypedDict

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.field_lengths import (
    field_length_analysis,
    field_length_analysis_torenbeek,
)
from aerosandbox.tools import units as u


g = 9.81



class Airfield(TypedDict, total=False):
    """The options of both functions."""

    atmosphere: asb.Atmosphere
    CD_zero_lift: float
    obstacle_height: float
    friction_coefficient: float
    minimum_V_liftoff_over_V_stall: float
    maximum_braking_deceleration_g: float
    approach_angle_deg: float
    inertia_time: float


class TorenbeekAirfield(Airfield, total=False):
    """The options of `field_length_analysis_torenbeek()`."""

    V_obstacle_over_V_stall: float
    V_approach_over_V_stall: float


### The defaults of both functions, and a short grass runway in the mountains
defaults: Airfield = {
    "atmosphere": asb.Atmosphere(altitude=0),
    "CD_zero_lift": 0.03,
    "obstacle_height": 35 * u.foot,
    "friction_coefficient": 0.02,
    "minimum_V_liftoff_over_V_stall": 1.2,
    "maximum_braking_deceleration_g": 0.37,
    "approach_angle_deg": 3,
}
mountain_airfield: Airfield = {
    "atmosphere": asb.Atmosphere(altitude=1500),
    "CD_zero_lift": 0.05,
    "obstacle_height": 50 * u.foot,
    "friction_coefficient": 0.045,
    "minimum_V_liftoff_over_V_stall": 1.25,
    "maximum_braking_deceleration_g": 0.30,
    "approach_angle_deg": 5,
}


@pytest.mark.parametrize(
    "n_engines, options",
    [
        (1, {}),
        (2, {}),
        *[
            (
                n_engines,
                {
                    **mountain_airfield,
                    "inertia_time": 6,
                    "V_obstacle_over_V_stall": 1.35,
                    "V_approach_over_V_stall": 1.4,
                },
            )
            for n_engines in [1, 2, 3, 4]
        ],
    ],
)
def test_field_length_analysis_torenbeek_by_hand(n_engines, options: TorenbeekAirfield):
    """
    Torenbeek, "Synthesis of Subsonic Airplane Design", 1976, Eqs. 5-74 to 5-90, for 20 t, a thrust
    of 30% of the weight, and a lift-to-drag ratio of 12 in the climb. The last of these, with
    braking at 0.37 g, is his 0.863 / (1 + 2.3 * dgamma) * (...) for the balanced field length.
    """
    inputs: TorenbeekAirfield = {
        **defaults,
        "inertia_time": 4.5,
        "V_obstacle_over_V_stall": 1.3,
        "V_approach_over_V_stall": 1.3,
        **options,
    }
    weight, h = 20e3 * g, inputs["obstacle_height"]
    rho, braking = (
        inputs["atmosphere"].density(),
        inputs["maximum_braking_deceleration_g"],
    )
    results = field_length_analysis_torenbeek(
        design_mass_TOGW=20e3,
        thrust_at_liftoff=0.3 * weight,
        lift_over_drag_climb=12,
        CL_max=2,
        s_ref=60,
        n_engines=n_engines,
        **options,
    )
    V_stall = (2 * weight / (rho * 60 * 2)) ** 0.5
    V_obstacle = inputs["V_obstacle_over_V_stall"] * V_stall
    V_approach = inputs["V_approach_over_V_stall"] * V_stall
    # At this climb angle, the speed at the obstacle would allow a liftoff below the minimum speed.
    V_liftoff = inputs["minimum_V_liftoff_over_V_stall"] * V_stall
    gamma = 0.3 - 1 / 12
    # In g, Eqs. 5-74 and 5-76
    drag = inputs["friction_coefficient"] + 0.72 * inputs["CD_zero_lift"] / 2
    acceleration = 0.3 - drag
    ground_roll = V_liftoff**2 / (2 * g * acceleration)
    airborne = V_liftoff**2 / (g * 2**0.5) + h / gamma
    landing_airborne = ((V_approach**2 - V_liftoff**2) / (2 * g) + h) / (
        2 * np.tand(inputs["approach_angle_deg"])
    )
    inertia_distance = inputs["inertia_time"] * V_liftoff
    braking_distance = V_liftoff**2 / (2 * g * braking)
    gamma_engine_out = 0.3 * (n_engines - 1) / n_engines - 1 / 12

    if n_engines == 1:  # It fails at liftoff, and the airplane stops.
        balanced = ground_roll + braking_distance
    else:
        gamma_min = {2: 0.024, 3: 0.027, 4: 0.030}[n_engines]  # As in FAR 25.121(b)
        gamma_bar = 0.06 + gamma_engine_out - gamma_min
        balanced = (V_liftoff**2 / (2 * g) + h) / (1 + gamma_bar / braking) * (
            1 / acceleration + 1 / braking
        ) + inertia_distance

    expected = {
        "V_stall": V_stall,
        "V_obstacle": V_obstacle,
        "V_liftoff": V_liftoff,
        "V_approach": V_approach,
        "V_touchdown": V_liftoff,
        "flight_path_angle_climb": gamma,
        "flight_path_angle_climb_one_engine_out": gamma_engine_out,
        "takeoff_ground_roll_distance": ground_roll,
        "takeoff_airborne_distance": airborne,
        "takeoff_total_distance": ground_roll + airborne,
        "balanced_field_length": balanced,
        "landing_airborne_distance": landing_airborne,
        "landing_ground_roll_distance": inertia_distance + braking_distance,
        "landing_total_distance": landing_airborne
        + inertia_distance
        + braking_distance,
    }
    assert results == pytest.approx(expected, rel=1e-3)


def test_field_length_analysis_torenbeek_of_a_weak_climber():
    """
    At a shallow climb angle, the airplane gains little speed up to the obstacle, so it lifts off at
    V_obstacle / sqrt(1 + sqrt(2) * gamma) (Torenbeek, Section 5.4.5). The balanced field length is
    never less than the distance of a normal takeoff.
    """
    results = field_length_analysis_torenbeek(
        design_mass_TOGW=20e3,
        thrust_at_liftoff=0.13 * 20e3 * g,
        lift_over_drag_climb=10,
        CL_max=2,
        s_ref=60,
        n_engines=1,
    )
    assert results["V_liftoff"] / results["V_obstacle"] == pytest.approx(
        (1 + 2**0.5 * 0.03) ** -0.5, rel=1e-4
    )
    assert (
        results["takeoff_total_distance"]
        <= results["balanced_field_length"]
        < 1.02 * results["takeoff_total_distance"]
    )


def test_field_length_analysis_torenbeek_cannot_climb_raises():
    """
    If thrust_over_weight <= 1 / (L/D), the climb angle is non-positive; this
    used to produce ZeroDivisionError (or a confusing negative-softness error)
    instead of an informative message.
    """
    for thrust_over_weight in [0.05, 0.01]:  # Equal to 1 / (L/D), and well below
        with pytest.raises(ValueError, match="climb"):
            field_length_analysis_torenbeek(
                design_mass_TOGW=1000,
                thrust_at_liftoff=1000 * g * thrust_over_weight,
                lift_over_drag_climb=20,
                CL_max=1.9,
                s_ref=10,
                n_engines=2,
            )


def test_field_length_analysis_torenbeek_in_optimization():
    """The least thrust for a takeoff distance of 1000 m gives this distance with floats, too."""
    def analyze(thrust):
        return field_length_analysis_torenbeek(
            design_mass_TOGW=8000,
            thrust_at_liftoff=thrust,
            lift_over_drag_climb=15,
            CL_max=1.9,
            s_ref=24,
            n_engines=2,
        )

    opti = asb.Opti()
    thrust = opti.variable(init_guess=30000, lower=1000)
    results = analyze(thrust)
    opti.subject_to(results["takeoff_total_distance"] < 1000)
    opti.minimize(thrust)
    sol = opti.solve(verbose=False)
    assert analyze(sol(thrust))["takeoff_total_distance"] == pytest.approx(
        1000, rel=1e-4
    )


@pytest.mark.parametrize(
    "n_engines, options",
    [
        (2, {}),
        *[(n, {**mountain_airfield, "inertia_time": 3}) for n in [1, 2, 4]],
    ],
)
def test_field_length_analysis_by_hand(n_engines, options: Airfield):
    """Distances at constant accelerations, V^2 / (2 a), for the airplane of the test above."""
    inputs: Airfield = {**defaults, "inertia_time": 2, **options}
    weight, h, V_failure = 20e3 * g, inputs["obstacle_height"], 50
    inertia_time = inputs["inertia_time"]
    rho = inputs["atmosphere"].density()
    braking = g * inputs["maximum_braking_deceleration_g"]
    results = field_length_analysis(
        design_mass_TOGW=20e3,
        thrust_at_liftoff=0.3 * weight,
        lift_over_drag_climb=12,
        CL_max=2,
        s_ref=60,
        n_engines=n_engines,
        V_engine_failure_balanced_field_length=V_failure,
        **options,
    )
    V_stall = (2 * weight / (rho * 60 * 2)) ** 0.5
    V_liftoff = inputs["minimum_V_liftoff_over_V_stall"] * V_stall
    # Of the wheels and the air, over weight
    drag = inputs["friction_coefficient"] + 0.72 * inputs["CD_zero_lift"] / 2
    acceleration = g * (0.3 - drag)
    ground_roll = V_liftoff**2 / (2 * acceleration)
    airborne = h / (0.3 - 1 / 12)
    landing_airborne = h / np.tand(inputs["approach_angle_deg"])
    landing_ground_roll = inertia_time * V_liftoff + V_liftoff**2 / (2 * braking)

    thrust_engine_out = 0.3 * (n_engines - 1) / n_engines
    if n_engines == 1:  # It fails at liftoff, and the airplane stops.
        accept = reject = ground_roll + V_liftoff**2 / (2 * braking)
    else:
        until_failure = V_failure**2 / (2 * acceleration)
        accept = (
            until_failure
            + (V_liftoff**2 - V_failure**2) / (2 * g * (thrust_engine_out - drag))
            + h / (thrust_engine_out - 1 / 12)
        )
        reject = until_failure + inertia_time * V_failure + V_failure**2 / (2 * braking)

    expected = {
        "V_stall": V_stall,
        "V_liftoff": V_liftoff,
        "V_touchdown": V_liftoff,
        "flight_path_angle_climb": 0.3 - 1 / 12,
        "flight_path_angle_climb_one_engine_out": thrust_engine_out - 1 / 12,
        "takeoff_ground_roll_distance": ground_roll,
        "takeoff_airborne_distance": airborne,
        "takeoff_total_distance": ground_roll + airborne,
        "balanced_field_length_accept": accept,
        "balanced_field_length_reject": reject,
        "landing_airborne_distance": landing_airborne,
        "landing_ground_roll_distance": landing_ground_roll,
        "landing_total_distance": landing_airborne + landing_ground_roll,
    }
    assert results == pytest.approx(expected, rel=1e-3)


def test_balanced_field_length_from_decision_speed():
    """
    The documented use: find the decision speed at which stopping takes as much runway as going on.
    The result agrees roughly with Torenbeek's formula.
    """
    # The design mass, the thrust at liftoff, the lift-to-drag ratio of the climb, CL_max, the area and the engines
    airplane = (20e3, 0.3 * 20e3 * g, 12, 2, 60, 2)
    opti = asb.Opti()
    V_1 = opti.variable(init_guess=50, lower=0)
    results = field_length_analysis(
        *airplane, V_engine_failure_balanced_field_length=V_1, inertia_time=4.5
    )
    accept = results["balanced_field_length_accept"]
    opti.subject_to(accept / 1e3 == results["balanced_field_length_reject"] / 1e3)
    sol = opti.solve(verbose=False)

    assert 0.7 * results["V_liftoff"] < sol(V_1) < results["V_liftoff"]
    assert sol(accept) > results["takeoff_total_distance"]
    assert sol(accept) == pytest.approx(
        field_length_analysis_torenbeek(*airplane, inertia_time=4.5)[
            "balanced_field_length"
        ],
        rel=0.15,
    )


def test_field_length_analysis_torenbeek_boeing_737_800():
    """
    A Boeing 737-800 at its maximum takeoff mass of 79,016 kg, at sea level. Its takeoff field
    length is 2,300 to 2,500 m (Boeing, "737 Airplane Characteristics for Airport Planning",
    D6-58325). Thrust at liftoff: 82% of 2 * 117 kN.
    """
    results = field_length_analysis_torenbeek(
        design_mass_TOGW=79016,
        thrust_at_liftoff=0.82 * 2 * 117e3,
        lift_over_drag_climb=12,
        CL_max=2.1,
        s_ref=124.6,
        n_engines=2,
        CD_zero_lift=0.05,
    )
    assert results["balanced_field_length"] == pytest.approx(2400, rel=0.15)


@pytest.mark.parametrize(
    "function", [field_length_analysis, field_length_analysis_torenbeek]
)
def test_field_lengths_of_an_array_of_designs(function):
    """
    Arrays give the same results as a loop, for numbers of engines too. Designs that cannot climb
    do not stop the analysis of the others.
    """
    thrust_over_weight = np.array([0.30, 0.30, 0.30, 0.30, 0.04, 0.25])
    n_engines = np.array([1, 2, 3, 4, 2, 2])
    kwargs = {
        "design_mass_TOGW": 20000,
        "lift_over_drag_climb": 20,
        "CL_max": 1.9,
        "s_ref": 50,
    }
    if function is field_length_analysis:
        kwargs["V_engine_failure_balanced_field_length"] = 40

    results = function(
        thrust_at_liftoff=thrust_over_weight * 20000 * 9.81,
        n_engines=n_engines,
        **kwargs,
    )
    for i in [0, 1, 2, 3, 5]:
        result = function(
            thrust_at_liftoff=thrust_over_weight[i] * 20000 * 9.81,
            n_engines=int(n_engines[i]),
            **kwargs,
        )
        for key, value in result.items():
            assert isinstance(value, float)
            assert np.broadcast_to(results[key], 6)[i] == pytest.approx(value), key

    if function is field_length_analysis_torenbeek:
        assert np.isnan(results["takeoff_total_distance"][4])
        assert np.isnan(results["balanced_field_length"][4])

    with pytest.raises(ValueError, match="n_engines"):
        function(thrust_at_liftoff=50e3, n_engines=np.array([2, 0]), **kwargs)


if __name__ == "__main__":
    pytest.main([__file__])
