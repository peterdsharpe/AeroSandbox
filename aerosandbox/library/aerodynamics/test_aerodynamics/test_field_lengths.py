import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.field_lengths import (
    field_length_analysis,
    field_length_analysis_torenbeek,
)
from aerosandbox.tools import units as u


g = 9.81
rho = 1.225


@pytest.mark.parametrize("n_engines", [1, 2, 3, 4])
def test_field_length_analysis_torenbeek_by_hand(n_engines):
    """
    Torenbeek, "Synthesis of Subsonic Airplane Design", 1976, Eqs. 5-74 to 5-90, for 20 t, a thrust
    of 30% of the weight, and a lift-to-drag ratio of 12 in the climb. The last of these, with
    braking at 0.37 g, is his 0.863 / (1 + 2.3 * dgamma) * (...) for the balanced field length.
    """
    weight, h = 20e3 * g, 35 * u.foot
    results = field_length_analysis_torenbeek(
        design_mass_TOGW=20e3,
        thrust_at_liftoff=0.3 * weight,
        lift_over_drag_climb=12,
        CL_max=2,
        s_ref=60,
        n_engines=n_engines,
    )
    V_stall = (2 * weight / (rho * 60 * 2)) ** 0.5
    # At this climb angle, 1.3 V_stall at the obstacle would allow liftoff below 1.2 V_stall.
    V_liftoff = 1.2 * V_stall
    gamma = 0.3 - 1 / 12
    acceleration = 0.3 - (0.02 + 0.72 * 0.03 / 2)  # In g, Eqs. 5-74 and 5-76
    ground_roll = V_liftoff**2 / (2 * g * acceleration)
    airborne = V_liftoff**2 / (g * 2**0.5) + h / gamma
    landing_airborne = (((1.3 * V_stall) ** 2 - V_liftoff**2) / (2 * g) + h) / (
        2 * np.tand(3)
    )
    braking = V_liftoff**2 / (2 * g * 0.37)
    gamma_engine_out = 0.3 * (n_engines - 1) / n_engines - 1 / 12

    if n_engines == 1:  # It fails at liftoff, and the airplane stops.
        balanced = ground_roll + braking
    else:
        gamma_min = {2: 0.024, 3: 0.027, 4: 0.030}[n_engines]  # As in FAR 25.121(b)
        gamma_bar = 0.06 + gamma_engine_out - gamma_min
        balanced = (V_liftoff**2 / (2 * g) + h) / (1 + gamma_bar / 0.37) * (
            1 / acceleration + 1 / 0.37
        ) + 4.5 * V_liftoff

    expected = {
        "V_stall": V_stall,
        "V_obstacle": 1.3 * V_stall,
        "V_liftoff": V_liftoff,
        "V_approach": 1.3 * V_stall,
        "V_touchdown": V_liftoff,
        "flight_path_angle_climb": gamma,
        "flight_path_angle_climb_one_engine_out": gamma_engine_out,
        "takeoff_ground_roll_distance": ground_roll,
        "takeoff_airborne_distance": airborne,
        "takeoff_total_distance": ground_roll + airborne,
        "balanced_field_length": balanced,
        "landing_airborne_distance": landing_airborne,
        "landing_ground_roll_distance": 4.5 * V_liftoff + braking,
        "landing_total_distance": landing_airborne + 4.5 * V_liftoff + braking,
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
        (1 + 2**0.5 * 0.03) ** -0.5, rel=1e-3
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
    kwargs = {
        "design_mass_TOGW": 8000,
        "lift_over_drag_climb": 15,
        "CL_max": 1.9,
        "s_ref": 24,
        "n_engines": 2,
    }
    opti = asb.Opti()
    thrust = opti.variable(init_guess=30000, lower_bound=1000)
    results = field_length_analysis_torenbeek(thrust_at_liftoff=thrust, **kwargs)
    opti.subject_to(results["takeoff_total_distance"] < 1000)
    opti.minimize(thrust)
    sol = opti.solve(verbose=False)
    assert field_length_analysis_torenbeek(thrust_at_liftoff=sol(thrust), **kwargs)[
        "takeoff_total_distance"
    ] == pytest.approx(1000, rel=1e-4)


@pytest.mark.parametrize("n_engines", [1, 2, 4])
def test_field_length_analysis_by_hand(n_engines):
    """Distances at constant accelerations, V^2 / (2 a), for the airplane of the test above."""
    weight, h, V_failure = 20e3 * g, 35 * u.foot, 50
    results = field_length_analysis(
        design_mass_TOGW=20e3,
        thrust_at_liftoff=0.3 * weight,
        lift_over_drag_climb=12,
        CL_max=2,
        s_ref=60,
        n_engines=n_engines,
        V_engine_failure_balanced_field_length=V_failure,
    )
    V_stall = (2 * weight / (rho * 60 * 2)) ** 0.5
    V_liftoff = 1.2 * V_stall
    drag = 0.02 + 0.72 * 0.03 / 2  # Of the wheels and the air, over weight
    acceleration = g * (0.3 - drag)
    ground_roll = V_liftoff**2 / (2 * acceleration)
    airborne = h / (0.3 - 1 / 12)
    landing_airborne = h / np.tand(3)
    landing_ground_roll = 2 * V_liftoff + V_liftoff**2 / (2 * 0.37 * g)

    thrust_engine_out = 0.3 * (n_engines - 1) / n_engines
    if n_engines == 1:  # It fails at liftoff, and the airplane stops.
        accept = reject = ground_roll + V_liftoff**2 / (2 * 0.37 * g)
    else:
        until_failure = V_failure**2 / (2 * acceleration)
        accept = (
            until_failure
            + (V_liftoff**2 - V_failure**2) / (2 * g * (thrust_engine_out - drag))
            + h / (thrust_engine_out - 1 / 12)
        )
        reject = until_failure + 2 * V_failure + V_failure**2 / (2 * 0.37 * g)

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
    kwargs = {
        "design_mass_TOGW": 20e3,
        "thrust_at_liftoff": 0.3 * 20e3 * g,
        "lift_over_drag_climb": 12,
        "CL_max": 2,
        "s_ref": 60,
        "n_engines": 2,
        "inertia_time": 4.5,
    }
    opti = asb.Opti()
    V_1 = opti.variable(init_guess=50, lower_bound=0)
    results = field_length_analysis(
        V_engine_failure_balanced_field_length=V_1, **kwargs
    )
    accept = results["balanced_field_length_accept"]
    opti.subject_to(accept / 1e3 == results["balanced_field_length_reject"] / 1e3)
    sol = opti.solve(verbose=False)

    assert 0.7 * results["V_liftoff"] < sol(V_1) < results["V_liftoff"]
    assert sol(accept) > results["takeoff_total_distance"]
    assert sol(accept) == pytest.approx(
        field_length_analysis_torenbeek(**kwargs)["balanced_field_length"], rel=0.15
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
