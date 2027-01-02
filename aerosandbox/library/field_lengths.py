import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.numpy.typing import Vectorizable
import aerosandbox.tools.units as u
from aerosandbox._renamed import renamed_arguments


def _where(condition, value_if_true, value_if_false):
    """Like `np.where`, but gives a plain number instead of a 0-dimensional array."""
    result = np.where(condition, value_if_true, value_if_false)
    return result[()] if isinstance(result, np.ndarray) else result


def _check_n_engines(n_engines) -> None:
    if not np.is_symbolic(n_engines):
        n_engines = np.array(n_engines)
        if np.any(n_engines < 1) or np.any(n_engines != np.round(n_engines)):
            raise ValueError("`n_engines` must be an integer >= 1")


@renamed_arguments
def field_length_analysis_torenbeek(
    design_mass_TOGW: Vectorizable,
    thrust_at_liftoff: Vectorizable,
    lift_over_drag_climb: Vectorizable,
    CL_max: Vectorizable,
    s_ref: Vectorizable,
    n_engines: int,
    atmosphere: asb.Atmosphere | None = None,
    *,
    CD_zero_lift: Vectorizable = 0.03,
    obstacle_height: Vectorizable = 35 * u.foot,
    friction_coefficient: Vectorizable = 0.02,
    V_obstacle_over_V_stall: Vectorizable = 1.3,
    minimum_V_liftoff_over_V_stall: Vectorizable = 1.2,
    V_approach_over_V_stall: Vectorizable = 1.3,
    maximum_braking_deceleration_g: Vectorizable = 0.37,
    inertia_time: Vectorizable = 4.5,
    approach_angle_deg: Vectorizable = 3,
) -> dict[str, Vectorizable]:
    """
    Perform a field length analysis on an aircraft.

    Returns a dictionary of field length parameters.

    All numeric inputs can be arrays, for example to compare designs. Where an airplane cannot climb
    after liftoff, because its thrust-to-weight ratio is too low, the results that depend on the climb
    are NaN. If none of the airplanes can climb, this raises a ValueError.

    Parameters
    ----------
    design_mass_TOGW : Vectorizable
        The takeoff gross weight of the entire aircraft [kg].
    thrust_at_liftoff : Vectorizable
        The thrust of the aircraft at the moment of liftoff [N].
    lift_over_drag_climb : Vectorizable
        The lift-to-drag ratio of the aircraft during the climb phase of takeoff
        [dimensionless].
    CL_max : Vectorizable
        The maximum lift coefficient of the aircraft [dimensionless]. Assumes any
        lift-augmentation devices (e.g., slats, flaps) are deployed.
    s_ref : Vectorizable
        The reference area of the aircraft [m^2].
    n_engines : int
        The number of engines on the aircraft. Used during balanced field length calculation,
        which involves a single-engine-failure assumption.
    atmosphere : asb.Atmosphere | None
        The atmosphere object to use for the analysis. Defaults to sea level.
    CD_zero_lift : Vectorizable
        The zero-lift drag coefficient of the aircraft [dimensionless].
    obstacle_height : Vectorizable
        The height of the obstacle clearance [m].

        Note:

        * FAR 23 requires a 50 foot obstacle clearance height.

        * FAR 25 requires a 35 foot obstacle clearance height.
    friction_coefficient : Vectorizable
        The coefficient of friction between the wheels and the runway.

        * 0.02 is a good value for a dry concrete runway.

        * 0.045 is a good value for short grass.
    V_obstacle_over_V_stall : Vectorizable
        The ratio of the airspeed while flying over the obstacle to the stall airspeed.
    minimum_V_liftoff_over_V_stall : Vectorizable
        The minimum-allowable ratio of the liftoff airspeed to the stall airspeed.
    V_approach_over_V_stall : Vectorizable
        The ratio of the approach airspeed to the stall airspeed.
    maximum_braking_deceleration_g : Vectorizable
        The maximum deceleration of the aircraft during braking [G].

        This is used when calculating the "brake" portion of the "accelerate-brake" balanced
        field length, as well as the braking during normal landing.

        * Standard brakes are around 0.37 G on dry concrete.

        * Advanced brakes with optimum brake pressure control, lift dumpers, and nosewheel
          braking can be as high as 0.5 G on dry concrete.
    inertia_time : Vectorizable
        The time it takes for the pilot and aircraft to collectively react to an engine
        failure during takeoff [seconds]. This is collectively the sum of:

        * The pilot's reaction time

        * The time it takes the other engines to spool down, in the event of a rejected
          takeoff and deceleration on the ground.
    approach_angle_deg : Vectorizable
        The flight path angle during a normal landing approach [degrees].

    Returns
    -------
    dict[str, Vectorizable]
        A dictionary of field length parameters, including:

        * "takeoff_ground_roll_distance": The distance the aircraft will roll on the ground
          during a normal takeoff before liftoff [meters].

        * "takeoff_airborne_distance": The distance the aircraft will travel in the air
          during a normal takeoff [meters]. This is after liftoff, but before the aircraft
          has reached the obstacle clearance height.

        * "takeoff_total_distance": The total field length required during a normal takeoff
          [meters]. This includes both the ground roll itself, as well as the airborne
          distance before the obstacle clearance height is reached.

        * "balanced_field_length": The field length required for takeoff and obstacle
          clearance when one engine fails at "decision speed" [meters]. Decision speed is
          the speed during the ground roll at which, if an engine fails, the aircraft can
          either continue the takeoff or brake to a complete stop in the same total distance.

        * "landing_airborne_distance": The distance the aircraft will travel in the air
          during a normal landing before touchdown [meters]. Note that a normal landing
          involves passing the runway threshold at the specified obstacle clearance height.

        * "landing_ground_roll_distance": The distance the aircraft will roll on the ground
          after touchdown during a normal landing [meters].

        * "landing_total_distance": The total field length required during a normal landing
          [meters]. This includes both the airborne distance beyond the threshold that is
          required for obstacle clearance, as well as the ground roll distance after
          touchdown.

        * "V_stall": The stall speed of the aircraft at its takeoff gross weight [m/s].

        * "V_liftoff": The airspeed at the moment of liftoff during a normal takeoff [m/s].

        * "V_obstacle": The airspeed when the aircraft reaches the obstacle clearance height
          during a normal takeoff [m/s].

        * "V_approach": The airspeed when the aircraft reaches the runway threshold during a
          normal landing.

        * "V_touchdown": The airspeed when the aircraft touches down during a normal landing.

        * "flight_path_angle_climb": The flight path angle during a normal takeoff at the
          point when the airplane reaches the obstacle clearance height [radians].

        * "flight_path_angle_climb_one_engine_out": The flight path angle during a
          critical-engine-out takeoff at the point when the airplane reaches the obstacle
          clearance height [radians]. If this number is negative, engine failure results in
          inability to climb.

    References
    ----------
    * "Torenbeek": Egbert Torenbeek, "Synthesis of Subsonic Airplane Design", 1976.
      (Generally, section 5.4.5: Takeoff)
    """
    ### Set defaults
    if atmosphere is None:
        atmosphere = asb.Atmosphere(altitude=0)

    ### Constants
    g = 9.81  # m/s^2, gravitational acceleration

    ##### Normal takeoff analysis #####

    ### Compute TWR and climb physics
    thrust_over_weight_takeoff = thrust_at_liftoff / (design_mass_TOGW * g)

    flight_path_angle_climb = thrust_over_weight_takeoff - 1 / lift_over_drag_climb

    if not np.is_symbolic(flight_path_angle_climb):
        can_climb = flight_path_angle_climb > 0
        if np.size(can_climb) and not np.any(can_climb):  # (Not of an empty batch)
            raise ValueError(
                "The computed climb flight path angle is non-positive "
                f"(flight_path_angle_climb = {flight_path_angle_climb}), meaning the aircraft cannot "
                "climb over the obstacle after liftoff. This happens when the takeoff thrust-to-weight "
                "ratio is not greater than 1 / lift_over_drag_climb; the takeoff airborne distance "
                "would be undefined. Increase `thrust_at_liftoff` or `lift_over_drag_climb`."
            )
        if not np.all(can_climb):
            flight_path_angle_climb = _where(can_climb, flight_path_angle_climb, np.nan)

    ### V_stall is the stall speed of the airplane.
    V_stall = np.sqrt(
        2 * design_mass_TOGW * g / (atmosphere.density() * s_ref * CL_max)
    )

    ### V_obstacle is the airspeed at the obstacle clearance height
    V_obstacle = V_obstacle_over_V_stall * V_stall

    ### V_liftoff is the airspeed at the moment of liftoff
    V_liftoff = V_obstacle * np.softmax(
        (1 + flight_path_angle_climb * 2**0.5) ** -0.5,  # From Torenbeek
        minimum_V_liftoff_over_V_stall / V_obstacle_over_V_stall,
        hardness=1 / 0.01,
    )

    takeoff_effective_friction_coefficient = (  # From Torenbeek, Eq. 5-76; an approximation
        friction_coefficient + 0.72 * (CD_zero_lift / CL_max)
    )

    # From Torenbeek, Eq. 5-74
    takeoff_acceleration_g = (
        thrust_over_weight_takeoff - takeoff_effective_friction_coefficient
    )

    takeoff_ground_roll_distance = V_liftoff**2 / (2 * g * takeoff_acceleration_g)

    ### Compute the airborne distance required to clear the obstacle
    # From Torenbeek. Assumes an air maneuver after liftoff with CL=CL_liftoff and constant (thrust - drag).
    takeoff_airborne_distance = (V_liftoff**2 / (g * 2**0.5)) + (
        obstacle_height / flight_path_angle_climb
    )

    ### Compute the total distance required for normal takeoff, including obstacle clearance
    takeoff_total_distance = takeoff_ground_roll_distance + takeoff_airborne_distance

    ##### Balanced field length analysis #####

    _check_n_engines(n_engines)

    # If there is only one engine, the worst time *during the ground roll* for the engine to fail is right at liftoff.
    balanced_field_length_single_engine = takeoff_ground_roll_distance + (
        V_liftoff**2 / (2 * g * maximum_braking_deceleration_g)
    )

    ### The flight path angle during a climb with one engine inoperative.
    flight_path_angle_climb_one_engine_out = (
        thrust_over_weight_takeoff * (n_engines - 1) / n_engines
        - 1 / lift_over_drag_climb
    )

    minimum_allowable_flight_path_angle = _where(
        n_engines <= 2, 0.024, _where(n_engines == 3, 0.027, 0.030)
    )

    # This is an approximation made by Torenbeek (Eq. 5-90, see citation in docstring)
    gamma_bar_takeoff = 0.06 + (
        flight_path_angle_climb_one_engine_out - minimum_allowable_flight_path_angle
    )

    balanced_field_length_multi_engine = (  # From Torenbeek, Eq. 5-89, modified to have inertia distance scale with V_liftoff
        (
            V_liftoff**2
            / (2 * g * (1 + gamma_bar_takeoff / maximum_braking_deceleration_g))
        )
        * (1 / takeoff_acceleration_g + 1 / maximum_braking_deceleration_g)
        * (1 + (2 * g * obstacle_height) / V_liftoff**2)
        + inertia_time * V_liftoff
    )

    balanced_field_length = _where(
        n_engines == 1,
        balanced_field_length_single_engine,
        balanced_field_length_multi_engine,
    )

    # Do a softmax to make sure that the BFL is never shorter than the normal takeoff distance.
    balanced_field_length = np.softmax(
        balanced_field_length,
        takeoff_total_distance,
        softness=takeoff_total_distance / 100,
    )

    ##### Landing analysis #####

    # The factor of 2 is an approximation factor from Torenbeek, Section 5.4.6
    gamma_bar_landing = 2 * np.tand(approach_angle_deg)

    ### Compute the landing distance
    V_approach = V_approach_over_V_stall * V_stall
    V_touchdown = V_liftoff

    landing_airborne_distance = (  # From Torenbeek
        (V_approach**2 - V_touchdown**2) / (2 * g) + obstacle_height
    ) / gamma_bar_landing

    landing_ground_roll_distance = inertia_time * V_touchdown + V_touchdown**2 / (
        2 * g * maximum_braking_deceleration_g
    )

    landing_total_distance = landing_airborne_distance + landing_ground_roll_distance

    return {
        "takeoff_ground_roll_distance": takeoff_ground_roll_distance,
        "takeoff_airborne_distance": takeoff_airborne_distance,
        "takeoff_total_distance": takeoff_total_distance,
        "balanced_field_length": balanced_field_length,
        "landing_airborne_distance": landing_airborne_distance,
        "landing_ground_roll_distance": landing_ground_roll_distance,
        "landing_total_distance": landing_total_distance,
        "V_stall": V_stall,
        "V_liftoff": V_liftoff,
        "V_obstacle": V_obstacle,
        "V_approach": V_approach,
        "V_touchdown": V_touchdown,
        "flight_path_angle_climb": flight_path_angle_climb,
        "flight_path_angle_climb_one_engine_out": flight_path_angle_climb_one_engine_out,
    }


@renamed_arguments
def field_length_analysis(
    design_mass_TOGW: Vectorizable,
    thrust_at_liftoff: Vectorizable,
    lift_over_drag_climb: Vectorizable,
    CL_max: Vectorizable,
    s_ref: Vectorizable,
    n_engines: int,
    V_engine_failure_balanced_field_length: Vectorizable,
    atmosphere: asb.Atmosphere | None = None,
    *,
    CD_zero_lift: Vectorizable = 0.03,
    obstacle_height: Vectorizable = 35 * u.foot,
    friction_coefficient: Vectorizable = 0.02,
    minimum_V_liftoff_over_V_stall: Vectorizable = 1.2,
    maximum_braking_deceleration_g: Vectorizable = 0.37,
    inertia_time: Vectorizable = 2,
    approach_angle_deg: Vectorizable = 3,
) -> dict[str, Vectorizable]:
    """
    Perform a field length analysis on an aircraft, using simple physics-based kinematics.

    Returns a dictionary of field length parameters.

    Similar in spirit to `field_length_analysis_torenbeek()` (see that function for citations
    and for more detailed parameter documentation), but uses simpler physics-based kinematics
    for each takeoff segment. Instead of directly computing a balanced field length, it
    computes the field lengths for both possible outcomes ("accept" = continue the takeoff;
    "reject" = brake to a stop) of an engine failure at a user-specified airspeed
    `V_engine_failure_balanced_field_length`. The balanced field length can then be found by
    (e.g., iteratively or in an optimization problem) finding the engine-failure airspeed
    (the "decision speed") that makes both outcomes require the same distance.

    Parameters
    ----------
    design_mass_TOGW : Vectorizable
        The takeoff gross weight of the entire aircraft [kg].
    thrust_at_liftoff : Vectorizable
        The thrust of the aircraft at the moment of liftoff [N].
    lift_over_drag_climb : Vectorizable
        The lift-to-drag ratio of the aircraft during the climb phase of takeoff
        [dimensionless].
    CL_max : Vectorizable
        The maximum lift coefficient of the aircraft [dimensionless], with any
        lift-augmentation devices (e.g., slats, flaps) deployed.
    s_ref : Vectorizable
        The reference area of the aircraft [m^2].
    n_engines : int
        The number of engines on the aircraft. Used during the engine-failure ("balanced
        field length") calculations, which assume a single engine failure.
    V_engine_failure_balanced_field_length : Vectorizable
        The airspeed [m/s] at which the critical engine is assumed to fail during the takeoff
        ground roll, for the accept/reject ("balanced field length") calculations.
    atmosphere : asb.Atmosphere | None
        The atmosphere object to use for the analysis. Defaults to sea level.
    CD_zero_lift : Vectorizable
        The zero-lift drag coefficient of the aircraft [dimensionless].
    obstacle_height : Vectorizable
        The height of the obstacle clearance [m].
    friction_coefficient : Vectorizable
        The coefficient of rolling friction between the wheels and the runway (brakes off).
    minimum_V_liftoff_over_V_stall : Vectorizable
        The ratio of the liftoff airspeed to the stall airspeed.
    maximum_braking_deceleration_g : Vectorizable
        The maximum deceleration of the aircraft during braking [G].
    inertia_time : Vectorizable
        The time it takes for the pilot and aircraft to collectively react to an engine
        failure during takeoff [seconds].
    approach_angle_deg : Vectorizable
        The flight path angle during a normal landing approach [degrees].

    Returns
    -------
    dict[str, Vectorizable]
        A dictionary of field length parameters, including:

        * "takeoff_ground_roll_distance": The distance the aircraft will roll on the ground
          during a normal takeoff before liftoff [meters].

        * "takeoff_airborne_distance": The distance the aircraft will travel in the air
          during a normal takeoff [meters]. This is after liftoff, but before the aircraft
          has reached the obstacle clearance height.

        * "takeoff_total_distance": The total field length required during a normal takeoff
          [meters]. This includes both the ground roll itself, as well as the airborne
          distance before the obstacle clearance height is reached.

        * "balanced_field_length_accept": The total field length required [meters] if the
          critical engine fails at `V_engine_failure_balanced_field_length` during the ground
          roll and the takeoff is *continued*, with the remaining acceleration and
          obstacle-clearance climb performed with one engine inoperative.

        * "balanced_field_length_reject": The total field length required [meters] if the
          critical engine fails at `V_engine_failure_balanced_field_length` during the ground
          roll and the takeoff is *rejected*, with the aircraft braking to a complete stop.

        * "landing_airborne_distance": The distance the aircraft will travel in the air
          during a normal landing before touchdown [meters]. Note that a normal landing
          involves passing the runway threshold at the specified obstacle clearance height.

        * "landing_ground_roll_distance": The distance the aircraft will roll on the ground
          after touchdown during a normal landing [meters].

        * "landing_total_distance": The total field length required during a normal landing
          [meters]. This includes both the airborne distance beyond the threshold that is
          required for obstacle clearance, as well as the ground roll distance after
          touchdown.

        * "V_stall": The stall speed of the aircraft at its takeoff gross weight [m/s].

        * "V_liftoff": The airspeed at the moment of liftoff during a normal takeoff [m/s].

        * "V_touchdown": The airspeed when the aircraft touches down during a normal landing
          [m/s].

        * "flight_path_angle_climb": The flight path angle during a normal takeoff at the
          point when the airplane reaches the obstacle clearance height [radians].
          (Softmax-floored to be non-negative.)

        * "flight_path_angle_climb_one_engine_out": The flight path angle during a
          critical-engine-out takeoff at the point when the airplane reaches the obstacle
          clearance height [radians]. For a single-engine aircraft, this is negative (engine
          failure results in inability to climb); for multi-engine aircraft, this is
          softmax-floored to be non-negative.
    """
    ### Set defaults
    if atmosphere is None:
        atmosphere = asb.Atmosphere(altitude=0)

    ### Constants
    g = 9.81  # m/s^2, gravitational acceleration

    ### Compute TWR and climb physics
    thrust_over_weight_takeoff = thrust_at_liftoff / (design_mass_TOGW * g)

    ##### Compute various accelerations
    acceleration_friction_and_drag = (
        -g
        * (  # Based on Torenbeek, Eq. 5-76; an approximation
            friction_coefficient + 0.72 * (CD_zero_lift / CL_max)
        )
    )
    acceleration_braking = -g * maximum_braking_deceleration_g
    acceleration_engines = thrust_at_liftoff / design_mass_TOGW

    acceleration_takeoff = acceleration_engines + acceleration_friction_and_drag
    acceleration_landing = acceleration_braking

    ##### Normal takeoff analysis #####

    ### V_stall is the stall speed of the airplane.
    V_stall = np.sqrt(
        2 * design_mass_TOGW * g / (atmosphere.density() * s_ref * CL_max)
    )

    ### V_liftoff is the airspeed at the moment of liftoff
    V_liftoff = minimum_V_liftoff_over_V_stall * V_stall

    takeoff_ground_roll_distance = V_liftoff**2 / (2 * acceleration_takeoff)

    ### Compute the airborne distance required to clear the obstacle
    flight_path_angle_climb = (  # radians, small angle approximation
        thrust_over_weight_takeoff - 1 / lift_over_drag_climb
    )
    flight_path_angle_climb = np.softmax(flight_path_angle_climb, 0, softness=0.001)

    takeoff_airborne_distance = obstacle_height / flight_path_angle_climb

    ### Compute the total distance required for normal takeoff, including obstacle clearance
    takeoff_total_distance = takeoff_ground_roll_distance + takeoff_airborne_distance

    ##### Normal landing analysis #####
    landing_airborne_distance = obstacle_height / np.tand(approach_angle_deg)

    V_touchdown = V_liftoff

    landing_ground_roll_distance = inertia_time * V_touchdown + V_touchdown**2 / (
        2 * -acceleration_landing
    )

    landing_total_distance = landing_airborne_distance + landing_ground_roll_distance

    ##### Balanced field length analysis #####

    _check_n_engines(n_engines)

    # If there is only one engine, the worst time *during the ground roll* for the engine to fail is right at liftoff.
    balanced_field_length_single_engine = takeoff_ground_roll_distance + (
        V_liftoff**2 / (2 * -acceleration_landing)
    )

    acceleration_takeoff_one_engine_out = (
        acceleration_engines * (n_engines - 1) / n_engines
        + acceleration_friction_and_drag
    )

    ### The flight path angle during a climb with one engine inoperative.
    flight_path_angle_climb_one_engine_out = (
        thrust_over_weight_takeoff * (n_engines - 1) / n_engines
        - 1 / lift_over_drag_climb
    )
    flight_path_angle_climb_one_engine_out = _where(
        n_engines == 1,
        flight_path_angle_climb_one_engine_out,
        np.softmax(flight_path_angle_climb_one_engine_out, 0, softness=0.001),
    )

    balanced_field_length_accept = _where(
        n_engines == 1,
        balanced_field_length_single_engine,
        (
            V_engine_failure_balanced_field_length**2 / (2 * acceleration_takeoff)
        )  # Both engines working
        + (
            (V_liftoff**2 - V_engine_failure_balanced_field_length**2)
            / (2 * acceleration_takeoff_one_engine_out)
        )
        + (obstacle_height / flight_path_angle_climb_one_engine_out),
    )

    balanced_field_length_reject = _where(
        n_engines == 1,
        balanced_field_length_single_engine,
        (
            V_engine_failure_balanced_field_length**2 / (2 * acceleration_takeoff)
        )  # Both engines working
        + (
            inertia_time * V_engine_failure_balanced_field_length
        )  # Reaction time for pilot / engines
        + (
            V_engine_failure_balanced_field_length**2 / (2 * -acceleration_landing)
        ),  # Braking time
    )

    return {
        "takeoff_ground_roll_distance": takeoff_ground_roll_distance,
        "takeoff_airborne_distance": takeoff_airborne_distance,
        "takeoff_total_distance": takeoff_total_distance,
        "balanced_field_length_accept": balanced_field_length_accept,
        "balanced_field_length_reject": balanced_field_length_reject,
        "landing_airborne_distance": landing_airborne_distance,
        "landing_ground_roll_distance": landing_ground_roll_distance,
        "landing_total_distance": landing_total_distance,
        "V_stall": V_stall,
        "V_liftoff": V_liftoff,
        "V_touchdown": V_touchdown,
        "flight_path_angle_climb": flight_path_angle_climb,
        "flight_path_angle_climb_one_engine_out": flight_path_angle_climb_one_engine_out,
    }


if __name__ == "__main__":
    from aerosandbox.tools import units as u

    results = field_length_analysis(
        design_mass_TOGW=19000 * u.lbm,
        thrust_at_liftoff=19000 * u.lbf * 0.3,
        lift_over_drag_climb=20,
        CL_max=1.9,
        s_ref=24,
        n_engines=2,
        V_engine_failure_balanced_field_length=70,
        atmosphere=asb.Atmosphere(altitude=0),
    )

    results_torenbeek = field_length_analysis_torenbeek(
        design_mass_TOGW=19000 * u.lbm,
        thrust_at_liftoff=19000 * u.lbf * 0.3,
        lift_over_drag_climb=20,
        CL_max=1.9,
        s_ref=24,
        n_engines=2,
        atmosphere=asb.Atmosphere(altitude=0),
    )

    from pprint import pprint

    pprint(results)
