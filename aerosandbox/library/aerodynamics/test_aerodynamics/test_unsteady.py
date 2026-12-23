import aerosandbox.numpy as np
import pytest

from aerosandbox.library.aerodynamics.unsteady import (
    calculate_reduced_time,
    wagners_function,
    kussners_function,
    indicial_gust_response,
    calculate_lift_due_to_transverse_gust,
    calculate_lift_due_to_pitching_profile,
    pitching_through_transverse_gust,
    top_hat_gust,
)


def test_indicial_gust_response_is_chord_invariant():
    """
    Reduced time is already nondimensionalized by the semichord, so the gust
    response at a given reduced time must not depend on the (dimensional) chord.
    """
    reduced_time = np.linspace(0, 10, 21)
    kwargs = dict(
        gust_velocity=1.0,
        plate_velocity=10.0,
        angle_of_attack=20,  # degrees; nonzero to activate the gust-entry offset
    )
    cl_chord_1 = indicial_gust_response(reduced_time, **kwargs, chord=1)
    cl_chord_4 = indicial_gust_response(reduced_time, **kwargs, chord=4)

    assert cl_chord_1 == pytest.approx(cl_chord_4)


def test_indicial_gust_response_offset_in_semichords():
    """
    The gust-entry offset should equal (1 - cos(alpha)) semichords, so the
    response should equal Kussner's function evaluated at the shifted reduced time.
    """
    reduced_time = np.linspace(0, 10, 21)
    gust_velocity = 1.0
    plate_velocity = 10.0
    alpha_deg = 20.0
    alpha_rad = np.deg2rad(alpha_deg)

    cl = indicial_gust_response(
        reduced_time,
        gust_velocity=gust_velocity,
        plate_velocity=plate_velocity,
        angle_of_attack=alpha_deg,
        chord=3.7,  # Should have no effect
    )
    cl_expected = (
        2
        * np.pi
        * np.arctan(gust_velocity / plate_velocity)
        * np.cos(alpha_rad)
        * kussners_function(reduced_time - (1 - np.cos(alpha_rad)))
    )
    assert cl == pytest.approx(cl_expected)


def test_indicial_gust_response_zero_alpha_unchanged():
    """At zero angle of attack, there is no offset, for any chord."""
    reduced_time = np.linspace(0, 10, 21)
    cl = indicial_gust_response(
        reduced_time, gust_velocity=1.0, plate_velocity=10.0, chord=5
    )
    cl_expected = 2 * np.pi * np.arctan(1.0 / 10.0) * kussners_function(reduced_time)
    assert cl == pytest.approx(cl_expected)


def test_transverse_gust_lift_is_chord_invariant():
    reduced_time = np.linspace(0, 10, 5)
    kwargs = dict(
        gust_velocity_profile=top_hat_gust,
        plate_velocity=10.0,
        angle_of_attack=20.0,  # degrees, constant
    )
    cl_chord_1 = calculate_lift_due_to_transverse_gust(reduced_time, **kwargs, chord=1)
    cl_chord_4 = calculate_lift_due_to_transverse_gust(reduced_time, **kwargs, chord=4)

    assert cl_chord_1 == pytest.approx(cl_chord_4)


def test_calculate_reduced_time_int_array_does_not_truncate():
    """
    An integer `time` array used to make the trapezoidal accumulation happen
    in integer arithmetic, silently truncating the result.
    """
    time_int = np.arange(0, 10)
    time_float = time_int.astype(float)
    velocity = np.linspace(3, 10, 10)
    chord = 2.0

    s_int = calculate_reduced_time(time_int, velocity, chord)
    s_float = calculate_reduced_time(time_float, velocity, chord)

    assert s_int == pytest.approx(s_float)


def test_calculate_reduced_time_constant_velocity():
    """For constant velocity, reduced time is s = 2 * U * t / c."""
    time = np.linspace(0, 10, 11)
    velocity = 4.0
    chord = 2.0
    assert calculate_reduced_time(time, velocity, chord) == pytest.approx(
        2 * velocity * time / chord
    )
    ### Array-velocity path should agree with the constant-velocity path
    assert calculate_reduced_time(
        time, velocity * np.ones_like(time), chord
    ) == pytest.approx(2 * velocity * time / chord)


def test_pitching_through_transverse_gust_accepts_float_angle_of_attack():
    """
    The docstring advertises `angle_of_attack: Callable | float`, but float
    input used to crash with `TypeError: 'float' object is not callable`.
    """
    reduced_time = np.linspace(0, 10, 5)

    cl_float = pitching_through_transverse_gust(
        reduced_time,
        gust_velocity_profile=top_hat_gust,
        plate_velocity=10.0,
        angle_of_attack=5.0,
    )

    ### Should be identical to passing an equivalent constant Callable
    cl_callable = pitching_through_transverse_gust(
        reduced_time,
        gust_velocity_profile=top_hat_gust,
        plate_velocity=10.0,
        angle_of_attack=lambda s: 5.0,
    )
    assert cl_float == pytest.approx(cl_callable)


def test_calculate_reduced_time_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        calculate_reduced_time(np.linspace(0, 10, 11), np.linspace(3, 10, 10), chord=2.0)


def test_transverse_gust_ndarray_angle_of_attack_raises():
    reduced_time = np.linspace(0, 10, 5)
    with pytest.raises(TypeError):
        calculate_lift_due_to_transverse_gust(
            reduced_time,
            gust_velocity_profile=top_hat_gust,
            plate_velocity=10.0,
            angle_of_attack=np.ones(5),
        )


def test_pitching_profile_negative_reduced_time_raises():
    with pytest.raises(ValueError):
        calculate_lift_due_to_pitching_profile(
            np.linspace(-5, 5, 11), angle_of_attack=5.0
        )


def test_wagner_and_kussner_functions_are_finite_and_zero_for_negative_reduced_time():
    """
    Both Wagner's and Kussner's functions are defined to be 0 for reduced time
    s < 0. Far in the past (large negative s) the exp() terms overflow, and the
    common pattern ``expr * np.where(s >= 0, 1, 0)`` then produces NaN (inf * 0)
    instead of 0, plus a RuntimeWarning.
    """
    large_negative = np.array([-1e4, -5e3, -500.0, -10.0, -1.0])

    assert np.all(np.isfinite(wagners_function(large_negative)))
    assert np.all(np.isfinite(kussners_function(large_negative)))

    assert wagners_function(large_negative) == pytest.approx(
        np.zeros_like(large_negative)
    )
    assert kussners_function(large_negative) == pytest.approx(
        np.zeros_like(large_negative)
    )

    ### Scalars
    assert wagners_function(-5000.0) == pytest.approx(0.0)
    assert kussners_function(-5000.0) == pytest.approx(0.0)


def test_wagner_and_kussner_functions_unchanged_for_nonnegative_reduced_time():
    """
    Guards that the overflow fix leaves the s >= 0 behavior (the Jones and
    Sears-Sparks approximations) untouched.
    """
    reduced_time = np.linspace(0, 10, 51)

    assert wagners_function(reduced_time) == pytest.approx(
        1 - 0.165 * np.exp(-0.0455 * reduced_time) - 0.335 * np.exp(-0.3 * reduced_time)
    )
    assert kussners_function(reduced_time) == pytest.approx(
        1 - 0.5 * np.exp(-0.13 * reduced_time) - 0.5 * np.exp(-reduced_time)
    )


if __name__ == "__main__":
    pytest.main([__file__])
