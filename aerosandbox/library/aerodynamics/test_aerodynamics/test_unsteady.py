import pytest

import aerosandbox.numpy as np
from aerosandbox.library.aerodynamics.unsteady import (
    added_mass_due_to_pitching,
    calculate_lift_due_to_pitching_profile,
    calculate_lift_due_to_transverse_gust,
    calculate_reduced_time,
    gaussian_pitch,
    indicial_gust_response,
    indicial_pitch_response,
    kussners_function,
    linear_ramp_pitch,
    pitching_through_transverse_gust,
    sine_squared_gust,
    top_hat_gust,
    wagners_function,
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
        calculate_reduced_time(
            np.linspace(0, 10, 11), np.linspace(3, 10, 10), chord=2.0
        )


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


def test_added_mass_against_theodorsen():
    """
    Theodorsen (NACA TR-496, 1935): for small pitching oscillations about the midchord, the
    noncirculatory lift coefficient is pi * (d alpha / ds). It used to be half of that.
    """
    reduced_time = np.linspace(0, 20, 2001)
    k, amplitude = 0.3, 2.0  # Reduced frequency, and amplitude in degrees
    cl = added_mass_due_to_pitching(reduced_time, lambda s: amplitude * np.sin(k * s))
    cl_theodorsen = np.pi * k * np.deg2rad(amplitude) * np.cos(k * reduced_time)
    assert cl[1:-1] == pytest.approx(cl_theodorsen[1:-1], rel=2e-3, abs=1e-5)


def test_lift_due_to_harmonic_pitching_against_theodorsen():
    """
    The circulatory lift of an airfoil whose angle of attack at the three-quarter chord
    oscillates is 2 pi C(k) alpha. Theodorsen's function at k = 0.2 is C = 0.7276 - 0.1886i
    (from its definition with Hankel functions). R. T. Jones' approximation
    of Wagner's function is accurate to about 1%.
    """
    k = 0.2
    period = 2 * np.pi / k
    reduced_time = 5 * period + np.linspace(0, period, 17)[:-1]
    cl = calculate_lift_due_to_pitching_profile(
        reduced_time, lambda s: np.rad2deg(0.01 * np.sin(k * s))
    )
    in_phase = 2 * np.mean(cl * np.sin(k * reduced_time)) / (2 * np.pi * 0.01)
    out_of_phase = 2 * np.mean(cl * np.cos(k * reduced_time)) / (2 * np.pi * 0.01)
    assert in_phase == pytest.approx(0.7276, abs=0.015)
    assert out_of_phase == pytest.approx(-0.1886, abs=0.015)


def test_wagner_and_kussner_known_values():
    """Exact solutions: Wagner's function starts at 1/2, and Kussner's at 0. Both tend to 1."""
    assert wagners_function(0.0) == pytest.approx(0.5)
    assert kussners_function(0.0) == pytest.approx(0.0)
    assert wagners_function(1e3) == pytest.approx(1)
    assert kussners_function(1e3) == pytest.approx(1)
    assert indicial_pitch_response(1e3, 5.0) == pytest.approx(2 * np.pi * np.deg2rad(5))


def test_integer_reduced_time():
    """Integer arrays of reduced time used to truncate the lift to whole numbers."""
    for function, kwargs in [
        (calculate_lift_due_to_pitching_profile, {"angle_of_attack": 5.0}),
        (
            calculate_lift_due_to_transverse_gust,
            {"gust_velocity_profile": lambda s: 1.0, "plate_velocity": 2.0},
        ),
    ]:
        assert function(np.arange(0, 20, 5), **kwargs) == pytest.approx(
            function(np.arange(0.0, 20.0, 5.0), **kwargs)
        )


def test_calculate_reduced_time_accepts_numpy_scalars():
    time = np.linspace(0, 1, 3)
    for velocity in [np.float32(3), np.int64(3), np.array(3.0)]:
        assert calculate_reduced_time(time, velocity, 1.0) == pytest.approx(6 * time)


@pytest.mark.parametrize("duration", [0.3, 3.0])
def test_short_gust_after_a_long_time(duration):
    """
    A gust that is short in comparison to the time before it, against the superposition of its
    two edges. The integral used to step over such a gust, and lose up to 9% of the peak of the
    longer one, and all of the shorter one.
    """
    reduced_time = np.linspace(95, 300, 42)
    start, end, velocity_ratio = 103.3, 103.3 + duration, 0.1
    cl = calculate_lift_due_to_transverse_gust(
        reduced_time,
        gust_velocity_profile=lambda s: 1.0 if start <= s <= end else 0.0,
        plate_velocity=1 / velocity_ratio,
    )
    cl_expected = (
        2
        * np.pi
        * velocity_ratio
        * (
            kussners_function(reduced_time - start)
            - kussners_function(reduced_time - end)
        )
    )
    assert cl == pytest.approx(cl_expected, abs=1e-3 * np.max(cl_expected))


def test_example_profiles():
    """The gusts last from 5 to 10 semichords, and peak at 1. The pitching profiles are in degrees."""
    assert [top_hat_gust(s) for s in [4, 5, 7.5, 10, 11]] == [0, 1, 1, 1, 0]
    assert [sine_squared_gust(s) for s in [4, 5, 7.5, 10, 11]] == pytest.approx(
        [0, 0, 1, 0, 0]
    )
    assert gaussian_pitch(7.5) == pytest.approx(-25)
    assert gaussian_pitch(10.5) == pytest.approx(-25 / np.e)
    assert [linear_ramp_pitch(s) for s in [0, 5, 7.5, 20]] == pytest.approx(
        [0, -16.5, -25, 0]
    )


if __name__ == "__main__":
    pytest.main([__file__])
