import aerosandbox as asb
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
    airplane_response_to_gust,
)
from aerosandbox.library.regulations.far_part_23 import gust_load_factors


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


### An arbitrary light airplane, with an airplane mass ratio of 14.1
gust_test_airplane = dict(
    mass=600, wing_area=12, mean_geometric_chord=1.05, CLa=5.5, velocity=55
)


@pytest.mark.parametrize("mass_ratio", [3, 10, 30, 100])
def test_airplane_response_to_gust_agrees_with_Pratt(mass_ratio):
    """
    Pratt's formula (NACA TR 1206, Equations 9 and 11) is a fit to this equation of motion, for a
    gust gradient distance of 12.5 chords. Pratt used other approximations of the lift functions.
    """
    mass = mass_ratio * 1.225 * 1.05 * 5.5 * 12 / 2
    airplane = {**gust_test_airplane, "mass": mass}
    response = airplane_response_to_gust(**airplane, gust_velocity=15)
    n_pratt, _ = gust_load_factors(
        airspeed_EAS=airplane.pop("velocity"), gust_velocity_EAS=15, **airplane
    )
    assert np.max(response["load_factor"]) - 1 == pytest.approx(n_pratt - 1, rel=0.03)


@pytest.mark.parametrize("gust_gradient_distance", [3, 13, 50])
def test_airplane_response_to_gust_satisfies_equation_of_motion(gust_gradient_distance):
    """
    Checks the response against the superposition integrals of NACA TR 1206, Equation 2: the lift
    from the gust with `kussners_function()`, less that from heaving with `wagners_function()`.
    """
    g = 9.80665
    response = airplane_response_to_gust(
        **gust_test_airplane,
        gust_velocity=15,
        gust_gradient_distance=gust_gradient_distance,
    )
    s = 2 * 55 * response["time"] / 1.05  # Reduced time
    heave_velocity_steps = g * np.diff(response["time"]) * (
        np.diff(response["load_factor"]) / 2
    ) + g * np.diff(response["time"]) * (response["load_factor"][:-1] - 1)
    gust_steps = np.diff(response["gust_velocity"])

    s_mid = (s[1:] + s[:-1]) / 2
    effective_velocity = np.array(
        [
            np.sum(gust_steps * kussners_function(s_i - s_mid))
            - np.sum(heave_velocity_steps * wagners_function(s_i - s_mid))
            for s_i in s
        ]
    )
    delta_n = 1.225 * 55 * effective_velocity * 5.5 * 12 / (2 * 600 * g)
    assert response["load_factor"] - 1 == pytest.approx(delta_n, abs=0.01)


@pytest.mark.parametrize("n", [1, 5, 301])  # 301 is the number of time steps inside
@pytest.mark.parametrize(
    "name", ["mass", "velocity", "gust_velocity", "gust_gradient_distance", "density"]
)
def test_airplane_response_to_gust_rejects_arrays(name, n):
    inputs = {**gust_test_airplane, "gust_velocity": 15, name: np.linspace(9, 107, n)}
    with pytest.raises(ValueError, match=f"`{name}` must be a single number"):
        airplane_response_to_gust(**inputs)


def test_airplane_response_to_gust_gradient_matches_finite_differences():
    import casadi as cas

    x_0 = [600, 12, 1.05, 5.5, 55, 15, 20, 1.1]  # In the order of the arguments

    def peak(x):
        return np.max(airplane_response_to_gust(*x)["load_factor"])

    x = cas.MX.sym("x", 8)
    y = peak([x[i] for i in range(8)])
    y_0, gradient = cas.Function("f", [x], [y, cas.gradient(y, x)])(x_0)
    assert float(y_0) == pytest.approx(peak(x_0))
    for i in range(8):
        step = 1e-5 * x_0[i]
        x_plus = [v + step * (i == j) for j, v in enumerate(x_0)]
        x_minus = [v - step * (i == j) for j, v in enumerate(x_0)]
        assert float(gradient[i]) == pytest.approx(
            (peak(x_plus) - peak(x_minus)) / (2 * step), rel=1e-4
        )


def test_airplane_response_to_gust_in_optimization():
    """Find the smallest mass at which the airplane is not thrown about too much."""
    opti = asb.Opti()
    mass = opti.variable(init_guess=600, lower_bound=100)
    response = airplane_response_to_gust(
        **{**gust_test_airplane, "mass": mass}, gust_velocity=15
    )
    opti.minimize(mass)
    opti.subject_to(np.max(response["load_factor"]) < 4)
    sol = opti.solve(verbose=False)
    assert np.max(sol(response["load_factor"])) == pytest.approx(4)
    assert sol(mass) > 600


if __name__ == "__main__":
    pytest.main([__file__])
