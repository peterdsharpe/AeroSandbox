import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.conftest import jax_in_double_precision
from aerosandbox.library.aerodynamics.unsteady import (
    added_mass_due_to_pitching,
    airplane_response_to_gust,
    calculate_lift_due_to_pitching_profile,
    calculate_lift_due_to_transverse_gust,
    calculate_reduced_time,
    gaussian_pitch_deg,
    indicial_gust_response,
    indicial_pitch_response,
    kussners_function,
    linear_ramp_pitch_deg,
    pitching_through_transverse_gust,
    sine_squared_gust,
    top_hat_gust,
    wagners_function,
)
from aerosandbox.library.regulations.far_part_23 import gust_load_factors


@pytest.mark.parametrize("angle_of_attack", [0, 20])
@pytest.mark.parametrize("chord", [1, 3.7])
def test_indicial_gust_response(angle_of_attack, chord):
    """
    The gust reaches the inclined plate (1 - cos(alpha)) semichords later. The chord has no effect, because
    reduced time is in semichords already.
    """
    reduced_time = np.linspace(0, 10, 21)
    cos = np.cosd(angle_of_attack)
    cl = indicial_gust_response(
        reduced_time,
        gust_velocity=1.0,
        plate_velocity=10.0,
        alpha_deg=angle_of_attack,
        chord=chord,
    )
    assert cl == pytest.approx(
        2 * np.pi * np.arctan(0.1) * cos * kussners_function(reduced_time - (1 - cos))
    )
    with pytest.raises(TypeError, match="`angle_of_attack` is now `alpha_deg`"):  # The name of version 4
        indicial_gust_response(reduced_time, gust_velocity=1.0, plate_velocity=10.0, angle_of_attack=5)  # ty: ignore[unknown-argument]  # On purpose
    with pytest.warns(DeprecationWarning, match="`angle_of_attack_deg` is now `alpha_deg`"):  # The name of 4.6
        assert indicial_gust_response(
            reduced_time, gust_velocity=1.0, plate_velocity=10.0, angle_of_attack_deg=angle_of_attack, chord=chord  # ty: ignore[unknown-argument]  # On purpose
        ) == pytest.approx(cl)
    with pytest.warns(DeprecationWarning, match="`angle_of_attack_deg` is now `alpha_deg`"):
        assert indicial_pitch_response(reduced_time, angle_of_attack_deg=5) == pytest.approx(  # ty: ignore[missing-argument, unknown-argument]  # On purpose
            indicial_pitch_response(reduced_time, alpha_deg=5)
        )


def test_transverse_gust_lift_is_chord_invariant():
    reduced_time = np.linspace(0, 10, 5)
    def cl(chord):
        return calculate_lift_due_to_transverse_gust(
            reduced_time,
            gust_velocity_profile=top_hat_gust,
            plate_velocity=10.0,
            alpha_deg=20.0,  # constant
            chord=chord,
        )

    cl_chord_1 = cl(1)
    cl_chord_4 = cl(4)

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
        alpha_deg=5.0,
    )

    ### Should be identical to passing an equivalent constant Callable
    cl_callable = pitching_through_transverse_gust(
        reduced_time,
        gust_velocity_profile=top_hat_gust,
        plate_velocity=10.0,
        alpha_deg=lambda s: 5.0,
    )
    assert cl_float == pytest.approx(cl_callable)


def test_pitching_through_transverse_gust_is_a_superposition():
    """
    A slow ramp of the angle of attack in a uniform gust, against closed forms: the lift from the gust (Kussner), that
    from the angle of attack (Wagner), and that from the added mass, pi times the slope of the ramp.
    """
    reduced_time = np.linspace(0, 20, 6)
    slope = 0.1  # [degrees per semichord]
    w = 0.02  # Gust velocity, relative to that of the plate
    cl = pitching_through_transverse_gust(
        reduced_time,
        gust_velocity_profile=lambda s: w,
        plate_velocity=1.0,
        alpha_deg=lambda s: slope * s,
    )

    s = reduced_time
    integral_of_wagner = (
        s
        + 0.165 / 0.0455 * (np.exp(-0.0455 * s) - 1)
        + 0.335 / 0.3 * (np.exp(-0.3 * s) - 1)
    )
    cl_expected = (
        2 * np.pi * w * kussners_function(s)
        + 2 * np.pi * np.radians(slope) * integral_of_wagner
        + np.pi * np.radians(slope)
    )
    assert cl == pytest.approx(cl_expected, rel=2e-3)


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
            alpha_deg=np.ones(5),  # ty: ignore[invalid-argument-type]  # An array, on purpose
        )


def test_pitching_profile_negative_reduced_time_raises():
    with pytest.raises(ValueError):
        calculate_lift_due_to_pitching_profile(
            np.linspace(-5, 5, 11), alpha_deg=5.0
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


@pytest.mark.parametrize(
    "name", ["mass", "velocity", "gust_velocity", "gust_gradient_distance", "density"]
)
def test_airplane_response_to_gust_of_a_batch(name):
    """A batch, also of one and of as many as the 301 steps of time, gives the calls of its cases, with time last."""
    inputs = {**gust_test_airplane, "gust_velocity": 15, "gust_gradient_distance": 20, "density": 1.1}
    for n in (1, 3, 301) if name == "mass" else (1, 3):
        values = np.linspace(0.8, 1.2, n) * inputs[name]
        batch = airplane_response_to_gust(**{**inputs, name: values[:, None]})  # (n, 1), as a batch of two axes
        for key, result in batch.items():
            assert result.shape == (n, 1, 301)
            for i in (0, n - 1):
                assert result[i, 0] == pytest.approx(airplane_response_to_gust(**{**inputs, name: values[i]})[key])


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


def test_airplane_response_to_gust_compiles_one_time_step():
    """JAX traces one of the 300 time steps (see `np._dispatch.scan()`); unrolled, its gradient took 93 s to compile."""
    jax = pytest.importorskip("jax")
    x_0 = [600.0, 12, 1.05, 5.5, 55, 15, 20, 1.1]

    def peak(x):
        return jax.numpy.max(airplane_response_to_gust(*[x[i] for i in range(8)])["load_factor"])

    with jax_in_double_precision():
        program = jax.make_jaxpr(jax.value_and_grad(peak))(jax.numpy.array(x_0))
        assert len(str(program).splitlines()) < 2000  # 12,351 unrolled
        assert float(jax.jit(peak)(jax.numpy.array(x_0))) == pytest.approx(float(peak(np.array(x_0))), rel=1e-12)


def test_airplane_response_to_gust_in_optimization():
    """Find the smallest mass at which the airplane is not thrown about too much."""
    opti = asb.Opti()
    mass = opti.variable(init_guess=600, lower=100)
    response = airplane_response_to_gust(
        **{**gust_test_airplane, "mass": mass}, gust_velocity=15
    )
    opti.minimize(mass)
    opti.subject_to(np.max(response["load_factor"]) < 4)
    sol = opti.solve(verbose=False)
    assert np.max(sol(response["load_factor"])) == pytest.approx(4)
    assert sol(mass) > 600


def test_added_mass_against_theodorsen():
    """
    Theodorsen (NACA TR-496, 1935): for small pitching oscillations about the midchord, the
    noncirculatory lift coefficient is pi * (d alpha / ds). It used to be half of that.
    """
    reduced_time = np.linspace(0, 20, 2001)
    k, amplitude = 0.3, 2.0  # Reduced frequency, and amplitude in degrees
    cl = added_mass_due_to_pitching(
        reduced_time, alpha_deg=lambda s: amplitude * np.sin(k * s)
    )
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
        reduced_time, alpha_deg=lambda s: np.rad2deg(0.01 * np.sin(k * s))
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
    assert indicial_pitch_response(1e3, alpha_deg=5.0) == pytest.approx(
        2 * np.pi * np.deg2rad(5)
    )


def test_integer_reduced_time():
    """Integer arrays of reduced time used to truncate the lift to whole numbers."""
    for function in [
        lambda t: calculate_lift_due_to_pitching_profile(t, alpha_deg=5.0),
        lambda t: calculate_lift_due_to_transverse_gust(
            t, gust_velocity_profile=lambda s: 1.0, plate_velocity=2.0
        ),
    ]:
        assert function(np.arange(0, 20, 5)) == pytest.approx(
            function(np.arange(0.0, 20.0, 5.0))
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
    start, end, velocity_ratio = 102.5, 102.5 + duration, 0.1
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
    assert gaussian_pitch_deg(7.5) == pytest.approx(-25)
    assert gaussian_pitch_deg(10.5) == pytest.approx(-25 / np.e)
    assert [linear_ramp_pitch_deg(s) for s in [0, 5, 7.5, 20]] == pytest.approx(
        [0, -16.5, -25, 0]
    )


def test_lift_after_step_in_pitch():
    """After a step in the angle of attack, the lift coefficient is 2 pi alpha times Wagner's function."""
    reduced_time = np.linspace(0, 100, 11)
    assert calculate_lift_due_to_pitching_profile(
        reduced_time, alpha_deg=5.0
    ) == pytest.approx(
        2 * np.pi * np.radians(5) * wagners_function(reduced_time), rel=1e-6
    )
    angles = np.array([[5.0], [-2.0]])  # A batch of constant angles: the time history last
    assert calculate_lift_due_to_pitching_profile(reduced_time, alpha_deg=angles) == pytest.approx(
        2 * np.pi * np.radians(angles[..., None]) * wagners_function(reduced_time), rel=1e-6
    )
