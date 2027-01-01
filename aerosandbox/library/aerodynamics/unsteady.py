import aerosandbox.numpy as np
from aerosandbox._renamed import module_getattr, renamed_arguments
from aerosandbox.numpy._dispatch import scan
from aerosandbox.numpy.typing import Scalar, Vectorizable
from typing import Callable


#         Welcome to the unsteady aerodynamics library!
# In here you will find analytical, time-domain models for the
# unsteady lift response of thin airfoils. Here is a quick overview
# of what's been implemented so far:

# 1) Unsteady pitching (Wagner's problem)
# 2) Transverse wing-gust encounters (Kussner's problem)
# 3) Added mass
# 4) Pitching maneuver through a gust (Combination of all 3 models above)
# 5) Load factor of an airplane that heaves in a one-minus-cosine gust (Combination of 1 and 2)

# The models usually take Callable objects as arguments which given the reduced time, return the quantity of
# interest (Velocity profile, angle of attack etc.). For an explanation of reduced time see function calculate_reduced_time.


# In main() you will find some example gusts as well as example pitchig profiles.
# You can easily build your own and pass them to the appropriate functions
# to instantly get the lift response! Although not yet implemented, it is possible to
# calculate an optimal unsteady maneuver through any known disturbance.

# If you run this file as is, the lift history of a flat plate pitching through a
# top hat gust will be computed.


def calculate_reduced_time(
    time: Vectorizable, velocity: Vectorizable, chord: float
) -> Vectorizable:
    """
    Calculate reduced time from time in seconds and velocity history in m/s.

    For constant velocity it reduces to `s = 2*U*t/c`. The reduced time is the number of
    semichords travelled by the airfoil/aircraft, i.e. 2 / chord * integral from t0 to t of
    velocity dt.

    Parameters
    ----------
    time : Vectorizable
        Time in seconds
    velocity : Vectorizable
        Either a constant velocity or array of velocities at corresponding reduced times
    chord : float
        The chord of the airfoil

    Returns
    -------
    Vectorizable
        The reduced time as an ndarray or float similar to the input. The first element is 0.
    """
    if np.shape(velocity) == ():
        return 2 * velocity * time / chord
    else:
        if np.shape(velocity)[-1:] != np.shape(time)[-1:]:
            raise ValueError("The velocity history and time must have the same length")
        return 2 / np.asarray(chord)[..., None] * np.cumulative_trapezoid(velocity, time, initial=0)  # A batch first


def wagners_function(reduced_time: Vectorizable):
    """
    Compute a commonly used approximation to Wagner's function.

    (Jones, R.T. The Unsteady Lift of a Finite Wing; Technical Report NACA TN-682; NACA:
    Washington, DC, USA, 1939)

    Parameters
    ----------
    reduced_time : Vectorizable
        Equal to the number of semichords travelled. See function calculate_reduced_time.
    """
    ### Clamp the exponent argument to >= 0. For reduced_time < 0 the result is
    ### masked to 0 below, but exp() of a large-magnitude negative reduced_time
    ### overflows to inf, and inf * 0 evaluates to NaN.
    s = np.maximum(reduced_time, 0)
    wagner = (1 - 0.165 * np.exp(-0.0455 * s) - 0.335 * np.exp(-0.3 * s)) * np.where(
        reduced_time >= 0, 1, 0
    )
    return wagner


def kussners_function(reduced_time: Vectorizable):
    """
    Compute a commonly used approximation to Kussner's function (Sears and Sparks 1941).

    Parameters
    ----------
    reduced_time : Vectorizable
        This is equal to the number of semichords travelled. See function
        calculate_reduced_time.
    """
    ### Clamp the exponent argument to >= 0 (see wagners_function): exp() of a
    ### large-magnitude negative reduced_time overflows to inf, and inf * 0 -> NaN.
    s = np.maximum(reduced_time, 0)
    kussner = (1 - 0.5 * np.exp(-0.13 * s) - 0.5 * np.exp(-s)) * np.where(
        reduced_time >= 0, 1, 0
    )
    return kussner


@renamed_arguments
def indicial_pitch_response(
    reduced_time: Vectorizable,
    *,
    angle_of_attack_deg: float,
):
    """
    Compute the evolution of the lift coefficient in Wagner's problem.

    Wagner's problem can be interpreted as follows:

    1) An impulsively started flat plate at constant angle of attack

    2) An impulsive change in the angle of attack of a flat plate at constant velocity

    The model predicts infinite added mass at the first instant due to the infinite
    acceleration. The delta function term (and therefore added mass) has been omitted in this
    case. Reduced_time = 0 corresponds to the instance the airfoil pitches/accelerates.

    Parameters
    ----------
    reduced_time : Vectorizable
        Reduced time, equal to the number of semichords travelled. See function reduced_time.
    angle_of_attack_deg : float
        The angle of attack, in degrees.
    """
    return 2 * np.pi * np.deg2rad(angle_of_attack_deg) * wagners_function(reduced_time)


@renamed_arguments
def indicial_gust_response(
    reduced_time: Vectorizable,
    gust_velocity: float,
    plate_velocity: float,
    *,
    angle_of_attack_deg: float = 0,
    chord: float = 1,
):
    """
    Compute the evolution of the lift coefficient of a flat plate entering a sharp step gust.

    The gust is infinitely long and sharp-edged (a Heaviside function), and the plate enters it
    at a constant angle of attack. Reduced_time = 0 corresponds to the instance the gust is
    entered.

    (Leishman, Principles of Helicopter Aerodynamics, S8.10,S8.11)

    Parameters
    ----------
    reduced_time : Vectorizable
        Reduced time, equal to the number of semichords travelled. See function reduced_time.
    gust_velocity : float
        Velocity in m/s of the top hat gust.
    plate_velocity : float
        Velocity of the thin airfoil entering the gust.
    angle_of_attack_deg : float
        The angle of attack, in degrees.
    chord : float
        The chord of the plate in meters. Note that the gust response, expressed in reduced
        time, is independent of the chord.
    """
    angle_of_attack_radians = np.deg2rad(angle_of_attack_deg)
    offset = 1 - np.cos(angle_of_attack_radians)  # Gust entry delay, in semichords
    return (
        2
        * np.pi
        * np.arctan(gust_velocity / plate_velocity)
        * np.cos(angle_of_attack_radians)
        * kussners_function(reduced_time - offset)
    )


def _check_history(reduced_time: Vectorizable, function: str) -> None:
    """Raise an error for a `reduced_time` that is not one time history, a vector."""
    if np.ndim(reduced_time) != 1:
        raise ValueError(
            f"`{function}()` takes one time history: `reduced_time` must be a vector, not of shape {np.shape(reduced_time)}. "
            "For several, call it for each."
        )


def _duhamel_integral(integrand: Callable[[float, float], float], s: float) -> float:
    """
    Integrate `integrand(sigma, s)` over sigma, from 0 to s.

    Breaks up the integral every 2 semichords. Otherwise, `quad` can step over a short gust or
    maneuver without noticing it. With these breaks, its first pass has points at most 0.15
    semichords apart.
    """
    breaks = np.arange(2, s, 2)
    return np.quad(
        integrand,
        0,
        s,
        args=(s,),
        points=breaks if len(breaks) > 0 else None,
        limit=50 + len(breaks),
    )[0]


@renamed_arguments
def calculate_lift_due_to_transverse_gust(
    reduced_time: np.ndarray,
    gust_velocity_profile: Callable[[float], float],
    plate_velocity: float,
    *,
    angle_of_attack_deg: float | Callable[[float], float] = 0,
    chord: float = 1,
):
    """
    Calculate the lift (as a function of reduced time) caused by an arbitrary transverse gust.

    Computed by evaluating the Duhamel superposition integral of Kussner's problem at a
    constant angle of attack.

    Parameters
    ----------
    reduced_time : np.ndarray
        Reduced time, equal to the number of semichords travelled. See function reduced_time.
    gust_velocity_profile : Callable[[float], float]
        The transverse velocity profile that the flat plate experiences. Must be a function
        that takes reduced time and returns a velocity.
    plate_velocity : float
        The velocity by which the flat plate enters the gust.
    angle_of_attack_deg : float | Callable[[float], float]
        The angle of attack, in degrees. Can either be a float for constant angle of attack or
        a Callable that takes reduced time and returns angle of attack.
    chord : float
        The chord of the plate in meters. Note that the gust response, expressed in reduced
        time, is independent of the chord.

    Returns
    -------
    lift_coefficient : np.ndarray
        The lift coefficient history of the flat plate, along the last axis: a batch of `plate_velocity` comes
        first.
    """
    _check_history(reduced_time, "calculate_lift_due_to_transverse_gust")
    if isinstance(angle_of_attack_deg, np.ndarray):
        raise TypeError(
            "Please provide either a Callable or a float for the angle of attack"
        )

    if isinstance(angle_of_attack_deg, (int, float)) or not callable(angle_of_attack_deg):

        def AoA_function(reduced_time):
            return np.deg2rad(angle_of_attack_deg)

    else:
        angle_function_deg: Callable[[float], float] = angle_of_attack_deg

        def AoA_function(reduced_time):
            return np.deg2rad(angle_function_deg(reduced_time))

    def dK_ds(reduced_time):
        return 0.065 * np.exp(-0.13 * reduced_time) + 0.5 * np.exp(-reduced_time)

    def integrand(sigma, s):
        offset = 1 - np.cos(AoA_function(s - sigma))  # Gust entry delay, in semichords
        return (
            dK_ds(sigma)
            * gust_velocity_profile(s - sigma - offset)
            * np.cos(AoA_function(s - sigma))
        )

    lift_coefficient = []
    for s in reduced_time:
        integrated_value = _duhamel_integral(integrand, s)
        lift_coefficient.append(2 * np.pi * integrated_value / plate_velocity)

    return np.stack(lift_coefficient, axis=-1)


@renamed_arguments
def calculate_lift_due_to_pitching_profile(
    reduced_time: np.ndarray,
    *,
    angle_of_attack_deg: Callable[[float], float] | Vectorizable,
):
    """
    Calculate the Duhamel superposition integral of Wagner's problem.

    Given some arbitrary pitching profile, the lift coefficient as a function of reduced time
    of a flat plate can be computed using this function.

    Parameters
    ----------
    reduced_time : np.ndarray
        Reduced time, equal to the number of semichords travelled. See function reduced_time.
    angle_of_attack_deg : Callable[[float], float] | Vectorizable
        The angle of attack as a function of reduced time of the flat plate [deg], or a constant one: a number, or an
        array of them for a batch.

        Note: this is the angle of attack at the three-quarter chord. If the plate pitches about
        its midchord by an angle theta(s), the rotation adds to it there: use theta + theta' / 2,
        where theta' is the derivative with respect to reduced time.

    Returns
    -------
    lift_coefficient : np.ndarray
        The lift coefficient history of the flat plate, along the last axis: a batch of constant angles comes first.
    """

    _check_history(reduced_time, "calculate_lift_due_to_pitching_profile")
    if not callable(angle_of_attack_deg) and np.ndim(angle_of_attack_deg) != 0:  # A batch of constant angles
        shape = np.shape(angle_of_attack_deg)
        each = [
            calculate_lift_due_to_pitching_profile(reduced_time, angle_of_attack_deg=angle)
            for angle in np.reshape(angle_of_attack_deg, -1)
        ]
        if not each:  # An empty batch
            return 0 * np.reshape(angle_of_attack_deg, shape + (1,)) * reduced_time
        return np.reshape(np.stack(each), shape + (len(reduced_time),))
    if not (reduced_time >= 0).all():
        raise ValueError("Please use positive time. Negative time not supported")

    if isinstance(angle_of_attack_deg, (int, float)) or not callable(angle_of_attack_deg):

        def AoA_function(reduced_time):
            return np.deg2rad(angle_of_attack_deg)

    else:
        angle_function_deg: Callable[[float], float] = angle_of_attack_deg

        def AoA_function(reduced_time):
            return np.deg2rad(angle_function_deg(reduced_time))

    def dW_ds(reduced_time):  # The derivative of `wagners_function()`
        return 0.335 * 0.3 * np.exp(-0.3 * reduced_time) + 0.165 * 0.0455 * np.exp(
            -0.0455 * reduced_time
        )

    def integrand(sigma, s):
        return dW_ds(sigma) * AoA_function(s - sigma)

    lift_coefficient = []

    for s in reduced_time:
        integrated_value = _duhamel_integral(integrand, s)
        # print(integrated_value)
        lift_coefficient.append(
            2 * np.pi * (AoA_function(s) * wagners_function(0) + integrated_value)
        )

    return np.array(lift_coefficient)


@renamed_arguments
def added_mass_due_to_pitching(
    reduced_time: np.ndarray,
    *,
    angle_of_attack_deg: Callable[[float], float],
):
    """
    Calculate the lift coefficient due to the added mass of a flat plate.

    The plate is pitching about its midchord while moving at constant velocity. For small angles,
    this is pi * (d alpha / ds), the noncirculatory lift of Theodorsen, "General Theory of
    Aerodynamic Instability and the Mechanism of Flutter", NACA TR-496, 1935.

    Parameters
    ----------
    reduced_time : np.ndarray
        Reduced time, equal to the number of semichords travelled. See function reduced_time.
    angle_of_attack_deg : Callable[[float], float]
        The angle of attack as a function of reduced time of the flat plate [deg].

    Returns
    -------
    lift_coefficient : np.ndarray
        The lift coefficient history of the flat plate.
    """

    _check_history(reduced_time, "added_mass_due_to_pitching")
    AoA = np.deg2rad(np.stack([np.asarray(angle_of_attack_deg(s)) for s in reduced_time]))
    da_ds = np.gradient(AoA, reduced_time)

    # TODO: generalize to all unsteady motion

    return np.pi * np.cos(AoA) ** 2 * da_ds


@renamed_arguments
def pitching_through_transverse_gust(
    reduced_time: np.ndarray,
    gust_velocity_profile: Callable[[float], float],
    plate_velocity: float,
    *,
    angle_of_attack_deg: Callable[[float], float] | float,
    chord: float = 1,
):
    """
    Calculate the lift history of a flat plate pitching through an arbitrary transverse gust.

    The plate pitches about its midchord. This function combines Kussner's gust response with
    Wagner's pitch response, as well as added mass.

    The following physics are accounted for:

    1) Vorticity shed from the trailing edge due to gust profile

    2) Vorticity shed from the trailing edge due to pitching profile

    3) Added mass (non-circulatory force) due to pitching about midchord

    The following physics are NOT taken accounted for:

    1) Any type of flow separation

    2) Leading edge vorticity shedding

    3) Deflected wake due to gust (flat wake assumption)

    Parameters
    ----------
    reduced_time : np.ndarray
        Reduced time, equal to the number of semichords travelled. See function reduced_time.
    gust_velocity_profile : Callable[[float], float]
        The transverse velocity profile that the flat plate experiences. Must be a function
        that takes reduced time and returns a velocity.
    plate_velocity : float
        The velocity by which the flat plate enters the gust.
    angle_of_attack_deg : Callable[[float], float] | float
        The angle of attack, in degrees. Can either be a float for constant angle of attack or
        a Callable that takes reduced time and returns angle of attack.
    chord : float
        The chord of the plate in meters.

    Returns
    -------
    lift_coefficient : np.ndarray
        The lift coefficient history of the flat plate.
    """
    if isinstance(angle_of_attack_deg, (float, int)):
        constant_angle_of_attack = angle_of_attack_deg

        def angle_of_attack_deg(reduced_time):
            return constant_angle_of_attack

    gust_lift = calculate_lift_due_to_transverse_gust(
        reduced_time,
        gust_velocity_profile,
        plate_velocity,
        angle_of_attack_deg=angle_of_attack_deg,
        chord=chord,
    )
    pitch_lift = calculate_lift_due_to_pitching_profile(
        reduced_time, angle_of_attack_deg=angle_of_attack_deg
    )
    added_mass_lift = added_mass_due_to_pitching(
        reduced_time, angle_of_attack_deg=angle_of_attack_deg
    )

    return gust_lift + pitch_lift + added_mass_lift


def airplane_response_to_gust(
    mass: Scalar,
    wing_area: Scalar,
    mean_geometric_chord: Scalar,
    CLa: Scalar,
    velocity: Scalar,
    gust_velocity: Scalar,
    gust_gradient_distance: Scalar | None = None,
    density: Scalar = 1.225,
) -> dict[str, np.ndarray]:
    """
    Compute the load factor of an airplane over time, as it flies through a vertical gust.

    The gust has the one-minus-cosine shape of 14 CFR 25.341(a)(2): over a distance of twice the
    gust gradient distance H, its velocity rises to `gust_velocity` and falls back to zero.

    The airplane is rigid and in level flight at constant airspeed. It heaves, but does not
    pitch. The lift follows the gust with Kussner's function, and the heaving with Wagner's
    function. This is the equation of motion from which Pratt derived the gust alleviation
    factor in `aerosandbox.library.regulations.far_part_23.gust_load_factors()`, where H is 12.5
    chords; here, H can have any value. For that H, the peak loads agree within 3% for airplane
    mass ratios of 3 to 100. Reference: Pratt, K. G., and Walker, W. G., NACA TR 1206, 1954,
    Equation 2. https://ntrs.nasa.gov/citations/19930090988

    Wing bending and pitching are not modeled. They can raise or lower the loads, so this does
    not replace the dynamic analysis that 14 CFR 25.341 requires for transports.

    Each input is a number, or a variable of an optimization, or an array of them for a batch of gusts or airplanes,
    which broadcast together: each case has its own grid of time, and the results have the batch first, (..., 301).

    Parameters
    ----------
    mass : Scalar
        Mass of the airplane [kg].
    wing_area : Scalar
        Wing reference area [m^2].
    mean_geometric_chord : Scalar
        Mean geometric chord of the wing (area over span) [m].
    CLa : Scalar
        Slope of the airplane's lift curve in steady flow [1/rad].
    velocity : Scalar
        True airspeed of the airplane [m/s].
    gust_velocity : Scalar
        Peak velocity of the gust [m/s], as a true airspeed. Positive upwards.
    gust_gradient_distance : Scalar | None
        The distance H over which the gust rises to its peak [m]. Defaults to 12.5 chords. For
        transports, 14 CFR 25.341(a)(3) asks for the worst H between 9 and 107 meters.
    density : Scalar
        Air density [kg/m^3].

    Returns
    -------
    dict[str, np.ndarray]
        A dictionary with these arrays, from where the airplane enters the gust to 5 chords
        after it leaves the gust:

        - "time": time [s].
        - "gust_velocity": velocity of the gust that the wing has reached [m/s].
        - "load_factor": load factor of the airplane [-], which is 1 before the gust.

    Examples
    --------
    Find the worst gust gradient distance:

    >>> for H in [9, 13, 30, 107]:
    ...     response = airplane_response_to_gust(
    ...         mass=600,
    ...         wing_area=12,
    ...         mean_geometric_chord=1.05,
    ...         CLa=5.5,
    ...         velocity=55,
    ...         gust_velocity=15.24,
    ...         gust_gradient_distance=H,
    ...     )
    ...     print(f"H = {H} m: {np.max(response['load_factor']):.2f} g")
    H = 9 m: 4.92 g
    H = 13 m: 4.78 g
    H = 30 m: 3.91 g
    H = 107 m: 2.19 g
    """
    mean_geometric_chord, velocity = np.adopt(mean_geometric_chord), np.adopt(velocity)
    if gust_gradient_distance is None:
        gust_gradient_distance = 12.5 * mean_geometric_chord

    inputs = dict(
        mass=mass,
        wing_area=wing_area,
        mean_geometric_chord=mean_geometric_chord,
        CLa=CLa,
        velocity=velocity,
        gust_velocity=gust_velocity,
        gust_gradient_distance=gust_gradient_distance,
        density=density,
    )
    shape = np.broadcast_shapes(*map(np.shape, inputs.values()))
    if shape:  # A batch: each case on its own grid of time, with the results in the shape of the batch
        from aerosandbox.common import _stack, _unflatten

        n = int(np.prod(shape))
        flat = {k: np.reshape(np.broadcast_to(v, shape), n) for k, v in inputs.items()}
        each = [airplane_response_to_gust(**{k: v[i] for k, v in flat.items()}) for i in range(n)]
        return _unflatten(_stack(each), n, shape)

    mass_ratio = 2 * mass / (density * mean_geometric_chord * CLa * wing_area)
    H = (
        2 * gust_gradient_distance / mean_geometric_chord
    )  # In semichords, as reduced time

    n_timesteps = 300
    reduced_time = np.linspace(0, 1, n_timesteps + 1) * (2 * H + 10)
    gust = np.where(reduced_time < 2 * H, (1 - np.cos(np.pi * reduced_time / H)) / 2, 0)

    ### Set up the equation of motion, x' = A @ x + B * gust, over reduced time. The state x is
    # the heave velocity, the two lags in Wagner's function, and the two in Kussner's function.
    # Velocities are normalized by that of the gust, and lift by its steady value in the gust.
    lift = np.array([-0.5, -0.165, -0.335, 0.5, 0.5])
    A = np.array(
        [
            [lift[i] / (2 * mass_ratio) for i in range(5)],
            [0.0455, -0.0455, 0, 0, 0],
            [0.3, 0, -0.3, 0, 0],
            [0, 0, 0, -0.13, 0],
            [0, 0, 0, 0, -1],
        ]
    )
    B = np.array([0, 0, 0, 0.13, 1])

    ### Integrate with the trapezoidal rule
    step = (2 * H + 10) / n_timesteps
    inverse = np.linalg.inv(np.eye(5) - step / 2 * A)
    A_step = inverse @ (np.eye(5) + step / 2 * A)
    B_step = inverse @ B * step / 2

    def advance(x, gusts):  # A `scan()`, which JAX compiles as one step
        x = A_step @ x + B_step * (gusts[0] + gusts[1])
        return x, np.dot(lift, x)

    # Of the library of the airplane's numbers, which `scan()` looks at
    relative_lift = [0, *scan(advance, np.zeros_like(B_step), (gust[:-1], gust[1:]))[1]]

    delta_n_steady = (
        density * velocity * gust_velocity * CLa * wing_area / (2 * mass * 9.80665)
    )
    return {
        "time": reduced_time * mean_geometric_chord / (2 * velocity),
        "gust_velocity": gust_velocity * gust,
        "load_factor": 1 + delta_n_steady * np.array(relative_lift),
    }


def top_hat_gust(reduced_time: Vectorizable) -> Vectorizable:
    """
    Compute the velocity of a canonical example gust, as a function of reduced time.

    Parameters
    ----------
    reduced_time : float

    Returns
    -------
    gust_velocity : float
    """
    if isinstance(reduced_time, (int, float)):  # One number, at once
        return 1.0 if 5 <= reduced_time <= 10 else 0.0
    return np.where((reduced_time >= 5) & (reduced_time <= 10), 1.0, 0.0)


def sine_squared_gust(reduced_time: Vectorizable) -> Vectorizable:
    """
    Compute the velocity of a canonical gust used by the FAA, as a function of reduced time.

    This gust is used by the FAA to show 'compliance with the requirements of Title 14, Code
    of Federal Regulations (14 CFR) 25.341, Gust and turbulence loads. Section 25.341
    specifies the discrete gust and continuous turbulence dynamic load conditions that apply
    to the airplane and engines.'

    Parameters
    ----------
    reduced_time : float

    Returns
    -------
    gust_velocity : float
    """
    gust_strength = 1
    start = 5
    finish = 10
    gust_width_to_chord_ratio = 5
    gust_velocity = gust_strength * np.sin((np.pi * reduced_time) / gust_width_to_chord_ratio) ** 2
    if isinstance(reduced_time, (int, float)):  # One number, at once
        return gust_velocity if start <= reduced_time <= finish else 0.0
    return np.where((reduced_time >= start) & (reduced_time <= finish), gust_velocity, 0.0)


def gaussian_pitch_deg(reduced_time: Vectorizable) -> Vectorizable:
    """
    Compute the angle of attack of a pitch maneuver resembling a Gaussian curve.

    Parameters
    ----------
    reduced_time : float

    Returns
    -------
    angle_of_attack_deg : float
        In degrees.
    """
    return -25 * np.exp(-(((reduced_time - 7.5) / 3) ** 2))


def linear_ramp_pitch_deg(reduced_time: Vectorizable) -> Vectorizable:
    """
    Compute the angle of attack of a pitch maneuver resembling a linear ramp.

    Parameters
    ----------
    reduced_time : float

    Returns
    -------
    angle_of_attack_deg : float
        In degrees.
    """
    if isinstance(reduced_time, (int, float)):  # One number, at once
        return -3.3 * reduced_time if reduced_time < 7.5 else 2 * reduced_time - 40
    return np.where(reduced_time < 7.5, -3.3 * reduced_time, 2 * reduced_time - 40)


__getattr__ = module_getattr(globals())  # Names the new names of renamed functions

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    time = np.linspace(0, 10, 100)  # Time in seconds
    wing_velocity = 2  # Wing horizontal velocity in m/s
    chord = 2
    reduced_time = calculate_reduced_time(
        time, wing_velocity, chord
    )  # Number of semi chords travelled

    # Visualize the gust profiles as well as the pitch maneuvers
    fig, ax1 = plt.subplots(dpi=300)
    ln1 = ax1.plot(
        reduced_time,
        np.array([top_hat_gust(s) for s in reduced_time]),
        label="Top-Hat Gust",
        lw=3,
    )
    ln2 = ax1.plot(
        reduced_time,
        np.array([sine_squared_gust(s) for s in reduced_time]),
        label="Sine-Squared Gust",
        lw=3,
    )
    ax1.set_xlabel("Reduced time")
    ax1.set_ylabel("Velocity (m/s)")
    ax2 = ax1.twinx()
    ln3 = ax2.plot(
        reduced_time,
        np.array([gaussian_pitch_deg(s) for s in reduced_time]),
        label="Guassian Pitch",
        c="red",
        ls="--",
        lw=3,
    )
    ax2.set_ylabel("Angle of Attack, degrees")
    lns = ln1 + ln2 + ln3
    labs = [str(line.get_label()) for line in lns]
    ax2.legend(lns, labs, loc="lower right")
    plt.title("Gust and pitch example profiles")

    total_lift = pitching_through_transverse_gust(
        reduced_time,
        top_hat_gust,
        wing_velocity,
        angle_of_attack_deg=gaussian_pitch_deg,
    )
    gust_lift = calculate_lift_due_to_transverse_gust(
        reduced_time,
        top_hat_gust,
        wing_velocity,
        angle_of_attack_deg=gaussian_pitch_deg,
    )
    pitch_lift = calculate_lift_due_to_pitching_profile(
        reduced_time, angle_of_attack_deg=gaussian_pitch_deg
    )
    added_mass_lift = added_mass_due_to_pitching(
        reduced_time, angle_of_attack_deg=gaussian_pitch_deg
    )

    # Visualize the different sources of lift
    plt.figure(dpi=300)
    plt.plot(reduced_time, total_lift, label="Total Lift", lw=2)
    plt.plot(reduced_time, gust_lift, label="Gust Lift", lw=2)
    plt.plot(reduced_time, pitch_lift, label="Pitching Lift", lw=2)
    plt.plot(reduced_time, added_mass_lift, label="Added Mass Lift", lw=2)
    plt.legend()
    plt.xlabel("Reduced time")
    plt.ylabel(r"$C_\ell$")
    plt.title("Guassian Pitch Maneuver Through Top-Hat Gust")
    plt.show()
