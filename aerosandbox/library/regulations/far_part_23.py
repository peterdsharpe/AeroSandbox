import numpy as onp

import aerosandbox.numpy as np
from aerosandbox.tools._drawing_style import _drawing_style
from aerosandbox.numpy._dispatch import hold
from aerosandbox.atmosphere import Atmosphere
from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.tools import units as u
from itertools import pairwise
from typing import Any, Literal

# The categories of airplanes of FAR Part 23
_Category = Literal["normal", "utility", "acrobatic", "commuter"]


### See also:
# https://www.risingup.com/fars/info/23-index.shtml
# https://www.govinfo.gov/content/pkg/CFR-2017-title14-vol1/xml/CFR-2017-title14-vol1-part23.xml
#
# These are the prescriptive rules of the 2017 edition of 14 CFR Part 23, the last one before
# Amendment 23-64 replaced the numbers with general objectives.

_g = 9.80665  # m/s^2, the standard gravity that load factors are multiples of
_rho_0 = Atmosphere(
    altitude=0, method="isa"
).density()  # kg/m^3, for equivalent airspeeds


def _select(decision, if_true, if_false):
    """Choose by a decision of `hold()`, elementwise."""
    if not np.is_symbolic(decision) and onp.ndim(decision) == 0:
        return if_true if decision else if_false
    return np.where(decision, if_true, if_false)


def _min_held(a, b, what: str):
    """
    The smaller of `a` and `b` at the initial guess, held (see `hold()`). Either one is at least
    their minimum, so a structure that carries it carries the minimum, and exactly while it stays
    the smaller one. `what` names the two, for the warning if the other one is smaller at the solution.
    """
    message = f"which is lower of FAR 23's {what}"
    return _select(hold(lambda a, b: a <= b, a, b, message=message), a, b)


def limit_load_factors(
    design_mass_TOGW: Vectorizable,
    category: _Category = "normal",
) -> tuple[Vectorizable, Vectorizable]:
    """
    Compute the required limit load factors for FAR Part 23 certification.

    From FAR Part 23: "Airworthiness Standards: Normal, Utility, Acrobatic, and Commuter
    Category Airplanes", Section 23.337: "Limit maneuvering load factors".

    Parameters
    ----------
    design_mass_TOGW : Vectorizable
        The design takeoff gross weight of the aircraft [kg].
    category : Literal["normal", "utility", "acrobatic", "commuter"]
        The category of the aircraft. Valid values are:

        - "normal"
        - "utility"
        - "acrobatic"
        - "commuter"

    Returns
    -------
    tuple[Vectorizable, Vectorizable]
        A tuple with (positive load factor, negative load factor). These are the maximum
        positive and negative limit load factors that the aircraft should withstand for
        Part 23 certification.

        In the normal and commuter categories, the positive one is the smaller of a formula and
        3.8. In an optimization, the one that is smaller at the initial guess is kept, so that
        the result is smooth: it is at least the regulation's, and equal while that one stays
        the smaller. The solve warns if the other one is smaller at the solution.
    """
    ### Compute positive load factor
    if category == "normal" or category == "commuter":
        positive_load_factor = _min_held(
            2.1 + (24000 / (design_mass_TOGW / u.lbm + 10000)),
            3.8,
            "positive limit load factors: that of the weight or 3.8",
        )
    elif category == "utility":
        positive_load_factor = 4.4 * np.ones_like(design_mass_TOGW)  # Of the shape of a batch, as in the others

    elif category == "acrobatic":
        positive_load_factor = 6.0 * np.ones_like(design_mass_TOGW)

    else:
        raise ValueError(
            f"{category=!r} is not a valid option. "
            f"Valid options are: 'normal', 'utility', 'acrobatic', 'commuter'."
        )

    ### Compute negative load factor
    if category == "normal" or category == "commuter" or category == "utility":
        negative_load_factor = -0.4 * positive_load_factor
    elif category == "acrobatic":
        negative_load_factor = -0.5 * positive_load_factor
    else:
        raise ValueError(
            f"{category=!r} is not a valid option. "
            f"Valid options are: 'normal', 'utility', 'acrobatic', 'commuter'."
        )

    return positive_load_factor, negative_load_factor


def design_gust_velocity(
    altitude: Vectorizable = 0,
    design_speed: Literal["V_B", "V_C", "V_D"] = "V_C",
) -> Vectorizable:
    """
    Compute how strong a vertical gust the airplane must withstand, per FAR Part 23.

    From 14 CFR 23.333(c)(1), "Flight envelope" (2017). The gust is constant up to 20,000 feet,
    and weakens linearly from there to 50,000 feet. Above that, where the rule gives no values,
    the value at 50,000 feet is kept. The corners at these altitudes are rounded, for use in
    optimization; this changes the gust by less than 0.1%.

    Parameters
    ----------
    altitude : Vectorizable
        Altitude [m].
    design_speed : Literal["V_B", "V_C", "V_D"]
        The design airspeed at which the airplane meets the gust:

        - "V_B": rough-air speed, 66 ft/s at low altitude. Only for the commuter category.
        - "V_C": design cruise speed, 50 ft/s at low altitude.
        - "V_D": design dive speed, 25 ft/s at low altitude.

    Returns
    -------
    Vectorizable
        The derived gust velocity U_de, as an equivalent airspeed [m/s]. Gusts of this strength
        must be considered both upwards and downwards.
    """
    gust_velocities_fps = {  # (up to 20,000 ft, at 50,000 ft)
        "V_B": (66, 38),
        "V_C": (50, 25),
        "V_D": (25, 12.5),
    }
    if design_speed not in gust_velocities_fps:
        raise ValueError(
            f"{design_speed=!r} is not a valid option. "
            f"Valid options are: 'V_B', 'V_C', 'V_D'."
        )

    U_low, U_high = gust_velocities_fps[design_speed]

    ### Round the corners at 20,000 and 50,000 ft over about 10 m, since the worst altitude is
    # often at a corner, where an optimizer would get stuck.
    altitude_limited = np.softmax(
        np.softmin(altitude, 50000 * u.foot, softness=10),
        20000 * u.foot,
        softness=10,
    )
    fraction = (altitude_limited / u.foot - 20000) / (50000 - 20000)
    return u.foot * (U_low + (U_high - U_low) * fraction)


def gust_load_factors(
    mass: Vectorizable,
    wing_area: Vectorizable,
    mean_geometric_chord: Vectorizable,
    CLa: Vectorizable,
    airspeed_EAS: Vectorizable,
    gust_velocity_EAS: Vectorizable,
    altitude: Vectorizable = 0,
) -> tuple[Vectorizable, Vectorizable]:
    """
    Compute the load factors that a vertical gust gives an airplane in level flight.

    Uses Pratt's formula, which 14 CFR 23.341(c), "Gust loads factors" (2017) prescribes. It
    gives the peak load factor of a rigid airplane that heaves but does not pitch, in a gust
    with a one-minus-cosine shape that is 25 chords long. For other lengths, see
    `aerosandbox.library.aerodynamics.unsteady.airplane_response_to_gust()`.

    In SI units, with the airspeed V and gust velocity U as equivalent airspeeds:

        n = 1 +/- K * rho_0 * U * V * CLa / (2 * W / S)
        K = 0.88 * mu / (5.3 + mu)  (the gust alleviation factor)
        mu = 2 * (W / S) / (rho * mean_geometric_chord * CLa * g)  (the airplane mass ratio)

    A light airplane is thrown about more than a heavy one, so also check the lowest flying mass.

    Reference: Pratt, K. G., and Walker, W. G., "A Revised Gust-Load Formula and a Re-Evaluation
    of V-G Data Taken on Civil Transport Airplanes from 1933 to 1950", NACA TR 1206, 1954,
    Equations 9 and 11. https://ntrs.nasa.gov/citations/19930090988

    Parameters
    ----------
    mass : Vectorizable
        Mass of the airplane when it meets the gust [kg].
    wing_area : Vectorizable
        Wing reference area [m^2].
    mean_geometric_chord : Vectorizable
        Mean geometric chord of the wing (area over span) [m]. See
        `asb.Wing.mean_geometric_chord()`.
    CLa : Vectorizable
        Slope of the airplane's lift curve [1/rad], such as the "CLa" from
        `asb.AeroBuildup(...).run_with_stability_derivatives()`.
    airspeed_EAS : Vectorizable
        Equivalent airspeed of the airplane [m/s].
    gust_velocity_EAS : Vectorizable
        Peak velocity of the gust, as an equivalent airspeed [m/s]. See
        `design_gust_velocity()` for the values that Part 23 prescribes.
    altitude : Vectorizable
        Altitude [m].

    Returns
    -------
    tuple[Vectorizable, Vectorizable]
        A tuple with (load factor in an upward gust, load factor in a downward gust). Stall is
        not considered; `flight_envelope()` does that.

    Examples
    --------
    >>> n_up, n_down = gust_load_factors(
    ...     mass=600,
    ...     wing_area=12,
    ...     mean_geometric_chord=1.05,
    ...     CLa=5.5,
    ...     airspeed_EAS=55,
    ...     gust_velocity_EAS=design_gust_velocity(altitude=0, design_speed="V_C"),
    ... )
    >>> print(f"{n_up:.2f}, {n_down:.2f}")
    4.69, -2.69
    """
    wing_loading = mass * _g / wing_area
    mass_ratio = (
        2
        * wing_loading
        / (Atmosphere(altitude=altitude).density() * mean_geometric_chord * CLa * _g)
    )
    alleviation_factor = 0.88 * mass_ratio / (5.3 + mass_ratio)
    delta_n = (
        alleviation_factor
        * _rho_0
        * gust_velocity_EAS
        * airspeed_EAS
        * CLa
        / (2 * wing_loading)
    )
    return 1 + delta_n, 1 - delta_n


def _stall_limited_peaks(
    corners: list[tuple[Vectorizable, Vectorizable]],
    V_stall: Vectorizable,
) -> list[tuple[Vectorizable, Vectorizable]]:
    """
    Find the peaks of a load factor that varies linearly between airspeeds, limited by stall.

    Parameters
    ----------
    corners : list[tuple[Vectorizable, Vectorizable]]
        Pairs of (load factor, airspeed), in the order of airspeed.
    V_stall : Vectorizable
        Stall speed at a load factor of 1.

    Returns
    -------
    list[tuple[Vectorizable, Vectorizable]]
        Pairs of (load factor, airspeed), of which one is the highest load factor.
    """

    def limit(n, V):
        return np.softmin(n, (V / V_stall) ** 2, softness=0.01)

    peaks = []
    for (n_1, V_1), (n_2, V_2) in pairwise(corners):
        ### If the load factor falls along the line, its peak is where stall stops limiting it.
        # Find how far along the line that is, from 0 to 1, as the root of
        # n_1 + (n_2 - n_1) * x == ((V_1 + (V_2 - V_1) * x) / V_stall) ** 2.
        # If the load factor rises, its peak is at the next corner, and any x is fine.
        a = ((V_2 - V_1) / V_stall) ** 2
        b = 2 * V_1 * (V_2 - V_1) / V_stall**2 + np.maximum(n_1 - n_2, 1e-6)
        c = (V_1 / V_stall) ** 2 - n_1
        fraction = -2 * c / (b + np.maximum(b**2 - 4 * a * c, 1e-12) ** 0.5)
        fraction = np.softmax(
            np.softmin(fraction, 1, softness=0.003), 0, softness=0.003
        )
        peaks.append(
            (limit(n_1 + (n_2 - n_1) * fraction, V_2), V_1 + (V_2 - V_1) * fraction)
        )
    n, V = corners[-1]
    peaks.append((limit(n, V), V))
    return peaks


def _stall_limited_cases(
    name: str,
    corners: dict[str, tuple[Vectorizable, Vectorizable]],
    V_stall: Vectorizable,
) -> dict[str, Vectorizable]:
    """
    Give the cases of the highest load factor that varies linearly between airspeeds, limited by
    stall: one for each corner, and one for each line between two corners, where a line that falls
    meets the stall line. The highest load factor is the largest of these.

    Each case is smooth: the branches of the minima with the stall line, and whether a line meets
    it between its corners, are those at the initial guess, held (see `hold()`). A held branch is
    at least the true value, so the cases are on the safe side, and exact while the branches stay.
    (A line that the optimizer moves to meet the stall line between its corners, where it did not
    at the initial guess, is not covered.) The solve warns of branches that change.

    Parameters
    ----------
    name : str
        What gives the load factor, such as "gust".
    corners : dict[str, tuple[Vectorizable, Vectorizable]]
        From the name of each design speed, such as "V_C", to a pair of (load factor, airspeed), in
        the order of airspeed.
    V_stall : Vectorizable
        Stall speed at a load factor of 1.

    Returns
    -------
    dict[str, Vectorizable]
        The cases: "gust_V_C" for a corner, and "gust_V_C_to_V_D" for a line, for instance.
    """
    cases = {}
    for speed, (n, V) in corners.items():
        cases[f"{name}_{speed}"] = _min_held(
            n, (V / V_stall) ** 2, f"{name} load factor at {speed} or the stall line"
        )
    for (speed_1, (n_1, V_1)), (speed_2, (n_2, V_2)) in pairwise(corners.items()):
        # It meets the stall line between the corners if it is above it at the first one and below
        # it at the second one. Then this is the root of
        # n_1 + (n_2 - n_1) * x == ((V_1 + (V_2 - V_1) * x) / V_stall) ** 2.
        meets = hold(
            lambda n_1, n_2, s_1, s_2: np.logical_and(n_1 > s_1, n_2 < s_2),
            n_1,
            n_2,
            (V_1 / V_stall) ** 2,
            (V_2 / V_stall) ** 2,
            message=f"whether FAR 23's {name} load factor from {speed_1} to {speed_2} meets the stall line between them",
        )
        corner = cases[f"{name}_{speed_1}"]
        line = f"{name}_{speed_1}_to_{speed_2}"
        if not np.is_symbolic(meets) and not onp.any(meets):
            cases[line] = corner  # A duplicate, which is harmless
            continue
        a = ((V_2 - V_1) / V_stall) ** 2
        b = 2 * V_1 * (V_2 - V_1) / V_stall**2 + n_1 - n_2
        c = (V_1 / V_stall) ** 2 - n_1
        discriminant = np.where(meets, b**2 - 4 * a * c, 1)
        fraction = -2 * c / (b + discriminant**0.5)
        cases[line] = _select(meets, n_1 + (n_2 - n_1) * fraction, corner)
    return cases


def flight_envelope(
    mass: Vectorizable,
    wing_area: Vectorizable,
    mean_geometric_chord: Vectorizable,
    CL_max: Vectorizable,
    CL_min: Vectorizable,
    CLa: Vectorizable,
    V_cruise_EAS: Vectorizable,
    V_dive_EAS: Vectorizable,
    altitude: Vectorizable = 0,
    category: _Category = "normal",
    design_mass_TOGW: Vectorizable | None = None,
) -> dict[str, Any]:
    """
    Compute the flight envelope (V-n diagram) of an airplane, and the load factors that size it.

    Combines the maneuvers of 14 CFR 23.337 and the gusts of 14 CFR 23.341 into the envelope of
    14 CFR 23.333 (all of 2017), with flaps up. The load factors are limit loads: multiply by
    1.5 for ultimate loads (14 CFR 23.303).

    All airspeeds are equivalent airspeeds (EAS), in m/s. `asb.OperatingPoint` converts true
    airspeeds with `op_point.equivalent_airspeed()`.

    The wing cannot carry more than its (static) maximum lift, so stall limits the load factors
    of both maneuvers and gusts. A sharp gust can briefly exceed the static maximum lift; to
    allow for that, increase `CL_max` and lower `CL_min`.

    The envelope holds for one mass and one altitude. Check the lightest and the heaviest mass
    and several altitudes, since the worst case of the gusts is seldom that of the maneuvers.

    Parameters
    ----------
    mass : Vectorizable
        Mass of the airplane in this load case [kg].
    wing_area : Vectorizable
        Wing reference area [m^2].
    mean_geometric_chord : Vectorizable
        Mean geometric chord of the wing (area over span) [m]. See
        `asb.Wing.mean_geometric_chord()`.
    CL_max : Vectorizable
        Maximum lift coefficient, flaps up [-].
    CL_min : Vectorizable
        Lift coefficient at which the wing stalls upside down, flaps up [-]. Negative.
    CLa : Vectorizable
        Slope of the airplane's lift curve [1/rad], such as the "CLa" from
        `asb.AeroBuildup(...).run_with_stability_derivatives()`.
    V_cruise_EAS : Vectorizable
        Design cruise speed V_C, as an equivalent airspeed [m/s].
    V_dive_EAS : Vectorizable
        Design dive speed V_D, as an equivalent airspeed [m/s]. 14 CFR 23.335(b) asks for at
        least 1.25 times the design cruise speed.
    altitude : Vectorizable
        Altitude [m].
    category : Literal["normal", "utility", "acrobatic", "commuter"]
        The category of the airplane. Transport airplanes (Part 25) are not covered: see
        `aerosandbox.library.regulations.far_part_25`.
    design_mass_TOGW : Vectorizable | None
        The design takeoff gross weight of the airplane [kg], which sets the maneuvering load
        factors. Defaults to `mass`.

    Returns
    -------
    dict[str, Vectorizable | tuple | dict]
        A dictionary with:

        - "n_max", "n_min": the highest and the lowest load factor in the envelope, for reports
          and plots. They are smooth, but within 0.02 of the exact envelope only, and their slope
          changes quickly where another case becomes critical. For commuters, they assume the
          lowest V_B allowed: a higher V_B raises the gust loads, see `gust_load_factors()`.
        - "n_max_cases", "n_min_cases": dictionaries of the load factors of each case that can be
          the highest or the lowest: "maneuver", "gust_V_C", "gust_V_D", and, if a falling line
          meets the stall line between two design speeds, e.g., "gust_V_C_to_V_D"; for the
          lowest, "maneuver_V_C" and "maneuver_V_D" instead of "maneuver", and for commuters
          "gust_V_B" too. "n_max" is the largest of the first ones, and "n_min" the smallest of
          the others. In an optimization, a structure must carry each of them: each is smooth,
          and which branch of the envelope it is on (e.g., whether stall limits it) is decided at
          the initial guess and held. A held branch is at least the true load factor, and exact
          while it stays; where a line comes to meet the stall line only during the
          optimization, the corners on either side still bound its peak, since the stall line is
          convex. But a held branch can be far above the true one at the solution (in random
          moves of the mass, the wing area and CL_max by up to 60%, by 0.12 g at the 90th
          percentile, and by up to 6.9 g), which makes the structure heavier than it needs to be.
          So the solve warns if a branch is another one at the solution. Then build the problem
          again, with `opti.set_initial(sol)` before `flight_envelope()` runs: the branches are
          decided there, so `opti.set_initial(sol)` after it does not change them.
        - "V_n_max", "V_n_min": the lowest airspeed at which each of these occurs [m/s EAS].
          These jump when another case becomes critical, so don't constrain them in an
          optimization.
        - "V_S", "V_S_negative": stall speeds at load factors of 1 and -1 [m/s EAS].
        - "V_A", "V_A_negative": maneuvering speeds, at which the stall lines reach the
          maneuvering load factors [m/s EAS].
        - "V_B": rough-air speed, the lowest that 14 CFR 23.335(d) allows [m/s EAS]. Below it,
          the strongest prescribed gust stalls the wing before it can overload it.
        - "V_C", "V_D": the given design cruise and dive speeds [m/s EAS].
        - "maneuver_load_factors": a tuple with the (highest, lowest) maneuvering load factor.
        - "maneuver_load_factor_min_at_V_D": the lowest maneuvering load factor at V_D.
        - "gust_load_factors": a dictionary from each design speed at which a gust is prescribed
          ("V_C", "V_D", and for the commuter category "V_B") to a tuple with the load factors
          in an (upward, downward) gust, without the limit from stall.

    Examples
    --------
    >>> envelope = flight_envelope(
    ...     mass=600,
    ...     wing_area=12,
    ...     mean_geometric_chord=1.05,
    ...     CL_max=1.45,
    ...     CL_min=-1,
    ...     CLa=5.5,
    ...     V_cruise_EAS=55,
    ...     V_dive_EAS=77,
    ... )
    >>> print(f"{envelope['n_max']:.2f} g at {envelope['V_n_max']:.0f} m/s")
    4.69 g at 55 m/s
    >>> plot_flight_envelope(envelope)  # Draws the V-n diagram
    """
    if design_mass_TOGW is None:
        design_mass_TOGW = mass

    ### Check the inputs
    if not np.is_symbolic(CL_min) and np.any(CL_min >= 0):
        raise ValueError(
            f"`CL_min` must be negative, since it is the lift coefficient at which the wing "
            f"stalls upside down; got {CL_min}."
        )
    if not np.is_symbolic([V_cruise_EAS, V_dive_EAS]) and np.any(
        V_dive_EAS <= V_cruise_EAS
    ):
        raise ValueError(
            f"`V_dive_EAS` must be higher than `V_cruise_EAS`; got {V_dive_EAS} and "
            f"{V_cruise_EAS}."
        )

    ### Stall
    wing_loading = mass * _g / wing_area
    V_S = (2 * wing_loading / (_rho_0 * CL_max)) ** 0.5
    V_S_negative = (2 * wing_loading / (_rho_0 * -CL_min)) ** 0.5

    ### Maneuvers, 14 CFR 23.333(b)
    n_maneuver_max, n_maneuver_min = limit_load_factors(design_mass_TOGW, category)
    n_maneuver_min_at_V_D = -1 if category in ("utility", "acrobatic") else 0

    V_A = V_S * n_maneuver_max**0.5
    V_A_negative = V_S_negative * (-n_maneuver_min) ** 0.5

    ### Gusts, 14 CFR 23.333(c)
    def gust(airspeed_EAS, design_speed):
        return gust_load_factors(
            mass=mass,
            wing_area=wing_area,
            mean_geometric_chord=mean_geometric_chord,
            CLa=CLa,
            airspeed_EAS=airspeed_EAS,
            gust_velocity_EAS=design_gust_velocity(altitude, design_speed),
            altitude=altitude,
        )

    n_gust = {
        "V_C": gust(V_cruise_EAS, "V_C"),
        "V_D": gust(V_dive_EAS, "V_D"),
    }

    ### Rough-air speed, 14 CFR 23.335(d): where the line of the strongest gust meets the stall
    # line. It need not be higher than the speed at which the wing stalls at the load factor of
    # the cruise gust, or than V_C.
    strongest_gust = "V_B" if category == "commuter" else "V_C"
    b = V_S * (gust(V_cruise_EAS, strongest_gust)[0] - 1) / V_cruise_EAS
    V_intersection = (
        V_S * (b + (b**2 + 4) ** 0.5) / 2
    )  # Where 1 + b * V / V_S == (V / V_S)^2
    V_B = V_cruise_EAS * np.softmin(
        V_intersection / V_cruise_EAS,
        V_S * n_gust["V_C"][0] ** 0.5 / V_cruise_EAS,
        1,
        softness=0.001,
    )

    ### Highest load factor
    peaks_max = (
        [  # Pairs of (load factor, lowest airspeed at which it occurs)
            (
                _stall_limited_peaks([(n_maneuver_max, V_dive_EAS)], V_S)[0][0],
                np.minimum(V_A, V_dive_EAS),
            )
        ]
        + _stall_limited_peaks(
            [(n_gust["V_C"][0], V_cruise_EAS), (n_gust["V_D"][0], V_dive_EAS)], V_S
        )
    )  # The upward gust at V_B is never critical, since V_B <= V_S * sqrt(n) of that at V_C.

    ### Lowest load factor. Here, all load factors have their signs flipped.
    if category == "commuter":
        n_gust = {"V_B": gust(V_B, "V_B"), **n_gust}
    gust_speeds = {"V_B": V_B, "V_C": V_cruise_EAS, "V_D": V_dive_EAS}

    peaks_maneuver = _stall_limited_peaks(
        [(-n_maneuver_min, V_cruise_EAS), (-n_maneuver_min_at_V_D, V_dive_EAS)],
        V_S_negative,
    )
    peaks_min = (
        [(peaks_maneuver[0][0], np.minimum(V_A_negative, peaks_maneuver[0][1]))]
        + peaks_maneuver[1:]
        + _stall_limited_peaks(
            [(-n[1], gust_speeds[speed]) for speed, n in n_gust.items()],
            V_S_negative,
        )
    )

    ### The cases, for constraints
    n_max_cases = {
        "maneuver": _min_held(
            n_maneuver_max, (V_dive_EAS / V_S) ** 2, "maneuver load factor or the stall line at V_D"
        ),
        **_stall_limited_cases(
            "gust",
            {
                "V_C": (n_gust["V_C"][0], V_cruise_EAS),
                "V_D": (n_gust["V_D"][0], V_dive_EAS),
            },
            V_S,
        ),
    }
    n_min_cases = {
        **_stall_limited_cases(
            "maneuver",
            {
                "V_C": (-n_maneuver_min, V_cruise_EAS),
                "V_D": (-n_maneuver_min_at_V_D, V_dive_EAS),
            },
            V_S_negative,
        ),
        **_stall_limited_cases(
            "gust",
            {speed: (-n[1], gust_speeds[speed]) for speed, n in n_gust.items()},
            V_S_negative,
        ),
    }
    n_min_cases = {name: -n for name, n in n_min_cases.items()}

    def airspeed_of_highest(peaks):
        n_highest, V_highest = peaks[0]
        for n, V in peaks[1:]:
            V_highest = V_highest + np.where(n > n_highest, V - V_highest, 0)
            n_highest = np.maximum(n, n_highest)
        return V_highest

    return {
        "n_max": np.softmax(*[n for n, V in peaks_max], softness=0.01),
        "V_n_max": airspeed_of_highest(peaks_max),
        "n_min": -np.softmax(*[n for n, V in peaks_min], softness=0.01),
        "V_n_min": airspeed_of_highest(peaks_min),
        "n_max_cases": n_max_cases,
        "n_min_cases": n_min_cases,
        "V_S": V_S,
        "V_S_negative": V_S_negative,
        "V_A": V_A,
        "V_A_negative": V_A_negative,
        "V_B": V_B,
        "V_C": V_cruise_EAS,
        "V_D": V_dive_EAS,
        "maneuver_load_factors": (n_maneuver_max, n_maneuver_min),
        "maneuver_load_factor_min_at_V_D": n_maneuver_min_at_V_D,
        "gust_load_factors": n_gust,
    }


@_drawing_style()
def plot_flight_envelope(
    envelope: dict[str, Any],
    show: bool = True,
) -> None:
    """
    Draw the V-n diagram of an airplane on the current axes.

    Shows the flight envelope, the gust lines, the maneuvering limits, the stall lines, the
    design speeds, and the highest and lowest load factor.

    The envelope is drawn as the regulation defines it, with minima, maxima and linear
    interpolation, which have kinks: it is for plots. For constraints, use the cases of
    `flight_envelope()`, "n_max_cases" and "n_min_cases".

    Parameters
    ----------
    envelope : dict[str, Vectorizable | tuple | dict]
        The output of `flight_envelope()`, for scalar inputs. After an optimization, pass
        `sol(envelope)`.
    show : bool
        Whether to show the plot. If False, you can add to it, and show it later with
        `asb.tools.pretty_plots.show_plot()`.
    """
    import matplotlib.pyplot as plt
    import aerosandbox.tools._pretty_plots as p

    V_S, V_S_negative = envelope["V_S"], envelope["V_S_negative"]
    V_C, V_D = envelope["V_C"], envelope["V_D"]
    n_gust = envelope["gust_load_factors"]
    n_maneuver_max, n_maneuver_min = envelope["maneuver_load_factors"]

    ### Compute the limits of the maneuvers and the gusts, at any airspeed
    V_gust = np.array([0] + [envelope[speed] for speed in n_gust])
    n_gust_max = np.array([1] + [n[0] for n in n_gust.values()])
    n_gust_min = np.array([1] + [n[1] for n in n_gust.values()])
    if "V_B" in n_gust:  # By its definition, V_B is on the stall line
        n_gust_max[1] = np.minimum(n_gust_max[1], (envelope["V_B"] / V_S) ** 2)

    def upper(V):
        stall = (V / V_S) ** 2
        maneuver = np.minimum(n_maneuver_max, stall)
        gust = np.minimum(np.interp(V, V_gust, n_gust_max), stall)
        return maneuver, np.maximum(maneuver, gust)

    def lower(V):
        stall = -((V / V_S_negative) ** 2)
        n_maneuver = np.interp(
            V,
            np.array([V_C, V_D]),
            np.array([n_maneuver_min, envelope["maneuver_load_factor_min_at_V_D"]]),
        )
        maneuver = np.maximum(n_maneuver, stall)
        gust = np.maximum(np.interp(V, V_gust, n_gust_min), stall)
        return maneuver, np.minimum(maneuver, gust)

    ### Draw the envelope. Below the stall speeds, the airplane can't sustain flight.
    colors = p.palettes["categorical"]
    V_upper = np.linspace(V_S, V_D, 1000)
    V_lower = np.linspace(V_D, V_S_negative, 1000)
    V_outline = np.concatenate([[V_S], V_upper, V_lower, [V_S_negative, V_S]])
    n_outline = np.concatenate([[0], upper(V_upper)[1], lower(V_lower)[1], [0, 0]])
    plt.fill(V_outline, n_outline, color=colors[0], alpha=0.2, linewidth=0)
    plt.plot(
        V_outline, n_outline, color=colors[0], linewidth=2, label="Flight envelope"
    )

    ### Draw the maneuvers and the gusts
    V = np.linspace(0, V_D, 1000)
    for n, label in (
        (upper(V)[0], "Maneuvers and stall"),
        (lower(V)[0], None),
    ):
        plt.plot(V, n, color=colors[1], linestyle="--", linewidth=1.2, label=label)
    for i, (speed, (n_up, n_down)) in enumerate(n_gust.items()):
        plt.plot(
            [envelope[speed], 0, envelope[speed]],
            [n_up, 1, n_down],
            color=colors[2],
            linestyle=":",
            linewidth=1.5,
            label="Gusts" if i == 0 else None,
        )

    ### Label the extremes and the design speeds
    for V_extreme, n_extreme, va, offset in (
        (envelope["V_n_max"], envelope["n_max"], "bottom", 5),
        (envelope["V_n_min"], envelope["n_min"], "top", -5),
    ):
        plt.plot(V_extreme, n_extreme, ".", color="k", markersize=8)
        plt.annotate(
            f"n = {n_extreme:.2f}",
            xy=(V_extreme, n_extreme),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=va,
        )

    plt.axhline(0, color="k", linewidth=0.8)
    labels = []  # Pairs of (airspeed, text)
    for speed in sorted(("V_S", "V_A", "V_B", "V_C", "V_D"), key=lambda speed: envelope[speed]):
        plt.axvline(envelope[speed], color="gray", linewidth=0.8, linestyle="--")
        if labels and envelope[speed] - labels[-1][0] < 0.1 * V_D:
            labels[-1] = (labels[-1][0], labels[-1][1] + f", ${speed}$")
        else:
            labels.append((envelope[speed], f"${speed}$"))
    for V_label, text in labels:
        plt.annotate(
            text,
            xy=(V_label, 0),
            xycoords=("data", "axes fraction"),
            xytext=(3, 4),
            textcoords="offset points",
            color="gray",
        )

    plt.xlim(0, 1.08 * V_D)
    plt.margins(y=0.15)
    p.show_plot(
        "Flight Envelope (V-n Diagram)",
        "Equivalent Airspeed [m/s]",
        "Load Factor $n$ [-]",
        legend=True,
        show=show,
    )
