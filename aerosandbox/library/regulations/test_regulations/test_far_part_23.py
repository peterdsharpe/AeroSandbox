import aerosandbox as asb
import aerosandbox.numpy as np
import pytest
from typing import Literal, NotRequired, TypedDict, cast, get_args

from aerosandbox.numpy.typing import Vectorizable
from aerosandbox.library.regulations.far_part_23 import (
    design_gust_velocity,
    flight_envelope,
    gust_load_factors,
    limit_load_factors,
    plot_flight_envelope,
)
from aerosandbox.tools import units as u

g = 9.80665

Category = Literal["normal", "utility", "acrobatic", "commuter"]
DesignInput = Literal[
    "mass",
    "wing_area",
    "mean_geometric_chord",
    "CL_max",
    "CL_min",
    "CLa",
    "V_cruise_EAS",
    "V_dive_EAS",
]


class Airplane(TypedDict):
    """The inputs of `flight_envelope` that describe an airplane."""

    mass: Vectorizable
    wing_area: Vectorizable
    mean_geometric_chord: Vectorizable
    CL_max: Vectorizable
    CL_min: Vectorizable
    CLa: Vectorizable
    V_cruise_EAS: Vectorizable
    V_dive_EAS: Vectorizable
    category: NotRequired[Category]


### The light airplane of Gudmundsson, "General Aviation Aircraft Design", as given in ADRpy's
# notebook "Constructing V-n diagrams in ADRpy" (https://github.com/sobester/ADRpy).
# ADRpy computes a lift slope of 5.2997 per radian from the aspect ratio of 11.1.
light_airplane = Airplane(
    mass=5872 / g,
    wing_area=12.1,
    mean_geometric_chord=(12.1 / 11.1) ** 0.5,
    CL_max=1.45,
    CL_min=-1,
    CLa=5.2997,
    V_cruise_EAS=107 * u.knot,
    V_dive_EAS=150 * u.knot,
)

### An airplane like the Beechcraft 1900D, from the same notebook.
commuter = Airplane(
    mass=17120 * u.lbm,
    wing_area=310 * u.foot**2,
    mean_geometric_chord=1.6577,
    CL_max=1.6,
    CL_min=-1,
    CLa=5.4012,
    V_cruise_EAS=230.84 * u.knot,
    V_dive_EAS=318.09 * u.knot,
    category="commuter",
)


@pytest.mark.parametrize(
    "design_speed, low, high", [("V_B", 66, 38), ("V_C", 50, 25), ("V_D", 25, 12.5)]
)
def test_design_gust_velocity_matches_regulation(design_speed, low, high):
    """The gust velocities at the altitudes that 14 CFR 23.333(c)(1) (2017) names."""
    altitudes = np.array([0, 20000, 35000, 50000, 60000]) * u.foot
    assert design_gust_velocity(altitudes, design_speed) / u.foot == pytest.approx(
        [low, low, (low + high) / 2, high, high], rel=1e-3
    )


@pytest.mark.parametrize("category", ["normal", "commuter"])
def test_casadi_matches_numpy_at_all_altitudes(category: Category):
    """The gusts are constant below 20,000 ft and above 50,000 ft, also in an optimization."""
    import casadi as cas

    airplane: Airplane = {**light_airplane, "category": category}

    def outputs(altitude):
        envelope = flight_envelope(**airplane, altitude=altitude)
        return [
            design_gust_velocity(altitude, "V_B"),
            design_gust_velocity(altitude, "V_C"),
            design_gust_velocity(altitude, "V_D"),
            envelope["n_max"],
            envelope["n_min"],
        ]

    altitude = cas.MX.sym("altitude")
    f = cas.Function("f", [altitude], [cas.vertcat(*outputs(altitude))])
    for altitude_ft in [0, 10000, 20000, 35000, 50000, 60000]:
        assert f(altitude_ft * u.foot).full().flatten() == pytest.approx(
            np.array(outputs(altitude_ft * u.foot))
        ), altitude_ft


@pytest.mark.parametrize("init_guess", [0, 3000, 6096, 12000])
def test_worst_altitude_in_optimization(init_guess):
    """
    The highest gust load is at the corner in the rule at 20,000 ft (6096 m). The optimizer finds
    it from any initial guess.
    """
    opti = asb.Opti()
    altitude = opti.variable(
        init_guess=init_guess, scale=1000, lower=0, upper=15000
    )
    opti.maximize(flight_envelope(**light_airplane, altitude=altitude)["n_max"])
    sol = opti.solve(verbose=False)

    altitudes = np.linspace(0, 15000, 1501)
    n_max = flight_envelope(**light_airplane, altitude=altitudes)["n_max"]
    assert altitudes[np.argmax(n_max)] == pytest.approx(6096, abs=20)
    assert sol(altitude) == pytest.approx(6096, abs=20)


def test_design_gust_velocity_bad_speed_raises():
    with pytest.raises(ValueError, match="V_B"):
        design_gust_velocity(0, "V_A")  # ty: ignore[invalid-argument-type]  # No gust at V_A, on purpose


@pytest.mark.parametrize(
    "altitude_ft, rho_slug_ft3", [(0, 0.0023769), (20000, 0.0012673)]
)
def test_gust_load_factors_match_regulation_in_its_own_units(altitude_ft, rho_slug_ft3):
    """
    14 CFR 23.341(c) (2017) in its own units: ft/s for the gust, knots for the airspeed, psf for
    the wing loading, slugs and feet. Its constant 498 is 2 / (rho_0 * knot), rounded.
    """
    U_fps, V_knots, wing_loading_psf, chord_ft, a = 50, 160, 24.5, 5.2, 4.9
    mass_ratio = 2 * wing_loading_psf / (rho_slug_ft3 * chord_ft * a * 32.174)
    K = 0.88 * mass_ratio / (5.3 + mass_ratio)
    expected = K * U_fps * V_knots * a / (498 * wing_loading_psf)

    n_up, n_down = gust_load_factors(
        mass=wing_loading_psf * 180 * u.lbm,
        wing_area=180 * u.foot**2,
        mean_geometric_chord=chord_ft * u.foot,
        CLa=a,
        airspeed_EAS=V_knots * u.knot,
        gust_velocity_EAS=U_fps * u.foot,
        altitude=altitude_ft * u.foot,
    )
    assert n_up - 1 == pytest.approx(expected, rel=0.002)
    assert 1 - n_down == pytest.approx(expected, rel=0.002)


@pytest.mark.parametrize(
    "mass_ratio, K", [(3, 0.32), (20, 0.70), (50, 0.80), (100, 0.84)]
)
def test_gust_alleviation_factor_matches_TR_1206(mass_ratio, K):
    """
    The alleviation factor read from the curves of NACA TR 1206, Figures 1 and 2 (Pratt and
    Walker, 1954), to within the 0.01 that they give as the error of their formula.
    """
    rho, area, chord, CLa, V, U = 1.225, 10, 1, 5, 50, 10
    mass = mass_ratio * rho * chord * CLa * area / 2
    n_up, _ = gust_load_factors(mass, area, chord, CLa, V, U)
    n_sharp_edged_gust = 1 + rho * V * U * CLa * area / (2 * mass * g)
    assert (n_up - 1) / (n_sharp_edged_gust - 1) == pytest.approx(K, abs=0.01)


def test_flight_envelope_matches_ADRpy_light_airplane():
    """
    Compares with the points of the V-n diagram printed in ADRpy's notebook, to its last digit.
    """
    envelope = flight_envelope(**light_airplane)

    def knots(key):
        return envelope[key] / u.knot

    assert knots("V_A") == pytest.approx(88.6, abs=0.05)
    assert knots("V_B") == pytest.approx(92.3, abs=0.05)
    assert knots("V_A_negative") == pytest.approx(67.5, abs=0.05)
    assert envelope["maneuver_load_factors"] == pytest.approx((3.8, -1.52), abs=0.005)
    assert envelope["gust_load_factors"]["V_C"] == pytest.approx(
        (4.62, -2.62), abs=0.005
    )
    assert envelope["gust_load_factors"]["V_D"][1] == pytest.approx(-1.54, abs=0.005)
    assert envelope["n_max"] == pytest.approx(4.62, abs=0.005)
    assert envelope["n_min"] == pytest.approx(-2.62, abs=0.005)
    assert knots("V_n_max") == pytest.approx(107)
    assert knots("V_n_min") == pytest.approx(107)


def test_flight_envelope_matches_ADRpy_commuter():
    """
    Compares with ADRpy 0.2, run at the full takeoff weight (at part weight, ADRpy divides the
    gust loads by the weight fraction twice).
    """
    envelope = flight_envelope(**commuter)

    assert envelope["V_A"] / u.knot == pytest.approx(174.45, abs=0.1)
    assert envelope["maneuver_load_factors"] == pytest.approx(
        (2.9850, -1.1940), abs=0.001
    )
    assert envelope["gust_load_factors"]["V_C"][1] == pytest.approx(-0.7987, abs=0.001)
    assert envelope["gust_load_factors"]["V_D"][1] == pytest.approx(-0.2393, abs=0.001)
    assert envelope["V_B"] / u.knot == pytest.approx(166.20, abs=0.1)
    assert envelope["n_max"] == pytest.approx(2.9850, abs=0.001)
    assert envelope["n_min"] == pytest.approx(-1.1940, abs=0.001)


def brute_force_extremes(envelope):
    """The extremes of the envelope of 14 CFR 23.333, by sampling it."""
    V_C, V_D = envelope["V_C"], envelope["V_D"]
    n_gust = envelope["gust_load_factors"]
    V = np.sort(np.concatenate([np.linspace(0, V_D, 10001), [V_C, V_D]]))
    stall_max = (V / envelope["V_S"]) ** 2
    stall_min = -((V / envelope["V_S_negative"]) ** 2)

    V_gust = [0] + [envelope[k] for k in n_gust]
    n_up = [1] + [n[0] for n in n_gust.values()]
    n_down = [1] + [n[1] for n in n_gust.values()]
    if "V_B" in n_gust:
        n_up[1] = min(n_up[1], (envelope["V_B"] / envelope["V_S"]) ** 2)

    n_maneuver_max, n_maneuver_min = envelope["maneuver_load_factors"]
    n_maneuver_min = np.interp(
        V, [V_C, V_D], [n_maneuver_min, envelope["maneuver_load_factor_min_at_V_D"]]
    )
    upper = np.minimum(
        stall_max, np.maximum(n_maneuver_max, np.interp(V, V_gust, n_up))
    )
    lower = np.maximum(
        stall_min, np.minimum(n_maneuver_min, np.interp(V, V_gust, n_down))
    )
    return upper.max(), lower.min()


def test_flight_envelope_extremes_match_brute_force():
    """
    For airplanes from sailplane to commuter, in all categories, the extremes are those found by
    sampling the envelope. This covers gusts and maneuvers that stall limits at V_C.
    """
    rng = np.random.default_rng(0)
    n_stall_limited = 0
    for i in range(200):
        categories: list[Category] = ["normal", "utility", "acrobatic", "commuter"]
        category = categories[i % 4]
        V_S = rng.uniform(8, 40)
        CL_max = rng.uniform(1.2, 1.8)
        V_C = V_S * rng.uniform(1.2, 4)
        chord = rng.uniform(0.3, 2)
        wing_area = chord**2 * rng.uniform(5, 25)
        envelope = flight_envelope(
            mass=1.225 / 2 * V_S**2 * CL_max * wing_area / g,
            wing_area=wing_area,
            mean_geometric_chord=chord,
            CL_max=CL_max,
            CL_min=-rng.uniform(0.6, 1.2),
            CLa=rng.uniform(4, 6),
            V_cruise_EAS=V_C,
            V_dive_EAS=V_C * rng.uniform(1.25, 2.2),
            altitude=rng.uniform(0, 18000),
            category=category,
            design_mass_TOGW=rng.uniform(500, 8000),
        )
        n_max, n_min = brute_force_extremes(envelope)
        assert envelope["n_max"] == pytest.approx(n_max, abs=0.02), i
        assert envelope["n_min"] == pytest.approx(n_min, abs=0.02), i
        # The cases are exact, up to the sampling of the brute force
        cases = [
            cast(dict, envelope[k]).values() for k in ("n_max_cases", "n_min_cases")
        ]
        assert max(cases[0]) == pytest.approx(n_max, abs=3e-3)
        assert min(cases[1]) == pytest.approx(n_min, abs=3e-3)

        ### The airspeeds go with the load factors
        assert envelope["n_max"] <= (envelope["V_n_max"] / envelope["V_S"]) ** 2 + 0.02
        assert (
            -envelope["n_min"]
            <= (envelope["V_n_min"] / envelope["V_S_negative"]) ** 2 + 0.02
        )
        assert V_S * 0.99 < envelope["V_B"] <= envelope["V_C"]

        n_stall_limited += envelope["V_C"] < envelope["V_n_max"] < envelope["V_D"]
    assert n_stall_limited > 5  # The sample covers this corner case


def test_flight_envelope_light_loading_increases_gust_loads():
    full = flight_envelope(**light_airplane)
    lighter: Airplane = {**light_airplane, "mass": light_airplane["mass"] * 0.8}
    light = flight_envelope(
        **lighter,
        design_mass_TOGW=light_airplane["mass"],
    )
    assert light["n_max"] > full["n_max"]
    assert light["maneuver_load_factors"] == full["maneuver_load_factors"]


def test_flight_envelope_vectorized_matches_scalar():
    masses = np.array([400, 600, 800])
    several: Airplane = {**light_airplane, "mass": masses}
    vectorized = flight_envelope(**several)
    for i, mass in enumerate(masses):
        one: Airplane = {**light_airplane, "mass": mass}
        scalar = flight_envelope(**one)
        for key in ("n_max", "n_min", "V_n_max", "V_n_min", "V_B"):
            assert vectorized[key][i] == pytest.approx(scalar[key])


@pytest.mark.parametrize("airplane", [light_airplane, commuter])
def test_flight_envelope_gradient_matches_finite_differences(airplane: Airplane):
    """CasADi's values and gradients match those of NumPy, for every continuous input."""
    import casadi as cas

    design_inputs: tuple[DesignInput, ...] = get_args(DesignInput)
    names = ["altitude", *design_inputs]
    category = airplane.get("category")

    def extremes(x):
        altitude, *design = x
        envelope = (
            flight_envelope(*design, altitude=altitude)
            if category is None
            else flight_envelope(*design, altitude=altitude, category=category)
        )
        return [envelope["n_max"], envelope["n_min"], envelope["V_B"]]

    x_0 = [9000.0, *(float(airplane[k]) for k in design_inputs)]
    x = cas.MX.sym("x", len(names))
    y = cas.vertcat(*extremes([x[i] for i in range(len(names))]))
    y_0, J = cas.Function("f", [x], [y, cas.jacobian(y, x)])(x_0)

    assert y_0.full().flatten() == pytest.approx(np.array(extremes(x_0)))
    for i in range(len(names)):
        step = 1e-5 * max(abs(x_0[i]), 1)
        x_plus = [v + step * (i == j) for j, v in enumerate(x_0)]
        x_minus = [v - step * (i == j) for j, v in enumerate(x_0)]
        finite_difference = (
            np.array(extremes(x_plus)) - np.array(extremes(x_minus))
        ) / (2 * step)
        assert J.full()[:, i] == pytest.approx(finite_difference, rel=1e-4, abs=1e-6), (
            names[i]
        )


def test_flight_envelope_in_optimization():
    """Find the smallest wing loading at which the gusts are no worse than the maneuvers."""
    opti = asb.Opti()
    wing_area = opti.variable(init_guess=12, lower=3)
    sized: Airplane = {
        **light_airplane,
        "wing_area": wing_area,
        "mean_geometric_chord": (wing_area / 11.1) ** 0.5,
    }
    envelope = flight_envelope(**sized)
    opti.maximize(wing_area)
    opti.subject_to(envelope["n_max"] < 4)
    sol = opti.solve(verbose=False)
    envelope = sol(envelope)
    assert envelope["n_max"] == pytest.approx(4)
    assert envelope["gust_load_factors"]["V_C"][0] == pytest.approx(4, abs=0.01)
    assert sol(wing_area) < 12.1


@pytest.mark.parametrize("init_guess", [1.12, 1.18, 1.23])
def test_flight_envelope_is_smooth_where_stall_starts_to_limit_gusts(init_guess):
    """
    Above a CL_max of 1.24, stall does not limit the gust at V_C. The slope of `n_max` must not
    jump there: that made this problem fail.
    """
    opti = asb.Opti()
    CL_max = opti.variable(init_guess=init_guess, lower=1.1, upper=1.245)
    envelope = flight_envelope(
        mass=600,
        wing_area=12,
        mean_geometric_chord=1.05,
        CL_max=CL_max,
        CL_min=-1,
        CLa=5.5,
        V_cruise_EAS=55,
        V_dive_EAS=90,
    )
    opti.minimize(envelope["n_max"] - 0.6 * CL_max)
    sol = opti.solve(verbose=False)
    assert sol(CL_max) == pytest.approx(1.245, abs=1e-4)


def test_flight_envelope_cases_hold_their_branches_in_an_optimization():
    """
    In an optimization, each case keeps the branch of the envelope that it is on at the initial
    guess, which is smooth, at least the true load factor, and equal to it while it stays. The solve
    warns when the branch at the solution is another one.
    """

    def get_envelope(CL_max) -> dict:
        return flight_envelope(
            mass=600,
            wing_area=12,
            mean_geometric_chord=1.05,
            CL_max=CL_max,
            CL_min=-1,
            CLa=5.5,
            V_cruise_EAS=55,
            V_dive_EAS=90,
        )

    for start, end in (
        (1.12, 1.3),
        (1.3, 1.12),
    ):  # Stall limits the gust at V_C at 1.12
        opti = asb.Opti()
        CL_max = opti.variable(init_guess=start)
        cases = get_envelope(CL_max)["n_max_cases"]
        opti.subject_to(CL_max == end)
        with pytest.warns(UserWarning, match="gust load factor at V_C or the stall line"):
            sol = opti.solve(verbose=False)
        held = {name: sol(n) for name, n in cases.items()}
        exact = get_envelope(end)
        for name, n in exact["n_max_cases"].items():
            assert held[name] >= n - 1e-9, name
        V_S = exact["V_S"]
        if start == 1.12:  # On the stall line, which is above the gust's line at 1.3
            assert held["gust_V_C"] == pytest.approx((55 / V_S) ** 2)
            assert held["gust_V_C"] > exact["gust_load_factors"]["V_C"][0] + 0.2
        else:
            assert held["gust_V_C"] == pytest.approx(
                exact["gust_load_factors"]["V_C"][0]
            )


def test_flight_envelope_bad_input_raises():
    with pytest.raises(ValueError, match="CL_min"):
        CL_min_positive: Airplane = {**light_airplane, "CL_min": 1}
        flight_envelope(**CL_min_positive)
    with pytest.raises(ValueError, match="V_dive_EAS"):
        V_dive_too_low: Airplane = {**light_airplane, "V_dive_EAS": 50}
        flight_envelope(**V_dive_too_low)
    with pytest.raises(ValueError, match="category"):
        transport: Airplane = {**light_airplane, "category": "transport"}  # ty: ignore[invalid-argument-type]  # Not a category, on purpose
        flight_envelope(**transport)


@pytest.mark.parametrize("airplane", [light_airplane, commuter])
def test_plot_flight_envelope(airplane: Airplane):
    """The outline that is drawn has the extremes of the envelope."""
    import matplotlib.pyplot as plt

    envelope = flight_envelope(**airplane)
    fig, ax = plt.subplots()
    plot_flight_envelope(envelope, show=False)
    outline = np.asarray(ax.get_lines()[0].get_ydata())
    assert outline.max() == pytest.approx(envelope["n_max"], abs=0.02)
    assert outline.min() == pytest.approx(envelope["n_min"], abs=0.02)
    plt.close(fig)


def test_limit_load_factors_match_regulation():
    """
    14 CFR 23.337 (2017), with weights in pounds: 2.1 + 24000 / (W + 10000), but not more than 3.8,
    in the normal and commuter categories; 4.4 and 6.0 in the utility and acrobatic categories.
    Negative: 40% of this, or 50% in the acrobatic category.
    """
    cases: list[tuple[float, Category, float, float]] = [
        (3000, "normal", 3.8, 0.4),
        (12500, "normal", 2.1 + 24 / 22.5, 0.4),
        (19000, "commuter", 2.1 + 24 / 29, 0.4),
        (2000, "utility", 4.4, 0.4),
        (2000, "acrobatic", 6.0, 0.5),
    ]
    for weight, category, positive, negative_fraction in cases:
        assert limit_load_factors(weight * u.lbm, category) == pytest.approx(
            (positive, -negative_fraction * positive)
        )
    for category in ["normal", "utility", "acrobatic", "commuter"]:  # A batch in gives a batch out, in all categories
        assert all(np.shape(n) == (2,) for n in limit_load_factors(np.array([1000.0, 3000.0]), category))
    with pytest.raises(ValueError, match="category"):
        limit_load_factors(1000, "experimental")  # ty: ignore[invalid-argument-type]  # Not a category, on purpose


def test_limit_load_factors_warn_when_the_held_minimum_is_the_other_one():
    """In an optimization, 3.8 is held from a light initial guess; the solve warns that the formula is lower at 7000 lb."""
    opti = asb.Opti()
    weight = opti.variable(init_guess=3000)
    positive, _ = limit_load_factors(weight * u.lbm)
    opti.subject_to(weight == 7000)
    with pytest.warns(UserWarning, match="positive limit load factors"):
        sol = opti.solve(verbose=False)
    assert sol(positive) == pytest.approx(3.8)


if __name__ == "__main__":
    pytest.main([__file__])
