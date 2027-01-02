"""Tests of `asb.KulfanAirfoil`, mostly against `asb.Airfoil` with many points on the same shape."""

import re
import warnings
from typing import Any, Callable, Literal

import pytest

import aerosandbox as asb
import aerosandbox.numpy as np

x = np.linspace(0.02, 0.98, 25)
SIDES: tuple[Literal["upper", "lower"], ...] = ("upper", "lower")


@pytest.mark.parametrize("name", ["dae11", "rae2822", "naca0012", "s1223"])
def test_fit_has_the_shape_of_the_airfoil(name):
    airfoil = asb.Airfoil(name).normalize()
    fit = airfoil.to_kulfan_airfoil()
    assert fit.local_thickness(x) == pytest.approx(airfoil.local_thickness(x), abs=2e-3)
    assert fit.local_camber(x) == pytest.approx(airfoil.local_camber(x), abs=2e-3)


@pytest.mark.parametrize("TE_thickness", [0, 0.05])
def test_geometry_agrees_with_coordinates(TE_thickness):
    """All that is known in closed form from the weights, also with a blunt trailing edge."""
    kulfan = asb.KulfanAirfoil("naca4412").set_TE_thickness(TE_thickness)
    airfoil = kulfan.to_airfoil(n_points_per_side=400)
    assert kulfan.TE_thickness == TE_thickness
    assert airfoil.TE_thickness == pytest.approx(TE_thickness, abs=1e-12)
    assert kulfan.TE_angle_deg() == pytest.approx(airfoil.TE_angle_deg(), abs=0.01)
    assert kulfan.LE_radius() == pytest.approx(airfoil.LE_radius(), rel=0.01)
    assert kulfan.area() == pytest.approx(airfoil.area(), rel=1e-4)
    for key in ("local_thickness", "local_camber"):
        values = getattr(kulfan, key)(x)
        assert values == pytest.approx(getattr(airfoil, key)(x), abs=1e-5)
        assert getattr(kulfan, key)(x[3]) == pytest.approx(values[3], rel=1e-9)
        assert np.shape(getattr(kulfan, key)(np.array(x[3]))) == ()  # As of a number, and as `Airfoil`'s
    assert kulfan.max_thickness() == pytest.approx(airfoil.max_thickness(), abs=1e-5)
    assert kulfan.max_camber() == pytest.approx(airfoil.max_camber(), abs=1e-5)


@pytest.mark.parametrize("N2, expected, tolerance", [(0.5, 180, 1), (1.5, -0.2046, 0.01)])
def test_trailing_edge_angle_of_other_class_functions(N2, expected, tolerance):
    """
    With N2 < 1, the sides end vertical; with N2 > 1, along the chord, but for the trailing-edge thickness (0.36%):
    the points approach this. (Before, 1.4 and 76.7 degrees, as if N2 were 1.)
    """
    kulfan = asb.Airfoil("naca0012").to_kulfan_airfoil(N2=N2)
    assert kulfan.TE_angle_deg() == pytest.approx(expected, abs=1e-3)
    assert kulfan.to_airfoil(n_points_per_side=20000).TE_angle_deg() == pytest.approx(expected, abs=tolerance)


def test_maxima_are_those_of_the_smooth_curves():
    """
    The maximum thickness and camber are the crests of the curves, so their slopes are continuous also where the
    largest of the samples moves to the next point (here, at a shift of 0.0272).
    """
    kulfan = asb.KulfanAirfoil("naca2412")
    dense = np.linspace(0, 1, 100001)
    assert kulfan.max_thickness() == pytest.approx(
        np.max(kulfan.local_thickness(dense)), abs=1e-10
    )
    assert kulfan.max_camber() == pytest.approx(
        np.max(kulfan.local_camber(dense)), abs=1e-10
    )

    def max_thickness(shift):
        weights = kulfan.upper_weights + np.array([0, shift, 0, 0, 0, 0, 0, 0])
        parameters = {**kulfan.kulfan_parameters, "upper_weights": weights}
        return asb.KulfanAirfoil(**parameters).max_thickness()

    h = 1e-6
    left, right = [
        (max_thickness(0.0272 + h * i) - max_thickness(0.0272 + h * (i - 1))) / h
        for i in (0, 1)
    ]
    assert left == pytest.approx(right, rel=1e-4)

    # Kept for the next calls by the values of the parameters: so they follow a change in place, and a change of a
    # result leaves them as they are
    thickness, result = kulfan.max_thickness(), kulfan.max_thickness()
    result += 1
    assert kulfan.max_thickness() == thickness
    weights = np.asarray(kulfan.upper_weights)  # The airfoil's own array
    weights[1] += 0.05
    assert kulfan.max_thickness() > thickness
    assert kulfan.max_thickness() == asb.KulfanAirfoil(**kulfan.kulfan_parameters).max_thickness()


def test_maximum_of_two_equal_crests_holds_its_crest_in_an_optimization():
    """
    Where the samples of two crests of the thickness are equally high (here, at 15% and 76% of the chord, where w added to
    the seventh weight is 0.13906769), the maximum of numbers jumps from one to the other, by 2.1e-7 of the chord. In an optimization, the crest of the
    initial guess is held: the maximum is smooth there, and the `Opti` warns if the other one is higher at the solution,
    where the problem uses the maximum (it warned also where the problem did not).
    """
    upper = np.array([0.05, 0.08, 0.02, 0, 0, 0.02, 0.08, 0.03])

    def max_thickness(w):
        weights = np.concatenate([upper[:6], np.reshape(upper[6] + w, (1,)), upper[7:]])
        return asb.KulfanAirfoil(upper_weights=weights, lower_weights=-weights, leading_edge_weight=0).max_thickness()

    w0, h = 0.1390676, 1e-6
    assert max_thickness(w0 + h) - max_thickness(w0) > 1e-7  # The jump, of numbers
    opti = asb.Opti()
    w = opti.parameter(w0)
    held = max_thickness(w)

    def at(value):
        opti.set_value(w, value)
        return opti.value(held)

    assert at(w0) == pytest.approx(max_thickness(w0), rel=1e-12)
    assert (at(w0 + h) - at(w0)) / h == pytest.approx((at(w0) - at(w0 - h)) / h, rel=1e-4)

    opti = asb.Opti()
    w = opti.variable(init_guess=w0)
    opti.subject_to(w == w0 + 1e-3)
    held = max_thickness(w)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # The problem does not use the maximum: its crest changes nothing that it solves
        sol = opti.solve(verbose=False)
    assert sol(held) < max_thickness(w0 + 1e-3) - 1e-5
    opti.minimize(held)  # Now it does
    with pytest.warns(UserWarning, match="which crest of a Kulfan airfoil is the highest"):
        sol = opti.solve(verbose=False)
    assert sol(held) < max_thickness(w0 + 1e-3) - 1e-5

    # Also where it uses the maximum only through a derivative, whose graph has only inputs: made while it is taken, or
    # before. (The solve said nothing.)
    for inside in (True, False):
        opti = asb.Opti()
        w = opti.variable(init_guess=w0)
        opti.subject_to(w == w0 + 1e-3)
        t = None if inside else max_thickness(w)
        used = np.gradient_of(lambda v: v * (max_thickness(w) if inside else t), 1.0)  # The thickness
        opti.minimize((used - 0.2) ** 2)
        with pytest.warns(UserWarning, match="which crest of a Kulfan airfoil is the highest"):
            sol = opti.solve(verbose=False)
        assert sol(used) < max_thickness(w0 + 1e-3) - 1e-5


@pytest.mark.parametrize("exponent", ["N1", "N2"])
def test_maxima_at_as_many_samples_as_terms_in_an_optimization(exponent):
    """
    With N1 or N2 an unknown, at 18 samples, as many as the terms of the shape (8 weights and a leading-edge term per
    side), the maxima are those of numbers: a column of the samples and a vector of the terms' exponents would be an
    ambiguous pair, which arrays of an optimization refuse.
    """
    samples = np.linspace(0, 1, 18)
    naca = asb.KulfanAirfoil("naca4412")

    def maxima(value):
        airfoil = asb.KulfanAirfoil(
            upper_weights=naca.upper_weights, lower_weights=naca.lower_weights, **{exponent: value}
        )
        return np.stack([airfoil.max_thickness(samples), airfoil.max_camber(samples)])

    opti = asb.Opti()
    assert opti.value(maxima(opti.parameter(0.6))) == pytest.approx(maxima(0.6), rel=1e-12)


def test_operations_agree_with_those_on_coordinates():
    kulfan = asb.KulfanAirfoil("naca4412").set_TE_thickness(0.01)
    airfoil = kulfan.to_airfoil(n_points_per_side=400)
    for changed, expected in [
        (kulfan.scale(1, 0.5), airfoil.scale(1, 0.5)),
        (kulfan.scale(1, -2), airfoil.scale(1, -2)),
        (kulfan.set_TE_thickness(0.03), airfoil.set_TE_thickness(0.03)),
    ]:
        for key in ("local_thickness", "local_camber"):
            assert getattr(changed, key)(x) == pytest.approx(
                getattr(expected, key)(x), abs=1e-4
            )
        assert changed.area() == pytest.approx(expected.area(), rel=1e-3)
    # A flap keeps the points of the coordinates, as of an `Airfoil` (not the 101 of `upper_coordinates()`)
    assert len(kulfan.add_control_surface(deflection_deg=5).coordinates) == len(kulfan.coordinates)


@pytest.mark.parametrize("AirfoilClass", [asb.Airfoil, asb.KulfanAirfoil])
@pytest.mark.parametrize("fraction", [0, 0.25, 1])
def test_blend_with_another_airfoil(AirfoilClass, fraction):
    """The heights of both sides are averages. (An `Airfoil` averages points at equal distances along each side.)"""
    airfoil, other = AirfoilClass("naca4412"), asb.Airfoil("naca0018")
    blend = airfoil.blend_with_another_airfoil(other, fraction)
    for key in ("local_thickness", "local_camber"):
        a, b = getattr(airfoil, key)(x), getattr(other, key)(x)
        assert getattr(blend, key)(x) == pytest.approx(
            (1 - fraction) * a + fraction * b, abs=2e-3
        )


@pytest.mark.parametrize("AirfoilClass", [asb.Airfoil, asb.KulfanAirfoil])
def test_blend_by_a_traced_fraction(AirfoilClass):
    """A blend has derivatives by its fraction, also in JAX, whose traced values a name cannot show."""
    jax = pytest.importorskip("jax")
    airfoil, other = AirfoilClass("naca0012"), AirfoilClass("naca4412")
    assert (
        airfoil.blend_with_another_airfoil(other, 0.25).name
        == "75% naca0012, 25% naca4412"
    )
    slope = jax.grad(
        lambda f: airfoil.blend_with_another_airfoil(other, f).max_camber()
    )(0.5)
    assert slope == pytest.approx(other.max_camber(), rel=1e-3)


@pytest.mark.parametrize("a, b, fraction", [
    ("naca0012", "s1223", 0.3), ("naca4412", "sd7037", 0.5), ("naca0012", "naca6412", 0.8), ("e387", "naca0008", 0.25),
])
def test_blend_by_a_variable_has_the_aerodynamics_of_a_blend_by_a_number(a, b, fraction):
    """
    In the airfoils' own axes, as a wing takes it. Its Kulfan shape sits in their normalized axes, and it kept their
    blended turn, nose down: the lift was 2.2% less for naca0012 and naca6412 at 0.8, 1.4% for naca4412 and sd7037.
    """
    airfoil, other = asb.Airfoil(a), asb.Airfoil(b)
    number = airfoil.blend_with_another_airfoil(other, fraction).get_aero_from_neuralfoil(alpha_deg=4, Re=5e5)["CL"]
    opti = asb.Opti()
    f = opti.variable(init_guess=fraction)
    opti.subject_to(f == fraction)
    opti.minimize((f - fraction) ** 2)
    blend = airfoil.blend_with_another_airfoil(other, f)
    CL = blend.get_aero_from_neuralfoil(alpha_deg=4, Re=5e5)["CL"]
    sol = opti.solve(verbose=False)
    assert sol(CL) == pytest.approx(number, rel=4e-3)
    assert sol(blend).get_aero_from_neuralfoil(alpha_deg=4, Re=5e5)["CL"] == pytest.approx(sol(CL), rel=1e-9)


def test_a_KulfanAirfoil_blends_weights_by_any_fraction():
    """With an Airfoil, those of its fit, `to_kulfan_airfoil()`: a plain KulfanAirfoil, by a number as by a variable.
    By a variable, it was the blend of the Airfoil in its own axes, whose turn wings took (its coordinates did not)."""
    kulfan, airfoil = asb.KulfanAirfoil("naca0012"), asb.Airfoil("naca4412")
    fit = airfoil.to_kulfan_airfoil()
    assert np.array_equal(kulfan.blend_with_another_airfoil(airfoil, 1.0).upper_weights, fit.upper_weights)
    assert np.array_equal(
        kulfan.blend_with_another_airfoil(fit, 0.3).upper_weights, 0.7 * kulfan.upper_weights + 0.3 * fit.upper_weights
    )
    number = kulfan.blend_with_another_airfoil(airfoil, 0.5)
    opti = asb.Opti()
    f = opti.variable(init_guess=0.5)
    opti.subject_to(f == 0.5)
    blend = kulfan.blend_with_another_airfoil(airfoil, f)
    assert type(blend) is asb.KulfanAirfoil
    CL = blend.get_aero_from_neuralfoil(alpha_deg=4, Re=5e5)["CL"]
    sol = opti.solve(verbose=False)
    assert sol(CL) == pytest.approx(number.get_aero_from_neuralfoil(alpha_deg=4, Re=5e5)["CL"], rel=1e-9)
    assert sol(blend).upper_weights == pytest.approx(number.upper_weights, rel=1e-12)


def test_what_a_KulfanAirfoil_cannot_do():
    kulfan = asb.KulfanAirfoil("naca4412")
    with pytest.raises(ValueError, match="x-direction"):
        kulfan.scale(scale_x=2)
    with pytest.raises(TypeError, match="Kulfan parameters"):
        kulfan.coordinates = np.zeros((10, 2))
    with pytest.raises(TypeError, match="should be either"):
        kulfan.blend_with_another_airfoil("naca0012")  # ty: ignore[invalid-argument-type]  # A name, not an Airfoil, on purpose
    with pytest.raises(ValueError, match="lower_weights"):
        asb.KulfanAirfoil("not an airfoil")
    # One side of weights alone, with or without a name to look up, fails at once rather than at the first use
    with pytest.raises(ValueError, match="Only `lower_weights` was given"):
        asb.KulfanAirfoil("naca4412", lower_weights=-0.1 * np.ones(8))
    with pytest.raises(ValueError, match="Only `upper_weights` was given"):
        asb.KulfanAirfoil(upper_weights=0.2 * np.ones(8))

    five_weights = asb.KulfanAirfoil(
        lower_weights=-0.1 * np.ones(5), upper_weights=0.2 * np.ones(5)
    )
    with pytest.raises(NotImplementedError, match="8 CST coefficients"):
        five_weights.get_aero_from_neuralfoil(alpha_deg=0, Re=1e6)
    # A batch of airfoils, (n, 8), would be read as 8 weights of n airfoils each: one airfoil at a time, by `vmap()`
    for shape in ((8, 8), (3, 8)):
        with pytest.raises(ValueError, match=rf"`lower_weights` must be one vector.*{re.escape(str(shape))}.*vmap"):
            asb.KulfanAirfoil(lower_weights=-0.1 * np.ones(shape), upper_weights=0.2 * np.ones(8))


def test_sides_apart_keeps_an_optimizer_from_crossing_them_at_the_edges():
    """
    With `local_thickness() > 0` only, the least drag at a lift coefficient of 1.25 and a thickness of 12% crossed the
    sides at x/c = 0.995, between the last two stations (NeuralFoil 0.4.8, 2026).
    """

    def least_drag(keep_apart):
        opti = asb.Opti()
        start = asb.KulfanAirfoil("naca0012")
        airfoil = asb.KulfanAirfoil(
            upper_weights=opti.variable(start.upper_weights, lower=-0.5, upper=0.5),
            lower_weights=opti.variable(start.lower_weights, lower=-0.5, upper=0.5),
            leading_edge_weight=opti.variable(0, lower=-1, upper=1),
        )
        aero = airfoil.get_aero_from_neuralfoil(
            alpha_deg=opti.variable(10, lower=-5, upper=18), Re=500e3
        )
        opti.subject_to([aero["CL"] == 1.25, airfoil.max_thickness() >= 0.12])
        opti.subject_to(keep_apart(airfoil) > 0)
        opti.minimize(aero["CD"])
        sol = opti.solve(verbose=False, options={"ipopt.mu_strategy": "monotone"})
        x_fine = (1 - np.cos(np.linspace(0, np.pi, 1001))) / 2
        return np.min(sol(airfoil).local_thickness(x_fine)[1:-1])

    assert least_drag(lambda airfoil: airfoil.sides_apart()) > 0
    assert np.all(asb.KulfanAirfoil("naca0012").sides_apart() > 0)


def test_where_the_sides_cross():
    """
    `_sides_cross()`, the rule of the analyses and of checks of geometry: of a Kulfan shape, beyond the 0.1% of the chord
    by which fits of real airfoils cross by their error (m9 by 0.079%, the most of the UIUC airfoils); of coordinates,
    where their fit, which NeuralFoil analyzes, or they themselves, from which the lattices take the camber, cross by as
    much, beyond what the straight lines between their points may be off. So a sail of no thickness whose sides have
    points at other x is silent, also of 10 and 7 points. Before the fit took the straight edges of polygons, the fits of
    double wedges of 5 and 11 points a side crossed by 0.15% to 0.4% of the chord.
    """
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _sides_cross

    good = asb.KulfanAirfoil("ag24")
    lower = good.lower_weights + np.array([0, 0, 0, 0.05, 0.3, 0.35, 0.3, 0.1])
    crossed = asb.KulfanAirfoil("crossed", upper_weights=good.upper_weights, lower_weights=lower)
    crossing, of_coordinates = _sides_cross(crossed), _sides_cross(crossed.to_airfoil())
    assert crossing is not None and of_coordinates is not None
    assert tuple(crossing) == pytest.approx((0.0259, 0.71, 0.53, 1.0), abs=0.005)
    assert of_coordinates.depth == pytest.approx(crossing.depth, rel=0.01)

    def sail(n_upper: int, n_lower: int) -> asb.Airfoil:  # Of no thickness, with points at other x on its sides
        x_upper, x_lower = ((1 - np.cos(np.linspace(0, np.pi, n))) / 2 for n in (n_upper, n_lower))
        return asb.Airfoil(coordinates=np.concatenate([
            np.stack([x, 0.32 * x * (1 - x)], axis=1) for x in (x_upper[::-1], x_lower[1:])
        ]))

    plate = np.array([[1, 0.0025], [0.5, 0.0025], [0, 0.0025], [0, -0.0025], [0.5, -0.0025], [1, -0.0025]])

    def double_wedge(n: int) -> asb.Airfoil:  # 8% thick, with n points a side
        x = np.linspace(0, 1, n)
        y = np.interp(x, [0, 0.5, 1], [0, 0.04, 0])
        sides = [np.stack([x[::-1], y[::-1]], axis=1), np.stack([x[1:], -y[1:]], axis=1)]
        return asb.Airfoil(coordinates=np.concatenate(sides))

    for sound in (good, asb.KulfanAirfoil("m9"), asb.Airfoil("m9"), sail(81, 53), sail(10, 7), double_wedge(5),
                  double_wedge(11), asb.Airfoil(coordinates=plate), asb.Airfoil("no such airfoil")):
        assert _sides_cross(sound) is None

    from aerosandbox.geometry.airfoil.airfoil_families import get_NACA_coordinates

    for name in ("naca0012", "naca2412", "naca4412", "naca0006"):  # Coarse, of 10 to 30 points
        for n in (5, 10, 15):
            assert _sides_cross(asb.Airfoil(coordinates=get_NACA_coordinates(name, n_points_per_side=n))) is None

    # Coordinates that cross, which their fit smooths away: the lattices and AeroBuildup read the camber from them
    spiked = asb.Airfoil("naca2412").coordinates.copy()  # The lower side 0.3% of the chord above the upper at x/c 0.9
    upper = asb.Airfoil("naca2412").upper_coordinates()[::-1]
    near = (np.arange(len(spiked)) > len(spiked) // 2) & (spiked[:, 0] > 0.88) & (spiked[:, 0] < 0.92)
    spiked[near, 1] = np.interp(spiked[near, 0], upper[:, 0], upper[:, 1]) + 0.003
    assert _sides_cross(asb.Airfoil(coordinates=spiked).to_kulfan_airfoil()) is None
    crossing = _sides_cross(asb.Airfoil(coordinates=spiked))
    assert crossing is not None and crossing.depth == pytest.approx(0.003, rel=0.05) and 0.88 < crossing.at < 0.92


def test_analysis_warns_where_the_sides_cross():
    """
    By 2.6% of the chord, as the airfoil of Feather's glider (2026): NeuralFoil's numbers for it look ordinary. The fit
    of m9 crosses by 0.079% near its thin trailing edge, the most of the UIUC airfoils, whose coordinates don't: silent,
    as are a flat plate and the same airfoil as coordinates. In an optimization, it warns at the solution; where only
    the operating point is a variable, at once, and `validity_report()` lists it. A sweep warns once.
    """
    good = asb.KulfanAirfoil("ag24")
    crossed = asb.KulfanAirfoil(
        "crossed",
        upper_weights=good.upper_weights,
        lower_weights=good.lower_weights + np.array([0, 0, 0, 0.05, 0.3, 0.35, 0.3, 0.1]),
        leading_edge_weight=good.leading_edge_weight,
    )
    text = (
        "The airfoil 'crossed' has its lower side above its upper side from x/c = 0.53 to 1.00, by up to 2.6% of the "
        "chord, deepest at x/c = 0.71. The analyses' numbers for such a shape mean nothing. "
    )
    with pytest.warns(UserWarning, match=re.escape(text + "Check its weights.")):
        crossed.get_aero_from_neuralfoil(alpha_deg=3, Re=1e5)
    with pytest.warns(UserWarning, match=r"The airfoil 'crossed' has its .* Check its coordinates\."):
        asb.Airfoil("crossed", crossed.to_airfoil().coordinates).get_aero_from_neuralfoil(alpha_deg=3, Re=1e5)
    # A sail of no thickness given by 5 and 4 points a side: its coordinates don't cross, its fit does
    x_upper, x_lower = ((1 - np.cos(np.linspace(0, np.pi, n))) / 2 for n in (5, 4))
    sail = np.concatenate([np.stack([x, 0.32 * x * (1 - x)], axis=1) for x in (x_upper[::-1], x_lower[1:])])
    of_fit = (
        r"The airfoil 'sail': its Kulfan fit, which NeuralFoil analyzes, crosses (at|from) x/c = .*, though its coordinates "
        r"don't: give more points of its curve\."
    )
    with pytest.warns(UserWarning, match=of_fit):
        asb.Airfoil("sail", sail).get_aero_from_neuralfoil(alpha_deg=3, Re=1e5)
    plate = asb.KulfanAirfoil("plate", upper_weights=np.zeros(8), lower_weights=np.zeros(8))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for airfoil in (asb.KulfanAirfoil("m9"), asb.Airfoil("m9"), plate):
            airfoil.get_aero_from_neuralfoil(alpha_deg=3, Re=1e5)

    opti = asb.Opti()
    alpha = opti.variable(init_guess=3)
    with pytest.warns(UserWarning, match=re.escape(text + "Check its weights.")):
        aero = crossed.get_aero_from_neuralfoil(alpha_deg=alpha, Re=1e5)
    opti.minimize(aero["CD"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Not again at the solution
        sol = opti.solve(verbose=False)
    assert sol.validity_report()["wrong"] == [text + "Check its weights."]

    opti = asb.Opti()
    lower = opti.variable(init_guess=good.lower_weights)
    p = opti.parameter(0.0)
    airfoil = asb.KulfanAirfoil("crossed", upper_weights=good.upper_weights, lower_weights=lower)
    opti.subject_to(lower == crossed.lower_weights + p)
    opti.minimize(airfoil.get_aero_from_neuralfoil(alpha_deg=3, Re=1e5)["CD"])
    cure = re.escape("Add `opti.subject_to(airfoil.sides_apart() > 0)`.")
    with pytest.warns(UserWarning, match="At the solution: " + re.escape(text) + cure):
        sol = opti.solve(verbose=False)
    assert sol.validity_report()["wrong"][0].startswith(text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opti.solve_sweep({p: np.array([0.0, 0.02, 0.04])}, verbose=False)
    [message] = [str(w.message) for w in caught if "lower side" in str(w.message)]
    assert message.startswith("At the solutions of runs 1 to 3 of 3, with the numbers of the last: The airfoil 'crossed'")
    from aerosandbox.geometry.airfoil.kulfan_airfoil import _sides_cross

    last = _sides_cross(asb.KulfanAirfoil(upper_weights=good.upper_weights, lower_weights=crossed.lower_weights + 0.04))
    assert last is not None and f"by up to {100 * last.depth:.2g}% of the chord" in message
    # Coordinates that it does not look at, as tensors, are named as before, though only their fit is looked at
    torch = pytest.importorskip("torch")
    with pytest.warns(UserWarning, match=r"The airfoil 'crossed' has its .* Check its coordinates\."):
        coordinates = torch.tensor(crossed.to_airfoil().coordinates)
        asb.Airfoil("crossed", coordinates).get_aero_from_neuralfoil(alpha_deg=3, Re=1e5)


def test_a_warning_shows_once_in_a_loop_that_looks_up_airfoils_by_name():
    """`KulfanAirfoil(name)` changed the filters of warnings, which made Python forget which ones it had shown: so a loop
    that built an airplane with it showed a warning of each pass, under the default filter, not once."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for _ in range(3):
            asb.KulfanAirfoil("naca0008")
            warnings.warn("once")
    assert len(caught) == 1


def test_slope_and_curvature_are_the_derivatives_of_the_sides():
    """Against CasADi's derivatives of the coordinates to rounding, and their finite differences; with every term."""
    cas = pytest.importorskip("casadi")
    kulfan = asb.KulfanAirfoil("e387").set_TE_thickness(0.01)
    assert kulfan.leading_edge_weight != 0
    t = cas.MX.sym("t")
    for side in SIDES:
        coordinates = getattr(kulfan, f"{side}_coordinates")
        y = coordinates(t)[0, 1]
        derivatives = cas.Function("derivatives", [t], [cas.jacobian(y, t), cas.hessian(y, t)[0]])
        exact = np.array([[float(d) for d in derivatives(x_i)] for x_i in x])
        slope, curvature = kulfan.slope(x, side=side), kulfan.curvature(x, side=side)
        assert slope == pytest.approx(exact[:, 0], rel=1e-13, abs=1e-13)
        assert curvature == pytest.approx(exact[:, 1], rel=1e-13, abs=1e-13)
        h = 1e-5
        below, at, above = (coordinates(x + k * h)[:, 1] for k in (-1, 0, 1))
        assert slope == pytest.approx((above - below) / (2 * h), abs=1e-7)
        assert curvature == pytest.approx((above - 2 * at + below) / h**2, abs=1e-5)
        assert kulfan.curvature(x[3], side=side) == pytest.approx(curvature[3], rel=1e-14)
    with pytest.raises(ValueError, match="side"):
        kulfan.slope(x, side="top")  # ty: ignore[invalid-argument-type]  # On purpose


@pytest.mark.parametrize("library", ["casadi", "jax"])
def test_slope_and_curvature_in_every_library(library, request):
    """The same values from optimization variables and from JAX arrays. (PyTorch's, with derivatives: `test_pytorch.py`.)"""
    kulfan = asb.KulfanAirfoil("e387").set_TE_thickness(0.01)
    if library == "jax":
        make: Callable[[Any], Any] = request.getfixturevalue("jax_with_double_precision").numpy.asarray
        value = np.asarray
    else:
        opti = asb.Opti()
        make = lambda v: opti.variable(init_guess=v)  # noqa: E731
        value = lambda v: np.ravel(opti.value(v))  # noqa: E731
    p = kulfan.kulfan_parameters
    other = asb.KulfanAirfoil(
        lower_weights=make(p["lower_weights"]),
        upper_weights=make(p["upper_weights"]),
        leading_edge_weight=make(p["leading_edge_weight"]),
        TE_thickness=make(p["TE_thickness"]),
    )
    for side in SIDES:
        for name in ("slope", "curvature"):
            expected = getattr(kulfan, name)(x, side=side)
            assert value(getattr(other, name)(x, side=side)) == pytest.approx(expected, rel=1e-13, abs=1e-13)


@pytest.mark.parametrize(
    "name, LE_radius",
    [
        ("naca0012", 0.0158),
        ("naca4412", 0.0158),
        ("naca23012", 0.0158),
        ("naca23021", 0.0485),
    ],
)
def test_LE_radius_matches_published_values(name, LE_radius):
    """See Abbott & von Doenhoff, "Theory of Wing Sections", Appendix II."""
    kaf = asb.KulfanAirfoil(name)
    assert kaf.LE_radius() == pytest.approx(LE_radius, rel=0.1)


def test_arguments_by_the_names_of_airfoil():
    """`to_airfoil()` and `LE_radius()` take the names of `Airfoil`'s methods; those of version 4 work until version 6."""
    kulfan = asb.KulfanAirfoil("naca4412")
    airfoil = kulfan.to_airfoil(n_points_per_side=50)
    assert airfoil.n_points() == 99  # The leading edge once
    with pytest.warns(DeprecationWarning, match="`n_coordinates_per_side` is now `n_points_per_side`"):
        assert np.all(kulfan.to_airfoil(n_coordinates_per_side=50).coordinates == airfoil.coordinates)  # ty: ignore[unknown-argument]  # On purpose
    for a in (kulfan, airfoil):
        with pytest.warns(DeprecationWarning, match="`softness` has no effect"):
            assert a.LE_radius(softness=0.1) == a.LE_radius()
    # Its old name gives the one warning whose cure works, not first a rename to `softness`, which warns again
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert kulfan.LE_radius(relative_softness=0.1) == kulfan.LE_radius()
    assert [w.category for w in caught] == [DeprecationWarning]
    assert "`relative_softness` has no effect" in str(caught[0].message)


def test_warning_filters_stay_as_they_are():
    """
    Making a KulfanAirfoil from a name used to remove all warning filters of the user.
    """
    with warnings.catch_warnings():
        warnings.resetwarnings()
        warnings.simplefilter("error", FutureWarning)
        filters_before = list(warnings.filters)
        asb.KulfanAirfoil("naca2412")
        assert list(warnings.filters) == filters_before
