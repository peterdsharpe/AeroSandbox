import gc
import pickle
import warnings
import weakref

import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np
from aerosandbox.library.mass_structural import mass_wing_spar
from aerosandbox.library.power_human import power_human


def _fit() -> asb.FittedModel:
    """A fit to correlated data with two inputs, and weights."""
    a = np.linspace(0, 1, 21)
    x_data = {"a": a, "b": a**2 + 0.1 * np.sin(20 * a)}
    return asb.FittedModel(
        model=lambda x, p: p["c"] * x["a"] + x["b"],
        x_data=x_data,
        y_data=x_data["a"] + x_data["b"],
        parameter_guesses={"c": 2},
        weights=1 + a,
        verbose=False,
    )


def test_report_finds_a_model_pushed_outside():
    opti = asb.Opti()
    span = opti.variable(init_guess=30, lower=1)
    mass = mass_wing_spar(span=span, mass_supported=100)
    opti.subject_to(span <= 150)
    opti.minimize(mass - 10 * span)  # Pushes the span to 150 m, beyond the fit's 3 to 120 m
    report = opti.solve(verbose=False).validity_report()

    worst, inside = report["domains"]
    assert (worst["model"], worst["input"]) == ("mass_wing_spar", "span")
    assert worst["distance"] == pytest.approx((150 - 120) / (120 - 3), rel=1e-6)
    assert worst["location"].startswith("test_validity.py:")
    assert "MultiBoomSparMass_v2" in worst["source"]
    assert inside["input"] == "mass_supported * ultimate_load_factor"
    assert inside["distance"] == pytest.approx(-(175 - 5) / (3000 - 5))
    text = str(report)
    assert "Models used outside of their ranges" in text
    assert "25.6% above" in text
    assert text.index("span = 150") < text.index("mass_supported * ultimate_load_factor = 175")


def test_a_heavy_airplane_is_outside_of_the_spar_fit():
    """Its data are of solar and human-powered airplanes, with 5 to 3000 kg of mass supported times load factor."""
    opti = asb.Opti()
    span = opti.variable(init_guess=11.66)  # A twin of 2600 kg, at the default load factor of 1.75
    opti.minimize(mass_wing_spar(span=span, mass_supported=2600))
    [outside] = [row for row in opti.initial().validity_report()["domains"] if row["distance"] > 0]
    assert outside["input"] == "mass_supported * ultimate_load_factor"
    assert outside["value"] == pytest.approx(4550)


def test_ranking_and_merging():
    opti = asb.Opti()
    duration = opti.variable(init_guess=[10.0, 1e5, 100.0])  # The second is 67% of the range above 60000 s
    altitude = opti.variable(init_guess=79e3)  # Inside, 1.2% of the range from the upper end
    span = opti.variable(init_guess=2.0)  # 8.5% below 3 m
    # Models whose results the problem uses
    # (One line, called twice: one row, the worst)
    results = [power_human(duration=duration + k) for k in (0.0, 1.0)]  # ty: ignore[invalid-argument-type]
    results.append(asb.Atmosphere(altitude=altitude).density())
    results.append(mass_wing_spar(span=span, mass_supported=np.sqrt(span - 10)))  # NaN
    opti.minimize(sum(np.sum(r) for r in results))  # The report lists the models whose results the problem uses
    report = opti.initial().validity_report()  # At the initial guess, with no solve

    rows = [(r["model"], r["input"]) for r in report["domains"]]
    assert rows == [
        ("mass_wing_spar", "mass_supported * ultimate_load_factor"),  # NaN is the worst
        ("power_human", "duration"),
        ("mass_wing_spar", "span"),
        ("Atmosphere", "altitude"),
    ]
    duration_row = report["domains"][1]
    assert duration_row["element"] == 1
    assert duration_row["value"] == 1e5 + 1
    assert report["domains"][3]["distance"] == pytest.approx(-1e3 / 85e3)
    assert "not a number" in str(report)


def test_numbers_are_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert mass_wing_spar(span=500, mass_supported=1) > 0  # Outside, but this did not warn before either
    asb.declare_domain("model", {"x": (1.0, 2, 1)}, source="")  # With numbers, nothing is checked: it costs nothing
    with pytest.raises(ValueError, match="must be from a finite number to a larger one"):
        asb.declare_domain("model", {"x": (asb.Opti().variable(init_guess=1.0), 2, 1)}, source="")
    assert str(asb.Opti().initial().validity_report()) == (
        "No model of this problem declared its domain."
    )


def test_interpolators_declare_the_box_of_their_data():
    x_data = np.linspace(0, 2, 5)
    model = asb.InterpolatedModel(x_data, x_data**2, fill_value=None)
    opti = asb.Opti()
    x = opti.variable(init_guess=3.0)
    opti.minimize(model(x))  # The report lists the models whose results the problem uses
    [row] = opti.initial().validity_report()["domains"]
    assert (row["model"], row["lower"], row["upper"]) == ("InterpolatedModel", 0, 2)
    assert row["distance"] == pytest.approx(0.5)

    fit = _fit()
    opti.subject_to(fit({"a": x, "b": 0.5}) <= 10)
    rows = opti.initial().validity_report()["domains"]
    assert [(r["model"], r["input"]) for r in rows[:2]] == [
        ("FittedModel", "a"),
        ("InterpolatedModel", "x"),
    ]

    # Models whose results the problem does not use are not listed, though it uses their inputs: one called on the
    # side, and one after the solve. These were listed, as the records were kept on the inputs.
    far = asb.InterpolatedModel(np.linspace(10, 20, 11), np.linspace(10, 20, 11))
    _ = far(x), fit({"a": x, "b": 30.0})
    sol = opti.initial()
    _ = sol(model(x)), sol(far(x))
    rows = sol.validity_report()["domains"]
    assert sorted((r["model"], r["input"]) for r in rows) == [
        ("FittedModel", "a"), ("FittedModel", "b"), ("InterpolatedModel", "x"),
    ]
    assert max(r["upper"] for r in rows) == 2


def test_distance_to_data():
    fit = _fit()
    names = ["a", "b"]
    data = onp.array([fit.x_data[n] for n in names])
    weights = fit.weights
    mean = data @ weights / onp.sum(weights)
    inverse = onp.linalg.inv(onp.cov(data, aweights=weights, bias=True))
    point = onp.array([0.3, 0.8])

    # NumPy, against the definition
    distance = fit.distance_to_data(dict(zip(names, point)))
    assert distance == pytest.approx((point - mean) @ inverse @ (point - mean))
    assert fit.distance_to_data({"a": mean[0], "b": mean[1]}) == pytest.approx(0, abs=1e-12)

    # Opti: the same value, and exact derivatives (CasADi's own), 2 C^-1 (x - m)
    opti = asb.Opti()
    x = opti.variable(init_guess=point)
    d = fit.distance_to_data({"a": x[0], "b": x[1]})
    sol = opti.initial()
    assert sol(d) == pytest.approx(distance, rel=1e-12)
    assert sol(opti.jacobian(d, x)) == pytest.approx(2 * inverse @ (point - mean), rel=1e-9)

    # As a constraint: the closest point to (2, 0) within a distance of 1
    opti.minimize(np.sum((x - onp.array([2.0, 0])) ** 2))
    opti.subject_to(d <= 1)
    assert opti.solve(verbose=False)(d) == pytest.approx(1, rel=1e-6)

    # Arrays of points, and a model of one input
    distances = fit.distance_to_data({"a": onp.array([0.3, mean[0]]), "b": onp.array([0.8, mean[1]])})
    assert distances == pytest.approx([distance, 0], abs=1e-12)
    line = asb.FittedModel(
        lambda x, p: p["a"] * x, onp.arange(5.0), onp.arange(5.0), {"a": 1}, verbose=False
    )
    assert line.distance_to_data(4.0) == pytest.approx(2**2 / 2)  # Mean 2, variance 2


def test_neuralfoil_confidence():
    airfoil = asb.KulfanAirfoil("naca4412")
    opti = asb.Opti()
    alpha = opti.variable(init_guess=[2.0, 25.0])
    aero = airfoil.get_aero_from_neuralfoil(alpha_deg=alpha, Re=2e5, mach=0.1)
    opti.minimize(np.sum(aero["CD"]))  # The report lists the models whose results the problem uses
    [row] = opti.initial().validity_report()["neuralfoil"]
    expected = airfoil.get_aero_from_neuralfoil(alpha_deg=onp.array([2.0, 25.0]), Re=2e5, mach=0.1)
    i = int(onp.argmin(expected["analysis_confidence"]))
    assert row["confidence"] == pytest.approx(expected["analysis_confidence"][i], rel=1e-6)
    # The airfoil, and the operating point as given, by the reference on NeuralFoil's step, and the line that called it
    assert (row["airfoil"], row["alpha_deg"], row["Re"], row["mach"]) == ("naca4412", [2, 25][i], 2e5, 0.1)
    assert row["location"].startswith("test_validity.py:") and row["via"] is None

    # A plain `Airfoil`, by its own name: its normalized form has none
    opti = asb.Opti()
    alpha = opti.variable(init_guess=3.0)
    aero = asb.Airfoil("naca2412").get_aero_from_neuralfoil(alpha_deg=alpha, Re=2e5, mach=0.2)
    opti.minimize(aero["CD"])
    [row] = opti.initial().validity_report()["neuralfoil"]
    assert (row["airfoil"], row["alpha_deg"], row["Re"], row["mach"]) == ("naca2412", 3, 2e5, 0.2)

    # In AeroBuildup: the airfoil of the strip, and the user's line
    sd7037 = asb.Airfoil("sd7037")
    wing = asb.Wing(
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=0.3, airfoil=sd7037),
            asb.WingXSec(xyz_le=[0.1, 1, 0], chord=0.2, airfoil=sd7037),
        ],
    )
    opti = asb.Opti()
    alpha = opti.variable(init_guess=4.0)
    aero = asb.AeroBuildup(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=15, alpha_deg=alpha)).run()
    opti.subject_to(aero["L"] >= 50)
    opti.minimize(aero["D"])
    rows = opti.initial().validity_report()["neuralfoil"]
    assert len(rows) == 1 and rows[0]["airfoil"] == "sd7037"
    assert rows[0]["location"].startswith("test_validity.py:") and rows[0]["via"] is None
    assert 0 < rows[0]["confidence"] < 1 and rows[0]["asked_for"] is None

    # A chord that the solve moves: AeroBuildup also asks NeuralFoil for its sections' lift slope, at 0 and +-5 deg. The
    # states as flown come first; those apart, said in words, and in the text only where they are less sure
    chord = opti.variable(init_guess=0.05, lower=0.03)
    wing.xsecs[1].chord = chord  # Re 5e4 at the tip: NeuralFoil is less sure at -5 deg than at the angle flown
    aero = asb.AeroBuildup(asb.Airplane(wings=[wing]), asb.OperatingPoint(velocity=15, alpha_deg=alpha)).run()
    opti.minimize(aero["D"] + chord)
    report = opti.initial().validity_report()
    rows = report["neuralfoil"]
    n = sum(row["asked_for"] is None for row in rows)
    assert 0 < n < len(rows) and all(row["asked_for"] is None for row in rows[:n])  # The states flown first
    flown, slope = rows[0], rows[n]
    assert slope["asked_for"].startswith("the lift slope of AeroBuildup's sections") and slope["alpha_deg"] in (-5, 0, 5)
    assert flown["alpha_deg"] not in (-5, 0, 5)
    text = str(report)
    assert text.index("NeuralFoil's analysis confidence") < text.index(f"{flown['confidence']:.3f}  sd7037")
    assert (f"{slope['confidence']:.3f} for the lift slope" in text) == (slope["confidence"] < flown["confidence"])


def test_neuralfoil_confidence_of_its_own_formulas(monkeypatch):
    """With NeuralFoil's own formulas in place of its block step, as from NeuralFoil 0.5 on, the report is the same, also
    where only results other than the confidence are used. It had no rows then."""
    from aerosandbox.geometry.airfoil import _neuralfoil_block, kulfan_airfoil

    def make():
        opti = asb.Opti()
        alpha = opti.variable(init_guess=[2.0, 25.0])
        kulfan = asb.KulfanAirfoil("naca4412").get_aero_from_neuralfoil(alpha_deg=alpha, Re=2e5, mach=0.1)
        plain = asb.Airfoil("naca2412").get_aero_from_neuralfoil(alpha_deg=alpha + 1, Re=3e5, mach=0.2)
        unused = asb.Airfoil("e387").get_aero_from_neuralfoil(alpha_deg=alpha, Re=1e5)
        opti.minimize(np.sum(kulfan["CD"]) - plain["CL"][0])
        opti.subject_to(plain["analysis_confidence"] >= 0)
        return opti, weakref.ref(unused["analysis_confidence"].node)

    expected = make()[0].initial().validity_report()["neuralfoil"]
    monkeypatch.setattr(kulfan_airfoil, "_runs_block_steps", lambda: False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # That optimizations are slower
        gc.disable()
        try:
            opti, unused = make()
            assert unused() is None  # Its record does not keep it in memory
        finally:
            gc.enable()
    assert not _neuralfoil_block.is_in_graph(opti.f)
    rows = opti.initial().validity_report()["neuralfoil"]
    assert sorted(row["airfoil"] for row in rows) == ["naca2412", "naca4412"]
    for row, other in zip(rows, expected, strict=True):
        assert row.pop("confidence") == pytest.approx(other.pop("confidence"), rel=1e-6)
        assert row == other


def test_declared_arrays_pickle():
    opti = asb.Opti()
    span = opti.variable(init_guess=30.0)
    mass = mass_wing_spar(span=span, mass_supported=100) + mass_wing_spar(span=span + 1, mass_supported=100)
    for x in (span, span + 1, mass):  # Declared variables, a declared expression, and one made from them
        assert pickle.loads(pickle.dumps(x)).shape == x.shape


def test_chained_build():
    """A climb of 1000 Euler steps, each through `Atmosphere`: the report finds the declaration of every step."""
    n = 1000
    opti = asb.Opti()
    rate = opti.variable(init_guess=1.0, shape=n)
    h, heights = 0.0, []
    for i in range(n):
        heights.append(h)
        h = h + 10 * rate[i] * asb.Atmosphere(altitude=h).density() / 1.225
    opti.subject_to(h <= 5000)
    [row] = opti.initial().validity_report()["domains"]  # One line: the step nearest to an end, -5 km, is the lowest
    assert row["model"] == "Atmosphere"
    assert row["value"] == pytest.approx(opti.initial()(heights[1]))  # (heights[0] is a number: no declaration)


def test_tensors():
    torch = pytest.importorskip("torch")
    fit = _fit()
    point = torch.tensor([0.3, 0.8], dtype=torch.float64, requires_grad=True)
    distance = fit.distance_to_data({"a": point[0], "b": point[1]})
    distance.backward()
    opti = asb.Opti()
    x = opti.variable(init_guess=[0.3, 0.8])
    gradient = opti.initial()(opti.jacobian(fit.distance_to_data({"a": x[0], "b": x[1]}), x))
    assert point.grad is not None and point.grad.numpy() == pytest.approx(gradient, rel=1e-12)
    assert float(mass_wing_spar(span=torch.tensor(200.0), mass_supported=100)) > 0

    jax = pytest.importorskip("jax")
    jax_gradient = jax.grad(lambda p: fit.distance_to_data({"a": p[0], "b": p[1]}))(jax.numpy.array([0.3, 0.8]))
    assert onp.asarray(jax_gradient) == pytest.approx(gradient, rel=1e-4)  # In single precision
    assert float(jax.jit(lambda s: mass_wing_spar(span=s, mass_supported=100))(200.0)) > 0
