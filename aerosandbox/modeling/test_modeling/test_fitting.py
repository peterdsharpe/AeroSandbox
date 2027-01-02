from typing import Literal

import aerosandbox as asb
import aerosandbox.numpy as np
import pytest

from aerosandbox.modeling.fitting import FittedModel

# The measures of `FittedModel.goodness_of_fit()`
Measure = Literal[
    "R^2",
    "mean_absolute_error",
    "mae",
    "L1",
    "root_mean_squared_error",
    "rms",
    "L2",
    "max_absolute_error",
    "Linf",
]


def constant(x, p):
    return p["c"] + 0 * x


def line(x, p):
    return p["a"] + p["b"] * x


X = np.arange(5.0)
Y = np.array([0, 1, 14, 2, 3.0])


def fit_constant(y=Y, **kwargs):
    fit = FittedModel(
        model=constant,
        x_data=X,
        y_data=y,
        parameter_guesses={"c": 5},
        verbose=False,
        **kwargs,
    )
    return fit.parameters["c"]


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"residual_norm_type": "L1"}, 2),  # The median
        ({"residual_norm_type": "L2"}, 4),  # The mean
        ({"residual_norm_type": "Linf"}, 7),  # The middle between the extremes
        ({"fit_type": "upper bound"}, 14),
        ({"fit_type": "lower bound"}, 0),
        ({"weights": np.array([1, 0, 0, 3, 0])}, 1.5),
        ({"weights": np.array([1, 0, 0, 3, 0]), "residual_norm_type": "L1"}, 2),
        # Where the weighted errors are equal: c == 3 * (2 - c)
        ({"weights": np.array([1, 0, 0, 3, 0]), "residual_norm_type": "Linf"}, 1.5),
        ({"parameter_bounds": {"c": (None, 3)}}, 3),
        ({"parameter_bounds": {"c": (6, None)}}, 6),
    ],
    ids=str,
)
def test_best_constant(options, expected):
    """For a model that is a constant, the best fit in each norm is known."""
    assert fit_constant(**options) == pytest.approx(expected, abs=1e-4)


def test_best_constant_in_logspace():
    """This minimizes the relative errors, so the best constant is the geometric mean."""
    y = np.array([1, 1, 1, 100, 1000.0])
    fit = fit_constant(y, put_residuals_in_logspace=True)
    assert fit == pytest.approx(10, rel=1e-5)


def test_polynomial():
    """The same as the polynomial fit of NumPy. The data is one series, or a dict of them."""
    x = np.linspace(0, 10, 30)
    y = x**2 - 8 * x + 5 + 5 * np.random.default_rng(0).normal(size=30)
    expected = np.polyfit(x, y, 2)

    fit = FittedModel(
        model=lambda x, p: p["a"] * x["x1"] ** 2 + p["b"] * x["x1"] + p["c"],
        x_data={"x1": x},
        y_data=y,
        parameter_guesses={"a": 1, "b": 1, "c": 1},
        verbose=False,
    )
    assert list(fit.parameters.values()) == pytest.approx(expected, rel=1e-5)
    assert fit({"x1": 3.0}) == pytest.approx(np.polyval(expected, 3))
    with pytest.raises(TypeError, match="dict"):
        fit(3.0)

    errors = y - np.polyval(expected, x)
    measures: list[tuple[list[Measure], float]] = [
        (["R^2"], 1 - np.sum(errors**2) / np.sum((y - np.mean(y)) ** 2)),
        (["L1", "mae", "mean_absolute_error"], np.mean(np.abs(errors))),
        (["L2", "rms", "root_mean_squared_error"], np.mean(errors**2) ** 0.5),
        (["Linf", "max_absolute_error"], np.max(np.abs(errors))),
    ]
    for names, value in measures:
        for name in names:
            assert fit.goodness_of_fit(name) == pytest.approx(value, rel=1e-4)
    with pytest.raises(ValueError, match="Linf"):
        fit.goodness_of_fit("nope")  # ty: ignore[invalid-argument-type]  # Not a measure, on purpose


def test_measures_of_a_weighted_fit_are_weighted():
    """25 zeros and 25 ones, weighted 1 and 3: the best constant is their weighted mean, 0.75, whose weighted R^2 is 0
    (it was -0.25, unweighted), and whose errors of 0.75 and 0.25 weigh 1 and 3."""
    y = np.concatenate([np.zeros(25), np.ones(25)])
    fit = FittedModel(constant, np.arange(50.0), y, {"c": 0.5}, weights=1 + 2 * (y > 0), verbose=False)
    assert fit.parameters["c"] == pytest.approx(0.75, abs=1e-6)
    assert fit.goodness_of_fit("R^2") == pytest.approx(0, abs=1e-6)
    assert fit.goodness_of_fit("mae") == pytest.approx((0.75 + 3 * 0.25) / 4, rel=1e-6)
    assert fit.goodness_of_fit("rms") == pytest.approx(((0.75**2 + 3 * 0.25**2) / 4) ** 0.5, rel=1e-6)
    assert fit.goodness_of_fit("Linf") == pytest.approx(0.75, rel=1e-6)  # Whatever the weight


def test_multidimensional_power_law():
    x, y = (
        a.flatten() for a in np.meshgrid(np.logspace(0, 3, 7), np.logspace(0, 2, 5))
    )
    fit = FittedModel(
        model=lambda x, p: p["k"] * x["x"] ** p["m"] * x["y"] ** p["n"],
        x_data={"x": x, "y": y},
        y_data=0.5 * x**0.75 * y**1.25,
        parameter_guesses={"k": 1, "m": 1, "n": 1},
        put_residuals_in_logspace=True,
        verbose=False,
    )
    assert list(fit.parameters.values()) == pytest.approx([0.5, 0.75, 1.25], abs=1e-5)


def test_Linf_fit_with_many_points():
    """
    The best straight line through x^2 on [0, 1], in the L-infinity norm, is x - 1/8, with a
    largest error of 1/8 (Chebyshev). The weights sum to 1, so with many points each one is small;
    this used to put the whole objective near the tolerance of the optimizer.
    """
    x = np.linspace(0, 1, 3001)
    fit = FittedModel(
        model=line,
        x_data=x,
        y_data=x**2,
        parameter_guesses={"a": 0, "b": 0},
        residual_norm_type="Linf",
        verbose=False,
    )
    assert fit.goodness_of_fit("Linf") == pytest.approx(1 / 8, rel=1e-4)
    assert fit.parameters == pytest.approx({"a": -1 / 8, "b": 1}, abs=1e-3)


def test_logspace_fit_with_nonpositive_model_raises():
    """
    Where the model is not positive, its logarithm has no gradient that the optimizer could follow.
    This used to return the parameter guesses, as if the fit had converged.
    """
    x = np.linspace(0, 1, 20)
    def fit_from(parameter_guesses):
        return FittedModel(
            model=line,
            x_data=x,
            y_data=1 + 2 * x,
            parameter_guesses=parameter_guesses,
            put_residuals_in_logspace=True,
            verbose=False,
        )

    with pytest.raises(ValueError, match="positive"):
        fit_from({"a": 0, "b": 0})

    fit = fit_from({"a": 1, "b": 0})
    assert fit.parameters == pytest.approx({"a": 1, "b": 2}, abs=1e-5)


def test_pandas_series_as_x_data():
    pd = pytest.importorskip("pandas")

    df = pd.DataFrame({"x": np.linspace(0, 1, 20)})
    df["y"] = 1 + 2 * df["x"]
    fit = FittedModel(
        model=line,
        x_data=df["x"],
        y_data=df["y"],
        parameter_guesses={"a": 0, "b": 0},
        verbose=False,
    )
    assert fit.parameters["b"] == pytest.approx(2, abs=1e-5)

    # A table in, by the names of its columns, as fitted; this raised a `TypeError` that asked for a dict
    table = pd.DataFrame({"u": np.linspace(0, 1, 10), "v": np.linspace(1, 2, 10)})
    fit = FittedModel(
        lambda x, p: p["a"] * x["u"] + x["v"],
        table,  # ty: ignore[invalid-argument-type]  # A table of pandas, as the docstring allows
        2 * table["u"] + table["v"],
        {"a": 0},
        verbose=False,
    )
    assert np.asarray(fit(table.iloc[:3])) == pytest.approx(3 * np.linspace(0, 1, 10)[:3] + 1, abs=1e-5)
    model = asb.InterpolatedModel({"u": np.linspace(0, 1, 5), "v": np.linspace(1, 2, 4)}, np.ones((5, 4)))
    assert np.asarray(model(table.iloc[:3])) == pytest.approx(np.ones(3))


@pytest.mark.parametrize("x_data", [X, {"x1": X}], ids=["array", "dict"])
def test_model_that_changes_its_input(x_data):
    """This used to go unnoticed if `x_data` was a dict, so that the fit ran on changed data."""

    def model(x, p):
        if isinstance(x, dict):
            x["x1"] *= 2
            return line(x["x1"], p)
        x *= 2
        return line(x, p)

    with pytest.raises(TypeError, match="in-place"):
        FittedModel(model, x_data, Y, {"a": 0, "b": 0}, verbose=False)


def test_model_evaluation_error_preserves_cause():
    """The error inside the user's model used to be hidden."""

    def broken_model(x, p):
        raise KeyError("some_missing_key")

    with pytest.raises(Exception, match="your model|Your model") as error:
        FittedModel(broken_model, X, Y, {"m": 0}, verbose=False)
    assert isinstance(error.value.__cause__, KeyError)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"y": np.array([0, 1, np.nan, 2, 3])}, "y_data.*NaN"),
        ({"y": Y[:3]}, "length 5, but y_data has length 3"),
        ({"weights": np.zeros(5)}, "positive"),
        ({"weights": np.array([-1, 1, 1, 1, 1])}, "negative"),
        ({"parameter_bounds": {"d": (0, 1)}}, '"d"'),
        ({"put_residuals_in_logspace": True}, "logspace"),
        ({"residual_norm_type": "L3"}, "residual"),
        ({"fit_type": "worst"}, "fit_type"),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_invalid_inputs(options, message):
    with pytest.raises(ValueError, match=message):
        fit_constant(**options)
    x = np.where(X == 2, np.nan, X)
    with pytest.raises(ValueError, match="x_data.*NaN"):
        FittedModel(constant, x, Y, {"c": 0}, verbose=False)


def test_fits_in_a_batch_of_vmap():
    """
    Under `torch.vmap()`, each case is fitted with its own numbers, as in a loop, and the checks of the data read the values
    of each case: they read NaN, and said that the weights "contain NaN". A negative weight in one case still raises.
    """
    torch = pytest.importorskip("torch")
    weights = torch.tensor([[1.0, 0, 0, 3, 0], [1.0, 1, 1, 1, 1]])
    fits = torch.vmap(lambda w, y: torch.as_tensor(fit_constant(y, weights=w)))(weights, torch.tensor(np.stack([Y, 2 * Y])))
    assert fits.tolist() == pytest.approx([1.5, 8], abs=1e-4)
    with pytest.raises(ValueError, match="negative"):
        torch.vmap(lambda w: torch.as_tensor(fit_constant(weights=w)))(torch.tensor([[1.0] * 5, [-1.0, 1, 1, 1, 1]]))
