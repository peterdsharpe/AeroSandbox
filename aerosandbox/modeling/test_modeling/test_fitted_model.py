from aerosandbox.modeling.fitting import FittedModel
import pytest
import aerosandbox.numpy as np
from dataset_temperature import time, measured_temperature


@pytest.fixture
def get_fitted_model():
    ### Fit a model
    def model(x, p):
        return p["m"] * x + p["b"]  # Linear regression

    fitted_model = FittedModel(
        model=model,
        x_data=time,
        y_data=measured_temperature,
        parameter_guesses={
            "m": 0,
            "b": 0,
        },
    )
    return fitted_model


def line(x, p):
    return p["a"] + p["b"] * x


def test_logspace_fit_with_nonpositive_model_raises():
    """
    Where the model is not positive, its logarithm has no gradient that the optimizer could follow.
    This used to return the parameter guesses, as if the fit had converged.
    """
    x = np.linspace(0, 1, 20)
    kwargs = {
        "model": line,
        "x_data": x,
        "y_data": 1 + 2 * x,
        "put_residuals_in_logspace": True,
        "verbose": False,
    }

    with pytest.raises(ValueError, match="positive"):
        FittedModel(parameter_guesses={"a": 0, "b": 0}, **kwargs)

    fit = FittedModel(parameter_guesses={"a": 1, "b": 0}, **kwargs)
    assert fit.parameters["a"] == pytest.approx(1, abs=1e-5)
    assert fit.parameters["b"] == pytest.approx(2, abs=1e-5)


def test_Linf_fit_with_many_points():
    """
    The best straight line through x^2 on [0, 1], in the L-infinity norm, is x - 1/8, with a
    largest error of 1/8 (Chebyshev). The weights sum to 1, so with many points each one is small;
    this used to put the whole objective near the tolerance of the optimizer.
    """
    x = np.linspace(0, 1, 10001)
    fit = FittedModel(
        model=line,
        x_data=x,
        y_data=x**2,
        parameter_guesses={"a": 0, "b": 0},
        residual_norm_type="Linf",
        verbose=False,
    )
    assert fit.goodness_of_fit("Linf") == pytest.approx(1 / 8, rel=1e-4)


def test_pandas_series_as_x_data():
    import pandas as pd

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


def test_nan_in_data_raises_clear_error():
    x = np.linspace(0, 1, 20)
    y = 1 + 2 * x
    x[3] = np.nan
    with pytest.raises(ValueError, match="x_data.*NaN"):
        FittedModel(
            model=line,
            x_data=x,
            y_data=y,
            parameter_guesses={"a": 0, "b": 0},
            verbose=False,
        )


if __name__ == "__main__":
    pytest.main()
