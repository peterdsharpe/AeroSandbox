from aerosandbox.modeling.interpolation import InterpolatedModel
import pytest
import aerosandbox.numpy as np


def underlying_function_2D(x1, x2):
    return x1**2 + (x2 + 1) ** 2


def interpolated_model():
    np.random.seed(0)  # Set a seed for repeatability.

    ### Make some data
    x1 = np.linspace(0, 10, 11)
    x2 = np.linspace(0, 10, 21)

    X1, X2 = np.meshgrid(x1, x2, indexing="ij")

    return InterpolatedModel(
        x_data_coordinates={
            "x1": x1,
            "x2": x2,
        },
        y_data_structured=underlying_function_2D(X1, X2),
    )


def test_interpolated_model_at_scalar():
    model = interpolated_model()
    x_data = {
        "x1": 5.5,
        "x2": 5.5,
    }
    assert model(x_data) == pytest.approx(underlying_function_2D(*x_data.values()))


def test_interpolated_model_at_vector():
    model = interpolated_model()
    x_data = {
        "x1": np.array([1.5, 2.5]),
        "x2": np.array([2.5, 3.5]),
    }
    assert np.all(
        model(x_data) == pytest.approx(underlying_function_2D(*x_data.values()))
    )


# def test_interpolated_model_plot(interpolated_model):
#     interpolated_model.plot()


def test_spline_is_built_only_once(monkeypatch):
    """Fitting the spline of a large table takes seconds, so repeated calls must reuse it."""
    import casadi as cas

    built = []
    real_interpolant = cas.interpolant
    monkeypatch.setattr(
        cas, "interpolant", lambda *args: built.append(1) or real_interpolant(*args)
    )
    x = np.linspace(0, 1.2345, 6)
    data = np.outer(x, np.cos(x))
    model = InterpolatedModel({"a": x, "b": x}, data)
    first = model({"a": 0.3, "b": 0.4})
    assert model({"a": 0.3, "b": 0.4}) == first
    assert len(built) == 1

    ### Other data must not reuse it.
    other = InterpolatedModel({"a": x, "b": x}, 2 * data)
    assert other({"a": 0.3, "b": 0.4}) == pytest.approx(2 * first)
    assert len(built) == 2


if __name__ == "__main__":
    test_interpolated_model_at_scalar()
    test_interpolated_model_at_vector()
    # pytest.main()
