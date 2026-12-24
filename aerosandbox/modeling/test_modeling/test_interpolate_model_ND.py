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


def test_spline_is_fitted_only_once():
    """The spline of a table must not be fitted again at every call."""
    from aerosandbox.numpy.interpolate import _get_interpolator

    x = np.linspace(0, 1.2345, 6)
    data = np.outer(x, np.cos(x))
    model = InterpolatedModel({"a": x, "b": x}, data)
    first = model({"a": 0.3, "b": 0.4})
    n_fitted = _get_interpolator.cache_info().misses
    assert model({"a": 0.3, "b": 0.4}) == first
    assert _get_interpolator.cache_info().misses == n_fitted

    ### Other data must not reuse it.
    other = InterpolatedModel({"a": x, "b": x}, 2 * data)
    assert other({"a": 0.3, "b": 0.4}) == pytest.approx(2 * first)


@pytest.mark.parametrize("method", ["bspline", "linear"])
def test_scalar_variable_and_vector(method):
    """A symbolic scalar next to a vector used to raise an error, although NumPy scalars worked."""
    import casadi as cas

    x = np.linspace(0, 10, 11)
    model = InterpolatedModel(
        x_data_coordinates={"a": x, "b": x},
        y_data_structured=np.reshape(x, (-1, 1)) + x,
        method=method,
    )
    b = np.array([1.0, 2.0, 5.5])
    result = model({"a": cas.MX(1.0), "b": b})
    assert cas.evalf(result).full().flatten() == pytest.approx(1 + b)
    assert model({"a": 1.0, "b": b}) == pytest.approx(1 + b)


def test_pickle_and_deepcopy():
    import copy
    import pickle

    x = np.linspace(0, 10, 11)
    model = InterpolatedModel(
        x_data_coordinates={"a": x, "b": x},
        y_data_structured=np.reshape(x, (-1, 1)) + x,
    )
    for model_copy in [copy.deepcopy(model), pickle.loads(pickle.dumps(model))]:
        assert model_copy({"a": 1.5, "b": 2.0}) == pytest.approx(3.5)


def test_nearest_with_casadi_says_what_to_do():
    import casadi as cas

    x = np.linspace(0, 10, 11)
    model = InterpolatedModel(
        x_data_coordinates=x, y_data_structured=x**2, method="nearest"
    )
    assert model(np.array([3.2]))[0] == pytest.approx(9)
    with pytest.raises(TypeError, match="not differentiable"):
        model(cas.MX(3.2))


if __name__ == "__main__":
    test_interpolated_model_at_scalar()
    test_interpolated_model_at_vector()
    # pytest.main()
