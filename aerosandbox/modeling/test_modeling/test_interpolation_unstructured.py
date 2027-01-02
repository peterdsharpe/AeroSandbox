from aerosandbox.modeling.interpolation_unstructured import (
    UnstructuredInterpolatedModel,
)
import aerosandbox.numpy as np
import pytest


def underlying_function_1D(x):
    return x**2


@pytest.mark.parametrize("as_dict", [False, True])
def test_unsorted_1D_input(as_dict):
    """This used to fail when the model was called."""
    x = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    model = UnstructuredInterpolatedModel(
        x_data={"x": x} if as_dict else x, y_data=underlying_function_1D(x)
    )
    assert model({"x": 2.5} if as_dict else 2.5) == pytest.approx(2.5**2)


def test_duplicate_1D_x_data_raises_clear_error():
    """Duplicate x-coordinates in a 1D dataset should raise a clear ValueError at construction."""
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        UnstructuredInterpolatedModel(
            x_data=np.array([1.0, 2.0, 2.0, 3.0]),
            y_data=np.array([1.0, 4.0, 4.0, 9.0]),
        )


def test_1D_shortcut_path_respects_fill_value_and_kwargs():
    """
    Regression test: the 1D/structured shortcut path used to silently discard `fill_value`
    and `interpolated_model_kwargs`, and never set the raw-data attributes.
    """
    x = np.linspace(0, 9, 10)
    y = underlying_function_1D(x)

    ### Default behavior: fill_value=np.nan, so out-of-domain queries return NaN.
    model_default = UnstructuredInterpolatedModel(x_data=x, y_data=y)
    assert np.isnan(model_default(15.0))

    ### fill_value=None should allow extrapolation (i.e., not return NaN).
    model_extrapolate = UnstructuredInterpolatedModel(
        x_data=x, y_data=y, fill_value=None
    )
    assert model_extrapolate(15.0) == pytest.approx(81)  # The nearest value

    ### interpolated_model_kwargs should be passed through.
    model_linear = UnstructuredInterpolatedModel(
        x_data=x, y_data=y, interpolated_model_kwargs={"method": "linear"}
    )
    assert model_linear.method == "linear"

    ### Raw-data attributes should be set on the shortcut path, and be point-paired.
    assert np.allclose(
        model_default.y_data_raw,
        underlying_function_1D(model_default.x_data_raw_unstructured),
    )


def test_x_data_resample_dict_not_mutated():
    """
    Regression test: the constructor used to replace int entries of the user-supplied
    x_data_resample dict with linspaced arrays, mutating the caller's dict in-place.
    """
    np.random.seed(0)
    X = np.random.rand(50) * 10
    Y = np.random.rand(50) * 10
    F = X + Y

    x_data_resample: dict[str, int | np.ndarray] = {"x": 5, "y": 7}
    UnstructuredInterpolatedModel(
        x_data={"x": X, "y": Y},
        y_data=F,
        x_data_resample=x_data_resample,
    )

    assert x_data_resample == {"x": 5, "y": 7}


def test_ND_point_cloud():
    np.random.seed(0)
    X = np.random.rand(50) * 10
    Y = np.random.rand(50) * 10
    F = X - 3 * Y

    model = UnstructuredInterpolatedModel(
        x_data={"x": X, "y": Y},
        y_data=F,
    )

    # Thin-plate splines are exact for a linear function.
    assert model({"x": 5.0, "y": 4.0}) == pytest.approx(5 - 3 * 4)

    ### fill_value / interpolated_model_kwargs should still be respected on this path.
    model_linear = UnstructuredInterpolatedModel(
        x_data={"x": X, "y": Y},
        y_data=F,
        fill_value=None,
        interpolated_model_kwargs={"method": "linear"},
    )
    assert model_linear.method == "linear"
    assert model_linear.fill_value is None


def test_x_data_resample_in_another_order():
    """The axes used to be mixed up if `x_data_resample` listed them in another order than `x_data`."""
    np.random.seed(0)
    x_data = {"x": np.random.rand(200), "y": np.random.rand(200) * 10}
    y_data = x_data["x"] + x_data["y"] ** 2 / 10

    model = UnstructuredInterpolatedModel(
        x_data=x_data,
        y_data=y_data,
        x_data_resample={"y": 12, "x": 10},
    )

    assert model({"x": 0.5, "y": 5.0}) == pytest.approx(3, abs=0.02)
    # Counts of NumPy, too, which used to raise "must be a dict-like object" and "must be either: ..."
    for resample in (np.int64(10), {"y": np.int64(12), "x": 10}):
        model = UnstructuredInterpolatedModel(x_data=x_data, y_data=y_data, x_data_resample=resample)  # ty: ignore[invalid-argument-type]  # Counts of NumPy, on purpose
        assert model({"x": 0.5, "y": 5.0}) == pytest.approx(3, abs=0.02)
    for resample in (True, {"y": 12, "x": True}):  # Not a count: it gave one point on each axis
        with pytest.raises(TypeError, match="not True or False"):
            UnstructuredInterpolatedModel(x_data=x_data, y_data=y_data, x_data_resample=resample)  # ty: ignore[invalid-argument-type]  # On purpose


def test_axes_of_very_different_sizes():
    """
    The error should not depend on the units of the axes. The largest error was 1.3 for this
    function, whose range is 2, and is 0.001 if the Reynolds number is given in millions.
    """
    np.random.seed(0)
    n = 300
    mach = np.random.rand(n)
    Re = 1e5 + 9.9e6 * np.random.rand(n)

    def f(mach, Re):
        return np.sin(3 * mach) + (Re / 1e7) ** 2

    model = UnstructuredInterpolatedModel(
        x_data={"mach": mach, "Re": Re}, y_data=f(mach, Re)
    )
    model_millions = UnstructuredInterpolatedModel(
        x_data={"mach": mach, "Re": Re / 1e6}, y_data=f(mach, Re)
    )

    mach_test = 0.1 + 0.8 * np.random.rand(n)
    Re_test = 1e6 + 8e6 * np.random.rand(n)
    result = model({"mach": mach_test, "Re": Re_test})

    assert result == pytest.approx(f(mach_test, Re_test), abs=0.02)
    assert result == pytest.approx(
        model_millions({"mach": mach_test, "Re": Re_test / 1e6}), abs=1e-6
    )


def test_epsilon_keeps_its_units():
    """An `epsilon` that suits the units of the data must keep working, whatever their size."""
    np.random.seed(0)
    x = np.random.rand(300) * 1e-3
    y = np.random.rand(300) * 1e-3

    def f(x, y):
        return np.sin(5e3 * x) * np.cos(4e3 * y)

    model = UnstructuredInterpolatedModel(
        x_data={"x": x, "y": y},
        y_data=f(x, y),
        x_data_resample=30,
        resampling_interpolator_kwargs={"kernel": "gaussian", "epsilon": 5e3},
    )
    assert model({"x": 0.4e-3, "y": 0.6e-3}) == pytest.approx(
        f(0.4e-3, 0.6e-3), abs=1e-3
    )


@pytest.mark.parametrize("constant", [1e6, 0.1, 1 / 3, np.log(2e5)])
def test_axis_with_constant_data(constant):
    """
    Such as airfoil polars at a single Reynolds number. Due to rounding, the standard deviation of
    most constants is not exactly zero. The constant axis must not change the scale of the other one,
    so the result is that of the RBF on the data as they are.
    """
    from scipy.interpolate import RBFInterpolator

    np.random.seed(0)
    x = np.random.rand(60) * 10
    points = np.stack([x, constant * np.ones(60)], axis=1)
    kwargs = {"kernel": "multiquadric", "epsilon": 1, "degree": 0}
    grid = np.linspace(1, 9, 15)
    y_resample = constant * np.array([0.5, 1, 2, 3])

    model = UnstructuredInterpolatedModel(
        x_data={"x": x, "y": points[:, 1]},
        y_data=np.sin(x / 3),
        x_data_resample={"x": grid, "y": y_resample},
        resampling_interpolator_kwargs=kwargs,
    )

    assert model({"x": grid, "y": constant}) == pytest.approx(
        np.sin(grid / 3), abs=1e-3
    )
    query = np.stack([grid, y_resample[2] * np.ones(15)], axis=1)
    assert model({"x": grid, "y": y_resample[2]}) == pytest.approx(
        RBFInterpolator(points, np.sin(x / 3), **kwargs)(query), abs=1e-4
    )


def test_inputs_that_are_not_dicts():
    x = np.random.default_rng(0).uniform(size=(20, 2))
    with pytest.raises(TypeError, match="`x_data` must be a dict"):
        UnstructuredInterpolatedModel(x_data=x, y_data=x[:, 0])
    with pytest.raises(TypeError, match="`x_data_resample` must be a dict"):
        UnstructuredInterpolatedModel(
            x_data={"x": x[:, 0], "y": x[:, 1]}, y_data=x[:, 0], x_data_resample=[5, 5]  # ty: ignore[invalid-argument-type]  # A list, on purpose
        )
