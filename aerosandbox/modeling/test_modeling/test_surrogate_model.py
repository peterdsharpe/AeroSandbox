import aerosandbox.numpy as np
from aerosandbox.modeling.surrogate_model import SurrogateModel
from aerosandbox.modeling.interpolation import InterpolatedModel
import matplotlib.pyplot as plt
import pytest


def test_call_works_without_x_data():
    """
    Regression test: SurrogateModel.__call__'s type-check guard used to catch NameError,
    but a missing `x_data` attribute raises AttributeError - so subclasses without x_data
    (explicitly allowed by the class docstring) crashed on every call.
    """

    class NoDataModel(SurrogateModel):
        def __init__(self):
            pass

        def __call__(self, x):
            super().__call__(x)
            return x * 2

    model = NoDataModel()
    assert model(3.0) == pytest.approx(6.0)


def test_call_type_checking_still_works():
    """The type-check guard should still fire when x_data does exist."""

    class DictDataModel(SurrogateModel):
        def __init__(self):
            self.x_data = {"x": np.linspace(0, 10, 11)}

        def __call__(self, x):
            super().__call__(x)
            return x["x"] * 2

    model = DictDataModel()
    assert model({"x": 3.0}) == pytest.approx(6.0)

    with pytest.raises(TypeError):
        model(5.0)  # Should be a dict, since x_data is a dict

    class ArrayDataModel(SurrogateModel):
        def __init__(self):
            self.x_data = np.linspace(0, 10, 11)

        def __call__(self, x):
            super().__call__(x)
            return x * 2

    model_1D = ArrayDataModel()
    assert model_1D(3.0) == pytest.approx(6.0)

    with pytest.raises(TypeError):
        model_1D({"x": 5.0})  # Should be a float/array, since x_data is an array


@pytest.mark.parametrize("name", ["speed", None])
def test_plot(name):
    """This used to crash if `x_data` was a dict."""
    x = np.linspace(0, 10, 11)
    model = InterpolatedModel(
        x_data_coordinates=x if name is None else {name: x}, y_data_structured=x**2
    )
    _, given = plt.subplots()
    ax = model.plot(resolution=21, ax=given, show=False)
    assert ax is given and ax.get_title() == "Fit of InterpolatedModel"
    data, fit = ax.get_lines()
    assert np.array_equal(data.get_xydata(), np.stack([x, x**2], axis=1))
    x_fit = np.linspace(0, 10, 21)
    assert fit.get_xdata() == pytest.approx(x_fit)
    assert fit.get_ydata() == pytest.approx(x_fit**2)
    assert ax.get_xlabel() == (name or "x")


def test_description():
    x = np.linspace(0, 10, 11)
    model = InterpolatedModel({"mach": x, "alpha": x}, np.outer(x, x))
    assert model.input_names() == ["mach", "alpha"]
    assert model.input_dimensionality() == 2
    assert "['mach', 'alpha']" in repr(model)
    assert InterpolatedModel(x, x).input_names() is None
    assert InterpolatedModel(x, x).input_dimensionality() == 1
