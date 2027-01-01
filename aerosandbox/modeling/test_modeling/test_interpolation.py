import copy
import pickle

import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import pytest

from aerosandbox.modeling.interpolation import InterpolatedModel


@pytest.fixture(scope="module")
def table():
    """A cubic polynomial of two inputs on an uneven grid, with a different length for each axis."""

    def function(a, b):
        return a**2 * b - 3 * b**2 + 5

    a, b = np.array([0, 1, 2.5, 4, 5]), np.array([-20, -10, 5, 10, 25, 40])
    values = function(*np.meshgrid(a, b, indexing="ij"))
    return function, {"a": a, "b": b}, values


def test_two_inputs(table):
    """The default method, "bspline", is exact for a cubic polynomial."""
    function, coordinates, values = table
    model = InterpolatedModel(coordinates, values)
    assert model({"a": 1.2, "b": 7.0}) == pytest.approx(function(1.2, 7))

    ### Arrays of points, a point with an array, and the order of the inputs
    a, b = np.array([[0, 1.2, 5], [3, 0.1, 2]]), np.array([[-20, 7, 40], [0, 12, 9]])
    assert model({"b": b, "a": a}) == pytest.approx(function(a, b))
    assert model({"a": 1.2, "b": b[0]}) == pytest.approx(function(1.2, b[0]))

    ### Its data as a list of points
    x, y = model.x_data, model.y_data
    assert y == pytest.approx(function(x["a"], x["b"]))


def test_unknown_inputs(table):
    function, coordinates, values = table
    model = InterpolatedModel(coordinates, values)
    a, b = np.array([0.2, 1.2, 4.5]), np.array([-15, 7, 30])
    opti = asb.Opti()
    p, q = opti.parameter(a), opti.parameter(b)
    result = opti.casadi(model({"a": p, "b": q}))
    symbols = [opti.casadi(p), opti.casadi(q)]
    f = cas.Function("f", symbols, [result, cas.jacobian(result, symbols[0])])
    value, jacobian = f(a, b)
    assert value.full()[:, 0] == pytest.approx(function(a, b))
    assert jacobian.full() == pytest.approx(np.diag(2 * a * b))

    ### One unknown vector, and one of numbers
    assert opti.value(model({"a": p, "b": b})) == pytest.approx(function(a, b))


def test_one_input():
    x = np.linspace(0, 10, 11)
    model = InterpolatedModel(x, x**2 - 8 * x + 5)
    assert model(5.5) == pytest.approx(5.5**2 - 8 * 5.5 + 5)
    points = np.array([1.5, 2.5])
    assert model(points) == pytest.approx(points**2 - 8 * points + 5)
    assert InterpolatedModel(x, 0 * x)(3) == 0  # CasADi fails for a table of zeros


def test_methods_and_outside_of_the_table():
    x = np.array([0, 1, 3, 4.0])

    def evaluate(x_new, **kwargs):
        return InterpolatedModel(x, x**2, **kwargs)(np.array([x_new]))

    assert evaluate(2.2, method="linear") == pytest.approx(1 + 1.2 * 4)
    assert evaluate(2.2, method="nearest") == pytest.approx(9)
    for method in ("linear", "nearest", "bspline"):
        assert np.isnan(evaluate(5, method=method))
        assert evaluate(5, method=method, fill_value=-1) == pytest.approx(-1)
    assert evaluate(5, method="linear", fill_value=None) == pytest.approx(16 + 7)
    assert evaluate(5, method="bspline", fill_value=None) == pytest.approx(16)

    with pytest.raises(TypeError, match="not differentiable"):
        InterpolatedModel(x, x**2, method="nearest")(cas.MX.sym("x"))


def test_tables_with_wrong_shapes():
    x = np.linspace(0, 5, 6)
    with pytest.raises(ValueError, match=r"\(6,\)"):
        InterpolatedModel(x, np.ones((6, 3)))
    with pytest.raises(ValueError, match="1D"):
        InterpolatedModel({"x": np.ones((6, 2))}, x)
    with pytest.raises(ValueError, match="4 points"):  # Too few for a cubic spline
        InterpolatedModel(x[:3], np.ones(3))(0.0)
    with pytest.raises(TypeError, match="should be a dict with: keys"):
        InterpolatedModel({"x": x}, x)(0.5)


@pytest.mark.parametrize("method", ["bspline", "linear"])
def test_scalar_variable_and_vector(method):
    """A symbolic scalar next to a vector used to raise an error, although NumPy scalars worked."""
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


def test_spline_is_fitted_only_once():
    """The spline of a table must not be fitted again at every call."""
    from aerosandbox.numpy.interpolate import _get_spline

    x = np.linspace(0, 1.2345, 6)
    data = np.outer(x, np.cos(x))
    model = InterpolatedModel({"a": x, "b": x}, data)
    first = model({"a": 0.3, "b": 0.4})
    n_fitted = _get_spline.cache_info().misses
    assert model({"a": 0.3, "b": 0.4}) == first
    assert _get_spline.cache_info().misses == n_fitted

    ### Other data must not reuse it.
    other = InterpolatedModel({"a": x, "b": x}, 2 * data)
    assert other({"a": 0.3, "b": 0.4}) == pytest.approx(2 * first)


def test_pickle_and_deepcopy(table):
    function, coordinates, values = table
    model = InterpolatedModel(coordinates, values)
    for model_copy in [copy.deepcopy(model), pickle.loads(pickle.dumps(model))]:
        assert model_copy({"a": 1.5, "b": 2.0}) == pytest.approx(function(1.5, 2))


def test_optimize_through_interpolator():
    """The minimum of a smooth function, and of its spline from a table"""

    def function(x):
        return np.softmax(-3 * x - 4, -0.25 * x + 1, 2 * x - 12, hardness=1)

    def find_minimum(function):
        opti = asb.Opti()
        x = opti.variable(init_guess=-5)
        opti.minimize(function(x))
        return opti.solve(verbose=False)(x)

    x = np.linspace(-10, 10, 101)
    minimum = find_minimum(function)
    assert function(minimum) <= np.min(function(x))
    spline = InterpolatedModel(x_data_coordinates=x, y_data_structured=function(x))
    assert find_minimum(spline) == pytest.approx(minimum, abs=1e-3)


@pytest.mark.parametrize(
    "Model", [InterpolatedModel, asb.UnstructuredInterpolatedModel]
)
def test_pandas_data(Model):
    """Columns of a table are arrays, and a table is a dictionary of them."""
    pd = pytest.importorskip("pandas")

    df = pd.DataFrame({"alpha": [0, 1, 2, 3], "CL": [0.1, 0.2, 0.3, 0.4]})
    assert Model(df["alpha"], df["CL"])(1.5) == pytest.approx(0.25)
    assert Model(df[["alpha"]], df["CL"])({"alpha": 1.5}) == pytest.approx(0.25)
