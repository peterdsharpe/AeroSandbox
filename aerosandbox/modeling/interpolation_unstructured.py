import numpy as _onp
from typing import Any, Callable
import aerosandbox.numpy as np
from aerosandbox.modeling.interpolation import InterpolatedModel
from aerosandbox.modeling.surrogate_model import _as_arrays


class UnstructuredInterpolatedModel(InterpolatedModel):
    """
    An interpolation of scattered data points, with any number of inputs and one output.

    You can evaluate this model at a given point by calling it just like a function, e.g.:

    >>> rng = np.random.default_rng(0)
    >>> x_data = {"x1": rng.uniform(0, 5, 100), "x2": rng.uniform(0, 5, 100)}
    >>> my_interpolated_model = UnstructuredInterpolatedModel(
    ...     x_data=x_data,
    ...     y_data=np.sin(x_data["x1"]) * x_data["x2"],
    ... )
    >>> x = {"x1": 2.5, "x2": 2.5}
    >>> y = my_interpolated_model(x)

    The input to the model (`x` in the example above) is of the type:

    * in the general N-dimensional case, a dictionary where keys are variable names and values
      are float/array.
    * in the case of a 1-dimensional input (R^1 -> R^1), it can optionally just be a
      float/array.

    If you're not sure what the input type of `my_interpolated_model` should be, just do:

    >>> print(my_interpolated_model)  # Displays the valid input type to the model

    The output of the model (`y` in the example above) is always a float or array.

    See the documentation of the parameters for more details on how to instantiate and use
    UnstructuredInterpolatedModel.

    The model is fitted once, when it is made: `x_data_raw_unstructured` and `y_data_raw` keep the data as given, and
    the model interpolates on the grid that it resampled from them (`x_data_coordinates` and `y_data_structured`). So a
    change of the raw data afterwards does not change the model: make a new one.
    """

    def __init__(
        self,
        x_data: np.ndarray | dict[str, np.ndarray],
        y_data: np.ndarray,
        x_data_resample: int | dict[str, int | np.ndarray] = 10,
        resampling_interpolator: Callable | None = None,
        resampling_interpolator_kwargs: dict[str, Any] | None = None,
        fill_value=np.nan,  # Default behavior: return NaN for all inputs outside data range.
        interpolated_model_kwargs: dict[str, Any] | None = None,
    ):
        """
        Create the interpolator.

        Note that data must be unstructured (i.e., point cloud) for general N-dimensional
        interpolation.

        Note that if the data is either 1D or structured, it is used directly (without
        resampling) to construct the underlying InterpolatedModel.

        Parameters
        ----------
        x_data : np.ndarray | dict[str, np.ndarray]
            Values of the independent variable(s) in the dataset to be fitted. This is a
            dictionary; syntax is {var_name:var_data}.

            * If the model is one-dimensional (e.g. f(x1) instead of f(x1, x2, x3...)), you can
              instead supply x_data as a 1D ndarray. (If you do this, just treat `x` as an array
              in your model, not a dict.)
        y_data : np.ndarray
            Values of the dependent variable in the dataset to be fitted. [1D ndarray of
            length n]
        x_data_resample : int | dict[str, int | np.ndarray], optional
            A parameter that guides how the x_data should be resampled onto a structured grid.

            * If this is an int, we look at each axis of the `x_data` (here, we'll call this
              `xi`), and we resample onto a linearly-spaced grid between `min(xi)` and `max(xi)`
              with `x_data_resample` points.

            * If this is a dict, it must be a dict where the keys are strings matching the keys
              of (the dictionary) `x_data`. The values can either be ints or 1D np.ndarrays.

              * If the values are ints, then that axis is linearly spaced between `min(xi)` and
                `max(xi)` with `x_data_resample` points.

              * If the values are 1D np.ndarrays, then those 1D np.ndarrays are used as the
                resampled spacing for the given axis.
        resampling_interpolator : Callable, optional
            Indicates the interpolator to use in order to resample the unstructured data onto a
            structured grid. By default, this is scipy.interpolate.RBFInterpolator; any other should
            have the same `__init__` and `__call__` syntax. See reference here:

            * https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html

            Before the interpolation, each axis is divided by the standard deviation of its data,
            relative to the geometric mean of these standard deviations. So, axes of very
            different sizes, such as Mach number and Reynolds number, count equally.
        resampling_interpolator_kwargs : dict[str, Any] | None, optional
            Indicates keyword arguments (keyword-value pairs, as a dictionary) to pass into the
            resampling interpolator.
        fill_value : optional
            Gives the value that the interpolator should return for points outside of the
            interpolation domain. The interpolation domain is defined as the hypercube bounded
            by the coordinates specified in `x_data_resample`. By default, these coordinates are
            the tightest axis-aligned hypercube that bounds the point cloud data. If fill_value
            is None, then the interpolator will attempt to extrapolate if the interpolation
            method allows.
        interpolated_model_kwargs : dict[str, Any] | None, optional
            Indicates keyword arguments to pass into the (structured) InterpolatedModel. Also a
            dictionary. See aerosandbox.InterpolatedModel for documentation on possible inputs
            here.
        """
        if resampling_interpolator_kwargs is None:
            resampling_interpolator_kwargs = {}
        if interpolated_model_kwargs is None:
            interpolated_model_kwargs = {}

        interpolated_model_kwargs = {  # Add in the fill_value, unless the user overrode it.
            "fill_value": fill_value,
            **interpolated_model_kwargs,
        }

        x_data = _as_arrays(x_data)
        y_data = np.array(y_data)

        ### If `x_data` describes a 1D dataset (either as a 1D array, or as a dict with a
        ### single 1D-array value), sort the data by x. (The underlying InterpolatedModel
        ### requires strictly-increasing coordinates, and unstructured point-cloud data is
        ### generally unsorted.)
        def _sorted_by_x(x, y):
            """
            Sorts a point-paired 1D dataset (x, y) by x, if it is one.

            Returns (x_sorted, y_sorted), or None if (x, y) is not a 1D point-paired dataset.
            """
            if not (
                np.ndim(x) == 1 and np.ndim(y) == 1 and np.length(x) == np.length(y)
            ):
                return None
            sort_order = np.argsort(x)
            x = x[sort_order]
            y = y[sort_order]
            if np.any(np.diff(x) == 0):
                raise ValueError(
                    "Duplicate values were found in the 1D `x_data`; x-coordinates must be unique in order to interpolate."
                )
            return x, y

        if isinstance(x_data, dict):
            if len(x_data) == 1:
                x_data_key = next(iter(x_data.keys()))
                sorted_data = _sorted_by_x(x_data[x_data_key], y_data)
                if sorted_data is not None:
                    x_data = {x_data_key: sorted_data[0]}
                    y_data = sorted_data[1]
        else:
            sorted_data = _sorted_by_x(x_data, y_data)
            if sorted_data is not None:
                x_data, y_data = sorted_data

        try:  # Try to use the InterpolatedModel initializer. If it doesn't work, then move on.
            super().__init__(
                x_data_coordinates=x_data,
                y_data_structured=y_data,
                **interpolated_model_kwargs,
            )
            self.x_data_raw_unstructured = x_data
            self.y_data_raw = y_data
            return
        except ValueError:
            pass

        # If it didn't work, this implies that x_data is multidimensional, and hence a dict-like object. Validate this.
        if not isinstance(x_data, dict):
            raise TypeError("`x_data` must be a dict-like object!")

        # Make the interpolator, based on x_data and y_data.
        import scipy.interpolate  # Slow to load, so only when used

        if resampling_interpolator is None:
            resampling_interpolator = scipy.interpolate.RBFInterpolator
        if resampling_interpolator == scipy.interpolate.RBFInterpolator:
            resampling_interpolator_kwargs = {
                "kernel": "thin_plate_spline",
                "degree": 1,
                **resampling_interpolator_kwargs,
            }

        # The interpolator works with distances between points, so give all axes the same spread.
        # The geometric mean keeps the overall size, and with it the meaning of an `epsilon` that the
        # user gives. An axis with constant data stays as it is; due to rounding, its standard
        # deviation is not always exactly zero.
        x_scale = np.array([np.std(xi) for xi in x_data.values()])
        x_size = np.array([np.max(np.abs(xi)) for xi in x_data.values()])
        varies = x_scale > 1e-9 * x_size
        x_scale[~varies] = 1
        x_scale[varies] /= np.exp(np.mean(np.log(x_scale[varies])))

        interpolator = resampling_interpolator(
            y=np.stack(tuple(x_data.values()), axis=1) / x_scale,
            d=y_data,
            **resampling_interpolator_kwargs,
        )

        # If x_data_resample is an int, make it into a dict that matches x_data.
        if isinstance(x_data_resample, (bool, _onp.bool_)) or (
            isinstance(x_data_resample, dict) and any(isinstance(v, (bool, _onp.bool_)) for v in x_data_resample.values())
        ):  # (A bool is an int to Python, which read True as 1 point on each axis)
            raise TypeError("`x_data_resample` takes counts of points or arrays of coordinates, not True or False.")
        if isinstance(x_data_resample, (int, _onp.integer)):
            x_data_resample = {k: int(x_data_resample) for k in x_data.keys()}

        # Now, x_data_resample should be dict-like. Validate this.
        try:
            x_data_resample.keys()
            x_data_resample.values()
            x_data_resample.items()
        except AttributeError:
            raise TypeError("`x_data_resample` must be a dict-like object!")

        # Go through x_data_resample, and replace any values that are ints with linspaced arrays.
        # (Copy the dict first, so that the caller's dict is not mutated in-place. Its axes need the
        # same order as those of x_data.)
        x_data_resample = {k: x_data_resample[k] for k in x_data}
        for k, v in x_data_resample.items():
            if isinstance(v, (int, _onp.integer)):
                x_data_resample[k] = np.linspace(
                    np.min(x_data[k]), np.max(x_data[k]), v
                )

        x_data_coordinates: dict = x_data_resample

        x_data_structured_values = [
            xi.flatten()
            for xi in np.meshgrid(*x_data_coordinates.values(), indexing="ij")
        ]

        y_data_structured = interpolator(
            np.stack(tuple(x_data_structured_values), axis=1) / x_scale
        )
        y_data_structured = y_data_structured.reshape(
            [np.length(xi) for xi in x_data_coordinates.values()]
        )

        super().__init__(
            x_data_coordinates=x_data_coordinates,
            y_data_structured=y_data_structured,
            **interpolated_model_kwargs,
        )

        self.x_data_raw_unstructured = x_data
        self.y_data_raw = y_data


if __name__ == "__main__":
    x = np.arange(10)
    y = x**3
    interp = UnstructuredInterpolatedModel(x_data=x, y_data=y)

    def randspace(start, stop, n=50):
        vals = (stop - start) * np.random.rand(n) + start
        vals = np.concatenate((vals[:-2], np.array([start, stop])))
        # vals = np.sort(vals)
        return vals

    np.random.seed(4)
    X = randspace(-5, 5, 200)
    Y = randspace(-5, 5, 200)
    f = np.where(X > 0, 1, 0) + np.where(Y > 0, 1, 0)
    # f = X ** 2 + Y ** 2
    interp = UnstructuredInterpolatedModel(
        x_data={
            "x": X.flatten(),
            "y": Y.flatten(),
        },
        y_data=f.flatten(),
    )

    from aerosandbox.tools.pretty_plots import plt

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    # ax.plot_surface(X, Y, f, color="blue", alpha=0.2)
    ax.scatter(X.flatten(), Y.flatten(), f.flatten())
    X_plot, Y_plot = np.meshgrid(
        np.linspace(X.min(), X.max(), 500),
        np.linspace(Y.min(), Y.max(), 500),
    )
    F_plot = interp({"x": X_plot.flatten(), "y": Y_plot.flatten()}).reshape(
        X_plot.shape
    )
    ax.plot_surface(
        X_plot,
        Y_plot,
        F_plot,
        color="red",
        edgecolors=(1, 1, 1, 0.5),
        linewidth=0.5,
        alpha=0.2,
        rcount=40,
        ccount=40,
        shade=True,
    )
    plt.xlabel("x")
    plt.ylabel("y")
    plt.show()

    import aerosandbox as asb
    import aerosandbox.numpy as np

    opti = asb.Opti()
    x = opti.variable(init_guess=0)
    y = opti.variable(init_guess=0)
    opti.minimize(interp({"x": x, "y": y}))
    sol = opti.solve()
    print(sol(x))
    print(sol(y))
